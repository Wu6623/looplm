# Optional Ascend FP16 training for v07

The v07 CLI enables the `torch_npu` compatibility layer and HCCL only with
`--ascend`. The measurements below cover two logical Ascend 910_9382 devices
and the **dense** 82-layer configuration. The CUDA and sparse MoE results in
the README are separate experiments.

## Setup

Use a dedicated Ascend environment. The tested stack used Python 3.11,
CANN 8.5.0, PyTorch 2.5.1, torch_npu 2.5.1.post3, Transformers 4.30.2 and
tokenizers 0.13.3. Keep the matching Ascend PyTorch packages when installing
the other dependencies from `configs/requirements-env.txt`.

Source the CANN toolkit environment for your installation. The three local
AscendC libraries target `dav-2201` and require `bisheng`. Build them for
`--teacher-table` and `--packed-rotary`. Plain `--ascend` needs no custom build.
Run the tests on an allocated device.

```bash
bash kernels/build_ascend.sh
TEST_ASCEND=1 python tests/test_v07_ascend.py -v
```

## Comparing runs

Use the normal v07 checkpoint and validation layout. Set `PACKED_DIRS` to the
comma-separated packed shard paths. Use a fresh output directory per run.
For the four-step comparison, use the following commands.

```bash
common=(
  --ascend --amp-dtype fp16 --packed-dirs "${PACKED_DIRS:?}"
  --core-lo 2 --core-hi 11 --k 8 --lora-rank 192 --lora-alpha 192
  --ffn-adapter-dim 3072 --tokens-per-microbatch 36864
  --max-seqs-per-microbatch 512 --grad-accum 4
  --backbone-lr 3.5e-5 --new-lr 3.5e-4
  --max-steps 4 --log-every 1 --eval-every 4 --save-checkpoints --auto-resume
)
fast=(
  --train-fused-gelu --train-npu-rope --fold-lora --train-npu-swiglu
  --share-ln-cast --bucket-grad --split-microbatches 2 --teacher-table
  --packed-rotary --attention-plan heads --gemm-plan auto
)
torchrun --standalone --nproc_per_node=2 scripts/v07_loop_lab.py \
  "${common[@]}" --run-dir runs/ascend-control --grad-checkpoint
torchrun --standalone --nproc_per_node=2 scripts/v07_loop_lab.py \
  "${common[@]}" --run-dir runs/ascend-fast "${fast[@]}"
```

- The **control** uses full activation checkpointing. For partial
  checkpointing, add `--checkpoint-keep-last N` to retain the last N unfolded
  calls. The fast run splits each sampled microbatch after sampling and
  synchronizes the final slice. It preserves the update's examples, target
  counts and sampler offsets. Splitting and DDP bucket views require fixed
  depth, dense adapters and CE/KD only. Add `--remat-gelu` to the fast run
  to trade some speed for extra memory headroom.
- When **resuming** Ascend DDP with `--bucket-grad`, the first backward after a
  restart runs while AdamW state is still on the CPU. The trainer restores
  the moments and group learning rates before unscaling and updating. This
  avoids overlapping the moments with temporary gradients before DDP bucket
  views are established. To exercise this path, use the existing `.pause_now`
  mechanism and relaunch with the same arguments and run directory.
- The **frozen teacher** uses FP32 rotation and a table of the
  original GELU followed by the projection's FP16 cast. All ranks compare
  logits and any requested hidden states byte for byte on the first local
  batch, including after a restart. Any mismatch restores the original
  teacher on every rank. Later batches are outside this check.
- **Student LoRA folding** requires zero LoRA dropout. Packed rotary and
  head-major attention specialize the 16-head, width-64 path. The head-major
  layout starts at length 256. Folding, native tanh GELU and GEMM selection
  can change FP16 rounding. To keep the ordinary projection implementation,
  omit `--gemm-plan auto`. Student evaluation uses the original activation,
  projection and masked attention paths. NPU evaluation sums FP32 per-token
  losses on the CPU in FP64.

## Measurements

These are short synthetic system tests with random token IDs, random initial
weights and length-bucketed input. They measure speed and memory. Model
quality, long-run convergence and CUDA performance remain unverified.

### Four-step comparison on this branch

| Configuration | Mean step time, steps 2–4 | Launch to exit | Peak allocated on rank 0 |
| --- | ---: | ---: | ---: |
| Ascend with full activation checkpointing | 37.265 s | 201.73 s | 33.07 GiB |
| Fast options above | 8.897 s | 95.40 s | 59.34 GiB |

The **4.19×** step speedup compares the full configurations, including the
change in activation checkpointing. An unsplit control without checkpointing
ran out of memory on the first step. Each completed configuration ran once
with the same examples per update. Rank 0 recorded synchronized step times.
The **2.11×** end-to-end measurement includes startup, four updates, final
evaluation on three small synthetic sets and checkpoint writes. It excludes
queue time, input preparation and kernel compilation.

The first-batch teacher check passed. Maximum absolute differences between
the control and fast runs over four logged rank-0 steps were 2.40e-5 for
mean CE and 1.26e-5 for mean KL (rounded up). A separate run paused after
step 1, restarted from `latest.pt`, restored AdamW after the step 2 backward,
and completed step 3 and evaluation.

### Earlier prototype

A separate trainer port with the same optimization choices ran a longer
synthetic replay. Its 10-step wall time went from 442.16 s to 154.33 s
(2.86×). Throughput over steps 2–10 went from 7,678 to 32,660 effective
residues/s. A 32-step fast run sustained 32,724 residues/s over steps 2–32.
With `--remat-gelu`, peak allocation fell from 59.41 to 47.78 GiB and
throughput fell to 32,005 residues/s. These measurements use actual
per-rank residue counts and the time between optimizer updates.

In separate FP16 checks at lengths 323 and 1024, switching from
`short/default` to `heads/auto` changed student logits by 0.0600–0.0658%
in relative L2 norm. Switching only the attention plan gave identical
logits on those inputs. The small difference in training-loop throughput
between the two attention layouts needs more runs to establish a gain.
