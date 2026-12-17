# ProGen-Loop (`looplm`)

Looped Transformer + Loop-Embedded Sparse MoE online distillation from `progen2-medium` (764.8M, 27L, `d=1536`) into `progen2-small` (151.1M, 12L, `d=1024`), keeping total parameters strictly `<= 764.8M`.

On strictly MMseqs2-homology-isolated UniRef90 (`<29%` seq-id / `75%` bidirectional cov), the v07 flagship **62-effective-layer Loop + 8-Expert Top-2 MoE** (`s2-B2-w10k6-moe8-5b`, 759.6M total / 382.1M active) already recovers **`+59.18%`** of the `small → medium` residue-NLL gap at 4.0B single-pass tokens (vs `+15.49%` for 5.0B `k=1` single-pass distillation).

---

## Repo Layout (Focus Areas for Infra / Speed Optimization)

```text
progen_loop/
  loop_v3.py          # [HOT PATH] ProGenLoopV3, HybridDepthLoRALinear, SparseMoESwiGLUAdapter, WidthExpand
  loop_v2.py          # [HOT PATH] Fast SDPA attention patch (patch_fast_sdpa) & v06 ProGenLoopV2
  metrics.py          # Causal CE / exact FP32 residue NLL metrics
  loss_board.py       # Unified TensorBoard logger with safe resume deduplication
scripts/
  v07_loop_lab.py     # [HOT PATH] Main DDP online distillation trainer (FP16 + GradScaler)
  v06_loop_lab.py     # PackedDataset, bucketed_microbatches, exact FP32 eval helpers
  v07_final_eval.py   # Exact FP32 blind eval, paired cluster Bootstrap, KV-cache latency/VRAM bench
  build_v07_corpus.py # CPU /dev/shm parallel MMseqs2 bidirectional isolation + uint8 packed shard builder
tests/
  test_loop_v3.py     # Unit tests (Step-0 parity, SDPA parity, KV-cache parity, MoE DDP safety, resume)
vendor/progen/progen2/
  models/progen/      # Vendored ProGen2 model code (weights excluded via .gitignore)
  tokenizer.json      # 32-token amino-acid tokenizer
configs/
  requirements-env.txt
```

---

For dense v07 FP16 training on Ascend 910_93, see the [optional Ascend setup, kernel tests and benchmarks](docs/v07-ascend.md). CUDA remains the default.

## Current Training Speed Baseline (4× NVIDIA A800 80GB PCIe/SXM, PyTorch 2.6 + CUDA 12.6)

| Run | Architecture | Total / Active Params | Effective Depth | Global Batch | Peak VRAM/GPU | Throughput (4× A800) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `s2-k1-5b` | 12L `k=1` baseline | 151.1M / 151.1M | 12L | ~285k res | 16.5 GiB | ~58k tok/s (2 GPUs) |
| **`s2-B2-w10k6-moe8-5b`** | `L2-L11` × `k=6`, `r=128`, 8×Top-2 MoE (`mid=4096`, 1/pass) | **759.6M / 382.1M** | **62L** | ~285k res | **26.1 GiB** | **~25.9k tok/s** |
| **`s2-B4-w10k8-moe8-5b`** | `L2-L11` × `k=8`, `r=96`, 8×Top-2 MoE (`mid=2816`, 1/pass) | **746.1M / 382.7M** | **82L** | ~285k res | **27.3 GiB** | **~20.1k tok/s** |

*(Target for Stage 3 is 12B–15B single-pass tokens across 14 pre-built packed shards, so speeding up `s2-B2` / `s2-B4` directly saves days of GPU wall-clock time.)*

---

## Top Infra Speedup Opportunities (Exact Code Pointers)

1. **Eliminate MoE Python loop + GPU→CPU syncs (`progen_loop/loop_v3.py:244-277` & `595-598`)**
   - `SparseMoESwiGLUAdapter.forward` currently loops `for e_idx, expert in enumerate(self.experts)` calling `torch.where(top_idx == e_idx)` (`nonzero` host-device sync) + 8 separate small GEMMs + `index_add_`.
   - `ProGenLoopV3.forward` lines `595-598` call `.item()` 3 times per MoE pass (15–21 extra CUDA syncs per microbatch).
   - **High-ROI fix**: Sort/permute tokens by expert id (`argsort` + `bincount`), stack expert weights `[E, 2*mid, D]` and `[E, D, mid]`, dispatch via PyTorch 2.6 `torch._grouped_mm` / Triton / MegaBlocks / ScatterMoE, and defer MoE diagnostic `.item()` calls strictly to logging steps (`step % 50 == 0`).
2. **Switch FP16 + `GradScaler` → Native BF16 + `torch.compile` (`scripts/v07_loop_lab.py`)**
   - Training currently runs FP16 autocast with `GradScaler` and zero `torch.compile`.
   - On A800, BF16 removes `GradScaler` overflow checks / unscale syncs and pairs cleanly with `torch.compile` (especially effective because `L2–L11` weights are reused 6–8× per forward, and `HybridDepthLoRALinear` + RoPE + `LayerNorm` + SwiGLU suffer heavy Python kernel-launch overhead).
3. **Unpadded Varlen Attention (`progen_loop/loop_v2.py` + `scripts/v07_loop_lab.py:546`)**
   - Currently pads variable-length protein sequences (`pad_sequence`) and runs dense causal SDPA (`patch_fast_sdpa`).
   - Packing sequences into flat 1D `[total_tokens]` with `cu_seqlens` + FlashAttention-2 `flash_attn_varlen_func` (or PyTorch 2.6 `FlexAttention` block-diagonal causal mask) eliminates padding FLOPs and enables larger microbatches.
4. **Selective Activation Checkpointing (`progen_loop/loop_v3.py:554-564`)**
   - `--grad-checkpoint` currently checkpoints **every single block** across all 60–80 loop steps, using only **26–27 GiB / 80 GiB** per A800.
   - Checkpointing every 2–4 blocks (or only at pass boundaries, or turning it off when GPUs are dedicated) trades unused VRAM for ~25–30% faster backward passes immediately.
5. **Online Teacher (`progen2-medium`, 27L) Acceleration (`scripts/v07_loop_lab.py:561-571`)**
   - The frozen teacher runs synchronously in eager FP16 before every student microbatch forward.
   - Compiling the frozen teacher in BF16 (or overlapping teacher forward / prefetching microbatches) cuts teacher wall time substantially. Note vocab size is only **32**, so the `[B, T, 32]` KL divergence itself is tiny.
6. **Fused LoRA / Residual & ContextVar Overhead (`progen_loop/loop_v3.py:172-193`)**
   - `HybridDepthLoRALinear.forward` reads Python `ContextVar` (`_loop_step_v3`, `_lora_enabled_v3`) on every QKV/Out/FFN projection (`4 × 10 × 8 = 320` calls/microbatch). Passing `step` explicitly or specializing per-pass under `torch.compile` avoids graph breaks and Python dispatch overhead.

---

## Quick Verification & Benchmark Commands

### 1. Unit Tests (CPU or single GPU, ~10s)
```bash
pytest -q tests/test_loop_v3.py
```

### 2. 20-Step Throughput Benchmark (`s2-B2` 62L MoE-8, 4× A800)
*(Requires local `progen2-small` / `progen2-medium` checkpoints and packed `.npy` shards; paths are configurable via `scripts/v06_loop_lab.py` constants or symlinks under `vendor/progen/progen2/checkpoints/` and `runs/`.)*

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29799 \
  scripts/v07_loop_lab.py \
  --run-dir runs/v07/bench-B2-20step \
  --tb-run v07/bench-B2-20step \
  --packed-dirs runs/v06/corpus_4m/packed \
  --core-lo 2 --core-hi 11 --k 6 --lora-rank 128 --lora-alpha 128 \
  --moe-num-experts 8 --moe-top-k 2 --moe-mid-dim 4096 --moe-per-pass 1 \
  --grad-checkpoint \
  --backbone-lr 3.5e-5 --new-lr 3.5e-4 --weight-decay 0.03 --warmup-fraction 0.03 \
  --tokens-per-microbatch 12288 --grad-accum 6 \
  --max-steps 20 --eval-every 999 --log-every 1
```

---

## Numerical & Evaluation Invariants to Preserve

Any infra speedup PR should keep these invariants intact:
1. **Exact FP32 evaluation parity**: `evaluate_exact_fp32` (`scripts/v06_loop_lab.py`) must remain exact IEEE FP32 (`residue_nll` excluding BOS/EOS/PAD) and match existing checkpoints to `< 1e-4`.
2. **Step-0 exact identity**: At initialization, `ProGenLoopV3` matches `progen2-small` (`< 1e-4` true FP32 max abs diff) — verified by `tests/test_loop_v3.py`.
3. **Checkpoint compatibility**: `state_dict` keys for `student` (especially `loop_moe.*.experts.*` or conversion helper) should remain loadable from/to existing `s2-B2` / `s2-B4` `.pt` checkpoints for Stage 3 continuation.
4. **DDP zero-token expert safety**: If an expert receives 0 tokens on a rank/microbatch, gradients must still stay valid for DDP (`find_unused_parameters=False`).
5. **Parameter ceiling**: Total model parameters strictly `<= 764,803,616` (`progen2-medium`).
