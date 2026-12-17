"""v06 Looped Transformer & Online Medium Distillation Lab.

Runs fast, length-bucketed BF16 + SDPA training with online ProGen2-medium teacher
(logits KL + intermediate hidden-state alignment + deep supervision) and exact FP32
validation on val_v01 (2,479 seqs) and v02_conf (2,052 seqs). Supports single-GPU
and multi-GPU torchrun DDP, unified TensorBoard logging, and clean resume.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor/progen/progen2"))

from models.progen.modeling_progen import ProGenForCausalLM
from progen_loop.loop_v2 import ProGenLoopV2, build_pruned_medium_loop, build_svd_rrt_from_medium, patch_fast_sdpa
from progen_loop.loss_board import log_step, open_writer
from progen_loop.metrics import causal_loss_sum, causal_token_metrics

SMALL_PATH = ROOT / "vendor/progen/progen2/checkpoints/progen2-small"
MEDIUM_PATH = ROOT / "assets/checkpoints/progen2-medium"
TOKENIZER_PATH = ROOT / "vendor/progen/progen2/tokenizer.json"
D8_PACKED_DIR = ROOT / "runs/improve-v04/scale/packed"
VAL_V01_DIR = ROOT / "runs/data-audit/trial-5m-seed42/splits"
VAL_V02_DIR = ROOT / "runs/eval-size-v02/confirmation/splits"

# Official reference endpoints (exact FP32 residue NLL)
REF_VAL_V01 = {"small": 2.3255591578189674, "medium": 2.0371067182845692}
REF_VAL_V02 = {"small": 2.515780, "medium": 2.261100}


def gap_recovery(nll, ref):
    return 100.0 * (ref["small"] - nll) / (ref["small"] - ref["medium"])


def load_fasta_tokens(split_dir, split_name, tokenizer):
    fasta = (Path(split_dir) / f"{split_name}.fasta").read_text()
    seqs = []
    for block in fasta.split(">")[1:]:
        _, *lines = block.splitlines()
        seq = "".join(lines).strip()
        if not seq:
            continue
        ids = tokenizer.encode("1" + seq + "2").ids
        seqs.append(torch.tensor(ids, dtype=torch.long))
    return seqs


class PackedDataset:
    """Memory-mapped packed token arrays (ids.npy + offsets.npy)."""

    def __init__(self, packed_dirs):
        self.arrays = []
        self.offsets = []
        self.cum_counts = [0]
        all_lengths = []
        for d in packed_dirs:
            d = Path(d)
            ids = np.load(d / "ids.npy", mmap_mode="r", allow_pickle=False)
            off = np.load(d / "offsets.npy", mmap_mode="r", allow_pickle=False)
            lens = np.diff(off).astype(np.int32)
            self.arrays.append(ids)
            self.offsets.append(off)
            self.cum_counts.append(self.cum_counts[-1] + len(lens))
            all_lengths.append(lens)
        self.lengths = np.concatenate(all_lengths)
        self.total = int(len(self.lengths))

    def __len__(self):
        return self.total

    def get_tensor(self, idx):
        # Binary search shard
        shard = 0
        for s in range(len(self.arrays)):
            if idx < self.cum_counts[s + 1]:
                shard = s
                break
        local = idx - self.cum_counts[shard]
        lo = int(self.offsets[shard][local])
        hi = int(self.offsets[shard][local + 1])
        return torch.from_numpy(np.array(self.arrays[shard][lo:hi], dtype=np.int64))


def bucketed_microbatches(dataset, *, seed, epoch, rank, world_size, tokens_per_microbatch, max_seqs=64):
    """Deterministic length-bucketed microbatch generator with minimal padding waste."""
    rng = np.random.default_rng(seed + epoch * 100003)
    order = rng.permutation(len(dataset))
    # Partition across DDP ranks
    order = order[rank::world_size]
    megabatch_size = 4096
    for start in range(0, len(order), megabatch_size):
        chunk = order[start : start + megabatch_size]
        lens = dataset.lengths[chunk]
        sorted_chunk = chunk[np.argsort(lens)]
        batches = []
        cur = []
        cur_max_len = 0
        for idx in sorted_chunk:
            seq_len = int(dataset.lengths[idx])
            new_max = max(cur_max_len, seq_len)
            if cur and (new_max * (len(cur) + 1) > tokens_per_microbatch or len(cur) >= max_seqs):
                batches.append(cur)
                cur = [int(idx)]
                cur_max_len = seq_len
            else:
                cur.append(int(idx))
                cur_max_len = new_max
        if cur:
            batches.append(cur)
        # Shuffle bucketed microbatches within the megabatch so lengths mix smoothly
        batch_perm = rng.permutation(len(batches))
        for b_idx in batch_perm:
            yield batches[b_idx]


class HiddenProjectors(nn.Module):
    """Training-only linear projectors mapping student loop hidden states to teacher hidden dim."""

    def __init__(self, num_states, student_dim, teacher_dim):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Linear(student_dim, teacher_dim, bias=False) if student_dim != teacher_dim else nn.Identity()
            for _ in range(num_states)
        ])

    def forward(self, student_states, teacher_states, valid_mask):
        """Compute normalized cosine + MSE hidden-state alignment loss on valid tokens."""
        mask = valid_mask.unsqueeze(-1).float()  # [B, L, 1]
        denom = mask.sum().clamp_min(1.0)
        total = torch.zeros((), device=valid_mask.device, dtype=torch.float32)
        for proj, s_h, t_h in zip(self.projs, student_states, teacher_states, strict=True):
            p = proj(s_h).float()
            t = t_h.detach().float()
            p_n = F.layer_norm(p, (p.size(-1),))
            t_n = F.layer_norm(t, (t.size(-1),))
            cos = F.cosine_similarity(p_n, t_n, dim=-1)  # [B, L]
            cos_loss = ((1.0 - cos) * valid_mask.float()).sum() / denom
            mse_loss = (((p_n - t_n) ** 2).mean(dim=-1) * valid_mask.float()).sum() / denom
            total = total + (cos_loss + 0.5 * mse_loss)
        return total / len(student_states)


def choose_teacher_layers(n_teacher_layers, student_raw):
    """Map student loop states (+ final hidden when coda > 0) to exact proportional teacher layers (1-based)."""
    if student_raw.k == 1:
        return [n_teacher_layers], False
    prelude = student_raw.core_layers[0] - 1
    w = student_raw.w
    eff = student_raw.effective_layers()
    coda = student_raw.n_layers - student_raw.core_layers[1]
    if student_raw.loop_style == "local":
        g = student_raw.local_group_size
        n_groups = w // g
        layers = [
            max(1, min(n_teacher_layers, round(n_teacher_layers * (prelude + (gi + 1) * g * student_raw.k) / eff)))
            for gi in range(n_groups)
        ]
    else:
        layers = [
            max(1, min(n_teacher_layers, round(n_teacher_layers * (prelude + (t + 1) * w) / eff)))
            for t in range(student_raw.k)
        ]
    include_final = coda > 0
    if include_final:
        layers.append(n_teacher_layers)
    return layers, include_final


def forward_kl_loss_sum(student_logits, teacher_logits, residue_mask, temperature):
    """Forward KL(p_teacher || p_student) summed over valid residue positions."""
    s = student_logits[:, :-1][residue_mask].float()
    t = teacher_logits[:, :-1][residue_mask].float()
    if temperature == 1.0:
        log_p_s = F.log_softmax(s, dim=-1)
        p_t = F.softmax(t, dim=-1)
        return F.kl_div(log_p_s, p_t, reduction="sum")
    log_p_s = F.log_softmax(s / temperature, dim=-1)
    p_t = F.softmax(t / temperature, dim=-1)
    return F.kl_div(log_p_s, p_t, reduction="sum") * (temperature ** 2)


@torch.inference_mode()
def evaluate_exact_fp32(student_raw, sequences, *, eos_id, device, k_eval=None, batch_size=16):
    """Exact official FP32 evaluation using unmodified ProGenAttention with attention_mask."""
    was_training = student_raw.training
    student_raw.eval()
    patch_fast_sdpa(student_raw.model, enabled=False)
    torch.cuda.synchronize(device)
    t0 = time.monotonic()
    # Ascend has no device FP64 reduction. Keep the same evaluation precision
    # by transferring the per-token losses and masks before accumulation.
    cpu_reduce = torch.device(device).type == "npu"
    totals = torch.zeros(4, dtype=torch.float64, device="cpu" if cpu_reduce else device)
    # Sort by length for faster eval without changing any sum
    ordered = sorted(sequences, key=len)
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        labels = pad_sequence(batch, batch_first=True, padding_value=-100).to(device)
        mask = labels.ne(-100)
        ids = labels.masked_fill(~mask, 0)
        logits = student_raw(ids, k=k_eval, attention_mask=mask, use_cache=False).logits
        m = causal_token_metrics(logits, labels, eos_id=eos_id)
        if cpu_reduce:
            nll = m.token_nll.cpu().double()
            residues = m.residue_mask.cpu()
            totals[0] += (nll * residues).sum()
            totals[1] += residues.sum()
            totals[2] += nll.sum()
            totals[3] += m.eos_mask.cpu().sum()
            continue
        totals[0] += m.residue_loss_sums.sum()
        totals[1] += m.residue_mask.sum()
        totals[2] += m.token_nll.double().sum()
        totals[3] += m.eos_mask.sum()
    torch.cuda.synchronize(device)
    loss_sum, n_res, all_loss, n_seq = totals.cpu().tolist()
    elapsed = time.monotonic() - t0
    patch_fast_sdpa(student_raw.model, enabled=True)
    if was_training:
        student_raw.train()
    nll = loss_sum / n_res
    return {
        "sequences": int(n_seq),
        "residues": int(n_res),
        "residue_nll": nll,
        "residue_ppl": math.exp(nll),
        "loss_with_eos": all_loss / (n_res + n_seq),
        "seconds": elapsed,
    }


def lr_schedule(step, warmup, total, min_ratio=0.05):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_student(args):
    if args.init_mode == "svd_rrt_medium":
        return build_svd_rrt_from_medium(
            ProGenForCausalLM,
            MEDIUM_PATH,
            num_core_layers=args.core_hi - args.core_lo + 1,
            num_loops=args.k,
            prelude_layers=args.core_lo - 1,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            init_strategy=args.rrt_init,
            loop_style=args.loop_style,
        )
    if args.init_mode == "pruned_medium":
        idxs = [int(x) for x in args.medium_layers.split(",")]
        return build_pruned_medium_loop(
            ProGenForCausalLM,
            MEDIUM_PATH,
            layer_indices=idxs,
            core_layers=(args.core_lo, args.core_hi),
            k=args.k,
            loop_style=args.loop_style,
            local_group_size=args.local_group_size,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            extra_only_lora=args.extra_only_lora,
            gate_mode=args.gate_mode,
            alpha_init=args.alpha_init,
            use_beta=not args.no_beta,
            ffn_adapter_dim=args.ffn_adapter_dim,
        )
    base = ProGenForCausalLM.from_pretrained(SMALL_PATH, local_files_only=True)
    lora_layers = None
    if args.lora_all_layers:
        lora_layers = list(range(1, len(base.transformer.h) + 1))
    elif args.lora_layers:
        lora_layers = [int(x) for x in args.lora_layers.split(",")]
    return ProGenLoopV2(
        base,
        core_layers=(args.core_lo, args.core_hi),
        k=args.k,
        loop_style=args.loop_style,
        local_group_size=args.local_group_size,
        lora_layers=lora_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_shared=args.lora_shared,
        extra_only_lora=args.extra_only_lora,
        lora_dropout=args.lora_dropout,
        freeze_backbone=args.freeze_backbone,
        gate_mode=args.gate_mode,
        alpha_init=args.alpha_init,
        beta_init=args.beta_init,
        use_beta=not args.no_beta,
        use_step_emb=not args.no_step_emb,
        depth_ln=not args.no_depth_ln,
        ffn_adapter_dim=args.ffn_adapter_dim,
    )


def sanity_check(args):
    """Fast 20s verification of SDPA parity, KV-cache parity, and SVD-RRT/LoopV2 forward."""
    device = torch.device("cuda")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    eos_id = tokenizer.encode("2").ids[0]
    val_v01 = load_fasta_tokens(VAL_V01_DIR, "validation", tokenizer)[:16]

    student = build_student(args).to(device).eval()
    total_params = sum(p.numel() for p in student.parameters())
    train_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Model built: total_params={total_params:,} trainable={train_params:,} eff_layers={student.effective_layers()}", flush=True)

    # 1. SDPA vs exact attention parity on right-padded batch
    labels = pad_sequence(val_v01[:4], batch_first=True, padding_value=-100).to(device)
    mask = labels.ne(-100)
    ids = labels.masked_fill(~mask, 0)
    with torch.inference_mode():
        patch_fast_sdpa(student.model, False)
        ref = student(ids, attention_mask=mask, use_cache=False).logits
        patch_fast_sdpa(student.model, True)
        fast = student(ids, attention_mask=mask, use_cache=False).logits
    valid_diff = (ref[mask] - fast[mask]).abs().max().item()
    print(f"SDPA vs exact max valid diff (FP32): {valid_diff:.3e}", flush=True)
    assert valid_diff < 1e-3, f"SDPA mismatch: {valid_diff}"

    # 2. KV cache parity
    patch_fast_sdpa(student.model, False)
    seq = val_v01[0][:32].unsqueeze(0).to(device)
    with torch.inference_mode():
        full_logits = student(seq, use_cache=False).logits
        past = student(seq[:, :-1], use_cache=True).past_key_values
        next_logits = student(seq[:, -1:], past_key_values=past, use_cache=True).logits
    kv_diff = (full_logits[:, -1:] - next_logits).abs().max().item()
    print(f"KV-cache parity max diff: {kv_diff:.3e} (cache_layers={len(past)})", flush=True)
    assert kv_diff < 1e-3, f"KV cache mismatch: {kv_diff}"

    # 3. Initial val NLL on 16 seqs
    res = evaluate_exact_fp32(student, val_v01, eos_id=eos_id, device=device)
    print(f"Init 16-seq val NLL={res['residue_nll']:.5f} PPL={res['residue_ppl']:.4f}", flush=True)


def run_train(args):
    # Setup DDP if launched under torchrun
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda")
    is_main = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    run_dir = Path(args.run_dir)
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    eos_id = tokenizer.encode("2").ids[0]
    val_v01 = load_fasta_tokens(VAL_V01_DIR, "validation", tokenizer) if is_main else None
    val_v02 = load_fasta_tokens(VAL_V02_DIR, "test", tokenizer) if is_main else None

    packed_dirs = [Path(p) for p in args.packed_dirs.split(",")]
    dataset = PackedDataset(packed_dirs)
    if is_main:
        print(f"Loaded dataset: {len(dataset):,} sequences, {int(dataset.lengths.sum()):,} total tokens from {packed_dirs}", flush=True)

    # Build student
    student_raw = build_student(args).to(device=device, dtype=torch.float32)
    patch_fast_sdpa(student_raw.model, enabled=True)

    total_params = sum(p.numel() for p in student_raw.parameters())
    train_params = sum(p.numel() for p in student_raw.parameters() if p.requires_grad)

    amp_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    amp_dtype = amp_map[args.amp_dtype]
    use_autocast = amp_dtype != torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    # Load frozen online ProGen2-medium teacher (FP32 weights + autocast for <0.0002 NLL accuracy!)
    teacher = None
    projectors = None
    teacher_layers = []
    include_final_hid = False
    if args.kd_weight > 0 or args.hidden_weight > 0 or args.deep_sup_weight > 0:
        teacher = ProGenForCausalLM.from_pretrained(MEDIUM_PATH, local_files_only=True)
        if args.teacher_fp16 and amp_dtype == torch.float16:
            teacher_dtype = torch.float16
        elif amp_dtype == torch.bfloat16:
            teacher_dtype = torch.bfloat16
        else:
            teacher_dtype = torch.float32
        teacher.to(device=device, dtype=teacher_dtype).eval()
        teacher.requires_grad_(False)
        patch_fast_sdpa(teacher, enabled=True)
        if args.hidden_weight > 0:
            teacher_layers, include_final_hid = choose_teacher_layers(len(teacher.transformer.h), student_raw)
            projectors = HiddenProjectors(len(teacher_layers), student_raw.n_embd, teacher.config.n_embd).to(
                device=device, dtype=torch.float32
            )
            if is_main:
                print(f"Hidden alignment teacher layers: {teacher_layers} (include_final={include_final_hid})", flush=True)

    bb_wd = 0.0 if args.l2sp_weight > 0 else args.weight_decay
    param_groups = student_raw.parameter_groups(
        args.backbone_lr, args.new_lr, weight_decay=args.weight_decay, gate_lr_mult=args.gate_lr_mult
    )
    if args.l2sp_weight > 0:
        for g in param_groups:
            if g.get("group_name") == "bb_decay":
                g["weight_decay"] = 0.0
    l2sp_pairs = []
    if args.l2sp_weight > 0 and not args.freeze_backbone:
        for name, p in student_raw.named_parameters():
            if not p.requires_grad or p.ndim <= 1:
                continue
            is_new = (
                "lora_a" in name
                or "lora_b" in name
                or "ln_1.weights" in name
                or "ln_1.biases" in name
                or ".base_scales." in name
                or name.startswith(("step_emb", "beta", "post_ln", "alpha", "loop_ffn"))
            )
            if not is_new:
                l2sp_pairs.append((p, p.detach().clone().to(dtype=torch.float16)))
        if is_main:
            print(f"Enabled decoupled L2-SP anchor (weight={args.l2sp_weight}) on {len(l2sp_pairs)} backbone tensors", flush=True)
    if projectors is not None:
        proj_params = [p for p in projectors.parameters() if p.requires_grad]
        if proj_params:
            param_groups.append({
                "params": proj_params,
                "lr": args.new_lr,
                "weight_decay": args.weight_decay,
                "group_name": "hidden_proj",
            })

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)
    warmup_steps = max(1, int(args.warmup_fraction * args.max_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_schedule(s, warmup_steps, args.max_steps, min_ratio=args.min_lr_ratio)
    )

    # Optional resume from checkpoint
    if args.init_weights is not None and Path(args.init_weights).is_file():
        init_saved = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        student_raw.load_state_dict(init_saved["student"], strict=True)
        if is_main:
            print(f"Warm-started student weights from {args.init_weights} (src_step={init_saved.get('step')})", flush=True)

    # Optional resume from checkpoint
    start_step = 0
    best_v01_nll = float("inf")
    best_v02_nll = float("inf")
    tokens_seen = 0
    resume_ckpt = None
    if args.resume_from:
        resume_ckpt = Path(args.resume_from)
    elif (run_dir / "latest.pt").is_file() and args.auto_resume:
        resume_ckpt = run_dir / "latest.pt"

    if resume_ckpt is not None and resume_ckpt.is_file():
        saved = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        student_raw.load_state_dict(saved["student"])
        if projectors is not None and saved.get("projectors") is not None:
            projectors.load_state_dict(saved["projectors"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if saved.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(saved["scaler"])
        start_step = int(saved["step"])
        tokens_seen = int(saved.get("tokens_seen", 0))
        best_v01_nll = float(saved.get("best_v01_nll", float("inf")))
        best_v02_nll = float(saved.get("best_v02_nll", float("inf")))
        if is_main:
            print(f"Resumed from {resume_ckpt} at step={start_step} tokens_seen={tokens_seen:,}", flush=True)

    student = DDP(student_raw, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else student_raw
    if projectors is not None and world_size > 1 and any(p.requires_grad for p in projectors.parameters()):
        projectors_mod = DDP(projectors, device_ids=[local_rank])
    else:
        projectors_mod = projectors

    writer = None
    steps_log = None
    tb_run = args.tb_run or f"v06/{run_dir.name}"
    if is_main:
        writer = open_writer(
            run_dir,
            resume_step=start_step if start_step > 0 else None,
            run_name=tb_run,
            flush_every=10,
        )
        print(
            f"START {tb_run} | total_params={total_params:,} trainable={train_params:,} "
            f"eff_layers={student_raw.effective_layers()} world={world_size} | {writer.banner()}",
            flush=True,
        )
        # Rewind steps.jsonl if resuming
        steps_path = run_dir / "steps.jsonl"
        if start_step > 0 and steps_path.is_file():
            kept = []
            for line in steps_path.read_text().splitlines():
                if line.strip() and json.loads(line)["global_step"] <= start_step:
                    kept.append(line)
            steps_path.write_text("\n".join(kept) + ("\n" if kept else ""))
        steps_log = steps_path.open("a", buffering=1)

    def do_eval(step_now, tag_suffix=""):
        if not is_main:
            return None, None
        nonlocal best_v01_nll, best_v02_nll
        r1 = evaluate_exact_fp32(student_raw, val_v01, eos_id=eos_id, device=device)
        r2 = evaluate_exact_fp32(student_raw, val_v02, eos_id=eos_id, device=device)
        g1 = gap_recovery(r1["residue_nll"], REF_VAL_V01)
        g2 = gap_recovery(r2["residue_nll"], REF_VAL_V02)
        writer.add_scalar(f"val/residue_nll{tag_suffix}", r1["residue_nll"], step_now)
        writer.add_scalar(f"val/residue_ppl{tag_suffix}", r1["residue_ppl"], step_now)
        writer.add_scalar(f"val/gap_recovery_pct{tag_suffix}", g1, step_now)
        writer.add_scalar(f"val_v02_conf/residue_nll{tag_suffix}", r2["residue_nll"], step_now)
        writer.add_scalar(f"val_v02_conf/residue_ppl{tag_suffix}", r2["residue_ppl"], step_now)
        writer.add_scalar(f"val_v02_conf/gap_recovery_pct{tag_suffix}", g2, step_now)
        writer.flush()
        row = {
            "step": step_now,
            "tokens_seen": tokens_seen,
            "val_v01": {**r1, "gap_recovery_pct": g1},
            "val_v02_conf": {**r2, "gap_recovery_pct": g2},
            "diagnostics": student_raw.diagnostics(),
        }
        with (run_dir / "validations.jsonl").open("a") as vf:
            vf.write(json.dumps(row) + "\n")
        print(
            f"[EVAL step={step_now:5d} tok={tokens_seen/1e6:6.1f}M] "
            f"val_v01 NLL={r1['residue_nll']:.5f} PPL={r1['residue_ppl']:.3f} ({g1:+6.2f}%) | "
            f"v02_conf NLL={r2['residue_nll']:.5f} PPL={r2['residue_ppl']:.3f} ({g2:+6.2f}%)",
            flush=True,
        )
        is_best = False
        if r1["residue_nll"] < best_v01_nll:
            best_v01_nll = r1["residue_nll"]
            is_best = True
        if r2["residue_nll"] < best_v02_nll:
            best_v02_nll = r2["residue_nll"]
        if args.save_checkpoints and (is_best or step_now == args.max_steps):
            weights_payload = {
                "step": step_now,
                "tokens_seen": tokens_seen,
                "best_v01_nll": best_v01_nll,
                "best_v02_nll": best_v02_nll,
                "config": vars(args),
                "student": {k: v.detach().cpu() for k, v in student_raw.state_dict().items()},
            }
            if is_best:
                torch.save(weights_payload, run_dir / "best.pt")
            if step_now == args.max_steps or (args.save_resume_every > 0 and step_now > 0 and step_now % args.save_resume_every == 0):
                resume_payload = {
                    **weights_payload,
                    "projectors": (
                        {k: v.detach().cpu() for k, v in projectors.state_dict().items()}
                        if projectors is not None
                        else None
                    ),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                }
                torch.save(resume_payload, run_dir / "latest.pt")
        return r1, r2

    # Optional initial step-0 eval (especially informative for SVD-RRT!)
    if args.eval_step0 and start_step == 0:
        do_eval(0)
        if world_size > 1:
            dist.barrier()

    student.train()
    epoch = 0
    batch_iter = bucketed_microbatches(
        dataset,
        seed=args.seed,
        epoch=epoch,
        rank=rank,
        world_size=world_size,
        tokens_per_microbatch=args.tokens_per_microbatch,
        max_seqs=args.max_seqs_per_microbatch,
    )
    # Fast-forward batch iterator on resume
    for _ in range(start_step * args.grad_accum):
        try:
            next(batch_iter)
        except StopIteration:
            epoch += 1
            batch_iter = bucketed_microbatches(
                dataset,
                seed=args.seed,
                epoch=epoch,
                rank=rank,
                world_size=world_size,
                tokens_per_microbatch=args.tokens_per_microbatch,
                max_seqs=args.max_seqs_per_microbatch,
            )
            next(batch_iter)

    t_start_all = time.monotonic()
    for step in range(start_step + 1, args.max_steps + 1):
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        # Accumulate microbatches
        micro_batches = []
        for _ in range(args.grad_accum):
            try:
                idxs = next(batch_iter)
            except StopIteration:
                epoch += 1
                batch_iter = bucketed_microbatches(
                    dataset,
                    seed=args.seed,
                    epoch=epoch,
                    rank=rank,
                    world_size=world_size,
                    tokens_per_microbatch=args.tokens_per_microbatch,
                    max_seqs=args.max_seqs_per_microbatch,
                )
                idxs = next(batch_iter)
            micro_batches.append([dataset.get_tensor(i) for i in idxs])

        total_targets = sum(len(s) - 1 for mb in micro_batches for s in mb)
        total_residues = sum(len(s) - 2 for mb in micro_batches for s in mb)

        ce_sum_acc = 0.0
        kl_sum_acc = 0.0
        hid_loss_acc = 0.0
        ds_loss_acc = 0.0
        obj_acc = 0.0
        n_seqs_step = sum(len(mb) for mb in micro_batches)

        need_states = args.hidden_weight > 0 or (args.deep_sup_weight > 0 and student_raw.k > 1)
        for mb_idx, mb in enumerate(micro_batches):
            labels = pad_sequence(mb, batch_first=True, padding_value=-100).to(device, non_blocking=True)
            valid_mask = labels.ne(-100)
            ids = labels.masked_fill(~valid_mask, 0)
            targets_shift = labels[:, 1:]
            residue_mask = targets_shift.ne(-100) & targets_shift.ne(eos_id)

            teacher_logits = None
            teacher_states = None
            if teacher is not None:
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                    t_out = teacher(
                        ids,
                        use_cache=False,
                        output_hidden_states=(args.hidden_weight > 0),
                    )
                    teacher_logits = t_out.logits
                    if args.hidden_weight > 0:
                        teacher_states = [t_out.hidden_states[layer_idx] for layer_idx in teacher_layers]

            sync_ctx = (
                student.no_sync()
                if (world_size > 1 and mb_idx < len(micro_batches) - 1)
                else torch.enable_grad()
            )
            with sync_ctx:
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                    s_out = student(
                        ids,
                        use_cache=False,
                        return_loop_states=need_states,
                    )
                ce_sum, _ = causal_loss_sum(s_out.logits, labels)
                ce_term = ce_sum / total_targets
                loss = args.ce_weight * ce_term

                if teacher_logits is not None and args.kd_weight > 0:
                    kl_sum = forward_kl_loss_sum(s_out.logits, teacher_logits, residue_mask, args.kd_temp)
                    loss = loss + args.kd_weight * (kl_sum / total_residues)
                    kl_sum_acc += kl_sum.detach().item()

                if projectors_mod is not None and teacher_states is not None and args.hidden_weight > 0:
                    # Match microbatch weight proportionally.
                    # Warm up random student->teacher linear projectors on detached states first
                    # so untrained projectors never corrupt pretrained small representations.
                    mb_frac = float(len(mb)) / float(n_seqs_step)
                    if student_raw.k == 1:
                        s_hid_list = [s_out.final_hidden]
                    else:
                        s_hid_list = list(s_out.loop_states)
                        if include_final_hid:
                            s_hid_list.append(s_out.final_hidden)
                    detach_for_proj = (
                        student_raw.n_embd != teacher.config.n_embd
                        and step <= args.hidden_proj_warmup
                    )
                    if detach_for_proj:
                        s_hid_list = [h.detach() for h in s_hid_list]
                    h_loss = projectors_mod(s_hid_list, teacher_states, valid_mask)
                    loss = loss + args.hidden_weight * mb_frac * h_loss
                    hid_loss_acc += (mb_frac * h_loss.detach().item())

                if teacher_logits is not None and args.deep_sup_weight > 0 and student_raw.k > 1:
                    inter_states = s_out.loop_states[:-1]
                    ds_sum = torch.zeros((), device=device, dtype=torch.float32)
                    for h_inter in inter_states:
                        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                            inter_logits = student_raw.model.lm_head(
                                student_raw.model.transformer.ln_f(h_inter)
                            ).float()
                        ds_sum = ds_sum + forward_kl_loss_sum(
                            inter_logits, teacher_logits, residue_mask, args.kd_temp
                        )
                    ds_term = ds_sum / (len(inter_states) * total_residues)
                    loss = loss + args.deep_sup_weight * ds_term
                    ds_loss_acc += ds_term.detach().item()

                scaler.scale(loss).backward()
                ce_sum_acc += ce_sum.detach().item()
                obj_acc += loss.detach().item()

        all_params = [p for g in param_groups for p in g["params"]]
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(all_params, args.clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if l2sp_pairs:
            bb_lr_now = next((g["lr"] for g in optimizer.param_groups if g.get("group_name") == "bb_decay"), 0.0)
            if bb_lr_now > 0:
                alpha_l2sp = bb_lr_now * args.l2sp_weight
                with torch.no_grad():
                    for p, p0 in l2sp_pairs:
                        p.add_(p0.to(p.dtype) - p, alpha=alpha_l2sp)
        scheduler.step()

        step_secs = time.perf_counter() - t0
        tokens_seen += total_residues * world_size

        if is_main:
            lrs = {g.get("group_name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)}
            rec = {
                "global_step": step,
                "epoch": epoch + 1,
                "sequences": n_seqs_step * world_size,
                "residue_tokens": total_residues * world_size,
                "target_tokens": total_targets,
                "loss_sum": ce_sum_acc,
                "objective_mean": obj_acc,
                "kl_mean": kl_sum_acc / max(total_residues, 1),
                "hidden_loss": hid_loss_acc,
                "deep_sup_loss": ds_loss_acc,
                "learning_rate": lrs.get("new_decay", lrs.get("bb_decay", 0.0)),
                "backbone_lr": lrs.get("bb_decay", 0.0),
                "step_seconds": step_secs,
                "tokens_seen": tokens_seen,
            }
            steps_log.write(json.dumps(rec) + "\n")
            log_step(writer, rec)
            if args.kd_weight > 0:
                writer.add_scalar("train/kl", rec["kl_mean"], step)
            if args.hidden_weight > 0:
                writer.add_scalar("train/hidden_loss", hid_loss_acc, step)
            if args.deep_sup_weight > 0 and student_raw.k > 1:
                writer.add_scalar("train/deep_sup_loss", ds_loss_acc, step)
            if step == 1 or step % 50 == 0:
                for dk, dv in student_raw.diagnostics().items():
                    writer.add_scalar(dk, dv, step)
            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                tok_s = (total_residues * world_size) / max(step_secs, 1e-6)
                diag_str = " ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in list(student_raw.diagnostics().items())[:4])
                print(
                    f"step={step:5d}/{args.max_steps} ce={ce_sum_acc/total_targets:.4f} "
                    f"kl={rec['kl_mean']:.4f} hid={hid_loss_acc:.4f} obj={obj_acc:.4f} "
                    f"tok/s={tok_s:,.0f} {diag_str}",
                    flush=True,
                )

        if step % args.eval_every == 0 or step == args.max_steps:
            if world_size > 1:
                dist.barrier()
            do_eval(step)
            if world_size > 1:
                dist.barrier()

    # Final same-weight k_eval=1 control for looped models
    if is_main:
        k1_eval = None
        if student_raw.k > 1 and args.eval_same_k1:
            r1_k1 = evaluate_exact_fp32(student_raw, val_v01, eos_id=eos_id, device=device, k_eval=1)
            r2_k1 = evaluate_exact_fp32(student_raw, val_v02, eos_id=eos_id, device=device, k_eval=1)
            k1_eval = {
                "val_v01": {**r1_k1, "gap_recovery_pct": gap_recovery(r1_k1["residue_nll"], REF_VAL_V01)},
                "val_v02_conf": {**r2_k1, "gap_recovery_pct": gap_recovery(r2_k1["residue_nll"], REF_VAL_V02)},
            }
            print(
                f"[SAME-WEIGHT k=1] val_v01 NLL={r1_k1['residue_nll']:.5f} ({k1_eval['val_v01']['gap_recovery_pct']:+.2f}%) | "
                f"v02_conf NLL={r2_k1['residue_nll']:.5f} ({k1_eval['val_v02_conf']['gap_recovery_pct']:+.2f}%)",
                flush=True,
            )
        wall = time.monotonic() - t_start_all
        summary = {
            "tb_run": tb_run,
            "total_params": total_params,
            "trainable_params": train_params,
            "effective_layers": student_raw.effective_layers(),
            "steps": args.max_steps,
            "tokens_seen": tokens_seen,
            "wall_seconds": wall,
            "gpu_hours": wall * world_size / 3600.0,
            "best_val_v01_nll": best_v01_nll,
            "best_val_v01_gap_recovery_pct": gap_recovery(best_v01_nll, REF_VAL_V01),
            "best_val_v02_conf_nll": best_v02_nll,
            "best_val_v02_conf_gap_recovery_pct": gap_recovery(best_v02_nll, REF_VAL_V02),
            "same_weight_k1": k1_eval,
            "diagnostics": student_raw.diagnostics(),
            "args": vars(args),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        steps_log.close()
        writer.close()
        print("DONE", tb_run, f"best_v01={best_v01_nll:.5f} ({summary['best_val_v01_gap_recovery_pct']:+.2f}%)",
              f"best_v02={best_v02_nll:.5f} ({summary['best_val_v02_conf_gap_recovery_pct']:+.2f}%)",
              f"gpu_h={summary['gpu_hours']:.3f}", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--tb-run", type=str, default=None)
    p.add_argument("--packed-dirs", type=str, default=str(D8_PACKED_DIR))
    p.add_argument("--init-mode", choices=("small", "svd_rrt_medium", "pruned_medium"), default="small")
    p.add_argument("--medium-layers", type=str, default=None)
    p.add_argument("--rrt-init", choices=("copy_mid", "mean"), default="copy_mid")
    p.add_argument("--loop-style", choices=("cycle", "local"), default="cycle")
    p.add_argument("--local-group-size", type=int, default=2)
    p.add_argument("--core-lo", type=int, default=3)
    p.add_argument("--core-hi", type=int, default=8)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=64.0)
    p.add_argument("--lora-shared", action="store_true")
    p.add_argument("--extra-only-lora", action="store_true")
    p.add_argument("--lora-all-layers", action="store_true")
    p.add_argument("--lora-layers", type=str, default=None)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--gate-mode", choices=("scale", "tanh", "direct", "reslora"), default="reslora")
    p.add_argument("--alpha-init", type=float, default=0.0)
    p.add_argument("--beta-init", type=float, default=0.1)
    p.add_argument("--no-beta", action="store_true")
    p.add_argument("--gate-lr-mult", type=float, default=1.0)
    p.add_argument("--teacher-fp16", action="store_true")
    p.add_argument("--save-resume-every", type=int, default=2000)
    p.add_argument("--no-step-emb", action="store_true")
    p.add_argument("--no-depth-ln", action="store_true")
    p.add_argument("--ffn-adapter-dim", type=int, default=0)
    p.add_argument("--ce-weight", type=float, default=0.1)
    p.add_argument("--kd-weight", type=float, default=0.9)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--hidden-weight", type=float, default=0.0)
    p.add_argument("--hidden-proj-warmup", type=int, default=150)
    p.add_argument("--deep-sup-weight", type=float, default=0.0)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--new-lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--l2sp-weight", type=float, default=0.0)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--warmup-fraction", type=float, default=0.05)
    p.add_argument("--amp-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("--tokens-per-microbatch", type=int, default=8192)
    p.add_argument("--max-seqs-per-microbatch", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=600)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-weights", type=Path, default=None)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--eval-step0", action="store_true")
    p.add_argument("--eval-same-k1", action="store_true")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--sanity-only", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.sanity_only:
        sanity_check(args)
    else:
        run_train(args)
