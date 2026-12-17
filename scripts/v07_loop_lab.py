#!/usr/bin/env python3
"""v07 Looped Transformer & Online Medium Distillation Lab.

Strictly inherits v06 precision, isolation, exact FP32 evaluation, and unified TensorBoard logging
while adding:
- ProGenLoopV3 (Dense Scaling, Loop-Embedded Sparse MoE, LoopEntryBridge + HyperConn + Hybrid LoRA,
  Step-0 function-preserving Width-Expanded small d=1024->1536, warm-start/upcycling from v06).
- Activation checkpointing (`--grad-checkpoint`) for low-VRAM co-scheduling on shared A800 GPUs.
- Focused multi-objective distillation (Focal-KL, multi-depth hidden alignment, intermediate deep sup,
  DDP-safe random-depth training for inference extrapolation).
- Dual early-stopping protection (training KL divergence + `v07_dev_unseen_2k` validation uptick).
- Hard parameter ceiling guard (`--max-params 764803616`, strictly <= progen2-medium).
"""
from __future__ import annotations

import argparse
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
from progen_loop.loop_v2 import patch_fast_sdpa
from progen_loop.v07_fusion import configure, check_and_configure_teacher
from progen_loop.loop_v3 import (
    ProGenLoopV3,
    build_width_expanded_small_loop,
    warm_start_v3_from_v2,
)
from progen_loop.loss_board import log_step, open_writer
from progen_loop.metrics import causal_loss_sum, causal_token_metrics
from scripts.v06_loop_lab import (
    HiddenProjectors,
    MEDIUM_PATH,
    PackedDataset,
    REF_VAL_V01,
    REF_VAL_V02,
    SMALL_PATH,
    TOKENIZER_PATH,
    VAL_V01_DIR,
    VAL_V02_DIR,
    bucketed_microbatches,
    evaluate_exact_fp32,
    gap_recovery,
    load_fasta_tokens,
    lr_schedule,
)

DEV_UNSEEN_FASTA = ROOT / "runs/v07/eval_v07_dev_unseen_2k.fasta"
DEV_UNSEEN_EP_JSON = ROOT / "runs/v07/dev_unseen_2k/endpoints.json"
MEDIUM_PARAM_CAP = 764_803_616


def load_fasta_file_tokens(path: Path, tokenizer: Tokenizer) -> list[torch.Tensor]:
    seqs = []
    for block in path.read_text().split(">")[1:]:
        _, *lines = block.splitlines()
        seq = "".join(lines).strip()
        if not seq:
            continue
        seqs.append(torch.tensor(tokenizer.encode("1" + seq + "2").ids, dtype=torch.long))
    return seqs


def forward_kl_loss_sum(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    residue_mask: torch.Tensor,
    temperature: float,
    focal_gamma: float = 0.0,
) -> torch.Tensor:
    """Forward KL(p_teacher || p_student) summed over valid residue positions, with optional focal weighting."""
    s = student_logits[:, :-1][residue_mask].float()
    t = teacher_logits[:, :-1][residue_mask].float()
    if temperature == 1.0:
        log_p_s = F.log_softmax(s, dim=-1)
        p_t = F.softmax(t, dim=-1)
        kl_per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
        scale = 1.0
    else:
        log_p_s = F.log_softmax(s / temperature, dim=-1)
        p_t = F.softmax(t / temperature, dim=-1)
        kl_per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
        scale = temperature ** 2

    if focal_gamma > 0.0 and kl_per_tok.numel() > 0:
        with torch.no_grad():
            w = (1.0 + kl_per_tok.detach().clamp(0.0, 10.0)).pow(focal_gamma)
            w = w / w.mean().clamp_min(1e-6)
        return (kl_per_tok * w).sum() * scale
    return kl_per_tok.sum() * scale


def choose_teacher_layers_v3(n_teacher_layers: int, student_raw: ProGenLoopV3) -> tuple[list[int], bool]:
    if student_raw.k == 1:
        return [n_teacher_layers], False
    prelude = student_raw.core_layers[0] - 1
    w = student_raw.w
    eff = student_raw.effective_layers()
    coda = student_raw.n_layers - student_raw.core_layers[1]
    layers = [
        max(1, min(n_teacher_layers, round(n_teacher_layers * (prelude + (t + 1) * w) / eff)))
        for t in range(student_raw.k)
    ]
    include_final = coda > 0
    if include_final:
        layers.append(n_teacher_layers)
    return layers, include_final


def build_student_v3(args) -> ProGenLoopV3:
    lora_layers = None
    if args.lora_all_layers:
        lora_layers = list(range(1, 13))
    elif args.lora_layers:
        lora_layers = [int(x) for x in args.lora_layers.split(",")]

    loop_kw = dict(
        core_layers=(args.core_lo, args.core_hi),
        k=args.k,
        lora_layers=lora_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        shared_lora_rank=args.shared_lora_rank,
        shared_lora_alpha=args.shared_lora_alpha,
        lora_shared=args.lora_shared,
        extra_only_lora=args.extra_only_lora,
        lora_dropout=args.lora_dropout,
        freeze_backbone=args.freeze_backbone,
        gate_mode=args.gate_mode,
        alpha_init=args.alpha_init,
        use_step_emb=not args.no_step_emb,
        depth_ln=not args.no_depth_ln,
        ffn_adapter_dim=args.ffn_adapter_dim,
        ffn_adapters_per_pass=args.ffn_adapters_per_pass,
        moe_num_experts=args.moe_num_experts,
        moe_top_k=args.moe_top_k,
        moe_mid_dim=args.moe_mid_dim,
        moe_per_pass=args.moe_per_pass,
        bridge_rank=args.bridge_rank,
        bridge_shared=not args.bridge_per_step,
        use_hyper_conn=args.use_hyper_conn,
        grad_checkpoint=args.grad_checkpoint,
        checkpoint_keep_last=getattr(args, "checkpoint_keep_last", 0),
        train_fused_gelu=getattr(args, "train_fused_gelu", False),
    )
    if args.init_mode == "width_expand_small":
        return build_width_expanded_small_loop(
            ProGenForCausalLM,
            SMALL_PATH,
            target_embd=args.target_embd,
            target_heads=args.target_heads,
            **loop_kw,
        )
    base = ProGenForCausalLM.from_pretrained(SMALL_PATH, local_files_only=True)
    return ProGenLoopV3(base, **loop_kw)


def split_batch(indices, parts):
    """Preserve the sampler order and never emit an empty slice."""
    n = len(indices)
    parts = min(n, parts)
    for j in range(parts):
        yield indices[j * n // parts:(j + 1) * n // parts]


def run_train(args):
    if args.ascend:
        from progen_loop.ascend import SafeNPUGradScaler, enable_ascend

        enable_ascend()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device_type = "npu" if args.ascend else "cuda"
    if world_size > 1:
        dist.init_process_group(backend="hccl" if args.ascend else "nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(device_type, local_rank)
    else:
        device = torch.device(device_type)
    is_main = rank == 0

    if not args.ascend:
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
    val_dev = (
        load_fasta_file_tokens(DEV_UNSEEN_FASTA, tokenizer)
        if (is_main and DEV_UNSEEN_FASTA.is_file())
        else None
    )
    ref_dev = None
    if is_main and DEV_UNSEEN_EP_JSON.is_file():
        ep = json.loads(DEV_UNSEEN_EP_JSON.read_text())
        ref_dev = {"small": ep["progen2-small"]["residue_nll"], "medium": ep["progen2-medium"]["residue_nll"]}

    packed_dirs = [Path(p.strip()) for p in args.packed_dirs.split(",") if p.strip()]
    dataset = PackedDataset(packed_dirs)
    if is_main:
        print(
            f"Loaded v07 dataset: {len(dataset):,} sequences, {int(dataset.lengths.sum()):,} total tokens "
            f"from {len(packed_dirs)} shards",
            flush=True,
        )

    student_raw = build_student_v3(args).to(device=device, dtype=torch.float32)
    if args.ascend or args.fold_lora:
        configure(
            student_raw, rope=args.train_npu_rope, fold=args.fold_lora,
            swiglu=args.train_npu_swiglu, share_ln_cast=args.share_ln_cast,
            packed_rotary=args.packed_rotary, attention_plan=args.attention_plan,
            remat_gelu=args.remat_gelu, gemm_plan=args.gemm_plan,
        )
    pcounts = student_raw.parameter_counts()
    if args.max_params > 0 and pcounts["total_params"] > args.max_params:
        raise ValueError(
            f"Model total_params={pcounts['total_params']:,} exceeds strict ceiling {args.max_params:,}!"
        )

    # Mandatory Step-0 parity verification for width-expanded small before training (disable TF32 for true FP32 check)
    if args.init_mode == "width_expand_small" and is_main and not args.resume_from:
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cn = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        ref_small = ProGenForCausalLM.from_pretrained(SMALL_PATH, local_files_only=True).to(device).eval()
        sample_seq = val_v01[0][:32].unsqueeze(0).to(device)
        student_raw.eval()
        with torch.inference_mode():
            patch_fast_sdpa(student_raw.model, False)
            diff0 = (ref_small(sample_seq, use_cache=False).logits - student_raw(sample_seq, use_cache=False).logits).abs().max().item()
        student_raw.train()
        del ref_small
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cn
        print(f"[STEP-0 PARITY] width_expand_small vs progen2-small true_fp32_max_abs_diff={diff0:.3e}", flush=True)
        assert diff0 < 2e-4, f"Step-0 width expansion parity failed: {diff0}"

    if args.warm_start_v2 is not None and Path(args.warm_start_v2).is_file():
        ws = torch.load(args.warm_start_v2, map_location="cpu", weights_only=False)
        ws_stats = warm_start_v3_from_v2(ws["student"], student_raw, upcycle_moe_noise=args.upcycle_moe_noise)
        if is_main:
            print(f"[WARM-START] From {args.warm_start_v2}: {ws_stats}", flush=True)

    patch_fast_sdpa(student_raw.model, enabled=True)

    amp_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    amp_dtype = amp_map[args.amp_dtype]
    use_autocast = amp_dtype != torch.float32
    if args.ascend:
        scaler = SafeNPUGradScaler(enabled=(amp_dtype == torch.float16))
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    # Load frozen online ProGen2-medium teacher
    teacher = None
    check_teacher = args.teacher_table
    projectors = None
    teacher_layers: list[int] = []
    include_final_hid = False
    if args.kd_weight > 0 or args.hidden_weight > 0 or args.deep_sup_weight > 0:
        teacher = ProGenForCausalLM.from_pretrained(MEDIUM_PATH, local_files_only=True)
        teacher_dtype = torch.float16 if (args.teacher_fp16 and amp_dtype == torch.float16) else (
            torch.bfloat16 if amp_dtype == torch.bfloat16 else torch.float32
        )
        teacher.to(device=device, dtype=teacher_dtype).eval()
        teacher.requires_grad_(False)
        patch_fast_sdpa(teacher, enabled=True)
        if args.hidden_weight > 0:
            teacher_layers, include_final_hid = choose_teacher_layers_v3(len(teacher.transformer.h), student_raw)
            projectors = HiddenProjectors(len(teacher_layers), student_raw.n_embd, teacher.config.n_embd).to(
                device=device, dtype=torch.float32
            )
            if is_main:
                print(f"Hidden alignment teacher layers: {teacher_layers} (include_final={include_final_hid})", flush=True)

    param_groups = student_raw.parameter_groups(
        args.backbone_lr, args.new_lr, weight_decay=args.weight_decay, gate_lr_mult=args.gate_lr_mult
    )
    if projectors is not None:
        proj_params = [p for p in projectors.parameters() if p.requires_grad]
        if proj_params:
            param_groups.append({
                "params": proj_params,
                "lr": args.new_lr,
                "weight_decay": args.weight_decay,
                "group_name": "hidden_proj",
            })

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.95),
        eps=1e-8,
        foreach=(False if args.ascend else None),
    )
    warmup_steps = max(1, int(args.warmup_fraction * args.max_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_schedule(s, warmup_steps, args.max_steps, min_ratio=args.min_lr_ratio)
    )

    start_step = 0
    best_v01_nll = float("inf")
    best_v02_nll = float("inf")
    best_dev_nll = float("inf")
    tokens_seen = 0
    pending_optimizer = None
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
        # On the first no_sync accumulation after restart, gradients do
        # not yet alias DDP's buckets. Avoid overlapping the Adam moments
        # with that transient allocation and the full forward activations.
        if args.ascend and world_size > 1 and args.bucket_grad and int(saved["step"]) < args.max_steps:
            pending_optimizer = saved.pop("optimizer")
        else:
            optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if saved.get("scaler") is not None and scaler.is_enabled():
            scaler.load_state_dict(saved["scaler"])
        start_step = int(saved["step"])
        tokens_seen = int(saved.get("tokens_seen", 0))
        best_v01_nll = float(saved.get("best_v01_nll", float("inf")))
        best_v02_nll = float(saved.get("best_v02_nll", float("inf")))
        best_dev_nll = float(saved.get("best_dev_nll", float("inf")))
        if is_main:
            print(f"Resumed from {resume_ckpt} at step={start_step} tokens_seen={tokens_seen:,}", flush=True)
        del saved

    use_bucket_views = args.bucket_grad and world_size > 1
    student = student_raw
    if world_size > 1:
        student = DDP(
            student_raw, device_ids=[local_rank], find_unused_parameters=False,
            gradient_as_bucket_view=use_bucket_views,
        )
    if projectors is not None and world_size > 1 and any(p.requires_grad for p in projectors.parameters()):
        projectors_mod = DDP(projectors, device_ids=[local_rank])
    else:
        projectors_mod = projectors

    writer = None
    steps_log = None
    tb_run = args.tb_run or f"v07/{run_dir.name}"
    if is_main:
        writer = open_writer(
            run_dir,
            resume_step=start_step if start_step > 0 else None,
            run_name=tb_run,
            flush_every=10,
        )
        print(
            f"START {tb_run} | total={pcounts['total_params']/1e6:.2f}M active={pcounts['active_params']/1e6:.2f}M "
            f"effL={student_raw.effective_layers()} world={world_size} | {writer.banner()}",
            flush=True,
        )
        if args.ascend:
            print(
                f"Ascend training with {args.attention_plan=} {args.gemm_plan=} {args.teacher_table=} "
                f"{args.bucket_grad=} {args.split_microbatches=} {args.remat_gelu=}", flush=True,
            )
        steps_path = run_dir / "steps.jsonl"
        if start_step > 0 and steps_path.is_file():
            kept = []
            for line in steps_path.read_text().splitlines():
                if line.strip() and json.loads(line)["global_step"] <= start_step:
                    kept.append(line)
            steps_path.write_text("\n".join(kept) + ("\n" if kept else ""))
        steps_log = steps_path.open("a", buffering=1)

    bad_eval_streak = 0
    early_stop_reason = None

    def save_ckpt(path: Path, step_now: int, include_opt: bool = False):
        payload = {
            "step": step_now,
            "tokens_seen": tokens_seen,
            "best_v01_nll": best_v01_nll,
            "best_v02_nll": best_v02_nll,
            "best_dev_nll": best_dev_nll,
            "config": vars(args),
            "student": {k: v.detach().cpu() for k, v in student_raw.state_dict().items()},
        }
        if include_opt:
            payload.update({
                "projectors": (
                    {k: v.detach().cpu() for k, v in projectors.state_dict().items()}
                    if projectors is not None
                    else None
                ),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            })
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def do_eval(step_now: int) -> bool:
        """Run exact FP32 eval on val_v01, v02_conf, and v07_dev_unseen_2k. Returns True if early-stop triggers."""
        nonlocal best_v01_nll, best_v02_nll, best_dev_nll, bad_eval_streak, early_stop_reason
        if not is_main:
            return False

        r1 = evaluate_exact_fp32(student_raw, val_v01, eos_id=eos_id, device=device)
        r2 = evaluate_exact_fp32(student_raw, val_v02, eos_id=eos_id, device=device)
        g1 = gap_recovery(r1["residue_nll"], REF_VAL_V01)
        g2 = gap_recovery(r2["residue_nll"], REF_VAL_V02)
        writer.add_scalar("val/residue_nll", r1["residue_nll"], step_now)
        writer.add_scalar("val/residue_ppl", r1["residue_ppl"], step_now)
        writer.add_scalar("val/gap_recovery_pct", g1, step_now)
        writer.add_scalar("val_v02_conf/residue_nll", r2["residue_nll"], step_now)
        writer.add_scalar("val_v02_conf/residue_ppl", r2["residue_ppl"], step_now)
        writer.add_scalar("val_v02_conf/gap_recovery_pct", g2, step_now)

        row = {
            "step": step_now,
            "tokens_seen": tokens_seen,
            "val_v01": {**r1, "gap_recovery_pct": g1},
            "val_v02_conf": {**r2, "gap_recovery_pct": g2},
            "diagnostics": student_raw.diagnostics(),
        }
        dev_str = ""
        is_best_dev = False
        if val_dev is not None:
            r3 = evaluate_exact_fp32(student_raw, val_dev, eos_id=eos_id, device=device)
            g3 = gap_recovery(r3["residue_nll"], ref_dev) if ref_dev is not None else 0.0
            writer.add_scalar("val_dev_unseen/residue_nll", r3["residue_nll"], step_now)
            writer.add_scalar("val_dev_unseen/residue_ppl", r3["residue_ppl"], step_now)
            if ref_dev is not None:
                writer.add_scalar("val_dev_unseen/gap_recovery_pct", g3, step_now)
            row["val_dev_unseen"] = {**r3, "gap_recovery_pct": g3}
            dev_str = f" | dev_unseen NLL={r3['residue_nll']:.5f} PPL={r3['residue_ppl']:.3f} ({g3:+6.2f}%)"

            if r3["residue_nll"] < best_dev_nll:
                best_dev_nll = r3["residue_nll"]
                is_best_dev = True
                bad_eval_streak = 0
            elif step_now > warmup_steps and args.early_stop_patience > 0:
                delta_dev = r3["residue_nll"] - best_dev_nll
                delta_v02 = r2["residue_nll"] - best_v02_nll
                if (delta_dev >= args.early_stop_min_delta and delta_v02 >= 0.0005) or (
                    delta_dev >= 2.0 * args.early_stop_min_delta
                ):
                    bad_eval_streak += 1
                else:
                    bad_eval_streak = 0

        writer.flush()
        with (run_dir / "validations.jsonl").open("a") as vf:
            vf.write(json.dumps(row) + "\n")
        print(
            f"[EVAL step={step_now:5d} tok={tokens_seen/1e6:7.1f}M] "
            f"val_v01={r1['residue_nll']:.5f} ({g1:+6.2f}%) | "
            f"v02_conf={r2['residue_nll']:.5f} ({g2:+6.2f}%){dev_str}",
            flush=True,
        )

        is_best_v01 = False
        if r1["residue_nll"] < best_v01_nll:
            best_v01_nll = r1["residue_nll"]
            is_best_v01 = True
        if r2["residue_nll"] < best_v02_nll:
            best_v02_nll = r2["residue_nll"]

        if args.save_checkpoints:
            if is_best_dev:
                save_ckpt(run_dir / "best_dev_unseen.pt", step_now, include_opt=False)
            if is_best_v01:
                save_ckpt(run_dir / "best.pt", step_now, include_opt=False)
            if args.save_milestones_every > 0 and step_now > 0 and step_now % args.save_milestones_every == 0:
                save_ckpt(run_dir / f"step_{step_now:06d}.pt", step_now, include_opt=False)
            if step_now == args.max_steps or (
                args.save_resume_every > 0 and step_now > 0 and step_now % args.save_resume_every == 0
            ):
                save_ckpt(run_dir / "latest.pt", step_now, include_opt=True)

        if args.early_stop_patience > 0 and bad_eval_streak >= args.early_stop_patience:
            early_stop_reason = (
                f"validation_uptick: dev_unseen rose above best={best_dev_nll:.5f} "
                f"for {bad_eval_streak} consecutive evals"
            )
            print(f"[EARLY-STOP] step={step_now} {early_stop_reason}", flush=True)
            if args.save_checkpoints:
                save_ckpt(run_dir / "latest.pt", step_now, include_opt=True)
            return True
        return False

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
    kl_ema = None
    best_kl_ema = float("inf")
    train_uptick_streak = 0
    final_step = start_step
    paused_cleanly = False

    for step in range(start_step + 1, args.max_steps + 1):
        final_step = step
        t0 = time.perf_counter()
        # Keep DDP gradient views attached during no_sync accumulation.
        optimizer.zero_grad(set_to_none=not use_bucket_views)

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
            # Split after sampling so resume offsets and the sequences used in
            # each update remain unchanged. Only the final slice synchronizes.
            for part in split_batch(idxs, args.split_microbatches):
                micro_batches.append([dataset.get_tensor(i) for i in part])

        total_targets = sum(len(s) - 1 for mb in micro_batches for s in mb)
        total_residues = sum(len(s) - 2 for mb in micro_batches for s in mb)

        ce_sum_acc = 0.0
        kl_sum_acc = 0.0
        hid_loss_acc = 0.0
        ds_loss_acc = 0.0
        moe_aux_acc = 0.0
        obj_acc = 0.0
        n_seqs_step = sum(len(mb) for mb in micro_batches)

        need_states = args.hidden_weight > 0 or (args.deep_sup_weight > 0 and student_raw.k > 1)
        for mb_idx, mb in enumerate(micro_batches):
            labels = pad_sequence(mb, batch_first=True, padding_value=-100).to(device, non_blocking=True)
            valid_mask = labels.ne(-100)
            ids = labels.masked_fill(~valid_mask, 0)
            targets_shift = labels[:, 1:]
            residue_mask = targets_shift.ne(-100) & targets_shift.ne(eos_id)

            # DDP-safe random depth sampling: last microbatch ALWAYS runs full k=student_raw.k
            # so every parameter receives gradients on every optimizer step!
            k_mb = None
            if args.random_k_min > 0 and args.random_k_min < student_raw.k and mb_idx < len(micro_batches) - 1:
                step_rng = random.Random(args.seed * 1_000_003 + step * 97 + mb_idx)
                k_mb = step_rng.randint(args.random_k_min, student_raw.k)

            teacher_logits = None
            teacher_states = None
            if teacher is not None:
                with torch.inference_mode(), torch.autocast("cuda", dtype=amp_dtype, enabled=use_autocast):
                    if check_teacher:
                        enabled = check_and_configure_teacher(teacher, ids, layers=teacher_layers)
                        check_teacher = False
                        if is_main:
                            if enabled:
                                print("FP16 teacher first-batch parity passed", flush=True)
                            else:
                                print("Teacher mismatch, keeping original FP16 teacher on all ranks", flush=True)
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
                        k=k_mb,
                        use_cache=False,
                        return_loop_states=need_states,
                    )
                ce_sum, _ = causal_loss_sum(s_out.logits, labels)
                loss = args.ce_weight * (ce_sum / total_targets)

                if teacher_logits is not None and args.kd_weight > 0:
                    kl_sum = forward_kl_loss_sum(
                        s_out.logits,
                        teacher_logits,
                        residue_mask,
                        args.kd_temp,
                        focal_gamma=args.kl_focal_gamma,
                    )
                    loss = loss + args.kd_weight * (kl_sum / total_residues)
                    kl_sum_acc += kl_sum.detach().item()

                if s_out.moe_aux_loss is not None:
                    mb_frac = float(len(mb)) / float(n_seqs_step)
                    aux_term = args.moe_aux_weight * s_out.moe_aux_loss + args.moe_z_weight * s_out.moe_z_loss
                    loss = loss + mb_frac * aux_term
                    moe_aux_acc += mb_frac * float(s_out.moe_aux_loss.detach().item())

                if (
                    projectors_mod is not None
                    and teacher_states is not None
                    and args.hidden_weight > 0
                    and k_mb is None
                ):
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
                    hid_loss_acc += mb_frac * h_loss.detach().item()

                if teacher_logits is not None and args.deep_sup_weight > 0 and len(getattr(s_out, "loop_states", [])) > 1:
                    # Supervise intermediate extra loop passes t >= 1 (skip t=0 untouched base pass)
                    inter_states = s_out.loop_states[1:-1] if len(s_out.loop_states) > 2 else s_out.loop_states[:-1]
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
        if pending_optimizer is not None:
            # Restore param group LRs and moments before any optimizer work.
            optimizer.load_state_dict(pending_optimizer)
            pending_optimizer = None
            if is_main:
                print(f"Restored optimizer after backward at step={step}", flush=True)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            all_params,
            args.clip_norm,
            foreach=(False if args.ascend else None),
        )
        scaler.step(optimizer)
        if args.ascend and is_main and scaler.found_inf:
            print(f"Skipping nonfinite optimizer update at step={step}", flush=True)
        scaler.update()
        scheduler.step()

        if args.ascend:
            # Include the device-side optimizer work in the recorded step time.
            torch.npu.synchronize()
        step_secs = time.perf_counter() - t0
        tokens_seen += total_residues * world_size

        should_stop = False
        if is_main:
            kl_now = kl_sum_acc / max(total_residues, 1)
            if not math.isfinite(obj_acc) or not math.isfinite(kl_now):
                early_stop_reason = f"non_finite_loss: obj={obj_acc} kl={kl_now}"
                print(f"[EARLY-STOP] step={step} {early_stop_reason}", flush=True)
                should_stop = True
            elif args.kd_weight > 0:
                kl_ema = kl_now if kl_ema is None else (0.97 * kl_ema + 0.03 * kl_now)
                if step > warmup_steps:
                    if kl_ema < best_kl_ema:
                        best_kl_ema = kl_ema
                        train_uptick_streak = 0
                    elif args.early_stop_train_kl_rise > 0 and step % 100 == 0:
                        if kl_ema > best_kl_ema + args.early_stop_train_kl_rise:
                            train_uptick_streak += 1
                            if train_uptick_streak >= 3:
                                early_stop_reason = (
                                    f"train_kl_uptick: ema={kl_ema:.4f} > best={best_kl_ema:.4f} "
                                    f"+ {args.early_stop_train_kl_rise}"
                                )
                                print(f"[EARLY-STOP] step={step} {early_stop_reason}", flush=True)
                                should_stop = True
                        else:
                            train_uptick_streak = 0

            lrs = {g.get("group_name", str(i)): g["lr"] for i, g in enumerate(optimizer.param_groups)}
            rec = {
                "global_step": step,
                "epoch": epoch + 1,
                "sequences": n_seqs_step * world_size,
                "residue_tokens": total_residues * world_size,
                "target_tokens": total_targets,
                "loss_sum": ce_sum_acc,
                "objective_mean": obj_acc,
                "kl_mean": kl_now,
                "hidden_loss": hid_loss_acc,
                "deep_sup_loss": ds_loss_acc,
                "moe_aux_loss": moe_aux_acc,
                "learning_rate": lrs.get("new_decay", lrs.get("bb_decay", 0.0)),
                "backbone_lr": lrs.get("bb_decay", 0.0),
                "step_seconds": step_secs,
                "tokens_seen": tokens_seen,
            }
            steps_log.write(json.dumps(rec) + "\n")
            log_step(writer, rec)
            if args.kd_weight > 0:
                writer.add_scalar("train/kl", kl_now, step)
            if args.hidden_weight > 0:
                writer.add_scalar("train/hidden_loss", hid_loss_acc, step)
            if args.deep_sup_weight > 0:
                writer.add_scalar("train/deep_sup_loss", ds_loss_acc, step)
            if student_raw.loop_moe is not None:
                writer.add_scalar("moe/aux_loss", moe_aux_acc, step)
            if step == 1 or step % 50 == 0:
                for dk, dv in student_raw.diagnostics().items():
                    writer.add_scalar(dk, dv, step)
            if step == 1 or step % args.log_every == 0 or step == args.max_steps:
                tok_s = (total_residues * world_size) / max(step_secs, 1e-6)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                diag_items = list(student_raw.diagnostics().items())[:4]
                diag_str = " ".join(f"{k.split('/')[-1]}={v:.3f}" for k, v in diag_items)
                print(
                    f"step={step:5d}/{args.max_steps} ce={ce_sum_acc/total_targets:.4f} "
                    f"kl={kl_now:.4f} obj={obj_acc:.4f} tok/s={tok_s:,.0f} vram={vram_gb:.1f}G {diag_str}",
                    flush=True,
                )

        if (step % args.eval_every == 0 or step == args.max_steps) and not should_stop:
            if world_size > 1:
                dist.barrier()
            eval_stop = do_eval(step)
            if eval_stop:
                should_stop = True
            if world_size > 1:
                dist.barrier()

        pause_now = is_main and (run_dir / ".pause_now").is_file()
        if world_size > 1:
            flags = torch.tensor([1 if should_stop else 0, 1 if pause_now else 0], device=device, dtype=torch.int32)
            dist.broadcast(flags, src=0)
            should_stop = bool(flags[0].item())
            pause_now = bool(flags[1].item())
        if pause_now and not should_stop:
            if is_main:
                save_ckpt(run_dir / "latest.pt", step, include_opt=True)
                try:
                    (run_dir / ".pause_now").unlink()
                except FileNotFoundError:
                    pass
                print(
                    f"[PAUSED] Zero-loss checkpoint saved to latest.pt at step={step} tokens_seen={tokens_seen:,}",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()
            paused_cleanly = True
            break
        if should_stop:
            if is_main and args.save_checkpoints and not (run_dir / "latest.pt").is_file():
                save_ckpt(run_dir / "latest.pt", step, include_opt=True)
            break

    if paused_cleanly:
        if is_main:
            steps_log.close()
            writer.close()
        if world_size > 1:
            dist.destroy_process_group()
        return

    if is_main:
        extra_k_evals = {}
        eval_ks = []
        if student_raw.k > 1 and args.eval_same_k1:
            eval_ks.append(1)
        if args.eval_extra_ks:
            eval_ks.extend(int(x) for x in args.eval_extra_ks.split(",") if x.strip())
        for ke in dict.fromkeys(eval_ks):
            r_v01 = evaluate_exact_fp32(student_raw, val_v01, eos_id=eos_id, device=device, k_eval=ke)
            r_v02 = evaluate_exact_fp32(student_raw, val_v02, eos_id=eos_id, device=device, k_eval=ke)
            entry = {
                "val_v01": {**r_v01, "gap_recovery_pct": gap_recovery(r_v01["residue_nll"], REF_VAL_V01)},
                "val_v02_conf": {**r_v02, "gap_recovery_pct": gap_recovery(r_v02["residue_nll"], REF_VAL_V02)},
            }
            dev_msg = ""
            if val_dev is not None:
                r_dev = evaluate_exact_fp32(student_raw, val_dev, eos_id=eos_id, device=device, k_eval=ke)
                g_dev = gap_recovery(r_dev["residue_nll"], ref_dev) if ref_dev is not None else 0.0
                entry["val_dev_unseen"] = {**r_dev, "gap_recovery_pct": g_dev}
                dev_msg = f" | dev_unseen={r_dev['residue_nll']:.5f} ({g_dev:+6.2f}%)"
            extra_k_evals[f"k{ke}"] = entry
            print(
                f"[K_EVAL={ke:2d} effL={student_raw.effective_layers(ke):3d}] "
                f"v01={r_v01['residue_nll']:.5f} ({entry['val_v01']['gap_recovery_pct']:+.2f}%) | "
                f"v02={r_v02['residue_nll']:.5f} ({entry['val_v02_conf']['gap_recovery_pct']:+.2f}%){dev_msg}",
                flush=True,
            )

        wall = time.monotonic() - t_start_all
        summary = {
            "tb_run": tb_run,
            **pcounts,
            "effective_layers": student_raw.effective_layers(),
            "steps_completed": final_step,
            "max_steps": args.max_steps,
            "early_stop_reason": early_stop_reason,
            "tokens_seen": tokens_seen,
            "wall_seconds": wall,
            "gpu_hours": wall * world_size / 3600.0,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            "best_val_v01_nll": best_v01_nll,
            "best_val_v01_gap_recovery_pct": gap_recovery(best_v01_nll, REF_VAL_V01),
            "best_val_v02_conf_nll": best_v02_nll,
            "best_val_v02_conf_gap_recovery_pct": gap_recovery(best_v02_nll, REF_VAL_V02),
            "best_dev_unseen_nll": best_dev_nll if math.isfinite(best_dev_nll) else None,
            "best_dev_unseen_gap_recovery_pct": (
                gap_recovery(best_dev_nll, ref_dev) if (ref_dev is not None and math.isfinite(best_dev_nll)) else None
            ),
            "extra_k_evals": extra_k_evals,
            "diagnostics": student_raw.diagnostics(),
            "args": vars(args),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
        steps_log.close()
        writer.close()
        print(
            f"DONE {tb_run} | steps={final_step}/{args.max_steps} tok={tokens_seen/1e6:.1f}M "
            f"best_dev={best_dev_nll:.5f} gpu_h={summary['gpu_hours']:.3f} early_stop={early_stop_reason}",
            flush=True,
        )

    if world_size > 1:
        dist.destroy_process_group()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--tb-run", type=str, default=None)
    p.add_argument("--packed-dirs", type=str, required=True)
    p.add_argument("--init-mode", choices=("small", "width_expand_small"), default="small")
    p.add_argument("--target-embd", type=int, default=1536)
    p.add_argument("--target-heads", type=int, default=24)
    p.add_argument("--core-lo", type=int, default=2)
    p.add_argument("--core-hi", type=int, default=11)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--random-k-min", type=int, default=0)
    p.add_argument("--lora-rank", type=int, default=128)
    p.add_argument("--lora-alpha", type=float, default=128.0)
    p.add_argument("--shared-lora-rank", type=int, default=0)
    p.add_argument("--shared-lora-alpha", type=float, default=128.0)
    p.add_argument("--lora-shared", action="store_true")
    p.add_argument("--extra-only-lora", action="store_true", default=True)
    p.add_argument("--no-extra-only-lora", dest="extra_only_lora", action="store_false")
    p.add_argument("--lora-all-layers", action="store_true")
    p.add_argument("--lora-layers", type=str, default=None)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--gate-mode", choices=("reslora", "direct"), default="reslora")
    p.add_argument("--alpha-init", type=float, default=0.0)
    p.add_argument("--gate-lr-mult", type=float, default=3.0)
    p.add_argument("--no-step-emb", action="store_true")
    p.add_argument("--no-depth-ln", action="store_true")
    p.add_argument("--ffn-adapter-dim", type=int, default=0)
    p.add_argument("--ffn-adapters-per-pass", type=int, default=1)
    p.add_argument("--moe-num-experts", type=int, default=0)
    p.add_argument("--moe-top-k", type=int, default=2)
    p.add_argument("--moe-mid-dim", type=int, default=2048)
    p.add_argument("--moe-per-pass", type=int, default=2)
    p.add_argument("--moe-aux-weight", type=float, default=0.01)
    p.add_argument("--moe-z-weight", type=float, default=0.001)
    p.add_argument("--bridge-rank", type=int, default=0)
    p.add_argument("--bridge-per-step", action="store_true")
    p.add_argument("--use-hyper-conn", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--ascend", action="store_true", help="Use torch_npu on Ascend instead of CUDA")
    p.add_argument("--checkpoint-keep-last", type=int, default=0, metavar="N",
                   help="Save activations for the last N unfolded block calls instead of recomputing them")
    p.add_argument("--train-fused-gelu", action="store_true",
                   help="Use native tanh GELU in student training, preserving the original evaluation path")
    p.add_argument("--train-npu-rope", action="store_true",
                   help="Use Ascend interleaved RoPE and BSND causal attention for student training")
    p.add_argument("--train-npu-swiglu", action="store_true",
                   help="Fuse the gate activation and multiplication in dense student adapters")
    p.add_argument("--fold-lora", action="store_true",
                   help="Form differentiable per-pass weights during training (zero LoRA dropout only)")
    p.add_argument("--teacher-table", action="store_true",
                   help="Use a compiled FP16 teacher GELU table with FP32 RoPE and BSND")
    p.add_argument("--bucket-grad", action="store_true",
                   help="Keep DDP gradient views for fixed-depth dense training")
    p.add_argument("--remat-gelu", action="store_true",
                   help="Recompute only the activation feeding the FFN output projection")
    p.add_argument("--gemm-plan", choices=("default", "ffn", "grad", "out", "auto"), default="default",
                   help="FP16 addmm for unaligned FFN gradients (ffn), FFN and QKV gradients (grad), output projection (out), or all three (auto)")
    p.add_argument("--attention-plan", choices=("default", "short", "heads"), default="default",
                   help="Use dense masks for 128/256 or packed BNSD from length 256")
    p.add_argument("--packed-rotary", action="store_true",
                   help="Use the AscendC A4 FP16 fused QVK unpack, RoPE and backward kernel")
    p.add_argument("--share-ln-cast", action="store_true",
                   help="Share one mixed-precision LayerNorm output between QKV and MLP in training")
    p.add_argument("--max-params", type=int, default=MEDIUM_PARAM_CAP)
    p.add_argument("--ce-weight", type=float, default=0.1)
    p.add_argument("--kd-weight", type=float, default=0.9)
    p.add_argument("--kd-temp", type=float, default=1.0)
    p.add_argument("--kl-focal-gamma", type=float, default=0.0)
    p.add_argument("--hidden-weight", type=float, default=0.0)
    p.add_argument("--hidden-proj-warmup", type=int, default=200)
    p.add_argument("--deep-sup-weight", type=float, default=0.0)
    p.add_argument("--backbone-lr", type=float, default=5e-5)
    p.add_argument("--new-lr", type=float, default=2.5e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--clip-norm", type=float, default=1.0)
    p.add_argument("--warmup-fraction", type=float, default=0.05)
    p.add_argument("--amp-dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    p.add_argument("--teacher-fp16", action="store_true", default=True)
    p.add_argument("--tokens-per-microbatch", type=int, default=6144)
    p.add_argument("--max-seqs-per-microbatch", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--split-microbatches", type=int, default=1, metavar="N",
                   help="Split each sampled batch into N slices without changing the optimizer batch")
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-resume-every", type=int, default=1000)
    p.add_argument("--save-milestones-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warm-start-v2", type=Path, default=None)
    p.add_argument("--upcycle-moe-noise", type=float, default=1e-3)
    p.add_argument("--resume-from", type=Path, default=None)
    p.add_argument("--auto-resume", action="store_true")
    p.add_argument("--eval-step0", action="store_true")
    p.add_argument("--eval-same-k1", action="store_true")
    p.add_argument("--eval-extra-ks", type=str, default="")
    p.add_argument("--save-checkpoints", action="store_true")
    p.add_argument("--early-stop-patience", type=int, default=2)
    p.add_argument("--early-stop-min-delta", type=float, default=0.0015)
    p.add_argument("--early-stop-train-kl-rise", type=float, default=0.05)
    args = p.parse_args()
    if args.split_microbatches < 1:
        p.error("--split-microbatches must be positive")
    if (args.split_microbatches > 1 or args.bucket_grad) and (
            args.random_k_min or args.moe_num_experts or args.hidden_weight or args.deep_sup_weight):
        p.error("Batch splitting and bucket views require fixed-depth dense CE/KD training")
    if (args.train_npu_rope or args.train_npu_swiglu or args.teacher_table or args.share_ln_cast
            or args.packed_rotary or args.remat_gelu or args.gemm_plan != "default") and not args.ascend:
        p.error("NPU optimizations require --ascend")
    if args.ascend and args.amp_dtype != "fp16":
        p.error("--ascend is supported with --amp-dtype fp16")
    if args.gemm_plan != "default" and not args.fold_lora:
        p.error("--gemm-plan requires Ascend FP16 with --fold-lora")
    if args.attention_plan == "heads" and not args.packed_rotary:
        p.error("--attention-plan heads requires --packed-rotary")
    if args.attention_plan != "default" and not args.train_npu_rope:
        p.error("--attention-plan requires --train-npu-rope")
    if args.remat_gelu and (not args.train_fused_gelu or not args.fold_lora or args.grad_checkpoint):
        p.error("--remat-gelu needs Ascend FP16 with --fold-lora --train-fused-gelu and no full checkpointing")
    if args.packed_rotary and not args.train_npu_rope:
        p.error("--packed-rotary requires --train-npu-rope and --amp-dtype fp16")
    if args.teacher_table and not args.teacher_fp16:
        p.error("--teacher-table requires an FP16 teacher")
    if args.fold_lora and args.lora_dropout:
        p.error("--fold-lora requires --lora-dropout 0")
    if args.checkpoint_keep_last < 0 or (args.checkpoint_keep_last and not args.grad_checkpoint):
        p.error("--checkpoint-keep-last must be nonnegative and requires --grad-checkpoint when nonzero")
    return args


if __name__ == "__main__":
    run_train(parse_args())
