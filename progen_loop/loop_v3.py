"""v07 Looped Transformer v3 architectures for scaling ProGen2-small toward ProGen2-medium.

Extends the v2 loop with four major capabilities.
1. Track B — `SparseMoESwiGLUAdapter`: Loop-embedded Top-k Sparse MoE SwiGLU inside extra
   iterations `t >= 1`, scaling associative capacity toward 760M while keeping active params low,
   with Switch load-balancing aux loss + router z-loss and exact zero-init output.
2. Track C — `LoopEntryBridge` + Cross-Depth `HyperConnections` + `HybridDepthLoRALinear`
   (shared recurrent LoRA + step-specific LoRA): unblocks pretrained backbone reuse at `t >= 1`
   and enables genuine inference-time loop depth extrapolation (`k_eval > k_train`).
3. Track D — `build_width_expanded_small_loop` + `SplitExpandedLayerNorm`: exact Step-0
   function-preserving width expansion of `progen2-small` (`d=1024, 16 heads -> d=1536, 24 heads`,
   `head_dim=64, rotary_dim=32, mp_num=8`) with zero saddle points and Step-0 max diff < 1e-5.
4. Warm-Start Growth & Sparse Upcycling from trained v06 checkpoints (`final-loop-k4-36L-1b`),
   plus native activation checkpointing (`grad_checkpoint=True`) for deep `k=6/8` training.
"""
from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers.modeling_outputs import CausalLMOutputWithPast

from progen_loop.loop_v2 import (
    DepthLayerNorm,
    LayoutCacheV2,
    ParallelSwiGLUAdapter,
    patch_fast_sdpa,
)

_loop_step_v3 = ContextVar("progen_loop_v3_step", default=0)
_lora_enabled_v3 = ContextVar("progen_loop_v3_lora", default=True)


class SplitExpandedLayerNorm(nn.Module):
    """Exact Step-0 function-preserving LayerNorm for width-expanded ProGen (d_orig -> d_orig + d_extra).

    Normalizes the original `d_orig` channels with the exact pretrained LayerNorm statistics
    and normalizes the `d_extra` newly added channels independently, guaranteeing zero drift
    in the original channel subspace at Step 0 while keeping new channels non-zero for saddle-free
    Step-1 gradients.
    """

    def __init__(self, orig_ln: nn.LayerNorm, extra_dim: int, extra_gate_init: float = 1.0):
        super().__init__()
        self.d_orig = int(orig_ln.normalized_shape[0])
        self.extra_dim = int(extra_dim)
        self.normalized_shape = (self.d_orig + self.extra_dim,)
        self.eps = orig_ln.eps
        self.ln_orig = deepcopy(orig_ln)
        self.ln_extra = nn.LayerNorm(self.extra_dim, eps=orig_ln.eps)
        self.extra_gate = nn.Parameter(torch.full((self.extra_dim,), float(extra_gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0, x1 = x.split([self.d_orig, self.extra_dim], dim=-1)
        y0 = self.ln_orig(x0)
        y1 = self.ln_extra(x1) * self.extra_gate
        return torch.cat([y0, y1], dim=-1)


class DepthSplitExpandedLayerNorm(nn.Module):
    """Per-iteration depth-wise version of `SplitExpandedLayerNorm`."""

    def __init__(self, base_ln: SplitExpandedLayerNorm, *, num_steps: int = 1):
        super().__init__()
        self.num_steps = int(num_steps)
        self.steps = nn.ModuleList([deepcopy(base_ln) for _ in range(self.num_steps)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = min(_loop_step_v3.get(), self.num_steps - 1)
        return self.steps[idx](x)


class DepthLayerNormV3(nn.Module):
    """Per-iteration LayerNorm bound to `_loop_step_v3`."""

    def __init__(self, base_ln: nn.LayerNorm, *, num_steps: int = 1):
        super().__init__()
        self.num_steps = int(num_steps)
        self.normalized_shape = base_ln.normalized_shape
        self.eps = base_ln.eps
        self.weights = nn.ParameterList([
            nn.Parameter(base_ln.weight.detach().clone()) for _ in range(self.num_steps)
        ])
        self.biases = nn.ParameterList([
            nn.Parameter(base_ln.bias.detach().clone()) for _ in range(self.num_steps)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = min(_loop_step_v3.get(), self.num_steps - 1)
        return F.layer_norm(x, self.normalized_shape, self.weights[idx], self.biases[idx], self.eps)


class HybridDepthLoRALinear(nn.Module):
    """Linear layer supporting step-specific LoRA, optional shared recurrent LoRA, and gated base.

    - At `t == 0` when `extra_only=True`: returns `self.base(inputs)` verbatim (zero perturbation).
    - At `t >= 1`:
        * Optionally gates `self.base(inputs)` via `base_scales[min(t-1, len-1)]`.
        * Adds optional `shared_lora` (same recurrent operator across all `t >= 1`, enabling
          clean test-time depth extrapolation `k_eval > k_train`).
        * Adds step-specific `lora_a[idx]` / `lora_b[idx]` (`idx = min(t-1, num_steps-1)`).
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        num_steps: int = 1,
        rank: int = 128,
        alpha: float = 128.0,
        shared_rank: int = 0,
        shared_alpha: float = 128.0,
        lora_shared: bool = False,
        dropout: float = 0.0,
        gated_extra_base: bool = False,
        num_base_scales: int = 0,
        base_scale_init: float = 0.0,
        extra_only: bool = True,
    ):
        super().__init__()
        self.base = base
        self.extra_only = bool(extra_only)
        self.fold_train = False
        self.gemm_plan = "default"
        eff_steps = max(1, int(num_steps) - 1) if self.extra_only else int(num_steps)
        self.num_steps = 1 if lora_shared else eff_steps
        self.lora_shared = bool(lora_shared)
        self.rank = int(rank)
        self.scale = (float(alpha) / float(rank)) if self.rank > 0 else 0.0
        self.shared_rank = int(shared_rank)
        self.shared_scale = (float(shared_alpha) / float(shared_rank)) if self.shared_rank > 0 else 0.0
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        in_f, out_f = base.in_features, base.out_features
        dtype, device = base.weight.dtype, base.weight.device

        if self.rank > 0:
            self.lora_a = nn.ParameterList([
                nn.Parameter(torch.empty(self.rank, in_f, dtype=dtype, device=device))
                for _ in range(self.num_steps)
            ])
            self.lora_b = nn.ParameterList([
                nn.Parameter(torch.zeros(out_f, self.rank, dtype=dtype, device=device))
                for _ in range(self.num_steps)
            ])
            for p in self.lora_a:
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

        if self.shared_rank > 0:
            self.shared_lora_a = nn.Parameter(torch.empty(self.shared_rank, in_f, dtype=dtype, device=device))
            self.shared_lora_b = nn.Parameter(torch.zeros(out_f, self.shared_rank, dtype=dtype, device=device))
            nn.init.kaiming_uniform_(self.shared_lora_a, a=math.sqrt(5))
        else:
            self.shared_lora_a = None
            self.shared_lora_b = None

        n_bs = int(num_base_scales) if num_base_scales > 0 else max(0, int(num_steps) - 1)
        if gated_extra_base and n_bs > 0:
            self.base_scales = nn.ParameterList([
                nn.Parameter(torch.full((out_f,), float(base_scale_init), dtype=dtype, device=device))
                for _ in range(n_bs)
            ])
        else:
            self.base_scales = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        step = _loop_step_v3.get()
        if (self.fold_train and self.training and torch.is_grad_enabled() and
                _lora_enabled_v3.get() and (step > 0 or not self.extra_only)):
            return self._folded(inputs, step)
        if (self.gemm_plan != "default" and step == 0 and self.extra_only
                and self.fold_train and self.training and torch.is_grad_enabled()):
            from progen_loop.student_gemm import project
            return project(inputs, self.base.weight, self.base.bias, self.gemm_plan)
        out = self.base(inputs)
        if self.base_scales is not None and step >= 1:
            bs = self.base_scales[min(step - 1, len(self.base_scales) - 1)]
            out = out * bs
        if not _lora_enabled_v3.get():
            return out
        if self.extra_only and step == 0:
            return out

        h = self.dropout(inputs)
        if self.lora_a is not None:
            if self.extra_only:
                idx = 0 if self.lora_shared else min(step - 1, self.num_steps - 1)
            else:
                idx = 0 if self.lora_shared else min(step, self.num_steps - 1)
            out = out + self.scale * F.linear(F.linear(h, self.lora_a[idx]), self.lora_b[idx])
        if self.shared_lora_a is not None:
            out = out + self.shared_scale * F.linear(F.linear(h, self.shared_lora_a), self.shared_lora_b)
        return out

    def _folded(self, inputs, step):
        w, b = self._folded_weights(step)
        if self.gemm_plan != "default":
            from progen_loop.student_gemm import project
            return project(inputs, w, b, self.gemm_plan)
        return F.linear(inputs, w, b)

    def _folded_weights(self, step):
        # Fold only for this invocation. All operands stay in the autograd graph.
        w, b = self.base.weight, self.base.bias
        if self.base_scales is not None and step >= 1:
            gate = self.base_scales[min(step - 1, len(self.base_scales) - 1)]
            w = w * gate[:, None]
            if b is not None:
                b = b * gate
        if self.lora_a is not None:
            idx = min(step - int(self.extra_only), self.num_steps - 1)
            w = torch.add(w, self.lora_b[idx] @ self.lora_a[idx], alpha=self.scale)
        if self.shared_lora_a is not None:
            w = torch.add(w, self.shared_lora_b @ self.shared_lora_a, alpha=self.shared_scale)
        return w, b


class LoopEntryBridge(nn.Module):
    """Zero-initialized bottleneck geometry bridge mapping loop exit (`core_hi`) back to `core_lo`."""

    def __init__(self, n_embd: int, rank: int = 512):
        super().__init__()
        self.ln = nn.LayerNorm(n_embd)
        self.down = nn.Linear(n_embd, rank, bias=False)
        self.up = nn.Linear(rank, n_embd, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.silu(self.down(self.ln(x))))


class SwiGLUExpert(nn.Module):
    """Single SwiGLU expert with strictly zero-initialized output projection."""

    def __init__(self, n_embd: int, mid_dim: int):
        super().__init__()
        self.gate_up = nn.Linear(n_embd, 2 * mid_dim, bias=False)
        self.down = nn.Linear(mid_dim, n_embd, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class SparseMoESwiGLUAdapter(nn.Module):
    """Top-k Sparse MoE Parallel SwiGLU residual adapter for extra loop passes `t >= 1`.

    - Strictly zero-initialized expert outputs => Step-0 exact identity.
    - Returns `(delta, aux_loss, z_loss, expert_fracs)` directly (safe with activation checkpointing).
    - Guarantees every expert participates in autograd even on 0-token microbatches (DDP safe).
    """

    def __init__(self, n_embd: int, mid_dim: int = 2048, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        if not (1 <= top_k <= num_experts):
            raise ValueError(f"Invalid top_k={top_k} for num_experts={num_experts}")
        self.n_embd = int(n_embd)
        self.mid_dim = int(mid_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.ln = nn.LayerNorm(n_embd)
        self.router = nn.Linear(n_embd, num_experts, bias=False)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        self.experts = nn.ModuleList([SwiGLUExpert(n_embd, mid_dim) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor):
        orig_shape = x.shape
        h = self.ln(x).reshape(-1, self.n_embd)  # [N, D]
        n_tok = h.size(0)

        router_logits = self.router(h)  # [N, E]
        router_f32 = router_logits.float()
        probs = F.softmax(router_f32, dim=-1)  # [N, E]
        top_vals, top_idx = torch.topk(probs, k=self.top_k, dim=-1)  # [N, K]
        top_weights = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(h.dtype)

        # Switch-style load-balancing loss + router z-loss (computed in FP32)
        with torch.no_grad():
            counts = torch.zeros(self.num_experts, device=h.device, dtype=torch.float32)
            ones = torch.ones_like(top_idx, dtype=torch.float32)
            counts.scatter_add_(0, top_idx.reshape(-1), ones.reshape(-1))
            fracs = counts / max(float(n_tok * self.top_k), 1.0)
        mean_probs = probs.mean(dim=0)
        aux_loss = self.num_experts * (fracs * mean_probs).sum()
        z_loss = torch.logsumexp(router_f32, dim=-1).pow(2).mean()

        out = torch.zeros_like(h)
        dummy_zero = h.new_zeros(())
        for e_idx, expert in enumerate(self.experts):
            tok_pos, slot_pos = torch.where(top_idx == e_idx)
            if tok_pos.numel() == 0:
                dummy_zero = dummy_zero + 0.0 * (expert.gate_up.weight.sum() + expert.down.weight.sum())
                continue
            y_e = expert(h.index_select(0, tok_pos))
            w_e = top_weights[tok_pos, slot_pos].unsqueeze(-1)
            out.index_add_(0, tok_pos, (y_e * w_e).to(out.dtype))

        out = out + dummy_zero
        return out.reshape(orig_shape), aux_loss, z_loss, fracs.detach()


class TrainTanhGELU(nn.Module):
    """Use the native tanh GELU for training and preserve exact evaluation."""

    def __init__(self, original: nn.Module):
        super().__init__()
        self.original = original

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return F.gelu(x, approximate="tanh")
        return self.original(x)


class ProGenLoopV3(nn.Module):
    """v07 Looped Transformer supporting Dense Scaling, Sparse MoE, Bridge+HyperConn, and Width Expansion."""

    def __init__(
        self,
        model,
        *,
        core_layers=(2, 11),
        k: int = 6,
        lora_layers=None,
        lora_rank: int = 128,
        lora_alpha: float = 128.0,
        shared_lora_rank: int = 0,
        shared_lora_alpha: float = 128.0,
        lora_shared: bool = False,
        extra_only_lora: bool = True,
        lora_dropout: float = 0.0,
        freeze_backbone: bool = False,
        gate_mode: str = "reslora",
        alpha_init: float = 0.0,
        use_step_emb: bool = True,
        depth_ln: bool = True,
        ffn_adapter_dim: int = 0,
        ffn_adapters_per_pass: int = 1,
        moe_num_experts: int = 0,
        moe_top_k: int = 2,
        moe_mid_dim: int = 2048,
        moe_per_pass: int = 2,
        bridge_rank: int = 0,
        bridge_shared: bool = True,
        use_hyper_conn: bool = False,
        grad_checkpoint: bool = False,
        checkpoint_keep_last: int = 0,
        train_fused_gelu: bool = False,
    ):
        super().__init__()
        self.model = model
        n_layers = len(model.transformer.h)
        lo, hi = core_layers
        if not (1 <= lo <= hi <= n_layers):
            raise ValueError(f"Invalid core_layers={core_layers} for {n_layers}-layer model")
        if k < 1:
            raise ValueError("k must be >= 1")
        if gate_mode not in ("reslora", "direct"):
            raise ValueError(f"Unsupported gate_mode={gate_mode}")
        if ffn_adapters_per_pass not in (1, 2):
            raise ValueError("ffn_adapters_per_pass must be 1 or 2")
        if moe_per_pass not in (1, 2):
            raise ValueError("moe_per_pass must be 1 or 2")

        self.core_layers = (int(lo), int(hi))
        self.w = int(hi - lo + 1)
        self.k = int(k)
        self.n_layers = n_layers
        self.n_embd = model.config.n_embd
        self.gate_mode = gate_mode
        self.use_step_emb = bool(use_step_emb)
        self.freeze_backbone = bool(freeze_backbone)
        self.grad_checkpoint = bool(grad_checkpoint)
        if not 0 <= checkpoint_keep_last <= self.effective_layers():
            raise ValueError("checkpoint_keep_last must be in [0, effective_layers]")
        self.checkpoint_keep_last = checkpoint_keep_last
        if train_fused_gelu:
            if model.config.activation_function != "gelu_new":
                raise ValueError("train_fused_gelu requires a gelu_new backbone")
            for block in self.model.transformer.h:
                block.mlp.act = TrainTanhGELU(block.mlp.act)
        self.use_hyper_conn = bool(use_hyper_conn)
        self.bridge_rank = int(bridge_rank)
        self.bridge_shared = bool(bridge_shared)
        self.moe_num_experts = int(moe_num_experts)
        self.moe_top_k = int(moe_top_k)
        self.moe_per_pass = int(moe_per_pass)
        self.ffn_adapter_dim = int(ffn_adapter_dim)
        self.ffn_adapters_per_pass = int(ffn_adapters_per_pass)
        self._last_moe_stats: dict[str, float] = {}

        if freeze_backbone:
            self.model.requires_grad_(False)
        else:
            self.model.requires_grad_(True)

        # Per-iteration LayerNorm on looped core blocks
        if depth_ln and self.k > 1:
            for layer_idx in range(lo, hi + 1):
                block = self.model.transformer.h[layer_idx - 1]
                if isinstance(block.ln_1, SplitExpandedLayerNorm):
                    block.ln_1 = DepthSplitExpandedLayerNorm(block.ln_1, num_steps=self.k)
                else:
                    block.ln_1 = DepthLayerNormV3(block.ln_1, num_steps=self.k)

        # Install HybridDepthLoRALinear adapters
        if lora_rank > 0 or shared_lora_rank > 0:
            target_layers = list(range(lo, hi + 1)) if lora_layers is None else sorted(set(lora_layers))
            for layer_idx in target_layers:
                block = self.model.transformer.h[layer_idx - 1]
                is_core = lo <= layer_idx <= hi
                n_steps = self.k if (is_core and not lora_shared) else 1
                eo = bool(extra_only_lora and is_core and self.k > 1)
                for module, names in (
                    (block.attn, ("qkv_proj", "out_proj")),
                    (block.mlp, ("fc_in", "fc_out")),
                ):
                    for name in names:
                        base_lin = getattr(module, name)
                        gated_base = (
                            gate_mode == "reslora"
                            and is_core
                            and self.k > 1
                            and name in ("out_proj", "fc_out")
                        )
                        wrapped = HybridDepthLoRALinear(
                            base_lin,
                            num_steps=n_steps,
                            rank=lora_rank,
                            alpha=lora_alpha,
                            shared_rank=shared_lora_rank if is_core else 0,
                            shared_alpha=shared_lora_alpha,
                            lora_shared=lora_shared or (not is_core),
                            dropout=lora_dropout,
                            gated_extra_base=gated_base,
                            num_base_scales=self.k - 1 if gated_base else 0,
                            base_scale_init=alpha_init,
                            extra_only=eo,
                        )
                        setattr(module, name, wrapped)

        extra = max(0, self.k - 1)
        self.step_emb = nn.Parameter(torch.zeros(self.k, self.n_embd)) if (use_step_emb and self.k > 1) else None

        # Track C: Loop Entry Bridge + Cross-Depth Hyper-Connections
        if self.bridge_rank > 0 and extra > 0:
            n_br = 1 if self.bridge_shared else extra
            self.loop_bridge = nn.ModuleList([LoopEntryBridge(self.n_embd, self.bridge_rank) for _ in range(n_br)])
        else:
            self.loop_bridge = None

        if self.use_hyper_conn and extra > 0:
            # hyper_weights[t-1, j] mixes history[j] (j=0 is prelude h0, j=1..t-1 are earlier passes)
            self.hyper_weights = nn.Parameter(torch.zeros(extra, self.k))
        else:
            self.hyper_weights = None

        # Dense parallel SwiGLU adapters (extra passes only, 1 or 2 placements per pass)
        if self.ffn_adapter_dim > 0 and extra > 0 and self.moe_num_experts == 0:
            self.loop_ffn = nn.ModuleList([
                ParallelSwiGLUAdapter(self.n_embd, self.ffn_adapter_dim)
                for _ in range(extra * self.ffn_adapters_per_pass)
            ])
        else:
            self.loop_ffn = None

        # Track B: Loop-embedded Sparse MoE SwiGLU adapters (extra passes only, 1 or 2 placements per pass)
        if self.moe_num_experts > 0 and extra > 0:
            self.loop_moe = nn.ModuleList([
                SparseMoESwiGLUAdapter(
                    self.n_embd,
                    mid_dim=moe_mid_dim,
                    num_experts=self.moe_num_experts,
                    top_k=self.moe_top_k,
                )
                for _ in range(extra * self.moe_per_pass)
            ])
        else:
            self.loop_moe = None

    def effective_layers(self, k: int | None = None) -> int:
        kk = self.k if k is None else int(k)
        return self.n_layers + (kk - 1) * self.w

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        inactive_moe = 0
        if self.loop_moe is not None:
            for moe in self.loop_moe:
                exp_p = sum(p.numel() for p in moe.experts[0].parameters())
                inactive_moe += (moe.num_experts - moe.top_k) * exp_p
        return {
            "total_params": total,
            "trainable_params": trainable,
            "active_params": total - inactive_moe,
        }

    def parameter_groups(self, backbone_lr: float, new_lr: float, weight_decay: float = 0.01, gate_lr_mult: float = 3.0):
        bb_decay, bb_nodecay, new_decay, new_nodecay, gate_params = [], [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if ".base_scales." in name or name == "hyper_weights" or ".extra_gate" in name:
                gate_params.append(p)
                continue
            is_new = (
                "lora_a" in name
                or "lora_b" in name
                or "shared_lora_" in name
                or "ln_1.weights" in name
                or "ln_1.biases" in name
                or "ln_1.steps." in name
                or "ln_extra" in name
                or name.startswith(("step_emb", "loop_ffn", "loop_moe", "loop_bridge"))
            )
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "ln_" in name or ".ln." in name
            if is_new:
                (new_nodecay if no_decay else new_decay).append(p)
            else:
                (bb_nodecay if no_decay else bb_decay).append(p)
        groups = []
        if gate_params:
            groups.append({
                "params": gate_params,
                "lr": new_lr * gate_lr_mult,
                "weight_decay": 0.0,
                "group_name": "gate_nodecay",
            })
        if new_decay:
            groups.append({"params": new_decay, "lr": new_lr, "weight_decay": weight_decay, "group_name": "new_decay"})
        if new_nodecay:
            groups.append({"params": new_nodecay, "lr": new_lr, "weight_decay": 0.0, "group_name": "new_nodecay"})
        if bb_decay and backbone_lr > 0:
            groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group_name": "bb_decay"})
        if bb_nodecay and backbone_lr > 0:
            groups.append({"params": bb_nodecay, "lr": backbone_lr, "weight_decay": 0.0, "group_name": "bb_nodecay"})
        return groups

    def diagnostics(self) -> dict[str, float]:
        stats: dict[str, float] = {}
        if self.gate_mode == "reslora" and self.k > 1:
            bs_by_t = [[] for _ in range(self.k - 1)]
            for mod in self.modules():
                if isinstance(mod, HybridDepthLoRALinear) and mod.base_scales is not None:
                    for t_idx, p in enumerate(mod.base_scales):
                        bs_by_t[t_idx].append(p.detach().float().abs().mean().item())
            for t_idx, vals in enumerate(bs_by_t, start=1):
                if vals:
                    stats[f"loop/base_scale_abs_t{t_idx}"] = sum(vals) / len(vals)
        if self.hyper_weights is not None:
            hw = self.hyper_weights.detach().float()
            stats["loop/hyper_abs_mean"] = hw.abs().mean().item()
            stats["loop/hyper_h0_mean"] = hw[:, 0].abs().mean().item()
        if self.loop_bridge is not None:
            vals = [br.up.weight.detach().float().norm().item() for br in self.loop_bridge]
            stats["loop/bridge_up_norm"] = sum(vals) / len(vals)
        stats.update(self._last_moe_stats)
        return stats

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        k: int | None = None,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        past_key_values=None,
        return_loop_states: bool = False,
    ):
        kk = self.k if k is None else int(k)
        lo, hi = self.core_layers
        start_idx = lo - 1
        mid_idx = start_idx + (self.w // 2)
        expected_cache = self.n_layers + (kk - 1) * self.w
        geom = ("v3", self.core_layers, kk)
        if past_key_values is not None and (
            len(past_key_values) != expected_cache
            or getattr(past_key_values, "geometry", None) != geom
        ):
            raise ValueError("Cache geometry changed. Prefill again.")

        transformer = self.model.transformer
        h = transformer.drop(transformer.wte(input_ids))
        attn_bias = None
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].to(h.dtype)
            attn_bias = (1.0 - mask) * torch.finfo(h.dtype).min

        past = iter(past_key_values if past_key_values is not None else [None] * expected_cache)
        present = []

        use_ckpt = self.grad_checkpoint and self.training and (not use_cache) and torch.is_grad_enabled()
        # Count unfolded calls, since a shared core layer runs once per pass.
        # The tail is released first in backward. Recompute never touches this counter.
        remaining = expected_cache

        def apply_range(a: int, b: int, state: torch.Tensor) -> torch.Tensor:
            nonlocal remaining
            cur_step = _loop_step_v3.get()
            for idx in range(a, b):
                lp = next(past)
                remaining -= 1
                if use_ckpt and remaining >= self.checkpoint_keep_last:
                    blk = transformer.h[idx]

                    def _blk_fn(s, _blk=blk, _step=cur_step):
                        tok = _loop_step_v3.set(_step)
                        try:
                            return _blk(s, layer_past=None, attention_mask=attn_bias, use_cache=False)[0]
                        finally:
                            _loop_step_v3.reset(tok)

                    state = grad_ckpt(_blk_fn, state, use_reentrant=False)
                else:
                    out = transformer.h[idx](
                        state,
                        layer_past=lp,
                        attention_mask=attn_bias,
                        use_cache=use_cache,
                    )
                    state = out[0]
                    if use_cache:
                        present.append(out[1])
            return state

        moe_aux_total = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        moe_z_total = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        moe_calls = 0
        moe_max_frac = 0.0
        moe_cv_sum = 0.0

        def apply_extra_adapter(state: torch.Tensor, pass_t: int, slot: int) -> torch.Tensor:
            nonlocal moe_aux_total, moe_z_total, moe_calls, moe_max_frac, moe_cv_sum
            extra_idx = min(pass_t - 1, max(0, self.k - 2))
            if self.loop_moe is not None:
                if self.moe_per_pass == 1 and slot == 0:
                    return state
                m_idx = extra_idx * self.moe_per_pass + (slot if self.moe_per_pass == 2 else 0)
                moe_mod = self.loop_moe[m_idx]
                delta, aux_l, z_l, fracs = moe_mod(state)
                moe_aux_total = moe_aux_total + aux_l
                moe_z_total = moe_z_total + z_l
                moe_calls += 1
                moe_max_frac = max(moe_max_frac, float(fracs.max().item()))
                mean_f = float(fracs.mean().item())
                std_f = float(fracs.std(unbiased=False).item())
                moe_cv_sum += std_f / max(mean_f, 1e-6)
                return state + delta
            if self.loop_ffn is not None:
                if self.ffn_adapters_per_pass == 1 and slot == 0:
                    return state
                f_idx = extra_idx * self.ffn_adapters_per_pass + (slot if self.ffn_adapters_per_pass == 2 else 0)
                return state + self.loop_ffn[f_idx](state)
            return state

        tok_lora = _lora_enabled_v3.set(True)
        tok_step = _loop_step_v3.set(0)
        loop_states = []
        history = []
        try:
            # Prelude (L1 .. core_lo-1)
            h0 = apply_range(0, start_idx, h)
            history.append(h0)

            # First pass t = 0 (strictly unperturbed pretrained core at Step 0)
            x0 = h0 + self.step_emb[0] if self.step_emb is not None else h0
            h = apply_range(start_idx, hi, x0)
            history.append(h)
            if return_loop_states:
                loop_states.append(h)

            # Extra loop passes t = 1 .. kk-1
            for t in range(1, kk):
                _loop_step_v3.set(t)
                extra_idx = min(t - 1, max(0, self.k - 2))
                x = h
                if self.hyper_weights is not None:
                    # Mix prelude h0 and earlier pass outputs (strictly 0 at Step 0)
                    w_row = self.hyper_weights[extra_idx]
                    n_hist = min(len(history) - 1, w_row.numel())
                    for j in range(n_hist):
                        x = x + w_row[j].to(x.dtype) * history[j]
                if self.loop_bridge is not None:
                    br_idx = 0 if self.bridge_shared else extra_idx
                    x = x + self.loop_bridge[br_idx](x)
                if self.step_emb is not None:
                    x = x + self.step_emb[min(t, self.k - 1)]

                # First half of core -> optional mid-pass adapter -> second half of core -> end-of-pass adapter
                h = apply_range(start_idx, mid_idx, x)
                h = apply_extra_adapter(h, t, slot=0)
                h = apply_range(mid_idx, hi, h)
                h = apply_extra_adapter(h, t, slot=1)

                history.append(h)
                if return_loop_states:
                    loop_states.append(h)

            # Coda (core_hi+1 .. n_layers)
            _loop_step_v3.set(0)
            h = apply_range(hi, self.n_layers, h)
            logits = self.model.lm_head(transformer.ln_f(h)).float()

            cache = None
            if use_cache:
                cache = LayoutCacheV2(present)
                cache.geometry = geom

            output = CausalLMOutputWithPast(logits=logits, past_key_values=cache)
            if return_loop_states:
                output.loop_states = loop_states
                output.final_hidden = h
            if moe_calls > 0:
                output.moe_aux_loss = moe_aux_total / moe_calls
                output.moe_z_loss = moe_z_total / moe_calls
                self._last_moe_stats = {
                    "moe/max_expert_frac": moe_max_frac,
                    "moe/load_cv": moe_cv_sum / moe_calls,
                }
            else:
                output.moe_aux_loss = None
                output.moe_z_loss = None
            return output
        finally:
            _loop_step_v3.reset(tok_step)
            _lora_enabled_v3.reset(tok_lora)


def build_width_expanded_small_model(small_cls, small_path, *, target_embd: int = 1536, target_heads: int = 24):
    """Exact Step-0 function-preserving width expansion of ProGen2-small (d=1024/16h -> d=1536/24h).

    Exploits ProGenAttention's `mp_num=8`:
    - Original small: 16 heads = 8 chunks * 2 heads/chunk (head_dim=64, rotary_dim=32, FFN=4096)
    - Expanded small: 24 heads = 8 chunks * 3 heads/chunk (head_dim=64, rotary_dim=32, FFN=6144)
    - Uses `SplitExpandedLayerNorm` (extra_gate_init=1.0) so original 1024 dims stay bit-exact
      while new 512 dims carry non-zero activations from Step 0.
    - All projections writing INTO original 1024 dims or lm_head logits from new channels are
      strictly zero-initialized => Step-0 logits match `progen2-small` (< 1e-5) with ZERO saddle point!
    """
    src = small_cls.from_pretrained(small_path, local_files_only=True)
    d_old = src.config.n_embd
    h_old = src.config.n_head
    head_dim = d_old // h_old
    mp_num = 8
    if target_embd <= d_old or target_heads * head_dim != target_embd or target_heads % mp_num != 0:
        raise ValueError(f"Invalid expansion target_embd={target_embd}, target_heads={target_heads}")

    d_extra = target_embd - d_old
    f_old = src.config.n_inner if src.config.n_inner is not None else 4 * d_old
    f_new = 4 * target_embd
    old_h_per_mp = h_old // mp_num  # 2
    new_h_per_mp = target_heads // mp_num  # 3
    old_local = old_h_per_mp * head_dim  # 128
    new_local = new_h_per_mp * head_dim  # 192

    cfg = deepcopy(src.config)
    cfg.n_embd = target_embd
    cfg.n_head = target_heads
    cfg.n_inner = f_new
    dst = small_cls(cfg)

    g = torch.Generator().manual_seed(42)
    with torch.no_grad():
        # 1. Token embeddings: exact copy on [:d_old], small non-zero random init on [d_old:]
        dst.transformer.wte.weight[:, :d_old].copy_(src.transformer.wte.weight)
        dst.transformer.wte.weight[:, d_old:].normal_(mean=0.0, std=0.02, generator=g)

        # 2. Final LN & LM head
        dst.transformer.ln_f = SplitExpandedLayerNorm(src.transformer.ln_f, d_extra, extra_gate_init=1.0)
        dst.lm_head.weight[:, :d_old].copy_(src.lm_head.weight)
        dst.lm_head.weight[:, d_old:].zero_()
        dst.lm_head.bias.copy_(src.lm_head.bias)

        # 3. Transformer blocks
        for sb, db in zip(src.transformer.h, dst.transformer.h):
            db.ln_1 = SplitExpandedLayerNorm(sb.ln_1, d_extra, extra_gate_init=1.0)

            # Attention qkv_proj [3*D, D] partitioned by mp_num=8 chunks of [Q, V, K]
            s_qkv = sb.attn.qkv_proj.weight
            d_qkv = db.attn.qkv_proj.weight
            d_qkv.zero_()
            for m in range(mp_num):
                for c in range(3):
                    s_lo = m * 3 * old_local + c * old_local
                    d_lo = m * 3 * new_local + c * new_local
                    # Copy original 2 heads (reading only [:d_old]; extra inputs zeroed at Step 0)
                    d_qkv[d_lo : d_lo + old_local, :d_old].copy_(s_qkv[s_lo : s_lo + old_local, :d_old])
                    # Init new head(s) in chunk m across all target_embd inputs
                    d_qkv[d_lo + old_local : d_lo + new_local, :].normal_(mean=0.0, std=0.02, generator=g)

            # Attention out_proj [D, D] (head order matches chunk_0[h0..h2], chunk_1[h0..h2], ...)
            s_out = sb.attn.out_proj.weight
            d_out = db.attn.out_proj.weight
            d_out.zero_()
            for m in range(mp_num):
                s_c = m * old_local
                d_c = m * new_local
                # Original heads -> original 1024 residual dims (exact!)
                d_out[:d_old, d_c : d_c + old_local].copy_(s_out[:d_old, s_c : s_c + old_local])
                # New heads -> new 512 residual dims (small non-zero init so new channels stay alive;
                # [:d_old, new_cols] stays strictly 0.0 so Step-0 original dims are untouched!)
                d_out[d_old:, d_c + old_local : d_c + new_local].normal_(mean=0.0, std=0.01, generator=g)

            # MLP fc_in [4D, D] + bias
            db.mlp.fc_in.weight.zero_()
            db.mlp.fc_in.bias.zero_()
            db.mlp.fc_in.weight[:f_old, :d_old].copy_(sb.mlp.fc_in.weight)
            db.mlp.fc_in.bias[:f_old].copy_(sb.mlp.fc_in.bias)
            db.mlp.fc_in.weight[f_old:, :].normal_(mean=0.0, std=0.02, generator=g)

            # MLP fc_out [D, 4D] + bias
            db.mlp.fc_out.weight.zero_()
            db.mlp.fc_out.bias.zero_()
            db.mlp.fc_out.weight[:d_old, :f_old].copy_(sb.mlp.fc_out.weight)
            db.mlp.fc_out.bias[:d_old].copy_(sb.mlp.fc_out.bias)
            # New MLP neurons -> new 512 residual dims (non-zero init); [:d_old, f_old:] stays 0.0!
            db.mlp.fc_out.weight[d_old:, f_old:].normal_(mean=0.0, std=0.01, generator=g)

    del src
    return dst


def build_width_expanded_small_loop(
    small_cls,
    small_path,
    *,
    target_embd: int = 1536,
    target_heads: int = 24,
    **loop_kwargs,
) -> ProGenLoopV3:
    """Build a Step-0 function-preserving width-expanded ProGen2-small wrapped in ProGenLoopV3."""
    expanded = build_width_expanded_small_model(
        small_cls, small_path, target_embd=target_embd, target_heads=target_heads
    )
    return ProGenLoopV3(expanded, **loop_kwargs)


def warm_start_v3_from_v2(v2_state_dict: dict, target_v3: ProGenLoopV3, *, upcycle_moe_noise: float = 1e-3) -> dict:
    """Warm-start a `ProGenLoopV3` model from a trained `ProGenLoopV2` checkpoint (e.g. v06 k4-36L-1b).

    - Copies matching backbone weights, DepthLN, DepthLoRA, base_scales, step_emb, and SwiGLU.
    - For deeper `k` (`k_new > k_old`): leaves new step slots `t >= k_old` at their exact zero init.
    - For Sparse MoE (`loop_moe`): upcycles dense `loop_ffn` weights into every expert with tiny
      symmetry-breaking noise on `gate_up` while keeping exact function preservation on matched slots.
    """
    dst_sd = target_v3.state_dict()
    copied = 0
    upcycled = 0
    g = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for name, dst_t in dst_sd.items():
            if name in v2_state_dict:
                src_t = v2_state_dict[name]
                if src_t.shape == dst_t.shape:
                    dst_t.copy_(src_t.to(dst_t.dtype))
                    copied += 1
                elif name == "step_emb" and src_t.ndim == 2 and src_t.shape[1] == dst_t.shape[1]:
                    n_copy = min(src_t.shape[0], dst_t.shape[0])
                    dst_t[:n_copy].copy_(src_t[:n_copy].to(dst_t.dtype))
                    copied += 1
        # Optional Sparse Upcycling from dense loop_ffn -> loop_moe experts
        if target_v3.loop_moe is not None:
            for m_idx, moe in enumerate(target_v3.loop_moe):
                src_pass = m_idx // target_v3.moe_per_pass
                src_ln_w = v2_state_dict.get(f"loop_ffn.{src_pass}.ln.weight")
                src_ln_b = v2_state_dict.get(f"loop_ffn.{src_pass}.ln.bias")
                src_gu = v2_state_dict.get(f"loop_ffn.{src_pass}.gate_up.weight")
                src_dn = v2_state_dict.get(f"loop_ffn.{src_pass}.down.weight")
                if src_gu is not None and src_dn is not None and src_gu.shape == moe.experts[0].gate_up.weight.shape:
                    if src_ln_w is not None:
                        moe.ln.weight.copy_(src_ln_w.to(moe.ln.weight.dtype))
                        moe.ln.bias.copy_(src_ln_b.to(moe.ln.bias.dtype))
                    for exp in moe.experts:
                        noise = torch.randn(src_gu.shape, generator=g, dtype=torch.float32) * upcycle_moe_noise
                        exp.gate_up.weight.copy_((src_gu.float() + noise).to(exp.gate_up.weight.dtype))
                        exp.down.weight.copy_((src_dn.float() / max(target_v3.moe_per_pass, 1)).to(exp.down.weight.dtype))
                    upcycled += 1
    target_v3.load_state_dict(dst_sd, strict=True)
    return {"copied_tensors": copied, "upcycled_moe_blocks": upcycled}
