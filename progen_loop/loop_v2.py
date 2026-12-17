"""v06 Looped Transformer architectures for closing the ProGen2-small -> medium gap.

Supports:
1. Non-vanishing residual loop transitions (per-step learnable scale + Post-LN + input injection + step embeddings).
2. Iteration-specific (depth-wise) LoRA across arbitrary layer spans (Relaxed Recursive Transformer).
3. Optional parallel SwiGLU FFN bypass adapters inside the loop.
4. Fast PyTorch SDPA causal attention patch for training (exact match on right-padded causal LM).
5. Top-down SVD-initialized Relaxed Recursive compression from ProGen2-medium (middle-cycle tying).
6. Intermediate loop hidden states for hidden-state alignment distillation and deep supervision.
"""

from contextvars import ContextVar
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast

_loop_step = ContextVar("progen_loop_v2_step", default=0)
_lora_enabled = ContextVar("progen_loop_v2_lora", default=True)


class LayoutCacheV2(tuple):
    """KV cache tagged with loop geometry (core_layers, k)."""


class DepthLayerNorm(nn.Module):
    """Per-iteration LayerNorm initialized identically from a pretrained LayerNorm."""

    def __init__(self, base_ln, *, num_steps=1):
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

    def set_step_state(self, step_idx, src_ln):
        with torch.no_grad():
            self.weights[step_idx].copy_(src_ln.weight.detach())
            self.biases[step_idx].copy_(src_ln.bias.detach())

    def forward(self, x):
        idx = min(_loop_step.get(), self.num_steps - 1)
        return F.layer_norm(x, self.normalized_shape, self.weights[idx], self.biases[idx], self.eps)


class DepthLoRALinear(nn.Module):
    """Linear layer with either shared or per-iteration (depth-wise) LoRA adapters.

    When `gated_extra_base=True` (used on out_proj/fc_out for gate_mode='reslora'),
    extra loop passes t >= 1 scale the base linear output by a zero-initialized per-channel
    vector `base_scales[t-1]` while keeping LoRA at full 1.0x gradient from step 1.
    """

    def __init__(
        self,
        base,
        *,
        num_steps=1,
        rank=16,
        alpha=32.0,
        shared=False,
        dropout=0.0,
        gated_extra_base=False,
        num_base_scales=0,
        base_scale_init=0.0,
        extra_only=False,
    ):
        super().__init__()
        self.base = base
        self.extra_only = bool(extra_only)
        eff_steps = max(1, int(num_steps) - 1) if self.extra_only else int(num_steps)
        self.num_steps = 1 if shared else eff_steps
        self.shared = bool(shared)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        in_f, out_f = base.in_features, base.out_features
        dtype, device = base.weight.dtype, base.weight.device
        self.lora_a = nn.ParameterList([
            nn.Parameter(torch.empty(self.rank, in_f, dtype=dtype, device=device))
            for _ in range(self.num_steps)
        ])
        self.lora_b = nn.ParameterList([
            nn.Parameter(torch.zeros(out_f, self.rank, dtype=dtype, device=device))
            for _ in range(self.num_steps)
        ])
        for param in self.lora_a:
            nn.init.kaiming_uniform_(param, a=math.sqrt(5))
        n_bs = int(num_base_scales) if num_base_scales > 0 else max(0, int(num_steps) - 1)
        if gated_extra_base and n_bs > 0:
            self.base_scales = nn.ParameterList([
                nn.Parameter(torch.full((out_f,), float(base_scale_init), dtype=dtype, device=device))
                for _ in range(n_bs)
            ])
        else:
            self.base_scales = None

    def set_svd_init(self, step_idx, delta_weight):
        """Initialize step `step_idx` LoRA (A, B) from truncated SVD of `delta_weight` [out, in]."""
        with torch.no_grad():
            mat = delta_weight.float()
            if torch.cuda.is_available():
                mat = mat.cuda()
            u, s, vh = torch.linalg.svd(mat, full_matrices=False)
            r = min(self.rank, s.shape[0])
            root_s = s[:r].sqrt()
            b = (u[:, :r] * root_s.unsqueeze(0)).to(self.lora_b[step_idx].device)
            a = (root_s.unsqueeze(1) * vh[:r, :]).to(self.lora_a[step_idx].device)
            self.lora_a[step_idx].zero_()
            self.lora_b[step_idx].zero_()
            self.lora_a[step_idx][:r, :].copy_(a.to(self.lora_a[step_idx].dtype))
            self.lora_b[step_idx][:, :r].copy_((b / self.scale).to(self.lora_b[step_idx].dtype))

    def forward(self, inputs):
        step = _loop_step.get()
        out = self.base(inputs)
        if self.base_scales is not None and step >= 1:
            bs = self.base_scales[min(step - 1, len(self.base_scales) - 1)]
            out = out * bs
        if not _lora_enabled.get():
            return out
        if self.extra_only:
            if step == 0:
                return out
            idx = 0 if self.shared else min(step - 1, self.num_steps - 1)
        else:
            idx = 0 if self.shared else min(step, self.num_steps - 1)
        h = self.dropout(inputs)
        a = self.lora_a[idx]
        b = self.lora_b[idx]
        delta = F.linear(F.linear(h, a), b)
        return out + self.scale * delta


class ParallelSwiGLUAdapter(nn.Module):
    """Lightweight parallel SwiGLU FFN residual adapter, zero-initialized at output."""

    def __init__(self, n_embd, mid_dim=1024):
        super().__init__()
        self.ln = nn.LayerNorm(n_embd)
        self.train_npu_swiglu = False
        self.gate_up = nn.Linear(n_embd, 2 * mid_dim, bias=False)
        self.down = nn.Linear(mid_dim, n_embd, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x):
        h = self.ln(x)
        gu = self.gate_up(h)
        if (self.train_npu_swiglu and self.training and torch.is_grad_enabled()
                and gu.device.type == "npu"):
            import torch_npu
            return self.down(torch_npu.npu_swiglu(gu, dim=-1))
        g, u = gu.chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


def patch_fast_sdpa(model, enabled=True):
    """Monkey-patch ProGenAttention._attn to use Flash/cuDNN SDPA for right-padded causal training.

    Mathematically identical to ProGenAttention._attn for all non-padding query positions under
    right-padding because causal attention is strictly lower-triangular (queries i < len never
    attend to padding positions j >= len). Disabled automatically whenever layer_past or head_mask
    is passed, or when `enabled=False`.
    """
    for block in model.transformer.h:
        attn = block.attn
        if not hasattr(attn, "_orig_attn"):
            attn._orig_attn = attn._attn
        if not enabled:
            attn._attn = attn._orig_attn
            continue

        def _make_fast(a):
            def _fast_attn(query, key, value, attention_mask=None, head_mask=None):
                if head_mask is not None or query.size(-2) != key.size(-2):
                    return a._orig_attn(query, key, value, attention_mask, head_mask)
                # Under right-padding, causal mask alone is exact for all valid prefix positions.
                # ProGen RoPE upcasts q/k to fp32 while v stays bf16; align dtypes for Flash/cuDNN SDPA.
                q = query.to(value.dtype)
                k = key.to(value.dtype)
                out = F.scaled_dot_product_attention(
                    q,
                    k,
                    value,
                    attn_mask=None,
                    dropout_p=0.0,
                    is_causal=True,
                )
                return out, None

            return _fast_attn

        attn._attn = _make_fast(attn)


class ProGenLoopV2(nn.Module):
    """Upgraded Looped Transformer with fixed non-vanishing transitions & depth-wise LoRA."""

    def __init__(
        self,
        model,
        *,
        core_layers=(3, 8),
        k=3,
        loop_style="cycle",
        local_group_size=2,
        lora_layers=None,
        lora_rank=32,
        lora_alpha=64.0,
        lora_shared=False,
        extra_only_lora=False,
        lora_dropout=0.0,
        freeze_backbone=False,
        gate_mode="scale",
        alpha_init=0.0,
        beta_init=0.1,
        use_beta=True,
        use_step_emb=True,
        depth_ln=True,
        ffn_adapter_dim=0,
        ffn_adapter_per_step=True,
    ):
        super().__init__()
        self.model = model
        n_layers = len(model.transformer.h)
        lo, hi = core_layers
        if not (1 <= lo <= hi <= n_layers):
            raise ValueError(f"Invalid core_layers={core_layers} for {n_layers}-layer model")
        if k < 1:
            raise ValueError("k must be >= 1")
        self.core_layers = (int(lo), int(hi))
        self.w = int(hi - lo + 1)
        self.k = int(k)
        self.loop_style = str(loop_style)
        self.local_group_size = int(local_group_size)
        if self.loop_style not in ("cycle", "local"):
            raise ValueError(f"Unknown loop_style: {loop_style}")
        if self.loop_style == "local" and (self.local_group_size < 1 or self.w % self.local_group_size != 0):
            raise ValueError(f"core width w={self.w} must be divisible by local_group_size={self.local_group_size}")
        self.n_layers = n_layers
        self.n_embd = model.config.n_embd
        self.gate_mode = gate_mode
        self.use_step_emb = bool(use_step_emb)
        self.use_beta = bool(use_beta)
        self.freeze_backbone = bool(freeze_backbone)

        if freeze_backbone:
            self.model.requires_grad_(False)
        else:
            self.model.requires_grad_(True)

        # Optional per-iteration LayerNorm on looped core blocks (tiny params, big depth specialization)
        if depth_ln and self.k > 1:
            for layer_idx in range(lo, hi + 1):
                block = self.model.transformer.h[layer_idx - 1]
                block.ln_1 = DepthLayerNorm(block.ln_1, num_steps=self.k)

        # Install LoRA adapters
        if lora_rank > 0:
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
                        wrapped = DepthLoRALinear(
                            base_lin,
                            num_steps=n_steps,
                            rank=lora_rank,
                            alpha=lora_alpha,
                            shared=lora_shared or (not is_core),
                            dropout=lora_dropout,
                            gated_extra_base=gated_base,
                            num_base_scales=self.k - 1 if gated_base else 0,
                            base_scale_init=alpha_init,
                            extra_only=eo,
                        )
                        setattr(module, name, wrapped)

        # Transition modules for extra loop iterations t = 1 .. k-1
        extra = max(0, self.k - 1)
        self.step_emb = nn.Parameter(torch.zeros(self.k, self.n_embd)) if (use_step_emb and self.k > 1) else None
        self.beta = (
            nn.Parameter(torch.full((extra,), 0.0 if gate_mode == "reslora" else float(beta_init)))
            if (extra > 0 and gate_mode != "direct" and self.use_beta and self.loop_style == "cycle")
            else None
        )
        if extra > 0:
            if gate_mode == "scale":
                self.post_ln = nn.ModuleList([nn.LayerNorm(self.n_embd) for _ in range(extra)])
                self.alpha = nn.ParameterList([
                    nn.Parameter(torch.full((self.n_embd,), float(alpha_init))) for _ in range(extra)
                ])
            elif gate_mode in ("direct", "reslora"):
                # Direct residual pass (SVD-RRT) or per-block gated base + full-grad DepthLoRA (reslora)
                self.post_ln = None
                self.alpha = None
            elif gate_mode == "tanh":
                self.post_ln = nn.ModuleList([nn.LayerNorm(self.n_embd) for _ in range(extra)])
                self.alpha = nn.ParameterList([
                    nn.Parameter(torch.full((self.n_embd,), float(alpha_init))) for _ in range(extra)
                ])
            else:
                raise ValueError(f"Unknown gate_mode: {gate_mode}")
        else:
            self.post_ln = None
            self.alpha = None

        # Optional parallel SwiGLU FFN adapters inside the loop
        self.ffn_adapter_dim = int(ffn_adapter_dim)
        self.ffn_adapter_per_step = bool(ffn_adapter_per_step)
        self.extra_only_ffn = bool(extra_only_lora and self.k > 1 and self.loop_style == "cycle")
        if self.ffn_adapter_dim > 0 and self.k > 1:
            if self.loop_style == "local":
                n_adapters = (self.w // self.local_group_size) if self.ffn_adapter_per_step else 1
            elif self.extra_only_ffn:
                n_adapters = (self.k - 1) if self.ffn_adapter_per_step else 1
            else:
                n_adapters = self.k if self.ffn_adapter_per_step else 1
            self.loop_ffn = nn.ModuleList([
                ParallelSwiGLUAdapter(self.n_embd, self.ffn_adapter_dim) for _ in range(n_adapters)
            ])
        else:
            self.loop_ffn = None

    def effective_layers(self, k=None):
        kk = self.k if k is None else int(k)
        return self.n_layers + (kk - 1) * self.w

    def parameter_groups(self, backbone_lr, new_lr, weight_decay=0.01, gate_lr_mult=10.0):
        """Split backbone vs new params vs loop gates, disabling weight decay on 1D params."""
        bb_decay, bb_nodecay, new_decay, new_nodecay, gate_params = [], [], [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(("alpha.", "beta")) or ".base_scales." in name:
                gate_params.append(p)
                continue
            is_new = (
                "lora_a" in name
                or "lora_b" in name
                or "ln_1.weights" in name
                or "ln_1.biases" in name
                or name.startswith(("step_emb", "post_ln", "loop_ffn"))
            )
            no_decay = p.ndim <= 1 or name.endswith(".bias") or "ln_" in name or "post_ln" in name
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

    def diagnostics(self):
        stats = {}
        if self.beta is not None:
            for i, b in enumerate(self.beta.detach().float().tolist(), start=1):
                stats[f"loop/beta_t{i}"] = b
        if self.alpha is not None:
            for i, a in enumerate(self.alpha, start=1):
                af = a.detach().float()
                if self.gate_mode == "tanh":
                    af = af.tanh()
                stats[f"loop/alpha_abs_mean_t{i}"] = af.abs().mean().item()
                stats[f"loop/alpha_mean_t{i}"] = af.mean().item()
        if self.gate_mode == "reslora" and self.k > 1:
            bs_by_t = [[] for _ in range(self.k - 1)]
            for mod in self.modules():
                if isinstance(mod, DepthLoRALinear) and mod.base_scales is not None:
                    for t_idx, p in enumerate(mod.base_scales):
                        bs_by_t[t_idx].append(p.detach().float().abs().mean().item())
            for t_idx, vals in enumerate(bs_by_t, start=1):
                if vals:
                    stats[f"loop/base_scale_abs_t{t_idx}"] = sum(vals) / len(vals)
        return stats

    def forward(
        self,
        input_ids,
        *,
        k=None,
        attention_mask=None,
        use_cache=False,
        past_key_values=None,
        return_loop_states=False,
    ):
        kk = self.k if k is None else int(k)
        lo, hi = self.core_layers
        start_idx = lo - 1
        expected_cache = self.n_layers + (kk - 1) * self.w
        geom = (self.core_layers, kk, self.loop_style, self.local_group_size)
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

        def apply_range(a, b, state):
            for idx in range(a, b):
                out = transformer.h[idx](
                    state,
                    layer_past=next(past),
                    attention_mask=attn_bias,
                    use_cache=use_cache,
                )
                state = out[0]
                if use_cache:
                    present.append(out[1])
            return state

        tok_lora = _lora_enabled.set(True)
        tok_step = _loop_step.set(0)
        loop_states = []
        try:
            # Prelude
            h0 = apply_range(0, start_idx, h)

            if self.loop_style == "local":
                # Stage-local looping: each adjacent group of size g loops kk times in its native subspace!
                g = self.local_group_size
                h = h0
                n_groups = self.w // g
                for grp_idx in range(n_groups):
                    g_a = start_idx + grp_idx * g
                    g_b = g_a + g
                    for t in range(kk):
                        _loop_step.set(t)
                        step_vec = self.step_emb[min(t, self.k - 1)] if self.step_emb is not None else 0.0
                        if t == 0 or self.gate_mode in ("direct", "reslora"):
                            x = h + step_vec if self.step_emb is not None else h
                            h = apply_range(g_a, g_b, x)
                        else:
                            idx = min(t - 1, max(0, self.k - 2))
                            x = h + step_vec if self.step_emb is not None else h
                            y = apply_range(g_a, g_b, x)
                            delta = self.post_ln[idx](y - x)
                            scale = self.alpha[idx].tanh() if self.gate_mode == "tanh" else self.alpha[idx]
                            h = h + scale * delta
                    if self.loop_ffn is not None:
                        ffn_idx = min(grp_idx, len(self.loop_ffn) - 1)
                        h = h + self.loop_ffn[ffn_idx](h)
                    if return_loop_states:
                        loop_states.append(h)
            else:
                # Cycle looping: loop full core (start_idx..hi) kk times
                x0 = h0 + self.step_emb[0] if self.step_emb is not None else h0
                h = apply_range(start_idx, hi, x0)
                if self.loop_ffn is not None and not self.extra_only_ffn:
                    h = h + self.loop_ffn[0](h)
                if return_loop_states:
                    loop_states.append(h)

                for t in range(1, kk):
                    _loop_step.set(t)
                    idx = min(t - 1, max(0, self.k - 2))
                    step_vec = self.step_emb[min(t, self.k - 1)] if self.step_emb is not None else 0.0
                    if self.gate_mode == "direct":
                        x = h + step_vec if self.step_emb is not None else h
                        h = apply_range(start_idx, hi, x)
                    elif self.gate_mode == "reslora":
                        x = h + (self.beta[idx] * h0 if self.beta is not None else 0.0) + step_vec
                        h = apply_range(start_idx, hi, x)
                    else:
                        x = h + (self.beta[idx] * h0 if self.beta is not None else 0.0) + step_vec
                        y = apply_range(start_idx, hi, x)
                        delta = self.post_ln[idx](y - x)
                        scale = self.alpha[idx].tanh() if self.gate_mode == "tanh" else self.alpha[idx]
                        h = h + scale * delta
                    if self.loop_ffn is not None:
                        ffn_idx = min((t - 1) if self.extra_only_ffn else t, len(self.loop_ffn) - 1)
                        h = h + self.loop_ffn[ffn_idx](h)
                    if return_loop_states:
                        loop_states.append(h)

            # Coda
            _loop_step.set(0)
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
            return output
        finally:
            _loop_step.reset(tok_step)
            _lora_enabled.reset(tok_lora)


def build_svd_rrt_from_medium(
    medium_cls,
    medium_path,
    *,
    num_core_layers=5,
    num_loops=5,
    prelude_layers=1,
    lora_rank=64,
    lora_alpha=64.0,
    init_strategy="copy_mid",
    loop_style="cycle",
):
    """Top-down SVD-initialized Relaxed Recursive Transformer from ProGen2-medium (27L -> P + w*k + C).

    - `init_strategy='copy_mid'` (recommended): initializes each shared core block to an INTACT real
      ProGen2-medium block (avoiding destructive averaging of permuted neurons), then initializes
      per-iteration LoRA adapters via truncated SVD of `(W_orig - W_shared)`!
    - `loop_style='cycle'`: middle-cycle sharing (Bae et al. ICLR 2025).
    - `loop_style='local'`: adjacent-block local sharing (each unique block repeats `k` times locally).
    """
    from copy import deepcopy

    teacher = medium_cls.from_pretrained(medium_path, local_files_only=True)
    total_teacher = len(teacher.transformer.h)
    mid_total = num_core_layers * num_loops
    coda_layers = total_teacher - prelude_layers - mid_total
    if prelude_layers < 0 or coda_layers < 0 or mid_total <= 0:
        raise ValueError(
            f"Invalid split prelude={prelude_layers} + {num_core_layers}*{num_loops} > {total_teacher}"
        )

    cfg = deepcopy(teacher.config)
    cfg.n_layer = prelude_layers + num_core_layers + coda_layers
    compact = medium_cls(cfg)

    def src_index(j, t):
        if loop_style == "local":
            return prelude_layers + j * num_loops + t
        return prelude_layers + t * num_core_layers + j

    with torch.no_grad():
        compact.transformer.wte.load_state_dict(teacher.transformer.wte.state_dict())
        compact.transformer.ln_f.load_state_dict(teacher.transformer.ln_f.state_dict())
        compact.lm_head.load_state_dict(teacher.lm_head.state_dict())
        for i in range(prelude_layers):
            compact.transformer.h[i].load_state_dict(teacher.transformer.h[i].state_dict())
        for i in range(coda_layers):
            compact.transformer.h[prelude_layers + num_core_layers + i].load_state_dict(
                teacher.transformer.h[prelude_layers + mid_total + i].state_dict()
            )

        center_t = num_loops // 2
        for j in range(num_core_layers):
            src_blocks = [teacher.transformer.h[src_index(j, t)] for t in range(num_loops)]
            if init_strategy == "copy_mid":
                compact.transformer.h[prelude_layers + j].load_state_dict(src_blocks[center_t].state_dict())
            elif init_strategy == "mean":
                dst_sd = compact.transformer.h[prelude_layers + j].state_dict()
                for key in dst_sd:
                    if dst_sd[key].is_floating_point():
                        stacked = torch.stack([b.state_dict()[key].float() for b in src_blocks], dim=0)
                        dst_sd[key].copy_(stacked.mean(dim=0).to(dst_sd[key].dtype))
                compact.transformer.h[prelude_layers + j].load_state_dict(dst_sd)
            else:
                raise ValueError(f"Unknown init_strategy: {init_strategy}")

    core_lo = prelude_layers + 1
    core_hi = prelude_layers + num_core_layers
    student = ProGenLoopV2(
        compact,
        core_layers=(core_lo, core_hi),
        k=num_loops,
        loop_style=loop_style,
        local_group_size=1,
        lora_layers=list(range(core_lo, core_hi + 1)),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_shared=False,
        freeze_backbone=False,
        gate_mode="direct",
        use_step_emb=True,
    )

    # Truncated SVD initialization of per-iteration LoRA adapters + exact per-step LayerNorm copy
    for j in range(num_core_layers):
        dst_block = student.model.transformer.h[prelude_layers + j]
        for t in range(num_loops):
            src_block = teacher.transformer.h[src_index(j, t)]
            if isinstance(dst_block.ln_1, DepthLayerNorm):
                dst_block.ln_1.set_step_state(t, src_block.ln_1)
            if lora_rank > 0:
                for (d_mod, s_mod, names) in (
                    (dst_block.attn, src_block.attn, ("qkv_proj", "out_proj")),
                    (dst_block.mlp, src_block.mlp, ("fc_in", "fc_out")),
                ):
                    for name in names:
                        lora_lin = getattr(d_mod, name)
                        delta = getattr(s_mod, name).weight.detach() - lora_lin.base.weight.detach()
                        if delta.abs().max().item() == 0.0:
                            with torch.no_grad():
                                lora_lin.lora_b[t].zero_()
                        else:
                            lora_lin.set_svd_init(t, delta)

    del teacher
    return student


def build_pruned_medium_loop(
    medium_cls,
    medium_path,
    *,
    layer_indices,
    core_layers,
    k=4,
    loop_style="cycle",
    local_group_size=1,
    lora_rank=64,
    lora_alpha=128.0,
    extra_only_lora=False,
    gate_mode="reslora",
    alpha_init=0.0,
    use_beta=False,
    ffn_adapter_dim=0,
):
    """Build a compact d=1536 Looped Transformer from an intact subset of ProGen2-medium layers.

    Unlike destructive weight averaging, every kept block preserves its exact pretrained
    350B-token ProGen2-medium weights (especially intact prelude + intact coda), while the
    middle core loops `k` times via saddle-free `reslora` + Depth-wise LoRA + DepthLN.
    """
    from copy import deepcopy

    teacher = medium_cls.from_pretrained(medium_path, local_files_only=True)
    cfg = deepcopy(teacher.config)
    cfg.n_layer = len(layer_indices)
    compact = medium_cls(cfg)
    with torch.no_grad():
        compact.transformer.wte.load_state_dict(teacher.transformer.wte.state_dict())
        compact.transformer.ln_f.load_state_dict(teacher.transformer.ln_f.state_dict())
        compact.lm_head.load_state_dict(teacher.lm_head.state_dict())
        for dst_i, src_i in enumerate(layer_indices):
            compact.transformer.h[dst_i].load_state_dict(teacher.transformer.h[src_i].state_dict())
    del teacher
    return ProGenLoopV2(
        compact,
        core_layers=core_layers,
        k=k,
        loop_style=loop_style,
        local_group_size=local_group_size,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_shared=False,
        extra_only_lora=extra_only_lora,
        freeze_backbone=False,
        gate_mode=gate_mode,
        alpha_init=alpha_init,
        use_beta=use_beta,
        use_step_emb=True,
        depth_ln=True,
        ffn_adapter_dim=ffn_adapter_dim,
    )
