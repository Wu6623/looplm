"""Optional training paths for ProGen2 on Ascend. No changes to state dicts."""

from functools import lru_cache
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=8)
def _rope_tables(device, dtype, width, rotary):
    # Right-pad the rotary portion with the identity. The fused op then
    # reads and writes the whole head once, with no partial slice backward.
    with torch.inference_mode(False), torch.no_grad():
        inv = 1.0 / (10000 ** (torch.arange(0, rotary, 2, device="cpu") / rotary))
        phase = torch.outer(torch.arange(2048, device="cpu"), inv).to(device).float()
        shape = (1, 2048, 1, width)
        s = F.pad(phase.sin().repeat_interleave(2, 1), (0, width - rotary)).reshape(shape)
        c = F.pad(phase.cos().repeat_interleave(2, 1), (0, width - rotary), value=1.0).reshape(shape)
        return c.to(dtype), s.to(dtype), (-s).to(dtype)


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s, neg_s):
        import torch_npu

        ctx.save_for_backward(c, neg_s)
        return torch_npu.npu_rotary_mul(x, c, s, "interleave")

    @staticmethod
    def backward(ctx, grad):
        import torch_npu

        c, neg_s = ctx.saved_tensors
        # Rotation's transpose is its inverse. Tables have no gradients.
        return torch_npu.npu_rotary_mul(grad.contiguous(), c, neg_s, "interleave"), None, None, None


@lru_cache(maxsize=4)
def _causal(device):
    with torch.inference_mode(False), torch.no_grad():
        return torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device=device), diagonal=1)


@lru_cache(maxsize=32)
def _small_causal(device, length):
    with torch.inference_mode(False), torch.no_grad():
        return _causal(device)[:length, :length].contiguous()


def _attention(
    self,
    hidden_states,
    attention_mask=None,
    layer_past=None,
    head_mask=None,
    use_cache=False,
    output_attentions=False,
):
    if (
        not self.fused_rope
        or (not self.fast_teacher and (not self.training or not torch.is_grad_enabled()))
        or attention_mask is not None
        or layer_past is not None
        or head_mask is not None
        or use_cache
        or output_attentions
        or hidden_states.device.type != "npu"
        or hidden_states.shape[1] > 2048
    ):
        return self._unfused_forward(
            hidden_states,
            attention_mask=attention_mask,
            layer_past=layer_past,
            head_mask=head_mask,
            use_cache=use_cache,
            output_attentions=output_attentions,
        )
    import torch_npu

    b, length, d = hidden_states.shape
    n, width = self.num_attention_heads, self.head_dim
    plan = getattr(self, "attention_plan", "default")
    head_first = False
    qkv = self.qkv_proj(hidden_states)
    if (
        getattr(self, "packed_rotary", False)
        and qkv.dtype == torch.float16
        and d == 1024
        and width == 64
        and n == 16
        and 0 < b * length < 2**19
        and qkv.is_contiguous()
        and qkv.data_ptr() % 32 == 0
    ):
        from progen_loop.student_kernels import PackedRotary

        head_first = plan == "heads" and length >= 256
        q, k, v = PackedRotary.apply(qkv, self.rotary_dim, head_first)
    else:
        # ProGen packs Q, V, K for each of eight model-parallel groups.
        q, v, k = (a.reshape(b, length, n, width) for a in qkv.view(b, length, 8, 3, d // 8).unbind(3))
        dtype = torch.float32 if self.fast_teacher else q.dtype
        table = _rope_tables(q.device, dtype, width, self.rotary_dim)
        args = [t[:, :length] for t in table]
        if self.fast_teacher:
            # Match the original teacher's FP32 phase table and rotation.
            # SDPA and BSND attention expect Q, K and V in the same dtype.
            with torch.autocast("npu", enabled=False):
                q = _Rotate.apply(q.float(), *args).to(v.dtype)
                k = _Rotate.apply(k.float(), *args).to(v.dtype)
        else:
            q = _Rotate.apply(q, *args)
            k = _Rotate.apply(k, *args)
    # A dense mask helps at these aligned lengths. Odd short lengths
    # are substantially faster with the original compressed mask.
    if head_first:
        from progen_loop.student_attention import HeadAttention

        mask = _small_causal(q.device, length) if length == 256 else _causal(q.device)
        y = HeadAttention.apply(q, k, v, mask, 0 if length == 256 else 2)
    elif plan != "default" and length in (128, 256):
        y = torch_npu.npu_fusion_attention(
            q, k, v, n, "BSND", scale=width**-0.5, atten_mask=_small_causal(q.device, length), sparse_mode=0
        )[0]
    else:
        y = torch_npu.npu_fusion_attention(
            q, k, v, n, "BSND", scale=width**-0.5, atten_mask=_causal(q.device), sparse_mode=2
        )[0]
    return self.resid_dropout(self.out_proj(y.reshape(b, length, d))), None


def _shared_cast(layer, inputs, output):
    # Both QKV and the MLP read the same normalized hidden state.
    if (
        layer.training
        and torch.is_grad_enabled()
        and output.device.type == "npu"
        and torch.is_autocast_enabled("npu")
    ):
        return output.to(torch.get_autocast_dtype("npu"))
    return output


def configure(
    student,
    *,
    rope=False,
    fold=False,
    swiglu=False,
    share_ln_cast=False,
    packed_rotary=False,
    attention_plan="default",
    remat_gelu=False,
    gemm_plan="default",
):
    from progen_loop.loop_v3 import HybridDepthLoRALinear

    for sub in student.modules():
        if isinstance(sub, HybridDepthLoRALinear):
            if fold and not isinstance(sub.dropout, nn.Identity):
                raise ValueError("LoRA folding requires zero LoRA dropout")
            sub.fold_train = fold
            sub.gemm_plan = gemm_plan
    if student.loop_ffn is not None:
        for adapter in student.loop_ffn:
            adapter.train_npu_swiglu = swiglu
    for block in student.model.transformer.h:
        ln = block.ln_1
        handle = getattr(ln, "_shared_cast_handle", None)
        if share_ln_cast and handle is None:
            ln._shared_cast_handle = ln.register_forward_hook(_shared_cast)
        elif handle is not None and not share_ln_cast:
            handle.remove()
            del ln._shared_cast_handle
        if remat_gelu and not hasattr(block.mlp, "_normal_mlp"):
            from progen_loop.student_ffn import remat_mlp

            block.mlp._normal_mlp = block.mlp.forward
            block.mlp.forward = MethodType(remat_mlp, block.mlp)
        elif not remat_gelu and hasattr(block.mlp, "_normal_mlp"):
            block.mlp.forward = block.mlp._normal_mlp
            del block.mlp._normal_mlp
        block.attn.packed_rotary = packed_rotary
        block.attn.attention_plan = attention_plan
    _configure_attention(student.model, rope, False)


def configure_teacher(model):
    from progen_loop.teacher_table import TeacherTableGELU

    if model.config.activation_function != "gelu_new" or model.training:
        raise ValueError("Expected a frozen gelu_new distillation teacher")
    blocks = model.transformer.h
    shared = TeacherTableGELU(blocks[0].mlp.act, blocks[0].mlp.fc_in.weight.device)
    for block in blocks:
        block.mlp.act = shared
    _configure_attention(model, True, True)


def check_and_configure_teacher(model, ids, *, layers):
    """Run inside the teacher inference/autocast context, once per rank."""
    import torch.distributed as dist

    def targets():
        out = model(ids, use_cache=False, output_hidden_states=bool(layers))
        return [out.logits] + [out.hidden_states[i] for i in layers]

    original = [b.mlp.act for b in model.transformer.h]
    reference = targets()
    configure_teacher(model)
    candidate = targets()
    # Compare bytes, including the sign of zero, before any update.
    ok = all(
        torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        for x, y in zip(reference, candidate, strict=True)
    )
    if dist.is_available() and dist.is_initialized():
        with torch.inference_mode(False):
            failures = torch.tensor(int(not ok), dtype=torch.int32, device=ids.device)
        dist.all_reduce(failures, op=dist.ReduceOp.SUM)
        ok = failures.item() == 0
    if not ok:
        for block, act in zip(model.transformer.h, original, strict=True):
            block.mlp.act = act
        _configure_attention(model, False, True)
    return ok


def _configure_attention(model, rope, teacher):
    for layer in model.transformer.h:
        attn = layer.attn
        if rope and not hasattr(attn, "_unfused_forward"):
            if (
                attn.head_dim not in (64, 96)
                or attn.num_attention_heads % 8
                or not attn.rotary_dim
                or attn.rotary_dim % 2
                or attn.rotary_dim > attn.head_dim
            ):
                raise ValueError("Unsupported head geometry for the ProGen2 NPU RoPE path")
            attn._unfused_forward = attn.forward
            attn.forward = MethodType(_attention, attn)
        attn.fused_rope = rope
        attn.fast_teacher = teacher
