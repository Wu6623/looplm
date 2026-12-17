"""Shape-specific FP16 student projections for folded A4 training."""

from functools import lru_cache
import torch
from torch.nn import functional as F


@lru_cache(maxsize=8)
def _zero(device):
    with torch.inference_mode(False), torch.no_grad():
        return torch.zeros(1024, dtype=torch.float16, device=device)


class _Expansion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        return F.linear(x, w, bias)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.reshape(-1, w.size(0))
        dx = (g @ w).view_as(x)
        # The zero addend can pick a faster tile on unaligned reductions.
        # For bias-free QKV this can round differently from F.linear backward.
        dw = torch.addmm(_zero(x.device), g.t(), x.reshape(-1, w.size(1)))
        db = g.sum(0) if ctx.has_bias else None
        return dx, dw, db


def project(x, w, bias, plan):
    if (
        x.device.type != "npu"
        or x.shape[-1] != 1024
        or not torch.is_autocast_enabled("npu")
        or torch.get_autocast_dtype("npu") != torch.float16
    ):
        return F.linear(x, w, bias)
    m = x.numel() // 1024
    if plan in ("auto", "out") and w.shape == (1024, 1024) and bias is None:
        # A fixed zero vector selects the biased GEMM implementation. It
        # does not introduce a parameter, a trainable bias or a bias gradient.
        y = torch.addmm(_zero(x.device), x.half().reshape(m, 1024), w.half().t())
        return y.view_as(x)
    use_dw = (plan in ("grad", "auto") and w.size(0) in (3072, 4096)) or (
        plan == "ffn" and w.size(0) == 4096 and bias is not None
    )
    if use_dw and 16384 <= m <= 19000 and m % 256 != 0:
        return _Expansion.apply(x.half(), w.half(), bias.half() if bias is not None else None)
    return F.linear(x, w, bias)
