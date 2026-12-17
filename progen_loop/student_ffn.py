"""Omit the FFN expansion's second retained activation in FP16 training."""

import torch
from torch import nn
from torch.nn import functional as F


class GeluLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(x, w)
        ctx.has_bias = b is not None
        return F.linear(F.gelu(x, approximate="tanh"), w, b)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        g = dy.reshape(-1, dy.size(-1))
        # Recreate only the pointwise activation. Both GEMMs are the ordinary
        # linear backward, with the same FP16 operands as in forward.
        act = F.gelu(x.reshape(-1, x.size(-1)), approximate="tanh")
        dw = g.t() @ act
        del act
        db = g.sum(0) if ctx.has_bias else None
        dx = torch.ops.aten.gelu_backward((g @ w).view_as(x), x, approximate="tanh")
        return dx, dw, db


def remat_mlp(self, hidden_states):
    from progen_loop.loop_v3 import HybridDepthLoRALinear, TrainTanhGELU, _loop_step_v3, _lora_enabled_v3

    if not (
        self.training
        and torch.is_grad_enabled()
        and isinstance(self.act, TrainTanhGELU)
        and hidden_states.device.type == "npu"
        and torch.is_autocast_enabled("npu")
        and torch.get_autocast_dtype("npu") == torch.float16
    ):
        return self._normal_mlp(hidden_states)
    fc = self.fc_out
    if isinstance(fc, HybridDepthLoRALinear):
        if not fc.fold_train or not _lora_enabled_v3.get():
            return self._normal_mlp(hidden_states)
        step = _loop_step_v3.get()
        if step == 0 and fc.extra_only:
            w, b = fc.base.weight, fc.base.bias
        else:
            w, b = fc._folded_weights(step)
    elif isinstance(fc, nn.Linear):
        w, b = fc.weight, fc.bias
    else:
        return self._normal_mlp(hidden_states)
    x = self.fc_in(hidden_states)
    out = GeluLinear.apply(x, w.half(), b.half() if b is not None else None)
    return self.dropout(out)
