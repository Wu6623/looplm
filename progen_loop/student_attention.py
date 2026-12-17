"""BNSD FlashAttention with a single saved copy of the attention output."""

import torch


class HeadAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, sparse):
        import torch_npu

        y, maximum, denom, _, seed, offset, numels = torch_npu.npu_fusion_attention(
            q, k, v, 16, "BNSD", scale=0.125, atten_mask=mask, sparse_mode=sparse
        )
        # Share this allocation with the output projection's weight gradient.
        # Retaining both layouts here would cost ~2.9 GiB at 18432 tokens.
        joined = y.transpose(1, 2).contiguous()
        ctx.save_for_backward(q, k, v, joined, maximum, denom, mask)
        ctx.options = dict(seed=seed, offset=offset, numels=numels, sparse_mode=sparse)
        return joined

    @staticmethod
    def backward(ctx, grad):
        import torch_npu

        q, k, v, joined, maximum, denom, mask = ctx.saved_tensors
        dy = grad.transpose(1, 2).contiguous()
        y = joined.transpose(1, 2).contiguous()
        dq, dk, dv, _ = torch_npu.npu_fusion_attention_grad(
            q,
            k,
            v,
            dy,
            16,
            "BNSD",
            scale_value=0.125,
            atten_mask=mask,
            softmax_max=maximum,
            softmax_sum=denom,
            attention_in=y,
            **ctx.options,
        )
        return dq, dk, dv, None, None
