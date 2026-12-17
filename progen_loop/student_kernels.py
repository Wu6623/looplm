"""Specialized training kernels for the dense FP16 A4 student on Ascend 910_93."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=4)
def _load(device, kernel, pointers, numbers):
    if device.type != "npu" or not torch.npu.get_device_name(device.index).startswith("Ascend910_93"):
        raise RuntimeError("Student kernels target Ascend 910_93")
    path = Path(__file__).resolve().parents[1] / "kernels" / (kernel + ".so")
    if not path.is_file():
        raise RuntimeError("Build the kernel with bash kernels/build_ascend.sh")
    launch = getattr(ctypes.CDLL(str(path)), "launch_" + kernel)
    launch.argtypes = [ctypes.c_void_p] * (1 + pointers) + [ctypes.c_uint32] * numbers
    launch.restype = None
    return launch


@lru_cache(maxsize=4)
def _qkv_tables(device, rotary, head_first=False):
    from progen_loop.v07_fusion import _rope_tables

    # Match the student's existing FP16 phase rounding and FP32 products.
    with torch.inference_mode(False), torch.no_grad():
        c, s, _ = _rope_tables(device, torch.float16, 64, rotary)
        sign = torch.tensor([-1.0, 1.0], device="cpu").repeat(32).to(device)
        c = c.reshape(-1, 64).float()
        s = s.reshape(-1, 64).float() * sign
        i = torch.arange(6144, device="cpu").view(2, 8, 3, 128)
        forward = i[:, :, [0, 2, 1], :].permute(2, 0, 1, 3).reshape(-1)
        if head_first:
            forward = forward.view(3, 2, 16, 64).transpose(1, 2).reshape(-1)
        swap = torch.arange(4096, device="cpu") ^ 1

        def build(perm, sine):
            offsets = (2 * torch.cat((perm, swap))).int().to(device)
            return torch.cat((c, sine), 1).contiguous(), offsets

        return build(forward, s), build(forward.argsort(), -s)


class PackedRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, rotary, head_first=False):
        batch, length, d = x.shape
        if (
            d != 3072
            or not 1 <= length <= 2048
            or not 0 < batch * length < 2**19
            or x.dtype != torch.float16
            or not x.is_contiguous()
            or x.data_ptr() % 32
            or x.device.index != torch.npu.current_device()
        ):
            raise ValueError("Expected aligned A4 FP16 QVK projection on the current NPU")
        ctx.head_first = head_first
        launch = _load(x.device, "student_bnsd" if head_first else "student_qkv", 6, 3)
        (cs, perm), reverse = _qkv_tables(x.device, rotary, head_first)
        shape = (batch, 16, length, 64) if head_first else (batch, length, 16, 64)
        q, k, v = (x.new_empty(shape) for _ in range(3))
        ctx.save_for_backward(*reverse)
        ctx.launch = launch
        launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            cs.data_ptr(),
            perm.data_ptr(),
            batch * length,
            length,
            0,
        )
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cs, perm = ctx.saved_tensors
        batch, length = dq.shape[0], dq.shape[2 if ctx.head_first else 1]
        grad = dq.new_empty((batch, length, 3072))
        g = [t.contiguous() if t.data_ptr() % 32 == 0 else t.contiguous().clone() for t in (dq, dk, dv)]
        ctx.launch(
            torch.npu.current_stream().npu_stream,
            grad.data_ptr(),
            *(t.data_ptr() for t in g),
            cs.data_ptr(),
            perm.data_ptr(),
            batch * length,
            length,
            1,
        )
        return (grad, None, None)[: len(ctx.needs_input_grad)]
