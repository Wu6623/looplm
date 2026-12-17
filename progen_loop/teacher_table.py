"""Optional AscendC GELU lookup for a frozen FP16 teacher's autocast MLP."""

import ctypes
from pathlib import Path

import torch
from torch import nn


class TeacherTableGELU(nn.Module):
    """Tabulate gelu_new followed by the next linear's cast to half.

    This module replaces that pair only. The unfused activation normally
    returns FP32. The lookup output must feed an FP16 projection directly.
    """

    def __init__(self, original, device):
        super().__init__()
        self.original = original
        if device.type != "npu" or not torch.npu.get_device_name(device.index).startswith("Ascend910_93"):
            raise ValueError("The teacher table kernel was built for Ascend 910_93")
        so = Path(__file__).resolve().parents[1] / "kernels" / "teacher_gelu.so"
        if not so.is_file():
            raise RuntimeError("Build the kernel with bash kernels/build_ascend.sh first")
        self._launch = ctypes.CDLL(str(so)).launch_teacher_gelu
        self._launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        self._launch.restype = None
        # Interpret the whole signed 16-bit domain as FP16 bit patterns.
        keys = torch.arange(-32768, 32768, dtype=torch.int32, device="cpu").short().view(torch.float16)
        with torch.no_grad(), torch.autocast("npu", dtype=torch.float16):
            table = original(keys.to(device)).half().contiguous()
        self.register_buffer("table", table, persistent=False)
        self.eval()

    def forward(self, x):
        if (
            self.training
            or torch.is_grad_enabled()
            or x.device != self.table.device
            or x.dtype != torch.float16
            or self.table.dtype != x.dtype
            or not torch.is_autocast_enabled("npu")
            or torch.get_autocast_dtype("npu") != x.dtype
            or not x.is_contiguous()
            or x.numel() % 16
            or not 0 < x.numel() < 2**31
            or x.data_ptr() % 32
            or x.device.index != torch.npu.current_device()
        ):
            return self.original(x)
        y = torch.empty_like(x)
        self._launch(
            torch.npu.current_stream().npu_stream,
            x.data_ptr(),
            self.table.data_ptr(),
            y.data_ptr(),
            x.numel(),
        )
        return y
