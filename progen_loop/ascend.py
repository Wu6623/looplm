"""Ascend runtime helpers for the v07 training CLI."""

import torch
import torch.distributed as dist


def enable_ascend():
    # Install torch_npu's CUDA API compatibility layer only in training workers.
    try:
        from torch_npu.contrib import transfer_to_npu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("--ascend requires torch_npu and the CANN runtime") from exc

    if hasattr(torch.npu, "matmul") and hasattr(torch.npu.matmul, "allow_hf32"):
        torch.npu.matmul.allow_hf32 = False
    if hasattr(torch.npu, "conv") and hasattr(torch.npu.conv, "allow_hf32"):
        torch.npu.conv.allow_hf32 = False
    torch.npu.set_compile_mode(jit_compile=False)


class SafeNPUGradScaler:
    """Unscale per tensor and agree across ranks before updating AdamW.

    This avoids relying on the backend's fused foreach unscale operation.
    """

    def __init__(
        self,
        enabled: bool = True,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
    ):
        self._enabled = bool(enabled)
        self._scale = float(init_scale) if self._enabled else 1.0
        self._growth_factor = float(growth_factor)
        self._backoff_factor = float(backoff_factor)
        self._growth_interval = int(growth_interval)
        self._growth_tracker = 0
        self._found_inf = False

    def is_enabled(self) -> bool:
        return self._enabled

    def get_scale(self) -> float:
        return self._scale if self._enabled else 1.0

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss * self._scale if self._enabled else loss

    def unscale_(self, optimizer: torch.optim.Optimizer) -> None:
        if not self._enabled:
            self._found_inf = False
            return
        inv_scale = 1.0 / self._scale
        nonfinite = None
        for group in optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.grad.mul_(inv_scale)
                    bad = (~torch.isfinite(p.grad)).any().to(torch.int32)
                    nonfinite = bad if nonfinite is None else (nonfinite + bad)
        if nonfinite is None:
            self._found_inf = False
            return
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(nonfinite, op=dist.ReduceOp.SUM)
        self._found_inf = bool(nonfinite.item() > 0)

    @property
    def found_inf(self) -> bool:
        return self._found_inf

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        if not self._enabled or not self._found_inf:
            optimizer.step()

    def update(self) -> None:
        if not self._enabled:
            return
        if self._found_inf:
            self._scale = max(1.0, self._scale * self._backoff_factor)
            self._growth_tracker = 0
        else:
            self._growth_tracker += 1
            if self._growth_tracker >= self._growth_interval:
                self._scale *= self._growth_factor
                self._growth_tracker = 0
        self._found_inf = False

    def state_dict(self) -> dict:
        return {
            "scale": self._scale,
            "growth_tracker": self._growth_tracker,
        }

    def load_state_dict(self, state_dict: dict) -> None:
        if not state_dict:
            return
        self._scale = float(state_dict.get("scale", self._scale))
        self._growth_tracker = int(state_dict.get("growth_tracker", 0))
