"""Optional kernel checks. Run explicitly on one allocated Ascend 910_93 device."""

import os
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progen_loop.ascend import enable_ascend
from progen_loop.student_attention import HeadAttention
from progen_loop.student_ffn import GeluLinear
from progen_loop.student_kernels import PackedRotary
from progen_loop.student_gemm import project
from progen_loop.teacher_table import TeacherTableGELU
from progen_loop.v07_fusion import _causal, _Rotate, _rope_tables


@unittest.skipUnless(os.getenv("TEST_ASCEND") == "1", "set TEST_ASCEND=1 on an Ascend device")
class AscendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        enable_ascend()
        torch.npu.set_device(0)
        torch.manual_seed(42)

    def test_teacher_table_finite_domain(self):
        from transformers.activations import ACT2FN

        device = torch.device("npu:0")
        values = torch.arange(-32768, 32768, device="cpu", dtype=torch.int32).short().view(torch.float16)
        values[~torch.isfinite(values)] = 0
        x = values.to(device)
        original = ACT2FN["gelu_new"]
        with torch.inference_mode(), torch.autocast("npu", dtype=torch.float16):
            lookup = TeacherTableGELU(original, device)
            self.assertTrue(
                torch.equal(original(x).half().cpu().view(torch.int16), lookup(x).cpu().view(torch.int16))
            )

    def test_packed_rotary_and_gradient(self):
        for b, l, r in ((1, 1, 32), (3, 139, 64), (2, 256, 32), (3, 257, 48)):
            x = torch.randn(b, l, 3072, device="npu:0", dtype=torch.float16, requires_grad=True)
            grads = tuple(torch.randn(b, l, 16, 64, device=x.device, dtype=x.dtype) for _ in range(3))
            q, v, k = (t.reshape(b, l, 16, 64) for t in x.view(b, l, 8, 3, 128).unbind(3))
            phase = [t[:, :l] for t in _rope_tables(x.device, x.dtype, 64, r)]
            ref = (_Rotate.apply(q, *phase), _Rotate.apply(k, *phase), v)
            (dx,) = torch.autograd.grad(ref, x, grads)
            for heads in (False, True):
                actual = PackedRotary.apply(x, r, heads)
                if heads:
                    actual = tuple(t.transpose(1, 2) for t in actual)
                (grad,) = torch.autograd.grad(actual, x, grads)
                for a, z in zip((*ref, dx), (*actual, grad), strict=True):
                    self.assertTrue(torch.equal(a, z), (b, l, r, heads))

    def test_attention_output_and_causal_gradient(self):
        import torch_npu

        for length in (256, 323):
            qkv = [
                torch.randn(2, length, 16, 64, device="npu:0", dtype=torch.float16, requires_grad=True)
                for _ in range(3)
            ]
            mask = _causal(qkv[0].device)
            sparse = 0 if length == 256 else 2
            if sparse == 0:
                mask = mask[:length, :length].contiguous()
            ref = torch_npu.npu_fusion_attention(
                *qkv, 16, "BSND", scale=0.125, atten_mask=mask, sparse_mode=sparse
            )[0]
            y = HeadAttention.apply(*(t.transpose(1, 2).contiguous() for t in qkv), mask, sparse)
            self.assertTrue(torch.equal(ref, y))
            stop = length // 2

            def prefix_grad(out):
                return torch.autograd.grad(out[0, :stop].float().sum(), qkv)

            for a, g in zip(prefix_grad(ref), prefix_grad(y), strict=True):
                self.assertTrue(torch.equal(a, g))
                self.assertEqual(torch.count_nonzero(g[1]).item(), 0)
                self.assertEqual(torch.count_nonzero(g[0, stop:]).item(), 0)

    def test_projection_autocast_and_gradients(self):
        # 57 x 323 gives a reduction length of 18,411 (not divisible by 256).
        for width in (1024, 3072, 4096):
            x = (torch.randn(57, 323, 1024, device="npu:0", dtype=torch.float16) * 0.1).requires_grad_()
            w = (torch.randn(width, 1024, device=x.device) * 0.1).requires_grad_()
            b = torch.zeros(width, device=x.device, requires_grad=True) if width == 4096 else None
            params = (x, w, b) if b is not None else (x, w)
            with torch.autocast("npu", dtype=torch.float16):
                ref = torch.nn.functional.linear(x, w, b)
                y = project(x, w, b, "auto")
            g = torch.randn_like(y) * 0.1
            base = (ref, *torch.autograd.grad(ref, params, g))
            candidate = (y, *torch.autograd.grad(y, params, g))
            for a, z in zip(base, candidate, strict=True):
                error = (a.float() - z.float()).norm() / a.float().norm().clamp_min(1e-12)
                self.assertLess(error.item(), 1e-4)

    def test_gelu_rematerialization(self):
        x, w, b = (
            torch.randn(*shape, device="npu:0", dtype=torch.float16, requires_grad=True)
            for shape in ((3, 139, 4096), (1024, 4096), (1024,))
        )
        ref = torch.nn.functional.linear(torch.nn.functional.gelu(x, approximate="tanh"), w, b)
        y = GeluLinear.apply(x, w, b)
        self.assertTrue(torch.equal(ref, y))
        g = torch.randn_like(y) * 0.001
        for a, z in zip(
            torch.autograd.grad(ref, (x, w, b), g), torch.autograd.grad(y, (x, w, b), g), strict=True
        ):
            self.assertTrue(torch.equal(a, z))


if __name__ == "__main__":
    unittest.main()
