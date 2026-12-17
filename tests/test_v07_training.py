"""Training, fallback and checkpoint invariants without accelerator dependencies."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from progen_loop import loop_v3 as loop
from progen_loop import v07_fusion as fusion
from progen_loop.ascend import SafeNPUGradScaler
from scripts import v07_loop_lab as lab


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(16)
        self.mlp = nn.Module()
        self.mlp.act = nn.GELU(approximate="tanh")
        self.fc = nn.Linear(16, 16)

    def forward(self, x, **kw):
        return (x + self.mlp.act(self.fc(self.ln_1(x))),)


def model(**options):
    m = nn.Module()
    m.config = SimpleNamespace(n_embd=16, activation_function="gelu_new")
    m.transformer = nn.Module()
    m.transformer.wte = nn.Embedding(32, 16)
    m.transformer.drop = nn.Identity()
    m.transformer.h = nn.ModuleList([TinyBlock() for _ in range(4)])
    m.transformer.ln_f = nn.LayerNorm(16)
    m.lm_head = nn.Linear(16, 32)
    return loop.ProGenLoopV3(m, core_layers=(2, 3), k=4, lora_rank=0, grad_checkpoint=True, **options)


class TestV07(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.x = torch.randint(0, 32, (2, 7))

    def test_call_count_and_gradients(self):
        base = model()
        for k, keep in [(4, 0), (4, 3), (4, 10), (2, 3), (1, 8)]:
            with self.subTest(k=k, keep=keep):
                alt = model(checkpoint_keep_last=keep)
                alt.load_state_dict(base.state_dict(), strict=True)
                base.zero_grad(set_to_none=True)
                y = base(self.x, k=k).logits
                y.square().mean().backward()
                with patch.object(loop, "grad_ckpt", wraps=loop.grad_ckpt) as ck:
                    z = alt(self.x, k=k).logits
                    z.square().mean().backward()
                    self.assertEqual(ck.call_count, max(0, base.effective_layers(k) - keep))
                torch.testing.assert_close(y, z, atol=0, rtol=0)
                for p, q in zip(base.parameters(), alt.parameters(), strict=True):
                    torch.testing.assert_close(p.grad, q.grad)

    def test_original_eval_and_strict_load(self):
        base = model()
        alt = model(train_fused_gelu=True, checkpoint_keep_last=3)
        alt.load_state_dict(base.state_dict(), strict=True)
        base.load_state_dict(alt.state_dict(), strict=True)
        self.assertFalse(isinstance(base.model.transformer.h[0].mlp.act, loop.TrainTanhGELU))
        wrapped = alt.model.transformer.h[0].mlp.act
        calls = []
        wrapped.original.register_forward_hook(lambda *args: calls.append(True))
        alt.train()
        alt(self.x).logits.sum().backward()
        self.assertEqual(len(calls), 0)
        with torch.no_grad():
            alt(self.x)
        self.assertEqual(len(calls), 1)
        with patch.object(loop, "grad_ckpt", wraps=loop.grad_ckpt) as ck:
            torch.testing.assert_close(base.eval()(self.x).logits, alt.eval()(self.x).logits, atol=0, rtol=0)
            self.assertEqual(ck.call_count, 0)
        self.assertEqual(len(calls), 2)

    def test_invalid_keep(self):
        for bad in [-1, 11]:
            with self.assertRaises(ValueError):
                model(checkpoint_keep_last=bad)


class FoldTests(unittest.TestCase):
    def test_per_pass_weights_and_gradients(self):
        torch.manual_seed(37)
        for bias, shared, extra in [(True, False, True), (False, True, True), (True, True, False)]:
            layer = loop.HybridDepthLoRALinear(
                nn.Linear(32, 64, bias=bias),
                num_steps=3,
                rank=8,
                alpha=4,
                shared_rank=4,
                shared_alpha=3,
                lora_shared=shared,
                extra_only=extra,
                gated_extra_base=True,
                base_scale_init=0.05,
            )
            with torch.no_grad():
                for b in layer.lora_b:
                    b.normal_(std=0.02)
                layer.shared_lora_b.normal_(std=0.02)
            x = torch.randn(7, 32, requires_grad=True)
            for step in range(3):
                key = loop._loop_step_v3.set(step)
                try:
                    results = []
                    for fold in (False, True):
                        layer.fold_train = fold
                        y = layer(x)
                        gradients = torch.autograd.grad(
                            y.square().sum(), (x, *layer.parameters()), allow_unused=True
                        )
                        results.append((y, *gradients))
                    for ref, out in zip(*results, strict=True):
                        torch.testing.assert_close(ref, out, rtol=2e-5, atol=2e-6)
                    layer.eval()
                    with torch.no_grad():
                        torch.testing.assert_close(layer(x), results[0][0], rtol=0, atol=0)
                    layer.train()
                finally:
                    loop._loop_step_v3.reset(key)

    def test_reject_dropout(self):
        m = loop.HybridDepthLoRALinear(nn.Linear(8, 8), num_steps=2, rank=4, alpha=2, dropout=0.1)
        with self.assertRaisesRegex(ValueError, "dropout"):
            fusion.configure(m, fold=True)


class TinyTeacher(nn.Module):
    def __init__(self, failure):
        super().__init__()
        self.config = SimpleNamespace(activation_function="gelu_new")
        self.failure = failure
        attn = nn.Identity()
        attn.num_attention_heads, attn.head_dim, attn.rotary_dim = 16, 96, 48
        block = SimpleNamespace(mlp=SimpleNamespace(act=nn.Identity()), attn=attn)
        self.transformer = SimpleNamespace(h=[block])

    def forward(self, ids, **kw):
        changed = getattr(self.transformer.h[0].attn, "fused_rope", False)
        out, hidden = torch.zeros_like(ids), torch.zeros_like(ids)
        if changed and self.failure == "logits":
            out[0, 0] = -0.0
        if changed and self.failure == "hidden":
            hidden[0, 0] = 1.0
        return SimpleNamespace(logits=out, hidden_states=(hidden,))


class TrainerTests(unittest.TestCase):
    def test_uneven_split_preserves_the_sampler(self):
        for n, pieces in ((1, 2), (5, 2), (17, 3), (4, 1)):
            indices = list(range(n))
            parts = list(lab.split_batch(indices, pieces))
            self.assertEqual(sum(parts, []), indices)
            self.assertEqual(len(parts), min(n, pieces))
            self.assertTrue(all(parts))

    def test_flags_are_opt_in(self):
        argv = ["train", "--run-dir", "test", "--packed-dirs", "unused"]
        with patch.object(sys, "argv", argv):
            args = lab.parse_args()
        self.assertFalse(args.ascend or args.fold_lora or args.train_fused_gelu or args.bucket_grad)
        self.assertEqual(args.split_microbatches, 1)
        for flags in (
            ["--ascend", "--amp-dtype", "bf16"],
            ["--teacher-table"],
            ["--checkpoint-keep-last", "4"],
            ["--split-microbatches", "0"],
            ["--moe-num-experts", "2", "--split-microbatches", "2"],
            ["--fold-lora", "--lora-dropout", "0.1"],
            ["--attention-plan", "heads"],
        ):
            with (
                self.subTest(flags=flags),
                patch.object(sys, "argv", argv + flags),
                self.assertRaises(SystemExit),
            ):
                lab.parse_args()

    def test_teacher_parity_and_rollback(self):
        def fake_table(model):
            fusion._configure_attention(model, True, True)
            model.transformer.h[0].mlp.act = nn.ReLU()

        for failure in ("none", "logits", "hidden", "remote"):
            model = TinyTeacher(failure).eval()
            block = model.transformer.h[0]
            original = block.mlp.act

            def vote(x, **kwargs):
                if failure == "remote":
                    x.add_(1)

            with (
                torch.inference_mode(),
                patch.object(fusion, "configure_teacher", fake_table),
                patch("torch.distributed.is_initialized", return_value=True),
                patch("torch.distributed.all_reduce", side_effect=vote),
            ):
                kept = fusion.check_and_configure_teacher(model, torch.ones(3, 2), layers=[0])
            self.assertEqual(kept, failure == "none")
            self.assertEqual(block.attn.fused_rope, kept)
            self.assertEqual(block.mlp.act is original, not kept)

    def test_scaler_overflow_and_restore(self):
        p = nn.Parameter(torch.ones(3))
        optimizer = torch.optim.SGD([p], lr=1)
        scaler = SafeNPUGradScaler(init_scale=128.0, growth_interval=2)
        scaler.scale(p.sum()).backward()
        scaler.unscale_(optimizer)
        torch.testing.assert_close(p.grad, torch.ones_like(p))
        scaler.step(optimizer)
        scaler.update()
        self.assertEqual(scaler.get_scale(), 128.0)
        p.grad.fill_(float("inf"))
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
        torch.testing.assert_close(p, torch.zeros_like(p))
        restored = SafeNPUGradScaler()
        restored.load_state_dict(scaler.state_dict())
        self.assertEqual(restored.get_scale(), 64.0)


if __name__ == "__main__":
    unittest.main()
