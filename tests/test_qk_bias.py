"""Check Q/K projection per-channel bias equivalence, scopes, updates and checkpointing."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import KBias, QBias, build_method
from models import build_model
from models.lambda_ttt import QKBiasTTT
from models.ttt_block import TTT
from models.vittt import VisionTransformer
from utils import load_config


def small_model():
    return VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                             depth=3, num_heads=2, num_classes=5)


class QKBiasBlockTests(unittest.TestCase):
    def test_q_and_k_bias_match_shifting_qkv_projection_bias(self):
        torch.manual_seed(51)
        x = torch.randn(2, 9, 8, dtype=torch.double)
        c, d = 8, 4
        # qkv output split: [q1(c), k1(c), v1(c), q2(d), k2(d), v2(d)].
        slices = {
            "q": (slice(0, c), slice(3 * c, 3 * c + d)),
            "k": (slice(c, 2 * c), slice(3 * c + d, 3 * c + 2 * d)),
        }
        for target, (swiglu_slice, conv_slice) in slices.items():
            with self.subTest(target=target):
                base = TTT(8, 2, qkv_bias=True).double()
                wrapped = QKBiasTTT(deepcopy(base), target=target)
                with torch.no_grad():
                    torch.testing.assert_close(wrapped(x, 3, 3), base(x, 3, 3), rtol=0, atol=0)
                    wrapped.b_swiglu.uniform_(-0.4, 0.4)
                    wrapped.b_conv.uniform_(-0.4, 0.4)
                    reference = deepcopy(base)
                    reference.qkv.bias[swiglu_slice].add_(wrapped.b_swiglu.reshape(-1))
                    reference.qkv.bias[conv_slice].add_(wrapped.b_conv.reshape(-1))

                actual_out = wrapped(x, 3, 3)
                expected_out = reference(x, 3, 3)
                torch.testing.assert_close(actual_out, expected_out, rtol=1e-12, atol=1e-14)
                # Confirm non-zero bias genuinely changes output relative to unshifted base.
                self.assertGreater((actual_out - base(x, 3, 3)).abs().max().item(), 1e-4)

                actual_grads = torch.autograd.grad(actual_out.square().sum(),
                                                   (wrapped.b_swiglu, wrapped.b_conv))
                ref_grad = torch.autograd.grad(expected_out.square().sum(), reference.qkv.bias)[0]
                torch.testing.assert_close(actual_grads[0].reshape(-1), ref_grad[swiglu_slice],
                                           rtol=1e-12, atol=1e-14)
                torch.testing.assert_close(actual_grads[1].reshape(-1), ref_grad[conv_slice],
                                           rtol=1e-12, atol=1e-14)


class QKBiasMethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.model = small_model().eval()
        with torch.no_grad():
            self.model.head.weight.mul_(50)
        self.images = torch.randn(4, 3, 12, 12)

    def config(self, name):
        return load_config([ROOT / f"configs/{name}.yaml"])["method"]

    def assert_state_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)

    def test_factory_zero_init_scopes_updates_reset_and_checkpoint(self):
        expected = self.model(self.images).detach()
        stepped = {}
        for name, cls, target in (("q_bias", QBias, "q"), ("k_bias", KBias, "k")):
            with self.subTest(name=name):
                config = self.config(name)
                config["optimizer"]["lr"] = 0.1
                method = build_method(deepcopy(self.model), config)
                self.assertIs(type(method), cls)
                self.assertFalse(any(module.training for module in method.model.modules()))
                names = {f"blocks.{i}.attn.b_{branch}" for i in range(3) for branch in ("swiglu", "conv")}
                self.assertEqual(set(method.parameter_names), names)
                self.assertEqual({n for n, p in method.model.named_parameters() if p.requires_grad}, names)
                for block in method.model.blocks:
                    self.assertIsInstance(block.attn, QKBiasTTT)
                    self.assertEqual(block.attn.target, target)
                with torch.no_grad():
                    torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)

                logits, metrics = method.step(self.images)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertAlmostEqual(
                    metrics["loss"],
                    metrics["entropy"] - method.config["diversity_weight"] * metrics["marginal_entropy"],
                    places=6,
                )
                self.assertTrue(any(p.count_nonzero() for p in method.model.parameters() if p.requires_grad))
                self.assert_state_equal(
                    self.model.state_dict(),
                    {n: p for n, p in method.model.state_dict().items() if n not in method.parameter_names},
                )
                stepped[name] = deepcopy(method.model.state_dict())

                copy = build_method(deepcopy(self.model), deepcopy(config))
                state = deepcopy(method.state_dict())
                copy.load_state_dict(deepcopy(state))
                first_logits, _ = method.step(self.images * 2)
                second_logits, _ = copy.step(self.images * 2)
                torch.testing.assert_close(first_logits, second_logits, rtol=0, atol=0)

                copy.reset()
                self.assertFalse(copy.optimizer.state)
                self.assertEqual(copy.updates, 0)
                self.assertTrue(all(p.count_nonzero() == 0 for p in copy.model.parameters() if p.requires_grad))
                with torch.no_grad():
                    torch.testing.assert_close(copy.model(self.images), expected, rtol=0, atol=0)

                changed = deepcopy(config)
                changed["layers"] = [0]
                with self.assertRaisesRegex(ValueError, "QK-bias settings differ"):
                    build_method(deepcopy(self.model), changed).load_state_dict(deepcopy(state))

        # q_bias and k_bias must produce distinct parameter updates on the same batch.
        diffs = [(stepped["q_bias"][n] - stepped["k_bias"][n]).abs().max().item()
                 for n in stepped["q_bias"] if ".b_" in n]
        self.assertGreater(max(diffs), 1e-6)

    def test_small_model_parameter_count_and_shapes_match_inner_bias(self):
        inner = build_method(build_model("small"), self.config("inner_bias"))
        for name in ("q_bias", "k_bias"):
            with self.subTest(name=name):
                model = build_model("small")
                method = build_method(model, self.config(name))
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 5376)
                self.assertEqual(method.parameter_names, inner.parameter_names)
                shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.requires_grad}
                inner_shapes = {n: tuple(p.shape) for n, p in inner.model.named_parameters() if p.requires_grad}
                self.assertEqual(shapes, inner_shapes)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
