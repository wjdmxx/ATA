"""Check Q/K projection per-channel bias equivalence, scopes, updates and checkpointing."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import KBias, KBiasTanh, OBias, OBiasTanh, QBias, QBiasTanh, build_method
from models import build_model
from models.lambda_ttt import QKBiasTTT
from models.ttt_block import TTT
from models.vittt import VisionTransformer
from utils import load_config, resume_config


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

    def test_o_bias_adds_before_proj_without_changing_inner_weights_and_tanh_bounds(self):
        torch.manual_seed(55)
        x = torch.randn(2, 9, 8, dtype=torch.double)
        base = TTT(8, 2, qkv_bias=True).double()

        for b_max in (None, 1.3):
            with self.subTest(b_max=b_max):
                wrapped = QKBiasTTT(deepcopy(base), target="o", b_max=b_max)
                with torch.no_grad():
                    torch.testing.assert_close(wrapped(x, 3, 3), base(x, 3, 3), rtol=0, atol=0)
                    wrapped.b_swiglu.uniform_(-0.9, 0.9)
                    wrapped.b_conv.uniform_(-0.9, 0.9)

                actual_out = wrapped(x, 3, 3)
                eff_sw = b_max * wrapped.b_swiglu.tanh() if b_max is not None else wrapped.b_swiglu
                eff_cv = b_max * wrapped.b_conv.tanh() if b_max is not None else wrapped.b_conv
                delta_o = torch.cat([eff_sw.reshape(-1), eff_cv.reshape(-1)])
                # Adding delta_o before self.proj equals base_out + delta_o @ W_proj^T (no inner-weight effect).
                expected_out = base(x, 3, 3) + (delta_o @ base.proj.weight.T).reshape(1, 1, -1)
                torch.testing.assert_close(actual_out, expected_out, rtol=1e-12, atol=1e-14)

                actual_grads = torch.autograd.grad(actual_out.square().sum(),
                                                   (wrapped.b_swiglu, wrapped.b_conv))
                expected_grads = torch.autograd.grad(expected_out.square().sum(),
                                                     (wrapped.b_swiglu, wrapped.b_conv))
                for ag, eg in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(ag, eg, rtol=1e-12, atol=1e-14)
                    self.assertGreater(ag.abs().max().item(), 0)

        # Verify bounded q/k tanh matches shifting qkv.bias by b_max * tanh(phi).
        c, d = 8, 4
        for target, (sw_slice, cv_slice) in (
            ("q", (slice(0, c), slice(3 * c, 3 * c + d))),
            ("k", (slice(c, 2 * c), slice(3 * c + d, 3 * c + 2 * d))),
        ):
            wrapped = QKBiasTTT(deepcopy(base), target=target, b_max=1.2)
            with torch.no_grad():
                wrapped.b_swiglu.uniform_(-1.1, 1.1)
                wrapped.b_conv.uniform_(-1.1, 1.1)
                ref = deepcopy(base)
                ref.qkv.bias[sw_slice].add_(1.2 * wrapped.b_swiglu.tanh().reshape(-1))
                ref.qkv.bias[cv_slice].add_(1.2 * wrapped.b_conv.tanh().reshape(-1))
            torch.testing.assert_close(wrapped(x, 3, 3), ref(x, 3, 3), rtol=1e-12, atol=1e-14)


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
        for name in ("q_bias", "k_bias", "o_bias", "q_bias_tanh", "k_bias_tanh", "o_bias_tanh"):
            with self.subTest(name=name):
                model = build_model("small")
                method = build_method(model, self.config(name))
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 5376)
                self.assertEqual(method.parameter_names, inner.parameter_names)
                shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.requires_grad}
                inner_shapes = {n: tuple(p.shape) for n, p in inner.model.named_parameters() if p.requires_grad}
                self.assertEqual(shapes, inner_shapes)

    def test_o_bias_and_bounded_qko_methods_updates_reset_and_b_max_check(self):
        expected = self.model(self.images).detach()
        specs = (
            ("o_bias", OBias, "o", None),
            ("q_bias_tanh", QBiasTanh, "q", 1.0),
            ("k_bias_tanh", KBiasTanh, "k", 1.0),
            ("o_bias_tanh", OBiasTanh, "o", 1.0),
        )
        for name, cls, target, expected_b_max in specs:
            with self.subTest(name=name):
                full_cfg = load_config([ROOT / f"configs/{name}.yaml"])
                cfg = deepcopy(full_cfg["method"])
                cfg["optimizer"]["lr"] = 0.1
                method = build_method(deepcopy(self.model), cfg)
                self.assertIs(type(method), cls)
                for block in method.model.blocks:
                    self.assertEqual(block.attn.target, target)
                    self.assertEqual(block.attn.b_max, expected_b_max)
                with torch.no_grad():
                    torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)

                logits, metrics = method.step(self.images)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertIn("marginal_entropy", metrics)
                self.assertTrue(any(p.count_nonzero() for p in method.model.parameters() if p.requires_grad))

                state = deepcopy(method.state_dict())
                copy = build_method(deepcopy(self.model), deepcopy(cfg))
                copy.load_state_dict(deepcopy(state))
                l1, _ = method.step(self.images * 2)
                l2, _ = copy.step(self.images * 2)
                torch.testing.assert_close(l1, l2, rtol=0, atol=0)
                copy.reset()
                self.assertTrue(all(p.count_nonzero() == 0 for p in copy.model.parameters() if p.requires_grad))

                if expected_b_max is not None:
                    other_full = load_config([ROOT / f"configs/{name}.yaml"], ["method.b_max=2.0"])
                    self.assertNotEqual(resume_config(full_cfg), resume_config(other_full))
                    with self.assertRaisesRegex(ValueError, "b_max differs"):
                        build_method(deepcopy(self.model), other_full["method"]).load_state_dict(deepcopy(state))
                    bad_cfg = deepcopy(cfg)
                    bad_cfg["b_max"] = 0.0
                    with self.assertRaises(ValueError):
                        build_method(deepcopy(self.model), bad_cfg)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
