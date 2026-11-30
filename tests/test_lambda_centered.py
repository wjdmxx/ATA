"""Check token-centered Lambda inner gradients and InfoMax / Tent outer methods."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import LambdaCentered, LambdaCenteredTent, Tent, build_method
from models import build_model
from models.lambda_ttt import LambdaTTT
from models.ttt_block import TTT
from models.vittt import VisionTransformer
from utils import load_config


def small_model():
    return VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                             depth=3, num_heads=2, num_classes=5)


class LambdaCenteredGradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        base = TTT(8, 2).double()
        self.centered = LambdaTTT(deepcopy(base), lambda_max=0.7, centered=True)
        self.uncentered = LambdaTTT(deepcopy(base), lambda_max=0.7, centered=False)
        with torch.no_grad():
            self.centered.theta_swiglu.uniform_(-0.6, 0.6)
            self.centered.theta_conv.uniform_(-0.6, 0.6)
            self.uncentered.theta_swiglu.copy_(self.centered.theta_swiglu)
            self.uncentered.theta_conv.copy_(self.centered.theta_conv)

    def test_swiglu_centered_closed_form_and_theta_gradient_match_explicit_loss(self):
        block = self.centered
        k, v = torch.randn(2, 2, 9, 4, dtype=torch.double), torch.randn(2, 2, 9, 4, dtype=torch.double)
        w1 = block.w1.detach().repeat(2, 1, 1, 1).requires_grad_()
        w2 = block.w2.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = (k @ w1) * F.silu(k @ w2)
        centered = prediction - prediction.mean(dim=2, keepdim=True)
        lam = block.lambda_max * block.theta_swiglu.tanh()
        loss = (-prediction * v + 0.5 * lam * centered.square()).sum() / 9 * block.scale
        gradients = torch.autograd.grad(loss, (w1, w2), create_graph=True)
        expected = [w - 0.4 * g / (g.norm(dim=-2, keepdim=True) + 1)
                    for w, g in zip((w1, w2), gradients)]
        actual = block.inner_train_simplified_swiglu(k, v, block.w1, block.w2, lr=0.4)

        for first, second in zip(actual, expected):
            torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-14)
        actual_grad = torch.autograd.grad(sum(w.square().sum() for w in actual), block.theta_swiglu)[0]
        expected_grad = torch.autograd.grad(sum(w.square().sum() for w in expected), block.theta_swiglu)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=1e-14)
        self.assertGreater(actual_grad.abs().max().item(), 0)

        # Ensure centering genuinely changes the update compared to uncentered Lambda.
        plain = self.uncentered.inner_train_simplified_swiglu(k, v, self.uncentered.w1, self.uncentered.w2, lr=0.4)
        self.assertGreater((actual[0] - plain[0]).abs().max().item(), 1e-6)

    def test_convolution_centered_closed_form_and_theta_gradient_match_explicit_loss(self):
        block = self.centered
        k, v = torch.randn(2, 4, 3, 3, dtype=torch.double), torch.randn(2, 4, 3, 3, dtype=torch.double)
        weights = block.w3.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = F.conv2d(k.reshape(1, 8, 3, 3), weights, padding=1, groups=8).reshape_as(v)
        centered = prediction - prediction.mean(dim=(-2, -1), keepdim=True)
        lam = block.lambda_max * block.theta_conv.tanh()
        loss = (-prediction * v + 0.5 * lam * centered.square()).sum() / 9 * block.scale
        gradient = torch.autograd.grad(loss, weights, create_graph=True)[0]
        expected = weights - 0.4 * gradient / (gradient.norm(dim=(-2, -1), keepdim=True) + 1)
        expected_grad = torch.autograd.grad(expected.square().sum(), block.theta_conv)[0]

        for implementation in ("prod", "conv"):
            actual = block.inner_train_3x3dwc(k, v, block.w3, lr=0.4, implementation=implementation)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
            actual_grad = torch.autograd.grad(actual.square().sum(), block.theta_conv)[0]
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=1e-14)
            self.assertGreater(actual_grad.abs().max().item(), 0)

        plain = self.uncentered.inner_train_3x3dwc(k, v, self.uncentered.w3, lr=0.4, implementation="prod")
        self.assertGreater((actual - plain).abs().max().item(), 1e-6)


class LambdaCenteredMethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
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

    def test_factory_zero_theta_and_layer_branch_scopes(self):
        expected = self.model(self.images).detach()
        for name, cls in (("lambda_centered", LambdaCentered),
                          ("lambda_centered_tent", LambdaCenteredTent)):
            for layers, branches in (("all", {"swiglu": True, "conv": True}),
                                     ([0, 2], {"swiglu": False, "conv": True})):
                with self.subTest(name=name, layers=layers):
                    config = self.config(name)
                    config.update(layers=layers, branches=branches)
                    method = build_method(deepcopy(self.model), config)
                    self.assertIs(type(method), cls)
                    self.assertFalse(any(module.training for module in method.model.modules()))
                    indices = range(3) if layers == "all" else layers
                    names = {f"blocks.{i}.attn.theta_{branch}"
                             for i in indices for branch, enabled in branches.items() if enabled}
                    self.assertEqual(set(method.parameter_names), names)
                    self.assertEqual({n for n, p in method.model.named_parameters() if p.requires_grad}, names)
                    self.assertEqual({id(p) for p in method.model.parameters() if p.requires_grad},
                                     {id(p) for group in method.optimizer.param_groups for p in group["params"]})
                    with torch.no_grad():
                        torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)
                    for i, block in enumerate(method.model.blocks):
                        self.assertEqual(isinstance(block.attn, LambdaTTT), i in indices)
                        if i in indices:
                            self.assertTrue(block.attn.centered)

    def test_infomax_and_tent_objectives_theta_only_and_differs_from_uncentered(self):
        self.assertIs(LambdaCenteredTent.loss, Tent.loss)
        self.assertIs(LambdaCenteredTent.step, Tent.step)
        expected = self.model(self.images).detach()
        entropy = -(expected.softmax(1) * expected.log_softmax(1)).sum(1).mean().item()

        for centered_name, plain_name, is_infomax in (
            ("lambda_centered", "lambda", True),
            ("lambda_centered_tent", "lambda_tent", False),
        ):
            with self.subTest(method=centered_name):
                centered_cfg = self.config(centered_name)
                plain_cfg = self.config(plain_name)
                centered_cfg["optimizer"]["lr"] = 1.0
                plain_cfg["optimizer"]["lr"] = 1.0
                centered = build_method(deepcopy(self.model), centered_cfg)
                plain = build_method(deepcopy(self.model), plain_cfg)
                logits, metrics = centered.step(self.images)
                plain.step(self.images)

                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertEqual(metrics["updates"], 1)
                if is_infomax:
                    self.assertAlmostEqual(
                        metrics["loss"],
                        metrics["entropy"] - centered.config["diversity_weight"] * metrics["marginal_entropy"],
                        places=6,
                    )
                else:
                    self.assertAlmostEqual(metrics["loss"], entropy, places=6)
                    self.assertEqual(metrics["loss"], metrics["entropy"])
                    self.assertNotIn("marginal_entropy", metrics)

                self.assertTrue(any(p.count_nonzero() for p in centered.model.parameters() if p.requires_grad))
                self.assert_state_equal(
                    self.model.state_dict(),
                    {n: p for n, p in centered.model.state_dict().items()
                     if n not in centered.parameter_names},
                )
                diffs = [
                    (dict(centered.model.named_parameters())[n] - dict(plain.model.named_parameters())[n]).abs().max().item()
                    for n in centered.parameter_names
                ]
                self.assertGreater(max(diffs), 1e-8)

    def test_small_model_parameter_count(self):
        for name in ("lambda_centered", "lambda_centered_tent"):
            with self.subTest(name=name):
                model = build_model("small")
                method = build_method(model, self.config(name))
                self.assertEqual(len(method.parameter_names), len(model.blocks) * 2)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 5376)

    def test_checkpoint_continuation_reset_and_setting_check(self):
        for name in ("lambda_centered", "lambda_centered_tent"):
            with self.subTest(name=name):
                config = self.config(name)
                first = build_method(deepcopy(self.model), config)
                second = build_method(deepcopy(self.model), deepcopy(config))
                first.step(self.images)
                state = deepcopy(first.state_dict())
                second.load_state_dict(deepcopy(state))

                logits, metrics = first.step(self.images * 2)
                restored_logits, restored_metrics = second.step(self.images * 2)
                torch.testing.assert_close(logits, restored_logits, rtol=0, atol=0)
                self.assertEqual(metrics, restored_metrics)
                self.assert_state_equal(first.model.state_dict(), second.model.state_dict())

                second.reset()
                self.assertFalse(second.optimizer.state)
                self.assertEqual(second.updates, 0)
                self.assertTrue(all(p.count_nonzero() == 0 for p in second.model.parameters() if p.requires_grad))
                with torch.no_grad():
                    torch.testing.assert_close(second.model(self.images), self.model(self.images), rtol=0, atol=0)

                for key, value in (("lambda_max", 0.5), ("layers", [0]),
                                   ("branches", {"swiglu": True, "conv": False})):
                    changed = deepcopy(config)
                    changed[key] = value
                    method = build_method(deepcopy(self.model), changed)
                    with self.assertRaisesRegex(ValueError, "Lambda settings differ"):
                        method.load_state_dict(deepcopy(state))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
