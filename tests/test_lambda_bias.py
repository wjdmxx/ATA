"""Check Lambda + per-channel inner bias b gradients and InfoMax / Tent methods."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import (InnerBias, InnerBiasTanh, InnerBiasTanhTent, InnerBiasTent,
                     LambdaBias, LambdaBiasTent, Tent, build_method)
from models import build_model
from models.lambda_ttt import LambdaTTT
from models.ttt_block import TTT
from models.vittt import VisionTransformer
from utils import load_config, resume_config


def small_model():
    return VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                             depth=3, num_heads=2, num_classes=5)


class LambdaBiasGradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        base = TTT(8, 2).double()
        self.block = LambdaTTT(deepcopy(base), lambda_max=0.7, use_bias=True)
        self.plain = LambdaTTT(deepcopy(base), lambda_max=0.7, use_bias=False)
        with torch.no_grad():
            self.block.theta_swiglu.uniform_(-0.6, 0.6)
            self.block.theta_conv.uniform_(-0.6, 0.6)
            self.block.b_swiglu.uniform_(-0.5, 0.5)
            self.block.b_conv.uniform_(-0.5, 0.5)
            self.plain.theta_swiglu.copy_(self.block.theta_swiglu)
            self.plain.theta_conv.copy_(self.block.theta_conv)

    def test_swiglu_bias_closed_form_and_outer_gradients_match_explicit_loss(self):
        block = self.block
        k, v = torch.randn(2, 2, 9, 4, dtype=torch.double), torch.randn(2, 2, 9, 4, dtype=torch.double)
        w1 = block.w1.detach().repeat(2, 1, 1, 1).requires_grad_()
        w2 = block.w2.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = (k @ w1) * F.silu(k @ w2)
        lam = block.lambda_max * block.theta_swiglu.tanh()
        loss = (-prediction * (v + block.b_swiglu) + 0.5 * lam * prediction.square()).sum() / 9 * block.scale
        gradients = torch.autograd.grad(loss, (w1, w2), create_graph=True)
        expected = [w - 0.4 * g / (g.norm(dim=-2, keepdim=True) + 1)
                    for w, g in zip((w1, w2), gradients)]
        actual = block.inner_train_simplified_swiglu(k, v, block.w1, block.w2, lr=0.4)

        for first, second in zip(actual, expected):
            torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-14)
        actual_grads = torch.autograd.grad(sum(w.square().sum() for w in actual),
                                           (block.theta_swiglu, block.b_swiglu))
        expected_grads = torch.autograd.grad(sum(w.square().sum() for w in expected),
                                             (block.theta_swiglu, block.b_swiglu))
        for actual_g, expected_g in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_g, expected_g, rtol=1e-11, atol=1e-14)
            self.assertGreater(actual_g.abs().max().item(), 0)

        plain = self.plain.inner_train_simplified_swiglu(k, v, self.plain.w1, self.plain.w2, lr=0.4)
        self.assertGreater((actual[0] - plain[0]).abs().max().item(), 1e-4)

    def test_convolution_bias_closed_form_and_outer_gradients_match_explicit_loss(self):
        block = self.block
        k, v = torch.randn(2, 4, 3, 3, dtype=torch.double), torch.randn(2, 4, 3, 3, dtype=torch.double)
        weights = block.w3.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = F.conv2d(k.reshape(1, 8, 3, 3), weights, padding=1, groups=8).reshape_as(v)
        lam = block.lambda_max * block.theta_conv.tanh()
        loss = (-prediction * (v + block.b_conv) + 0.5 * lam * prediction.square()).sum() / 9 * block.scale
        gradient = torch.autograd.grad(loss, weights, create_graph=True)[0]
        expected = weights - 0.4 * gradient / (gradient.norm(dim=(-2, -1), keepdim=True) + 1)
        expected_grads = torch.autograd.grad(expected.square().sum(), (block.theta_conv, block.b_conv))

        for implementation in ("prod", "conv"):
            actual = block.inner_train_3x3dwc(k, v, block.w3, lr=0.4, implementation=implementation)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
            actual_grads = torch.autograd.grad(actual.square().sum(), (block.theta_conv, block.b_conv))
            for actual_g, expected_g in zip(actual_grads, expected_grads):
                torch.testing.assert_close(actual_g, expected_g, rtol=1e-11, atol=1e-14)
                self.assertGreater(actual_g.abs().max().item(), 0)

        plain = self.plain.inner_train_3x3dwc(k, v, self.plain.w3, lr=0.4, implementation="prod")
        self.assertGreater((actual - plain).abs().max().item(), 1e-4)

    def test_bias_only_closed_form_and_outer_gradients_match_explicit_loss(self):
        block = LambdaTTT(TTT(8, 2).double(), use_bias=True, use_lambda=False)
        self.assertIsNone(block.theta_swiglu)
        self.assertIsNone(block.theta_conv)
        with torch.no_grad():
            block.b_swiglu.uniform_(-0.5, 0.5)
            block.b_conv.uniform_(-0.5, 0.5)

        k, v = torch.randn(2, 2, 9, 4, dtype=torch.double), torch.randn(2, 2, 9, 4, dtype=torch.double)
        w1 = block.w1.detach().repeat(2, 1, 1, 1).requires_grad_()
        w2 = block.w2.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = (k @ w1) * F.silu(k @ w2)
        loss = (-prediction * (v + block.b_swiglu)).sum() / 9 * block.scale
        gradients = torch.autograd.grad(loss, (w1, w2), create_graph=True)
        expected = [w - 0.4 * g / (g.norm(dim=-2, keepdim=True) + 1)
                    for w, g in zip((w1, w2), gradients)]
        actual = block.inner_train_simplified_swiglu(k, v, block.w1, block.w2, lr=0.4)
        for first, second in zip(actual, expected):
            torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-14)
        actual_g = torch.autograd.grad(sum(w.square().sum() for w in actual), block.b_swiglu)[0]
        expected_g = torch.autograd.grad(sum(w.square().sum() for w in expected), block.b_swiglu)[0]
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-11, atol=1e-14)
        self.assertGreater(actual_g.abs().max().item(), 0)

        kc, vc = torch.randn(2, 4, 3, 3, dtype=torch.double), torch.randn(2, 4, 3, 3, dtype=torch.double)
        weights = block.w3.detach().repeat(2, 1, 1, 1).requires_grad_()
        pred_c = F.conv2d(kc.reshape(1, 8, 3, 3), weights, padding=1, groups=8).reshape_as(vc)
        loss_c = (-pred_c * (vc + block.b_conv)).sum() / 9 * block.scale
        grad_c = torch.autograd.grad(loss_c, weights, create_graph=True)[0]
        expected_c = weights - 0.4 * grad_c / (grad_c.norm(dim=(-2, -1), keepdim=True) + 1)
        expected_gc = torch.autograd.grad(expected_c.square().sum(), block.b_conv)[0]
        for implementation in ("prod", "conv"):
            actual_c = block.inner_train_3x3dwc(kc, vc, block.w3, lr=0.4, implementation=implementation)
            torch.testing.assert_close(actual_c, expected_c, rtol=1e-12, atol=1e-14)
            actual_gc = torch.autograd.grad(actual_c.square().sum(), block.b_conv)[0]
            torch.testing.assert_close(actual_gc, expected_gc, rtol=1e-11, atol=1e-14)
            self.assertGreater(actual_gc.abs().max().item(), 0)

    def test_bounded_bias_tanh_closed_form_and_outer_gradients_match_explicit_loss(self):
        block = LambdaTTT(TTT(8, 2).double(), use_bias=True, use_lambda=False, b_max=1.3)
        with torch.no_grad():
            block.b_swiglu.uniform_(-1.2, 1.2)
            block.b_conv.uniform_(-1.2, 1.2)

        k, v = torch.randn(2, 2, 9, 4, dtype=torch.double), torch.randn(2, 2, 9, 4, dtype=torch.double)
        w1 = block.w1.detach().repeat(2, 1, 1, 1).requires_grad_()
        w2 = block.w2.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = (k @ w1) * F.silu(k @ w2)
        b_eff = 1.3 * block.b_swiglu.tanh()
        loss = (-prediction * (v + b_eff)).sum() / 9 * block.scale
        gradients = torch.autograd.grad(loss, (w1, w2), create_graph=True)
        expected = [w - 0.4 * g / (g.norm(dim=-2, keepdim=True) + 1)
                    for w, g in zip((w1, w2), gradients)]
        actual = block.inner_train_simplified_swiglu(k, v, block.w1, block.w2, lr=0.4)
        for first, second in zip(actual, expected):
            torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-14)
        actual_g = torch.autograd.grad(sum(w.square().sum() for w in actual), block.b_swiglu)[0]
        expected_g = torch.autograd.grad(sum(w.square().sum() for w in expected), block.b_swiglu)[0]
        torch.testing.assert_close(actual_g, expected_g, rtol=1e-11, atol=1e-14)
        self.assertGreater(actual_g.abs().max().item(), 0)

        kc, vc = torch.randn(2, 4, 3, 3, dtype=torch.double), torch.randn(2, 4, 3, 3, dtype=torch.double)
        weights = block.w3.detach().repeat(2, 1, 1, 1).requires_grad_()
        pred_c = F.conv2d(kc.reshape(1, 8, 3, 3), weights, padding=1, groups=8).reshape_as(vc)
        bc_eff = 1.3 * block.b_conv.tanh()
        loss_c = (-pred_c * (vc + bc_eff)).sum() / 9 * block.scale
        grad_c = torch.autograd.grad(loss_c, weights, create_graph=True)[0]
        expected_c = weights - 0.4 * grad_c / (grad_c.norm(dim=(-2, -1), keepdim=True) + 1)
        expected_gc = torch.autograd.grad(expected_c.square().sum(), block.b_conv)[0]
        for implementation in ("prod", "conv"):
            actual_c = block.inner_train_3x3dwc(kc, vc, block.w3, lr=0.4, implementation=implementation)
            torch.testing.assert_close(actual_c, expected_c, rtol=1e-12, atol=1e-14)
            actual_gc = torch.autograd.grad(actual_c.square().sum(), block.b_conv)[0]
            torch.testing.assert_close(actual_gc, expected_gc, rtol=1e-11, atol=1e-14)
            self.assertGreater(actual_gc.abs().max().item(), 0)


class LambdaBiasMethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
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

    def test_factory_zero_init_and_layer_branch_scopes(self):
        expected = self.model(self.images).detach()
        for name, cls in (("lambda_bias", LambdaBias), ("lambda_bias_tent", LambdaBiasTent)):
            for layers, branches in (("all", {"swiglu": True, "conv": True}),
                                     ([0, 2], {"swiglu": False, "conv": True})):
                with self.subTest(name=name, layers=layers):
                    config = self.config(name)
                    config.update(layers=layers, branches=branches)
                    method = build_method(deepcopy(self.model), config)
                    self.assertIs(type(method), cls)
                    self.assertFalse(any(module.training for module in method.model.modules()))
                    indices = range(3) if layers == "all" else layers
                    names = {f"blocks.{i}.attn.{prefix}_{branch}"
                             for i in indices for prefix in ("theta", "b")
                             for branch, enabled in branches.items() if enabled}
                    self.assertEqual(set(method.parameter_names), names)
                    self.assertEqual({n for n, p in method.model.named_parameters() if p.requires_grad}, names)
                    self.assertEqual({id(p) for p in method.model.parameters() if p.requires_grad},
                                     {id(p) for group in method.optimizer.param_groups for p in group["params"]})
                    with torch.no_grad():
                        torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)
                    for i, block in enumerate(method.model.blocks):
                        self.assertEqual(isinstance(block.attn, LambdaTTT), i in indices)
                        if i in indices:
                            self.assertTrue(block.attn.use_bias)
                            self.assertFalse(block.attn.centered)

    def test_infomax_and_tent_update_theta_and_bias_only(self):
        self.assertIs(LambdaBiasTent.loss, Tent.loss)
        self.assertIs(LambdaBiasTent.step, Tent.step)
        expected = self.model(self.images).detach()
        entropy = -(expected.softmax(1) * expected.log_softmax(1)).sum(1).mean().item()

        for name, is_infomax in (("lambda_bias", True), ("lambda_bias_tent", False)):
            with self.subTest(method=name):
                config = self.config(name)
                config["optimizer"]["lr"] = 0.1
                method = build_method(deepcopy(self.model), config)
                logits, metrics = method.step(self.images)

                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertEqual(metrics["updates"], 1)
                if is_infomax:
                    self.assertAlmostEqual(
                        metrics["loss"],
                        metrics["entropy"] - method.config["diversity_weight"] * metrics["marginal_entropy"],
                        places=6,
                    )
                else:
                    self.assertAlmostEqual(metrics["loss"], entropy, places=6)
                    self.assertEqual(metrics["loss"], metrics["entropy"])
                    self.assertNotIn("marginal_entropy", metrics)

                named = dict(method.model.named_parameters())
                self.assertTrue(any(named[n].count_nonzero() for n in method.parameter_names if ".theta_" in n))
                self.assertTrue(any(named[n].count_nonzero() for n in method.parameter_names if ".b_" in n))
                self.assert_state_equal(
                    self.model.state_dict(),
                    {n: p for n, p in method.model.state_dict().items()
                     if n not in method.parameter_names},
                )

    def test_small_model_parameter_count(self):
        for name in ("lambda_bias", "lambda_bias_tent"):
            with self.subTest(name=name):
                model = build_model("small")
                method = build_method(model, self.config(name))
                self.assertEqual(len(method.parameter_names), len(model.blocks) * 4)
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 10752)

    def test_checkpoint_continuation_reset_and_setting_check(self):
        for name in ("lambda_bias", "lambda_bias_tent"):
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

    def test_inner_bias_only_scopes_updates_reset_and_checkpoint(self):
        self.assertIs(InnerBiasTent.loss, Tent.loss)
        self.assertIs(InnerBiasTent.step, Tent.step)
        expected = self.model(self.images).detach()

        for name, cls, is_infomax in (("inner_bias", InnerBias, True),
                                      ("inner_bias_tent", InnerBiasTent, False)):
            with self.subTest(name=name):
                config = self.config(name)
                config["optimizer"]["lr"] = 0.1
                method = build_method(deepcopy(self.model), config)
                self.assertIs(type(method), cls)
                names = {f"blocks.{i}.attn.b_{branch}" for i in range(3) for branch in ("swiglu", "conv")}
                self.assertEqual(set(method.parameter_names), names)
                self.assertEqual({n for n, p in method.model.named_parameters() if p.requires_grad}, names)
                for block in method.model.blocks:
                    self.assertIsNone(block.attn.theta_swiglu)
                    self.assertIsNone(block.attn.theta_conv)
                with torch.no_grad():
                    torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)

                logits, metrics = method.step(self.images)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertEqual("marginal_entropy" in metrics, is_infomax)
                self.assertTrue(any(p.count_nonzero() for p in method.model.parameters() if p.requires_grad))
                self.assert_state_equal(
                    self.model.state_dict(),
                    {n: p for n, p in method.model.state_dict().items() if n not in method.parameter_names},
                )

                copy = build_method(deepcopy(self.model), deepcopy(config))
                copy.load_state_dict(deepcopy(method.state_dict()))
                first_logits, _ = method.step(self.images * 2)
                second_logits, _ = copy.step(self.images * 2)
                torch.testing.assert_close(first_logits, second_logits, rtol=0, atol=0)
                copy.reset()
                self.assertTrue(all(p.count_nonzero() == 0 for p in copy.model.parameters() if p.requires_grad))

        model = build_model("small")
        method = build_method(model, self.config("inner_bias"))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 5376)

    def test_separate_b_lr_param_groups_reset_and_resume_config(self):
        for name in ("lambda_bias", "lambda_bias_tent"):
            with self.subTest(name=name):
                full_cfg = load_config([ROOT / f"configs/{name}.yaml"],
                                       ["method.optimizer.lr=0.3", "method.b_lr=0.1"])
                method = build_method(deepcopy(self.model), full_cfg["method"])
                self.assertEqual(len(method.optimizer.param_groups), 2)
                self.assertAlmostEqual(method.optimizer.param_groups[0]["lr"], 0.3)
                self.assertAlmostEqual(method.optimizer.param_groups[1]["lr"], 0.1)
                self.assertEqual(method.optimizer.param_groups[0]["momentum"],
                                 method.optimizer.param_groups[1]["momentum"])

                # Verify theta uses lr=0.3 while b uses b_lr=0.1 by comparing with scaled shared lr.
                shared_cfg = deepcopy(full_cfg["method"])
                shared_cfg["b_lr"] = None
                shared_cfg["optimizer"]["lr"] = 0.1
                shared = build_method(deepcopy(self.model), shared_cfg)
                method.step(self.images)
                shared.step(self.images)
                named_sep = dict(method.model.named_parameters())
                named_sh = dict(shared.model.named_parameters())
                for pname in method.parameter_names:
                    if ".b_" in pname:
                        torch.testing.assert_close(named_sep[pname], named_sh[pname], rtol=1e-6, atol=1e-7)
                    elif ".theta_" in pname:
                        torch.testing.assert_close(named_sep[pname], named_sh[pname] * 3.0, rtol=1e-6, atol=1e-7)

                method.reset()
                self.assertFalse(method.optimizer.state)
                self.assertTrue(all(p.count_nonzero() == 0 for p in method.model.parameters() if p.requires_grad))

                other_cfg = load_config([ROOT / f"configs/{name}.yaml"],
                                        ["method.optimizer.lr=0.3", "method.b_lr=0.05"])
                self.assertNotEqual(resume_config(full_cfg), resume_config(other_cfg))
                legacy_cfg = load_config([ROOT / f"configs/{name}.yaml"])
                legacy_without = deepcopy(legacy_cfg)
                legacy_without["method"].pop("b_lr")
                self.assertEqual(resume_config(legacy_cfg), resume_config(legacy_without))

        for bad in (0, -0.1, float("inf"), float("nan")):
            cfg = self.config("lambda_bias")
            cfg["b_lr"] = bad
            with self.assertRaises(ValueError):
                build_method(deepcopy(self.model), cfg)

    def test_inner_bias_tanh_scopes_bounds_reset_and_checkpoint(self):
        full_cfg = load_config([ROOT / "configs/inner_bias_tanh.yaml"])
        config = deepcopy(full_cfg["method"])
        self.assertEqual(config["b_max"], 1.0)
        config["optimizer"]["lr"] = 0.5
        method = build_method(deepcopy(self.model), config)
        self.assertIs(type(method), InnerBiasTanh)
        expected = self.model(self.images).detach()
        with torch.no_grad():
            torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)
        for block in method.model.blocks:
            self.assertEqual(block.attn.b_max, 1.0)
            self.assertIsNone(block.attn.theta_swiglu)
            self.assertIsNone(block.attn.theta_conv)

        # Once phi is non-trivial, bounded tanh(phi) differs from unbounded phi.
        unbounded_cfg = self.config("inner_bias")
        unbounded_cfg["optimizer"]["lr"] = 0.5
        unbounded = build_method(deepcopy(self.model), unbounded_cfg)
        with torch.no_grad():
            for name in method.parameter_names:
                dict(method.model.named_parameters())[name].fill_(1.5)
                dict(unbounded.model.named_parameters())[name].fill_(1.5)
        bounded_logits, _ = method.step(self.images)
        unbounded_logits, _ = unbounded.step(self.images)
        self.assertGreater((bounded_logits - unbounded_logits).abs().max().item(), 1e-4)
        diffs = [(dict(method.model.named_parameters())[n] - dict(unbounded.model.named_parameters())[n]).abs().max().item()
                 for n in method.parameter_names]
        self.assertGreater(max(diffs), 1e-6)

        state = deepcopy(method.state_dict())
        copy = build_method(deepcopy(self.model), deepcopy(config))
        copy.load_state_dict(deepcopy(state))
        l1, _ = method.step(self.images)
        l2, _ = copy.step(self.images)
        torch.testing.assert_close(l1, l2, rtol=0, atol=0)

        changed = deepcopy(config)
        changed["b_max"] = 2.0
        with self.assertRaisesRegex(ValueError, "b_max differs"):
            build_method(deepcopy(self.model), changed).load_state_dict(deepcopy(state))
        other_full = load_config([ROOT / "configs/inner_bias_tanh.yaml"], ["method.b_max=2.0"])
        self.assertNotEqual(resume_config(full_cfg), resume_config(other_full))

        copy.reset()
        self.assertTrue(all(p.count_nonzero() == 0 for p in copy.model.parameters() if p.requires_grad))

        for bad in (None, 0, -1.0, float("inf"), float("nan")):
            bad_cfg = deepcopy(config)
            bad_cfg["b_max"] = bad
            with self.assertRaises(ValueError):
                build_method(deepcopy(self.model), bad_cfg)

        model = build_model("small")
        self.assertEqual(sum(p.numel() for p in build_method(model, self.config("inner_bias_tanh")).model.parameters()
                             if p.requires_grad), 5376)

        self.assertIs(InnerBiasTanhTent.loss, Tent.loss)
        self.assertIs(InnerBiasTanhTent.step, Tent.step)
        tent_full = load_config([ROOT / "configs/inner_bias_tanh_tent.yaml"])
        tent_method = build_method(deepcopy(self.model), tent_full["method"])
        self.assertIs(type(tent_method), InnerBiasTanhTent)
        logits, metrics = tent_method.step(self.images)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        self.assertNotIn("marginal_entropy", metrics)
        self.assertEqual(metrics["loss"], metrics["entropy"])
        tent_other = load_config([ROOT / "configs/inner_bias_tanh_tent.yaml"], ["method.b_max=2.0"])
        self.assertNotEqual(resume_config(tent_full), resume_config(tent_other))
        with self.assertRaisesRegex(ValueError, "b_max differs"):
            build_method(deepcopy(self.model), tent_other["method"]).load_state_dict(
                deepcopy(tent_method.state_dict()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
