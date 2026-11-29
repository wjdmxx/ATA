"""Check EtaTTT inner scaling, theta-only adaptation, and param distribution logging."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import Eta, Lambda, build_method
from models import build_model
from models.eta_ttt import EtaTTT
from models.ttt_block import TTT
from models.vittt import VisionTransformer
import run as run_module
from utils import load_config, resume_config


def small_model():
    return VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                             depth=3, num_heads=2, num_classes=5)


class EtaInnerUpdateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.orig = TTT(8, 2).double()
        self.block = EtaTTT(deepcopy(self.orig), eta_max=1.0)
        with torch.no_grad():
            self.block.theta_swiglu.uniform_(-0.7, 0.7)
            self.block.theta_conv.uniform_(-0.7, 0.7)

    def test_swiglu_post_norm_scaling_and_theta_gradient(self):
        block = self.block
        k, v = torch.randn(2, 2, 9, 4, dtype=torch.double), torch.randn(2, 2, 9, 4, dtype=torch.double)
        w1 = block.w1.detach().repeat(2, 1, 1, 1).requires_grad_()
        w2 = block.w2.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = (k @ w1) * F.silu(k @ w2)
        loss = (-prediction * v).sum() / 9 * block.scale
        gradients = torch.autograd.grad(loss, (w1, w2), create_graph=True)
        eta = 1.0 + block.eta_max * block.theta_swiglu.tanh()
        expected = [w - (0.4 * eta) * (g / (g.norm(dim=-2, keepdim=True) + 1.0))
                    for w, g in zip((w1, w2), gradients)]
        actual = block.inner_train_simplified_swiglu(k, v, block.w1, block.w2, lr=0.4)

        for first, second in zip(actual, expected):
            torch.testing.assert_close(first, second, rtol=1e-12, atol=1e-14)
        actual_grad = torch.autograd.grad(sum(w.square().sum() for w in actual), block.theta_swiglu)[0]
        expected_grad = torch.autograd.grad(sum(w.square().sum() for w in expected), block.theta_swiglu)[0]
        torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=1e-14)
        self.assertGreater(actual_grad.abs().max().item(), 0)

    def test_convolution_post_norm_scaling_and_theta_gradient(self):
        block = self.block
        k, v = torch.randn(2, 4, 3, 3, dtype=torch.double), torch.randn(2, 4, 3, 3, dtype=torch.double)
        weights = block.w3.detach().repeat(2, 1, 1, 1).requires_grad_()
        prediction = F.conv2d(k.reshape(1, 8, 3, 3), weights, padding=1, groups=8).reshape_as(v)
        loss = (-prediction * v).sum() / 9 * block.scale
        gradient = torch.autograd.grad(loss, weights, create_graph=True)[0]
        eta = (1.0 + block.eta_max * block.theta_conv.tanh()).expand(2, -1, -1, -1).reshape(8, 1, 1, 1)
        expected = weights - (0.4 * eta) * (gradient / (gradient.norm(dim=(-2, -1), keepdim=True) + 1.0))
        expected_grad = torch.autograd.grad(expected.square().sum(), block.theta_conv)[0]

        for implementation in ("prod", "conv"):
            actual = block.inner_train_3x3dwc(k, v, block.w3, lr=0.4, implementation=implementation)
            torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)
            actual_grad = torch.autograd.grad(actual.square().sum(), block.theta_conv)[0]
            torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-11, atol=1e-14)
            self.assertGreater(actual_grad.abs().max().item(), 0)


class EtaMethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.config = load_config([ROOT / "configs/eta.yaml"])["method"]
        self.model = small_model().eval()
        self.images = torch.randn(4, 3, 12, 12)

    def test_zero_theta_matches_source_and_branch_switches(self):
        with torch.no_grad():
            expected = self.model(self.images)
        for swiglu, conv in ((True, True), (True, False), (False, True)):
            config = deepcopy(self.config)
            config["branches"] = {"swiglu": swiglu, "conv": conv}
            method = build_method(deepcopy(self.model), config)
            self.assertIs(type(method), Eta)
            with torch.no_grad():
                torch.testing.assert_close(method.model(self.images), expected, rtol=0, atol=0)
            self.assertEqual(len(method.parameter_names), 3 * (swiglu + conv))
            for name in method.parameter_names:
                self.assertEqual(torch.count_nonzero(dict(method.model.named_parameters())[name]).item(), 0)

    def test_layer_selection_theta_only_update_and_reset(self):
        self.config["layers"] = [0, 2]
        before = deepcopy(self.model.state_dict())
        expected = self.model(self.images).detach()
        method = Eta(self.model, self.config)
        self.assertEqual(method.parameter_names, [
            "blocks.0.attn.theta_swiglu", "blocks.0.attn.theta_conv",
            "blocks.2.attn.theta_swiglu", "blocks.2.attn.theta_conv"])
        self.assertIs(type(self.model.blocks[1].attn), TTT)
        selected = {id(p) for p in self.model.parameters() if p.requires_grad}
        optimized = {id(p) for group in method.optimizer.param_groups for p in group["params"]}
        self.assertEqual(selected, optimized)

        logits, metrics = method.step(self.images)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        self.assertAlmostEqual(metrics["loss"], metrics["entropy"] - metrics["marginal_entropy"], places=6)
        self.assertTrue(all(torch.count_nonzero(dict(self.model.named_parameters())[name])
                            for name in method.parameter_names))
        for name, value in before.items():
            torch.testing.assert_close(value, self.model.state_dict()[name], rtol=0, atol=0)
            self.assertFalse(dict(self.model.named_parameters())[name].requires_grad)

        self.assertTrue(method.optimizer.state)
        method.reset()
        self.assertFalse(method.optimizer.state)
        self.assertEqual(method.updates, 0)
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.images), expected, rtol=0, atol=0)

    def test_parameter_counts_match_lambda_for_small_and_base(self):
        lambda_config = load_config([ROOT / "configs/lambda.yaml"])["method"]
        for size, expected_count in (("small", 5376), ("base", 9984)):
            eta_model = build_model(size)
            lam_model = build_model(size)
            eta_method = Eta(eta_model, self.config)
            lam_method = Lambda(lam_model, lambda_config)
            eta_count = sum(p.numel() for p in eta_model.parameters() if p.requires_grad)
            lam_count = sum(p.numel() for p in lam_model.parameters() if p.requires_grad)
            self.assertEqual(eta_count, expected_count)
            self.assertEqual(eta_count, lam_count)
            self.assertEqual(eta_method.parameter_names, lam_method.parameter_names)

    def test_checkpoint_continuation_and_settings_validation(self):
        first = Eta(deepcopy(self.model), self.config)
        second = Eta(deepcopy(self.model), deepcopy(self.config))
        first.step(self.images)
        state = deepcopy(first.state_dict())
        second.load_state_dict(state)
        logits_first, _ = first.step(self.images * 2)
        logits_second, _ = second.step(self.images * 2)
        torch.testing.assert_close(logits_first, logits_second, rtol=0, atol=0)
        for name, value in first.model.state_dict().items():
            torch.testing.assert_close(value, second.model.state_dict()[name], rtol=0, atol=0)

        changed = deepcopy(self.config)
        changed["eta_max"] = 0.5
        with self.assertRaisesRegex(ValueError, "Eta settings differ"):
            Eta(deepcopy(self.model), changed).load_state_dict(state)

        base_config = load_config()
        legacy = deepcopy(base_config)
        legacy["method"].pop("eta_max")
        self.assertEqual(resume_config(base_config), resume_config(legacy))

    def test_invalid_settings(self):
        for layers in ([], [3], [-1], [0, 0], [True], "last"):
            config = deepcopy(self.config)
            config["layers"] = layers
            with self.assertRaises(ValueError):
                Eta(deepcopy(self.model), config)
        for maximum in (0, -1, float("inf"), float("nan")):
            config = deepcopy(self.config)
            config["eta_max"] = maximum
            with self.assertRaises(ValueError):
                Eta(deepcopy(self.model), config)
        self.config["branches"] = {"swiglu": False, "conv": False}
        with self.assertRaises(ValueError):
            Eta(self.model, self.config)


class LearnedParamRecordingTests(unittest.TestCase):
    def _run_smoke(self, method_config_name, overrides=()):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            data_root = root / "imagenet_c"
            rng = np.random.default_rng(7)
            for domain in ("speckle_noise", "saturate"):
                for label in range(2):
                    folder = data_root / domain / "5" / f"n0000000{label}"
                    folder.mkdir(parents=True)
                    for i in range(2):
                        pixels = rng.integers(0, 256, (12, 12, 3), dtype=np.uint8)
                        Image.fromarray(pixels).save(folder / f"{i}.JPEG")
            ckpt = root / "dummy.pth"
            ckpt.write_bytes(b"dummy")
            out_root = root / "outputs"

            config = load_config([ROOT / f"configs/{method_config_name}.yaml"], [
                f"data.root={data_root}",
                "data.group=extra",
                "data.domains=[speckle_noise,saturate]",
                "data.severities=[5]",
                "data.samples=4",
                "data.sampling=random",
                "data.batch_size=2",
                "data.workers=0",
                "data.center_crop=12",
                f"model.checkpoint={ckpt}",
                f"run.output={out_root}",
                "run.device=cpu",
                "run.name=param_dist_smoke",
                *overrides,
            ])

            torch.manual_seed(11)
            tiny_model = VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                                           depth=2, num_heads=2, num_classes=1000).eval()
            with torch.no_grad():
                tiny_model.head.weight.mul_(50)
                for block in tiny_model.blocks:
                    block.attn.w1.mul_(10)
                    block.attn.w2.mul_(10)
                    block.attn.w3.mul_(10)
            orig_make_manifest = run_module.make_manifest
            orig_build_transform = run_module.build_transform

            with patch.object(run_module, "build_model", return_value=tiny_model), \
                 patch.object(run_module, "load_weights"), \
                 patch.object(run_module, "make_manifest",
                              side_effect=lambda cfg, seed: orig_make_manifest(cfg, seed=seed, num_classes=2)), \
                 patch("data.build_transform",
                       side_effect=lambda cfg: orig_build_transform(dict(cfg, resize=None, center_crop=12))), \
                 patch("torch.save", side_effect=AssertionError("Default run must not call torch.save")):
                run_dir = run_module.run(config)

            json_path = run_dir / "learned_params.json"
            npz_path = run_dir / "learned_params.npz"
            report = json.loads(json_path.read_text()) if json_path.is_file() else None
            arrays = dict(np.load(npz_path)) if npz_path.is_file() else None
            return report, arrays

    def test_eta_and_lambda_record_distributions_while_tent_does_not(self):
        eta_report, eta_arrays = self._run_smoke("eta", ["method.optimizer.lr=10.0"])
        self.assertIsNotNone(eta_report)
        self.assertIsNotNone(eta_arrays)
        self.assertEqual(eta_report["kind"], "eta")
        self.assertEqual(eta_report["init_value"], 1.0)
        self.assertEqual(len(eta_report["tasks"]), 2)
        self.assertEqual([t["task_key"] for t in eta_report["tasks"]], ["speckle_noise_s5", "saturate_s5"])
        for task in eta_report["tasks"]:
            # depth=2, dim=8, head_dim=4 -> (8 + 4) * 2 = 24 scalars
            self.assertEqual(task["overall"]["count"], 24)
            self.assertEqual(task["by_branch"]["swiglu"]["count"], 16)
            self.assertEqual(task["by_branch"]["conv"]["count"], 8)
            self.assertEqual(set(task["by_layer"]), {"blocks.0", "blocks.1"})
            self.assertGreater(task["overall"]["min"], 0.0)
            self.assertLess(task["overall"]["max"], 2.0)
            self.assertGreater(task["overall"]["std"], 0.0)
        self.assertEqual(eta_arrays["speckle_noise_s5/blocks.0.attn.swiglu"].shape, (2, 4))
        self.assertEqual(eta_arrays["speckle_noise_s5/blocks.0.attn.conv"].shape, (4,))

        lam_report, lam_arrays = self._run_smoke("lambda", ["method.optimizer.lr=1.0"])
        self.assertIsNotNone(lam_report)
        self.assertIsNotNone(lam_arrays)
        self.assertEqual(lam_report["kind"], "lambda")
        self.assertEqual(lam_report["init_value"], 0.0)
        self.assertEqual(len(lam_report["tasks"]), 2)
        for task in lam_report["tasks"]:
            self.assertEqual(task["overall"]["count"], 24)
            self.assertGreater(task["overall"]["min"], -1.0)
            self.assertLess(task["overall"]["max"], 1.0)
            self.assertGreater(task["overall"]["std"], 0.0)
        self.assertEqual(lam_arrays["saturate_s5/blocks.1.attn.swiglu"].shape, (2, 4))
        self.assertEqual(lam_arrays["saturate_s5/blocks.1.attn.conv"].shape, (4,))

        tent_report, tent_arrays = self._run_smoke("tent")
        self.assertIsNone(tent_report)
        self.assertIsNone(tent_arrays)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
