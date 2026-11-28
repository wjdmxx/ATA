"""Checks for LambdaEATA: theta-only EATA Fisher, filtering, updates and resets."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run as run_module
from methods import EATA, LambdaEATA, build_method, build_optimizer
from models.lambda_ttt import LambdaTTT
from models.vittt import VisionTransformer
from utils import load_config


class LambdaEATATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.model = VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                                       depth=3, num_heads=2, num_classes=5).eval()
        # Make theta updates and Fisher gradients clearly visible on the tiny fixture.
        with torch.no_grad():
            self.model.head.weight.mul_(50)
        self.images = torch.randn(4, 3, 12, 12)
        self.clean_loader = DataLoader(
            TensorDataset(self.images, torch.zeros(len(self.images), dtype=torch.long)),
            batch_size=2,
        )

    def config(self):
        return load_config([ROOT / "configs/lambda_eata.yaml"])["method"]

    def adapting_config(self, fisher_alpha=2000.0):
        config = self.config()
        # Ensure the random fixture passes entropy and cosine-similarity filters.
        config["eata"].update(e_margin=2.0, d_margin=2.0, fisher_alpha=fisher_alpha)
        return config

    def assert_state_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)

    def test_factory_zero_theta_and_layer_branch_scopes(self):
        expected = self.model(self.images).detach()
        for layers, branches in (("all", {"swiglu": True, "conv": True}),
                                 ([0, 2], {"swiglu": False, "conv": True})):
            with self.subTest(layers=layers):
                config = self.config()
                config.update(layers=layers, branches=branches)
                method = build_method(deepcopy(self.model), config)
                self.assertIs(type(method), LambdaEATA)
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

    def test_fisher_requires_estimation_uses_pseudo_labels_and_preserves_source(self):
        method = build_method(deepcopy(self.model), self.config())
        with self.assertRaisesRegex(RuntimeError, "estimate_fisher"):
            method.step(self.images)

        before = deepcopy(method.model.state_dict())
        method.estimate_fisher(self.clean_loader)
        fishers = {name: (f.clone(), ref.clone()) for name, (f, ref) in method.fishers.items()}
        other_labels = DataLoader(TensorDataset(self.images, torch.full((len(self.images),), 4)), batch_size=2)
        method.estimate_fisher(other_labels)

        self.assertEqual(set(fishers), set(method.parameter_names))
        self.assert_state_equal(before, method.model.state_dict())
        self.assertFalse(method.optimizer.state)
        for name, (fisher, reference) in fishers.items():
            torch.testing.assert_close(fisher, method.fishers[name][0], rtol=0, atol=0)
            torch.testing.assert_close(reference, torch.zeros_like(reference), rtol=0, atol=0)
        self.assertTrue(any(fisher.count_nonzero() for fisher, _ in fishers.values()))

    def test_step_matches_existing_eata_with_theta_parameters(self):
        self.assertIs(LambdaEATA.estimate_fisher, EATA.estimate_fisher)
        self.assertIs(LambdaEATA.step, EATA.step)
        for prediction in ("before_update", "after_update"):
            for fisher_alpha in (2000.0, 0.0):
                with self.subTest(prediction=prediction, fisher_alpha=fisher_alpha):
                    config = self.adapting_config(fisher_alpha=fisher_alpha)
                    config.update(steps=2, prediction=prediction)
                    method = build_method(deepcopy(self.model), config)
                    method.estimate_fisher(self.clean_loader)

                    # Independently wire the existing EATA to an identical Lambda model.
                    reference = EATA(deepcopy(method.model), config)
                    reference.model.requires_grad_(False)
                    parameters = dict(reference.model.named_parameters())
                    for name in method.parameter_names:
                        parameters[name].requires_grad_(True)
                    reference.parameter_names = list(method.parameter_names)
                    reference.optimizer = build_optimizer(
                        [parameters[name] for name in method.parameter_names], config["optimizer"])
                    reference.estimate_fisher(self.clean_loader)

                    logits, metrics = method.step(self.images)
                    ref_logits, ref_metrics = reference.step(self.images)
                    torch.testing.assert_close(logits, ref_logits, rtol=0, atol=0)
                    self.assertEqual(metrics, ref_metrics)
                    self.assertEqual(metrics["updates"], 2)
                    self.assertEqual(metrics["n_selected"], len(self.images))
                    if fisher_alpha == 0.0:
                        self.assertEqual(metrics["fisher_penalty"], 0.0)
                    else:
                        self.assertGreater(metrics["fisher_penalty"], 0.0)
                    self.assert_state_equal(method.model.state_dict(), reference.model.state_dict())
                    self.assertTrue(any(p.count_nonzero() for p in method.model.parameters() if p.requires_grad))
                    self.assert_state_equal(self.model.state_dict(),
                                            {n: p for n, p in method.model.state_dict().items()
                                             if n not in method.parameter_names})

    def test_empty_filters_skip_update_and_preserve_theta_and_momentum(self):
        for stage in ("entropy", "cosine"):
            with self.subTest(stage=stage):
                method = build_method(deepcopy(self.model), self.adapting_config())
                method.estimate_fisher(self.clean_loader)
                method.step(self.images)
                before = deepcopy(method.model.state_dict())
                momentum = [state["momentum_buffer"].clone() for state in method.optimizer.state.values()]
                self.assertTrue(any(value.count_nonzero() for value in momentum))
                if stage == "entropy":
                    method.e_margin = 0.0
                else:
                    method.options["d_margin"] = 0.0
                _, metrics = method.step(self.images)
                self.assertEqual(metrics["updates"], 0)
                self.assertEqual(method.updates, 1)
                self.assertIsNone(metrics["loss"])
                self.assertIsNone(metrics["fisher_penalty"])
                self.assert_state_equal(before, method.model.state_dict())
                for expected, state in zip(momentum, method.optimizer.state.values()):
                    torch.testing.assert_close(expected, state["momentum_buffer"], rtol=0, atol=0)

    def test_reset_restores_zero_theta_clears_ema_and_keeps_fisher(self):
        method = build_method(deepcopy(self.model), self.adapting_config())
        method.estimate_fisher(self.clean_loader)
        saved_fishers = {name: f.clone() for name, (f, _) in method.fishers.items()}
        method.step(self.images)
        self.assertIsNotNone(method.current_model_probs)
        self.assertTrue(method.optimizer.state)

        method.reset()
        self.assertIsNone(method.current_model_probs)
        self.assertFalse(method.optimizer.state)
        self.assertEqual(method.updates, 0)
        self.assertTrue(all(p.count_nonzero() == 0 for p in method.model.parameters() if p.requires_grad))
        for name, fisher in saved_fishers.items():
            torch.testing.assert_close(fisher, method.fishers[name][0], rtol=0, atol=0)
        with torch.no_grad():
            torch.testing.assert_close(method.model(self.images), self.model(self.images), rtol=0, atol=0)

    def test_checkpoint_is_deferred_like_eata(self):
        method = build_method(deepcopy(self.model), self.config())
        with self.assertRaises(NotImplementedError):
            method.state_dict()

    def test_run_estimates_fisher_for_lambda_eata_even_when_alpha_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clean_root = tmp_path / "clean"
            corr_root = tmp_path / "imagenet_c"
            out_root = tmp_path / "outputs"
            ckpt = tmp_path / "dummy.pth"
            ckpt.write_bytes(b"checkpoint")

            # Create tiny 2-class clean and corrupted folders, patching class count to 2.
            for folder in (clean_root, corr_root / "gaussian_noise" / "5"):
                for cls_name in ("n000", "n001"):
                    (folder / cls_name).mkdir(parents=True, exist_ok=True)
                    for idx in range(2):
                        Image.new("RGB", (12, 12), color=(idx * 80, 40, 120)).save(
                            folder / cls_name / f"{idx}.JPEG")

            config = load_config([ROOT / "configs/lambda_eata.yaml"], [
                f"data.root={corr_root}",
                "data.domains=[gaussian_noise]",
                "data.severities=[5]",
                "data.samples=4",
                "data.sampling=random",
                "data.batch_size=2",
                "data.workers=0",
                "data.center_crop=12",
                f"model.checkpoint={ckpt}",
                f"run.output={out_root}",
                "run.device=cpu",
                "run.name=lambda_eata_smoke",
                f"method.eata.fisher_root={clean_root}",
                "method.eata.fisher_size=4",
                "method.eata.fisher_batch_size=2",
                "method.eata.fisher_alpha=0.0",
                "method.eata.e_margin=2.0",
                "method.eata.d_margin=2.0",
            ])

            tiny_model = VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                                           depth=2, num_heads=2, num_classes=1000).eval()
            orig_make_manifest = run_module.make_manifest
            orig_build_transform = run_module.build_transform

            with patch.object(run_module, "build_model", return_value=tiny_model), \
                 patch.object(run_module, "load_weights"), \
                 patch.object(run_module, "make_manifest",
                              side_effect=lambda cfg, seed: orig_make_manifest(cfg, seed=seed, num_classes=2)), \
                 patch("data.build_transform",
                       side_effect=lambda cfg: orig_build_transform(dict(cfg, resize=None, center_crop=12))):
                run_dir = run_module.run(config)

            self.assertTrue((run_dir / "fisher_samples.json").is_file())
            self.assertTrue((run_dir / "summary.json").is_file())
            import json
            metadata = json.loads((run_dir / "metadata.json").read_text())
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["fisher"]["samples"], 4)
            self.assertEqual(metadata["fisher"]["batches"], 2)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
