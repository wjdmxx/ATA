"""Check W0-only adaptation across all, first-six, and last-six blocks."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import W0, W0First6, W0Last6, build_method
from models.lambda_ttt import LambdaTTT
from models.vittt import VisionTransformer
from utils import load_config


class W0OnlyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        self.model = VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                                       depth=12, num_heads=2, num_classes=5).eval()
        with torch.no_grad():
            self.model.head.weight.mul_(50)
        self.images = torch.randn(4, 3, 12, 12)

    def assert_model_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)

    def test_all_first6_and_last6_scopes_update_and_reset(self):
        cases = [
            ("configs/w0.yaml", W0, range(12)),
            ("configs/w0_first6.yaml", W0First6, range(6)),
            ("configs/w0_last6.yaml", W0Last6, range(6, 12)),
        ]
        for config_path, expected_cls, expected_blocks in cases:
            with self.subTest(config_path=config_path):
                model = deepcopy(self.model)
                expected = model(self.images).detach()
                source = deepcopy(model.state_dict())
                config = load_config([ROOT / config_path])["method"]
                self.assertEqual(config["optimizer"]["lr"], 0.001)

                # Make the randomly initialized tiny fixture's deep-block W0 step visible in FP32.
                config["optimizer"]["lr"] = 0.1
                method = build_method(model, config)
                self.assertIs(type(method), expected_cls)
                self.assertFalse(any(isinstance(m, LambdaTTT) for m in model.modules()))
                names = {f"blocks.{i}.attn.{key}" for i in expected_blocks
                         for key in ("w1", "w2", "w3")}
                self.assertEqual(set(method.parameter_names), names)
                self.assertEqual({name for name, p in model.named_parameters() if p.requires_grad}, names)
                self.assertEqual({id(p) for p in model.parameters() if p.requires_grad},
                                 {id(p) for group in method.optimizer.param_groups for p in group["params"]})
                self.assertEqual(len(method.optimizer.param_groups), 1)
                self.assertFalse(any(module.training for module in model.modules()))

                logits, metrics = method.step(self.images)
                torch.testing.assert_close(logits, expected, rtol=0, atol=0)
                self.assertAlmostEqual(metrics["loss"], metrics["entropy"] - metrics["marginal_entropy"], places=6)
                for name, parameter in model.named_parameters():
                    if name in names:
                        self.assertFalse(torch.equal(parameter, source[name]), name)
                    else:
                        torch.testing.assert_close(parameter, source[name], rtol=0, atol=0)

                self.assertTrue(method.optimizer.state)
                method.reset()
                self.assertFalse(method.optimizer.state)
                self.assertEqual(method.updates, 0)
                self.assert_model_equal(model.state_dict(), source)
                with torch.no_grad():
                    torch.testing.assert_close(model(self.images), expected, rtol=0, atol=0)

    def test_custom_layers_branches_and_empty_intersection(self):
        config = load_config([ROOT / "configs/w0_last6.yaml"])["method"]
        config.update(layers=[0, 7, 11], branches={"swiglu": False, "conv": True})
        method = build_method(deepcopy(self.model), config)
        self.assertEqual(set(method.parameter_names), {"blocks.7.attn.w3", "blocks.11.attn.w3"})

        empty_config = load_config([ROOT / "configs/w0_first6.yaml"])["method"]
        empty_config["layers"] = [6, 7]
        with self.assertRaisesRegex(ValueError, "No W0 parameters selected"):
            build_method(deepcopy(self.model), empty_config)

    def test_checkpoint_continuation_and_settings_validation(self):
        config = load_config([ROOT / "configs/w0_first6.yaml"])["method"]
        config["optimizer"]["lr"] = 0.1
        first = build_method(deepcopy(self.model), config)
        second = build_method(deepcopy(self.model), deepcopy(config))
        first.step(self.images)
        state = deepcopy(first.state_dict())
        second.load_state_dict(state)
        logits, _ = first.step(self.images * 2)
        restored_logits, _ = second.step(self.images * 2)
        torch.testing.assert_close(logits, restored_logits, rtol=0, atol=0)
        self.assert_model_equal(first.model.state_dict(), second.model.state_dict())

        changed = deepcopy(config)
        changed["branches"]["conv"] = False
        with self.assertRaisesRegex(ValueError, "W0 settings differ"):
            build_method(deepcopy(self.model), changed).load_state_dict(state)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
