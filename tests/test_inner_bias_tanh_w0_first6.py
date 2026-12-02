"""Check full-depth bounded inner bias and first-six-block W0 adaptation."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods import InnerBiasTanhW0First6, build_method
from models.vittt import VisionTransformer
from utils import load_config, resume_config


class InnerBiasTanhW0First6Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                                       depth=12, num_heads=2, num_classes=5).eval()
        with torch.no_grad():
            self.model.head.weight.mul_(50)
        self.images = torch.randn(4, 3, 12, 12)
        self.full_config = load_config([ROOT / "configs/inner_bias_tanh_w0_first6.yaml"])
        self.config = self.full_config["method"]

    def assert_model_equal(self, first, second):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)

    def test_scopes_update_and_reset(self):
        expected = self.model(self.images).detach()
        source = deepcopy(self.model.state_dict())
        method = build_method(self.model, self.config)
        self.assertIs(type(method), InnerBiasTanhW0First6)

        names = {f"blocks.{i}.attn.{key}" for i in range(12)
                 for key in ("b_swiglu", "b_conv")}
        names.update(f"blocks.{i}.attn.{key}" for i in range(6) for key in ("w1", "w2", "w3"))
        self.assertEqual(set(method.parameter_names), names)
        self.assertEqual({name for name, p in self.model.named_parameters() if p.requires_grad}, names)
        self.assertFalse(any("theta_" in name for name, _ in self.model.named_parameters()))
        self.assertEqual({id(p) for p in self.model.parameters() if p.requires_grad},
                         {id(p) for group in method.optimizer.param_groups for p in group["params"]})
        self.assertEqual([group["lr"] for group in method.optimizer.param_groups], [0.1, 0.001])
        self.assertFalse(any(module.training for module in self.model.modules()))

        logits, metrics = method.step(self.images)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        self.assertAlmostEqual(metrics["loss"], metrics["entropy"] - metrics["marginal_entropy"], places=6)
        for name, parameter in self.model.named_parameters():
            if name in names:
                self.assertFalse(torch.equal(parameter, source.get(name, torch.zeros_like(parameter))), name)
            else:
                torch.testing.assert_close(parameter, source[name], rtol=0, atol=0)
        self.assertTrue(method.optimizer.state)

        method.reset()
        self.assertFalse(method.optimizer.state)
        self.assertEqual(method.updates, 0)
        self.assertTrue(all(p.count_nonzero() == 0
                            for name, p in self.model.named_parameters() if name.rsplit(".", 1)[-1] in ("b_swiglu", "b_conv")))
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.images), expected, rtol=0, atol=0)

    def test_custom_layers_and_branch_selection(self):
        self.config.update(layers=[0, 7, 11], branches={"swiglu": False, "conv": True})
        method = build_method(self.model, self.config)
        self.assertEqual(set(method.parameter_names), {
            "blocks.0.attn.b_conv", "blocks.7.attn.b_conv", "blocks.11.attn.b_conv",
            "blocks.0.attn.w3"})

    def test_invalid_hyperparameters(self):
        bad_w0 = deepcopy(self.config)
        bad_w0["w0_lr"] = 0.0
        with self.assertRaisesRegex(ValueError, "w0_lr"):
            build_method(deepcopy(self.model), bad_w0)
        bad_bmax = deepcopy(self.config)
        bad_bmax["b_max"] = 0.0
        with self.assertRaisesRegex(ValueError, "b_max"):
            build_method(deepcopy(self.model), bad_bmax)

    def test_checkpoint_continuation_and_resume_config(self):
        resumed = resume_config(self.full_config)
        self.assertEqual(resumed["method"]["b_max"], 1.0)
        self.assertEqual(resumed["method"]["w0_lr"], 0.001)

        first = build_method(deepcopy(self.model), self.config)
        second = build_method(deepcopy(self.model), deepcopy(self.config))
        first.step(self.images)
        state = deepcopy(first.state_dict())
        second.load_state_dict(state)
        logits, _ = first.step(self.images * 2)
        restored_logits, _ = second.step(self.images * 2)
        torch.testing.assert_close(logits, restored_logits, rtol=0, atol=0)
        self.assert_model_equal(first.model.state_dict(), second.model.state_dict())

        changed_bmax = deepcopy(self.config)
        changed_bmax["b_max"] = 2.0
        with self.assertRaisesRegex(ValueError, "b_max"):
            build_method(deepcopy(self.model), changed_bmax).load_state_dict(state)

        changed_layers = deepcopy(self.config)
        changed_layers["layers"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "Lambda settings differ"):
            build_method(deepcopy(self.model), changed_layers).load_state_dict(state)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
