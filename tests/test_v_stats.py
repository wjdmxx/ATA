"""Verify v-extraction position, oracle layer-wise calibration equivalence, and online stats."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze_v_stats as vs
from methods import build_method
from models.vittt import VisionTransformer
from utils import load_config


def tiny_vittt():
    return VisionTransformer(img_size=12, patch_size=4, embed_dim=8,
                             depth=3, num_heads=2, num_classes=5).eval()


class VStatsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(61)
        self.model = tiny_vittt()
        self.clean_images = torch.randn(10, 3, 12, 12)
        self.clean_labels = torch.randint(0, 5, (10,))
        self.shifted_images = torch.randn(10, 3, 12, 12) * 1.3 + 0.7
        self.shifted_labels = torch.randint(0, 5, (10,))
        # Use uneven last batch (4, 4, 2) to test sample-weighted accumulation.
        self.clean_loader = DataLoader(TensorDataset(self.clean_images, self.clean_labels),
                                       batch_size=4, shuffle=False)
        self.shifted_loader = DataLoader(TensorDataset(self.shifted_images, self.shifted_labels),
                                         batch_size=4, shuffle=False)

    def test_extract_block_v_matches_exact_inner_train_inputs(self):
        model = deepcopy(self.model)
        captured = []

        orig_sw = model.blocks[0].attn.inner_train_simplified_swiglu
        orig_cv = model.blocks[0].attn.inner_train_3x3dwc

        def spy_sw(k, v, w1, w2, lr=1.0):
            captured.append(("sw", v.detach().clone()))
            return orig_sw(k, v, w1, w2, lr)

        def spy_cv(k, v, w, lr=1.0, implementation="prod"):
            captured.append(("cv", v.detach().clone()))
            return orig_cv(k, v, w, lr, implementation)

        model.blocks[0].attn.inner_train_simplified_swiglu = spy_sw
        model.blocks[0].attn.inner_train_3x3dwc = spy_cv

        with torch.no_grad():
            x0 = model.patch_embed(self.clean_images[:4])
            v1_ext, v2_ext = vs.extract_block_v(model.blocks[0], x0)
            model.blocks[0](x0)

        self.assertEqual([tag for tag, _ in captured], ["sw", "cv"])
        torch.testing.assert_close(v1_ext, captured[0][1], rtol=0, atol=0)
        torch.testing.assert_close(v2_ext, captured[1][1], rtol=0, atol=0)

    def test_fast_oracle_matches_naive_sequential_passes_and_zero_shift(self):
        device = torch.device("cpu")
        source_stats = vs.compute_source_stats(deepcopy(self.model), self.clean_loader, device)

        # On clean data itself, oracle b* must be ~0 and match source predictions.
        clean_res = vs.run_oracle_domain(deepcopy(self.model), self.clean_loader, source_stats, device, batch_size=4)
        for idx, entry in clean_res["b_star"].items():
            torch.testing.assert_close(entry["swiglu"], torch.zeros_like(entry["swiglu"]), rtol=0, atol=1e-6)
            torch.testing.assert_close(entry["conv"], torch.zeros_like(entry["conv"]), rtol=0, atol=1e-6)

        # Fast single-decode oracle vs naive multi-pass oracle on shifted data.
        fast_res = vs.run_oracle_domain(deepcopy(self.model), self.shifted_loader, source_stats, device, batch_size=4)

        naive_model = vs.wrap_with_v_bias(deepcopy(self.model))
        vs.reset_v_bias(naive_model)
        for layer_idx in range(len(naive_model.blocks)):
            v1_list, v2_list = [], []

            def make_hook():
                def hook(module, args):
                    v1, v2 = vs.extract_v_from_attn_input(module, args[0], args[1], args[2])
                    v1_list.append(v1)
                    v2_list.append(v2)
                return hook

            handle = naive_model.blocks[layer_idx].attn.register_forward_pre_hook(make_hook())
            with torch.no_grad():
                for imgs, _ in self.shifted_loader:
                    naive_model(imgs)
            handle.remove()
            mu_sw = torch.cat(v1_list, dim=0).double().mean(dim=(0, 2), keepdim=True).float()
            mu_cv = torch.cat(v2_list, dim=0).double().mean(dim=(0, 2, 3), keepdim=True).float()
            with torch.no_grad():
                naive_model.blocks[layer_idx].attn.b_swiglu.copy_(source_stats[layer_idx]["swiglu_mean"] - mu_sw)
                naive_model.blocks[layer_idx].attn.b_conv.copy_(source_stats[layer_idx]["conv_mean"] - mu_cv)

        with torch.no_grad():
            expected_logits = naive_model(self.shifted_images)
        expected_top1 = 100.0 * float((expected_logits.argmax(dim=1) == self.shifted_labels).float().mean())

        self.assertAlmostEqual(fast_res["top1"], expected_top1, places=5)
        for idx in range(len(naive_model.blocks)):
            torch.testing.assert_close(fast_res["b_star"][idx]["swiglu"],
                                       naive_model.blocks[idx].attn.b_swiglu, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(fast_res["b_star"][idx]["conv"],
                                       naive_model.blocks[idx].attn.b_conv, rtol=1e-5, atol=1e-6)

    def test_online_cumulative_before_update_and_sample_weighting(self):
        device = torch.device("cpu")
        source_stats = vs.compute_source_stats(deepcopy(self.model), self.clean_loader, device)

        # Batch 0 prediction in online mode must match source bit-for-bit (b=0 before first update).
        one_batch = DataLoader(TensorDataset(self.shifted_images[:4], self.shifted_labels[:4]),
                               batch_size=4, shuffle=False)
        with torch.no_grad():
            src_top1 = 100.0 * float((self.model(self.shifted_images[:4]).argmax(dim=1) == self.shifted_labels[:4]).float().mean())
        res_one = vs.run_online_stat_domain(deepcopy(self.model), one_batch, source_stats, device, mode="cumulative")
        self.assertEqual(res_one["top1"], src_top1)

        # For layer 0, v does not depend on any earlier b, so cumulative final b[0] must equal oracle b*[0]
        # even with uneven last batch (4, 4, 2)!
        cum_res = vs.run_online_stat_domain(deepcopy(self.model), self.shifted_loader, source_stats, device, mode="cumulative")
        oracle_res = vs.run_oracle_domain(deepcopy(self.model), self.shifted_loader, source_stats, device, batch_size=4)
        torch.testing.assert_close(cum_res["b_final"][0]["swiglu"], oracle_res["b_star"][0]["swiglu"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(cum_res["b_final"][0]["conv"], oracle_res["b_star"][0]["conv"], rtol=1e-5, atol=1e-6)

        # EMA mode also runs cleanly and produces non-zero b_final.
        ema_res = vs.run_online_stat_domain(deepcopy(self.model), self.shifted_loader, source_stats, device,
                                            mode="ema", ema_momentum=0.9)
        self.assertGreater(ema_res["b_final"][0]["swiglu"].abs().max().item(), 0.0)

    def test_checkpoint_effective_b_and_compare_metrics(self):
        cfg = load_config([ROOT / "configs/inner_bias_tanh.yaml"], ["method.b_max=1.5"])
        method = build_method(deepcopy(self.model), cfg["method"])
        with torch.no_grad():
            for idx, blk in enumerate(method.model.blocks):
                blk.attn.b_swiglu.fill_(0.5 + 0.1 * idx)
                blk.attn.b_conv.fill_(-0.3 - 0.1 * idx)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "fake_s5.pt"
            torch.save({"config": cfg, "model": method.model.state_dict()}, ckpt)
            eff_b, mname, b_max = vs.extract_effective_b_from_checkpoint(ckpt, depth=3)

        self.assertEqual(mname, "inner_bias_tanh")
        self.assertEqual(b_max, 1.5)
        expected_sw0 = 1.5 * torch.full_like(eff_b[0]["swiglu"], 0.5).tanh()
        torch.testing.assert_close(eff_b[0]["swiglu"], expected_sw0, rtol=1e-6, atol=1e-6)

        # Comparing b with 2 * b gives cos = +1.0 and norm_ratio = 0.5.
        oracle_b = {i: {"swiglu": 2.0 * eff_b[i]["swiglu"], "conv": 2.0 * eff_b[i]["conv"]} for i in eff_b}
        comp = vs.compare_b_with_oracle(eff_b, oracle_b)
        self.assertAlmostEqual(comp["global_all"]["cos"], 1.0, places=6)
        self.assertAlmostEqual(comp["global_all"]["norm_ratio"], 0.5, places=6)
        dist = vs.summarize_b_distribution(oracle_b)
        self.assertGreater(dist["frac_gt_1"], 0.0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
