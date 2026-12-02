"""Source stats, layer-wise oracle b*, online statistical b, and comparison with learned b."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from data import ImageNetImages, build_transform, get_tasks, make_manifest, task_folder
from models import build_model, load_weights
from models.lambda_ttt import LambdaTTT
from utils import ROOT, load_config, resolve_machine_path, seed_everything, write_json


def wrap_with_v_bias(model):
    """Wrap every TTT block with unbounded v-bias (lambda=0) in eval mode."""
    model.eval().requires_grad_(False)
    for block in model.blocks:
        if not isinstance(block.attn, LambdaTTT):
            block.attn = LambdaTTT(block.attn, use_bias=True, use_lambda=False, b_max=None)
    model.eval().requires_grad_(False)
    return model


def reset_v_bias(model):
    with torch.no_grad():
        for block in model.blocks:
            block.attn.b_swiglu.zero_()
            block.attn.b_conv.zero_()


def set_v_bias(model, b_dict):
    with torch.no_grad():
        for idx, block in enumerate(model.blocks):
            block.attn.b_swiglu.copy_(b_dict[idx]["swiglu"].to(block.attn.b_swiglu.device, dtype=block.attn.b_swiglu.dtype))
            block.attn.b_conv.copy_(b_dict[idx]["conv"].to(block.attn.b_conv.device, dtype=block.attn.b_conv.dtype))


def extract_v_from_attn_input(attn, x_norm, h, w):
    """Extract (v1, v2) at the exact position and shapes where b_swiglu / b_conv are added."""
    b, n, c = x_norm.shape
    d = c // attn.num_heads
    _, _, v1, _, _, v2 = torch.split(attn.qkv(x_norm), [c, c, c, d, d, d], dim=-1)
    v1 = v1.reshape(b, n, attn.num_heads, d).transpose(1, 2)   # [B, H, N, d]
    v2 = v2.reshape(b, h, w, d).permute(0, 3, 1, 2)            # [B, d, h, w]
    return v1, v2


def extract_block_v(block, x):
    """Apply block.cpe and block.norm1, then extract (v1, v2) before TTT inner training."""
    b, n, c = x.shape
    h = w = int(n ** 0.5)
    x_cpe = x + block.cpe(x.reshape(b, h, w, c).permute(0, 3, 1, 2)).flatten(2).transpose(1, 2)
    return extract_v_from_attn_input(block.attn, block.norm1(x_cpe), h, w)


class _RunningMoments:
    """Exact float64 accumulator for channel mean, token-level std, and image-mean std."""
    def __init__(self, shape):
        self.sum_img = torch.zeros(shape, dtype=torch.float64)
        self.sum_img_sq = torch.zeros(shape, dtype=torch.float64)
        self.sum_tok_sq = torch.zeros(shape, dtype=torch.float64)
        self.count = 0

    def update(self, v, token_dims):
        v64 = v.detach().to(dtype=torch.float64)
        img_mean = v64.mean(dim=token_dims, keepdim=True)      # [B, ...]
        tok_sq_mean = v64.square().mean(dim=token_dims, keepdim=True)
        self.sum_img += img_mean.sum(dim=0, keepdim=True).cpu()
        self.sum_img_sq += img_mean.square().sum(dim=0, keepdim=True).cpu()
        self.sum_tok_sq += tok_sq_mean.sum(dim=0, keepdim=True).cpu()
        self.count += v.shape[0]

    def finalize(self):
        mean = self.sum_img / self.count
        var_tok = (self.sum_tok_sq / self.count - mean.square()).clamp_min(0.0)
        var_img = (self.sum_img_sq / self.count - mean.square()).clamp_min(0.0)
        return mean.float(), var_tok.sqrt().float(), var_img.sqrt().float()


@torch.no_grad()
def compute_source_stats(model, loader, device):
    """Compute per-layer, per-branch clean source mean and std of v."""
    model = wrap_with_v_bias(model)
    reset_v_bias(model)
    depth = len(model.blocks)
    sw_acc = [_RunningMoments(block.attn.b_swiglu.shape) for block in model.blocks]
    cv_acc = [_RunningMoments(block.attn.b_conv.shape) for block in model.blocks]

    hooks = []
    for idx, block in enumerate(model.blocks):
        def make_hook(layer_idx):
            def hook(module, args):
                x_norm, h, w = args[0], args[1], args[2]
                v1, v2 = extract_v_from_attn_input(module, x_norm, h, w)
                sw_acc[layer_idx].update(v1, token_dims=(2,))
                cv_acc[layer_idx].update(v2, token_dims=(2, 3))
            return hook
        hooks.append(block.attn.register_forward_pre_hook(make_hook(idx)))

    try:
        for images, _ in loader:
            model(images.to(device, non_blocking=device.type == "cuda"))
    finally:
        for h in hooks:
            h.remove()

    stats = {}
    for idx in range(depth):
        sw_mean, sw_std, sw_img_std = sw_acc[idx].finalize()
        cv_mean, cv_std, cv_img_std = cv_acc[idx].finalize()
        stats[idx] = {
            "swiglu_mean": sw_mean,
            "swiglu_std": sw_std,
            "swiglu_img_std": sw_img_std,
            "conv_mean": cv_mean,
            "conv_std": cv_std,
            "conv_img_std": cv_img_std,
        }
    return stats


@torch.no_grad()
def run_oracle_domain(model, loader, source_stats, device, batch_size=64):
    """Sequential layer-wise offline oracle calibration b*_l = mu_src_l - mu_D_l + full evaluation.

    Single pass of image decoding + patch_embed into CPU RAM, then layer-by-layer in-place
    feature propagation: mathematically identical to running 12 sequential passes + 1 eval pass.
    """
    model = wrap_with_v_bias(model)
    reset_v_bias(model)
    started = time.perf_counter()

    # Pass 0: decode images once and compute patch_embed features.
    total = len(loader.dataset)
    x_buf = None
    labels_all = torch.empty(total, dtype=torch.long)
    offset = 0
    for images, labels in loader:
        bsz = len(labels)
        feats = model.patch_embed(images.to(device, non_blocking=device.type == "cuda")).cpu()
        if x_buf is None:
            x_buf = torch.empty((total, *feats.shape[1:]), dtype=feats.dtype)
        x_buf[offset:offset + bsz] = feats
        labels_all[offset:offset + bsz] = labels
        offset += bsz

    b_star = {}
    mu_domain = {}
    for idx, block in enumerate(model.blocks):
        sw_acc = _RunningMoments(block.attn.b_swiglu.shape)
        cv_acc = _RunningMoments(block.attn.b_conv.shape)
        for start in range(0, total, batch_size):
            xb = x_buf[start:start + batch_size].to(device, non_blocking=device.type == "cuda")
            v1, v2 = extract_block_v(block, xb)
            sw_acc.update(v1, token_dims=(2,))
            cv_acc.update(v2, token_dims=(2, 3))
        sw_mu_d, _, _ = sw_acc.finalize()
        cv_mu_d, _, _ = cv_acc.finalize()

        b_sw = source_stats[idx]["swiglu_mean"] - sw_mu_d
        b_cv = source_stats[idx]["conv_mean"] - cv_mu_d
        block.attn.b_swiglu.copy_(b_sw.to(device))
        block.attn.b_conv.copy_(b_cv.to(device))
        b_star[idx] = {"swiglu": b_sw.clone(), "conv": b_cv.clone()}
        mu_domain[idx] = {"swiglu": sw_mu_d.clone(), "conv": cv_mu_d.clone()}

        # Propagate features through this block using the newly calibrated b*_idx.
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            xb = x_buf[start:end].to(device, non_blocking=device.type == "cuda")
            x_buf[start:end] = block(xb).cpu()

    # Final classification head evaluation over all samples.
    correct1 = correct5 = 0
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        xb = x_buf[start:end].to(device, non_blocking=device.type == "cuda")
        logits = model.head(model.norm(xb).mean(dim=1))
        pred = logits.topk(5, dim=1).indices.cpu()
        lbl = labels_all[start:end]
        correct1 += int((pred[:, 0] == lbl).sum())
        correct5 += int((pred == lbl[:, None]).any(dim=1).sum())

    return {
        "samples": total,
        "correct1": correct1,
        "correct5": correct5,
        "top1": 100.0 * correct1 / total,
        "top5": 100.0 * correct5 / total,
        "seconds": time.perf_counter() - started,
        "b_star": b_star,
        "mu_domain": mu_domain,
    }


@torch.no_grad()
def run_online_stat_domain(model, loader, source_stats, device, mode="cumulative", ema_momentum=0.9):
    """Online statistical b under strict before_update protocol (pure forward, no backprop)."""
    if mode not in ("cumulative", "ema"):
        raise ValueError("mode must be 'cumulative' or 'ema'")
    model = wrap_with_v_bias(model)
    reset_v_bias(model)
    started = time.perf_counter()

    depth = len(model.blocks)
    src_sw = [source_stats[i]["swiglu_mean"].to(device=device, dtype=torch.float64) for i in range(depth)]
    src_cv = [source_stats[i]["conv_mean"].to(device=device, dtype=torch.float64) for i in range(depth)]
    m_sw = [t.clone() for t in src_sw]
    m_cv = [t.clone() for t in src_cv]
    seen = 0

    batch_sw = [None] * depth
    batch_cv = [None] * depth
    hooks = []
    for idx, block in enumerate(model.blocks):
        def make_hook(layer_idx):
            def hook(module, args):
                x_norm, h, w = args[0], args[1], args[2]
                v1, v2 = extract_v_from_attn_input(module, x_norm, h, w)
                batch_sw[layer_idx] = v1.detach().to(torch.float64).mean(dim=(0, 2), keepdim=True)
                batch_cv[layer_idx] = v2.detach().to(torch.float64).mean(dim=(0, 2, 3), keepdim=True)
            return hook
        hooks.append(block.attn.register_forward_pre_hook(make_hook(idx)))

    correct1 = correct5 = count = 0
    try:
        for images, labels in loader:
            bsz = len(labels)
            # Predict with current b_l = mu_src_l - m_l (starts at 0 on batch 0).
            logits = model(images.to(device, non_blocking=device.type == "cuda"))
            pred = logits.topk(5, dim=1).indices.cpu()
            correct1 += int((pred[:, 0] == labels).sum())
            correct5 += int((pred == labels[:, None]).any(dim=1).sum())
            count += bsz

            # Update running domain mean m_l and refresh b_l for the next batch.
            for idx, block in enumerate(model.blocks):
                if mode == "cumulative":
                    if seen == 0:
                        m_sw[idx] = batch_sw[idx]
                        m_cv[idx] = batch_cv[idx]
                    else:
                        total_n = seen + bsz
                        m_sw[idx] = (m_sw[idx] * seen + batch_sw[idx] * bsz) / total_n
                        m_cv[idx] = (m_cv[idx] * seen + batch_cv[idx] * bsz) / total_n
                else:
                    if seen == 0:
                        m_sw[idx] = batch_sw[idx]
                        m_cv[idx] = batch_cv[idx]
                    else:
                        m_sw[idx] = ema_momentum * m_sw[idx] + (1.0 - ema_momentum) * batch_sw[idx]
                        m_cv[idx] = ema_momentum * m_cv[idx] + (1.0 - ema_momentum) * batch_cv[idx]
                block.attn.b_swiglu.copy_((src_sw[idx] - m_sw[idx]).float())
                block.attn.b_conv.copy_((src_cv[idx] - m_cv[idx]).float())
            seen += bsz
    finally:
        for h in hooks:
            h.remove()

    b_final = {
        idx: {
            "swiglu": model.blocks[idx].attn.b_swiglu.detach().cpu().clone(),
            "conv": model.blocks[idx].attn.b_conv.detach().cpu().clone(),
        }
        for idx in range(depth)
    }
    return {
        "samples": count,
        "correct1": correct1,
        "correct5": correct5,
        "top1": 100.0 * correct1 / count,
        "top5": 100.0 * correct5 / count,
        "seconds": time.perf_counter() - started,
        "b_final": b_final,
    }


def extract_effective_b_from_checkpoint(ckpt_path, depth=12):
    """Read effective b (applying b_max * tanh if bounded) from an ATA task checkpoint."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = state["config"]["method"]
    b_max = cfg.get("b_max") if cfg["name"] in ("inner_bias_tanh", "inner_bias_tanh_tent") else None
    model_sd = state["model"]
    result = {}
    for idx in range(depth):
        sw = model_sd[f"blocks.{idx}.attn.b_swiglu"].detach().float()
        cv = model_sd[f"blocks.{idx}.attn.b_conv"].detach().float()
        if b_max is not None:
            sw = b_max * sw.tanh()
            cv = b_max * cv.tanh()
        result[idx] = {"swiglu": sw, "conv": cv}
    return result, cfg["name"], b_max


def summarize_b_distribution(b_dict):
    sw = torch.cat([b_dict[i]["swiglu"].abs().flatten() for i in sorted(b_dict)])
    cv = torch.cat([b_dict[i]["conv"].abs().flatten() for i in sorted(b_dict)])
    all_b = torch.cat([sw, cv])
    qs = torch.tensor([0.5, 0.9, 0.95, 0.99, 1.0])
    q_vals = [float(x) for x in torch.quantile(all_b, qs)]
    return {
        "count": int(all_b.numel()),
        "mean": float(all_b.mean()),
        "p50": q_vals[0],
        "p90": q_vals[1],
        "p95": q_vals[2],
        "p99": q_vals[3],
        "max": q_vals[4],
        "n_gt_1": int((all_b > 1.0).sum().item()),
        "frac_gt_1": float((all_b > 1.0).float().mean().item()),
        "n_gt_2": int((all_b > 2.0).sum().item()),
        "frac_gt_2": float((all_b > 2.0).float().mean().item()),
        "swiglu_max": float(sw.max()),
        "swiglu_frac_gt_1": float((sw > 1.0).float().mean().item()),
        "conv_max": float(cv.max()),
        "conv_frac_gt_1": float((cv > 1.0).float().mean().item()),
    }


def _vec_compare(a, b):
    a64 = a.detach().double().flatten()
    b64 = b.detach().double().flatten()
    na = float(a64.norm())
    nb = float(b64.norm())
    cos = float(torch.dot(a64, b64) / (na * nb)) if (na > 0 and nb > 0) else 0.0
    ratio = na / nb if nb > 0 else float("nan")
    return {"cos": cos, "norm_ratio": ratio, "norm_learned": na, "norm_oracle": nb}


def compare_b_with_oracle(learned_b, oracle_b):
    """Per-layer, per-branch, and global cosine similarity & norm ratio ||b|| / ||b*||."""
    layers = sorted(oracle_b)
    per_layer = {}
    all_l_sw, all_o_sw, all_l_cv, all_o_cv = [], [], [], []
    for idx in layers:
        l_sw, o_sw = learned_b[idx]["swiglu"], oracle_b[idx]["swiglu"]
        l_cv, o_cv = learned_b[idx]["conv"], oracle_b[idx]["conv"]
        per_layer[idx] = {
            "swiglu": _vec_compare(l_sw, o_sw),
            "conv": _vec_compare(l_cv, o_cv),
            "both": _vec_compare(torch.cat([l_sw.flatten(), l_cv.flatten()]),
                                 torch.cat([o_sw.flatten(), o_cv.flatten()])),
        }
        all_l_sw.append(l_sw.flatten())
        all_o_sw.append(o_sw.flatten())
        all_l_cv.append(l_cv.flatten())
        all_o_cv.append(o_cv.flatten())
    return {
        "global_swiglu": _vec_compare(torch.cat(all_l_sw), torch.cat(all_o_sw)),
        "global_conv": _vec_compare(torch.cat(all_l_cv), torch.cat(all_o_cv)),
        "global_all": _vec_compare(torch.cat(all_l_sw + all_l_cv), torch.cat(all_o_sw + all_o_cv)),
        "per_layer": per_layer,
    }


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_clean_train_loader(train_root, samples, batch_size, workers, seed):
    cfg = load_config([str(ROOT / "configs/imagenet_50k.yaml")], [
        f"data.root={train_root}",
        f"data.samples={samples}",
        "data.sampling=balanced",
        f"data.batch_size={batch_size}",
        f"data.workers={workers}",
        f"run.seed={seed}",
    ])
    data_cfg = cfg["data"]
    manifest = make_manifest(data_cfg, seed=seed)
    dataset = ImageNetImages(data_cfg["root"], manifest, build_transform(data_cfg))
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                        shuffle=False, drop_last=False, pin_memory=True)
    return loader, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("source", "oracle", "online", "compare", "all"), default="all")
    parser.add_argument("--model", default="small", choices=("tiny", "small", "base"))
    parser.add_argument("--checkpoint", default="weights/pretrained/vittt_small.pth")
    parser.add_argument("--train-root", default="/mnt/bit/data/imagenet/images/train")
    parser.add_argument("--source-samples", type=int, default=10000)
    parser.add_argument("--data-config", default="configs/test_50k.yaml")
    parser.add_argument("--domains", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-stats", help="Path to existing source_stats.pt")
    parser.add_argument("--oracle-path", help="Path to existing oracle_b_star.pt")
    parser.add_argument("--learned-dir", help="Run directory with checkpoints/<domain>_s5.pt")
    parser.add_argument("--online-modes", nargs="+", default=["cumulative", "ema"],
                        choices=("cumulative", "ema"))
    parser.add_argument("--ema-momentum", type=float, default=0.9)
    args = parser.parse_args(argv)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    seed_everything(args.seed, True)

    source_stats_path = Path(args.source_stats) if args.source_stats else out_dir / "source_stats.pt"
    oracle_b_path = Path(args.oracle_path) if args.oracle_path else out_dir / "oracle_b_star.pt"

    def load_wrapped_model():
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_absolute():
            ckpt_path = ROOT / ckpt_path
        model = build_model(args.model)
        load_weights(model, ckpt_path, "model")
        return wrap_with_v_bias(model.to(device))

    # Stage 1: Source stats from ImageNet train (10K balanced, clean preprocessing).
    if args.stage in ("source", "all"):
        if source_stats_path.is_file() and args.source_stats:
            print(f"[source] Reusing {source_stats_path}", flush=True)
        else:
            t0 = time.perf_counter()
            model = load_wrapped_model()
            loader, manifest = build_clean_train_loader(
                args.train_root, args.source_samples, args.batch_size, args.workers, args.seed)
            write_json(out_dir / "source_samples.json", manifest)
            stats = compute_source_stats(model, loader, device)
            torch.save({"model": args.model, "samples": args.source_samples,
                        "seed": args.seed, "stats": stats}, source_stats_path)
            print(f"[source] Saved {source_stats_path} ({args.source_samples} images, "
                  f"{time.perf_counter() - t0:.1f}s)", flush=True)

    # Prepare target dataset manifest once for oracle / online stages.
    data_overrides = [f"data.batch_size={args.batch_size}", f"data.workers={args.workers}",
                      f"run.seed={args.seed}"]
    if args.domains:
        data_overrides.append(f"data.domains=[{','.join(args.domains)}]")
    data_cfg = load_config([str(ROOT / args.data_config)], data_overrides)["data"]
    data_cfg["root"] = str(resolve_machine_path(data_cfg["root"], required=True))
    tasks = get_tasks(data_cfg)
    target_manifest = make_manifest(data_cfg, seed=args.seed)
    transform = build_transform(data_cfg)

    def make_task_loader(domain, severity):
        folder = task_folder(data_cfg, domain, severity)
        dataset = ImageNetImages(folder, target_manifest, transform)
        return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                          shuffle=False, drop_last=False, pin_memory=device.type == "cuda")

    # Stage 2: Sequential layer-wise offline oracle b*.
    if args.stage in ("oracle", "all"):
        source_stats = torch.load(source_stats_path, map_location="cpu", weights_only=False)["stats"]
        model = load_wrapped_model()
        oracle_rows, oracle_b_all, oracle_dist = [], {}, {}
        for idx, (domain, severity) in enumerate(tasks):
            loader = make_task_loader(domain, severity)
            res = run_oracle_domain(model, loader, source_stats, device, batch_size=args.batch_size)
            key = domain if severity is None else f"{domain}_s{severity}"
            oracle_b_all[key] = res["b_star"]
            dist = summarize_b_distribution(res["b_star"])
            oracle_dist[key] = dist
            oracle_rows.append({
                "domain": domain, "severity": severity, "samples": res["samples"],
                "top1": res["top1"], "top5": res["top5"], "seconds": res["seconds"],
                "b_star_p95": dist["p95"], "b_star_p99": dist["p99"],
                "b_star_max": dist["max"], "frac_gt_1": dist["frac_gt_1"],
            })
            print(f"[oracle {idx + 1}/{len(tasks)}] {key}: top1={res['top1']:.2f} "
                  f"(|b*| p95={dist['p95']:.3f} p99={dist['p99']:.3f} max={dist['max']:.3f} "
                  f">1: {100*dist['frac_gt_1']:.2f}%) [{res['seconds']:.1f}s]", flush=True)
        mean_top1 = float(np.mean([r["top1"] for r in oracle_rows]))
        write_csv(out_dir / "oracle_results.csv", oracle_rows)
        write_json(out_dir / "oracle_summary.json", {
            "mean_top1": mean_top1, "by_domain": {r["domain"]: r["top1"] for r in oracle_rows},
            "b_star_distribution": oracle_dist,
        })
        torch.save({"model": args.model, "seed": args.seed, "b_star": oracle_b_all}, oracle_b_path)
        print(f"[oracle] DONE mean_top1 = {mean_top1:.4f}", flush=True)

    # Stage 3: Online statistical b (before_update).
    if args.stage in ("online", "all"):
        source_stats = torch.load(source_stats_path, map_location="cpu", weights_only=False)["stats"]
        model = load_wrapped_model()
        for mode in args.online_modes:
            rows, b_finals = [], {}
            for idx, (domain, severity) in enumerate(tasks):
                loader = make_task_loader(domain, severity)
                res = run_online_stat_domain(model, loader, source_stats, device,
                                             mode=mode, ema_momentum=args.ema_momentum)
                key = domain if severity is None else f"{domain}_s{severity}"
                b_finals[key] = res["b_final"]
                rows.append({
                    "domain": domain, "severity": severity, "samples": res["samples"],
                    "top1": res["top1"], "top5": res["top5"], "seconds": res["seconds"],
                })
                print(f"[online:{mode} {idx + 1}/{len(tasks)}] {key}: top1={res['top1']:.2f} "
                      f"[{res['seconds']:.1f}s]", flush=True)
            mean_top1 = float(np.mean([r["top1"] for r in rows]))
            tag = mode if mode == "cumulative" else f"ema{args.ema_momentum:g}"
            write_csv(out_dir / f"online_{tag}_results.csv", rows)
            write_json(out_dir / f"online_{tag}_summary.json", {
                "mode": mode, "ema_momentum": args.ema_momentum if mode == "ema" else None,
                "mean_top1": mean_top1, "by_domain": {r["domain"]: r["top1"] for r in rows},
            })
            torch.save({"mode": mode, "b_final": b_finals}, out_dir / f"online_{tag}_b_final.pt")
            print(f"[online:{mode}] DONE mean_top1 = {mean_top1:.4f}", flush=True)

    # Stage 4: Compare learned b checkpoints with oracle b*.
    if args.stage == "compare" or (args.stage == "all" and args.learned_dir):
        if not args.learned_dir:
            raise ValueError("--learned-dir is required for stage=compare")
        learned_dir = Path(args.learned_dir)
        oracle_b_all = torch.load(oracle_b_path, map_location="cpu", weights_only=False)["b_star"]
        comparisons, summary_rows = {}, []
        for key, oracle_b in oracle_b_all.items():
            ckpt = learned_dir / "checkpoints" / f"{key}.pt"
            if not ckpt.is_file():
                continue
            learned_b, method_name, b_max = extract_effective_b_from_checkpoint(ckpt, depth=len(oracle_b))
            comp = compare_b_with_oracle(learned_b, oracle_b)
            comparisons[key] = comp
            ga, gs, gc = comp["global_all"], comp["global_swiglu"], comp["global_conv"]
            summary_rows.append({
                "task": key, "method": method_name, "b_max": b_max,
                "cos_all": ga["cos"], "ratio_all": ga["norm_ratio"],
                "cos_swiglu": gs["cos"], "ratio_swiglu": gs["norm_ratio"],
                "cos_conv": gc["cos"], "ratio_conv": gc["norm_ratio"],
            })
            print(f"[compare] {key:20s}: all cos={ga['cos']:+.3f} ratio={ga['norm_ratio']:.3f} | "
                  f"sw cos={gs['cos']:+.3f} ratio={gs['norm_ratio']:.3f} | "
                  f"cv cos={gc['cos']:+.3f} ratio={gc['norm_ratio']:.3f}", flush=True)
        tag = learned_dir.name
        write_csv(out_dir / f"compare_{tag}.csv", summary_rows)
        write_json(out_dir / f"compare_{tag}.json", {
            "learned_dir": str(learned_dir),
            "mean_cos_all": float(np.mean([r["cos_all"] for r in summary_rows])),
            "mean_ratio_all": float(np.mean([r["ratio_all"] for r in summary_rows])),
            "mean_cos_swiglu": float(np.mean([r["cos_swiglu"] for r in summary_rows])),
            "mean_ratio_swiglu": float(np.mean([r["ratio_swiglu"] for r in summary_rows])),
            "mean_cos_conv": float(np.mean([r["cos_conv"] for r in summary_rows])),
            "mean_ratio_conv": float(np.mean([r["ratio_conv"] for r in summary_rows])),
            "by_task": comparisons,
        })


if __name__ == "__main__":
    main()
