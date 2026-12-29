#!/usr/bin/env python3
"""Benchmark Training-Free 4D Radar-Guided Visual Token Pruning on Real S2R-Bench / VoD.

Evaluates Tier-1 Radar-Uni-NaVid current-frame token selection (`16x16=256` EVA-CLIP patches
compressed to K local + 4 global fallback tokens) against baselines:
  - `uniform_grid`: Original Uni-NaVid 8x8 GridPool (64 tokens, 100% baseline budget)
  - `radar_guided`: Top-K 4D radar physical saliency + 2x2 global fallback + q_vis gate
  - `radar_only`: Top-K 4D radar saliency without global fallback
  - `vision_norm`: Pure visual patch-contrast/energy Top-K (training-free visual pruning)
  - `random`: Uniform random Top-K selection

Metrics (computed directly against ground-truth 2D/3D obstacle boxes projected onto 16x16 grid):
  - Object Recall@Patch: fraction of GT obstacles covered by >= 1 selected patch token
  - Foreground Patch Recall: fraction of all obstacle-occupied patches retained
  - Token Reduction (%): visual token savings relative to Uni-NaVid's 64 current-frame tokens
  - Visual Quality Gate (q_vis): Clean vs. Dense Fog+Night vs. Strong Glare attenuation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, parse_kitti_calib
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.radar_token_selector import (
    RadarGuidedTokenSelector,
    RadarTokenSelectorConfig,
    estimate_q_vis_from_cues,
    project_radar_points_to_patch_saliency,
)


def parse_kitti_2d_boxes(label_path: Path, orig_img_wh: Tuple[int, int]) -> List[Tuple[float, float, float, float]]:
    """Parse KITTI/S2R-Bench/VoD 2D bounding boxes `(x1, y1, x2, y2)` clipped to image."""
    if not label_path.exists():
        return []
    W, H = float(orig_img_wh[0]), float(orig_img_wh[1])
    boxes: List[Tuple[float, float, float, float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 8:
            continue
        cls_name = parts[0]
        if cls_name in ("DontCare", "Misc"):
            continue
        x1, y1, x2, y2 = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
        x1, x2 = max(0.0, min(x1, W - 1.0)), max(0.0, min(x2, W - 1.0))
        y1, y2 = max(0.0, min(y1, H - 1.0)), max(0.0, min(y2, H - 1.0))
        if x2 - x1 >= 6.0 and y2 - y1 >= 6.0:
            boxes.append((x1, y1, x2, y2))
    return boxes


def boxes_to_patch_masks(
    boxes_2d: List[Tuple[float, float, float, float]],
    orig_img_wh: Tuple[int, int],
    grid_h: int = 16,
    grid_w: int = 16,
) -> List[np.ndarray]:
    """Convert each 2D box into a boolean `(grid_h, grid_w)` patch mask."""
    W, H = float(orig_img_wh[0]), float(orig_img_wh[1])
    masks: List[np.ndarray] = []
    for x1, y1, x2, y2 in boxes_2d:
        c1 = int(np.clip(np.floor(x1 / W * grid_w), 0, grid_w - 1))
        c2 = int(np.clip(np.floor(x2 / W * grid_w), 0, grid_w - 1))
        r1 = int(np.clip(np.floor(y1 / H * grid_h), 0, grid_h - 1))
        r2 = int(np.clip(np.floor(y2 / H * grid_h), 0, grid_h - 1))
        m = np.zeros((grid_h, grid_w), dtype=bool)
        m[r1 : r2 + 1, c1 : c2 + 1] = True
        masks.append(m)
    return masks


def image_to_patch_tokens(img_chw: np.ndarray, grid_h: int = 16, grid_w: int = 16) -> torch.Tensor:
    """Extract lightweight `(1, grid_h*grid_w, 6)` edge/texture patch descriptors
    so the training-free `vision_norm` baseline scores visual structure rather than bright sky.
    """
    t = torch.from_numpy(img_chw).unsqueeze(0)  # (1, 3, H, W)
    gx = torch.zeros_like(t)
    gy = torch.zeros_like(t)
    gx[:, :, :, 1:] = (t[:, :, :, 1:] - t[:, :, :, :-1]).abs()
    gy[:, :, 1:, :] = (t[:, :, 1:, :] - t[:, :, :-1, :]).abs()
    feat = torch.cat([gx, gy], dim=1)  # (1, 6, H, W)
    pooled = torch.nn.functional.adaptive_avg_pool2d(feat, (grid_h, grid_w))
    return pooled.flatten(2).transpose(1, 2)  # (1, H_p*W_p, 6)


def evaluate_selected_indices(
    selected_idx: np.ndarray,
    obj_masks: List[np.ndarray],
    grid_h: int = 16,
    grid_w: int = 16,
) -> Tuple[int, int, int, int]:
    """Return `(hit_objects, total_objects, hit_fg_patches, total_fg_patches)`."""
    sel_mask = np.zeros((grid_h * grid_w,), dtype=bool)
    sel_mask[selected_idx] = True
    sel_2d = sel_mask.reshape(grid_h, grid_w)

    hit_obj = 0
    union_fg = np.zeros((grid_h, grid_w), dtype=bool)
    for m in obj_masks:
        if np.any(sel_2d & m):
            hit_obj += 1
        union_fg |= m

    hit_fg = int(np.sum(sel_2d & union_fg))
    tot_fg = int(np.sum(union_fg))
    return hit_obj, len(obj_masks), hit_fg, tot_fg


def plot_pruning_results(summary: Dict, budgets: List[int], save_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    conditions = [("clean", "Clean"), ("fog_night", "Dense Fog + Night")]
    styles = {
        "radar_vis_hybrid": ("#d62728", "D", "Radar+Vis Hybrid (Ours Full: q_vis-Gated)"),
        "radar_guided": ("#1f77b4", "o", "Radar-Only Saliency + 2x2 Global"),
        "vision_norm": ("#ff7f0e", "s", "Pure Vision Norm Top-K"),
        "random": ("#7f7f7f", "^", "Random Top-K"),
    }

    for ax, (cond_key, cond_title) in zip(axes, conditions):
        for strat, (color, marker, label) in styles.items():
            xs = []
            ys = []
            for k in budgets:
                rec = summary[cond_key][f"K{k}"][strat]
                xs.append(rec["total_tokens"])
                ys.append(rec["object_recall"] * 100.0)
            ax.plot(xs, ys, color=color, marker=marker, linewidth=2.2, markersize=6, label=label)

        ax.axvline(64, color="#2ca02c", linestyle="--", linewidth=1.3, label="Orig. Uni-NaVid (64 tok)")
        ax.set_title(f"{cond_title} (S2R-Bench Test)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Current-Frame Visual Tokens Sent to LLM", fontsize=10)
        ax.set_ylabel("Obstacle Object Recall@Patch (%)", fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Training-Free Radar-Guided Token Pruning on S2R-Bench/VoD")
    parser.add_argument("--split-root", type=str, default=str(PROJECT_ROOT / "data/s2r_bench/s2r_clean/test"))
    parser.add_argument("--dataset-format", choices=["s2r_bench", "vod"], default="s2r_bench")
    parser.add_argument("--radar-sensor", choices=["arbe", "oculli"], default="arbe")
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--budgets", nargs="+", type=int, default=[12, 20, 28, 44])
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs/token_pruning_benchmark"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    bev_cfg = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
    ds = Public4DRadarDataset(
        split_root=args.split_root,
        bev_cfg=bev_cfg,
        dataset_format=args.dataset_format,
        radar_sensor=args.radar_sensor,
        img_size=(128, 224),
        mode="eval",
        max_frames=args.max_frames,
        seed=args.seed,
    )
    if len(ds) == 0:
        raise RuntimeError(f"No frames found under {args.split_root}")

    conditions = {
        "clean": ("clean", 0.0),
        "fog_night": ("extreme_fog_night", 0.85),
        "glare": ("glare", 0.85),
    }
    strategies = ["radar_vis_hybrid", "radar_guided", "vision_norm", "random"]

    # Accumulators
    stats: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    q_vis_logs: Dict[str, List[float]] = {c: [] for c in conditions}
    for cond_key in conditions:
        stats[cond_key] = {}
        for k in args.budgets:
            stats[cond_key][f"K{k}"] = {
                s: {"hit_obj": 0.0, "tot_obj": 0.0, "hit_fg": 0.0, "tot_fg": 0.0, "total_tokens": 0.0}
                for s in strategies
            }

    # Smooth synthetic depth gradient (top far -> bottom near) for physically consistent fog scattering
    yy = np.linspace(1.0, 0.15, 224, dtype=np.float32)[:, None]
    proxy_depth = np.repeat(yy * 35.0, 224, axis=1)

    valid_frames = 0
    for idx, fid in enumerate(ds.frame_ids):
        img_path = ds.dirs["image"] / f"{fid}.jpg"
        if not img_path.exists():
            img_path = ds.dirs["image"] / f"{fid}.png"
        calib_path = ds.dirs["calib"] / f"{fid}.txt"
        label_path = ds.dirs["label"] / f"{fid}.txt"

        with Image.open(img_path) as im:
            im_rgb = im.convert("RGB")
            orig_wh = im_rgb.size  # (W, H)
            im_resized = im_rgb.resize((224, 224), Image.BILINEAR)
            img_clean_hwc = np.asarray(im_resized, dtype=np.float32) / 255.0

        boxes_2d = parse_kitti_2d_boxes(label_path, orig_wh)
        if not boxes_2d:
            continue
        obj_masks = boxes_to_patch_masks(boxes_2d, orig_wh, grid_h=16, grid_w=16)

        calib = parse_kitti_calib(calib_path)
        proj = calib["P2"] @ (calib["R0_rect"] @ calib["Tr_velo_to_cam"])
        radar_ego = ds._load_radar_ego(fid, calib)

        base_cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16)
        sal_map = project_radar_points_to_patch_saliency(radar_ego, proj, orig_wh, base_cfg)
        sal_t = torch.from_numpy(sal_map).unsqueeze(0)  # (1, 16, 16)
        valid_frames += 1

        for cond_key, (deg_name, severity) in conditions.items():
            if deg_name == "clean":
                img_deg_hwc = img_clean_hwc
            else:
                rng = np.random.default_rng(args.seed + idx * 17)
                img_deg_hwc = apply_visual_degradation(img_clean_hwc, proxy_depth, deg_name, severity, rng=rng).image

            cues = compute_image_quality_cues(img_deg_hwc)
            q_vis = estimate_q_vis_from_cues(torch.from_numpy(cues))
            q_vis_logs[cond_key].append(float(q_vis.item()))
            patch_tokens = image_to_patch_tokens(img_deg_hwc.transpose(2, 0, 1), grid_h=16, grid_w=16)

            for k in args.budgets:
                cfg_k = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=k, global_grid=(2, 2))
                selector = RadarGuidedTokenSelector(cfg_k)
                for strat in strategies:
                    out = selector(patch_tokens, radar_saliency=sal_t, q_vis=q_vis, strategy=strat)
                    sel_idx = out["selected_indices"][0].cpu().numpy()
                    ho, to, hf, tf = evaluate_selected_indices(sel_idx, obj_masks, 16, 16)
                    rec = stats[cond_key][f"K{k}"][strat]
                    rec["hit_obj"] += ho
                    rec["tot_obj"] += to
                    rec["hit_fg"] += hf
                    rec["tot_fg"] += tf
                    rec["total_tokens"] = float(out["tokens"].shape[1])

    # Summarize
    summary: Dict[str, Dict] = {}
    for cond_key in conditions:
        summary[cond_key] = {"mean_q_vis": float(np.mean(q_vis_logs[cond_key]))}
        for k in args.budgets:
            summary[cond_key][f"K{k}"] = {}
            for strat in strategies:
                rec = stats[cond_key][f"K{k}"][strat]
                tok_n = int(rec["total_tokens"])
                summary[cond_key][f"K{k}"][strat] = {
                    "total_tokens": tok_n,
                    "token_reduction_vs_64_pct": round((1.0 - tok_n / 64.0) * 100.0, 1),
                    "object_recall": round(rec["hit_obj"] / max(rec["tot_obj"], 1.0), 4),
                    "fg_patch_recall": round(rec["hit_fg"] / max(rec["tot_fg"], 1.0), 4),
                }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.json"
    res_path.write_text(
        json.dumps(
            {
                "split_root": args.split_root,
                "evaluated_frames": valid_frames,
                "budgets": args.budgets,
                "summary": summary,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fig_path = out_dir / "token_pruning_ablation.png"
    plot_pruning_results(summary, args.budgets, fig_path)

    print(f"\n=== Training-Free Radar-Guided Token Pruning on {args.dataset_format.upper()} ({valid_frames} frames) ===")
    for cond_key in conditions:
        print(f"\n[{cond_key.upper()}] mean q_vis = {summary[cond_key]['mean_q_vis']:.3f}")
        print(f"  {'Budget':<8} | {'Strategy':<14} | {'Tokens':<6} | {'Save vs 64':<10} | {'Obj Recall':<10} | {'FG Recall':<10}")
        print("  " + "-" * 72)
        for k in args.budgets:
            for strat in strategies:
                r = summary[cond_key][f"K{k}"][strat]
                print(
                    f"  K={k:<6} | {strat:<14} | {r['total_tokens']:<6} | "
                    f"{r['token_reduction_vs_64_pct']:>8.1f}% | "
                    f"{r['object_recall']*100:>8.1f}% | {r['fg_patch_recall']*100:>8.1f}%"
                )
    print(f"\nSaved JSON -> {res_path} and figure -> {fig_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
