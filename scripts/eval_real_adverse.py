#!/usr/bin/env python3
"""Zero-shot evaluation of trained S2R-Bench models across ALL 8 REAL-WORLD adverse weather
conditions in S2R-R (Nature Scientific Data 2025):
  fog, rain, light_snow, moderate_snow, abnormal_light, blur, density_anomalies (tunnels),
  and spatial_dislocation (uneven-road misalignment).

Outputs:
  - Per-weather quantitative table (BEV AP_R40, F1, mean q_vis, alpha_vis, alpha_rad)
  - `s2r_real_adverse_benchmark.png`: 4-Model x 8-Real-Weather comparison chart
  - `s2r_real_adverse_qualitative.png`: Real Fog / Rain / Snow / Abnormal-Light BEV & q_vis gallery
  - `s2r_real_adverse_results.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, evaluate_public_dataset
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles

WEATHER_DISPLAY = {
    "fog": "Real Fog",
    "rain": "Real Rain",
    "light_snow": "Light Snow",
    "moderate_snow": "Mod. Snow",
    "abnormal_light": "Glare/Light",
    "blur": "Lens Blur",
    "density_anomalies": "Tunnel",
    "spatial_dislocation": "Misalign",
}


def discover_weather_dirs(root: Path) -> List[tuple[str, Path]]:
    base = root
    if not (root / "image").exists():
        for sub in ("test", "val"):
            if (root / sub).is_dir():
                base = root / sub
                break
    order = [
        "fog",
        "rain",
        "light_snow",
        "moderate_snow",
        "abnormal_light",
        "blur",
        "density_anomalies",
        "spatial_dislocation",
    ]
    found: List[tuple[str, Path]] = []
    for name in order:
        d = base / name
        if (d / "image").is_dir():
            found.append((name, d))
    # Include any extra weather subdirs if present
    for d in sorted(base.iterdir()):
        if d.is_dir() and (d / "image").is_dir() and d.name not in dict(found):
            found.append((d.name, d))
    return found


def plot_real_adverse_benchmark(
    results: Dict[str, Dict[str, Dict[str, float]]],
    weathers: List[str],
    save_path: Path,
) -> None:
    modes = [m for m in ("vision_only", "radar_only", "naive_concat", "qag_fusion_pp") if m in results]
    labels = {
        "vision_only": "Vision Only",
        "radar_only": "4D Radar Only",
        "naive_concat": "Naive Concat",
        "qag_fusion_pp": "QAG-Fusion++ (Ours)",
    }
    colors = {
        "vision_only": "#64748B",
        "radar_only": "#0EA5E9",
        "naive_concat": "#F59E0B",
        "qag_fusion_pp": "#10B981",
    }

    disp = [WEATHER_DISPLAY.get(w, w) for w in weathers]
    x = np.arange(len(weathers))

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.2), dpi=160)

    # Panel 1: Grouped BEV AP_R40 across all 8 REAL adverse weather splits
    ax = axes[0]
    width = 0.20
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(modes))
    for off, m in zip(offsets, modes):
        ys = [results[m][w]["bev_ap_all"] * 100.0 for w in weathers]
        ax.bar(x + off, ys, width=width * 0.92, label=labels[m], color=colors[m], alpha=0.90)
    ax.set_title("Zero-Shot Evaluation on S2R-R (8 Real-World Adverse Conditions)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(disp, rotation=22, ha="right", fontsize=8.8)
    ax.set_ylabel("BEV AP_R40 (%)")
    ax.set_ylim(0, max(75.0, max(results[m][w]["bev_ap_all"] * 115.0 for m in modes for w in weathers)))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel 2: QAG-Fusion++ Zero-Label Self-Supervised Reliability & Radar Gate on REAL adverse weather
    ax = axes[1]
    if "qag_fusion_pp" in results:
        qpp = results["qag_fusion_pp"]
        a_vis = [qpp[w]["mean_alpha_vis"] for w in weathers]
        a_rad = [qpp[w]["mean_alpha_rad"] for w in weathers]
        q_vis = [qpp[w]["mean_q_vis"] for w in weathers]
        w_bar = 0.34
        ax.bar(x - w_bar / 2, a_vis, width=w_bar, label="Visual Gate (alpha_vis)", color="#F97316", alpha=0.88)
        ax.bar(x + w_bar / 2, a_rad, width=w_bar, label="4D Radar Gate (alpha_rad)", color="#0284C7", alpha=0.88)
        ax.plot(x, q_vis, color="#111827", marker="o", linestyle="--", linewidth=1.8, label="Self-Sup. q_vis (Zero Label)")
        ax.set_title("QAG-Fusion++ Self-Supervised Gate on Real Adverse Weather", fontsize=10.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(disp, rotation=22, ha="right", fontsize=8.8)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Mean Spatial Weight / Reliability")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.3, loc="upper right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_real_adverse_gallery(
    qag_model: Radar4DVisionBEVNet,
    datasets: Dict[str, Public4DRadarDataset],
    bev_cfg: BEVGridConfig,
    device: str,
    save_path: Path,
) -> None:
    """Plot 4 iconic REAL adverse scenes: Real Fog, Real Rain, Real Moderate Snow, Real Glare/Abnormal Light."""
    qag_model.eval()
    target_weathers = [w for w in ("fog", "rain", "moderate_snow", "abnormal_light") if w in datasets]
    if not target_weathers:
        target_weathers = list(datasets.keys())[:4]

    n_rows = len(target_weathers)
    fig, axes = plt.subplots(n_rows, 3, figsize=(15.5, 3.8 * n_rows), dpi=150)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    extent = [bev_cfg.y_min, bev_cfg.y_max, bev_cfg.x_min, bev_cfg.x_max]
    for row, wname in enumerate(target_weathers):
        ds = datasets[wname]
        # Pick a frame with >= 2 GT objects inside BEV and visible predictions (cache outputs to avoid re-running)
        best_hits = -1
        best_bundle = None
        for i in range(min(24, len(ds))):
            gts_i = ds.get_gt_boxes(i)
            if len(gts_i) < 2 and best_bundle is not None:
                continue
            s_i = ds[i]
            o_i = qag_model(
                image=s_i["image"][None].to(device),
                image_quality=s_i["image_quality"][None].to(device),
                radar_bev=s_i["radar_bev"][None].to(device),
                radar_pts=s_i["radar_pts"][None].to(device),
                radar_idx=s_i["radar_idx"][None].to(device),
                bev_sample_grid=s_i["bev_sample_grid"][None].to(device),
                bev_valid_mask=s_i["bev_valid_mask"][None].to(device),
            )
            d_i = decode_bev_obstacles(o_i, bev_cfg, score_thresh=0.18, max_dets=15, nms_radius_m=2.0)[0]
            hits = sum(
                1 for b in gts_i if any(np.hypot(d.x - b.x, d.y - b.y) < 2.5 for d in d_i)
            )
            if best_bundle is None or hits > best_hits:
                best_hits = hits
                best_bundle = (s_i, gts_i, o_i, d_i)
            if len(gts_i) >= 2 and hits >= 2:
                break

        assert best_bundle is not None
        sample, gt_boxes, out, dets = best_bundle
        img_chw = sample["image"]
        q_vis = out["q_vis"][0, 0].cpu().numpy()
        rad_occ = sample["radar_bev"][0].numpy()

        # Col 0: Real adverse RGB image
        ax = axes[row, 0]
        ax.imshow(np.clip(np.transpose(img_chw.numpy(), (1, 2, 0)), 0.0, 1.0))
        ax.set_title(f"{WEATHER_DISPLAY.get(wname, wname)} (Frame {sample['frame_id']})", fontsize=10, fontweight="bold")
        ax.axis("off")

        # Col 1: Arbe 4D Radar BEV + GT (green) vs QAG-Fusion++ Pred (red)
        ax = axes[row, 1]
        ax.imshow(rad_occ, origin="lower", extent=extent, cmap="Blues", alpha=0.85, aspect="auto")
        for b in gt_boxes:
            ax.scatter([b.y], [b.x], marker="s", s=85, facecolors="none", edgecolors="#16A34A", linewidths=2.0)
        for d in dets:
            ax.scatter([d.y], [d.x], marker="x", s=70, color="#DC2626", linewidths=2.0)
        ax.set_xlim(bev_cfg.y_max, bev_cfg.y_min)
        ax.set_ylim(bev_cfg.x_min, bev_cfg.x_max)
        ax.set_xlabel("Lateral Y (m, +Left)")
        ax.set_ylabel("Forward X (m)")
        ax.set_title(f"Arbe 4D Radar BEV | GT={len(gt_boxes)}, Pred={len(dets)}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25)

        # Col 2: Learned zero-label self-supervised q_vis map
        ax = axes[row, 2]
        im = ax.imshow(q_vis, origin="lower", extent=extent, cmap="inferno", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xlim(bev_cfg.y_max, bev_cfg.y_min)
        ax.set_ylim(bev_cfg.x_min, bev_cfg.x_max)
        ax.set_xlabel("Lateral Y (m, +Left)")
        ax.set_title(
            f"Self-Sup. q_vis (mean={q_vis.mean():.3f}, a_rad={out['alpha_rad'].mean().item():.3f})",
            fontsize=10,
            fontweight="bold",
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Shot Evaluation across 8 Real S2R-R Adverse Conditions")
    parser.add_argument("--real-adverse-root", type=str, required=True)
    parser.add_argument("--ckpt-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "public_benchmark" / "checkpoints"))
    parser.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "data" / "s2r_bench" / "cache" / "s2r_real_test"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "public_benchmark"))
    parser.add_argument("--stride", type=int, default=2, help="Uniform stride per weather folder")
    parser.add_argument("--feat-dim", type=int, default=24)
    parser.add_argument("--img-h", type=int, default=64)
    parser.add_argument("--img-w", type=int, default=128)
    parser.add_argument("--bev-h", type=int, default=48)
    parser.add_argument("--bev-w", type=int, default=48)
    parser.add_argument("--x-max", type=float, default=60.0)
    parser.add_argument("--y-max", type=float, default=24.0)
    parser.add_argument("--dist-thresh", type=float, default=2.5)
    parser.add_argument("--vision-backbone", choices=["tiny", "resnet18"], default="tiny")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    t0 = time.time()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    bev_cfg = BEVGridConfig(
        x_min=0.0, x_max=args.x_max, y_min=-args.y_max, y_max=args.y_max,
        z_min=-3.5, z_max=2.5, grid_h=args.bev_h, grid_w=args.bev_w,
    )
    cam_cfg = CameraCalibration(img_h=args.img_h, img_w=args.img_w)
    height_anchors = (-1.6, -0.8, 0.0, 0.8)

    weather_dirs = discover_weather_dirs(Path(args.real_adverse_root))
    if not weather_dirs:
        raise FileNotFoundError(f"No real weather folders found under {args.real_adverse_root}")

    datasets: Dict[str, Public4DRadarDataset] = {}
    counts: Dict[str, int] = {}
    print(f"=== S2R-R Real Adverse Weather Zero-Shot Benchmark ({len(weather_dirs)} conditions, stride={args.stride}) ===")
    for wname, wdir in weather_dirs:
        ds = Public4DRadarDataset(
            split_root=wdir,
            bev_cfg=bev_cfg,
            dataset_format="s2r_bench",
            radar_sensor="arbe",
            img_size=(args.img_h, args.img_w),
            height_anchors=height_anchors,
            max_points=512,
            mode="eval",
            eval_condition="clean",
            eval_severity=0.0,
            stride=args.stride,
            cache_dir=Path(args.cache_dir) / wname,
        )
        for i in range(len(ds)):
            ds._load_or_build_base_item(i)
        datasets[wname] = ds
        counts[wname] = len(ds)
        print(f"  Cached {wname:<20}: {len(ds):3d} real frames ({time.time() - t0:.1f}s)", flush=True)

    weathers = list(datasets.keys())
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    qag_model: Radar4DVisionBEVNet | None = None

    for mode in ("vision_only", "radar_only", "naive_concat", "qag_fusion_pp"):
        ckpt = ckpt_dir / f"{mode}.pt"
        if not ckpt.exists():
            continue
        model = Radar4DVisionBEVNet(
            bev_cfg=bev_cfg,
            cam_cfg=cam_cfg,
            fusion_mode=mode,
            feat_dim=args.feat_dim,
            height_anchors=height_anchors,
            num_obstacle_classes=3,
            num_road_classes=5,
            vision_backbone=args.vision_backbone,
        )
        model.load_state_dict(torch.load(str(ckpt), map_location=device, weights_only=True))
        model.to(device)
        results[mode] = {}
        for wname in weathers:
            results[mode][wname] = evaluate_public_dataset(
                model, datasets[wname], bev_cfg, batch_size=16, device=device, dist_thresh=args.dist_thresh
            )
        if mode == "qag_fusion_pp":
            qag_model = model

    print("\n" + "=" * 124)
    print(f"ZERO-SHOT REAL-WORLD ADVERSE BENCHMARK (S2R-R, Total={sum(counts.values())} frames) — BEV AP_R40 (%)")
    print("=" * 124)
    hdr = f"{'Model':<15} | " + " | ".join(f"{WEATHER_DISPLAY.get(w, w):<11}" for w in weathers) + " | Mean Real AP"
    print(hdr)
    print("-" * len(hdr))
    mean_real: Dict[str, float] = {}
    for mode, wmap in results.items():
        avg_ap = float(np.mean([wmap[w]["bev_ap_all"] for w in weathers]))
        mean_real[mode] = avg_ap
        row = (
            f"{mode:<15} | "
            + " | ".join(f"{wmap[w]['bev_ap_all']*100:5.1f}/{wmap[w]['bev_f1_all']:.2f}" for w in weathers)
            + f" | {avg_ap*100:6.1f}%"
        )
        print(row)
    print("=" * 124)

    if qag_model is not None:
        print("\nQAG-Fusion++ Zero-Label Self-Supervised Gate on Real Adverse Weather:")
        for w in weathers:
            m = results["qag_fusion_pp"][w]
            print(
                f"  {w:<20} (n={counts[w]:3d}): q_vis={m['mean_q_vis']:.3f} | "
                f"alpha_vis={m['mean_alpha_vis']:.3f} | alpha_rad={m['mean_alpha_rad']:.3f} | "
                f"BEV_AP={m['bev_ap_all']*100:5.1f}%"
            )
        plot_real_adverse_gallery(
            qag_model, datasets, bev_cfg, device, out_dir / "figures" / "s2r_real_adverse_qualitative.png"
        )

    plot_real_adverse_benchmark(
        results, weathers, out_dir / "figures" / "s2r_real_adverse_benchmark.png"
    )

    out_json = out_dir / "s2r_real_adverse_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "frame_counts": counts,
                "results": results,
                "mean_real_ap": mean_real,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved S2R-R real adverse results to {out_json} and figures ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
