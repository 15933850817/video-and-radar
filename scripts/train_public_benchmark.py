#!/usr/bin/env python3
"""Train and benchmark QAG-Fusion++ vs. baselines on REAL public 4D Radar + Vision datasets
(S2R-Bench Arbe/Oculli & View-of-Delft VoD).

Evaluates:
  - Clean BEV AP_R40 & F1 on official held-out test set
  - 5 Adverse Visual Conditions (Night, Dense Fog, Strong Glare, Fog+Night, Camera Blackout)
  - Mean Robustness Score (mRS = mean_adverse_AP / clean_AP)
  - Optional Real Adverse Weather Split (S2R-R: real fog / snow / night / glare / tunnel)
  - Generates publication-ready quantitative & real-image qualitative figures

Example (CPU pilot / verification on S2R-Bench):
  python3 scripts/train_public_benchmark.py \
      --train-root data/s2r_bench/s2r_clean/train \
      --val-root data/s2r_bench/s2r_clean/val \
      --test-root data/s2r_bench/s2r_clean/test \
      --max-train-frames 500 --epochs 12 --feat-dim 24

Example (Full GPU paper run on RTX 4090 / 3090):
  python3 scripts/train_public_benchmark.py \
      --train-root data/s2r_bench/s2r_clean/train \
      --val-root data/s2r_bench/s2r_clean/val \
      --test-root data/s2r_bench/s2r_clean/test \
      --real-adverse-root data/s2r_bench/s2r_real/val \
      --device cuda --img-h 180 --img-w 320 --bev-h 64 --bev-w 64 \
      --feat-dim 64 --batch-size 16 --epochs 40
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, evaluate_public_dataset
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.training.losses import MultiTaskFusionLoss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_public_model(
    model: Radar4DVisionBEVNet,
    train_ds: Public4DRadarDataset,
    val_ds: Public4DRadarDataset,
    bev_cfg: BEVGridConfig,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: str,
    save_path: Path,
    use_self_supervised_unc: bool,
    dist_thresh: float = 2.0,
) -> Dict[str, Any]:
    model.to(device)
    criterion = MultiTaskFusionLoss(
        num_road_classes=5,
        use_quality_aux=False,
        use_self_supervised_unc=use_self_supervised_unc,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    best_score = -1.0
    best_state = None
    history: List[Dict[str, float]] = []

    from contextlib import nullcontext

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch_dev = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()
            }
            amp_ctx = torch.amp.autocast("cuda") if use_amp else nullcontext()
            with amp_ctx:
                out = model(
                    image=batch_dev["image"],
                    image_quality=batch_dev["image_quality"],
                    radar_bev=batch_dev["radar_bev"],
                    radar_pts=batch_dev["radar_pts"],
                    radar_idx=batch_dev["radar_idx"],
                    bev_sample_grid=batch_dev["bev_sample_grid"],
                    bev_valid_mask=batch_dev["bev_valid_mask"],
                )
                losses = criterion(out, batch_dev)
                loss = losses["total"]

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = loss_sum / max(n_batches, 1)

        # Evaluate on clean val periodically and on final epoch
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            val_m = evaluate_public_dataset(
                model, val_ds, bev_cfg, batch_size=batch_size, device=device, dist_thresh=dist_thresh
            )
            score = val_m["bev_ap_all"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({"epoch": ep, "loss": avg_loss, "val_bev_ap": score, "val_f1": val_m["bev_f1_all"]})
            print(
                f"  [{model.fusion_mode:<14}] Ep {ep:02d}/{epochs} | "
                f"loss={avg_loss:.3f} | val_AP={score:.3f} | val_F1={val_m['bev_f1_all']:.3f} | "
                f"q_vis={val_m['mean_q_vis']:.3f} | {time.time() - t_ep:.1f}s",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(save_path))
    return {"best_val_ap": best_score, "history": history}


def plot_public_benchmark(
    results: Dict[str, Dict[str, Dict[str, float]]],
    conditions: List[str],
    save_path: Path,
    dataset_label: str = "S2R-Bench (Arbe Phoenix 4D Radar + Basler RGB)",
) -> None:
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
    markers = {
        "vision_only": "o",
        "radar_only": "s",
        "naive_concat": "^",
        "qag_fusion_pp": "D",
    }
    modes = [m for m in ("vision_only", "radar_only", "naive_concat", "qag_fusion_pp") if m in results]
    x = np.arange(len(conditions))

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), dpi=160)

    # Panel 1: Real S2R-Bench BEV AP_R40 across conditions
    ax = axes[0]
    for m in modes:
        ys = [results[m][c]["bev_ap_all"] * 100.0 for c in conditions]
        lw = 2.8 if m == "qag_fusion_pp" else 1.8
        ax.plot(x, ys, label=labels[m], color=colors[m], marker=markers[m], linewidth=lw, markersize=6)
    ax.set_title(f"{dataset_label}\nBEV AP@2m across Adverse Conditions", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("BEV AP_R40 (%)")
    ax.set_ylim(0, max(100.0, max(results[m][c]["bev_ap_all"] * 115.0 for m in modes for c in conditions)))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2, loc="lower left")

    # Panel 2: QAG-Fusion++ self-supervised gate dynamics on REAL images
    ax = axes[1]
    if "qag_fusion_pp" in results:
        qpp = results["qag_fusion_pp"]
        a_vis = [qpp[c]["mean_alpha_vis"] for c in conditions]
        a_rad = [qpp[c]["mean_alpha_rad"] for c in conditions]
        q_vis = [qpp[c]["mean_q_vis"] for c in conditions]
        w = 0.34
        ax.bar(x - w / 2, a_vis, width=w, label="Visual Gate (alpha_vis)", color="#F97316", alpha=0.88)
        ax.bar(x + w / 2, a_rad, width=w, label="4D Radar Gate (alpha_rad)", color="#0284C7", alpha=0.88)
        ax.plot(x, q_vis, color="#111827", marker="o", linestyle="--", linewidth=1.8, label="Self-Sup. q_vis (Zero Label)")
        ax.set_title("QAG-Fusion++ Self-Supervised Gate\non Real S2R-Bench Images", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Mean Spatial Weight / Reliability")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.0, loc="upper right")

    # Panel 3: Clean AP vs Mean Adverse AP summary bar chart
    ax = axes[2]
    adv_conds = [c for c in conditions if c != "Clean"]
    clean_vals = [results[m]["Clean"]["bev_ap_all"] * 100.0 for m in modes]
    adv_vals = [
        float(np.mean([results[m][c]["bev_ap_all"] for c in adv_conds])) * 100.0 if adv_conds else 0.0
        for m in modes
    ]
    xm = np.arange(len(modes))
    b1 = ax.bar(xm - 0.18, clean_vals, width=0.34, label="Clean BEV AP (%)", color="#3B82F6", alpha=0.88)
    b2 = ax.bar(xm + 0.18, adv_vals, width=0.34, label="Mean Adverse AP (%)", color="#10B981", alpha=0.90)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_title("Clean vs. Mean Adverse BEV AP", fontsize=10, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels([labels[m].replace(" (Ours)", "\n(Ours)") for m in modes], fontsize=8.3)
    ax.set_ylabel("BEV AP_R40 (%)")
    ax.set_ylim(0, max(100.0, max(clean_vals + adv_vals) * 1.18))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.2)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def plot_qualitative_real_samples(
    model: Radar4DVisionBEVNet,
    clean_ds: Public4DRadarDataset,
    adverse_ds: Public4DRadarDataset,
    bev_cfg: BEVGridConfig,
    device: str,
    save_path: Path,
    sample_idx: int = 0,
) -> None:
    """Plot real S2R-Bench RGB + Arbe 4D Radar BEV + GT vs QAG-Fusion++ predictions under Clean & Fog+Night."""
    model.eval()
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=150)

    for row, (ds, title_tag) in enumerate([(clean_ds, "Clean Real Frame"), (adverse_ds, "Dense Fog + Night (0.95)")]):
        sample = ds[sample_idx]
        gt_boxes = ds.get_gt_boxes(sample_idx)
        img_chw = sample["image"]
        out = model(
            image=img_chw[None].to(device),
            image_quality=sample["image_quality"][None].to(device),
            radar_bev=sample["radar_bev"][None].to(device),
            radar_pts=sample["radar_pts"][None].to(device),
            radar_idx=sample["radar_idx"][None].to(device),
            bev_sample_grid=sample["bev_sample_grid"][None].to(device),
            bev_valid_mask=sample["bev_valid_mask"][None].to(device),
        )
        dets = decode_bev_obstacles(out, bev_cfg, score_thresh=0.28, max_dets=15, nms_radius_m=2.0)[0]
        q_vis = out["q_vis"][0, 0].cpu().numpy()
        rad_occ = sample["radar_bev"][0].numpy()

        # Col 0: Camera image
        ax = axes[row, 0]
        ax.imshow(np.clip(np.transpose(img_chw.numpy(), (1, 2, 0)), 0.0, 1.0))
        ax.set_title(f"{title_tag} (Frame {sample['frame_id']})", fontsize=10, fontweight="bold")
        ax.axis("off")

        # Col 1: BEV Arbe 4D Radar + GT (green) vs QAG-Fusion++ Preds (red)
        ax = axes[row, 1]
        extent = [bev_cfg.y_min, bev_cfg.y_max, bev_cfg.x_min, bev_cfg.x_max]
        ax.imshow(rad_occ, origin="lower", extent=extent, cmap="Blues", alpha=0.85, aspect="auto")
        for b in gt_boxes:
            ax.scatter([b.y], [b.x], marker="s", s=85, facecolors="none", edgecolors="#16A34A", linewidths=2.0, label="GT")
        for d in dets:
            ax.scatter([d.y], [d.x], marker="x", s=70, color="#DC2626", linewidths=2.0, label="Pred")
        ax.set_xlim(bev_cfg.y_max, bev_cfg.y_min)  # Left = +Y, Right = -Y
        ax.set_ylim(bev_cfg.x_min, bev_cfg.x_max)
        ax.set_xlabel("Lateral Y (m, +Left)")
        ax.set_ylabel("Forward X (m)")
        ax.set_title(f"BEV Arbe 4D Radar | GT={len(gt_boxes)}, Pred={len(dets)}", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.25)

        # Col 2: Learned Self-Supervised Visual Reliability q_vis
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
    parser = argparse.ArgumentParser(description="Train & Benchmark QAG-Fusion++ on Real Public 4D Radar Datasets")
    parser.add_argument("--dataset-format", choices=["s2r_bench", "vod"], default="s2r_bench")
    parser.add_argument("--radar-sensor", choices=["arbe", "oculli"], default="arbe")
    parser.add_argument("--train-root", type=str, required=True)
    parser.add_argument("--val-root", type=str, required=True)
    parser.add_argument("--test-root", type=str, required=True)
    parser.add_argument("--real-adverse-root", type=str, default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["vision_only", "radar_only", "naive_concat", "qag_fusion_pp"],
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--feat-dim", type=int, default=24)
    parser.add_argument("--img-h", type=int, default=64)
    parser.add_argument("--img-w", type=int, default=128)
    parser.add_argument("--bev-h", type=int, default=48)
    parser.add_argument("--bev-w", type=int, default=48)
    parser.add_argument("--x-max", type=float, default=60.0)
    parser.add_argument("--y-max", type=float, default=24.0)
    parser.add_argument("--max-points", type=int, default=512)
    parser.add_argument("--max-train-frames", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--max-eval-frames", type=int, default=None)
    parser.add_argument("--dist-thresh", type=float, default=2.5)
    parser.add_argument("--degradation-prob", type=float, default=0.45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "data" / "s2r_bench" / "cache"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "public_benchmark"))
    parser.add_argument("--vision-backbone", choices=["tiny", "resnet18"], default="tiny")
    parser.add_argument("--skip-existing", action="store_true", help="Load existing checkpoints instead of retraining")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    bev_cfg = BEVGridConfig(
        x_min=0.0,
        x_max=args.x_max,
        y_min=-args.y_max,
        y_max=args.y_max,
        z_min=-3.5,
        z_max=2.5,
        grid_h=args.bev_h,
        grid_w=args.bev_w,
    )
    cam_cfg = CameraCalibration(img_h=args.img_h, img_w=args.img_w)
    height_anchors = (-1.6, -0.8, 0.0, 0.8)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    cache_root = Path(args.cache_dir)

    print(f"=== Real Public 4D Radar Benchmark ({args.dataset_format} / {args.radar_sensor}) on {device} ===")
    train_ds = Public4DRadarDataset(
        split_root=args.train_root,
        bev_cfg=bev_cfg,
        dataset_format=args.dataset_format,
        radar_sensor=args.radar_sensor,
        img_size=(args.img_h, args.img_w),
        height_anchors=height_anchors,
        max_points=args.max_points,
        mode="train",
        degradation_prob=args.degradation_prob,
        max_frames=args.max_train_frames,
        stride=args.train_stride,
        cache_dir=cache_root / "train",
        seed=args.seed,
    )
    val_ds = Public4DRadarDataset(
        split_root=args.val_root,
        bev_cfg=bev_cfg,
        dataset_format=args.dataset_format,
        radar_sensor=args.radar_sensor,
        img_size=(args.img_h, args.img_w),
        height_anchors=height_anchors,
        max_points=args.max_points,
        mode="eval",
        eval_condition="clean",
        eval_severity=0.0,
        max_frames=args.max_eval_frames,
        cache_dir=cache_root / "val",
        seed=args.seed + 100,
    )
    print(f"Loaded train={len(train_ds)} frames, val={len(val_ds)} frames. Warming cache...")
    for i in range(len(train_ds)):
        train_ds._load_or_build_base_item(i)
    for i in range(len(val_ds)):
        val_ds._load_or_build_base_item(i)

    eval_specs: List[Tuple[str, str, float, bool]] = [
        ("Clean", "clean", 0.0, False),
        ("Night", "night", 0.88, False),
        ("Dense Fog", "fog", 0.90, False),
        ("Strong Glare", "glare", 0.92, False),
        ("Fog+Night", "extreme_fog_night", 0.95, False),
        ("Cam Blackout", "clean", 0.0, True),
    ]
    eval_datasets: Dict[str, Tuple[Public4DRadarDataset, bool]] = {}
    for label, cond, sev, blackout in eval_specs:
        ds_e = Public4DRadarDataset(
            split_root=args.test_root,
            bev_cfg=bev_cfg,
            dataset_format=args.dataset_format,
            radar_sensor=args.radar_sensor,
            img_size=(args.img_h, args.img_w),
            height_anchors=height_anchors,
            max_points=args.max_points,
            mode="eval",
            eval_condition=cond,
            eval_severity=sev,
            max_frames=args.max_eval_frames,
            cache_dir=cache_root / "test",
            seed=args.seed + 200,
        )
        if label == "Clean":
            for i in range(len(ds_e)):
                ds_e._load_or_build_base_item(i)
        eval_datasets[label] = (ds_e, blackout)

    if args.real_adverse_root:
        ds_real_adv = Public4DRadarDataset(
            split_root=args.real_adverse_root,
            bev_cfg=bev_cfg,
            dataset_format=args.dataset_format,
            radar_sensor=args.radar_sensor,
            img_size=(args.img_h, args.img_w),
            height_anchors=height_anchors,
            max_points=args.max_points,
            mode="eval",
            eval_condition="clean",
            eval_severity=0.0,
            max_frames=args.max_eval_frames,
            cache_dir=cache_root / "real_adverse",
            seed=args.seed + 300,
        )
        for i in range(len(ds_real_adv)):
            ds_real_adv._load_or_build_base_item(i)
        eval_datasets["Real Adverse"] = (ds_real_adv, False)

    cond_names = list(eval_datasets.keys())
    print(f"Cache ready ({time.time() - t0:.1f}s). Test frames={len(eval_datasets['Clean'][0])}.")

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    train_summaries: Dict[str, Any] = {}
    qag_pp_model: Radar4DVisionBEVNet | None = None

    for mode in args.modes:
        set_seed(args.seed)
        model = Radar4DVisionBEVNet(
            bev_cfg=bev_cfg,
            cam_cfg=cam_cfg,
            fusion_mode=mode,
            feat_dim=args.feat_dim,
            height_anchors=height_anchors,
            num_obstacle_classes=3,
            num_road_classes=5,
            modality_dropout_prob=0.22 if mode == "qag_fusion_pp" else 0.0,
            vision_backbone=args.vision_backbone,
        )
        n_params = sum(p.numel() for p in model.parameters())
        ckpt_file = ckpt_dir / f"{mode}.pt"
        if args.skip_existing and ckpt_file.exists():
            print(f"\n--- Loading existing `{mode}` checkpoint ({ckpt_file.name}, {n_params:,} params) ---")
            model.load_state_dict(torch.load(str(ckpt_file), map_location=device, weights_only=True))
            model.to(device)
            train_summaries[mode] = {"resumed_from": str(ckpt_file)}
        else:
            print(f"\n--- Training `{mode}` ({n_params:,} params) ---")
            train_summaries[mode] = train_public_model(
                model=model,
                train_ds=train_ds,
                val_ds=val_ds,
                bev_cfg=bev_cfg,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                device=device,
                save_path=ckpt_file,
                use_self_supervised_unc=(mode == "qag_fusion_pp"),
                dist_thresh=args.dist_thresh,
            )

        all_results[mode] = {}
        for label in cond_names:
            ds_e, blackout = eval_datasets[label]
            all_results[mode][label] = evaluate_public_dataset(
                model,
                ds_e,
                bev_cfg,
                batch_size=args.batch_size,
                device=device,
                dist_thresh=args.dist_thresh,
                camera_blackout=blackout,
            )

        if mode == "qag_fusion_pp":
            qag_pp_model = model

    # Print publication table
    print("\n" + "=" * 106)
    print(f"REAL PUBLIC BENCHMARK ({args.dataset_format.upper()} / {args.radar_sensor}) — BEV AP_R40 (%) / Best F1")
    print("=" * 106)
    header = f"{'Model':<16} | " + " | ".join(f"{c:<12}" for c in cond_names) + " | mRS"
    print(header)
    print("-" * len(header))
    mrs_summary: Dict[str, float] = {}
    adv_keys = [c for c in cond_names if c != "Clean"]
    for mode in args.modes:
        clean_ap = max(all_results[mode]["Clean"]["bev_ap_all"], 1e-6)
        mean_adv_ap = (
            float(np.mean([all_results[mode][c]["bev_ap_all"] for c in adv_keys]))
            if adv_keys
            else clean_ap
        )
        mrs = mean_adv_ap / clean_ap
        mrs_summary[mode] = mrs
        row = (
            f"{mode:<16} | "
            + " | ".join(
                f"{all_results[mode][c]['bev_ap_all']*100:5.1f}/{all_results[mode][c]['bev_f1_all']:.2f}"
                for c in cond_names
            )
            + f" | {mrs:.3f}"
        )
        print(row)
    print("=" * 106)

    if qag_pp_model is not None:
        print("\nQAG-Fusion++ Self-Supervised Gate Dynamics on Real S2R-Bench:")
        for c in cond_names:
            m = all_results["qag_fusion_pp"][c]
            print(
                f"  {c:<14}: q_vis={m['mean_q_vis']:.3f} | alpha_vis={m['mean_alpha_vis']:.3f} | "
                f"alpha_rad={m['mean_alpha_rad']:.3f} | BEV_AP={m['bev_ap_all']*100:.1f}%"
            )

        # Pick a test sample with >= 2 GT objects for clear qualitative visualization
        clean_test_ds = eval_datasets["Clean"][0]
        best_vis_idx = 0
        for i in range(min(50, len(clean_test_ds))):
            if len(clean_test_ds.get_gt_boxes(i)) >= 2:
                best_vis_idx = i
                break
        plot_qualitative_real_samples(
            qag_pp_model,
            clean_ds=clean_test_ds,
            adverse_ds=eval_datasets["Fog+Night"][0],
            bev_cfg=bev_cfg,
            device=device,
            save_path=fig_dir / "s2r_bench_qualitative.png",
            sample_idx=best_vis_idx,
        )

    plot_public_benchmark(
        all_results,
        conditions=cond_names,
        save_path=fig_dir / "s2r_bench_comparison.png",
        dataset_label=f"{args.dataset_format.upper()} ({args.radar_sensor.upper()} 4D Radar + RGB)",
    )

    out_json = out_dir / "s2r_bench_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": vars(args),
                "results": all_results,
                "mrs": mrs_summary,
                "train_summaries": train_summaries,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved results to {out_json} and figures to {fig_dir} (total {time.time() - t0:.1f}s).")


if __name__ == "__main__":
    main()
