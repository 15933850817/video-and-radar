#!/usr/bin/env python3
"""Train all 4 ablation models and evaluate adverse-weather degradation robustness."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.dataset import SyntheticRadar4DDataset
from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.training.metrics import evaluate_model_on_dataset
from radar4d_nav.training.trainer import train_fusion_model
from radar4d_nav.visualization.visualizer import (
    plot_ablation_robustness,
    plot_multimodal_perception_comparison,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    t_start = time.time()
    cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== 4D mmWave Radar + Vision Adaptive BEV Fusion Benchmark (device={device}) ===")

    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])

    out_dir = PROJECT_ROOT / "outputs"
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build reproducible train/val datasets
    print("\n[1/4] Generating paired 4D Radar + RGB Camera datasets...")
    t_cfg = cfg["training"]
    r_cfg = cfg["radar4d"]

    train_ds = SyntheticRadar4DDataset(
        num_samples=int(t_cfg["num_train_samples"]),
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        mode="train",
        degradation_prob=float(t_cfg["degradation_aug_prob"]),
        max_points=int(r_cfg["max_points"]),
        min_snr_db=float(r_cfg["min_snr_db"]),
        seed=seed,
        height_anchors=height_anchors,
    )
    val_ds = SyntheticRadar4DDataset(
        num_samples=int(t_cfg["num_val_samples"]),
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        mode="eval",
        eval_condition="clean",
        eval_severity=0.0,
        max_points=int(r_cfg["max_points"]),
        min_snr_db=float(r_cfg["min_snr_db"]),
        seed=seed + 1000,
        height_anchors=height_anchors,
    )

    # Shared base test scenes evaluated across 6 stress conditions
    eval_specs = [
        ("Clean", "clean", 0.0, False),
        ("Night", "night", 0.88, False),
        ("Dense Fog", "fog", 0.90, False),
        ("Strong Glare", "glare", 0.92, False),
        ("Fog+Night", "extreme_fog_night", 0.95, False),
        ("Cam Blackout", "clean", 0.0, True),
    ]
    eval_datasets = {}
    for label, cond, sev, _blackout in eval_specs:
        eval_datasets[label] = SyntheticRadar4DDataset(
            num_samples=int(t_cfg["num_test_samples"]),
            bev_cfg=bev_cfg,
            cam_cfg=cam_cfg,
            mode="eval",
            eval_condition=cond,
            eval_severity=sev,
            max_points=int(r_cfg["max_points"]),
            min_snr_db=float(r_cfg["min_snr_db"]),
            seed=seed + 2000,
            height_anchors=height_anchors,
        )

    # 2. Train all 4 ablation variants
    print("\n[2/4] Training 4 ablation models...")
    modes = ["vision_only", "radar_only", "naive_concat", "adaptive_gated"]
    trained_models = {}

    for mode in modes:
        print(f"\n--- Training model: {mode} ---")
        set_seed(seed)
        model = Radar4DVisionBEVNet(
            bev_cfg=bev_cfg,
            cam_cfg=cam_cfg,
            fusion_mode=mode,
            feat_dim=int(cfg["model"]["feat_dim"]),
            height_anchors=height_anchors,
            num_obstacle_classes=int(cfg["model"]["num_obstacle_classes"]),
            num_road_classes=int(cfg["model"]["num_road_classes"]),
            modality_dropout_prob=float(t_cfg["modality_dropout_prob"]) if mode == "adaptive_gated" else 0.0,
        )
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")
        train_fusion_model(
            model=model,
            train_dataset=train_ds,
            val_dataset=val_ds,
            bev_cfg=bev_cfg,
            epochs=int(t_cfg["epochs"]),
            batch_size=int(t_cfg["batch_size"]),
            lr=float(t_cfg["lr"]),
            weight_decay=float(t_cfg["weight_decay"]),
            device=device,
            save_path=ckpt_dir / f"{mode}.pt",
            use_quality_aux=(mode == "adaptive_gated"),
            verbose=True,
        )
        trained_models[mode] = model

    # 3. Run multi-condition adverse-weather stress tests
    print("\n[3/4] Running multi-condition adverse-weather evaluation...")
    results = {}
    for mode in modes:
        results[mode] = {}
        for label, _cond, _sev, blackout in eval_specs:
            metrics = evaluate_model_on_dataset(
                model=trained_models[mode],
                dataset=eval_datasets[label],
                bev_cfg=bev_cfg,
                batch_size=int(t_cfg["batch_size"]),
                device=device,
                camera_blackout=blackout,
            )
            results[mode][label] = metrics

    # Print formatted comparison table
    print("\n" + "=" * 98)
    print("SUMMARY TABLE: BEV Obstacle Detection F1 / 5-Class Road Condition mIoU")
    print("=" * 98)
    header = f"{'Model':<18} | " + " | ".join(f"{lbl:<11}" for lbl, *_ in eval_specs)
    print(header)
    print("-" * len(header))
    for mode in modes:
        row_str = f"{mode:<18} | " + " | ".join(
            f"{results[mode][lbl]['det_f1']:.3f}/{results[mode][lbl]['road_miou']:.3f}"
            for lbl, *_ in eval_specs
        )
        print(row_str)
    print("=" * 98)

    # Print QAG-Fusion adaptive gate behavior
    print("\nQAG-Fusion Adaptive Gate Weight Dynamics (alpha_vis -> alpha_rad):")
    for lbl, *_ in eval_specs:
        m = results["adaptive_gated"][lbl]
        print(
            f"  {lbl:<14}: q_vis={m['mean_q_vis']:.3f} | "
            f"alpha_vis={m['mean_alpha_vis']:.3f} | alpha_rad={m['mean_alpha_rad']:.3f} | "
            f"dist_MAE={m['dist_mae_m']:.2f}m | vel_MAE={m['vel_mae_mps']:.2f}m/s"
        )

    with open(out_dir / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 4. Generate publication-quality figures
    print("\n[4/4] Generating figures...")
    plot_ablation_robustness(results, fig_dir / "ablation_robustness.png")

    # Qualitative side-by-side comparison on test sample #3 across Clean, Dense Fog, and Fog+Night
    base_ds = eval_datasets["Clean"]
    sample_idx = 3
    scene, clean_rgb, depth = base_ds.get_scene_gt(sample_idx)
    rng_vis = np.random.default_rng(12345)
    raw_radar = base_ds.sim.simulate_4d_radar(scene, rng_vis)
    comp_radar = compensate_ego_doppler(raw_radar, scene.ego_vx, scene.ego_vy)
    filt_radar = filter_4d_radar_clutter(comp_radar, bev_cfg, min_snr_db=float(r_cfg["min_snr_db"]))
    radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(
        filt_radar, bev_cfg, max_points=int(r_cfg["max_points"])
    )
    gt_targets = base_ds.sim.build_bev_targets(scene)

    vis_model = trained_models["vision_only"].eval()
    qag_model = trained_models["adaptive_gated"].eval()
    comp_rows = []

    for title, cond, sev in [
        ("Clean Daylight", "clean", 0.0),
        ("Dense Fog (0.90)", "fog", 0.90),
        ("Extreme Fog + Night (0.95)", "extreme_fog_night", 0.95),
    ]:
        deg = apply_visual_degradation(clean_rgb, depth, cond, sev, np.random.default_rng(77))
        img_t = torch.from_numpy(np.transpose(deg.image, (2, 0, 1)))[None].to(device)
        img_q_t = torch.from_numpy(compute_image_quality_cues(deg.image))[None].to(device)
        r_bev_t = torch.from_numpy(radar_bev)[None].to(device)
        r_pts_t = torch.from_numpy(radar_pts)[None].to(device)
        r_idx_t = torch.from_numpy(radar_idx)[None].to(device)

        with torch.no_grad():
            v_out = vis_model(img_t, img_q_t, r_bev_t, r_pts_t, r_idx_t)
            q_out = qag_model(img_t, img_q_t, r_bev_t, r_pts_t, r_idx_t)

        comp_rows.append(
            {
                "title": title,
                "rgb": deg.image,
                "radar_pts_raw": filt_radar,
                "gt_road": gt_targets["road_mask"],
                "gt_obs": scene.obstacles,
                "vis_pred_road": v_out["road_logits"][0].argmax(dim=0).cpu().numpy(),
                "vis_pred_obs": decode_bev_obstacles(v_out, bev_cfg)[0],
                "qag_pred_road": q_out["road_logits"][0].argmax(dim=0).cpu().numpy(),
                "qag_pred_obs": decode_bev_obstacles(q_out, bev_cfg)[0],
                "alpha_vis": q_out["alpha_vis"][0, 0].cpu().numpy(),
            }
        )

    plot_multimodal_perception_comparison(comp_rows, bev_cfg, fig_dir / "multimodal_comparison.png")
    print(f"\nDone in {time.time() - t_start:.1f}s! Artifacts saved under: {out_dir}")


if __name__ == "__main__":
    main()
