#!/usr/bin/env python3
"""Train QAG-Fusion++ (zero-label self-supervised uncertainty + 4D radar elevation guidance +
bidirectional asymmetric denoising) and run complete walking-robot ablation benchmarks:
  1. 5-Model x 6-Condition Adverse Weather Benchmark (Clean, Night, Fog, Glare, Fog+Night, Cam Blackout)
  2. Walking-Robot IMU Pitch/Roll Stabilization Ablation (+-7.5 deg pitch, +-5.5 deg roll)
  3. Closed-Loop Walking-Robot Aggressive-NL Safety Override Demo (Innovation 3)
  4. TorchScript Edge Export & Latency Verification
"""

from __future__ import annotations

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
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.dataset import SyntheticRadar4DDataset
from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.data.synthetic_env import ObstacleGT, RoadPatchGT, RoadSceneSimulator, SceneState
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.planning.controller import QuadrupedController
from radar4d_nav.planning.nl_parser import NaturalLanguageCommandParser
from radar4d_nav.planning.planner import plan_local_motion
from radar4d_nav.training.metrics import evaluate_model_on_dataset
from radar4d_nav.training.trainer import train_fusion_model
from radar4d_nav.visualization.visualizer import (
    plot_multimodal_perception_comparison,
    plot_nl_navigation_rollout,
)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def plot_qag_pp_benchmark(
    weather_results: Dict[str, Dict[str, Dict[str, float]]],
    imu_ablation: Dict[str, Dict[str, float]],
    save_path: Path,
) -> None:
    """Plot 3-panel publication figure: (1) 5-Model F1, (2) QAG-Fusion++ Gate/Uncertainty Dynamics, (3) IMU Stab Ablation."""
    model_order = ["vision_only", "radar_only", "naive_concat", "adaptive_gated", "qag_fusion_pp"]
    labels = {
        "vision_only": "Vision Only",
        "radar_only": "4D Radar Only",
        "naive_concat": "Naive Concat",
        "adaptive_gated": "QAG-Fusion v1 (Sup.)",
        "qag_fusion_pp": "QAG-Fusion++ (Self-Sup., Ours)",
    }
    colors = {
        "vision_only": "#64748B",
        "radar_only": "#0EA5E9",
        "naive_concat": "#F59E0B",
        "adaptive_gated": "#8B5CF6",
        "qag_fusion_pp": "#10B981",
    }
    markers = {
        "vision_only": "o",
        "radar_only": "s",
        "naive_concat": "^",
        "adaptive_gated": "v",
        "qag_fusion_pp": "D",
    }

    conditions = list(weather_results["qag_fusion_pp"].keys())
    x = np.arange(len(conditions))

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 4.9), dpi=160)

    # Panel 1: Obstacle Detection F1 across 6 conditions
    ax = axes[0]
    for m in model_order:
        ys = [weather_results[m][c]["det_f1"] for c in conditions]
        lw = 2.8 if m == "qag_fusion_pp" else 1.7
        ax.plot(x, ys, label=labels[m], color=colors[m], marker=markers[m], linewidth=lw, markersize=5.5)
    ax.set_title("Obstacle Detection F1 vs. Adverse Conditions", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("BEV Detection F1")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="lower left")

    # Panel 2: QAG-Fusion++ Self-Supervised Gate & Reliability Dynamics (ZERO gt_vis_bev labels!)
    ax = axes[1]
    qpp = weather_results["qag_fusion_pp"]
    a_vis = [qpp[c]["mean_alpha_vis"] for c in conditions]
    a_rad = [qpp[c]["mean_alpha_rad"] for c in conditions]
    q_vis = [qpp[c]["mean_q_vis"] for c in conditions]

    w = 0.34
    ax.bar(x - w / 2, a_vis, width=w, label="Visual Gate (alpha_vis)", color="#F97316", alpha=0.88)
    ax.bar(x + w / 2, a_rad, width=w, label="4D Radar Gate (alpha_rad)", color="#0284C7", alpha=0.88)
    ax.plot(x, q_vis, color="#111827", marker="o", linestyle="--", linewidth=1.8, label="Self-Sup. Reliability (q_vis)")
    ax.set_title("QAG-Fusion++ Self-Supervised Gate Adaptation", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Mean Spatial Weight / Reliability")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel 3: Walking-Robot IMU Pitch/Roll Stabilization Ablation
    ax = axes[2]
    metric_keys = ["det_f1", "road_miou", "iou_pothole", "iou_wet"]
    metric_names = ["Obstacle F1", "Road mIoU", "Pothole IoU", "Wet IoU"]
    no_imu = [imu_ablation["without_imu_stab"][k] for k in metric_keys]
    with_imu = [imu_ablation["with_imu_stab"][k] for k in metric_keys]

    xm = np.arange(len(metric_keys))
    b1 = ax.bar(xm - 0.18, no_imu, width=0.34, label="w/o IMU Stab (Gait Jitter)", color="#EF4444", alpha=0.82)
    b2 = ax.bar(xm + 0.18, with_imu, width=0.34, label="w/ IMU Stab (Ours)", color="#10B981", alpha=0.90)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("Walking-Robot Gait Oscillation (±7.5° Pitch, ±5.5° Roll)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(xm)
    ax.set_xticklabels(metric_names, fontsize=8.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def run_walking_robot_override_demo(
    model: Radar4DVisionBEVNet,
    sim: RoadSceneSimulator,
    bev_cfg: BEVGridConfig,
    cam_cfg: CameraCalibration,
    height_anchors: Tuple[float, ...],
    save_fig_path: Path,
) -> Dict[str, Any]:
    """Closed-loop quadruped demo with sinusoidal gait pitch/roll oscillations + aggressive NL speed
    command under Extreme Fog + Night, proving Innovation 2 (IMU stab) & Innovation 3 (Safety Override)."""
    from scripts.run_nl_navigation_demo import transform_scene_to_ego

    course = SceneState(
        obstacles=[
            ObstacleGT(cls_id=0, x=3.8, y=0.1, z_base=0.0, length=1.1, width=1.1, height=0.9),
            ObstacleGT(cls_id=1, x=7.4, y=-1.3, z_base=0.0, length=0.7, width=0.7, height=1.7, vx=0.0, vy=0.45),
            ObstacleGT(cls_id=2, x=9.5, y=1.8, z_base=0.0, length=1.7, width=1.3, height=1.3),
            ObstacleGT(cls_id=0, x=11.0, y=-2.8, z_base=0.0, length=1.0, width=1.0, height=0.85),
        ],
        road_patches=[
            RoadPatchGT(cls_id=1, x=5.5, y=2.0, rx=1.7, ry=1.5),
            RoadPatchGT(cls_id=2, x=6.2, y=-2.6, rx=1.8, ry=1.5),
            RoadPatchGT(cls_id=3, x=8.5, y=-0.2, rx=1.0, ry=1.0),
        ],
    )
    world_road = sim.build_bev_targets(course)["road_mask"]

    # Aggressive speed command ("快速" -> 1.45 m/s) + avoid water & obstacles under Extreme Fog+Night!
    cmd_text = "机器狗快速往前走12.5米，靠右边绕过障碍物和积水"
    parser = NaturalLanguageCommandParser()
    intent = parser.parse(cmd_text, use_llm_if_available=False)
    controller = QuadrupedController()

    rng = np.random.default_rng(404)
    rx, ry, ryaw, ego_v = 0.5, 0.0, 0.0, 0.0
    goal_world = (intent.goal_x, intent.goal_y)
    live_scene = SceneState(
        obstacles=[ObstacleGT(**o.__dict__) for o in course.obstacles],
        road_patches=list(course.road_patches),
    )

    dt = 0.25
    trajectory: List[Dict[str, Any]] = []
    collisions = 0
    override_steps = 0
    gait_counts: Dict[str, int] = {}
    reached_goal = False

    for step in range(135):
        ego_scene = transform_scene_to_ego(live_scene, rx, ry, ryaw, ego_v)
        # Inject realistic periodic walking-robot gait pitch/roll oscillation
        ego_scene.gait_pitch_rad = float(np.deg2rad(6.5 * np.sin(step * 0.9)))
        ego_scene.gait_roll_rad = float(np.deg2rad(4.5 * np.cos(step * 0.9)))

        c, s = float(np.cos(-ryaw)), float(np.sin(-ryaw))
        gx_e = c * (goal_world[0] - rx) - s * (goal_world[1] - ry)
        gy_e = s * (goal_world[0] - rx) + c * (goal_world[1] - ry)
        dist_to_goal = float(np.hypot(gx_e, gy_e))

        # Sensor capture in tilted body frame + adverse weather
        clean_rgb, depth = sim.render_rgb_and_depth(ego_scene, rng)
        deg = apply_visual_degradation(clean_rgb, depth, "extreme_fog_night", 0.95, rng)
        raw_radar_body = sim.simulate_4d_radar(ego_scene, rng)

        # Innovation 2: Real-time IMU gravity-aligned stabilization for BOTH 4D radar & camera BEV grid
        stab_radar = stabilize_4d_radar_with_imu(
            raw_radar_body, ego_scene.gait_pitch_rad, ego_scene.gait_roll_rad, cam_cfg.tz
        )
        comp_radar = compensate_ego_doppler(stab_radar, ego_v, 0.0)
        filt_radar = filter_4d_radar_clutter(comp_radar, bev_cfg, min_snr_db=5.0)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt_radar, bev_cfg)
        sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
            bev_cfg, height_anchors, ego_scene.gait_pitch_rad, ego_scene.gait_roll_rad
        )

        # Innovation 1: QAG-Fusion++ perception
        with torch.no_grad():
            out = model(
                image=torch.from_numpy(np.transpose(deg.image, (2, 0, 1)))[None],
                image_quality=torch.from_numpy(compute_image_quality_cues(deg.image))[None],
                radar_bev=torch.from_numpy(radar_bev)[None],
                radar_pts=torch.from_numpy(radar_pts)[None],
                radar_idx=torch.from_numpy(radar_idx)[None],
                bev_sample_grid=torch.from_numpy(sample_grid)[None],
                bev_valid_mask=torch.from_numpy(valid_mask)[None],
            )
        road_probs = torch.softmax(out["road_logits"][0], dim=0).cpu().numpy()
        q_vis = out["q_vis"][0, 0].cpu().numpy()
        alpha_vis = float(out["alpha_vis"].mean().item())
        alpha_rad = float(out["alpha_rad"].mean().item())
        dets = decode_bev_obstacles(out, bev_cfg, score_thresh=0.35)[0]

        # Innovation 3: Modality-uncertainty-coupled NL safety override
        ctrl = plan_local_motion(
            road_probs=road_probs,
            obstacles=dets,
            q_vis_map=q_vis,
            raw_radar_pts=filt_radar,
            bev_cfg=bev_cfg,
            intent=intent,
            goal_ego_xy=(max(0.6, min(15.2, gx_e)), max(-7.2, min(7.2, gy_e))),
        )
        if ctrl.uncertainty_safety_override:
            override_steps += 1

        act = controller.compute(ctrl)
        gait_counts[act.gait_mode] = gait_counts.get(act.gait_mode, 0) + 1

        min_obs_dist = min(
            (
                float(np.hypot(rx - o.x, ry - o.y) - 0.5 * max(o.length, o.width))
                for o in live_scene.obstacles
            ),
            default=10.0,
        )
        if min_obs_dist < 0.35:
            collisions += 1

        trajectory.append(
            {
                "t": round(step * dt, 2),
                "x": round(rx, 3),
                "y": round(ry, 3),
                "v": round(act.linear_x, 3),
                "gait": act.gait_mode,
                "alpha_vis": round(alpha_vis, 3),
                "alpha_rad": round(alpha_rad, 3),
                "min_obs_dist": round(max(0.0, min_obs_dist), 3),
                "dist_to_goal": round(dist_to_goal, 3),
                "override": ctrl.uncertainty_safety_override,
            }
        )
        if dist_to_goal < 0.80:
            reached_goal = True
            break

        ryaw = float(np.clip(ryaw + act.angular_z * dt, -1.25, 1.25))
        rx = float(np.clip(rx + act.linear_x * np.cos(ryaw) * dt, 0.2, 15.6))
        ry = float(np.clip(ry + act.linear_x * np.sin(ryaw) * dt, -7.4, 7.4))
        ego_v = act.linear_x

        for o in live_scene.obstacles:
            if abs(o.vx) > 0.01 or abs(o.vy) > 0.01:
                o.x += o.vx * dt * 0.4
                o.y += o.vy * dt * 0.4
                if abs(o.y) > 5.5:
                    o.vy *= -1.0

    plot_nl_navigation_rollout(
        world_road_map=world_road,
        bev_cfg=bev_cfg,
        obstacles=course.obstacles,
        trajectory=trajectory,
        goal_xy=goal_world,
        command_text="Quadruped + Gait Osc. | Fog+Night | FAST 12.5m (Auto Safety-Overridden -> SLIP_GUARD_CAUTIOUS)",
        condition_label="QAG-Fusion++ + IMU Stab + Uncertainty Override",
        save_path=save_fig_path,
    )

    return {
        "command": cmd_text,
        "requested_speed_mps": intent.max_speed,
        "executed_max_speed_mps": max(s["v"] for s in trajectory),
        "reached_goal": reached_goal,
        "steps": len(trajectory),
        "collisions": collisions,
        "min_clearance_m": min(s["min_obs_dist"] for s in trajectory),
        "uncertainty_override_steps": override_steps,
        "mean_alpha_vis": float(np.mean([s["alpha_vis"] for s in trajectory])),
        "mean_alpha_rad": float(np.mean([s["alpha_rad"] for s in trajectory])),
        "gait_counts": gait_counts,
    }


class QAGPPExportWrapper(nn.Module):
    def __init__(self, net: Radar4DVisionBEVNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        image: torch.Tensor,
        image_quality: torch.Tensor,
        radar_bev: torch.Tensor,
        radar_pts: torch.Tensor,
        radar_idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(image, image_quality, radar_bev, radar_pts, radar_idx)
        return (
            out["heatmap_prob"],
            out["reg_offset"],
            out["reg_size"],
            out["reg_vel"],
            out["road_logits"],
            out["q_vis"],
            out["alpha_vis"],
        )


def main() -> None:
    t0 = time.time()
    cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])
    t_cfg = cfg["training"]
    r_cfg = cfg["radar4d"]

    out_dir = PROJECT_ROOT / "outputs"
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = out_dir / "figures"

    print("=== Training QAG-Fusion++ (Zero-Label Self-Supervised Uncertainty + IMU Stab + Radar Elev Guidance) ===")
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
        enable_gait_oscillation=True,
        use_imu_stabilization=True,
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
        enable_gait_oscillation=True,
        use_imu_stabilization=True,
    )

    qag_pp = Radar4DVisionBEVNet(
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        fusion_mode="qag_fusion_pp",
        feat_dim=int(cfg["model"]["feat_dim"]),
        height_anchors=height_anchors,
        num_obstacle_classes=int(cfg["model"]["num_obstacle_classes"]),
        num_road_classes=int(cfg["model"]["num_road_classes"]),
        modality_dropout_prob=float(t_cfg["modality_dropout_prob"]),
    )
    print(f"  QAG-Fusion++ Parameters: {sum(p.numel() for p in qag_pp.parameters()):,}")
    train_fusion_model(
        model=qag_pp,
        train_dataset=train_ds,
        val_dataset=val_ds,
        bev_cfg=bev_cfg,
        epochs=int(t_cfg["epochs"]),
        batch_size=int(t_cfg["batch_size"]),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
        device=device,
        save_path=ckpt_dir / "qag_fusion_pp.pt",
        use_quality_aux=False,             # ZERO gt_vis_bev labels used!
        use_self_supervised_unc=True,      # Pure self-supervised heteroscedastic uncertainty!
        verbose=True,
    )

    # Load existing 4 baseline checkpoints for apples-to-apples 6-condition comparison
    with open(out_dir / "ablation_results.json", "r", encoding="utf-8") as f:
        weather_results = json.load(f)

    eval_specs = [
        ("Clean", "clean", 0.0, False),
        ("Night", "night", 0.88, False),
        ("Dense Fog", "fog", 0.90, False),
        ("Strong Glare", "glare", 0.92, False),
        ("Fog+Night", "extreme_fog_night", 0.95, False),
        ("Cam Blackout", "clean", 0.0, True),
    ]
    weather_results["qag_fusion_pp"] = {}
    for label, cond, sev, blackout in eval_specs:
        ds_ev = SyntheticRadar4DDataset(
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
            enable_gait_oscillation=False,
            use_imu_stabilization=True,
        )
        weather_results["qag_fusion_pp"][label] = evaluate_model_on_dataset(
            qag_pp, ds_ev, bev_cfg, batch_size=int(t_cfg["batch_size"]), device=device, camera_blackout=blackout
        )

    # Innovation 2 Ablation: Walking-Robot Gait Oscillation (±7.5° pitch, ±5.5° roll) w/ vs w/o IMU Stab
    print("\n[2/4] Running Walking-Robot IMU Stabilization Ablation (±7.5° pitch, ±5.5° roll)...")
    ds_walk_no_imu = SyntheticRadar4DDataset(
        num_samples=int(t_cfg["num_test_samples"]),
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        mode="eval",
        eval_condition="clean",
        eval_severity=0.0,
        max_points=int(r_cfg["max_points"]),
        min_snr_db=float(r_cfg["min_snr_db"]),
        seed=seed + 3000,
        height_anchors=height_anchors,
        enable_gait_oscillation=True,
        use_imu_stabilization=False,
    )
    ds_walk_with_imu = SyntheticRadar4DDataset(
        num_samples=int(t_cfg["num_test_samples"]),
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        mode="eval",
        eval_condition="clean",
        eval_severity=0.0,
        max_points=int(r_cfg["max_points"]),
        min_snr_db=float(r_cfg["min_snr_db"]),
        seed=seed + 3000,
        height_anchors=height_anchors,
        enable_gait_oscillation=True,
        use_imu_stabilization=True,
    )
    imu_ablation = {
        "without_imu_stab": evaluate_model_on_dataset(qag_pp, ds_walk_no_imu, bev_cfg, device=device),
        "with_imu_stab": evaluate_model_on_dataset(qag_pp, ds_walk_with_imu, bev_cfg, device=device),
    }

    print("\n" + "=" * 98)
    print("QAG-FUSION++ (ZERO-LABEL SELF-SUPERVISED) vs. BASELINES — F1 / 5-Class Road mIoU")
    print("=" * 98)
    for mode in ("vision_only", "radar_only", "naive_concat", "adaptive_gated", "qag_fusion_pp"):
        row = f"{mode:<16} | " + " | ".join(
            f"{weather_results[mode][lbl]['det_f1']:.3f}/{weather_results[mode][lbl]['road_miou']:.3f}"
            for lbl, *_ in eval_specs
        )
        print(row)
    print("=" * 98)

    print("\nQAG-Fusion++ Self-Supervised Gate Dynamics (Zero gt_vis_bev Supervision):")
    for lbl, *_ in eval_specs:
        m = weather_results["qag_fusion_pp"][lbl]
        print(
            f"  {lbl:<14}: self_sup_q_vis={m['mean_q_vis']:.3f} | "
            f"alpha_vis={m['mean_alpha_vis']:.3f} | alpha_rad={m['mean_alpha_rad']:.3f} | "
            f"dist_MAE={m['dist_mae_m']:.2f}m"
        )

    print("\nWalking-Robot Gait Oscillation (±7.5° Pitch, ±5.5° Roll) — IMU Stabilization Ablation:")
    for k, m in imu_ablation.items():
        print(
            f"  {k:<18}: F1={m['det_f1']:.3f} (cls={m['det_f1_cls']:.3f}) | "
            f"road_mIoU={m['road_miou']:.3f} | pothole_IoU={m['iou_pothole']:.3f} | "
            f"wet_IoU={m['iou_wet']:.3f} | dist_MAE={m['dist_mae_m']:.2f}m"
        )

    # Innovation 3 Demo: Closed-loop Walking Robot Aggressive NL Command + Uncertainty Safety Override
    print("\n[3/4] Running Walking-Robot Closed-Loop Demo (Gait Osc. + Fog/Night + Aggressive NL Override)...")
    sim = RoadSceneSimulator(bev_cfg, cam_cfg)
    demo_res = run_walking_robot_override_demo(
        qag_pp, sim, bev_cfg, cam_cfg, height_anchors, fig_dir / "qag_pp_walking_override.png"
    )
    print(
        f"  Requested speed={demo_res['requested_speed_mps']:.2f} m/s -> "
        f"Executed max={demo_res['executed_max_speed_mps']:.2f} m/s | "
        f"override_steps={demo_res['uncertainty_override_steps']}/{demo_res['steps']} | "
        f"reached={demo_res['reached_goal']} | collisions={demo_res['collisions']} | "
        f"min_clear={demo_res['min_clearance_m']:.2f}m | gaits={demo_res['gait_counts']}"
    )

    # Save figures & JSON
    plot_qag_pp_benchmark(weather_results, imu_ablation, fig_dir / "qag_pp_benchmark.png")

    # TorchScript export & latency check
    print("\n[4/4] Exporting QAG-Fusion++ to TorchScript & benchmarking latency...")
    wrapper = QAGPPExportWrapper(qag_pp.eval()).eval()
    max_pts = int(r_cfg["max_points"])
    dummy = (
        torch.randn(1, 3, cam_cfg.img_h, cam_cfg.img_w),
        torch.rand(1, 4, cam_cfg.img_h, cam_cfg.img_w),
        torch.randn(1, 12, bev_cfg.grid_h, bev_cfg.grid_w),
        torch.randn(1, max_pts, 9),
        torch.zeros(1, max_pts, 2, dtype=torch.long),
    )
    traced = torch.jit.trace(wrapper, dummy)
    ts_path = out_dir / "qag_fusion_pp_torchscript.pt"
    traced.save(str(ts_path))
    with torch.no_grad():
        for _ in range(5):
            traced(*dummy)
        t_bench = time.perf_counter()
        for _ in range(30):
            traced(*dummy)
        latency_ms = (time.perf_counter() - t_bench) * 1000.0 / 30.0

    print(f"  Exported {ts_path} | CPU latency: {latency_ms:.2f} ms ({1000.0 / latency_ms:.1f} Hz)")

    full_summary = {
        "weather_results": weather_results,
        "imu_stabilization_ablation": imu_ablation,
        "walking_robot_override_demo": demo_res,
        "qag_fusion_pp_cpu_latency_ms": round(latency_ms, 2),
        "qag_fusion_pp_cpu_hz": round(1000.0 / latency_ms, 1),
    }
    with open(out_dir / "qag_pp_results.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)

    print(f"\nAll QAG-Fusion++ experiments completed in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
