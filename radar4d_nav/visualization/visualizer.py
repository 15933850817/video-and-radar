"""Publication-quality visualization utilities for ablation curves, BEV perception, and NL navigation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from radar4d_nav.data.synthetic_env import OBSTACLE_CLASSES, ROAD_CLASSES, ObstacleGT
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.heads import DetectedObstacle

# Distinct, colorblind-friendly palette for 5 road classes:
# 0: dry_drivable, 1: wet_water, 2: gravel_rough, 3: pothole_curb, 4: obstacle
ROAD_COLORS = ["#DCE3EA", "#3B9AE1", "#C69764", "#7C3AED", "#DC2626"]
ROAD_CMAP = mcolors.ListedColormap(ROAD_COLORS)
ROAD_NORM = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], ROAD_CMAP.N)


def plot_ablation_robustness(
    results: Dict[str, Dict[str, Dict[str, float]]],
    save_path: Path,
) -> None:
    """Plot Obstacle F1, Road Condition mIoU, and QAG-Fusion adaptive gate weights across conditions.

    Args:
        results: nested dict results[model_name][condition_label] -> metrics dict
    """
    model_order = ["vision_only", "radar_only", "naive_concat", "adaptive_gated"]
    model_labels = {
        "vision_only": "Vision Only",
        "radar_only": "4D Radar Only",
        "naive_concat": "Naive Concat Fusion",
        "adaptive_gated": "QAG-Fusion (Ours)",
    }
    colors = {
        "vision_only": "#64748B",
        "radar_only": "#0EA5E9",
        "naive_concat": "#F59E0B",
        "adaptive_gated": "#10B981",
    }
    markers = {
        "vision_only": "o",
        "radar_only": "s",
        "naive_concat": "^",
        "adaptive_gated": "D",
    }

    conditions = list(results[model_order[0]].keys())
    x = np.arange(len(conditions))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=160)

    # Panel 1: Obstacle Detection F1
    ax = axes[0]
    for m in model_order:
        ys = [results[m][c]["det_f1"] for c in conditions]
        lw = 2.8 if m == "adaptive_gated" else 1.9
        ax.plot(x, ys, label=model_labels[m], color=colors[m], marker=markers[m], linewidth=lw, markersize=6)
    ax.set_title("Obstacle Detection F1 vs. Adverse Conditions", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("BEV Detection F1")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel 2: Road Condition & Free-Space mIoU
    ax = axes[1]
    for m in model_order:
        ys = [results[m][c]["road_miou"] for c in conditions]
        lw = 2.8 if m == "adaptive_gated" else 1.9
        ax.plot(x, ys, label=model_labels[m], color=colors[m], marker=markers[m], linewidth=lw, markersize=6)
    ax.set_title("5-Class Road Condition mIoU vs. Degradation", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Road Condition mIoU")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel 3: QAG-Fusion Adaptive Modality Gate Dynamics
    ax = axes[2]
    qag = results["adaptive_gated"]
    a_vis = [qag[c]["mean_alpha_vis"] for c in conditions]
    a_rad = [qag[c]["mean_alpha_rad"] for c in conditions]
    q_vis = [qag[c]["mean_q_vis"] for c in conditions]

    width = 0.34
    ax.bar(x - width / 2, a_vis, width=width, label="Visual Gate (alpha_vis)", color="#F97316", alpha=0.88)
    ax.bar(x + width / 2, a_rad, width=width, label="4D Radar Gate (alpha_rad)", color="#0284C7", alpha=0.88)
    ax.plot(x, q_vis, color="#111827", marker="o", linestyle="--", linewidth=1.8, label="Predicted Visual Quality (q_vis)")
    ax.set_title("QAG-Fusion Dynamic Weight Adaptation", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Mean Spatial Weight / Reliability")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def _draw_bev_panel(
    ax,
    road_map: np.ndarray,
    bev_cfg: BEVGridConfig,
    obstacles: List[Any],
    title: str,
    is_gt: bool = False,
) -> None:
    # Flip Y so left (+Y) is on the left side of the plot and forward (+X) is upward
    extent = [bev_cfg.y_max, bev_cfg.y_min, bev_cfg.x_min, bev_cfg.x_max]
    # road_map[ix, iy] with ix in [0..H-1] (x_min..x_max), iy in [0..W-1] (y_min..y_max)
    # Flip columns so left (+Y) is at column 0
    ax.imshow(
        road_map[:, ::-1],
        origin="lower",
        extent=extent,
        cmap=ROAD_CMAP,
        norm=ROAD_NORM,
        interpolation="nearest",
        aspect="auto",
    )
    for obs in obstacles:
        edge = "#111827" if is_gt else "#FEF08A"
        lw = 1.6 if is_gt else 1.8
        rect = mpatches.Rectangle(
            (obs.y - obs.width / 2, obs.x - obs.length / 2),
            obs.width,
            obs.length,
            linewidth=lw,
            edgecolor=edge,
            facecolor="none",
        )
        ax.add_patch(rect)
        if np.hypot(obs.vx, obs.vy) > 0.25:
            ax.arrow(obs.y, obs.x, obs.vy * 0.6, obs.vx * 0.6, head_width=0.25, color="#FACC15", lw=1.2)
    # Ego robot marker at origin
    ax.scatter([0.0], [0.4], c="#0F172A", s=45, marker="^", zorder=5)
    ax.set_title(title, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Y Left (+) / Right (-) [m]", fontsize=8)
    ax.set_ylabel("X Forward [m]", fontsize=8)
    ax.tick_params(labelsize=7.5)


def plot_multimodal_perception_comparison(
    rows: List[Dict[str, Any]],
    bev_cfg: BEVGridConfig,
    save_path: Path,
) -> None:
    """Visualize Clean vs Adverse Weather side-by-side: RGB, 4D Radar, GT, Vision-Only, QAG-Fusion, Gate."""
    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 6, figsize=(20.0, 3.6 * n_rows), dpi=150)
    if n_rows == 1:
        axes = axes[None, :]

    for r, data in enumerate(rows):
        cond_title = data["title"]

        # Col 0: RGB Camera Input
        ax = axes[r, 0]
        ax.imshow(np.clip(data["rgb"], 0.0, 1.0))
        ax.set_title(f"{cond_title}\nRGB Camera", fontsize=9.5, fontweight="bold")
        ax.axis("off")

        # Col 1: 4D mmWave Radar Point Cloud (colored by elevation z)
        ax = axes[r, 1]
        pts = data["radar_pts_raw"]
        ax.set_facecolor("#0F172A")
        if pts.shape[0] > 0:
            sc = ax.scatter(
                pts[:, 1],
                pts[:, 0],
                c=pts[:, 2],
                cmap="turbo",
                vmin=-0.3,
                vmax=1.6,
                s=14,
                alpha=0.9,
            )
            if r == 0:
                cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label("z [m]", fontsize=7.5)
                cbar.ax.tick_params(labelsize=7)
        ax.set_xlim(bev_cfg.y_max, bev_cfg.y_min)
        ax.set_ylim(bev_cfg.x_min, bev_cfg.x_max)
        ax.set_title("4D Radar Cloud (z-color)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Y [m]", fontsize=8)
        ax.set_ylabel("X [m]", fontsize=8)
        ax.tick_params(labelsize=7.5)

        # Col 2: Ground Truth BEV
        _draw_bev_panel(axes[r, 2], data["gt_road"], bev_cfg, data["gt_obs"], "Ground Truth BEV", is_gt=True)

        # Col 3: Vision-Only Prediction
        _draw_bev_panel(axes[r, 3], data["vis_pred_road"], bev_cfg, data["vis_pred_obs"], "Vision-Only Pred")

        # Col 4: QAG-Fusion Prediction
        _draw_bev_panel(axes[r, 4], data["qag_pred_road"], bev_cfg, data["qag_pred_obs"], "QAG-Fusion Pred (Ours)")

        # Col 5: QAG-Fusion Adaptive Visual Gate Map (alpha_vis)
        ax = axes[r, 5]
        extent = [bev_cfg.y_max, bev_cfg.y_min, bev_cfg.x_min, bev_cfg.x_max]
        im = ax.imshow(
            data["alpha_vis"][:, ::-1],
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=0.0,
            vmax=0.85,
            aspect="auto",
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7)
        ax.set_title(f"Visual Gate alpha_vis\n(mean={float(data['alpha_vis'].mean()):.2f})", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Y [m]", fontsize=8)
        ax.tick_params(labelsize=7.5)

    # Shared road class legend at bottom
    patches = [
        mpatches.Patch(color=ROAD_COLORS[i], label=ROAD_CLASSES[i]) for i in range(len(ROAD_COLORS))
    ]
    fig.legend(handles=patches, loc="lower center", ncol=5, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_nl_navigation_rollout(
    world_road_map: np.ndarray,
    bev_cfg: BEVGridConfig,
    obstacles: List[ObstacleGT],
    trajectory: List[Dict[str, Any]],
    goal_xy: Tuple[float, float],
    command_text: str,
    condition_label: str,
    save_path: Path,
) -> None:
    """Plot closed-loop NL navigation trajectory, gait modes, and speed/gate telemetry."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150, gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Left: Global BEV environment + executed trajectory colored by gait/mode
    ax = axes[0]
    extent = [bev_cfg.y_max, bev_cfg.y_min, bev_cfg.x_min, bev_cfg.x_max]
    ax.imshow(
        world_road_map[:, ::-1],
        origin="lower",
        extent=extent,
        cmap=ROAD_CMAP,
        norm=ROAD_NORM,
        interpolation="nearest",
        aspect="auto",
        alpha=0.88,
    )
    for obs in obstacles:
        rect = mpatches.Rectangle(
            (obs.y - obs.width / 2, obs.x - obs.length / 2),
            obs.width,
            obs.length,
            linewidth=1.5,
            edgecolor="#111827",
            facecolor="#EF4444",
            alpha=0.45,
        )
        ax.add_patch(rect)
        ax.text(obs.y, obs.x, OBSTACLE_CLASSES[obs.cls_id][:3], ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")

    xs = [s["x"] for s in trajectory]
    ys = [s["y"] for s in trajectory]
    ax.plot(ys, xs, color="#0F172A", linewidth=2.5, label="Executed Trajectory", zorder=4)
    ax.scatter([ys[0]], [xs[0]], c="#10B981", s=95, marker="^", edgecolor="black", zorder=6, label="Start")
    ax.scatter([goal_xy[1]], [goal_xy[0]], c="#FACC15", s=130, marker="*", edgecolor="black", zorder=6, label="NL Goal")

    # Highlight gait transitions along path
    gait_colors = {
        "TROT_NORMAL": "#10B981",
        "TROT_CAUTIOUS": "#3B82F6",
        "HIGH_STEP_ROUGH": "#F59E0B",
        "HIGH_STEP_CLIMB": "#A855F7",
        "SLIP_GUARD_WALK": "#06B6D4",
        "STAND_EMERGENCY_STOP": "#DC2626",
        "WHEEL_DRIVE": "#2563EB",
    }
    for step in trajectory[::2]:
        c = gait_colors.get(step["gait"], "#111827")
        ax.scatter([step["y"]], [step["x"]], c=c, s=26, zorder=5)

    ax.set_title(f"Closed-Loop Navigation ({condition_label})\nGoal: ({goal_xy[0]:.1f}m, {goal_xy[1]:.1f}m)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Y Left (+) / Right (-) [m]")
    ax.set_ylabel("X Forward [m]")
    ax.legend(loc="upper right", fontsize=8)

    # Right: Telemetry (Speed, Visual Gate vs Radar Gate, Min Obstacle Clearance)
    ax2 = axes[1]
    t = [s["t"] for s in trajectory]
    v = [s["v"] for s in trajectory]
    a_vis = [s["alpha_vis"] for s in trajectory]
    a_rad = [s["alpha_rad"] for s in trajectory]
    clearance = [min(s["min_obs_dist"], 5.0) for s in trajectory]

    ax2.plot(t, v, label="Robot Speed v [m/s]", color="#10B981", linewidth=2.2)
    ax2.plot(t, a_vis, label="Visual Gate (alpha_vis)", color="#F97316", linestyle="--", linewidth=1.8)
    ax2.plot(t, a_rad, label="4D Radar Gate (alpha_rad)", color="#0284C7", linestyle="-.", linewidth=1.8)
    ax2.set_xlabel("Simulation Time [s]")
    ax2.set_ylabel("Speed [m/s] / Gate Weight")
    ax2.set_ylim(-0.05, 1.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.plot(t, clearance, label="Min Obstacle Dist [m]", color="#DC2626", linewidth=1.5, alpha=0.75)
    ax2_r.axhline(0.45, color="#DC2626", linestyle=":", alpha=0.5, label="Robot Radius (0.45m)")
    ax2_r.set_ylabel("Obstacle Clearance [m]", color="#DC2626")
    ax2_r.set_ylim(0.0, 5.2)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.8)
    ax2.set_title("Real-Time Adaptive Fusion & Safety Telemetry", fontsize=10.5, fontweight="bold")

    fig.suptitle(f"Natural Language Command: \"{command_text}\"", fontsize=10.5, y=1.01)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
