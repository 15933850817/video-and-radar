#!/usr/bin/env python3
"""Closed-loop Natural-Language Robot Navigation Demo using Trained QAG-Fusion (4D Radar + Vision)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.data.synthetic_env import ObstacleGT, RoadPatchGT, RoadSceneSimulator, SceneState
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.planning.controller import DifferentialCarController, QuadrupedController
from radar4d_nav.planning.nl_parser import NaturalLanguageCommandParser
from radar4d_nav.planning.planner import plan_local_motion
from radar4d_nav.visualization.visualizer import plot_nl_navigation_rollout


def transform_scene_to_ego(
    world_scene: SceneState,
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    ego_v: float,
) -> SceneState:
    """Transform global obstacles and road patches into robot's current ego frame."""
    c, s = float(np.cos(-robot_yaw)), float(np.sin(-robot_yaw))

    ego_obs: List[ObstacleGT] = []
    for o in world_scene.obstacles:
        dx, dy = o.x - robot_x, o.y - robot_y
        ex = c * dx - s * dy
        ey = s * dx + c * dy
        evx = c * o.vx - s * o.vy
        evy = s * o.vx + c * o.vy
        if -1.0 <= ex <= 17.5 and -9.5 <= ey <= 9.5:
            ego_obs.append(
                ObstacleGT(
                    cls_id=o.cls_id,
                    x=ex,
                    y=ey,
                    z_base=o.z_base,
                    length=o.length,
                    width=o.width,
                    height=o.height,
                    vx=evx,
                    vy=evy,
                )
            )

    ego_patches: List[RoadPatchGT] = []
    for p in world_scene.road_patches:
        dx, dy = p.x - robot_x, p.y - robot_y
        ex = c * dx - s * dy
        ey = s * dx + c * dy
        if -2.0 <= ex <= 18.0 and -10.0 <= ey <= 10.0:
            ego_patches.append(RoadPatchGT(p.cls_id, ex, ey, p.rx, p.ry))

    return SceneState(obstacles=ego_obs, road_patches=ego_patches, ego_vx=ego_v, ego_vy=0.0)


def run_closed_loop_episode(
    model: Radar4DVisionBEVNet,
    sim: RoadSceneSimulator,
    bev_cfg: BEVGridConfig,
    world_scene: SceneState,
    command_text: str,
    condition: str,
    severity: float,
    max_steps: int = 135,
    dt: float = 0.25,
    seed: int = 101,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Simulate a full closed-loop NL-controlled navigation rollout."""
    rng = np.random.default_rng(seed)
    parser = NaturalLanguageCommandParser()
    intent = parser.parse(command_text, use_llm_if_available=False)
    controller = (
        QuadrupedController() if intent.robot_type == "quadruped" else DifferentialCarController()
    )

    rx, ry, ryaw = 0.5, 0.0, 0.0
    ego_v = 0.0
    goal_world = (intent.goal_x, intent.goal_y)

    # Copy obstacles so dynamic pedestrians can move safely without mutating caller's scene
    live_scene = SceneState(
        obstacles=[ObstacleGT(**o.__dict__) for o in world_scene.obstacles],
        road_patches=list(world_scene.road_patches),
    )

    trajectory: List[Dict[str, Any]] = []
    collisions = 0
    reached_goal = False
    gait_counts: Dict[str, int] = {}

    for step in range(max_steps):
        # 1. Transform world to robot ego frame
        ego_scene = transform_scene_to_ego(live_scene, rx, ry, ryaw, ego_v)

        # Compute goal in current ego frame
        c, s = float(np.cos(-ryaw)), float(np.sin(-ryaw))
        gx_e = c * (goal_world[0] - rx) - s * (goal_world[1] - ry)
        gy_e = s * (goal_world[0] - rx) + c * (goal_world[1] - ry)
        dist_to_goal = float(np.hypot(gx_e, gy_e))

        # 2. Sense environment (RGB camera + adverse weather + 4D mmWave radar)
        clean_rgb, depth = sim.render_rgb_and_depth(ego_scene, rng)
        deg = apply_visual_degradation(clean_rgb, depth, condition=condition, severity=severity, rng=rng)
        raw_radar = sim.simulate_4d_radar(ego_scene, rng)
        comp_radar = compensate_ego_doppler(raw_radar, ego_v, 0.0)
        filt_radar = filter_4d_radar_clutter(comp_radar, bev_cfg, min_snr_db=5.0)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt_radar, bev_cfg)

        # 3. Neural 4D Radar + Vision Fusion Perception
        with torch.no_grad():
            out = model(
                image=torch.from_numpy(np.transpose(deg.image, (2, 0, 1)))[None].to(device),
                image_quality=torch.from_numpy(compute_image_quality_cues(deg.image))[None].to(device),
                radar_bev=torch.from_numpy(radar_bev)[None].to(device),
                radar_pts=torch.from_numpy(radar_pts)[None].to(device),
                radar_idx=torch.from_numpy(radar_idx)[None].to(device),
            )
        road_probs = torch.softmax(out["road_logits"][0], dim=0).cpu().numpy()
        q_vis = out["q_vis"][0, 0].cpu().numpy()
        alpha_vis = float(out["alpha_vis"].mean().item())
        alpha_rad = float(out["alpha_rad"].mean().item())
        dets = decode_bev_obstacles(out, bev_cfg, score_thresh=0.35)[0]

        # 4. Plan local motion & compute platform actuation
        # For vision_only baseline comparison, disable independent raw radar shield to isolate perception
        shield_pts = filt_radar if model.fusion_mode != "vision_only" else np.zeros((0, 6), dtype=np.float32)
        ctrl = plan_local_motion(
            road_probs=road_probs,
            obstacles=dets,
            q_vis_map=q_vis,
            raw_radar_pts=shield_pts,
            bev_cfg=bev_cfg,
            intent=intent,
            goal_ego_xy=(max(0.6, min(15.2, gx_e)), max(-7.2, min(7.2, gy_e))),
        )
        act = controller.compute(ctrl)
        gait_counts[act.gait_mode] = gait_counts.get(act.gait_mode, 0) + 1

        # Compute true clearance to obstacles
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
                "yaw": round(ryaw, 3),
                "v": round(act.linear_x, 3),
                "omega": round(act.angular_z, 3),
                "gait": act.gait_mode,
                "alpha_vis": round(alpha_vis, 3),
                "alpha_rad": round(alpha_rad, 3),
                "min_obs_dist": round(max(0.0, min_obs_dist), 3),
                "dist_to_goal": round(dist_to_goal, 3),
            }
        )

        if dist_to_goal < 0.80:
            reached_goal = True
            break

        # 5. Step robot & moving obstacles kinematics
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

    return {
        "command": command_text,
        "parsed_intent": intent.to_dict(),
        "model_mode": model.fusion_mode,
        "condition": f"{condition} (sev={severity:.2f})",
        "reached_goal": reached_goal,
        "steps": len(trajectory),
        "final_dist_to_goal_m": trajectory[-1]["dist_to_goal"],
        "collision_steps": collisions,
        "min_clearance_m": min(s["min_obs_dist"] for s in trajectory),
        "mean_alpha_vis": float(np.mean([s["alpha_vis"] for s in trajectory])),
        "mean_alpha_rad": float(np.mean([s["alpha_rad"] for s in trajectory])),
        "gait_counts": gait_counts,
        "trajectory": trajectory,
        "final_obstacles": live_scene.obstacles,
    }


def main() -> None:
    cfg_path = PROJECT_ROOT / "configs" / "default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])
    sim = RoadSceneSimulator(bev_cfg, cam_cfg)

    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    fig_dir = PROJECT_ROOT / "outputs" / "figures"

    # Load trained QAG-Fusion & Vision-Only models
    qag_model = Radar4DVisionBEVNet(
        bev_cfg, cam_cfg, fusion_mode="adaptive_gated", feat_dim=int(cfg["model"]["feat_dim"]), height_anchors=height_anchors
    )
    qag_model.load_state_dict(torch.load(ckpt_dir / "adaptive_gated.pt", map_location="cpu"))
    qag_model.eval()

    vis_model = Radar4DVisionBEVNet(
        bev_cfg, cam_cfg, fusion_mode="vision_only", feat_dim=int(cfg["model"]["feat_dim"]), height_anchors=height_anchors
    )
    vis_model.load_state_dict(torch.load(ckpt_dir / "vision_only.pt", map_location="cpu"))
    vis_model.eval()

    # Construct a challenging adverse-weather course with obstacles, puddle, gravel & pothole
    course_1 = SceneState(
        obstacles=[
            ObstacleGT(cls_id=0, x=3.8, y=0.1, z_base=0.0, length=1.1, width=1.1, height=0.9),
            ObstacleGT(cls_id=1, x=7.4, y=-1.3, z_base=0.0, length=0.7, width=0.7, height=1.7, vx=0.0, vy=0.45),
            ObstacleGT(cls_id=2, x=9.5, y=1.8, z_base=0.0, length=1.7, width=1.3, height=1.3),
            ObstacleGT(cls_id=0, x=11.0, y=-2.8, z_base=0.0, length=1.0, width=1.0, height=0.85),
        ],
        road_patches=[
            RoadPatchGT(cls_id=1, x=5.5, y=2.0, rx=1.7, ry=1.5),   # wet puddle on left
            RoadPatchGT(cls_id=2, x=6.2, y=-2.6, rx=1.8, ry=1.5),  # gravel zone on right
            RoadPatchGT(cls_id=3, x=8.5, y=-0.2, rx=1.0, ry=1.0),  # pothole near center
        ],
    )
    world_road_1 = sim.build_bev_targets(course_1)["road_mask"]

    cmd_1 = "机器狗前方浓雾暗光，绕过障碍物和积水，靠右边慢速前进12.5米"
    print(f"\n[Demo 1] Command: {cmd_1}")
    res_qag_1 = run_closed_loop_episode(
        qag_model, sim, bev_cfg, course_1, cmd_1, condition="extreme_fog_night", severity=0.95, seed=202
    )
    res_vis_1 = run_closed_loop_episode(
        vis_model, sim, bev_cfg, course_1, cmd_1, condition="extreme_fog_night", severity=0.95, seed=202
    )

    print(
        f"  QAG-Fusion  -> reached={res_qag_1['reached_goal']} | steps={res_qag_1['steps']} | "
        f"collisions={res_qag_1['collision_steps']} | min_clear={res_qag_1['min_clearance_m']:.2f}m | "
        f"alpha_vis={res_qag_1['mean_alpha_vis']:.2f} -> alpha_rad={res_qag_1['mean_alpha_rad']:.2f} | "
        f"gaits={res_qag_1['gait_counts']}"
    )
    print(
        f"  Vision-Only -> reached={res_vis_1['reached_goal']} | steps={res_vis_1['steps']} | "
        f"collisions={res_vis_1['collision_steps']} | min_clear={res_vis_1['min_clearance_m']:.2f}m"
    )

    plot_nl_navigation_rollout(
        world_road_map=world_road_1,
        bev_cfg=bev_cfg,
        obstacles=course_1.obstacles,
        trajectory=res_qag_1["trajectory"],
        goal_xy=(res_qag_1["parsed_intent"]["goal_x"], res_qag_1["parsed_intent"]["goal_y"]),
        command_text="Quadruped | Extreme Fog+Night | Go fwd 12.5m, keep right, slow, avoid obs/water",
        condition_label="Extreme Fog + Night, QAG-Fusion",
        save_path=fig_dir / "nl_nav_quadruped_fog_night.png",
    )

    # Scenario 2: Wheeled Car under Strong Headlight Glare
    cmd_2 = "小车向前走11.5米左偏2米，避开障碍物和坑洼"
    print(f"\n[Demo 2] Command: {cmd_2}")
    res_qag_2 = run_closed_loop_episode(
        qag_model, sim, bev_cfg, course_1, cmd_2, condition="glare", severity=0.92, seed=303
    )
    print(
        f"  QAG-Fusion  -> reached={res_qag_2['reached_goal']} | steps={res_qag_2['steps']} | "
        f"collisions={res_qag_2['collision_steps']} | min_clear={res_qag_2['min_clearance_m']:.2f}m | "
        f"alpha_vis={res_qag_2['mean_alpha_vis']:.2f} -> alpha_rad={res_qag_2['mean_alpha_rad']:.2f}"
    )

    plot_nl_navigation_rollout(
        world_road_map=world_road_1,
        bev_cfg=bev_cfg,
        obstacles=course_1.obstacles,
        trajectory=res_qag_2["trajectory"],
        goal_xy=(res_qag_2["parsed_intent"]["goal_x"], res_qag_2["parsed_intent"]["goal_y"]),
        command_text="Wheeled Car | Strong Glare | Go fwd 11.5m, left 2m, avoid obstacles & potholes",
        condition_label="Strong Glare, QAG-Fusion",
        save_path=fig_dir / "nl_nav_car_glare.png",
    )

    summary = {
        "demo1_quadruped_fog_night_qag": {k: v for k, v in res_qag_1.items() if k not in ("trajectory", "final_obstacles")},
        "demo1_quadruped_fog_night_vision_only": {k: v for k, v in res_vis_1.items() if k not in ("trajectory", "final_obstacles")},
        "demo2_car_glare_qag": {k: v for k, v in res_qag_2.items() if k not in ("trajectory", "final_obstacles")},
    }
    with open(PROJECT_ROOT / "outputs" / "nl_nav_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nClosed-loop navigation plots & summary saved to outputs/.")


if __name__ == "__main__":
    main()
