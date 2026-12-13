#!/usr/bin/env python3
"""Closed-loop Wheeled Car (UGV) demo using trained QAG-Fusion++ under Extreme Fog + Night
with rough-road chassis bumps and aggressive NL speed command safety override.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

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
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.data.synthetic_env import ObstacleGT, RoadPatchGT, RoadSceneSimulator, SceneState
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.planning.controller import DifferentialCarController
from radar4d_nav.planning.nl_parser import NaturalLanguageCommandParser
from radar4d_nav.planning.planner import plan_local_motion
from radar4d_nav.visualization.visualizer import plot_nl_navigation_rollout
from scripts.run_nl_navigation_demo import transform_scene_to_ego


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])
    sim = RoadSceneSimulator(bev_cfg, cam_cfg)

    model = Radar4DVisionBEVNet(
        bev_cfg, cam_cfg, fusion_mode="qag_fusion_pp", feat_dim=int(cfg["model"]["feat_dim"]), height_anchors=height_anchors
    )
    model.load_state_dict(
        torch.load(PROJECT_ROOT / "outputs" / "checkpoints" / "qag_fusion_pp.pt", map_location="cpu", weights_only=True)
    )
    model.eval()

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

    cmd_text = "小车快速往前走12.5米，靠右边绕过障碍物和积水"
    intent = NaturalLanguageCommandParser(default_robot="car").parse(cmd_text, use_llm_if_available=False)
    controller = DifferentialCarController()

    rng = np.random.default_rng(505)
    rx, ry, ryaw, ego_v = 0.5, 0.0, 0.0, 0.0
    goal_world = (intent.goal_x, intent.goal_y)
    live_scene = SceneState(
        obstacles=[ObstacleGT(**o.__dict__) for o in course.obstacles],
        road_patches=list(course.road_patches),
    )

    dt = 0.25
    trajectory = []
    collisions = 0
    override_steps = 0
    mode_counts: dict[str, int] = {}
    reached = False

    for step in range(135):
        ego_scene = transform_scene_to_ego(live_scene, rx, ry, ryaw, ego_v)
        # Simulate small UGV rough-road chassis pitch/roll bumps (±5 deg pitch, ±3.5 deg roll)
        ego_scene.gait_pitch_rad = float(np.deg2rad(5.0 * np.sin(step * 0.8)))
        ego_scene.gait_roll_rad = float(np.deg2rad(3.5 * np.cos(step * 0.8)))

        c, s = float(np.cos(-ryaw)), float(np.sin(-ryaw))
        gx_e = c * (goal_world[0] - rx) - s * (goal_world[1] - ry)
        gy_e = s * (goal_world[0] - rx) + c * (goal_world[1] - ry)
        dist_to_goal = float(np.hypot(gx_e, gy_e))

        clean_rgb, depth = sim.render_rgb_and_depth(ego_scene, rng)
        deg = apply_visual_degradation(clean_rgb, depth, "extreme_fog_night", 0.95, rng)
        raw_radar_body = sim.simulate_4d_radar(ego_scene, rng)

        stab_radar = stabilize_4d_radar_with_imu(
            raw_radar_body, ego_scene.gait_pitch_rad, ego_scene.gait_roll_rad, cam_cfg.tz
        )
        comp_radar = compensate_ego_doppler(stab_radar, ego_v, 0.0)
        filt_radar = filter_4d_radar_clutter(comp_radar, bev_cfg, min_snr_db=5.0)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt_radar, bev_cfg)
        sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
            bev_cfg, height_anchors, ego_scene.gait_pitch_rad, ego_scene.gait_roll_rad
        )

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
        mode_counts[act.gait_mode] = mode_counts.get(act.gait_mode, 0) + 1

        min_obs_dist = min(
            (float(np.hypot(rx - o.x, ry - o.y) - 0.5 * max(o.length, o.width)) for o in live_scene.obstacles),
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
            }
        )
        if dist_to_goal < 0.80:
            reached = True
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

    fig_path = PROJECT_ROOT / "outputs" / "figures" / "qag_pp_car_override.png"
    plot_nl_navigation_rollout(
        world_road_map=world_road,
        bev_cfg=bev_cfg,
        obstacles=course.obstacles,
        trajectory=trajectory,
        goal_xy=goal_world,
        command_text="Wheeled Car (UGV) | Extreme Fog+Night | FAST 12.5m (Auto Safety-Overridden -> SLIP_SAFE_CAUTIOUS)",
        condition_label="QAG-Fusion++ + IMU Chassis Stab + Uncertainty Override",
        save_path=fig_path,
    )
    summary = {
        "command": cmd_text,
        "requested_speed_mps": intent.max_speed,
        "executed_max_speed_mps": max(s["v"] for s in trajectory),
        "reached_goal": reached,
        "steps": len(trajectory),
        "collisions": collisions,
        "min_clearance_m": min(s["min_obs_dist"] for s in trajectory),
        "uncertainty_override_steps": override_steps,
        "drive_modes": mode_counts,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (PROJECT_ROOT / "outputs" / "car_qag_pp_demo.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
