"""BEV Traversability Costmap, A* Global Path Planner, DWA Local Controller, and 4D Radar Safety Shield."""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import maximum_filter

from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.heads import DetectedObstacle
from radar4d_nav.planning.nl_parser import NavigationIntent


@dataclass
class ControlOutput:
    """Planned local velocity command and modality-uncertainty safety metadata."""

    v: float  # forward speed (m/s)
    omega: float  # yaw rate (rad/s)
    emergency_brake: bool
    ahead_road_class: int  # 0: dry, 1: wet, 2: gravel, 3: pothole, 4: obstacle
    path_world: List[Tuple[float, float]]
    costmap: np.ndarray
    wet_blindness_risk: float = 0.0  # 1 - q_vis ahead (radar cannot see specular wet puddles!)
    uncertainty_safety_override: bool = False
    override_reason: str = ""


def build_traversability_costmap(
    road_probs: np.ndarray,
    obstacles: List[DetectedObstacle],
    q_vis_map: np.ndarray,
    bev_cfg: BEVGridConfig,
    intent: NavigationIntent,
    robot_radius: float = 0.45,
) -> np.ndarray:
    """Build a 2D BEV traversability costmap in [0, 100] from fused perception & NL intent.

    Values >= 90 represent lethal/impassable cells.
    """
    H, W = bev_cfg.grid_h, bev_cfg.grid_w
    X_grid, Y_grid = bev_cfg.make_bev_mesh()
    cost = np.ones((H, W), dtype=np.float32)

    # 1. Road condition costs from fused 5-class segmentation probabilities
    p_wet = road_probs[1]
    p_gravel = road_probs[2]
    p_pothole = road_probs[3]
    p_obs_seg = road_probs[4]

    if intent.avoid_wet:
        cost += 22.0 * p_wet
    else:
        cost += 4.0 * p_wet

    if intent.avoid_gravel:
        cost += 25.0 * p_gravel
    else:
        # Quadruped handles gravel better than a small wheeled car
        gravel_w = 6.0 if intent.robot_type == "quadruped" else 16.0
        cost += gravel_w * p_gravel

    if intent.avoid_pothole:
        # Potholes/curbs are dangerous for small wheeled cars / mecanum UGVs, high-cost for quadrupeds
        pothole_w = 88.0 if intent.robot_type in ("car", "mecanum") else 55.0
        cost += pothole_w * p_pothole

    cost += 95.0 * p_obs_seg

    # 2. Explicit obstacle footprints + dynamic velocity projection + adaptive safety margin
    mean_vis = float(np.mean(q_vis_map))
    # Expand safety margin slightly when visual reliability is low (operating primarily on 4D radar)
    degraded_margin = 0.25 * (1.0 - np.clip(mean_vis, 0.0, 1.0))

    for obs in obstacles:
        r_obs = 0.5 * max(obs.length, obs.width) + robot_radius + degraded_margin
        # Current position lethal footprint
        d_now = np.hypot(X_grid - obs.x, Y_grid - obs.y)
        cost = np.maximum(cost, np.where(d_now <= r_obs, 100.0, 0.0))
        # Smooth repulsive halo around obstacle
        halo = np.clip((r_obs + 0.9 - d_now) / 0.9, 0.0, 1.0) * 35.0
        cost += halo

        # Project moving obstacles (e.g., pedestrians/carts) 0.5s and 1.0s ahead using 4D Doppler vel
        speed = float(np.hypot(obs.vx, obs.vy))
        if speed > 0.25:
            for dt_pred, weight in [(0.5, 85.0), (1.0, 60.0)]:
                px = obs.x + obs.vx * dt_pred
                py = obs.y + obs.vy * dt_pred
                d_pred = np.hypot(X_grid - px, Y_grid - py)
                cost = np.maximum(cost, np.where(d_pred <= r_obs * 0.95, weight, 0.0))

    # 3. Inflate lethal cells by 1 cell to prevent corner clipping
    lethal = (cost >= 90.0).astype(np.float32)
    inflated = maximum_filter(lethal, size=3)
    cost = np.maximum(cost, inflated * 75.0)

    # 4. Natural-language lateral corridor bias (e.g., "贴着右边走" / "靠左")
    if intent.lateral_bias == "right":
        # Prefer negative Y (right side); penalize left side gently
        cost += np.clip((Y_grid + 1.5) * 2.2, 0.0, 14.0)
    elif intent.lateral_bias == "left":
        # Prefer positive Y (left side); penalize right side gently
        cost += np.clip((-Y_grid + 1.5) * 2.2, 0.0, 14.0)

    # Soft boundary penalty near lateral edges of BEV
    cost += np.where(np.abs(Y_grid) > 6.5, 30.0, 0.0)
    return np.clip(cost, 1.0, 100.0).astype(np.float32)


def astar_plan_bev(
    costmap: np.ndarray,
    bev_cfg: BEVGridConfig,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    lethal_thresh: float = 88.0,
) -> List[Tuple[float, float]]:
    """8-connected A* path planning on BEV traversability costmap."""
    H, W = costmap.shape
    s_ix, s_iy = bev_cfg.world_to_bev(np.array(start_xy[0]), np.array(start_xy[1]))
    g_ix, g_iy = bev_cfg.world_to_bev(np.array(goal_xy[0]), np.array(goal_xy[1]))
    start = (int(np.clip(np.floor(s_ix), 0, H - 1)), int(np.clip(np.floor(s_iy), 0, W - 1)))
    goal = (int(np.clip(np.floor(g_ix), 0, H - 1)), int(np.clip(np.floor(g_iy), 0, W - 1)))

    # If exact goal cell is occupied by obstacle, nudge goal to nearest free cell
    if costmap[goal] >= lethal_thresh:
        free_cells = np.argwhere(costmap < lethal_thresh)
        if len(free_cells) > 0:
            dists = np.hypot(free_cells[:, 0] - goal[0], free_cells[:, 1] - goal[1])
            best = free_cells[int(np.argmin(dists))]
            goal = (int(best[0]), int(best[1]))

    neighbors = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]

    pq: List[Tuple[float, Tuple[int, int]]] = [(0.0, start)]
    g_score = {start: 0.0}
    came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
    visited = set()

    best_node = start
    best_h = float(np.hypot(start[0] - goal[0], start[1] - goal[1]))

    while pq:
        _, curr = heapq.heappop(pq)
        if curr in visited:
            continue
        visited.add(curr)

        h_curr = float(np.hypot(curr[0] - goal[0], curr[1] - goal[1]))
        if h_curr < best_h:
            best_h = h_curr
            best_node = curr

        if curr == goal:
            best_node = goal
            break

        for dx, dy, step_len in neighbors:
            nx, ny = curr[0] + dx, curr[1] + dy
            if not (0 <= nx < H and 0 <= ny < W):
                continue
            cell_cost = float(costmap[nx, ny])
            if cell_cost >= lethal_thresh and (nx, ny) != goal:
                continue
            tentative = g_score[curr] + step_len * (1.0 + cell_cost * 0.12)
            nxt = (nx, ny)
            if tentative < g_score.get(nxt, 1e9):
                g_score[nxt] = tentative
                came_from[nxt] = curr
                f = tentative + float(np.hypot(nx - goal[0], ny - goal[1]))
                heapq.heappush(pq, (f, nxt))

    # Reconstruct path
    path_idx: List[Tuple[int, int]] = []
    node = best_node
    while node in came_from:
        path_idx.append(node)
        node = came_from[node]
    path_idx.append(start)
    path_idx.reverse()

    path_world: List[Tuple[float, float]] = []
    for ix, iy in path_idx:
        wx, wy = bev_cfg.bev_to_world(np.array(ix, dtype=np.float32), np.array(iy, dtype=np.float32))
        path_world.append((float(wx), float(wy)))
    return path_world


def check_radar_emergency_shield(
    raw_radar_pts: np.ndarray,
    stop_dist: float = 1.15,
    corridor_half_width: float = 0.50,
    min_snr_db: float = 12.0,
) -> bool:
    """Independent low-level 4D radar emergency brake shield (bypasses vision completely)."""
    if raw_radar_pts is None or raw_radar_pts.ndim != 2 or raw_radar_pts.shape[0] == 0 or raw_radar_pts.shape[1] < 6:
        return False
    finite = np.isfinite(raw_radar_pts[:, :6]).all(axis=1)
    if not np.any(finite):
        return False
    pts = raw_radar_pts[finite]
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    snr = pts[:, 5]
    hazard = (
        (x > 0.25)
        & (x < stop_dist)
        & (np.abs(y) < corridor_half_width)
        & (z > 0.15)
        & (z < 1.8)
        & (snr >= min_snr_db)
    )
    return int(np.sum(hazard)) >= 3


def _wrap_angle_pi(angle_rad: float) -> float:
    return float((angle_rad + np.pi) % (2.0 * np.pi) - np.pi)


def plan_local_motion(
    road_probs: np.ndarray,
    obstacles: List[DetectedObstacle],
    q_vis_map: np.ndarray,
    raw_radar_pts: np.ndarray,
    bev_cfg: BEVGridConfig,
    intent: NavigationIntent,
    goal_ego_xy: Tuple[float, float],
    robot_radius: float = 0.45,
    emergency_stop_dist: float = 1.15,
) -> ControlOutput:
    """Compute safe local (v, omega) command from fused BEV perception, NL intent, and 4D radar shield."""
    costmap = build_traversability_costmap(
        road_probs, obstacles, q_vis_map, bev_cfg, intent, robot_radius=robot_radius
    )

    # Identify road condition directly ahead of robot (x in [0.8, 2.2]m, |y| < 0.7m)
    X_grid, Y_grid = bev_cfg.make_bev_mesh()
    ahead_mask = (X_grid >= 0.8) & (X_grid <= 2.2) & (np.abs(Y_grid) <= 0.7)
    if np.any(ahead_mask):
        ahead_probs = road_probs[:, ahead_mask].mean(axis=1)
        ahead_q_vis = float(np.mean(q_vis_map[ahead_mask]))
    else:
        ahead_probs = road_probs.mean(axis=(1, 2))
        ahead_q_vis = float(np.mean(q_vis_map))
    ahead_road_class = int(np.argmax(ahead_probs))

    if intent.stop_immediately or float(np.hypot(*goal_ego_xy)) < 0.65:
        return ControlOutput(
            v=0.0,
            omega=0.0,
            emergency_brake=intent.stop_immediately,
            ahead_road_class=ahead_road_class,
            path_world=[(0.5, 0.0)],
            costmap=costmap,
        )

    # Low-level 4D radar emergency shield
    if check_radar_emergency_shield(raw_radar_pts, stop_dist=emergency_stop_dist):
        # Allow in-place turning away from obstacle while halting forward speed
        path = astar_plan_bev(costmap, bev_cfg, (0.5, 0.0), goal_ego_xy)
        turn_dir = 0.6 if (len(path) > 1 and path[min(2, len(path) - 1)][1] >= 0.0) else -0.6
        return ControlOutput(
            v=0.0,
            omega=turn_dir,
            emergency_brake=True,
            ahead_road_class=ahead_road_class,
            path_world=path,
            costmap=costmap,
        )

    path = astar_plan_bev(costmap, bev_cfg, (0.5, 0.0), goal_ego_xy)
    # Pick lookahead waypoint ~1.8m ahead along the A* path
    target_wp = path[-1]
    for wx, wy in path:
        if np.hypot(wx - 0.5, wy) >= 1.8:
            target_wp = (wx, wy)
            break

    # Dynamic Window Approach (DWA) rollout over candidate (v, omega) pairs
    # Innovation 3: Modality-Uncertainty-Coupled Language Safety Override
    # 60/77GHz 4D radar is specularly blind to smooth wet puddles; when vision degrades
    # (ahead q_vis low -> wet_blindness_risk high) and user requested wet-avoidance or fast speed,
    # automatically override aggressive NL speed commands and trigger cautious slip-guard mode!
    wet_blindness_risk = float(np.clip(1.0 - ahead_q_vis, 0.0, 1.0))
    uncertainty_override = False
    override_reason = ""

    max_v = intent.max_speed
    if intent.avoid_wet and wet_blindness_risk > 0.55 and intent.max_speed > 0.72:
        max_v = min(max_v, 0.68)
        uncertainty_override = True
        override_reason = "wet_blindness_low_vis_override"
    elif wet_blindness_risk > 0.65:
        max_v = min(max_v, 0.80)

    if ahead_road_class in (1, 2, 3, 4):  # wet / gravel / pothole / obstacle
        max_v = min(max_v, 0.55 if ahead_road_class == 4 else 0.75)

    v_candidates = np.linspace(0.2, max(0.25, max_v), 5)
    omega_candidates = np.linspace(-1.1, 1.1, 11)

    best_score = -1e9
    best_cmd = (0.0, 0.0)
    H, W = costmap.shape

    for v in v_candidates:
        for om in omega_candidates:
            # Rollout 0.8 seconds in 4 steps
            rx, ry, rth = 0.5, 0.0, 0.0
            traj_cost = 0.0
            collision = False
            for _ in range(4):
                rth += om * 0.2
                rx += v * np.cos(rth) * 0.2
                ry += v * np.sin(rth) * 0.2
                ix, iy = bev_cfg.world_to_bev(np.array(rx), np.array(ry))
                ii, jj = int(np.floor(ix)), int(np.floor(iy))
                if not (0 <= ii < H and 0 <= jj < W):
                    collision = True
                    break
                c_val = float(costmap[ii, jj])
                if c_val >= 88.0:
                    collision = True
                    break
                traj_cost += c_val

            if collision:
                continue

            dist_to_wp = float(np.hypot(rx - target_wp[0], ry - target_wp[1]))
            heading_err = abs(_wrap_angle_pi(float(np.arctan2(target_wp[1] - ry, target_wp[0] - rx)) - rth))
            score = -2.8 * dist_to_wp - 0.6 * heading_err - 0.04 * traj_cost + 0.45 * v
            if score > best_score:
                best_score = score
                best_cmd = (float(v), float(om))

    if best_score < -1e8:
        turn = 0.7 if target_wp[1] >= 0 else -0.7
        best_cmd = (0.0, turn)

    return ControlOutput(
        v=best_cmd[0],
        omega=best_cmd[1],
        emergency_brake=False,
        ahead_road_class=ahead_road_class,
        path_world=path,
        costmap=costmap,
        wet_blindness_risk=wet_blindness_risk,
        uncertainty_safety_override=uncertainty_override,
        override_reason=override_reason,
    )
