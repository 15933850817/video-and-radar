"""4D mmWave Radar point cloud preprocessing, ego-motion Doppler compensation, and BEV pillar encoding."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from radar4d_nav.geometry.calibration import BEVGridConfig, imu_body_to_level_rotation

# 4D Radar raw point schema: [x, y, z, v_r, rcs, snr] (plus optional dt after multi-frame accum)
RADAR_BEV_CHANNELS = 12


def stabilize_4d_radar_with_imu(
    points_body: np.ndarray,
    gait_pitch_rad: float = 0.0,
    gait_roll_rad: float = 0.0,
    sensor_mount_z: float = 0.35,
) -> np.ndarray:
    """Transform body-frame 4D radar points into gravity-aligned Level frame using IMU pitch/roll.

    Walking robots experience +-5..12 deg periodic pitch/roll oscillations during trotting/stepping.
    Without IMU stabilization, flat ground smears vertically into false obstacles or hides negative-z potholes.
    """
    pts = np.asarray(points_body, dtype=np.float32).copy()
    if pts.shape[0] == 0 or (abs(gait_pitch_rad) < 1e-6 and abs(gait_roll_rad) < 1e-6):
        return pts

    R_b2l = imu_body_to_level_rotation(gait_pitch_rad, gait_roll_rad)
    pivot = np.array([0.0, 0.0, sensor_mount_z], dtype=np.float32)
    xyz_shifted = pts[:, :3] - pivot
    pts[:, :3] = xyz_shifted @ R_b2l.T + pivot
    return pts


def compensate_ego_doppler(
    points: np.ndarray,
    ego_vx: float = 0.0,
    ego_vy: float = 0.0,
) -> np.ndarray:
    """Compensate radial Doppler velocity for ego-robot translation.

    Raw radar measures v_r = (v_target - v_ego) . u_hat.
    Compensated radial velocity: v_comp = v_r + v_ego . u_hat.
    Static obstacles then have v_comp ~= 0, while moving pedestrians/vehicles stand out.
    """
    pts = np.asarray(points, dtype=np.float32).copy()
    if pts.shape[0] == 0:
        return pts
    r = np.linalg.norm(pts[:, :3], axis=1)
    r_safe = np.maximum(r, 1e-3)
    ux = pts[:, 0] / r_safe
    uy = pts[:, 1] / r_safe
    ego_radial = ego_vx * ux + ego_vy * uy
    pts[:, 3] = pts[:, 3] + ego_radial
    return pts


def filter_4d_radar_clutter(
    points: np.ndarray,
    bev_cfg: BEVGridConfig,
    min_snr_db: float = 5.0,
    min_z: float = -0.5,
    max_z: float = 2.0,
) -> np.ndarray:
    """Filter low-SNR multipath ghosts, non-finite values, and out-of-ROI / overhanging points."""
    if points.shape[0] == 0:
        return np.zeros((0, points.shape[1]), dtype=np.float32)

    finite = np.isfinite(points[:, :6]).all(axis=1)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    snr = points[:, 5]
    mask = (
        finite
        & (x >= bev_cfg.x_min)
        & (x < bev_cfg.x_max)
        & (y >= bev_cfg.y_min)
        & (y < bev_cfg.y_max)
        & (z >= min_z)
        & (z <= max_z)
        & (snr >= min_snr_db)
    )
    return points[mask].astype(np.float32)


def accumulate_multiframe_radar(
    frames: List[Tuple[np.ndarray, Tuple[float, float, float], float]],
) -> np.ndarray:
    """Accumulate multiple consecutive 4D radar scans into current ego frame.

    Args:
        frames: List of (points_Nx6, rel_pose_dx_dy_dyaw_to_current, dt_seconds).
    Returns:
        (M, 7) array with [x, y, z, v_r, rcs, snr, dt].
    """
    accum = []
    for pts, (dx, dy, dyaw), dt in frames:
        if pts.shape[0] == 0:
            continue
        c, s = float(np.cos(dyaw)), float(np.sin(dyaw))
        x_new = c * pts[:, 0] - s * pts[:, 1] + dx
        y_new = s * pts[:, 0] + c * pts[:, 1] + dy
        warped = np.column_stack(
            [
                x_new,
                y_new,
                pts[:, 2],
                pts[:, 3],
                pts[:, 4],
                pts[:, 5],
                np.full((pts.shape[0],), float(dt), dtype=np.float32),
            ]
        )
        accum.append(warped)
    if not accum:
        return np.zeros((0, 7), dtype=np.float32)
    return np.concatenate(accum, axis=0).astype(np.float32)


def voxelize_4d_radar_to_bev(
    points: np.ndarray,
    bev_cfg: BEVGridConfig,
    max_points: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 4D radar points into dense BEV statistical pillar features + padded point tensor.

    Returns:
        bev_stats: (12, H, W) float32 dense 4D radar BEV tensor:
          0: occupancy (0 or 1)
          1: log(1 + count) / 3.0
          2: mean z (normalized by 2.0)
          3: max z (normalized by 2.0)
          4: min z (normalized by 2.0) -- crucial for potholes/curbs!
          5: std z (elevation spread -- distinguishes standing objects from flat ground)
          6: mean v_r (normalized by 5.0)
          7: max |v_r| (normalized by 5.0) -- dynamic obstacle indicator
          8: mean rcs (normalized: (rcs + 20) / 50)
          9: max rcs (normalized)
         10: mean snr (normalized by 35.0)
         11: max snr (normalized by 35.0)
        padded_points: (max_points, 9) float32 for PointPillars PFN:
          [x_norm, y_norm, z_norm, vr_norm, rcs_norm, snr_norm, dx_cell, dy_cell, valid_flag]
        point_bev_indices: (max_points, 2) int64 BEV cell indices (ix, iy)
    """
    H, W = bev_cfg.grid_h, bev_cfg.grid_w
    bev_stats = np.zeros((RADAR_BEV_CHANNELS, H, W), dtype=np.float32)
    padded_points = np.zeros((max_points, 9), dtype=np.float32)
    point_bev_indices = np.zeros((max_points, 2), dtype=np.int64)

    if points.shape[0] == 0:
        return bev_stats, padded_points, point_bev_indices

    finite = np.isfinite(points[:, :6]).all(axis=1)
    if not np.all(finite):
        points = points[finite]
        if points.shape[0] == 0:
            return bev_stats, padded_points, point_bev_indices

    ix_f, iy_f = bev_cfg.world_to_bev(points[:, 0], points[:, 1])
    ix = np.floor(ix_f).astype(np.int64)
    iy = np.floor(iy_f).astype(np.int64)

    in_bounds = (ix >= 0) & (ix < H) & (iy >= 0) & (iy < W)
    pts = points[in_bounds]
    ix = ix[in_bounds]
    iy = iy[in_bounds]

    if pts.shape[0] == 0:
        return bev_stats, padded_points, point_bev_indices

    # Vectorized accumulation per BEV cell
    flat_idx = ix * W + iy
    num_cells = H * W

    counts = np.bincount(flat_idx, minlength=num_cells).astype(np.float32)
    occ = (counts > 0).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)

    z = pts[:, 2]
    vr = pts[:, 3]
    rcs = pts[:, 4]
    snr = pts[:, 5]

    z_sum = np.bincount(flat_idx, weights=z, minlength=num_cells)
    z_sq_sum = np.bincount(flat_idx, weights=z * z, minlength=num_cells)
    z_mean = z_sum / safe_counts
    z_var = np.maximum(z_sq_sum / safe_counts - z_mean * z_mean, 0.0)
    z_std = np.sqrt(z_var) * occ

    z_max = np.full(num_cells, -10.0, dtype=np.float32)
    z_min = np.full(num_cells, 10.0, dtype=np.float32)
    np.maximum.at(z_max, flat_idx, z)
    np.minimum.at(z_min, flat_idx, z)
    z_max = np.where(counts > 0, z_max, 0.0)
    z_min = np.where(counts > 0, z_min, 0.0)

    vr_mean = np.bincount(flat_idx, weights=vr, minlength=num_cells) / safe_counts
    vr_abs_max = np.zeros(num_cells, dtype=np.float32)
    np.maximum.at(vr_abs_max, flat_idx, np.abs(vr))

    rcs_mean = np.bincount(flat_idx, weights=rcs, minlength=num_cells) / safe_counts
    rcs_max = np.full(num_cells, -40.0, dtype=np.float32)
    np.maximum.at(rcs_max, flat_idx, rcs)
    rcs_max = np.where(counts > 0, rcs_max, 0.0)

    snr_mean = np.bincount(flat_idx, weights=snr, minlength=num_cells) / safe_counts
    snr_max = np.zeros(num_cells, dtype=np.float32)
    np.maximum.at(snr_max, flat_idx, snr)

    bev_stats[0] = occ.reshape(H, W)
    bev_stats[1] = (np.log1p(counts) / 3.0).reshape(H, W)
    bev_stats[2] = (z_mean / 2.0).reshape(H, W)
    bev_stats[3] = (z_max / 2.0).reshape(H, W)
    bev_stats[4] = (z_min / 2.0).reshape(H, W)
    bev_stats[5] = np.clip(z_std, 0.0, 1.5).reshape(H, W)
    bev_stats[6] = np.clip(vr_mean / 5.0, -2.0, 2.0).reshape(H, W)
    bev_stats[7] = np.clip(vr_abs_max / 5.0, 0.0, 2.0).reshape(H, W)
    bev_stats[8] = (np.clip((rcs_mean + 20.0) / 50.0, 0.0, 1.5) * occ).reshape(H, W)
    bev_stats[9] = (np.clip((rcs_max + 20.0) / 50.0, 0.0, 1.5) * occ).reshape(H, W)
    bev_stats[10] = (np.clip(snr_mean / 35.0, 0.0, 1.5) * occ).reshape(H, W)
    bev_stats[11] = (np.clip(snr_max / 35.0, 0.0, 1.5) * occ).reshape(H, W)

    # Sort by SNR descending so high-confidence points are kept if truncated to max_points
    if pts.shape[0] > max_points:
        order = np.argsort(-pts[:, 5])[:max_points]
        pts = pts[order]
        ix = ix[order]
        iy = iy[order]

    n = pts.shape[0]
    cx, cy = bev_cfg.bev_to_world(ix.astype(np.float32), iy.astype(np.float32))

    padded_points[:n, 0] = (pts[:, 0] - bev_cfg.x_min) / max(bev_cfg.x_max - bev_cfg.x_min, 1e-3)
    padded_points[:n, 1] = pts[:, 1] / max(abs(bev_cfg.y_max), 1e-3)
    padded_points[:n, 2] = pts[:, 2] / 2.0
    padded_points[:n, 3] = np.clip(pts[:, 3] / 5.0, -2.0, 2.0)
    padded_points[:n, 4] = np.clip((pts[:, 4] + 20.0) / 50.0, 0.0, 1.5)
    padded_points[:n, 5] = np.clip(pts[:, 5] / 35.0, 0.0, 1.5)
    padded_points[:n, 6] = (pts[:, 0] - cx) / bev_cfg.dx
    padded_points[:n, 7] = (pts[:, 1] - cy) / bev_cfg.dy
    padded_points[:n, 8] = 1.0

    point_bev_indices[:n, 0] = ix
    point_bev_indices[:n, 1] = iy

    return bev_stats, padded_points, point_bev_indices
