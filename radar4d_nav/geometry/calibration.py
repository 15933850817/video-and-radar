"""Geometric calibration, IMU gravity-aligned stabilization, and Ego/Radar <-> Camera <-> BEV transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


def imu_body_to_level_rotation(pitch_rad: float, roll_rad: float) -> np.ndarray:
    """3x3 rotation matrix R_{B->L} transforming vectors from tilted robot Body frame {B}
    to gravity-aligned virtual Level frame {L} (ISO: X fwd, Y left, Z up).

    Positive pitch_rad = nose pitched downward; positive roll_rad = right side down.
    """
    cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
    cr, sr = float(np.cos(roll_rad)), float(np.sin(roll_rad))

    R_y = np.array(
        [
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ],
        dtype=np.float32,
    )
    R_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cr, -sr],
            [0.0, sr, cr],
        ],
        dtype=np.float32,
    )
    return (R_y @ R_x).astype(np.float32)


@dataclass
class BEVGridConfig:
    """Bird's-Eye-View (BEV) spatial grid specification in gravity-aligned Level frame (X fwd, Y left, Z up)."""

    x_min: float = 0.0
    x_max: float = 16.0
    y_min: float = -8.0
    y_max: float = 8.0
    z_min: float = -0.6
    z_max: float = 2.2
    grid_h: int = 32  # Along X (forward)
    grid_w: int = 32  # Along Y (lateral)

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.grid_h

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.grid_w

    def world_to_bev(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert level-frame (x, y) meters to continuous BEV indices (ix, iy)."""
        ix = (x - self.x_min) / self.dx
        iy = (y - self.y_min) / self.dy
        return ix, iy

    def bev_to_world(self, ix: np.ndarray, iy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert BEV grid indices (ix, iy) to cell-center level coordinates (x, y) in meters."""
        x = self.x_min + (ix + 0.5) * self.dx
        y = self.y_min + (iy + 0.5) * self.dy
        return x, y

    def make_bev_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (X_grid, Y_grid) arrays of shape (grid_h, grid_w) in meters."""
        ix = np.arange(self.grid_h, dtype=np.float32)
        iy = np.arange(self.grid_w, dtype=np.float32)
        gx, gy = np.meshgrid(ix, iy, indexing="ij")
        return self.bev_to_world(gx, gy)


@dataclass
class CameraCalibration:
    """Pinhole camera intrinsics and Ego/Body -> Camera Optical extrinsics (with optional IMU tilt)."""

    img_h: int = 64
    img_w: int = 128
    fx: float = 92.0
    fy: float = 92.0
    cx: float = 64.0
    cy: float = 30.0
    # Camera mounting offset in nominal Ego/Level frame (meters)
    tx: float = 0.12
    ty: float = 0.0
    tz: float = 0.35
    pitch_deg: float = 6.0  # Nominal downward mount tilt

    @property
    def K(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    @property
    def T_ego_to_cam(self) -> np.ndarray:
        """Nominal 4x4 homogeneous transform from Level/Body to Camera Optical (pitch=0, roll=0)."""
        return self.get_T_level_to_cam(gait_pitch_rad=0.0, gait_roll_rad=0.0)

    def get_T_level_to_cam(
        self, gait_pitch_rad: float = 0.0, gait_roll_rad: float = 0.0
    ) -> np.ndarray:
        """Instantaneous 4x4 transform from gravity-aligned Level frame {L} to Camera Optical {C},
        accounting for walking-robot body oscillation (gait_pitch_rad, gait_roll_rad).

        A point p_L in Level frame transforms to tilted Body frame via R_{L->B} = R_{B->L}^T
        pivoted around body torso height (0, 0, tz).
        """
        R_align = np.array(
            [
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        theta = np.deg2rad(self.pitch_deg)
        c, s = float(np.cos(theta)), float(np.sin(theta))
        R_mount = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, c, s],
                [0.0, -s, c],
            ],
            dtype=np.float32,
        )
        R_body_to_cam = R_mount @ R_align

        R_b2l = imu_body_to_level_rotation(gait_pitch_rad, gait_roll_rad)
        R_l2b = R_b2l.T

        # Pivot body rotation around torso mount center (0, 0, tz)
        pivot = np.array([0.0, 0.0, self.tz], dtype=np.float32)
        cam_offset_body = np.array([self.tx, self.ty, 0.0], dtype=np.float32)
        # p_body = R_l2b @ (p_L - pivot) + pivot
        # p_cam  = R_body_to_cam @ (p_body - (pivot + cam_offset_body))
        #        = R_body_to_cam @ (R_l2b @ (p_L - pivot) - cam_offset_body)
        R_total = R_body_to_cam @ R_l2b
        t_total = -R_total @ pivot - R_body_to_cam @ cam_offset_body

        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_total
        T[:3, 3] = t_total
        return T

    def project_ego_to_image(
        self,
        points_ego: np.ndarray,
        gait_pitch_rad: float = 0.0,
        gait_roll_rad: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D points (..., 3) in gravity-aligned Level frame to pixel (u, v) and depth z_c."""
        pts = np.asarray(points_ego, dtype=np.float32)
        orig_shape = pts.shape[:-1]
        pts_flat = pts.reshape(-1, 3)

        T = self.get_T_level_to_cam(gait_pitch_rad=gait_pitch_rad, gait_roll_rad=gait_roll_rad)
        pts_cam = pts_flat @ T[:3, :3].T + T[:3, 3]
        z_c = pts_cam[:, 2]
        z_safe = np.where(np.abs(z_c) < 1e-4, 1e-4, z_c)
        u = self.fx * (pts_cam[:, 0] / z_safe) + self.cx
        v = self.fy * (pts_cam[:, 1] / z_safe) + self.cy

        return (
            u.reshape(orig_shape),
            v.reshape(orig_shape),
            z_c.reshape(orig_shape),
        )

    def build_bev_projection_grid(
        self,
        bev_cfg: BEVGridConfig,
        height_anchors: Tuple[float, ...] = (0.0, 0.35, 0.75, 1.25),
        gait_pitch_rad: float = 0.0,
        gait_roll_rad: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute normalized image sampling grids for lifting image features to gravity-aligned BEV."""
        X_grid, Y_grid = bev_cfg.make_bev_mesh()
        K_num = len(height_anchors)
        sample_grid = np.zeros((K_num, bev_cfg.grid_h, bev_cfg.grid_w, 2), dtype=np.float32)
        valid_mask = np.zeros((K_num, bev_cfg.grid_h, bev_cfg.grid_w), dtype=np.float32)

        for k, z_val in enumerate(height_anchors):
            Z_grid = np.full_like(X_grid, float(z_val))
            pts = np.stack([X_grid, Y_grid, Z_grid], axis=-1)
            u, v, z_c = self.project_ego_to_image(
                pts, gait_pitch_rad=gait_pitch_rad, gait_roll_rad=gait_roll_rad
            )

            valid = (
                (z_c > 0.25)
                & (u >= 0.0)
                & (u <= self.img_w - 1.0)
                & (v >= 0.0)
                & (v <= self.img_h - 1.0)
            )
            u_norm = 2.0 * (u / max(self.img_w - 1.0, 1.0)) - 1.0
            v_norm = 2.0 * (v / max(self.img_h - 1.0, 1.0)) - 1.0

            sample_grid[k, :, :, 0] = np.clip(u_norm, -2.0, 2.0)
            sample_grid[k, :, :, 1] = np.clip(v_norm, -2.0, 2.0)
            valid_mask[k] = valid.astype(np.float32)

        return sample_grid, valid_mask
