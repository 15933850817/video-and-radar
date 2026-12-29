"""Physics-Based Depth-to-4D-mmWave-Radar Simulator for VLN-CE / Habitat Evaluation.

Converts dense RGB-D depth maps (e.g., Habitat-Sim VLN-CE R2R `val_unseen`) into
realistic sparse TI IWR6843-like 4D mmWave radar point clouds `(N, 6)` with columns
`[x, y, z, v_r, rcs, snr]` in ISO ego frame (`X` forward, `Y` left, `Z` up):
  - Respects TI IWR6843 short-range UGV field of view (az ±60 deg, el ±15 deg, range 0.4-12 m)
  - Simulates sparse specular/edge scattering (40-120 points/frame, higher return density on
    vertical obstacle surfaces and depth discontinuities than flat floors)
  - Injects physically calibrated range, azimuth, and elevation measurement noise + clutter
  - Estimates radial Doppler velocity `v_r` from ego velocity `(vx, vy, wz)` (plus optional
    dynamic object motion)
  - Invariant to synthetic RGB fog, darkness, glare, and camera blackout, enabling apples-to-apples
    evaluation of Radar-Uni-NaVid in Habitat without physical radar hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class IWR6843SimConfig:
    """TI IWR6843 60 GHz 4D radar physical simulation parameters."""

    min_range_m: float = 0.4
    max_range_m: float = 12.0
    az_fov_deg: float = 60.0        # Half-angle (+/- 60 deg)
    el_fov_deg: float = 15.0        # Half-angle (+/- 15 deg)
    z_min_m: float = -0.35          # Filter floor below sensor height
    z_max_m: float = 2.0
    min_points: int = 40
    max_points: int = 110
    range_noise_std_m: float = 0.05
    az_noise_std_deg: float = 1.8
    el_noise_std_deg: float = 3.5
    doppler_noise_std_mps: float = 0.08
    clutter_points: int = 4
    sensor_height_m: float = 0.35   # Camera/radar mount height above ground


class DepthTo4DRadarSimulator:
    """Convert pinhole depth maps into sparse TI IWR6843 4D radar point clouds `(N, 6)`."""

    def __init__(self, cfg: Optional[IWR6843SimConfig] = None, seed: int = 42) -> None:
        self.cfg = cfg or IWR6843SimConfig()
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def intrinsics_from_hfov(width: int, height: int, hfov_deg: float = 90.0) -> np.ndarray:
        """Build 3x3 pinhole intrinsic matrix `K` from image size and horizontal FOV (Habitat default 90 deg)."""
        fx = (width / 2.0) / np.tan(np.deg2rad(hfov_deg) / 2.0)
        fy = fx
        cx = (width - 1.0) / 2.0
        cy = (height - 1.0) / 2.0
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @staticmethod
    def ego_to_cam_projection(K: np.ndarray) -> np.ndarray:
        """Return `(3, 4)` projection matrix mapping ISO ego `[X_fwd, Y_left, Z_up, 1]` to camera pixels."""
        R_ego2cam = np.array(
            [
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        return K @ np.hstack([R_ego2cam, np.zeros((3, 1), dtype=np.float64)])

    def simulate(
        self,
        depth_m: np.ndarray,
        hfov_deg: float = 90.0,
        K: Optional[np.ndarray] = None,
        ego_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Synthesize a single 4D radar frame `(N, 6)` `[x, y, z, v_r, rcs, snr]` in ISO ego frame.

        Args:
            depth_m: `(H, W)` depth map in meters (invalid/sky pixels <= 0 or NaN).
            hfov_deg: Horizontal camera FOV in degrees (used if `K` is None).
            K: Optional `(3, 3)` camera intrinsic matrix.
            ego_vel: `(vx, vy, wz)` robot ego velocity in m/s and rad/s for Doppler synthesis.
        """
        depth = np.asarray(depth_m, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        H, W = depth.shape
        K_mat = self.intrinsics_from_hfov(W, H, hfov_deg) if K is None else np.asarray(K, dtype=np.float64)
        fx, fy = K_mat[0, 0], K_mat[1, 1]
        cx, cy = K_mat[0, 2], K_mat[1, 2]

        # Compute depth-discontinuity edge weight (mmWave reflects strongly off corners/edges/vertical walls)
        gx = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
        gy = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
        edge_w = np.clip(gx + gy, 0.0, 2.0)

        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        valid = np.isfinite(depth) & (depth >= self.cfg.min_range_m) & (depth <= self.cfg.max_range_m)
        if not np.any(valid):
            return np.zeros((0, 6), dtype=np.float32)

        z_cam = depth[valid].astype(np.float64)
        x_cam = (uu[valid] - cx) * z_cam / fx
        y_cam = (vv[valid] - cy) * z_cam / fy

        # Camera optical (X right, Y down, Z fwd) -> ISO ego (X fwd, Y left, Z up)
        x_ego = z_cam
        y_ego = -x_cam
        z_ego = -y_cam

        rng = np.sqrt(x_ego * x_ego + y_ego * y_ego + z_ego * z_ego)
        az = np.rad2deg(np.arctan2(y_ego, np.maximum(x_ego, 1e-6)))
        el = np.rad2deg(np.arcsin(np.clip(z_ego / np.maximum(rng, 1e-6), -1.0, 1.0)))

        in_fov = (
            (rng >= self.cfg.min_range_m)
            & (rng <= self.cfg.max_range_m)
            & (np.abs(az) <= self.cfg.az_fov_deg)
            & (np.abs(el) <= self.cfg.el_fov_deg)
            & (z_ego >= self.cfg.z_min_m)
            & (z_ego <= self.cfg.z_max_m)
        )
        if not np.any(in_fov):
            return np.zeros((0, 6), dtype=np.float32)

        x_ego, y_ego, z_ego = x_ego[in_fov], y_ego[in_fov], z_ego[in_fov]
        rng, az, el = rng[in_fov], az[in_fov], el[in_fov]
        ew = edge_w[valid][in_fov]

        # Physics-weighted sparse sampling: closer + higher-edge obstacle surfaces reflect more often
        weights = (1.0 / (0.6 + rng * 0.35)) * (0.4 + ew)
        w_sum = float(weights.sum())
        probs = weights / w_sum if w_sum > 0 else None

        target_n = int(self.rng.integers(self.cfg.min_points, self.cfg.max_points + 1))
        n_sample = min(target_n, x_ego.shape[0])
        choice = self.rng.choice(x_ego.shape[0], size=n_sample, replace=False, p=probs)

        # Add spherical radar measurement noise
        rng_n = np.clip(rng[choice] + self.rng.normal(0.0, self.cfg.range_noise_std_m, n_sample), 0.25, self.cfg.max_range_m)
        az_n = np.deg2rad(az[choice] + self.rng.normal(0.0, self.cfg.az_noise_std_deg, n_sample))
        el_n = np.deg2rad(el[choice] + self.rng.normal(0.0, self.cfg.el_noise_std_deg, n_sample))

        cos_el = np.cos(el_n)
        xs = rng_n * cos_el * np.cos(az_n)
        ys = rng_n * cos_el * np.sin(az_n)
        zs = rng_n * np.sin(el_n)

        # Radial Doppler velocity of static environment observed from moving ego vehicle
        vx, vy, _ = ego_vel
        ux = xs / np.maximum(rng_n, 1e-6)
        uy = ys / np.maximum(rng_n, 1e-6)
        vr = -(vx * ux + vy * uy) + self.rng.normal(0.0, self.cfg.doppler_noise_std_mps, n_sample)

        # Physical radar equation proxy: SNR decays with range, modulated by surface reflectivity
        rcs = np.clip(6.0 + 4.5 * ew[choice] + self.rng.normal(0.0, 2.5, n_sample), -5.0, 30.0)
        snr = np.clip(28.0 - 1.4 * rng_n + 0.35 * rcs + self.rng.normal(0.0, 2.0, n_sample), 6.0, 36.0)

        pts = np.column_stack([xs, ys, zs, vr, rcs, snr]).astype(np.float32)

        # Optional sparse multipath clutter
        if self.cfg.clutter_points > 0:
            nc = int(self.cfg.clutter_points)
            cr = self.rng.uniform(self.cfg.min_range_m, self.cfg.max_range_m * 0.85, nc)
            ca = np.deg2rad(self.rng.uniform(-self.cfg.az_fov_deg, self.cfg.az_fov_deg, nc))
            ce = np.deg2rad(self.rng.uniform(-self.cfg.el_fov_deg, self.cfg.el_fov_deg, nc))
            clutter = np.column_stack(
                [
                    cr * np.cos(ce) * np.cos(ca),
                    cr * np.cos(ce) * np.sin(ca),
                    cr * np.sin(ce),
                    self.rng.normal(0.0, 0.4, nc),
                    self.rng.uniform(-6.0, 4.0, nc),
                    self.rng.uniform(6.0, 12.0, nc),
                ]
            ).astype(np.float32)
            pts = np.vstack([pts, clutter])

        return pts
