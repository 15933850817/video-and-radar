"""Physics-grounded multi-modal 4D mmWave Radar + RGB Camera road environment simulator.

Generates geometrically aligned RGB images (with metric depth buffer), 4D radar point clouds
[x, y, z, v_r, rcs, snr] with realistic sensor noise & multipath clutter, and dense BEV ground truth
for both 3D obstacle detection and 5-class road surface condition segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np

from radar4d_nav.geometry.calibration import (
    BEVGridConfig,
    CameraCalibration,
    imu_body_to_level_rotation,
)

ROAD_CLASSES = {
    0: "dry_drivable",
    1: "wet_water",
    2: "gravel_rough",
    3: "pothole_curb",
    4: "obstacle",
}

OBSTACLE_CLASSES = {
    0: "static_obstacle",
    1: "pedestrian",
    2: "vehicle_cart",
}


@dataclass
class ObstacleGT:
    """Ground-truth 3D obstacle in Ego frame."""

    cls_id: int
    x: float
    y: float
    z_base: float
    length: float  # along X
    width: float  # along Y
    height: float  # along Z
    vx: float = 0.0
    vy: float = 0.0

    @property
    def cls_name(self) -> str:
        return OBSTACLE_CLASSES[self.cls_id]


@dataclass
class RoadPatchGT:
    """Elliptical/rectangular road condition region on the ground plane z=0."""

    cls_id: int  # 1: wet_water, 2: gravel_rough, 3: pothole_curb
    x: float
    y: float
    rx: float
    ry: float


@dataclass
class SceneState:
    """Complete physical state of a scene (can be stepped dynamically in closed-loop sim)."""

    obstacles: List[ObstacleGT] = field(default_factory=list)
    road_patches: List[RoadPatchGT] = field(default_factory=list)
    ego_vx: float = 0.0
    ego_vy: float = 0.0
    gait_pitch_rad: float = 0.0  # Walking-robot instantaneous body pitch oscillation
    gait_roll_rad: float = 0.0   # Walking-robot instantaneous body roll oscillation


class RoadSceneSimulator:
    """Fast vectorized simulator producing paired RGB + Depth + 4D Radar + BEV labels."""

    def __init__(
        self,
        bev_cfg: BEVGridConfig,
        cam_cfg: CameraCalibration,
    ) -> None:
        self.bev_cfg = bev_cfg
        self.cam_cfg = cam_cfg
        self._precompute_cam_rays()

    def _precompute_cam_rays(self) -> None:
        """Precompute pixel ray directions in camera optical frame."""
        H, W = self.cam_cfg.img_h, self.cam_cfg.img_w
        vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
        self._ray_cam = np.stack(
            [
                (uu - self.cam_cfg.cx) / self.cam_cfg.fx,
                (vv - self.cam_cfg.cy) / self.cam_cfg.fy,
                np.ones_like(uu),
            ],
            axis=-1,
        )  # (H, W, 3)

    def _compute_ground_rays(
        self, gait_pitch_rad: float = 0.0, gait_roll_rad: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute pixel-to-ground (z=0) intersection in gravity-aligned Level frame."""
        T = self.cam_cfg.get_T_level_to_cam(
            gait_pitch_rad=gait_pitch_rad, gait_roll_rad=gait_roll_rad
        )
        R_cam_to_level = T[:3, :3].T
        cam_origin_level = -R_cam_to_level @ T[:3, 3]

        ray_level = self._ray_cam @ R_cam_to_level.T
        ray_z = ray_level[:, :, 2]
        hits_ground = ray_z < -1e-4
        s = np.where(
            hits_ground,
            -cam_origin_level[2] / np.where(hits_ground, ray_z, -1.0),
            30.0,
        )
        s = np.clip(s, 0.2, 35.0)

        gx = cam_origin_level[0] + s * ray_level[:, :, 0]
        gy = cam_origin_level[1] + s * ray_level[:, :, 1]
        gdepth = np.where(hits_ground, s, 30.0).astype(np.float32)
        return gx, gy, gdepth, hits_ground

    def sample_random_scene(
        self,
        rng: np.random.Generator,
        enable_gait_oscillation: bool = False,
        max_pitch_deg: float = 7.5,
        max_roll_deg: float = 5.5,
    ) -> SceneState:
        """Generate a diverse random road scene with mixed road surfaces and 3D obstacles."""
        road_patches: List[RoadPatchGT] = []
        # 1 to 2 wet puddles
        for _ in range(int(rng.integers(1, 3))):
            road_patches.append(
                RoadPatchGT(
                    cls_id=1,
                    x=float(rng.uniform(2.5, 13.5)),
                    y=float(rng.uniform(-4.5, 4.5)),
                    rx=float(rng.uniform(1.1, 2.2)),
                    ry=float(rng.uniform(1.1, 2.2)),
                )
            )
        # 1 to 2 gravel rough zones
        for _ in range(int(rng.integers(1, 3))):
            road_patches.append(
                RoadPatchGT(
                    cls_id=2,
                    x=float(rng.uniform(2.0, 14.0)),
                    y=float(rng.uniform(-5.0, 5.0)),
                    rx=float(rng.uniform(1.2, 2.5)),
                    ry=float(rng.uniform(1.2, 2.4)),
                )
            )
        # 1 to 2 potholes / curbs
        for _ in range(int(rng.integers(1, 3))):
            road_patches.append(
                RoadPatchGT(
                    cls_id=3,
                    x=float(rng.uniform(2.2, 13.0)),
                    y=float(rng.uniform(-4.2, 4.2)),
                    rx=float(rng.uniform(0.75, 1.3)),
                    ry=float(rng.uniform(0.75, 1.3)),
                )
            )

        obstacles: List[ObstacleGT] = []
        num_obs = int(rng.integers(3, 7))
        for _ in range(num_obs):
            for _attempt in range(15):
                cls_id = int(rng.choice([0, 1, 2], p=[0.42, 0.36, 0.22]))
                x = float(rng.uniform(2.2, 14.2))
                y = float(rng.uniform(-5.8, 5.8))
                if all(np.hypot(x - o.x, y - o.y) > 2.2 for o in obstacles):
                    if cls_id == 0:  # static box/barrier/rock
                        l = float(rng.uniform(0.8, 1.3))
                        w = float(rng.uniform(0.8, 1.3))
                        h = float(rng.uniform(0.65, 1.15))
                        vx, vy = 0.0, 0.0
                    elif cls_id == 1:  # pedestrian
                        l = float(rng.uniform(0.55, 0.75))
                        w = float(rng.uniform(0.55, 0.75))
                        h = float(rng.uniform(1.50, 1.85))
                        vx = float(rng.uniform(-1.2, 1.2))
                        vy = float(rng.uniform(-1.0, 1.0))
                    else:  # vehicle / mobile cart
                        l = float(rng.uniform(1.4, 2.1))
                        w = float(rng.uniform(1.1, 1.6))
                        h = float(rng.uniform(1.1, 1.55))
                        vx = float(rng.uniform(-2.0, 2.0)) if rng.random() < 0.6 else 0.0
                        vy = float(rng.uniform(-0.5, 0.5)) if vx != 0.0 else 0.0

                    obstacles.append(
                        ObstacleGT(
                            cls_id=cls_id,
                            x=x,
                            y=y,
                            z_base=0.0,
                            length=l,
                            width=w,
                            height=h,
                            vx=vx,
                            vy=vy,
                        )
                    )
                    break

        gait_pitch = (
            float(np.deg2rad(rng.uniform(-max_pitch_deg, max_pitch_deg)))
            if enable_gait_oscillation
            else 0.0
        )
        gait_roll = (
            float(np.deg2rad(rng.uniform(-max_roll_deg, max_roll_deg)))
            if enable_gait_oscillation
            else 0.0
        )

        return SceneState(
            obstacles=obstacles,
            road_patches=road_patches,
            ego_vx=float(rng.uniform(0.0, 1.0)),
            ego_vy=0.0,
            gait_pitch_rad=gait_pitch,
            gait_roll_rad=gait_roll,
        )

    def render_rgb_and_depth(
        self, scene: SceneState, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Render clean RGB image (H, W, 3) in [0, 1] and metric depth map (H, W) under gait pose."""
        H, W = self.cam_cfg.img_h, self.cam_cfg.img_w
        img = np.zeros((H, W, 3), dtype=np.float32)
        gx, gy, gdepth, gmask = self._compute_ground_rays(
            gait_pitch_rad=scene.gait_pitch_rad, gait_roll_rad=scene.gait_roll_rad
        )
        depth = gdepth.copy()

        # Sky gradient
        sky_grad = np.linspace(0.52, 0.76, H, dtype=np.float32)[:, None]
        img[:, :, 0] = sky_grad * 0.85
        img[:, :, 1] = sky_grad * 0.93
        img[:, :, 2] = np.clip(sky_grad * 1.12, 0.0, 1.0)

        # Ground base asphalt with subtle distance shading & lane hints
        dist_shade = np.clip(1.0 - gx / 32.0, 0.45, 1.0)
        asphalt_noise = rng.normal(0.0, 0.018, size=(H, W)).astype(np.float32)

        for c, base in enumerate([0.38, 0.39, 0.41]):
            img[:, :, c] = np.where(gmask, np.clip(base * dist_shade + asphalt_noise, 0.05, 0.95), img[:, :, c])

        # Subtle road border stripes at |y| ~= 5.5m
        lane_mask = gmask & (np.abs(np.abs(gy) - 5.5) < 0.18) & (gx < 18.0)
        img[lane_mask] = np.array([0.82, 0.82, 0.78], dtype=np.float32)

        # Render road condition patches onto ground plane
        for p in scene.road_patches:
            d2 = ((gx - p.x) / p.rx) ** 2 + ((gy - p.y) / p.ry) ** 2
            pmask = gmask & (d2 <= 1.0)
            if not np.any(pmask):
                continue
            if p.cls_id == 1:  # wet_water: reflective bluish puddle sheen
                sheen = np.clip(0.85 - 0.3 * d2, 0.4, 1.0)
                img[pmask, 0] = 0.16 * sheen[pmask]
                img[pmask, 1] = 0.42 * sheen[pmask]
                img[pmask, 2] = 0.68 * sheen[pmask]
            elif p.cls_id == 2:  # gravel_rough: speckled warm brown/tan texture
                speckle = rng.uniform(0.75, 1.20, size=(H, W)).astype(np.float32)
                img[pmask, 0] = np.clip(0.56 * speckle[pmask], 0.0, 1.0)
                img[pmask, 1] = np.clip(0.45 * speckle[pmask], 0.0, 1.0)
                img[pmask, 2] = np.clip(0.31 * speckle[pmask], 0.0, 1.0)
            elif p.cls_id == 3:  # pothole_curb: dark recessed hole with bright rim
                rim = pmask & (d2 > 0.65)
                core = pmask & (d2 <= 0.65)
                img[rim] = np.array([0.48, 0.44, 0.40], dtype=np.float32)
                img[core] = np.array([0.11, 0.10, 0.10], dtype=np.float32)

        # Painter's algorithm: render 3D obstacles back-to-front using exact tilted camera projection
        sorted_obs = sorted(scene.obstacles, key=lambda o: -o.x)
        for obs in sorted_obs:
            hx, hy = obs.length * 0.5, obs.width * 0.5
            corners = np.array(
                [
                    [obs.x + sx * hx, obs.y + sy * hy, obs.z_base + sz * obs.height]
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz in (0.0, 1.0)
                ],
                dtype=np.float32,
            )
            u, v, z_c = self.cam_cfg.project_ego_to_image(
                corners,
                gait_pitch_rad=scene.gait_pitch_rad,
                gait_roll_rad=scene.gait_roll_rad,
            )
            if np.max(z_c) < 0.35:
                continue
            valid_c = z_c > 0.25
            u_min = int(np.floor(np.min(u[valid_c])))
            u_max = int(np.ceil(np.max(u[valid_c])))
            v_min = int(np.floor(np.min(v[valid_c])))
            v_max = int(np.ceil(np.max(v[valid_c])))

            u0, u1 = max(0, u_min), min(W - 1, u_max)
            v0, v1 = max(0, v_min), min(H - 1, v_max)
            if u0 >= u1 or v0 >= v1:
                continue

            obs_depth = float(np.min(z_c[valid_c]))
            # Distinct visual appearance per obstacle class
            if obs.cls_id == 0:  # static box / traffic barrier (warm orange-amber)
                color = np.array([0.86, 0.48, 0.14], dtype=np.float32)
            elif obs.cls_id == 1:  # pedestrian (crimson / cobalt jacket + lighter head)
                color = np.array([0.82, 0.18, 0.24], dtype=np.float32)
            else:  # vehicle / cart (bright silver-teal metallic)
                color = np.array([0.22, 0.72, 0.68], dtype=np.float32)

            patch_depth = depth[v0 : v1 + 1, u0 : u1 + 1]
            front_mask = obs_depth < patch_depth

            # Simple vertical shading for 3D cue
            ph = v1 - v0 + 1
            pw = u1 - u0 + 1
            v_shade = np.linspace(1.10, 0.78, ph, dtype=np.float32)[:, None, None]
            obs_rgb = np.clip(color[None, None, :] * v_shade, 0.0, 1.0)
            if obs.cls_id == 1 and ph >= 5:
                # Subtle head/torso split for pedestrian visual cue
                head_h = max(1, ph // 4)
                obs_rgb[:head_h, :, :] = np.array([0.85, 0.74, 0.65], dtype=np.float32)

            obs_rgb = np.broadcast_to(obs_rgb, (ph, pw, 3)).copy()
            img_slice = img[v0 : v1 + 1, u0 : u1 + 1]
            img_slice[front_mask] = obs_rgb[front_mask]
            patch_depth[front_mask] = obs_depth

        return np.clip(img, 0.0, 1.0).astype(np.float32), depth.astype(np.float32)

    def simulate_4d_radar(
        self, scene: SceneState, rng: np.random.Generator
    ) -> np.ndarray:
        """Simulate realistic 4D mmWave radar point cloud [x, y, z, v_r, rcs, snr].

        4D radar properties modeled:
          - Elevation z measurement (with ~2 deg noise)
          - Radial Doppler v_r (relative to ego motion)
          - Material-dependent RCS & SNR
          - Ground surface signatures (gravel diffuse return, pothole negative-z rim return, wet low-RCS)
          - Multipath ghost clutter points
        """
        pts_list: List[np.ndarray] = []

        # 1. Obstacle returns (unaffected by fog/night/glare, but with realistic 77GHz sparsity/RCS overlap)
        for obs in scene.obstacles:
            # Non-metallic small static obstacles occasionally suffer low-RCS radar dropout (~14%)
            if obs.cls_id == 0 and rng.random() < 0.14:
                continue

            if obs.cls_id == 0:  # static box/barrier: moderate RCS overlapping with pedestrians
                n_pts = int(rng.integers(5, 13))
                rcs_mean, snr_mean = 5.5, 17.0
            elif obs.cls_id == 1:  # pedestrian: tall elevation, Doppler if moving, overlapping RCS
                n_pts = int(rng.integers(5, 12))
                rcs_mean, snr_mean = 4.0, 15.5
            else:  # metallic vehicle/cart: denser, stronger RCS
                n_pts = int(rng.integers(10, 20))
                rcs_mean, snr_mean = 14.0, 23.0

            # Sample surface/volume reflection points with slight bias toward front face
            xs = obs.x + rng.uniform(-0.5 * obs.length, 0.35 * obs.length, size=n_pts)
            ys = obs.y + rng.uniform(-0.5 * obs.width, 0.5 * obs.width, size=n_pts)
            zs = obs.z_base + rng.uniform(0.12, obs.height, size=n_pts)

            # Range/angle/elevation measurement noise (realistic 4D radar angular spread)
            r = np.sqrt(xs * xs + ys * ys + zs * zs) + 1e-3
            xs += rng.normal(0.0, 0.10 + 0.012 * r, size=n_pts)
            ys += rng.normal(0.0, 0.12 + 0.022 * r, size=n_pts)
            zs += rng.normal(0.0, 0.12 + 0.020 * r, size=n_pts)

            # Raw radial Doppler velocity: (v_target - v_ego) . u_hat
            r_new = np.sqrt(xs * xs + ys * ys + zs * zs) + 1e-3
            vr = ((obs.vx - scene.ego_vx) * xs + (obs.vy - scene.ego_vy) * ys) / r_new
            vr += rng.normal(0.0, 0.12, size=n_pts)

            rcs = rng.normal(rcs_mean, 4.5, size=n_pts)
            snr = np.clip(rng.normal(snr_mean - 0.35 * r_new, 3.5, size=n_pts), 5.5, 35.0)
            pts_list.append(np.column_stack([xs, ys, zs, vr, rcs, snr]))

        # 2. Road surface 4D returns:
        #    - wet_water: 77GHz specular mirror reflects signal away -> indistinguishable from dry road!
        #      (Requires Vision in daylight!)
        #    - gravel_rough: diffuse low-z backscatter
        #    - pothole_curb: negative elevation z & rim edge scatter (4D radar excels here!)
        for p in scene.road_patches:
            if p.cls_id == 2:  # gravel_rough: diffuse low-z backscatter
                n_pts = int(rng.integers(7, 14))
                ang = rng.uniform(0, 2 * np.pi, size=n_pts)
                rad = np.sqrt(rng.uniform(0.0, 1.0, size=n_pts))
                xs = p.x + p.rx * rad * np.cos(ang)
                ys = p.y + p.ry * rad * np.sin(ang)
                zs = rng.normal(0.04, 0.055, size=n_pts)
                r_new = np.sqrt(xs * xs + ys * ys + zs * zs) + 1e-3
                vr = (-scene.ego_vx * xs - scene.ego_vy * ys) / r_new + rng.normal(0.0, 0.06, size=n_pts)
                rcs = rng.normal(-6.5, 3.0, size=n_pts)
                snr = np.clip(rng.normal(11.0, 2.5, size=n_pts), 5.5, 22.0)
                pts_list.append(np.column_stack([xs, ys, zs, vr, rcs, snr]))
            elif p.cls_id == 3:  # pothole_curb: negative elevation z & rim edge scatter
                n_pts = int(rng.integers(7, 13))
                ang = rng.uniform(0, 2 * np.pi, size=n_pts)
                rad = np.sqrt(rng.uniform(0.0, 1.0, size=n_pts))
                xs = p.x + p.rx * rad * np.cos(ang)
                ys = p.y + p.ry * rad * np.sin(ang)
                zs = rng.normal(-0.22, 0.06, size=n_pts)
                r_new = np.sqrt(xs * xs + ys * ys + zs * zs) + 1e-3
                vr = (-scene.ego_vx * xs - scene.ego_vy * ys) / r_new + rng.normal(0.0, 0.06, size=n_pts)
                rcs = rng.normal(-2.5, 3.0, size=n_pts)
                snr = np.clip(rng.normal(12.5, 2.5, size=n_pts), 6.0, 24.0)
                pts_list.append(np.column_stack([xs, ys, zs, vr, rcs, snr]))

        # 3. Multipath ghost clutter (realistic false detections including occasional stronger ghosts)
        n_clutter = int(rng.integers(14, 28))
        cx = rng.uniform(self.bev_cfg.x_min + 0.5, self.bev_cfg.x_max - 0.5, size=n_clutter)
        cy = rng.uniform(self.bev_cfg.y_min + 0.5, self.bev_cfg.y_max - 0.5, size=n_clutter)
        cz = rng.uniform(-0.25, 1.5, size=n_clutter)
        cvr = rng.normal(0.0, 0.65, size=n_clutter)
        crcs = rng.normal(-6.0, 6.0, size=n_clutter)
        csnr = rng.uniform(4.0, 14.0, size=n_clutter)
        pts_list.append(np.column_stack([cx, cy, cz, cvr, crcs, csnr]))

        pts_level = np.concatenate(pts_list, axis=0).astype(np.float32)

        # If robot body is tilted during walking gait, sensor measures points in tilted Body frame {B}
        if abs(scene.gait_pitch_rad) > 1e-6 or abs(scene.gait_roll_rad) > 1e-6:
            R_b2l = imu_body_to_level_rotation(scene.gait_pitch_rad, scene.gait_roll_rad)
            R_l2b = R_b2l.T
            pivot = np.array([0.0, 0.0, self.cam_cfg.tz], dtype=np.float32)
            pts_body = pts_level.copy()
            pts_body[:, :3] = (pts_level[:, :3] - pivot) @ R_l2b.T + pivot
            return pts_body

        return pts_level

    def build_bev_targets(self, scene: SceneState) -> Dict[str, np.ndarray]:
        """Generate dense BEV supervision targets for multi-task training."""
        H, W = self.bev_cfg.grid_h, self.bev_cfg.grid_w
        X_grid, Y_grid = self.bev_cfg.make_bev_mesh()

        # 1. 5-class Road Condition & Traversability segmentation mask
        road_mask = np.zeros((H, W), dtype=np.int64)  # 0: dry_drivable
        for p in scene.road_patches:
            d2 = ((X_grid - p.x) / p.rx) ** 2 + ((Y_grid - p.y) / p.ry) ** 2
            road_mask[d2 <= 1.0] = p.cls_id

        # 2. CenterNet-style BEV obstacle detection targets
        num_obs_cls = len(OBSTACLE_CLASSES)
        heatmap = np.zeros((num_obs_cls, H, W), dtype=np.float32)
        reg_offset = np.zeros((2, H, W), dtype=np.float32)
        reg_size = np.zeros((3, H, W), dtype=np.float32)
        reg_vel = np.zeros((2, H, W), dtype=np.float32)
        reg_mask = np.zeros((H, W), dtype=np.float32)

        ix_grid, iy_grid = np.mgrid[0:H, 0:W].astype(np.float32)

        for obs in scene.obstacles:
            # Mark obstacle footprint in road_mask as class 4 (occupied_obstacle)
            occ = (np.abs(X_grid - obs.x) <= obs.length * 0.55) & (
                np.abs(Y_grid - obs.y) <= obs.width * 0.55
            )
            road_mask[occ] = 4

            ix_f, iy_f = self.bev_cfg.world_to_bev(np.array(obs.x), np.array(obs.y))
            ix_c = int(np.floor(ix_f))
            iy_c = int(np.floor(iy_f))
            if not (0 <= ix_c < H and 0 <= iy_c < W):
                continue

            sigma = max(0.85, 0.45 * max(obs.length, obs.width) / self.bev_cfg.dx)
            g = np.exp(-((ix_grid - ix_c) ** 2 + (iy_grid - iy_c) ** 2) / (2.0 * sigma * sigma))
            heatmap[obs.cls_id] = np.maximum(heatmap[obs.cls_id], g)

            reg_offset[0, ix_c, iy_c] = float(ix_f - (ix_c + 0.5))
            reg_offset[1, ix_c, iy_c] = float(iy_f - (iy_c + 0.5))
            reg_size[0, ix_c, iy_c] = obs.length
            reg_size[1, ix_c, iy_c] = obs.width
            reg_size[2, ix_c, iy_c] = obs.height
            reg_vel[0, ix_c, iy_c] = obs.vx
            reg_vel[1, ix_c, iy_c] = obs.vy
            reg_mask[ix_c, iy_c] = 1.0

        return {
            "road_mask": road_mask,
            "heatmap": heatmap,
            "reg_offset": reg_offset,
            "reg_size": reg_size,
            "reg_vel": reg_vel,
            "reg_mask": reg_mask,
        }
