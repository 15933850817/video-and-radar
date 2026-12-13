"""PyTorch Datasets for:
  1. Synthetic multi-modal 4D Radar + Vision walking-robot benchmark (with IMU gait oscillations & adverse weather)
  2. View-of-Delft (VoD) / KITTI-format 4D mmWave radar + RGB adapter
  3. S2R-Bench (Clean / Real Adverse / Simulated) 4D radar + RGB adapter
  4. ACDC real adverse-weather visual reliability / uncertainty validation dataset
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from radar4d_nav.data.degradation import (
    apply_visual_degradation,
    compute_image_quality_cues,
    sample_random_degradation,
)
from radar4d_nav.data.radar4d_processing import (
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.data.synthetic_env import RoadSceneSimulator, SceneState
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration


def project_image_map_to_bev(
    img_map: np.ndarray,
    sample_grid: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Project a 2D image-space map (H_img, W_img) to BEV (H_bev, W_bev) using ground slice k=0."""
    H_img, W_img = img_map.shape
    grid_g = sample_grid[0]
    u = np.clip(np.round((grid_g[:, :, 0] + 1.0) * 0.5 * (W_img - 1)).astype(np.int64), 0, W_img - 1)
    v = np.clip(np.round((grid_g[:, :, 1] + 1.0) * 0.5 * (H_img - 1)).astype(np.int64), 0, H_img - 1)
    bev_val = img_map[v, u] * valid_mask[0]
    return bev_val.astype(np.float32)


class SyntheticRadar4DDataset(Dataset):
    """Multi-modal 4D mmWave Radar + RGB Camera walking-robot dataset with gait oscillations & degradation."""

    def __init__(
        self,
        num_samples: int,
        bev_cfg: BEVGridConfig,
        cam_cfg: CameraCalibration,
        mode: str = "train",
        eval_condition: str = "clean",
        eval_severity: float = 0.0,
        degradation_prob: float = 0.48,
        max_points: int = 256,
        min_snr_db: float = 5.0,
        seed: int = 42,
        height_anchors: Tuple[float, ...] = (0.0, 0.35, 0.75, 1.25),
        enable_gait_oscillation: bool = False,
        use_imu_stabilization: bool = True,
        max_pitch_deg: float = 7.5,
        max_roll_deg: float = 5.5,
    ) -> None:
        super().__init__()
        self.num_samples = num_samples
        self.bev_cfg = bev_cfg
        self.cam_cfg = cam_cfg
        self.mode = mode
        self.eval_condition = eval_condition
        self.eval_severity = eval_severity
        self.degradation_prob = degradation_prob
        self.max_points = max_points
        self.min_snr_db = min_snr_db
        self.seed = seed
        self.height_anchors = height_anchors
        self.enable_gait_oscillation = enable_gait_oscillation
        self.use_imu_stabilization = use_imu_stabilization

        self.sim = RoadSceneSimulator(bev_cfg, cam_cfg)
        self.nominal_grid, self.nominal_valid = cam_cfg.build_bev_projection_grid(
            bev_cfg, height_anchors=height_anchors
        )

        rng = np.random.default_rng(seed)
        self.cached_scenes: List[Dict[str, Any]] = []
        for _ in range(num_samples):
            scene = self.sim.sample_random_scene(
                rng,
                enable_gait_oscillation=enable_gait_oscillation,
                max_pitch_deg=max_pitch_deg,
                max_roll_deg=max_roll_deg,
            )
            clean_rgb, depth = self.sim.render_rgb_and_depth(scene, rng)
            raw_radar = self.sim.simulate_4d_radar(scene, rng)

            # IMU gravity-aligned stabilization (Innovation 2 for walking robots)
            if use_imu_stabilization and (
                abs(scene.gait_pitch_rad) > 1e-6 or abs(scene.gait_roll_rad) > 1e-6
            ):
                stab_radar = stabilize_4d_radar_with_imu(
                    raw_radar,
                    gait_pitch_rad=scene.gait_pitch_rad,
                    gait_roll_rad=scene.gait_roll_rad,
                    sensor_mount_z=cam_cfg.tz,
                )
                sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
                    bev_cfg,
                    height_anchors=height_anchors,
                    gait_pitch_rad=scene.gait_pitch_rad,
                    gait_roll_rad=scene.gait_roll_rad,
                )
            else:
                stab_radar = raw_radar
                sample_grid = self.nominal_grid
                valid_mask = self.nominal_valid

            comp_radar = compensate_ego_doppler(stab_radar, scene.ego_vx, scene.ego_vy)
            filt_radar = filter_4d_radar_clutter(
                comp_radar,
                bev_cfg,
                min_snr_db=min_snr_db,
                min_z=bev_cfg.z_min,
                max_z=bev_cfg.z_max,
            )
            radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(
                filt_radar, bev_cfg, max_points=max_points
            )
            targets = self.sim.build_bev_targets(scene)
            self.cached_scenes.append(
                {
                    "scene": scene,
                    "clean_rgb": clean_rgb,
                    "depth": depth,
                    "radar_bev": radar_bev,
                    "radar_pts": radar_pts,
                    "radar_idx": radar_idx,
                    "sample_grid": sample_grid,
                    "valid_mask": valid_mask,
                    "targets": targets,
                    "sample_seed": int(rng.integers(0, 1_000_000_000)),
                }
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.cached_scenes[idx]
        if self.mode == "train":
            rng = np.random.default_rng()
            cond, sev = sample_random_degradation(rng, prob=self.degradation_prob)
        else:
            rng = np.random.default_rng(item["sample_seed"] + 7919)
            cond, sev = self.eval_condition, self.eval_severity

        deg = apply_visual_degradation(
            item["clean_rgb"], item["depth"], condition=cond, severity=sev, rng=rng
        )
        img_chw = np.transpose(deg.image, (2, 0, 1)).astype(np.float32)
        img_quality = compute_image_quality_cues(deg.image)

        sample_grid = item["sample_grid"]
        valid_mask = item["valid_mask"]
        gt_vis_bev = project_image_map_to_bev(deg.visibility_map, sample_grid, valid_mask)

        t = item["targets"]
        scene: SceneState = item["scene"]
        return {
            "image": torch.from_numpy(img_chw),
            "image_quality": torch.from_numpy(img_quality),
            "radar_bev": torch.from_numpy(item["radar_bev"]),
            "radar_pts": torch.from_numpy(item["radar_pts"]),
            "radar_idx": torch.from_numpy(item["radar_idx"]),
            "bev_sample_grid": torch.from_numpy(sample_grid),
            "bev_valid_mask": torch.from_numpy(valid_mask),
            "imu_pitch_roll": torch.tensor([scene.gait_pitch_rad, scene.gait_roll_rad], dtype=torch.float32),
            "road_mask": torch.from_numpy(t["road_mask"]),
            "heatmap": torch.from_numpy(t["heatmap"]),
            "reg_offset": torch.from_numpy(t["reg_offset"]),
            "reg_size": torch.from_numpy(t["reg_size"]),
            "reg_vel": torch.from_numpy(t["reg_vel"]),
            "reg_mask": torch.from_numpy(t["reg_mask"]),
            "gt_vis_bev": torch.from_numpy(gt_vis_bev),
            "condition": cond,
            "severity": float(sev),
            "idx": idx,
        }

    def get_scene_gt(self, idx: int) -> Tuple[SceneState, np.ndarray, np.ndarray]:
        item = self.cached_scenes[idx]
        return item["scene"], item["clean_rgb"], item["depth"]


class Real4DRadarKITTIAdapter(Dataset):
    """Adapter for View-of-Delft (VoD), S2R-Bench, and TJ4DRadSet KITTI-style 4D radar datasets."""

    def __init__(
        self,
        root_dir: str,
        dataset_format: str = "vod",
        bev_cfg: Optional[BEVGridConfig] = None,
        cam_cfg: Optional[CameraCalibration] = None,
        max_points: int = 512,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.dataset_format = dataset_format.lower()
        self.bev_cfg = bev_cfg or BEVGridConfig()
        self.cam_cfg = cam_cfg or CameraCalibration()
        self.max_points = max_points

        radar_dir = self.root_dir / "training" / "velodyne"
        self.frame_ids = sorted([p.stem for p in radar_dir.glob("*.bin")]) if radar_dir.exists() else []

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _load_radar_bin(self, bin_path: Path) -> np.ndarray:
        raw = np.fromfile(str(bin_path), dtype=np.float32)
        if self.dataset_format == "vod":
            # VoD 5-frame radar format: [x, y, z, RCS, v_r, v_r_compensated, time]
            pts = raw.reshape(-1, 7)
            x, y, z, rcs, vr_comp = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 5]
            snr = np.clip(rcs + 18.0, 5.0, 35.0)
            return np.column_stack([x, y, z, vr_comp, rcs, snr]).astype(np.float32)
        elif self.dataset_format in ("tj4dradset", "s2r_bench"):
            # Nx8 or Nx6 binary radar format
            cols = 8 if raw.size % 8 == 0 else 6
            pts = raw.reshape(-1, cols)
            if cols == 8:
                x, y, z, vr, power = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], pts[:, 5]
                rcs = power - 15.0
                snr = np.clip(power, 5.0, 35.0)
                return np.column_stack([x, y, z, vr, rcs, snr]).astype(np.float32)
            return pts.astype(np.float32)
        else:
            raise ValueError(f"Unsupported real 4D radar format: {self.dataset_format}")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import Image

        fid = self.frame_ids[idx]
        img_dir = self.root_dir / "training" / "image_2"
        img_path = img_dir / f"{fid}.jpg"
        if not img_path.exists():
            img_path = img_dir / f"{fid}.png"

        img = Image.open(img_path).convert("RGB").resize((self.cam_cfg.img_w, self.cam_cfg.img_h))
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        img_chw = np.transpose(img_np, (2, 0, 1))
        img_quality = compute_image_quality_cues(img_np)

        bin_path = self.root_dir / "training" / "velodyne" / f"{fid}.bin"
        raw_pts = self._load_radar_bin(bin_path)
        filt_pts = filter_4d_radar_clutter(raw_pts, self.bev_cfg, min_snr_db=5.0)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(
            filt_pts, self.bev_cfg, max_points=self.max_points
        )

        return {
            "frame_id": fid,
            "image": torch.from_numpy(img_chw),
            "image_quality": torch.from_numpy(img_quality),
            "radar_bev": torch.from_numpy(radar_bev),
            "radar_pts": torch.from_numpy(radar_pts),
            "radar_idx": torch.from_numpy(radar_idx),
        }


class ACDCQualityAdapter(Dataset):
    """Adapter for ETH ACDC adverse-weather images + official pixel-level uncertainty/invalid masks.

    Expected layout (after unzipping ACDC `rgb_anon_trainvaltest.zip` and `gt_trainval.zip`):
        acdc_root/
          rgb_anon/{fog,night,rain,snow}/{train,val}/*/*_rgb_anon.png
          gt/{fog,night,rain,snow}/{train,val}/*/*_gt_invIds.png   (1=invalid/uncertain, 0=clear)
    """

    def __init__(
        self,
        acdc_root: str,
        split: str = "val",
        conditions: Tuple[str, ...] = ("fog", "night", "rain", "snow"),
        img_size: Tuple[int, int] = (64, 128),
    ) -> None:
        super().__init__()
        self.root = Path(acdc_root)
        self.img_h, self.img_w = img_size
        self.samples: List[Tuple[Path, Optional[Path], str]] = []

        for cond in conditions:
            rgb_root = self.root / "rgb_anon" / cond / split
            if not rgb_root.exists():
                continue
            for img_p in sorted(rgb_root.rglob("*_rgb_anon.png")):
                rel = img_p.relative_to(self.root / "rgb_anon")
                inv_name = img_p.name.replace("_rgb_anon.png", "_gt_invIds.png")
                inv_p = self.root / "gt" / rel.parent / inv_name
                self.samples.append((img_p, inv_p if inv_p.exists() else None, cond))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        from PIL import Image

        img_p, inv_p, cond = self.samples[idx]
        img = Image.open(img_p).convert("RGB").resize((self.img_w, self.img_h))
        img_np = np.asarray(img, dtype=np.float32) / 255.0
        img_quality = compute_image_quality_cues(img_np)

        if inv_p is not None:
            inv_mask = Image.open(inv_p).resize((self.img_w, self.img_h), resample=Image.NEAREST)
            # ACDC invalid mask: 1 = uncertain/degraded -> clear visibility = 1 - invalid
            clear_vis = (np.asarray(inv_mask, dtype=np.float32) == 0).astype(np.float32)
        else:
            clear_vis = np.ones((self.img_h, self.img_w), dtype=np.float32)

        return {
            "image": torch.from_numpy(np.transpose(img_np, (2, 0, 1))),
            "image_quality": torch.from_numpy(img_quality),
            "acdc_clear_mask": torch.from_numpy(clear_vis),
            "condition": cond,
        }
