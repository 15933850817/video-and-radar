#!/usr/bin/env python3
"""Utility to inspect/verify real 4D mmWave radar datasets (VoD / TJ4DRadSet / K-Radar)
and export a mini KITTI-format sample to test `Real4DRadarKITTIAdapter` end-to-end.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.dataset import Real4DRadarKITTIAdapter
from radar4d_nav.data.synthetic_env import RoadSceneSimulator
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration


DATASET_INFO = """
=== Supported Public 4D mmWave Radar + Vision Datasets ===

1. View-of-Delft (VoD)  [Recommended for Urban 4D Radar + Camera Fusion]
   - Portal: https://github.com/tudelft-iv/view-of-delft-dataset
   - Format: KITTI-style (`training/image_2/*.jpg`, `training/velodyne/*.bin` Nx7 float32)
   - Radar fields: [x, y, z, RCS, v_r, v_r_compensated, time]
   - Usage:
       Real4DRadarKITTIAdapter(root_dir="/data/vod_radar_5frames", dataset_format="vod")

2. TJ4DRadSet  [Recommended for Day/Night/Glare 4D Radar + Camera]
   - Portal: https://github.com/TJRadarLab/TJ4DRadSet
   - Format: KITTI-style (`training/image_2/*.png`, `training/velodyne/*.bin` Nx8 float32)
   - Radar fields: [x, y, z, v_r, range, power, alpha, beta]
   - Usage:
       Real4DRadarKITTIAdapter(root_dir="/data/TJ4DRadSet", dataset_format="tj4dradset")

3. K-Radar  [Recommended for Extreme Weather: Heavy Fog, Rain, Snow, Night]
   - Portal: https://github.com/kaist-avelab/K-Radar
   - Contains raw 4D radar tensors + sparse point clouds + stereo RGB across severe weather.
"""


def export_mini_vod_sample(out_dir: Path, num_frames: int = 5) -> None:
    """Create a mini VoD-compatible directory with .jpg and Nx7 .bin files to verify the real loader."""
    bev_cfg = BEVGridConfig()
    cam_cfg = CameraCalibration()
    sim = RoadSceneSimulator(bev_cfg, cam_cfg)
    rng = np.random.default_rng(99)

    img_dir = out_dir / "training" / "image_2"
    vel_dir = out_dir / "training" / "velodyne"
    img_dir.mkdir(parents=True, exist_ok=True)
    vel_dir.mkdir(parents=True, exist_ok=True)

    for i in range(num_frames):
        fid = f"{i:05d}"
        scene = sim.sample_random_scene(rng)
        rgb, _ = sim.render_rgb_and_depth(scene, rng)
        pts = sim.simulate_4d_radar(scene, rng)  # [x, y, z, v_r, rcs, snr]

        Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)).save(img_dir / f"{fid}.jpg")
        # Convert to VoD Nx7 schema: [x, y, z, RCS, v_r, v_r_comp, time]
        vod_pts = np.column_stack(
            [pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 4], pts[:, 3], pts[:, 3], np.zeros(len(pts))]
        ).astype(np.float32)
        vod_pts.tofile(str(vel_dir / f"{fid}.bin"))

    ds = Real4DRadarKITTIAdapter(str(out_dir), dataset_format="vod", bev_cfg=bev_cfg, cam_cfg=cam_cfg)
    sample = ds[0]
    print(f"Verified VoD-format adapter on {len(ds)} frames at {out_dir}")
    print(f"  image shape: {tuple(sample['image'].shape)}, radar_bev shape: {tuple(sample['radar_bev'].shape)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="4D Radar Real Dataset Guide & Verifier")
    parser.add_argument("--verify-vod-sample", action="store_true", help="Export and test a mini VoD sample")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "mini_vod_sample"))
    args = parser.parse_args()

    print(DATASET_INFO)
    if args.verify_vod_sample:
        export_mini_vod_sample(Path(args.out_dir))


if __name__ == "__main__":
    main()
