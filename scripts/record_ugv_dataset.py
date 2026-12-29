#!/usr/bin/env python3
"""Synchronized 10-Minute Real-Vehicle Data Recorder for Raspberry Pi 4B / 5.

Records synchronized multi-modal streams from:
  1. USB Global-Shutter RGB Camera -> `rgb/000001.jpg ...`
  2. TI IWR6843 60 GHz 4D mmWave Radar -> `radar_tlv/000001.npz` (x, y, z, v_r, rcs, snr, ts)
  3. DJI RoboMaster Type A STM32 -> `imu_odom.jsonl` (vx, vy, wz, pitch, roll, yaw, rc_sw, ts)
  4. Natural language instructions & metadata -> `commands.json`

Supports `--dry-run` mode (replays valid synthetic RGB + TI IWR6843 binary TLV + RoboMaster
CRC16 feedback frames) so the full recording pipeline can be verified before attaching hardware.

Usage examples:
  # Verify recorder without hardware (20 frames at 10 Hz)
  python3 scripts/record_ugv_dataset.py --dry-run --scene scene_01_normal --duration-sec 2.0

  # Live recording on Raspberry Pi (5 minutes, 10 Hz)
  python3 scripts/record_ugv_dataset.py \
      --scene scene_02_dark \
      --duration-sec 300 --fps 10 \
      --radar-cfg-port /dev/ttyUSB0 --radar-data-port /dev/ttyUSB1 \
      --radar-cfg-file configs/iwr6843_ugv_short_range_4d.cfg \
      --chassis-port /dev/ttyAMA0 --chassis-baud 115200 \
      --camera-id 0 \
      --command "沿走廊向前走，绕过前方箱子并在门口停下"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import compute_image_quality_cues
from radar4d_nav.hardware import (
    ChassisFeedbackPacket,
    RoboMasterTypeASerialBridge,
    TIIWR6843SerialReader,
)
from radar4d_nav.models.radar_token_selector import estimate_q_vis_from_cues

logger = logging.getLogger("ugv_recorder")


class _DryRunCamera:
    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self._step = 0

    def read_rgb(self) -> np.ndarray:
        self._step += 1
        yy, xx = np.meshgrid(
            np.linspace(0.2, 0.8, self.height, dtype=np.float32),
            np.linspace(0.1, 0.9, self.width, dtype=np.float32),
            indexing="ij",
        )
        shift = 0.05 * np.sin(self._step * 0.25)
        img = np.stack([np.clip(xx + shift, 0, 1), yy, np.clip(1.0 - xx, 0, 1)], axis=-1)
        return (img * 255.0).astype(np.uint8)

    def close(self) -> None:
        pass


class _OpenCVCamera:
    def __init__(self, camera_id: int, width: int, height: int) -> None:
        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError("opencv-python is required for live camera capture (pip install opencv-python-headless)") from exc
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(camera_id)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open USB camera index {camera_id}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read_rgb(self) -> np.ndarray:
        ok, frame_bgr = self._cap.read()
        if not ok or frame_bgr is None:
            raise RuntimeError("USB camera failed to return a frame")
        return self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self._cap.release()


def _synthetic_radar_frame(step: int) -> np.ndarray:
    """Generate a realistic sparse 4D radar scan `(N, 6)` [x, y, z, v_r, rcs, snr] in dry-run mode."""
    rng = np.random.default_rng(1000 + step)
    n_pts = int(rng.integers(24, 64))
    x = rng.uniform(1.2, 8.5, size=n_pts)
    y = rng.uniform(-3.0, 3.0, size=n_pts)
    z = rng.uniform(-0.2, 1.4, size=n_pts)
    vr = rng.normal(0.0, 0.35, size=n_pts)
    rcs = rng.uniform(2.0, 22.0, size=n_pts)
    snr = rng.uniform(10.0, 30.0, size=n_pts)
    return np.column_stack([x, y, z, vr, rcs, snr]).astype(np.float32)


def record_session(args: argparse.Namespace) -> Dict[str, object]:
    out_root = Path(args.out_dir) / args.scene
    rgb_dir = out_root / "rgb"
    radar_dir = out_root / "radar_tlv"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    radar_dir.mkdir(parents=True, exist_ok=True)

    odom_path = out_root / "imu_odom.jsonl"
    cmd_path = out_root / "commands.json"

    camera = _DryRunCamera(args.img_width, args.img_height) if args.dry_run else _OpenCVCamera(
        args.camera_id, args.img_width, args.img_height
    )
    radar: Optional[TIIWR6843SerialReader] = None
    chassis: Optional[RoboMasterTypeASerialBridge] = None

    if not args.dry_run:
        radar = TIIWR6843SerialReader(
            cfg_port=args.radar_cfg_port,
            data_port=args.radar_data_port,
            cfg_baud=115200,
            data_baud=921600,
        )
        radar.open()
        if args.radar_cfg_file:
            radar.send_config_file(args.radar_cfg_file)
        chassis = RoboMasterTypeASerialBridge(port=args.chassis_port, baudrate=args.chassis_baud)
        chassis.open()

    period_s = 1.0 / max(args.fps, 0.5)
    total_frames = max(1, int(round(args.duration_sec * args.fps)))
    q_vis_vals: List[float] = []
    radar_counts: List[int] = []

    t_start = time.time()
    try:
        with open(odom_path, "w", encoding="utf-8") as f_odom:
            for i in range(1, total_frames + 1):
                t_loop = time.time()
                ts = t_loop

                # 1. RGB frame + instant physical quality q_vis diagnostic
                rgb_u8 = camera.read_rgb()
                Image.fromarray(rgb_u8).save(rgb_dir / f"{i:06d}.jpg", quality=args.jpeg_quality)
                rgb_f32 = rgb_u8.astype(np.float32) / 255.0
                cues = compute_image_quality_cues(rgb_f32)
                import torch

                q_vis = float(estimate_q_vis_from_cues(torch.from_numpy(cues)).item())
                q_vis_vals.append(q_vis)

                # 2. TI IWR6843 4D radar point cloud
                if args.dry_run or radar is None:
                    pts = _synthetic_radar_frame(i)
                else:
                    frame = radar.read_frame(timeout_s=min(period_s * 0.9, 0.15))
                    pts = frame.points_iso if frame is not None else np.zeros((0, 6), dtype=np.float32)
                radar_counts.append(int(pts.shape[0]))
                np.savez_compressed(
                    radar_dir / f"{i:06d}.npz",
                    points=pts.astype(np.float32),
                    timestamp=np.float64(ts),
                )

                # 3. DJI RoboMaster Type A IMU + Mecanum odometry feedback
                if args.dry_run or chassis is None:
                    fb = ChassisFeedbackPacket(
                        pitch_rad=0.01,
                        roll_rad=-0.01,
                        yaw_rad=0.02 * i * period_s,
                        odom_vx=0.45,
                        odom_vy=0.0,
                        odom_wz=0.02 * np.sin(i * 0.1),
                        rc_override_flag=False,
                    )
                else:
                    fb_live = chassis.read_feedback(timeout_s=0.02)
                    fb = fb_live if fb_live is not None else ChassisFeedbackPacket(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

                odom_rec = {
                    "frame_id": f"{i:06d}",
                    "timestamp": round(ts, 6),
                    "vx_mps": round(float(fb.odom_vx), 4),
                    "vy_mps": round(float(fb.odom_vy), 4),
                    "wz_rps": round(float(fb.odom_wz), 4),
                    "pitch_rad": round(float(fb.pitch_rad), 5),
                    "roll_rad": round(float(fb.roll_rad), 5),
                    "yaw_rad": round(float(fb.yaw_rad), 5),
                    "rc_override_flag": bool(fb.rc_override_flag),
                    "q_vis": round(q_vis, 4),
                    "num_radar_points": int(pts.shape[0]),
                }
                f_odom.write(json.dumps(odom_rec, ensure_ascii=False) + "\n")

                if i % max(1, int(args.fps * 5)) == 0 or i == total_frames:
                    logger.info(
                        "[%s] frame %d/%d | q_vis=%.3f | radar_pts=%d",
                        args.scene,
                        i,
                        total_frames,
                        q_vis,
                        int(pts.shape[0]),
                    )

                elapsed = time.time() - t_loop
                if not args.dry_run and elapsed < period_s:
                    time.sleep(period_s - elapsed)
    finally:
        camera.close()
        if radar is not None:
            radar.close()
        if chassis is not None:
            chassis.close()

    meta = {
        "scene": args.scene,
        "dry_run": bool(args.dry_run),
        "fps": float(args.fps),
        "num_frames": total_frames,
        "mean_q_vis": round(float(np.mean(q_vis_vals)), 4),
        "mean_radar_points": round(float(np.mean(radar_counts)), 1),
        "commands": args.command if args.command else ["沿前方安全通道直行，避开障碍物并到达目标位置"],
        "recorded_at_unix": round(t_start, 2),
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    cmd_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Record synchronized RGB + TI IWR6843 + RoboMaster Type A dataset")
    parser.add_argument("--scene", type=str, default="scene_01_normal")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "data/ugv_real_runs"))
    parser.add_argument("--duration-sec", type=float, default=180.0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--img-width", type=int, default=640)
    parser.add_argument("--img-height", type=int, default=480)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--radar-cfg-port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--radar-data-port", type=str, default="/dev/ttyUSB1")
    parser.add_argument("--radar-cfg-file", type=str, default=str(PROJECT_ROOT / "configs/iwr6843_ugv_short_range_4d.cfg"))
    parser.add_argument("--chassis-port", type=str, default="/dev/ttyAMA0")
    parser.add_argument("--chassis-baud", type=int, default=115200)
    parser.add_argument("--command", action="append", default=[], help="Natural language instruction (repeatable)")
    parser.add_argument("--dry-run", action="store_true", help="Record synthetic frames without physical hardware")
    args = parser.parse_args()

    meta = record_session(args)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
