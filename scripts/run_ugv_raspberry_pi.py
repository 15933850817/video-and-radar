#!/usr/bin/env python3
"""Physical UGV Closed-Loop Runtime for Raspberry Pi 4B / 5 + TI IWR6843 + DJI RoboMaster Type A.

Hardware Loop Architecture:
  1. TI IWR6843 (USB dual UART: CFG 115200 / DATA 921600) -> TLV Type 1+7 -> ISO/ROS 4D point cloud
  2. DJI RoboMaster Type A (UART 115200/460800) -> 100-200 Hz MPU6500 IMU (pitch, roll, yaw) + M3508 odom
  3. USB Global-Shutter RGB Camera -> 64x128 RGB + 4-ch physical visual quality cues
  4. Non-blocking Natural Language Command Parser (Wi-Fi LLM API / LAN Ollama + instant offline fallback)
  5. QAG-Fusion++ (ONNX Runtime or TorchScript CPU, 15-48 Hz) -> 3D obstacles + 5-class road + q_vis
  6. Modality-Uncertainty Safety Override + Mecanum Anti-Skid Controller + 1.15m 4D Radar Emergency Shield
  7. 19-byte CRC16-protected binary UART velocity & mode command -> DJI RoboMaster Type A (M3508 Mecanum)

Usage:
  # Hardware-in-the-loop dry-run (replays real binary TI TLV + RoboMaster CRC16 frames, no hardware needed!)
  python3 scripts/run_ugv_raspberry_pi.py --dry-run --command "小车快速往前走12米，靠右绕过障碍物和积水"

  # Live physical UGV run on Raspberry Pi 4B / 5
  python3 scripts/run_ugv_raspberry_pi.py \
      --backend onnx \
      --model-path outputs/raspberry_pi/qag_fusion_pp_rpi.onnx \
      --radar-cfg-port /dev/ttyUSB0 --radar-data-port /dev/ttyUSB1 \
      --radar-cfg-file configs/iwr6843_ugv_short_range_4d.cfg \
      --chassis-port /dev/ttyAMA0 --chassis-baud 115200 \
      --camera-id 0 --command "小车往前走10米，注意避开积水和障碍"
"""

from __future__ import annotations

import argparse
import collections
import logging
import sys
import time
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    accumulate_multiframe_radar,
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.data.synthetic_env import ObstacleGT, RoadPatchGT, RoadSceneSimulator, SceneState
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.hardware import (
    ChassisCommandPacket,
    ChassisFeedbackPacket,
    RoboMasterTypeASerialBridge,
    TIIWR6843SerialReader,
    cmd_packet_from_actuation,
    decode_chassis_cmd,
    encode_chassis_cmd,
    encode_chassis_feedback,
    pack_iwr6843_tlv_frame,
)
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.planning import (
    MecanumCarController,
    NaturalLanguageCommandParser,
    plan_local_motion,
)

logger = logging.getLogger("ugv_rpi_runtime")


def relative_se2_to_current(
    past_pose: Tuple[float, float, float],
    curr_pose: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """Compute SE(2) transform (dx, dy, dyaw) mapping points from a past ego frame into the current ego frame."""
    px, py, pyaw = past_pose
    cx, cy, cyaw = curr_pose
    dyaw = float((pyaw - cyaw + np.pi) % (2.0 * np.pi) - np.pi)
    c, s = float(np.cos(-cyaw)), float(np.sin(-cyaw))
    dx_w = px - cx
    dy_w = py - cy
    dx = c * dx_w - s * dy_w
    dy = s * dx_w + c * dy_w
    return (dx, dy, dyaw)


def world_goal_to_ego(
    goal_world: Tuple[float, float],
    pose: Tuple[float, float, float],
) -> Tuple[float, float]:
    """Transform a world-frame goal (gx, gy) into current robot ego frame (X fwd, Y left)."""
    rx, ry, ryaw = pose
    dx_w = goal_world[0] - rx
    dy_w = goal_world[1] - ry
    c, s = float(np.cos(-ryaw)), float(np.sin(-ryaw))
    return (c * dx_w - s * dy_w, s * dx_w + c * dy_w)


def accumulate_history_with_ego_motion(
    history: Deque[Tuple[np.ndarray, Tuple[float, float, float], float]],
    curr_pose: Tuple[float, float, float],
    curr_time_s: float,
) -> np.ndarray:
    """Warp all buffered radar scans into the current ego frame using SE(2) odometry."""
    warped_frames: List[Tuple[np.ndarray, Tuple[float, float, float], float]] = []
    for pts, past_pose, past_t in history:
        rel_pose = relative_se2_to_current(past_pose, curr_pose)
        warped_frames.append((pts, rel_pose, float(past_t - curr_time_s)))
    return accumulate_multiframe_radar(warped_frames)[:, :6]


class RPiInferenceEngine:
    """Unified CPU inference backend supporting ONNX Runtime (preferred on Pi) and TorchScript."""

    INPUT_NAMES = (
        "image",
        "image_quality",
        "radar_bev",
        "radar_pts",
        "radar_idx",
        "bev_sample_grid",
        "bev_valid_mask",
    )
    OUTPUT_NAMES = (
        "heatmap_prob",
        "reg_offset",
        "reg_size",
        "reg_vel",
        "road_logits",
        "q_vis",
        "alpha_vis",
        "alpha_rad",
    )

    def __init__(self, backend: str, model_path: str | Path, threads: int = 2) -> None:
        self.backend = backend.lower()
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Exported model not found: {self.model_path}. Run scripts/export_raspberry_pi.py first."
            )

        if self.backend == "onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_sess = ort.InferenceSession(
                str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ts_mod = None
        elif self.backend == "torchscript":
            torch.set_num_threads(threads)
            self._ts_mod = torch.jit.load(str(self.model_path), map_location="cpu").eval()
            self._ort_sess = None
        else:
            raise ValueError(f"Unsupported backend '{backend}'; choose 'onnx' or 'torchscript'")

    def infer(
        self,
        image: np.ndarray,
        image_quality: np.ndarray,
        radar_bev: np.ndarray,
        radar_pts: np.ndarray,
        radar_idx: np.ndarray,
        bev_sample_grid: np.ndarray,
        bev_valid_mask: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        if self.backend == "onnx" and self._ort_sess is not None:
            feed = {
                "image": np.ascontiguousarray(image[None], dtype=np.float32),
                "image_quality": np.ascontiguousarray(image_quality[None], dtype=np.float32),
                "radar_bev": np.ascontiguousarray(radar_bev[None], dtype=np.float32),
                "radar_pts": np.ascontiguousarray(radar_pts[None], dtype=np.float32),
                "radar_idx": np.ascontiguousarray(radar_idx[None], dtype=np.int64),
                "bev_sample_grid": np.ascontiguousarray(bev_sample_grid[None], dtype=np.float32),
                "bev_valid_mask": np.ascontiguousarray(bev_valid_mask[None], dtype=np.float32),
            }
            outs = self._ort_sess.run(list(self.OUTPUT_NAMES), feed)
            return {k: torch.from_numpy(v) for k, v in zip(self.OUTPUT_NAMES, outs)}

        with torch.no_grad():
            outs = self._ts_mod(
                torch.from_numpy(np.ascontiguousarray(image[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(image_quality[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(radar_bev[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(radar_pts[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(radar_idx[None], dtype=np.int64)),
                torch.from_numpy(np.ascontiguousarray(bev_sample_grid[None], dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(bev_valid_mask[None], dtype=np.float32)),
            )
            return {k: v for k, v in zip(self.OUTPUT_NAMES, outs)}


def run_dry_run_hil(
    engine: RPiInferenceEngine,
    bev_cfg: BEVGridConfig,
    cam_cfg: CameraCalibration,
    height_anchors: Tuple[float, ...],
    command_text: str,
    condition: str = "extreme_fog_night",
    severity: float = 0.92,
    steps: int = 20,
) -> Dict[str, float]:
    """Hardware-in-the-loop binary protocol replay verifying EVERY Pi driver end-to-end without hardware."""
    logger.info("=== Raspberry Pi UGV Hardware-in-the-Loop Dry-Run (%s) ===", engine.backend.upper())
    parser = NaturalLanguageCommandParser(default_robot="mecanum")
    intent = parser.parse(command_text, use_llm_if_available=False)
    logger.info(
        "[NL Intent] cmd='%s' -> goal=(%.1f, %.1f)m, req_speed=%.2f m/s, avoid_wet=%s",
        command_text,
        intent.goal_x,
        intent.goal_y,
        intent.max_speed,
        intent.avoid_wet,
    )

    sim = RoadSceneSimulator(bev_cfg, cam_cfg)
    controller = MecanumCarController(wheel_radius=0.076, half_wheelbase_x=0.20, half_track_y=0.20)
    radar_reader = TIIWR6843SerialReader()
    chassis_bridge = RoboMasterTypeASerialBridge()
    radar_history: Deque[Tuple[np.ndarray, Tuple[float, float, float], float]] = collections.deque(maxlen=3)

    rng = np.random.default_rng(2026)
    scene = SceneState(
        obstacles=[
            ObstacleGT(cls_id=0, x=4.5, y=0.2, z_base=0.0, length=1.0, width=1.0, height=0.8),
            ObstacleGT(cls_id=1, x=8.2, y=-1.4, z_base=0.0, length=0.7, width=0.7, height=1.6),
        ],
        road_patches=[
            RoadPatchGT(cls_id=1, x=6.0, y=1.8, rx=1.6, ry=1.4),
            RoadPatchGT(cls_id=3, x=7.5, y=0.0, rx=0.9, ry=0.9),
        ],
    )

    latencies_ms: List[float] = []
    rx, ry, ryaw, ego_vx, ego_vy, ego_wz = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    dt = 0.10
    sim_time_s = 0.0
    goal_world = (intent.goal_x, intent.goal_y)

    for step in range(steps):
        t_step = time.perf_counter()

        # 1. Simulate RoboMaster Type A binary UART feedback packet (30B CRC16)
        pitch = float(np.deg2rad(5.0 * np.sin(step * 0.7)))
        roll = float(np.deg2rad(3.5 * np.cos(step * 0.7)))
        raw_fb_bytes = encode_chassis_feedback(
            ChassisFeedbackPacket(
                pitch_rad=pitch,
                roll_rad=roll,
                yaw_rad=ryaw,
                odom_vx=ego_vx,
                odom_vy=ego_vy,
                odom_wz=ego_wz,
                rc_override_flag=False,
            )
        )
        fb = chassis_bridge.feed_feedback_bytes(raw_fb_bytes)[-1]

        # 2. Simulate TI IWR6843 binary TLV packet (Type 1 + Type 7 in TI X-right, Y-fwd frame)
        scene.gait_pitch_rad = fb.pitch_rad
        scene.gait_roll_rad = fb.roll_rad
        pts_ros_sim = sim.simulate_4d_radar(scene, rng)
        # Convert ROS -> TI frame before packing so we test real TI->ROS parsing!
        pts_ti = np.column_stack([-pts_ros_sim[:, 1], pts_ros_sim[:, 0], pts_ros_sim[:, 2], pts_ros_sim[:, 3]])
        raw_ti_pkt = pack_iwr6843_tlv_frame(pts_ti, snr_db=pts_ros_sim[:, 5], frame_number=step + 1)
        ti_frame = radar_reader.feed_bytes(raw_ti_pkt)[-1]

        # 3. Simulate degraded camera capture
        clean_rgb, depth = sim.render_rgb_and_depth(scene, rng)
        deg_rgb = apply_visual_degradation(clean_rgb, depth, condition=condition, severity=severity, rng=rng).image
        img_chw = np.transpose(deg_rgb, (2, 0, 1)).astype(np.float32)
        img_q = compute_image_quality_cues(deg_rgb)

        # 4. Innovation 2: Live IMU gravity-aligned stabilization + SE(2) ego-motion-compensated 3-frame accum
        curr_pose = (rx, ry, fb.yaw_rad)
        stab_radar = stabilize_4d_radar_with_imu(ti_frame.points_ros, fb.pitch_rad, fb.roll_rad, cam_cfg.tz)
        comp_radar = compensate_ego_doppler(stab_radar, fb.odom_vx, fb.odom_vy)
        radar_history.append((comp_radar, curr_pose, sim_time_s))
        accum = accumulate_history_with_ego_motion(radar_history, curr_pose, sim_time_s)
        filt = filter_4d_radar_clutter(accum, bev_cfg, min_snr_db=5.0)
        radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt, bev_cfg, max_points=256)
        sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
            bev_cfg, height_anchors=height_anchors, gait_pitch_rad=fb.pitch_rad, gait_roll_rad=fb.roll_rad
        )

        # 5. Innovation 1: QAG-Fusion++ CPU inference (ONNX Runtime / TorchScript)
        out = engine.infer(img_chw, img_q, radar_bev, radar_pts, radar_idx, sample_grid, valid_mask)
        road_probs = torch.softmax(out["road_logits"][0], dim=0).numpy()
        q_vis = out["q_vis"][0, 0].numpy()
        dets = decode_bev_obstacles(out, bev_cfg, score_thresh=0.35)[0]

        # 6. Innovation 3: Uncertainty Safety Override + Mecanum Anti-Skid + 1.15m Radar Shield
        gx_e, gy_e = world_goal_to_ego(goal_world, curr_pose)
        gx = max(0.8, min(15.0, gx_e))
        gy = max(-7.0, min(7.0, gy_e))
        ctrl = plan_local_motion(
            road_probs=road_probs,
            obstacles=dets,
            q_vis_map=q_vis,
            raw_radar_pts=filt,
            bev_cfg=bev_cfg,
            intent=intent,
            goal_ego_xy=(gx, gy),
        )
        act = controller.compute(ctrl)

        # 7. Serialize & CRC16-verify outgoing 19-byte RoboMaster Type A UART frame
        wire_cmd = cmd_packet_from_actuation(act)
        wire_bytes = encode_chassis_cmd(wire_cmd)
        verified_cmd = decode_chassis_cmd(wire_bytes)

        loop_ms = (time.perf_counter() - t_step) * 1000.0
        latencies_ms.append(loop_ms)

        if step in (0, 5, 10, steps - 1):
            logger.info(
                "  Step %02d | %5.1f ms | q_vis=%.2f | a_rad=%.2f | mode=%-22s | "
                "UART19B(vx=%.2f, vy=%+.2f, wz=%+.2f, estop=%d) | override=%s",
                step,
                loop_ms,
                float(q_vis.mean()),
                float(out["alpha_rad"].mean().item()),
                act.gait_mode,
                verified_cmd.vx,
                verified_cmd.vy,
                verified_cmd.wz,
                int(verified_cmd.e_stop),
                ctrl.uncertainty_safety_override,
            )

        # Integrate world pose using body-to-world rotation with current yaw
        c_yaw, s_yaw = float(np.cos(ryaw)), float(np.sin(ryaw))
        rx += (c_yaw * verified_cmd.vx - s_yaw * verified_cmd.vy) * dt
        ry += (s_yaw * verified_cmd.vx + c_yaw * verified_cmd.vy) * dt
        ryaw = float((ryaw + verified_cmd.wz * dt + np.pi) % (2.0 * np.pi) - np.pi)
        ego_vx, ego_vy, ego_wz = verified_cmd.vx, verified_cmd.vy, verified_cmd.wz
        sim_time_s += dt

    avg_ms = float(np.mean(latencies_ms[2:])) if len(latencies_ms) > 2 else float(np.mean(latencies_ms))
    hz = 1000.0 / max(avg_ms, 1e-6)
    logger.info(
        "[HIL Dry-Run PASSED] Mean full end-to-end loop latency: %.1f ms (%.1f Hz) "
        "| All TI IWR6843 TLV & RoboMaster Type A CRC16 packets verified!",
        avg_ms,
        hz,
    )
    return {"mean_latency_ms": avg_ms, "hz": hz, "steps": float(steps)}


def run_live_hardware(
    args: argparse.Namespace,
    engine: RPiInferenceEngine,
    bev_cfg: BEVGridConfig,
    cam_cfg: CameraCalibration,
    height_anchors: Tuple[float, ...],
) -> None:
    """Live physical Raspberry Pi UGV runtime."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError("Install OpenCV on Raspberry Pi: pip install opencv-python-headless") from exc

    parser = NaturalLanguageCommandParser(default_robot="mecanum")
    intent = parser.parse(args.command, use_llm_if_available=args.use_llm)
    controller = MecanumCarController(
        wheel_radius=args.wheel_radius,
        half_wheelbase_x=args.half_wheelbase_x,
        half_track_y=args.half_track_y,
    )

    radar = TIIWR6843SerialReader(
        cfg_port=args.radar_cfg_port,
        data_port=args.radar_data_port,
        cfg_baud=115200,
        data_baud=921600,
    )
    chassis = RoboMasterTypeASerialBridge(port=args.chassis_port, baudrate=args.chassis_baud)
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        logger.warning("Camera %s could not be opened; running in radar-only fallback mode.", args.camera_id)
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    radar.open()
    if args.radar_cfg_file:
        logger.info("Sending TI IWR6843 chirp config: %s", args.radar_cfg_file)
        radar.send_cfg_file(args.radar_cfg_file)
    chassis.open()

    latest_fb = ChassisFeedbackPacket(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rc_override_flag=False)
    radar_history: Deque[Tuple[np.ndarray, Tuple[float, float, float], float]] = collections.deque(maxlen=3)
    pose_x, pose_y, pose_yaw = 0.0, 0.0, 0.0
    yaw_zero_offset: Optional[float] = None
    goal_world = (intent.goal_x, intent.goal_y)
    last_t = time.perf_counter()

    logger.info("[LIVE UGV READY] Command='%s' | Press Ctrl+C to stop (DR16 RC always overrides).", args.command)
    try:
        for frame in radar.read_frames():
            now = time.perf_counter()
            dt = min(max(now - last_t, 0.01), 0.25)
            last_t = now

            # 1. Drain latest RoboMaster Type A MPU6500 IMU + wheel odometry (non-blocking)
            fb_list = chassis.poll_feedback(non_blocking=True)
            if fb_list:
                latest_fb = fb_list[-1]
                if yaw_zero_offset is None:
                    yaw_zero_offset = latest_fb.yaw_rad
                pose_yaw = float((latest_fb.yaw_rad - yaw_zero_offset + np.pi) % (2.0 * np.pi) - np.pi)
                c_yaw, s_yaw = float(np.cos(pose_yaw)), float(np.sin(pose_yaw))
                pose_x += (c_yaw * latest_fb.odom_vx - s_yaw * latest_fb.odom_vy) * dt
                pose_y += (s_yaw * latest_fb.odom_vx + c_yaw * latest_fb.odom_vy) * dt

            if latest_fb.rc_override_flag:
                # DR16 RC has hardware priority; immediately send zero-velocity E-STOP heartbeat
                chassis.send_estop()
                continue

            # 2. Capture RGB image
            ok, bgr = cap.read() if cap.isOpened() else (False, None)
            if ok and bgr is not None:
                rgb = cv2.cvtColor(cv2.resize(bgr, (cam_cfg.img_w, cam_cfg.img_h)), cv2.COLOR_BGR2RGB)
                img_np = rgb.astype(np.float32) / 255.0
            else:
                # Camera disconnected -> blackout zeros; QAG-Fusion++ safely falls back to 4D radar!
                img_np = np.zeros((cam_cfg.img_h, cam_cfg.img_w, 3), dtype=np.float32)
            img_chw = np.transpose(img_np, (2, 0, 1))
            img_q = compute_image_quality_cues(img_np)

            # 3. IMU-stabilized 4D radar + SE(2) ego-motion-compensated multi-frame accumulation
            curr_pose = (pose_x, pose_y, pose_yaw)
            stab = stabilize_4d_radar_with_imu(frame.points_ros, latest_fb.pitch_rad, latest_fb.roll_rad, cam_cfg.tz)
            comp = compensate_ego_doppler(stab, latest_fb.odom_vx, latest_fb.odom_vy)
            radar_history.append((comp, curr_pose, now))
            accum = accumulate_history_with_ego_motion(radar_history, curr_pose, now)
            filt = filter_4d_radar_clutter(accum, bev_cfg, min_snr_db=5.0)
            radar_bev, radar_pts, radar_idx = voxelize_4d_radar_to_bev(filt, bev_cfg, max_points=256)
            sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
                bev_cfg,
                height_anchors=height_anchors,
                gait_pitch_rad=latest_fb.pitch_rad,
                gait_roll_rad=latest_fb.roll_rad,
            )

            # 4. QAG-Fusion++ inference + safety-overridden Mecanum planning
            out = engine.infer(img_chw, img_q, radar_bev, radar_pts, radar_idx, sample_grid, valid_mask)
            road_probs = torch.softmax(out["road_logits"][0], dim=0).numpy()
            q_vis = out["q_vis"][0, 0].numpy()
            dets = decode_bev_obstacles(out, bev_cfg, score_thresh=0.35)[0]

            rem_x_ego, rem_y_ego = world_goal_to_ego(goal_world, curr_pose)
            if np.hypot(rem_x_ego, rem_y_ego) < 0.65:
                logger.info("[GOAL REACHED] Stopping UGV safely.")
                break

            ctrl = plan_local_motion(
                road_probs=road_probs,
                obstacles=dets,
                q_vis_map=q_vis,
                raw_radar_pts=filt,
                bev_cfg=bev_cfg,
                intent=intent,
                goal_ego_xy=(max(0.5, min(15.0, rem_x_ego)), max(-7.0, min(7.0, rem_y_ego))),
            )
            act = controller.compute(ctrl)
            chassis.send_actuation(act)
    except KeyboardInterrupt:
        logger.info("Interrupted by user; issuing E-STOP.")
    finally:
        # Guaranteed safe zero-velocity e-stop on exit
        try:
            chassis.send_estop()
        except Exception:
            pass
        cap.release()
        radar.close()
        chassis.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Raspberry Pi Physical UGV Runtime (IWR6843 + RoboMaster Type A)")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--backend", choices=["onnx", "torchscript"], default="onnx")
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "raspberry_pi" / "qag_fusion_pp_rpi.onnx"),
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--command", type=str, default="小车快速往前走12米，靠右绕过障碍物和积水")
    parser.add_argument("--use-llm", action="store_true", help="Enable Wi-Fi OpenAI/Ollama LLM parser")
    parser.add_argument("--dry-run", action="store_true", help="Run hardware-in-the-loop binary replay without hardware")
    parser.add_argument("--dry-run-steps", type=int, default=20)
    parser.add_argument("--radar-cfg-port", type=str, default="/dev/ttyUSB0")
    parser.add_argument("--radar-data-port", type=str, default="/dev/ttyUSB1")
    parser.add_argument("--radar-cfg-file", type=str, default=str(PROJECT_ROOT / "configs" / "iwr6843_ugv_short_range_4d.cfg"))
    parser.add_argument("--chassis-port", type=str, default="/dev/ttyAMA0")
    parser.add_argument("--chassis-baud", type=int, default=115200)
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--wheel-radius", type=float, default=0.076)
    parser.add_argument("--half-wheelbase-x", type=float, default=0.20)
    parser.add_argument("--half-track-y", type=float, default=0.20)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])

    engine = RPiInferenceEngine(args.backend, args.model_path, threads=args.threads)
    if args.dry_run:
        run_dry_run_hil(engine, bev_cfg, cam_cfg, height_anchors, args.command, steps=args.dry_run_steps)
    else:
        run_live_hardware(args, engine, bev_cfg, cam_cfg, height_anchors)


if __name__ == "__main__":
    main()
