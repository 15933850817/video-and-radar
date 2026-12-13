"""End-to-end unit and integration tests for radar4d_vision_nav including QAG-Fusion++,
IMU walking-robot stabilization, and modality-uncertainty language safety override.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from radar4d_nav.data.dataset import ACDCQualityAdapter, SyntheticRadar4DDataset
from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.radar4d_processing import (
    accumulate_multiframe_radar,
    compensate_ego_doppler,
    filter_4d_radar_clutter,
    stabilize_4d_radar_with_imu,
    voxelize_4d_radar_to_bev,
)
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration, imu_body_to_level_rotation
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet
from radar4d_nav.models.heads import decode_bev_obstacles
from radar4d_nav.hardware import (
    ChassisCommandPacket,
    ChassisFeedbackPacket,
    RoboMasterTypeASerialBridge,
    TIIWR6843SerialReader,
    cmd_packet_from_actuation,
    decode_chassis_cmd,
    decode_chassis_feedback,
    encode_chassis_cmd,
    encode_chassis_feedback,
    pack_iwr6843_tlv_frame,
    parse_iwr6843_tlv_frame,
)
from radar4d_nav.planning.controller import (
    DifferentialCarController,
    MecanumCarController,
    QuadrupedController,
)
from radar4d_nav.planning.nl_parser import NaturalLanguageCommandParser
from radar4d_nav.planning.planner import ControlOutput, check_radar_emergency_shield, plan_local_motion
from radar4d_nav.training.losses import MultiTaskFusionLoss


def test_calibration_and_imu_stabilization() -> None:
    bev = BEVGridConfig()
    cam = CameraCalibration()
    u, v, z_c = cam.project_ego_to_image(np.array([[6.0, 0.0, 0.35]], dtype=np.float32))
    assert z_c[0] > 5.0
    assert abs(u[0] - cam.cx) < 1.0

    # Verify IMU stabilization is exact inverse of body-frame tilt
    pitch = float(np.deg2rad(8.0))
    roll = float(np.deg2rad(-6.0))
    R_b2l = imu_body_to_level_rotation(pitch, roll)
    assert np.allclose(R_b2l @ R_b2l.T, np.eye(3), atol=1e-5)

    pts_level = np.array([[5.0, 1.0, -0.20, 0.0, 5.0, 15.0]], dtype=np.float32)
    pivot = np.array([0.0, 0.0, cam.tz], dtype=np.float32)
    pts_body = pts_level.copy()
    pts_body[:, :3] = (pts_level[:, :3] - pivot) @ R_b2l + pivot  # R_l2b^T = R_b2l
    pts_recovered = stabilize_4d_radar_with_imu(pts_body, pitch, roll, sensor_mount_z=cam.tz)
    assert np.allclose(pts_recovered[:, :3], pts_level[:, :3], atol=1e-4)

    sample_grid, valid_mask = cam.build_bev_projection_grid(
        bev, gait_pitch_rad=pitch, gait_roll_rad=roll
    )
    assert sample_grid.shape == (4, bev.grid_h, bev.grid_w, 2)
    assert valid_mask.mean() > 0.20


def test_4d_radar_processing_and_doppler_compensation() -> None:
    bev = BEVGridConfig()
    raw = np.array([[5.0, 0.0, 0.5, -1.5, 10.0, 20.0]], dtype=np.float32)
    comp = compensate_ego_doppler(raw, ego_vx=1.5, ego_vy=0.0)
    assert abs(comp[0, 3]) < 1e-2

    accum = accumulate_multiframe_radar([(comp, (0.0, 0.0, 0.0), 0.0), (comp, (0.2, 0.0, 0.0), -0.1)])
    assert accum.shape == (2, 7)

    filt = filter_4d_radar_clutter(comp, bev, min_snr_db=5.0)
    bev_stats, pts, idx = voxelize_4d_radar_to_bev(filt, bev, max_points=64)
    assert bev_stats.shape == (12, bev.grid_h, bev.grid_w)
    assert pts.shape == (64, 9)
    assert idx.shape == (64, 2)
    assert bev_stats[0].sum() == 1.0


def test_visual_degradation_and_quality_cues() -> None:
    img = np.full((64, 128, 3), 0.5, dtype=np.float32)
    depth = np.full((64, 128), 8.0, dtype=np.float32)
    for cond in ("clean", "night", "fog", "glare", "blur", "occlusion", "extreme_fog_night"):
        res = apply_visual_degradation(img, depth, cond, severity=0.85, rng=np.random.default_rng(0))
        assert res.image.shape == (64, 128, 3)
        assert 0.0 <= float(res.image.min()) <= float(res.image.max()) <= 1.0
        q = compute_image_quality_cues(res.image)
        assert q.shape == (4, 64, 128)


@pytest.mark.parametrize(
    "mode", ["vision_only", "radar_only", "naive_concat", "adaptive_gated", "qag_fusion_pp"]
)
def test_all_fusion_modes_forward_backward(mode: str) -> None:
    bev = BEVGridConfig()
    cam = CameraCalibration()
    ds = SyntheticRadar4DDataset(
        num_samples=4,
        bev_cfg=bev,
        cam_cfg=cam,
        mode="train",
        seed=7,
        enable_gait_oscillation=True,
        use_imu_stabilization=True,
    )
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))

    model = Radar4DVisionBEVNet(bev, cam, fusion_mode=mode, feat_dim=16)
    loss_fn = MultiTaskFusionLoss(
        use_quality_aux=(mode == "adaptive_gated"),
        use_self_supervised_unc=(mode == "qag_fusion_pp"),
    )

    out = model(
        batch["image"],
        batch["image_quality"],
        batch["radar_bev"],
        batch["radar_pts"],
        batch["radar_idx"],
        bev_sample_grid=batch["bev_sample_grid"],
        bev_valid_mask=batch["bev_valid_mask"],
    )
    assert out["heatmap_logits"].shape == (2, 3, 32, 32)
    assert out["road_logits"].shape == (2, 5, 32, 32)
    assert out["alpha_vis"].shape == (2, 1, 32, 32)
    if mode == "qag_fusion_pp":
        assert "vis_log_var" in out
        assert "ghost_suppress_map" in out
        assert "wet_blindness_map" in out

    losses = loss_fn(out, batch)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    dets = decode_bev_obstacles(out, bev, score_thresh=0.1)
    assert len(dets) == 2


def test_nl_parser_uncertainty_override_and_controllers() -> None:
    parser = NaturalLanguageCommandParser()
    # Aggressive fast command + avoid water -> should trigger uncertainty safety override in low vis!
    intent_fast = parser.parse("机器狗快速往前走10米，靠右绕过障碍物和积水", use_llm_if_available=False)
    assert intent_fast.robot_type == "quadruped"
    assert intent_fast.max_speed >= 1.4
    assert intent_fast.avoid_wet is True

    intent_stop = parser.parse("紧急停止！", use_llm_if_available=False)
    assert intent_stop.stop_immediately is True

    close_pts = np.array(
        [
            [0.8, 0.0, 0.5, 0.0, 15.0, 22.0],
            [0.85, 0.1, 0.6, 0.0, 14.0, 20.0],
            [0.9, -0.1, 0.4, 0.0, 12.0, 18.0],
        ],
        dtype=np.float32,
    )
    assert check_radar_emergency_shield(close_pts, stop_dist=1.15) is True

    bev = BEVGridConfig()
    road_probs = np.zeros((5, bev.grid_h, bev.grid_w), dtype=np.float32)
    road_probs[0] = 1.0  # Radar sees dry road (blind to potential wet puddles!)
    q_vis_dark = np.full((bev.grid_h, bev.grid_w), 0.12, dtype=np.float32)  # Severe visual degradation

    ctrl = plan_local_motion(
        road_probs=road_probs,
        obstacles=[],
        q_vis_map=q_vis_dark,
        raw_radar_pts=np.zeros((0, 6), dtype=np.float32),
        bev_cfg=bev,
        intent=intent_fast,
        goal_ego_xy=(10.0, -2.0),
    )
    assert ctrl.uncertainty_safety_override is True
    assert ctrl.wet_blindness_risk > 0.80

    dog_act = QuadrupedController().compute(ctrl)
    assert dog_act.gait_mode == "SLIP_GUARD_CAUTIOUS"
    assert dog_act.linear_x <= 0.66  # Aggressive 1.45 m/s safely overridden!

    car_act = DifferentialCarController().compute(ctrl)
    assert car_act.gait_mode == "SLIP_SAFE_CAUTIOUS"
    assert car_act.linear_x <= 0.66

    mec_act = MecanumCarController().compute(ctrl, desired_vy=0.40)
    assert mec_act.gait_mode == "MECANUM_SLIP_SAFE"
    assert mec_act.linear_x <= 0.66
    assert abs(mec_act.linear_y) <= 0.13  # 0.40 * 0.30 lateral skid damping


def test_mecanum_controller_kinematics_and_anti_skid() -> None:
    mec = MecanumCarController(wheel_radius=0.076, half_wheelbase_x=0.20, half_track_y=0.20)

    # Pure forward -> all 4 wheels identical
    fl, fr, rl, rr = mec.inverse_kinematics(1.0, 0.0, 0.0)
    assert np.allclose([fl, fr, rl, rr], [fl] * 4, atol=1e-5)

    # Pure left strafe (+Y) -> FL/RR negative, FR/RL positive (X-config rollers)
    fl, fr, rl, rr = mec.inverse_kinematics(0.0, 0.5, 0.0)
    assert fl < 0 and rr < 0 and fr > 0 and rl > 0
    assert np.isclose(abs(fl), abs(fr), atol=1e-5)

    # Wet surface -> sharp lateral vy damping (0.25x) to avoid Mecanum roller slip
    dummy_cost = np.zeros((32, 32), dtype=np.float32)
    wet_ctrl = ControlOutput(
        v=1.0,
        omega=0.6,
        emergency_brake=False,
        ahead_road_class=1,
        path_world=[],
        costmap=dummy_cost,
        wet_blindness_risk=0.15,
        uncertainty_safety_override=False,
    )
    act = mec.compute(wet_ctrl, desired_vy=0.40)
    assert act.gait_mode == "MECANUM_WET_ANTI_SKID"
    assert np.isclose(act.linear_x, 0.65, atol=1e-4)
    assert np.isclose(act.linear_y, 0.10, atol=1e-4)
    assert np.isclose(act.angular_z, 0.42, atol=1e-4)

    # Emergency brake zeros all 4 wheels
    ebrake_ctrl = ControlOutput(
        v=1.0, omega=0.5, emergency_brake=True, ahead_road_class=0, path_world=[], costmap=dummy_cost
    )
    e_act = mec.compute(ebrake_ctrl, desired_vy=0.3)
    assert e_act.emergency_brake is True
    assert e_act.gait_mode == "EMERGENCY_BRAKE"
    assert (e_act.wheel_fl_radps, e_act.wheel_fr_radps, e_act.wheel_rl_radps, e_act.wheel_rr_radps) == (
        0.0,
        0.0,
        0.0,
        0.0,
    )


def test_ti_iwr6843_tlv_parser_and_coordinate_conversion() -> None:
    # TI frame: X_ti = +1.5 (right), Y_ti = +4.0 (forward), Z_ti = -0.15 (pothole below sensor), doppler = -0.5
    pts_ti = np.array(
        [
            [1.5, 4.0, -0.15, -0.5],
            [-2.0, 6.5, 0.45, 0.0],
        ],
        dtype=np.float32,
    )
    snr_db = np.array([18.5, 22.0], dtype=np.float32)
    noise_db = np.array([42.0, 41.5], dtype=np.float32)

    raw_pkt = pack_iwr6843_tlv_frame(pts_ti, snr_db=snr_db, noise_db=noise_db, frame_number=42)
    frame = parse_iwr6843_tlv_frame(raw_pkt)

    assert frame.frame_number == 42
    assert frame.num_detected_obj == 2
    assert frame.points_ros.shape == (2, 6)
    # Verify exact TI -> ISO/ROS swap: X_ros = +Y_ti, Y_ros = -X_ti, Z_ros = +Z_ti
    assert np.allclose(frame.points_ros[0, :4], [4.0, -1.5, -0.15, -0.5], atol=1e-4)
    assert np.allclose(frame.points_ros[1, :4], [6.5, 2.0, 0.45, 0.0], atol=1e-4)
    assert np.allclose(frame.points_ros[:, 5], [18.5, 22.0], atol=0.11)
    assert np.allclose(frame.noise_db, [42.0, 41.5], atol=0.11)

    # Verify streaming reader handles leading garbage + split chunks + feeds BEV pipeline directly
    reader = TIIWR6843SerialReader()
    stream = b"\xde\xad\xbe\xef" + raw_pkt
    f1 = reader.feed_bytes(stream[:25])
    assert f1 == []
    f2 = reader.feed_bytes(stream[25:])
    assert len(f2) == 1
    assert f2[0].frame_number == 42

    bev = BEVGridConfig()
    filt = filter_4d_radar_clutter(f2[0].points_ros, bev, min_snr_db=5.0)
    bev_stats, _, _ = voxelize_4d_radar_to_bev(filt, bev, max_points=64)
    assert bev_stats[0].sum() == 2.0


def test_robomaster_type_a_uart_protocol() -> None:
    cmd = ChassisCommandPacket(vx=0.65, vy=-0.12, wz=0.35, drive_mode_id=3, e_stop=False)
    raw_cmd = encode_chassis_cmd(cmd)
    assert len(raw_cmd) == 19
    dec_cmd = decode_chassis_cmd(raw_cmd)
    assert np.isclose(dec_cmd.vx, 0.65, atol=1e-5)
    assert np.isclose(dec_cmd.vy, -0.12, atol=1e-5)
    assert np.isclose(dec_cmd.wz, 0.35, atol=1e-5)
    assert dec_cmd.drive_mode_id == 3
    assert dec_cmd.e_stop is False

    # Bit flip must fail CRC16 check
    corrupted = bytearray(raw_cmd)
    corrupted[5] ^= 0x01
    with pytest.raises(ValueError, match="CRC16"):
        decode_chassis_cmd(bytes(corrupted))

    # Feedback frame round-trip + streaming parser
    fb = ChassisFeedbackPacket(
        pitch_rad=0.09,
        roll_rad=-0.05,
        yaw_rad=1.20,
        odom_vx=0.62,
        odom_vy=-0.10,
        odom_wz=0.33,
        rc_override_flag=True,
    )
    raw_fb = encode_chassis_feedback(fb)
    assert len(raw_fb) == 30
    dec_fb = decode_chassis_feedback(raw_fb)
    assert np.isclose(dec_fb.pitch_rad, 0.09, atol=1e-5)
    assert np.isclose(dec_fb.roll_rad, -0.05, atol=1e-5)
    assert dec_fb.rc_override_flag is True

    bridge = RoboMasterTypeASerialBridge()
    noisy = b"\x00\xff\xaa\x00" + raw_fb
    assert bridge.feed_feedback_bytes(noisy[:12]) == []
    parsed = bridge.feed_feedback_bytes(noisy[12:])
    assert len(parsed) == 1
    assert parsed[0].rc_override_flag is True

    # Actuation -> wire command mapping
    mec = MecanumCarController()
    act = mec.compute(
        ControlOutput(
            v=1.2,
            omega=0.2,
            emergency_brake=False,
            ahead_road_class=0,
            path_world=[],
            costmap=np.zeros((32, 32), dtype=np.float32),
            wet_blindness_risk=0.9,
            uncertainty_safety_override=True,
        ),
        desired_vy=0.2,
    )
    wire_pkt = cmd_packet_from_actuation(act)
    assert wire_pkt.drive_mode_id == 3  # MECANUM_SLIP_SAFE
    assert wire_pkt.vx <= 0.66


def test_public_benchmark_rasterizer_and_ap() -> None:
    from radar4d_nav.data.public_benchmarks import (
        PublicGTBox3D,
        compute_bev_ap,
        rasterize_bev_detection_targets,
    )
    from radar4d_nav.models.heads import DetectedObstacle

    bev = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
    gts = [PublicGTBox3D(cls_id=0, x=20.4, y=-3.2, z=-1.0, length=4.2, width=1.9, height=1.6)]
    t = rasterize_bev_detection_targets(gts, bev, num_classes=3)
    assert t["heatmap"].shape == (3, 48, 48)
    assert float(t["heatmap"][0].max()) == 1.0
    assert (t["road_mask"] == -100).all()

    preds = [
        (0, DetectedObstacle(cls_id=0, score=0.95, x=20.6, y=-3.1, length=4.1, width=1.9, height=1.6, vx=0, vy=0)),
        (0, DetectedObstacle(cls_id=0, score=0.40, x=45.0, y=10.0, length=4.0, width=1.8, height=1.5, vx=0, vy=0)),
    ]
    res = compute_bev_ap(preds, {0: gts}, dist_thresh=2.0, class_filter=0)
    assert np.isclose(res["ap"], 1.0, atol=1e-4)
    assert np.isclose(res["f1"], 1.0, atol=1e-4)


def test_acdc_adapter_empty_graceful(tmp_path) -> None:
    ds = ACDCQualityAdapter(str(tmp_path))
    assert len(ds) == 0


def test_ti_iwr6843_resync_nan_filtering_and_cfg_physics() -> None:
    import struct
    from pathlib import Path

    from radar4d_nav.hardware.ti_iwr6843 import HEADER_STRUCT, TI_MAGIC_WORD

    # 1. NaN/Inf points from UART bit flips must be dropped cleanly
    pts_ti = np.array(
        [
            [1.0, 3.0, 0.2, 0.0],
            [np.nan, 4.0, 0.1, 0.0],
            [0.5, np.inf, 0.1, 0.0],
        ],
        dtype=np.float32,
    )
    pkt_nan = pack_iwr6843_tlv_frame(pts_ti, frame_number=7)
    frame = parse_iwr6843_tlv_frame(pkt_nan)
    assert frame.points_ros.shape == (1, 6)
    assert np.isfinite(frame.points_ros).all()

    # 2. Corrupted magic-word packet with bogus huge length must resync to next valid frame
    valid_pkt = pack_iwr6843_tlv_frame(np.array([[0.2, 2.5, 0.1, -0.3]], dtype=np.float32), frame_number=99)
    bogus_hdr = HEADER_STRUCT.pack(TI_MAGIC_WORD, 1, 999999, 0, 1, 0, 0, 0, 0)
    reader = TIIWR6843SerialReader()
    frames = reader.feed_bytes(bogus_hdr + valid_pkt)
    assert len(frames) == 1
    assert frames[0].frame_number == 99

    # 3. Verify physical chirp timing validity of configs/iwr6843_ugv_short_range_4d.cfg
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "iwr6843_ugv_short_range_4d.cfg"
    profile_line = next(
        ln.strip() for ln in cfg_path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("profileCfg")
    )
    toks = profile_line.split()
    start_ghz = float(toks[2])
    adc_start_us = float(toks[4])
    ramp_end_us = float(toks[5])
    slope_mhz_us = float(toks[8])
    num_adc = int(toks[10])
    fs_ksps = float(toks[11])
    sample_time_us = num_adc / (fs_ksps / 1000.0)
    assert adc_start_us + sample_time_us < ramp_end_us - 2.0
    assert 60.0 <= start_ghz and start_ghz + (ramp_end_us * slope_mhz_us) / 1000.0 <= 64.0


def test_robomaster_protocol_safety_and_multi_frame() -> None:
    # Reject non-finite command floats before serialization
    with pytest.raises(ValueError, match="Non-finite"):
        encode_chassis_cmd(ChassisCommandPacket(vx=float("nan"), vy=0.0, wz=0.0))
    with pytest.raises(ValueError, match="Non-finite"):
        encode_chassis_feedback(ChassisFeedbackPacket(0.0, float("inf"), 0.0, 0.0, 0.0, 0.0))

    # Streaming parser handles back-to-back frames separated by fake header + wrong msg_type
    fb1 = encode_chassis_feedback(ChassisFeedbackPacket(0.01, -0.02, 0.5, 0.4, 0.0, 0.1, False))
    fb2 = encode_chassis_feedback(ChassisFeedbackPacket(0.05, 0.03, 0.8, 0.0, 0.0, 0.0, True))
    fake_cmd_hdr = b"\xaa\x55\x01" + b"\x00" * 16
    bridge = RoboMasterTypeASerialBridge()
    parsed = bridge.feed_feedback_bytes(fake_cmd_hdr + fb1 + b"\xaa\x55\x02" + b"\xff" * 5 + fb2)
    assert len(parsed) == 2
    assert parsed[0].rc_override_flag is False
    assert parsed[1].rc_override_flag is True


def test_mecanum_obstacle_class4_and_zero_speed_guard() -> None:
    mec = MecanumCarController()
    dummy_cost = np.zeros((32, 32), dtype=np.float32)

    # Class-4 obstacle ahead must cap speed & suppress strafing instead of MECANUM_OMNI_NORMAL
    obs_ctrl = ControlOutput(
        v=1.2,
        omega=0.5,
        emergency_brake=False,
        ahead_road_class=4,
        path_world=[(0.5, 0.0), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)],
        costmap=dummy_cost,
    )
    act_obs = mec.compute(obs_ctrl, desired_vy=0.4)
    assert act_obs.gait_mode == "MECANUM_CAUTIOUS"
    assert act_obs.linear_x <= 0.35 + 1e-6
    assert abs(act_obs.linear_y) <= 0.09

    # Rotating in place (v == 0) must NOT inject lateral strafing from path_world
    rot_ctrl = ControlOutput(
        v=0.0,
        omega=0.7,
        emergency_brake=False,
        ahead_road_class=0,
        path_world=[(0.5, 0.0), (1.0, 2.0), (1.5, 2.0), (2.0, 2.0)],
        costmap=dummy_cost,
    )
    act_rot = mec.compute(rot_ctrl, desired_vy=0.0)
    assert act_rot.linear_y == 0.0

    # Non-finite input must fail safe to EMERGENCY_BRAKE
    nan_ctrl = ControlOutput(
        v=float("nan"), omega=0.0, emergency_brake=False, ahead_road_class=0, path_world=[], costmap=dummy_cost
    )
    act_nan = mec.compute(nan_ctrl)
    assert act_nan.emergency_brake is True

    # NL parser recognizes mecanum and planner assigns full wheeled-car pothole cost
    from radar4d_nav.planning.planner import build_traversability_costmap

    intent = NaturalLanguageCommandParser().parse("麦轮小车前进8米", use_llm_if_available=False)
    assert intent.robot_type == "mecanum"
    bev = BEVGridConfig()
    road_probs = np.zeros((5, bev.grid_h, bev.grid_w), dtype=np.float32)
    road_probs[3] = 1.0  # pothole everywhere
    cost_mec = build_traversability_costmap(road_probs, [], np.ones((32, 32), dtype=np.float32), bev, intent)
    assert float(cost_mec.mean()) > 85.0


def test_dice_loss_partial_ignore_index() -> None:
    from radar4d_nav.training.losses import multiclass_dice_loss

    # Logits strongly predict class 1 everywhere
    logits = torch.zeros((1, 5, 4, 4), dtype=torch.float32)
    logits[:, 1] = 10.0
    # Valid pixels are class 1; ignored pixels are -100 (must NOT be treated as class 0!)
    target = torch.full((1, 4, 4), -100, dtype=torch.long)
    target[:, :2, :2] = 1
    loss_partial = multiclass_dice_loss(logits, target, num_classes=5)
    # All non-class-1 channels have inter=0, union=0 -> dice=1.0, class 1 has dice~1.0 -> loss near 0
    assert float(loss_partial.item()) < 0.05


def test_public_calib_y_forward_and_5col_arbe_cache(tmp_path) -> None:
    from PIL import Image

    from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, parse_kitti_calib

    split = tmp_path / "rain_mini"
    for sub in ("image", "arbe", "calib", "label"):
        (split / sub).mkdir(parents=True)

    # Create a Y-forward calib (like S2R-R rain): Z_cam = +Y_velo, X_cam = +X_velo, Y_cam = -Z_velo
    calib_txt = (
        "P2: 1000 0 640 0 0 1000 360 0 0 0 1 0\n"
        "R0_rect: 1 0 0 0 1 0 0 0 1\n"
        "Tr_velo_to_cam: 1 0 0 0 0 0 -1 0 0 1 0 0\n"
        "Tr_arbe_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n"
    )
    (split / "calib" / "00001.txt").write_text(calib_txt, encoding="utf-8")
    calib = parse_kitti_calib(split / "calib" / "00001.txt")
    # After canonicalization, Z_cam row of (R0 @ Tr_velo_to_cam) must align with +X_ego
    fwd_row = (calib["R0_rect"] @ calib["Tr_velo_to_cam"])[2, :3]
    assert abs(fwd_row[0]) > 0.99 and fwd_row[0] > 0.0

    # Create 5-col Arbe binary (x=0, y=15m forward in Y-fwd rig, z=0, power=0.6, doppler=0.1)
    pts5 = np.array([[0.0, 15.0, 0.0, 0.6, 0.1], [2.0, 20.0, 0.2, 0.5, 0.0]], dtype=np.float32)
    pts5.tofile(str(split / "arbe" / "00001.bin"))
    Image.fromarray(np.full((120, 160, 3), 128, dtype=np.uint8)).save(split / "image" / "00001.jpeg")
    (split / "label" / "00001.txt").write_text(
        "Car 0 0 0 0 0 10 10 1.6 1.8 4.2 0.0 0.8 15.0 -1.57\n", encoding="utf-8"
    )

    bev = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
    cache_dir = tmp_path / "cache"
    ds = Public4DRadarDataset(
        split_root=split, bev_cfg=bev, dataset_format="s2r_bench", radar_sensor="arbe", cache_dir=cache_dir
    )
    assert len(ds) == 1
    sample = ds[0]
    assert float(sample["radar_bev"][0].sum()) == 2.0
    gts = ds.get_gt_boxes(0)
    assert len(gts) == 1 and abs(gts[0].x - 15.0) < 0.2

    # Corrupt cache file must auto-rebuild without crashing
    cache_files = list(cache_dir.glob("*.npz"))
    assert len(cache_files) == 1
    cache_files[0].write_bytes(b"corrupted-zip-data")
    ds2 = Public4DRadarDataset(
        split_root=split, bev_cfg=bev, dataset_format="s2r_bench", radar_sensor="arbe", cache_dir=cache_dir
    )
    sample2 = ds2[0]
    assert float(sample2["radar_bev"][0].sum()) == 2.0


def test_se2_ego_motion_warping_and_onnx_hil() -> None:
    import collections
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_ugv_raspberry_pi.py"
    spec = importlib.util.spec_from_file_location("run_ugv_raspberry_pi", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    RPiInferenceEngine = mod.RPiInferenceEngine
    accumulate_history_with_ego_motion = mod.accumulate_history_with_ego_motion
    relative_se2_to_current = mod.relative_se2_to_current
    run_dry_run_hil = mod.run_dry_run_hil
    world_goal_to_ego = mod.world_goal_to_ego

    # Robot moved +2m forward in X and rotated +90 deg CCW -> world point (2, 3) is at (+3, 0) in new ego
    gx, gy = world_goal_to_ego((2.0, 3.0), (2.0, 0.0, float(np.pi / 2)))
    assert np.isclose(gx, 3.0, atol=1e-5) and np.isclose(gy, 0.0, atol=1e-5)

    # Past scan at (0,0,0) saw static obstacle at (5,0); robot moved to (2,0,0) -> warped obstacle must be at (3,0)
    dx, dy, dyaw = relative_se2_to_current((0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    assert np.isclose(dx, -2.0, atol=1e-5) and np.isclose(dy, 0.0, atol=1e-5) and np.isclose(dyaw, 0.0, atol=1e-5)
    hist = collections.deque(maxlen=3)
    hist.append((np.array([[5.0, 0.0, 0.3, 0.0, 10.0, 20.0]], dtype=np.float32), (0.0, 0.0, 0.0), 0.0))
    warped = accumulate_history_with_ego_motion(hist, (2.0, 0.0, 0.0), 0.1)
    assert np.allclose(warped[0, :2], [3.0, 0.0], atol=1e-4)

    # Run 3-step HIL dry-run against exported ONNX if available
    onnx_path = Path(__file__).resolve().parents[1] / "outputs" / "raspberry_pi" / "qag_fusion_pp_rpi.onnx"
    if onnx_path.exists():
        engine = RPiInferenceEngine("onnx", onnx_path, threads=2)
        stats = run_dry_run_hil(
            engine, BEVGridConfig(), CameraCalibration(), (0.0, 0.35, 0.75, 1.25), "小车前进8米", steps=3
        )
        assert stats["mean_latency_ms"] > 0.0 and stats["hz"] > 1.0


def test_stm32_firmware_c_safety_and_parity(tmp_path) -> None:
    import shutil
    import subprocess
    from pathlib import Path

    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed")

    hdr_dir = Path(__file__).resolve().parents[1] / "firmware" / "robomaster_type_a"
    raw_cmd = encode_chassis_cmd(ChassisCommandPacket(vx=0.65, vy=-0.12, wz=0.35, drive_mode_id=3, e_stop=False))
    c_bytes = ", ".join(f"0x{b:02X}U" for b in raw_cmd)

    c_src = tmp_path / "test_rm_bridge.c"
    c_bin = tmp_path / "test_rm_bridge"
    c_src.write_text(
        f"""
#include <assert.h>
#include <math.h>
#include <string.h>
#include "rm_a_uart_bridge.h"

int main(void) {{
    const uint8_t py_frame[19] = {{ {c_bytes} }};
    RM_CmdFrame_t cmd;
    assert(sizeof(RM_CmdFrame_t) == 19);
    assert(sizeof(RM_FeedbackFrame_t) == 30);
    memcpy(&cmd, py_frame, sizeof(cmd));
    assert(rm_validate_cmd_frame(&cmd));

    RM_MecanumWheelRPM_t rpm;
    uint8_t ovr = 0;

    /* Valid AUTO_PI within watchdog */
    assert(rm_arbitrate_chassis_cmd(2U, 1000U, 900U, &cmd, 0.f, 0.f, 0.f, &rpm, &ovr));
    assert(ovr == 0U && fabsf(rpm.fl_rpm) > 1.0f);

    /* Watchdog timeout (>300ms) -> zero RPM */
    assert(!rm_arbitrate_chassis_cmd(2U, 1500U, 1000U, &cmd, 0.f, 0.f, 0.f, &rpm, &ovr));
    assert(rpm.fl_rpm == 0.0f && rpm.fr_rpm == 0.0f);

    /* Invalid DBUS switch code (e.g. 99) -> fail safe to E-STOP */
    assert(!rm_arbitrate_chassis_cmd(99U, 1000U, 950U, &cmd, 0.f, 0.f, 0.f, &rpm, &ovr));
    assert(ovr == 1U && rpm.fl_rpm == 0.0f);

    /* NaN velocity -> zero RPM fail-safe */
    RM_CmdFrame_t bad = cmd;
    bad.vx = NAN;
    assert(!rm_arbitrate_chassis_cmd(2U, 1000U, 950U, &bad, 0.f, 0.f, 0.f, &rpm, &ovr));
    assert(rpm.fl_rpm == 0.0f && rpm.rr_rpm == 0.0f);
    return 0;
}}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [gcc, "-Wall", "-Wextra", "-Werror", f"-I{hdr_dir}", str(c_src), "-lm", "-o", str(c_bin)],
        check=True,
    )
    subprocess.run([str(c_bin)], check=True)
