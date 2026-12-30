"""Unit tests for Tier-1 Training-Free RadarGuidedTokenSelector & UGV recorder."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch

from radar4d_nav.data.degradation import compute_image_quality_cues
from radar4d_nav.models.radar_token_selector import (
    RadarGuidedTokenSelector,
    RadarTokenSelectorConfig,
    estimate_q_vis_from_cues,
    project_radar_points_to_patch_saliency,
)


def test_radar_guided_token_selector_shapes_and_order() -> None:
    cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=20, global_grid=(2, 2))
    selector = RadarGuidedTokenSelector(cfg)
    tokens = torch.randn(2, 256, 64)
    sal = torch.zeros(2, 16, 16)
    sal[:, 8, 8] = 5.0
    sal[:, 10, 5] = 4.0
    q_vis = torch.tensor([0.9, 0.1])

    out = selector(tokens, radar_saliency=sal, q_vis=q_vis, strategy="radar_guided")
    assert out["tokens"].shape == (2, 24, 64)
    assert out["selected_indices"].shape == (2, 20)
    # Spatial order preserved
    idx0 = out["selected_indices"][0]
    assert bool(torch.all(idx0[1:] > idx0[:-1]))
    # High-saliency patch (8*16 + 8 = 136) must be selected
    assert 136 in idx0.tolist()
    # Low q_vis sample must be attenuated relative to high q_vis
    assert float(out["gate"][1].item()) < float(out["gate"][0].item())

    # Original Uni-NaVid baseline strategy returns 64 tokens
    out_u = selector(tokens, strategy="uniform_grid")
    assert out_u["tokens"].shape == (2, 64, 64)


def test_project_radar_points_filters_ground_and_projects_obstacles() -> None:
    cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, z_min=-0.5, z_max=2.0, filter_by_height=True)
    # Simple pinhole camera looking along +X (cam Z = ego X, cam X = -ego Y, cam Y = -ego Z)
    K = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    proj = K @ np.hstack([R, np.zeros((3, 1))])

    pts = np.array(
        [
            [5.0, 0.0, 0.2, 0.5, 10.0, 22.0],   # Valid obstacle dead-center
            [3.0, 0.0, -1.8, 0.0, 10.0, 30.0],  # Ground clutter below z_min -> filtered
        ],
        dtype=np.float32,
    )
    sal = project_radar_points_to_patch_saliency(pts, proj, (224, 224), cfg)
    assert sal.shape == (16, 16)
    assert float(sal.max()) > 0.0
    # Center obstacle projects near (row=7..8, col=7..8)
    assert float(sal[7:9, 7:9].max()) == float(sal.max())


def test_q_vis_monotonic_between_clean_and_dark() -> None:
    rng = np.random.default_rng(7)
    clean = np.clip(rng.uniform(0.15, 0.85, size=(64, 64, 3)), 0.0, 1.0).astype(np.float32)
    dark = clean * 0.05
    q_clean = float(estimate_q_vis_from_cues(torch.from_numpy(compute_image_quality_cues(clean))).item())
    q_dark = float(estimate_q_vis_from_cues(torch.from_numpy(compute_image_quality_cues(dark))).item())
    assert 0.0 <= q_dark < q_clean <= 1.0


def test_record_ugv_dataset_dry_run(tmp_path: Path) -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "record_ugv_dataset.py"
    spec = importlib.util.spec_from_file_location("record_ugv_dataset", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _Args:
        scene = "test_scene"
        out_dir = str(tmp_path)
        duration_sec = 0.5
        fps = 10.0
        camera_id = 0
        img_width = 160
        img_height = 120
        jpeg_quality = 85
        radar_cfg_port = "/dev/null"
        radar_data_port = "/dev/null"
        radar_cfg_file = ""
        chassis_port = "/dev/null"
        chassis_baud = 115200
        command = ["测试指令"]
        dry_run = True

    meta = mod.record_session(_Args())
    assert meta["num_frames"] == 5
    scene_dir = tmp_path / "test_scene"
    assert (scene_dir / "rgb" / "000005.jpg").exists()
    assert (scene_dir / "radar_tlv" / "000005.npz").exists()
    assert (scene_dir / "imu_odom.jsonl").exists()
    assert (scene_dir / "commands.json").exists()


def test_radar_vis_hybrid_switches_to_radar_under_low_q_vis() -> None:
    cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=8, global_grid=(2, 2))
    selector = RadarGuidedTokenSelector(cfg)
    tokens = torch.ones(1, 256, 16) * 0.1
    # Distractor bright visual patch at index 0; true radar obstacle at index 136 (row=8, col=8)
    tokens[0, 0, :] = 10.0
    sal = torch.zeros(1, 16, 16)
    sal[0, 8, 8] = 5.0

    # Under high q_vis, both visual peak (0) and radar peak (136) are selected
    out_clean = selector(tokens, radar_saliency=sal, q_vis=torch.tensor([0.8]), strategy="radar_vis_hybrid")
    assert out_clean["tokens"].shape == (1, 12, 16)
    assert 0 in out_clean["selected_indices"][0].tolist()
    assert 136 in out_clean["selected_indices"][0].tolist()

    # Under glare/fog (q_vis=0.05 < hybrid_q_low), visual distractor is suppressed; radar peak stays
    out_adv = selector(tokens, radar_saliency=sal, q_vis=torch.tensor([0.05]), strategy="radar_vis_hybrid")
    assert 136 in out_adv["selected_indices"][0].tolist()
    assert 0 not in out_adv["selected_indices"][0].tolist()


def test_depth_to_4d_radar_simulator_projects_obstacle() -> None:
    from radar4d_nav.data.depth_to_radar4d import DepthTo4DRadarSimulator

    H, W = 128, 128
    depth_m = np.full((H, W), 9.0, dtype=np.float32)
    depth_m[48:84, 48:84] = 2.5
    sim = DepthTo4DRadarSimulator(seed=123)
    K = sim.intrinsics_from_hfov(W, H, hfov_deg=90.0)
    proj = sim.ego_to_cam_projection(K)
    pts = sim.simulate(depth_m, K=K, ego_vel=(0.6, 0.0, 0.0))

    assert pts.ndim == 2 and pts.shape[1] == 6
    assert pts.shape[0] >= 20
    assert np.all(np.isfinite(pts))
    # Moving forward -> static obstacle yields negative radial Doppler on average
    assert float(np.median(pts[:, 3])) < 0.0

    sal = project_radar_points_to_patch_saliency(pts, proj, (W, H), RadarTokenSelectorConfig())
    assert sal.shape == (16, 16)
    assert float(sal.max()) > 0.0


def test_build_radar_spatial_prior_prompt_behavior() -> None:
    from radar4d_nav.models.radar_token_selector import build_radar_spatial_prior_prompt

    # 1. Clean + clear corridor -> empty prompt suffix (preserves landmark instructions)
    clear_pts = np.array([[9.0, 0.0, 0.2, 0.0, 10.0, 20.0]] * 5, dtype=np.float32)
    res_clean_clear = build_radar_spatial_prior_prompt(clear_pts, q_vis=0.6, front_block_dist_m=4.5)
    assert res_clean_clear["front_blocked"] is False
    assert res_clean_clear["prompt_suffix"] == ""

    # 2. Fog + clear corridor -> injects clear confirmation
    res_fog_clear = build_radar_spatial_prior_prompt(clear_pts, q_vis=0.10, front_block_dist_m=4.5)
    assert res_fog_clear["front_blocked"] is False
    assert "CLEAR" in str(res_fog_clear["prompt_suffix"])

    # 3. Front blocked at 2.0m, right side blocked at 2.5m, left side clear -> recommends left
    blocked_pts = np.array(
        [[2.0, 0.1, 0.3, 0.0, 15.0, 24.0]] * 5 + [[2.5, -2.0, 0.3, 0.0, 12.0, 20.0]] * 5,
        dtype=np.float32,
    )
    res_blocked = build_radar_spatial_prior_prompt(blocked_pts, q_vis=0.10, front_block_dist_m=4.5)
    assert res_blocked["front_blocked"] is True
    assert res_blocked["recommended_action"] == "left"
    assert "FRONT BLOCKED" in str(res_blocked["prompt_suffix"])
    assert "Do NOT output forward" in str(res_blocked["prompt_suffix"])
