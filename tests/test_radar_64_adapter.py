"""Unit tests for Step-2 64-token bypass-safe radar adapter, P1 gate overrides, and expert labeling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from radar4d_nav.data.public_benchmarks import PublicGTBox3D
from radar4d_nav.models.adaptive_fusion import QAGFusionPlusPlus
from radar4d_nav.models.radar_64_adapter import (
    Radar64AdapterConfig,
    Radar64ResidualAdapter,
    compute_gate_supervision_loss,
    downsample_quality_cues_to_8x8,
    project_radar_points_to_8x8_grid,
)


def _load_trainer_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_uninavid_radar64_adapter.py"
    spec = importlib.util.spec_from_file_location("train_uninavid_radar64_adapter", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_uninavid_radar64_adapter"] = mod
    spec.loader.exec_module(mod)
    return mod


derive_expert_nav_target = _load_trainer_module().derive_expert_nav_target


def test_project_radar_points_to_8x8_grid_and_height_filter() -> None:
    cfg = Radar64AdapterConfig(grid_h=8, grid_w=8, z_min=-0.5, z_max=2.0)
    # Pinhole camera looking along +X (cam Z = ego X, cam X = -ego Y, cam Y = -ego Z)
    K = np.array([[200.0, 0.0, 112.0], [0.0, 200.0, 112.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    proj = K @ np.hstack([R, np.zeros((3, 1))])

    pts = np.array(
        [
            [5.0, 0.0, 0.2, 0.5, 10.0, 22.0],   # Valid obstacle dead-center -> cell (3..4, 3..4)
            [3.0, 0.0, -1.8, 0.0, 10.0, 30.0],  # Ground clutter below z_min -> filtered out
        ],
        dtype=np.float32,
    )
    grid = project_radar_points_to_8x8_grid(pts, proj, (224, 224), cfg)
    assert grid.shape == (8, 8, 8)
    assert grid.dtype == np.float32
    assert np.all(np.isfinite(grid))
    # Only the single center obstacle cell should be occupied
    assert float(grid[0].sum()) == 1.0
    assert float(grid[0, 3:5, 3:5].sum()) == 1.0
    assert float(grid[2, 3:5, 3:5].max()) > 0.0


def test_downsample_quality_cues_to_8x8() -> None:
    cues = np.random.default_rng(3).uniform(0.0, 1.0, size=(4, 64, 96)).astype(np.float32)
    out = downsample_quality_cues_to_8x8(cues, 8, 8)
    assert out.shape == (4, 8, 8)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_radar64_adapter_zero_init_bypass_and_gradients() -> None:
    for mode in ("fixed", "dynamic_gate"):
        cfg = Radar64AdapterConfig(grid_h=8, grid_w=8, hidden_dim=32, embed_dim=64, fusion_mode=mode)
        adapter = Radar64ResidualAdapter(cfg)
        vis_fp32 = torch.randn(2, 64, 64, dtype=torch.float32)
        vis_fp16 = vis_fp32.half()
        rad = torch.randn(2, 8, 8, 8, dtype=torch.float32)
        qv = torch.rand(2, 4, 8, 8, dtype=torch.float32)

        # 1. Zero-init residual parity at step 0 (fixed reproduces vis identically; dynamic_gate starts ~0.95*vis)
        out_init = adapter(vis_fp32, radar_grid=rad, q_vis_grid=qv, radar_valid=torch.ones(2))
        assert out_init.shape == (2, 64, 64)
        if mode == "fixed":
            assert torch.allclose(out_init, vis_fp32, atol=1e-6)
        else:
            # Bias -3.0 -> sigmoid(-3.0) ≈ 0.047 -> vis_keep ≈ 0.953
            assert float(adapter.last_diagnostics["mean_vis_keep"]) > 0.93
            assert float(adapter.last_diagnostics["delta_norm"]) == 0.0

        # 2. Mutate adapter weights to non-zero, then verify bit-for-bit bypass parity (FP32 and FP16)
        with torch.no_grad():
            adapter.out_proj.weight.fill_(0.05)
            adapter.out_proj.bias.fill_(0.02)

        assert torch.equal(adapter(vis_fp32, radar_grid=None), vis_fp32)
        assert torch.equal(adapter(vis_fp16, radar_grid=None), vis_fp16)
        assert torch.equal(
            adapter(vis_fp32, radar_grid=rad, q_vis_grid=qv, radar_valid=torch.zeros(2)),
            vis_fp32,
        )
        assert torch.equal(
            adapter(vis_fp16, radar_grid=rad, q_vis_grid=qv, radar_valid=torch.zeros(2)),
            vis_fp16,
        )
        assert adapter.last_diagnostics["bypassed"] is True

        # Mixed-batch bypass: row 0 bypassed bit-for-bit, row 1 modified
        mixed_out = adapter(vis_fp32, radar_grid=rad, q_vis_grid=qv, radar_valid=torch.tensor([0.0, 1.0]))
        assert torch.equal(mixed_out[0], vis_fp32[0])
        assert not torch.equal(mixed_out[1], vis_fp32[1])

        # 3. Gradient flow through simulated frozen FP16 backbone input
        backbone_proj = torch.nn.Linear(64, 16).half()
        for p in backbone_proj.parameters():
            p.requires_grad = False
        adapter.zero_grad(set_to_none=True)
        out_fp16 = adapter(vis_fp16.detach(), radar_grid=rad, q_vis_grid=qv, radar_valid=torch.ones(2))
        assert out_fp16.dtype == torch.float16
        loss = backbone_proj(out_fp16).float().pow(2).mean()
        loss.backward()
        assert adapter.out_proj.weight.grad is not None
        assert torch.isfinite(adapter.out_proj.weight.grad).all()
        assert float(adapter.out_proj.weight.grad.abs().sum().item()) > 0.0
        assert backbone_proj.weight.grad is None


def test_qag_fusion_pp_gate_override_modes() -> None:
    torch.manual_seed(0)
    fusion = QAGFusionPlusPlus(feat_dim=16, num_obstacle_classes=3, num_road_classes=5)
    fusion.eval()

    vis_a = torch.randn(1, 16, 12, 12)
    vis_b = torch.randn(1, 16, 12, 12) * 5.0
    rad = torch.randn(1, 16, 12, 12)
    vis_q = torch.rand(1, 4, 12, 12)
    rad_q = torch.rand(1, 4, 12, 12)
    fov = torch.ones(1, 1, 12, 12)

    # All 4 diagnostic modes run cleanly and preserve output shape
    for mode in ("dynamic", "fixed_50_50", "zero_vision_unit_radar", "zero_vision_orig_radar_scale"):
        fusion.gate_override_mode = mode
        out = fusion(vis_a, rad, vis_q, rad_q, fov)
        assert out["fused_bev"].shape == (1, 16, 12, 12)

    # zero_vision_unit_radar MUST be completely invariant to replacing vis_bev
    fusion.gate_override_mode = "zero_vision_unit_radar"
    out_a = fusion(vis_a, rad, vis_q, rad_q, fov)["fused_bev"]
    out_b = fusion(vis_b, rad, vis_q, rad_q, fov)["fused_bev"]
    assert torch.allclose(out_a, out_b, atol=1e-6)

    # fixed_50_50 sets alpha_vis == 0.5 on full FoV
    fusion.gate_override_mode = "fixed_50_50"
    out_fix = fusion(vis_a, rad, vis_q, rad_q, fov)
    assert torch.allclose(out_fix["alpha_vis"], torch.full((1, 1, 12, 12), 0.5), atol=1e-6)


def test_derive_expert_nav_target_cases() -> None:
    # 1. Clear road -> forward
    far_box = PublicGTBox3D(cls_id=0, x=25.0, y=0.0, z=0.0, length=4.0, width=2.0, height=1.5)
    assert derive_expert_nav_target([far_box], block_dist_m=12.0) == (False, "forward forward forward forward", 23.0)

    # 2. Ambiguous transition zone (12, 16] -> None
    mid_box = PublicGTBox3D(cls_id=0, x=15.0, y=0.0, z=0.0, length=2.0, width=2.0, height=1.5)
    assert derive_expert_nav_target([mid_box], block_dist_m=12.0) is None

    # 3. Front blocked, right blocked closer than left -> left
    front_box = PublicGTBox3D(cls_id=0, x=8.0, y=0.0, z=0.0, length=2.0, width=2.0, height=1.5)
    right_box = PublicGTBox3D(cls_id=0, x=7.0, y=-3.2, z=0.0, length=2.0, width=2.0, height=1.5)
    assert derive_expert_nav_target([front_box, right_box], block_dist_m=12.0) == (True, "left left left left", 7.0)

    # 4. Front blocked, left blocked closer than right -> right
    left_box = PublicGTBox3D(cls_id=0, x=6.0, y=3.2, z=0.0, length=2.0, width=2.0, height=1.5)
    assert derive_expert_nav_target([front_box, left_box], block_dist_m=12.0) == (True, "right right right right", 7.0)

    # 5. Front, left, and right all tightly blocked -> stop
    assert derive_expert_nav_target([front_box, left_box, right_box], block_dist_m=12.0) == (True, "stop stop stop stop", 7.0)


def test_radar64_adapter_masked_zero_radar_has_exact_zero_residual_and_no_shortcut() -> None:
    torch.manual_seed(7)
    for mode in ("fixed", "dynamic_gate"):
        cfg = Radar64AdapterConfig(grid_h=8, grid_w=8, hidden_dim=32, embed_dim=64, fusion_mode=mode)
        adapter = Radar64ResidualAdapter(cfg)
        with torch.no_grad():
            for p in adapter.radar_encoder.parameters():
                p.normal_(0.0, 0.1)
            adapter.out_proj.weight.normal_(0.0, 0.05)
            adapter.out_proj.bias.fill_(0.03)
            if adapter.gate_net is not None:
                for p in adapter.gate_net.parameters():
                    p.normal_(0.0, 0.1)

        vis = torch.randn(1, 64, 64, dtype=torch.float32)
        zero_rad = torch.zeros(1, 8, 8, 8, dtype=torch.float32)
        qv = torch.rand(1, 4, 8, 8, dtype=torch.float32)
        out = adapter(vis, radar_grid=zero_rad, q_vis_grid=qv, radar_valid=torch.tensor([1.0]))
        assert adapter.last_diagnostics["delta_norm"] == 0.0
        assert adapter.last_diagnostics["mean_vis_keep"] == 1.0
        assert adapter.last_diagnostics["mean_rad_presence"] == 0.0
        assert torch.allclose(out, vis, atol=1e-5)


def test_radar64_adapter_dynamic_gate_receives_nonzero_gradients_step0() -> None:
    torch.manual_seed(11)
    cfg = Radar64AdapterConfig(grid_h=8, grid_w=8, hidden_dim=32, embed_dim=64, fusion_mode="dynamic_gate")
    adapter = Radar64ResidualAdapter(cfg)
    vis_fp16 = torch.randn(1, 64, 64, dtype=torch.float16)
    rad = torch.zeros(1, 8, 8, 8, dtype=torch.float32)
    # Realistic occupied radar frame (6 occupied cells)
    rad[0, 0, 3:5, 2:5] = 1.0
    rad[0, 2, 3:5, 2:5] = 0.6
    qv = torch.rand(1, 4, 8, 8, dtype=torch.float32)
    backbone = torch.nn.Linear(64, 8).half()
    for p in backbone.parameters():
        p.requires_grad = False

    adapter.zero_grad(set_to_none=True)
    out = adapter(vis_fp16, radar_grid=rad, q_vis_grid=qv, radar_valid=torch.tensor([1.0]))
    loss = backbone(out).float().pow(2).mean()
    assert loss.requires_grad is True
    loss.backward()
    assert adapter.out_proj.weight.grad is not None
    assert torch.isfinite(adapter.out_proj.weight.grad).all()
    assert float(adapter.out_proj.weight.grad.abs().sum().item()) > 0.0
    assert adapter.gate_net is not None
    assert adapter.gate_net[0].weight.grad is not None
    assert torch.isfinite(adapter.gate_net[0].weight.grad).all()
    assert float(adapter.gate_net[0].weight.grad.abs().sum().item()) > 0.0


def test_compute_gate_supervision_loss_separates_clean_and_blackout() -> None:
    torch.manual_seed(42)
    cfg = Radar64AdapterConfig(grid_h=8, grid_w=8, hidden_dim=32, embed_dim=64, fusion_mode="dynamic_gate")
    adapter = Radar64ResidualAdapter(cfg)
    assert adapter.gate_net is not None
    opt = torch.optim.Adam(adapter.gate_net.parameters(), lr=0.05)

    vis = torch.randn(1, 64, 64, dtype=torch.float32)
    rad = torch.zeros(1, 8, 8, 8, dtype=torch.float32)
    rad[0, 0, 3:5, 2:5] = 1.0
    rad[0, 2, 3:5, 2:5] = 0.7

    qv_clean = torch.full((1, 4, 8, 8), 0.8, dtype=torch.float32)
    qv_dark = torch.zeros((1, 4, 8, 8), dtype=torch.float32)

    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        adapter(vis, radar_grid=rad, q_vis_grid=qv_clean, radar_valid=torch.tensor([1.0]))
        loss_clean = compute_gate_supervision_loss(adapter, target_vis_keep=0.97, target_rad_gain=1.015)
        adapter(vis, radar_grid=rad, q_vis_grid=qv_dark, radar_valid=torch.tensor([1.0]))
        loss_dark = compute_gate_supervision_loss(adapter, target_vis_keep=0.15, target_rad_gain=1.425)
        (loss_clean + loss_dark).backward()
        opt.step()

    adapter.eval()
    with torch.no_grad():
        adapter(vis, radar_grid=rad, q_vis_grid=qv_clean, radar_valid=torch.tensor([1.0]))
        vk_clean = float(adapter.last_diagnostics["mean_vis_keep"])
        rg_clean = float(adapter.last_diagnostics["mean_rad_gain"])
        adapter(vis, radar_grid=rad, q_vis_grid=qv_dark, radar_valid=torch.tensor([1.0]))
        vk_dark = float(adapter.last_diagnostics["mean_vis_keep"])
        rg_dark = float(adapter.last_diagnostics["mean_rad_gain"])

    assert vk_clean > 0.85, f"Expected high vis_keep on clean, got {vk_clean}"
    assert vk_dark < 0.35, f"Expected low vis_keep on blackout, got {vk_dark}"
    assert rg_dark > rg_clean + 0.2, f"Expected higher rad_gain on blackout ({rg_dark}) vs clean ({rg_clean})"

    # Bypass must clear live gate tensors and return zero supervision loss
    adapter(vis, radar_grid=rad, q_vis_grid=qv_dark, radar_valid=torch.tensor([0.0]))
    assert adapter.last_vis_keep_tensor is None
    assert adapter.last_rad_gain_tensor is None
    assert float(compute_gate_supervision_loss(adapter, target_vis_keep=0.15).item()) == 0.0


def test_gate_no_groupnorm_preserves_qvis_scale_and_v2_compat() -> None:
    torch.manual_seed(42)
    # 1. Default config remains strictly backward-compatible with v2 checkpoints
    v2_cfg = Radar64AdapterConfig(fusion_mode="dynamic_gate")
    assert v2_cfg.gate_use_groupnorm is True
    v2_ckpt = (
        Path(__file__).resolve().parents[1]
        / "outputs/colab_results/uninavid_radar64_adapter_v2/checkpoints/radar64_dynamic_gate.pt"
    )
    if v2_ckpt.exists():
        v2_adapter = Radar64ResidualAdapter(v2_cfg)
        sd = torch.load(str(v2_ckpt), map_location="cpu", weights_only=True)
        v2_adapter.load_state_dict(sd, strict=True)

    # 2. v3.1 gate_use_groupnorm=False cleanly distinguishes uniform low vs uniform high q_vis
    cfg = Radar64AdapterConfig(
        grid_h=8,
        grid_w=8,
        hidden_dim=32,
        embed_dim=64,
        fusion_mode="dynamic_gate",
        gate_use_groupnorm=False,
    )
    adapter = Radar64ResidualAdapter(cfg)
    assert adapter.gate_net is not None
    opt = torch.optim.Adam(adapter.gate_net.parameters(), lr=0.02)

    vis = torch.randn(1, 64, 64, dtype=torch.float32)
    rad = torch.zeros(1, 8, 8, 8, dtype=torch.float32)
    rad[0, 0, 3:5, 2:5] = 1.0
    rad[0, 2, 3:5, 2:5] = 0.7

    qv_clean = torch.full((1, 4, 8, 8), 0.35, dtype=torch.float32)
    qv_fog = torch.full((1, 4, 8, 8), 0.08, dtype=torch.float32)
    qv_dark = torch.zeros((1, 4, 8, 8), dtype=torch.float32)

    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        adapter(vis, radar_grid=rad, q_vis_grid=qv_clean, radar_valid=torch.tensor([1.0]))
        l_clean = compute_gate_supervision_loss(adapter, target_vis_keep=0.97, target_rad_gain=1.015)
        adapter(vis, radar_grid=rad, q_vis_grid=qv_fog, radar_valid=torch.tensor([1.0]))
        l_fog = compute_gate_supervision_loss(adapter, target_vis_keep=0.28, target_rad_gain=1.36)
        adapter(vis, radar_grid=rad, q_vis_grid=qv_dark, radar_valid=torch.tensor([1.0]))
        l_dark = compute_gate_supervision_loss(adapter, target_vis_keep=0.15, target_rad_gain=1.425)
        (l_clean + l_fog + l_dark).backward()
        opt.step()

    adapter.eval()
    with torch.no_grad():
        adapter(vis, radar_grid=rad, q_vis_grid=qv_clean, radar_valid=torch.tensor([1.0]))
        vk_clean = float(adapter.last_diagnostics["mean_vis_keep"])
        adapter(vis, radar_grid=rad, q_vis_grid=qv_fog, radar_valid=torch.tensor([1.0]))
        vk_fog = float(adapter.last_diagnostics["mean_vis_keep"])
        adapter(vis, radar_grid=rad, q_vis_grid=qv_dark, radar_valid=torch.tensor([1.0]))
        vk_dark = float(adapter.last_diagnostics["mean_vis_keep"])

    assert vk_clean > 0.88, f"Expected clean vis_keep > 0.88, got {vk_clean}"
    assert vk_fog < 0.45, f"Expected fog vis_keep < 0.45, got {vk_fog}"
    assert vk_dark < 0.28, f"Expected blackout vis_keep < 0.28, got {vk_dark}"
    assert vk_clean > vk_fog > vk_dark


