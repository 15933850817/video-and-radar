"""64-Token Bypass-Safe 4D mmWave Radar Residual Adapter for Uni-NaVid (Evidence Gap Step 2).

Preserves the exact original Uni-NaVid 64-token camera-grid interface (`(B, 64, 4096)`) after
`mm_projector`, historical token merging, and action decoding head:
  - Uses explicit calibrated camera projection `proj_matrix` (`(3, 4)`) to project 4D radar
    returns `[x, y, z, v_r, rcs, snr]` onto the exact `(8, 8)` camera grid.
  - Encodes radar geometry independently and injects a zero-initialized residual delta into
    the 64 current-frame vision tokens.
  - Supports two modes on the exact same interface for fair controlled ablation:
      1. `"fixed"`:        `out = vis + valid * fixed_rad_scale * delta_rad`
      2. `"dynamic_gate"`: `out = (1 - valid * vis_suppress) * vis + valid * rad_gain * delta_rad`
  - Guarantees bit-for-bit bypass parity when `radar_grid is None` or `radar_valid == 0`.
  - Runs internally in `float32` to avoid FP16 gradient underflow on zero-initialized layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Radar64AdapterConfig:
    """Configuration for the 64-token bypass-safe 4D radar residual adapter."""

    grid_h: int = 8
    grid_w: int = 8
    in_channels: int = 8
    q_vis_channels: int = 4
    hidden_dim: int = 256
    embed_dim: int = 4096
    fusion_mode: str = "fixed"  # "fixed" or "dynamic_gate"
    fixed_rad_scale: float = 1.0
    z_min: float = -1.35
    z_max: float = 2.2
    min_range_m: float = 0.4
    max_range_m: float = 55.0
    zero_center_empty_radar: bool = True
    gate_use_groupnorm: bool = True  # Keep True for v2 compatibility; False preserves global q_vis magnitude (v3.1)

    def __post_init__(self) -> None:
        if self.fusion_mode not in ("fixed", "dynamic_gate"):
            raise ValueError(
                f"Unsupported fusion_mode '{self.fusion_mode}'; expected 'fixed' or 'dynamic_gate'"
            )


def project_radar_points_to_8x8_grid(
    radar_points: np.ndarray,
    proj_matrix: np.ndarray,
    orig_img_wh: Tuple[int, int],
    cfg: Optional[Radar64AdapterConfig] = None,
) -> np.ndarray:
    """Project 4D radar points `(N, >=3)` onto an `(8, 8, 8)` camera-aligned physical tensor.

    Channels `(C=8, H=8, W=8)` `float32`:
      0: occupancy indicator (`0` or `1`)
      1: log return density (`log1p(count) / 3.0`, clipped to `[0, 1]`)
      2: nearest obstacle proximity (`1 / (1 + min_range / 6.0)`)
      3: mean range proximity (`1 / (1 + mean_range / 10.0)`)
      4: normalized mean height (`clip((mean_z + 1.5) / 3.5, 0, 1)`)
      5: normalized mean radial Doppler (`clip(mean_vr / 5.0, -1, 1)`)
      6: normalized max SNR (`clip(max_snr / 35.0, 0, 1)`)
      7: normalized max RCS (`clip((max_rcs + 10.0) / 45.0, 0, 1)`)
    """
    c = cfg or Radar64AdapterConfig()
    H_g, W_g = c.grid_h, c.grid_w
    grid = np.zeros((c.in_channels, H_g, W_g), dtype=np.float32)

    if radar_points.size == 0 or radar_points.shape[0] == 0:
        return grid

    pts = np.asarray(radar_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected radar_points of shape (N, >=3), got {pts.shape}")

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    vr = pts[:, 3] if pts.shape[1] >= 4 else np.zeros_like(x)
    rcs = pts[:, 4] if pts.shape[1] >= 5 else np.zeros_like(x)
    snr = pts[:, 5] if pts.shape[1] >= 6 else np.full_like(x, 12.0)

    rng = np.sqrt(x * x + y * y + z * z)
    keep = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & np.isfinite(rng)
        & (rng >= c.min_range_m)
        & (rng <= c.max_range_m)
        & (z >= c.z_min)
        & (z <= c.z_max)
    )
    if not np.any(keep):
        return grid

    x, y, z, vr, rcs, snr, rng = x[keep], y[keep], z[keep], vr[keep], rcs[keep], snr[keep], rng[keep]
    pts_h = np.stack([x, y, z, np.ones_like(x)], axis=0)
    uvw = np.asarray(proj_matrix, dtype=np.float64) @ pts_h
    depth = uvw[2]
    valid_d = depth > 0.25
    if not np.any(valid_d):
        return grid

    W_orig, H_orig = float(orig_img_wh[0]), float(orig_img_wh[1])
    u = uvw[0, valid_d] / depth[valid_d]
    v = uvw[1, valid_d] / depth[valid_d]
    in_img = (u >= 0.0) & (u < W_orig) & (v >= 0.0) & (v < H_orig)
    if not np.any(in_img):
        return grid

    u, v = u[in_img], v[in_img]
    z_v = z[valid_d][in_img]
    vr_v = np.nan_to_num(vr[valid_d][in_img], nan=0.0, posinf=0.0, neginf=0.0)
    rcs_v = np.nan_to_num(rcs[valid_d][in_img], nan=0.0, posinf=0.0, neginf=0.0)
    snr_v = np.nan_to_num(snr[valid_d][in_img], nan=0.0, posinf=0.0, neginf=0.0)
    rng_v = rng[valid_d][in_img]

    cols = np.clip((u / max(W_orig, 1.0) * W_g).astype(np.int64), 0, W_g - 1)
    rows = np.clip((v / max(H_orig, 1.0) * H_g).astype(np.int64), 0, H_g - 1)

    cnt = np.zeros((H_g, W_g), dtype=np.float32)
    min_r = np.full((H_g, W_g), np.inf, dtype=np.float32)
    sum_r = np.zeros((H_g, W_g), dtype=np.float32)
    sum_z = np.zeros((H_g, W_g), dtype=np.float32)
    sum_vr = np.zeros((H_g, W_g), dtype=np.float32)
    max_snr = np.full((H_g, W_g), -np.inf, dtype=np.float32)
    max_rcs = np.full((H_g, W_g), -np.inf, dtype=np.float32)

    np.add.at(cnt, (rows, cols), 1.0)
    np.minimum.at(min_r, (rows, cols), rng_v.astype(np.float32))
    np.add.at(sum_r, (rows, cols), rng_v.astype(np.float32))
    np.add.at(sum_z, (rows, cols), z_v.astype(np.float32))
    np.add.at(sum_vr, (rows, cols), vr_v.astype(np.float32))
    np.maximum.at(max_snr, (rows, cols), snr_v.astype(np.float32))
    np.maximum.at(max_rcs, (rows, cols), rcs_v.astype(np.float32))

    occ = cnt > 0.0
    safe_cnt = np.maximum(cnt, 1.0)
    grid[0] = occ.astype(np.float32)
    grid[1] = np.clip(np.log1p(cnt) / 3.0, 0.0, 1.0)
    grid[2, occ] = 1.0 / (1.0 + min_r[occ] / 6.0)
    grid[3, occ] = 1.0 / (1.0 + (sum_r[occ] / safe_cnt[occ]) / 10.0)
    grid[4, occ] = np.clip(((sum_z[occ] / safe_cnt[occ]) + 1.5) / 3.5, 0.0, 1.0)
    grid[5, occ] = np.clip((sum_vr[occ] / safe_cnt[occ]) / 5.0, -1.0, 1.0)
    grid[6, occ] = np.clip(max_snr[occ] / 35.0, 0.0, 1.0)
    grid[7, occ] = np.clip((max_rcs[occ] + 10.0) / 45.0, 0.0, 1.0)
    return grid


def downsample_quality_cues_to_8x8(
    image_quality_4hw: np.ndarray,
    grid_h: int = 8,
    grid_w: int = 8,
) -> np.ndarray:
    """Adaptive average-pool `(4, H, W)` physical quality cues to `(4, grid_h, grid_w)` float32."""
    arr = np.asarray(image_quality_4hw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 4:
        raise ValueError(f"Expected image_quality_4hw of shape (4, H, W), got {arr.shape}")
    t = torch.from_numpy(arr).unsqueeze(0)
    pooled = F.adaptive_avg_pool2d(t, (grid_h, grid_w))[0]
    return pooled.numpy().astype(np.float32)


class Radar64ResidualAdapter(nn.Module):
    """Bypass-safe 4D radar residual adapter preserving Uni-NaVid's `(B, 64, 4096)` interface."""

    def __init__(self, cfg: Optional[Radar64AdapterConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or Radar64AdapterConfig()
        c = self.cfg

        self.radar_encoder = nn.Sequential(
            nn.Conv2d(c.in_channels, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            nn.Conv2d(128, c.hidden_dim, kernel_size=1),
            nn.GroupNorm(8, c.hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.norm = nn.LayerNorm(c.hidden_dim)
        self.out_proj = nn.Linear(c.hidden_dim, c.embed_dim)
        # Zero-init residual projection so step 0 reproduces original Uni-NaVid exactly
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        if c.fusion_mode == "dynamic_gate":
            # Gate input: [q_vis_grid (4 ch), radar_occ (1 ch), radar_nearness (1 ch)] = 6 ch
            gate_layers = [nn.Conv2d(c.q_vis_channels + 2, 32, kernel_size=3, padding=1)]
            if c.gate_use_groupnorm:
                gate_layers.append(nn.GroupNorm(4, 32))
            gate_layers.extend(
                [
                    nn.SiLU(inplace=True),
                    nn.Conv2d(32, 2, kernel_size=1),
                ]
            )
            self.gate_net = nn.Sequential(*gate_layers)
            # Small non-zero init lets gate_net[0] receive gradients immediately from step 1.
            # Bias init: vis_suppress ~ sigmoid(-2.8) ≈ 0.057 (vis_keep ≈ 0.943); rad_gain ~ 2*sigmoid(0)=1.0.
            nn.init.normal_(self.gate_net[-1].weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.gate_net[-1].bias[0] = -2.8
                self.gate_net[-1].bias[1] = 0.0
        else:
            self.gate_net = None

        self.last_diagnostics: Dict[str, Any] = {}
        self.last_vis_keep_tensor: Optional[torch.Tensor] = None
        self.last_rad_gain_tensor: Optional[torch.Tensor] = None

    def forward(
        self,
        vis_embed_nav: torch.Tensor,
        radar_grid: Optional[torch.Tensor] = None,
        q_vis_grid: Optional[torch.Tensor] = None,
        radar_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply bypass-safe 4D radar residual fusion on `(B, 64, embed_dim)` tokens."""
        expected_n = self.cfg.grid_h * self.cfg.grid_w
        if vis_embed_nav.ndim != 3 or vis_embed_nav.shape[1] != expected_n:
            raise ValueError(
                f"Expected vis_embed_nav shape (B, {expected_n}, D), got {tuple(vis_embed_nav.shape)}"
            )

        # Explicit bit-for-bit bypass when radar is absent or marked invalid for all batch items
        if radar_grid is None:
            self.last_vis_keep_tensor = None
            self.last_rad_gain_tensor = None
            self.last_diagnostics = {
                "pre_shape": list(vis_embed_nav.shape),
                "post_shape": list(vis_embed_nav.shape),
                "radar_valid": 0.0,
                "bypassed": True,
                "mean_rad_presence": 0.0,
                "mean_vis_keep": 1.0,
                "mean_rad_gain": 0.0,
                "delta_norm": 0.0,
            }
            return vis_embed_nav

        B = vis_embed_nav.shape[0]
        if radar_valid is not None:
            rv = radar_valid.reshape(B).to(dtype=torch.float32, device=vis_embed_nav.device)
            if bool((rv <= 0.0).all().item()):
                self.last_vis_keep_tensor = None
                self.last_rad_gain_tensor = None
                self.last_diagnostics = {
                    "pre_shape": list(vis_embed_nav.shape),
                    "post_shape": list(vis_embed_nav.shape),
                    "radar_valid": 0.0,
                    "bypassed": True,
                    "mean_rad_presence": 0.0,
                    "mean_vis_keep": 1.0,
                    "mean_rad_gain": 0.0,
                    "delta_norm": 0.0,
                }
                return vis_embed_nav
            valid_mask = (rv > 0.0).to(dtype=torch.float32).reshape(B, 1, 1)
        else:
            valid_mask = torch.ones((B, 1, 1), dtype=torch.float32, device=vis_embed_nav.device)

        orig_dtype = vis_embed_nav.dtype
        param_device = self.out_proj.weight.device
        vis_f32 = vis_embed_nav.to(device=param_device, dtype=torch.float32)
        rad_f32 = radar_grid.to(device=param_device, dtype=torch.float32)
        valid_f32 = valid_mask.to(device=param_device, dtype=torch.float32)

        enc = self.radar_encoder(rad_f32)  # (B, hidden_dim, 8, 8)
        seq = enc.flatten(2).transpose(1, 2)  # (B, 64, hidden_dim)
        delta_raw = self.out_proj(self.norm(seq))  # (B, 64, embed_dim)
        if self.cfg.zero_center_empty_radar:
            zero_rad = torch.zeros(
                (1, self.cfg.in_channels, self.cfg.grid_h, self.cfg.grid_w),
                device=param_device,
                dtype=torch.float32,
            )
            enc_zero = self.radar_encoder(zero_rad)
            delta_zero = self.out_proj(self.norm(enc_zero.flatten(2).transpose(1, 2)))
            delta_rad = delta_raw - delta_zero
        else:
            delta_rad = delta_raw

        rad_occ_sum = rad_f32[:, 0:1].abs().sum(dim=(1, 2, 3))
        rad_presence = torch.tanh(rad_occ_sum).reshape(B, 1, 1)
        eff_valid = valid_f32 * rad_presence

        if self.cfg.fusion_mode == "fixed":
            rad_gain = torch.full((B, expected_n, 1), float(self.cfg.fixed_rad_scale), device=param_device, dtype=torch.float32)
            vis_keep = torch.ones((B, expected_n, 1), device=param_device, dtype=torch.float32)
            out_f32 = vis_f32 + eff_valid * (rad_gain * delta_rad)
        else:
            assert self.gate_net is not None
            if q_vis_grid is None:
                qv_f32 = torch.ones(
                    (B, self.cfg.q_vis_channels, self.cfg.grid_h, self.cfg.grid_w),
                    device=param_device,
                    dtype=torch.float32,
                )
            else:
                qv_f32 = q_vis_grid.to(device=param_device, dtype=torch.float32)
            gate_in = torch.cat([qv_f32, rad_f32[:, 0:1], rad_f32[:, 2:3]], dim=1)
            raw_gate = self.gate_net(gate_in).flatten(2).transpose(1, 2)  # (B, 64, 2)
            vis_suppress = torch.sigmoid(raw_gate[:, :, 0:1])
            rad_gain = 2.0 * torch.sigmoid(raw_gate[:, :, 1:2])
            vis_keep = 1.0 - eff_valid * vis_suppress
            out_f32 = vis_keep * vis_f32 + eff_valid * (rad_gain * delta_rad)

        # Guarantee exact elementwise pass-through for invalid rows in mixed batches
        if radar_valid is not None and not bool((valid_f32 > 0.0).all().item()):
            out_f32 = torch.where(valid_f32 > 0.0, out_f32, vis_f32)

        self.last_vis_keep_tensor = vis_keep if self.cfg.fusion_mode == "dynamic_gate" else None
        self.last_rad_gain_tensor = rad_gain if self.cfg.fusion_mode == "dynamic_gate" else None
        self.last_diagnostics = {
            "pre_shape": list(vis_embed_nav.shape),
            "post_shape": list(out_f32.shape),
            "radar_valid": float(valid_f32.mean().item()),
            "bypassed": False,
            "mean_rad_presence": round(float(rad_presence.mean().item()), 4),
            "mean_vis_keep": round(float(vis_keep.mean().item()), 4),
            "mean_rad_gain": round(float(rad_gain.mean().item()), 4),
            "delta_norm": round(float((eff_valid * rad_gain * delta_rad).norm(dim=-1).mean().item()), 5),
        }
        return out_f32.to(device=vis_embed_nav.device, dtype=orig_dtype)


def compute_gate_supervision_loss(
    adapter: Radar64ResidualAdapter,
    target_vis_keep: float,
    target_rad_gain: Optional[float] = None,
    rad_gain_weight: float = 0.2,
) -> torch.Tensor:
    """Compute explicit visual-reliability supervision loss on `dynamic_gate` outputs.

    During training, clean frames supervise `vis_keep -> ~0.97`, while severely degraded
    frames (fog/night/glare/blackout) supervise `vis_keep` downward so the adapter relies
    on radar geometry instead of corrupted visual tokens.
    """
    device = adapter.out_proj.weight.device
    if adapter.cfg.fusion_mode != "dynamic_gate" or adapter.last_vis_keep_tensor is None:
        return torch.zeros((), device=device, dtype=torch.float32)

    vk = adapter.last_vis_keep_tensor
    tgt_vk = torch.full_like(vk, float(np.clip(target_vis_keep, 0.0, 1.0)))
    loss = F.smooth_l1_loss(vk, tgt_vk)

    if target_rad_gain is not None and adapter.last_rad_gain_tensor is not None:
        rg = adapter.last_rad_gain_tensor
        tgt_rg = torch.full_like(rg, float(np.clip(target_rad_gain, 0.0, 2.0)))
        loss = loss + float(rad_gain_weight) * F.smooth_l1_loss(rg, tgt_rg)
    return loss

