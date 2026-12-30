"""Training-free 4D mmWave Radar-Guided Sparse Visual Token Selector (Tier 1).

Drop-in replacement for Uni-NaVid's uniform 8x8 GridPool (64 tokens) on the current
frame's 16x16=256 EVA-CLIP patch tokens:
  1. Projects 4D radar points (x, y, z, v_r, rcs, snr) onto the (H_p, W_p) patch grid.
  2. Computes physical saliency S_rad(p) per patch from SNR, inverse range, Doppler
     speed, and obstacle-height band, with mild spatial smoothing so sparse returns
     cover full obstacle silhouettes.
  3. Dual-path token budget:
       - Top-K radar-anchored high-resolution patch tokens (preserves spatial order).
       - Coarse global semantic fallback tokens (default 2x2 = 4 tokens) so radar-invisible
         cues (signs, doorways, puddles) are never dropped.
  4. Visual quality gating (q_vis in [0, 1]) smoothly attenuates degraded visual tokens
     under fog, darkness, glare, or camera blackout without retraining the VLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RadarTokenSelectorConfig:
    """Configuration for training-free radar-guided visual token selection."""

    grid_h: int = 16
    grid_w: int = 16
    num_radar_tokens: int = 20
    global_grid: Tuple[int, int] = (2, 2)  # 4 global fallback tokens -> total 24 tokens
    # Physical saliency weights (w1: SNR, w2: inverse range, w3: |v_r|, w4: height band)
    w_snr: float = 1.0
    w_inv_range: float = 2.0
    w_doppler: float = 1.2
    w_height: float = 0.8
    z_min: float = -1.35
    z_max: float = 2.2
    filter_by_height: bool = True
    min_range_m: float = 0.5
    max_range_m: float = 55.0
    snr_scale: float = 25.0
    doppler_scale: float = 3.0
    # Mild 3x3 smoothing so a single radar return activates neighboring object patches
    spatial_dilate_kernel: int = 3
    spatial_dilate_alpha: float = 0.20
    # Visual quality gating floor (prevents all-zero token norm collapse in frozen LLM)
    q_vis_floor: float = 0.15
    # Training-free q_vis-adaptive hybrid scoring: S = S_rad_norm + lambda * gate(q_vis) * S_vis_norm
    hybrid_vis_weight: float = 1.25
    hybrid_q_low: float = 0.15
    hybrid_q_high: float = 0.28
    # Optional adaptive budget shrink when q_vis drops below threshold
    adaptive_budget: bool = False
    min_radar_tokens_low_q: int = 8
    preserve_spatial_order: bool = True

    @property
    def num_global_tokens(self) -> int:
        return int(self.global_grid[0] * self.global_grid[1])

    @property
    def total_tokens(self) -> int:
        return int(self.num_radar_tokens + self.num_global_tokens)


def estimate_q_vis_from_cues(image_quality: torch.Tensor) -> torch.Tensor:
    """Convert 4-channel spatial image quality cues `(4, H, W)` or `(B, 4, H, W)` into scalar `q_vis` in `[0, 1]`.

    Cue layout from `radar4d_nav.data.degradation.compute_image_quality_cues`:
      ch0: local_lum (0..1)
      ch1: local_contrast (0..1)
      ch2: glare_ratio (0..1)
      ch3: local_std_norm (0..1)
    """
    if image_quality.ndim == 3:
        image_quality = image_quality.unsqueeze(0)
    if image_quality.ndim != 4 or image_quality.shape[1] != 4:
        raise ValueError(f"Expected image_quality of shape (B, 4, H, W) or (4, H, W), got {tuple(image_quality.shape)}")

    lum = image_quality[:, 0].clamp(0.0, 1.0)
    contrast = image_quality[:, 1].clamp(0.0, 1.0)
    glare = image_quality[:, 2].clamp(0.0, 1.0)
    tex_std = image_quality[:, 3].clamp(0.0, 1.0)

    # Smooth physical quality map: penalizes darkness (<0.12), overexposed glare, and low-contrast washout
    dark_ok = (lum / 0.18).clamp(0.0, 1.0)
    bright_ok = (1.0 - (lum - 0.85).clamp(min=0.0) / 0.15).clamp(0.0, 1.0)
    vis_signal = 0.45 * contrast + 0.35 * tex_std + 0.20 * (dark_ok * bright_ok)
    pixel_q = vis_signal * (1.0 - 0.80 * glare) * dark_ok
    return pixel_q.mean(dim=(1, 2)).clamp(0.0, 1.0)


def project_radar_points_to_patch_saliency(
    radar_points: np.ndarray,
    proj_matrix: np.ndarray,
    orig_img_wh: Tuple[int, int],
    cfg: RadarTokenSelectorConfig,
) -> np.ndarray:
    """Project 4D radar points `(N, >=6)` onto `(grid_h, grid_w)` patch saliency map.

    Args:
        radar_points: Array of shape `(N, 6)` with columns `[x, y, z, v_r, rcs, snr]`
            in the same ego frame as `proj_matrix`.
        proj_matrix: `(3, 4)` projection matrix mapping homogeneous ego 3D points
            `[x, y, z, 1]` to pixel coordinates `[u*d, v*d, d]` (e.g. `P2 @ R0_rect @ Tr_velo_to_cam`
            or `K @ T_ego_to_cam[:3, :]`).
        orig_img_wh: `(W_orig, H_orig)` image resolution matching `proj_matrix`.
        cfg: Selector configuration.

    Returns:
        saliency_map: `float32` array of shape `(grid_h, grid_w)` with non-negative scores.
    """
    H_p, W_p = cfg.grid_h, cfg.grid_w
    saliency = np.zeros((H_p, W_p), dtype=np.float32)
    if radar_points.size == 0 or radar_points.shape[0] == 0:
        return saliency

    pts = np.asarray(radar_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected radar_points of shape (N, >=3), got {pts.shape}")

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    v_r = pts[:, 3] if pts.shape[1] >= 4 else np.zeros_like(x)
    snr = pts[:, 5] if pts.shape[1] >= 6 else np.full_like(x, 12.0)

    rng = np.sqrt(x * x + y * y + z * z)
    in_range = (rng >= cfg.min_range_m) & (rng <= cfg.max_range_m) & np.isfinite(rng)
    if cfg.filter_by_height:
        in_range = in_range & (z >= cfg.z_min) & (z <= cfg.z_max)
    if not np.any(in_range):
        return saliency

    x, y, z, v_r, snr, rng = x[in_range], y[in_range], z[in_range], v_r[in_range], snr[in_range], rng[in_range]

    ones = np.ones_like(x)
    pts_h = np.stack([x, y, z, ones], axis=0)  # (4, M)
    uvw = np.asarray(proj_matrix, dtype=np.float64) @ pts_h  # (3, M)
    depth = uvw[2]
    valid_d = depth > 0.25
    if not np.any(valid_d):
        return saliency

    W_orig, H_orig = float(orig_img_wh[0]), float(orig_img_wh[1])
    u = uvw[0, valid_d] / depth[valid_d]
    v = uvw[1, valid_d] / depth[valid_d]
    in_img = (u >= 0.0) & (u < W_orig) & (v >= 0.0) & (v < H_orig)
    if not np.any(in_img):
        return saliency

    u = u[in_img]
    v = v[in_img]
    z_v = z[valid_d][in_img]
    vr_v = v_r[valid_d][in_img]
    snr_v = snr[valid_d][in_img]
    rng_v = rng[valid_d][in_img]

    # Compute per-point physical saliency (smooth range decay avoids near-ground clutter dominating)
    snr_norm = np.clip(snr_v / max(cfg.snr_scale, 1e-6), 0.0, 2.0)
    range_score = 1.0 / (1.0 + rng_v / 10.0)
    doppler_norm = np.clip(np.abs(vr_v) / max(cfg.doppler_scale, 1e-6), 0.0, 2.0)
    in_height = ((z_v >= cfg.z_min) & (z_v <= cfg.z_max)).astype(np.float64)

    point_score = (
        cfg.w_snr * snr_norm
        + cfg.w_inv_range * range_score
        + cfg.w_doppler * doppler_norm
        + cfg.w_height * in_height
    ).astype(np.float32)

    col = np.clip((u / max(W_orig, 1.0) * W_p).astype(np.int64), 0, W_p - 1)
    row = np.clip((v / max(H_orig, 1.0) * H_p).astype(np.int64), 0, H_p - 1)

    # Aggregate strong physical return + multi-return object density per patch
    np.maximum.at(saliency, (row, col), point_score)
    counts = np.zeros((H_p, W_p), dtype=np.float32)
    np.add.at(counts, (row, col), 1.0)
    saliency = saliency * (1.0 + 0.65 * np.log1p(counts))

    if cfg.spatial_dilate_kernel > 1 and cfg.spatial_dilate_alpha > 0.0:
        t_sal = torch.from_numpy(saliency)[None, None]
        pad = cfg.spatial_dilate_kernel // 2
        dilated = F.max_pool2d(t_sal, kernel_size=cfg.spatial_dilate_kernel, stride=1, padding=pad)
        saliency = torch.maximum(t_sal, cfg.spatial_dilate_alpha * dilated)[0, 0].numpy()

    return saliency.astype(np.float32)


class RadarGuidedTokenSelector(nn.Module):
    """Training-free drop-in replacement for Uni-NaVid's current-frame GridPool.

    Accepts `(B, H_p*W_p, C)` visual patch tokens, `(B, H_p, W_p)` radar patch saliency,
    and optional scalar `q_vis` in `[0, 1]`. Returns compact `(B, K_total, C)` tokens
    plus diagnostic metadata (selected patch indices, gate scale, token count).
    """

    def __init__(self, cfg: Optional[RadarTokenSelectorConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or RadarTokenSelectorConfig()
        # Subtle lower-center ground-plane tie-breaker prior when radar returns are sparse
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, self.cfg.grid_h),
            torch.linspace(-1.0, 1.0, self.cfg.grid_w),
            indexing="ij",
        )
        # Prefer mid-lower forward corridor (y ~ 0.65, x ~ 0.0) only as tiny tie-breaker
        prior = torch.exp(-((yy - 0.65) ** 2) / 0.18 - (xx**2) / 0.65) * 1e-3
        self.register_buffer("spatial_prior", prior.reshape(-1), persistent=False)

    def _effective_k(self, q_vis: Optional[torch.Tensor]) -> int:
        k = int(self.cfg.num_radar_tokens)
        if not self.cfg.adaptive_budget or q_vis is None:
            return k
        q_mean = float(q_vis.mean().item())
        if q_mean < 0.35:
            ratio = max(q_mean / 0.35, 0.0)
            k_min = min(self.cfg.min_radar_tokens_low_q, k)
            k = int(round(k_min + ratio * (k - k_min)))
        return max(1, min(k, self.cfg.grid_h * self.cfg.grid_w))

    def forward(
        self,
        patch_tokens: torch.Tensor,
        radar_saliency: Optional[torch.Tensor] = None,
        q_vis: Optional[torch.Tensor] = None,
        strategy: str = "radar_guided",
    ) -> Dict[str, torch.Tensor]:
        """Select compact current-frame visual tokens without any learned weights.

        Args:
            patch_tokens: `(B, H_p*W_p, C)` or `(B, H_p, W_p, C)` patch embeddings.
            radar_saliency: `(B, H_p, W_p)` or `(B, H_p*W_p)` non-negative saliency map.
            q_vis: Optional `(B,)` or `(B, 1)` visual quality score in `[0, 1]`.
            strategy: One of:
              - `"radar_guided"`: Top-K radar patches + coarse global fallback + q_vis gate (Tier 1 full)
              - `"radar_only"`: Top-K radar patches without global fallback
              - `"uniform_grid"`: Original Uni-NaVid 8x8 uniform GridPool (64 tokens)
              - `"vision_norm"`: Pure visual L2-norm Top-K (training-free visual pruning baseline)
              - `"random"`: Uniform random Top-K baseline
        """
        if patch_tokens.ndim == 4:
            B, H_p, W_p, C = patch_tokens.shape
            tokens_flat = patch_tokens.reshape(B, H_p * W_p, C)
        elif patch_tokens.ndim == 3:
            B, N_p, C = patch_tokens.shape
            H_p, W_p = self.cfg.grid_h, self.cfg.grid_w
            if N_p != H_p * W_p:
                raise ValueError(f"Expected {H_p * W_p} patch tokens, got {N_p}")
            tokens_flat = patch_tokens
        else:
            raise ValueError(f"Unsupported patch_tokens shape: {tuple(patch_tokens.shape)}")

        device = tokens_flat.device
        dtype = tokens_flat.dtype

        if q_vis is not None:
            q = q_vis.to(device=device, dtype=dtype).reshape(B, 1, 1).clamp(0.0, 1.0)
            gate = self.cfg.q_vis_floor + (1.0 - self.cfg.q_vis_floor) * q
        else:
            gate = torch.ones((B, 1, 1), device=device, dtype=dtype)

        if strategy == "uniform_grid":
            # Original Uni-NaVid: 16x16 -> 8x8 (64 tokens) average pooling
            grid_2d = tokens_flat.reshape(B, H_p, W_p, C).permute(0, 3, 1, 2)
            pooled = F.adaptive_avg_pool2d(grid_2d, (8, 8))
            out_tokens = pooled.flatten(2).transpose(1, 2)  # (B, 64, C)
            return {
                "tokens": out_tokens,
                "selected_indices": torch.arange(H_p * W_p, device=device).unsqueeze(0).expand(B, -1),
                "gate": torch.ones((B, 1, 1), device=device, dtype=dtype),
            }

        k_local = self._effective_k(q_vis if strategy == "radar_guided" else None)
        N_p = H_p * W_p
        k_local = min(k_local, N_p)

        if strategy in ("radar_guided", "radar_only"):
            if radar_saliency is None:
                scores = self.spatial_prior.to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
            else:
                sal_flat = radar_saliency.to(device=device, dtype=dtype).reshape(B, N_p)
                scores = sal_flat + self.spatial_prior.to(device=device, dtype=dtype).unsqueeze(0)
        elif strategy == "radar_vis_hybrid":
            # Normalize both modalities to [0, 1] per frame; gate visual saliency smoothly to 0 under fog/night/glare
            vis_raw = tokens_flat.norm(dim=-1)
            vis_max = vis_raw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
            vis_norm = vis_raw / vis_max

            if q_vis is not None:
                q_flat = q_vis.to(device=device, dtype=dtype).reshape(B, 1).clamp(0.0, 1.0)
                denom = max(self.cfg.hybrid_q_high - self.cfg.hybrid_q_low, 1e-4)
                vis_trust = ((q_flat - self.cfg.hybrid_q_low) / denom).clamp(0.0, 1.0) ** 2
            else:
                vis_trust = torch.ones((B, 1), device=device, dtype=dtype)

            if radar_saliency is not None:
                rad_raw = radar_saliency.to(device=device, dtype=dtype).reshape(B, N_p)
                rad_max = rad_raw.amax(dim=-1, keepdim=True).clamp(min=1e-6)
                rad_norm = rad_raw / rad_max
            else:
                rad_norm = torch.zeros((B, N_p), device=device, dtype=dtype)

            scores = (
                rad_norm
                + self.cfg.hybrid_vis_weight * vis_trust * vis_norm
                + self.spatial_prior.to(device=device, dtype=dtype).unsqueeze(0)
            )
        elif strategy == "vision_norm":
            scores = tokens_flat.norm(dim=-1)
        elif strategy == "random":
            scores = torch.rand((B, N_p), device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown token selection strategy: {strategy}")

        _, topk_idx = torch.topk(scores, k=k_local, dim=-1, largest=True, sorted=False)
        if self.cfg.preserve_spatial_order:
            topk_idx, _ = torch.sort(topk_idx, dim=-1)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, C)
        local_tokens = torch.gather(tokens_flat, dim=1, index=gather_idx)  # (B, k_local, C)

        if strategy in ("radar_guided", "radar_vis_hybrid") and self.cfg.num_global_tokens > 0:
            grid_2d = tokens_flat.reshape(B, H_p, W_p, C).permute(0, 3, 1, 2)
            global_pooled = F.adaptive_avg_pool2d(grid_2d, self.cfg.global_grid)
            global_tokens = global_pooled.flatten(2).transpose(1, 2)  # (B, G, C)
            out_tokens = torch.cat([local_tokens, global_tokens], dim=1)
            out_tokens = out_tokens * gate
        elif strategy == "radar_only":
            out_tokens = local_tokens * gate
        else:
            out_tokens = local_tokens

        return {
            "tokens": out_tokens,
            "selected_indices": topk_idx,
            "gate": gate,
        }


def build_radar_spatial_prior_prompt(
    radar_points: np.ndarray,
    q_vis: float,
    front_block_dist_m: float = 4.5,
    side_clear_dist_m: float = 4.0,
    corridor_half_width_m: float = 1.2,
    z_min: float = -1.25,
    z_max: float = 2.0,
    min_points_per_sector: int = 3,
    q_vis_trigger: float = 0.22,
) -> Dict[str, object]:
    """Generate a compact training-free 4D radar spatial safety prior for frozen Uni-NaVid.

    Only injects a concise physical hint when either:
      1. A physical obstacle blocks the immediate forward corridor (`x <= front_block_dist_m`, `|y| <= corridor_half_width_m`), OR
      2. Visual reliability `q_vis` drops below `q_vis_trigger` (fog / darkness / glare).
    In clean, unobstructed scenes, returns an empty `prompt_suffix=""` so landmark-following instructions are untouched.
    """
    pts = np.asarray(radar_points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 3:
        return {
            "front_blocked": False,
            "front_min_m": 99.0,
            "left_min_m": 99.0,
            "right_min_m": 99.0,
            "recommended_action": "forward",
            "prompt_suffix": "",
        }

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0.4) & (x <= 15.0) & (z >= z_min) & (z <= z_max)
    x, y = x[valid], y[valid]

    def _sector_min(mask: np.ndarray) -> float:
        xs = x[mask]
        if xs.size < min_points_per_sector:
            return 99.0
        # Use 15th percentile to reject single-point multipath outliers
        return float(np.percentile(xs, 15))

    front_mask = np.abs(y) <= corridor_half_width_m
    left_mask = (y > corridor_half_width_m) & (y <= corridor_half_width_m + 3.0)
    right_mask = (y < -corridor_half_width_m) & (y >= -(corridor_half_width_m + 3.0))

    front_min = _sector_min(front_mask)
    left_min = _sector_min(left_mask)
    right_min = _sector_min(right_mask)
    front_blocked = front_min <= front_block_dist_m

    if front_blocked:
        if left_min >= right_min and left_min >= side_clear_dist_m * 0.6:
            rec_act = "left"
        elif right_min > left_min and right_min >= side_clear_dist_m * 0.6:
            rec_act = "right"
        else:
            rec_act = "stop"
    else:
        rec_act = "forward"

    # Clean & unobstructed -> do NOT alter landmark instruction
    if not front_blocked and q_vis >= q_vis_trigger:
        suffix = ""
    elif front_blocked:
        vis_note = "Camera visibility is severely degraded. " if q_vis < q_vis_trigger else ""
        left_desc = f"clear (>{side_clear_dist_m:.1f}m)" if left_min > side_clear_dist_m else f"obstacle at {left_min:.1f}m"
        right_desc = f"clear (>{side_clear_dist_m:.1f}m)" if right_min > side_clear_dist_m else f"obstacle at {right_min:.1f}m"
        suffix = (
            f" [4D-Radar Safety Prior: {vis_note}FRONT BLOCKED at {front_min:.1f}m; "
            f"left is {left_desc}, right is {right_desc}. Do NOT output forward; prioritize {rec_act}.]"
        )
    else:
        # Degraded vision (fog/night), but 4D radar confirms forward path is clear
        suffix = (
            f" [4D-Radar Safety Prior: Camera visibility is severely degraded, "
            f"but 4D radar confirms the front corridor is CLEAR (>{front_block_dist_m:.1f}m). Safe to proceed forward.]"
        )

    return {
        "front_blocked": bool(front_blocked),
        "front_min_m": round(front_min, 2),
        "left_min_m": round(left_min, 2),
        "right_min_m": round(right_min, 2),
        "recommended_action": rec_act,
        "prompt_suffix": suffix,
    }
