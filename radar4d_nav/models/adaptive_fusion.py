"""Core Fusion Algorithms:
  1. NaiveConcatFusion:       Fixed-weight baseline concatenation.
  2. QualityAwareGatedFusion: Prototype QAG-Fusion (supervised spatial reliability gating).
  3. QAGFusionPlusPlus:       Publication-grade QAG-Fusion++ featuring:
       - Zero-label Self-Supervised Heteroscedastic Uncertainty Estimation (NO gt_vis_bev needed!)
       - Physics-Informed Bidirectional Asymmetric Denoising:
           * Vision -> Radar ghost suppression strictly gated ON only when vision is reliable
           * Pre-attenuated vision + graceful radar fallback when vision degrades or blacks out
       - Explicit Modality Observability / Wet-Blindness Risk Map for downstream NL walking control.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from radar4d_nav.models.vision_encoder import ConvBNAct, ResBlock2D


class SqueezeExcite2D(nn.Module):
    """Channel attention block for adaptive feature recalibration."""

    def __init__(self, ch: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class QualityAwareGatedFusion(nn.Module):
    """Prototype Quality-Aware Adaptive Gated Cross-Modal BEV Fusion (QAG-Fusion v1)."""

    def __init__(self, feat_dim: int = 24) -> None:
        super().__init__()
        self.feat_dim = feat_dim

        self.vis_quality_net = nn.Sequential(
            ConvBNAct(feat_dim + 4 + 1, 24, 3, 1, 1),
            ConvBNAct(24, 16, 3, 1, 1),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.rad_quality_net = nn.Sequential(
            ConvBNAct(feat_dim + 4, 24, 3, 1, 1),
            ConvBNAct(24, 16, 3, 1, 1),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        self.vis_gate_conv = nn.Sequential(
            ConvBNAct(feat_dim * 2 + 2, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.rad_gate_conv = nn.Sequential(
            ConvBNAct(feat_dim * 2 + 2, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.cross_interact = nn.Sequential(
            ConvBNAct(feat_dim * 2, feat_dim, 3, 1, 1),
            SqueezeExcite2D(feat_dim),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.vis_sem_proj = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.post_refine = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
            ResBlock2D(feat_dim),
            SqueezeExcite2D(feat_dim),
        )

    def forward(
        self,
        vis_bev: torch.Tensor,
        rad_bev: torch.Tensor,
        vis_quality_bev: torch.Tensor,
        rad_quality_bev: torch.Tensor,
        fov_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        q_vis = torch.sigmoid(
            self.vis_quality_net(torch.cat([vis_bev, vis_quality_bev, fov_mask], dim=1))
        ) * fov_mask
        q_rad = torch.sigmoid(self.rad_quality_net(torch.cat([rad_bev, rad_quality_bev], dim=1)))

        vis_clean = vis_bev * q_vis
        gate_in = torch.cat([vis_clean, rad_bev, q_vis, q_rad], dim=1)
        raw_g_vis = torch.sigmoid(self.vis_gate_conv(gate_in)) * q_vis * fov_mask
        raw_g_rad = torch.sigmoid(self.rad_gate_conv(gate_in)) * (0.25 + 0.75 * q_rad)

        denom = raw_g_vis + raw_g_rad + 1e-5
        alpha_vis = raw_g_vis / denom
        alpha_rad = raw_g_rad / denom

        f_blend = alpha_vis * vis_clean + alpha_rad * rad_bev
        f_cross = self.cross_interact(torch.cat([vis_clean, rad_bev], dim=1))
        f_vis_sem = self.vis_sem_proj(vis_clean)
        f_fused = self.post_refine(f_blend + q_vis * (f_cross + 0.5 * f_vis_sem))

        return {
            "fused_bev": f_fused,
            "q_vis": q_vis,
            "q_rad": q_rad,
            "alpha_vis": alpha_vis.mean(dim=1, keepdim=True),
            "alpha_rad": alpha_rad.mean(dim=1, keepdim=True),
        }


class QAGFusionPlusPlus(nn.Module):
    """QAG-Fusion++: Self-Supervised Uncertainty + Bidirectional Asymmetric Denoising Fusion.

    Key Innovations:
      1. Zero-Label Self-Supervised Aleatoric Uncertainty:
         Predicts spatial log-variance s_vis = log(sigma_vis^2) trained purely via heteroscedastic
         loss on an auxiliary vision-only BEV head (NO pixel-level degradation GT required!).
         Converts uncertainty to reliability: q_vis = sigmoid(-s_vis) * fov_mask * phys_alive_gate.
      2. Bidirectional Asymmetric Denoising:
         - Vision -> 4D Radar Ghost Suppression: predicts m_keep in [0,1]; asymmetrically gated by
           M_denoise = 1 - q_vis * (1 - m_keep). In clear daylight (q_vis -> 1), crisp vision suppresses
           radar multipath ghosts; in fog/darkness/blackout (q_vis -> 0), M_denoise -> 1 so corrupted
           vision can NEVER erase true radar targets!
         - Pre-Attenuated Vision + Quality-Gated Cross-Modal Synergy & Semantic Residual.
      3. Outputs explicit `wet_blindness_map` (1 - q_vis) for uncertainty-aware walking robot control.
    """

    def __init__(
        self,
        feat_dim: int = 24,
        num_obstacle_classes: int = 3,
        num_road_classes: int = 5,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.gate_override_mode: str = "dynamic"

        # 1. Self-Supervised Heteroscedastic Uncertainty Estimator -> s_vis = log(sigma_vis^2)
        self.vis_logvar_net = nn.Sequential(
            ConvBNAct(feat_dim + 4 + 1, 24, 3, 1, 1),
            ConvBNAct(24, 16, 3, 1, 1),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        # Auxiliary vision-only heads used ONLY to self-supervise s_vis via heteroscedastic task error
        self.vis_aux_road = nn.Conv2d(feat_dim, num_road_classes, kernel_size=1)
        self.vis_aux_hm = nn.Conv2d(feat_dim, num_obstacle_classes, kernel_size=1)
        nn.init.constant_(self.vis_aux_hm.bias, -2.19)

        # 2. Radar Reliability Estimator
        self.rad_quality_net = nn.Sequential(
            ConvBNAct(feat_dim + 4, 24, 3, 1, 1),
            ConvBNAct(24, 16, 3, 1, 1),
            nn.Conv2d(16, 1, kernel_size=1),
        )

        # 3. Forward Asymmetric Pathway: Vision -> 4D Radar Multipath Ghost Suppression
        self.radar_ghost_suppress = nn.Sequential(
            ConvBNAct(feat_dim * 2 + 4, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, 1, kernel_size=1),
        )
        # Initialize bias positive (+1.5) so suppression starts conservative and learns to remove true ghosts
        nn.init.constant_(self.radar_ghost_suppress[-1].bias, 1.5)

        # 4. Adaptive Spatial-Channel Gating
        self.vis_gate_conv = nn.Sequential(
            ConvBNAct(feat_dim * 2 + 2, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.rad_gate_conv = nn.Sequential(
            ConvBNAct(feat_dim * 2 + 2, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )

        # 5. Degradation-Safe Cross-Modal Synergy & Visual Semantic Residual
        self.cross_interact = nn.Sequential(
            ConvBNAct(feat_dim * 2, feat_dim, 3, 1, 1),
            SqueezeExcite2D(feat_dim),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.vis_sem_proj = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, feat_dim, kernel_size=1),
        )
        self.post_refine = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
            ResBlock2D(feat_dim),
            SqueezeExcite2D(feat_dim),
        )

    def forward(
        self,
        vis_bev: torch.Tensor,
        rad_bev: torch.Tensor,
        vis_quality_bev: torch.Tensor,
        rad_quality_bev: torch.Tensor,
        fov_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Step 1: Self-supervised heteroscedastic visual uncertainty s_vis = log(sigma_vis^2)
        vis_log_var = self.vis_logvar_net(
            torch.cat([vis_bev, vis_quality_bev, fov_mask], dim=1)
        ).clamp(-3.5, 4.0)

        # Physics non-zero signal guard (smoothly goes to 0 on total camera blackout/pitch-black frame)
        # vis_quality_bev channels: [0: lum, 1: contrast, 2: glare, 3: std]
        lum = vis_quality_bev[:, 0:1]
        contrast = vis_quality_bev[:, 1:2]
        glare = vis_quality_bev[:, 2:3]
        phys_signal = torch.sigmoid(10.0 * (lum - 0.08)) * torch.sigmoid(
            8.0 * (contrast - 0.04)
        ) * (1.0 - 0.85 * glare)

        q_vis = torch.sigmoid(-vis_log_var) * (0.25 + 0.75 * phys_signal) * fov_mask
        q_rad = torch.sigmoid(self.rad_quality_net(torch.cat([rad_bev, rad_quality_bev], dim=1)))

        # Auxiliary vision-only predictions (for self-supervised heteroscedastic loss during training)
        vis_aux_road = self.vis_aux_road(vis_bev)
        vis_aux_hm = self.vis_aux_hm(vis_bev)

        # Step 2: Forward Asymmetric Pathway (Vision -> Radar Multipath Ghost Suppression)
        #   Strictly gated by q_vis so degraded vision NEVER deletes real radar targets!
        m_rad_keep = torch.sigmoid(
            self.radar_ghost_suppress(torch.cat([vis_bev, rad_bev, rad_quality_bev], dim=1))
        )
        m_denoise = 1.0 - q_vis * (1.0 - m_rad_keep)
        rad_clean = rad_bev * m_denoise

        # Step 3: Reverse Pathway (Pre-Attenuated Vision + Complementary Gating)
        # Use smooth sqrt(q_vis) so clean frames retain full semantic contribution (alpha_vis ~ 0.45-0.55)
        # while severely degraded/blackout frames (q_vis -> 0) still suppress corrupted vision strongly.
        q_vis_eff = torch.sqrt(q_vis.clamp(min=1e-4))
        vis_clean = vis_bev * q_vis_eff
        gate_in = torch.cat([vis_clean, rad_clean, q_vis, q_rad], dim=1)
        raw_g_vis = torch.sigmoid(self.vis_gate_conv(gate_in)) * q_vis_eff * fov_mask
        raw_g_rad = torch.sigmoid(self.rad_gate_conv(gate_in)) * (0.20 + 0.80 * q_rad)

        denom = raw_g_vis + raw_g_rad + 1e-5
        alpha_vis = raw_g_vis / denom
        alpha_rad = raw_g_rad / denom

        override = getattr(self, "gate_override_mode", "dynamic")
        if override == "dynamic":
            f_blend = alpha_vis * vis_clean + alpha_rad * rad_clean
            f_cross = self.cross_interact(torch.cat([vis_clean, rad_clean], dim=1))
            f_vis_sem = self.vis_sem_proj(vis_clean)
            f_fused = self.post_refine(f_blend + q_vis_eff * (f_cross + 0.65 * f_vis_sem))
        elif override == "fixed_50_50":
            q_fixed = 0.5 * fov_mask
            alpha_vis = 0.5 * fov_mask
            alpha_rad = 1.0 - alpha_vis
            m_denoise = torch.ones_like(m_denoise)
            vis_fixed = vis_bev * q_fixed
            f_blend = alpha_vis * vis_fixed + alpha_rad * rad_bev
            f_cross = self.cross_interact(torch.cat([vis_fixed, rad_bev], dim=1))
            f_vis_sem = self.vis_sem_proj(vis_fixed)
            f_fused = self.post_refine(f_blend + q_fixed * (f_cross + 0.65 * f_vis_sem))
        elif override == "zero_vision_unit_radar":
            alpha_vis = torch.zeros_like(alpha_vis)
            alpha_rad = torch.ones_like(alpha_rad)
            m_denoise = torch.ones_like(m_denoise)
            f_fused = self.post_refine(rad_bev)
        elif override == "zero_vision_orig_radar_scale":
            alpha_vis = torch.zeros_like(alpha_vis)
            m_denoise = torch.ones_like(m_denoise)
            f_fused = self.post_refine(alpha_rad * rad_bev)
        else:
            raise ValueError(
                f"Unknown gate_override_mode '{override}'; expected one of "
                "('dynamic', 'fixed_50_50', 'zero_vision_unit_radar', 'zero_vision_orig_radar_scale')"
            )

        return {
            "fused_bev": f_fused,
            "q_vis": q_vis,
            "q_rad": q_rad,
            "alpha_vis": alpha_vis.mean(dim=1, keepdim=True),
            "alpha_rad": alpha_rad.mean(dim=1, keepdim=True),
            "vis_log_var": vis_log_var,
            "vis_aux_road_logits": vis_aux_road,
            "vis_aux_hm_logits": vis_aux_hm,
            "ghost_suppress_map": (1.0 - m_denoise),
            "wet_blindness_map": (1.0 - q_vis),
        }


class NaiveConcatFusion(nn.Module):
    """Baseline fixed-weight concatenation fusion (for ablation against QAG-Fusion / QAG-Fusion++)."""

    def __init__(self, feat_dim: int = 24) -> None:
        super().__init__()
        self.fuse = nn.Sequential(
            ConvBNAct(feat_dim * 2, feat_dim, 3, 1, 1),
            ResBlock2D(feat_dim),
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
        )

    def forward(
        self,
        vis_bev: torch.Tensor,
        rad_bev: torch.Tensor,
        vis_quality_bev: torch.Tensor,
        rad_quality_bev: torch.Tensor,
        fov_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, _, H, W = vis_bev.shape
        fused = self.fuse(torch.cat([vis_bev, rad_bev], dim=1))
        half = torch.full((B, 1, H, W), 0.5, device=vis_bev.device, dtype=vis_bev.dtype)
        return {
            "fused_bev": fused,
            "q_vis": fov_mask,
            "q_rad": torch.ones_like(half),
            "alpha_vis": half * fov_mask,
            "alpha_rad": 1.0 - half * fov_mask,
        }
