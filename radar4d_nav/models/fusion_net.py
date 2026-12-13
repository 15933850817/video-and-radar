"""Unified 4D mmWave Radar + Vision BEV Perception Network supporting all Ablation & QAG-Fusion++ Modes."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.adaptive_fusion import (
    NaiveConcatFusion,
    QAGFusionPlusPlus,
    QualityAwareGatedFusion,
)
from radar4d_nav.models.heads import MultiTaskBEVHead
from radar4d_nav.models.radar4d_encoder import Radar4DPillarEncoder
from radar4d_nav.models.vision_encoder import VisionBEVEncoder


class Radar4DVisionBEVNet(nn.Module):
    """End-to-end 4D Radar + Vision BEV perception network.

    Supports 5 modes for rigorous ablation studies:
      - 'vision_only':    Camera Perspective-to-BEV only
      - 'radar_only':     4D mmWave Radar Pillar-BEV only
      - 'naive_concat':   Fixed-weight feature concatenation fusion
      - 'adaptive_gated': QAG-Fusion v1 (supervised spatial reliability gating)
      - 'qag_fusion_pp':  QAG-Fusion++ (4D radar elevation-guided lifting + self-supervised
                          heteroscedastic uncertainty + bidirectional asymmetric denoising)
    """

    VALID_MODES = ("vision_only", "radar_only", "naive_concat", "adaptive_gated", "qag_fusion_pp")

    def __init__(
        self,
        bev_cfg: BEVGridConfig,
        cam_cfg: CameraCalibration,
        fusion_mode: str = "qag_fusion_pp",
        feat_dim: int = 24,
        height_anchors: Tuple[float, ...] = (0.0, 0.35, 0.75, 1.25),
        num_obstacle_classes: int = 3,
        num_road_classes: int = 5,
        modality_dropout_prob: float = 0.25,
        vision_backbone: str = "tiny",
    ) -> None:
        super().__init__()
        if fusion_mode not in self.VALID_MODES:
            raise ValueError(f"Invalid fusion_mode '{fusion_mode}', expected one of {self.VALID_MODES}")

        self.fusion_mode = fusion_mode
        self.feat_dim = feat_dim
        self.modality_dropout_prob = modality_dropout_prob
        self.vision_backbone = vision_backbone

        self.use_vision = fusion_mode in ("vision_only", "naive_concat", "adaptive_gated", "qag_fusion_pp")
        self.use_radar = fusion_mode in ("radar_only", "naive_concat", "adaptive_gated", "qag_fusion_pp")

        if self.use_vision:
            self.vision_encoder = VisionBEVEncoder(
                bev_cfg=bev_cfg,
                cam_cfg=cam_cfg,
                feat_dim=feat_dim,
                height_anchors=height_anchors,
                use_radar_elev_guidance=(fusion_mode == "qag_fusion_pp"),
                vision_backbone=vision_backbone,
            )
        if self.use_radar:
            self.radar_encoder = Radar4DPillarEncoder(
                grid_h=bev_cfg.grid_h,
                grid_w=bev_cfg.grid_w,
                feat_dim=feat_dim,
            )

        if fusion_mode == "qag_fusion_pp":
            self.fusion = QAGFusionPlusPlus(
                feat_dim=feat_dim,
                num_obstacle_classes=num_obstacle_classes,
                num_road_classes=num_road_classes,
            )
        elif fusion_mode == "adaptive_gated":
            self.fusion = QualityAwareGatedFusion(feat_dim=feat_dim)
        elif fusion_mode == "naive_concat":
            self.fusion = NaiveConcatFusion(feat_dim=feat_dim)
        else:
            self.fusion = None

        self.head = MultiTaskBEVHead(
            feat_dim=feat_dim,
            num_obstacle_classes=num_obstacle_classes,
            num_road_classes=num_road_classes,
        )

    def forward(
        self,
        image: torch.Tensor,
        image_quality: torch.Tensor,
        radar_bev: torch.Tensor,
        radar_pts: torch.Tensor,
        radar_idx: torch.Tensor,
        bev_sample_grid: Optional[torch.Tensor] = None,
        bev_valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = image.shape[0]
        H, W = radar_bev.shape[-2:]
        device = image.device
        dtype = image.dtype

        if self.fusion_mode == "vision_only":
            v_out = self.vision_encoder(
                image, image_quality, bev_sample_grid=bev_sample_grid, bev_valid_mask=bev_valid_mask
            )
            fused_bev = v_out["vis_bev"]
            fusion_meta = {
                "q_vis": v_out["fov_mask"],
                "q_rad": torch.zeros((B, 1, H, W), device=device, dtype=dtype),
                "alpha_vis": v_out["fov_mask"],
                "alpha_rad": torch.zeros((B, 1, H, W), device=device, dtype=dtype),
            }
        elif self.fusion_mode == "radar_only":
            r_out = self.radar_encoder(radar_bev, radar_pts, radar_idx)
            fused_bev = r_out["rad_bev"]
            ones = torch.ones((B, 1, H, W), device=device, dtype=dtype)
            fusion_meta = {
                "q_vis": torch.zeros_like(ones),
                "q_rad": ones,
                "alpha_vis": torch.zeros_like(ones),
                "alpha_rad": ones,
            }
        else:
            r_out = self.radar_encoder(radar_bev, radar_pts, radar_idx)
            # Extract 4D radar elevation cues [occ, z_mean, z_max, z_min] to guide visual lifting in QAG-Fusion++
            radar_elev_cues = (
                torch.stack([radar_bev[:, 0], radar_bev[:, 2], radar_bev[:, 3], radar_bev[:, 4]], dim=1)
                if self.fusion_mode == "qag_fusion_pp"
                else None
            )
            v_out = self.vision_encoder(
                image,
                image_quality,
                bev_sample_grid=bev_sample_grid,
                bev_valid_mask=bev_valid_mask,
                radar_elev_cues=radar_elev_cues,
            )

            vis_bev = v_out["vis_bev"]
            vis_q = v_out["vis_quality_bev"]
            rad_bev = r_out["rad_bev"]
            rad_q = r_out["rad_quality_bev"]
            fov_mask = v_out["fov_mask"]

            # Stochastic modality dropout during training for adaptive fusion modes
            if (
                self.training
                and self.fusion_mode in ("adaptive_gated", "qag_fusion_pp")
                and self.modality_dropout_prob > 0.0
            ):
                drop_rand = torch.rand((B, 1, 1, 1), device=device)
                drop_vis = (drop_rand < self.modality_dropout_prob * 0.70).to(dtype)
                drop_rad = (
                    (drop_rand >= self.modality_dropout_prob * 0.70)
                    & (drop_rand < self.modality_dropout_prob)
                ).to(dtype)
                vis_bev = vis_bev * (1.0 - drop_vis)
                vis_q = vis_q * (1.0 - drop_vis)
                fov_mask = fov_mask * (1.0 - drop_vis)
                rad_bev = rad_bev * (1.0 - drop_rad)
                rad_q = rad_q * (1.0 - drop_rad)

            f_out = self.fusion(vis_bev, rad_bev, vis_q, rad_q, fov_mask)
            fused_bev = f_out["fused_bev"]
            fusion_meta = {k: v for k, v in f_out.items() if k != "fused_bev"}

        head_out = self.head(fused_bev)
        head_out.update(fusion_meta)
        return head_out
