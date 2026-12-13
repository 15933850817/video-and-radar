"""4D mmWave Radar Pillar Feature Network (PFN) + Multi-Scale BEV Encoder."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from radar4d_nav.data.radar4d_processing import RADAR_BEV_CHANNELS
from radar4d_nav.models.vision_encoder import ConvBNAct, ResBlock2D


class Radar4DPillarEncoder(nn.Module):
    """Encodes 4D mmWave radar (x, y, z, v_r, rcs, snr) via PointPillars PFN + dense BEV stats."""

    def __init__(
        self,
        grid_h: int = 32,
        grid_w: int = 32,
        feat_dim: int = 32,
        pfn_dim: int = 24,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.pfn_dim = pfn_dim

        # Point-level Pillar Feature Network (processes [x,y,z,vr,rcs,snr,dx,dy,valid])
        self.pfn = nn.Sequential(
            nn.Linear(9, pfn_dim, bias=False),
            nn.LayerNorm(pfn_dim),
            nn.SiLU(inplace=True),
            nn.Linear(pfn_dim, pfn_dim, bias=False),
            nn.LayerNorm(pfn_dim),
            nn.SiLU(inplace=True),
        )

        # Combine scattered PFN features + 12-channel dense 4D BEV statistics
        in_ch = pfn_dim + RADAR_BEV_CHANNELS
        self.stem = nn.Sequential(
            ConvBNAct(in_ch, feat_dim, 3, stride=1, padding=1),
            ResBlock2D(feat_dim),
        )
        # Multi-scale BEV context helps suppress sparse multipath ghosts & group obstacle clusters
        self.down = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, stride=2, padding=1),
            ResBlock2D(feat_dim),
        )
        self.fuse = nn.Sequential(
            ConvBNAct(feat_dim * 2, feat_dim, 3, stride=1, padding=1),
            ResBlock2D(feat_dim),
        )

    def _scatter_pfn_to_bev(
        self,
        radar_pts: torch.Tensor,
        radar_idx: torch.Tensor,
    ) -> torch.Tensor:
        """Scatter point-level 4D radar PFN features into BEV grid using max-pooling per pillar."""
        B, N, _ = radar_pts.shape
        H, W = self.grid_h, self.grid_w
        valid = radar_pts[:, :, 8:9]  # (B, N, 1)

        pt_feat = self.pfn(radar_pts) * valid  # (B, N, pfn_dim)
        # Scatter-max via flat index into (B, H*W, pfn_dim)
        ix = radar_idx[:, :, 0].clamp(0, H - 1)
        iy = radar_idx[:, :, 1].clamp(0, W - 1)
        flat_idx = (ix * W + iy).unsqueeze(-1).expand(-1, -1, self.pfn_dim)  # (B, N, C)

        # Use scatter_reduce('amax') starting from zeros (ReLU/SiLU features shifted safely via valid)
        bev_flat = torch.zeros((B, H * W, self.pfn_dim), device=radar_pts.device, dtype=pt_feat.dtype)
        # Add mean-like accumulation for stability alongside max
        bev_flat = bev_flat.scatter_reduce(1, flat_idx, pt_feat, reduce="amax", include_self=True)
        bev_flat = bev_flat.reshape(B, H * W, self.pfn_dim)
        bev_pfn = bev_flat.transpose(1, 2).reshape(B, self.pfn_dim, H, W)
        return bev_pfn

    def forward(
        self,
        radar_bev: torch.Tensor,
        radar_pts: torch.Tensor,
        radar_idx: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Encode 4D radar point cloud into BEV feature map + radar reliability cues.

        Args:
            radar_bev: (B, 12, H, W) dense 4D radar statistics
            radar_pts: (B, N, 9) padded 4D radar points
            radar_idx: (B, N, 2) BEV indices
        Returns:
            dict with:
              'rad_bev': (B, feat_dim, H, W)
              'rad_quality_bev': (B, 4, H, W) -> [occupancy, log_count, snr_max, z_std]
        """
        bev_pfn = self._scatter_pfn_to_bev(radar_pts, radar_idx)
        x = torch.cat([bev_pfn, radar_bev], dim=1)
        f1 = self.stem(x)
        f2 = self.down(f1)
        f2_up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        rad_bev = self.fuse(torch.cat([f1, f2_up], dim=1))

        # Physical 4D radar reliability cues: occupancy, density, SNR, elevation spread
        rad_quality_bev = torch.stack(
            [
                radar_bev[:, 0],   # occupancy
                radar_bev[:, 1],   # log_count
                radar_bev[:, 11],  # max_snr
                radar_bev[:, 5],   # z_std
            ],
            dim=1,
        )
        return {
            "rad_bev": rad_bev,
            "rad_quality_bev": rad_quality_bev,
        }
