"""Multi-Task BEV Prediction Heads: 3D/BEV Obstacle Detection + 5-Class Road Condition Segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.vision_encoder import ConvBNAct, ResBlock2D


@dataclass
class DetectedObstacle:
    """Decoded 3D/BEV obstacle detection output."""

    cls_id: int
    score: float
    x: float
    y: float
    length: float
    width: float
    height: float
    vx: float
    vy: float


class MultiTaskBEVHead(nn.Module):
    """Jointly predicts CenterNet-style BEV obstacles and 5-class road traversability/condition map."""

    def __init__(
        self,
        feat_dim: int = 32,
        num_obstacle_classes: int = 3,
        num_road_classes: int = 5,
    ) -> None:
        super().__init__()
        self.num_obstacle_classes = num_obstacle_classes
        self.num_road_classes = num_road_classes

        # Shared multi-scale BEV neck (UNet-like context aggregation)
        self.enc1 = ResBlock2D(feat_dim)
        self.down = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, stride=2, padding=1),
            ResBlock2D(feat_dim),
        )
        self.neck_fuse = nn.Sequential(
            ConvBNAct(feat_dim * 2, feat_dim, 3, stride=1, padding=1),
            ResBlock2D(feat_dim),
        )

        # Task 1: CenterNet-style Obstacle Detection branches
        self.det_shared = ConvBNAct(feat_dim, feat_dim, 3, 1, 1)
        self.heatmap_head = nn.Conv2d(feat_dim, num_obstacle_classes, kernel_size=1)
        # Initialize heatmap bias to -2.19 (p ~= 0.1) for focal loss stability
        nn.init.constant_(self.heatmap_head.bias, -2.19)

        self.offset_head = nn.Conv2d(feat_dim, 2, kernel_size=1)
        self.size_head = nn.Conv2d(feat_dim, 3, kernel_size=1)
        self.vel_head = nn.Conv2d(feat_dim, 2, kernel_size=1)

        # Task 2: Road Surface Condition & Drivable Free-Space Segmentation
        self.road_head = nn.Sequential(
            ConvBNAct(feat_dim, feat_dim, 3, 1, 1),
            nn.Conv2d(feat_dim, num_road_classes, kernel_size=1),
        )

    def forward(self, fused_bev: torch.Tensor) -> Dict[str, torch.Tensor]:
        f1 = self.enc1(fused_bev)
        f2 = self.down(f1)
        f2_up = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        neck = self.neck_fuse(torch.cat([f1, f2_up], dim=1))

        det_feat = self.det_shared(neck)
        heatmap_logits = self.heatmap_head(det_feat)
        reg_offset = torch.tanh(self.offset_head(det_feat)) * 0.5
        reg_size = F.softplus(self.size_head(det_feat)) + 0.2
        reg_vel = self.vel_head(det_feat)
        road_logits = self.road_head(neck)

        return {
            "heatmap_logits": heatmap_logits,
            "heatmap_prob": torch.sigmoid(heatmap_logits),
            "reg_offset": reg_offset,
            "reg_size": reg_size,
            "reg_vel": reg_vel,
            "road_logits": road_logits,
        }


@torch.no_grad()
def decode_bev_obstacles(
    outputs: Dict[str, torch.Tensor],
    bev_cfg: BEVGridConfig,
    score_thresh: float = 0.35,
    max_dets: int = 15,
    nms_radius_m: float = 1.0,
) -> List[List[DetectedObstacle]]:
    """Decode CenterNet-style BEV heatmaps & regression heads into structured obstacles per batch item."""
    hm = outputs["heatmap_prob"]  # (B, C, H, W)
    offset = outputs["reg_offset"]
    size = outputs["reg_size"]
    vel = outputs["reg_vel"]

    # 3x3 local peak extraction
    hm_max = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    peaks = hm * (hm == hm_max).float()

    B, _, _, _ = peaks.shape
    results: List[List[DetectedObstacle]] = []
    pre_nms_limit = max(max_dets * 4, 64)

    best_scores_all, best_cls_all = peaks.max(dim=1)  # (B, H, W)
    for b in range(B):
        best_scores = best_scores_all[b]
        ix_t, iy_t = torch.where(best_scores >= score_thresh)
        if ix_t.numel() == 0:
            results.append([])
            continue

        sc_t = best_scores[ix_t, iy_t]
        if sc_t.numel() > pre_nms_limit:
            top_vals, top_idx = torch.topk(sc_t, k=pre_nms_limit, largest=True, sorted=True)
            ix_t = ix_t[top_idx]
            iy_t = iy_t[top_idx]
            sc_t = top_vals
        else:
            order = torch.argsort(sc_t, descending=True)
            ix_t = ix_t[order]
            iy_t = iy_t[order]
            sc_t = sc_t[order]

        # Single vectorized CPU transfer for all candidate attributes
        sc_np = sc_t.cpu().numpy()
        cid_np = best_cls_all[b, ix_t, iy_t].cpu().numpy()
        ix_np = ix_t.cpu().numpy().astype(np.float32)
        iy_np = iy_t.cpu().numpy().astype(np.float32)
        off_np = offset[b, :, ix_t, iy_t].cpu().numpy()  # (2, K)
        sz_np = size[b, :, ix_t, iy_t].cpu().numpy()     # (3, K)
        vel_np = vel[b, :, ix_t, iy_t].cpu().numpy()     # (2, K)

        wx_np, wy_np = bev_cfg.bev_to_world(ix_np + off_np[0], iy_np + off_np[1])

        # Distance-based greedy NMS (already sorted descending by score)
        kept: List[DetectedObstacle] = []
        nms_r2 = nms_radius_m * nms_radius_m
        for k in range(sc_np.shape[0]):
            xk = float(wx_np[k])
            yk = float(wy_np[k])
            if all((xk - d.x) * (xk - d.x) + (yk - d.y) * (yk - d.y) > nms_r2 for d in kept):
                kept.append(
                    DetectedObstacle(
                        cls_id=int(cid_np[k]),
                        score=float(sc_np[k]),
                        x=xk,
                        y=yk,
                        length=float(sz_np[0, k]),
                        width=float(sz_np[1, k]),
                        height=float(sz_np[2, k]),
                        vx=float(vel_np[0, k]),
                        vy=float(vel_np[1, k]),
                    )
                )
                if len(kept) >= max_dets:
                    break
        results.append(kept)

    return results
