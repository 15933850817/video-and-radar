"""Vision Backbone with IMU-Stabilized Dynamic Perspective-to-BEV & 4D Radar Elevation-Guided Lifting."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration


class ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch, 3, 1, 1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class VisionBEVEncoder(nn.Module):
    """Extracts 2D image semantics and lifts them to gravity-aligned BEV.

    Supports:
      1. Dynamic IMU-stabilized per-frame projection grids (eliminating walking-robot pitch/roll smear).
      2. Optional 4D Radar elevation-guided height-anchor attention (Radar-Guided Lifting).
    """

    def __init__(
        self,
        bev_cfg: BEVGridConfig,
        cam_cfg: CameraCalibration,
        feat_dim: int = 24,
        height_anchors: Tuple[float, ...] = (0.0, 0.35, 0.75, 1.25),
        use_radar_elev_guidance: bool = False,
        vision_backbone: str = "tiny",
    ) -> None:
        super().__init__()
        if len(height_anchors) == 0:
            raise ValueError("height_anchors must contain at least one elevation value")
        self.feat_dim = feat_dim
        self.num_heights = len(height_anchors)
        self.use_radar_elev_guidance = use_radar_elev_guidance
        self.vision_backbone = vision_backbone.lower()
        if self.vision_backbone not in ("tiny", "resnet18"):
            raise ValueError(
                f"Unsupported vision_backbone '{vision_backbone}'; expected 'tiny' or 'resnet18'"
            )

        sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(
            bev_cfg, height_anchors=height_anchors
        )
        self.register_buffer("sample_grid", torch.from_numpy(sample_grid))
        self.register_buffer("valid_mask", torch.from_numpy(valid_mask))
        fov_union = (valid_mask.max(axis=0) > 0.5).astype("float32")
        self.register_buffer("fov_mask", torch.from_numpy(fov_union)[None, None, :, :])

        if self.vision_backbone == "resnet18":
            try:
                import torchvision.models as tvm  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "vision_backbone='resnet18' requires torchvision: pip install torchvision"
                ) from exc
            try:
                res = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
            except Exception:
                res = tvm.resnet18(weights=None)
            self.res_stem = nn.Sequential(res.conv1, res.bn1, res.relu, res.maxpool, res.layer1)  # /4, 64ch
            self.res_l2 = res.layer2  # /8, 128ch
            self.res_l3 = res.layer3  # /16, 256ch
            self.lat1 = ConvBNAct(64, feat_dim, 1, 1, 0)
            self.lat2 = ConvBNAct(128, feat_dim, 1, 1, 0)
            self.lat3 = ConvBNAct(256, feat_dim, 1, 1, 0)
            self.fuse_2d = ConvBNAct(feat_dim * 3, feat_dim, 3, 1, 1)
            self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        else:
            # Lightweight multi-scale 2D RGB backbone (stride-2 stem like ResNet/YOLOv8, Raspberry Pi CPU friendly)
            self.stem = nn.Sequential(
                ConvBNAct(3, feat_dim, 3, stride=2, padding=1),
                ResBlock2D(feat_dim),
            )
            self.down = nn.Sequential(
                ConvBNAct(feat_dim, feat_dim, 3, stride=2, padding=1),
                ResBlock2D(feat_dim),
            )
            self.fuse_2d = ConvBNAct(feat_dim * 2, feat_dim, 1, stride=1, padding=0)

        # Optional 4D Radar elevation-guided height-slice weighting (4 radar cues: occ, z_mean, z_max, z_min)
        if use_radar_elev_guidance:
            self.height_attn = nn.Sequential(
                ConvBNAct(feat_dim * self.num_heights + 4, feat_dim, 3, stride=1, padding=1),
                nn.Conv2d(feat_dim, self.num_heights, kernel_size=1),
            )
            self.height_fuse = nn.Sequential(
                ConvBNAct(feat_dim * (self.num_heights + 1), feat_dim, 3, stride=1, padding=1),
                ResBlock2D(feat_dim),
            )
        else:
            self.height_attn = None
            self.height_fuse = nn.Sequential(
                ConvBNAct(feat_dim * self.num_heights, feat_dim, 3, stride=1, padding=1),
                ResBlock2D(feat_dim),
            )

    def forward(
        self,
        image: torch.Tensor,
        image_quality: torch.Tensor,
        bev_sample_grid: Optional[torch.Tensor] = None,
        bev_valid_mask: Optional[torch.Tensor] = None,
        radar_elev_cues: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B = image.shape[0]
        if self.vision_backbone == "resnet18":
            x_norm = (image - self.img_mean) / self.img_std
            c1 = self.res_stem(x_norm)
            c2 = self.res_l2(c1)
            c3 = self.res_l3(c2)
            p1 = self.lat1(c1)
            p2 = F.interpolate(self.lat2(c2), size=p1.shape[-2:], mode="bilinear", align_corners=False)
            p3 = F.interpolate(self.lat3(c3), size=p1.shape[-2:], mode="bilinear", align_corners=False)
            f_2d = self.fuse_2d(torch.cat([p1, p2, p3], dim=1))
        else:
            f_s2 = self.stem(image)
            f_s4 = self.down(f_s2)
            f_s4_up = F.interpolate(f_s4, size=f_s2.shape[-2:], mode="bilinear", align_corners=False)
            f_2d = self.fuse_2d(torch.cat([f_s2, f_s4_up], dim=1))

        # Use dynamic IMU-stabilized per-sample grids when provided; otherwise static nominal grid
        if bev_sample_grid is not None and bev_valid_mask is not None:
            grids = bev_sample_grid  # (B, K, H, W, 2)
            valids = bev_valid_mask  # (B, K, H, W)
            fov_mask = (valids.max(dim=1, keepdim=True).values > 0.5).to(image.dtype)
        else:
            grids = self.sample_grid.unsqueeze(0).expand(B, -1, -1, -1, -1)
            valids = self.valid_mask.unsqueeze(0).expand(B, -1, -1, -1)
            fov_mask = self.fov_mask.expand(B, -1, -1, -1)

        lifted_slices = []
        for k in range(self.num_heights):
            grid_k = grids[:, k]
            mask_k = valids[:, k : k + 1]
            sampled = F.grid_sample(
                f_2d, grid_k, mode="bilinear", padding_mode="zeros", align_corners=True
            )
            lifted_slices.append(sampled * mask_k)

        cat_slices = torch.cat(lifted_slices, dim=1)

        if self.use_radar_elev_guidance and self.height_attn is not None:
            if radar_elev_cues is None:
                radar_elev_cues = torch.zeros(
                    (B, 4, *cat_slices.shape[-2:]), device=image.device, dtype=image.dtype
                )
            h_weights = torch.softmax(
                self.height_attn(torch.cat([cat_slices, radar_elev_cues], dim=1)), dim=1
            )  # (B, K, H, W)
            # Weighted sum across height slices guided by 4D radar elevation
            stacked = torch.stack(lifted_slices, dim=1)  # (B, K, C, H, W)
            radar_guided_slice = (stacked * h_weights.unsqueeze(2)).sum(dim=1)  # (B, C, H, W)
            vis_bev = self.height_fuse(torch.cat([cat_slices, radar_guided_slice], dim=1))
        else:
            vis_bev = self.height_fuse(cat_slices)

        vis_bev = vis_bev * fov_mask

        # Project physical visual quality cues into BEV
        q_sum = None
        w_sum = torch.zeros((B, 1, *valids.shape[-2:]), device=image.device, dtype=image.dtype)
        for k in range(self.num_heights):
            grid_k = grids[:, k]
            mask_k = valids[:, k : k + 1]
            q_k = F.grid_sample(
                image_quality, grid_k, mode="bilinear", padding_mode="zeros", align_corners=True
            )
            q_sum = q_k * mask_k if q_sum is None else q_sum + q_k * mask_k
            w_sum = w_sum + mask_k
        vis_quality_bev = q_sum / w_sum.clamp(min=1.0)

        return {
            "vis_bev": vis_bev,
            "vis_quality_bev": vis_quality_bev,
            "fov_mask": fov_mask,
        }
