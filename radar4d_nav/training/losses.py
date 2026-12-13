"""Multi-task training losses including Zero-Label Self-Supervised Heteroscedastic Uncertainty Loss."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def centernet_focal_loss(
    pred_logits: torch.Tensor, target_hm: torch.Tensor
) -> torch.Tensor:
    """Penalty-reduced focal loss (CenterNet/CenterPoint) for BEV obstacle heatmaps."""
    pred = torch.sigmoid(pred_logits).clamp(1e-5, 1.0 - 1e-5)
    pos_mask = target_hm.eq(1.0).float()
    neg_mask = target_hm.lt(1.0).float()
    neg_weights = torch.pow(1.0 - target_hm, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * neg_mask

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def masked_l1_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """L1 regression loss evaluated only at ground-truth obstacle center cells."""
    m = mask.unsqueeze(1).expand_as(pred)
    denom = m.sum().clamp(min=1.0)
    return (F.l1_loss(pred, target, reduction="none") * m).sum() / denom


def multiclass_dice_loss(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int = 5, ignore_index: int = -100
) -> torch.Tensor:
    """Soft multi-class Dice loss supporting ignore_index for partially labeled road masks."""
    valid = (target != ignore_index).unsqueeze(1).float()  # (B, 1, H, W)
    if valid.sum() < 1.0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    probs = F.softmax(logits, dim=1) * valid
    safe_target = torch.where(target != ignore_index, target, torch.zeros_like(target))
    target_oh = F.one_hot(safe_target.clamp(0, num_classes - 1), num_classes=num_classes)
    target_oh = target_oh.permute(0, 3, 1, 2).float() * valid

    dims = (0, 2, 3)
    inter = (probs * target_oh).sum(dim=dims)
    union = probs.sum(dim=dims) + target_oh.sum(dim=dims)
    dice = (2.0 * inter + 1.0) / (union + 1.0)
    return 1.0 - dice.mean()


def self_supervised_heteroscedastic_loss(
    vis_log_var: torch.Tensor,
    vis_aux_road_logits: torch.Tensor,
    vis_aux_hm_logits: torch.Tensor,
    target_road: torch.Tensor,
    target_hm: torch.Tensor,
    road_class_weights: torch.Tensor,
) -> torch.Tensor:
    """Zero-label self-supervised uncertainty loss (Kendall & Gal heteroscedastic formulation).

    Requires NO pixel-level degradation/visibility ground truth (`gt_vis_bev`).
    Instead, when vision fails on degraded inputs, per-cell auxiliary task error rises,
    causing the network to automatically raise log-variance s_vis = log(sigma_vis^2)
    and consequently drop visual reliability q_vis = sigmoid(-s_vis).

    Supports both full 5-class road masks and pure 3D detection benchmarks where
    unlabeled road cells are marked with `ignore_index = -100`.
    """
    has_road = (target_road != -100).any()
    per_cell_hm = F.binary_cross_entropy_with_logits(
        vis_aux_hm_logits, target_hm, reduction="none"
    ).mean(dim=1, keepdim=True)

    if has_road:
        per_cell_ce = F.cross_entropy(
            vis_aux_road_logits,
            target_road,
            weight=road_class_weights,
            ignore_index=-100,
            reduction="none",
        ).unsqueeze(1)
        vis_task_err = per_cell_ce + 2.5 * per_cell_hm
    else:
        # Pure 3D detection benchmark (e.g., S2R-Bench / VoD): amplify heatmap error + pos cells
        pos_boost = 1.0 + 6.0 * (target_hm.max(dim=1, keepdim=True).values > 0.1).float()
        vis_task_err = 6.0 * per_cell_hm * pos_boost

    s = vis_log_var.clamp(-3.5, 4.0)
    # Heteroscedastic NLL: 0.5 * exp(-s) * err + 0.5 * s
    het_loss = 0.5 * torch.exp(-s) * vis_task_err + 0.5 * s
    # Keep auxiliary visual head sharp even when uncertainty is high
    aux_anchor = 0.25 * vis_task_err
    return (het_loss + aux_anchor).mean()


class MultiTaskFusionLoss(nn.Module):
    """Combined detection + road-condition segmentation + quality/uncertainty loss."""

    def __init__(
        self,
        num_road_classes: int = 5,
        use_quality_aux: bool = False,
        use_self_supervised_unc: bool = False,
    ) -> None:
        super().__init__()
        self.num_road_classes = num_road_classes
        self.use_quality_aux = use_quality_aux
        self.use_self_supervised_unc = use_self_supervised_unc
        self.register_buffer(
            "road_class_weights",
            torch.tensor([0.6, 2.0, 1.8, 2.4, 2.2], dtype=torch.float32),
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        l_hm = centernet_focal_loss(outputs["heatmap_logits"], batch["heatmap"])
        l_off = masked_l1_loss(outputs["reg_offset"], batch["reg_offset"], batch["reg_mask"])
        l_size = masked_l1_loss(outputs["reg_size"], batch["reg_size"], batch["reg_mask"])
        l_vel = masked_l1_loss(outputs["reg_vel"], batch["reg_vel"], batch["reg_mask"])

        has_road = "road_mask" in batch and (batch["road_mask"] != -100).any()
        if has_road:
            l_ce = F.cross_entropy(
                outputs["road_logits"],
                batch["road_mask"],
                weight=self.road_class_weights,
                ignore_index=-100,
            )
            l_dice = multiclass_dice_loss(
                outputs["road_logits"], batch["road_mask"], num_classes=self.num_road_classes
            )
            l_road = l_ce + l_dice
        else:
            l_road = torch.zeros((), device=l_hm.device, dtype=l_hm.dtype)

        l_qual = torch.zeros((), device=l_hm.device, dtype=l_hm.dtype)
        if self.use_self_supervised_unc and "vis_log_var" in outputs:
            # Publication-grade QAG-Fusion++: ZERO gt_vis_bev supervision required!
            l_qual = self_supervised_heteroscedastic_loss(
                vis_log_var=outputs["vis_log_var"],
                vis_aux_road_logits=outputs["vis_aux_road_logits"],
                vis_aux_hm_logits=outputs["vis_aux_hm_logits"],
                target_road=batch["road_mask"],
                target_hm=batch["heatmap"],
                road_class_weights=self.road_class_weights,
            )
        elif self.use_quality_aux and "gt_vis_bev" in batch:
            gt_q = batch["gt_vis_bev"].unsqueeze(1)
            l_qual = F.smooth_l1_loss(outputs["q_vis"], gt_q)

        total = 1.6 * l_hm + 0.8 * l_off + 0.6 * l_size + 0.5 * l_vel + 1.4 * l_road + 0.7 * l_qual
        return {
            "total": total,
            "heatmap": l_hm.detach(),
            "reg": (l_off + l_size + l_vel).detach(),
            "road": l_road.detach(),
            "quality": l_qual.detach(),
        }
