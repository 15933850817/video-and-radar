"""Evaluation metrics for BEV obstacle detection, road condition segmentation, and gate analysis."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from radar4d_nav.data.synthetic_env import ROAD_CLASSES, ObstacleGT
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.heads import DetectedObstacle, decode_bev_obstacles


def match_detections_to_gt(
    preds: List[DetectedObstacle],
    gts: List[ObstacleGT],
    dist_thresh: float = 1.25,
    require_same_class: bool = False,
) -> Dict[str, float]:
    """Greedy closest-first matching between predicted BEV obstacles and GT obstacles."""
    if not gts and not preds:
        return {"tp": 0, "fp": 0, "fn": 0, "dist_err_sum": 0.0, "vel_err_sum": 0.0}

    matched_gt = set()
    tp = 0
    fp = 0
    dist_err_sum = 0.0
    vel_err_sum = 0.0

    for p in sorted(preds, key=lambda d: -d.score):
        best_j = -1
        best_d = dist_thresh
        for j, g in enumerate(gts):
            if j in matched_gt:
                continue
            if require_same_class and p.cls_id != g.cls_id:
                continue
            d = float(np.hypot(p.x - g.x, p.y - g.y))
            if d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            matched_gt.add(best_j)
            tp += 1
            dist_err_sum += best_d
            g = gts[best_j]
            vel_err_sum += float(np.hypot(p.vx - g.vx, p.vy - g.vy))
        else:
            fp += 1

    fn = len(gts) - len(matched_gt)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "dist_err_sum": dist_err_sum,
        "vel_err_sum": vel_err_sum,
    }


@torch.no_grad()
def evaluate_model_on_dataset(
    model: torch.nn.Module,
    dataset,
    bev_cfg: BEVGridConfig,
    batch_size: int = 16,
    device: str = "cpu",
    score_thresh: float = 0.35,
    camera_blackout: bool = False,
) -> Dict[str, float]:
    """Run full quantitative evaluation of a model on a SyntheticRadar4DDataset."""
    model.eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    tp_any = fp_any = fn_any = 0
    tp_cls = fp_cls = fn_cls = 0
    dist_err_sum = 0.0
    vel_err_sum = 0.0

    num_road = len(ROAD_CLASSES)
    inter = np.zeros(num_road, dtype=np.float64)
    union = np.zeros(num_road, dtype=np.float64)

    alpha_vis_vals: List[float] = []
    alpha_rad_vals: List[float] = []
    q_vis_vals: List[float] = []

    for batch in loader:
        img = batch["image"].to(device)
        img_q = batch["image_quality"].to(device)
        if camera_blackout:
            img = torch.zeros_like(img)
            img_q = torch.zeros_like(img_q)

        outputs = model(
            image=img,
            image_quality=img_q,
            radar_bev=batch["radar_bev"].to(device),
            radar_pts=batch["radar_pts"].to(device),
            radar_idx=batch["radar_idx"].to(device),
            bev_sample_grid=batch["bev_sample_grid"].to(device) if "bev_sample_grid" in batch else None,
            bev_valid_mask=batch["bev_valid_mask"].to(device) if "bev_valid_mask" in batch else None,
        )

        # Decode BEV obstacles
        dets_batch = decode_bev_obstacles(outputs, bev_cfg, score_thresh=score_thresh)
        idxs = batch["idx"].numpy()
        for dets, sample_idx in zip(dets_batch, idxs):
            scene, _, _ = dataset.get_scene_gt(int(sample_idx))
            m_any = match_detections_to_gt(dets, scene.obstacles, dist_thresh=1.25, require_same_class=False)
            m_cls = match_detections_to_gt(dets, scene.obstacles, dist_thresh=1.25, require_same_class=True)

            tp_any += int(m_any["tp"])
            fp_any += int(m_any["fp"])
            fn_any += int(m_any["fn"])
            dist_err_sum += float(m_any["dist_err_sum"])
            vel_err_sum += float(m_any["vel_err_sum"])

            tp_cls += int(m_cls["tp"])
            fp_cls += int(m_cls["fp"])
            fn_cls += int(m_cls["fn"])

        # Road segmentation IoU (respecting ignore_index = -100)
        pred_road = outputs["road_logits"].argmax(dim=1).cpu().numpy()
        gt_road = batch["road_mask"].numpy()
        valid_road = gt_road != -100
        for c in range(num_road):
            p_c = (pred_road == c) & valid_road
            g_c = (gt_road == c) & valid_road
            inter[c] += np.logical_and(p_c, g_c).sum()
            union[c] += np.logical_or(p_c, g_c).sum()

        alpha_vis_vals.append(float(outputs["alpha_vis"].mean().item()))
        alpha_rad_vals.append(float(outputs["alpha_rad"].mean().item()))
        q_vis_vals.append(float(outputs["q_vis"].mean().item()))

    prec_any = tp_any / max(tp_any + fp_any, 1)
    rec_any = tp_any / max(tp_any + fn_any, 1)
    f1_any = 2 * prec_any * rec_any / max(prec_any + rec_any, 1e-6)

    prec_cls = tp_cls / max(tp_cls + fp_cls, 1)
    rec_cls = tp_cls / max(tp_cls + fn_cls, 1)
    f1_cls = 2 * prec_cls * rec_cls / max(prec_cls + rec_cls, 1e-6)

    dist_mae = dist_err_sum / max(tp_any, 1)
    vel_mae = vel_err_sum / max(tp_any, 1)

    iou_per_class = inter / np.maximum(union, 1.0)
    miou = float(np.mean(iou_per_class))

    return {
        "det_f1": float(f1_any),
        "det_f1_cls": float(f1_cls),
        "det_precision": float(prec_any),
        "det_recall": float(rec_any),
        "dist_mae_m": float(dist_mae),
        "vel_mae_mps": float(vel_mae),
        "road_miou": miou,
        "iou_dry": float(iou_per_class[0]),
        "iou_wet": float(iou_per_class[1]),
        "iou_gravel": float(iou_per_class[2]),
        "iou_pothole": float(iou_per_class[3]),
        "iou_obstacle": float(iou_per_class[4]),
        "mean_alpha_vis": float(np.mean(alpha_vis_vals)),
        "mean_alpha_rad": float(np.mean(alpha_rad_vals)),
        "mean_q_vis": float(np.mean(q_vis_vals)),
    }
