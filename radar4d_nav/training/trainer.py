"""Training loop with checkpointing and multi-condition adverse-weather stress testing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from radar4d_nav.data.dataset import SyntheticRadar4DDataset
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.training.losses import MultiTaskFusionLoss
from radar4d_nav.training.metrics import evaluate_model_on_dataset


def train_fusion_model(
    model: torch.nn.Module,
    train_dataset: SyntheticRadar4DDataset,
    val_dataset: SyntheticRadar4DDataset,
    bev_cfg: BEVGridConfig,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
    save_path: Optional[Path] = None,
    use_quality_aux: bool = False,
    use_self_supervised_unc: bool = False,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """Train a Radar4DVisionBEVNet variant and save best checkpoint by combined F1 + mIoU."""
    model = model.to(device)
    criterion = MultiTaskFusionLoss(
        use_quality_aux=use_quality_aux,
        use_self_supervised_unc=use_self_supervised_unc,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_det_f1": [],
        "val_road_miou": [],
    }
    best_score = -1.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            batch_dev = {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                image=batch_dev["image"],
                image_quality=batch_dev["image_quality"],
                radar_bev=batch_dev["radar_bev"],
                radar_pts=batch_dev["radar_pts"],
                radar_idx=batch_dev["radar_idx"],
                bev_sample_grid=batch_dev.get("bev_sample_grid"),
                bev_valid_mask=batch_dev.get("bev_valid_mask"),
            )
            losses = criterion(outputs, batch_dev)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += float(losses["total"].item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)
        history["train_loss"].append(avg_loss)

        # Evaluate periodically and on final epoch
        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            val_metrics = evaluate_model_on_dataset(
                model, val_dataset, bev_cfg, batch_size=batch_size, device=device
            )
            det_f1 = val_metrics["det_f1"]
            road_miou = val_metrics["road_miou"]
            history["val_det_f1"].append(det_f1)
            history["val_road_miou"].append(road_miou)

            score = 0.55 * det_f1 + 0.45 * road_miou
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if verbose:
                elapsed = time.time() - t0
                print(
                    f"  [Epoch {epoch:02d}/{epochs}] loss={avg_loss:.3f} | "
                    f"val F1={det_f1:.3f} (cls={val_metrics['det_f1_cls']:.3f}) | "
                    f"road mIoU={road_miou:.3f} | dist_MAE={val_metrics['dist_mae_m']:.2f}m "
                    f"({elapsed:.1f}s)"
                )

    if best_state is not None:
        model.load_state_dict(best_state)
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, save_path)

    return history
