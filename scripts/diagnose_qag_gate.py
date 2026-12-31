#!/usr/bin/env python3
"""Same-Checkpoint Gate Diagnosis for QAG-Fusion++ (Evidence Gap Report P1).

Tests the EXACT SAME trained `qag_fusion_pp.pt` checkpoint on the EXACT SAME `frame_ids`
across Clean, Fog+Night, Camera Blackout, and optional Real Rain (S2R-R) under 4 gate modes:
  1. `dynamic`:                      Original learned QAG-Fusion++ dynamic gate
  2. `fixed_50_50`:                  Fixed 50/50 visual-radar blending (no radar ghost deletion)
  3. `zero_vision_unit_radar`:       Zero visual contribution, unattenuated radar (`post_refine(rad_bev)`)
  4. `zero_vision_orig_radar_scale`: Zero visual contribution, preserving original dynamic `alpha_rad` scale

If zeroing vision recovers AP on Real Rain / Blackout, residual visual contamination is
hurting detection. If not, check radar feature scaling, valid frames, and calibration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, evaluate_public_dataset
from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet

DIAG_MODES: Tuple[str, ...] = (
    "dynamic",
    "fixed_50_50",
    "zero_vision_unit_radar",
    "zero_vision_orig_radar_scale",
)


def _git_provenance(repo_dir: Path) -> Dict[str, Any]:
    commit = "unknown"
    dirty = None
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def _file_sha256_prefix(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def resolve_rain_dir(rain_root: Optional[str]) -> Optional[Path]:
    """Auto-locate S2R-R `rain` folder from direct path or `s2r_real/{val,test}` parent."""
    if not rain_root:
        return None
    root = Path(rain_root)
    if not root.exists():
        return None
    if (root / "image").is_dir():
        return root
    for rel in ("rain", "test/rain", "val/rain"):
        cand = root / rel
        if cand.is_dir() and (cand / "image").is_dir():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-checkpoint gate diagnosis for QAG-Fusion++ (P1)")
    parser.add_argument("--ckpt-path", type=str, required=True, help="Path to trained qag_fusion_pp.pt")
    parser.add_argument("--s2r-clean-test", type=str, default=str(PROJECT_ROOT / "data/s2r_bench/s2r_clean/test"))
    parser.add_argument("--s2r-rain-root", type=str, default=None, help="Path to S2R-R root or rain/ subfolder")
    parser.add_argument("--vision-backbone", choices=["tiny", "resnet18"], default="resnet18")
    parser.add_argument("--feat-dim", type=int, default=64)
    parser.add_argument("--img-h", type=int, default=180)
    parser.add_argument("--img-w", type=int, default=320)
    parser.add_argument("--bev-h", type=int, default=64)
    parser.add_argument("--bev-w", type=int, default=64)
    parser.add_argument("--x-max", type=float, default=60.0)
    parser.add_argument("--y-max", type=float, default=24.0)
    parser.add_argument("--max-points", type=int, default=512)
    parser.add_argument("--dist-thresh", type=float, default=2.5)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cache-dir", type=str, default=str(PROJECT_ROOT / "data/s2r_bench/cache/gate_diag"))
    parser.add_argument("--out-json", type=str, default=str(PROJECT_ROOT / "outputs/qag_gate_diagnosis.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    bev_cfg = BEVGridConfig(
        x_min=0.0,
        x_max=args.x_max,
        y_min=-args.y_max,
        y_max=args.y_max,
        z_min=-3.5,
        z_max=2.5,
        grid_h=args.bev_h,
        grid_w=args.bev_w,
    )
    cam_cfg = CameraCalibration(img_h=args.img_h, img_w=args.img_w)
    height_anchors = (-1.6, -0.8, 0.0, 0.8)

    model = Radar4DVisionBEVNet(
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        fusion_mode="qag_fusion_pp",
        feat_dim=args.feat_dim,
        height_anchors=height_anchors,
        vision_backbone=args.vision_backbone,
    ).to(device)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    cache_root = Path(args.cache_dir)
    clean_cache = cache_root / f"clean_{args.img_h}x{args.img_w}_{args.bev_h}x{args.bev_w}"
    ds_clean = Public4DRadarDataset(
        split_root=args.s2r_clean_test,
        bev_cfg=bev_cfg,
        dataset_format="s2r_bench",
        radar_sensor="arbe",
        img_size=(args.img_h, args.img_w),
        height_anchors=height_anchors,
        max_points=args.max_points,
        mode="eval",
        eval_condition="clean",
        eval_severity=0.0,
        max_frames=args.max_frames,
        stride=args.stride,
        cache_dir=clean_cache,
        seed=args.seed,
    )
    ds_fog_night = Public4DRadarDataset(
        split_root=args.s2r_clean_test,
        bev_cfg=bev_cfg,
        dataset_format="s2r_bench",
        radar_sensor="arbe",
        img_size=(args.img_h, args.img_w),
        height_anchors=height_anchors,
        max_points=args.max_points,
        mode="eval",
        eval_condition="extreme_fog_night",
        eval_severity=0.85,
        max_frames=args.max_frames,
        stride=args.stride,
        cache_dir=clean_cache,
        seed=args.seed,
    )

    conditions: List[Tuple[str, Public4DRadarDataset, bool]] = [
        ("Clean", ds_clean, False),
        ("Fog+Night", ds_fog_night, False),
        ("Cam Blackout", ds_clean, True),
    ]

    rain_dir = resolve_rain_dir(args.s2r_rain_root)
    if rain_dir is not None:
        ds_rain = Public4DRadarDataset(
            split_root=rain_dir,
            bev_cfg=bev_cfg,
            dataset_format="s2r_bench",
            radar_sensor="arbe",
            img_size=(args.img_h, args.img_w),
            height_anchors=height_anchors,
            max_points=args.max_points,
            mode="eval",
            eval_condition="clean",
            eval_severity=0.0,
            max_frames=args.max_frames,
            stride=args.stride,
            cache_dir=cache_root / f"rain_{args.img_h}x{args.img_w}_{args.bev_h}x{args.bev_w}",
            seed=args.seed,
        )
        conditions.append(("Real Rain", ds_rain, False))
    elif args.s2r_rain_root:
        print(f"[WARN] Could not resolve S2R-R rain directory from: {args.s2r_rain_root}")

    print(
        f"\n=== P1 Same-Checkpoint Gate Diagnosis ({ckpt_path.name}, device={device}, "
        f"backbone={args.vision_backbone}, feat_dim={args.feat_dim}) ==="
    )
    header = (
        f"{'Condition':<13} | {'Mode':<28} | {'AP_R40%':>7} | {'F1':>5} | "
        f"{'q_vis':>5} | {'a_vis':>5} | {'a_rad':>5} | {'dAP vs dyn':>10}"
    )
    print(header)
    print("-" * len(header))

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    frame_ids_by_cond: Dict[str, List[str]] = {}
    interpretations: Dict[str, str] = {}

    for cond_name, ds, blackout in conditions:
        results[cond_name] = {}
        frame_ids_by_cond[cond_name] = list(ds.frame_ids)
        dyn_ap: Optional[float] = None
        for mode in DIAG_MODES:
            model.fusion.gate_override_mode = mode
            m = evaluate_public_dataset(
                model,
                ds,
                bev_cfg,
                batch_size=args.batch_size,
                device=device,
                dist_thresh=args.dist_thresh,
                camera_blackout=blackout,
            )
            results[cond_name][mode] = {k: round(float(v), 5) for k, v in m.items()}
            ap_pct = m["bev_ap_all"] * 100.0
            if mode == "dynamic":
                dyn_ap = ap_pct
                delta_str = "   (ref)"
            else:
                delta_str = f"{ap_pct - (dyn_ap or 0.0):+9.2f}%"
            print(
                f"{cond_name:<13} | {mode:<28} | {ap_pct:6.2f}% | {m['bev_f1_all']:5.3f} | "
                f"{m['mean_q_vis']:5.3f} | {m['mean_alpha_vis']:5.3f} | {m['mean_alpha_rad']:5.3f} | {delta_str:>10}",
                flush=True,
            )

        # Automated P1 diagnostic conclusion for adverse conditions
        if cond_name in ("Real Rain", "Cam Blackout", "Fog+Night"):
            ap_dyn = results[cond_name]["dynamic"]["bev_ap_all"] * 100.0
            ap_zv_unit = results[cond_name]["zero_vision_unit_radar"]["bev_ap_all"] * 100.0
            ap_zv_orig = results[cond_name]["zero_vision_orig_radar_scale"]["bev_ap_all"] * 100.0
            if ap_zv_unit - ap_dyn >= 1.5 or ap_zv_orig - ap_dyn >= 1.5:
                interpretations[cond_name] = (
                    f"Residual vision HURTS detection on {cond_name}: zeroing vision raises AP "
                    f"from {ap_dyn:.2f}% to {ap_zv_unit:.2f}% (unit radar) / {ap_zv_orig:.2f}% (orig radar scale)."
                )
            elif ap_dyn - max(ap_zv_unit, ap_zv_orig) >= 1.5:
                interpretations[cond_name] = (
                    f"Dynamic gate adds positive signal on {cond_name}: dynamic={ap_dyn:.2f}% "
                    f"beats zero-vision ({ap_zv_unit:.2f}% unit / {ap_zv_orig:.2f}% orig scale)."
                )
            else:
                interpretations[cond_name] = (
                    f"Zeroing vision causes minimal AP change on {cond_name} (dynamic={ap_dyn:.2f}%, "
                    f"unit={ap_zv_unit:.2f}%, orig_scale={ap_zv_orig:.2f}%): check radar feature scale, "
                    f"valid returns, and calibration alignment before tuning gate thresholds."
                )

    model.fusion.gate_override_mode = "dynamic"

    print("\n--- Diagnostic Interpretation ---")
    for cond_name, msg in interpretations.items():
        print(f"  [{cond_name}] {msg}")

    provenance = {
        **_git_provenance(PROJECT_ROOT),
        "ckpt_path": str(ckpt_path.resolve()),
        "ckpt_mtime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ckpt_path.stat().st_mtime)),
        "ckpt_sha256_prefix": _file_sha256_prefix(ckpt_path),
        "device": device,
        "protocol": {
            "vision_backbone": args.vision_backbone,
            "feat_dim": args.feat_dim,
            "img_h": args.img_h,
            "img_w": args.img_w,
            "bev_h": args.bev_h,
            "bev_w": args.bev_w,
            "x_min": 0.0,
            "x_max": args.x_max,
            "y_min": -args.y_max,
            "y_max": args.y_max,
            "z_min": -3.5,
            "z_max": 2.5,
            "height_anchors": list(height_anchors),
            "max_points": args.max_points,
            "dist_thresh_m": args.dist_thresh,
            "stride": args.stride,
            "max_frames": args.max_frames,
            "seed": args.seed,
            "s2r_clean_test": str(args.s2r_clean_test),
            "s2r_rain_dir": str(rain_dir) if rain_dir is not None else None,
        },
        "frame_ids_by_condition": frame_ids_by_cond,
        "interpretations": interpretations,
        "results": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved P1 gate diagnosis JSON -> {out_path} ({provenance['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
