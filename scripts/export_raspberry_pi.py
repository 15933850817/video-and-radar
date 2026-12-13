#!/usr/bin/env python3
"""Export IMU-stabilized QAG-Fusion++ for Raspberry Pi 4B / 5 (ARM64 CPU, No GPU).

Exports BOTH:
  1. TorchScript (`outputs/raspberry_pi/qag_fusion_pp_rpi_ts.pt`)
  2. ONNX (`outputs/raspberry_pi/qag_fusion_pp_rpi.onnx`) + ONNX Runtime numerical parity & latency benchmark

Unlike static-grid exports, this wrapper accepts dynamic per-frame `(bev_sample_grid, bev_valid_mask)`
so the Raspberry Pi can feed live pitch/roll attitude from the DJI RoboMaster Type A MPU6500 IMU
for Innovation 2 (low-viewpoint chassis tilt stabilization) at 15-30+ Hz!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.geometry.calibration import BEVGridConfig, CameraCalibration
from radar4d_nav.models.fusion_net import Radar4DVisionBEVNet


class RPiIMUExportWrapper(nn.Module):
    """Tuple-output wrapper accepting live IMU-stabilized BEV grids for Raspberry Pi deployment."""

    def __init__(self, net: Radar4DVisionBEVNet) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        image: torch.Tensor,
        image_quality: torch.Tensor,
        radar_bev: torch.Tensor,
        radar_pts: torch.Tensor,
        radar_idx: torch.Tensor,
        bev_sample_grid: torch.Tensor,
        bev_valid_mask: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        out = self.net(
            image=image,
            image_quality=image_quality,
            radar_bev=radar_bev,
            radar_pts=radar_pts,
            radar_idx=radar_idx,
            bev_sample_grid=bev_sample_grid,
            bev_valid_mask=bev_valid_mask,
        )
        return (
            out["heatmap_prob"],
            out["reg_offset"],
            out["reg_size"],
            out["reg_vel"],
            out["road_logits"],
            out["q_vis"],
            out["alpha_vis"],
            out["alpha_rad"],
        )


def benchmark_torchscript(traced: torch.jit.ScriptModule, dummy: tuple, n_runs: int = 40) -> float:
    with torch.no_grad():
        for _ in range(5):
            traced(*dummy)
        t0 = time.perf_counter()
        for _ in range(n_runs):
            traced(*dummy)
        return (time.perf_counter() - t0) * 1000.0 / n_runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Export QAG-Fusion++ for Raspberry Pi ARM64 CPU")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "checkpoints" / "qag_fusion_pp.pt"),
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "raspberry_pi"),
    )
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for benchmark")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    parser.add_argument("--vision-backbone", choices=["tiny", "resnet18"], default="tiny")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    bev_cfg = BEVGridConfig(**cfg["bev"])
    cam_cfg = CameraCalibration(**cfg["camera"])
    height_anchors = tuple(cfg["model"]["height_anchors"])
    max_pts = int(cfg["radar4d"]["max_points"])

    model = Radar4DVisionBEVNet(
        bev_cfg=bev_cfg,
        cam_cfg=cam_cfg,
        fusion_mode="qag_fusion_pp",
        feat_dim=int(cfg["model"]["feat_dim"]),
        height_anchors=height_anchors,
        num_obstacle_classes=int(cfg["model"]["num_obstacle_classes"]),
        num_road_classes=int(cfg["model"]["num_road_classes"]),
        vision_backbone=args.vision_backbone,
    )
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists():
        model.load_state_dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print(f"[WARN] Checkpoint not found at {ckpt_path}, exporting freshly initialized weights.")
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    wrapper = RPiIMUExportWrapper(model).eval()

    sample_grid, valid_mask = cam_cfg.build_bev_projection_grid(bev_cfg, height_anchors=height_anchors)
    dummy = (
        torch.randn(1, 3, cam_cfg.img_h, cam_cfg.img_w),
        torch.rand(1, 4, cam_cfg.img_h, cam_cfg.img_w),
        torch.randn(1, 12, bev_cfg.grid_h, bev_cfg.grid_w),
        torch.randn(1, max_pts, 9),
        torch.zeros(1, max_pts, 2, dtype=torch.long),
        torch.from_numpy(sample_grid)[None],
        torch.from_numpy(valid_mask)[None],
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. TorchScript Export
    with torch.no_grad():
        ref_out = wrapper(*dummy)
        traced = torch.jit.trace(wrapper, dummy)
        ts_path = out_dir / "qag_fusion_pp_rpi_ts.pt"
        traced.save(str(ts_path))
        ts_out = traced(*dummy)
        ts_max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref_out, ts_out))
    ts_ms = benchmark_torchscript(traced, dummy)
    print(
        f"[TorchScript] Saved {ts_path} ({ts_path.stat().st_size / 1e6:.2f} MB) | "
        f"max_diff={ts_max_diff:.2e} | latency={ts_ms:.2f} ms ({1000.0 / ts_ms:.1f} Hz)"
    )

    # 2. ONNX Export + ONNX Runtime Verification
    onnx_path = out_dir / "qag_fusion_pp_rpi.onnx"
    onnx_status = "skipped"
    ort_ms = None
    ort_max_diff = None
    input_names = [
        "image",
        "image_quality",
        "radar_bev",
        "radar_pts",
        "radar_idx",
        "bev_sample_grid",
        "bev_valid_mask",
    ]
    output_names = [
        "heatmap_prob",
        "reg_offset",
        "reg_size",
        "reg_vel",
        "road_logits",
        "q_vis",
        "alpha_vis",
        "alpha_rad",
    ]

    try:
        import onnx  # noqa: F401
        import onnxruntime as ort

        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = args.threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        feed = {k: v.numpy() for k, v in zip(input_names, dummy)}
        ort_out = sess.run(output_names, feed)
        ort_max_diff = max(
            float(np.abs(a.numpy() - b).max()) for a, b in zip(ref_out, ort_out)
        )
        for _ in range(5):
            sess.run(output_names, feed)
        t0 = time.perf_counter()
        n_runs = 40
        for _ in range(n_runs):
            sess.run(output_names, feed)
        ort_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
        onnx_status = "ok"
        print(
            f"[ONNX Runtime] Saved {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB) | "
            f"max_diff={ort_max_diff:.2e} | latency={ort_ms:.2f} ms ({1000.0 / ort_ms:.1f} Hz)"
        )
    except Exception as exc:
        onnx_status = f"failed: {exc}"
        print(f"[ONNX] Export/ORT verification failed ({exc}); TorchScript model is ready for Raspberry Pi.")

    meta = {
        "model": "qag_fusion_pp",
        "params": n_params,
        "threads": args.threads,
        "img_hw": [cam_cfg.img_h, cam_cfg.img_w],
        "bev_hw": [bev_cfg.grid_h, bev_cfg.grid_w],
        "max_points": max_pts,
        "torchscript_path": str(ts_path),
        "torchscript_ms": round(ts_ms, 2),
        "torchscript_hz": round(1000.0 / ts_ms, 1),
        "torchscript_max_diff": ts_max_diff,
        "onnx_status": onnx_status,
        "onnx_path": str(onnx_path) if onnx_status == "ok" else None,
        "onnxruntime_ms": round(ort_ms, 2) if ort_ms is not None else None,
        "onnxruntime_hz": round(1000.0 / ort_ms, 1) if ort_ms is not None else None,
        "onnxruntime_max_diff": ort_max_diff,
    }
    meta_path = out_dir / "rpi_export_benchmark.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved export metadata -> {meta_path}")


if __name__ == "__main__":
    main()
