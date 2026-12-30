#!/usr/bin/env python3
"""Real Uni-NaVid (7B) Offline Benchmark: Original (64 tok) vs. Tier-1 Radar-Uni-NaVid (24/32 tok).

Runs directly on Colab Pro (L4 24GB / A100 40GB) or any single-GPU workstation after:
  1. Cloning `jzhzhang/Uni-NaVid` into `third_party/Uni-NaVid`
  2. Applying `patches/uninavid_tier1_radar_token_pruning.patch`
  3. Downloading `uninavid-7b-full-224-video-fps-1-grid-2` (and `eva_vit_g.pth`)

Supports two input sources:
  - Real S2R-Bench frames (`--s2r-root /content/s2r_bench/s2r_clean/test`) with real 4D radar point clouds
  - Synthetic RGB-D corridor frames (`--synthetic`, zero external data needed) via `DepthTo4DRadarSimulator`

Measures:
  - Per-step inference latency (ms), throughput (Hz), and speedup vs. original 64-token Uni-NaVid
  - Predicted 4-step navigation actions under Clean and Extreme Fog+Night visual degradation
  - Action agreement rate between pruned Radar-Uni-NaVid and original Uni-NaVid on Clean frames
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.depth_to_radar4d import DepthTo4DRadarSimulator
from radar4d_nav.data.public_benchmarks import Public4DRadarDataset, parse_kitti_calib
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.radar_token_selector import (
    RadarGuidedTokenSelector,
    RadarTokenSelectorConfig,
    estimate_q_vis_from_cues,
    project_radar_points_to_patch_saliency,
)


def load_sequence_frames(
    s2r_root: str | None,
    num_frames: int,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]]:
    """Return list of `(rgb_hwc_u8, radar_pts_6d, proj_3x4, orig_wh)`."""
    frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]] = []
    if s2r_root and Path(s2r_root).exists():
        bev_cfg = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
        ds = Public4DRadarDataset(
            split_root=s2r_root,
            bev_cfg=bev_cfg,
            dataset_format="s2r_bench",
            radar_sensor="arbe",
            img_size=(224, 224),
            mode="eval",
            max_frames=num_frames,
            seed=seed,
        )
        for fid in ds.frame_ids[:num_frames]:
            img_path = ds.dirs["image"] / f"{fid}.png"
            if not img_path.exists():
                img_path = ds.dirs["image"] / f"{fid}.jpg"
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                orig_wh = im_rgb.size
                rgb_u8 = np.asarray(im_rgb.resize((224, 224), Image.BILINEAR), dtype=np.uint8)
            calib = parse_kitti_calib(ds.dirs["calib"] / f"{fid}.txt")
            proj = calib["P2"] @ (calib["R0_rect"] @ calib["Tr_velo_to_cam"])
            radar_pts = ds._load_radar_ego(fid, calib)
            frames.append((rgb_u8, radar_pts, proj, orig_wh))
        return frames

    # Fallback: synthetic corridor RGB-D sequence converted via DepthTo4DRadarSimulator
    sim = DepthTo4DRadarSimulator(seed=seed)
    H, W = 224, 224
    K = sim.intrinsics_from_hfov(W, H, hfov_deg=90.0)
    proj = sim.ego_to_cam_projection(K)
    rng = np.random.default_rng(seed)
    for i in range(num_frames):
        depth_m = np.full((H, W), 8.5, dtype=np.float32)
        obs_dist = max(1.8, 5.5 - 0.25 * i)
        depth_m[75:175, 85:145] = obs_dist
        # Textured corridor RGB
        yy, xx = np.meshgrid(np.linspace(0.25, 0.75, H), np.linspace(0.2, 0.8, W), indexing="ij")
        rgb = np.stack([xx, yy, 0.5 * (1.0 - xx) + 0.3], axis=-1).astype(np.float32)
        rgb[75:175, 85:145] = np.array([0.75, 0.35, 0.20], dtype=np.float32)
        rgb = np.clip(rgb + rng.normal(0.0, 0.03, rgb.shape), 0.0, 1.0)
        rgb_u8 = (rgb * 255.0).astype(np.uint8)
        pts = sim.simulate(depth_m, K=K, ego_vel=(0.45, 0.0, 0.0))
        frames.append((rgb_u8, pts, proj, (W, H)))
    return frames


def run_benchmark(args: argparse.Namespace) -> Dict[str, object]:
    uninavid_repo = Path(args.uninavid_repo).resolve()
    if not uninavid_repo.exists():
        raise FileNotFoundError(f"Uni-NaVid repo not found at {uninavid_repo}")
    if str(uninavid_repo) not in sys.path:
        sys.path.insert(0, str(uninavid_repo))

    # Compatibility shim: Uni-NaVid registers "llava" on transformers<=4.31; newer transformers already include "llava".
    from transformers import AutoConfig, AutoModelForCausalLM

    _orig_cfg_reg = AutoConfig.register.__func__
    _orig_lm_reg = AutoModelForCausalLM.register.__func__
    AutoConfig.register = classmethod(lambda cls, model_type, config, exist_ok=True: _orig_cfg_reg(cls, model_type, config, exist_ok=True))
    AutoModelForCausalLM.register = classmethod(lambda cls, config_class, model_class, exist_ok=True: _orig_lm_reg(cls, config_class, model_class, exist_ok=True))

    from offline_eval_uninavid import UniNaVid_Agent  # type: ignore

    frames = load_sequence_frames(args.s2r_root, args.num_frames, seed=args.seed)
    print(f"Loaded {len(frames)} sequential frames for Uni-NaVid offline evaluation.")

    agent = UniNaVid_Agent(args.model_path)
    agent.model.config.run_type = "eval"

    # Proxy depth for consistent fog scattering when testing adverse visual condition
    yy = np.linspace(1.0, 0.15, 224, dtype=np.float32)[:, None]
    proxy_depth = np.repeat(yy * 35.0, 224, axis=1)

    configs: List[Tuple[str, int | None, str]] = [
        ("orig_64tok", None, "uniform_grid"),
        ("radar_hybrid_24tok", 20, "radar_vis_hybrid"),
        ("radar_hybrid_32tok", 28, "radar_vis_hybrid"),
    ]
    conditions = [("clean", 0.0), ("extreme_fog_night", 0.85)]

    report: Dict[str, object] = {
        "model_path": args.model_path,
        "instruction": args.instruction,
        "num_frames": len(frames),
        "results": {},
    }

    for cond_name, severity in conditions:
        cond_res: Dict[str, object] = {}
        for tag, k_rad, strategy in configs:
            agent.reset()
            if k_rad is None:
                agent.model.enable_radar_token_selector(None)
                sel_cfg = None
            else:
                sel_cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=k_rad, global_grid=(2, 2))
                selector = RadarGuidedTokenSelector(sel_cfg).to(agent.model.device)
                agent.model.enable_radar_token_selector(selector, strategy=strategy)

            latencies_ms: List[float] = []
            actions_log: List[str] = []
            q_vis_vals: List[float] = []

            for step_i, (rgb_u8, radar_pts, proj, orig_wh) in enumerate(frames):
                rgb_f32 = rgb_u8.astype(np.float32) / 255.0
                if severity > 0.0:
                    rgb_deg = apply_visual_degradation(
                        rgb_f32, proxy_depth, cond_name, severity, rng=np.random.default_rng(args.seed + step_i)
                    ).image
                else:
                    rgb_deg = rgb_f32
                rgb_step_u8 = (np.clip(rgb_deg, 0.0, 1.0) * 255.0).astype(np.uint8)

                cues = compute_image_quality_cues(rgb_deg)
                q_vis = estimate_q_vis_from_cues(torch.from_numpy(cues))
                q_vis_vals.append(float(q_vis.item()))

                if sel_cfg is not None:
                    sal_map = project_radar_points_to_patch_saliency(radar_pts, proj, orig_wh, sel_cfg)
                    agent.model.update_radar_prior(
                        radar_saliency=torch.from_numpy(sal_map).unsqueeze(0).to(agent.model.device),
                        q_vis=q_vis.to(agent.model.device),
                    )

                agent.rgb_list.append(rgb_step_u8)
                prompt = agent.promt_template.format(args.instruction)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                out_text = agent.predict_inference(prompt)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0

                # Skip step 0 warmup from timing average
                if step_i >= 1:
                    latencies_ms.append(dt_ms)
                actions_log.append(out_text)

            mean_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
            fps = 1000.0 / max(mean_ms, 1e-3)
            cond_res[tag] = {
                "curr_tokens": 64 if k_rad is None else k_rad + 4,
                "token_saving_pct": 0.0 if k_rad is None else round((1.0 - (k_rad + 4) / 64.0) * 100.0, 1),
                "mean_latency_ms": round(mean_ms, 2),
                "fps": round(fps, 2),
                "mean_q_vis": round(float(np.mean(q_vis_vals)), 3),
                "sample_outputs": actions_log[:4],
            }
            print(
                f"[{cond_name:17s} | {tag:20s}] tok={cond_res[tag]['curr_tokens']:2d} | "
                f"{mean_ms:6.1f} ms ({fps:4.2f} Hz) | q_vis={cond_res[tag]['mean_q_vis']:.3f} | "
                f"act[0]='{actions_log[0][:40]}'"
            )

        # Compute action agreement vs original 64-token Uni-NaVid on same condition
        base_outs = cond_res["orig_64tok"]["sample_outputs"]
        for tag in ("radar_hybrid_24tok", "radar_hybrid_32tok"):
            ours_outs = cond_res[tag]["sample_outputs"]
            agree = sum(1 for a, b in zip(base_outs, ours_outs) if a.split()[:1] == b.split()[:1])
            cond_res[tag]["first_action_agreement_pct"] = round(100.0 * agree / max(len(base_outs), 1), 1)

        report["results"][cond_name] = cond_res

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved real Uni-NaVid 7B benchmark report -> {out_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Uni-NaVid 7B Offline Benchmark (Orig 64 tok vs. Tier-1 Radar)")
    parser.add_argument("--uninavid-repo", type=str, default=str(PROJECT_ROOT / "third_party/Uni-NaVid"))
    parser.add_argument("--model-path", type=str, required=True, help="Path to uninavid-7b-full-224-video-fps-1-grid-2")
    parser.add_argument("--s2r-root", type=str, default=None, help="Optional S2R-Bench test dir for real 4D radar frames")
    parser.add_argument("--num-frames", type=int, default=12)
    parser.add_argument("--instruction", type=str, default="Move forward carefully, avoid obstacles, and stop near the doorway.")
    parser.add_argument("--out-json", type=str, default=str(PROJECT_ROOT / "outputs/uninavid_tier1_offline_results.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
