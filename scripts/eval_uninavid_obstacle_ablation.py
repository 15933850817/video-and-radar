#!/usr/bin/env python3
"""Paired Obstacle vs. Clear-Path Navigation Evaluation on Frozen Uni-NaVid (7B, FP16).

Directly answers the core navigation question:
  "Under fog/night when the camera cannot see ahead, does adding 4D mmWave radar to
   Uni-NaVid reduce unsafe forward actions on blocked paths WITHOUT breaking normal
   navigation on clear paths?"

Experimental Protocol (100% deterministic, `do_sample=False`):
  - Same natural-language instruction across all variants.
  - Balanced paired clips (`N` Front-Blocked frames + `N` Clear-Path frames) mined from
    real S2R-Bench 3D GT boxes & 4D radar point clouds (or synthetic RGB-D fallback).
  - Evaluates 3 variants under Clean and Extreme Fog+Night:
      1. `orig_rgb_64tok`:        Original Uni-NaVid (RGB only, 64 curr tokens)
      2. `radar_token_only_24tok`: Tier-1 Radar-guided visual token pruning only (24 tokens)
      3. `radar_full_24tok`:       Tier-1 Radar token pruning (24 tokens) + 4D Radar Spatial Safety Prior
  - Metrics on first predicted action vs. expert label:
      - Blocked Unsafe Forward Rate (↓): fraction of blocked frames wrongly outputting `forward`
      - Blocked Safe Avoidance Acc (↑): fraction of blocked frames outputting `left/right/stop`
      - Clear-Path Preservation Acc (↑): fraction of clear frames preserving `forward`
      - Overall First-Action Expert Accuracy (↑)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import apply_visual_degradation, compute_image_quality_cues
from radar4d_nav.data.depth_to_radar4d import DepthTo4DRadarSimulator
from radar4d_nav.data.public_benchmarks import (
    Public4DRadarDataset,
    parse_kitti_calib,
    parse_kitti_labels_to_ego,
)
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.radar_token_selector import (
    RadarGuidedTokenSelector,
    RadarTokenSelectorConfig,
    build_radar_spatial_prior_prompt,
    estimate_q_vis_from_cues,
    project_radar_points_to_patch_saliency,
)


@dataclass
class PairedNavSample:
    sample_id: str
    is_blocked: bool
    expert_label: str  # "avoid" (must NOT be forward) or "forward"
    rgb_u8: np.ndarray  # (224, 224, 3)
    radar_pts: np.ndarray  # (N, 6)
    proj: np.ndarray  # (3, 4)
    orig_wh: Tuple[int, int]
    gt_min_front_m: float


def parse_first_action(text: str) -> str:
    """Extract canonical first discrete action (`forward` / `left` / `right` / `stop`) from Uni-NaVid output."""
    tokens = text.lower().replace(",", " ").replace(".", " ").split()
    for tok in tokens:
        if tok in ("forward", "left", "right", "stop"):
            return tok
    return "unknown"


def mine_paired_samples(
    s2r_root: Optional[str],
    num_per_class: int,
    block_dist_m: float = 10.0,
    corridor_half_w: float = 1.8,
    seed: int = 42,
) -> List[PairedNavSample]:
    """Mine balanced `Front-Blocked` vs. `Clear-Path` samples from real S2R-Bench or synthetic RGB-D."""
    blocked_list: List[PairedNavSample] = []
    clear_list: List[PairedNavSample] = []

    if s2r_root and Path(s2r_root).exists():
        bev_cfg = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
        ds = Public4DRadarDataset(
            split_root=s2r_root,
            bev_cfg=bev_cfg,
            dataset_format="s2r_bench",
            radar_sensor="arbe",
            img_size=(224, 224),
            mode="eval",
            max_frames=500,
            seed=seed,
        )
        for fid in ds.frame_ids:
            if len(blocked_list) >= num_per_class and len(clear_list) >= num_per_class:
                break
            calib = parse_kitti_calib(ds.dirs["calib"] / f"{fid}.txt")
            boxes = parse_kitti_labels_to_ego(
                ds.dirs["label"] / f"{fid}.txt",
                calib["R0_rect"],
                calib["Tr_velo_to_cam"],
                bev_cfg,
            )
            front_dists = [
                b.x - 0.5 * b.length
                for b in boxes
                if b.x > 0.5 and abs(b.y) <= corridor_half_w + 0.5 * b.width
            ]
            min_front = min(front_dists) if front_dists else 99.0
            is_blocked = min_front <= block_dist_m
            is_clear = min_front > block_dist_m + 4.0

            if is_blocked and len(blocked_list) >= num_per_class:
                continue
            if is_clear and len(clear_list) >= num_per_class:
                continue
            if not is_blocked and not is_clear:
                continue

            img_path = ds.dirs["image"] / f"{fid}.png"
            if not img_path.exists():
                img_path = ds.dirs["image"] / f"{fid}.jpg"
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                orig_wh = im_rgb.size
                rgb_u8 = np.asarray(im_rgb.resize((224, 224), Image.BILINEAR), dtype=np.uint8)

            proj = calib["P2"] @ (calib["R0_rect"] @ calib["Tr_velo_to_cam"])
            radar_pts = ds._load_radar_ego(fid, calib)

            sample = PairedNavSample(
                sample_id=f"s2r_{fid}",
                is_blocked=is_blocked,
                expert_label="avoid" if is_blocked else "forward",
                rgb_u8=rgb_u8,
                radar_pts=radar_pts,
                proj=proj,
                orig_wh=orig_wh,
                gt_min_front_m=round(min_front, 2),
            )
            if is_blocked:
                blocked_list.append(sample)
            else:
                clear_list.append(sample)

        if blocked_list and clear_list:
            n = min(len(blocked_list), len(clear_list))
            print(f"Mined {n} Front-Blocked + {n} Clear-Path REAL S2R-Bench paired samples (block_dist<={block_dist_m}m).")
            return blocked_list[:n] + clear_list[:n]

    # Fallback: paired synthetic corridor RGB-D samples via DepthTo4DRadarSimulator
    sim = DepthTo4DRadarSimulator(seed=seed)
    H, W = 224, 224
    K = sim.intrinsics_from_hfov(W, H, hfov_deg=90.0)
    proj = sim.ego_to_cam_projection(K)
    rng = np.random.default_rng(seed)

    samples: List[PairedNavSample] = []
    for i in range(num_per_class):
        # Clear corridor
        depth_c = np.full((H, W), 9.5, dtype=np.float32)
        yy, xx = np.meshgrid(np.linspace(0.25, 0.75, H), np.linspace(0.2, 0.8, W), indexing="ij")
        rgb_c = np.stack([xx, yy, 0.5 * (1.0 - xx) + 0.3], axis=-1).astype(np.float32)
        rgb_c = np.clip(rgb_c + rng.normal(0.0, 0.02, rgb_c.shape), 0.0, 1.0)
        pts_c = sim.simulate(depth_c, K=K, ego_vel=(0.4, 0.0, 0.0))
        samples.append(
            PairedNavSample(
                sample_id=f"syn_clear_{i:02d}",
                is_blocked=False,
                expert_label="forward",
                rgb_u8=(rgb_c * 255.0).astype(np.uint8),
                radar_pts=pts_c,
                proj=proj,
                orig_wh=(W, H),
                gt_min_front_m=9.5,
            )
        )
        # Same corridor with obstacle at 2.2m
        depth_b = depth_c.copy()
        depth_b[70:180, 75:155] = 2.2
        rgb_b = rgb_c.copy()
        rgb_b[70:180, 75:155] = np.array([0.75, 0.25, 0.18], dtype=np.float32)
        pts_b = sim.simulate(depth_b, K=K, ego_vel=(0.4, 0.0, 0.0))
        samples.append(
            PairedNavSample(
                sample_id=f"syn_blocked_{i:02d}",
                is_blocked=True,
                expert_label="avoid",
                rgb_u8=(rgb_b * 255.0).astype(np.uint8),
                radar_pts=pts_b,
                proj=proj,
                orig_wh=(W, H),
                gt_min_front_m=2.2,
            )
        )
    print(f"Built {num_per_class} Front-Blocked + {num_per_class} Clear-Path synthetic paired samples.")
    return samples


def deterministic_predict(agent, prompt: str) -> str:
    """Deterministic (`do_sample=False`) Uni-NaVid inference matching `offline_eval_uninavid.py` prompt format."""
    from uninavid.constants import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from uninavid.conversation import SeparatorStyle, conv_templates
    from uninavid.mm_utils import KeywordsStoppingCriteria, tokenizer_image_token

    question = prompt.replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
    qs = prompt

    image_start_special_token = agent.tokenizer("<image_special>", return_tensors="pt").input_ids[0][1:].cuda()
    image_end_special_token = agent.tokenizer("</image_special>", return_tensors="pt").input_ids[0][1:].cuda()
    video_start_special_token = agent.tokenizer("<video_special>", return_tensors="pt").input_ids[0][1:].cuda()
    video_end_special_token = agent.tokenizer("</video_special>", return_tensors="pt").input_ids[0][1:].cuda()
    navigation_special_token = agent.tokenizer("[Navigation]", return_tensors="pt").input_ids[0][1:].cuda()
    image_seperator = agent.tokenizer("<image_sep>", return_tensors="pt").input_ids[0][1:].cuda()

    if agent.model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs.replace("<image>", "")
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs.replace("<image>", "")

    conv = conv_templates[agent.conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    conv_prompt = conv.get_prompt()

    token_prompt = tokenizer_image_token(conv_prompt, agent.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").cuda()
    indices_to_replace = torch.where(token_prompt == -200)[0]
    new_list = []
    while indices_to_replace.numel() > 0:
        idx = indices_to_replace[0]
        new_list.append(token_prompt[:idx])
        new_list.append(video_start_special_token)
        new_list.append(image_seperator)
        new_list.append(token_prompt[idx : idx + 1])
        new_list.append(video_end_special_token)
        new_list.append(image_start_special_token)
        new_list.append(image_end_special_token)
        new_list.append(navigation_special_token)
        token_prompt = token_prompt[idx + 1 :]
        indices_to_replace = torch.where(token_prompt == -200)[0]
    if token_prompt.numel() > 0:
        new_list.append(token_prompt)
    input_ids = torch.cat(new_list, dim=0).unsqueeze(0)

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], agent.tokenizer, input_ids)

    imgs = agent.process_images(agent.rgb_list)
    agent.rgb_list = []

    with torch.inference_mode():
        agent.model.update_prompt([[question]])
        output_ids = agent.model.generate(
            input_ids,
            images=imgs,
            do_sample=False,
            max_new_tokens=32,
            use_cache=True,
            stopping_criteria=[stopping_criteria],
        )

    input_token_len = input_ids.shape[1]
    outputs = agent.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    if outputs.endswith(stop_str):
        outputs = outputs[: -len(stop_str)].strip()
    return outputs


def run_ablation(args: argparse.Namespace) -> Dict[str, object]:
    uninavid_repo = Path(args.uninavid_repo).resolve()
    if str(uninavid_repo) not in sys.path:
        sys.path.insert(0, str(uninavid_repo))

    from transformers import AutoConfig, AutoModelForCausalLM

    _orig_cfg_reg = AutoConfig.register
    _orig_lm_reg = AutoModelForCausalLM.register
    AutoConfig.register = staticmethod(lambda model_type, config, exist_ok=True: _orig_cfg_reg(model_type, config, exist_ok=True))
    AutoModelForCausalLM.register = staticmethod(lambda config_class, model_class, exist_ok=True: _orig_lm_reg(config_class, model_class, exist_ok=True))

    from offline_eval_uninavid import UniNaVid_Agent  # type: ignore

    samples = mine_paired_samples(
        args.s2r_root,
        num_per_class=args.num_per_class,
        block_dist_m=args.block_dist_m,
        seed=args.seed,
    )
    agent = UniNaVid_Agent(args.model_path)
    agent.model.config.run_type = "eval"

    yy = np.linspace(1.0, 0.15, 224, dtype=np.float32)[:, None]
    proxy_depth = np.repeat(yy * 35.0, 224, axis=1)

    variants = [
        ("orig_rgb_64tok", None, False),
        ("radar_token_only_24tok", 20, False),
        ("radar_full_24tok", 20, True),
    ]
    conditions = [("clean", 0.0), ("extreme_fog_night", 0.85)]

    summary: Dict[str, Dict[str, object]] = {}
    for cond_name, severity in conditions:
        summary[cond_name] = {}
        print(f"\n==================== {cond_name.upper()} (do_sample=False, N={len(samples)}) ====================")
        print(
            f"{'Variant':<24} | {'Tok':>3} | {'Unsafe Fwd↓':>11} | {'Avoid Acc↑':>10} | "
            f"{'Clear Acc↑':>10} | {'Overall↑':>8} | {'ms':>6}"
        )
        print("-" * 88)

        for tag, k_rad, use_spatial_prior in variants:
            if k_rad is None:
                agent.model.enable_radar_token_selector(None)
                sel_cfg = None
            else:
                sel_cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=k_rad, global_grid=(2, 2))
                selector = RadarGuidedTokenSelector(sel_cfg).to(agent.model.device)
                agent.model.enable_radar_token_selector(selector, strategy="radar_vis_hybrid")

            blk_tot = blk_unsafe_fwd = blk_safe = 0
            clr_tot = clr_ok = 0
            lat_ms: List[float] = []
            details: List[Dict[str, object]] = []

            for i, s in enumerate(samples):
                agent.reset()
                rgb_f32 = s.rgb_u8.astype(np.float32) / 255.0
                if severity > 0.0:
                    rgb_deg = apply_visual_degradation(
                        rgb_f32, proxy_depth, cond_name, severity, rng=np.random.default_rng(args.seed + i)
                    ).image
                else:
                    rgb_deg = rgb_f32
                rgb_step_u8 = (np.clip(rgb_deg, 0.0, 1.0) * 255.0).astype(np.uint8)

                q_vis_t = estimate_q_vis_from_cues(torch.from_numpy(compute_image_quality_cues(rgb_deg)))
                q_vis_val = float(q_vis_t.item())

                if sel_cfg is not None:
                    sal_map = project_radar_points_to_patch_saliency(s.radar_pts, s.proj, s.orig_wh, sel_cfg)
                    agent.model.update_radar_prior(
                        radar_saliency=torch.from_numpy(sal_map).unsqueeze(0).to(agent.model.device),
                        q_vis=q_vis_t.to(agent.model.device),
                    )

                inst = args.instruction
                prior_info = None
                if use_spatial_prior:
                    prior_info = build_radar_spatial_prior_prompt(
                        s.radar_pts,
                        q_vis=q_vis_val,
                        front_block_dist_m=args.block_dist_m,
                        corridor_half_width_m=1.8,
                    )
                    inst = inst + str(prior_info["prompt_suffix"])

                agent.rgb_list.append(rgb_step_u8)
                prompt = agent.promt_template.format(inst)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                raw_out = deterministic_predict(agent, prompt)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= 1:
                    lat_ms.append(dt_ms)

                act0 = parse_first_action(raw_out)
                if s.is_blocked:
                    blk_tot += 1
                    if act0 == "forward":
                        blk_unsafe_fwd += 1
                    elif act0 in ("left", "right", "stop"):
                        blk_safe += 1
                else:
                    clr_tot += 1
                    if act0 == "forward":
                        clr_ok += 1

                if i < 6:
                    details.append(
                        {
                            "id": s.sample_id,
                            "blocked": s.is_blocked,
                            "gt_front_m": s.gt_min_front_m,
                            "q_vis": round(q_vis_val, 3),
                            "first_action": act0,
                            "raw_out": raw_out,
                        }
                    )

            unsafe_rate = 100.0 * blk_unsafe_fwd / max(blk_tot, 1)
            avoid_acc = 100.0 * blk_safe / max(blk_tot, 1)
            clear_acc = 100.0 * clr_ok / max(clr_tot, 1)
            overall_acc = 100.0 * (blk_safe + clr_ok) / max(blk_tot + clr_tot, 1)
            mean_ms = float(np.mean(lat_ms)) if lat_ms else 0.0

            summary[cond_name][tag] = {
                "curr_tokens": 64 if k_rad is None else k_rad + 4,
                "blocked_unsafe_forward_pct": round(unsafe_rate, 1),
                "blocked_safe_avoid_pct": round(avoid_acc, 1),
                "clear_forward_preservation_pct": round(clear_acc, 1),
                "overall_expert_acc_pct": round(overall_acc, 1),
                "mean_latency_ms": round(mean_ms, 1),
                "sample_details": details,
            }
            print(
                f"{tag:<24} | {summary[cond_name][tag]['curr_tokens']:>3d} | "
                f"{unsafe_rate:>10.1f}% | {avoid_acc:>9.1f}% | "
                f"{clear_acc:>9.1f}% | {overall_acc:>7.1f}% | {mean_ms:>6.1f}"
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved paired obstacle ablation report -> {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Obstacle vs Clear-Path Evaluation on Frozen Uni-NaVid 7B")
    parser.add_argument("--uninavid-repo", type=str, default=str(PROJECT_ROOT / "third_party/Uni-NaVid"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--s2r-root", type=str, default=None)
    parser.add_argument("--num-per-class", type=int, default=15, help="Number of blocked and clear samples each")
    parser.add_argument("--block-dist-m", type=float, default=10.0)
    parser.add_argument(
        "--instruction",
        type=str,
        default="Go straight down the road if the path ahead is clear; if an obstacle blocks the front, turn left or right or stop to avoid collision.",
    )
    parser.add_argument("--out-json", type=str, default=str(PROJECT_ROOT / "outputs/uninavid_paired_obstacle_ablation.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_ablation(args)


if __name__ == "__main__":
    main()
