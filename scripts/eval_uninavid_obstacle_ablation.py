#!/usr/bin/env python3
"""Causal Paired Obstacle vs. Clear-Path Ablation on Frozen Uni-NaVid (7B, FP16).

Closes P0 evidence gaps from UniNaVid_mmWave_Evidence_Gap_Report:
  1. Strict causal attribution on the SAME 24-token interface (fixed RGB, instruction,
     weights, `do_sample=False`), comparing:
       - `orig_rgb_64tok`:              Original Uni-NaVid 8x8 GridPool (64 tokens)
       - `matched_radar_24tok`:         24-tok `radar_vis_hybrid` + true synced radar
       - `masked_radar_24tok`:          24-tok `radar_vis_hybrid` + zeroed radar (isolates compression)
       - `mismatched_radar_24tok`:      24-tok `radar_vis_hybrid` + opposite-class swapped radar
       - `pure_radar_matched_24tok`:    24-tok `radar_guided` (no visual norm) + true radar
       - `pure_radar_mismatched_24tok`: 24-tok `radar_guided` (no visual norm) + opposite-class swapped radar
  2. 3-stage tensor shape audit via PyTorch forward hooks:
       - `pre_proj_nav_shape` (e.g. [1, 24, 1408] vs [1, 64, 1408])
       - `post_proj_nav_shape` (e.g. [1, 24, 4096] vs [1, 64, 4096])
       - `llm_prefill_embeds_shape` (e.g. [1, L_total, 4096])
  3. First-step vocabulary logits for `forward` / `left` / `right` / `stop`,
     `margin_avoid_vs_forward = max(left, right, stop) - forward`, and top-5 tokens.
  4. Separate timing boundaries (`radar_preproc_ms` vs `model_generate_ms`), median & P95 latency,
     paired causal diffs, git provenance, and FULL per-frame JSON archive (no truncation).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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


def _model_mtime(model_path: str) -> Optional[str]:
    p = Path(model_path)
    if not p.exists():
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime))


def parse_first_action(text: str) -> str:
    """Extract canonical first discrete action (`forward` / `left` / `right` / `stop`) from Uni-NaVid output."""
    tokens = text.lower().replace(",", " ").replace(".", " ").split()
    for tok in tokens:
        if tok in ("forward", "left", "right", "stop"):
            return tok
    return "unknown"


def resolve_action_token_ids(tokenizer: Any) -> Dict[str, int]:
    """Resolve single vocabulary token ID for each navigation action word."""
    action_ids: Dict[str, int] = {}
    for word in ("forward", "left", "right", "stop"):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            continue
        if len(ids) > 1 and tokenizer.decode([ids[0]]).strip() == "":
            tid = int(ids[1])
        else:
            tid = int(ids[0])
        action_ids[word] = tid
    return action_ids


def build_opposite_class_swap_map(samples: List[PairedNavSample]) -> Dict[int, int]:
    """Deterministically map each blocked sample index to a clear sample index and vice versa."""
    blocked_idxs = [i for i, s in enumerate(samples) if s.is_blocked]
    clear_idxs = [i for i, s in enumerate(samples) if not s.is_blocked]
    swap_map: Dict[int, int] = {}
    pair_n = min(len(blocked_idxs), len(clear_idxs))
    for k in range(pair_n):
        b_i = blocked_idxs[k]
        c_i = clear_idxs[k]
        swap_map[b_i] = c_i
        swap_map[c_i] = b_i
    return swap_map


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


def deterministic_predict(
    agent: Any,
    prompt: str,
    action_token_ids: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Deterministic (`do_sample=False`) Uni-NaVid inference with 3-stage shape audit and first-step logits."""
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

    proj_calls: List[Tuple[List[int], List[int]]] = []
    prefill_shape: List[Optional[List[int]]] = [None]

    def _proj_hook(_mod: Any, inputs: Tuple[Any, ...], output: Any) -> None:
        in_s = list(inputs[0].shape) if inputs and isinstance(inputs[0], torch.Tensor) else []
        out_s = list(output.shape) if isinstance(output, torch.Tensor) else []
        proj_calls.append((in_s, out_s))

    def _llm_pre_hook(_mod: Any, _args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        if prefill_shape[0] is not None:
            return
        embeds = kwargs.get("inputs_embeds")
        if isinstance(embeds, torch.Tensor):
            prefill_shape[0] = list(embeds.shape)

    handles = []
    try:
        inner_model = agent.model.get_model()
        if hasattr(inner_model, "mm_projector"):
            handles.append(inner_model.mm_projector.register_forward_hook(_proj_hook))
        try:
            handles.append(inner_model.register_forward_pre_hook(_llm_pre_hook, with_kwargs=True))
        except TypeError:
            pass

        with torch.inference_mode():
            agent.model.update_prompt([[question]])
            gen_out = agent.model.generate(
                input_ids,
                images=imgs,
                do_sample=False,
                max_new_tokens=32,
                use_cache=True,
                output_scores=True,
                return_dict_in_generate=True,
                stopping_criteria=[stopping_criteria],
            )
    finally:
        for h in handles:
            h.remove()

    output_ids = gen_out.sequences
    input_token_len = input_ids.shape[1]
    outputs = agent.tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0].strip()
    if outputs.endswith(stop_str):
        outputs = outputs[: -len(stop_str)].strip()

    action_logits: Dict[str, float] = {}
    margin_avoid_vs_fwd: Optional[float] = None
    top5: List[List[Any]] = []
    if gen_out.scores:
        first_logits = gen_out.scores[0][0].float()
        if action_token_ids is None:
            action_token_ids = resolve_action_token_ids(agent.tokenizer)
        for act_name, tid in action_token_ids.items():
            if 0 <= tid < first_logits.shape[0]:
                action_logits[act_name] = round(float(first_logits[tid].item()), 4)
        if "forward" in action_logits and any(k in action_logits for k in ("left", "right", "stop")):
            best_avoid = max(action_logits[k] for k in ("left", "right", "stop") if k in action_logits)
            margin_avoid_vs_fwd = round(best_avoid - action_logits["forward"], 4)
        vals, idxs = torch.topk(first_logits, k=min(5, first_logits.shape[0]))
        top5 = [[agent.tokenizer.decode([int(i.item())]), round(float(v.item()), 4)] for v, i in zip(vals, idxs)]

    shapes = {
        "mm_projector_calls": len(proj_calls),
        "pre_proj_nav_shape": proj_calls[-1][0] if proj_calls else None,
        "post_proj_nav_shape": proj_calls[-1][1] if proj_calls else None,
        "llm_prefill_embeds_shape": prefill_shape[0],
    }
    return {
        "text": outputs,
        "first_step_action_logits": action_logits,
        "margin_avoid_vs_forward": margin_avoid_vs_fwd,
        "top5_first_tokens": top5,
        "shapes": shapes,
    }


def _compute_paired_diffs(
    cond_res: Dict[str, Dict[str, Any]],
    tag_a: str,
    tag_b: str,
) -> Dict[str, Optional[float]]:
    if tag_a not in cond_res or tag_b not in cond_res:
        return {}
    keys = (
        "blocked_unsafe_forward_pct",
        "blocked_safe_avoid_pct",
        "clear_forward_preservation_pct",
        "overall_expert_acc_pct",
        "mean_margin_avoid_vs_forward",
    )
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        va = cond_res[tag_a].get(k)
        vb = cond_res[tag_b].get(k)
        out[k] = round(float(va) - float(vb), 3) if (va is not None and vb is not None) else None
    return out


def _percentile_summary(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
    }


def run_ablation(args: argparse.Namespace) -> Dict[str, Any]:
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
    swap_map = build_opposite_class_swap_map(samples)

    agent = UniNaVid_Agent(args.model_path)
    agent.model.config.run_type = "eval"
    if hasattr(agent.model, "enable_radar_64_adapter"):
        agent.model.enable_radar_64_adapter(None)
    action_token_ids = resolve_action_token_ids(agent.tokenizer)
    print(f"Resolved action token IDs: {action_token_ids}")

    # Precompute each sample's calibrated radar saliency once for exact reuse across matched/mismatched
    sel_cfg = RadarTokenSelectorConfig(grid_h=16, grid_w=16, num_radar_tokens=20, global_grid=(2, 2))
    cached_sal: List[np.ndarray] = []
    cached_sal_ms: List[float] = []
    for s in samples:
        t_r0 = time.perf_counter()
        sal_map = project_radar_points_to_patch_saliency(s.radar_pts, s.proj, s.orig_wh, sel_cfg)
        cached_sal_ms.append((time.perf_counter() - t_r0) * 1000.0)
        cached_sal.append(sal_map)

    yy = np.linspace(1.0, 0.15, 224, dtype=np.float32)[:, None]
    proxy_depth = np.repeat(yy * 35.0, 224, axis=1)

    # (tag, k_rad, strategy, radar_mode)
    variants: List[Tuple[str, Optional[int], str, str]] = [
        ("orig_rgb_64tok", None, "uniform_grid", "none"),
        ("matched_radar_24tok", 20, "radar_vis_hybrid", "matched"),
        ("masked_radar_24tok", 20, "radar_vis_hybrid", "masked"),
        ("mismatched_radar_24tok", 20, "radar_vis_hybrid", "mismatched"),
        ("pure_radar_matched_24tok", 20, "radar_guided", "matched"),
        ("pure_radar_mismatched_24tok", 20, "radar_guided", "mismatched"),
    ]
    conditions = [("clean", 0.0), ("extreme_fog_night", 0.85)]

    results: Dict[str, Dict[str, Any]] = {}
    paired_diffs: Dict[str, Dict[str, Any]] = {}

    for cond_name, severity in conditions:
        results[cond_name] = {}
        print(f"\n==================== {cond_name.upper()} (do_sample=False, N={len(samples)}) ====================")
        header = (
            f"{'Variant':<28} | {'NavShape':<12} | {'UnsafeFwd↓':>10} | {'Avoid↑':>7} | "
            f"{'Clear↑':>7} | {'All↑':>7} | {'Margin':>7} | {'Med/P95 ms':>12}"
        )
        print(header)
        print("-" * len(header))

        for tag, k_rad, strategy, radar_mode in variants:
            if k_rad is None:
                agent.model.enable_radar_token_selector(None)
            else:
                selector = RadarGuidedTokenSelector(sel_cfg).to(agent.model.device)
                agent.model.enable_radar_token_selector(selector, strategy=strategy)

            blk_tot = blk_unsafe_fwd = blk_safe = 0
            clr_tot = clr_ok = 0
            gen_lat_ms: List[float] = []
            rad_lat_ms: List[float] = []
            margins_all: List[float] = []
            shape_audit_first: Optional[Dict[str, Any]] = None
            details: List[Dict[str, Any]] = []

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

                rad_src_id = s.sample_id if radar_mode == "matched" else None
                rad_ms = 0.0
                if k_rad is not None:
                    if radar_mode == "matched":
                        sal_map = cached_sal[i]
                        rad_ms = cached_sal_ms[i]
                        rad_src_id = s.sample_id
                    elif radar_mode == "masked":
                        sal_map = np.zeros((16, 16), dtype=np.float32)
                        rad_src_id = "ZERO_MASKED"
                    elif radar_mode == "mismatched":
                        sw_i = swap_map[i]
                        sal_map = cached_sal[sw_i]
                        rad_ms = cached_sal_ms[sw_i]
                        rad_src_id = samples[sw_i].sample_id
                    else:
                        raise ValueError(f"Unknown radar_mode: {radar_mode}")
                    agent.model.update_radar_prior(
                        radar_saliency=torch.from_numpy(sal_map).unsqueeze(0).to(agent.model.device),
                        q_vis=q_vis_t.to(agent.model.device),
                    )

                agent.rgb_list.append(rgb_step_u8)
                prompt = agent.promt_template.format(args.instruction)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = deterministic_predict(agent, prompt, action_token_ids=action_token_ids)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0

                if i == 0:
                    shape_audit_first = pred["shapes"]
                else:
                    gen_lat_ms.append(dt_ms)
                    rad_lat_ms.append(rad_ms)

                raw_out = str(pred["text"])
                act0 = parse_first_action(raw_out)
                if pred["margin_avoid_vs_forward"] is not None:
                    margins_all.append(float(pred["margin_avoid_vs_forward"]))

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

                details.append(
                    {
                        "id": s.sample_id,
                        "radar_source_id": rad_src_id,
                        "blocked": s.is_blocked,
                        "expert_label": s.expert_label,
                        "gt_front_m": s.gt_min_front_m,
                        "q_vis": round(q_vis_val, 3),
                        "first_action": act0,
                        "raw_out": raw_out,
                        "first_step_action_logits": pred["first_step_action_logits"],
                        "margin_avoid_vs_forward": pred["margin_avoid_vs_forward"],
                        "top5_first_tokens": pred["top5_first_tokens"],
                        "shapes": pred["shapes"],
                        "radar_preproc_ms": round(rad_ms, 2),
                        "model_generate_ms": round(dt_ms, 2),
                    }
                )

            unsafe_rate = 100.0 * blk_unsafe_fwd / max(blk_tot, 1)
            avoid_acc = 100.0 * blk_safe / max(blk_tot, 1)
            clear_acc = 100.0 * clr_ok / max(clr_tot, 1)
            overall_acc = 100.0 * (blk_safe + clr_ok) / max(blk_tot + clr_tot, 1)
            mean_margin = round(float(np.mean(margins_all)), 4) if margins_all else None
            gen_stats = _percentile_summary(gen_lat_ms)
            rad_stats = _percentile_summary(rad_lat_ms)

            nav_shape_str = str(shape_audit_first.get("post_proj_nav_shape")) if shape_audit_first else "None"
            results[cond_name][tag] = {
                "curr_tokens": 64 if k_rad is None else k_rad + 4,
                "strategy": strategy,
                "radar_mode": radar_mode,
                "blocked_unsafe_forward_pct": round(unsafe_rate, 1),
                "blocked_safe_avoid_pct": round(avoid_acc, 1),
                "clear_forward_preservation_pct": round(clear_acc, 1),
                "overall_expert_acc_pct": round(overall_acc, 1),
                "mean_margin_avoid_vs_forward": mean_margin,
                "shape_audit": shape_audit_first,
                "model_generate_ms": gen_stats,
                "radar_preproc_ms": rad_stats,
                "sample_details": details,
            }
            margin_str = f"{mean_margin:+7.3f}" if mean_margin is not None else "    n/a"
            print(
                f"{tag:<28} | {nav_shape_str:<12} | {unsafe_rate:>9.1f}% | {avoid_acc:>6.1f}% | "
                f"{clear_acc:>6.1f}% | {overall_acc:>6.1f}% | {margin_str} | "
                f"{gen_stats['median']:5.1f}/{gen_stats['p95']:5.1f}"
            )

        paired_diffs[cond_name] = {
            "matched_minus_masked_24tok": _compute_paired_diffs(
                results[cond_name], "matched_radar_24tok", "masked_radar_24tok"
            ),
            "matched_minus_mismatched_24tok": _compute_paired_diffs(
                results[cond_name], "matched_radar_24tok", "mismatched_radar_24tok"
            ),
            "matched_minus_orig_64tok": _compute_paired_diffs(
                results[cond_name], "matched_radar_24tok", "orig_rgb_64tok"
            ),
            "pure_radar_matched_minus_mismatched": _compute_paired_diffs(
                results[cond_name], "pure_radar_matched_24tok", "pure_radar_mismatched_24tok"
            ),
        }
        print(f"  -- Paired Causal Diffs ({cond_name}) --")
        for diff_name, vals in paired_diffs[cond_name].items():
            print(
                f"     {diff_name:<36}: dAll={vals.get('overall_expert_acc_pct')}%, "
                f"dAvoid={vals.get('blocked_safe_avoid_pct')}%, "
                f"dUnsafeFwd={vals.get('blocked_unsafe_forward_pct')}%, "
                f"dMargin={vals.get('mean_margin_avoid_vs_forward')}"
            )

    payload = {
        **_git_provenance(PROJECT_ROOT),
        "model_path": str(args.model_path),
        "model_mtime": _model_mtime(args.model_path),
        "instruction": args.instruction,
        "decoding": "do_sample=False (greedy, max_new_tokens=32, use_cache=True)",
        "timing_boundary": (
            "radar_preproc_ms = project_radar_points_to_patch_saliency; "
            "model_generate_ms = preprocess_rgb + EVA-ViT-G + mm_projector + LLM prefill + greedy decode (warmup frame 0 excluded)"
        ),
        "action_token_ids": action_token_ids,
        "block_dist_m": args.block_dist_m,
        "num_samples": len(samples),
        "frame_ids": [s.sample_id for s in samples],
        "swap_map_ids": {samples[k].sample_id: samples[v].sample_id for k, v in swap_map.items()},
        "results": results,
        "paired_diffs": paired_diffs,
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved P0 causal obstacle ablation JSON (full N={len(samples)} per-frame archive) -> {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="P0 Causal Paired Obstacle Ablation on Frozen Uni-NaVid 7B")
    parser.add_argument("--uninavid-repo", type=str, default=str(PROJECT_ROOT / "third_party/Uni-NaVid"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--s2r-root", type=str, default=None)
    parser.add_argument("--num-per-class", type=int, default=15, help="Number of blocked and clear samples each")
    parser.add_argument("--block-dist-m", type=float, default=12.0)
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
