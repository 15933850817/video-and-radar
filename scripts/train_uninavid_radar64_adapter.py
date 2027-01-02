#!/usr/bin/env python3
"""Train & Causally Evaluate 64-Token Bypass-Safe 4D Radar Residual Adapter for Uni-NaVid (Step 2).

Follows UniNaVid_mmWave_Evidence_Gap_Report Step 2:
  - Preserves exact original Uni-NaVid 64-token camera-grid interface `(1, 64, 4096)`.
  - Freezes 100% of EVA-ViT-G, `mm_projector`, and Vicuna-7B weights; trains ONLY the
    lightweight `Radar64ResidualAdapter` (~1.3M params) in `float32` (no FP16 underflow).
  - Trains both `"fixed"` and `"dynamic_gate"` adapters on the EXACT SAME strictly disjoint
    `s2r_clean/{train,val,test}` splits (model selection strictly on `val`, never `test`!).
  - Evaluates the best `val` checkpoint on held-out `test` across 3 visual conditions
    (`clean`, `extreme_fog_night`, `blackout`) x 4 same-weight causal radar inputs:
      1. `bypass_orig_64tok`      (`radar_valid = 0.0`, exact bit-for-bit original parity check)
      2. `matched_radar_64tok`    (`radar_valid = 1.0`, synchronized true 4D radar)
      3. `masked_radar_64tok`     (`radar_valid = 1.0`, zeroed 4D radar grid)
      4. `mismatched_radar_64tok` (`radar_valid = 1.0`, opposite-class swapped 4D radar grid)
"""

from __future__ import annotations

import argparse
import json
import math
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
from radar4d_nav.data.public_benchmarks import (
    Public4DRadarDataset,
    PublicGTBox3D,
    parse_kitti_calib,
    parse_kitti_labels_to_ego,
)
from radar4d_nav.geometry.calibration import BEVGridConfig
from radar4d_nav.models.radar_64_adapter import (
    Radar64AdapterConfig,
    Radar64ResidualAdapter,
    compute_gate_supervision_loss,
    downsample_quality_cues_to_8x8,
    project_radar_points_to_8x8_grid,
)

# Reuse proven P0 deterministic helpers without duplicating logic
try:
    from scripts.eval_uninavid_obstacle_ablation import (  # noqa: E402
        _compute_paired_diffs,
        _git_provenance,
        _model_mtime,
        _percentile_summary,
        deterministic_predict,
        parse_first_action,
        resolve_action_token_ids,
    )
except ModuleNotFoundError:
    import importlib.util as _ilu

    _p0_path = PROJECT_ROOT / "scripts" / "eval_uninavid_obstacle_ablation.py"
    _spec = _ilu.spec_from_file_location("eval_uninavid_obstacle_ablation", _p0_path)
    assert _spec is not None and _spec.loader is not None
    _p0_mod = _ilu.module_from_spec(_spec)
    sys.modules["eval_uninavid_obstacle_ablation"] = _p0_mod
    _spec.loader.exec_module(_p0_mod)
    _compute_paired_diffs = _p0_mod._compute_paired_diffs
    _git_provenance = _p0_mod._git_provenance
    _model_mtime = _p0_mod._model_mtime
    _percentile_summary = _p0_mod._percentile_summary
    deterministic_predict = _p0_mod.deterministic_predict
    parse_first_action = _p0_mod.parse_first_action
    resolve_action_token_ids = _p0_mod.resolve_action_token_ids


@dataclass
class AdapterNavSample:
    sample_id: str
    is_blocked: bool
    expert_label: str  # "avoid" or "forward"
    target_text: str  # e.g. "left left left left"
    rgb_u8: np.ndarray  # (224, 224, 3)
    radar_grid: np.ndarray  # (8, 8, 8) float32
    gt_min_front_m: float


def derive_expert_nav_target(
    boxes: List[PublicGTBox3D],
    block_dist_m: float = 12.0,
    corridor_half_w: float = 1.8,
) -> Optional[Tuple[bool, str, float]]:
    """Derive deterministic 4-step expert navigation target from ego-frame 3D GT boxes.

    Returns `(is_blocked, target_text, min_front_m)` or `None` for ambiguous buffer-zone frames.
    """
    front_dists = [
        b.x - 0.5 * b.length
        for b in boxes
        if b.x > 0.5 and abs(b.y) <= corridor_half_w + 0.5 * b.width
    ]
    min_front = min(front_dists) if front_dists else 99.0

    if min_front > block_dist_m + 4.0:
        return (False, "forward forward forward forward", round(min_front, 2))
    if min_front > block_dist_m:
        return None  # Ambiguous transition zone

    left_dists = [
        b.x - 0.5 * b.length
        for b in boxes
        if 0.5 < b.x <= block_dist_m + 4.0
        and (corridor_half_w < b.y <= corridor_half_w + 4.5)
    ]
    right_dists = [
        b.x - 0.5 * b.length
        for b in boxes
        if 0.5 < b.x <= block_dist_m + 4.0
        and (-(corridor_half_w + 4.5) <= b.y < -corridor_half_w)
    ]
    min_left = min(left_dists) if left_dists else 99.0
    min_right = min(right_dists) if right_dists else 99.0

    if max(min_left, min_right) <= block_dist_m * 0.75:
        act = "stop"
    elif min_left >= min_right:
        act = "left"
    else:
        act = "right"
    return (True, f"{act} {act} {act} {act}", round(min_front, 2))


def mine_split_samples(
    split_root: str,
    max_per_class: int,
    block_dist_m: float = 12.0,
    corridor_half_w: float = 1.8,
    max_scan_frames: int = 2500,
    seed: int = 42,
) -> List[AdapterNavSample]:
    """Mine strictly balanced `Front-Blocked` + `Clear-Path` samples from a single dataset split."""
    root = Path(split_root)
    if not root.exists():
        raise FileNotFoundError(f"Split directory not found: {root}")

    bev_cfg = BEVGridConfig(x_min=0.0, x_max=60.0, y_min=-24.0, y_max=24.0, grid_h=48, grid_w=48)
    ds = Public4DRadarDataset(
        split_root=root,
        bev_cfg=bev_cfg,
        dataset_format="s2r_bench",
        radar_sensor="arbe",
        img_size=(224, 224),
        mode="eval",
        max_frames=max_scan_frames,
        seed=seed,
    )
    adapter_cfg = Radar64AdapterConfig()
    blocked: List[AdapterNavSample] = []
    clear: List[AdapterNavSample] = []

    for fid in ds.frame_ids:
        if len(blocked) >= max_per_class and len(clear) >= max_per_class:
            break
        calib = parse_kitti_calib(ds.dirs["calib"] / f"{fid}.txt")
        boxes = parse_kitti_labels_to_ego(
            ds.dirs["label"] / f"{fid}.txt",
            calib["R0_rect"],
            calib["Tr_velo_to_cam"],
            bev_cfg,
        )
        tgt = derive_expert_nav_target(boxes, block_dist_m=block_dist_m, corridor_half_w=corridor_half_w)
        if tgt is None:
            continue
        is_blocked, target_text, min_front = tgt
        if is_blocked and len(blocked) >= max_per_class:
            continue
        if not is_blocked and len(clear) >= max_per_class:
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
        radar_grid = project_radar_points_to_8x8_grid(radar_pts, proj, orig_wh, adapter_cfg)

        sample = AdapterNavSample(
            sample_id=f"{root.name}_{fid}",
            is_blocked=is_blocked,
            expert_label="avoid" if is_blocked else "forward",
            target_text=target_text,
            rgb_u8=rgb_u8,
            radar_grid=radar_grid,
            gt_min_front_m=min_front,
        )
        if is_blocked:
            blocked.append(sample)
        else:
            clear.append(sample)

    n = min(len(blocked), len(clear))
    if n == 0:
        raise RuntimeError(f"Could not mine balanced blocked/clear samples from {root} (blocked={len(blocked)}, clear={len(clear)})")
    print(f"Split {root.name:<6}: mined {n} blocked + {n} clear = {2*n} samples (block_dist<={block_dist_m}m).")
    return blocked[:n] + clear[:n]


def build_swap_map(samples: List[AdapterNavSample]) -> Dict[int, int]:
    blocked_idxs = [i for i, s in enumerate(samples) if s.is_blocked]
    clear_idxs = [i for i, s in enumerate(samples) if not s.is_blocked]
    swap_map: Dict[int, int] = {}
    for b_i, c_i in zip(blocked_idxs, clear_idxs):
        swap_map[b_i] = c_i
        swap_map[c_i] = b_i
    return swap_map


def build_training_tensors(
    agent: Any,
    prompt: str,
    target_text: str,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Construct exact Uni-NaVid `(input_ids, labels)` matching `offline_eval_uninavid.py` prompt layout."""
    from uninavid.constants import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IGNORE_INDEX,
        IMAGE_TOKEN_INDEX,
    )
    from uninavid.conversation import conv_templates
    from uninavid.mm_utils import tokenizer_image_token

    question = prompt.replace(DEFAULT_IMAGE_TOKEN, "").replace("\n", "")
    qs = prompt

    device = agent.model.device
    img_start = agent.tokenizer("<image_special>", return_tensors="pt").input_ids[0][1:].to(device)
    img_end = agent.tokenizer("</image_special>", return_tensors="pt").input_ids[0][1:].to(device)
    vid_start = agent.tokenizer("<video_special>", return_tensors="pt").input_ids[0][1:].to(device)
    vid_end = agent.tokenizer("</video_special>", return_tensors="pt").input_ids[0][1:].to(device)
    nav_tok = agent.tokenizer("[Navigation]", return_tensors="pt").input_ids[0][1:].to(device)
    img_sep = agent.tokenizer("<image_sep>", return_tensors="pt").input_ids[0][1:].to(device)

    if agent.model.config.mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs.replace("<image>", "")
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs.replace("<image>", "")

    conv = conv_templates[agent.conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    conv_prompt = conv.get_prompt()

    token_prompt = tokenizer_image_token(conv_prompt, agent.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").to(device)
    idxs = torch.where(token_prompt == -200)[0]
    parts = []
    while idxs.numel() > 0:
        idx = idxs[0]
        parts.extend(
            [
                token_prompt[:idx],
                vid_start,
                img_sep,
                token_prompt[idx : idx + 1],
                vid_end,
                img_start,
                img_end,
                nav_tok,
            ]
        )
        token_prompt = token_prompt[idx + 1 :]
        idxs = torch.where(token_prompt == -200)[0]
    if token_prompt.numel() > 0:
        parts.append(token_prompt)
    prompt_ids = torch.cat(parts, dim=0)

    target_ids = agent.tokenizer(target_text, return_tensors="pt", add_special_tokens=False).input_ids[0].to(device)
    if agent.tokenizer.eos_token_id is not None:
        eos = torch.tensor([int(agent.tokenizer.eos_token_id)], dtype=target_ids.dtype, device=device)
        target_ids = torch.cat([target_ids, eos], dim=0)

    input_ids = torch.cat([prompt_ids, target_ids], dim=0).unsqueeze(0)
    labels = torch.cat(
        [
            torch.full_like(prompt_ids, IGNORE_INDEX),
            target_ids,
        ],
        dim=0,
    ).unsqueeze(0)
    return input_ids, labels, question


def apply_condition(
    rgb_u8: np.ndarray,
    cond_name: str,
    proxy_depth: np.ndarray,
    rng: np.random.Generator,
    severity: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(degraded_rgb_u8, quality_cues_4x8x8_f32)`."""
    if cond_name == "blackout":
        rgb_deg_u8 = np.zeros_like(rgb_u8)
        cues = np.zeros((4, 8, 8), dtype=np.float32)
        return rgb_deg_u8, cues
    rgb_f32 = rgb_u8.astype(np.float32) / 255.0
    if cond_name == "clean":
        rgb_deg = rgb_f32
    else:
        rgb_deg = apply_visual_degradation(rgb_f32, proxy_depth, cond_name, severity, rng=rng).image
    cues_4hw = compute_image_quality_cues(rgb_deg)
    cues_8x8 = downsample_quality_cues_to_8x8(cues_4hw, 8, 8)
    rgb_deg_u8 = (np.clip(rgb_deg, 0.0, 1.0) * 255.0).astype(np.uint8)
    return rgb_deg_u8, cues_8x8


def eval_val_loss(
    agent: Any,
    val_samples: List[AdapterNavSample],
    instruction: str,
    proxy_depth: np.ndarray,
    seed: int,
) -> float:
    agent.model.config.run_type = "train"
    agent.model.config.use_cache = False
    agent.model.radar_64_adapter.eval()
    losses: List[float] = []
    device = agent.model.device

    with torch.no_grad():
        for i, s in enumerate(val_samples):
            cond = "clean" if i % 2 == 0 else "extreme_fog_night"
            rgb_u8, cues_8x8 = apply_condition(s.rgb_u8, cond, proxy_depth, np.random.default_rng(seed + i), severity=0.85)
            prompt = agent.promt_template.format(instruction)
            input_ids, labels, question = build_training_tensors(agent, prompt, s.target_text)
            imgs = agent.process_images([rgb_u8])
            agent.model.update_radar_64_inputs(
                radar_grid=torch.from_numpy(s.radar_grid).unsqueeze(0).to(device),
                q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
                radar_valid=torch.tensor([1.0], device=device),
            )
            out = agent.model(
                input_ids=input_ids,
                labels=labels,
                images=imgs,
                prompts=[[question]],
                use_cache=False,
            )
            losses.append(float(out.loss.detach().item()))
    return float(np.mean(losses)) if losses else 0.0


def evaluate_causal_test(
    agent: Any,
    adapter: Radar64ResidualAdapter,
    test_samples: List[AdapterNavSample],
    swap_map: Dict[int, int],
    instruction: str,
    proxy_depth: np.ndarray,
    action_token_ids: Dict[str, int],
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run strict same-weight causal evaluation (`bypass`, `matched`, `masked`, `mismatched`)."""
    device = agent.model.device
    agent.model.config.run_type = "eval"
    agent.model.config.use_cache = True
    agent.model.enable_radar_token_selector(None)
    adapter.eval()

    # Verify exact bit-for-bit bypass parity on sample 0 before main loop
    s0 = test_samples[0]
    rgb0, cues0 = apply_condition(s0.rgb_u8, "clean", proxy_depth, np.random.default_rng(seed))
    prompt0 = agent.promt_template.format(instruction)

    agent.reset()
    agent.model.enable_radar_64_adapter(None)
    agent.rgb_list.append(rgb0)
    pred_detached = deterministic_predict(agent, prompt0, action_token_ids=action_token_ids)

    agent.reset()
    agent.model.enable_radar_64_adapter(adapter)
    agent.model.update_radar_64_inputs(
        radar_grid=torch.from_numpy(s0.radar_grid).unsqueeze(0).to(device),
        q_vis_grid=torch.from_numpy(cues0).unsqueeze(0).to(device),
        radar_valid=torch.tensor([0.0], device=device),
    )
    agent.rgb_list.append(rgb0)
    pred_bypass = deterministic_predict(agent, prompt0, action_token_ids=action_token_ids)

    max_logit_diff = 0.0
    for k, v0 in pred_detached["first_step_action_logits"].items():
        v1 = pred_bypass["first_step_action_logits"].get(k, v0)
        max_logit_diff = max(max_logit_diff, abs(float(v0) - float(v1)))
    bypass_check = {
        "detached_text": pred_detached["text"],
        "bypass_text": pred_bypass["text"],
        "text_exact_match": pred_detached["text"] == pred_bypass["text"],
        "max_action_logit_diff": round(max_logit_diff, 6),
    }
    print(f"  [Bypass Check] text_match={bypass_check['text_exact_match']}, max_logit_diff={bypass_check['max_action_logit_diff']:.6f}")

    conditions = ("clean", "extreme_fog_night", "blackout")
    radar_modes = (
        ("bypass_orig_64tok", 0.0, "bypass"),
        ("matched_radar_64tok", 1.0, "matched"),
        ("masked_radar_64tok", 1.0, "masked"),
        ("mismatched_radar_64tok", 1.0, "mismatched"),
    )

    results: Dict[str, Dict[str, Any]] = {}
    paired_diffs: Dict[str, Dict[str, Any]] = {}

    for cond_name in conditions:
        results[cond_name] = {}
        print(f"\n  [{adapter.cfg.fusion_mode.upper()} | {cond_name.upper()}]")
        print(f"    {'Mode':<24} | {'UnsafeFwd↓':>10} | {'Avoid↑':>7} | {'Clear↑':>7} | {'All↑':>7} | {'Margin':>7} | {'Med/P95 ms':>11}")
        print("    " + "-" * 86)

        for tag, valid_val, r_mode in radar_modes:
            blk_tot = blk_unsafe_fwd = blk_safe = 0
            clr_tot = clr_ok = 0
            margins: List[float] = []
            lat_ms: List[float] = []
            details: List[Dict[str, Any]] = []

            for i, s in enumerate(test_samples):
                agent.reset()
                rgb_deg_u8, cues_8x8 = apply_condition(s.rgb_u8, cond_name, proxy_depth, np.random.default_rng(seed + i))

                if r_mode in ("matched", "bypass"):
                    r_grid = s.radar_grid
                    r_src = s.sample_id if r_mode == "matched" else "BYPASS_VALID_0"
                elif r_mode == "masked":
                    r_grid = np.zeros_like(s.radar_grid)
                    r_src = "ZERO_MASKED"
                else:
                    sw_i = swap_map[i]
                    r_grid = test_samples[sw_i].radar_grid
                    r_src = test_samples[sw_i].sample_id

                agent.model.update_radar_64_inputs(
                    radar_grid=torch.from_numpy(r_grid).unsqueeze(0).to(device),
                    q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
                    radar_valid=torch.tensor([valid_val], device=device),
                )
                agent.rgb_list.append(rgb_deg_u8)
                prompt = agent.promt_template.format(instruction)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = deterministic_predict(agent, prompt, action_token_ids=action_token_ids)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= 1:
                    lat_ms.append(dt_ms)

                act0 = parse_first_action(pred["text"])
                if pred["margin_avoid_vs_forward"] is not None:
                    margins.append(float(pred["margin_avoid_vs_forward"]))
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
                        "radar_source_id": r_src,
                        "blocked": s.is_blocked,
                        "expert_target": s.target_text,
                        "gt_front_m": s.gt_min_front_m,
                        "first_action": act0,
                        "raw_out": pred["text"],
                        "first_step_action_logits": pred["first_step_action_logits"],
                        "margin_avoid_vs_forward": pred["margin_avoid_vs_forward"],
                        "adapter_diag": dict(adapter.last_diagnostics),
                        "shapes": pred["shapes"],
                        "model_generate_ms": round(dt_ms, 2),
                    }
                )

            unsafe_rate = 100.0 * blk_unsafe_fwd / max(blk_tot, 1)
            avoid_acc = 100.0 * blk_safe / max(blk_tot, 1)
            clear_acc = 100.0 * clr_ok / max(clr_tot, 1)
            overall_acc = 100.0 * (blk_safe + clr_ok) / max(blk_tot + clr_tot, 1)
            mean_margin = round(float(np.mean(margins)), 4) if margins else None
            lat_stats = _percentile_summary(lat_ms)

            results[cond_name][tag] = {
                "curr_tokens": 64,
                "blocked_unsafe_forward_pct": round(unsafe_rate, 1),
                "blocked_safe_avoid_pct": round(avoid_acc, 1),
                "clear_forward_preservation_pct": round(clear_acc, 1),
                "overall_expert_acc_pct": round(overall_acc, 1),
                "mean_margin_avoid_vs_forward": mean_margin,
                "model_generate_ms": lat_stats,
                "sample_details": details,
            }
            m_str = f"{mean_margin:+7.3f}" if mean_margin is not None else "    n/a"
            print(
                f"    {tag:<24} | {unsafe_rate:>9.1f}% | {avoid_acc:>6.1f}% | "
                f"{clear_acc:>6.1f}% | {overall_acc:>6.1f}% | {m_str} | "
                f"{lat_stats['median']:5.1f}/{lat_stats['p95']:5.1f}"
            )

        paired_diffs[cond_name] = {
            "matched_minus_bypass": _compute_paired_diffs(results[cond_name], "matched_radar_64tok", "bypass_orig_64tok"),
            "matched_minus_masked": _compute_paired_diffs(results[cond_name], "matched_radar_64tok", "masked_radar_64tok"),
            "matched_minus_mismatched": _compute_paired_diffs(results[cond_name], "matched_radar_64tok", "mismatched_radar_64tok"),
        }

    return bypass_check, results, paired_diffs


def precalibrate_dynamic_gate(
    adapter: Radar64ResidualAdapter,
    samples: List[AdapterNavSample],
    proxy_depth: np.ndarray,
    device: torch.device,
    steps: int = 240,
    min_vis_keep: float = 0.15,
    lr: float = 5e-3,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Fast standalone calibration of `gate_net` on real `q_vis_grid` + `radar_grid` pairs.

    Runs entirely without invoking the frozen 7B LLM (~1-2s total) so `dynamic_gate` starts
    epoch 1 already separating Clean (`vis_keep ~ 0.97`) from Fog+Night and Blackout
    (`vis_keep ~ min_vis_keep`) before radar residual weights adapt.
    """
    if adapter.gate_net is None or not samples:
        return {}
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(adapter.gate_net.parameters(), lr=lr)
    dummy_vis = torch.zeros((1, adapter.cfg.grid_h * adapter.cfg.grid_w, adapter.cfg.embed_dim), device=device, dtype=torch.float32)

    adapter.gate_net.train()
    for _ in range(max(1, steps)):
        s = samples[int(rng.integers(0, len(samples)))]
        r_u = float(rng.random())
        if r_u < 0.35:
            cond_name, sev = "clean", 0.0
        elif r_u < 0.70:
            cond_name = str(rng.choice(["fog", "night", "glare", "extreme_fog_night"]))
            sev = float(rng.uniform(0.55, 0.95))
        else:
            cond_name, sev = "blackout", 1.0

        _, cues_8x8 = apply_condition(s.rgb_u8, cond_name, proxy_depth, rng, severity=sev)
        tgt_vk = 0.97 if cond_name == "clean" else max(min_vis_keep, 0.97 - (0.97 - min_vis_keep) * sev)
        tgt_rg = 1.0 + 0.5 * (1.0 - tgt_vk)

        opt.zero_grad(set_to_none=True)
        adapter(
            dummy_vis,
            radar_grid=torch.from_numpy(s.radar_grid).unsqueeze(0).to(device),
            q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
            radar_valid=torch.tensor([1.0], device=device),
        )
        loss = compute_gate_supervision_loss(adapter, tgt_vk, tgt_rg)
        loss.backward()
        opt.step()

    adapter.gate_net.eval()
    probe = samples[: min(24, len(samples))]
    summary: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for cond_name in ("clean", "extreme_fog_night", "blackout"):
            vks: List[float] = []
            rgs: List[float] = []
            for i, s in enumerate(probe):
                if float(s.radar_grid[0].sum()) <= 0.0:
                    continue
                _, cues_8x8 = apply_condition(s.rgb_u8, cond_name, proxy_depth, np.random.default_rng(seed + i), severity=0.85)
                adapter(
                    dummy_vis,
                    radar_grid=torch.from_numpy(s.radar_grid).unsqueeze(0).to(device),
                    q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
                    radar_valid=torch.tensor([1.0], device=device),
                )
                vks.append(float(adapter.last_diagnostics["mean_vis_keep"]))
                rgs.append(float(adapter.last_diagnostics["mean_rad_gain"]))
            summary[cond_name] = {
                "mean_vis_keep": round(float(np.mean(vks)), 4) if vks else 0.0,
                "mean_rad_gain": round(float(np.mean(rgs)), 4) if rgs else 0.0,
            }
    print(f"  [Gate Pre-Calib ({steps} steps)] {summary}", flush=True)
    return summary


def train_one_mode(
    agent: Any,
    fusion_mode: str,
    train_samples: List[AdapterNavSample],
    val_samples: List[AdapterNavSample],
    test_samples: List[AdapterNavSample],
    swap_map_test: Dict[int, int],
    action_token_ids: Dict[str, int],
    proxy_depth: np.ndarray,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    device = agent.model.device
    cfg = Radar64AdapterConfig(
        fusion_mode=fusion_mode,
        fixed_rad_scale=args.fixed_rad_scale,
        gate_use_groupnorm=not bool(args.disable_gate_groupnorm),
    )
    adapter = Radar64ResidualAdapter(cfg).to(device=device, dtype=torch.float32)
    agent.model.enable_radar_token_selector(None)
    agent.model.enable_radar_64_adapter(adapter)

    n_params = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    print(
        f"\n==================== TRAINING 64-TOK ADAPTER: {fusion_mode.upper()} "
        f"({n_params:,} trainable fp32 params, gate_gn={cfg.gate_use_groupnorm}) ===================="
    )

    gate_precalib_summary: Dict[str, Dict[str, float]] = {}
    if fusion_mode == "dynamic_gate" and bool(args.precalibrate_gate):
        gate_precalib_summary = precalibrate_dynamic_gate(
            adapter=adapter,
            samples=train_samples,
            proxy_depth=proxy_depth,
            device=device,
            steps=int(args.precalibrate_steps),
            min_vis_keep=float(args.min_vis_keep_target),
            seed=args.seed,
        )

    if adapter.gate_net is not None:
        gate_param_ids = {id(p) for p in adapter.gate_net.parameters()}
        non_gate_params = [p for p in adapter.parameters() if id(p) not in gate_param_ids]
        gate_params = [p for p in adapter.parameters() if id(p) in gate_param_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": non_gate_params, "lr": args.lr},
                {"params": gate_params, "lr": args.lr * 3.0},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_opt_steps = max(1, math.ceil((len(train_samples) * args.epochs) / max(args.grad_accum, 1)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps)

    ckpt_path = out_dir / "checkpoints" / f"radar64_{fusion_mode}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    val_history: List[Dict[str, float]] = []
    rng = np.random.default_rng(args.seed)

    # Enable non-reentrant gradient checkpointing on frozen LlamaModel if supported to stay within L4 24GB
    inner_model = agent.model.get_model()
    try:
        agent.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception:
        pass

    agent.model.config.run_type = "train"
    agent.model.config.use_cache = False
    if hasattr(inner_model, "vision_tower"):
        inner_model.vision_tower.eval()
    if hasattr(inner_model, "mm_projector"):
        inner_model.mm_projector.eval()

    prompt_str = agent.promt_template.format(args.instruction)

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        adapter.train()
        inner_model.train()
        if hasattr(inner_model, "vision_tower"):
            inner_model.vision_tower.eval()
        if hasattr(inner_model, "mm_projector"):
            inner_model.mm_projector.eval()

        order = rng.permutation(len(train_samples))
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        gate_loss_sum = 0.0

        for step_idx, sample_i in enumerate(order):
            s = train_samples[int(sample_i)]
            r_u = float(rng.random())
            r_grid_step = s.radar_grid
            if r_u < 0.35:
                cond_name = "clean"
                sev = 0.0
            elif r_u < 0.85:
                cond_name = str(rng.choice(["fog", "night", "glare", "extreme_fog_night"]))
                sev = float(rng.uniform(0.55, 0.95))
            else:
                cond_name = "blackout"
                sev = 1.0

            rgb_u8, cues_8x8 = apply_condition(s.rgb_u8, cond_name, proxy_depth, rng, severity=sev)
            input_ids, labels, question = build_training_tensors(agent, prompt_str, s.target_text)
            imgs = agent.process_images([rgb_u8])
            agent.model.update_radar_64_inputs(
                radar_grid=torch.from_numpy(r_grid_step).unsqueeze(0).to(device),
                q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
                radar_valid=torch.tensor([1.0], device=device),
            )

            out = agent.model(
                input_ids=input_ids,
                labels=labels,
                images=imgs,
                prompts=[[question]],
                use_cache=False,
            )
            if not out.loss.requires_grad:
                raise RuntimeError(
                    f"out.loss has no grad_fn (mode={fusion_mode}, epoch={ep}, step={step_idx}, "
                    f"trainable_params={n_params}, adapter_diag={adapter.last_diagnostics})."
                )
            sample_w = float(args.blocked_loss_weight) if s.is_blocked else 1.0
            step_loss = sample_w * out.loss
            if fusion_mode == "dynamic_gate" and float(args.gate_sup_weight) > 0.0:
                min_vk = float(args.min_vis_keep_target)
                tgt_vk = 0.97 if cond_name == "clean" else max(min_vk, 0.97 - (0.97 - min_vk) * sev)
                tgt_rg = 1.0 + 0.5 * (1.0 - tgt_vk)
                g_loss = compute_gate_supervision_loss(adapter, tgt_vk, tgt_rg)
                step_loss = step_loss + float(args.gate_sup_weight) * g_loss
                gate_loss_sum += float(g_loss.detach().item())

            loss = step_loss / max(args.grad_accum, 1)
            loss.backward()
            loss_sum += float(out.loss.detach().item())

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = loss_sum / max(len(order), 1)
        gate_loss_avg = gate_loss_sum / max(len(order), 1)
        val_loss = eval_val_loss(agent, val_samples, args.instruction, proxy_depth, seed=args.seed + 900)
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}, str(ckpt_path))
        val_history.append(
            {
                "epoch": ep,
                "train_loss": round(train_loss, 5),
                "gate_loss": round(gate_loss_avg, 5),
                "val_loss": round(val_loss, 5),
                "saved_best": bool(is_best),
                "elapsed_sec": round(time.time() - t_ep, 1),
            }
        )
        g_str = f" | gate_loss={gate_loss_avg:.4f}" if (fusion_mode == "dynamic_gate" and float(args.gate_sup_weight) > 0.0) else ""
        print(
            f"  [{fusion_mode:<12}] Ep {ep:02d}/{args.epochs} | train_loss={train_loss:.4f}{g_str} | "
            f"val_loss={val_loss:.4f} {'*BEST*' if is_best else ''} | {time.time() - t_ep:.1f}s",
            flush=True,
        )

    # Disable gradient checkpointing and reload best validation checkpoint for strictly unbiased test eval
    if hasattr(inner_model, "gradient_checkpointing"):
        inner_model.gradient_checkpointing = False
    try:
        agent.model.gradient_checkpointing_disable()
    except Exception:
        pass
    agent.model.eval()
    best_sd = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    adapter.load_state_dict(best_sd)

    bypass_check, test_results, paired_diffs = evaluate_causal_test(
        agent=agent,
        adapter=adapter,
        test_samples=test_samples,
        swap_map=swap_map_test,
        instruction=args.instruction,
        proxy_depth=proxy_depth,
        action_token_ids=action_token_ids,
        seed=args.seed,
    )
    return {
        "fusion_mode": fusion_mode,
        "trainable_params": n_params,
        "gate_use_groupnorm": cfg.gate_use_groupnorm,
        "gate_precalibration_summary": gate_precalib_summary,
        "best_val_loss": round(best_val_loss, 5),
        "ckpt_path": str(ckpt_path),
        "val_history": val_history,
        "bypass_exact_match_check": bypass_check,
        "test_results": test_results,
        "paired_diffs": paired_diffs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & causally evaluate 64-token bypass-safe 4D radar adapter for Uni-NaVid")
    parser.add_argument("--uninavid-repo", type=str, default=str(PROJECT_ROOT / "third_party/Uni-NaVid"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--train-root", type=str, required=True)
    parser.add_argument("--val-root", type=str, required=True)
    parser.add_argument("--test-root", type=str, required=True)
    parser.add_argument("--fusion-modes", nargs="+", choices=["fixed", "dynamic_gate"], default=["fixed", "dynamic_gate"])
    parser.add_argument("--fixed-rad-scale", type=float, default=1.0)
    parser.add_argument("--max-train-per-class", type=int, default=140)
    parser.add_argument("--max-val-per-class", type=int, default=27)
    parser.add_argument("--max-test-per-class", type=int, default=50)
    parser.add_argument("--block-dist-m", type=float, default=18.0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gate-sup-weight", type=float, default=0.0, help="Explicit visual-reliability supervision weight for dynamic_gate (v3 uses e.g. 0.5)")
    parser.add_argument("--blocked-loss-weight", type=float, default=1.0, help="CE loss multiplier for front-blocked samples (v3 uses e.g. 1.5)")
    parser.add_argument("--min-vis-keep-target", type=float, default=0.15, help="Minimum target vis_keep under blackout/severe visual degradation")
    parser.add_argument("--disable-gate-groupnorm", action="store_true", help="Omit GroupNorm in gate_net to preserve raw q_vis magnitude gap (v3.1)")
    parser.add_argument("--precalibrate-gate", action="store_true", help="Run fast standalone gate_net pre-calibration before epoch 1 (v3.1)")
    parser.add_argument("--precalibrate-steps", type=int, default=240, help="Standalone steps for --precalibrate-gate")
    parser.add_argument(
        "--instruction",
        type=str,
        default="Go straight down the road if the path ahead is clear; if an obstacle blocks the front, turn left or right or stop to avoid collision.",
    )
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "outputs/uninavid_radar64_adapter"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    uninavid_repo = Path(args.uninavid_repo).resolve()
    if str(uninavid_repo) not in sys.path:
        sys.path.insert(0, str(uninavid_repo))

    from transformers import AutoConfig, AutoModelForCausalLM

    _orig_cfg_reg = AutoConfig.register
    _orig_lm_reg = AutoModelForCausalLM.register
    AutoConfig.register = staticmethod(lambda model_type, config, exist_ok=True: _orig_cfg_reg(model_type, config, exist_ok=True))
    AutoModelForCausalLM.register = staticmethod(lambda config_class, model_class, exist_ok=True: _orig_lm_reg(config_class, model_class, exist_ok=True))

    from offline_eval_uninavid import UniNaVid_Agent  # type: ignore

    train_samples = mine_split_samples(args.train_root, args.max_train_per_class, block_dist_m=args.block_dist_m, seed=args.seed)
    val_samples = mine_split_samples(args.val_root, args.max_val_per_class, block_dist_m=args.block_dist_m, seed=args.seed + 1)
    test_samples = mine_split_samples(args.test_root, args.max_test_per_class, block_dist_m=args.block_dist_m, seed=args.seed + 2)
    swap_map_test = build_swap_map(test_samples)

    agent = UniNaVid_Agent(args.model_path)
    # Freeze 100% of Uni-NaVid 7B base weights
    for p in agent.model.parameters():
        p.requires_grad = False
    action_token_ids = resolve_action_token_ids(agent.tokenizer)

    yy = np.linspace(1.0, 0.15, 224, dtype=np.float32)[:, None]
    proxy_depth = np.repeat(yy * 35.0, 224, axis=1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode_outputs: Dict[str, Any] = {}
    for mode in args.fusion_modes:
        mode_outputs[mode] = train_one_mode(
            agent=agent,
            fusion_mode=mode,
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
            swap_map_test=swap_map_test,
            action_token_ids=action_token_ids,
            proxy_depth=proxy_depth,
            args=args,
            out_dir=out_dir,
        )

    cross_mode_diff: Dict[str, Any] = {}
    if "fixed" in mode_outputs and "dynamic_gate" in mode_outputs:
        for cond in ("clean", "extreme_fog_night", "blackout"):
            f_res = mode_outputs["fixed"]["test_results"][cond]
            d_res = mode_outputs["dynamic_gate"]["test_results"][cond]
            cross_mode_diff[cond] = {
                "dynamic_minus_fixed_matched": _compute_paired_diffs(
                    {"dyn": d_res["matched_radar_64tok"], "fix": f_res["matched_radar_64tok"]},
                    "dyn",
                    "fix",
                )
            }

    payload = {
        **_git_provenance(PROJECT_ROOT),
        "model_path": str(args.model_path),
        "model_mtime": _model_mtime(args.model_path),
        "protocol": {
            "fusion_modes": args.fusion_modes,
            "fixed_rad_scale": args.fixed_rad_scale,
            "block_dist_m": args.block_dist_m,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "gate_sup_weight": args.gate_sup_weight,
            "blocked_loss_weight": args.blocked_loss_weight,
            "min_vis_keep_target": args.min_vis_keep_target,
            "gate_use_groupnorm": not bool(args.disable_gate_groupnorm),
            "precalibrate_gate": bool(args.precalibrate_gate),
            "precalibrate_steps": int(args.precalibrate_steps),
            "seed": args.seed,
            "instruction": args.instruction,
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "test_count": len(test_samples),
            "selection_rule": "minimum validation CE loss across Clean + Fog+Night val frames; test set never used for selection",
        },
        "train_frame_ids": [s.sample_id for s in train_samples],
        "val_frame_ids": [s.sample_id for s in val_samples],
        "test_frame_ids": [s.sample_id for s in test_samples],
        "swap_map_test_ids": {test_samples[k].sample_id: test_samples[v].sample_id for k, v in swap_map_test.items()},
        "modes": mode_outputs,
        "dynamic_gate_minus_fixed": cross_mode_diff,
    }
    out_json = out_dir / "radar64_adapter_results.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Step-2 64-token adapter training & causal evaluation JSON -> {out_json}")


if __name__ == "__main__":
    main()
