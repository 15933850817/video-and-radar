#!/usr/bin/env python3
"""Zero-shot REAL Adverse Weather (S2R-R) 4-Arm Causal Evaluation for Radar64 Adapters.

Evaluates already-trained checkpoints (`v2_fixed`, `v2_dynamic_gate`, `v31_dynamic_gate`)
on genuine real-world adverse-weather frames from `s2r_real/test` (NO synthetic visual
degradation applied). Strictly verifies:
  1. Bit-for-bit bypass parity (`radar_valid = 0.0` vs detached Uni-NaVid 7B).
  2. Four-arm same-weight causal ablation: `bypass`, `matched`, `masked`, `mismatched`.
  3. Gate diagnostics (`mean_vis_keep`, `mean_rad_gain`, `delta_norm`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radar4d_nav.data.degradation import compute_image_quality_cues
from radar4d_nav.models.radar_64_adapter import (
    Radar64AdapterConfig,
    Radar64ResidualAdapter,
    downsample_quality_cues_to_8x8,
)
from scripts.eval_uninavid_obstacle_ablation import (
    _compute_paired_diffs,
    _git_provenance,
    _model_mtime,
    _percentile_summary,
    deterministic_predict,
    parse_first_action,
    resolve_action_token_ids,
)
from scripts.train_uninavid_radar64_adapter import (
    AdapterNavSample,
    build_swap_map,
    mine_split_samples,
)


def evaluate_checkpoint_on_real(
    agent: Any,
    tag_name: str,
    ckpt_path: Path,
    fusion_mode: str,
    gate_use_groupnorm: bool,
    samples: List[AdapterNavSample],
    swap_map: Dict[int, int],
    instruction: str,
    action_token_ids: Dict[str, int],
) -> Dict[str, Any]:
    device = agent.model.device
    cfg = Radar64AdapterConfig(
        fusion_mode=fusion_mode,
        gate_use_groupnorm=gate_use_groupnorm,
    )
    adapter = Radar64ResidualAdapter(cfg).to(device=device, dtype=torch.float32)
    sd = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    adapter.load_state_dict(sd, strict=True)
    adapter.eval()

    agent.model.enable_radar_token_selector(None)
    agent.model.config.run_type = "eval"
    agent.model.config.use_cache = True
    agent.model.eval()

    # Verify exact bypass parity on real frame 0
    s0 = samples[0]
    cues0 = downsample_quality_cues_to_8x8(compute_image_quality_cues(s0.rgb_u8.astype(np.float32) / 255.0), 8, 8)
    prompt0 = agent.promt_template.format(instruction)

    agent.reset()
    agent.model.enable_radar_64_adapter(None)
    agent.rgb_list.append(s0.rgb_u8)
    pred_det = deterministic_predict(agent, prompt0, action_token_ids=action_token_ids)

    agent.reset()
    agent.model.enable_radar_64_adapter(adapter)
    agent.model.update_radar_64_inputs(
        radar_grid=torch.from_numpy(s0.radar_grid).unsqueeze(0).to(device),
        q_vis_grid=torch.from_numpy(cues0).unsqueeze(0).to(device),
        radar_valid=torch.tensor([0.0], device=device),
    )
    agent.rgb_list.append(s0.rgb_u8)
    pred_byp = deterministic_predict(agent, prompt0, action_token_ids=action_token_ids)

    max_diff = 0.0
    for k, v0 in pred_det["first_step_action_logits"].items():
        v1 = pred_byp["first_step_action_logits"].get(k, v0)
        max_diff = max(max_diff, abs(float(v0) - float(v1)))

    bypass_check = {
        "text_exact_match": pred_det["text"] == pred_byp["text"],
        "max_action_logit_diff": round(max_diff, 6),
    }

    print(f"\n==================== S2R-R REAL EVAL: {tag_name} (mode={fusion_mode}, gn={gate_use_groupnorm}) ====================")
    print(f"  [Bypass Check] text_match={bypass_check['text_exact_match']}, max_logit_diff={bypass_check['max_action_logit_diff']:.6f}")
    print(f"  {'Mode':<24} | {'UnsafeFwd↓':>10} | {'Avoid↑':>7} | {'Clear↑':>7} | {'All↑':>7} | {'Margin':>7} | {'vk/rg/dn':>18} | {'Med ms':>7}")
    print("  " + "-" * 102)

    radar_modes = (
        ("bypass_orig_64tok", 0.0, "bypass"),
        ("matched_radar_64tok", 1.0, "matched"),
        ("masked_radar_64tok", 1.0, "masked"),
        ("mismatched_radar_64tok", 1.0, "mismatched"),
    )

    arm_results: Dict[str, Any] = {}
    for arm_tag, valid_val, r_mode in radar_modes:
        blk_tot = blk_unsafe_fwd = blk_safe = 0
        clr_tot = clr_ok = 0
        margins: List[float] = []
        lat_ms: List[float] = []
        vks: List[float] = []
        rgs: List[float] = []
        dns: List[float] = []
        details: List[Dict[str, Any]] = []

        for i, s in enumerate(samples):
            agent.reset()
            cues_8x8 = downsample_quality_cues_to_8x8(
                compute_image_quality_cues(s.rgb_u8.astype(np.float32) / 255.0), 8, 8
            )
            if r_mode in ("matched", "bypass"):
                r_grid = s.radar_grid
                r_src = s.sample_id if r_mode == "matched" else "BYPASS_VALID_0"
            elif r_mode == "masked":
                r_grid = np.zeros_like(s.radar_grid)
                r_src = "ZERO_MASKED"
            else:
                sw_i = swap_map[i]
                r_grid = samples[sw_i].radar_grid
                r_src = samples[sw_i].sample_id

            agent.model.update_radar_64_inputs(
                radar_grid=torch.from_numpy(r_grid).unsqueeze(0).to(device),
                q_vis_grid=torch.from_numpy(cues_8x8).unsqueeze(0).to(device),
                radar_valid=torch.tensor([valid_val], device=device),
            )
            agent.rgb_list.append(s.rgb_u8)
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

            diag = dict(adapter.last_diagnostics)
            vks.append(float(diag.get("mean_vis_keep", 1.0)))
            rgs.append(float(diag.get("mean_rad_gain", 0.0)))
            dns.append(float(diag.get("delta_norm", 0.0)))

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
                    "margin_avoid_vs_forward": pred["margin_avoid_vs_forward"],
                    "adapter_diag": diag,
                    "model_generate_ms": round(dt_ms, 2),
                }
            )

        unsafe_rate = 100.0 * blk_unsafe_fwd / max(blk_tot, 1)
        avoid_acc = 100.0 * blk_safe / max(blk_tot, 1)
        clear_acc = 100.0 * clr_ok / max(clr_tot, 1)
        overall_acc = 100.0 * (blk_safe + clr_ok) / max(blk_tot + clr_tot, 1)
        mean_margin = round(float(np.mean(margins)), 4) if margins else None
        lat_stats = _percentile_summary(lat_ms)
        mvk, mrg, mdn = float(np.mean(vks)), float(np.mean(rgs)), float(np.mean(dns))

        arm_results[arm_tag] = {
            "curr_tokens": 64,
            "blocked_unsafe_forward_pct": round(unsafe_rate, 1),
            "blocked_safe_avoid_pct": round(avoid_acc, 1),
            "clear_forward_preservation_pct": round(clear_acc, 1),
            "overall_expert_acc_pct": round(overall_acc, 1),
            "mean_margin_avoid_vs_forward": mean_margin,
            "mean_vis_keep": round(mvk, 4),
            "mean_rad_gain": round(mrg, 4),
            "mean_delta_norm": round(mdn, 4),
            "model_generate_ms": lat_stats,
            "sample_details": details,
        }
        m_str = f"{mean_margin:+7.3f}" if mean_margin is not None else "    n/a"
        print(
            f"  {arm_tag:<24} | {unsafe_rate:>9.1f}% | {avoid_acc:>6.1f}% | "
            f"{clear_acc:>6.1f}% | {overall_acc:>6.1f}% | {m_str} | "
            f"{mvk:.2f}/{mrg:.2f}/{mdn:5.2f} | {lat_stats['median']:7.1f}",
            flush=True,
        )

    paired = {
        "matched_minus_bypass": _compute_paired_diffs(arm_results, "matched_radar_64tok", "bypass_orig_64tok"),
        "matched_minus_masked": _compute_paired_diffs(arm_results, "matched_radar_64tok", "masked_radar_64tok"),
        "matched_minus_mismatched": _compute_paired_diffs(arm_results, "matched_radar_64tok", "mismatched_radar_64tok"),
    }
    return {
        "tag": tag_name,
        "ckpt_path": str(ckpt_path),
        "fusion_mode": fusion_mode,
        "gate_use_groupnorm": gate_use_groupnorm,
        "bypass_exact_match_check": bypass_check,
        "results": arm_results,
        "paired_diffs": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot S2R-R real adverse-weather causal eval for Radar64 adapters")
    parser.add_argument("--uninavid-repo", type=str, default=str(PROJECT_ROOT / "third_party/Uni-NaVid"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--real-root", type=str, required=True, help="Path to s2r_real/test directory")
    parser.add_argument("--ckpt-spec", nargs="+", required=True, help="Each item: name:fusion_mode:gate_gn(0|1):ckpt_path")
    parser.add_argument("--block-dist-m", type=float, default=18.0)
    parser.add_argument("--max-per-class", type=int, default=50)
    parser.add_argument(
        "--instruction",
        type=str,
        default="Go straight down the road if the path ahead is clear; if an obstacle blocks the front, turn left or right or stop to avoid collision.",
    )
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    uninavid_repo = Path(args.uninavid_repo).resolve()
    if str(uninavid_repo) not in sys.path:
        sys.path.insert(0, str(uninavid_repo))

    from transformers import AutoConfig, AutoModelForCausalLM

    _orig_cfg_reg = AutoConfig.register
    _orig_lm_reg = AutoModelForCausalLM.register
    AutoConfig.register = staticmethod(lambda model_type, config, exist_ok=True: _orig_cfg_reg(model_type, config, exist_ok=True))
    AutoModelForCausalLM.register = staticmethod(lambda config_class, model_class, exist_ok=True: _orig_lm_reg(config_class, model_class, exist_ok=True))

    from offline_eval_uninavid import UniNaVid_Agent  # type: ignore

    samples = mine_split_samples(
        args.real_root,
        max_per_class=args.max_per_class,
        block_dist_m=args.block_dist_m,
        max_scan_frames=3000,
        seed=args.seed,
    )
    swap_map = build_swap_map(samples)

    agent = UniNaVid_Agent(args.model_path)
    for p in agent.model.parameters():
        p.requires_grad = False
    action_token_ids = resolve_action_token_ids(agent.tokenizer)

    ckpt_outputs: Dict[str, Any] = {}
    for spec in args.ckpt_spec:
        parts = spec.split(":", 3)
        if len(parts) != 4:
            raise ValueError(f"Invalid --ckpt-spec '{spec}', expected name:mode:gate_gn(0|1):path")
        name, mode, gn_str, path_str = parts
        gn = gn_str in ("1", "true", "True")
        ckpt_outputs[name] = evaluate_checkpoint_on_real(
            agent=agent,
            tag_name=name,
            ckpt_path=Path(path_str),
            fusion_mode=mode,
            gate_use_groupnorm=gn,
            samples=samples,
            swap_map=swap_map,
            instruction=args.instruction,
            action_token_ids=action_token_ids,
        )

    payload = {
        **_git_provenance(PROJECT_ROOT),
        "model_path": str(args.model_path),
        "model_mtime": _model_mtime(args.model_path),
        "real_root": str(args.real_root),
        "block_dist_m": args.block_dist_m,
        "num_samples": len(samples),
        "frame_ids": [s.sample_id for s in samples],
        "swap_map_ids": {samples[k].sample_id: samples[v].sample_id for k, v in swap_map.items()},
        "checkpoints": ckpt_outputs,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved S2R-R real adverse-weather causal eval -> {out_p}")


if __name__ == "__main__":
    main()
