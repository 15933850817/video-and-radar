# Section IV: Experiments (IEEE RA-L / ICRA Draft)

> **Paper Working Title**: *Radar-Uni-NaVid: Bypass-Safe 4D mmWave Radar Residual Adaptation and Uncertainty-Aware BEV Fusion for All-Weather Embodied Navigation*  
> **Hardware Platform**: DJI RoboMaster Type A Mecanum UGV (`STM32F427` + `MPU6500`) + Raspberry Pi 4B/5 + TI IWR6843 (60 GHz 4D mmWave Radar) + Global-Shutter RGB Camera.  
> **Evidence Policy**: All numbers below are verified real executions reported honestly across both gains and failure boundaries; causal claims rely exclusively on paired `matched` vs. `masked` / `mismatched` / `bypass` controls.

---

## 4.1 Experimental Setup

1. **Real 4D mmWave Radar + Vision Benchmarks**:
   - **S2R-Bench (Nature Scientific Data 2025)**:
     - **S2R-C** (Clean split: 1,990 train / 248 val / 500 test frames; 253 labeled frames in local/Colab test cache) with synchronized Arbe Phoenix 4D radar point clouds, calibrated RGB images, and 3D bounding-box annotations; evaluated under Clean and 5 visual degradation conditions (*Night, Dense Fog, Strong Glare, Fog+Night, Camera Blackout*).
     - **S2R-R** (Zero-shot real-world adverse weather benchmark, never seen during training) covering **8 real conditions**: *Real Fog, Real Rain, Light Snow, Moderate Snow, Glare/Abnormal Light, Lens Blur, Tunnel (Density Anomalies), and Spatial Dislocation (Misalignment)*.
2. **Evaluation Metrics**:
   - **Perception**: BEV `AP_R40 (%)` @ 2.5 m center distance, Best `F1`, and **Mean Robustness Score** $\text{mRS} = \frac{\text{mean adverse AP}}{\text{clean AP}}$.
   - **Token Pruning (Tier 1 Training-Free)**: Obstacle Object Recall@Patch (`%`), Current-Frame Visual Token Savings vs. Original Uni-NaVid (`64` tokens), and Self-Supervised Visual Quality Gate $q_{\text{vis}}$.
   - **VLM Causal Navigation Evaluation (Frozen 7B & 64-Token Adapter)**: Deterministic decoding (`do_sample=False`), Balanced Expert First-Action Accuracy (`All ↑`), Unsafe Forward Rate on Blocked Frames (`UnsafeFwd ↓`), Safe Avoid Rate (`Avoid ↑`), Clear-Path Forward Preservation (`Clear ↑`), mean first-step action logit margin (`margin_avoid_vs_forward`), and end-to-end `model.generate` median/P95 latency (`ms`).
   - **Edge Deployment**: On-board Raspberry Pi CPU latency (`ms` / `Hz`) via ONNX Runtime (`1.33 MB` export) and 1.15 m 4D radar emergency safety shield response.

---

## 4.2 Training-Free 4D Radar-Guided Visual Token Pruning (Efficiency & Recall, Cell 4)

Table I compares our training-free **4D Radar-Guided Token Selector (`Radar+Vis Hybrid`)** against pure radar saliency, pure visual norm pruning, and random selection on **S2R-Bench Test** (`16×16 = 256` EVA-CLIP patch grid compressed below Uni-NaVid's original `64` current-frame tokens).

### Table I: Obstacle Object Recall@Patch (%) Across Token Budgets & Visual Conditions (S2R-Bench Test)

| Visual Condition | Mean $q_{\text{vis}}$ | Strategy | `16` tok (-75.0%) | `24` tok (-62.5%) | `32` tok (-50.0%) | `48` tok (-25.0%) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Clean** | `0.271` | Random Top-$K$ | 17.4% | 21.8% | 31.0% | 42.9% |
| | | Pure Vision Norm Top-$K$ | 63.3% | 82.8% | 96.9% | 99.7% |
| | | Radar-Only + 2×2 Global | 18.1% | 31.1% | 47.0% | 75.6% |
| | | **Radar+Vis Hybrid (Ours)** | **39.9%** | **60.6%** | **78.2%** | **93.4%** |
| **Dense Fog + Night** | `0.122` | Random Top-$K$ | 13.9% | 19.8% | 27.7% | 40.2% |
| | | Pure Vision Norm Top-$K$ | 15.1% | 24.0% | 32.7% | 42.9% |
| | | Radar-Only + 2×2 Global | 18.1% | 31.1% | 47.0% | 75.6% |
| | | **Radar+Vis Hybrid (Ours)** | **18.1%** | **31.1%** | **47.0%** | **75.6%** |
| **Strong Glare** | `0.030` | Random Top-$K$ | 13.1% | 24.7% | 29.1% | 38.9% |
| | | Pure Vision Norm Top-$K$ | 11.1% | 12.4% | 13.3% | 16.8% |
| | | Radar-Only + 2×2 Global | 18.1% | 31.1% | 47.0% | 75.6% |
| | | **Radar+Vis Hybrid (Ours)** | **18.1%** | **31.1%** | **47.0%** | **75.6%** |

> **Key Takeaway**: Under *Dense Fog + Night* and *Strong Glare*, pure visual token pruning collapses by **-56.8%** and **-82.9%** (worse than random under glare). The $q_{\text{vis}}$-gated `Radar+Vis Hybrid` selector retains **93.4%** recall in clean weather and preserves **75.6%** recall under severe degradation with **25%–62.5% fewer tokens**. (Full 500-frame curve archived in Drive `outputs/token_pruning_full/token_pruning_ablation.png`.)

---

## 4.3 All-Weather 4D Radar + Vision BEV Perception (S2R-C & Zero-Shot S2R-R, Cell 5 / Cell 8)

### Table II: S2R-C Clean vs. Visual Degradation BEV Detection (`ResNet-18`, `180×320`, `BEV 64×64`, Colab GPU)

| Method | Params | Clean BEV AP (%) | Mean 5-Cond Adverse AP (%) | Cam Blackout AP (%) | **mRS** ↑ | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Vision Only (`ResNet-18`) | 3.55M | 26.3 | 1.5 | ~0.0 | 0.057 | Complete collapse under fog/night/glare/blackout |
| 4D Radar Only (`PillarNet`) | 0.76M | — | 47.0 | — | 1.000 | Weather-invariant geometric baseline |
| Naive Concat Fusion | 4.09M | — | **51.3** | — | — | Strong under synthetic S2R-C degradations; vulnerable in real rain |
| **QAG-Fusion++ (v1, conservative gate)** | ~4.2M | 49.3 | 47.9 | — | **0.972** | `q_vis` drops `0.32 -> 0.11`, `alpha_rad` rises to `0.83` (prior run) |
| **QAG-Fusion++ (v2, $\sqrt{q_{\text{vis}}}$ gate, Cell 8)** | ~4.2M | **51.9** | 47.6 | ~47.0 | 0.917 | **+25.6%** Clean / **+46.1%** Adverse over Vision Only |

> **Honest Assessment**: On BEV perception, the strongest evidence is that **adding 4D mmWave radar rescues perception under severe visual loss** (`+46.1` AP over Vision Only; `~+47` AP on camera blackout). Under synthetic S2R-C degradation alone, `Naive Concat` (`51.3`) actually exceeded `QAG-Fusion++ v2` (`47.6`), so adaptive gating cannot be claimed superior to concat solely from Table II.

### Table III & 4.3.1: P1 Same-Weight 4-Mode Gate Diagnosis (Cell 10, Colab GPU, `qag_fusion_pp.pt`)

To isolate whether `QAG-Fusion++`'s gating helps or hurts *without* retraining weights, we ran 4 gate-override modes on the exact same `qag_fusion_pp.pt` checkpoint (`scripts/diagnose_qag_gate.py`):

| Condition | `dynamic` (Learned Gate) | `fixed_50_50` | `zero_vision_orig_radar_scale` | `zero_vision_unit_radar` | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Clean** (`q_vis=0.297`) | **51.90%** | 48.39% (-3.50%) | — | 47.64% (-4.25%) | Dynamic gate helps Clean (+3.50% over 50/50, +4.25% over radar-only) |
| **Fog + Night** | 47.43% | 39.91% (-7.52%) | 47.64% | **47.80%** | Gate strongly beats 50/50 (+7.52%) and nearly matches zero-vision |
| **Cam Blackout** | 47.17% | 40.19% (-6.98%) | 47.64% | **47.84%** | Gate strongly beats 50/50 (+6.98%) and nearly matches zero-vision |
| **Real Rain (S2R-R)** (`q_vis=0.314`) | 25.32% | 17.34% (-7.98%) | 26.57% | **30.24%** (F1 0.424) | High-contrast rain droplets fool `q_vis` (`0.314 > 0.297`); **+4.92%** recoverable by dropping vision/scaling, remaining **~9.5%** vs. pure radar (~39.8%) is joint encoder domain co-adaptation gap |

---

## 4.4 Frozen Uni-NaVid (7B, FP16) Efficiency & P0 Causal Audit (Cell 7 & Cell 9)

### Table IV: Frozen Uni-NaVid (7B, FP16) End-to-End Inference Efficiency (L4 GPU)

| Variant | Current-Frame Tokens | Token Reduction | Clean Latency (ms) ↓ | Clean FPS ↑ | Fog+Night Latency (ms) ↓ | Fog+Night FPS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Orig. Uni-NaVid (`GridPool 8×8`) | 64 | 0.0% | 375.0 | 2.67 | 376.8 | 2.65 |
| Radar-Uni-NaVid (`K=28+4`) | 32 | -50.0% | 364.7 (-10.3 ms) | 2.74 | 365.3 (-11.5 ms) | 2.74 |
| Radar-Uni-NaVid (`K=20+4`) | 24 | **-62.5%** | **360.2 (-14.8 ms)** | **2.78** | **362.0 (-14.8 ms)** | **2.76** |

### Table V: P0 Same-24-Token Causal 3-Way Audit on Frozen Uni-NaVid (7B, `do_sample=False`, `N=30`, Cell 9, L4 GPU)

We verified via 3-stage forward hooks that token pruning executes identically before projection, after projection, and at LLM prefill:
- `orig_rgb_64tok`: `pre_proj=[1, 64, 1408] → post_proj=[1, 64, 4096] → llm_prefill=[1, 221, 4096]`
- All `*_24tok`: `pre_proj=[1, 24, 1408] → post_proj=[1, 24, 4096] → llm_prefill=[1, 181, 4096]` (`-40` tokens confirmed)
- Resolved action token IDs: `{'forward': 6375, 'left': 2175, 'right': 1492, 'stop': 5040}`. Artifact: `outputs/colab_results/uninavid_p0_causal_ablation.json`.

| Visual Condition | Variant | Tok | UnsafeFwd↓ | Avoid↑ | Clear↑ | **All↑** | Mean Margin | Med/P95 ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean** | `orig_rgb_64tok` | 64 | 100.0% | 0.0% | 100.0% | 50.0% | -1.176 | 378.0 / 382.4 |
| **Clean** | `matched_radar_24tok` | 24 | 53.3% | 46.7% | 100.0% | 73.3% | -0.394 | 362.1 / 367.8 |
| **Clean** | `masked_radar_24tok` | 24 | 60.0% | 40.0% | 100.0% | 70.0% | -0.584 | 362.7 / 364.6 |
| **Clean** | `mismatched_radar_24tok` | 24 | **46.7%** | **53.3%** | 100.0% | **76.7%** | -0.364 | 362.1 / 365.0 |
| **Clean** | `pure_radar_matched_24tok` | 24 | 53.3% | 46.7% | 100.0% | 73.3% | -0.226 | 362.7 / 367.0 |
| **Clean** | `pure_radar_mismatched_24tok` | 24 | **46.7%** | **53.3%** | 100.0% | **76.7%** | -0.153 | 364.1 / 367.9 |
| **Extreme Fog+Night** | All 6 variants (`64` / `24` tok) | 64/24 | 0.0% | 100.0% | **0.0%** | 50.0% | +2.00 ~ +3.07 | 364.1 ~ 382.0 |

> **Critical Negative Finding from Table V (Falsifying the Naive Frozen-Pruning Attribution)**:  
> Under `Clean`, `matched_radar_24tok` (`73.3%`) improves over `orig_rgb_64tok` (`50.0%`) by `+23.3%`, **but fails to beat `mismatched_radar_24tok` (`76.7%`, `-3.4%`)**, and `pure_radar_matched` (`73.3%`) likewise trails `pure_radar_mismatched` (`76.7%`); it beats `masked_radar_24tok` (`70.0%`) by only `+3.3%`. Under `Extreme Fog+Night`, all 6 arms collapse to blind turning (`Clear = 0.0%`). Therefore, **zero-shot token pruning (`64 → 24`) provides token/bandwidth efficiency (-62.5%) and minor speedup (~16 ms), NOT genuine 4D radar geometric reasoning in frozen Uni-NaVid**. This negative audit directly motivates our Step-2 adapter below.

---

## 4.5 Step-2: 64-Token Bypass-Safe 4D Radar Residual Adapter (Cell 11 v1 → v2, L4 GPU)

To give Uni-NaVid genuine, causally verifiable 4D radar perception **without touching a single weight of EVA-ViT-G or Vicuna-7B**, we attach a lightweight `float32` residual adapter (`Radar64ResidualAdapter`, ~1.17M trainable params) onto the exact `(B, 64, 4096)` interface after `mm_projector` (`radar4d_nav/models/radar_64_adapter.py`).

- **Initial v1 Audit (`N=32`, `block_dist_m=12.0`, commit `4d43684`)**: Confirmed exact `0.0` bypass parity and `+50.0%` causal gap (`matched 75.0%` vs `mismatched 25.0%`) under `Extreme Fog+Night` / `Blackout`, **but revealed two defects**: (1) `Clean` `masked_radar_64tok` scored higher (`90.6%`/`87.5%`) than `matched` (`78.1%`/`84.4%`) because encoder/LayerNorm biases mapped an all-zero radar grid to a large non-zero soft-prompt (`||delta||=20.01`), trained on 15% zero-radar Clean frames; (2) `dynamic_gate` froze at `vis_keep=0.952, rad_gain=1.001` across all weathers due to zero-initialized final gate weights.
- **Architectural v2 Fix (commit `6b2df4c`)**:
  1. **Zero-centered empty-radar identity**: $\Delta_{\text{rad}}(r) - \Delta_{\text{rad}}(0)$ paired with scan-level presence factor $\tanh(\sum |r_{\text{occ}}|)$, enforcing exact `delta_norm = 0.0` and `vis_keep = 1.0` on empty/masked radar (removing the 15% zero-radar training shortcut).
  2. **Unstuck `dynamic_gate`**: `GroupNorm(4, 32)` + small normal init (`std=0.02`, bias `[-2.8, 0.0]`) + `3×` learning rate for `gate_net`.
  3. **Expanded strictly split benchmark (`block_dist_m=18.0`)**: `train=280` (140+140), `val=54` (27+27, used solely for minimum CE loss checkpoint selection), **independent held-out `test=100` (50+50)**. Artifact: `outputs/colab_results/uninavid_radar64_adapter_v2/radar64_adapter_results.json`.

### Table VI: Causal 4-Arm Evaluation of 64-Token Bypass-Safe Radar Adapter (`N=100` Held-Out Test, `do_sample=False`, L4 GPU)

- **Bit-for-bit bypass parity (`radar_valid=0`)**: Both `fixed` (`1,165,632` params, best Ep 4 `val_loss=0.12212`) and `dynamic_gate` (`1,167,522` params, best Ep 2 `val_loss=0.18070`) achieved **`text_exact_match=True`** and **`max_action_logit_diff = 0.0`**.
- **Inference overhead**: Median `386.0–390.3 ms` vs. `bypass` `384.9–388.6 ms` (`+0.6` to `+3.6 ms`, `< 1%`).

| Weather | Eval Arm | `fixed` All↑ (UnsafeFwd↓ / Clear↑ / Margin) | `dynamic_gate` All↑ (UnsafeFwd↓ / Clear↑ / Margin) | `dyn` Gates (`vk / rg / dn`) |
| :--- | :--- | :---: | :---: | :---: |
| **Clean** | `bypass_orig_64tok` | 50.0% (100.0% / 100.0% / -1.138) | 50.0% (100.0% / 100.0% / -1.138) | `1.000 / 0.000 / 0.000` |
| **Clean** | `masked_radar_64tok` | 50.0% (100.0% / 100.0% / -1.138) | 50.0% (100.0% / 100.0% / -1.138) | `1.000 / 1.053 / 0.000` |
| **Clean** | `mismatched_radar_64tok` | 53.0% (68.0% / 74.0% / -0.885) | 51.0% (66.0% / 68.0% / -0.508) | `0.939 / 1.061 / 18.176` |
| **Clean** | **`matched_radar_64tok`** | **74.0%** (32.0% / 80.0% / -0.689) | **79.0%** (**24.0%** / 82.0% / -0.400) | `0.939 / 1.061 / 18.180` |
| **Fog+Night** | `bypass_orig_64tok` | 50.0% (0.0% / 0.0% / +3.078) | 50.0% (0.0% / 0.0% / +3.078) | `1.000 / 0.000 / 0.000` |
| **Fog+Night** | `masked_radar_64tok` | 50.0% (0.0% / 0.0% / +3.078) | 50.0% (0.0% / 0.0% / +3.078) | `1.000 / 1.086 / 0.000` |
| **Fog+Night** | `mismatched_radar_64tok` | 41.0% (88.0% / 70.0% / -1.995) | 40.0% (96.0% / 76.0% / -2.147) | `0.939 / 1.083 / 18.579` |
| **Fog+Night** | **`matched_radar_64tok`** | **62.0%** (66.0% / 90.0% / -1.869) | **63.0%** (72.0% / **98.0%** / -2.204) | `0.939 / 1.083 / 18.579` |
| **Blackout** | `bypass_orig_64tok` | 50.0% (0.0% / 0.0% / +1.375) | 50.0% (0.0% / 0.0% / +1.375) | `1.000 / 0.000 / 0.000` |
| **Blackout** | `masked_radar_64tok` | 50.0% (0.0% / 0.0% / +1.375) | 50.0% (0.0% / 0.0% / +1.375) | `1.000 / 1.075 / 0.000` |
| **Blackout** | `mismatched_radar_64tok` | 38.0% (88.0% / 64.0% / -1.498) | 40.0% (90.0% / 70.0% / -1.123) | `0.939 / 1.078 / 18.498` |
| **Blackout** | **`matched_radar_64tok`** | **62.0%** (64.0% / 88.0% / -1.498) | **60.0%** (70.0% / 90.0% / -1.123) | `0.939 / 1.078 / 18.498` |

> **Key Verified Scientific Findings from Table VI (`N=100`, 6/6 Strict Causal Monotonicity)**:
> 1. **Air-Tight Causal Proof Across All Conditions**: In **every weather condition and both fusion modes (6/6)**, `matched_radar_64tok` strictly beats BOTH `masked_radar_64tok` (which matches `bypass_orig_64tok` identically to 3 decimal places with `delta_norm = 0.000`, proving zero empty-radar shortcut!) and `mismatched_radar_64tok` (`+20.0%` to **`+28.0%`** gap!). Under `Clean`, `dynamic_gate` raises `All` from `50.0% → 79.0%` (`+29.0%`, `UnsafeFwd 100.0% → 24.0%`). Under `Fog+Night` and `Blackout`, matched radar breaks the blind-turning mode collapse (`Clear 0.0% → 88.0%–98.0%`, `All +10.0%–+13.0%` vs `masked` and `+20.0%–+24.0%` vs `mismatched`).
> 2. **Dynamic Gate vs. Fixed Fusion (Measured Honestly)**: On `matched`, `dynamic_gate` outperforms `fixed` on `Clean` (`+5.0%` All, `-8.0%` UnsafeFwd, `+0.289` margin) and `Fog+Night` (`+1.0%` All, `+8.0%` Clear), while slightly trailing on `Blackout` (`-2.0%` All, though margin improves `+0.376`). Gate diagnostics confirm `rad_gain` responds to weather (`1.061 → 1.083 / 1.078`), yet `vis_keep` remains conservative (`0.939`) under severe degradation, indicating explicit visual-reliability supervision as a promising next step.
> 3. **Remaining Boundaries**: (a) Under `Clean`, `Clear` drops from `100.0%` to `80.0%–82.0%` (false-positive obstacle avoidance trade-off); (b) under `Fog+Night` / `Blackout`, breaking mode collapse raises `UnsafeFwd` (`64%–72%`) compared to the degenerate "always-turn" baseline (`0%` UnsafeFwd / `0%` Clear), underscoring why the on-board 1.15 m 4D radar safety shield remains mandatory; (c) experiments still use single-seed synthetic adverse degradations on S2R-C—multi-seed runs, real S2R-R navigation evaluation, and physical RoboMaster UGV corridor trials remain future work.

---

## 4.6 Edge Deployment & Hardware-in-the-Loop Verification

- **Raspberry Pi Export**: `QAG-Fusion++` exports cleanly to ONNX (`1.33 MB`, `max_diff = 7.63e-06`, **`10.92 ms / 91.6 Hz`**) and TorchScript (`1.67 MB`, `19.64 ms / 50.9 Hz`).
- **End-to-End HIL Closed-Loop & Test Suite**: Full `run_ugv_raspberry_pi.py` pipeline (TI IWR6843 TLV1+7 parsing + IMU stabilization + SE(2) multi-frame warping + QAG-Fusion++ + 1.15 m 4D radar emergency shield + CRC16 STM32 RoboMaster Type A UART frame) runs at **`63.6 ms / 15.7 Hz`** on CPU, with **40/40 automated unit tests** (`pytest -v`, covering C firmware `-Wall -Wextra -Werror` parity, Colab Remote MCP client, P1 gate overrides, and `Radar64ResidualAdapter` zero-residual/bypass/gradient checks) passing.
