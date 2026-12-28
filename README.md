# Looped MiniPLE

**Weight-Shared Middle-Cycle Recurrence for Data-Efficient Language Modeling (MiniPLE Challenge — Track A)**

*Daniele Farinola · Francesco Galassi · Beatrice Macchi — Sapienza University of Rome (A.Y. 2026/2027)*

Looped MiniPLE decouples computational depth from unique parameter count by looping the central 12 Transformer blocks of the 146.5M-parameter MiniPLE architecture twice (`R = 2`, 30 effective layers) with full Backpropagation Through Time (Full BPTT), per-loop **Sandwich RMSNorm**, and anti-shock **Anchor Injection**. Trained from scratch on the exact canonical **2,999,910,400-token** budget (`seed = 1337`) with only **+48,000 unique parameters (+0.033%)** over the assignment 3B baseline, Looped MiniPLE reduces frozen full-vocabulary validation cross-entropy from **3.0082** to **2.9678 nats** (**−0.0404 nats**; perplexity **19.45 vs. 20.25**), closing **19.4%** of the entire 3B → 50B CE gap (**21.0%** of the perplexity gap) at zero additional training tokens.

> **Scope & parity notice:** All equal-token comparisons use the supplied assignment 3B control ([`baselines/3b/`](baselines/3b/)) verified against the canonical four-stream SHA256 manifest, frozen `val_l2.bin`, frozen 32,768-token vocabulary, and `seed = 1337`. Results reflect a single-seed development-set run executed on Modal cloud GPUs (L4 + L40S).

---

## Highlights

| Configuration | Unique Params | Active Params / Fwd | Effective Layers | Predicted Tokens | Frozen Val CE ↓ | Perplexity ↓ | Δ vs. 3B |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Assignment Baseline 3B** (supplied) | 146,496,016 | 146,496,016 (1.00×) | 18 | 2,999,910,400 | 3.008244 | 20.2518 | — |
| **Looped MiniPLE `R = 2`** (trained) | 146,544,016 | 204,553,456 (1.40×) | 30 | 2,999,910,400 | **2.967827** | **19.4496** | **−0.0404 nats (−3.96% PPL)** |
| **Looped MiniPLE `R = 1`** (loop off) | 146,544,016 | 146,511,376 (1.00×) | 18 | 2,999,910,400 | 3.798008 | 44.6122 | +0.7898 nats (+0.8302 vs. `R=2`) |
| *Baseline 50B (descriptive reference)* | *146,496,016* | *146,496,016 (1.00×)* | *18* | *49,999,872,000* | *2.799718* | *16.4400* | *−0.2085 nats (16.7× tokens)* |

- **Consistent win with no overfitting:** Beats Baseline 3B at all 74 scheduled validation points; final training-loss gain (`2.6709` vs. `2.7115`, `−0.0406` nats) matches frozen validation gain (`−0.0404` nats).
- **Early target crossing (−8.5% tokens):** Crosses Baseline 3B's final CE (`3.008244`) at scheduled step **16,750** (`2.744B` tokens, CE `3.0055`, PPL `20.20`; preceding scheduled checkpoint: step `16,500`, `2.703B` tokens, CE `3.0138`). 
- **Zero-shot test-time scaling sweet spot at `R = 3`:** Running one extra Core pass at inference with zero retraining (`42` effective layers) improves all four zero-shot benchmarks over `R = 2`, reaching **34.79%** on HellaSwag (`z = +3.28`, closing **33.1%** of the 3B → 50B gap) and **40.63%** Micro Avg (`z = +2.35`).

---

## Architecture

<p align="center">
  <img src="presentation/figures/looped_architecture.svg" alt="Looped MiniPLE Macro-Architecture and Core Block Details" width="100%">
</p>
<p align="center">
  <em><strong>Figure 1.</strong> Left (A): Unrolled Middle-Cycle Looped MiniPLE (<code>R = 2</code>, 30 effective layers). Right (B): Internal structure of a shared Core block (layers 2–13) with per-loop Sandwich RMSNorm and scaled Gaussian residual initialization. Vector PDF: <a href="presentation/figures/Looped%20diagram.pdf"><code>presentation/figures/Looped diagram.pdf</code></a>.</em>
</p>

Starting from the 18-block MiniPLE architecture (`d_model = 640`, `d_ff = 3072`, GQA `8Q/2KV`, `d_head = 64`, `ple_dim = 64`, attention pattern `GGLLLGLLLGLLLGLLLG`, tied embeddings), we introduce four targeted changes in [`model.py`](model.py):

1. **Middle-Cycle Topology (`2 + 12×R + 4`):**
   - **Prelude (Blocks 0–1, `GG`):** Two non-recurrent global NoPE layers building the contextual anchor state `e`.
   - **Recurrent Core (Blocks 2–13, `(LLLG)×3`):** Twelve unique blocks traversed `R = 2` times with shared Attention, ReLU² MLP, and PLE weights (preserving the baseline 3:1 local/global rhythm: `GG | (LLLG)×7`, 9 global + 21 local layers, 30 KV-cache slots).
   - **Tail (Blocks 14–17, `LLLG`):** Four non-recurrent readout layers preceding the final RMSNorm and tied LM head.
2. **Anti-Shock Anchor Injection (`+1,920` params):** Between recurrent passes (`r > 0`), the Core output `s` is fused with the Prelude anchor `e` in FP32 via `h = RMSNorm_s(s) + α ⊙ RMSNorm_e(e)`, with `α ∈ ℝ^640` initialized to `0.1`.
3. **Per-Loop Sandwich RMSNorm & Scaled Init (`+46,080` params):** Core blocks add Post-RMSNorm after Attention and MLP with separate iteration-specific scale vectors `γ^(0), γ^(1)` (`core_post_norm_init = 0.15`), replacing zero-init on `out_proj` and `fc2` with scaled Gaussian init `σ = 0.02 / √(2 · L_eff)`. For zero-shot inference extrapolation (`R > 2`), extra passes reuse the last trained loop scales `r_eff = min(r, num_loops − 1)`.
4. **Full BPTT (Fixed `R = 2`):** Gradients flow through both unrolled Core iterations without truncation, allowing Pass 1 to specialize for Pass 2 refinement.

### Parameter & Effective Depth Inventory

| Mode | Unique / Trainable / Deployed Params | Active Params / Forward | Effective Layers (`L_eff`) | Global / Local Layers | KV-Cache Slots |
|---|---:|---:|---:|---:|---:|
| Baseline 3B | 146,496,016 | 146,496,016 (1.00×) | 18 | 6 / 12 | 18 |
| Looped `R = 1` (ablation) | 146,544,016 | 146,511,376 (1.00×) | 18 | 6 / 12 | 18 |
| Looped `R = 2` (trained) | 146,544,016 | 204,553,456 (1.40×) | 30 | 9 / 21 | 30 |
| Looped `R = 3` (zero-shot) | 146,544,016 | 262,593,616 (1.79×) | 42 | 12 / 30 | 42 |
| Looped `R = 4` (zero-shot) | 146,544,016 | 320,633,776 (2.19×) | 54 | 15 / 39 | 54 |

*(Comparable-size band: `131,846,415–161,145,617` unique parameters; Looped MiniPLE adds `+48,000` parameters = `+0.033%`.)*

---

## Training & Validation Loss Curves

<table>
  <tr>
    <td width="50%" align="center">
      <img src="presentation/figures/training_loss.png" alt="Training Loss Curve: Looped MiniPLE R=2 vs Baseline 3B" width="100%">
      <br><em><strong>(a) Training CE Loss</strong> (sampled softmax <code>P=10,240 → 14,336</code> before 2.1B; full vocabulary <code>V=32,768</code> during cooldown).</em>
    </td>
    <td width="50%" align="center">
      <img src="presentation/figures/validation_loss.png" alt="Frozen Validation Loss Curve: Looped MiniPLE R=2 vs Baseline 3B" width="100%">
      <br><em><strong>(b) Frozen Validation CE Loss</strong> (always full-vocabulary next-token CE on the first <code>128 × 2048 = 262,144</code> targets of <code>val_l2.bin</code>).</em>
    </td>
  </tr>
</table>

- **No overfitting:** Final training CE is lower than validation CE (`2.6709` vs. `2.9678`) because cooldown mixes 50% L2 / 25% QA / 25% style while validation stays 100% L2 web text; the relative advantage over Baseline 3B is virtually identical on train (`−0.0406` nats) and frozen validation (`−0.0404` nats).
- **Monotonic advantage:** Looped MiniPLE stays below Baseline 3B across all 74 scheduled validations (`−0.020` nats at 1k steps, `−0.029` at 5k, `−0.040` at 9k, and `−0.0404` at 18,310 steps).

---

## Zero-Shot Benchmarks & Test-Time Scaling (`R = 2, 3, 4`)

All models are evaluated zero-shot with [`scripts/evaluate.py`](scripts/evaluate.py) across the complete **15,428-example** pinned suite (`limit = null`, `truncated_requests = 0`). For `R = 3` and `R = 4`, the **exact same frozen `R = 2` checkpoint** is evaluated with `--num-loops-override` and zero retraining. Statistical significance vs. Baseline 3B uses the conservative two-sample independent `z`-score `z = (p_Looped − p_3B) / sqrt(SE_Looped² + SE_3B²)`, where `|z| ≥ 1.96` corresponds to `p < 0.05`.

### Official Protocol Metrics

| Model | `L_eff` | HellaSwag (`acc_norm`, N=10,042) | PIQA (`acc`, N=1,838) | ARC-Easy (`acc`, N=2,376) | ARC-Challenge (`acc_norm`, N=1,172) | Macro Avg (4 tasks) | Micro Avg (N=15,428) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline 3B** (supplied) | 18 | 32.60 ± 0.47 | **64.85 ± 1.11** | **54.63 ± 1.02** | 26.37 ± 1.29 | 44.61% | 39.36 ± 0.38 |
| **Looped `R = 2`** (trained) | 30 | 34.25 ± 0.47 (`z=+2.47`) | 63.55 ± 1.12 (`z=−0.83`) | 53.32 ± 1.02 (`z=−0.90`) | 26.45 ± 1.29 (`z=+0.05`) | 44.39% | 40.08 ± 0.38 (`z=+1.33`) |
| **Looped `R = 3`** (zero-shot) | 42 | **34.79 ± 0.48** (`z=+3.28`) | 64.25 ± 1.12 (`z=−0.38`) | 53.66 ± 1.02 (`z=−0.67`) | **27.22 ± 1.30** (`z=+0.47`) | **44.98%** | **40.63 ± 0.38** (`z=+2.35`) |
| **Looped `R = 4`** (zero-shot) | 54 | 34.34 ± 0.47 (`z=+2.60`) | 63.98 ± 1.12 (`z=−0.55`) | 52.61 ± 1.02 (`z=−1.40`) | 26.88 ± 1.30 (`z=+0.28`) | 44.45% | 40.12 ± 0.38 (`z=+1.39`) |
| *Baseline 50B (descriptive)* | *18* | *39.23 ± 0.49* | *67.95 ± 1.09* | *58.38 ± 1.01* | *27.65 ± 1.31* | *48.30%* | *44.72 ± 0.39* |

- **HellaSwag (highest power, `N = 10,042`):** Statistically significant gain at `R = 2` (`+1.64 pp`, `z = +2.47`, `p = 0.014`) and highly significant peak at `R = 3` (`+2.19 pp`, `z = +3.28`, `p = 0.001`), closing **33.1%** of the 3B → 50B gap.
- **Smaller tasks (PIQA, ARC-Easy, ARC-Challenge):** Wide standard errors (`±1.02–1.30%`) keep all `R = 2, 3` differences within `|z| < 1` (`|z| ≤ 1.40` at `R = 4`).
- **Sweet spot at `R = 3`:** Extending inference from `R = 2 → 3` (`42` effective layers) improves **all four** protocol benchmarks simultaneously (`+0.55`, `+0.71`, `+0.34`, `+0.77 pp`), whereas `R = 4` (`54` layers) declines across every task due to representation drift beyond training depth.

<details>
<summary><strong>Complementary Raw (<code>acc</code>) and Length-Normalized (<code>acc_norm</code>) Accuracies</strong> (click to expand)</summary>

| Model | HellaSwag `acc` (raw) | PIQA `acc_norm` | ARC-Easy `acc_norm` | ARC-Challenge `acc` (raw) | Macro All `acc` | Macro All `acc_norm` |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 3B | 29.47 ± 0.45 | 62.84 ± 1.13 | 47.60 ± 1.02 | 21.42 ± 1.20 | 42.59% | 42.35% |
| Looped `R = 2` | **30.48 ± 0.46** | 63.06 ± 1.13 | 48.11 ± 1.03 | 23.29 ± 1.24 | 42.66% | 42.97% (+0.61 pp) |
| Looped `R = 3` | 30.45 ± 0.46 | 62.79 ± 1.13 | **48.65 ± 1.03** | **23.89 ± 1.25** | **43.07%** | **43.36%** (+1.01 pp) |
| Looped `R = 4` | 30.21 ± 0.46 | **63.38 ± 1.12** | 47.98 ± 1.03 | 23.29 ± 1.24 | 42.53% | 43.14% (+0.79 pp) |
| *Baseline 50B (descr.)* | *32.93 ± 0.47* | *66.87 ± 1.10* | *52.10 ± 1.03* | *26.02 ± 1.28* | *46.32%* | *46.46%* |

Under uniform length normalization (`acc_norm`), Looped `R = 2` beats Baseline 3B on **4/4 tasks** (`+0.61 pp` macro) and `R = 3` reaches `+1.01 pp` macro, showing that unnormalized PIQA/ARC-Easy fluctuations reflect length-calibration sensitivity and sampling variance rather than capability loss.

</details>

---

## Ablation & Hidden-State Geometry

Disabling the recurrent pass at inference on the final checkpoint (`R = 2 → R = 1`, `18` effective layers) confirms that the trained model strongly depends on the second Core iteration:

- **Validation collapse (`R = 1`):** Frozen L2 CE degrades from **`2.9678`** to **`3.7980`** (**`+0.8302` nats**), more than doubling perplexity from **`19.45`** to **`44.61`** (**`+129.4%`**). This reliance intensifies over training (`+0.5464` nats at step 1,000 → `+0.8302` at step 18,310).
- **Hidden-state geometry (`final_looped_model/validation.json`):**
  - Cosine similarity between Pass 1 and Pass 2 Core outputs: **`cos(s₁, s₂) = 0.8518`** (`≈ 31.6°` rotation — active latent refinement, neither trivial identity nor destructive overwrite).
  - Norm ratio: **`‖s₂‖ / ‖s₁‖ = 0.6852`** (`s₁` RMS `8.44` → `s₂` RMS `5.78` — strictly contractive and stable under `R = 3, 4` extrapolation).
  - Learned anchor gate: `α` decays from `0.10` initialization to `mean = 0.0037` (`std = 0.0300`, `max |α| = 0.0852`), identifying anchor injection as a promising area for future work.

*(Note: Inference-time `R = 1` establishes loop necessity for the trained model; cleanly isolating recurrent depth from Core Sandwich RMSNorm/scaled initialization requires a matched from-scratch `R = 1` normalization control in future work.)*

---

## Training Progression & Compute Cost (Modal)

Training scaled incrementally across three resumed segments on Modal GPUs while keeping logical batch size (`20 × 4 × 2048 = 163,840` tokens/step) and source order bit-for-bit identical to Baseline 3B:

| Segment | GPU | Physical Micro-Batch | Steps / Tokens | Peak VRAM | Wall Time | GPU Cost | Total Cost |
|---|---|---:|---|---:|---:|---:|---:|
| Seg 1 · Pilot 1k | 1× NVIDIA L4 (24 GB) | 10 (`2×10` logical) | `0 → 1,000` (0.16B) | 19.24 GiB | 1h 51m | \$1.37 | \$2.25 |
| Seg 2 · Pilot 3k | 1× NVIDIA L40S (48 GB) | 20 | `1,000 → 3,000` (0.49B) | 32.74 GiB | 1h 03m | \$2.08 | \$2.58 |
| Seg 3 · Full 3B | 1× NVIDIA L40S (48 GB) | 20 | `3,000 → 18,310` (3.00B) | 32.74 GiB | 7h 38m | \$15.20 | \$18.83 |
| **Total Actual (`R = 2`)** | **L4 + L40S** | — | **18,310 (3.00B)** | **32.74 GiB** | **10h 32m** | **\$18.66** | **\$23.66** |

*(Modal rates: L4 \$0.74/h, L40S \$1.99/h, plus +\$0.47/h host CPU/RAM. Prior to this parity run, an initial 1k-step L4 pilot with `muon_lr = 6e-4, warmup = 73.7M` was discarded and aligned to exact baseline parity `muon_lr = 8e-4, warmup = 10M` in commit `ad0e0a5`.)*

---

## Reproducibility & Quick Start

### 1. Environment, Verification & Data Setup
```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
bash scripts/install.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python scripts/download_data.py
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

### 2. Train Looped MiniPLE (`R = 2`, Exact 3B Baseline Parity)
```bash
# Single GPU (e.g., 24 GB GPU using logical micro-batching 2x10=20)
GPU_ID=0 OUT_DIR=runs/looped_miniple_3b \
  MUON_LR=8e-4 WARMUP_TOKENS=10000000 PHYSICAL_MICRO_BATCH=10 \
  bash scripts/train_looped.sh
```
For Modal cloud training and resumption, see [`modal_app.py`](modal_app.py) and [`docs/MODAL.md`](docs/MODAL.md).

### 3. Evaluate Frozen Validation CE & Zero-Shot Benchmarks (`R = 1, 2, 3, 4`)
```bash
# Frozen validation CE + hidden-state loop diagnostics (R=2 and R=1 ablation)
python scripts/evaluate_loss.py --checkpoint final_looped_model/final_looped_model.pt \
  --batch-size 20 --loop-diagnostics --out runs/validation_r2.json

python scripts/evaluate_loss.py --checkpoint final_looped_model/final_looped_model.pt \
  --batch-size 20 --num-loops-override 1 --out runs/validation_r1.json

# Full zero-shot benchmark suite (R=2 trained, R=3 and R=4 test-time scaling)
python scripts/evaluate.py --checkpoint final_looped_model/final_looped_model.pt \
  --data-dir baselines/validation --out runs/evaluation_r2.json

python scripts/evaluate.py --checkpoint final_looped_model/final_looped_model.pt \
  --data-dir baselines/validation --num-loops-override 3 --out runs/evaluation_r3.json

python scripts/evaluate.py --checkpoint final_looped_model/final_looped_model.pt \
  --data-dir baselines/validation --num-loops-override 4 --out runs/evaluation_r4.json
```

### Verified Artifact Hashes & Logs
- **Final Looped checkpoint (`final_looped_model.pt`, excluded from Git):** SHA256 `505427ed12083fce55b4c7d0a1809c685775177500f5938fa349580e60811b22`
- **Supplied Baseline 3B checkpoint:** SHA256 `c548e59d86edd069cdfb2e1a7d30740590106d27a99b0970d33f93fef440905a`
- **Frozen validation (`baselines/validation/val_l2.bin`):** SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8`
- **Frozen tokenizer (`baselines/validation/tokenizer.json`):** SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272`
- **Canonical 3B training data fingerprint:** `4a82930e7bf492ed1b3e01e7d20327c010858821fb4c4404cf19296fda34f16c`
- **Raw run logs & evaluations:** [`final_looped_model/`](final_looped_model/) (`metrics.jsonl`, `validation.json`, `validation_r1.json`, `evaluation.json`, `hardware_segments.jsonl`, `environment.txt`) and [`ablations_logs/`](ablations_logs/) (`evaluation.json`, `evaluation_r3.json`, `evaluation_r4.json`).

---

## Repository Structure

```text
model.py                       Middle-Cycle Looped MiniPLE, AnchorInjection, Sandwich RMSNorm
train.py                       Full BPTT trainer with logical micro-batching & loop diagnostics
modal_app.py                   Modal cloud orchestration (L4/L40S staging, resume, eval)
scripts/train_looped.sh        Looped MiniPLE training launcher
scripts/evaluate_loss.py       Frozen validation CE evaluator (--num-loops-override, --loop-diagnostics)
scripts/evaluate.py            Zero-shot benchmark harness (--num-loops-override)
tests/test_looped_miniple.py   Unit tests for causality, BPTT gradients, logical batching & KV cache
final_looped_model/            Full 3B training logs, validation/ablation JSONs, environment & hardware logs
ablations_logs/                Zero-shot benchmark JSONs for R=2, R=3, and R=4
presentation/                  Slides PDF and figures (architecture SVG/PDF, training & validation loss PNGs)
baselines/                     Immutable assignment 3B/50B baselines and frozen validation/tokenizer references
docs/                          Challenge protocol, track briefs, setup, Modal guide, and deliverables
```

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md), [`docs/TRACKS.md`](docs/TRACKS.md), [`docs/BASELINE.md`](docs/BASELINE.md), and [`presentation/Looped MiniPle Presentation.pdf`](presentation/Looped%20MiniPle%20Presentation.pdf) for full background and challenge specifications.
