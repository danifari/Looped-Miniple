# Running Looped MiniPLE on Modal.com

This guide explains how to run the Track A **Looped MiniPLE (Middle-Cycle R=2)** pipeline on [Modal.com](https://modal.com) using [modal_app.py](../modal_app.py).

## What `modal_app.py` handles automatically

- **Exact pinned environment** matching `scripts/install.sh`: Linux x86_64, Python 3.12, `build-essential` (required by `torch.compile`/Triton), PyTorch `2.8.0` (CUDA 12.8), `datasets==5.0.1`, `liger-kernel==0.8.4`, and the pinned `flash-attn==2.8.3.post1` wheel. Evaluation runs in a layered image adding `requirements-eval.txt` (`lm_eval` pinned commit) without altering the training image.
- **Persistent Modal Volumes (v2)** auto-created on first run:
  - `miniple-data` (`/vol/data`): verified 3B corpus (`ultrafineweb_3b`) + Hugging Face dataset cache (`hf_cache`).
  - `miniple-runs` (`/vol/runs`): checkpoints (`latest.pt`, `mix_start.pt`, `stage1_end.pt`, `pilot_step_*.pt`, `final_l3_mix.pt`), `metrics.jsonl`, `train.log`, `status`, `environment.txt`, `hardware_segments.jsonl`, and evaluation JSONs.
  - `miniple-cache` (`/vol/cache`): per-GPU TorchInductor and Triton compile caches.
- **Fast local-SSD data staging**: copies the 6.02 GB corpus from the persistent Volume to `/tmp/ultrafineweb_3b` at container start so `MemmapTokenLoader` (`np.memmap`) reads from local NVMe instead of FUSE.
- **Preemption & 24h timeout resilience**:
  - Isolates `train.py` in its own session and translates Modal `SIGINT`/`SIGTERM` into a graceful `SIGTERM` handled by `train.py` (which finishes the current step, writes `latest.pt` atomically, logs an `interrupted` event, and exits cleanly with code `143`).
  - Commits `miniple-runs` immediately after every checkpoint write (`--save-interval 250` by default) and on shutdown.
  - Automatically resumes from `latest.pt` on Modal retry or manual re-launch; if preempted before the first `latest.pt` was written, archives prior partial logs (`metrics.preempted_*.jsonl`, `train.preempted_*.log`) and restarts cleanly from step 0. Skips already completed runs (`final_l3_mix.pt` / `pilot_step_<N>.pt`).

## GPU selection & scientific protocol notes

- **Compatible Modal GPUs** (FlashAttention-2 + native BF16 required): `L4` (24 GB), `A10G` (24 GB), `L40S` (48 GB, default), `A100-40GB`, `A100-80GB`, `H100`.
- **Unsupported**: `T4` (Turing `sm_75`, lacks FlashAttention-2 and native BF16).
- **Logical vs physical micro-batch**:
  - Logical batch geometry is always fixed at `20 x 4 x 2048 = 163,840` tokens/step (identical to the 3B assignment baseline).
  - On 24 GB GPUs (`A10G`, `L4`), keep the default `--physical-micro-batch 10` (10+10 logical batching; add `--core-checkpoint-mode core_pass0` if VRAM is tight).
  - On 48–80 GB GPUs (`L40S`, `A100-40GB`, `A100-80GB`, `H100`), you can pass `--physical-micro-batch 20` for higher throughput with identical gradients and data order.
- **Protocol disclosure (`docs/PROTOCOL.md`)**: Modal does not offer RTX 3090 GPUs. For Track A (equal 2,999,910,400 tokens, canonical SHA256 data parity, seed 1337), document the Modal GPU model and software provenance recorded in `hardware_segments.jsonl` and `environment.txt`. Do not use Modal timings for Track C wall-clock comparisons against the RTX 3090 reference.

## Step-by-step commands

### 1. Install and authenticate Modal locally

```bash
pip install modal
modal setup
```

*(Optional, recommended for Hugging Face benchmarks in `evaluate.py`)* create an HF token secret and expose its name via `MODAL_HF_SECRET`:

```bash
modal secret create hf-secret HF_TOKEN=hf_...
```

### 2. Verify environment, unit tests, and CUDA FlashAttention+Liger kernel

```bash
modal run modal_app.py --action smoke --gpu L40S
```

### 3. Download and SHA256-verify the 3B corpus (CPU-only, once)

```bash
modal run modal_app.py --action prepare-data
```

This runs on CPU (no GPU billing), downloads the 3 parts on local ephemeral disk, verifies all 7 files against `baselines/3b/data.sha256` and `train.py --validate-data-only`, and commits them to `miniple-data`.

### 4. Run a bounded pilot first

Always run a small pilot (e.g. 50–250 steps) before spending budget on the full 18,310-step 3B run:

```bash
modal run modal_app.py --action train \
  --gpu L40S \
  --run-name pilot_looped_50 \
  --physical-micro-batch 20 \
  --max-steps 50
```

Check peak VRAM, `tok/s`, loop diagnostics, and saved `pilot_step_50.pt`.

### 5. Launch the full 3B training run in background (`--detach --spawn`)

Use **both** `--detach` (keeps the Modal app alive after the local CLI exits) **and** `--spawn` (submits the remote task asynchronously and exits cleanly instead of holding an open `.remote()` RPC that closing the terminal would cancel):

```bash
modal run --detach modal_app.py --action train \
  --spawn \
  --gpu L40S \
  --run-name looped_miniple_3b_seed1337 \
  --physical-micro-batch 20 \
  --save-interval 250
```

If you prefer a 24 GB GPU closer to RTX 3090 VRAM:

```bash
modal run --detach modal_app.py --action train \
  --spawn \
  --gpu A10G \
  --run-name looped_miniple_3b_seed1337 \
  --physical-micro-batch 10 \
  --save-interval 250
```

Once it prints `Spawned train_looped in background: fc-...` and returns to your shell prompt, you can safely close the terminal or turn off your computer. Monitor logs anytime via the Modal web dashboard or `modal app logs looped-miniple`.

If a run stops at Modal's 24h limit or after retries are exhausted, re-running the **exact same command** automatically resumes from `latest.pt`.

### 6. Evaluate frozen validation loss (R=2 & R=1 ablation) and benchmarks

```bash
MODAL_HF_SECRET=hf-secret modal run --detach modal_app.py --action eval \
  --spawn \
  --gpu L40S \
  --run-name looped_miniple_3b_seed1337 \
  --loss-batch-size 20 \
  --eval-batch-size 16
```

*(Omit `MODAL_HF_SECRET=hf-secret` if you did not create a secret. Pass `--benchmark-limit 2` only for a quick pilot check; omit it for reported scores.)*

Optional sample generation from the saved checkpoint:

```bash
modal run modal_app.py --action generate \
  --gpu L40S \
  --run-name looped_miniple_3b_seed1337 \
  --prompt "The most important discovery was"
```

### 7. Download artifacts locally and plot curves

```bash
modal volume get miniple-runs looped_miniple_3b_seed1337 ./runs/looped_miniple_3b_seed1337
python loss_plots.py runs/looped_miniple_3b_seed1337
```

Keep `runs/` excluded from Git (already configured in `.gitignore`).
