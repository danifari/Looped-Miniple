#!/usr/bin/env bash
# Track A Looped MiniPLE (Middle-Cycle R=2) launcher with Section 5 recommended defaults.
# Supports full 3B runs or bounded pilots via STAGE1_TOKENS / DECAY_TOKENS / MIX_START_TOKENS.
# Pass --resume PATH to continue a checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"
out_dir="${OUT_DIR:-runs/looped_miniple_3b}"
data_dir="${DATA_DIR:-data/ultrafineweb_3b}"
gpu_id="${GPU_ID:-0}"
stage1_tokens="${STAGE1_TOKENS:-2100000000}"
decay_tokens="${DECAY_TOKENS:-900000000}"
mix_start_tokens="${MIX_START_TOKENS:-1500000000}"
# Default warmup: 450 steps (~2.46% of 18,310 steps) per Looped MiniPLE spec Section 5.
warmup_tokens="${WARMUP_TOKENS:-73728000}"
lr="${LR:-6e-4}"
muon_lr="${MUON_LR:-6e-4}"
grad_clip="${GRAD_CLIP:-1.0}"
physical_micro_batch="${PHYSICAL_MICRO_BATCH:-10}"
core_checkpoint_mode="${CORE_CHECKPOINT_MODE:-none}"
anchor_init_alpha="${ANCHOR_INIT_ALPHA:-0.1}"
core_post_norm_init="${CORE_POST_NORM_INIT:-0.15}"
diag_interval="${DIAG_INTERVAL:-250}"
max_steps="${MAX_STEPS:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export PYTHONUNBUFFERED=1

mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || { echo "A job already owns $out_dir" >&2; exit 1; }
resume=0
if (( $# > 0 )); then
  if (( $# == 2 )) && [[ "$1" == --resume ]]; then
    resume=1
    [[ -f "$2" ]] || { echo "Checkpoint not found: $2" >&2; exit 1; }
  elif (( $# == 1 )) && [[ "$1" == --resume=* ]]; then
    resume=1
    [[ -f "${1#--resume=}" ]] || { echo "Checkpoint not found: ${1#--resume=}" >&2; exit 1; }
  else
    echo "Usage: GPU_ID=0 OUT_DIR=runs/looped_miniple_3b bash scripts/train_looped.sh [--resume CHECKPOINT]" >&2
    exit 2
  fi
fi
if (( ! resume )) && [[ -e "$out_dir/metrics.jsonl" || -e "$out_dir/latest.pt" ]]; then
  echo "Output directory already contains training. Use OUT_DIR for a fresh run or --resume PATH." >&2
  exit 1
fi
trap 'code=$?; if (( code != 0 )); then printf "failed (exit %s)\n" "$code" >"$out_dir/status"; fi' EXIT

for reference in baselines/validation/val_l2.bin baselines/validation/tokenizer.json; do
  [[ -f "$reference" ]] || { echo "Missing frozen course reference: $reference" >&2; exit 1; }
done
if [[ ! -f "$data_dir/metadata.json" ]]; then
  printf '%s\n' preparing_data >"$out_dir/status"
  prepare_args=(--out-dir "$data_dir"
    --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens"
    --mix-start-tokens "$mix_start_tokens" --val-tokens 5000000
    --validation-reference baselines/validation/val_l2.bin
    --tokenizer-json baselines/validation/tokenizer.json)
  "$python_bin" -u prepare_data.py "${prepare_args[@]}" \
    2>&1 | tee -a "$out_dir/prepare.log"
fi
printf '%s\n' validating_data >"$out_dir/status"
CUDA_VISIBLE_DEVICES="" "$python_bin" -u train.py --data-dir "$data_dir" --validate-data-only \
  2>&1 | tee -a "$out_dir/prepare.log"
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_id" --query-gpu=uuid --format=csv,noheader)"
printf '%s\n' waiting_for_gpu >"$out_dir/status"
while [[ -n "$(nvidia-smi -i "$gpu_id" --query-compute-apps=pid --format=csv,noheader)" ]]; do
  echo "$(date -Is) Waiting for GPU $gpu_id" >>"$out_dir/job.log"
  sleep 60
done
printf '%s\n' training >"$out_dir/status"
extra_args=()
if [[ -n "$max_steps" ]]; then
  extra_args+=(--max-steps "$max_steps")
fi
"$python_bin" -u train.py --data-dir "$data_dir" --out-dir "$out_dir" \
  --stage1-tokens "$stage1_tokens" --decay-tokens "$decay_tokens" \
  --mix-start-tokens "$mix_start_tokens" \
  --micro-batch 20 --physical-micro-batch "$physical_micro_batch" --grad-accum 4 --seq-len 2048 \
  --lr "$lr" --muon-lr "$muon_lr" --warmup-tokens "$warmup_tokens" \
  --grad-clip "$grad_clip" \
  --prelude-layers 2 --core-layers 12 --tail-layers 4 --num-loops 2 \
  --anchor-init-alpha "$anchor_init_alpha" --core-post-norm-init "$core_post_norm_init" \
  --core-checkpoint-mode "$core_checkpoint_mode" \
  --attn flash --loss-backend liger --dtype bf16 \
  --sampled-softmax pr360 --full-softmax-at-decay \
  --compile --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 --diag-interval "$diag_interval" \
  --eval-interval 250 --eval-sequences 128 --eval-loop-ablation \
  --save-interval 1000 --seed 1337 \
  "${extra_args[@]}" "$@" 2>&1 | tee -a "$out_dir/train.log"
printf '%s\n' complete >"$out_dir/status"
