#!/usr/bin/env bash
# 8x A800 / 24K / full-data SFT launcher.
#
# Usage:
#   ./src/run_train_8gpu.sh smoke
#   ./src/run_train_8gpu.sh full
#   ./src/run_train_8gpu.sh fallback20k
#   ./src/run_train_8gpu.sh resume /path/to/checkpoint-200
#
# Optional env file: configs/train_8gpu_24k.env
# Copy configs/train_8gpu_24k.env.example and edit the paths first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_ROOT/configs/train_8gpu_24k.env}"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

MODE="${1:-full}"
if [[ $# -gt 0 ]]; then shift; fi

MODEL="${MODEL:-/path/to/Qwen3.8-27B}"
DATA="${DATA:-/path/to/prepared_qwen38_sft_24k.jsonl}"
MANIFEST="${MANIFEST:-${DATA%.jsonl}.manifest.json}"
OUTPUT="${OUTPUT:-$REPO_ROOT/outputs/qwen38-8gpu-24k}"
NPROC="${NPROC:-8}"
SD_SOURCE_PREFIX="${SD_SOURCE_PREFIX:-自蒸馏通过jsonl/}"
TRAIN="$SCRIPT_DIR/train_sft_qwen38_8gpu.py"

if [[ ! -f "$TRAIN" ]]; then
  echo "missing training script: $TRAIN" >&2
  exit 2
fi
if [[ "$MODEL" == /path/to/* || "$DATA" == /path/to/* ]]; then
  echo "edit configs/train_8gpu_24k.env or export MODEL/DATA/MANIFEST first" >&2
  exit 2
fi

COMMON=(
  --model "$MODEL"
  --data "$DATA"
  --manifest "$MANIFEST"
  --max-token-length 24576
  --per-device-batch 1
  --grad-accum 4
  --lr 1e-4
  --warmup-ratio 0.03
  --weight-decay 0.01
  --max-grad-norm 1.0
  --eval-ratio 0.10
  --eval-steps 200
  --eval-subset-size 256
  --save-steps 200
  --save-total-limit 2
  --train-sampling-strategy group_by_length
  --length-megabatch-size 1200
  --sd-source-prefix "$SD_SOURCE_PREFIX"
  --lora-r 16
  --lora-alpha 32
  --lora-dropout 0.05
  --expected-world-size "$NPROC"
)

run_torch() {
  torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" "$TRAIN" "$@"
}

case "$MODE" in
  smoke)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-smoke24k" \
      --epochs 1 \
      --max-train-examples 32 \
      --max-eval-examples 16 \
      --sort-by-length \
      --max-steps 20 \
      --save-steps 10 \
      --eval-steps 0 \
      --skip-final-eval
    ;;
  full)
    run_torch "${COMMON[@]}" \
      --output "$OUTPUT" \
      --epochs 3
    ;;
  fallback20k)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-20k-ga2" \
      --epochs 3 \
      --max-token-length 20480 \
      --grad-accum 2
    ;;
  resume)
    CKPT="${1:-}"
    if [[ -z "$CKPT" ]]; then
      echo "usage: $0 resume /path/to/checkpoint-N" >&2
      exit 2
    fi
    run_torch "${COMMON[@]}" \
      --output "$OUTPUT" \
      --epochs 3 \
      --resume-from-checkpoint "$CKPT"
    ;;
  *)
    echo "usage: $0 {smoke|full|fallback20k|resume <checkpoint>}" >&2
    exit 2
    ;;
esac
