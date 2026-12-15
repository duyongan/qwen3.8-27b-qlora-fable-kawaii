#!/usr/bin/env bash
# 8x A800 / 24K GRPO launcher (based on the 8-card 24K SFT adapter).
#
# Usage:
#   ./src/run_grpo_8gpu.sh smoke      # Stage 0: ~8 prompts, 1 step
#   ./src/run_grpo_8gpu.sh stage1     # 50 prompts, 7 steps
#   ./src/run_grpo_8gpu.sh stage2     # 200 prompts, 25 steps (1 epoch)
#   ./src/run_grpo_8gpu.sh stage2_3ep # 200 prompts, 75 steps (3 epochs)
#   HAVE=1 MAX_PROMPTS=100 MAX_STEPS=13 ./src/run_grpo_8gpu.sh custom
#
# Optional env file: configs/train_grpo_8gpu_24k.env
# Copy configs/train_grpo_8gpu_24k.env.example and edit the paths first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_FILE="${ENV_FILE:-$REPO_ROOT/configs/train_grpo_8gpu_24k.env}"
if [[ -f "$ENV_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ENV_FILE"
fi

MODE="${1:-smoke}"
if [[ $# -gt 0 ]]; then shift; fi

MODEL="${MODEL:-/path/to/Qwen3.8-27B}"
SFT_ADAPTER="${SFT_ADAPTER:-/path/to/outputs/qwen38-8gpu-full-24k-3ep/final_adapter}"
DATA="${DATA:-/path/to/rl_grpo_prompts_os1700_sd300.json}"
OUTPUT="${OUTPUT:-$REPO_ROOT/outputs/qwen38-grpo-8gpu-24k}"
NPROC="${NPROC:-8}"
G="${G:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-12288}"
MAX_TURNS="${MAX_TURNS:-6}"
KL_BETA="${KL_BETA:-0.02}"
EPOCHS="${EPOCHS:-1}"
TRAIN="$SCRIPT_DIR/train_grpo_8gpu_24k.py"

if [[ ! -f "$TRAIN" ]]; then
  echo "missing training script: $TRAIN" >&2
  exit 2
fi
if [[ "$MODEL" == /path/to/* || "$SFT_ADAPTER" == /path/to/* || "$DATA" == /path/to/* ]]; then
  echo "edit configs/train_grpo_8gpu_24k.env or export MODEL/SFT_ADAPTER/DATA first" >&2
  exit 2
fi
if [[ ! -f "$DATA" ]]; then
  echo "data not found: $DATA" >&2
  echo "build it with src/build_grpo_prompts.py (or use rl_grpo_pilot75.json for smoke)" >&2
  exit 2
fi

# The GRPO plan explicitly starts from the 8-card 24K SFT adapter, not the
# 6-card 16K adapter. If this path is the 6-card one, stop and fix it.
if [[ "$SFT_ADAPTER" == *"6gpu"* || "$SFT_ADAPTER" == *"16k-bucket-25pct"* ]]; then
  echo "SFT_ADAPTER looks like the 6-card 16K adapter: $SFT_ADAPTER" >&2
  echo "GRPO must start from the 8-card 24K SFT adapter." >&2
  exit 2
fi

if [[ -n "${BLENDER_BIN:-}" ]]; then
  export RL_BLENDER_BIN="$BLENDER_BIN"
fi

COMMON=(
  --model "$MODEL"
  --adapter "$SFT_ADAPTER"
  --ref-adapter "$SFT_ADAPTER"
  --data "$DATA"
  --G "$G"
  --prompts-per-step 1
  --max-new-tokens "$MAX_NEW_TOKENS"
  --max-context-tokens 24576
  --max-seq-len 24576
  --max-turns "$MAX_TURNS"
  --epochs "$EPOCHS"
  --max-tool-output-chars 4000
  --tool-mode norender
  --final-mode norender
  --kl-beta "$KL_BETA"
  --lr 1e-6
  --save-steps 5
)

run_torch() {
  cd "$SCRIPT_DIR"
  torchrun --standalone --nnodes=1 --nproc_per_node="$NPROC" "$TRAIN" "$@"
}

case "$MODE" in
  smoke)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-smoke" \
      --max-prompts 12 \
      --max-steps 1
    ;;
  stage1)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-stage1" \
      --max-prompts 50 \
      --max-steps 7
    ;;
  stage2)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-stage2" \
      --max-prompts 200 \
      --max-steps 25
    ;;
  stage2_3ep)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-stage2-3ep" \
      --max-prompts 200 \
      --epochs 3 \
      --max-steps 75
    ;;
  custom)
    run_torch "${COMMON[@]}" \
      --output "${OUTPUT}-custom" \
      --max-prompts "${MAX_PROMPTS:-200}" \
      --max-steps "${MAX_STEPS:-25}"
    ;;
  *)
    echo "usage: $0 {smoke|stage1|stage2|stage2_3ep|custom}" >&2
    exit 2
    ;;
esac
