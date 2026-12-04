#!/usr/bin/env bash
# Convert Qwen/Qwen4-35B-A3B BF16 -> EXL3 (MUL1) using exllamav3 dev branch inside exl3-dev container.
#
# Required env:
#   GPU         CUDA device index or UUID (e.g. GPU=0)
#   IN_DIR      BF16 source dir (Qwen/Qwen4-35B-A3B)
#   EXL3_DIR    exllamav3 dev checkout
#
# Optional env:
#   RECIPE      recipe name or path (default: qwen4-35b-a3b-exl3-5.75-d7.yaml;
#               alternatives: 4.75-d6, 5.00-d6, 5.50-d6, 5.75-d6, 5.75-d7)
#   OUT_DIR     EXL3 output dir (default: ${IN_DIR}-exl3-<tag>)
#   WORK_DIR    checkpoint/work dir (default: $PWD/work-<tag>)
#   IMAGE       docker image (default: exl3-dev:2026.11)
#   MTP_BITS    MTP routed expert bits (default: 5; with -hq 1 -> MTP dense gets 7, fc gets 6; use 4 for MTP dense 6)
#   HEAD_BITS   lm_head bits (default: 6)
#   VISION_BITS vision tower bits (default: 6)
#   NGRAM_BITS  PLE n-gram table bits (default: 4 -> 10.6 GB host RAM; set SKIP_NGRAM=1 to copy BF16 PLE instead)
#   MAE_EPS     MoE affinity Hessian eps (default: 0.01; set "" to disable)
#   RESUME      1 = pass --resume to continue an interrupted job
#   DOCKER      docker command (default: sudo -n docker)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
: "${GPU:?GPU (device index or UUID, e.g. GPU=6) is required}"

RECIPE="${RECIPE:-$SCRIPT_DIR/recipes/qwen4-35b-a3b-exl3-5.75-d7.yaml}"
if [[ ! -f "$RECIPE" && -f "$SCRIPT_DIR/recipes/qwen4-35b-a3b-exl3-${RECIPE}.yaml" ]]; then
  RECIPE="$SCRIPT_DIR/recipes/qwen4-35b-a3b-exl3-${RECIPE}.yaml"
fi
[[ -f "$RECIPE" ]] || { echo "Recipe not found: $RECIPE" >&2; exit 1; }
TAG="$(basename "$RECIPE" .yaml | sed 's/^qwen4-35b-a3b-exl3-//')"

: "${IN_DIR:?IN_DIR (BF16 source dir) is required}"
: "${EXL3_DIR:?EXL3_DIR (exllamav3 dev checkout) is required}"
OUT_DIR="${OUT_DIR:-${IN_DIR}-exl3-${TAG}}"
WORK_DIR="${WORK_DIR:-$PWD/work-${TAG}}"
IMAGE="${IMAGE:-exl3-dev:2026.11}"
HEAD_BITS="${HEAD_BITS:-6}"
MTP_BITS="${MTP_BITS:-5}"
VISION_BITS="${VISION_BITS:-6}"
NGRAM_BITS="${NGRAM_BITS:-4}"
NGRAM_FILE="${NGRAM_FILE:-}"
MAE_EPS="${MAE_EPS:-0.01}"
CPI="${CPI:-300}"
RESUME="${RESUME:-0}"
DOCKER="${DOCKER:-sudo -n docker}"

read -r -a DOCKER_CMD <<< "$DOCKER"
EXTRA_MOUNTS=()
CONV_ARGS=()
if [[ "$RESUME" == "1" ]]; then
  CONV_ARGS+=(-r -w /work/job)
else
  CONV_ARGS+=(
    -i /in -w /work/job -o "/out_parent/$(basename "$OUT_DIR")"
    -rcp "/recipes/$(basename "$RECIPE")"
    -hb "$HEAD_BITS" -mb "$MTP_BITS" -vb "$VISION_BITS" -hq 1
    -cb mul1
  )
  if [[ -n "$NGRAM_FILE" ]]; then
    EXTRA_MOUNTS+=(-v "$NGRAM_FILE":/ngram_in.safetensors:ro)
    CONV_ARGS+=(-ngf /ngram_in.safetensors)
  else
    CONV_ARGS+=(-ngb "$NGRAM_BITS")
  fi
  if [[ -n "$MAE_EPS" ]]; then
    CONV_ARGS+=(-mae "$MAE_EPS")
  fi
fi

mkdir -p "$WORK_DIR"
"${DOCKER_CMD[@]}" run --rm --name "qwen4-exl3-conv-${TAG}" \
  --gpus "device=${GPU}" \
  --ipc=host --shm-size=16g \
  -v "$EXL3_DIR":/work/exllamav3 \
  -v "$IN_DIR":/in:ro \
  -v "$WORK_DIR":/work/job \
  -v "$(dirname "$OUT_DIR")":/out_parent \
  -v "$SCRIPT_DIR/recipes":/recipes:ro \
  "${EXTRA_MOUNTS[@]}" \
  -e PYTHONPATH=/work/exllamav3 \
  -e TORCH_CUDA_ARCH_LIST=12.0 \
  -w /work/exllamav3 \
  "$IMAGE" \
  python3 convert.py "${CONV_ARGS[@]}" -d 0 -cpi "$CPI"
