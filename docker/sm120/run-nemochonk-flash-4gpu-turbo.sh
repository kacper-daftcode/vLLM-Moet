#!/usr/bin/env bash
# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview — 4x RTX PRO 6000 TURBO (TP=4, 100% GPU, Pixtral Vision + MTP).
#
# Uses 100% native lossless MXFP4 routed experts + EXL3 7/6-bpw trunk/Vision/lm_head (~55.2 GiB/card)
# + 22 cubit SM120 direct SASS L2::evict_first K=7 cubins + zero-VRAM UVA tok_embeddings + TP=4 PDL P2P AR.
#
# Profiles (select via PROFILE=...):
#   PROFILE=fp8 (default) : 1M context in FP8 VRAM (~3.5M+ GPU KV tokens!), fastest decode & prefill
#   PROFILE=trellis1m     : 1M context in 4-bit L=12 trellis-kv VRAM (~6M+ GPU KV tokens!)
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6}"

PROFILE="${PROFILE:-fp8}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13}"
NAME="${NAME:-nemochonk-flash-4gpu-turbo}"
GPUS="${GPUS:-0,1,2,3}"
PORT="${PORT:-8024}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-flash-4gpu/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
CPUSET="${CPUSET:-}"
DOCKER="${DOCKER:-docker}"

case "$PROFILE" in
  fp8)
    DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=1048576 ;;
  trellis1m)
    DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=1048576 ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: fp8 | trellis1m)" >&2; exit 1 ;;
esac

TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TKV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAXLEN}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-64}"
CE_AR="${CE_AR:-1}"
MOE_OVERLAP="${MOE_OVERLAP:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

[[ -f "$MODEL_DIR/params.json" ]] || { echo "Missing params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
[[ -d "$EXL3_DIR" ]] || { echo "Missing EXL3_DIR=$EXL3_DIR" >&2; exit 1; }
mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"

DEV_FLAGS=()
IFS=',' read -ra GPU_ARR <<< "$GPUS"
ALL_NUMERIC=1
for g in "${GPU_ARR[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] || { ALL_NUMERIC=0; break; }
done
if [[ "$ALL_NUMERIC" == "1" ]]; then
  DEV_FLAGS=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools)
  for g in "${GPU_ARR[@]}"; do
    DEV_FLAGS+=(--device "/dev/nvidia${g}")
  done
fi

CPU_FLAGS=()
if [[ -n "$CPUSET" ]]; then
  CPU_FLAGS+=(--cpuset-cpus "$CPUSET")
fi

SPEC_ARGS=()
if [[ "$SPEC_TOKENS" != "0" ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true}")
fi

if $DOCKER ps -q -f "name=^${NAME}$" -f status=running | grep -q .; then
  echo "Container $NAME is already running — stop it first ($DOCKER stop -t 60 $NAME)"
  exit 0
fi
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true

# shellcheck disable=SC2086
$DOCKER run -d --name "$NAME" --restart no \
  --gpus "\"device=${GPUS}\"" \
  "${DEV_FLAGS[@]}" \
  "${CPU_FLAGS[@]}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EXL3_DIR}:/exl3:ro" \
  -v "${CACHE_DIR}/dot-cache:/root/.cache" \
  -v "${CACHE_DIR}/deep_gemm:/root/.deep_gemm" \
  -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}" \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_MOET_VMM_COMPRESS=1 \
  -e VLLM_MOET_GDP_SM120=1 \
  -e VLLM_MOET_GATE_SM120=1 \
  -e VLLM_MOET_SPARSE_MQA_DRAFT_META=1 \
  -e VLLM_MOET_P2P_AR=1 \
  -e VLLM_MOET_P2P_AR_WIDE=1 \
  -e VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8 \
  -e VLLM_MOET_P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS:-16}" \
  -e VLLM_MOET_P2P_AR_MAX_ROWS=64 \
  -e VLLM_MOET_P2P_AR_PDL=1 \
  -e VLLM_MOET_P2P_XOR=1 \
  -e VLLM_MOET_P2P_AR_TWOSHOT_W2=1 \
  -e VLLM_MOET_CE_AR="${CE_AR}" \
  -e VLLM_MOET_CE_AR_PIECES=12 \
  -e VLLM_MOET_ROUTED_MOE_OVERLAP="${MOE_OVERLAP}" \
  -e VLLM_MOET_ZPLANE_LMHEAD=0 \
  -e VLLM_MOET_ZPLANE_BF16=0 \
  -e VLLM_MOET_FLASH_EXL3_CKPT=/exl3 \
  -e VLLM_MOET_FLASH_MODEL_DIR=/model \
  -e VLLM_MOET_FLASH_CPU_EMBED=1 \
  -e VLLM_MOET_FLASH_SASS_K7=1 \
  -e VLLM_MOET_FLASH_SASS_K6=1 \
  -e VLLM_MOET_FLASH_SASS_SPLITK=1 \
  -e VLLM_MOET_FLASH_SASS_FUSED=1 \
  -e VLLM_MOET_FLASH_SASS_FUSED_ALL=1 \
  -e VLLM_MOET_FLASH_SASS_PDL=1 \
  -e VLLM_MOET_FLASH_DOWNPROJ_MXFP8="${DOWNPROJ_MXFP8:-0}" \
  -e VLLM_MOET_FLASH_FAST_OPS="${FAST_OPS:-1}" \
  -e VLLM_MOET_GDP_SPAGHETTI_FUSED="${GDP_FUSED:-1}" \
  -e VLLM_MOET_FLASH_ZPLANE_MUON="${ZPLANE_MUON:-1}" \
  -e VLLM_MOET_FLASH_DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-/exl3/draft_lm_head_k4.safetensors}" \
  -e VLLM_MOET_FLASH_HYBRID=0 \
  -e VLLM_MOET_FLASH_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_FLASH_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_FLASH_PREFILL_WS_ROWS=65536 \
  -e VLLM_MOET_FLASH_INDEXER_WS_MULT=1 \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  --model /model --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE" \
  --max-logprobs 64 \
  --quantization mistral_bf16_mxfp4_mxfp8_routed_experts \
  "${SPEC_ARGS[@]}" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --load-format mistral \
  --host 0.0.0.0 --port "$PORT" \
  $EXTRA_ARGS

echo "Started $NAME (4x PRO 6000 Turbo, profile=$PROFILE, gpus=$GPUS, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, port=$PORT)"
