#!/usr/bin/env bash
# Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview on 4x or 2x RTX 5090 (sm_120), TP4/TP2, MTP.
#
# 4x RTX 5090 (default: 100% lossless BF16 trunk, 1M ctx / 1.09M GPU KV, Pixtral vision, MTP k=3):
#   MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview docker/sm120/run-nemochonk-nano.sh
#
# 2x RTX 5090 (peak speed, 100% BF16 trunk, MTP k=2 -> 392.9 tok/s C=1, 57K KV):
#   GPUS=2,3 TP=2 SPEC_TOKENS=2 LANGUAGE_MODEL_ONLY=1 ZPLANE_LMHEAD=0 DRAFT_LMHEAD_QUANT="" \
#     MAX_MODEL_LEN=49152 MAX_NUM_SEQS=4 MAX_NUM_BATCHED_TOKENS=1024 MAX_CUDAGRAPH_CAPTURE_SIZE=16 \
#     EXTRA_ARGS="--kv-cache-memory 440000000" MODEL_DIR=... docker/sm120/run-nemochonk-nano.sh
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Nano-95B-A7B-Preview}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6}"
NAME="${NAME:-nemochonk-nano}"
GPUS="${GPUS:-0,1,2,3}"
TP="${TP:-4}"
PORT="${PORT:-8012}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-nano/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
DRAFT_LMHEAD_QUANT="${DRAFT_LMHEAD_QUANT-nvfp4}"
LOAD_FORMAT="${LOAD_FORMAT:-mistral}"
QUANTIZATION="${QUANTIZATION-mistral_bf16_mxfp4_mxfp8_routed_experts}"
SERVED="${SERVED:-1}"
MOE_OVERLAP="${MOE_OVERLAP:-1}"
CE_AR="${CE_AR:-0}"
ZPLANE_LMHEAD="${ZPLANE_LMHEAD:-1}"
ZPLANE_BF16="${ZPLANE_BF16:-0}"
ZPLANE_MAX_M="${ZPLANE_MAX_M:-4}"
ZPLANE_SITES="${ZPLANE_SITES:-wqkv_gate,routed_expert_down_proj,o_proj,qkv_proj}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
CPUSET="${CPUSET:-}"
NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

[[ -f "$MODEL_DIR/params.json" ]] || { echo "no params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"

ARGS=(
  --tokenizer-mode mistral
  --config-format mistral
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
  --load-format "$LOAD_FORMAT"
)
if [[ -n "$QUANTIZATION" ]]; then
  ARGS+=(--quantization "$QUANTIZATION")
fi
if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
fi
if [[ "$SPEC_TOKENS" != "0" ]]; then
  if [[ "$SERVED" == "1" ]]; then
    if [[ -n "$DRAFT_LMHEAD_QUANT" ]]; then
      ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true, \"draft_lm_head_quantization\": \"${DRAFT_LMHEAD_QUANT}\"}")
    else
      ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true}")
    fi
  else
    ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}}")
  fi
fi

# Explicit --device flags alongside --gpus so host systemd daemon-reload cannot strip GPU access.
DEV_FLAGS=(
  --device /dev/nvidiactl
  --device /dev/nvidia-uvm
  --device /dev/nvidia-uvm-tools
)
IFS=',' read -ra GPU_ARR <<< "$GPUS"
for g in "${GPU_ARR[@]}"; do
  DEV_FLAGS+=(--device "/dev/nvidia${g}")
done

SERVED_ENV=()
if [[ "$SERVED" == "1" ]]; then
  SERVED_ENV+=(
    -e VLLM_MOET_VMM_COMPRESS=1
    -e VLLM_MOET_GDP_SM120=1
    -e VLLM_MOET_GATE_SM120=1
    -e VLLM_MOET_SPARSE_MQA_DRAFT_META=1
    -e VLLM_MOET_P2P_AR=1
    -e VLLM_MOET_P2P_AR_WIDE=1
    -e VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8
    -e VLLM_MOET_P2P_AR_MAX_ROWS=64
    -e VLLM_MOET_P2P_AR_PDL=1
    -e VLLM_MOET_P2P_XOR=1
    -e VLLM_MOET_P2P_AR_TWOSHOT_W2=1
    -e VLLM_MOET_CE_AR="${CE_AR}"
    -e VLLM_MOET_ROUTED_MOE_OVERLAP="${MOE_OVERLAP}"
    -e VLLM_MOET_ZPLANE_LMHEAD="${ZPLANE_LMHEAD}"
    -e VLLM_MOET_ZPLANE_BF16="${ZPLANE_BF16}"
    -e VLLM_MOET_ZPLANE_BF16_SITES="${ZPLANE_SITES}"
    -e VLLM_MOET_ZPLANE_MAX_M="${ZPLANE_MAX_M}"
  )
fi

CPU_FLAGS=()
if [[ -n "$CPUSET" ]]; then
  CPU_FLAGS+=(--cpuset-cpus "$CPUSET")
fi

if docker ps -q -f name="^${NAME}$" -f status=running | grep -q .; then
  echo "container $NAME already running — stop first (docker stop -t 60 $NAME)"
  exit 0
fi
docker rm -f "$NAME" >/dev/null 2>&1 || true

# shellcheck disable=SC2086
docker run -d --name "$NAME" --restart no \
  --gpus "\"device=${GPUS}\"" \
  "${DEV_FLAGS[@]}" \
  "${CPU_FLAGS[@]}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "$MODEL_DIR:/model:ro" \
  -v "$CACHE_DIR/dot-cache:/root/.cache" \
  -v "$CACHE_DIR/deep_gemm:/root/.deep_gemm" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 \
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_DEVICE_MAX_CONNECTIONS" \
  -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL" \
  "${SERVED_ENV[@]}" \
  ${EXTRA_DOCKER_ARGS} \
  "$IMAGE" \
  --model /model --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE" \
  "${ARGS[@]}" \
  ${EXTRA_ARGS} \
  --host 0.0.0.0 --port "$PORT"

echo "container $NAME started; logs: docker logs -f $NAME ; API: http://${BIND:-0.0.0.0:}${PORT}/v1"
