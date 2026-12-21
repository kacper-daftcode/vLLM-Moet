#!/usr/bin/env bash
# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview on 4x RTX PRO 6000 (sm_120), TP4, 1M context, MTP k=3.
# Defaults to GPUs 4,5,6,7 (NUMA 1) and port 8002 so it never collides with production ds41-flash on GPUs 0-3 / 8001.
set -euo pipefail

: "${MODEL_DIR:=/workspace/models/NemoChonk-Flash-422B-A24B-Preview}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13}"
NAME="${NAME:-nemochonk-flash}"
GPUS="${GPUS:-4,5,6,7}"
TP="${TP:-4}"
PORT="${PORT:-8002}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/workspace/nemochonk/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
DRAFT_LMHEAD_QUANT="${DRAFT_LMHEAD_QUANT:-nvfp4}"
LOAD_FORMAT="${LOAD_FORMAT:-mistral}"
SERVED="${SERVED:-0}"
MOE_OVERLAP="${MOE_OVERLAP:-1}"
CE_AR="${CE_AR:-1}"
FAST_OPS="${FAST_OPS:-1}"
GDP_FUSED="${GDP_FUSED:-1}"
CPU_EMBED="${CPU_EMBED:-1}"
P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS:-16}"
CPUSET="${CPUSET:-64-127,192-255}"
PROFILER="${PROFILER:-0}"
PROFILE_DIR="${PROFILE_DIR:-/workspace/nemochonk/profiles-${NAME}}"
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
)
if [[ "$LOAD_FORMAT" == "runai_streamer" ]]; then
  ARGS+=(--load-format runai_streamer --model-loader-extra-config '{"distributed": true}')
else
  ARGS+=(--load-format "$LOAD_FORMAT")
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

MOUNTS=(
  -v "$MODEL_DIR:/model:ro"
  -v "$CACHE_DIR/dot-cache:/root/.cache"
  -v "$CACHE_DIR/deep_gemm:/root/.deep_gemm"
)
if [[ "$PROFILER" == "1" ]]; then
  mkdir -p "$PROFILE_DIR"
  MOUNTS+=(-v "$PROFILE_DIR:/profiles")
  ARGS+=(--profiler-config.profiler torch --profiler-config.torch_profiler_dir /profiles
         --profiler-config.torch_profiler_with_stack false)
fi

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
    -e VLLM_MOET_P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS}"
    -e VLLM_MOET_P2P_AR_MAX_ROWS=64
    -e VLLM_MOET_P2P_AR_PDL=1
    -e VLLM_MOET_P2P_XOR=1
    -e VLLM_MOET_P2P_AR_TWOSHOT_W2=1
    -e VLLM_MOET_CE_AR="${CE_AR}"
    -e VLLM_MOET_CE_AR_PIECES=12
    -e VLLM_MOET_ROUTED_MOE_OVERLAP="${MOE_OVERLAP}"
    -e VLLM_MOET_ZPLANE_LMHEAD=1
    -e VLLM_MOET_ZPLANE_BF16=1
    -e VLLM_MOET_ZPLANE_BF16_SITES=wqkv_gate,routed_expert_up_proj,routed_expert_down_proj,o_proj
    -e VLLM_MOET_ZPLANE_MAX_M=4
    -e VLLM_MOET_FLASH_MODEL_DIR=/model
    -e VLLM_MOET_FLASH_CPU_EMBED="${CPU_EMBED}"
    -e VLLM_MOET_FLASH_FAST_OPS="${FAST_OPS}"
    -e VLLM_MOET_GDP_SPAGHETTI_FUSED="${GDP_FUSED}"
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
  "${CPU_FLAGS[@]}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  "${MOUNTS[@]}" \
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
