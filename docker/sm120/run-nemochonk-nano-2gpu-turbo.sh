#!/usr/bin/env bash
# Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview — 2x RTX 5090 TURBO (TP=2, 100% GPU, WITH Pixtral Vision).
#
# Uses EXL3 7/6-bpw trunk + cubit SM120 direct SASS L2::evict_first K=7 cubins (k1536/k2048/k3072/k4096)
# + zero-VRAM UVA tok_embeddings + TP=2 PDL P2P AR + optional 4-bit L=12 trellis-kv (25.94 GiB/card).
#
# Certified profiles (select via PROFILE=...):
#   PROFILE=fp8 (default) : 293K GPU VRAM FP8 KV (262K ctx), 747.9 tok/s @ 600W / 698.2 tok/s @ 400W cap, C=8 1,253 tok/s
#   PROFILE=vram512k      : 546K GPU VRAM trellis-kv V2 (524K ctx 100% in VRAM!), 585.5 tok/s @ 600W / 542.2 @ 400W, 268K NIAH PASS
#   PROFILE=1m            : 1.38M Cold-RAM UVA trellis-kv V2 (1M ctx, 3.25 GiB RAM/rank)
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Nano-95B-A7B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6}"

PROFILE="${PROFILE:-fp8}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6}"
NAME="${NAME:-nemochonk-nano-2gpu-turbo}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8022}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-nano-2gpu/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
DOCKER="${DOCKER:-docker}"

case "$PROFILE" in
  fp8)
    DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=262144; DEFAULT_KVMEM=1800000000 ;;
  vram512k)
    DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=524288; DEFAULT_KVMEM=2000000000 ;;
  1m)
    DEFAULT_TKV=1; DEFAULT_COLD=1; DEFAULT_MAXLEN=1048576; DEFAULT_KVMEM=1600000000 ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: fp8 | vram512k | 1m)" >&2; exit 1 ;;
esac

TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TKV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAXLEN}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-$DEFAULT_KVMEM}"
SPEC_TOKENS="${SPEC_TOKENS:-2}"
FAST_OPS="${FAST_OPS:-1}"
DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-}"
if [[ -z "$DRAFT_LMHEAD_EXL3" ]]; then
  if [[ -f "$EXL3_DIR/draft_lm_head_k3.safetensors" ]]; then
    DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k3.safetensors"
  elif [[ -f "$EXL3_DIR/draft_lm_head_k4.safetensors" ]]; then
    DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k4.safetensors"
  fi
fi
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-64}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

[[ -f "$MODEL_DIR/params.json" ]] || { echo "Missing params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
[[ -d "$EXL3_DIR" ]] || { echo "Missing EXL3_DIR=$EXL3_DIR" >&2; exit 1; }
mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"

DEV_FLAGS=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools)
IFS=',' read -ra GPU_ARR <<< "$GPUS"
for g in "${GPU_ARR[@]}"; do
  DEV_FLAGS+=(--device "/dev/nvidia${g}")
done

SPEC_ARGS=()
if [[ "$SPEC_TOKENS" != "0" ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true}")
fi

if $DOCKER ps -q -f "name=^${NAME}$" -f status=running | grep -q .; then
  echo "Container $NAME is already running — stop it first ($DOCKER stop -t 30 $NAME)"
  exit 0
fi
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true

# shellcheck disable=SC2086
$DOCKER run -d --name "$NAME" --restart no \
  --gpus "\"device=${GPUS}\"" \
  "${DEV_FLAGS[@]}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EXL3_DIR}:/exl3:ro" \
  -v "${CACHE_DIR}/dot-cache:/root/.cache" \
  -v "${CACHE_DIR}/deep_gemm:/root/.deep_gemm" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1200 \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_MOET_VMM_COMPRESS=0 \
  -e VLLM_MOET_GDP_SM120=1 \
  -e VLLM_MOET_GATE_SM120=1 \
  -e VLLM_MOET_SPARSE_MQA_DRAFT_META=1 \
  -e VLLM_MOET_P2P_AR=1 \
  -e VLLM_MOET_P2P_AR_WIDE=1 \
  -e VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8 \
  -e VLLM_MOET_P2P_AR_MAX_ROWS=64 \
  -e VLLM_MOET_P2P_AR_PDL=1 \
  -e VLLM_MOET_P2P_XOR=1 \
  -e VLLM_MOET_P2P_AR_TWOSHOT_W2=1 \
  -e VLLM_MOET_CE_AR=0 \
  -e VLLM_MOET_ROUTED_MOE_OVERLAP=1 \
  -e VLLM_MOET_ZPLANE_LMHEAD=0 \
  -e VLLM_MOET_ZPLANE_BF16=0 \
  -e VLLM_MOET_NANO_EXL3_CKPT=/exl3 \
  -e VLLM_MOET_NANO_MODEL_DIR=/model \
  -e VLLM_MOET_NANO_CPU_EMBED=1 \
  -e VLLM_MOET_NANO_SASS_K7=1 \
  -e VLLM_MOET_NANO_FAST_OPS="${FAST_OPS}" \
  -e VLLM_MOET_NANO_DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3}" \
  -e VLLM_MOET_NANO_HYBRID=0 \
  -e VLLM_MOET_NANO_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_NANO_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_NANO_PREFILL_WS_ROWS=65536 \
  -e VLLM_MOET_NANO_INDEXER_WS_MULT=1 \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  --model /model --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.95 \
  --max-model-len "$MAX_MODEL_LEN" \
  --kv-cache-memory "$KV_CACHE_MEMORY" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE" \
  --max-logprobs 64 \
  --no-enable-prefix-caching \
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

echo "Started $NAME (2x5090 Turbo, profile=$PROFILE, gpus=$GPUS, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, cold_ram=$TRELLIS_CPU_RAM, max_len=$MAX_MODEL_LEN, port=$PORT)"
