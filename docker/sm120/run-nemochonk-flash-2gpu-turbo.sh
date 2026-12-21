#!/usr/bin/env bash
# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview — 2x RTX PRO 6000 HYBRID-TURBO (TP=2, ~99% GPU hit rate!).
#
# Keeps ~75% (SLOTS=384/512) of native lossless MXFP4 routed experts resident across 2x 96 GB PRO 6000
# (~75.5 GiB/card) + EXL3 7/6-bpw trunk/Vision/lm_head (~7.0 GiB/card) + 22 cubit SM120 SASS K=7 cubins
# + zero-VRAM UVA tok_embeddings + TP=2 PDL P2P AR + Rank-0 AVX-512 VNNI spillover hidden behind shortcut_moe!
# Single 206.4 GiB Host-RAM store (Rank 1 zero RAM duplication -> fits >=256 GB workstations).
#
# Profiles (select via PROFILE=...):
#   PROFILE=fp8 (default) : SLOTS=384, 262K ctx FP8 VRAM KV, fastest decode & batching
#   PROFILE=vram512k      : SLOTS=384, 524K ctx 100% VRAM 4-bit trellis-kv
#   PROFILE=1m            : SLOTS=384, 1M ctx Cold-RAM UVA 4-bit trellis-kv (~1.7 GiB VRAM + ~3.4 GiB RAM)
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6}"
: "${STORE_DIR:=/srv/nemochonk-flash-hybrid/store}"

PROFILE="${PROFILE:-fp8}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13}"
NAME="${NAME:-nemochonk-flash-2gpu-turbo}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8025}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-flash-2gpu/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
CPUSET="${CPUSET:-}"
DOCKER="${DOCKER:-docker}"

case "$PROFILE" in
  fp8)
    DEFAULT_SLOTS=384; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=393216; DEFAULT_KVMEM=4500000000 ;;
  vram512k)
    DEFAULT_SLOTS=384; DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=524288; DEFAULT_KVMEM=3600000000 ;;
  1m)
    DEFAULT_SLOTS=384; DEFAULT_TKV=1; DEFAULT_COLD=1; DEFAULT_MAXLEN=1048576; DEFAULT_KVMEM=2600000000 ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: fp8 | vram512k | 1m)" >&2; exit 1 ;;
esac

SLOTS="${SLOTS:-$DEFAULT_SLOTS}"
TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TKV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAXLEN}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-$DEFAULT_KVMEM}"
SPEC_TOKENS="${SPEC_TOKENS:-3}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-32}"
DISPATCHER_CPU="${DISPATCHER_CPU:-}"
POOL_CPUS="${POOL_CPUS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

[[ -f "$MODEL_DIR/params.json" ]] || { echo "Missing params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
[[ -d "$EXL3_DIR" ]] || { echo "Missing EXL3_DIR=$EXL3_DIR" >&2; exit 1; }
[[ -f "$STORE_DIR/layer00.bin" ]] || { echo "Missing MXFP4 store in STORE_DIR=$STORE_DIR (layer00.bin..layer36.bin)" >&2; exit 1; }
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

POOL_ENV=()
[[ -n "$DISPATCHER_CPU" ]] && POOL_ENV+=(-e "VLLM_MOET_FLASH_DISPATCHER_CPU=${DISPATCHER_CPU}")
[[ -n "$POOL_CPUS" ]] && POOL_ENV+=(-e "VLLM_MOET_FLASH_POOL_CPUS=${POOL_CPUS}")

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
  -v "${STORE_DIR}:/store:ro" \
  -v "${CACHE_DIR}/dot-cache:/root/.cache" \
  -v "${CACHE_DIR}/deep_gemm:/root/.deep_gemm" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL=SYS \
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
  -e VLLM_MOET_ROUTED_MOE_OVERLAP=0 \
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
  -e VLLM_MOET_FLASH_DOWNPROJ_MXFP8=0 \
  -e VLLM_MOET_FLASH_FAST_OPS="${FAST_OPS:-1}" \
  -e VLLM_MOET_GDP_SPAGHETTI_FUSED="${GDP_FUSED:-1}" \
  -e VLLM_MOET_FLASH_ZPLANE_MUON="${ZPLANE_MUON:-1}" \
  -e VLLM_MOET_FLASH_DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-/exl3/draft_lm_head_k4.safetensors}" \
  -e VLLM_MOET_FLASH_HYBRID=1 \
  -e VLLM_MOET_FLASH_STORE=/store \
  -e VLLM_MOET_FLASH_SLOTS="${SLOTS}" \
  -e VLLM_MOET_FLASH_SCRATCH=32 \
  -e VLLM_MOET_FLASH_PREFILL_OVERLAP=1 \
  -e VLLM_MOET_FLASH_PROMOTE_WINDOW=12 \
  -e VLLM_MOET_FLASH_PROMOTE_CAP=4 \
  -e VLLM_MOET_FLASH_PROMOTE_EVERY=8 \
  -e VLLM_MOET_FLASH_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_FLASH_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_FLASH_PREFILL_WS_ROWS=65536 \
  -e VLLM_MOET_FLASH_INDEXER_WS_MULT=1 \
  "${POOL_ENV[@]}" \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  --model /model --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size 2 \
  --disable-custom-all-reduce \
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

echo "Started $NAME (2x PRO 6000 Hybrid-Turbo, profile=$PROFILE, gpus=$GPUS, slots=$SLOTS, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, port=$PORT)"
