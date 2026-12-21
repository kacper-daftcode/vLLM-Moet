#!/usr/bin/env bash
# Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview on 1x RTX 5090 (32 GB, sm_120, >=64 GB RAM).
#
# MoET Hybrid stack:
#   - 100% native lossless MXFP4 routed experts (29 layers x 512 experts, 46.2 GiB RAM store + GPU hot cache)
#   - EXL3 MUL1 7/6-bpw trunk + Pixtral Vision + lm_head (4.39 GiB) + cubit SM120 direct SASS L2::evict_first K=7 cubins
#   - Zero-VRAM pinned Host-RAM UVA tok_embeddings (-1.50 GiB VRAM)
#   - shortcut_moe early-publish hiding ~85-93% of AVX-512 VNNI CPU miss latency behind GDP/DSA + shared_experts
#   - 4-bit L=12 trellis-kv (264 B/tok = 2.00x smaller than FP8) with VRAM (530K) & Cold-RAM UVA (1.09M = 1M ctx!)
#
# Certified profiles (select via PROFILE=...):
#   PROFILE=vram512k (default) : SLOTS=220, 530K GPU VRAM trellis-kv V2, MTP k=2, Pixtral Vision (306-336 tok/s)
#   PROFILE=speed              : SLOTS=240, 156K GPU VRAM FP8 KV,        MTP k=2, Pixtral Vision (349-374 tok/s!)
#   PROFILE=1m                 : SLOTS=220, 1.09M Cold-RAM UVA KV,       MTP k=2, Pixtral Vision (1M NIAH PASS!)
#
# Example:
#   MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview \
#   EXL3_DIR=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6 \
#   STORE_DIR=/srv/nemochonk-nano-1gpu/store \
#   PROFILE=vram512k docker/sm120/run-nemochonk-nano-1gpu.sh
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Nano-95B-A7B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6}"
: "${STORE_DIR:=/srv/nemochonk-nano-1gpu/store}"

PROFILE="${PROFILE:-vram512k}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6}"
NAME="${NAME:-nemochonk-nano-1gpu}"
GPU="${GPU:-0}"
PORT="${PORT:-8022}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-nano-1gpu/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
DOCKER="${DOCKER:-docker}"

# Profile defaults (all overridable via env vars)
case "$PROFILE" in
  vram512k)
    DEFAULT_SLOTS=220
    DEFAULT_TRELLIS_KV=1
    DEFAULT_COLD_RAM=0
    DEFAULT_MAX_LEN=524288
    DEFAULT_KV_MEM=2000000000
    DEFAULT_BATCH_TOKENS=2048
    ;;
  speed)
    DEFAULT_SLOTS=240
    DEFAULT_TRELLIS_KV=0
    DEFAULT_COLD_RAM=0
    DEFAULT_MAX_LEN=131072
    DEFAULT_KV_MEM=1050000000
    DEFAULT_BATCH_TOKENS=2048
    ;;
  1m)
    DEFAULT_SLOTS=220
    DEFAULT_TRELLIS_KV=1
    DEFAULT_COLD_RAM=1
    DEFAULT_MAX_LEN=1048576
    DEFAULT_KV_MEM=1500000000
    DEFAULT_BATCH_TOKENS=2048
    ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: vram512k | speed | 1m)" >&2
    exit 1
    ;;
esac

SLOTS="${SLOTS:-$DEFAULT_SLOTS}"
TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TRELLIS_KV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD_RAM}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAX_LEN}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-$DEFAULT_KV_MEM}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$DEFAULT_BATCH_TOKENS}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-2}"
SPEC_TOKENS="${SPEC_TOKENS:-2}"
SASS_K7="${SASS_K7:-1}"
FAST_OPS="${FAST_OPS:-1}"
DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-}"
if [[ -z "$DRAFT_LMHEAD_EXL3" ]]; then
  if [[ -f "$EXL3_DIR/draft_lm_head_k3.safetensors" ]]; then
    DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k3.safetensors"
  elif [[ -f "$EXL3_DIR/draft_lm_head_k4.safetensors" ]]; then
    DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k4.safetensors"
  fi
fi
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
DISPATCHER_CPU="${DISPATCHER_CPU:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

# Auto-detect physical CPU pool (reserve CPU 0 for OS/vLLM, CPU 1 for lock-free dispatcher, rest for AVX-512 VNNI workers)
if [[ -z "${POOL_CPUS:-}" ]]; then
  # Physical cores, not logical CPUs: with SMT a 16-core host reports 32 CPUs (nproc is the fallback)
  N_PHYS=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
  [[ "${N_PHYS:-0}" -ge 1 ]] || N_PHYS=$(nproc --all)
  # Use up to 30 worker threads on 32c TR PRO (CPUs 2..31) or 14 threads on 16c Ryzen 9950X (CPUs 2..15)
  MAX_W=$(( N_PHYS >= 32 ? 31 : (N_PHYS >= 16 ? 15 : N_PHYS - 1) ))
  POOL_CPUS=$(seq -s, 2 "$MAX_W")
fi

[[ -f "$MODEL_DIR/params.json" ]] || { echo "Missing params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
[[ -d "$EXL3_DIR" ]] || { echo "Missing EXL3_DIR=$EXL3_DIR" >&2; exit 1; }
[[ -f "$STORE_DIR/layer00.bin" ]] || { echo "Missing MXFP4 store in STORE_DIR=$STORE_DIR (layer00.bin..layer28.bin)" >&2; exit 1; }

mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"

ARGS=(
  --model /model
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size 1
  --gpu-memory-utilization 0.95
  --max-model-len "$MAX_MODEL_LEN"
  --kv-cache-memory "$KV_CACHE_MEMORY"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-cudagraph-capture-size 16
  --max-logprobs 64
  --no-enable-prefix-caching
  --quantization mistral_bf16_mxfp4_mxfp8_routed_experts
  --tokenizer-mode mistral
  --config-format mistral
  --reasoning-parser mistral
  --tool-call-parser mistral
  --enable-auto-tool-choice
  --load-format mistral
  --host 0.0.0.0
  --port "$PORT"
)

if [[ "$LANGUAGE_MODEL_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
fi

if [[ "$SPEC_TOKENS" != "0" ]]; then
  ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true}")
fi

if $DOCKER ps -q -f "name=^${NAME}$" -f status=running | grep -q .; then
  echo "Container $NAME is already running — stop it first ($DOCKER stop -t 30 $NAME)"
  exit 0
fi
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true

# shellcheck disable=SC2086
$DOCKER run -d --name "$NAME" --restart no \
  --gpus "\"device=${GPU}\"" \
  --device /dev/nvidiactl \
  --device /dev/nvidia-uvm \
  --device /dev/nvidia-uvm-tools \
  --device "/dev/nvidia${GPU}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  -v "${MODEL_DIR}:/model:ro" \
  -v "${EXL3_DIR}:/exl3:ro" \
  -v "${STORE_DIR}:/store:ro" \
  -v "${CACHE_DIR}/dot-cache:/root/.cache" \
  -v "${CACHE_DIR}/deep_gemm:/root/.deep_gemm" \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1200 \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e VLLM_MOET_VMM_COMPRESS=0 \
  -e VLLM_MOET_GDP_SM120=1 \
  -e VLLM_MOET_GATE_SM120=1 \
  -e VLLM_MOET_SPARSE_MQA_DRAFT_META=1 \
  -e VLLM_MOET_ROUTED_MOE_OVERLAP=0 \
  -e VLLM_MOET_ZPLANE_LMHEAD=0 \
  -e VLLM_MOET_ZPLANE_BF16=0 \
  -e VLLM_MOET_NANO_EXL3_CKPT=/exl3 \
  -e VLLM_MOET_NANO_MODEL_DIR=/model \
  -e VLLM_MOET_NANO_CPU_EMBED=1 \
  -e VLLM_MOET_NANO_SASS_K7="${SASS_K7}" \
  -e VLLM_MOET_NANO_FAST_OPS="${FAST_OPS}" \
  -e VLLM_MOET_NANO_DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3}" \
  -e VLLM_MOET_NANO_HYBRID=1 \
  -e VLLM_MOET_NANO_STORE=/store \
  -e VLLM_MOET_NANO_SLOTS="${SLOTS}" \
  -e VLLM_MOET_NANO_SCRATCH=64 \
  -e VLLM_MOET_NANO_PREFILL_OVERLAP=1 \
  -e VLLM_MOET_NANO_PROMOTE_WINDOW="${PROMOTE_WINDOW:-6}" \
  -e VLLM_MOET_NANO_PROMOTE_CAP="${PROMOTE_CAP:-2}" \
  -e VLLM_MOET_NANO_DISPATCHER_CPU="${DISPATCHER_CPU}" \
  -e VLLM_MOET_NANO_POOL_CPUS="${POOL_CPUS}" \
  -e VLLM_MOET_NANO_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_NANO_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_NANO_PREFILL_WS_ROWS=65536 \
  -e VLLM_MOET_NANO_INDEXER_WS_MULT=1 \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  "${ARGS[@]}" \
  $EXTRA_ARGS

echo "Started $NAME (profile=$PROFILE, gpu=$GPU, slots=$SLOTS, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, cold_ram=$TRELLIS_CPU_RAM, max_len=$MAX_MODEL_LEN, port=$PORT)"
