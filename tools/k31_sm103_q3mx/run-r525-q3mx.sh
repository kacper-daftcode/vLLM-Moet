#!/usr/bin/env bash
# Phase 2 + Phase 3 VRAM-Optimized Kimi-K3.1-Pro Launcher (`r5.2.5-q3mx`)
# Image: vllm-moet-b300:k31-266e88c0-r5.2.5-q3mx (DECODE_BACKEND=latency_specialized preserved!)
#
# Cumulative Savings vs live r5.2.4-vram (210.6 GiB idle / 225.1 GiB peak):
#   - D1 (`VLLM_K31_D1_DENSE=mxfp6`, 6.25 bpw, 25.56 dB):   -6.47 GiB/GPU, -1.40 ms @ T=8 (ZERO offline quant!)
#     (or `mxfp8`, 8.25 bpw, 31.51 dB: -5.17 GiB/GPU)
#   - M1 (`VLLM_K31_Q3MX_DIR=/data/models/Kimi-K3.1-Pro-M1-Q3MX`): -38.2 GiB/GPU (-> ~155-166 GiB/GPU!)
#   - M2 (`--plan m2` checkpoint):                                  -55.7 GiB/GPU (-> ~138-149 GiB/GPU!)
#   - NVL-OS Layer-1 P0 Activity SHM (`/run/nvl-os/p0_activity.shm`): unlocks 20 <-> 148 SM Zone B burst!
#
# Usage:
#   tools/k31_sm103_q3mx/run-r525-q3mx.sh --dry-run
#   VLLM_K31_D1_DENSE=mxfp6 tools/k31_sm103_q3mx/run-r525-q3mx.sh
#   VLLM_K31_D1_DENSE=mxfp6 VLLM_K31_Q3MX_DIR=/data/models/Kimi-K3.1-Pro-M1-Q3MX tools/k31_sm103_q3mx/run-r525-q3mx.sh
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: Unknown argument: $arg (configure via env vars or pass --dry-run)" >&2; exit 2 ;;
  esac
done

IMAGE="${IMAGE:-vllm-moet-b300:k31-266e88c0-r5.2.5-q3mx}"
NAME="${NAME:-vllm-k3}"
PORT="${PORT:-8000}"
BIND="${BIND:-10.100.0.12: 127.0.0.1:}"
SERVED_NAME="${SERVED_NAME:-moonshotai/Kimi-K3.1-Pro moonshotai/Kimi-K3}"
# shellcheck disable=SC2206
SERVED_NAMES=($SERVED_NAME)

MODEL_DIR="${MODEL_DIR:-/data/models/Kimi-K3.1-Pro}"
DRAFT_DIR="${DRAFT_DIR:-/data/draft-train/runs/weekend-2026-12-05/nov14-final14d-sota-soup}"
CACHE_DIR="${CACHE_DIR:-/data/cache/vllm-k31}"

# Phase 2/3 toggles (D1 works on-the-fly with ZERO offline checkpoint; M1/M2 requires quantized dir)
VLLM_K31_D1_DENSE="${VLLM_K31_D1_DENSE:-mxfp6}"
VLLM_K31_Q3MX_DIR="${VLLM_K31_Q3MX_DIR:-}"

# NVL-OS Zone A P0 + Layer-1 SHM heartbeat
DOCKER_RUNTIME="${DOCKER_RUNTIME:-nvl}"
NVL_ZONE="${NVL_ZONE:-zone_a}"
NVL_CLASS="${NVL_CLASS:-realtime}"
NVL_MEMORY_POLICY="${NVL_MEMORY_POLICY:-never-evict}"
NVL_PRIORITY="${NVL_PRIORITY:-p0_rt_decode}"
NVL_PROFILE="${NVL_PROFILE:-rt_decode}"
NVL_TENANT="${NVL_TENANT:-prod_k31}"
NVL_GPUS="${NVL_GPUS:-8}"
NVL_SMS="${NVL_SMS:-128}"
NVL_SPATIAL_MODE="${NVL_SPATIAL_MODE:-trusted_spatial_mps}"
# NOTE: `fastsafetensors` peaks at ~215 GiB during initial weight load BEFORE `process_weights_after_loading`
# swaps MoE onto Q3_MX (`-38.2 GiB`) and `SpecializedDecode` quantizes D1 dense (`-6.3 GiB`).
# Keep `NVL_VRAM_GIB=224` (dmem.max) so loading never hits cgroup OOM while `NVL_VRAM_MIN_GIB` (dmem.min)
# reflects steady-state resident working set (dynamic MemoryPressureController frees the surplus post-load).
if [[ -n "$VLLM_K31_Q3MX_DIR" ]]; then
  NVL_VRAM_MIN_GIB="${NVL_VRAM_MIN_GIB:-168}"
  NVL_VRAM_GIB="${NVL_VRAM_GIB:-232}"
else
  NVL_VRAM_MIN_GIB="${NVL_VRAM_MIN_GIB:-176}"
  NVL_VRAM_GIB="${NVL_VRAM_GIB:-232}"
fi
NVL_PREEMPT_LOWER="${NVL_PREEMPT_LOWER:-0}"
NVL_QUEUE_TIMEOUT_SEC="${NVL_QUEUE_TIMEOUT_SEC:-7200}"
NVL_P0_ACTIVITY_SHM="${NVL_P0_ACTIVITY_SHM:-/run/nvl-os/p0_activity.shm}"
NVL_P0_TARGET_ITL_US="${NVL_P0_TARGET_ITL_US:-15000}"
NVL_P0_MIDDLEWARE_HOST_PATH="${NVL_P0_MIDDLEWARE_HOST_PATH:-/root/work/vLLM-Moet-exl3-sm103/tools/k31_sm103_q3mx/p0_activity_middleware.py}"

# `max_split_size_mb:128` stays compatible with `SimpleCPUOffloadConnector`, while
# `roundup_power2_divisions:[128:0,256:4,512:4,1024:16,>:0]` keeps `<= 128 MiB` and `> 1024 MiB`
# (including raw 1176 MiB `w13_weight` during `create_weights`) exact (0% overhead), adds only
# +1.8 GiB across all 91 588 MiB `w2_weight` tensors at load time, and bounds serving prefill
# segments in `(128..1024 MiB]` to at most 24 buckets (~4-14 GiB ceiling vs +98 GiB/GPU & 49k/h OOMs).
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128,roundup_power2_divisions:[128:0,256:8,512:8,1024:16,>:0]}"
VLLM_K31_VRAM_S1="${VLLM_K31_VRAM_S1:-1}"
VLLM_K31_SHARD_LATENT_MOE="${VLLM_K31_SHARD_LATENT_MOE:-1}"
VLLM_K31_SCALE_LUT4="${VLLM_K31_SCALE_LUT4:-1}"

DECODE_BACKEND="${DECODE_BACKEND:-latency_specialized}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
PREFIX_MATCH_UNIT="${PREFIX_MATCH_UNIT:-128}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-256}"
LOAD_FORMAT="${LOAD_FORMAT:-fastsafetensors}"

KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-nvfp4_ds_mla}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-mxfp4}"
KV_CACHE_GIB="${KV_CACHE_GIB:-8}"
KV_CACHE_BYTES=$(( KV_CACHE_GIB * 1024 * 1024 * 1024 ))

KV_OFFLOAD="${KV_OFFLOAD:-disk}"
KV_OFFLOAD_GIB="${KV_OFFLOAD_GIB:-12288}"
KV_OFFLOAD_DIR="${KV_OFFLOAD_DIR:-/data/kvcache/k31}"
KV_OFFLOAD_LAZY="${KV_OFFLOAD_LAZY:-true}"

SPEC_TOKENS="${SPEC_TOKENS:-7}"
SPEC_METHOD="${SPEC_METHOD:-dspark}"
DRAFT_KV_CACHE_DTYPE="${DRAFT_KV_CACHE_DTYPE:-fp8}"
DRAFT_GQA_SPECIALIZED="${DRAFT_GQA_SPECIALIZED:-1}"
REJECTION_SAMPLE_METHOD="${REJECTION_SAMPLE_METHOD:-block}"
DRAFT_SAMPLE_METHOD="${DRAFT_SAMPLE_METHOD:-probabilistic}"
USE_RECOVERSSM="${USE_RECOVERSSM:-1}"
ONLINE_TRAIN="${ONLINE_TRAIN:-0}"

EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

if [[ "$DRY_RUN" == "0" ]]; then
  [[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing $MODEL_DIR/config.json" >&2; exit 2; }
  [[ -f "$DRAFT_DIR/config.json" ]] || { echo "Missing $DRAFT_DIR/config.json" >&2; exit 2; }
  if [[ -n "$VLLM_K31_Q3MX_DIR" ]]; then
    [[ -d "$VLLM_K31_Q3MX_DIR" ]] || { echo "Missing VLLM_K31_Q3MX_DIR=$VLLM_K31_Q3MX_DIR" >&2; exit 2; }
  fi
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Missing image $IMAGE" >&2; exit 2; }
  if docker ps -q -f name="^${NAME}$" -f status=running | grep -q .; then
    echo "Container $NAME already running - stop it first" >&2; exit 2
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm" "$KV_OFFLOAD_DIR" /run/nvl-os
  install -d -m 700 /data/draft-train/tide-tap
fi

PUBLISH=()
if [[ -z "$BIND" ]]; then
  PUBLISH+=(-p "${PORT}:${PORT}")
else
  for prefix in $BIND; do PUBLISH+=(-p "${prefix}${PORT}:${PORT}"); done
fi

MOUNTS=(
  -v "$MODEL_DIR:/model:ro"
  -v "$DRAFT_DIR:/draft:ro"
  -v "$CACHE_DIR/dot-cache:/root/.cache"
  -v "$CACHE_DIR/deep_gemm:/root/.deep_gemm"
  -v "$KV_OFFLOAD_DIR:$KV_OFFLOAD_DIR"
  -v /data/draft-train/capture:/capture
  -v /data/draft-train/tide-tap:/tide-tap
  -v /run/nvl-os:/run/nvl-os
)
CONTAINER_Q3MX_DIR=""
if [[ -n "$VLLM_K31_Q3MX_DIR" ]]; then
  MOUNTS+=(-v "$VLLM_K31_Q3MX_DIR:/q3mx:ro")
  CONTAINER_Q3MX_DIR="/q3mx"
fi
if [[ -n "$NVL_P0_MIDDLEWARE_HOST_PATH" && -f "$NVL_P0_MIDDLEWARE_HOST_PATH" ]]; then
  MOUNTS+=(-v "$NVL_P0_MIDDLEWARE_HOST_PATH:/opt/vllm-moet/k31_sm103_q3mx/p0_activity_middleware.py:ro")
fi

ENVS=(
  -e "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
  -e "VLLM_K31_VRAM_S1=$VLLM_K31_VRAM_S1"
  -e "VLLM_K31_SHARD_LATENT_MOE=$VLLM_K31_SHARD_LATENT_MOE"
  -e "VLLM_K31_SCALE_LUT4=$VLLM_K31_SCALE_LUT4"
  -e "VLLM_K31_D1_DENSE=$VLLM_K31_D1_DENSE"
  -e "VLLM_K31_Q3MX_DIR=$CONTAINER_Q3MX_DIR"
  -e "NVL_P0_ACTIVITY_SHM=$NVL_P0_ACTIVITY_SHM"
  -e "NVL_P0_TARGET_ITL_US=$NVL_P0_TARGET_ITL_US"
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -e VLLM_ALLREDUCE_USE_FLASHINFER=1
  -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_USE_RUST_FRONTEND=0
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
  -e CUTE_DSL_CACHE_DIR=/root/.cache/cutedsl
  -e "VLLM_MOET_DRAFT_GQA_SPECIALIZED=$DRAFT_GQA_SPECIALIZED"
  -e VLLM_MOET_ADAPTIVE_UNIFORM=1
  -e VLLM_MOET_ADAPTIVE_UNIFORM_KS=3,5,7
  -e VLLM_MOET_ADAPTIVE_UNIFORM_MAX_B=6
  -e VLLM_MOET_ADAPTIVE_UNIFORM_FALLBACK_K=3
  -e VLLM_MOET_ADAPTIVE_UNIFORM_FRESH=0
  -e VLLM_MOET_CAPTURE_DIR=/capture
  -e VLLM_MOET_TIDE_SWA_TAP_DIR=/tide-tap
  -e VLLM_MOET_TIDE_SWA_FLUSH_DECODE=2048
  -e VLLM_MOET_TIDE_SWA_MIN_DECODE=16
  -e VLLM_MOET_TIDE_SWA_MAX_SEGMENTS=128
  -e "VLLM_MOET_TIDE_SWA_ONLINE_TRAIN=$ONLINE_TRAIN"
  -e "NVL_ZONE=$NVL_ZONE"
  -e "NVL_CLASS=$NVL_CLASS"
  -e "NVL_MEMORY_POLICY=$NVL_MEMORY_POLICY"
  -e "NVL_PRIORITY=$NVL_PRIORITY"
  -e "NVL_PROFILE=$NVL_PROFILE"
  -e "NVL_TENANT=$NVL_TENANT"
  -e "NVL_GPUS=$NVL_GPUS"
  -e "NVL_SMS=$NVL_SMS"
  -e "NVL_SPATIAL_MODE=$NVL_SPATIAL_MODE"
  -e "NVL_VRAM_MIN_GIB=$NVL_VRAM_MIN_GIB"
  -e "NVL_VRAM_GIB=$NVL_VRAM_GIB"
  -e "NVL_PREEMPT_LOWER=$NVL_PREEMPT_LOWER"
  -e "NVL_QUEUE_TIMEOUT_SEC=$NVL_QUEUE_TIMEOUT_SEC"
)

PER_RANK_BYTES=$(( KV_OFFLOAD_GIB * 1024 * 1024 * 1024 / 8 ))

ARGS=(
  --model /model
  --served-model-name "${SERVED_NAMES[@]}"
  --trust-remote-code
  --tensor-parallel-size 8
  --decode-context-parallel-size 8
  --dcp-comm-backend a2a
  --load-format "$LOAD_FORMAT"
  --no-enable-flashinfer-autotune
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --attention-config "{\"indexer_kv_dtype\":\"${INDEXER_KV_DTYPE}\"}"
  --enable-prefix-caching
  --prefix-match-unit "$PREFIX_MATCH_UNIT"
  --reasoning-parser kimi_k3
  --tool-call-parser kimi_k3
  --enable-auto-tool-choice
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
  --additional-config "{\"decode_backend\":\"${DECODE_BACKEND}\"}"
  --speculative-config "{\"model\":\"/draft\",\"method\":\"${SPEC_METHOD}\",\"num_speculative_tokens\":${SPEC_TOKENS},\"kv_cache_dtype\":\"${DRAFT_KV_CACHE_DTYPE}\",\"rejection_sample_method\":\"${REJECTION_SAMPLE_METHOD}\",\"draft_sample_method\":\"${DRAFT_SAMPLE_METHOD}\"}"
  --kv-transfer-config "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"kv_offload_backend\":\"disk\",\"disk_path\":\"${KV_OFFLOAD_DIR}/k3\",\"disk_capacity_bytes\":${PER_RANK_BYTES},\"disk_buffer_slots\":16,\"use_page_cache\":true,\"lazy_offload\":${KV_OFFLOAD_LAZY}}}"
  --kv-cache-memory-bytes "$KV_CACHE_BYTES"
  --prefill-schedule-interval 12
  --host 0.0.0.0
  --port "$PORT"
)

[[ "$LANGUAGE_ONLY" == "1" ]] && ARGS+=(--language-model-only)
[[ "$USE_RECOVERSSM" == "1" ]] && ARGS+=(--use-replayssm)

DOCKER_CMD=(
  docker run -d --init --name "$NAME" --restart no
  --gpus all --ipc host --cap-add SYS_NICE
  --ulimit memlock=-1:-1 --ulimit stack=67108864
)
[[ -n "$DOCKER_RUNTIME" ]] && DOCKER_CMD+=(--runtime "$DOCKER_RUNTIME")
DOCKER_CMD+=("${PUBLISH[@]}" "${MOUNTS[@]}" "${ENVS[@]}")

if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== [DRY-RUN] 8x B300 r5.2.5-q3mx (Phase 2 D1=${VLLM_K31_D1_DENSE} M1/M2=${VLLM_K31_Q3MX_DIR:-off}) ==="
  printf ' %q' "${DOCKER_CMD[@]}"
  [[ -n "$EXTRA_DOCKER_ARGS" ]] && printf ' %s' "$EXTRA_DOCKER_ARGS"
  printf ' %q' "$IMAGE" "${ARGS[@]}"
  [[ -n "$EXTRA_ARGS" ]] && printf ' %s' "$EXTRA_ARGS"
  echo ""
  exit 0
fi

# shellcheck disable=SC2086
"${DOCKER_CMD[@]}" $EXTRA_DOCKER_ARGS "$IMAGE" "${ARGS[@]}" $EXTRA_ARGS
echo "container $NAME started ($IMAGE, D1=$VLLM_K31_D1_DENSE, Q3MX=${VLLM_K31_Q3MX_DIR:-off}, P0_SHM=$NVL_P0_ACTIVITY_SHM, dmem=${NVL_VRAM_MIN_GIB}/${NVL_VRAM_GIB}G)"
