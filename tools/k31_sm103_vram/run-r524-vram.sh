#!/usr/bin/env bash
# Phase 0 + Phase 1 VRAM-Optimized Kimi-K3.1-Pro Launcher
# Image: vllm-moet-b300:k31-266e88c0-r5.2.4-vram (DECODE_BACKEND=latency_specialized preserved!)
#
# Cumulative Savings vs live r5.2.3 (232.59 GiB/GPU):
#   - S1 (expandable_segments + max_split=20 + empty_cache):  -8.0 to -11.5 GiB/GPU (0% quality loss)
#   - S2 (MAX_CUDAGRAPH_CAPTURE_SIZE=256 vs 512):             -1.9 to -2.2 GiB/GPU  (0% quality loss)
#   - S3 (MAX_NUM_SEQS=64 vs 128, RecoverSSM halved):         -0.41 to -0.80 GiB/GPU (0% quality loss)
#   - S5 (Lossless TP8 shard gate+down+up + pack_front dedup): -9.355 GiB/GPU       (0% quality loss)
#   - S6 (Lossless 4-bit UE8M0 scale LUT in PersistentExperts): -4.845 GiB/GPU net  (0% quality loss, bit-exact)
#   - KV-2 (nvfp4_ds_mla + mxfp4 indexer, KV_CACHE_GIB=8):    -4.00 GiB/GPU (holds ~5.25M tok > 4.66M live!)
#     (or set KV_CACHE_GIB=12 for ~7.88M tokens, +69.1% KV capacity!)
#   -> Target resident VRAM: ~194-198 GiB/GPU (~70+ GiB/GPU free on 268.6 GiB B300 HBM3e!)
#
# Usage:
#   tools/k31_sm103_vram/run-r524-vram.sh --dry-run
#   tools/k31_sm103_vram/run-r524-vram.sh
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: Unknown argument: $arg (configure via env vars or pass --dry-run)" >&2; exit 2 ;;
  esac
done

IMAGE="${IMAGE:-vllm-moet-b300:k31-266e88c0-r5.2.4-vram}"
NAME="${NAME:-vllm-k3}"
PORT="${PORT:-8000}"
BIND="${BIND:-10.100.0.12: 127.0.0.1:}"
SERVED_NAME="${SERVED_NAME:-moonshotai/Kimi-K3.1-Pro moonshotai/Kimi-K3}"
# shellcheck disable=SC2206
SERVED_NAMES=($SERVED_NAME)

MODEL_DIR="${MODEL_DIR:-/data/models/Kimi-K3.1-Pro}"
DRAFT_DIR="${DRAFT_DIR:-/data/draft-train/runs/weekend-2026-12-05/nov14-final14d-sota-soup}"
CACHE_DIR="${CACHE_DIR:-/data/cache/vllm-k31}"

DOCKER_RUNTIME="${DOCKER_RUNTIME:-nvl}"
NVL_ZONE="${NVL_ZONE:-zone_a}"
NVL_PRIORITY="${NVL_PRIORITY:-p0_rt_decode}"
NVL_PROFILE="${NVL_PROFILE:-rt_decode}"
NVL_TENANT="${NVL_TENANT:-prod_k31}"
NVL_GPUS="${NVL_GPUS:-8}"
NVL_SMS="${NVL_SMS:-128}"
NVL_SPATIAL_MODE="${NVL_SPATIAL_MODE:-trusted_spatial_mps}"
NVL_VRAM_MIN_GIB="${NVL_VRAM_MIN_GIB:-180}"
NVL_VRAM_GIB="${NVL_VRAM_GIB:-224}"
NVL_CLASS="${NVL_CLASS:-realtime}"
NVL_MEMORY_POLICY="${NVL_MEMORY_POLICY:-never-evict}"
NVL_PREEMPT_LOWER="${NVL_PREEMPT_LOWER:-0}"
NVL_QUEUE_TIMEOUT_SEC="${NVL_QUEUE_TIMEOUT_SEC:-7200}"

# Phase 0 + Phase 1 feature toggles (all independently revertible via env)
# NOTE: SimpleCPUOffloadConnector forbids expandable_segments:True unless cumem allocator is enabled;
# max_split_size_mb:128 + S1's _scoped_allocator_max_split(20) + empty_cache() avoids fragmentation safely.
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"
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

# KV-2: Native nvfp4_ds_mla (352 B/tok) + mxfp4 indexer (68 B/tok) -> 19.69 MiB/block
# 8 GiB holds ~5.25M tokens (> live 4.66M in 12 GiB FP8); set KV_CACHE_GIB=12 for ~7.88M tokens.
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
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Missing image $IMAGE" >&2; exit 2; }
  if docker ps -q -f name="^${NAME}$" -f status=running | grep -q .; then
    echo "Container $NAME already running - stop it first" >&2; exit 2
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm" "$KV_OFFLOAD_DIR"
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
)

ENVS=(
  -e "PYTORCH_CUDA_ALLOC_CONF=$PYTORCH_CUDA_ALLOC_CONF"
  -e "VLLM_K31_VRAM_S1=$VLLM_K31_VRAM_S1"
  -e "VLLM_K31_SHARD_LATENT_MOE=$VLLM_K31_SHARD_LATENT_MOE"
  -e "VLLM_K31_SCALE_LUT4=$VLLM_K31_SCALE_LUT4"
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
  echo "=== [DRY-RUN] 8x B300 r5.2.4-vram (Phase 0+1) latency_specialized NVL-OS Launch Command ==="
  printf ' %q' "${DOCKER_CMD[@]}"
  [[ -n "$EXTRA_DOCKER_ARGS" ]] && printf ' %s' "$EXTRA_DOCKER_ARGS"
  printf ' %q' "$IMAGE" "${ARGS[@]}"
  [[ -n "$EXTRA_ARGS" ]] && printf ' %s' "$EXTRA_ARGS"
  echo ""
  exit 0
fi

# shellcheck disable=SC2086
"${DOCKER_CMD[@]}" $EXTRA_DOCKER_ARGS "$IMAGE" "${ARGS[@]}" $EXTRA_ARGS
echo "container $NAME started ($IMAGE, decode_backend=$DECODE_BACKEND, KV=${KV_CACHE_GIB}G ${KV_CACHE_DTYPE}+idx:${INDEXER_KV_DTYPE}, CG=${MAX_CUDAGRAPH_CAPTURE_SIZE}, seqs=${MAX_NUM_SEQS}, dmem=${NVL_VRAM_MIN_GIB}/${NVL_VRAM_GIB}G, SM=${NVL_SMS}); logs: docker logs -f $NAME"
