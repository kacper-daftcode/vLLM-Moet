#!/usr/bin/env bash
# Kimi-K3.1-Pro EXL3 (6-bpw dense + 100% GPU-resident Plan M3d EXL3 MoE) on 8x NVIDIA B300 (sm_103a, NVSwitch).
#
# 100% GPU-Resident Architecture (ZERO CPU hybrid, ZERO EWMA, ZERO DECODE_PCIE_SPLIT, ZERO PCIe Hypercube):
#   - Dense linears: k31-exl3-6bpw (~5.3 GiB/GPU vs 14.1 GiB BF16; 1-launch fused1 + dual-weight + cuBLAS tcgen05 prefill)
#   - Routed MoE:    k31-exl3-moe-m3d_573 (~123.5 GiB/GPU for ALL 896 experts/layer w/ --include-cold-store vs 168.4 GiB MXFP4)
#   - Collectives:   Native B300 NVSwitch FlashInfer mnnvl AllReduce + DCP8 a2a
#   - Speculation:   Inferact/Kimi-K3.1-Pro-DSpark GQA SW2048 (k<=7, VLLM_MOET_DRAFT_GQA_SPECIALIZED=1, RecoverSSM)
#   - Runtime:       Supports --runtime=nvl (DOCKER_RUNTIME=nvl) for NVL-OS managed launch!
#
# Examples:
#   MODEL_DIR=/data/models/Kimi-K3.1-Pro ./docker/b300/run-k31-exl3.sh --dry-run
#   DOCKER_RUNTIME=nvl EXL3_DIR=/data/packs/k31-exl3-sm120/k31-exl3-6bpw \
#     EXL3_MOE_DIR=/data/packs/k31-exl3-sm120/k31-exl3-moe-m3d_573 ./docker/b300/run-k31-exl3.sh --dry-run
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: Unknown argument: $arg (configure via env vars or pass --dry-run)" >&2; exit 2 ;;
  esac
done

IMAGE="${IMAGE:-vllm-moet-b300:k31-exl3-sm103-r1}"
MODEL_DIR="${MODEL_DIR:-/data/models/Kimi-K3.1-Pro}"
EXL3_DIR="${EXL3_DIR:-/data/packs/k31-exl3-sm120/k31-exl3-6bpw}"
EXL3_MOE_DIR="${EXL3_MOE_DIR:-/data/packs/k31-exl3-sm120/k31-exl3-moe-m3d_573}"
CACHE_DIR="${CACHE_DIR:-/data/cache/vllm-k31-exl3}"
NAME="${NAME:-vllm-k31-exl3}"
PORT="${PORT:-8032}"
BIND="${BIND-127.0.0.1:}"
SERVED_NAME="${SERVED_NAME:-moonshotai/Kimi-K3.1-Pro}"
# shellcheck disable=SC2206
SERVED_NAMES=($SERVED_NAME)

# Optional Docker runtime (e.g. DOCKER_RUNTIME=nvl for NVL-OS managed 8x B300 container)
DOCKER_RUNTIME="${DOCKER_RUNTIME:-}"

# EXL3 Dense toggles (100% GPU-resident SM103a)
EXL3="${EXL3:-1}"
EXL3_FUSED1="${EXL3_FUSED1:-1}"
EXL3_DUAL="${EXL3_DUAL:-1}"
EXL3_SCATTER_ZERO="${EXL3_SCATTER_ZERO:-1}"
EXL3_L2_EF="${EXL3_L2_EF:-1}"
EXL3_SASS_K6="${EXL3_SASS_K6:-0}"         # 0 (default, fused1 1-launch) | 1/all | large
EXL3_SKIP_DRAFT="${EXL3_SKIP_DRAFT:-1}"   # 1: keep GQA DSpark drafter BF16 for DRAFT_GQA_SPECIALIZED=1

# EXL3 MoE toggles (100% GPU-resident SM103a, ZERO CPU hybrid!)
EXL3_MOE="${EXL3_MOE:-1}"
EXL3_MOE_ALL_RESIDENT="${EXL3_MOE_ALL_RESIDENT:-1}"  # 1: load ALL tiers (res+cold = 896/896) onto B300 HBM3e
EXL3_MOE_MAX_GB="${EXL3_MOE_MAX_GB:-}"               # "" = uncapped (all 896 experts = ~123.5 GiB/GPU)
EXL3_MOE_FUSED3="${EXL3_MOE_FUSED3:-1}"              # 1: 4-launch fused SM103a decode (REG<=64 STACK=0)
EXL3_MOE_PREFILL_BACKEND="${EXL3_MOE_PREFILL_BACKEND:-auto}"  # auto (sm_103a x4c cubins) | x4c | grouped_mm

# B300 Serving & Attention/KV/Speculative Decoding
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
PREFIX_MATCH_UNIT="${PREFIX_MATCH_UNIT:-128}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
DCP="${DCP:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-64}"
LOAD_FORMAT="${LOAD_FORMAT:-fastsafetensors}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-1}"
RUST_FRONTEND="${RUST_FRONTEND:-0}"

# GQA SW2048 DSpark drafter (Inferact/Kimi-K3.1-Pro-DSpark) + RecoverSSM
SPEC_TOKENS="${SPEC_TOKENS:-7}"
SPEC_METHOD="${SPEC_METHOD:-dspark}"
DRAFT_DIR="${DRAFT_DIR:-/data/models/Kimi-K3.1-Pro-DSpark}"
DRAFT_ATTENTION_BACKEND="${DRAFT_ATTENTION_BACKEND-}"
DRAFT_KV_CACHE_DTYPE="${DRAFT_KV_CACHE_DTYPE:-bfloat16}"
DRAFT_GQA_SPECIALIZED="${DRAFT_GQA_SPECIALIZED:-1}"
REJECTION_SAMPLE_METHOD="${REJECTION_SAMPLE_METHOD:-block}"
DRAFT_SAMPLE_METHOD="${DRAFT_SAMPLE_METHOD:-probabilistic}"
USE_RECOVERSSM="${USE_RECOVERSSM:-1}"

# Optional KV Offload (disk | off)
KV_OFFLOAD="${KV_OFFLOAD:-off}"
KV_OFFLOAD_GIB="${KV_OFFLOAD_GIB:-0}"
KV_OFFLOAD_DIR="${KV_OFFLOAD_DIR:-}"

EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

if [[ "$DRY_RUN" == "0" ]]; then
  [[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing $MODEL_DIR/config.json" >&2; exit 2; }
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Missing image $IMAGE" >&2; exit 2; }
  if docker ps -q -f name="^${NAME}$" -f status=running | grep -q .; then
    echo "Container $NAME already running - stop it first" >&2; exit 2
  fi
  mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"
fi

MOUNTS=(
  -v "$MODEL_DIR:/model:ro"
  -v "$CACHE_DIR/dot-cache:/root/.cache"
  -v "$CACHE_DIR/deep_gemm:/root/.deep_gemm"
)
ENVS=(
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -e VLLM_ALLREDUCE_USE_FLASHINFER=1
  -e VLLM_USE_V2_MODEL_RUNNER=1
  -e "VLLM_USE_RUST_FRONTEND=$RUST_FRONTEND"
  -e VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
  -e CUTE_DSL_CACHE_DIR=/root/.cache/cutedsl
  -e "VLLM_MOET_DRAFT_GQA_SPECIALIZED=$DRAFT_GQA_SPECIALIZED"
  # Explicitly keep all SM120 CPU-hybrid / PCIe-Hypercube knobs OFF on B300 NVSwitch!
  -e VLLM_MOET_K31_CPU_TIER=0
  -e VLLM_MOET_K31_DECODE_PCIE_SPLIT=0
  -e VLLM_MOET_K31_PCIE_IPC_AG=0
  -e VLLM_MOET_K31_DCP_HYPERCUBE=0
)

if [[ "$EXL3" == "1" ]]; then
  if [[ "$DRY_RUN" == "0" ]]; then
    [[ -f "$EXL3_DIR/replicated.safetensors" && -f "$EXL3_DIR/rank0.safetensors" ]] || {
      echo "Missing EXL3 dense pack in $EXL3_DIR" >&2; exit 2
    }
  fi
  MOUNTS+=(-v "$EXL3_DIR:/exl3:ro")
  ENVS+=(
    -e VLLM_MOET_K31_EXL3=1
    -e VLLM_MOET_K31_EXL3_DIR=/exl3
    -e "VLLM_MOET_K31_EXL3_FUSED1=$EXL3_FUSED1"
    -e "VLLM_MOET_K31_EXL3_DUAL=$EXL3_DUAL"
    -e "VLLM_MOET_K31_EXL3_SCATTER_ZERO=$EXL3_SCATTER_ZERO"
    -e "VLLM_MOET_K31_EXL3_L2_EF=$EXL3_L2_EF"
    -e "VLLM_MOET_K31_EXL3_SASS_K6=$EXL3_SASS_K6"
    -e "VLLM_MOET_K31_EXL3_SKIP_DRAFT=$EXL3_SKIP_DRAFT"
  )
fi

if [[ "$EXL3_MOE" == "1" && -n "$EXL3_MOE_DIR" ]]; then
  if [[ "$DRY_RUN" == "0" ]]; then
    [[ -f "$EXL3_MOE_DIR/rank0/layer01.exl3" ]] || {
      echo "Missing EXL3 MoE pack ($EXL3_MOE_DIR/rank0/layer01.exl3)" >&2; exit 2
    }
  fi
  MOUNTS+=(-v "$EXL3_MOE_DIR:/exl3_moe:ro")
  ENVS+=(
    -e VLLM_MOET_K31_EXL3_MOE_DIR=/exl3_moe
    -e "VLLM_MOET_K31_EXL3_MOE_ALL_RESIDENT=$EXL3_MOE_ALL_RESIDENT"
    -e "VLLM_MOET_K31_EXL3_MOE_FUSED3=$EXL3_MOE_FUSED3"
    -e "VLLM_MOET_K31_EXL3_PREFILL_BACKEND=$EXL3_MOE_PREFILL_BACKEND"
  )
  [[ -n "$EXL3_MOE_MAX_GB" ]] && ENVS+=(-e "VLLM_MOET_K31_EXL3_MOE_MAX_GB=$EXL3_MOE_MAX_GB")
fi

ARGS=(
  --model /model
  --served-model-name "${SERVED_NAMES[@]}"
  --trust-remote-code
  --tensor-parallel-size 8
  --load-format "$LOAD_FORMAT"
  --no-enable-flashinfer-autotune
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --enable-prefix-caching --prefix-match-unit "$PREFIX_MATCH_UNIT"
  --reasoning-parser kimi_k3
  --tool-call-parser kimi_k3 --enable-auto-tool-choice
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
  --host 0.0.0.0 --port "$PORT"
)

[[ "$DCP" != "1" ]] && ARGS+=(--decode-context-parallel-size "$DCP" --dcp-comm-backend a2a)
[[ "$LANGUAGE_ONLY" == "1" ]] && ARGS+=(--language-model-only)
[[ -n "$INDEXER_KV_DTYPE" ]] && ARGS+=(--attention-config "{\"indexer_kv_dtype\":\"$INDEXER_KV_DTYPE\"}")

if [[ "$SPEC_TOKENS" != "0" ]]; then
  if [[ "$DRY_RUN" == "0" ]]; then
    [[ -f "$DRAFT_DIR/config.json" ]] || { echo "Missing draft config in $DRAFT_DIR" >&2; exit 2; }
  fi
  MOUNTS+=(-v "$DRAFT_DIR:/draft:ro")
  DRAFT_OPTS=""
  [[ -n "$DRAFT_ATTENTION_BACKEND" ]] && DRAFT_OPTS+="\"attention_backend\":\"$DRAFT_ATTENTION_BACKEND\","
  [[ -n "$DRAFT_KV_CACHE_DTYPE" ]] && DRAFT_OPTS+="\"kv_cache_dtype\":\"$DRAFT_KV_CACHE_DTYPE\","
  [[ -n "$REJECTION_SAMPLE_METHOD" ]] && DRAFT_OPTS+="\"rejection_sample_method\":\"$REJECTION_SAMPLE_METHOD\","
  ARGS+=(--speculative-config
    "{\"model\":\"/draft\",\"method\":\"${SPEC_METHOD}\",\"num_speculative_tokens\":${SPEC_TOKENS},${DRAFT_OPTS}\"draft_sample_method\":\"${DRAFT_SAMPLE_METHOD}\"}")
  [[ "$USE_RECOVERSSM" == "1" ]] && ARGS+=(--use-replayssm)
fi

if [[ "$KV_OFFLOAD" == "disk" && "$KV_OFFLOAD_GIB" -gt 0 && -n "$KV_OFFLOAD_DIR" ]]; then
  [[ "$DRY_RUN" == "0" ]] && mkdir -p "$KV_OFFLOAD_DIR"
  MOUNTS+=(-v "$KV_OFFLOAD_DIR:$KV_OFFLOAD_DIR")
  PER_RANK_BYTES=$(( KV_OFFLOAD_GIB * 1024 * 1024 * 1024 / 8 ))
  ARGS+=(--kv-transfer-config
    "{\"kv_connector\":\"SimpleCPUOffloadConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"kv_offload_backend\":\"disk\",\"disk_path\":\"$KV_OFFLOAD_DIR/k31_exl3\",\"disk_capacity_bytes\":$PER_RANK_BYTES,\"disk_buffer_slots\":16,\"use_page_cache\":true,\"lazy_offload\":true}}")
fi

PUBLISH=()
if [[ -z "$BIND" ]]; then
  PUBLISH+=(-p "${PORT}:${PORT}")
else
  for prefix in $BIND; do PUBLISH+=(-p "${prefix}${PORT}:${PORT}"); done
fi

DOCKER_CMD=(
  docker run -d --init --name "$NAME" --restart no
  --gpus all --ipc host --cap-add SYS_NICE
  --ulimit memlock=-1:-1 --ulimit stack=67108864
)
[[ -n "$DOCKER_RUNTIME" ]] && DOCKER_CMD+=(--runtime "$DOCKER_RUNTIME")
DOCKER_CMD+=("${PUBLISH[@]}" "${MOUNTS[@]}" "${ENVS[@]}")

if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== [DRY-RUN] 8x B300 SM103a EXL3 Launch Command (NOT executed) ==="
  printf ' %q' "${DOCKER_CMD[@]}"
  [[ -n "$EXTRA_DOCKER_ARGS" ]] && printf ' %s' "$EXTRA_DOCKER_ARGS"
  printf ' %q' "$IMAGE" "${ARGS[@]}"
  [[ -n "$EXTRA_ARGS" ]] && printf ' %s' "$EXTRA_ARGS"
  echo ""
  exit 0
fi

# shellcheck disable=SC2086
"${DOCKER_CMD[@]}" $EXTRA_DOCKER_ARGS "$IMAGE" "${ARGS[@]}" $EXTRA_ARGS
echo "container $NAME started ($IMAGE); logs: docker logs -f $NAME"
