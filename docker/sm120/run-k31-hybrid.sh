#!/usr/bin/env bash
# Production / serving launcher for Kimi-K3.1-Pro MoET Hybrid on supermicro-01
# (8x RTX PRO 6000 Blackwell sm_120 + 2x EPYC 9354 znver4, 16x 4-core CCDs, 1.5 TiB RAM).
#
# The default r6 image adds deterministic 8-rank lockstep slot management (EWMA+hysteresis),
# batched multi-layer GPU promoter (-131 MiB VRAM, <0.3 ms host hook), zero-PCIe D2D prefill
# warming, and non-uniform bucketed per-layer slot allocation (on top of r5's SwapAB PV scale fix).
# IMAGE can still be overridden for a comparison or rollback (e.g. IMAGE=vllm-moet-sm120:k31-hybrid-r5).
#
# Examples:
#   /opt/moet/run-k31-hybrid.sh                              # serve on 127.0.0.1:8031 (auto-uses bucketed placement if present)
#   WAIT_READY=1 /opt/moet/run-k31-hybrid.sh                 # wait until /health == 200
#   ROUTES=1 PLACEMENT=none /opt/moet/run-k31-hybrid.sh      # enable --enable-return-routed-experts for trace collection
#   SPEC_TOKENS=4 /opt/moet/run-k31-hybrid.sh                # enable DSpark speculative decoding (k=4, capture size <= 8)
set -euo pipefail

IMAGE="${IMAGE:-vllm-moet-sm120:k31-hybrid-r8}"
MODEL_DIR="${MODEL_DIR:-/data/models/Kimi-K3.1-Pro}"
STORE="${STORE:-/data/packs/k31-hybrid}"
EXL3_DIR="${EXL3_DIR:-/data/packs/k31-exl3-6bpw}"
TABLES="${TABLES:-/data/cache/k31-optests/compact-situ/tables}"
CACHE_DIR="${CACHE_DIR:-/data/cache/k31-vllm}"
NAME="${NAME:-k31-hybrid}"
PORT="${PORT:-8031}"
BIND="${BIND-127.0.0.1:}"
SERVED_NAME="${SERVED_NAME:-moonshotai/Kimi-K3.1-Pro}"

GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
TP="$(awk -F, '{print NF}' <<<"$GPUS")"

RESIDENT="${RESIDENT:-344}"
SPARE="${SPARE:-8}"
STORE_PINNED="${STORE_PINNED:-64}"
SCRATCH="${SCRATCH:-128}"
MAX_PROMOTIONS="${MAX_PROMOTIONS:-3}"
PROMOTE_WINDOW="${PROMOTE_WINDOW:-12}"
POLICY="${POLICY:-ewma}"
EWMA_DECAY="${EWMA_DECAY:-0.97}"
EWMA_HYST="${EWMA_HYST:-1.8}"
PROMOTE_COOLDOWN="${PROMOTE_COOLDOWN:-2}"
PREFILL_WARM="${PREFILL_WARM:-128}"
PREFILL_FP32="${PREFILL_FP32:-2}"
B12X_DET="${B12X_DET:-1}"
FAST_BF16="${FAST_BF16:-1}"
FAST_HOOK="${FAST_HOOK:-1}"
GPU_COPY="${GPU_COPY:-1}"
GPU_COPY_CTAS="${GPU_COPY_CTAS:-24}"
FAST_GEMV="${FAST_GEMV:-1}"
FAST_TOPK="${FAST_TOPK:-1}"
FAST_ATTN_RES="${FAST_ATTN_RES:-1}"
SHARD_LATENT_PROJS="${SHARD_LATENT_PROJS:-1}"
FUSED_MOE="${FUSED_MOE:-0}"
TRELLIS_KV="${TRELLIS_KV:-1}"
DRAFT_TRELLIS_KV="${DRAFT_TRELLIS_KV:-$TRELLIS_KV}"
EXL3="${EXL3:-1}"
FP4_INDEXER="${FP4_INDEXER:-1}"
DCP_SIZE="${DCP_SIZE:-8}"
DCP_COMM_BACKEND="${DCP_COMM_BACKEND:-a2a}"
DCP_Q_REPLICATE="${DCP_Q_REPLICATE:-1}"
DRAFT_DCP_SIZE="${DRAFT_DCP_SIZE:-1}"
PREFILL_PIPE="${PREFILL_PIPE:-1}"
SEVEN_CORE="${SEVEN_CORE:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-1.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
PCIE_IPC="${PCIE_IPC:-1}"
ROUTES="${ROUTES:-0}"
SPEC_TOKENS="${SPEC_TOKENS:-2}"
DRAFT_DIR="${DRAFT_DIR:-/data/models/Kimi-K3.1-Pro-DSpark-preview}"
DRAFT_ATTENTION_BACKEND="${DRAFT_ATTENTION_BACKEND:-TRITON_MLA}"
DRAFT_QUANTIZATION="${DRAFT_QUANTIZATION:-}"
DROP_CACHES="${DROP_CACHES:-1}"
WAIT_READY="${WAIT_READY:-0}"
BOOT_TIMEOUT_S="${BOOT_TIMEOUT_S:-1200}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

if [[ -z "${PLACEMENT+x}" ]]; then
  TOTAL_SLOTS=$(( RESIDENT + SPARE ))
  if [[ -f "$STORE/placement-${TOTAL_SLOTS}-buckets.json" ]]; then
    PLACEMENT="$STORE/placement-${TOTAL_SLOTS}-buckets.json"
  elif [[ -f "$STORE/placement-${RESIDENT}.json" ]]; then
    PLACEMENT="$STORE/placement-${RESIDENT}.json"
  elif [[ -f "$STORE/placement.json" ]]; then
    PLACEMENT="$STORE/placement.json"
  else
    PLACEMENT=""
  fi
elif [[ "$PLACEMENT" == "none" ]]; then
  PLACEMENT=""
fi

[[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing $MODEL_DIR/config.json" >&2; exit 2; }
[[ -f "$STORE/manifest.json" ]] || { echo "Missing $STORE/manifest.json" >&2; exit 2; }
[[ -f "$TABLES/k31_situ_gate.f32" && -f "$TABLES/b12x_layout_w13.npy" ]] || { echo "Missing tables in $TABLES" >&2; exit 2; }
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Missing image $IMAGE" >&2; exit 2; }
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Container $NAME already exists (stop/rm it first)" >&2
  exit 2
fi

STORE_RESIDENTS=0
[[ -f "$MODEL_DIR/STRIPPED.json" ]] && STORE_RESIDENTS=1

if [[ "$DROP_CACHES" == "1" ]]; then
  sync
  echo 3 > /proc/sys/vm/drop_caches
fi

mkdir -p "$CACHE_DIR"

MOUNTS=(
  -v "$MODEL_DIR:/model:ro"
  -v "$STORE:/store:ro"
  -v "$TABLES:/tables:ro"
  -v "$CACHE_DIR:/root/.cache"
)
ENVS=(
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -e VLLM_ALLREDUCE_USE_FLASHINFER=1
  -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_USE_RUST_FRONTEND=0
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_DEVICE_MAX_CONNECTIONS"
  -e NCCL_P2P_DISABLE=0
  -e NCCL_P2P_LEVEL=SYS
  -e VLLM_MOET_K31_CPU_TIER=1
  -e "VLLM_MOET_K31_CPU_TIER_RESIDENT=$RESIDENT"
  -e "VLLM_MOET_K31_CPU_TIER_SPARE=$SPARE"
  -e "VLLM_MOET_K31_CPU_TIER_STORE_PINNED=$STORE_PINNED"
  -e "VLLM_MOET_K31_CPU_TIER_SCRATCH=$SCRATCH"
  -e "VLLM_MOET_K31_CPU_TIER_MAX_PROMOTIONS=$MAX_PROMOTIONS"
  -e "VLLM_MOET_K31_CPU_TIER_PROMOTE_WINDOW=$PROMOTE_WINDOW"
  -e "VLLM_MOET_K31_CPU_TIER_POLICY=$POLICY"
  -e "VLLM_MOET_K31_CPU_TIER_EWMA_DECAY=$EWMA_DECAY"
  -e "VLLM_MOET_K31_CPU_TIER_EWMA_HYST=$EWMA_HYST"
  -e "VLLM_MOET_K31_CPU_TIER_PROMOTE_COOLDOWN=$PROMOTE_COOLDOWN"
  -e "VLLM_MOET_K31_CPU_TIER_PREFILL_WARM=$PREFILL_WARM"
  -e "VLLM_MOET_K31_CPU_TIER_PREFILL_FP32=$PREFILL_FP32"
  -e "B12X_DYNAMIC_DETERMINISTIC_OUTPUT=$B12X_DET"
  -e VLLM_MOET_K31_CPU_TIER_TABLES=/tables
  -e VLLM_MOET_K31_CPU_TIER_STORE=/store
  -e VLLM_MOET_K31_CPU_TIER_STORE_DIRECT=1
  -e "VLLM_MOET_K31_CPU_TIER_STORE_RESIDENTS=$STORE_RESIDENTS"
  -e VLLM_MOET_K31_CPU_TIER_CCDS_PER_RANK=1
  -e VLLM_MOET_K31_CPU_TIER_POOL_SMT=1
  -e VLLM_MOET_K31_CPU_TIER_LOG=1
  -e MOE_B12X_PREFETCH_NEXT=1
  -e "MOE_B12X_FAST_BF16=$FAST_BF16"
  -e "VLLM_MOET_K31_CPU_TIER_FAST_HOOK=$FAST_HOOK"
  -e "VLLM_MOET_K31_CPU_TIER_GPU_COPY=$GPU_COPY"
  -e "VLLM_MOET_K31_CPU_TIER_GPU_COPY_CTAS=$GPU_COPY_CTAS"
  -e "VLLM_MOET_K31_FAST_GEMV=$FAST_GEMV"
  -e "VLLM_MOET_K31_FAST_TOPK=$FAST_TOPK"
  -e "VLLM_MOET_K31_FAST_ATTN_RES=$FAST_ATTN_RES"
  -e "VLLM_MOET_K31_SHARD_LATENT_PROJS=$SHARD_LATENT_PROJS"
  -e "VLLM_MOET_K31_FUSED_MOE=$FUSED_MOE"
  -e "VLLM_MOET_K31_TRELLIS_KV=$TRELLIS_KV"
  -e "VLLM_MOET_K31_DRAFT_TRELLIS_KV=$DRAFT_TRELLIS_KV"
  -e "VLLM_MOET_K31_PREFILL_PIPE=$PREFILL_PIPE"
  -e "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=${FI_WS_BYTES:-134217728}"
)

if [[ "$EXL3" == "1" ]]; then
  [[ -f "$EXL3_DIR/replicated.safetensors" && -f "$EXL3_DIR/rank0.safetensors" ]] || { echo "Missing EXL3 6bpw pack in $EXL3_DIR" >&2; exit 2; }
  MOUNTS+=(-v "$EXL3_DIR:/exl3:ro")
  ENVS+=(-e VLLM_MOET_K31_EXL3=1 -e VLLM_MOET_K31_EXL3_DIR=/exl3)
fi

if [[ "$SEVEN_CORE" == "1" && "$TP" == "8" ]]; then
  ENVS+=(
    -e "VLLM_MOET_K31_CPU_TIER_RANK_CPUS=1-7;9-15;17-23;25-31;33-39;41-47;49-55;57-63"
    -e "VLLM_MOET_K31_CPU_TIER_RANK_DISPATCHERS=64,72,80,88,96,104,112,120"
    -e "VLLM_MOET_K31_CPU_TIER_RANK_MAIN_CPUS=0,8,16,24,32,40,48,56"
    -e "VLLM_MOET_K31_CPU_TIER_RANK_OTHER_CPUS=0;8;16;24;32;40;48;56"
  )
fi

if [[ "$PCIE_IPC" == "1" ]]; then
  ENVS+=(
    -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
    -e VLLM_MOET_K31_CPU_TIER_PCIE_IPC_REBIND=1
    -e VLLM_MOET_K31_CPU_TIER_PCIE_IPC_WIDTHS=3584
    -e VLLM_MOET_K31_CPU_TIER_TAIL_TIER2=1
  )
fi

if [[ -n "$PLACEMENT" ]]; then
  [[ -f "$PLACEMENT" ]] || { echo "Missing placement file $PLACEMENT" >&2; exit 2; }
  MOUNTS+=(-v "$PLACEMENT:/placement.json:ro")
  ENVS+=(-e VLLM_MOET_K31_CPU_TIER_PLACEMENT=/placement.json)
fi

ARGS=(
  --model /model
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --tensor-parallel-size "$TP"
  --no-enable-flashinfer-autotune
  --kv-cache-dtype fp8
  --enable-prefix-caching
  --enable-auto-tool-choice
  --tool-call-parser kimi_k3
  --reasoning-parser kimi_k3
  --language-model-only
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --moe-backend b12x
  --max-cudagraph-capture-size 8
  --host 0.0.0.0
  --port "$PORT"
)

if (( DCP_SIZE > 1 )); then
  ARGS+=(--decode-context-parallel-size "$DCP_SIZE")
  if [[ -n "$DCP_COMM_BACKEND" ]]; then
    ARGS+=(--dcp-comm-backend "$DCP_COMM_BACKEND")
  fi
  if [[ "$DCP_Q_REPLICATE" == "1" ]]; then
    ARGS+=(--dcp-q-replicate)
  fi
fi

if [[ "$FP4_INDEXER" == "1" ]]; then
  ARGS+=(--attention-config '{"indexer_kv_dtype":"mxfp4"}')
fi

if [[ "$ROUTES" == "1" ]]; then
  ARGS+=(--enable-return-routed-experts)
fi

if (( SPEC_TOKENS > 0 )); then
  [[ -f "$DRAFT_DIR/config.json" ]] || { echo "Missing draft config in $DRAFT_DIR" >&2; exit 2; }
  MOUNTS+=(-v "$DRAFT_DIR:/draft:ro")
  SPEC_JSON="{\"method\":\"dspark\",\"model\":\"/draft\",\"num_speculative_tokens\":${SPEC_TOKENS},\"draft_tensor_parallel_size\":${TP},\"rejection_sample_method\":\"block\",\"draft_sample_method\":\"probabilistic\""
  if (( DCP_SIZE > 1 )) && [[ -n "$DRAFT_DCP_SIZE" ]]; then
    SPEC_JSON+=",\"draft_decode_context_parallel_size\":${DRAFT_DCP_SIZE}"
  fi
  if [[ -n "$DRAFT_ATTENTION_BACKEND" ]]; then
    SPEC_JSON+=",\"attention_backend\":\"${DRAFT_ATTENTION_BACKEND}\""
  fi
  if [[ -n "$DRAFT_QUANTIZATION" ]]; then
    SPEC_JSON+=",\"quantization\":\"${DRAFT_QUANTIZATION}\""
  fi
  SPEC_JSON+="}"
  ARGS+=(--speculative-config "$SPEC_JSON" --use-replayssm)
  VERIFY_TOKS=$(( 1 + SPEC_TOKENS ))
  if [[ "$VERIFY_TOKS" != 1 && "$VERIFY_TOKS" != 2 && "$VERIFY_TOKS" != 4 && "$VERIFY_TOKS" != 8 && "$EXTRA_ARGS" != *cudagraph_capture_sizes* ]]; then
    ARGS+=(--compilation-config "{\"cudagraph_capture_sizes\":[1,2,${VERIFY_TOKS},4,8]}")
  fi
fi

PORTS=()
if [[ -z "$BIND" ]]; then
  PORTS+=(-p "${PORT}:${PORT}")
else
  for prefix in $BIND; do
    PORTS+=(-p "${prefix}${PORT}:${PORT}")
  done
fi

echo "Launching $NAME ($IMAGE) on GPUs $GPUS: RESIDENT=$RESIDENT SPARE=$SPARE STORE_PINNED=$STORE_PINNED STORE_RESIDENTS=$STORE_RESIDENTS POLICY=$POLICY(d=$EWMA_DECAY,h=$EWMA_HYST,cd=$PROMOTE_COOLDOWN) MAX_PROMOTIONS=$MAX_PROMOTIONS PREFILL_WARM=$PREFILL_WARM PREFILL_FP32=$PREFILL_FP32 B12X_DET=$B12X_DET PCIE_IPC=$PCIE_IPC SPEC_TOKENS=$SPEC_TOKENS TRELLIS_KV=$TRELLIS_KV DRAFT_TRELLIS_KV=$DRAFT_TRELLIS_KV EXL3=$EXL3 PLACEMENT=${PLACEMENT:-none}"
# shellcheck disable=SC2086
docker run -d --init --name "$NAME" --restart no \
  --gpus "\"device=${GPUS}\"" --ipc host --cap-add SYS_NICE \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  "${PORTS[@]}" "${MOUNTS[@]}" "${ENVS[@]}" $EXTRA_DOCKER_ARGS \
  "$IMAGE" "${ARGS[@]}" $EXTRA_ARGS

if [[ "$WAIT_READY" == "1" ]]; then
  t0=$(date +%s)
  while (( $(date +%s) - t0 < BOOT_TIMEOUT_S )); do
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)
    if [[ "$code" == "200" ]]; then
      echo "READY: $NAME serving on 127.0.0.1:${PORT} after $(( $(date +%s) - t0 ))s"
      exit 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
      echo "ERROR: container $NAME exited during startup:" >&2
      docker logs --tail 50 "$NAME" >&2 || true
      exit 3
    fi
    sleep 5
  done
  echo "ERROR: timeout waiting for $NAME after ${BOOT_TIMEOUT_S}s" >&2
  docker logs --tail 40 "$NAME" >&2 || true
  exit 5
fi
