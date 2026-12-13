#!/usr/bin/env bash
# Production / serving launcher for Kimi-K3.1-Pro MoET Hybrid r9 on supermicro-01
# (8x RTX PRO 6000 Blackwell sm_120 + 2x EPYC 9354 znver4, 16x 4-core CCDs, 1.5 TiB RAM).
#
# r9 upgrades over r8 (/opt/moet/run-k31-hybrid.sh):
#   - FUSED_MOE=1 default (requires r9 kMaxExpertIds=512 fix in b12x_moe_fused_k31_sm120.cu)
#   - CPU_TIER_NICE=-15 default (eliminates 18-447 ms preemption tail stalls on pool/dispatcher cores)
#   - WARM_ALL_TILES=1 default (eliminates 2.4-7.3 s cold b12x CuTeDSL JIT stalls on T=9..1151)
#   - PREFILL_FAST_PLAN=1 default (eliminates per-layer bincount syncs & pageable H2D overhead)
#   - KV_OFFLOAD=0|phase0|compact toggle (RAM + /data/kvcache NVMe tiered prefix offload)
#   - DRAFT_KV_BLOCK_SIZE / DRAFT_DCP_SIZE toggles (DSpark KV padding reduction)
#   - Pre-launch NUMA cache drop + memory compaction + kthread isolation + vm.zone_reclaim_mode=1
#     (prevents the 48.0 GiB / 51.5 GB cross-NUMA Node 0 store spill on Ranks 4-7)
#   - Safe --dry-run mode to inspect exact docker command & host prep without modifying anything.
#
# Examples:
#   ./run-k31-hybrid-r9.sh --dry-run                                        # print exact launch plan
#   WAIT_READY=1 ./run-k31-hybrid-r9.sh                                     # default r9 serving on 127.0.0.1:8031
#   KV_OFFLOAD=compact KV_OFFLOAD_CPU_GB=64 ./run-k31-hybrid-r9.sh          # compact NUMA-1 RAM + /data/kvcache NVMe
#   KV_OFFLOAD=phase0  KV_OFFLOAD_CPU_GB=32 ./run-k31-hybrid-r9.sh          # Phase 0 TieringOffloadingSpec validation
#   MAX_NUM_BATCHED_TOKENS=4096 ./run-k31-hybrid-r9.sh                      # 4K prefill chunk (+35-55% cold prefill; verify VRAM fit!)
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "ERROR: Unknown argument: $arg (configure via env vars or pass --dry-run)" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

IMAGE="${IMAGE:-vllm-moet-sm120:k31-hybrid-r9}"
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

# CPU-tier & placement tuning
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

# r9 core feature toggles
FUSED_MOE="${FUSED_MOE:-1}"
CPU_TIER_NICE="${CPU_TIER_NICE:--15}"
WARM_ALL_TILES="${WARM_ALL_TILES:-1}"
PREFILL_FAST_PLAN="${PREFILL_FAST_PLAN:-1}"

# KV / EXL3 / DCP / Speculative decoding toggles
TRELLIS_KV="${TRELLIS_KV:-1}"
DRAFT_TRELLIS_KV="${DRAFT_TRELLIS_KV:-$TRELLIS_KV}"
EXL3="${EXL3:-1}"
FP4_INDEXER="${FP4_INDEXER:-1}"
DCP_SIZE="${DCP_SIZE:-8}"
DCP_COMM_BACKEND="${DCP_COMM_BACKEND:-a2a}"
DCP_Q_REPLICATE="${DCP_Q_REPLICATE:-1}"
DRAFT_DCP_SIZE="${DRAFT_DCP_SIZE:-1}"
# DRAFT_KV_BLOCK_SIZE: unset/0 = upstream (1024); "auto" or "4096" packs 5 DSpark draft layers
# into 4096-tok blocks inside the existing 11.75 MB BLHNC stride (reclaims ~4.20 GiB/GPU VRAM
# while keeping DRAFT_DCP_SIZE=1, since TritonMLA rejects causal multi-token decode at DCP=8).
DRAFT_KV_BLOCK_SIZE="${DRAFT_KV_BLOCK_SIZE:-}"
PREFILL_PIPE="${PREFILL_PIPE:-1}"
SEVEN_CORE="${SEVEN_CORE:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-1.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"

# NOTE (4096 prefill upgrade):
# Raising MAX_NUM_BATCHED_TOKENS=2048 -> 4096 halves per-token missing-expert PCIe H2D volume
# (~535 missing experts/4K vs 2x490=980 for 2x2K -> +35-55% cold prefill, ~220 -> ~300-340 tok/s).
# Requires ~1.2-1.5 GiB extra transient workspace/activations; validate peak VRAM fit against the
# ~2.51 GiB live headroom + 1.8 GiB KV surplus (or pair with DRAFT_DCP_SIZE=8 / EXL3 K5 mixed).
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"

# KV Offload toggles (0 | phase0 | compact)
KV_OFFLOAD="${KV_OFFLOAD:-0}"
KV_OFFLOAD_DIR="${KV_OFFLOAD_DIR:-/data/kvcache}"
# Safe RAM defaults: phase0 raw BLHNC <= 32 GiB symmetric (16 GiB/NUMA node); compact NUMA-1 <= 64 GiB.
if [[ "$KV_OFFLOAD" == "compact" ]]; then
  KV_OFFLOAD_CPU_GB="${KV_OFFLOAD_CPU_GB:-64}"
else
  KV_OFFLOAD_CPU_GB="${KV_OFFLOAD_CPU_GB:-32}"
fi
KV_OFFLOAD_FS_GB="${KV_OFFLOAD_FS_GB:-1536}"
KV_OFFLOAD_STAGING_MB="${KV_OFFLOAD_STAGING_MB:-128}"
KV_OFFLOAD_READ_THREADS="${KV_OFFLOAD_READ_THREADS:-4}"
KV_OFFLOAD_WRITE_THREADS="${KV_OFFLOAD_WRITE_THREADS:-2}"
KV_OFFLOAD_RETENTION_INTERVAL="${KV_OFFLOAD_RETENTION_INTERVAL:-}"

PCIE_IPC="${PCIE_IPC:-1}"
ROUTES="${ROUTES:-0}"
SPEC_TOKENS="${SPEC_TOKENS:-2}"
DRAFT_DIR="${DRAFT_DIR:-/data/models/Kimi-K3.1-Pro-DSpark-preview}"
DRAFT_ATTENTION_BACKEND="${DRAFT_ATTENTION_BACKEND:-TRITON_MLA}"
DRAFT_QUANTIZATION="${DRAFT_QUANTIZATION:-}"

# Host NUMA / kthread / PCIe pre-launch controls
DROP_CACHES="${DROP_CACHES:-1}"
COMPACT_MEMORY="${COMPACT_MEMORY:-1}"
BOOT_ZONE_RECLAIM="${BOOT_ZONE_RECLAIM:-1}"
POST_BOOT_DROP_CACHES="${POST_BOOT_DROP_CACHES:-1}"
POST_BOOT_RENICE="${POST_BOOT_RENICE:-1}"
PREP_KTHREADS="${PREP_KTHREADS:-1}"
CHECK_PCIE="${CHECK_PCIE:-1}"
NODE0_KTHREAD_CPUS="${NODE0_KTHREAD_CPUS:-8,16,24}"
NODE1_KTHREAD_CPUS="${NODE1_KTHREAD_CPUS:-40,48,56}"
KHUGE_CPUS="${KHUGE_CPUS:-24,56}"

WAIT_READY="${WAIT_READY:-0}"
BOOT_TIMEOUT_S="${BOOT_TIMEOUT_S:-1200}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"

case "$KV_OFFLOAD" in
  0|phase0|compact) ;;
  *) echo "ERROR: Invalid KV_OFFLOAD='$KV_OFFLOAD' (expected 0|phase0|compact)" >&2; exit 2 ;;
esac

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

# Asset & container prerequisite checks
[[ -f "$MODEL_DIR/config.json" ]] || { echo "Missing $MODEL_DIR/config.json" >&2; exit 2; }
[[ -f "$STORE/manifest.json" ]] || { echo "Missing $STORE/manifest.json" >&2; exit 2; }
[[ -f "$TABLES/k31_situ_gate.f32" && -f "$TABLES/b12x_layout_w13.npy" ]] || { echo "Missing tables in $TABLES" >&2; exit 2; }
if [[ "$DRY_RUN" == "0" ]]; then
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Missing image $IMAGE" >&2; exit 2; }
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "Container $NAME already exists (stop/rm it first)" >&2
    exit 2
  fi
fi

STORE_RESIDENTS=0
[[ -f "$MODEL_DIR/STRIPPED.json" ]] && STORE_RESIDENTS=1

# Optional read-only PCIe readiness check
if [[ "$CHECK_PCIE" == "1" && -x "$SCRIPT_DIR/tune-pcie-k31.sh" ]]; then
  if ! "$SCRIPT_DIR/tune-pcie-k31.sh" --check >/dev/null 2>&1; then
    echo "WARNING: PCIe tuning not yet applied (GPU1 10BitTagReq- or MRRS != 4096 B). Run '$SCRIPT_DIR/tune-pcie-k31.sh --apply' before launching while GPUs are idle." >&2
  fi
fi

# Pre-launch host prep: kthread isolation + vm.zone_reclaim_mode=1 + drop_caches + NUMA 0/1 compaction
run_host_prep() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== [DRY-RUN] Pre-launch Host Prep ==="
    if [[ "$PREP_KTHREADS" == "1" ]]; then
      echo "  pin kcompactd0/kswapd0 -> ${NODE0_KTHREAD_CPUS}; kcompactd1/kswapd1 -> ${NODE1_KTHREAD_CPUS}; khugepaged -> ${KHUGE_CPUS}"
    fi
    [[ "$BOOT_ZONE_RECLAIM" == "1" ]] && echo "  sysctl -w vm.zone_reclaim_mode=1   # prevents FOLL_LONGTERM CMA spill of Ranks 4-7 onto Node 0"
    [[ "$DROP_CACHES" == "1"       ]] && echo "  sync && echo 3 > /proc/sys/vm/drop_caches"
    [[ "$COMPACT_MEMORY" == "1"    ]] && echo "  echo 1 > /proc/sys/vm/compact_memory"
    return 0
  fi

  if [[ "$PREP_KTHREADS" == "1" ]]; then
    for pair in "kcompactd0:${NODE0_KTHREAD_CPUS}" "kswapd0:${NODE0_KTHREAD_CPUS}" \
                "kcompactd1:${NODE1_KTHREAD_CPUS}" "kswapd1:${NODE1_KTHREAD_CPUS}" \
                "khugepaged:${KHUGE_CPUS}"; do
      local kn="${pair%%:*}" kc="${pair#*:}"
      for pid in $(pgrep -x "$kn" 2>/dev/null || true); do
        taskset -a -cp "$kc" "$pid" >/dev/null 2>&1 || true
      done
    done
  fi
  if [[ "$BOOT_ZONE_RECLAIM" == "1" ]]; then
    sysctl -w vm.zone_reclaim_mode=1 >/dev/null
  fi
  if [[ "$DROP_CACHES" == "1" ]]; then
    sync
    echo 3 > /proc/sys/vm/drop_caches
  fi
  if [[ "$COMPACT_MEMORY" == "1" ]]; then
    echo 1 > /proc/sys/vm/compact_memory
  fi
}

run_host_prep
[[ "$DRY_RUN" == "0" ]] && mkdir -p "$CACHE_DIR"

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
  -e "VLLM_MOET_K31_CPU_TIER_NICE=$CPU_TIER_NICE"
  -e "VLLM_MOET_K31_CPU_TIER_WARM_ALL_TILES=$WARM_ALL_TILES"
  -e "VLLM_MOET_K31_PREFILL_FAST_PLAN=$PREFILL_FAST_PLAN"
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

if [[ -n "$DRAFT_KV_BLOCK_SIZE" ]]; then
  ENVS+=(-e "VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE=$DRAFT_KV_BLOCK_SIZE")
fi

if [[ "$EXL3" == "1" ]]; then
  [[ -f "$EXL3_DIR/replicated.safetensors" && -f "$EXL3_DIR/rank0.safetensors" ]] || { echo "Missing EXL3 pack in $EXL3_DIR" >&2; exit 2; }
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

# Tiered KV Offload configuration (RAM + /data/kvcache NVMe)
if [[ "$KV_OFFLOAD" != "0" ]]; then
  [[ -d "$KV_OFFLOAD_DIR" ]] || { echo "Missing KV offload directory $KV_OFFLOAD_DIR" >&2; exit 2; }
  MOUNTS+=(-v "$KV_OFFLOAD_DIR:/kvcache")
  KV_CPU_BYTES=$(( KV_OFFLOAD_CPU_GB * 1073741824 ))
  KV_FS_BYTES=$(( KV_OFFLOAD_FS_GB * 1073741824 ))
  if [[ "$KV_OFFLOAD" == "phase0" ]]; then
    KV_TRANSFER_JSON="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"TieringOffloadingSpec\",\"cpu_bytes_to_use\":${KV_CPU_BYTES},\"eviction_policy\":\"arc\",\"secondary_tiers\":[{\"type\":\"fs\",\"root_dir\":\"/kvcache\",\"max_disk_bytes\":${KV_FS_BYTES},\"n_read_threads\":${KV_OFFLOAD_READ_THREADS},\"n_write_threads\":${KV_OFFLOAD_WRITE_THREADS}}]}}"
    RET_INT="${KV_OFFLOAD_RETENTION_INTERVAL:-8192}"
  else
    KV_STAGING_BYTES=$(( KV_OFFLOAD_STAGING_MB * 1048576 ))
    KV_TRANSFER_JSON="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"K31CompactTieringSpec\",\"spec_module_path\":\"k31_compact_kv_offload\",\"cpu_bytes_to_use\":${KV_CPU_BYTES},\"numa_node\":1,\"eviction_policy\":\"arc\",\"staging_bytes_per_rank\":${KV_STAGING_BYTES},\"fs_root_dir\":\"/kvcache\",\"fs_max_bytes\":${KV_FS_BYTES},\"fs_n_read_threads\":${KV_OFFLOAD_READ_THREADS},\"fs_n_write_threads\":${KV_OFFLOAD_WRITE_THREADS},\"fs_thread_nice\":10,\"fs_use_sched_batch\":true}}"
    RET_INT="${KV_OFFLOAD_RETENTION_INTERVAL:-0}"
  fi
  ARGS+=(--kv-transfer-config "$KV_TRANSFER_JSON")
  if [[ -n "$RET_INT" && "$RET_INT" != "0" ]]; then
    ARGS+=(--prefix-cache-retention-interval "$RET_INT")
  fi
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

echo "Launching $NAME ($IMAGE) on GPUs $GPUS: RESIDENT=$RESIDENT SPARE=$SPARE FUSED_MOE=$FUSED_MOE CPU_TIER_NICE=$CPU_TIER_NICE WARM_ALL_TILES=$WARM_ALL_TILES PREFILL_FAST_PLAN=$PREFILL_FAST_PLAN MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS KV_OFFLOAD=$KV_OFFLOAD(cpu=${KV_OFFLOAD_CPU_GB}GiB,fs=${KV_OFFLOAD_FS_GB}GiB) DRAFT_DCP_SIZE=$DRAFT_DCP_SIZE DRAFT_KV_BLOCK_SIZE=${DRAFT_KV_BLOCK_SIZE:-default} SPEC_TOKENS=$SPEC_TOKENS PLACEMENT=${PLACEMENT:-none}"

DOCKER_CMD=(
  docker run -d --init --name "$NAME" --restart no
  --gpus "\"device=${GPUS}\"" --ipc host --cap-add SYS_NICE
  --ulimit memlock=-1:-1 --ulimit stack=67108864
  "${PORTS[@]}" "${MOUNTS[@]}" "${ENVS[@]}"
)

if [[ "$DRY_RUN" == "1" ]]; then
  echo "=== [DRY-RUN] Docker Launch Command (NOT executed) ==="
  printf ' %q' "${DOCKER_CMD[@]}"
  [[ -n "$EXTRA_DOCKER_ARGS" ]] && printf ' %s' "$EXTRA_DOCKER_ARGS"
  printf ' %q' "$IMAGE" "${ARGS[@]}"
  [[ -n "$EXTRA_ARGS" ]] && printf ' %s' "$EXTRA_ARGS"
  echo ""
  exit 0
fi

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
      # Reclaim stale boot-time safetensors page cache (~108.8 GiB) so both NUMA nodes start balanced & free
      if [[ "$POST_BOOT_DROP_CACHES" == "1" ]]; then
        sync
        echo 3 > /proc/sys/vm/drop_caches
        echo "Post-boot page cache cleared (reclaimed boot safetensors cache)."
      fi
      if [[ "$POST_BOOT_RENICE" == "1" && -x "$SCRIPT_DIR/tune-cpu-numa-k31.sh" ]]; then
        "$SCRIPT_DIR/tune-cpu-numa-k31.sh" --renice-live "$NAME" || true
      fi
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
