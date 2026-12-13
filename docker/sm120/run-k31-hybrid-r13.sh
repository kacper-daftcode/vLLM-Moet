#!/usr/bin/env bash
# Production / serving launcher for Kimi-K3.1-Pro MoET Hybrid r13 on supermicro-01
# (8x RTX PRO 6000 Blackwell sm_120 + 2x EPYC 9354 znver4, 16x 4-core CCDs, 1.5 TiB RAM).
#
# r13 upgrades layered on top of r12 (all lossless / opt-in via env vars):
#   - Upgrade 1 (Opt-in, default EXL3_SASS_K6=0): Native C++ dlopen("libcuda.so.1") Driver-API
#     dispatch of 8 CUBIT_VERIFY=1 SM120 direct-SASS EXL3 K=6 cubins (0 | 1/all | large),
#     CUDA-graph capture-safe per-(device,ctx) cache, SHA256-verified pre-capture warmup,
#     0 link-time libcuda dependency, STACK:0 LOCAL:0.
#   - Upgrade 2 (Always-on lossless): True ~100% NUMA-1 page residency fix in
#     k31_compact_kv_offload.py (MPOL_PREFERRED default preserved -> 0 OOM risk; pre-pin
#     per-arena flock + fault_local_ptes + MPOL_PREFERRED|MOVE[|MOVE_ALL] BEFORE
#     cudaHostRegister + dedicated NUMA-local prefault thread + post-pin N0/N1 residency log).
#   - Upgrade 3 (100% Opt-in, default EXL3_MOE_DIR=""): Plan M3d/M3a EXL3 MoE runtime bundled
#     in /opt/vllm-moet/k31/cpu_tier (k31_exl3_moe_runtime.py, libk31_exl3_moe_sm120.so,
#     libk31_exl3_x4c_bridge.so, and 4 CUBIT_VERIFY=1 x4c cubins uk3/uk4/dk3/dk4).
#
# Examples:
#   /opt/moet/run-k31-hybrid-r13.sh --dry-run
#   WAIT_READY=1 /opt/moet/run-k31-hybrid-r13.sh
#   EXL3_SASS_K6=large /opt/moet/run-k31-hybrid-r13.sh --dry-run
#   EXL3_MOE_DIR=/data/packs/k31-exl3-moe-m3d_573 EXL3_MOE_MAX_GB=58.5 EXL3_MOE_DYN_SLOTS=48 \
#     /opt/moet/run-k31-hybrid-r13.sh --dry-run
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

IMAGE="${IMAGE:-vllm-moet-sm120:k31-hybrid-r13}"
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

# CPU-tier & placement tuning (RESIDENT=344 + SPARE=8 -> placement-352-buckets.json gives ~4.0 GiB
# = ~900K GPU KV tokens headroom for SCRATCH=256 + MAX_NUM_BATCHED_TOKENS=4608 + PREFILL_CPU_TAIL=1!)
RESIDENT="${RESIDENT:-344}"
SPARE="${SPARE:-8}"
STORE_PINNED="${STORE_PINNED:-64}"
SCRATCH="${SCRATCH:-256}"
POOL_SMT="${POOL_SMT:-0}"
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

# r9 core toggles
FUSED_MOE="${FUSED_MOE:-1}"
CPU_TIER_NICE="${CPU_TIER_NICE:--15}"
WARM_ALL_TILES="${WARM_ALL_TILES:-1}"
PREFILL_FAST_PLAN="${PREFILL_FAST_PLAN:-1}"

# r10 Track 1: Adaptive DSpark + Suffix Automaton + K3 FusedMarkov + Step 52/54 (100% lossless)
ADAPTIVE_SPEC="${ADAPTIVE_SPEC:-1}"
ADAPTIVE_POLICY="${ADAPTIVE_POLICY:-cost_opt}"
ADAPTIVE_CONF_THRESH="${ADAPTIVE_CONF_THRESH:-0.55}"
ADAPTIVE_MIN_K="${ADAPTIVE_MIN_K:-1}"
ADAPTIVE_MAX_K="${ADAPTIVE_MAX_K:-6}"
ADAPTIVE_MAX_BATCH_TOKENS="${ADAPTIVE_MAX_BATCH_TOKENS:-8}"
ADAPTIVE_MAX_SPEC_BATCH="${ADAPTIVE_MAX_SPEC_BATCH:-2}"
ADAPTIVE_SYNC_FRESH="${ADAPTIVE_SYNC_FRESH:-1}"
ADAPTIVE_SELECTIVE_SUFFIX_SYNC="${ADAPTIVE_SELECTIVE_SUFFIX_SYNC:-1}"
ADAPTIVE_SUFFIX_SYNC_BUDGET="${ADAPTIVE_SUFFIX_SYNC_BUDGET:-4}"
CB_SPEC_SCHEDULE="${CB_SPEC_SCHEDULE:-auto}" # auto | off | JSON e.g. [[1,1,6],[2,2,3],[3,4,0]]
SUFFIX_LOOKUP="${SUFFIX_LOOKUP:-1}"
FUSED_MARKOV="${FUSED_MARKOV:-1}"
FUSED_PREP="${FUSED_PREP:-1}"
FUSED_REJECT="${FUSED_REJECT:-1}"
CANDIDATE_MASK_BOUNDED="${CANDIDATE_MASK_BOUNDED:-1}"

# r10 Track 2: 64 MiB Hardware L2 Persist + SM120 L2::evict_first + Native SM120 KDA RecoverSSM (100% lossless)
L2_PERSIST_MB="${L2_PERSIST_MB:-64}"
FUSED_MOE_L2_EF="${FUSED_MOE_L2_EF:-1}"
EXL3_L2_EF="${EXL3_L2_EF:-1}"
NATIVE_KDA_SM120="${NATIVE_KDA_SM120:-1}"

# r10 Track 3: Hybrid CPU + PCIe Gen5 UVA Decode Split (100% lossless)
DECODE_PCIE_SPLIT="${DECODE_PCIE_SPLIT:-1}"
DECODE_PCIE_SPLIT_MIN_MISS="${DECODE_PCIE_SPLIT_MIN_MISS:-4}"
DECODE_PCIE_SPLIT_MAX="${DECODE_PCIE_SPLIT_MAX:-6}"
DECODE_PCIE_SPLIT_NUM="${DECODE_PCIE_SPLIT_NUM:-2}"
DECODE_PCIE_SPLIT_DEN="${DECODE_PCIE_SPLIT_DEN:-7}"
DECODE_PCIE_SPLIT_CTAS="${DECODE_PCIE_SPLIT_CTAS:-24}"
DECODE_PCIE_SPLIT_PRIO="${DECODE_PCIE_SPLIT_PRIO:-0}"

# r10 Track 4: Opt-in Tail-Skipping & Resident-Biased Routing (default 0 = 100% bit-exact lossless)
TAIL_SKIP_WEIGHT="${TAIL_SKIP_WEIGHT:-0.0}"
TAIL_SKIP_MAX_CPU="${TAIL_SKIP_MAX_CPU:-0}"
TAIL_SKIP_MIN_KEEP="${TAIL_SKIP_MIN_KEEP:-12}"
RESIDENT_BIAS="${RESIDENT_BIAS:-0.0}"

# r11 Prefill Turbo toggles (100% lossless: P1-P5)
NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
PREFILL_CPU_TAIL="${PREFILL_CPU_TAIL:-1}"
PREFILL_CPU_TAIL_MAX_M="${PREFILL_CPU_TAIL_MAX_M:-32}"
PREFILL_DSA_TOPK_LEN="${PREFILL_DSA_TOPK_LEN:-1}"
PREFILL_TRELLIS_FAST="${PREFILL_TRELLIS_FAST:-1}"
PREFILL_DCP_TOPK_SLICE="${PREFILL_DCP_TOPK_SLICE:-1}"
PREFILL_FUSED_ACC="${PREFILL_FUSED_ACC:-1}"
OFFLOAD_ASYNC_STORE="${OFFLOAD_ASYNC_STORE:-1}"
EXL3_PREFILL_MAX_T="${EXL3_PREFILL_MAX_T:-4608}"
PREFILL_PROFILE="${PREFILL_PROFILE:-0}"

# r12 toggles (tuned production defaults)
DSA_DIRECT_TOPK="${DSA_DIRECT_TOPK:-0}" # 0 on dual-socket PCIe (symm_mem DirectDCPTopKWorkspace requires NVLink)
FUSED_AR_RMSNORM="${FUSED_AR_RMSNORM:-0}" # 0: FlashInfer autotuned 96-128 CTA AR (6us) beats 1-8 CTA fused AR (12-16us)
DECODE_PROFILE="${DECODE_PROFILE:-0}"
KV_OFFLOAD_NUMA_MODE="${KV_OFFLOAD_NUMA_MODE:-auto_local}"

# r13 toggles (Upgrade 1: EXL3 SASS K=6, Upgrade 3: Opt-in Plan M3 EXL3 MoE + Hybrid EWMA MXFP4)
EXL3_SASS_K6="${EXL3_SASS_K6:-0}" # 0 (default) | 1 | all | large
EXL3_MOE_DIR="${EXL3_MOE_DIR:-}" # "" (default: stock MXFP4) | e.g. /data/packs/k31-exl3-moe-m3d_573
EXL3_MOE_PREFILL_BACKEND="${EXL3_MOE_PREFILL_BACKEND:-auto}"
EXL3_MOE_MAX_GB="${EXL3_MOE_MAX_GB:-}" # "" (uncapped) | e.g. 58.5 (with DYN_SLOTS=48 -> 66.51 GiB MoE, 775K KV)
EXL3_MOE_DYN_SLOTS="${EXL3_MOE_DYN_SLOTS:-0}" # 0 (static EXL3) | e.g. 48 (hybrid EWMA MXFP4 + PREFILL_WARM)
EXL3_DECODE_FAST="${EXL3_DECODE_FAST:-0}" # 0 (default) | 1 (opt-in L1 streams + L2 unified K3+K4 + L3 fused reduce)
EXL3_DECODE_STREAMS="${EXL3_DECODE_STREAMS:-}" # "" -> inherits EXL3_DECODE_FAST (0|1)
EXL3_DECODE_UNIFIED="${EXL3_DECODE_UNIFIED:-}" # "" -> inherits EXL3_DECODE_FAST (0|1)
EXL3_DECODE_FUSED_REDUCE="${EXL3_DECODE_FUSED_REDUCE:-}" # "" -> inherits EXL3_DECODE_FAST (0|1)
FUSED_MOE_DYN_CTAS="${FUSED_MOE_DYN_CTAS:-64}"
FUSED_MOE_OVERLAY_CTAS="${FUSED_MOE_OVERLAY_CTAS:-64}"

# r16 Decode-Turbo toggles (100% lossless: BF16 T=2 fix + DSA kv_a+wkv fusion + persistent repack + async adaptive ring)
FAST_GEMV_MIN_N="${FAST_GEMV_MIN_N:-128}"
FUSE_DSA_KV_WKV="${FUSE_DSA_KV_WKV:-1}"
DECODE_PCIE_SPLIT_REPACK_CTAS="${DECODE_PCIE_SPLIT_REPACK_CTAS:-160}"
PROMOTE_REPACK_CTAS="${PROMOTE_REPACK_CTAS:-32}"

# r17 Full-Stack Turbo toggles (100% lossless, zero weight repack)
PCIE_IPC_AG="${PCIE_IPC_AG:-0}" # 1: 3-stage 4+4 PCIe IPC AllGather replacing 26+ NCCL AllGather_RING
PCIE_IPC_AG_MAX_KB="${PCIE_IPC_AG_MAX_KB:-512}"
DCP_HYPERCUBE="${DCP_HYPERCUBE:-0}" # 1: 1-launch 3-level hypercube PIX->PHB->SYS DCP LSE reduce-scatter
EXL3_FUSED1="${EXL3_FUSED1:-0}" # 1: 1-launch fused SM120 EXL3 K=6 (1962->654 launches) + scatter-zero
EXL3_DUAL="${EXL3_DUAL:-0}" # 1: zero-requant dual-weight 1-launch for DSA q_a+g & q_b+wq_index
VRAM_RECLAIM="${VRAM_RECLAIM:-1}" # 1: triton_mla + Trellis flat scratch + warmup max-split (+0.83 GiB)
EXL3_MOE_FUSED3="${EXL3_MOE_FUSED3:-0}" # 1: 6->3 launches/layer EXL3 MoE fusion (-276 launches/step)
EXL3_SKIP_DRAFT="${EXL3_SKIP_DRAFT:-0}" # 1: skip EXL3 draft weights (for Inferact/Kimi-K3.1-Pro-DSpark GQA)

# KV / EXL3 / DCP / Speculative decoding toggles
TRELLIS_KV="${TRELLIS_KV:-1}"
DRAFT_TRELLIS_KV="${DRAFT_TRELLIS_KV:-$TRELLIS_KV}"
EXL3="${EXL3:-1}"
FP4_INDEXER="${FP4_INDEXER:-1}"
DCP_SIZE="${DCP_SIZE:-8}"
DCP_COMM_BACKEND="${DCP_COMM_BACKEND:-a2a}"
DCP_Q_REPLICATE="${DCP_Q_REPLICATE:-1}"
DRAFT_DCP_SIZE="${DRAFT_DCP_SIZE:-1}"
DRAFT_KV_BLOCK_SIZE="${DRAFT_KV_BLOCK_SIZE:-auto}"
PREFILL_PIPE="${PREFILL_PIPE:-1}"
SEVEN_CORE="${SEVEN_CORE:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-1.0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-1}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4608}"
LANGUAGE_ONLY="${LANGUAGE_ONLY:-0}" # 0: enable Kimi-K3.1-Pro MoonViT3d vision (~0.83 GiB); 1: --language-model-only
LIMIT_MM_PER_PROMPT="${LIMIT_MM_PER_PROMPT:-}" # optional JSON e.g. '{"image": 16}'

# KV Offload toggles (0 | phase0 | compact)
KV_OFFLOAD="${KV_OFFLOAD:-compact}"
KV_OFFLOAD_DIR="${KV_OFFLOAD_DIR:-/data/kvcache}"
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
if [[ "$ADAPTIVE_SPEC" == "1" ]]; then
  SPEC_TOKENS="${SPEC_TOKENS:-$ADAPTIVE_MAX_K}"
else
  SPEC_TOKENS="${SPEC_TOKENS:-2}"
fi
DRAFT_DIR="${DRAFT_DIR:-/data/models/Kimi-K3.1-Pro-DSpark-preview}"
DRAFT_ATTENTION_BACKEND="${DRAFT_ATTENTION_BACKEND-TRITON_MLA}"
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

case "$EXL3_SASS_K6" in
  0|1|all|large) ;;
  *) echo "ERROR: Invalid EXL3_SASS_K6='$EXL3_SASS_K6' (expected 0|1|all|large)" >&2; exit 2 ;;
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

if [[ "$CHECK_PCIE" == "1" && -x "$SCRIPT_DIR/tune-pcie-k31.sh" ]]; then
  if ! "$SCRIPT_DIR/tune-pcie-k31.sh" --check >/dev/null 2>&1; then
    echo "WARNING: PCIe tuning check reported non-optimal state. Run '$SCRIPT_DIR/tune-pcie-k31.sh --apply' while GPUs are idle." >&2
  fi
fi

run_host_prep() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "=== [DRY-RUN] Pre-launch Host Prep ==="
    [[ "$PREP_KTHREADS" == "1" ]] && echo "  pin kcompactd0/kswapd0 -> ${NODE0_KTHREAD_CPUS}; kcompactd1/kswapd1 -> ${NODE1_KTHREAD_CPUS}; khugepaged -> ${KHUGE_CPUS}"
    [[ "$BOOT_ZONE_RECLAIM" == "1" ]] && echo "  sysctl -w vm.zone_reclaim_mode=1"
    [[ "$DROP_CACHES" == "1" ]] && echo "  sync && echo 3 > /proc/sys/vm/drop_caches"
    [[ "$COMPACT_MEMORY" == "1" ]] && echo "  echo 1 > /proc/sys/vm/compact_memory"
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
  [[ "$BOOT_ZONE_RECLAIM" == "1" ]] && sysctl -w vm.zone_reclaim_mode=1 >/dev/null
  # Clean any orphaned K31CompactTieringSpec /dev/shm mmap files from a prior stopped container
  rm -f /dev/shm/vllm_k31_compact_*.mmap
  if [[ "$DROP_CACHES" == "1" ]]; then sync; echo 3 > /proc/sys/vm/drop_caches; fi
  if [[ "$COMPACT_MEMORY" == "1" ]]; then echo 1 > /proc/sys/vm/compact_memory; fi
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
  -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}"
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
  -e "VLLM_MOET_K31_CPU_TIER_POOL_SMT=$POOL_SMT"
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
  # r10 Track 1
  -e "VLLM_MOET_K31_ADAPTIVE_SPEC=$ADAPTIVE_SPEC"
  -e "VLLM_MOET_K31_ADAPTIVE_POLICY=$ADAPTIVE_POLICY"
  -e "VLLM_MOET_K31_ADAPTIVE_CONF_THRESH=$ADAPTIVE_CONF_THRESH"
  -e "VLLM_MOET_K31_ADAPTIVE_MIN_K=$ADAPTIVE_MIN_K"
  -e "VLLM_MOET_K31_ADAPTIVE_MAX_K=$ADAPTIVE_MAX_K"
  -e "VLLM_MOET_K31_ADAPTIVE_MAX_BATCH_TOKENS=$ADAPTIVE_MAX_BATCH_TOKENS"
  -e "VLLM_MOET_K31_ADAPTIVE_MAX_SPEC_BATCH=$ADAPTIVE_MAX_SPEC_BATCH"
  -e "VLLM_MOET_K31_ADAPTIVE_SYNC_FRESH=$ADAPTIVE_SYNC_FRESH"
  -e "VLLM_MOET_K31_ADAPTIVE_SELECTIVE_SUFFIX_SYNC=$ADAPTIVE_SELECTIVE_SUFFIX_SYNC"
  -e "VLLM_MOET_K31_ADAPTIVE_SUFFIX_SYNC_BUDGET=$ADAPTIVE_SUFFIX_SYNC_BUDGET"
  -e "VLLM_MOET_K31_SUFFIX_LOOKUP=$SUFFIX_LOOKUP"
  -e "VLLM_MOET_K31_FUSED_MARKOV=$FUSED_MARKOV"
  -e "VLLM_MOET_FUSED_PREP=$FUSED_PREP"
  -e "VLLM_MOET_FUSED_REJECT=$FUSED_REJECT"
  -e "VLLM_MOET_CANDIDATE_MASK_BOUNDED=$CANDIDATE_MASK_BOUNDED"
  # r10 Track 2
  -e "VLLM_MOET_K3_L2_PERSIST_MB=$L2_PERSIST_MB"
  -e "VLLM_MOET_K31_FUSED_MOE_L2_EF=$FUSED_MOE_L2_EF"
  -e "VLLM_MOET_K31_EXL3_L2_EF=$EXL3_L2_EF"
  -e "VLLM_MOET_K31_NATIVE_KDA_SM120=$NATIVE_KDA_SM120"
  # r10 Track 3
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT=$DECODE_PCIE_SPLIT"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_MIN_MISS=$DECODE_PCIE_SPLIT_MIN_MISS"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_MAX=$DECODE_PCIE_SPLIT_MAX"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_NUM=$DECODE_PCIE_SPLIT_NUM"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_DEN=$DECODE_PCIE_SPLIT_DEN"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_CTAS=$DECODE_PCIE_SPLIT_CTAS"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_PRIO=$DECODE_PCIE_SPLIT_PRIO"
  # r10 Track 4 (opt-in, default 0 = lossless)
  -e "VLLM_MOET_K31_TAIL_SKIP_WEIGHT=$TAIL_SKIP_WEIGHT"
  -e "VLLM_MOET_K31_TAIL_SKIP_MAX_CPU=$TAIL_SKIP_MAX_CPU"
  -e "VLLM_MOET_K31_TAIL_SKIP_MIN_KEEP=$TAIL_SKIP_MIN_KEEP"
  -e "VLLM_MOET_K31_RESIDENT_BIAS=$RESIDENT_BIAS"
  # r11 Prefill Turbo (P1-P6)
  -e "VLLM_MOET_K31_PREFILL_CPU_TAIL=$PREFILL_CPU_TAIL"
  -e "VLLM_MOET_K31_PREFILL_CPU_TAIL_MAX_M=$PREFILL_CPU_TAIL_MAX_M"
  -e "VLLM_MOET_K31_PREFILL_DSA_TOPK_LEN=$PREFILL_DSA_TOPK_LEN"
  -e "VLLM_MOET_K31_PREFILL_TRELLIS_FAST=$PREFILL_TRELLIS_FAST"
  -e "VLLM_MOET_K31_PREFILL_DCP_TOPK_SLICE=$PREFILL_DCP_TOPK_SLICE"
  -e "VLLM_MOET_K31_PREFILL_FUSED_ACC=$PREFILL_FUSED_ACC"
  -e "VLLM_MOET_K31_OFFLOAD_ASYNC_STORE=$OFFLOAD_ASYNC_STORE"
  -e "VLLM_MOET_K31_EXL3_PREFILL_MAX_T=$EXL3_PREFILL_MAX_T"
  -e "VLLM_MOET_K31_PREFILL_PROFILE=$PREFILL_PROFILE"
  # r12 L1 + L2
  -e "VLLM_MOET_K31_DSA_DIRECT_TOPK=$DSA_DIRECT_TOPK"
  -e "VLLM_MOET_K31_FUSED_AR_RMSNORM=$FUSED_AR_RMSNORM"
  -e "VLLM_MOET_K31_DECODE_PROFILE=$DECODE_PROFILE"
  # r13 Upgrade 1: SM120 Direct-SASS EXL3 K=6
  -e "VLLM_MOET_K31_EXL3_SASS_K6=$EXL3_SASS_K6"
  # r16 Upgrade 6: Decode-Turbo (BF16 min_n=128 + DSA kv_a+wkv fusion + persistent repack CTAs)
  -e "VLLM_MOET_K31_FAST_GEMV_MIN_N=$FAST_GEMV_MIN_N"
  -e "VLLM_MOET_K31_FUSE_DSA_KV_WKV=$FUSE_DSA_KV_WKV"
  -e "VLLM_MOET_K31_DECODE_PCIE_SPLIT_REPACK_CTAS=$DECODE_PCIE_SPLIT_REPACK_CTAS"
  -e "VLLM_MOET_K31_CPU_TIER_PROMOTE_REPACK_CTAS=$PROMOTE_REPACK_CTAS"
  # r17 Upgrade 7: PCIe IPC AllGather + DCP Hypercube + 1-Launch EXL3 K=6/Dual + VRAM Reclaim + EXL3 MoE 6->3
  -e "VLLM_MOET_K31_PCIE_IPC_AG=$PCIE_IPC_AG"
  -e "VLLM_MOET_K31_PCIE_IPC_AG_MAX_KB=$PCIE_IPC_AG_MAX_KB"
  -e "VLLM_MOET_K31_DCP_HYPERCUBE=$DCP_HYPERCUBE"
  -e "VLLM_MOET_K31_EXL3_FUSED1=$EXL3_FUSED1"
  -e "VLLM_MOET_K31_EXL3_DUAL=$EXL3_DUAL"
  -e "VLLM_MOET_K31_VRAM_RECLAIM=$VRAM_RECLAIM"
  -e "VLLM_MOET_K31_EXL3_MOE_FUSED3=$EXL3_MOE_FUSED3"
  -e "VLLM_MOET_K31_EXL3_SKIP_DRAFT=$EXL3_SKIP_DRAFT"
)

if [[ -n "$DRAFT_KV_BLOCK_SIZE" ]]; then
  ENVS+=(-e "VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE=$DRAFT_KV_BLOCK_SIZE")
fi

if [[ "$EXL3" == "1" ]]; then
  [[ -f "$EXL3_DIR/replicated.safetensors" && -f "$EXL3_DIR/rank0.safetensors" ]] || { echo "Missing EXL3 pack in $EXL3_DIR" >&2; exit 2; }
  MOUNTS+=(-v "$EXL3_DIR:/exl3:ro")
  ENVS+=(-e VLLM_MOET_K31_EXL3=1 -e VLLM_MOET_K31_EXL3_DIR=/exl3)
fi

# r13 Upgrade 3: 100% opt-in Plan M3 EXL3 MoE runtime (default EXL3_MOE_DIR="" = untouched MXFP4)
if [[ -n "$EXL3_MOE_DIR" ]]; then
  [[ -d "$EXL3_MOE_DIR" ]] || { echo "Missing EXL3 MoE pack directory $EXL3_MOE_DIR" >&2; exit 2; }
  MOUNTS+=(-v "$EXL3_MOE_DIR:/exl3_moe:ro")
  ENVS+=(
    -e VLLM_MOET_K31_EXL3_MOE_DIR=/exl3_moe
    -e "VLLM_MOET_K31_EXL3_PREFILL_BACKEND=$EXL3_MOE_PREFILL_BACKEND"
    -e "VLLM_MOET_K31_EXL3_MOE_DYN_SLOTS=$EXL3_MOE_DYN_SLOTS"
    -e "VLLM_MOET_K31_EXL3_DECODE_FAST=$EXL3_DECODE_FAST"
    -e "VLLM_MOET_K31_FUSED_MOE_DYN_CTAS=$FUSED_MOE_DYN_CTAS"
    -e "VLLM_MOET_K31_FUSED_MOE_OVERLAY_CTAS=$FUSED_MOE_OVERLAY_CTAS"
  )
  [[ -n "$EXL3_DECODE_STREAMS" ]] && ENVS+=(-e "VLLM_MOET_K31_EXL3_DECODE_STREAMS=$EXL3_DECODE_STREAMS")
  [[ -n "$EXL3_DECODE_UNIFIED" ]] && ENVS+=(-e "VLLM_MOET_K31_EXL3_DECODE_UNIFIED=$EXL3_DECODE_UNIFIED")
  [[ -n "$EXL3_DECODE_FUSED_REDUCE" ]] && ENVS+=(-e "VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE=$EXL3_DECODE_FUSED_REDUCE")
  if [[ -n "$EXL3_MOE_MAX_GB" ]]; then
    ENVS+=(-e "VLLM_MOET_K31_EXL3_MOE_MAX_GB=$EXL3_MOE_MAX_GB")
  fi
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
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --moe-backend b12x
  --max-cudagraph-capture-size 8
  --host 0.0.0.0
  --port "$PORT"
)

if [[ "$LANGUAGE_ONLY" == "1" ]]; then
  ARGS+=(--language-model-only)
elif [[ -n "$LIMIT_MM_PER_PROMPT" ]]; then
  ARGS+=(--limit-mm-per-prompt "$LIMIT_MM_PER_PROMPT")
fi

if (( DCP_SIZE > 1 )); then
  ARGS+=(--decode-context-parallel-size "$DCP_SIZE")
  [[ -n "$DCP_COMM_BACKEND" ]] && ARGS+=(--dcp-comm-backend "$DCP_COMM_BACKEND")
  [[ "$DCP_Q_REPLICATE" == "1" ]] && ARGS+=(--dcp-q-replicate)
fi

[[ "$FP4_INDEXER" == "1" ]] && ARGS+=(--attention-config '{"indexer_kv_dtype":"mxfp4"}')
[[ "$ROUTES" == "1" ]] && ARGS+=(--enable-return-routed-experts)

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
    KV_TRANSFER_JSON="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"K31CompactTieringSpec\",\"spec_module_path\":\"k31_compact_kv_offload\",\"cpu_bytes_to_use\":${KV_CPU_BYTES},\"numa_mode\":\"${KV_OFFLOAD_NUMA_MODE}\",\"eviction_policy\":\"arc\",\"staging_bytes_per_rank\":${KV_STAGING_BYTES},\"fs_root_dir\":\"/kvcache\",\"fs_max_bytes\":${KV_FS_BYTES},\"fs_n_read_threads\":${KV_OFFLOAD_READ_THREADS},\"fs_n_write_threads\":${KV_OFFLOAD_WRITE_THREADS},\"fs_thread_nice\":10,\"fs_use_sched_batch\":true}}"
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
  [[ -n "$DRAFT_ATTENTION_BACKEND" ]] && SPEC_JSON+=",\"attention_backend\":\"${DRAFT_ATTENTION_BACKEND}\""
  [[ -n "$DRAFT_QUANTIZATION" ]] && SPEC_JSON+=",\"quantization\":\"${DRAFT_QUANTIZATION}\""
  if (( MAX_NUM_SEQS > 1 )) && [[ "$CB_SPEC_SCHEDULE" != "off" && "$CB_SPEC_SCHEDULE" != "0" ]]; then
    if [[ "$CB_SPEC_SCHEDULE" == "auto" ]]; then
      K2=$(( SPEC_TOKENS < 3 ? SPEC_TOKENS : 3 ))
      if (( MAX_NUM_SEQS == 2 )); then
        CB_SCHED_JSON="[[1,1,${SPEC_TOKENS}],[2,2,${K2}]]"
      elif (( ADAPTIVE_MAX_SPEC_BATCH >= 4 && MAX_NUM_SEQS >= 4 )); then
        if (( MAX_NUM_SEQS == 4 )); then
          CB_SCHED_JSON="[[1,1,${SPEC_TOKENS}],[2,2,${K2}],[3,4,1]]"
        else
          CB_SCHED_JSON="[[1,1,${SPEC_TOKENS}],[2,2,${K2}],[3,4,1],[5,${MAX_NUM_SEQS},0]]"
        fi
      else
        CB_SCHED_JSON="[[1,1,${SPEC_TOKENS}],[2,2,${K2}],[3,${MAX_NUM_SEQS},0]]"
      fi
    else
      CB_SCHED_JSON="$CB_SPEC_SCHEDULE"
    fi
    SPEC_JSON+=",\"num_speculative_tokens_per_batch_size\":${CB_SCHED_JSON}"
  fi
  SPEC_JSON+="}"
  ARGS+=(--speculative-config "$SPEC_JSON" --use-replayssm)
  if [[ "$EXTRA_ARGS" != *cudagraph_capture_sizes* ]]; then
    if [[ "$ADAPTIVE_SPEC" == "1" ]]; then
      ARGS+=(--compilation-config '{"cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}')
    else
      VERIFY_TOKS=$(( 1 + SPEC_TOKENS ))
      if [[ "$VERIFY_TOKS" != 1 && "$VERIFY_TOKS" != 2 && "$VERIFY_TOKS" != 4 && "$VERIFY_TOKS" != 8 ]]; then
        ARGS+=(--compilation-config "{\"cudagraph_capture_sizes\":[1,2,${VERIFY_TOKS},4,8]}")
      fi
    fi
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

echo "Launching $NAME ($IMAGE) on GPUs $GPUS: RESIDENT=$RESIDENT SPARE=$SPARE POOL_SMT=$POOL_SMT ADAPTIVE_SPEC=$ADAPTIVE_SPEC(k=${ADAPTIVE_MIN_K}..${ADAPTIVE_MAX_K},suf=$SUFFIX_LOOKUP) L2_PERSIST=${L2_PERSIST_MB}MiB NATIVE_KDA=$NATIVE_KDA_SM120 PCIE_SPLIT=$DECODE_PCIE_SPLIT TAIL_SKIP=(w=$TAIL_SKIP_WEIGHT,cap=$TAIL_SKIP_MAX_CPU,bias=$RESIDENT_BIAS) KV_OFFLOAD=$KV_OFFLOAD DRAFT_KV_BLOCK_SIZE=${DRAFT_KV_BLOCK_SIZE:-default} SCRATCH=$SCRATCH NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL PREFILL_CPU_TAIL=$PREFILL_CPU_TAIL DSA_DIRECT_TOPK=$DSA_DIRECT_TOPK FUSED_AR=$FUSED_AR_RMSNORM KV_NUMA=$KV_OFFLOAD_NUMA_MODE EXL3_SASS_K6=$EXL3_SASS_K6 EXL3_MOE=${EXL3_MOE_DIR:-off}(max_gb=${EXL3_MOE_MAX_GB:-all},dyn=${EXL3_MOE_DYN_SLOTS},fast=${EXL3_DECODE_FAST}) LANGUAGE_ONLY=$LANGUAGE_ONLY MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS PLACEMENT=${PLACEMENT:-none}"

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
      if [[ "$POST_BOOT_DROP_CACHES" == "1" ]]; then
        sync
        echo 3 > /proc/sys/vm/drop_caches
        echo "Post-boot page cache cleared."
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
