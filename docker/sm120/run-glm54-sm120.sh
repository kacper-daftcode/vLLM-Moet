#!/usr/bin/env bash
# GLM-5.4 (753B physical / 106-slot looped MoE, VL + DFlash2 / MTP3) on 4x or 8x RTX PRO 6000 (sm_120).
# Reference doc: docs/glm54-sm120.md | Image: Dockerfile.sm120-glm54
#
# Supported topologies (MODE):
#   tp8        (8 cards, default): Pure TP=8, PP=1, DCP=1, 0 duplicated physical layers,
#              runs out-of-the-box on upstream PR #77220, FAIR_CHUNK=1024
#   pp2_stock  (8 cards): Upstream PR #77220 PP2 (VLLM_PP_LAYER_PARTITION=54,52), TP=4, PP=2, DCP=1
#   dp2_tp4    (4 cards per replica; run 2 isolated instances on an 8-card host):
#              TP=4, PP=1, DCP=1 (SM120 backend requires DCP=1), IPC=private, FAIR_CHUNK=512, X4C_CHUNK=128
#   pp2_reent  (8 cards, experimental — fail-closed unless ALLOW_EXPERIMENTAL_REENTRANT_PP2=1):
#              Re-entrant Loop-PP2 (cut=42) planner/spec awaiting vLLM V1 cyclic PP runner hook
#
# Required:
#   MODEL_DIR        model directory (for WEIGHT_FORMAT=exl3_mixed: unified dir with base/+exl3/
#                    or base dir with EXL3_CKPT_DIR)
#   GPUS             4 (dp2_tp4) or 8 (tp8|pp2_stock|pp2_reent) explicit card indices or UUIDs;
#                    'all' is refused fail-closed.
#
# Key optional knobs:
#   MODE             tp8 | pp2_stock | dp2_tp4 | pp2_reent (auto: 4c -> dp2_tp4, 8c -> tp8)
#   WEIGHT_FORMAT    exl3_mixed | nvfp4 | mxfp4 (default: exl3_mixed; nvfp4/mxfp4 auto-select from config.json)
#   QUANT_OVERRIDE   optional explicit --quantization override (empty = exl3 for exl3_mixed, auto for nvfp4/mxfp4)
#   KV_DTYPE         nvfp4_ds_mla | fp8_ds_mla | trellis_mla (default: nvfp4_ds_mla; trellis_mla fail-closed unless ALLOW_EXPERIMENTAL_TRELLIS_MLA=1)
#   SPEC             dflash2 | mtp3 | none (default: dflash2)
#   DFLASH_MODEL     draft model path/id when SPEC=dflash2 (default: Inferact/GLM-5.4-DFlash2)
#   DFLASH_K         DFlash2 speculative tokens K (default: 7; config-time override via VLLM_MOET_GLM54_DFLASH_K)
#   REASONING_PARSER reasoning parser name or 'none' (default: glm47)
#   TOOL_CALL_PARSER tool call parser name or 'none' (default: glm47, enables --enable-auto-tool-choice)
#   WIDE_MAX_ROWS    EXL3 CUDA-graph WIDE row envelope (default: 256; checked fail-closed)
#   MAX_SEQS         max concurrent sequences (default: 16 for dflash2+exl3_mixed, 32 otherwise)
#   KV_OFFLOAD_GB    integer GiB, 0 = off, or 'auto' (default: auto)
#   OFFLOAD_EXCLUDE_SWA  1 = exclude 28 tiny SWA-128 Cycle-1 KV layers from CPU offload (default: 1)
#   HOST_2M_PTE      off | vmm (uvm is refused fail-closed due to DMA regression)
#   FAIR_SHARE       "" = off; 0.05..0.95 = TQ_FAIR SRPT+anti-starve slice share (default: 0.5)
#   FAIR_CHUNK       prefill slice tokens (default: 512 on 4c, 1024 on 8c; >= 512 required for EXL3 x4c-ws8-v3)
#   IDX_SPLIT        "" = off; min context tokens for 21/21 trunk indexer TP split (default: 32768)
#   EXL3_SLAB_MB     power-of-2 Exl3Arena slab size in MiB (default: 128)
#   VMM_COMPRESS     0 | 1 SM120 GDDR7 VMM compression for EXL3 x4c scratch (default: 0)
#   RUST_FRONTEND    0 | 1 set VLLM_USE_RUST_FRONTEND (default: 1 for multimodal VL serving)
#   DRY              0 | 1 print resolved docker run command and exit 0
set -euo pipefail

: "${MODEL_DIR:?MODEL_DIR is required}"
: "${GPUS:?GPUS (4 or 8 free card indices/UUIDs) is required: there is no default}"

DRY="${DRY:-0}"
ALLOW_EXPERIMENTAL_REENTRANT_PP2="${ALLOW_EXPERIMENTAL_REENTRANT_PP2:-0}"
ALLOW_EXPERIMENTAL_TRELLIS_MLA="${ALLOW_EXPERIMENTAL_TRELLIS_MLA:-0}"
[[ "$GPUS" =~ ^[A-Za-z0-9-]+(,[A-Za-z0-9-]+)*$ ]] || {
  echo "GPUS must be comma-separated indices or UUIDs, got $GPUS" >&2
  exit 1
}
[[ ! ",${GPUS,,}," == *,all,* ]] || {
  echo "GPUS must name specific cards: 'all' is refused fail-closed" >&2
  exit 1
}

IFS=, read -r -a GPU_ARR <<< "$GPUS"
CARDS="${#GPU_ARR[@]}"

MODE="${MODE:-}"
if [[ -z "$MODE" ]]; then
  case "$CARDS" in
    4) MODE="dp2_tp4" ;;
    8) MODE="tp8" ;;
    *)
      echo "GPUS must list 4 or 8 cards when MODE is unset, got $CARDS ($GPUS)" >&2
      exit 1
      ;;
  esac
fi

case "$MODE" in
  dp2_tp4)
    [[ "$CARDS" == "4" ]] || { echo "MODE=dp2_tp4 requires exactly 4 cards per replica, got $CARDS ($GPUS)" >&2; exit 1; }
    TP=4; PP=1; DCP="${DCP:-1}"; PART=""; REENT_PP2=0; PP2_CUT=""
    D_NAME="glm54-sm120-dp4c"; D_UTIL="0.96"; D_MML="524288"
    D_BATCHED="4096"; D_X4C_CHUNK="128"; D_FAIR_CHUNK="512"
    D_IPC="private"; D_SHM="16g"
    ;;
  pp2_reent)
    [[ "$CARDS" == "8" ]] || { echo "MODE=pp2_reent requires exactly 8 cards, got $CARDS ($GPUS)" >&2; exit 1; }
    if [[ "$ALLOW_EXPERIMENTAL_REENTRANT_PP2" != "1" ]]; then
      echo "REFUSED (fail-closed): MODE=pp2_reent requires the vLLM V1 cyclic PP runner hook (tools/glm54_sm120/reentrant_pp2.py is the verified planner/spec awaiting V1 cyclic PP runner integration). Use MODE=tp8 (default, zero duplication) or MODE=pp2_stock (54,52), or set ALLOW_EXPERIMENTAL_REENTRANT_PP2=1 to override." >&2
      exit 1
    fi
    TP=4; PP=2; DCP="${DCP:-1}"; PART=""; REENT_PP2=1; PP2_CUT="${PP2_CUT:-42}"
    D_NAME="glm54-sm120-pp2-reent"; D_UTIL="0.94"; D_MML="1048576"
    D_BATCHED="4096"; D_X4C_CHUNK="188"; D_FAIR_CHUNK="1024"
    D_IPC="host"; D_SHM="32g"
    ;;
  pp2_stock)
    [[ "$CARDS" == "8" ]] || { echo "MODE=pp2_stock requires exactly 8 cards, got $CARDS ($GPUS)" >&2; exit 1; }
    TP=4; PP=2; DCP="${DCP:-1}"; PART="54,52"; REENT_PP2=0; PP2_CUT=""
    D_NAME="glm54-sm120-pp2-stock"; D_UTIL="0.92"; D_MML="786432"
    D_BATCHED="4096"; D_X4C_CHUNK="188"; D_FAIR_CHUNK="1024"
    D_IPC="host"; D_SHM="32g"
    ;;
  tp8)
    [[ "$CARDS" == "8" ]] || { echo "MODE=tp8 requires exactly 8 cards, got $CARDS ($GPUS)" >&2; exit 1; }
    TP=8; PP=1; DCP="${DCP:-1}"; PART=""; REENT_PP2=0; PP2_CUT=""
    D_NAME="glm54-sm120-tp8"; D_UTIL="0.94"; D_MML="1048576"
    D_BATCHED="4096"; D_X4C_CHUNK="188"; D_FAIR_CHUNK="1024"
    D_IPC="host"; D_SHM="32g"
    ;;
  *)
    echo "MODE must be tp8, pp2_stock, dp2_tp4, or pp2_reent; got $MODE" >&2
    exit 1
    ;;
esac

# Fail-closed DCP > 1 guard for FLASHINFER_MLA_SPARSE_SM120
[[ "$DCP" =~ ^[1-9][0-9]*$ ]] || { echo "DCP must be a positive integer, got $DCP" >&2; exit 1; }
if (( DCP > 1 )); then
  echo "REFUSED (fail-closed): FLASHINFER_MLA_SPARSE_SM120 does not support decode_context_parallel_size=$DCP > 1 (use DCP=1)" >&2
  exit 1
fi

WEIGHT_FORMAT="${WEIGHT_FORMAT:-exl3_mixed}"
case "$WEIGHT_FORMAT" in
  nvfp4|exl3_mixed|mxfp4) ;;
  *) echo "WEIGHT_FORMAT must be nvfp4, exl3_mixed, or mxfp4; got $WEIGHT_FORMAT" >&2; exit 1 ;;
esac
QUANT_OVERRIDE="${QUANT_OVERRIDE:-}"

KV_DTYPE="${KV_DTYPE:-nvfp4_ds_mla}"
case "$KV_DTYPE" in
  nvfp4_ds_mla|trellis_mla|fp8_ds_mla) ;;
  *) echo "KV_DTYPE must be nvfp4_ds_mla, trellis_mla, or fp8_ds_mla; got $KV_DTYPE" >&2; exit 1 ;;
esac
if [[ "$KV_DTYPE" == "trellis_mla" && "$ALLOW_EXPERIMENTAL_TRELLIS_MLA" != "1" ]]; then
  echo "REFUSED (fail-closed): KV_DTYPE=trellis_mla is experimental until vLLM's KV encoder + CacheDType registration are wired. Use KV_DTYPE=nvfp4_ds_mla or fp8_ds_mla, or set ALLOW_EXPERIMENTAL_TRELLIS_MLA=1 to override." >&2
  exit 1
fi

SPEC="${SPEC:-dflash2}"
case "$SPEC" in
  dflash2|mtp3|none) ;;
  *) echo "SPEC must be dflash2, mtp3, or none; got $SPEC" >&2; exit 1 ;;
esac

# Fail-closed NCCL P2P hazard guard: combining MEMCPY + READ causes SM120 P2P stalls/corruption
NCCL_P2P_USE_CUDA_MEMCPY="${NCCL_P2P_USE_CUDA_MEMCPY:-0}"
NCCL_P2P_READ_ENABLE="${NCCL_P2P_READ_ENABLE:-0}"
if [[ "$NCCL_P2P_USE_CUDA_MEMCPY" == "1" && "$NCCL_P2P_READ_ENABLE" == "1" ]]; then
  echo "REFUSED (fail-closed): NCCL_P2P_USE_CUDA_MEMCPY=1 cannot be combined with NCCL_P2P_READ_ENABLE=1 on SM120" >&2
  exit 1
fi

# Resolve EXL3 checkpoint directory when WEIGHT_FORMAT=exl3_mixed
EXL3_CKPT_DIR="${EXL3_CKPT_DIR:-}"
if [[ "$WEIGHT_FORMAT" == "exl3_mixed" && -z "$EXL3_CKPT_DIR" ]]; then
  if [[ "$DRY" == "1" || ( -d "$MODEL_DIR/base" && -d "$MODEL_DIR/exl3" ) ]]; then
    EXL3_CKPT_DIR="${MODEL_DIR%/}/exl3"
    MODEL_DIR="${MODEL_DIR%/}/base"
  else
    echo "EXL3_CKPT_DIR is required for WEIGHT_FORMAT=exl3_mixed unless MODEL_DIR contains base/ and exl3/" >&2
    exit 1
  fi
fi

IMAGE="${IMAGE:-vllm-moet-sm120:glm54}"
NAME="${NAME:-$D_NAME}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
SERVED_NAME="${SERVED_NAME:-glm-5.4}"
GPU_UTIL="${GPU_UTIL:-$D_UTIL}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$D_MML}"
BATCHED="${BATCHED:-$D_BATCHED}"
X4C_CHUNK="${X4C_CHUNK:-$D_X4C_CHUNK}"
IDX_FACTOR="${IDX_FACTOR:-2}"
IDX_SPLIT="${IDX_SPLIT-32768}"
IDX_SPLIT_CHECK="${IDX_SPLIT_CHECK:-}"
FAIR_SHARE="${FAIR_SHARE-0.5}"
FAIR_CHUNK="${FAIR_CHUNK:-$D_FAIR_CHUNK}"
ALLOW_SMALL_FAIR_CHUNK="${ALLOW_SMALL_FAIR_CHUNK:-0}"
OFFLOAD_SINGLE_BUF="${OFFLOAD_SINGLE_BUF:-1}"
OFFLOAD_EXCLUDE_SWA="${OFFLOAD_EXCLUDE_SWA:-1}"
KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-auto}"
SPARE_RAM_GB="${SPARE_RAM_GB:-auto}"
MAX_OFFLOAD_GB="${MAX_OFFLOAD_GB:-540}"
HOST_2M_PTE="${VLLM_MOET_HOST_2M_PTE:-${HOST_2M_PTE:-off}}"
VMM_COMPRESS="${VLLM_MOET_VMM_COMPRESS:-${VMM_COMPRESS:-0}}"
EXL3_SLAB_MB="${EXL3_SLAB_MB:-128}"
WIDE_MAX_ROWS="${WIDE_MAX_ROWS:-256}"
DFLASH_MODEL="${DFLASH_MODEL:-Inferact/GLM-5.4-DFlash2}"
DFLASH_K="${DFLASH_K:-7}"
REASONING_PARSER="${REASONING_PARSER:-glm47}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-glm47}"
DUALBANK_FUSED="${DUALBANK_FUSED:-1}"
FUSED_BOUNDARY="${FUSED_BOUNDARY:-0}"
RUST_FRONTEND="${RUST_FRONTEND:-1}"
IPC="${IPC:-$D_IPC}"
SHM_SIZE="${SHM_SIZE:-$D_SHM}"
CPUS="${CPUS:-}"
CPUSET_MEMS="${CPUSET_MEMS:-}"
CACHE_DIR="${CACHE_DIR:-$PWD/cache-$NAME}"
NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
GPU_CHECK="${GPU_CHECK:-1}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1024}"
RESTART_POLICY="${RESTART_POLICY:-no}"
DETACH="${DETACH:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
DOCKER="${DOCKER:-docker}"
MEM_AVAIL_GB_OVERRIDE="${MEM_AVAIL_GB_OVERRIDE:-}"

case "$SPEC" in
  dflash2) SPEC_K="$DFLASH_K" ;;
  mtp3)    SPEC_K=3 ;;
  none)    SPEC_K=0 ;;
esac

if [[ -z "${MAX_SEQS:-}" ]]; then
  if [[ "$WEIGHT_FORMAT" == "exl3_mixed" && "$SPEC" == "dflash2" ]]; then
    MAX_SEQS=$(( WIDE_MAX_ROWS / (2 * (1 + SPEC_K)) ))
    (( MAX_SEQS < 1 )) && MAX_SEQS=1
  else
    MAX_SEQS=32
  fi
fi

# Validate integer knobs
for v in PORT MAX_MODEL_LEN MAX_SEQS BATCHED X4C_CHUNK IDX_FACTOR GPU_BUSY_MIB MAX_OFFLOAD_GB EXL3_SLAB_MB WIDE_MAX_ROWS SPEC_K; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "$v must be a non-negative integer, got ${!v}" >&2; exit 1; }
done
if (( EXL3_SLAB_MB > 0 && (EXL3_SLAB_MB & (EXL3_SLAB_MB - 1)) != 0 )); then
  echo "EXL3_SLAB_MB must be 0 or a positive power of 2, got $EXL3_SLAB_MB" >&2
  exit 1
fi
case "$GPU_CHECK$OFFLOAD_SINGLE_BUF$OFFLOAD_EXCLUDE_SWA$VMM_COMPRESS$DUALBANK_FUSED$FUSED_BOUNDARY$RUST_FRONTEND$ALLOW_SMALL_FAIR_CHUNK$ALLOW_EXPERIMENTAL_REENTRANT_PP2$ALLOW_EXPERIMENTAL_TRELLIS_MLA$DETACH$DRY" in
  [01][01][01][01][01][01][01][01][01][01][01][01]) ;;
  *) echo "boolean knobs must be 0 or 1" >&2; exit 1 ;;
esac
case "$IPC" in host|private) ;; *) echo "IPC must be host or private, got $IPC" >&2; exit 1 ;; esac

# Fail-closed HOST_2M_PTE=uvm guard
HOST_2M_PTE="${HOST_2M_PTE,,}"
case "$HOST_2M_PTE" in
  off|vmm) ;;
  uvm)
    echo "REFUSED (fail-closed): HOST_2M_PTE=uvm regresses bulk Copy-Engine DMA (57.1 -> 35.6 GB/s); use off or vmm" >&2
    exit 1
    ;;
  *)
    echo "HOST_2M_PTE must be off or vmm, got $HOST_2M_PTE" >&2
    exit 1
    ;;
esac

# Fail-closed EXL3 WIDE_MAX_ROWS envelope guard: MAX_SEQS * (1 + K) * 2 <= WIDE_MAX_ROWS
if [[ "$WEIGHT_FORMAT" == "exl3_mixed" ]]; then
  NEED_WIDE=$(( MAX_SEQS * (1 + SPEC_K) * 2 ))
  if (( NEED_WIDE > WIDE_MAX_ROWS )); then
    SAFE_SEQS=$(( WIDE_MAX_ROWS / (2 * (1 + SPEC_K)) ))
    echo "REFUSED (fail-closed): MAX_SEQS=$MAX_SEQS with SPEC=$SPEC (K=$SPEC_K) needs $NEED_WIDE rows > WIDE_MAX_ROWS=$WIDE_MAX_ROWS (set MAX_SEQS <= $SAFE_SEQS or lower K)" >&2
    exit 1
  fi
fi

# Validate IDX_SPLIT / TQ_FAIR knobs
[[ -z "$IDX_SPLIT" || "$IDX_SPLIT" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "IDX_SPLIT must be positive int or empty, got $IDX_SPLIT" >&2; exit 1; }
[[ -z "$FAIR_SHARE" || "$FAIR_SHARE" =~ ^0\.[0-9]{1,3}$ ]] || { echo "FAIR_SHARE must be 0.05..0.95 or empty, got $FAIR_SHARE" >&2; exit 1; }
[[ -z "$FAIR_CHUNK" || "$FAIR_CHUNK" =~ ^[1-9][0-9]*$ ]] || { echo "FAIR_CHUNK must be positive int or empty, got $FAIR_CHUNK" >&2; exit 1; }
if [[ "$WEIGHT_FORMAT" == "exl3_mixed" && -n "$FAIR_SHARE" && -n "$FAIR_CHUNK" && "$ALLOW_SMALL_FAIR_CHUNK" != "1" ]]; then
  if (( FAIR_CHUNK < 512 )); then
    echo "REFUSED (fail-closed): FAIR_CHUNK=$FAIR_CHUNK < 512 disables EXL3 x4c-ws8-v3 prefill cubins (set FAIR_CHUNK >= 512 or ALLOW_SMALL_FAIR_CHUNK=1)" >&2
    exit 1
  fi
fi

# Auto-size KV_OFFLOAD_GB from MemAvailable
if [[ -n "$MEM_AVAIL_GB_OVERRIDE" ]]; then
  AVAIL_GB="$MEM_AVAIL_GB_OVERRIDE"
else
  AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
fi
if [[ "$SPARE_RAM_GB" == "auto" ]]; then
  if (( AVAIL_GB >= 512 )); then SPARE_RAM_GB=120
  elif (( AVAIL_GB >= 220 )); then SPARE_RAM_GB=64
  else SPARE_RAM_GB=40
  fi
fi
if [[ "$KV_OFFLOAD_GB" == "auto" ]]; then
  if (( AVAIL_GB < SPARE_RAM_GB + 32 )); then
    KV_OFFLOAD_GB=0
  else
    if [[ "$OFFLOAD_SINGLE_BUF" == "1" ]]; then
      KV_OFFLOAD_GB=$(( AVAIL_GB - SPARE_RAM_GB ))
    else
      KV_OFFLOAD_GB=$(( (AVAIL_GB - SPARE_RAM_GB) * 4 / 5 ))
    fi
    (( KV_OFFLOAD_GB > MAX_OFFLOAD_GB )) && KV_OFFLOAD_GB="$MAX_OFFLOAD_GB"
  fi
else
  [[ "$KV_OFFLOAD_GB" =~ ^[0-9]+$ ]] || { echo "KV_OFFLOAD_GB must be 'auto' or an integer GiB, got $KV_OFFLOAD_GB" >&2; exit 1; }
fi

if [[ "$DRY" != "1" ]]; then
  [[ -f "$MODEL_DIR/config.json" ]] || { echo "missing $MODEL_DIR/config.json" >&2; exit 1; }
  if [[ "$WEIGHT_FORMAT" == "exl3_mixed" ]]; then
    [[ -f "$EXL3_CKPT_DIR/model.safetensors.index.json" ]] || { echo "missing $EXL3_CKPT_DIR/model.safetensors.index.json" >&2; exit 1; }
  fi
  if (( KV_OFFLOAD_GB > 0 )); then
    NEED_GB=$(( KV_OFFLOAD_GB + SPARE_RAM_GB ))
    (( AVAIL_GB >= NEED_GB )) || { echo "KV_OFFLOAD_GB=$KV_OFFLOAD_GB needs >= $NEED_GB GiB MemAvailable, host has $AVAIL_GB GiB" >&2; exit 1; }
  fi
  if [[ "$GPU_CHECK" == "1" ]]; then
    command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found (GPU_CHECK=0 skips)" >&2; exit 1; }
    cards=$(nvidia-smi -i "$GPUS" --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits) \
      || { echo "nvidia-smi does not recognize GPUS=$GPUS" >&2; exit 1; }
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader) \
      || { echo "nvidia-smi compute-apps query failed" >&2; exit 1; }
    [[ $(grep -c . <<< "$cards") == "$CARDS" ]] || { echo "nvidia-smi did not return $CARDS cards for GPUS=$GPUS" >&2; exit 1; }
    while IFS=', ' read -r idx uuid used; do
      if (( used > GPU_BUSY_MIB )); then
        echo "card $idx ($uuid) holds ${used} MiB (> GPU_BUSY_MIB=$GPU_BUSY_MIB)" >&2; exit 1
      fi
      if grep -qF "$uuid" <<< "$apps"; then
        echo "card $idx ($uuid) already has an active compute process" >&2; exit 1
      fi
    done <<< "$cards"
  fi
  mkdir -p "$CACHE_DIR"
fi

# Build docker run command
# shellcheck disable=SC2206
DOCKER_ARR=($DOCKER)
DOCKER_CMD=(
  "${DOCKER_ARR[@]}" run --name "$NAME" --runtime nvidia --gpus "\"device=$GPUS\""
  --network host --ipc "$IPC" --shm-size "$SHM_SIZE"
  --ulimit memlock=-1:-1 --ulimit core=0
  --restart "$RESTART_POLICY"
  --log-opt max-size=100m --log-opt max-file=3
  --label "vllm-moet.line=glm54-sm120-${MODE}"
)
[[ "$DETACH" == "1" ]] && DOCKER_CMD+=(-d)
[[ -n "$CPUS" ]] && DOCKER_CMD+=(--cpuset-cpus "$CPUS")
[[ -n "$CPUSET_MEMS" ]] && DOCKER_CMD+=(--cpuset-mems "$CPUSET_MEMS")

DOCKER_CMD+=(
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_DEVICE_MAX_CONNECTIONS"
  -e NCCL_P2P_DISABLE=0
  -e NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL"
  -e NCCL_P2P_USE_CUDA_MEMCPY="$NCCL_P2P_USE_CUDA_MEMCPY"
  -e NCCL_P2P_READ_ENABLE="$NCCL_P2P_READ_ENABLE"
  -e NCCL_NVLS_ENABLE=0
  -e NCCL_NTHREADS="${NCCL_NTHREADS:-640}"
  -e NCCL_GRAPH_REGISTER="${NCCL_GRAPH_REGISTER:-1}"
  -e NCCL_LOCAL_REGISTER="${NCCL_LOCAL_REGISTER:-1}"
  -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${MAX_LOGITS_MB:-128}"
  -e FLASHINFER_DISABLE_VERSION_CHECK=1
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -e TRITON_CACHE_DIR=/root/.cache/vllm/triton
  -e VLLM_USE_RUST_FRONTEND="$RUST_FRONTEND"
  -e VLLM_TQ_INDEXER_PREFILL_FACTOR="$IDX_FACTOR"
  -e VLLM_MOET_GLM54_DUALBANK_FUSED="$DUALBANK_FUSED"
  -e VLLM_MOET_GLM54_FUSED_BOUNDARY="$FUSED_BOUNDARY"
  -e VLLM_MOET_VMM_COMPRESS="$VMM_COMPRESS"
)

if [[ "$WEIGHT_FORMAT" == "nvfp4" ]]; then
  DOCKER_CMD+=(
    -e VLLM_MOET_GLM54_PCIE_IPC_AR="${PCIE_IPC_AR:-1}"
    -e VLLM_MOET_GLM54_PCIE_IPC_MODE="${PCIE_IPC_MODE:-hring}"
    -e VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES="${PCIE_IPC_MAX_BYTES:-3145728}"
    -e VLLM_MOET_GLM54_FUSED_ROUTER="${FUSED_ROUTER:-1}"
    -e VLLM_MOET_GLM54_FP8_DRAFT_LINEARS="${FP8_DRAFT_LINEARS:-1}"
    -e VLLM_MOET_GLM54_FP8_LM_HEAD="${FP8_LM_HEAD:-1}"
    -e VLLM_MOET_GLM54_HYBRID_MOE_PREFILL="${HYBRID_MOE_PREFILL:-1}"
    -e VLLM_MOET_GLM54_HYBRID_MOE_MIN_TOKENS="${HYBRID_MOE_MIN_TOKENS:-512}"
  )
fi

if [[ "$REENT_PP2" == "1" ]]; then
  DOCKER_CMD+=(
    -e VLLM_MOET_GLM54_REENTRANT_PP2=1
    -e VLLM_MOET_GLM54_PP2_CUT="$PP2_CUT"
  )
fi
[[ -n "$PART" ]] && DOCKER_CMD+=(-e VLLM_PP_LAYER_PARTITION="$PART")

if [[ -n "$IDX_SPLIT" ]]; then
  DOCKER_CMD+=(-e VLLM_TQ_INDEXER_TP_SPLIT="$IDX_SPLIT")
  [[ -n "$IDX_SPLIT_CHECK" ]] && DOCKER_CMD+=(-e VLLM_TQ_INDEXER_TP_SPLIT_CHECK="$IDX_SPLIT_CHECK")
fi
if [[ -n "$FAIR_SHARE" ]]; then
  DOCKER_CMD+=(
    -e VLLM_TQ_FAIR_PREFILL_SHARE="$FAIR_SHARE"
    -e VLLM_TQ_FAIR_PREFILL_CHUNK="$FAIR_CHUNK"
  )
fi
if (( KV_OFFLOAD_GB > 0 )); then
  DOCKER_CMD+=(
    -e VLLM_TQ_OFFLOAD_SINGLE_BUF="$OFFLOAD_SINGLE_BUF"
    -e VLLM_MOET_OFFLOAD_EXCLUDE_SWA="$OFFLOAD_EXCLUDE_SWA"
    -e VLLM_MOET_HOST_2M_PTE="$HOST_2M_PTE"
  )
fi

if [[ "$SPEC" == "dflash2" ]]; then
  DOCKER_CMD+=(
    -e VLLM_MOET_GLM54_DFLASH_K="$DFLASH_K"
  )
fi

if [[ "$WEIGHT_FORMAT" == "exl3_mixed" ]]; then
  DOCKER_CMD+=(
    -e VLLM_TQ_EXL3_MOE=/exl3ckpt
    -e VLLM_TQ_EXL3_TIER_DIR=/opt/exl3
    -e VLLM_TQ_EXL3_PREFILL=x4c
    -e VLLM_TQ_EXL3_X4C_CHUNK="$X4C_CHUNK"
    -e VLLM_TQ_EXL3_SLAB_MB="$EXL3_SLAB_MB"
    -e VLLM_MOET_EXL3_WIDE_MAX_ROWS="$WIDE_MAX_ROWS"
    -v "$EXL3_CKPT_DIR":/exl3ckpt:ro
  )
fi

DOCKER_CMD+=(
  -v "$CACHE_DIR":/root/.cache/vllm
  -v "$MODEL_DIR":/model:ro
)

if [[ -n "$EXTRA_DOCKER_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_D_ARR=($EXTRA_DOCKER_ARGS)
  DOCKER_CMD+=("${EXTRA_D_ARR[@]}")
fi

# vLLM arguments:
# - exl3_mixed selects `--quantization exl3` unless QUANT_OVERRIDE is set.
# - nvfp4 / mxfp4 omit `--quantization` by default so vLLM auto-selects
#   ModelOptMxFp8Config from config.json (handling hybrid MXFP8+NVFP4 checkpoints
#   like Inferact/GLM-5.4-NVFP4 and hybrid MXFP8+MXFP4 checkpoints cleanly).
QUANT_FLAG=""
if [[ -n "$QUANT_OVERRIDE" ]]; then
  QUANT_FLAG="$QUANT_OVERRIDE"
elif [[ "$WEIGHT_FORMAT" == "exl3_mixed" ]]; then
  QUANT_FLAG="exl3"
fi

VLLM_ARGS=(
  --model /model
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  --decode-context-parallel-size "$DCP"
  --attention-backend FLASHINFER_MLA_SPARSE_SM120
)
[[ -n "$QUANT_FLAG" ]] && VLLM_ARGS+=(--quantization "$QUANT_FLAG")
if [[ "$WEIGHT_FORMAT" == "nvfp4" ]]; then
  VLLM_ARGS+=(--kernel-config '{"moe_backend":"b12x"}' --long-prefill-token-threshold 512)
fi
if [[ "${LANGUAGE_MODEL_ONLY:-1}" == "1" && "$WEIGHT_FORMAT" == "nvfp4" ]]; then
  VLLM_ARGS+=(--language-model-only)
fi
VLLM_ARGS+=(
  --kv-cache-dtype "$KV_DTYPE"
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$BATCHED"
  --async-scheduling
)

if [[ -n "$REASONING_PARSER" && "$REASONING_PARSER" != "none" ]]; then
  VLLM_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [[ -n "$TOOL_CALL_PARSER" && "$TOOL_CALL_PARSER" != "none" ]]; then
  VLLM_ARGS+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER")
fi

if [[ "$SPEC" == "dflash2" ]]; then
  DRAFT_TP=1
  VLLM_ARGS+=(
    --speculative-config "{\"model\":\"${DFLASH_MODEL}\",\"method\":\"dflash\",\"num_speculative_tokens\":${DFLASH_K},\"draft_tensor_parallel_size\":${DRAFT_TP},\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"auto\",\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"}"
  )
elif [[ "$SPEC" == "mtp3" ]]; then
  VLLM_ARGS+=(
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
  )
fi

if (( KV_OFFLOAD_GB > 0 )); then
  BYTES=$(( KV_OFFLOAD_GB * 1024 * 1024 * 1024 ))
  VLLM_ARGS+=(
    --kv-transfer-config "{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"cpu_bytes_to_use\":$BYTES}}"
  )
fi

VLLM_ARGS+=(--host "$BIND" --port "$PORT")
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_V_ARR=($EXTRA_ARGS)
  VLLM_ARGS+=("${EXTRA_V_ARR[@]}")
fi

DOCKER_CMD+=("$IMAGE" "${VLLM_ARGS[@]}")

echo "[glm54-sm120] mode=$MODE TP=$TP PP=$PP DCP=$DCP reent_pp2=$REENT_PP2(cut=${PP2_CUT:-none}) weights=$WEIGHT_FORMAT quant=${QUANT_FLAG:-auto} kv=$KV_DTYPE spec=$SPEC(K=$SPEC_K) reasoning=$REASONING_PARSER tools=$TOOL_CALL_PARSER max_seqs=$MAX_SEQS wide_cap=$WIDE_MAX_ROWS mml=$MAX_MODEL_LEN idx_split=${IDX_SPLIT:-off} fair=${FAIR_SHARE:-off}(chunk=${FAIR_CHUNK:-default}) kv_offload=${KV_OFFLOAD_GB}GiB(single=$OFFLOAD_SINGLE_BUF,excl_swa=$OFFLOAD_EXCLUDE_SWA,host_2m=$HOST_2M_PTE) bind=$BIND:$PORT"
if [[ "$DRY" == "1" ]]; then
  printf '%q ' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi
exec "${DOCKER_CMD[@]}"
