#!/usr/bin/env bash
# GLM-5.3 (753B MoE, EXL3 3.24 or 3.08 bpw routed experts) on 4x or 8x RTX PRO 6000 Blackwell (sm_120).
# Reference doc: docs/glm53-sm120.md
#
# Supports two hardware profiles selected automatically from the number of cards in GPUS:
#   4 cards (lean setup): TP=4, PP=1, DCP=2, 512K context (768K / 750K verified with EXL3 3.08 +
#                         Exl3Arena via GPU_UTIL=0.97 MAX_MODEL_LEN=768000), GPU_UTIL=0.96,
#                         BATCHED=4096, X4C_CHUNK=128, IDX_SPLIT=32768 (replica-pair DCP=2 split +
#                         L78 draft guard), FAIR_SHARE=0.5, FAIR_CHUNK=512, single-mmap CPU KV
#                         offload (60 KiB/tok). Two independent 4-card instances (DP=2) can share
#                         one 8-card host using distinct GPUS, PORT, NAME, IPC=private,
#                         CPUS/CPUSET_MEMS, and KV_OFFLOAD_GB.
#   8 cards (full setup): TP=4, PP=2 (41/37), DCP=1, 1M context, GPU_UTIL=0.90, BATCHED=4096,
#                         X4C_CHUNK=188, IDX_SPLIT=32768, FAIR_SHARE=0.5, FAIR_CHUNK=1024,
#                         single-mmap CPU KV offload (120 KiB/tok).
#
# Required:
#   MODEL_DIR        either:
#                      - unified HF directory containing base/ and exl3/ (e.g. thepiratelab/GLM-5.3-EXL3-3.08bpw), OR
#                      - split hybrid base model directory (requires EXL3_CKPT_DIR as well)
#   GPUS             4 or 8 free card indices or UUIDs (e.g. GPUS=0,1,2,3); no default, 'all' refused
#
# Optional bundle / image mode:
#   EXL3_CKPT_DIR    EXL3 checkpoint directory (auto-resolved to $MODEL_DIR/exl3 when MODEL_DIR is unified)
#   EXL3_BUNDLE_DIR  "" (default, baked image from Dockerfile.sm120-glm53: no host bundle mounts required), OR
#                    legacy host bundle dir containing exl3/, exllamav3_ext/, fd/, patched/{modelopt.py,indexer.py}
#   IMAGE            ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1 (baked) or glm53-stack:2026.09.19-rc2 (bundle)
#
# Key optional knobs:
#   NAME (glm53-exl3-4c or -8c)   PORT (8000)   BIND (127.0.0.1)
#   GPU_UTIL / MAX_MODEL_LEN / MAX_SEQS (32) / BATCHED / X4C_CHUNK / IDX_FACTOR (2)
#   PROMPT_LOGPROBS_SAFE (0)   1 = lowers 4-card BATCHED=2048 X4C_CHUNK=96 so prompt_logprobs fits VRAM
#   KV_OFFLOAD_GB (auto)       integer GiB, 0 = off, or 'auto' (sized from MemAvailable - SPARE_RAM_GB)
#   SPARE_RAM_GB (auto)        host RAM headroom left free by KV_OFFLOAD_GB=auto
#   MAX_OFFLOAD_GB (540)       upper cap for KV_OFFLOAD_GB=auto
#   OFFLOAD_SINGLE_BUF (1)     1 = tools/glm53_sm120/gpu_worker_single_mmap.py (eliminates 2x rounding)
#   IDX_SPLIT (32768)          "" = off; min context per request for TP/DCP=2 replica-pair indexer split
#   FAIR_SHARE (0.5)           "" = image scheduler; 0.05..0.95 = TQ_FAIR slice time share
#   FAIR_CHUNK (512 on 4c, 1024 on 8c)  prefill tokens per TQ_FAIR slice step (>= 512 hits x4c-ws8-v3)
#   WS8_V3 (1)                 1 = mount kernels/cubins-sm120/exl3-ws8-v3/*.cubin over the 4 active x4cf cubins
#   M8_L2EF (1)                1 = mount kernels/cubins-sm120/exl3-m8-l2ef/*.cubin over the 4 active m8w/m8g decode cubins
#   X4C_FAST_SO ("")           path to compiled libexl3_x4c_fast.so (det x4c_out gather + per-expert mixed K3/K4 wide/x4c)
#   MIXED_WIDE_PAR (0)         0 = sequential K3->K4 wide launches, 1 = concurrent CUDA-graph fork/join stream
#   EXL3_SLAB_MB (128)         power-of-2 GPU slab size in MiB for Exl3Arena (0 = legacy per-K tensors)
#   VLLM_MOET_VMM_COMPRESS (0) 1 = enable SM120 GDDR7 VMM compression for EXL3 x4c scratch (alias: VMM_COMPRESS)
#   X4C_PREALLOC (0)           1 = eagerly pre-allocate VMM x4c scratch when VLLM_MOET_VMM_COMPRESS=1 (alias: VLLM_TQ_EXL3_X4C_PREALLOC)
#   HOST_2M_PTE (off)          off | vmm = 2 MiB host PTE VMM mode for single-mmap CPU KV offload (alias: VLLM_MOET_HOST_2M_PTE; uvm refused)
#   IPC (private on 4c, host on 8c)  SHM_SIZE (16g on 4c, 32g on 8c)  CPUS ("")  CPUSET_MEMS ("")
#   CACHE_DIR ($PWD/cache-$NAME)   GPU_CHECK (1)   GPU_BUSY_MIB (1024)   DRY (0)   DETACH (1)
#   EXTRA_ARGS / EXTRA_DOCKER_ARGS
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
TOOLS_DIR="$REPO_ROOT/tools/glm53_sm120"
MOE_L2_DIR="$REPO_ROOT/tools/dsv41_sm120/moe_l2"
ENGRAM_2M_DIR="$REPO_ROOT/tools/dsv41_sm120/engram_2m_pte"
WS8V3_DIR="$REPO_ROOT/kernels/cubins-sm120/exl3-ws8-v3"
M8L2EF_DIR="$REPO_ROOT/kernels/cubins-sm120/exl3-m8-l2ef"

: "${MODEL_DIR:?MODEL_DIR (unified HF dir with base/+exl3/ or hybrid base model directory) is required}"
: "${GPUS:?GPUS (4 or 8 free cards, e.g. GPUS=0,1,2,3) is required: there is no default}"

DRY="${DRY:-0}"
EXL3_CKPT_DIR="${EXL3_CKPT_DIR:-}"
if [[ -z "$EXL3_CKPT_DIR" ]]; then
  if [[ "$DRY" == "1" || ( -d "$MODEL_DIR/base" && -d "$MODEL_DIR/exl3" ) ]]; then
    EXL3_CKPT_DIR="${MODEL_DIR%/}/exl3"
    MODEL_DIR="${MODEL_DIR%/}/base"
  else
    echo "EXL3_CKPT_DIR is required unless MODEL_DIR contains base/ and exl3/ subdirectories" >&2
    exit 1
  fi
fi

EXL3_BUNDLE_DIR="${EXL3_BUNDLE_DIR:-}"
BAKED="${BAKED:-$([[ -z "$EXL3_BUNDLE_DIR" ]] && echo 1 || echo 0)}"
case "$BAKED" in
  0|1) ;;
  *) echo "BAKED must be 0 or 1, got $BAKED" >&2; exit 1 ;;
esac
if [[ "$BAKED" == "0" ]]; then
  : "${EXL3_BUNDLE_DIR:?EXL3_BUNDLE_DIR is required when BAKED=0}"
fi

[[ "$GPUS" =~ ^[A-Za-z0-9-]+(,[A-Za-z0-9-]+)*$ ]] || { echo "GPUS must be comma-separated indices or UUIDs, got $GPUS" >&2; exit 1; }
[[ ! ",${GPUS,,}," == *,all,* ]] || { echo "GPUS must name specific cards: 'all' is not accepted" >&2; exit 1; }
IFS=, read -r -a GPU_ARR <<< "$GPUS"
CARDS="${#GPU_ARR[@]}"
case "$CARDS" in
  4)
    TP=4; PP=1; DCP=2; PART=""
    D_NAME="glm53-exl3-4c"; D_UTIL="0.96"; D_MML="524288"
    D_BATCHED="4096"; D_X4C_CHUNK="128"; D_FAIR_CHUNK="512"
    D_IPC="private"; D_SHM="16g"
    ;;
  8)
    TP=4; PP=2; DCP=1; PART="41,37"
    D_NAME="glm53-exl3-8c"; D_UTIL="0.90"; D_MML="1048576"
    D_BATCHED="4096"; D_X4C_CHUNK="188"; D_FAIR_CHUNK="1024"
    D_IPC="host"; D_SHM="32g"
    ;;
  *)
    echo "GPUS must list 4 or 8 cards, got $CARDS ($GPUS)" >&2
    exit 1
    ;;
esac

if [[ "$BAKED" == "1" ]]; then
  DEFAULT_IMAGE="ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1"
else
  DEFAULT_IMAGE="glm53-stack:2026.09.19-rc2"
fi
IMAGE="${IMAGE:-$DEFAULT_IMAGE}"
NAME="${NAME:-$D_NAME}"
PORT="${PORT:-8000}"
BIND="${BIND:-127.0.0.1}"
SERVED_NAME="${SERVED_NAME:-glm-5.3}"
SERVED_ALIASES="${SERVED_ALIASES-glm-5.2}"
GPU_CHECK="${GPU_CHECK:-1}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1024}"
PROMPT_LOGPROBS_SAFE="${PROMPT_LOGPROBS_SAFE:-0}"
if [[ "$PROMPT_LOGPROBS_SAFE" == "1" && "$CARDS" == "4" ]]; then
  D_BATCHED="2048"
  D_X4C_CHUNK="96"
fi

GPU_UTIL="${GPU_UTIL:-$D_UTIL}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$D_MML}"
MAX_SEQS="${MAX_SEQS:-32}"
BATCHED="${BATCHED:-$D_BATCHED}"
X4C_CHUNK="${X4C_CHUNK:-$D_X4C_CHUNK}"
IDX_FACTOR="${IDX_FACTOR:-2}"
LONG_PREFILL="${LONG_PREFILL:-128}"
LONG_PREFILL_DYNAMIC="${LONG_PREFILL_DYNAMIC-}"
IDX_SPLIT="${IDX_SPLIT-32768}"
IDX_SPLIT_CHECK="${IDX_SPLIT_CHECK:-}"
FAIR_SHARE="${FAIR_SHARE-0.5}"
FAIR_CHUNK="${FAIR_CHUNK:-$D_FAIR_CHUNK}"
OFFLOAD_SINGLE_BUF="${OFFLOAD_SINGLE_BUF:-1}"
KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-auto}"
SPARE_RAM_GB="${SPARE_RAM_GB:-auto}"
MAX_OFFLOAD_GB="${MAX_OFFLOAD_GB:-540}"
WS8_V3="${WS8_V3:-1}"
M8_L2EF="${M8_L2EF:-1}"
X4C_FAST_SO="${X4C_FAST_SO:-}"
MIXED_WIDE_PAR="${MIXED_WIDE_PAR:-0}"
EXL3_SLAB_MB="${EXL3_SLAB_MB:-128}"
VLLM_MOET_VMM_COMPRESS="${VLLM_MOET_VMM_COMPRESS:-${VMM_COMPRESS:-0}}"
X4C_PREALLOC="${VLLM_TQ_EXL3_X4C_PREALLOC:-${X4C_PREALLOC:-0}}"
HOST_2M_PTE="${VLLM_MOET_HOST_2M_PTE:-${HOST_2M_PTE:-off}}"
IPC="${IPC:-$D_IPC}"
SHM_SIZE="${SHM_SIZE:-$D_SHM}"
CPUS="${CPUS:-}"
CPUSET_MEMS="${CPUSET_MEMS:-}"
CACHE_DIR="${CACHE_DIR:-$PWD/cache-$NAME}"
NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-SYS}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
RESTART_POLICY="${RESTART_POLICY:-no}"
DETACH="${DETACH:-1}"
DRY="${DRY:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"
DOCKER="${DOCKER:-docker}"
MEM_AVAIL_GB_OVERRIDE="${MEM_AVAIL_GB_OVERRIDE:-}"

for v in PORT MAX_MODEL_LEN MAX_SEQS BATCHED X4C_CHUNK IDX_FACTOR LONG_PREFILL GPU_BUSY_MIB MAX_OFFLOAD_GB EXL3_SLAB_MB; do
  [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "$v must be a non-negative integer, got ${!v}" >&2; exit 1; }
done
if (( EXL3_SLAB_MB > 0 && (EXL3_SLAB_MB & (EXL3_SLAB_MB - 1)) != 0 )); then
  echo "EXL3_SLAB_MB must be 0 or a positive power of 2, got $EXL3_SLAB_MB" >&2
  exit 1
fi
case "$GPU_CHECK$PROMPT_LOGPROBS_SAFE$OFFLOAD_SINGLE_BUF$WS8_V3$M8_L2EF$MIXED_WIDE_PAR$VLLM_MOET_VMM_COMPRESS$X4C_PREALLOC$DETACH$DRY" in
  [01][01][01][01][01][01][01][01][01][01]) ;;
  *) echo "boolean knobs (GPU_CHECK, PROMPT_LOGPROBS_SAFE, OFFLOAD_SINGLE_BUF, WS8_V3, M8_L2EF, MIXED_WIDE_PAR, VLLM_MOET_VMM_COMPRESS, X4C_PREALLOC, DETACH, DRY) must be 0 or 1" >&2; exit 1 ;;
esac
HOST_2M_PTE="${HOST_2M_PTE,,}"
case "$HOST_2M_PTE" in
  off|vmm) ;;
  uvm)
    echo "HOST_2M_PTE=uvm is refused for GLM-5.3 bulk-DMA CPU KV offload (regresses DMA 57.1 -> 35.6 GB/s); use off or vmm" >&2
    exit 1
    ;;
  *)
    echo "HOST_2M_PTE must be off or vmm, got $HOST_2M_PTE" >&2
    exit 1
    ;;
esac
case "$IPC" in host | private) ;; *) echo "IPC must be host or private, got $IPC" >&2; exit 1 ;; esac
[[ $(( MAX_SEQS * 4 * 2 )) -le 256 ]] || { echo "MAX_SEQS=$MAX_SEQS with MTP=3 exceeds 256-row EXL3 CUDA-graph envelope" >&2; exit 1; }
[[ -z "$IDX_SPLIT" || "$IDX_SPLIT" =~ ^[1-9][0-9]{0,8}$ ]] || { echo "IDX_SPLIT must be a positive integer or empty, got $IDX_SPLIT" >&2; exit 1; }
[[ -z "$FAIR_SHARE" || "$FAIR_SHARE" =~ ^0\.[0-9]{1,3}$ ]] || { echo "FAIR_SHARE must be 0.05..0.95 or empty, got $FAIR_SHARE" >&2; exit 1; }
[[ -z "$FAIR_CHUNK" || "$FAIR_CHUNK" =~ ^[1-9][0-9]*$ ]] || { echo "FAIR_CHUNK must be a positive integer or empty, got $FAIR_CHUNK" >&2; exit 1; }
[[ -z "$X4C_FAST_SO" || "$DRY" == "1" || -f "$X4C_FAST_SO" ]] || { echo "X4C_FAST_SO=$X4C_FAST_SO not found" >&2; exit 1; }

# Auto-size KV_OFFLOAD_GB from host MemAvailable when set to 'auto'
if [[ -n "$MEM_AVAIL_GB_OVERRIDE" ]]; then
  AVAIL_GB="$MEM_AVAIL_GB_OVERRIDE"
else
  AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
fi
if [[ "$SPARE_RAM_GB" == "auto" ]]; then
  if (( AVAIL_GB >= 512 )); then SPARE_RAM_GB=120
  elif (( AVAIL_GB >= 220 )); then SPARE_RAM_GB=64
  elif (( AVAIL_GB >= 96 )); then SPARE_RAM_GB=40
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
    if (( KV_OFFLOAD_GB > MAX_OFFLOAD_GB )); then KV_OFFLOAD_GB="$MAX_OFFLOAD_GB"; fi
  fi
else
  [[ "$KV_OFFLOAD_GB" =~ ^[0-9]+$ ]] || { echo "KV_OFFLOAD_GB must be 'auto' or an integer GiB, got $KV_OFFLOAD_GB" >&2; exit 1; }
fi

if [[ "$DRY" != "1" ]]; then
  [[ -f "$MODEL_DIR/config.json" ]] || { echo "missing $MODEL_DIR/config.json" >&2; exit 1; }
  [[ -f "$EXL3_CKPT_DIR/model.safetensors.index.json" ]] || { echo "missing $EXL3_CKPT_DIR/model.safetensors.index.json" >&2; exit 1; }
  if [[ "$BAKED" == "0" ]]; then
    for p in "$EXL3_BUNDLE_DIR/exl3/exl3_ckpt.py" "$EXL3_BUNDLE_DIR/exllamav3_ext/exllamav3_ext.so" \
             "$EXL3_BUNDLE_DIR/fd/exllamav3/ext.py" "$EXL3_BUNDLE_DIR/patched/modelopt.py" \
             "$EXL3_BUNDLE_DIR/patched/indexer.py"; do
      [[ -s "$p" ]] || { echo "missing bundle file $p" >&2; exit 1; }
    done
    if [[ "$VLLM_MOET_VMM_COMPRESS" == "1" ]]; then
      for p in "$MOE_L2_DIR/vmm_compress_sm120.py" "$MOE_L2_DIR/vmm_comp_alloc_sm120.c"; do
        [[ -s "$p" ]] || { echo "missing VMM compress helper $p" >&2; exit 1; }
      done
    fi
    if [[ "$HOST_2M_PTE" == "vmm" && "$OFFLOAD_SINGLE_BUF" == "1" && "$KV_OFFLOAD_GB" != "0" ]]; then
      for p in "$ENGRAM_2M_DIR/host_2m_pte_sm120.py" "$ENGRAM_2M_DIR/host_2m_pte_sm120.c"; do
        [[ -s "$p" ]] || { echo "missing host_2m_pte helper $p" >&2; exit 1; }
      done
    fi
  fi
  if (( KV_OFFLOAD_GB > 0 )); then
    if [[ "$OFFLOAD_SINGLE_BUF" == "1" ]]; then
      NEED_GB=$(( KV_OFFLOAD_GB + SPARE_RAM_GB ))
    else
      NEED_GB=$(( KV_OFFLOAD_GB * 5 / 4 + SPARE_RAM_GB ))
    fi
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
      [[ "$used" =~ ^[0-9]+$ ]] || { echo "card $idx ($uuid): non-numeric memory.used '$used'" >&2; exit 1; }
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
  --label "vllm-moet.line=glm53-exl3-${CARDS}c"
)
[[ "$DETACH" == "1" ]] && DOCKER_CMD+=(-d)
[[ -n "$CPUS" ]] && DOCKER_CMD+=(--cpuset-cpus "$CPUS")
[[ -n "$CPUSET_MEMS" ]] && DOCKER_CMD+=(--cpuset-mems "$CPUSET_MEMS")

DOCKER_CMD+=(
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_DEVICE_MAX_CONNECTIONS"
  -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL"
  -e FLASHINFER_DISABLE_VERSION_CHECK=1
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600
  -e TRITON_CACHE_DIR=/root/.cache/vllm/triton
  -e VLLM_TQ_FP8_LINEARS=fused_qkv_a_proj,q_b_proj,o_proj,shared_experts,indexer.wq_b,lm_head,eh_proj
  -e VLLM_TQ_FP8_CHANNEL=1
  -e VLLM_TQ_EXL3_MOE=/exl3ckpt
  -e VLLM_TQ_EXL3_TIER_DIR=/opt/exl3
  -e VLLM_TQ_EXL3_ACT_LIMIT=0
  -e VLLM_TQ_EXL3_PREFILL=x4c
  -e VLLM_TQ_EXL3_DROP_CACHE=0
  -e VLLM_TQ_EXL3_X4C_CHUNK="$X4C_CHUNK"
  -e VLLM_MOE_W2_EXL3_REPO=/opt/fd
  -e VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR=/opt/exl3/cubins
  -e VLLM_MOE_W2_EXL3_X4C_STRUCT=x4cf
  -e PYTHONPATH=/opt/exl3ext
  -e VLLM_TQ_INDEXER_PREFILL_FACTOR="$IDX_FACTOR"
  -e VLLM_MOET_VMM_COMPRESS="$VLLM_MOET_VMM_COMPRESS"
)
[[ "$X4C_PREALLOC" == "1" ]] && DOCKER_CMD+=(-e VLLM_TQ_EXL3_X4C_PREALLOC=1)
[[ -n "$PART" ]] && DOCKER_CMD+=(-e VLLM_PP_LAYER_PARTITION="$PART")
[[ -n "$LONG_PREFILL_DYNAMIC" ]] && DOCKER_CMD+=(-e VLLM_LONG_PREFILL_THRESHOLD_DYNAMIC="$LONG_PREFILL_DYNAMIC")

# Base mounts
DOCKER_CMD+=(
  -v "$CACHE_DIR":/root/.cache/vllm
  -v "$MODEL_DIR":/model:ro
  -v "$EXL3_CKPT_DIR":/exl3ckpt:ro
)
if [[ "$BAKED" == "0" ]]; then
  DOCKER_CMD+=(
    -v "$EXL3_BUNDLE_DIR/exl3":/opt/exl3:ro
    -v "$EXL3_BUNDLE_DIR/fd":/opt/fd:ro
    -v "$EXL3_BUNDLE_DIR/exllamav3_ext":/opt/exl3ext:ro
    -v "$EXL3_BUNDLE_DIR/patched/modelopt.py":/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/modelopt.py:ro
    -v "$EXL3_BUNDLE_DIR/patched/indexer.py":/usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/mla/indexer.py:ro
    -v "$MOE_L2_DIR":/opt/vllm-moet/dsv41_sm120/moe_l2:ro
  )

  # Overlay x4c-ws8-v3 cubins (just the 4 active K=3/K=4 m16x4cf files over /opt/exl3/cubins/)
  if [[ "$WS8_V3" == "1" ]]; then
    for cb in uk3_m16x4cf_k6144_n512.cubin dk3_m16x4cf_k512_n6144.cubin \
              uk4_m16x4cf_k6144_n512.cubin dk4_m16x4cf_k512_n6144.cubin; do
      DOCKER_CMD+=(-v "$WS8V3_DIR/$cb":"/opt/exl3/cubins/$cb":ro)
    done
  fi

  # Overlay m8_l2ef decode cubins (just the 4 active K=3/K=4 m8w/m8g files over /opt/exl3/cubins/)
  if [[ "$M8_L2EF" == "1" ]]; then
    for cb in uk3_m8w_k6144_n512.cubin dk3_m8g_k512_n6144.cubin \
              uk4_m8w_k6144_n512.cubin dk4_m8g_k512_n6144.cubin; do
      DOCKER_CMD+=(-v "$M8L2EF_DIR/$cb":"/opt/exl3/cubins/$cb":ro)
    done
  fi

  # Overlay T2.2 deterministic x4c_out + mixed K3/K4 wide/x4c library + exl3_tier.py / exl3_ckpt.py hooks
  if [[ -n "$X4C_FAST_SO" ]]; then
    DOCKER_CMD+=(
      -e VLLM_TQ_EXL3_X4C_FAST_SO=/opt/x4c-fast/libexl3_x4c_fast.so
      -e VLLM_TQ_EXL3_MIXED_WIDE_PAR="$MIXED_WIDE_PAR"
      -e VLLM_TQ_EXL3_SLAB_MB="$EXL3_SLAB_MB"
      -v "$TOOLS_DIR/exl3_ckpt.py":/opt/exl3/exl3_ckpt.py:ro
      -v "$TOOLS_DIR/exl3_tier.py":/opt/exl3/exl3_tier.py:ro
      -v "$X4C_FAST_SO":/opt/x4c-fast/libexl3_x4c_fast.so:ro
    )
  elif [[ "$VLLM_MOET_VMM_COMPRESS" == "1" || "$X4C_PREALLOC" == "1" ]]; then
    # Ensure VMM-aware exl3_tier.py (+ matching exl3_ckpt.py) are overlaid even without X4C_FAST_SO
    DOCKER_CMD+=(
      -e VLLM_TQ_EXL3_SLAB_MB="$EXL3_SLAB_MB"
      -v "$TOOLS_DIR/exl3_ckpt.py":/opt/exl3/exl3_ckpt.py:ro
      -v "$TOOLS_DIR/exl3_tier.py":/opt/exl3/exl3_tier.py:ro
    )
  fi

  # Overlay indexer TP/DCP=2 replica-pair split + L78 draft guard
  if [[ -n "$IDX_SPLIT" ]]; then
    DOCKER_CMD+=(
      -e VLLM_TQ_INDEXER_TP_SPLIT="$IDX_SPLIT"
      -v "$TOOLS_DIR/sparse_attn_indexer_l78.py":/usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/sparse_attn_indexer.py:ro
    )
    [[ -n "$IDX_SPLIT_CHECK" ]] && DOCKER_CMD+=(-e VLLM_TQ_INDEXER_TP_SPLIT_CHECK="$IDX_SPLIT_CHECK")
  fi

  # Overlay single-mmap pinned CPU KV offload (opt-in VLLM_MOET_HOST_2M_PTE=vmm only; uvm refused)
  if [[ "$OFFLOAD_SINGLE_BUF" == "1" && "$KV_OFFLOAD_GB" != "0" ]]; then
    DOCKER_CMD+=(
      -e VLLM_MOET_HOST_2M_PTE="$HOST_2M_PTE"
      -v "$TOOLS_DIR/gpu_worker_single_mmap.py":/usr/local/lib/python3.12/dist-packages/vllm/v1/kv_offload/cpu/gpu_worker.py:ro
      -v "$ENGRAM_2M_DIR":/opt/vllm-moet/dsv41_sm120/engram_2m_pte:ro
    )
  fi

  # Overlay TQ_FAIR slice scheduler
  if [[ -n "$FAIR_SHARE" ]]; then
    DOCKER_CMD+=(
      -e VLLM_TQ_FAIR_PREFILL_SHARE="$FAIR_SHARE"
      -v "$TOOLS_DIR/scheduler_fair_slice.py":/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py:ro
    )
    [[ -n "$FAIR_CHUNK" ]] && DOCKER_CMD+=(-e VLLM_TQ_FAIR_PREFILL_CHUNK="$FAIR_CHUNK")
  fi
else
  # Baked image (Dockerfile.sm120-glm53): all runtime modules, cubins, and libexl3_x4c_fast.so live inside the image
  DOCKER_CMD+=(
    -e VLLM_TQ_EXL3_X4C_FAST_SO=/opt/x4c-fast/libexl3_x4c_fast.so
    -e VLLM_TQ_EXL3_MIXED_WIDE_PAR="$MIXED_WIDE_PAR"
    -e VLLM_TQ_EXL3_SLAB_MB="$EXL3_SLAB_MB"
  )
  if [[ -n "$IDX_SPLIT" ]]; then
    DOCKER_CMD+=(-e VLLM_TQ_INDEXER_TP_SPLIT="$IDX_SPLIT")
    [[ -n "$IDX_SPLIT_CHECK" ]] && DOCKER_CMD+=(-e VLLM_TQ_INDEXER_TP_SPLIT_CHECK="$IDX_SPLIT_CHECK")
  fi
  if [[ "$OFFLOAD_SINGLE_BUF" == "1" && "$KV_OFFLOAD_GB" != "0" ]]; then
    DOCKER_CMD+=(-e VLLM_MOET_HOST_2M_PTE="$HOST_2M_PTE" -e VLLM_TQ_OFFLOAD_SINGLE_BUF=1)
  elif [[ "$OFFLOAD_SINGLE_BUF" == "0" ]]; then
    DOCKER_CMD+=(-e VLLM_TQ_OFFLOAD_SINGLE_BUF=0)
  fi
  if [[ -n "$FAIR_SHARE" ]]; then
    DOCKER_CMD+=(-e VLLM_TQ_FAIR_PREFILL_SHARE="$FAIR_SHARE")
    [[ -n "$FAIR_CHUNK" ]] && DOCKER_CMD+=(-e VLLM_TQ_FAIR_PREFILL_CHUNK="$FAIR_CHUNK")
  fi
fi

if [[ -n "$EXTRA_DOCKER_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_D_ARR=($EXTRA_DOCKER_ARGS)
  DOCKER_CMD+=("${EXTRA_D_ARR[@]}")
fi

# vLLM arguments
VLLM_ARGS=(
  --model /model
  --served-model-name "$SERVED_NAME"
)
if [[ -n "$SERVED_ALIASES" ]]; then
  # shellcheck disable=SC2206
  ALIAS_ARR=($SERVED_ALIASES)
  VLLM_ARGS+=("${ALIAS_ARR[@]}")
fi
VLLM_ARGS+=(
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  --decode-context-parallel-size "$DCP"
  --quantization modelopt_fp4
  --kv-cache-dtype nvfp4
  --reasoning-parser glm45
  --tool-call-parser glm47
  --enable-auto-tool-choice
  --trust-remote-code
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$BATCHED"
  --async-scheduling
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
  --long-prefill-token-threshold "$LONG_PREFILL"
)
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

echo "[glm53-exl3-${CARDS}c] baked=$BAKED TP=$TP PP=$PP DCP=$DCP mml=$MAX_MODEL_LEN util=$GPU_UTIL batched=$BATCHED x4c_chunk=$X4C_CHUNK idx_split=${IDX_SPLIT:-off} fair=${FAIR_SHARE:-off}(chunk=${FAIR_CHUNK:-default}) ws8v3=$WS8_V3 m8l2ef=$M8_L2EF x4c_fast=$([[ "$BAKED" == "1" || -n "$X4C_FAST_SO" ]] && echo 1 || echo 0) vmm_comp=$VLLM_MOET_VMM_COMPRESS(prealloc=$X4C_PREALLOC) kv_offload=${KV_OFFLOAD_GB}GiB(single_mmap=$OFFLOAD_SINGLE_BUF,host_2m=$HOST_2M_PTE,avail=${AVAIL_GB}GiB,spare=${SPARE_RAM_GB}GiB) bind=$BIND:$PORT"
if [[ "$DRY" == "1" ]]; then
  printf '%q ' "${DOCKER_CMD[@]}"
  echo
  exit 0
fi
exec "${DOCKER_CMD[@]}"
