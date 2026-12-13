#!/usr/bin/env bash
# Qwen4-35B-A3B (EXL3 MUL1 routed + 6/7-bpw dense + 4-bit trellis-kv QSA) on 1x RTX 5090 (sm_120).
# Reference doc: docs/qwen4-sm120.md | Agent recipe: recipes/qwen4-35b-exl3-1x5090.md
#
# Required env:
#   GPUS             single free RTX 5090 index or UUID (e.g. GPUS=0); no default, 'all' refused
#   MODEL_DIR        either:
#                      - unified HF directory containing base/ and exl3/ (e.g. thepiratelab/Qwen4-35B-A3B-EXL3-5.75-d7), OR
#                      - split hybrid-base directory (requires EXL3_CKPT_DIR as well)
#
# Optional knobs:
#   EXL3_CKPT_DIR    EXL3 MUL1 checkpoint dir (auto-resolved to $MODEL_DIR/exl3 when MODEL_DIR is unified)
#   EXL3_REPO        host exllamav3 checkout override ("" = use /opt/exllamav3 baked into Dockerfile.sm120-qwen4)
#   IMAGE            container image (default ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1)
#   NAME             container name (default qwen4-35b-5090)
#   PORT             host port (default 8004)    BIND (default 127.0.0.1)
#   SERVED_NAME      API model name (default qwen4-35b-a3b)
#   KV_DTYPE         trellis (default) | nvfp4 | fp8 | bfloat16
#   INDEXER_KV_DTYPE fp8 (default) | bf16
#   TRELLIS_CPU_RAM  1 = allocate main trellis-kv in NUMA-local pinned Host RAM UVA (unlocks 1M+ ctx & C=8 @ 256K)
#   HOST_2M_PTE      off (default) | uvm | vmm — 2 MiB GMMU PTEs for Cold-RAM trellis-kv & BF16 PLE UVA tables
#   GPU_UTIL         gpu-memory-utilization (default 0.97)
#   KV_CACHE_MEMORY  explicit KV pool size (e.g. 2500M for 262K VRAM; auto 900M/3000M when TRELLIS_CPU_RAM=1)
#   MAX_MODEL_LEN    auto (default) or explicit integer (e.g. 262144, 1048576)
#   MAX_SEQS         max concurrent sequences (default 16)
#   BATCHED          max-num-batched-tokens (default 2048)
#   MTP_TOKENS       speculative MTP draft tokens (default 3; 0 = disable MTP)
#   TEXT_ONLY        1 = pass --language-model-only (saves ~0.35 GiB ViT VRAM)
#   RUST_FRONTEND    1 = VLLM_USE_RUST_FRONTEND=1 (default 1)
#   GPU_CHECK        1 = refuse launch if target GPU has > GPU_BUSY_MIB used (default 1)
#   GPU_BUSY_MIB     busy threshold MiB (default 1024)
#   CACHE_DIR        vLLM/torch.compile cache dir (default $PWD/cache-$NAME)
#   HOST_RAM_GIB_OVERRIDE  override detected host RAM GiB (for dry-run/testing)
#   DOCKER           docker command (default sudo -n docker)
#   DRY              1 = print docker run command without executing
#   DETACH           1 = -d (default 1)
set -euo pipefail

: "${GPUS:?GPUS (single card index or UUID, e.g. GPUS=0) is required}"
: "${MODEL_DIR:?MODEL_DIR (unified HF dir with base/+exl3/ or hybrid-base dir) is required}"

[[ ! ",${GPUS,,}," == *,all,* ]] || { echo "GPUS='all' is refused; name one card explicitly" >&2; exit 1; }
[[ "$GPUS" != *,* ]] || { echo "run-qwen4-5090.sh targets a single GPU (TP=1), got GPUS=$GPUS" >&2; exit 1; }

DRY="${DRY:-0}"
CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-32}"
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

EXL3_REPO="${EXL3_REPO:-}"
if [[ "$DRY" != "1" ]]; then
  [[ -d "$MODEL_DIR" ]] || { echo "MODEL_DIR not found: $MODEL_DIR" >&2; exit 1; }
  [[ -d "$EXL3_CKPT_DIR" ]] || { echo "EXL3_CKPT_DIR not found: $EXL3_CKPT_DIR" >&2; exit 1; }
  if [[ -n "$EXL3_REPO" ]]; then
    [[ -d "$EXL3_REPO" ]] || { echo "EXL3_REPO not found: $EXL3_REPO" >&2; exit 1; }
  fi
fi

IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1}"
NAME="${NAME:-qwen4-35b-5090}"
PORT="${PORT:-8004}"
BIND="${BIND:-127.0.0.1}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
KV_DTYPE="${KV_DTYPE:-trellis}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-0}"
HOST_2M_PTE="${HOST_2M_PTE:-uvm}"
case "$HOST_2M_PTE" in
  off|uvm|vmm) ;;
  *) echo "HOST_2M_PTE must be off, uvm, or vmm, got '$HOST_2M_PTE'" >&2; exit 1 ;;
esac
SPARSE_INDEXER_MAX_LOGITS_MB="${SPARSE_INDEXER_MAX_LOGITS_MB:-$( [[ "$TRELLIS_CPU_RAM" == "1" ]] && echo 128 || echo 512 )}"
GPU_UTIL="${GPU_UTIL:-0.97}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-auto}"
MAX_SEQS="${MAX_SEQS:-16}"
BATCHED="${BATCHED:-2048}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-}"
if [[ "$TRELLIS_CPU_RAM" == "1" && -z "$KV_CACHE_MEMORY" ]]; then
  if [[ -n "${HOST_RAM_GIB_OVERRIDE:-}" ]]; then
    host_ram_gib="$HOST_RAM_GIB_OVERRIDE"
  else
    host_ram_gib="$(awk '/^MemTotal:/{printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 128)"
  fi
  if [[ "$host_ram_gib" -le 96 ]]; then
    # 64 GiB workstation preset: ~38.15 GiB exact-mmap BF16 PLE + ~13.6 GiB trellis-kv (~55 GiB total, 1.17M pool)
    KV_CACHE_MEMORY="900M"
  else
    # High-RAM server preset: ~38.15 GiB PLE + ~45.5 GiB trellis-kv (~88 GiB total, 3.93M pool, C=8 @ 268K)
    KV_CACHE_MEMORY="3000M"
  fi
fi
MTP_TOKENS="${MTP_TOKENS:-3}"
TEXT_ONLY="${TEXT_ONLY:-0}"
RUST_FRONTEND="${RUST_FRONTEND:-1}"
GPU_CHECK="${GPU_CHECK:-1}"
GPU_BUSY_MIB="${GPU_BUSY_MIB:-1024}"
CACHE_DIR="${CACHE_DIR:-$PWD/cache-${NAME}}"
FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-${CACHE_DIR}/flashinfer}"
RESTART_POLICY="${RESTART_POLICY:-unless-stopped}"
DOCKER="${DOCKER:-sudo -n docker}"
DETACH="${DETACH:-1}"

if [[ "$GPU_CHECK" == "1" && "$DRY" != "1" ]]; then
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPUS" 2>/dev/null | head -n1 | tr -d ' ')"
  if [[ -n "$used" && "$used" -gt "$GPU_BUSY_MIB" ]]; then
    echo "REFUSED: GPU $GPUS currently uses ${used} MiB (> ${GPU_BUSY_MIB} MiB). Free it before launching." >&2
    exit 1
  fi
fi

if [[ "$DRY" != "1" ]]; then
  mkdir -p "$CACHE_DIR" "$FLASHINFER_CACHE_DIR"
  MODEL_DIR="$(readlink -f "$MODEL_DIR")"
  EXL3_CKPT_DIR="$(readlink -f "$EXL3_CKPT_DIR")"
fi
MODEL_PARENT="$(dirname "$MODEL_DIR")"

VLLM_ARGS=(
  "$MODEL_DIR"
  --served-model-name "$SERVED_NAME"
  --trust-remote-code
  --quantization exl3
  --dtype bfloat16
  --tensor-parallel-size 1
  --enable-prefix-caching
  --gpu-memory-utilization "$GPU_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$BATCHED"
  --kv-cache-dtype "$KV_DTYPE"
  --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
  --compilation-config '{"max_cudagraph_capture_size":32}'
  --disable-flashinfer-autotune
  --enable-auto-tool-choice
  --tool-call-parser qwen4
  --reasoning-parser qwen4
  --host 0.0.0.0
  --port 8000
)

if [[ "$MTP_TOKENS" -gt 0 ]]; then
  VLLM_ARGS+=(
    --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}"
  )
fi
if [[ -n "$KV_CACHE_MEMORY" ]]; then
  VLLM_ARGS+=(--kv-cache-memory "$KV_CACHE_MEMORY")
fi
if [[ "$TEXT_ONLY" == "1" ]]; then
  VLLM_ARGS+=(--language-model-only)
fi

read -r -a DOCKER_CMD <<< "$DOCKER"

DOCKER_ARGS=(
  run
)
if [[ "$DETACH" == "1" ]]; then
  DOCKER_ARGS+=(-d "--restart=${RESTART_POLICY}")
else
  DOCKER_ARGS+=(--rm -it)
fi
DOCKER_ARGS+=(
  --name "$NAME"
  --gpus "device=${GPUS}"
  --ipc=host
  --shm-size=16g
  --ulimit memlock=-1:-1
  -p "${BIND}:${PORT}:8000"
  -v "$MODEL_PARENT":"$MODEL_PARENT":ro
  -v "$EXL3_CKPT_DIR":/exl3-ckpt:ro
)
if [[ -n "$EXL3_REPO" ]]; then
  DOCKER_ARGS+=(-v "$EXL3_REPO":/opt/exllamav3:ro)
fi
DOCKER_ARGS+=(
  -v "$CACHE_DIR":/root/.cache/vllm
  -v "$FLASHINFER_CACHE_DIR":/root/.cache/flashinfer
  -e CUDA_DEVICE_MAX_CONNECTIONS="$CUDA_DEVICE_MAX_CONNECTIONS"
  -e VLLM_MOET_EXL3_CKPT=/exl3-ckpt
  -e VLLM_MOET_EXL3_REPO=/opt/exllamav3
  -e VLLM_USE_RUST_FRONTEND="$RUST_FRONTEND"
  -e VLLM_QWEN4_TRELLIS_CPU_RAM="$TRELLIS_CPU_RAM"
  -e VLLM_MOET_HOST_2M_PTE="$HOST_2M_PTE"
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="$SPARSE_INDEXER_MAX_LOGITS_MB"
  "$IMAGE"
  "${VLLM_ARGS[@]}"
)

if [[ "$DRY" == "1" ]]; then
  printf '%q ' "${DOCKER_CMD[@]}" "${DOCKER_ARGS[@]}"
  printf '\n'
  exit 0
fi

exec "${DOCKER_CMD[@]}" "${DOCKER_ARGS[@]}"
