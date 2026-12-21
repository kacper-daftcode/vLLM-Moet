#!/usr/bin/env bash
# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview — 4x RTX 5090 (32 GB, >=256 GB RAM, AVX-512) TP=4 MoET Hybrid.
#
# Full multimodal 422B-A24B model (Pixtral Vision, MTP k=3, 100% native lossless MXFP4 routed experts) across
# four 32 GB RTX 5090 GPUs (128 GiB total VRAM):
#   - ~40% of routed experts resident in VRAM (SLOTS=200/192 non-uniform, MTP layer36 boosted to 400)
#   - 4x sharded zero-sync H2D + SMEM repack (2.79 MiB/expert/card), Dual-Stream Hybrid Overlap (main_stream prio -1)
#   - EXL3 7/6-bpw trunk + 277 cubit SM120 direct SASS cubins tuned for 170 SMs + real-Hessian EXL3 K=4 draft lm_head
#   - Zero-VRAM pinned Host-RAM UVA tok_embeddings (-2.75 GiB) + 0-spill vpdpbusd AVX-512 VNNI CPU tier
#   - Smart page-cache discipline (evicts dead checkpoint safetensors; keeps all 512/512 experts hot in 256 GB RAM)
#
# Profiles (select via PROFILE=...):
#   PROFILE=fp8 (default) : SLOTS=200, 262K ctx FP8 VRAM KV (271K tokens), fastest C=1/C=4/C=8 & prefill
#   PROFILE=vram512k      : SLOTS=192, 524K ctx 100% VRAM 4-bit trellis-kv (586K tokens)
#   PROFILE=vram256k      : SLOTS=204, 262K ctx 100% VRAM 4-bit trellis-kv
#   PROFILE=1m            : SLOTS=200, native 1M ctx Cold-RAM UVA 4-bit trellis-kv (1.22M tokens, ~4.0 GiB RAM/rank)
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6}"
: "${STORE_DIR:=/srv/nemochonk-flash-hybrid/store}"

PROFILE="${PROFILE:-fp8}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r14}"
NAME="${NAME:-nemochonk-flash-4x5090}"
GPUS="${GPUS:-0,1,2,3}"
PORT="${PORT:-8024}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-flash-4x5090/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
CPUSET="${CPUSET:-}"
DOCKER="${DOCKER:-docker}"

DEFAULT_EXL3=1
DEFAULT_LANG_ONLY=0
DEFAULT_EAGER=0
DEFAULT_SPEC=3
DEFAULT_SEQS=8
DEFAULT_BATCH=2048
DEFAULT_CG=32
DEFAULT_PROMO=1
DEFAULT_FAST_OPS=1
DEFAULT_GDP_FUSED=1
DEFAULT_ZPLANE_MUON=1
DEFAULT_HYBRID_OVERLAP=1
DEFAULT_GATE_TOPK_FUSED=1
DEFAULT_MTP_SLOTS=400
DEFAULT_CPU_PREFILL_MAX_M=96

case "$PROFILE" in
  fp8)
    DEFAULT_SLOTS=200; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=262144; DEFAULT_KVMEM=2400000000 ;;
  vram512k)
    DEFAULT_SLOTS=192; DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=524288; DEFAULT_KVMEM=3100000000 ;;
  vram256k)
    DEFAULT_SLOTS=204; DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=262144; DEFAULT_KVMEM=1850000000 ;;
  1m)
    DEFAULT_SLOTS=200; DEFAULT_TKV=1; DEFAULT_COLD=1; DEFAULT_MAXLEN=1048576; DEFAULT_KVMEM=2250000000 ;;
  bf16ref)
    DEFAULT_SLOTS=140; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=8192; DEFAULT_KVMEM=500000000
    DEFAULT_EXL3=0; DEFAULT_LANG_ONLY=1; DEFAULT_EAGER=1; DEFAULT_SPEC=0; DEFAULT_SEQS=2
    DEFAULT_CG=16; DEFAULT_PROMO=0; DEFAULT_FAST_OPS=0; DEFAULT_GDP_FUSED=0; DEFAULT_ZPLANE_MUON=0
    DEFAULT_HYBRID_OVERLAP=0; DEFAULT_GATE_TOPK_FUSED=0; DEFAULT_MTP_SLOTS=""; DEFAULT_CPU_PREFILL_MAX_M=0 ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: fp8 | vram512k | vram256k | 1m | bf16ref)" >&2; exit 1 ;;
esac

SLOTS="${SLOTS:-$DEFAULT_SLOTS}"
TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TKV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAXLEN}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-$DEFAULT_KVMEM}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
EXL3_ENABLED="${EXL3_ENABLED:-$DEFAULT_EXL3}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-$DEFAULT_LANG_ONLY}"
ENFORCE_EAGER="${ENFORCE_EAGER:-$DEFAULT_EAGER}"
SPEC_TOKENS="${SPEC_TOKENS:-$DEFAULT_SPEC}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$DEFAULT_SEQS}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$DEFAULT_BATCH}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-$DEFAULT_CG}"
SCRATCH="${SCRATCH:-16}"
PROMOTIONS="${PROMOTIONS:-$DEFAULT_PROMO}"
PROMOTE_WINDOW="${PROMOTE_WINDOW:-6}"
PROMOTE_CAP="${PROMOTE_CAP:-2}"
PROMOTE_EVERY="${PROMOTE_EVERY:-4}"
MTP_SLOTS="${MTP_SLOTS-$DEFAULT_MTP_SLOTS}"
CPU_PREFILL_MAX_M="${CPU_PREFILL_MAX_M:-$DEFAULT_CPU_PREFILL_MAX_M}"
WAVES="${WAVES:-8}"
FAST_OPS="${FAST_OPS:-$DEFAULT_FAST_OPS}"
GDP_FUSED="${GDP_FUSED:-$DEFAULT_GDP_FUSED}"
ZPLANE_MUON="${ZPLANE_MUON:-$DEFAULT_ZPLANE_MUON}"
HYBRID_OVERLAP="${HYBRID_OVERLAP:-$DEFAULT_HYBRID_OVERLAP}"
GATE_TOPK_FUSED="${GATE_TOPK_FUSED:-$DEFAULT_GATE_TOPK_FUSED}"
DOWNPROJ_MXFP8="${DOWNPROJ_MXFP8:-0}"
CE_AR="${CE_AR:-0}"
DISABLE_CUSTOM_AR="${DISABLE_CUSTOM_AR:-1}"
P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS:-16}"
DISPATCHER_CPU="${DISPATCHER_CPU:-}"
POOL_CPUS="${POOL_CPUS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-}"
if [[ "$EXL3_ENABLED" == "1" ]]; then
  if [[ "$DRAFT_LMHEAD_EXL3" == "none" || "$DRAFT_LMHEAD_EXL3" == "off" ]]; then
    DRAFT_LMHEAD_EXL3=""
  elif [[ -z "$DRAFT_LMHEAD_EXL3" ]]; then
    if [[ -f "$EXL3_DIR/draft_lm_head_k4.safetensors" ]]; then
      DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k4.safetensors"
    elif [[ -f "$EXL3_DIR/draft_lm_head_k3.safetensors" ]]; then
      DRAFT_LMHEAD_EXL3="/exl3/draft_lm_head_k3.safetensors"
    fi
  fi
else
  DRAFT_LMHEAD_EXL3=""
fi

# Auto-size physical CPU pool when CPUSET is not constraining cores.
# On 32-core 4-CCD hosts: 28 balanced participants (7/CCD, exact divisor of B2=224; dispatcher CPU 1 + 27 workers),
# leaving 1 physical core/CCD (0, 8, 16, 24) free for the four TP=4 GPU worker processes.
if [[ -z "$CPUSET" && -z "$POOL_CPUS" ]]; then
  N_PHYS=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)
  [[ "${N_PHYS:-0}" -ge 1 ]] || N_PHYS=$(nproc --all)
  if [[ "$N_PHYS" -eq 32 ]]; then
    POOL_CPUS="2,3,4,5,6,7,9,10,11,12,13,14,15,17,18,19,20,21,22,23,25,26,27,28,29,30,31"
    [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="1"
  else
    if [[ "$N_PHYS" -gt 32 ]]; then
      MAX_W=$(( N_PHYS <= 62 ? N_PHYS - 1 : 61 ))
    elif [[ "$N_PHYS" -ge 16 ]]; then
      MAX_W=15
    elif [[ "$N_PHYS" -gt 2 ]]; then
      MAX_W=$(( N_PHYS - 1 ))
    else
      MAX_W=0
    fi
    if [[ "$MAX_W" -ge 2 ]]; then
      POOL_CPUS=$(seq -s, 2 "$MAX_W")
      [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="1"
    fi
  fi
fi

[[ -f "$MODEL_DIR/params.json" ]] || { echo "Missing params.json in MODEL_DIR=$MODEL_DIR" >&2; exit 1; }
[[ -f "$STORE_DIR/layer00.bin" ]] || { echo "Missing MXFP4 store in STORE_DIR=$STORE_DIR (layer00.bin..layer36.bin)" >&2; exit 1; }
if [[ "$EXL3_ENABLED" == "1" ]]; then
  [[ -d "$EXL3_DIR" ]] || { echo "Missing EXL3_DIR=$EXL3_DIR" >&2; exit 1; }
fi
mkdir -p "$CACHE_DIR/dot-cache" "$CACHE_DIR/deep_gemm"

DEV_FLAGS=()
IFS=',' read -ra GPU_ARR <<< "$GPUS"
if [[ "${#GPU_ARR[@]}" -ne 4 ]]; then
  echo "Expected 4 GPU indices in GPUS='$GPUS' for TP=4" >&2; exit 1
fi
ALL_NUMERIC=1
for g in "${GPU_ARR[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] || { ALL_NUMERIC=0; break; }
done
if [[ "$ALL_NUMERIC" == "1" ]]; then
  DEV_FLAGS=(--device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools)
  for g in "${GPU_ARR[@]}"; do
    DEV_FLAGS+=(--device "/dev/nvidia${g}")
  done
fi

CPU_FLAGS=()
[[ -n "$CPUSET" ]] && CPU_FLAGS+=(--cpuset-cpus "$CPUSET")

MOUNTS=(
  -v "${MODEL_DIR}:/model:ro"
  -v "${STORE_DIR}:/store:ro"
  -v "${CACHE_DIR}/dot-cache:/root/.cache"
  -v "${CACHE_DIR}/deep_gemm:/root/.deep_gemm"
)
EXL3_ENV=()
if [[ "$EXL3_ENABLED" == "1" ]]; then
  MOUNTS+=(-v "${EXL3_DIR}:/exl3:ro")
  EXL3_ENV+=(
    -e VLLM_MOET_FLASH_EXL3_CKPT=/exl3
    -e VLLM_MOET_FLASH_SASS_K7="${SASS_K7:-1}"
    -e VLLM_MOET_FLASH_SASS_K6="${SASS_K6:-1}"
    -e VLLM_MOET_FLASH_SASS_SPLITK="${SASS_SPLITK:-1}"
    -e VLLM_MOET_FLASH_SASS_FUSED="${SASS_FUSED:-1}"
    -e VLLM_MOET_FLASH_SASS_FUSED_ALL="${SASS_FUSED_ALL:-1}"
    -e VLLM_MOET_FLASH_SASS_PDL="${SASS_PDL:-1}"
    -e VLLM_MOET_FLASH_DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3}"
  )
fi

POOL_ENV=()
[[ -n "$DISPATCHER_CPU" ]] && POOL_ENV+=(-e "VLLM_MOET_FLASH_DISPATCHER_CPU=${DISPATCHER_CPU}")
[[ -n "$POOL_CPUS" ]] && POOL_ENV+=(-e "VLLM_MOET_FLASH_POOL_CPUS=${POOL_CPUS}")

VLLM_ARGS=(
  --model /model
  --served-model-name "$SERVED_NAME"
  --tensor-parallel-size 4
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
  --kv-cache-memory "$KV_CACHE_MEMORY"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE"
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
[[ "$DISABLE_CUSTOM_AR" == "1" ]] && VLLM_ARGS+=(--disable-custom-all-reduce)
[[ "$LANGUAGE_MODEL_ONLY" == "1" ]] && VLLM_ARGS+=(--language-model-only)
[[ "$ENFORCE_EAGER" == "1" ]] && VLLM_ARGS+=(--enforce-eager)
if [[ "$SPEC_TOKENS" != "0" ]]; then
  VLLM_ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}, \"use_local_argmax_reduction\": true}")
fi

if $DOCKER ps -q -f "name=^${NAME}$" -f status=running | grep -q .; then
  echo "Container $NAME is already running — stop it first ($DOCKER stop -t 60 $NAME)"
  exit 0
fi
$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true

# shellcheck disable=SC2086
$DOCKER run -d --name "$NAME" --restart no \
  --gpus "\"device=${GPUS}\"" \
  "${DEV_FLAGS[@]}" \
  "${CPU_FLAGS[@]}" \
  --ipc host --shm-size 32g \
  -p "${BIND}${PORT}:${PORT}" \
  --ulimit memlock=-1:-1 --ulimit stack=67108864 \
  "${MOUNTS[@]}" \
  -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}" \
  -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
  -e NCCL_P2P_DISABLE=0 -e NCCL_P2P_LEVEL=SYS \
  -e VLLM_MOET_VMM_COMPRESS=0 \
  -e VLLM_MOET_GDP_SM120=1 \
  -e VLLM_MOET_GATE_SM120=1 \
  -e VLLM_MOET_SPARSE_MQA_DRAFT_META=1 \
  -e VLLM_MOET_P2P_AR=1 \
  -e VLLM_MOET_P2P_AR_WIDE=1 \
  -e VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8 \
  -e VLLM_MOET_P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS}" \
  -e VLLM_MOET_P2P_AR_MAX_ROWS=64 \
  -e VLLM_MOET_P2P_AR_PDL=1 \
  -e VLLM_MOET_P2P_XOR=1 \
  -e VLLM_MOET_P2P_AR_TWOSHOT_W2=1 \
  -e VLLM_MOET_CE_AR="${CE_AR}" \
  -e VLLM_MOET_CE_AR_PIECES=12 \
  -e VLLM_MOET_ROUTED_MOE_OVERLAP=0 \
  -e VLLM_MOET_ZPLANE_LMHEAD=0 \
  -e VLLM_MOET_ZPLANE_BF16=0 \
  -e VLLM_MOET_FLASH_MODEL_DIR=/model \
  -e VLLM_MOET_FLASH_CPU_EMBED=1 \
  -e VLLM_MOET_FLASH_DOWNPROJ_MXFP8="${DOWNPROJ_MXFP8}" \
  -e VLLM_MOET_FLASH_FAST_OPS="${FAST_OPS}" \
  -e VLLM_MOET_GDP_SPAGHETTI_FUSED="${GDP_FUSED}" \
  -e VLLM_MOET_FLASH_ZPLANE_MUON="${ZPLANE_MUON}" \
  -e VLLM_MOET_GATE_TOPK_FUSED_SM120="${GATE_TOPK_FUSED}" \
  -e VLLM_MOET_FLASH_HYBRID=1 \
  -e VLLM_MOET_FLASH_HYBRID_OVERLAP="${HYBRID_OVERLAP}" \
  -e VLLM_MOET_FLASH_STORE=/store \
  -e VLLM_MOET_FLASH_SLOTS="${SLOTS}" \
  -e VLLM_MOET_FLASH_MTP_SLOTS="${MTP_SLOTS}" \
  -e VLLM_MOET_FLASH_SCRATCH="${SCRATCH}" \
  -e VLLM_MOET_FLASH_CPU_PREFILL_MAX_M="${CPU_PREFILL_MAX_M}" \
  -e VLLM_MOET_FLASH_WAVES="${WAVES}" \
  -e VLLM_MOET_FLASH_PREFILL_OVERLAP=1 \
  -e VLLM_MOET_FLASH_PROMOTIONS="${PROMOTIONS}" \
  -e VLLM_MOET_FLASH_PROMOTE_WINDOW="${PROMOTE_WINDOW}" \
  -e VLLM_MOET_FLASH_PROMOTE_CAP="${PROMOTE_CAP}" \
  -e VLLM_MOET_FLASH_PROMOTE_EVERY="${PROMOTE_EVERY}" \
  -e VLLM_MOET_FLASH_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_FLASH_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_FLASH_PREFILL_WS_ROWS=65536 \
  -e VLLM_MOET_FLASH_INDEXER_WS_MULT=1 \
  "${EXL3_ENV[@]}" \
  "${POOL_ENV[@]}" \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  "${VLLM_ARGS[@]}" \
  $EXTRA_ARGS

echo "Started $NAME (4x RTX 5090 TP=4 Hybrid, profile=$PROFILE, gpus=$GPUS, slots=$SLOTS, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, cold_ram=$TRELLIS_CPU_RAM, max_len=$MAX_MODEL_LEN, port=$PORT)"
