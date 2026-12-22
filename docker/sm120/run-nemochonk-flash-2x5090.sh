#!/usr/bin/env bash
# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview — 2x RTX 5090 (32 GB, >=256 GB RAM, AVX-512) TP=2 MoET Hybrid.
#
# Full multimodal 422B-A24B model (Pixtral Vision, MTP, 100% native lossless MXFP4 routed experts) across
# two 32 GB RTX 5090 GPUs (64 GiB total VRAM):
#   - ~18-19% of routed experts resident in VRAM (Dynamic-Aware DP SLOTS=84..96, MTP layer36 boosted to 184-208)
#   - Global-Budgeted Frequency-Decayed EMA promotion (GlobEMA, K_global=16, <89 MiB/cycle burst)
#   - 2x sharded zero-sync parallel AVX-512 NT-store gather + SMEM repack (5.58 MiB/expert/card)
#   - Dual-Stream Hybrid Overlap (main_stream prio -1) + 1-launch TP=2 P2P AR v5 + 277 cubit SM120 SASS cubins
#   - Zero-VRAM pinned Host-RAM UVA tok_embeddings + single-barrier 0-spill Zen 5 AVX-512 VNNI CPU tier (up to 151 GB/s)
#   - Lossless VRAM recovery (~1.5 GiB/card: early bit-exact BF16 gate release, compact workspaces, SCRATCH=8)
#
# Profiles (select via PROFILE=...):
#   PROFILE=vram256k (default) : SLOTS=92, 262K ctx 100% VRAM 4-bit trellis-kv (~289K tokens), max speed + 262K ctx
#   PROFILE=fp8                : SLOTS=88, 262K ctx FP8 VRAM KV (~276K tokens), fastest prefill & FP8 KV
#   PROFILE=fp8_131k           : SLOTS=96, 131K ctx FP8 VRAM KV (~143K tokens), max SLOTS FP8 KV
#   PROFILE=vram512k           : SLOTS=84, 524K ctx 100% VRAM 4-bit trellis-kv (~571K tokens)
#   PROFILE=1m                 : SLOTS=88, native 1M ctx Cold-RAM UVA 4-bit trellis-kv (~1.18M tokens, ~4.1 GiB RAM/rank)
set -euo pipefail

: "${MODEL_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-Preview}"
: "${EXL3_DIR:=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6}"
: "${STORE_DIR:=/srv/nemochonk-flash-hybrid/store}"

PROFILE="${PROFILE:-vram256k}"
IMAGE="${IMAGE:-ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r15}"
NAME="${NAME:-nemochonk-flash-2x5090}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8025}"
BIND="${BIND-127.0.0.1:}"
CACHE_DIR="${CACHE_DIR:-/srv/nemochonk-flash-2x5090/cache-${NAME}}"
SERVED_NAME="${SERVED_NAME:-mistralai/NemoChonk-Flash-422B-A24B-Preview}"
CPUSET="${CPUSET:-}"
DOCKER="${DOCKER:-docker}"

DEFAULT_EXL3=1
DEFAULT_LANG_ONLY=0
DEFAULT_EAGER=0
DEFAULT_SPEC=2
DEFAULT_SEQS=8
DEFAULT_BATCH=2048
DEFAULT_CG=24
DEFAULT_PROMO=1
DEFAULT_PROMO_POLICY="ema"
DEFAULT_PROMO_EVERY=1
DEFAULT_PROMO_CAP=3
DEFAULT_PROMO_GLOBAL_CAP=24
DEFAULT_EMA_DECAY="0.985"
DEFAULT_EMA_MARGIN="1.5"
DEFAULT_EMA_MIN_DELTA="3.5"
DEFAULT_EMA_MTP_WEIGHT="2.0"
DEFAULT_FAST_OPS=1
DEFAULT_GDP_FUSED=1
DEFAULT_ZPLANE_MUON=0
DEFAULT_HYBRID_OVERLAP=1
DEFAULT_GATE_TOPK_FUSED=1
DEFAULT_FREE_FP32_GATE=1
DEFAULT_COMPACT_WS=1
DEFAULT_MTP_SLOTS=""
DEFAULT_CPU_PREFILL_MAX_M=96
DEFAULT_PF_WS_ROWS=32768

case "$PROFILE" in
  vram256k)
    DEFAULT_SLOTS=94; DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=262144; DEFAULT_KVMEM=1650000000; DEFAULT_PF_WS_ROWS=32768 ;;
  fp8)
    DEFAULT_SLOTS=90; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=262144; DEFAULT_KVMEM=2450000000; DEFAULT_PF_WS_ROWS=32768 ;;
  fp8_131k)
    DEFAULT_SLOTS=96; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=131072; DEFAULT_KVMEM=1380000000; DEFAULT_PF_WS_ROWS=16384 ;;
  vram512k)
    DEFAULT_SLOTS=86; DEFAULT_TKV=1; DEFAULT_COLD=0; DEFAULT_MAXLEN=524288; DEFAULT_KVMEM=3100000000; DEFAULT_PF_WS_ROWS=65536 ;;
  1m)
    DEFAULT_SLOTS=90; DEFAULT_TKV=1; DEFAULT_COLD=1; DEFAULT_MAXLEN=1048576; DEFAULT_KVMEM=2260000000; DEFAULT_PF_WS_ROWS=65536 ;;
  bf16ref)
    DEFAULT_SLOTS=48; DEFAULT_TKV=0; DEFAULT_COLD=0; DEFAULT_MAXLEN=8192; DEFAULT_KVMEM=500000000; DEFAULT_PF_WS_ROWS=16384
    DEFAULT_EXL3=0; DEFAULT_LANG_ONLY=1; DEFAULT_EAGER=1; DEFAULT_SPEC=0; DEFAULT_SEQS=2
    DEFAULT_CG=16; DEFAULT_PROMO=0; DEFAULT_FAST_OPS=0; DEFAULT_GDP_FUSED=0; DEFAULT_ZPLANE_MUON=0
    DEFAULT_HYBRID_OVERLAP=0; DEFAULT_GATE_TOPK_FUSED=0; DEFAULT_FREE_FP32_GATE=0; DEFAULT_COMPACT_WS=0
    DEFAULT_CPU_PREFILL_MAX_M=0 ;;
  *)
    echo "Unknown PROFILE='$PROFILE' (expected: vram256k | fp8 | fp8_131k | vram512k | 1m | bf16ref)" >&2; exit 1 ;;
esac

SLOTS="${SLOTS:-$DEFAULT_SLOTS}"
TRELLIS_KV="${TRELLIS_KV:-$DEFAULT_TKV}"
TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM:-$DEFAULT_COLD}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$DEFAULT_MAXLEN}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-$DEFAULT_KVMEM}"
PREFILL_WS_ROWS="${PREFILL_WS_ROWS:-$DEFAULT_PF_WS_ROWS}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
EXL3_ENABLED="${EXL3_ENABLED:-$DEFAULT_EXL3}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-$DEFAULT_LANG_ONLY}"
ENFORCE_EAGER="${ENFORCE_EAGER:-$DEFAULT_EAGER}"
SPEC_TOKENS="${SPEC_TOKENS:-$DEFAULT_SPEC}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$DEFAULT_SEQS}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-$DEFAULT_BATCH}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-$DEFAULT_CG}"
SCRATCH="${SCRATCH:-8}"
PROMOTIONS="${PROMOTIONS:-$DEFAULT_PROMO}"
PROMOTE_POLICY="${PROMOTE_POLICY:-$DEFAULT_PROMO_POLICY}"
PROMOTE_WINDOW="${PROMOTE_WINDOW:-6}"
PROMOTE_CAP="${PROMOTE_CAP:-$DEFAULT_PROMO_CAP}"
PROMOTE_EVERY="${PROMOTE_EVERY:-$DEFAULT_PROMO_EVERY}"
PROMOTE_GLOBAL_CAP="${PROMOTE_GLOBAL_CAP:-$DEFAULT_PROMO_GLOBAL_CAP}"
EMA_DECAY="${EMA_DECAY:-$DEFAULT_EMA_DECAY}"
EMA_MARGIN="${EMA_MARGIN:-$DEFAULT_EMA_MARGIN}"
EMA_MIN_DELTA="${EMA_MIN_DELTA:-$DEFAULT_EMA_MIN_DELTA}"
EMA_MTP_WEIGHT="${EMA_MTP_WEIGHT:-$DEFAULT_EMA_MTP_WEIGHT}"
MTP_SLOTS="${MTP_SLOTS-$DEFAULT_MTP_SLOTS}"
CPU_PREFILL_MAX_M="${CPU_PREFILL_MAX_M:-$DEFAULT_CPU_PREFILL_MAX_M}"
WAVES="${WAVES:-16}"
GATHER_THREADS="${GATHER_THREADS:-8}"
FAST_OPS="${FAST_OPS:-$DEFAULT_FAST_OPS}"
GDP_FUSED="${GDP_FUSED:-$DEFAULT_GDP_FUSED}"
ZPLANE_MUON="${ZPLANE_MUON:-$DEFAULT_ZPLANE_MUON}"
HYBRID_OVERLAP="${HYBRID_OVERLAP:-$DEFAULT_HYBRID_OVERLAP}"
GATE_TOPK_FUSED="${GATE_TOPK_FUSED:-$DEFAULT_GATE_TOPK_FUSED}"
FREE_FP32_GATE="${FREE_FP32_GATE:-$DEFAULT_FREE_FP32_GATE}"
COMPACT_WS="${COMPACT_WS:-$DEFAULT_COMPACT_WS}"
DOWNPROJ_MXFP8="${DOWNPROJ_MXFP8:-0}"
CE_AR="${CE_AR:-0}"
DISABLE_CUSTOM_AR="${DISABLE_CUSTOM_AR:-1}"
P2P_WIDE_MAX_ROWS="${P2P_WIDE_MAX_ROWS:-16}"
INDEXER_MAX_LOGITS_MB="${INDEXER_MAX_LOGITS_MB:-256}"
DISPATCHER_CPU="${DISPATCHER_CPU:-}"
POOL_CPUS="${POOL_CPUS:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
EXTRA_DOCKER_ARGS="${EXTRA_DOCKER_ARGS:-}"

# Default to shared exact K=6 lm_head on 2x5090: saves 356 MiB/card (+2 expert slots/layer) and beats K=4 draft head!
DRAFT_LMHEAD_EXL3="${DRAFT_LMHEAD_EXL3:-none}"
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

# Physical-core-aware CPU pool auto-sizing (avoids SMT siblings on both AMD and Intel hosts).
# On 32-core 4-CCD hosts (e.g. 9975WX): 30 participants (7+7+8+8: disp=1, pool=2..7,9..31), leaving
# physical cores 0 & 8 free for the two TP=2 GPU workers; flash_tier auto-balances 25% DRAM bytes/CCD!
if [[ -z "$CPUSET" && -z "$POOL_CPUS" ]]; then
  mapfile -t PHYS_CPUS < <(lscpu -p=CPU,CORE,SOCKET 2>/dev/null | grep -v '^#' | awk -F, '!seen[$2","$3]++ {print $1}')
  N_PHYS="${#PHYS_CPUS[@]}"
  if [[ "$N_PHYS" -eq 32 ]]; then
    [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="${PHYS_CPUS[1]}"
    POOL_CPUS=""
    for i in 2 3 4 5 6 7 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31; do
      POOL_CPUS+="${POOL_CPUS:+,}${PHYS_CPUS[$i]}"
    done
  elif [[ "$N_PHYS" -eq 64 ]]; then
    [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="${PHYS_CPUS[1]}"
    POOL_CPUS=""
    for ((i=0; i<64; i++)); do
      (( i % 8 == 0 || i == 1 )) && continue
      POOL_CPUS+="${POOL_CPUS:+,}${PHYS_CPUS[$i]}"
    done
  elif [[ "$N_PHYS" -ge 16 ]]; then
    RES=$(( N_PHYS <= 16 ? 2 : (N_PHYS <= 24 ? 2 : 3) ))
    TOT=$(( N_PHYS - RES ))
    (( TOT > 56 )) && TOT=56
    [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="${PHYS_CPUS[1]}"
    POOL_CPUS=""
    for ((i=2; i < 1 + TOT; i++)); do
      POOL_CPUS+="${POOL_CPUS:+,}${PHYS_CPUS[$i]}"
    done
  elif [[ "$N_PHYS" -gt 2 ]]; then
    [[ -n "$DISPATCHER_CPU" ]] || DISPATCHER_CPU="${PHYS_CPUS[1]}"
    POOL_CPUS=""
    for ((i=2; i < N_PHYS; i++)); do
      POOL_CPUS+="${POOL_CPUS:+,}${PHYS_CPUS[$i]}"
    done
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
if [[ "${#GPU_ARR[@]}" -ne 2 ]]; then
  echo "Expected 2 GPU indices in GPUS='$GPUS' for TP=2" >&2; exit 1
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
  --tensor-parallel-size 2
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
  -e PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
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
  -e VLLM_MOET_FLASH_FREE_FP32_GATE="${FREE_FP32_GATE}" \
  -e VLLM_MOET_FLASH_COMPACT_WS="${COMPACT_WS}" \
  -e VLLM_MOET_FLASH_HYBRID=1 \
  -e VLLM_MOET_FLASH_HYBRID_OVERLAP="${HYBRID_OVERLAP}" \
  -e VLLM_MOET_FLASH_STORE=/store \
  -e VLLM_MOET_FLASH_SLOTS="${SLOTS}" \
  -e VLLM_MOET_FLASH_MTP_SLOTS="${MTP_SLOTS}" \
  -e VLLM_MOET_FLASH_SCRATCH="${SCRATCH}" \
  -e VLLM_MOET_FLASH_CPU_PREFILL_MAX_M="${CPU_PREFILL_MAX_M}" \
  -e VLLM_MOET_FLASH_WAVES="${WAVES}" \
  -e VLLM_MOET_FLASH_GATHER_THREADS="${GATHER_THREADS}" \
  -e VLLM_MOET_FLASH_PREFILL_OVERLAP=1 \
  -e VLLM_MOET_FLASH_PROMOTIONS="${PROMOTIONS}" \
  -e VLLM_MOET_FLASH_PROMOTE_POLICY="${PROMOTE_POLICY}" \
  -e VLLM_MOET_FLASH_PROMOTE_WINDOW="${PROMOTE_WINDOW}" \
  -e VLLM_MOET_FLASH_PROMOTE_CAP="${PROMOTE_CAP}" \
  -e VLLM_MOET_FLASH_PROMOTE_EVERY="${PROMOTE_EVERY}" \
  -e VLLM_MOET_FLASH_PROMOTE_GLOBAL_CAP="${PROMOTE_GLOBAL_CAP}" \
  -e VLLM_MOET_FLASH_EMA_DECAY="${EMA_DECAY}" \
  -e VLLM_MOET_FLASH_EMA_MARGIN="${EMA_MARGIN}" \
  -e VLLM_MOET_FLASH_EMA_MIN_DELTA="${EMA_MIN_DELTA}" \
  -e VLLM_MOET_FLASH_EMA_MTP_WEIGHT="${EMA_MTP_WEIGHT}" \
  -e VLLM_MOET_FLASH_TRELLIS_KV="${TRELLIS_KV}" \
  -e VLLM_MOET_FLASH_TRELLIS_CPU_RAM="${TRELLIS_CPU_RAM}" \
  -e VLLM_MOET_FLASH_PREFILL_WS_ROWS="${PREFILL_WS_ROWS}" \
  -e VLLM_MOET_FLASH_INDEXER_WS_MULT=1 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${INDEXER_MAX_LOGITS_MB}" \
  "${EXL3_ENV[@]}" \
  "${POOL_ENV[@]}" \
  $EXTRA_DOCKER_ARGS \
  "$IMAGE" \
  "${VLLM_ARGS[@]}" \
  $EXTRA_ARGS

echo "Started $NAME (2x RTX 5090 TP=2 Hybrid, profile=$PROFILE, gpus=$GPUS, slots=$SLOTS, policy=$PROMOTE_POLICY, mtp=k$SPEC_TOKENS, trellis_kv=$TRELLIS_KV, cold_ram=$TRELLIS_CPU_RAM, max_len=$MAX_MODEL_LEN, port=$PORT)"
