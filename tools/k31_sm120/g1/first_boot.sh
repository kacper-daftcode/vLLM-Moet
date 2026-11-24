#!/usr/bin/env bash
# The first boot of Kimi-K3.1-Pro on sm_120 cards: vLLM with the b12x MoE backend, dummy weights and a reduced expert
# count (make_dummy_model.py), so the whole model sits on the cards. Answers two questions: does the model start on
# this GPU family at all, and what is the decode step with every routed expert on the GPU (tools/bench_tok.py: greedy,
# one stream). NOT YET RUN ON A GPU (the script's own flow has run with a stand-in server, see REHEARSAL): the serve
# arguments are the B300 launcher's (docker/b300/run-k3.sh) minus what is specific to that box.
# Read against vLLM's sources for this GPU family: every flag below exists there; fp8 KV becomes the
# packed fp8_ds_mla layout that the sm_120 sparse-MLA backend (FLASHINFER_MLA_SPARSE_SM120) requires; the KDA layers
# take the native fused decode and FlashKDA prefill, both built for this family; the SM100-only paths (latent-MoE tail
# fusion, GEMM-AR, the low-latency GEMMs, the native AttnRes kernel) switch themselves off; dummy MXFP4 experts are
# finite (random codes under a fixed scale byte). What only the run can tell: the kernels' compile times, the CUDA
# graphs, the memory budget (the log's "Model loading took" line gives the weights per rank).
#
# SITU_FIX=1 (the default, with the b12x backend): b12x's dispatcher cannot build its fused dynamic kernel for SiTU
# on MXFP4 weights - the kernel this model's experts run on - in the FlashInfer of the image; the checkout is mounted
# and ../b12x_compact_situ/patch_flashinfer_b12x_situ_dynamic.py is applied at container start (see its header).
# SITU_FIX=0 starts the image as it is.
#
#   MODEL_DIR=<make_dummy_model.py's directory> OUT=<a fresh directory for logs> [IMAGE=vllm/vllm-openai:nightly]
#   [GPUS=0,1,2,3,4,5,6,7] [PORT=8031] [NAME=k31-sm120-boot] [MOE_BACKEND=b12x] [BOOT_TIMEOUT_S=900] [BUDGET_S=1500]
#   [BENCH_RUNS=3] [BENCH_TOKENS=256] [GPU_MEM_UTIL=0.90] [MAX_MODEL_LEN=32768] [POWER_GUARD_W=auto|<watts>]
#   [EXTRA_ARGS=...]
#   [EXTRA_DOCKER_ARGS=...] [ARGS_FILE=<file: one further server argument per line>] [NCCL_P2P_LEVEL=SYS] [CACHE_DIR=]
#   [SITU_FIX=1] [REHEARSAL=<dir>] [DOCKER=docker] [DRY=1] [STOP_GRACE_S=120]
#   [HYBRID=1 TABLES=<dir> [RESIDENT=20] [SPARE=4] [SCRATCH=16] [TIER_ARCH=znver4]
#    [STORE=<dir> [PLACEMENT=<file>]]] [ROUTES=1] [AFTER_BOOT=<command>] [SERVED=<name>] tools/k31_sm120/g1/first_boot.sh
#
# GPUS: indices or UUIDs (nvidia-smi -L); the cards are numbered inside the container in PCI bus order.
# NCCL_P2P_LEVEL=SYS: peer-to-peer over PCIe also between cards NCCL would not pair by itself (other root complexes,
# KVM guests) - what the other sm_120 launchers of this repository set; "" leaves NCCL's default. CACHE_DIR: a host
# directory mounted at /root/.cache, so a second boot reuses the first one's compiled kernels.
#
# HYBRID=1 (NOT YET RUN either): the same boot with the CPU expert tier in the loop (../cpu_tier). The checkout is
# mounted, the hybrid's patcher runs at container start (both SiTU patches, the runtime, its host libraries and extension:
# about a minute and a half) and the server starts with RESIDENT of the dummy model's experts per layer on the cards
# plus SPARE empty slots; the other experts are computed on the CPU from records dumped from the loaded weights (the
# runtime's dummy mode) and promoted on their second miss. TABLES (required) = a directory with the weight layout
# tables (b12x_layout_*.npy: the op tests' tables directory, ../b12x_compact_situ/run_op_tests.sh, or the formula
# tables of ../cpu_tier/b12x_layout.py) and, from the op tests, the SiTU tables of a GPU. Without the SiTU tables
# the tier computes the activation from its fp64 model: the hybrid runs, but its CPU rows are not the GPU's bits.
# CUDA graphs are captured for at most 8 tokens, as the hybrid requires; TP rank r takes cores 16 r .. 16 r + 15
# (two CCDs: main thread, dispatcher, 14 pool threads), which should be idle. The tier's lines of the server log go
# to $OUT/tier-facts.txt (pair hit rate, CPU time per step, promotions). The identity check inside one boot, slow:
#   EXTRA_ARGS=--enforce-eager EXTRA_DOCKER_ARGS="-e VLLM_MOET_K31_CPU_TIER_DEBUG_COMPACT=1"
# (every compact call recomputed with all its routed experts on the card and compared bit for bit; SCRATCH >= 16).
#
# STORE=<build_store.py's directory> (with HYBRID=1): the REAL checkpoint instead of dummy weights. MODEL_DIR is then
# the checkpoint directory (as downloaded, or stripped by ../cpu_moe/strip_checkpoint.py: the resident slots are then
# filled from the store too) and the experts that are not resident are read from the store into host memory, which
# takes minutes and most of a 1.5 TiB host: the script refuses unless the host has that much memory available. The
# defaults become RESIDENT=256 SPARE=16 (272 slots per layer: about 74 GiB of weights per card at TP8),
# GPU_MEM_UTIL=0.93, BOOT_TIMEOUT_S=2700, BUDGET_S=3600 and the served name k31. PLACEMENT=<file> names the resident experts per layer
# (the runtime's ..._PLACEMENT json) instead of the first RESIDENT ids. ROUTES=1 adds --enable-return-routed-experts
# (non-streaming completions then carry the routers' expert ids: ../routing/collect_routes.py). AFTER_BOOT=<command>
# runs after the decode probe with PORT, OUT and SERVED in its environment (its output: OUT/after_boot.txt); its
# failure is logged and does not change this script's exit code.
#
# HEADS12=1 (with HYBRID=1): ../g2/patch_flashinfer_heads12.py runs at container start as well - the sparse-MLA
# prefill kernel of this GPU family is then instantiated for 12 heads per rank (96 heads at TP8) and prompts go to
# the model in chunks of --max-num-batched-tokens (4096 here) instead of failing above 64 tokens; without it the
# hybrid serves only with EXTRA_ARGS="--max-num-batched-tokens 8" (or up to 64). The module is rebuilt from its
# sources once (about a minute; kept in CACHE_DIR).
#
# REHEARSAL=<directory with an executable `vllm`> (rehearsal/ next to this script holds a stand-in): the script's
# own flow without a GPU. The container gets the runc runtime instead of the cards and its entry point runs that
# `vllm` in the server's place, after the same patchers; the busy-card check is skipped. Nothing it prints is a
# measurement.
#
# The script starts one container (NAME), never pulls an image, and stops and removes only that container - on
# success, on failure, on a signal and when BUDGET_S seconds have passed. It refuses to start when a selected GPU
# holds more than 4 GiB or OUT holds an earlier run. While the container runs, the selected cards' power,
# temperature and utilization are sampled once a second into OUT/cards.csv (a card that throttles explains a slow
# step). POWER_GUARD_W: the sampler also stops the container when one selected GPU reads above that many watts twice
# in a row; `auto` = 5 % above the highest power limit in force on the selected cards when the script starts, so
# that it fires only when a card draws more than its limit, whatever that limit is. DRY=1 prints the docker command
# and checks the prerequisites only.
# Exit: 0 served and measured; 2 a prerequisite is missing; 3 the server did not come up; 4 the power guard fired;
# 5 the time budget ran out.
set -euo pipefail
: "${MODEL_DIR:?MODEL_DIR (make_dummy_model.py output) is required}"
: "${OUT:?OUT (a directory for the logs) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
PORT=${PORT:-8031}
NAME=${NAME:-k31-sm120-boot}
MOE_BACKEND=${MOE_BACKEND-b12x}
STORE=${STORE:-}
PLACEMENT=${PLACEMENT:-}
ROUTES=${ROUTES:-0}
AFTER_BOOT=${AFTER_BOOT:-}
if [[ -n "$STORE" ]]; then   # the real checkpoint: a long load, the cards filled with experts
  BOOT_TIMEOUT_S=${BOOT_TIMEOUT_S:-2700}; BUDGET_S=${BUDGET_S:-3600}; RESIDENT=${RESIDENT:-256}; SPARE=${SPARE:-16}; SERVED=${SERVED:-k31}
  GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.93}   # the weights take three quarters of a card: what is left of 0.90 for the KV cache is small
else
  BOOT_TIMEOUT_S=${BOOT_TIMEOUT_S:-900}; BUDGET_S=${BUDGET_S:-1500}; RESIDENT=${RESIDENT:-20}; SPARE=${SPARE:-4}; SERVED=${SERVED:-k31-dummy}
  GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
fi
BENCH_RUNS=${BENCH_RUNS:-3}
BENCH_TOKENS=${BENCH_TOKENS:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
POWER_GUARD_W=${POWER_GUARD_W:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
ARGS_FILE=${ARGS_FILE:-}
EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-}
NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL-SYS}
CACHE_DIR=${CACHE_DIR:-}
SITU_FIX=${SITU_FIX:-1}
HEADS12=${HEADS12:-0}
REHEARSAL=${REHEARSAL:-}
HYBRID=${HYBRID:-0}
TABLES=${TABLES:-}
SCRATCH=${SCRATCH:-16}
TIER_ARCH=${TIER_ARCH:-znver4}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
TP=$(awk -F, '{print NF}' <<<"$GPUS")
T0=$(date +%s)
log() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }

[[ -f "$MODEL_DIR/config.json" ]] || { echo "no config.json in MODEL_DIR=$MODEL_DIR" >&2; exit 2; }
mkdir -p "$OUT"
ARGS=(--model /model --served-model-name "$SERVED" --trust-remote-code --tensor-parallel-size "$TP"
  --no-enable-flashinfer-autotune --kv-cache-dtype fp8 --enable-prefix-caching --reasoning-parser kimi_k3
  --language-model-only --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 1
  --max-num-batched-tokens 4096)
[[ -n "$MOE_BACKEND" ]] && ARGS+=(--moe-backend "$MOE_BACKEND")
if [[ -n "$ARGS_FILE" ]]; then   # one server argument per line: values with quotes, braces or blanks survive as they are
  mapfile -t FILE_ARGS < "$ARGS_FILE"
  ARGS+=("${FILE_ARGS[@]}")
fi
[[ -z "$STORE" ]] && ARGS+=(--load-format dummy)
[[ "$ROUTES" == 1 ]] && ARGS+=(--enable-return-routed-experts)
if [[ -n "$STORE" && "$HYBRID" != 1 ]]; then echo "STORE needs HYBRID=1: the real checkpoint's experts do not fit on the cards" >&2; exit 2; fi
RUN_ENV=(-e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_ALLREDUCE_USE_FLASHINFER=1 -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_USE_RUST_FRONTEND=0 -e CUDA_DEVICE_ORDER=PCI_BUS_ID)
[[ -n "$NCCL_P2P_LEVEL" ]] && RUN_ENV+=(-e NCCL_P2P_DISABLE=0 -e "NCCL_P2P_LEVEL=$NCCL_P2P_LEVEL")
MOUNTS=(-v "$MODEL_DIR:/model:ro")
[[ -n "$CACHE_DIR" ]] && MOUNTS+=(-v "$CACHE_DIR:/root/.cache")
ENTRY=()   # docker options that replace the image's entry point (HYBRID, SITU_FIX)
START=()   # what the replaced entry point runs before the serve arguments
PATCHED="the image as it is"
SERVE=vllm
DEVICES=(--gpus "\"device=$GPUS\"")
if [[ -n "$REHEARSAL" ]]; then
  [[ -x "$REHEARSAL/vllm" ]] || { echo "REHEARSAL=$REHEARSAL holds no executable vllm" >&2; exit 2; }
  MOUNTS+=(-v "$REHEARSAL:/rehearsal:ro")
  SERVE=/rehearsal/vllm
  DEVICES=(--runtime runc)
  ENTRY=(--entrypoint bash)
  START=(-c "exec $SERVE serve \"\$@\"" k31-boot)
fi
if [[ "$HYBRID" == 1 ]]; then
  for f in b12x_layout_w13.npy b12x_layout_w13s.npy b12x_layout_w2.npy b12x_layout_w2s.npy; do
    [[ -f "$TABLES/$f" ]] || { echo "HYBRID=1 needs TABLES=<a directory with the layout tables>: no $f in '$TABLES'" >&2; exit 2; }
  done
  SITU_TABLES="the SiTU tables of a GPU"
  for f in k31_situ_gate.f32 k31_situ_up.f32 b12x_ue8m0_inv.f32; do
    [[ -f "$TABLES/$f" ]] || SITU_TABLES="NO SiTU tables (the tier's fp64 model: not the GPU's bits)"
  done
  ARGS+=(--max-cudagraph-capture-size 8)
  MOUNTS+=(-v "$REPO:/repo:ro" -v "$TABLES:/tables:ro")
  RUN_ENV+=(-e VLLM_MOET_K31_CPU_TIER=1 -e "VLLM_MOET_K31_CPU_TIER_RESIDENT=$RESIDENT" -e "VLLM_MOET_K31_CPU_TIER_SPARE=$SPARE"
    -e "VLLM_MOET_K31_CPU_TIER_SCRATCH=$SCRATCH" -e VLLM_MOET_K31_CPU_TIER_TABLES=/tables -e VLLM_MOET_K31_CPU_TIER_LOG=1)
  WEIGHTS="dummy weights"
  NEED_GIB=0
  if [[ -n "$STORE" ]]; then
    [[ -f "$STORE/manifest.json" && -d "$STORE/rank$(( TP - 1 ))" ]] || { echo "STORE=$STORE is not a store of $TP ranks (manifest.json, rank0..rank$(( TP - 1 )))" >&2; exit 2; }
    from_store=0; [[ -f "$MODEL_DIR/STRIPPED.json" ]] && from_store=1
    MOUNTS+=(-v "$STORE:/store:ro")
    RUN_ENV+=(-e VLLM_MOET_K31_CPU_TIER_STORE=/store -e VLLM_MOET_K31_CPU_TIER_STORE_DIRECT=1 -e "VLLM_MOET_K31_CPU_TIER_STORE_RESIDENTS=$from_store")
    if [[ -n "$PLACEMENT" ]]; then
      [[ -f "$PLACEMENT" ]] || { echo "no placement file $PLACEMENT" >&2; exit 2; }
      MOUNTS+=(-v "$PLACEMENT:/placement.json:ro"); RUN_ENV+=(-e VLLM_MOET_K31_CPU_TIER_PLACEMENT=/placement.json)
    fi
    # host memory of the records that are not resident: (896 - RESIDENT) experts x 92 layers x one expert's bytes, all ranks
    NEED_GIB=$(( (896 - RESIDENT) * 92 * 17547264 / 1073741824 ))
    WEIGHTS="the checkpoint, experts from the store"
    (( from_store == 0 )) || WEIGHTS+=" (the resident slots too)"
    [[ -z "$PLACEMENT" ]] || WEIGHTS+=", residents by $PLACEMENT"
    WEIGHTS+=", $NEED_GIB GiB of records in host memory"
  else
    RUN_ENV+=(-e VLLM_MOET_K31_CPU_TIER_DUMMY_WEIGHTS=1)
  fi
  # CAP_SYS_NICE: the tier binds its records' memory to the rank's NUMA node
  ENTRY=(--cap-add SYS_NICE --entrypoint bash)
  PRE="python3 -B /repo/tools/k31_sm120/cpu_tier/patch_vllm_k31_cpu_tier.py --arch $TIER_ARCH"
  PATCHED="hybrid: $RESIDENT resident + $SPARE spare slots per layer, $SITU_TABLES; $WEIGHTS"
  if [[ "$HEADS12" == 1 ]]; then
    PRE+=" && python3 -B /repo/tools/k31_sm120/g2/patch_flashinfer_heads12.py --build"
    PATCHED+="; sparse-MLA prefill instantiated for 12 heads"
  fi
  START=(-c "$PRE && exec $SERVE serve \"\$@\"" k31-hybrid)
elif [[ "$SITU_FIX" == 1 && "$MOE_BACKEND" == b12x ]]; then
  MOUNTS+=(-v "$REPO:/repo:ro")
  ENTRY=(--entrypoint bash)
  START=(-c "python3 -B /repo/tools/k31_sm120/b12x_compact_situ/patch_flashinfer_b12x_situ_dynamic.py && exec $SERVE serve \"\$@\"" k31-boot)
  PATCHED="b12x's dynamic SiTU kernel patched"
fi
[[ -z "$REHEARSAL" ]] || PATCHED="$PATCHED; REHEARSAL: no GPU, $SERVE in the server's place"
# shellcheck disable=SC2206
CMD=($DOCKER run -d --name "$NAME" --restart no "${DEVICES[@]}" --ipc host -p "127.0.0.1:${PORT}:${PORT}"
  --ulimit memlock=-1:-1 --ulimit stack=67108864 "${MOUNTS[@]}" "${RUN_ENV[@]}"
  $EXTRA_DOCKER_ARGS "${ENTRY[@]}" "$IMAGE" "${START[@]}" "${ARGS[@]}" $EXTRA_ARGS --host 0.0.0.0 --port "$PORT")
log "TP$TP on GPUs $GPUS, image $IMAGE, model $MODEL_DIR, MoE backend ${MOE_BACKEND:-auto}, budget ${BUDGET_S}s, $PATCHED"
echo "+ ${CMD[*]}" | tee "$OUT/docker-run.txt"

missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { log "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2 > 4096 {printf "%s(%s MiB) ", $1, $2}')
[[ -z "$busy" || -n "$REHEARSAL" ]] || { log "PREREQUISITE: selected GPUs in use: $busy"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then log "PREREQUISITE: a container named $NAME exists"; missing=1; fi
[[ ! -e "$OUT/started" ]] || { log "PREREQUISITE: $OUT holds an earlier run (give a fresh directory)"; missing=1; }
if [[ "$HYBRID" == 1 && ${NEED_GIB:-0} -gt 0 && -z "$REHEARSAL" ]]; then
  avail_gib=$(awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo)
  # the records, the checkpoint's other weights passing through the page cache, the rank processes
  if (( avail_gib < NEED_GIB + 150 )); then
    log "PREREQUISITE: the host has $avail_gib GiB of memory available; the store's records need $NEED_GIB GiB and 150 GiB beside them"; missing=1
  fi
fi
if [[ "$POWER_GUARD_W" == auto ]]; then
  limit=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits -i "$GPUS" 2>/dev/null \
    | awk '$1 + 0 > m { m = $1 + 0 } END { printf "%d", m }' || true)
  if (( ${limit:-0} >= 50 )); then
    POWER_GUARD_W=$(( (limit * 105 + 50) / 100 ))
    log "power guard: $POWER_GUARD_W W (the selected cards' highest power limit is $limit W)"
  else
    POWER_GUARD_W=""
    log "power guard: OFF - the cards' power limit could not be read"
  fi
elif [[ -n "$POWER_GUARD_W" ]]; then
  log "power guard: $POWER_GUARD_W W"
fi
if [[ "$DRY" == 1 ]]; then log "DRY=1: nothing started (prerequisites $([[ $missing == 0 ]] && echo met || echo MISSING))"; exit $(( missing * 2 )); fi
[[ $missing == 0 ]] || exit 2
date -u +%FT%TZ > "$OUT/started"

GUARD_PID=""
cleanup() {
  [[ -n "$GUARD_PID" ]] && kill "$GUARD_PID" 2>/dev/null || true
  $DOCKER logs "$NAME" > "$OUT/server.log" 2>&1 || true
  # a graceful stop first, with time for a prefill batch in flight to end: an engine removed while it serves can
  # leave the cards busy with no process
  $DOCKER stop -t "${STOP_GRACE_S:-120}" "$NAME" >/dev/null 2>&1 || true
  $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
  log "container $NAME stopped and removed; server log: $OUT/server.log"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

[[ -z "$CACHE_DIR" ]] || mkdir -p "$CACHE_DIR"
"${CMD[@]}" > "$OUT/container-id.txt"
# the cards' sampler (once a second, until the script ends) and, with POWER_GUARD_W, the power guard
echo "utc,gpu,power_w,temperature_c,utilization_pct" > "$OUT/cards.csv"
(
  declare -A over
  while sleep 1; do
    now=$(date -u +%H:%M:%S)
    while IFS=', ' read -r idx watts temp util; do
      echo "$now,$idx,$watts,$temp,$util" >> "$OUT/cards.csv"
      [[ -n "$POWER_GUARD_W" ]] || continue
      if awk -v w="$watts" -v lim="$POWER_GUARD_W" 'BEGIN {exit !(w > lim)}'; then
        over[$idx]=$(( ${over[$idx]:-0} + 1 ))
        if (( over[$idx] >= 2 )); then
          echo "[$now] POWER GUARD: GPU $idx read $watts W twice above $POWER_GUARD_W W - stopping $NAME" | tee -a "$OUT/power-guard.txt"
          $DOCKER stop -t 5 "$NAME" >/dev/null 2>&1 || true
          exit 0
        fi
      else over[$idx]=0; fi
    done < <(nvidia-smi --query-gpu=index,power.draw,temperature.gpu,utilization.gpu --format=csv,noheader,nounits -i "$GPUS")
  done
) &
GUARD_PID=$!

health() { curl -s -o /dev/null -w '%{http_code}' -m 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true; }
left() { echo $(( BUDGET_S - ($(date +%s) - T0) )); }
up=0
while (( $(date +%s) - T0 < BOOT_TIMEOUT_S )) && (( $(left) > 0 )); do
  [[ "$(health)" == 200 ]] && { up=1; break; }
  if ! $DOCKER ps --format '{{.Names}}' | grep -qx "$NAME"; then log "the container exited during the boot"; break; fi
  sleep 5
done
[[ -s "$OUT/power-guard.txt" ]] && { log "the power guard fired"; exit 4; }
if [[ $up != 1 ]]; then
  log "the server did not come up ($(( $(date +%s) - T0 ))s); last lines of its log:"
  $DOCKER logs --tail 40 "$NAME" 2>&1 | cut -c1-300 || true
  (( $(left) > 0 )) && exit 3 || exit 5
fi
log "serving after $(( $(date +%s) - T0 ))s"
$DOCKER logs "$NAME" 2>&1 | grep -iE "moe|b12x|expert|backend|attention|kda|dsa|capability|GPU KV cache|Maximum concurrency|Model loading took|is disabled because|nccl|all-?reduce" | cut -c1-260 | tail -n 80 > "$OUT/boot-facts.txt" || true
nvidia-smi --query-gpu=index,memory.used,power.draw --format=csv,noheader -i "$GPUS" > "$OUT/gpu-after-boot.txt"
(( $(left) > 60 )) || { log "no time left for the decode probe"; exit 5; }
BENCH_MODEL=$SERVED timeout "$(left)" python3 "$REPO/tools/bench_tok.py" "$PORT" "$BENCH_RUNS" "$BENCH_TOKENS" 2>&1 | tee "$OUT/bench_tok.txt"
if [[ -n "$AFTER_BOOT" ]] && (( $(left) > 30 )); then
  log "after the probe: $AFTER_BOOT"
  # shellcheck disable=SC2086
  PORT=$PORT OUT=$OUT SERVED=$SERVED timeout "$(left)" $AFTER_BOOT > "$OUT/after_boot.txt" 2>&1 || log "the after-boot command ended with exit $?"
  tail -n 12 "$OUT/after_boot.txt" | cut -c1-300
fi
if [[ "$HYBRID" == 1 ]]; then
  $DOCKER logs "$NAME" 2>&1 | grep -F "[moet-k31-cpu-tier]" | cut -c1-2400 > "$OUT/tier-facts.txt" || true
  log "the tier's log lines: $OUT/tier-facts.txt ($(grep -c "pair hit rate" "$OUT/tier-facts.txt" || true) KPI lines)"
fi
[[ -s "$OUT/power-guard.txt" ]] && { log "the power guard fired"; exit 4; }
log "done: $OUT/bench_tok.txt, $OUT/boot-facts.txt"
