#!/usr/bin/env bash
# The first boot of Kimi-K3.1-Pro on sm_120 cards: vLLM with the b12x MoE backend, dummy weights and a reduced expert
# count (make_dummy_model.py), so the whole model sits on the cards. Answers two questions: does the model start on
# this GPU family at all, and what is the decode step with every routed expert on the GPU (tools/bench_tok.py: greedy,
# one stream). NOT YET RUN: the serve arguments are the B300 launcher's (docker/b300/run-k3.sh) minus what is specific
# to that box; the first run decides which of them sm_120 accepts.
#
#   MODEL_DIR=<make_dummy_model.py's directory> OUT=<directory for logs> [IMAGE=vllm/vllm-openai:nightly]
#   [GPUS=0,1,2,3,4,5,6,7] [PORT=8031] [NAME=k31-sm120-boot] [MOE_BACKEND=b12x] [BOOT_TIMEOUT_S=900] [BUDGET_S=1500]
#   [BENCH_RUNS=3] [BENCH_TOKENS=256] [GPU_MEM_UTIL=0.90] [MAX_MODEL_LEN=32768] [POWER_GUARD_W=] [EXTRA_ARGS=...]
#   [EXTRA_DOCKER_ARGS=...] [DOCKER=docker] [DRY=1] tools/k31_sm120/g1/first_boot.sh
#
# The script starts one container (NAME), never pulls an image, and stops and removes only that container - on
# success, on failure, on a signal and when BUDGET_S seconds have passed. It refuses to start when a selected GPU
# holds more than 4 GiB. POWER_GUARD_W=<watts>: a sampler that stops the container when one selected GPU reads above
# that value twice in a row (1 s apart). DRY=1 prints the docker command and checks the prerequisites only.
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
BOOT_TIMEOUT_S=${BOOT_TIMEOUT_S:-900}
BUDGET_S=${BUDGET_S:-1500}
BENCH_RUNS=${BENCH_RUNS:-3}
BENCH_TOKENS=${BENCH_TOKENS:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
POWER_GUARD_W=${POWER_GUARD_W:-}
EXTRA_ARGS=${EXTRA_ARGS:-}
EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
TP=$(awk -F, '{print NF}' <<<"$GPUS")
T0=$(date +%s)
log() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*"; }

[[ -f "$MODEL_DIR/config.json" ]] || { echo "no config.json in MODEL_DIR=$MODEL_DIR" >&2; exit 2; }
mkdir -p "$OUT"
ARGS=(--model /model --served-model-name k31-dummy --trust-remote-code --tensor-parallel-size "$TP" --load-format dummy
  --no-enable-flashinfer-autotune --kv-cache-dtype fp8 --enable-prefix-caching --reasoning-parser kimi_k3
  --language-model-only --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs 1
  --max-num-batched-tokens 4096)
[[ -n "$MOE_BACKEND" ]] && ARGS+=(--moe-backend "$MOE_BACKEND")
# shellcheck disable=SC2206
CMD=($DOCKER run -d --name "$NAME" --restart no --gpus "\"device=$GPUS\"" --ipc host -p "127.0.0.1:${PORT}:${PORT}"
  --ulimit memlock=-1:-1 --ulimit stack=67108864 -v "$MODEL_DIR:/model:ro"
  -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_ALLREDUCE_USE_FLASHINFER=1 -e VLLM_USE_V2_MODEL_RUNNER=1
  -e VLLM_USE_RUST_FRONTEND=0 $EXTRA_DOCKER_ARGS "$IMAGE" "${ARGS[@]}" $EXTRA_ARGS --host 0.0.0.0 --port "$PORT")
log "TP$TP on GPUs $GPUS, image $IMAGE, model $MODEL_DIR, MoE backend ${MOE_BACKEND:-auto}, budget ${BUDGET_S}s"
echo "+ ${CMD[*]}" | tee "$OUT/docker-run.txt"

missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { log "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2 > 4096 {printf "%s(%s MiB) ", $1, $2}')
[[ -z "$busy" ]] || { log "PREREQUISITE: selected GPUs in use: $busy"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then log "PREREQUISITE: a container named $NAME exists"; missing=1; fi
if [[ "$DRY" == 1 ]]; then log "DRY=1: nothing started (prerequisites $([[ $missing == 0 ]] && echo met || echo MISSING))"; exit $(( missing * 2 )); fi
[[ $missing == 0 ]] || exit 2

GUARD_PID=""
cleanup() {
  [[ -n "$GUARD_PID" ]] && kill "$GUARD_PID" 2>/dev/null || true
  $DOCKER logs "$NAME" > "$OUT/server.log" 2>&1 || true
  $DOCKER stop -t 30 "$NAME" >/dev/null 2>&1 || true
  $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true
  log "container $NAME stopped and removed; server log: $OUT/server.log"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

"${CMD[@]}" > "$OUT/container-id.txt"
if [[ -n "$POWER_GUARD_W" ]]; then
  (
    declare -A over
    while sleep 1; do
      while IFS=', ' read -r idx watts; do
        if awk -v w="$watts" -v lim="$POWER_GUARD_W" 'BEGIN {exit !(w > lim)}'; then
          over[$idx]=$(( ${over[$idx]:-0} + 1 ))
          if (( over[$idx] >= 2 )); then
            echo "[$(date -u +%H:%M:%S)] POWER GUARD: GPU $idx read $watts W twice above $POWER_GUARD_W W - stopping $NAME" | tee -a "$OUT/power-guard.txt"
            $DOCKER stop -t 5 "$NAME" >/dev/null 2>&1 || true
            exit 0
          fi
        else over[$idx]=0; fi
      done < <(nvidia-smi --query-gpu=index,power.draw --format=csv,noheader,nounits -i "$GPUS")
    done
  ) &
  GUARD_PID=$!
fi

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
$DOCKER logs "$NAME" 2>&1 | grep -iE "moe|b12x|expert|backend|attention|kda|dsa|capability|GPU KV cache|Maximum concurrency" | cut -c1-260 | tail -n 60 > "$OUT/boot-facts.txt" || true
nvidia-smi --query-gpu=index,memory.used,power.draw --format=csv,noheader -i "$GPUS" > "$OUT/gpu-after-boot.txt"
(( $(left) > 60 )) || { log "no time left for the decode probe"; exit 5; }
BENCH_MODEL=k31-dummy timeout "$(left)" python3 "$REPO/tools/bench_tok.py" "$PORT" "$BENCH_RUNS" "$BENCH_TOKENS" 2>&1 | tee "$OUT/bench_tok.txt"
[[ -s "$OUT/power-guard.txt" ]] && { log "the power guard fired"; exit 4; }
log "done: $OUT/bench_tok.txt, $OUT/boot-facts.txt"
