#!/usr/bin/env bash
# Host-to-card throughput on several cards AT THE SAME TIME (h2d_bench.py in one container per card, the copies
# started at one wall-clock second): what streaming experts to every card of a tensor-parallel group at once gets
# per card - the links share the host's memory bandwidth, and one narrower link holds the whole group back.
#
#   OUT=<new directory> GPUS=<UUID,UUID,...> [IMAGE=vllm/vllm-openai:nightly] [GIB=8] [LEAD_S=45]
#   [CPUSETS=<a-b,c-d,...: one cpuset per card, e.g. cores of the card's NUMA node>] [NAME=k31-h2d] [DOCKER=docker]
#   [DRY=1] tools/k31_sm120/g2/h2d_cards.sh
#
# About LEAD_S + 60 seconds. Never pulls an image; containers are removed on exit. Exit: 0 = every card reported;
# 1 = a card failed; 2 = a prerequisite is missing.
set -euo pipefail
OUT=${OUT:?OUT=<new directory for the logs>}
GPUS=${GPUS:?GPUS=<comma-separated GPU UUIDs>}
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GIB=${GIB:-8}
LEAD_S=${LEAD_S:-45}
NAME=${NAME:-k31-h2d}
DOCKER=${DOCKER:-docker}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
log() { echo "[h2d_cards $(date -u +%T)Z] $*"; }
IFS=, read -r -a CARDS <<< "$GPUS"
IFS=, read -r -a SETS <<< "${CPUSETS:-}"

missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { log "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
[[ ! -e "$OUT" ]] || { log "PREREQUISITE: $OUT exists (give a fresh directory)"; missing=1; }
for i in "${!CARDS[@]}"; do
  g=${CARDS[$i]}
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null | tr -d ' ' || true)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$g" 2>/dev/null | wc -l || true)
  [[ -n "$used" ]] || { log "PREREQUISITE: nvidia-smi does not know GPU $g"; missing=1; continue; }
  [[ "$used" -le 64 && "$apps" -eq 0 ]] || { log "PREREQUISITE: GPU $g is in use (${used} MiB, $apps processes)"; missing=1; }
  if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME-$i"; then log "PREREQUISITE: a container named $NAME-$i exists"; missing=1; fi
done
need=$(( ${#CARDS[@]} * (GIB + 2) + 16 ))
free_gib=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
[[ "$free_gib" -ge "$need" ]] || { log "PREREQUISITE: ${free_gib} GiB of host memory available, $need needed"; missing=1; }
log "${#CARDS[@]} cards, ${GIB} GiB page-locked per card, image $IMAGE"
[[ $missing == 0 ]] || { log "prerequisites missing: nothing started"; exit 2; }
if [[ "${DRY:-0}" == 1 ]]; then log "prerequisites met; DRY=1: nothing started"; exit 0; fi

mkdir "$OUT"   # fails if it exists: a second start stops here
start=$(( $(date +%s) + LEAD_S ))
pids=()
for i in "${!CARDS[@]}"; do
  cpus=${SETS[$i]:-}
  $DOCKER run --rm --name "$NAME-$i" --network none --gpus "\"device=${CARDS[$i]}\"" --ulimit memlock=-1:-1 \
    ${cpus:+--cpuset-cpus "$cpus"} -v "$REPO:/repo:ro" --entrypoint python3 "$IMAGE" \
    -B /repo/tools/k31_sm120/g2/h2d_bench.py --gib "$GIB" --start-at "$start" --reps 2 > "$OUT/card-$i.log" 2>&1 &
  pids+=($!)
done
bad=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { bad=1; log "card $i (${CARDS[$i]}) failed: see $OUT/card-$i.log"; }; done
for i in "${!CARDS[@]}"; do
  echo "card $i ${CARDS[$i]}: $(grep -m1 '^card:' "$OUT/card-$i.log" | cut -c7-90) | $(grep '^H2D best' "$OUT/card-$i.log" || echo 'no result')"
done | tee "$OUT/SUMMARY.txt"
exit $bad
