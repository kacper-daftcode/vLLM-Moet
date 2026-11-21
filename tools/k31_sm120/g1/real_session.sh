#!/usr/bin/env bash
# The first session of the REAL Kimi-K3.1-Pro checkpoint on the hybrid as ONE command, for a slot in which the selected
# cards are free and the host's memory is not held by another server. It does not stop or restore whatever serves at
# other times, and it can run unattended. NOT YET RUN ON A GPU; its flow has run without one (REHEARSAL).
#
# Steps, one after another, each a first_boot.sh run with STORE in its own container; a failed step does not stop the
# next:
#   real      the checkpoint on the hybrid, CUDA graphs: the decode probe, then real_client.py - chat requests of
#             ../routing/collect_routes.py's sequences, one at a time, the answers and the routers' expert ids kept
#             (OUT/real/routes). The residents are the first RESIDENT expert ids of every layer: the hit rate starts
#             near RESIDENT / 896 and rises as far as promotions on a miss take it. If this boot does not come up,
#             `realplain` follows: the same without --enable-return-routed-experts (no routes are kept then)
#   identity  the same boot in eager mode with the tier's own check - every compact call against the same call with
#             all its routed experts on the card, bit for bit - over a short generation
#   placed    the `real` step with chosen residents: PLACEMENT=<file>, or, when `real` left routes, every layer's
#             most frequent experts in them (../routing/make_placement.py, in a container without a GPU)
#
#   OUT=<a fresh directory> MODEL_DIR=<the checkpoint> STORE=<build_store.py's directory>
#   TABLES=<the GPU's SiTU tables and the layout tables: the op tests' tables directory> SEQUENCES=<sequences.jsonl>
#   [IMAGE=vllm/vllm-openai:nightly] [GPUS=0,1,2,3,4,5,6,7 or UUIDs] [TOTAL_BUDGET_S=5400] [STEPS=real,identity,placed]
#   [REAL_BUDGET_S=2700] [IDENTITY_BUDGET_S=1800] [MIN_STEP_S=900] [RESIDENT=256] [SPARE=16]
#   [PICK=chat:6,humaneval:3,math500:2] [CLIENT_BUDGET_S=600] [MAX_TOKENS=384] [PLACEMENT=<file>]
#   [POWER_GUARD_W=auto] [TIER_ARCH=znver4] [DOCKER=docker] [DRY=1] [REHEARSAL=<dir>] tools/k31_sm120/g1/real_session.sh
#
# TOTAL_BUDGET_S bounds the time the cards are in use: a step gets what is left, at most its own budget, and is
# skipped when less than MIN_STEP_S seconds are left (a boot of the checkpoint reads its expert records into host
# memory first: minutes). The boots share a kernel cache (OUT/cache). INT or TERM stops the running step (its
# container is removed) and ends the session.
#
# The script never pulls an image, never touches a container it did not start, refuses when OUT holds an earlier
# session, and leaves OUT/SUMMARY.txt: the steps' exit codes and the lines of their logs that carry the results. A
# boot counts only if the tier's log shows that it started and computed pairs. DRY=1 runs the first step's dry run.
# REHEARSAL=<directory with a stand-in vllm> (rehearsal/): the flow without a GPU; nothing in such a summary is a
# result. Exit: 0 every step ran and passed; 1 a step failed or was skipped; 2 a prerequisite is missing; 130 stopped
# by a signal.
set -euo pipefail
: "${OUT:?OUT (a fresh directory) is required}"
: "${MODEL_DIR:?MODEL_DIR (the checkpoint directory) is required}"
: "${STORE:?STORE (build_store.py's directory) is required}"
: "${TABLES:?TABLES (the SiTU tables of a GPU and the layout tables) is required}"
: "${SEQUENCES:?SEQUENCES (collect_routes.py build's file) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
TOTAL_BUDGET_S=${TOTAL_BUDGET_S:-5400}
STEPS=${STEPS:-real,identity,placed}
REAL_BUDGET_S=${REAL_BUDGET_S:-2700}
IDENTITY_BUDGET_S=${IDENTITY_BUDGET_S:-1800}
MIN_STEP_S=${MIN_STEP_S:-900}
RESIDENT=${RESIDENT:-256}
SPARE=${SPARE:-16}
PICK=${PICK:-chat:6,humaneval:3,math500:2}
CLIENT_BUDGET_S=${CLIENT_BUDGET_S:-600}
MAX_TOKENS=${MAX_TOKENS:-384}
PLACEMENT=${PLACEMENT:-}
POWER_GUARD_W=${POWER_GUARD_W-auto}
TIER_ARCH=${TIER_ARCH:-znver4}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
REHEARSAL=${REHEARSAL:-}
CLEANUP_S=45
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
TP=$(awk -F, '{print NF}' <<<"$GPUS")
T0=$(date +%s)
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*" | tee -a "$OUT/session.log"; }
left() { echo $(( TOTAL_BUDGET_S - ($(date +%s) - T0) )); }
want() { [[ ",$STEPS," == *",$1,"* ]]; }
ours() { $DOCKER ps -a --format '{{.Names}}' | grep -E '^(k31-sm120-boot|k31-session-)' || true; }

CLIENT="python3 $HERE/real_client.py --sequences $SEQUENCES --pick $PICK --budget-s $CLIENT_BUDGET_S --max-tokens $MAX_TOKENS"
BOOT=(env "DOCKER=$DOCKER" "IMAGE=$IMAGE" "GPUS=$GPUS" "MODEL_DIR=$MODEL_DIR" "STORE=$STORE" "TABLES=$TABLES" HYBRID=1
  "RESIDENT=$RESIDENT" "SPARE=$SPARE" "POWER_GUARD_W=$POWER_GUARD_W" "CACHE_DIR=$OUT/cache" "TIER_ARCH=$TIER_ARCH")
[[ -z "$REHEARSAL" ]] || BOOT+=("REHEARSAL=$REHEARSAL")
SERVING=(ROUTES=1 BENCH_RUNS=2 BENCH_TOKENS=256 "AFTER_BOOT=$CLIENT")

missing=0
[[ -f "$MODEL_DIR/config.json" ]] || { echo "PREREQUISITE: no config.json in MODEL_DIR=$MODEL_DIR"; missing=1; }
[[ -f "$STORE/manifest.json" ]] || { echo "PREREQUISITE: no manifest.json in STORE=$STORE"; missing=1; }
[[ -f "$SEQUENCES" ]] || { echo "PREREQUISITE: no sequences file $SEQUENCES"; missing=1; }
for f in k31_situ_gate.f32 k31_situ_up.f32 b12x_ue8m0_inv.f32 b12x_layout_w13.npy; do
  [[ -f "$TABLES/$f" ]] || { echo "PREREQUISITE: no $f in TABLES=$TABLES (the identity step needs the SiTU tables of a GPU)"; missing=1; }
done
[[ -z "$PLACEMENT" || -f "$PLACEMENT" ]] || { echo "PREREQUISITE: no placement file $PLACEMENT"; missing=1; }
[[ $TP == 8 || $TP == 4 ]] || { echo "PREREQUISITE: $TP GPUs: the kit is built for the rank slices of 8 or 4"; missing=1; }
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { echo "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
[[ ! -e "$OUT/session-started" ]] || { echo "PREREQUISITE: $OUT holds an earlier session (give a fresh directory)"; missing=1; }
left_over=$(ours)
[[ -z "$left_over" ]] || { echo "PREREQUISITE: containers of this kit exist: $left_over"; missing=1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2 > 4096 {printf "%s(%s MiB) ", $1, $2}')
[[ -z "$busy" || -n "$REHEARSAL" ]] || { echo "PREREQUISITE: selected GPUs in use: $busy"; missing=1; }
if [[ "$DRY" == 1 ]]; then
  echo "DRY=1: the first step's own dry run (steps: $STEPS; TP$TP on GPUs $GPUS; $TOTAL_BUDGET_S s of card time)"
  rc=0
  DRY=1 "${BOOT[@]}" "${SERVING[@]}" "OUT=$OUT/real" "$HERE/first_boot.sh" || rc=$?
  echo "DRY=1: nothing started (prerequisites $([[ $missing == 0 && $rc == 0 ]] && echo met || echo MISSING))"
  exit $(( (missing || rc) ? 2 : 0 ))
fi
[[ $missing == 0 ]] || exit 2
date -u +%FT%TZ > "$OUT/session-started"

declare -A RC=() DUR=() WHY=()
ORDER=()
CHILD=""
STOPPED=0
stop() {
  STOPPED=1
  log "signal: stopping the running step"
  [[ -z "$CHILD" ]] || kill -TERM -- "-$CHILD" 2>/dev/null || true
}
trap stop INT TERM

skip() { RC[$1]=skipped; WHY[$1]=$2; ORDER+=("$1"); log "$1: SKIPPED - $2"; }

run_step() {   # name, its budget, the command
  local name=$1 budget=$2; shift 2
  [[ $STOPPED == 0 ]] || { skip "$name" "the session was stopped"; return 0; }
  local l; l=$(left)
  (( l - CLEANUP_S >= MIN_STEP_S )) || { skip "$name" "$l s of the card time left"; return 0; }
  (( budget <= l - CLEANUP_S )) || budget=$(( l - CLEANUP_S ))
  local t rc=0
  t=$(date +%s)
  log "$name: starting, budget ${budget}s"
  BUDGET_S=$budget BOOT_TIMEOUT_S=$budget setsid "$@" > "$OUT/$name.log" 2>&1 &
  CHILD=$!
  while :; do   # a trapped signal interrupts wait: wait again until the step has gone
    if wait "$CHILD"; then rc=0; else rc=$?; fi
    kill -0 "$CHILD" 2>/dev/null || break
  done
  CHILD=""
  RC[$name]=$rc; DUR[$name]=$(( $(date +%s) - t )); ORDER+=("$name")
  log "$name: exit $rc after ${DUR[$name]}s"
}

routes_of() { compgen -G "$1/routes/seq_*.json" > /dev/null; }

log "TP$TP on GPUs $GPUS, image $IMAGE, steps $STEPS, $TOTAL_BUDGET_S s of card time, $RESIDENT resident + $SPARE spare slots per layer$([[ -n "$REHEARSAL" ]] && echo "; REHEARSAL: no GPU")"
if want real; then
  run_step real "$REAL_BUDGET_S" "${BOOT[@]}" "${SERVING[@]}" "OUT=$OUT/real" "$HERE/first_boot.sh"
  if [[ ${RC[real]} == 3 || ${RC[real]} == 5 ]] && [[ $STOPPED == 0 ]]; then   # it did not come up: once more as a plain hybrid boot
    run_step realplain "$REAL_BUDGET_S" "${BOOT[@]}" BENCH_RUNS=2 BENCH_TOKENS=256 "AFTER_BOOT=$CLIENT --routes 0" "OUT=$OUT/realplain" "$HERE/first_boot.sh"
  fi
fi
if want identity; then
  run_step identity "$IDENTITY_BUDGET_S" "${BOOT[@]}" "OUT=$OUT/identity" BENCH_RUNS=1 BENCH_TOKENS=64 \
    "EXTRA_ARGS=${EXTRA_ARGS:-} --enforce-eager" \
    "EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-} -e VLLM_MOET_K31_CPU_TIER_DEBUG_COMPACT=1 -e VLLM_MOET_K31_CPU_TIER_LOG_EVERY=25" \
    "$HERE/first_boot.sh"
fi
PLACED_NOTE=""
if want placed; then
  if [[ $STOPPED == 1 ]]; then skip placed "the session was stopped"
  else
    if [[ -z "$PLACEMENT" ]] && routes_of "$OUT/real"; then
      # every layer's most frequent experts in the routes of the `real` step; no GPU
      if $DOCKER run --rm --runtime runc --network none --name k31-session-placement --cpus 4 -v "$REPO:/repo:ro" -v "$OUT:/out" \
          --entrypoint bash "$IMAGE" -c "python3 -B /repo/tools/k31_sm120/routing/make_placement.py --routes /out/real/routes --resident $RESIDENT --out /out/placement.json; rc=\$?; chown $(id -u):$(id -g) /out/placement.json 2>/dev/null; exit \$rc" \
          > "$OUT/placement.log" 2>&1; then
        PLACEMENT=$OUT/placement.json; PLACED_NOTE="residents: the most frequent experts in the routes of the real step"
      fi
    elif [[ -n "$PLACEMENT" ]]; then PLACED_NOTE="residents by $PLACEMENT"
    fi
    if [[ -z "$PLACEMENT" ]]; then skip placed "no placement (the real step left no routes; see placement.log)"
    else
      log "placed: $PLACED_NOTE"
      run_step placed "$REAL_BUDGET_S" "${BOOT[@]}" "${SERVING[@]}" "PLACEMENT=$PLACEMENT" "OUT=$OUT/placed" "$HERE/first_boot.sh"
    fi
  fi
fi
CARDS_S=$(( $(date +%s) - T0 ))
log "the cards were in use for at most ${CARDS_S}s"
trap - INT TERM

pick() { grep -hE "$1" "${@:2}" 2>/dev/null | cut -c1-330 || true; }
ran() { [[ " ${ORDER[*]} " == *" $1 "* ]]; }
bad=0
{
  echo "Session of the real K3.1 checkpoint on the hybrid, $(date -u +%FT%TZ): image $IMAGE, GPUs $GPUS (TP$TP), $RESIDENT resident + $SPARE spare slots per layer, cards in use at most ${CARDS_S}s."
  [[ -z "$REHEARSAL" ]] || echo "REHEARSAL: no GPU was used and a stand-in played the server - NOTHING BELOW IS A RESULT."
  [[ $STOPPED == 0 ]] || echo "The session was stopped by a signal."
  echo
  for name in "${ORDER[@]}"; do
    case ${RC[$name]} in
      0) printf "%-10s ok (%ss)\n" "$name" "${DUR[$name]}" ;;
      skipped) printf "%-10s SKIPPED: %s\n" "$name" "${WHY[$name]}"; bad=1 ;;
      *) printf "%-10s FAILED, exit %s (%ss)\n" "$name" "${RC[$name]}" "${DUR[$name]}"; bad=1 ;;
    esac
  done
  for step in real realplain identity placed; do
    ran $step || continue
    [[ ${RC[$step]} != skipped ]] || continue
    echo; echo "== $step$([[ $step == placed ]] && echo " ($PLACED_NOTE)")"
    { grep -hE "TP[0-9]+ on GPUs" "$OUT/$step.log" 2>/dev/null | sed -E 's/GPU-([0-9a-f]{8})-[0-9a-f-]+/\1/g' | cut -c1-520; } || true   # UUIDs: their first eight digits
    pick "serving after|MEDIAN|did not come up|exited during|power guard|PREREQUISITE|no time left|after-boot command ended" "$OUT/$step.log"
    pick "Model loading took" "$OUT/$step/boot-facts.txt" | head -n 2
    awk -F, 'NR > 1 { if ($3 + 0 > p) { p = $3 + 0; pg = $2 } if ($4 + 0 > t) { t = $4 + 0; tg = $2 } n++ }
      END { if (n) printf "cards during the step: highest power %.0f W (GPU %s), highest temperature %d C (GPU %s); %d samples in cards.csv\n", p, pg, t, tg, n }' \
      "$OUT/$step/cards.csv" 2>/dev/null || true
    pick "^(chat|humaneval|math500|longctx): |^sent [0-9]+, failed|FAILED|budget reached" "$OUT/$step/after_boot.txt"
    if [[ $step != identity && ${RC[$step]} == 0 ]]; then
      echo "(the decode probe repeats one greedy prompt, so its later runs find their experts promoted: the requests and the tier's lines are the varied load)"
      if grep -qE "^sent [1-9][0-9]*, failed 0" "$OUT/$step/after_boot.txt" 2>/dev/null; then :; else echo "REQUESTS: not every request was answered (after_boot.txt)"; bad=1; fi
    fi
    # one rank's lines (rank 0's; a log without rank numbers: all of them): how the tier and the store started, and
    # the hit rate over the run - a KPI line from the start, one from the middle, the last
    one="rank 0:"; grep -q "$one" "$OUT/$step/tier-facts.txt" 2>/dev/null || one=""
    { grep -E "tier started|store .* records" "$OUT/$step/tier-facts.txt" 2>/dev/null | grep -F -- "$one" | head -n 2 | cut -c1-330; } || true
    { grep -E "pair hit rate" "$OUT/$step/tier-facts.txt" 2>/dev/null | grep -F -- "$one" \
        | awk '{ a[NR] = $0 } END { if (NR) { i = (NR > 3) ? 4 : 1; print a[i]; if (NR > 8) print a[int(NR / 2)]; if (NR > 1) print a[NR] } }' | cut -c1-330; } || true
    pick "MISMATCH|errors [1-9]" "$OUT/$step/tier-facts.txt" | head -n 4
    read -r n_started n_kpi < <(awk '
      /tier started/ { s++ }
      /pair hit rate/ && match($0, /cpu [0-9]+\)/) { if (substr($0, RSTART + 4, RLENGTH - 5) + 0 > 0) k++ }
      END { printf "%d %d\n", s, k }' "$OUT/$step/tier-facts.txt" 2>/dev/null || echo "0 0")
    if (( ${n_started:-0} > 0 && ${n_kpi:-0} > 0 )); then
      echo "CPU TIER ENGAGED: started on $n_started rank(s), $n_kpi KPI line(s) with pairs computed on the CPU"
    elif [[ ${RC[$step]} == 0 ]]; then
      echo "CPU TIER NOT ENGAGED (started on ${n_started:-0} rank(s), ${n_kpi:-0} KPI line(s) with CPU pairs): this server ran without the hybrid"
      bad=1
    fi
    if [[ $step == identity ]]; then
      verdict=$(awk -v want="$([[ -n "$REHEARSAL" ]] && echo 0 || echo "$TP")" '
        /compact check: / {
          r = "?"; if (match($0, /rank [0-9]+:/)) r = substr($0, RSTART + 5, RLENGTH - 6)
          line = $0; sub(/.*compact check: /, "compact check: ", line); last[r] = line
        }
        /MISMATCH/ { mismatch++ }
        END {
          for (r in last) {
            n++
            if (last[r] ~ /^compact check: [1-9][0-9]* calls.* pairs gpu [0-9]+ cpu [1-9][0-9]*; mismatches: outputs 0, rows gpu 0 cpu 0([^0-9]|$)/) clean++
            else odd = "rank " r ": " last[r]
            any = last[r]
          }
          if (n == 0) print "NOT SHOWN: the log has no summary of the check"
          else if (clean == n && mismatch == 0 && (want == 0 || n == want))
            printf "bit for bit on %d rank(s), e.g. %s\n", n, any
          else printf "NOT SHOWN: %d of %d reporting rank(s) clean (%d expected), %d call(s) flagged; %s\n", clean, n, want, mismatch, odd
        }' "$OUT/identity/tier-facts.txt" 2>/dev/null || true)
      echo "IDENTITY of the hybrid's compact calls with the all-on-the-card calls, real weights: ${verdict:-NOT SHOWN: no log}"
      [[ "$verdict" == "bit for bit"* ]] || bad=1
    fi
  done
  if [[ -f "$OUT/placement.log" ]]; then echo; echo "== placement"; cut -c1-300 "$OUT/placement.log" | tail -n 6; fi
  echo; echo "== after the session"
  echo "memory in use on the selected cards (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | tr '\n' ';')"
  left_over=$(ours)
  echo "containers of this kit: ${left_over:-none}"
} > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
[[ $STOPPED == 0 ]] || exit 130
exit $bad
