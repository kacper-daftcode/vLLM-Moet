#!/usr/bin/env bash
# The first GPU session of the Kimi-K3.1-Pro kit as ONE command, for a slot in which the selected cards are free. It
# does not stop or restore whatever serves on the cards at other times - whoever opens the slot does - and it can
# run unattended. NOT YET RUN ON A GPU; its flow has run without one (REHEARSAL).
#
# Steps, one after another, each in its own container; a failed step does not stop the next:
#   optests  ../b12x_compact_situ/run_op_tests.sh on the first card: the compact SiTU path against b12x's planned
#            path and float oracle, the SiTU tables and the dumps, the weight layout and the repack kernels, the
#            tier's publish / wait + inject
#   boot     first_boot.sh: the model with all its experts on the cards - does it start, the decode step
#   hybrid   first_boot.sh HYBRID=1: the same with the CPU tier in the loop. Its tables are the op tests'; where
#            those left no layout tables, the formula tables (../cpu_tier/b12x_layout.py, made in a container
#            without a GPU) with whatever SiTU tables the op tests did write. Without SiTU tables the tier's
#            activation is its fp64 model, and the step says so
#   extras   with what card time is left, what the steps above call for:
#              identity     after a hybrid boot that served, with the op tests' SiTU tables: the hybrid boot in eager
#                           mode with the tier's own check - every compact call against the same call with all its
#                           routed experts on the card, bit for bit - over a short generation
#              hybrideager  after a hybrid boot that failed: the same boot without CUDA graphs
#              bootauto     after a boot that failed: the boot with vLLM's own choice of MoE backend - whether the
#                           rest of the model starts on these cards
#   compare  no GPU, after the cards are free again: ../b12x_compact_situ/compare_compact_situ.py, the CPU kernel
#            against the op tests' dumps bit for bit (against the fp64 model's tables when the probe left none)
#
#   OUT=<a fresh directory> MODEL_DIR=<make_dummy_model.py's directory> [IMAGE=vllm/vllm-openai:nightly]
#   [GPUS=0,1,2,3,4,5,6,7] [TOTAL_BUDGET_S=4200] [STEPS=optests,boot,hybrid,extras,compare] [OPTESTS_BUDGET_S=1200]
#   [BOOT_BUDGET_S=1500] [HYBRID_BUDGET_S=1500] [MIN_STEP_S=300] [POWER_GUARD_W=auto] [TIER_ARCH=znver4]
#   [DOCKER=docker] [DRY=1] [REHEARSAL=<dir>] tools/k31_sm120/g1/first_session.sh
#
# TOTAL_BUDGET_S bounds the time the cards are in use (every step but compare, with its clean-up): a step gets what
# is left, at most its own budget, and is skipped when less than MIN_STEP_S seconds are left. The number of GPUS is
# the tensor-parallel size (8 or 4: the rank slices the kit is built for). The two boots share a kernel cache
# (OUT/cache). INT or TERM stops the running step (its container is removed) and ends the session.
#
# The script never pulls an image, never touches a container it did not start, refuses when OUT holds an earlier
# session, and leaves OUT/SUMMARY.txt: the steps' exit codes, the lines of their logs that carry the results, and
# the cards' memory and this kit's containers at the end. A boot with the CPU tier counts only if the tier's log
# shows that it started and computed pairs: a server that came up without it is reported as such, not as a pass.
# DRY=1 runs the steps' own dry runs. REHEARSAL=<directory
# with a stand-in vllm> (rehearsal/): the flow without a GPU - the op tests fail where they ask for CUDA, the boots
# run the stand-in; nothing in such a summary is a result.
# Exit: 0 every step ran and passed; 1 a step failed or was skipped; 2 a prerequisite is missing; 130 stopped by a
# signal.
set -euo pipefail
: "${OUT:?OUT (a fresh directory) is required}"
: "${MODEL_DIR:?MODEL_DIR (make_dummy_model.py output) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
TOTAL_BUDGET_S=${TOTAL_BUDGET_S:-4200}
STEPS=${STEPS:-optests,boot,hybrid,extras,compare}
OPTESTS_BUDGET_S=${OPTESTS_BUDGET_S:-1200}
BOOT_BUDGET_S=${BOOT_BUDGET_S:-1500}
HYBRID_BUDGET_S=${HYBRID_BUDGET_S:-1500}
MIN_STEP_S=${MIN_STEP_S:-300}
POWER_GUARD_W=${POWER_GUARD_W-auto}   # first_boot.sh: 5 % above the cards' power limit; "" = no guard
TIER_ARCH=${TIER_ARCH:-znver4}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
REHEARSAL=${REHEARSAL:-}
CLEANUP_S=45          # what a step may take after its budget to stop and remove its container
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
KIT="$REPO/tools/k31_sm120"
TP=$(awk -F, '{print NF}' <<<"$GPUS")
GPU0=${GPUS%%,*}
T0=$(date +%s)
mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S) +$(( $(date +%s) - T0 ))s] $*" | tee -a "$OUT/session.log"; }
left() { echo $(( TOTAL_BUDGET_S - ($(date +%s) - T0) )); }
want() { [[ ",$STEPS," == *",$1,"* ]]; }
ours() { $DOCKER ps -a --format '{{.Names}}' | grep -E '^(k31-sm120-(optests|boot)|k31-session-)' || true; }

COMMON=(env "DOCKER=$DOCKER" "IMAGE=$IMAGE")
OPTESTS=("${COMMON[@]}" "GPU=$GPU0" "TP=$TP" "OUT=$OUT/optests" "$KIT/b12x_compact_situ/run_op_tests.sh")
BOOT=("${COMMON[@]}" "GPUS=$GPUS" "MODEL_DIR=$MODEL_DIR" "POWER_GUARD_W=$POWER_GUARD_W" "CACHE_DIR=$OUT/cache" "TIER_ARCH=$TIER_ARCH")
if [[ -n "$REHEARSAL" ]]; then
  OPTESTS=(env REHEARSAL=1 "${OPTESTS[@]:1}")
  BOOT+=("REHEARSAL=$REHEARSAL")
fi

missing=0
[[ -f "$MODEL_DIR/config.json" ]] || { echo "PREREQUISITE: no config.json in MODEL_DIR=$MODEL_DIR"; missing=1; }
[[ $TP == 8 || $TP == 4 ]] || { echo "PREREQUISITE: $TP GPUs: the kit is built for the rank slices of 8 or 4"; missing=1; }
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { echo "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
[[ ! -e "$OUT/session-started" ]] || { echo "PREREQUISITE: $OUT holds an earlier session (give a fresh directory)"; missing=1; }
left_over=$(ours)
[[ -z "$left_over" ]] || { echo "PREREQUISITE: containers of this kit exist: $left_over"; missing=1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2 > 4096 {printf "%s(%s MiB) ", $1, $2}')
[[ -z "$busy" || -n "$REHEARSAL" ]] || { echo "PREREQUISITE: selected GPUs in use: $busy"; missing=1; }
if [[ "$DRY" == 1 ]]; then
  echo "DRY=1: the steps' own dry runs (steps: $STEPS; TP$TP on GPUs $GPUS; $TOTAL_BUDGET_S s of card time)"
  rc=0
  if want optests; then DRY=1 "${OPTESTS[@]}" || rc=$?; fi
  if want boot; then DRY=1 "${BOOT[@]}" "OUT=$OUT/boot" "$HERE/first_boot.sh" || rc=$?; fi
  if want hybrid; then echo "hybrid: first_boot.sh HYBRID=1 with TABLES chosen after the op tests"; fi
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

run_step() {   # name, its budget, card time (1) or not (0), the command
  local name=$1 budget=$2 cards=$3; shift 3
  [[ $STOPPED == 0 ]] || { skip "$name" "the session was stopped"; return 0; }
  if [[ $cards == 1 ]]; then
    local l; l=$(left)
    (( l - CLEANUP_S >= MIN_STEP_S )) || { skip "$name" "$l s of the card time left"; return 0; }
    (( budget <= l - CLEANUP_S )) || budget=$(( l - CLEANUP_S ))
  fi
  local t rc=0
  t=$(date +%s)
  log "$name: starting, budget ${budget}s"
  BUDGET_S=$budget setsid "$@" > "$OUT/$name.log" 2>&1 &
  CHILD=$!
  while :; do   # a trapped signal interrupts wait: wait again until the step has gone
    if wait "$CHILD"; then rc=0; else rc=$?; fi
    kill -0 "$CHILD" 2>/dev/null || break
  done
  CHILD=""
  RC[$name]=$rc; DUR[$name]=$(( $(date +%s) - t )); ORDER+=("$name")
  log "$name: exit $rc after ${DUR[$name]}s"
}

LAYOUT=(b12x_layout_w13.npy b12x_layout_w13s.npy b12x_layout_w2.npy b12x_layout_w2s.npy)
SITU=(k31_situ_gate.f32 k31_situ_up.f32 b12x_ue8m0_inv.f32)
TABLES=""
TABLES_NOTE="not chosen"
choose_tables() {   # -> TABLES for the hybrid boot
  local t="$OUT/optests/compact-situ/tables" f have=1
  for f in "${LAYOUT[@]}"; do [[ -f "$t/$f" ]] || have=0; done
  if [[ $have == 1 ]]; then
    TABLES=$t; TABLES_NOTE="the op tests' tables"
  else
    mkdir -p "$OUT/tables-fallback"
    $DOCKER run --rm --runtime runc --network none --name k31-session-tables -v "$REPO:/repo:ro" -v "$OUT/tables-fallback:/out" \
      --entrypoint bash "$IMAGE" -c "python3 -B /repo/tools/k31_sm120/cpu_tier/b12x_layout.py --out /out --tp $TP; rc=\$?; chown -R $(id -u):$(id -g) /out; exit \$rc" \
      > "$OUT/tables-fallback.log" 2>&1 || return 1
    for f in "${SITU[@]}"; do [[ ! -f "$t/$f" ]] || cp "$t/$f" "$OUT/tables-fallback/"; done
    TABLES=$OUT/tables-fallback; TABLES_NOTE="the formula layout tables (the op tests left none)"
  fi
  for f in "${SITU[@]}"; do [[ -f "$TABLES/$f" ]] || { TABLES_NOTE="$TABLES_NOTE, NO SiTU tables of a GPU"; break; }; done
}

compare() {   # no GPU: the CPU kernel against the op tests' dumps
  local model="" which="of the dump"
  [[ -f "$OUT/optests/compact-situ/tables/k31_situ_gate.f32" ]] || { model="--model-tables"; which="of the fp64 model (the probe left none)"; }
  timeout --signal=TERM --kill-after=20 "$BUDGET_S" $DOCKER run --rm --runtime runc --network none --name k31-session-compare --cpus 4 \
    -v "$REPO:/repo:ro" -v "$OUT/optests:/dumps:ro" --entrypoint bash "$IMAGE" -c "
set -e
ARCH=$TIER_ARCH TP=$TP OUT=/tmp/libcpu_tier.so bash /repo/tools/k31_sm120/cpu_tier/build.sh
echo \"tables: $which\"
K31_CPU_TIER_LIB_TP$TP=/tmp/libcpu_tier.so python3 -B /repo/tools/k31_sm120/b12x_compact_situ/compare_compact_situ.py --dir /dumps/compact-situ --tp $TP $model"
}

log "TP$TP on GPUs $GPUS, image $IMAGE, steps $STEPS, $TOTAL_BUDGET_S s of card time$([[ -n "$REHEARSAL" ]] && echo "; REHEARSAL: no GPU")"
if want optests; then run_step optests "$OPTESTS_BUDGET_S" 1 "${OPTESTS[@]}"; fi
if want boot; then run_step boot "$BOOT_BUDGET_S" 1 "${BOOT[@]}" "OUT=$OUT/boot" "$HERE/first_boot.sh"; fi
if want hybrid; then
  if [[ $STOPPED == 1 ]]; then skip hybrid "the session was stopped"
  elif ! choose_tables; then skip hybrid "no layout tables (see tables-fallback.log)"
  else
    log "hybrid: tables = $TABLES_NOTE"
    run_step hybrid "$HYBRID_BUDGET_S" 1 "${BOOT[@]}" HYBRID=1 "TABLES=$TABLES" "OUT=$OUT/hybrid" "$HERE/first_boot.sh"
  fi
fi
if want extras; then
  have_situ=1
  for f in "${SITU[@]}"; do [[ -n "$TABLES" && -f "$TABLES/$f" ]] || have_situ=0; done
  if [[ ${RC[hybrid]:-none} == 0 && $have_situ == 1 ]]; then
    run_step identity "$HYBRID_BUDGET_S" 1 "${BOOT[@]}" HYBRID=1 "TABLES=$TABLES" "OUT=$OUT/identity" BENCH_RUNS=1 BENCH_TOKENS=96 \
      "EXTRA_ARGS=${EXTRA_ARGS:-} --enforce-eager" \
      "EXTRA_DOCKER_ARGS=${EXTRA_DOCKER_ARGS:-} -e VLLM_MOET_K31_CPU_TIER_DEBUG_COMPACT=1 -e VLLM_MOET_K31_CPU_TIER_LOG_EVERY=25" \
      "$HERE/first_boot.sh"
  elif [[ ${RC[hybrid]:-none} == 0 ]]; then
    log "identity: not run - no SiTU tables of a GPU (the tier's fp64 model cannot be bit-identical)"
  elif [[ ${RC[hybrid]:-none} != none && ${RC[hybrid]} != skipped && -n "$TABLES" ]]; then
    run_step hybrideager "$HYBRID_BUDGET_S" 1 "${BOOT[@]}" HYBRID=1 "TABLES=$TABLES" "OUT=$OUT/hybrideager" \
      "EXTRA_ARGS=${EXTRA_ARGS:-} --enforce-eager" "$HERE/first_boot.sh"
  fi
  if [[ ${RC[boot]:-none} != none && ${RC[boot]} != 0 && ${RC[boot]} != skipped ]]; then
    run_step bootauto "$BOOT_BUDGET_S" 1 "${BOOT[@]}" MOE_BACKEND= "OUT=$OUT/bootauto" "$HERE/first_boot.sh"
  fi
fi
CARDS_S=$(( $(date +%s) - T0 ))
log "the cards were in use for at most ${CARDS_S}s"
if want compare; then
  if compgen -G "$OUT/optests/compact-situ/case_*.npz" > /dev/null; then
    export -f compare
    export DOCKER IMAGE REPO OUT TP TIER_ARCH
    run_step compare 900 0 bash -c compare
  else
    skip compare "the op tests left no dumps"
  fi
fi
trap - INT TERM

pick() { grep -hE "$1" "${@:2}" 2>/dev/null | cut -c1-300 || true; }
ran() { [[ " ${ORDER[*]} " == *" $1 "* ]]; }
bad=0
{
  echo "First GPU session of the K3.1 kit, $(date -u +%FT%TZ): image $IMAGE, GPUs $GPUS (TP$TP), cards in use at most ${CARDS_S}s."
  [[ -z "$REHEARSAL" ]] || echo "REHEARSAL: no GPU was used and a stand-in played the server - NOTHING BELOW IS A RESULT."
  [[ $STOPPED == 0 ]] || echo "The session was stopped by a signal."
  echo
  for name in "${ORDER[@]}"; do
    case ${RC[$name]} in
      0) printf "%-12s ok (%ss)\n" "$name" "${DUR[$name]}" ;;
      skipped) printf "%-12s SKIPPED: %s\n" "$name" "${WHY[$name]}"; bad=1 ;;
      *) printf "%-12s FAILED, exit %s (%ss)\n" "$name" "${RC[$name]}" "${DUR[$name]}"; bad=1 ;;
    esac
  done
  if ran optests; then
    echo; echo "== optests (logs in $OUT/optests)"
    for f in test_compact_situ b12x_layout_probe test_cpu_tier; do
      echo "-- $f"
      pick "^(PASS|FAIL)|compact path|planned path|a route with id -1|^tables:|formula tables against|measured tables|repack kernels|routes on|Error" \
        "$OUT/optests/$f.log"
    done
    pick "^container exit|PREREQUISITE|did not apply" "$OUT/optests.log"
  fi
  for step in boot hybrid identity hybrideager bootauto; do
    ran $step || continue
    echo; echo "== $step$([[ $step == boot || $step == bootauto ]] || echo " (tables: $TABLES_NOTE)")"
    pick "TP[0-9]+ on GPUs|serving after|MEDIAN|did not come up|exited during|power guard|PREREQUISITE|no time left" "$OUT/$step.log"
    pick "Model loading took" "$OUT/$step/boot-facts.txt" | head -n 8
    awk -F, 'NR > 1 { if ($3 + 0 > p) { p = $3 + 0; pg = $2 } if ($4 + 0 > t) { t = $4 + 0; tg = $2 } n++ }
      END { if (n) printf "cards during the step: highest power %.0f W (GPU %s), highest temperature %d C (GPU %s); %d samples in cards.csv\n", p, pg, t, tg, n }' \
      "$OUT/$step/cards.csv" 2>/dev/null || true
    if [[ $step != boot && $step != bootauto ]]; then
      pick "tier started|pair hit rate|MISMATCH" "$OUT/$step/tier-facts.txt" | tail -n 6
      # did the hybrid run at all: the tier started, and a KPI line counts pairs computed on the CPU
      read -r n_started n_kpi < <(awk '
        /tier started/ { s++ }
        /pair hit rate/ && match($0, /cpu [0-9]+\)/) { if (substr($0, RSTART + 4, RLENGTH - 5) + 0 > 0) k++ }
        END { printf "%d %d\n", s, k }' "$OUT/$step/tier-facts.txt" 2>/dev/null || echo "0 0")
      if (( ${n_started:-0} > 0 && ${n_kpi:-0} > 0 )); then
        echo "CPU TIER ENGAGED: started on $n_started rank(s), $n_kpi KPI line(s) with pairs computed on the CPU"
      elif [[ ${RC[$step]} == 0 ]]; then   # a step that failed says so itself
        echo "CPU TIER NOT ENGAGED (started on ${n_started:-0} rank(s), ${n_kpi:-0} KPI line(s) with CPU pairs): this server ran without the hybrid"
        bad=1
      fi
    fi
    if [[ $step == identity ]]; then
      # every rank's last summary of the tier's check must report checked calls, pairs computed by the CPU among
      # them and no mismatch; and no call may have been reported as a mismatch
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
      echo "IDENTITY of the hybrid's compact calls with the all-on-the-card calls: ${verdict:-NOT SHOWN: no log}"
      [[ "$verdict" == "bit for bit"* ]] || bad=1
    fi
  done
  if ran compare; then
    echo; echo "== compare"
    pick "case_|^PASS|^FAIL|tables:|first differing" "$OUT/compare.log"
  fi
  echo; echo "== after the session"
  echo "memory in use on the selected cards (MiB): $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | tr '\n' ';')"
  left_over=$(ours)
  echo "containers of this kit: ${left_over:-none}"
} > "$OUT/SUMMARY.txt"
cat "$OUT/SUMMARY.txt"
[[ $STOPPED == 0 ]] || exit 130
exit $bad
