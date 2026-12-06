#!/usr/bin/env bash
# The op-level tests of the Kimi-K3.1-Pro hybrid's GPU side on ONE sm_120 card, in one throw-away container of the
# serving image. The two SiTU patches are applied to that container's FlashInfer (the compact path's activation, and
# the dynamic kernel's constructor, without which b12x cannot build its own SiTU path on MXFP4 weights); then
# test_compact_situ.py (the compact path against b12x's dynamic path, the SiTU tables, the dumps for the CPU
# comparison, the planned path with unrouted pairs), ../cpu_tier/b12x_layout_probe.py (the prepared weight layout
# and the repack kernels against b12x's preparation) and ../cpu_tier/test_cpu_tier.py (publish / wait + inject with
# the host dispatcher). NOT YET RUN ON A GPU.
#
#   OUT=<a fresh directory for dumps and logs> [IMAGE=vllm/vllm-openai:nightly] [GPU=0] [TP=8] [NAME=k31-sm120-optests]
#   [BUDGET_S=1200] [TOKENS=1,8] [CPUS=2-15] [DISPATCHER_CPU=1] [MAIN_CPU=0] [DOCKER=docker] [DRY=1] [REHEARSAL=1]
#   tools/k31_sm120/b12x_compact_situ/run_op_tests.sh
#
# TP: the rank slice the tests use (8 or 4: 384 or 768 intermediate rows), the serving run's tensor-parallel size.
# REHEARSAL=1: this script's own flow without a GPU - the container gets the runc runtime instead of the card, the
# patches apply and the tests then fail where they ask for CUDA (exit 64 + 7).
#
# Never pulls an image; refuses when the card holds more than 4 GiB or OUT holds an earlier run; the container is
# removed on exit and killed after BUDGET_S seconds. The checkout is mounted read-only; everything written goes to
# OUT. $OUT/compact-situ/tables then holds what the hybrid's runtime reads (the SiTU tables, the layout tables).
# Afterwards, without a GPU:
#   python tools/k31_sm120/b12x_compact_situ/compare_compact_situ.py --dir $OUT/compact-situ
# Exit: 0 = every test passed; 2 = a prerequisite is missing; 20 = a SiTU patch did not apply; 64 + the sum of
# 1 (the compact test), 2 (the layout probe), 4 (the tier test) for the tests that failed; 124 = the budget ran out.
set -euo pipefail
: "${OUT:?OUT (a directory for dumps and logs) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GPU=${GPU:-0}
TP=${TP:-8}
REHEARSAL=${REHEARSAL:-0}
NAME=${NAME:-k31-sm120-optests}
BUDGET_S=${BUDGET_S:-1200}
TOKENS=${TOKENS:-1,8}
CPUS=${CPUS:-2-15}
DISPATCHER_CPU=${DISPATCHER_CPU:-1}
MAIN_CPU=${MAIN_CPU:-0}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
T=/repo/tools/k31_sm120
INNER="set -u; rc=0
python3 -B $T/b12x_compact_situ/patch_flashinfer_b12x_compact_situ.py || exit 20
python3 -B $T/b12x_compact_situ/patch_flashinfer_b12x_situ_dynamic.py || exit 20
python3 -B $T/b12x_compact_situ/test_compact_situ.py --out /out/compact-situ --tokens $TOKENS --tp $TP 2>&1 | tee /out/test_compact_situ.log; [ \${PIPESTATUS[0]} = 0 ] || rc=\$(( rc | 1 ))
python3 -B $T/cpu_tier/b12x_layout_probe.py --out /out/compact-situ/tables --tp $TP 2>&1 | tee /out/b12x_layout_probe.log; [ \${PIPESTATUS[0]} = 0 ] || rc=\$(( rc | 2 ))
python3 -B $T/cpu_tier/test_cpu_tier.py --build-dir /out/build --tp $TP --cpus $CPUS --dispatcher-cpu $DISPATCHER_CPU --main-cpu $MAIN_CPU 2>&1 | tee /out/test_cpu_tier.log; [ \${PIPESTATUS[0]} = 0 ] || rc=\$(( rc | 4 ))
[ \$rc = 0 ] || rc=\$(( 64 + rc ))
exit \$rc"
DEVICES=(--gpus "\"device=$GPU\"")
[[ "$REHEARSAL" == 1 ]] && DEVICES=(--runtime runc)
# shellcheck disable=SC2206
CMD=($DOCKER run --rm --name "$NAME" "${DEVICES[@]}" --ipc host -v "$REPO:/repo:ro" -v "$OUT:/out"
  -e TORCH_EXTENSIONS_DIR=/out/torch_ext --entrypoint bash "$IMAGE" -c "$INNER")
mkdir -p "$OUT"
echo "+ ${CMD[*]}" > "$OUT/docker-run.txt"
echo "one container ($NAME) of $IMAGE on GPU $GPU, TP$TP slices, budget ${BUDGET_S}s, output $OUT; command line in $OUT/docker-run.txt$([[ "$REHEARSAL" == 1 ]] && echo "; REHEARSAL: no GPU")"
missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { echo "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
(( used <= 4096 )) || [[ "$REHEARSAL" == 1 ]] || { echo "PREREQUISITE: GPU $GPU is in use ($used MiB)"; missing=1; }
[[ ! -e "$OUT/started" ]] || { echo "PREREQUISITE: $OUT holds an earlier run (give a fresh directory)"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then echo "PREREQUISITE: a container named $NAME exists"; missing=1; fi
if [[ "$DRY" == 1 ]]; then echo "DRY=1: nothing started (prerequisites $([[ $missing == 0 ]] && echo met || echo MISSING))"; exit $(( missing * 2 )); fi
[[ $missing == 0 ]] || exit 2
date -u +%FT%TZ > "$OUT/started"
trap '$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
rc=0
timeout --signal=TERM --kill-after=20 "$BUDGET_S" "${CMD[@]}" || rc=$?
echo "container exit $rc (0 every test passed; 20 a patch did not apply; 64 + 1 the compact test + 2 the layout probe + 4 the tier test; 124 budget)"
exit "$rc"
