#!/usr/bin/env bash
# The op-level tests of the Kimi-K3.1-Pro hybrid's GPU side on ONE sm_120 card, in one throw-away container of the
# serving image: the SiTU patch applied to that container's FlashInfer, then test_compact_situ.py (the compact path
# against b12x's dynamic path, the SiTU tables, the dumps for the CPU comparison) and ../cpu_tier/test_cpu_tier.py
# (publish / wait + inject with the host dispatcher). NOT YET RUN.
#
#   OUT=<directory for dumps and logs> [IMAGE=vllm/vllm-openai:nightly] [GPU=0] [NAME=k31-sm120-optests]
#   [BUDGET_S=1200] [TOKENS=1,8] [CPUS=2-15] [DISPATCHER_CPU=1] [MAIN_CPU=0] [DOCKER=docker] [DRY=1]
#   tools/k31_sm120/b12x_compact_situ/run_op_tests.sh
#
# Never pulls an image; refuses when the card holds more than 4 GiB; the container is removed on exit and killed
# after BUDGET_S seconds. The checkout is mounted read-only; everything written goes to OUT. Afterwards, without a
# GPU:  python tools/k31_sm120/b12x_compact_situ/compare_compact_situ.py --dir $OUT/compact-situ
# Exit: the container's (0 = both tests passed), 2 = a prerequisite is missing, 124 = the budget ran out.
set -euo pipefail
: "${OUT:?OUT (a directory for dumps and logs) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
GPU=${GPU:-0}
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
python3 -B $T/b12x_compact_situ/test_compact_situ.py --out /out/compact-situ --tokens $TOKENS 2>&1 | tee /out/test_compact_situ.log; [ \${PIPESTATUS[0]} = 0 ] || rc=21
python3 -B $T/cpu_tier/test_cpu_tier.py --build-dir /out/build --cpus $CPUS --dispatcher-cpu $DISPATCHER_CPU --main-cpu $MAIN_CPU 2>&1 | tee /out/test_cpu_tier.log; [ \${PIPESTATUS[0]} = 0 ] || rc=\$(( rc + 100 ))
exit \$rc"
# shellcheck disable=SC2206
CMD=($DOCKER run --rm --name "$NAME" --gpus "\"device=$GPU\"" --ipc host -v "$REPO:/repo:ro" -v "$OUT:/out"
  -e TORCH_EXTENSIONS_DIR=/out/torch_ext --entrypoint bash "$IMAGE" -c "$INNER")
mkdir -p "$OUT"
echo "+ ${CMD[*]}" > "$OUT/docker-run.txt"
echo "one container ($NAME) of $IMAGE on GPU $GPU, budget ${BUDGET_S}s, output $OUT; command line in $OUT/docker-run.txt"
missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { echo "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
(( used <= 4096 )) || { echo "PREREQUISITE: GPU $GPU is in use ($used MiB)"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then echo "PREREQUISITE: a container named $NAME exists"; missing=1; fi
if [[ "$DRY" == 1 ]]; then echo "DRY=1: nothing started (prerequisites $([[ $missing == 0 ]] && echo met || echo MISSING))"; exit $(( missing * 2 )); fi
[[ $missing == 0 ]] || exit 2
trap '$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
rc=0
timeout --signal=TERM --kill-after=20 "$BUDGET_S" "${CMD[@]}" || rc=$?
echo "container exit $rc (0 both tests passed; 20 the patch did not apply; 21 / 100 / 121 the compact test / the tier test / both failed; 124 budget)"
exit "$rc"
