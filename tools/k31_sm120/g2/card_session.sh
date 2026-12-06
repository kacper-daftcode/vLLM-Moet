#!/usr/bin/env bash
# One GPU, one throw-away container, about a quarter of an hour: what only a card can say about serving
# Kimi-K3.1-Pro with trellis-coded experts, a trellis-coded KV cache and experts streamed to the cards in prefill.
#
#   kv       trellis-kv's CUDA Viterbi encoder against its numpy reference (the repository's own live test) and its
#            throughput on this card; the K3.1 KV row (../kv_trellis): the expansion kernel against the numpy
#            reference byte for byte, the writer, the cost of the expansion per row
#   h2d      host-to-card throughput of expert-sized pieces from page-locked memory (h2d_bench.py)
#   heads12  the 12-head sparse-MLA prefill instantiation (patch_flashinfer_heads12.py): bit-equal to the 16-head
#            call with zero query rows, against the decode kernel, time of a 4096-token call (mla_heads12_check.py)
#   moe      b12x's trellis MoE kernels on K3.1's expert geometry: time per layer call of a 4096-token fragment
#            with experts in a slot pool, and the skipping of routes that are not on the card (moe_trellis_bench.py)
#
# Every step has its own time limit and log; a failed step does not stop the next; the summary names each step's
# exit code. The image is not changed (patches are applied inside the container, which is removed on exit) and is
# never pulled. With NOGPU=1 the same steps run their no-GPU halves in a container that sees no card (builds for
# sm_120, the host-compiled expansion against the reference, b12x's offline compile): the rehearsal of this script.
#
#   OUT=<new directory> TRELLIS_KV=<checkout of trellis-kv> GPU=<GPU UUID or index> [IMAGE=vllm/vllm-openai:nightly]
#   [STEPS="kv h2d heads12 moe"] [BUDGET_S=1800] [CPUS=<cpuset, e.g. 16 cores of the card's NUMA node>]
#   [NAME=k31-g2] [DOCKER=docker] [DRY=1] [NOGPU=1] tools/k31_sm120/g2/card_session.sh
#
# Exit: 0 = every step passed; 1 = a step failed (see SUMMARY.txt); 2 = a prerequisite is missing; 124 = out of time.
set -euo pipefail
TOOLS=/repo/tools/k31_sm120

if [[ "${1:-}" == "--inside" ]]; then
  set +e
  MODE=$2; STEPS=$3
  declare -A RC
  ORDER=()
  export CUDA_HOME; CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
  export TORCH_CUDA_ARCH_LIST=12.0 FLASHINFER_WORKSPACE_BASE=/out/flashinfer B12X_COMPILE_CACHE_DIR=/out/b12x-cache
  [[ "$MODE" == nogpu ]] && export FLASHINFER_CUDA_ARCH_LIST=12.0f
  step() {  # name of a function below, limit in seconds
    local name=$1 limit=$2
    echo; echo "########## $name (limit ${limit}s) $(date -u +%T)Z"
    timeout --signal=TERM --kill-after=15 "$limit" bash -c "$name" 2>&1 | tee "/out/$name.log"
    RC[$name]=${PIPESTATUS[0]}; ORDER+=("$name"); echo "[$name] exit ${RC[$name]} $(date -u +%T)Z"
  }
  versions() {
    nvcc --version | tail -n 2; g++ --version | head -n 1
    python3 - <<'PY'
import importlib.metadata as md
print("  " + ", ".join(f"{d} {md.version(d)}" for d in ("vllm", "flashinfer-python", "nvidia-cutlass-dsl", "torch", "triton")))
PY
    [[ "$MODE" == gpu ]] && nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.used,power.limit,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader
    return 0
  }
  kv() {
    # trellis-kv builds its extension next to its sources and against <ATen/cuda/CUDAContext.h>, whose three math
    # library headers this image keeps in its pip packages: a writable copy and an include directory with those three
    cp -r /tkv /out/tkv && mkdir -p /out/inc || return 2
    local pkg h; pkg=$(python3 -c 'import os, nvidia; print(os.path.join(list(nvidia.__path__)[0], "cu13", "include"))' 2>/dev/null)
    for h in cusparse.h cusolverDn.h cusolver_common.h; do
      if [[ -e "$pkg/$h" ]]; then ln -sf "$pkg/$h" "/out/inc/$h"; else echo "note: $h not found under $pkg"; fi
    done
    export KTC_NVCC_FLAGS="-I/out/inc" TRELLIS_KV_DIR=/out/tkv
    if [[ "$MODE" == nogpu ]]; then
      python3 -B "$TOOLS/kv_trellis/test_k31_t4_host.py" --trellis-kv /out/tkv --build /out/kv-build || return 1
      python3 -B -c 'import sys, torch; sys.path.insert(0, "/out/tkv/cuda"); import kv_trellis_cuda as k; k.load_ext(); print("trellis-kv extension built and loaded; CUDA initialized:", torch.cuda.is_initialized())'
      return $?
    fi
    local rc=0
    (cd /out/tkv && python3 -B -m unittest discover -s tests -p "test_vs_cuda.py" -v) || rc=1
    (cd /out/tkv && python3 -B cuda/bench.py --L 12 --tiles 16384,65536,262144) || rc=1
    python3 -B "$TOOLS/kv_trellis/k31_kv_t4_torch.py" --trellis-kv /out/tkv --build /out/kv-build --pack-check --gpu-check || rc=1
    return $rc
  }
  h2d() {
    if [[ "$MODE" == nogpu ]]; then   # needs a card: the rehearsal only loads the script and parses its arguments
      python3 -B "$TOOLS/g2/h2d_bench.py" --help > /dev/null && echo "h2d_bench.py loads; the measurement needs a card"
      return $?
    fi
    python3 -B "$TOOLS/g2/h2d_bench.py" --gib 8
  }
  heads12() {
    python3 -B "$TOOLS/g2/patch_flashinfer_heads12.py" || return 1
    if [[ "$MODE" == nogpu ]]; then
      python3 -B - <<'PY'
import sys
from flashinfer.jit.mla import gen_sparse_mla_sm120_module
spec = gen_sparse_mla_sm120_module()
assert not spec.is_aot, "the prebuilt library is still in place"
spec.build()
got = {h: sorted(int(v) for v in spec.load(spec.jit_library_path).candidates(0, h, 2048, 64, False, 64, "default")) for h in (8, 12, 16)}
print("built from the patched sources; variants offered:", got)
sys.exit(0 if 1 in got[12] else 1)
PY
      local rc=$?
      python3 -B "$TOOLS/g2/mla_heads12_check.py" --help > /dev/null && echo "mla_heads12_check.py loads; its checks need a card" || rc=1
      return $rc
    fi
    python3 -B "$TOOLS/g2/mla_heads12_check.py"
  }
  moe() {
    if [[ "$MODE" == nogpu ]]; then python3 -B "$TOOLS/g2/moe_trellis_bench.py" --offline; return $?; fi
    python3 -B "$TOOLS/g2/moe_trellis_bench.py"
  }
  export -f versions kv h2d heads12 moe
  export MODE TOOLS
  step versions 60
  for s in $STEPS; do
    case $s in
      kv) step kv 540 ;;
      h2d) step h2d 240 ;;
      heads12) step heads12 480 ;;
      moe) step moe 900 ;;
      *) echo "unknown step $s"; RC[$s]=2; ORDER+=("$s") ;;
    esac
  done
  echo; echo "########## summary ($MODE)"
  bad=0
  for name in "${ORDER[@]}"; do
    printf '  %-9s exit %s\n' "$name" "${RC[$name]}"
  done | tee /out/SUMMARY.txt
  for name in "${ORDER[@]}"; do [[ "${RC[$name]}" == 0 ]] || bad=1; done
  [[ "$MODE" == gpu ]] && echo "  card memory in use at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" | tee -a /out/SUMMARY.txt
  exit $bad
fi

OUT=${OUT:?OUT=<new directory for the logs>}
TRELLIS_KV=${TRELLIS_KV:?TRELLIS_KV=<checkout of github.com/kacper-daftcode/trellis-kv>}
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
STEPS=${STEPS:-kv h2d heads12 moe}
BUDGET_S=${BUDGET_S:-1800}
NAME=${NAME:-k31-g2}
DOCKER=${DOCKER:-docker}
NOGPU=${NOGPU:-0}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
log() { echo "[card_session $(date -u +%T)Z] $*"; }

missing=0
[[ -f "$TRELLIS_KV/trellis_kv/reference.py" ]] || { log "PREREQUISITE: $TRELLIS_KV is not a checkout of trellis-kv"; missing=1; }
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { log "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
[[ ! -e "$OUT" ]] || { log "PREREQUISITE: $OUT exists (give a fresh directory)"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then log "PREREQUISITE: a container named $NAME exists"; missing=1; fi
if [[ "$NOGPU" == 1 ]]; then
  MODE=nogpu
  DEVICES=(--runtime runc)
else
  MODE=gpu
  GPU=${GPU:?GPU=<UUID or index of the one card>}
  DEVICES=(--gpus "\"device=$GPU\"" --ulimit memlock=-1:-1)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | tr -d ' ' || true)
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$GPU" 2>/dev/null | wc -l || true)
  [[ -n "$used" ]] || { log "PREREQUISITE: nvidia-smi does not know GPU $GPU"; missing=1; }
  [[ -z "$used" || ( "$used" -le 64 && "$apps" -eq 0 ) ]] || { log "PREREQUISITE: GPU $GPU is in use (${used} MiB, $apps processes)"; missing=1; }
  free_gib=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  [[ "$free_gib" -ge 32 ]] || { log "PREREQUISITE: ${free_gib} GiB of host memory available, 32 needed"; missing=1; }
fi
CMD=($DOCKER run --rm --name "$NAME" --network none "${DEVICES[@]}" ${CPUS:+--cpuset-cpus "$CPUS"}
  -v "$REPO:/repo:ro" -v "$TRELLIS_KV:/tkv:ro" -v "$OUT:/out" --entrypoint bash "$IMAGE"
  /repo/tools/k31_sm120/g2/card_session.sh --inside "$MODE" "$STEPS")
log "mode $MODE, steps: $STEPS, image $IMAGE, budget ${BUDGET_S}s${GPU:+, GPU $GPU}${CPUS:+, cpus $CPUS}"
echo "+ ${CMD[*]}"
[[ $missing == 0 ]] || { log "prerequisites missing: nothing started"; exit 2; }
if [[ "${DRY:-0}" == 1 ]]; then log "prerequisites met; DRY=1: nothing started"; exit 0; fi

mkdir "$OUT"   # fails if it exists: a second start of the same session stops here
echo "+ ${CMD[*]}" > "$OUT/docker-run.txt"
set +e
timeout --signal=TERM --kill-after=30 "$BUDGET_S" "${CMD[@]}" > "$OUT/session.log" 2>&1
rc=$?
set -e
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then $DOCKER rm -f "$NAME" >/dev/null 2>&1 || true; log "removed the container left behind"; fi
[[ "$MODE" == nogpu ]] || log "GPU $GPU memory in use now: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$GPU" | tr -d '\n')"
log "exit $rc; summary:"
cat "$OUT/SUMMARY.txt" 2>/dev/null || log "no summary (see $OUT/session.log)"
exit $rc
