#!/usr/bin/env bash
# What of the Kimi-K3.1-Pro kit can be checked inside the serving image WITHOUT a GPU, in one throw-away container
# that sees no card (the runc runtime, no network). Meant to pass before any GPU time is asked for:
#
#   versions            the toolchain and packages of the image; the model's architecture in vLLM's registry
#   patcher-check       the hybrid patcher's anchors against the image's vLLM and FlashInfer files
#   image-as-it-is      b12x's own launchers for vLLM's plans with only the compact patch applied. Expected to fail
#                       where FlashInfer cannot build its dynamic SiTU kernel (../b12x_compact_situ/
#                       patch_flashinfer_b12x_situ_dynamic.py); reported, not counted
#   patcher-install     the hybrid's patcher for real: both FlashInfer patches, the runtime, the host libraries and
#                       the torch extension built with the image's compilers, the vLLM patches; the patched modules
#                       import
#   vllm-load           ../cpu_tier/test_vllm_load_host.py: the hybrid's load-time path through vLLM's patched
#                       methods and b12x's own weight preparation; promotions and the prefill's scratch pool
#                       against what b12x prepares, byte for byte, both rank slices
#   offline-compile     ../b12x_compact_situ/compile_offline.py --dynamic for both rank slices: the hybrid's kernels
#                       and b12x's planned path compile for sm_120, the table probe computes the activation kernel's
#                       expressions (PTX)
#   layout-probe        ../cpu_tier/b12x_layout_probe.py on host tensors, both rank slices: the layout tables are
#                       what b12x prepares, and the extension's repack kernels, built for the host, reproduce it
#   reference           ../b12x_compact_situ/compare_b12x_reference.py: the CPU kernel against b12x's float oracle
#                       (also on STORE_FILE's records, if given)
#   ext-on-host         ../cpu_tier/test_cuda_host_emu.py: the extension's source built for the host (the kernels'
#                       logic without CUDA) refuses the calls the GPU build refuses, both rank slices
#   tier-on-host        ../cpu_tier/test_cpu_tier.py --device cpu: publish and wait + inject, built for the host,
#                       with the real dispatcher against the kernel's scalar reference; fail-closed
#   runtime-host        ../cpu_tier/test_runtime_host.py: the runtime's Python on the real CpuTier and the
#                       extension's kernels built for the host, with stand-ins for b12x's kernels
#   runtime-host-python the same with Python stand-ins for the extension's kernels too (their own checks)
#   capture             ../cpu_tier/test_capture.py: the calibration capture's sums, kept rows and routes on made-up
#                       calls; then the first case of runtime-host-python once more with the capture switched on -
#                       the capture inside the runtime's real prefill calls leaves consistent files and no error
#
# No GPU kernel is launched: this shows that the kit installs, compiles and is consistent with b12x in this image,
# and that the logic of the extension's kernels holds when they are compiled for the host - not what any of it
# computes on a card. vLLM's serve arguments cannot be checked this way (its argument parser needs the CUDA driver).
#
#   OUT=<directory for logs> [IMAGE=vllm/vllm-openai:nightly] [CPU0=<first of 16 idle cores>, default 0]
#   [MODEL_DIR=<a model directory, for the registry check>] [STORE_FILE=<a store file of rank 0, TP8>]
#   [TIER_ARCH=znver4] [NAME=k31-preflight] [BUDGET_S=2400] [DOCKER=docker] [DRY=1] tools/k31_sm120/g1/preflight_no_gpu.sh
#
# Never pulls an image; the container is removed on exit and killed after BUDGET_S seconds; the checkout is mounted
# read-only and the image is not changed (the patches are applied inside the container). Takes about a quarter of
# an hour on 16 cores. Exit: 0 = every counted step passed; 1 = a step failed (the summary names it); 2 = a
# prerequisite is missing; 124 = the budget ran out.
set -euo pipefail
TOOLS=/repo/tools/k31_sm120

if [[ "${1:-}" == "--inside" ]]; then
  set +e
  CPU0=$2; OWNER=$3; ARCH=$4
  declare -A RC
  ORDER=()
  step() { local name=$1; shift; echo; echo "########## $name"; "$@"; RC[$name]=$?; ORDER+=("$name"); echo "[$name] exit ${RC[$name]}"; }
  versions() {
    nvcc --version | tail -n 2; g++ --version | head -n 1
    python3 - <<'PY'
import importlib.metadata as md, json, os
for d in ("vllm", "flashinfer-python", "nvidia-cutlass-dsl", "torch", "triton", "cuda-bindings"):
    try:
        print(f"  {d} {md.version(d)}")
    except md.PackageNotFoundError:
        print(f"  {d}: not installed")
if os.path.exists("/model/config.json"):
    from vllm.model_executor.models.registry import ModelRegistry
    arch = json.load(open("/model/config.json")).get("architectures", ["?"])[0]
    known = arch in ModelRegistry.get_supported_archs()
    print(f"  the model's architecture {arch!r} is in vLLM's registry: {known}")
    raise SystemExit(0 if known else 1)
PY
  }
  imports() {
    python3 - <<'PY'
import importlib, inspect
for m in ("vllm.model_executor.layers.quantization.mxfp4", "vllm.model_executor.layers.fused_moe.b12x", "vllm.v1.worker.gpu.model_runner"):
    src = inspect.getsource(importlib.import_module(m))
    print(f"  {m}: imports, {src.count('moet-k31') + src.count('vllm-moet')} hybrid markers")
import vllm_moet_k31_cpu_tier as runtime
import b12x.moe._shared.kernels.situ as situ
import b12x.moe._shared.kernels.w4a8_compact_micro as micro
ok = ("activation" in inspect.signature(micro.launch_w4a8_compact_micro).parameters
      and "w4a8_n64_repacked" in inspect.signature(situ.MoEDynamicKernelSitu.__init__).parameters)
print(f"  runtime: {runtime.__file__}; both FlashInfer patches in place: {ok}")
raise SystemExit(0 if ok else 1)
PY
  }
  step versions versions
  step patcher-check python3 -B $TOOLS/cpu_tier/patch_vllm_k31_cpu_tier.py --check
  python3 -B $TOOLS/b12x_compact_situ/patch_flashinfer_b12x_compact_situ.py > /dev/null
  step image-as-it-is python3 -B $TOOLS/b12x_compact_situ/compile_offline.py --out /out/offline-as-it-is --tokens 8 --experts 32 \
    --dynamic --dynamic-tokens 1,8,4096 --no-ptx-check
  step patcher-install python3 -B $TOOLS/cpu_tier/patch_vllm_k31_cpu_tier.py --arch "$ARCH"
  step imports imports
  step offline-compile python3 -B $TOOLS/b12x_compact_situ/compile_offline.py --out /out/offline-tp8 --tokens 1,2,4,8 \
    --experts 24,32,280 --dynamic --dynamic-tokens 1,2,4,8,24,128,4096
  step offline-compile-tp4 python3 -B $TOOLS/b12x_compact_situ/compile_offline.py --out /out/offline-tp4 --tp 4 --dynamic
  export K31_CPU_TIER_LIB_TP8=/opt/vllm-moet/k31/cpu_tier/libcpu_tier_k31_tp8.so
  export K31_CPU_TIER_LIB_TP4=/opt/vllm-moet/k31/cpu_tier/libcpu_tier_k31_tp4.so
  PINS="--main-cpu $CPU0 --dispatcher-cpu $((CPU0 + 1))"
  step layout-probe python3 -B $TOOLS/cpu_tier/b12x_layout_probe.py --out /out/layout --device cpu
  step layout-probe-tp4 python3 -B $TOOLS/cpu_tier/b12x_layout_probe.py --out /out/layout-tp4 --tp 4 --device cpu
  step reference python3 -B $TOOLS/b12x_compact_situ/compare_b12x_reference.py
  [[ -f /store.bin ]] && step reference-store python3 -B $TOOLS/b12x_compact_situ/compare_b12x_reference.py --store-file /store.bin --experts 32
  for tp in 8 4; do
    name=vllm-load$([[ $tp == 8 ]] || echo "-tp$tp")
    step "$name" bash -c "python3 -B $TOOLS/cpu_tier/test_vllm_load_host.py --scratch /out/vllm-load --tp $tp $PINS \
      --cpus $((CPU0 + 2))-$((CPU0 + 9)) 2>&1 | grep -v '^\[moet-k31-cpu-tier\]'; exit \${PIPESTATUS[0]}"
    rm -rf /out/vllm-load
  done
  step ext-on-host python3 -B $TOOLS/cpu_tier/test_cuda_host_emu.py
  step ext-on-host-tp4 python3 -B $TOOLS/cpu_tier/test_cuda_host_emu.py --tp 4
  step tier-on-host python3 -B $TOOLS/cpu_tier/test_cpu_tier.py --device cpu --layers 3 --steps 20 $PINS \
    --cpus $((CPU0 + 2))-$((CPU0 + 15))
  step tier-on-host-8tok python3 -B $TOOLS/cpu_tier/test_cpu_tier.py --device cpu --layers 2 --steps 10 --tokens 8 $PINS \
    --cpus $((CPU0 + 2))-$((CPU0 + 15))
  step tier-on-host-tp4 python3 -B $TOOLS/cpu_tier/test_cpu_tier.py --device cpu --tp 4 --layers 2 --steps 10 --tokens 2 $PINS \
    --cpus $((CPU0 + 2))-$((CPU0 + 15))
  for ext in host python; do
    name=runtime-host$([[ $ext == host ]] || echo "-$ext")
    step "$name" bash -c "python3 -B $TOOLS/cpu_tier/test_runtime_host.py --scratch /out/runtime-host --ext $ext $PINS \
      --cpus $((CPU0 + 2))-$((CPU0 + 9)) 2>&1 | grep -v '^\[moet-k31-cpu-tier\]'; exit \${PIPESTATUS[0]}"
    rm -rf /out/runtime-host
  done
  capture() {
    python3 -B $TOOLS/cpu_tier/test_capture.py 2>&1 | grep -v '^\[moet-k31-cpu-tier\]'
    [[ ${PIPESTATUS[0]} == 0 ]] || return 1
    rm -rf /out/capture; mkdir -p /out/capture; touch /out/capture/begin
    VLLM_MOET_K31_CPU_TIER_CAPTURE_DIR=/out/capture VLLM_MOET_K31_CPU_TIER_CAPTURE_TOKENS=1 \
      VLLM_MOET_K31_CPU_TIER_CAPTURE_STRIDE=3 VLLM_MOET_K31_CPU_TIER_CAPTURE_ROWS=64 \
      python3 -B $TOOLS/cpu_tier/test_runtime_host.py --scratch /out/runtime-host --ext python --cases dummy $PINS \
      --cpus $((CPU0 + 2))-$((CPU0 + 9)) 2>&1 | grep -v '^\[moet-k31-cpu-tier\]' | tail -n 3
    local rc=${PIPESTATUS[0]}
    rm -rf /out/runtime-host
    [[ $rc == 0 ]] || return 1
    python3 -B $TOOLS/cpu_tier/test_capture.py --check-dir /out/capture
  }
  step capture capture
  echo; echo "########## summary"
  bad=0
  for name in "${ORDER[@]}"; do
    if [[ $name == image-as-it-is ]]; then
      printf "%-22s %s\n" "$name" "$([[ ${RC[$name]} == 0 ]] && echo "builds its dynamic SiTU launchers" || echo "cannot build its dynamic SiTU launchers (not counted)")"
    else
      printf "%-22s %s\n" "$name" "$([[ ${RC[$name]} == 0 ]] && echo ok || echo "FAILED (exit ${RC[$name]})")"
      [[ ${RC[$name]} == 0 ]] || bad=1
    fi
  done
  rm -rf /out/runtime-host
  chown -R "$OWNER" /out 2>/dev/null
  exit $bad
fi

: "${OUT:?OUT (a directory for the logs) is required}"
IMAGE=${IMAGE:-vllm/vllm-openai:nightly}
CPU0=${CPU0:-0}
MODEL_DIR=${MODEL_DIR:-}
STORE_FILE=${STORE_FILE:-}
TIER_ARCH=${TIER_ARCH:-znver4}
NAME=${NAME:-k31-preflight}
BUDGET_S=${BUDGET_S:-2400}
DOCKER=${DOCKER:-docker}
DRY=${DRY:-0}
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
MOUNTS=(-v "$REPO:/repo:ro" -v "$OUT:/out")
[[ -n "$MODEL_DIR" ]] && MOUNTS+=(-v "$MODEL_DIR:/model:ro")
[[ -n "$STORE_FILE" ]] && MOUNTS+=(-v "$STORE_FILE:/store.bin:ro")
# the runc runtime shows the container no GPU; the seccomp profile lets the store's NVMe tail use io_uring
# shellcheck disable=SC2206
CMD=($DOCKER run --rm --runtime runc --network none --name "$NAME" --cpuset-cpus "$CPU0-$((CPU0 + 15))"
  --security-opt "seccomp=$REPO/docker/sm120/seccomp-io_uring.json" "${MOUNTS[@]}" --entrypoint bash "$IMAGE"
  $TOOLS/g1/preflight_no_gpu.sh --inside "$CPU0" "$(id -u):$(id -g)" "$TIER_ARCH")
mkdir -p "$OUT"
echo "+ ${CMD[*]}" > "$OUT/docker-run.txt"
echo "one container ($NAME) of $IMAGE without a GPU on cores $CPU0-$((CPU0 + 15)), budget ${BUDGET_S}s, log $OUT/preflight.log"
missing=0
$DOCKER image inspect "$IMAGE" >/dev/null 2>&1 || { echo "PREREQUISITE: image $IMAGE is not on this host (this script does not pull)"; missing=1; }
if $DOCKER ps -a --format '{{.Names}}' | grep -qx "$NAME"; then echo "PREREQUISITE: a container named $NAME exists"; missing=1; fi
if [[ -e "$OUT/preflight.log" ]]; then echo "PREREQUISITE: $OUT holds an earlier run (give a fresh directory)"; missing=1; fi
if [[ "$DRY" == 1 ]]; then echo "DRY=1: nothing started (prerequisites $([[ $missing == 0 ]] && echo met || echo MISSING))"; exit $(( missing * 2 )); fi
[[ $missing == 0 ]] || exit 2
trap '$DOCKER rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
rc=0
timeout --signal=TERM --kill-after=20 "$BUDGET_S" "${CMD[@]}" > "$OUT/preflight.log" 2>&1 || rc=$?
sed -n '/^########## summary/,$p' "$OUT/preflight.log"
echo "container exit $rc (0 every counted step passed; 1 a step failed; 124 budget); full log: $OUT/preflight.log"
exit "$rc"
