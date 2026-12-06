#!/usr/bin/env bash
# Build libcpu_tier_k31_tp<TP>.so = the host dispatcher (cpu_tier.cpp) + the Kimi-K3.1-Pro expert kernel
# (../cpu_moe/cpu_moe_k31.cpp) for one slice geometry: TP=8 (384 intermediate rows per rank, the default) or TP=4 (768).
# ARCH = the -march of the serving host's CPU (znver5 | znver4 | sapphirerapids). The io_uring wrapper of the store
# tail is the DeepSeek-V4.1 hybrid's header (tools/dsv41_5090/engram_v2/uring.h).
set -euo pipefail
cd "$(dirname "$0")"
ARCH=${ARCH:-znver5}
CXX=${CXX:-g++}
TP=${TP:-8}
case "$TP" in
  8) INTER_R=384 ;;
  4) INTER_R=768 ;;
  *) echo "TP must be 8 or 4, got $TP" >&2; exit 2 ;;
esac
OUT=${OUT:-libcpu_tier_k31_tp$TP.so}
KERNEL_SRC=${KERNEL_SRC:-../cpu_moe/cpu_moe_k31.cpp}
URING_DIR=${URING_DIR:-../../dsv41_5090/engram_v2}
$CXX -O3 -std=c++17 -march=$ARCH -mavx512f -mavx512bw -mavx512vbmi -mavx512vnni -mavx512bf16 -fno-trapping-math \
  -ffp-contract=off -fPIC -shared -pthread -Wall -Wextra -Wno-unused-parameter -DMOE_INTER_R=$INTER_R \
  ${CPU_TIER_MAX_TOKENS:+-DCPU_TIER_MAX_TOKENS=$CPU_TIER_MAX_TOKENS} -I. -I"$URING_DIR" \
  -o "$OUT" cpu_tier.cpp "$KERNEL_SRC"
echo "built $OUT (TP$TP, $ARCH)"
