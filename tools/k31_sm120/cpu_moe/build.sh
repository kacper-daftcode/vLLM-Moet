#!/usr/bin/env bash
# Build the Kimi-K3.1-Pro CPU expert kernel for both slice geometries from one source:
# libcpu_moe_k31_tp8.so (384 intermediate rows per rank) and libcpu_moe_k31_tp4.so (768).
# AVX-512 BW/VBMI/VNNI/BF16; ARCH = the -march of the serving host's CPU (znver5 | znver4 | sapphirerapids).
set -euo pipefail
cd "$(dirname "$0")"
ARCH=${ARCH:-znver5}
CXX=${CXX:-g++}
FLAGS="-O3 -std=c++17 -march=$ARCH -mavx512f -mavx512bw -mavx512vbmi -mavx512vnni -mavx512bf16 -fno-trapping-math \
  -ffp-contract=off -fPIC -shared -pthread -Wall -Wextra -Wno-unused-parameter"
$CXX $FLAGS -DMOE_INTER_R=384 -o libcpu_moe_k31_tp8.so cpu_moe_k31.cpp
$CXX $FLAGS -DMOE_INTER_R=768 -o libcpu_moe_k31_tp4.so cpu_moe_k31.cpp
echo "built $(pwd)/libcpu_moe_k31_tp8.so and libcpu_moe_k31_tp4.so ($ARCH)"
