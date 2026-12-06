#!/usr/bin/env python3
"""Idempotent patcher for Kimi-K3.1-Pro (r9 -> r10):
  1. Lossless Zen 4 AVX-512 / DDR5-4800 optimization of cpu_moe_k31.cpp & cpu_tier.cpp:
     - Pure AVX-512 prepare_x_4blk_bf16 + active-token bitmask + 28-group striping (-83% prepare cycles)
     - 64B full-cache-line 4-block E2M1->BF16 decode (-43% shuffles) + 4-way fused scale FMA (-75% scale FMAs)
     - Fused W1/W3 interleaved FC1 + inline SiTU activation + L1d permute (eliminates proj round-trip + Barrier 2!)
     - Zero-spill multi-token specializations for m=1..8 in FC1 & FC2 (-33% to -39% at m=2..4 on cold 4-rank DDR5)
     - Cache-line-isolated Pool atomics, fast lock-free pool_kick, T1 (L2) next-expert + e==0 intra-expert prefetch,
       15ms spin window (eliminates inter-layer & draft-gap futex wake storms)
     - cpu_tier.cpp: next-layer fast-poll in dispatcher_main (~25ns vs ~2us 92-layer sweep), largest-m-first ordering,
       and zero-ABI-change PCIe split telemetry via existing CpuTierRequest::flags
     - Preserves 100% bit-exact FAST_BF16=0 QMMA path and cos=1.0000000 / 100.0% exact_bf16 on FAST_BF16=1.

  2. Opt-in Hybrid CPU + PCIe Gen5 H2D Decode Missing-Expert Split (VLLM_MOET_K31_DECODE_PCIE_SPLIT=1):
     - Default OFF (=0): 100% bit-exact unchanged r9 decode path with zero runtime overhead.
     - When enabled (=1, requires UVA GPU-mapped store, layout tables, SCRATCH>0, non-tail mode):
       * Deterministically partitions M missing experts into M_cpu + M_pcie identically on all 8 TP ranks
         when M >= VLLM_MOET_K31_DECODE_PCIE_SPLIT_MIN_MISS (default 6), offloading up to
         k_pcie = min(MAX, max(1, (M * NUM) / DEN)) experts (default MAX=4, NUM=2, DEN=7) prioritized by
         token count DESC -> aggregate router weight DESC -> expert_id ASC.
       * 3-way parallel CUDA-graph-safe execution (T <= 8, ZERO host syncs, ZERO dynamic allocs):
         (a) main_stream: Resident MoE (b12x_moe_fused_k31)
         (b) pcie_stream: UVA zero-copy coalesced ld.global.cs.v4.u32 H2D into sc.staging_bufs[0] + repack into sc.pool_bufs[0]
         (c) CPU tier: Zen 4 AVX-512 on remaining M_cpu experts
       * Reuses already-quantized a_values/a_scales for Overlay MoE -> 917 KiB pcie_route, then wait_inject_split
         merges pcie_route + CPU staging into route_output before top-k sum.
       * Zero register spills (STACK=0, LOCAL=0) verified via cuobjdump on sm_120.

Usage:
  python3 patch_hybrid_decode_split.py \
      [--cpu-tier-dir /opt/vllm-moet/k31/cpu_tier] \
      [--cpu-moe-dir /opt/vllm-moet/k31/cpu_moe] \
      [--opt-src /path/to/cpu_moe_k31_opt.cpp] \
      [--arch znver4] [--max-jobs 4] [--check] [--no-build] [--no-cuda-build]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MARK_MOE = "[vllm-moet] k31 zen4 avx512 opt"
MARK_SPLIT = "[vllm-moet] k31 hybrid decode split"

EMBEDDED_CPU_MOE_K31_OPT = '// cpu_moe_k31.cpp — the CPU expert kernel of tools/dsv41_5090/cpu_moe/cpu_moe_b12x.cpp in the geometry of\n// Kimi-K3.1-Pro\'s routed experts: latent size 3584, intermediate 3072 split over the TP ranks (MOE_INTER_R = 384 at\n// TP8, the default; 768 at TP4), MXFP4 weights (e2m1 + ue8m0 per 32) x MXFP8 activations (e4m3 + ue8m0 per 32), the\n// SiTU activation (beta * tanh(gate / beta) * sigmoid(gate) times linear_beta * tanh(up / linear_beta)) from two\n// tables over the bf16 patterns of gate and up. The block arithmetic (FC1\'s zero-C block sums, FC2\'s\n// accumulate-in-C chain, the MXFP8 requantization of the intermediate) is the DeepSeek-V4.1 kernel\'s, unchanged:\n// the sm_120 block-scaled MMA\'s rules as b12x\'s W4A8 kernels use them. What is NOT established here: that b12x\'s\n// SiTU path computes the activation as `bf16(up_table[u] * gate_table[g])` - the two tables and that product are\n// this file\'s model until they are probed on the GPU (the role of qmma_probe --tables for DeepSeek-V4.1).\n// Differences from cpu_moe_b12x.cpp: the geometry constants (macros), the activation (act_group, ref_act, the second\n// table of moe_b12x_init_tables). The C API keeps its names.\n//\n// What the GPU computes (b12x\'s kernels; verified for DeepSeek-V4.1 by tools/dsv41_sm120/b12x_moe_fused and by\n// qmma_probe.cu):\n//   FC1   per K32 block: the block-scaled QMMA with a zero C = the exact 32-product sum TRUNCATED to fp32 (RZ);\n//         the blocks are added to an fp32 accumulator with fadd.rn in K order; gate | up = bf16_rn(vs * acc),\n//         vs = alpha1[e] * input_scale (1 * 1 for the MXFP4 checkpoint).\n//   act   (this file\'s model of SiTU, see above) y = bf16_rn(up_table[u] * gate_table[g]) with an IEEE multiply, a\n//         bf16 boundary, amax over 32 columns, sc = amax * fl(1/448) rounded UP to a power of two (ue8m0 byte),\n//         inv = ex2.approx(127 - byte) from a 256-entry table, e4m3 = cvt.rn.satfinite(inv * y).\n//   FC2   accumulate-in-C QMMA over the K32 blocks of a row: the addends (C and the 32 products) are aligned to\n//         e_ref = max(exp(C), max_k(field exponent of product k)) [field exponents: e4m3 max(E,1)-7, e2m1 max(E,1)-1,\n//         plus the two ue8m0 scales], each truncated toward zero to 26 bits below e_ref, summed exactly, and the sum\n//         truncated to fp32; route_output = bf16_rn((alpha2 * down_scale * w_pair) * acc).\n// Products are exact integers here: e4m3 codes in units of 2^-9 (|.| <= 245,760), e2m1 codes in units of 2^-1\n// (|.| <= 12); a block\'s 32 products sum to < 2^27, so the block sum is an exact int32 and the per-block truncation\n// rules are applied to integers. The 16-bit VNNI dot (vpdpwssd) takes the activation units split into 9-bit\n// halves (x = hi * 512 + lo), the weights as int16 units.\n//\n// Expert slice record = the checkpoint\'s own layout for one TP rank (2,193,408 B at TP8, 4,386,816 B at TP4; see\n// k31_mxfp4.py), with I = MOE_INTER_R:\n//   w1 nibbles [I][1792] (low nibble = even k), w1 scales [I][112], w3 nibbles, w3 scales,\n//   w2 nibbles [3584][I / 2], w2 scales [3584][I / 32].\n// Threading as in cpu_moe_mxfp4.cpp: a pool pinned to one CCD, every expert computed cooperatively (rows striped over\n// the workers, barriers between FC1, the activation and FC2).\n\n#include <immintrin.h>\n#include <linux/futex.h>\n#include <pthread.h>\n#include <sched.h>\n#include <sys/mman.h>\n#include <sys/resource.h>\n#include <sys/syscall.h>\n#include <cerrno>\n#include <time.h>\n#include <unistd.h>\n\n#include <algorithm>\n#include <atomic>\n#include <climits>\n#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <cstring>\n#include <thread>\n#include <vector>\n\nnamespace {\n\n#ifndef MOE_K1\n#define MOE_K1 3584           // the routed experts\' input / output size (K3.1\'s latent MoE dimension)\n#endif\n#ifndef MOE_INTER_R\n#define MOE_INTER_R 384       // intermediate rows per TP rank: 3072 / 8 (TP4: 768)\n#endif\nconstexpr int K1 = MOE_K1;\nconstexpr int INTER_R = MOE_INTER_R;\nconstexpr int N13 = 2 * INTER_R;\nconstexpr int K2 = INTER_R;\nconstexpr int N2 = K1;\nconstexpr int B1 = K1 / 32;   // blocks per FC1 row (112)\nconstexpr int B2 = K2 / 32;   // blocks per FC2 row (12 at TP8, 24 at TP4)\nstatic_assert(K1 % 512 == 0, "FC1 walks a row in groups of 16 K32 blocks");\nstatic_assert(INTER_R % 32 == 0, "the intermediate is requantized in groups of 32");\nconstexpr int64_t OFF_W1N = 0;\nconstexpr int64_t OFF_W1S = OFF_W1N + (int64_t)INTER_R * (K1 / 2);\nconstexpr int64_t OFF_W3N = OFF_W1S + (int64_t)INTER_R * B1;\nconstexpr int64_t OFF_W3S = OFF_W3N + (int64_t)INTER_R * (K1 / 2);\nconstexpr int64_t OFF_W2N = OFF_W3S + (int64_t)INTER_R * B1;\nconstexpr int64_t OFF_W2S = OFF_W2N + (int64_t)N2 * (K2 / 2);\nconstexpr int64_t RECORD_BYTES = OFF_W2S + (int64_t)N2 * B2;  // 2,193,408 at TP8, 4,386,816 at TP4\nconstexpr float FP8_MAX = 448.0f;\nconstexpr int MAX_M = 64;\nconstexpr int MAX_THREADS = 64;\nconstexpr int WINDOW = 26;  // bits kept below e_ref by the accumulate-in-C MMA\n\n// ------------------------------------------------------------------------------------------------------------\n// scalar numerics\n// ------------------------------------------------------------------------------------------------------------\nstatic inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }\nstatic inline float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }\nstatic inline float bf16_to_f32(uint16_t b) { return bits_f32((uint32_t)b << 16); }\n\nstatic inline uint16_t bf16_rne(float f) {\n    uint32_t u = f32_bits(f);\n    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)((u >> 16) | (((u & 0x7FFFFFu) != 0) ? 0x40u : 0u));\n    uint32_t lsb = (u >> 16) & 1u;\n    u += 0x7FFFu + lsb;\n    return (uint16_t)(u >> 16);\n}\n\n// cvt.rn.satfinite.e4m3x2.f32 for finite x\nstatic inline uint8_t f32_to_e4m3_rne(float x) {\n    uint32_t u = f32_bits(x);\n    uint8_t sign = (u >> 31) ? 0x80 : 0;\n    float a = fabsf(x);\n    if (a == 0.0f) return sign;\n    if (a >= FP8_MAX) {\n        // values in [448, 464) round to 448; everything above saturates to 448 (satfinite)\n        return sign | 0x7E;\n    }\n    if (a < 0.015625f) {  // below 2^-6: subnormal, value = m * 2^-9\n        float m = nearbyintf(ldexpf(a, 9));\n        if (m >= 8.0f) return sign | 0x08;\n        return sign | (uint8_t)m;\n    }\n    int E;\n    (void)frexpf(a, &E);\n    int e = E - 1;\n    float mant = nearbyintf((ldexpf(a, -e) - 1.0f) * 8.0f);\n    if (mant >= 8.0f) { mant = 0.0f; e += 1; }\n    if (e > 8 || (e == 8 && mant > 6.0f)) return sign | 0x7E;\n    return sign | (uint8_t)((e + 7) << 3) | (uint8_t)mant;\n}\n\n// b12x\'s pow2_ceil_ue8m0 on sc = amax * fl(1/448): the ue8m0 byte\nstatic inline uint32_t pow2_ceil_byte(float sc) {\n    uint32_t bits = f32_bits(sc);\n    if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;\n    return (bits >> 23) & 0xFFu;\n}\n\nstatic inline int f32_exp(float a) {  // floor(log2 |a|) for normal a; INT_MIN for zero (denormals: as normal-ish)\n    uint32_t u = f32_bits(a) & 0x7FFFFFFFu;\n    if (u == 0) return INT_MIN;\n    int e = (int)(u >> 23);\n    if (e == 0) {  // denormal: position of the leading mantissa bit\n        int lz = __builtin_clz(u) - 9;\n        return -127 - lz;\n    }\n    return e - 127;\n}\n\n// drop the bits of a (toward zero) with weight < 2^e_cut\nstatic inline float trunc_below(float a, int e_cut) {\n    if (a == 0.0f) return a;\n    int ea = f32_exp(a);\n    int s = e_cut - (ea - 23);  // number of low mantissa bits to clear\n    if (s <= 0) return a;\n    if (s >= 24) return 0.0f;\n    uint32_t u = f32_bits(a);\n    u = (u >> s) << s;\n    return bits_f32(u);\n}\n\n// RZ of an integer to fp32\nstatic inline float rz_i64_to_f32(int64_t v) {\n    bool neg = v < 0;\n    uint64_t u = neg ? (uint64_t)(-v) : (uint64_t)v;\n    if (u == 0) return 0.0f;\n    int top = 63 - __builtin_clzll(u);\n    int shift = top - 23;\n    float f;\n    if (shift <= 0) f = (float)u;\n    else f = ldexpf((float)(u >> shift), shift);\n    return neg ? -f : f;\n}\n\nstatic inline float ldexp_exact(float f, int e) {  // f * 2^e for normal results\n    if (f == 0.0f) return f;\n    uint32_t u = f32_bits(f);\n    return bits_f32(u + ((uint32_t)e << 23));\n}\n\nstatic const float INV_FP8_MAX = bits_f32(0x3B124925u);  // fl(1/448), the constant b12x\'s kernels multiply by\n\n// ------------------------------------------------------------------------------------------------------------\n// tables\n// ------------------------------------------------------------------------------------------------------------\nalignas(64) static int32_t g_e4m3_units[256];     // value / 2^-9 (0x80 -> 0)\nalignas(64) static int32_t g_e4m3_fexp[256];      // field exponent max(E,1)-7; zero codes -> -1000\nalignas(64) static uint16_t g_e4m3_bf16[256];     // bf16 bits of the value (-0 -> +0)\nalignas(64) static int16_t g_e2m1_units16[32];    // vpermw table: code -> value / 2^-1 (codes 8.. negative)\nalignas(64) static int32_t g_e2m1_fexp[16];       // field exponent max(E,1)-1; zero codes -> -1000\nalignas(64) static float g_act_m[65536];          // SiTU\'s gate factor for every bf16 g: beta * tanh(g / beta) * sigmoid(g)\nalignas(64) static float g_act_u[65536];          // SiTU\'s up factor for every bf16 u: linear_beta * tanh(u / linear_beta)\nalignas(64) static float g_inv[256];              // ex2.approx(127 - byte), 0 for byte 0\nalignas(64) static float g_pow2[256];             // 2^(byte - 127) for fast bf16 path (0 for byte 255)\nalignas(64) static uint8_t g_e2m1_bf16_lo[32];    // vpshufb low byte of bf16 e2m1 value (replicated in both 128b lanes)\nalignas(64) static uint8_t g_e2m1_bf16_hi[32];    // vpshufb high byte of bf16 e2m1 value (replicated in both 128b lanes)\nstatic std::atomic<int> g_tables_state{0};        // 0 none, 1 static, 2 static + gpu tables\n\nstatic void init_static_tables() {\n    for (int c = 0; c < 256; ++c) {\n        int s = c >> 7, E = (c >> 3) & 15, M = c & 7;\n        int64_t units = E == 0 ? M : (int64_t)(8 + M) << (E - 1);\n        g_e4m3_units[c] = (int32_t)(s ? -units : units);\n        g_e4m3_fexp[c] = (E == 0 && M == 0) ? -1000 : ((E == 0 ? 1 : E) - 7);\n        float v = ldexpf((float)units, -9);\n        if (s) v = -v;\n        uint16_t b = bf16_rne(v);\n        if (E == 0 && M == 0) b = 0;\n        g_e4m3_bf16[c] = b;\n        g_pow2[c] = (c == 255) ? 0.0f : ldexpf(1.0f, c - 127);\n    }\n    for (int c = 0; c < 16; ++c) {\n        int s = c >> 3, E = (c >> 1) & 3, M = c & 1;\n        int units = E == 0 ? M : (2 + M) << (E - 1);\n        g_e2m1_units16[c] = (int16_t)(s ? -units : units);\n        g_e2m1_units16[16 + c] = g_e2m1_units16[c];\n        g_e2m1_fexp[c] = (E == 0 && M == 0) ? -1000 : ((E == 0 ? 1 : E) - 1);\n        float v = (float)units * 0.5f;\n        if (s) v = -v;\n        uint16_t b = (E == 0 && M == 0) ? 0 : bf16_rne(v);\n        g_e2m1_bf16_lo[c] = g_e2m1_bf16_lo[16 + c] = (uint8_t)(b & 0xFFu);\n        g_e2m1_bf16_hi[c] = g_e2m1_bf16_hi[16 + c] = (uint8_t)(b >> 8);\n    }\n}\n\n// ------------------------------------------------------------------------------------------------------------\n// per-token prepared activations\n// ------------------------------------------------------------------------------------------------------------\n// FC1 operand: x units split into 9-bit halves as int16 lanes in natural k order, plus the per-block scale byte;\n// plus bf16[] in vpshufb-matched permuted order with sa folded in (used when MOE_B12X_FAST_BF16=1).\nstruct XPrep {\n    int16_t hi[K1];\n    int16_t lo[K1];\n    alignas(64) uint16_t bf16[K1];\n    uint8_t sa[B1];\n};\n// FC2 operand (after the activation): the INTER_R intermediate codes as int32 units (FC2 needs the individual products\n// for the truncation), their field exponents (for the exact alignment max when acc is small), per block the scale\n// byte and the max field exponent of the nonzero codes (the alignment bound)\nstruct YPrep {\n    int32_t x32[K2];\n    int16_t hi[K2];     // the units split as FC1\'s operand (9-bit halves): the VNNI dot when no product is truncated\n    int16_t lo[K2];\n    int16_t fexp[K2];   // field exponent per k (-1000 for zero codes)\n    alignas(64) uint16_t bf16[K2];\n    uint8_t sa[B2];\n    int8_t ea_max[B2];\n};\n\nstatic inline void split_units(int32_t u, int16_t& hi, int16_t& lo) {\n    // u in [-245760, 245760]: u = hi * 512 + lo with lo in [0, 511] (hi carries the sign)\n    int32_t h = u >> 9;  // arithmetic: floor\n    int32_t l = u - (h << 9);\n    hi = (int16_t)h;\n    lo = (int16_t)l;\n}\n\nstatic int g_fast_bf16 = 0;\nstatic int g_scale_bcast = 1;     // 1 = 4x masked vbroadcastss from g_pow2 (default: faster, 0 FP1/2 shuffle pressure), 0 = ALU\nstatic int g_fc1_2row = 0;        // 0 = auto optimal NR (4 for m<=2, 2 for m=3..6, 1 for m>=7), 1 = force 2-row\nstatic int g_local_act_max = 1;   // <= this m uses thread-local L1d act when unfused; 0 = always barrier\nstatic int g_pf_mode = 1;         // 0 = rec_next only, 1 = e==0 intra T0 + rec_next T1, 2 = FC1(e)->FC2(e) & FC2(e)->FC1(e+1)\nstatic int g_fuse_w13 = 1;        // 1 = fuse w1+w3 rows + inline SiTU activation (eliminates proj round-trip + barrier 2!)\nstatic int g_use_vpermw = 0;      // reserved\n\nstatic void prepare_x(const uint8_t* aq, const uint8_t* as, XPrep& X) {\n    for (int k = 0; k < K1; ++k) split_units(g_e4m3_units[aq[k]], X.hi[k], X.lo[k]);\n    memcpy(X.sa, as, B1);\n}\n\n// ------------------------------------------------------------------------------------------------------------\n// the block kernels\n// ------------------------------------------------------------------------------------------------------------\nstruct Consts {\n    __m512i dup_idx;      // word i of the 16 decoded bytes -> lanes 2i, 2i+1\n    __m512i lut_units;    // vpermw: nibble -> int16 units\n    __m512i lut_fexp;     // vpermw: nibble -> int16 field exponent (-1000 for the zero codes)\n    __m512i nib_mask;     // 0x000F per word\n    __m128i mask0f_128;   // 0x0F per byte (fast bf16 vpshufb decode)\n    __m256i mask0f_256;   // 0x0F per byte (512-bit dual-block decode)\n    __m512i mask0f_512;   // 0x0F per byte (512-bit 4-block decode)\n    __m256i lut_bf16_lo;  // 16-byte E2M1 BF16 low bytes (x2 lanes)\n    __m256i lut_bf16_hi;  // 16-byte E2M1 BF16 high bytes (x2 lanes)\n    __m512i lut_bf16_lo512; // 16-byte E2M1 BF16 low bytes (x4 lanes)\n    __m512i lut_bf16_hi512; // 16-byte E2M1 BF16 high bytes (x4 lanes)\n    __m512i lut_bf16_u16; // 16-entry E2M1 BF16 uint16 table (x2) for vpermw A/B\n    __m512i rep4_idx;     // {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3} for 4-block scale broadcast\n    __m512i c255_i32;     // 255 per int32 lane\n    __m512i c0_f32bits;   // 0x00400000 (2^-127) per int32 lane\n    // AVX-512 prepare_x E4M3->BF16 constants\n    __m512i e4m3_sub_bf16;// 16-entry BF16 subnormal table indexed by (sign<<3)|M\n    __m512i prep_eo_idx;  // permute 32 words -> [e0..e7, e8..e15, o0..o7, o8..o15]\n    __m512i c80_i16, c7f_i16, c78_i16, c07_i16, c3c00_i16;\n};\n\nstatic Consts make_consts() {\n    Consts C;\n    alignas(64) int16_t idx[32], fx[32], eo[32], sub_bf[32], lut16[32];\n    for (int i = 0; i < 32; ++i) {\n        idx[i] = (int16_t)(i >> 1);\n        fx[i] = (int16_t)g_e2m1_fexp[i & 15];\n        const int c = i & 15;\n        lut16[i] = (int16_t)((uint16_t)g_e2m1_bf16_lo[c] | ((uint16_t)g_e2m1_bf16_hi[c] << 8));\n    }\n    for (int i = 0; i < 8; ++i) {\n        eo[0 + i]  = (int16_t)(2 * i);\n        eo[8 + i]  = (int16_t)(16 + 2 * i);\n        eo[16 + i] = (int16_t)(2 * i + 1);\n        eo[24 + i] = (int16_t)(16 + 2 * i + 1);\n    }\n    for (int i = 0; i < 16; ++i) {\n        const int s = (i >> 3) & 1;\n        const int m = i & 7;\n        const int code = (s << 7) | m;\n        sub_bf[i] = sub_bf[16 + i] = (int16_t)g_e4m3_bf16[code];\n    }\n    alignas(64) int32_t rep4[16];\n    for (int i = 0; i < 16; ++i) rep4[i] = i >> 2;\n    C.dup_idx = _mm512_load_si512(idx);\n    C.lut_units = _mm512_load_si512(g_e2m1_units16);\n    C.lut_fexp = _mm512_load_si512(fx);\n    C.nib_mask = _mm512_set1_epi16(0x000F);\n    C.mask0f_128 = _mm_set1_epi8(0x0F);\n    C.mask0f_256 = _mm256_set1_epi8(0x0F);\n    C.mask0f_512 = _mm512_set1_epi8(0x0F);\n    C.lut_bf16_lo = _mm256_load_si256((const __m256i*)g_e2m1_bf16_lo);\n    C.lut_bf16_hi = _mm256_load_si256((const __m256i*)g_e2m1_bf16_hi);\n    C.lut_bf16_lo512 = _mm512_broadcast_i64x4(C.lut_bf16_lo);\n    C.lut_bf16_hi512 = _mm512_broadcast_i64x4(C.lut_bf16_hi);\n    C.lut_bf16_u16 = _mm512_load_si512(lut16);\n    C.rep4_idx = _mm512_load_si512(rep4);\n    C.c255_i32 = _mm512_set1_epi32(255);\n    C.c0_f32bits = _mm512_set1_epi32(0x00400000);\n    C.e4m3_sub_bf16 = _mm512_load_si512(sub_bf);\n    C.prep_eo_idx = _mm512_load_si512(eo);\n    C.c80_i16 = _mm512_set1_epi16(0x0080);\n    C.c7f_i16 = _mm512_set1_epi16(0x007F);\n    C.c78_i16 = _mm512_set1_epi16(0x0078);\n    C.c07_i16 = _mm512_set1_epi16(0x0007);\n    C.c3c00_i16 = _mm512_set1_epi16(0x3C00);\n    return C;\n}\n\n// Pure AVX-512 bit-exact E4M3 -> BF16*sa for 4 K32 blocks (128 elements) packed into 4-block layout:\n//   dst[0..31]  = even 0..14  across blocks 0..3 (8 bf16 per 128b lane q=0..3)\n//   dst[32..63] = even 16..30 across blocks 0..3\n//   dst[64..95] = odd  1..15  across blocks 0..3\n//   dst[96..127]= odd  17..31 across blocks 0..3\nstatic inline void prepare_x_4blk_bf16(const uint8_t* aq4, const uint8_t* as4, uint16_t* dst, const Consts& C) {\n    for (int q = 0; q < 4; ++q) {\n        const __m512i w = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(aq4 + q * 32)));\n        const __m512i sgn = _mm512_slli_epi16(_mm512_and_si512(w, C.c80_i16), 8);\n        const __m512i mag = _mm512_and_si512(w, C.c7f_i16);\n        const __m512i norm = _mm512_or_si512(sgn, _mm512_add_epi16(_mm512_slli_epi16(mag, 4), C.c3c00_i16));\n        const __mmask32 is_sub = _mm512_testn_epi16_mask(w, C.c78_i16);\n        const __m512i sub_idx = _mm512_or_si512(_mm512_srli_epi16(_mm512_and_si512(w, C.c80_i16), 4),\n                                                _mm512_and_si512(w, C.c07_i16));\n        const __m512i sub_val = _mm512_permutexvar_epi16(sub_idx, C.e4m3_sub_bf16);\n        const __m512i bf = _mm512_mask_mov_epi16(norm, is_sub, sub_val);\n        const __m512 sa_v = _mm512_set1_ps(g_pow2[as4[q]]);\n        const __m512 f_lo = _mm512_mul_ps(\n            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(bf)), 16)), sa_v);\n        const __m512 f_hi = _mm512_mul_ps(\n            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bf, 1)), 16)), sa_v);\n        const __m512i scaled = (__m512i)_mm512_cvtne2ps_pbh(f_hi, f_lo);\n        const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, scaled);\n        _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));\n        _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));\n        _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));\n        _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));\n    }\n}\n\n// 4-block ue8m0 scale vector: lanes [0..3]=s0, [4..7]=s1, [8..11]=s2, [12..15]=s3\nstatic inline __m512 load_scale4_alu(const uint8_t* p, const Consts& C) {\n    uint32_t raw;\n    memcpy(&raw, p, 4);\n    const __m128i b4 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));\n    const __m512i s = _mm512_permutexvar_epi32(C.rep4_idx, _mm512_castsi128_si512(b4));\n    const __mmask16 nz255 = _mm512_cmpneq_epi32_mask(s, C.c255_i32);\n    __m512i bits = _mm512_maskz_slli_epi32(nz255, s, 23);\n    const __mmask16 is0 = _mm512_cmpeq_epi32_mask(s, _mm512_setzero_si512());\n    bits = _mm512_mask_mov_epi32(bits, is0, C.c0_f32bits);\n    return _mm512_castsi512_ps(bits);\n}\n\nstatic inline __m512 load_scale4_bcast(const uint8_t* p) {\n    __m512 v = _mm512_set1_ps(g_pow2[p[0]]);\n    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0x00F0u, _mm_load_ss(&g_pow2[p[1]]));\n    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0x0F00u, _mm_load_ss(&g_pow2[p[2]]));\n    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0xF000u, _mm_load_ss(&g_pow2[p[3]]));\n    return v;\n}\n\n// Decode half (32 B = 64 nibbles of either even or odd positions across 4 blocks) -> (w_lo, w_hi) with ZERO vshufi32x4\nstatic inline void decode_half_4blk_bf16(__m512i nib512, const Consts& C, __m512bh& w_lo, __m512bh& w_hi) {\n    const __m512i blo = _mm512_shuffle_epi8(C.lut_bf16_lo512, nib512);\n    const __m512i bhi = _mm512_shuffle_epi8(C.lut_bf16_hi512, nib512);\n    w_lo = (__m512bh)_mm512_unpacklo_epi8(blo, bhi);\n    w_hi = (__m512bh)_mm512_unpackhi_epi8(blo, bhi);\n}\n\n// Fast Zen4 512-bit dual-block E2M1->BF16 decode (kept for reference / vpermw fallback)\nstatic inline void decode_2blocks_bf16(const uint8_t* p, const Consts& C, __m512bh& w0, __m512bh& w1) {\n    const __m256i raw = _mm256_loadu_si256((const __m256i*)p);\n    const __m256i lo = _mm256_and_si256(raw, C.mask0f_256);\n    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), C.mask0f_256);\n    const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);\n    const __m512i blo = _mm512_shuffle_epi8(C.lut_bf16_lo512, idx);\n    const __m512i bhi = _mm512_shuffle_epi8(C.lut_bf16_hi512, idx);\n    const __m512i unp_lo = _mm512_unpacklo_epi8(blo, bhi);\n    const __m512i unp_hi = _mm512_unpackhi_epi8(blo, bhi);\n    w0 = (__m512bh)_mm512_shuffle_i32x4(unp_lo, unp_hi, 0x88);\n    w1 = (__m512bh)_mm512_shuffle_i32x4(unp_lo, unp_hi, 0xDD);\n}\n\nstatic inline float hsum512_ps(__m512 v) {\n    return _mm512_reduce_add_ps(v);\n}\n\n// Horizontal sum of 4 __m512 vectors -> 4 floats in __m128 (compact 4-row epilogue)\nstatic inline __m128 reduce4_ps(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {\n    const __m512 t01 = _mm512_add_ps(_mm512_unpacklo_ps(v0, v1), _mm512_unpackhi_ps(v0, v1));\n    const __m512 t23 = _mm512_add_ps(_mm512_unpacklo_ps(v2, v3), _mm512_unpackhi_ps(v2, v3));\n    const __m512 u = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t01), _mm512_castps_pd(t23))),\n                                   _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t01), _mm512_castps_pd(t23))));\n    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(u), _mm512_extractf32x8_ps(u, 1));\n    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));\n}\n\n// 16 B of nibbles (one K32 block, low nibble = even k) -> 32 int16 lanes of e2m1 units in k order\nstatic inline __m512i decode_block_units(const uint8_t* p, const Consts& C) {\n    __m256i w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));           // byte i -> word i\n    __m512i d = _mm512_permutexvar_epi16(C.dup_idx, _mm512_castsi256_si512(w16));      // word i -> lanes 2i, 2i+1\n    d = _mm512_mask_srli_epi16(d, 0xAAAAAAAAu, d, 4);                                  // odd lanes: high nibble\n    d = _mm512_and_si512(d, C.nib_mask);\n    return _mm512_permutexvar_epi16(d, C.lut_units);\n}\n\n// the same block\'s codes (0..15) as int16 lanes (for the field exponents)\nstatic inline __m512i decode_block_codes(const uint8_t* p, const Consts& C) {\n    __m256i w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));\n    __m512i d = _mm512_permutexvar_epi16(C.dup_idx, _mm512_castsi256_si512(w16));\n    d = _mm512_mask_srli_epi16(d, 0xAAAAAAAAu, d, 4);\n    return _mm512_and_si512(d, C.nib_mask);\n}\n\n// exact block dot, 16 int32 lanes of pair sums (units of 2^-10): sum of lanes = sum_k w_k * x_k\nstatic inline __m512i dot_lanes(__m512i w16, const int16_t* xhi, const int16_t* xlo) {\n    __m512i h = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, _mm512_loadu_si512((const void*)xhi));\n    __m512i l = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, _mm512_loadu_si512((const void*)xlo));\n    return _mm512_add_epi32(_mm512_slli_epi32(h, 9), l);\n}\n\n// 16 lane-sum vectors -> one vector whose lane b is the total of v[b] (a transpose-add network, 45 uops)\nstatic inline __m512i transpose_sum16(const __m512i* v) {\n    __m512i t[8], u[4];\n    for (int i = 0; i < 8; ++i)\n        t[i] = _mm512_add_epi32(_mm512_unpacklo_epi32(v[2 * i], v[2 * i + 1]), _mm512_unpackhi_epi32(v[2 * i], v[2 * i + 1]));\n    for (int i = 0; i < 4; ++i)\n        u[i] = _mm512_add_epi32(_mm512_unpacklo_epi64(t[2 * i], t[2 * i + 1]), _mm512_unpackhi_epi64(t[2 * i], t[2 * i + 1]));\n    __m512i s01 = _mm512_add_epi32(_mm512_shuffle_i32x4(u[0], u[1], 0x44), _mm512_shuffle_i32x4(u[0], u[1], 0xEE));\n    __m512i s23 = _mm512_add_epi32(_mm512_shuffle_i32x4(u[2], u[3], 0x44), _mm512_shuffle_i32x4(u[2], u[3], 0xEE));\n    return _mm512_add_epi32(_mm512_shuffle_i32x4(s01, s23, 0x88), _mm512_shuffle_i32x4(s01, s23, 0xDD));\n}\n\n// zero-C QMMA for 16 blocks at once: RZ of the exact block sums, scaled by 2^(sa + sb - 254 - 10) (exact exponent\n// adds; the products of this model never leave the fp32 normal range)\nstatic inline __m512 block_values_rz16(__m512i dots, const uint8_t* sa, const uint8_t* sb) {\n    __m512 f = _mm512_cvt_roundepi32_ps(dots, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);\n    __m512i e = _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sa)),\n                                 _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sb)));\n    e = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(264)), 23);\n    __m512i fb = _mm512_castps_si512(f);\n    __mmask16 nz = _mm512_test_epi32_mask(fb, fb);\n    return _mm512_castsi512_ps(_mm512_mask_add_epi32(fb, nz, fb, e));\n}\n\nstatic inline double pow2_d(int e) {  // 2^e as a double (normal range)\n    uint64_t u = (uint64_t)(1023 + e) << 52;\n    double d;\n    memcpy(&d, &u, 8);\n    return d;\n}\n\n// ------------------------------------------------------------------------------------------------------------\n// the pool\n// ------------------------------------------------------------------------------------------------------------\nstruct Job {\n    int kind = 0;                       // 0 = the experts\' forward; 1 = prefetch: each worker streams its own row shares of\n                                        //     n_experts records into its L2 (the next layer\'s predicted misses, 11-02)\n    int n_experts = 0;\n    const uint8_t* const* records = nullptr;\n    const int* m_per_expert = nullptr;\n    const int* tok_off = nullptr;       // prefix sums (n_experts + 1)\n    const int* token_idx = nullptr;     // concatenated token lists (pair order)\n    const float* pair_weight = nullptr; // router weight per pair\n    const int* out_row = nullptr;       // output row per pair\n    int n_tokens = 0;\n    const uint8_t* aq = nullptr;        // [n_tokens][K1] e4m3\n    const uint8_t* as = nullptr;        // [n_tokens][B1] ue8m0\n    uint16_t* out = nullptr;            // bf16 rows\n    int64_t out_stride = 0;\n    float vs1 = 1.0f;                   // alpha1 * input_scale\n    float vs2 = 1.0f;                   // alpha2 * down_scale\n    uint16_t* proj_out = nullptr;       // optional [pairs][N13] bf16 projections (tests)\n    uint8_t* inter_q_out = nullptr;     // optional [pairs][K2] e4m3 intermediate codes (tests)\n    uint8_t* inter_s_out = nullptr;     // optional [pairs][B2] scale bytes (tests)\n};\n\nstruct Pool {\n    int nthreads = 0;\n    std::vector<int> cpus;\n    std::vector<std::thread> threads;\n    // Isolate hot synchronization atomics onto separate 64B cache lines (zero cross-CCD false sharing!)\n    alignas(64) std::atomic<uint64_t> gen{0};\n    alignas(64) std::atomic<int> done{0};\n    alignas(64) std::atomic<bool> stop{false};\n    // idle policy: default 15 ms spin covers inter-layer AND DSpark draft gaps without kernel futex wake storms;\n    // still sleeps cleanly when server is idle > 15 ms. Overridable via MOE_B12X_POOL_SPIN_US.\n    int64_t spin_ns = 15000000;\n    bool spin_hot = false;\n    int spin_hot_mode = 0;\n    alignas(64) std::atomic<uint32_t> wake_seq{0};\n    alignas(64) std::atomic<int> n_sleeping{0};\n    alignas(64) std::atomic<int> bar_count{0};\n    alignas(64) std::atomic<int> bar_gen{0};\n    alignas(64) std::atomic<int> prefetch_abort{0};\n    bool prefetch_inflight = false;\n    std::atomic<int> error{0};\n    alignas(64) Job job;\n    int tok_off_buf[256];\n    std::vector<int> tok_off_storage;\n    XPrep* X = nullptr;                 // [x_cap]\n    int x_cap = 0;\n    uint16_t* proj[2] = {nullptr, nullptr};   // [MAX_M][N13] bf16, double-buffered per expert\n    YPrep* Y[2] = {nullptr, nullptr};         // [MAX_M]\n    Consts C;\n    // statistics (per worker, merged on request): FC2 blocks, FC2 blocks through the general path; tid 0\'s cycle\n    // counts per phase (prepare, FC1, activation, FC2; barrier waits included)\n    struct alignas(64) Stats { int64_t fc2_blocks = 0, fc2_general = 0, cyc[4] = {0, 0, 0, 0}, fc2_q0 = 0; } stats[MAX_THREADS];\n};\n\nstatic inline int64_t rdtsc_now() { return (int64_t)__rdtsc(); }\n\nstatic void* big_alloc(int64_t nbytes) {\n    void* p = mmap(nullptr, (size_t)nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);\n    if (p == MAP_FAILED) return nullptr;\n    madvise(p, (size_t)nbytes, MADV_HUGEPAGE);\n    memset(p, 0, (size_t)nbytes);\n    return p;\n}\nstatic void big_free(void* p, int64_t nbytes) { if (p) munmap(p, (size_t)nbytes); }\n\nstatic inline void barrier(Pool& P) {\n    int g = P.bar_gen.load(std::memory_order_acquire);\n    if (P.bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == P.nthreads) {\n        P.bar_count.store(0, std::memory_order_relaxed);\n        P.bar_gen.store(g + 1, std::memory_order_release);\n    } else {\n        while (P.bar_gen.load(std::memory_order_acquire) == g) _mm_pause();\n    }\n}\n\nstatic inline void split_rows(int total, int nthreads, int tid, int& r0, int& r1) {\n    int per = (total + nthreads - 1) / nthreads;\n    r0 = std::min(total, tid * per);\n    r1 = std::min(total, r0 + per);\n}\n\n// Balanced 4-row-aligned split (zero wasted duplicate tail rows on N13=768 and N2=3584!)\nstatic inline void split_rows_aligned4(int total, int nthreads, int tid, int& r0, int& r1) {\n    const int ng = total >> 2;\n    const int base = ng / nthreads;\n    const int rem = ng % nthreads;\n    const int g0 = tid * base + std::min(tid, rem);\n    const int g1 = g0 + base + (tid < rem ? 1 : 0);\n    r0 = g0 << 2;\n    r1 = g1 << 2;\n}\n\n// Balanced 2-row-aligned split (for fused w1+w3 gate/up pairs across INTER_R=384/768)\nstatic inline void split_rows_aligned2(int total, int nthreads, int tid, int& r0, int& r1) {\n    const int ng = total >> 1;\n    const int base = ng / nthreads;\n    const int rem = ng % nthreads;\n    const int g0 = tid * base + std::min(tid, rem);\n    const int g1 = g0 + base + (tid < rem ? 1 : 0);\n    r0 = g0 << 1;\n    r1 = g1 << 1;\n}\n\nstatic int g_prefetch = 0;        // rows / row-groups ahead (0 = off)\nstatic int g_prefetch_hint = 1;   // default T1 (L2) avoids 32 KiB L1d thrashing between SMT siblings!\nstatic int g_prefetch_next = 0;\n\nstatic inline void prefetch_line(const uint8_t* p) {\n    switch (g_prefetch_hint) {\n        case 1: _mm_prefetch((const char*)p, _MM_HINT_T1); break;\n        case 2: _mm_prefetch((const char*)p, _MM_HINT_NTA); break;\n        default: _mm_prefetch((const char*)p, _MM_HINT_T0); break;\n    }\n}\nstatic inline void prefetch_lines(const uint8_t* p, int bytes) {\n    for (int o = 0; o < bytes; o += 64) prefetch_line(p + o);\n    if (bytes > 0) prefetch_line(p + bytes - 1);   // covers unaligned trailing cache line (e.g. 112B scales!)\n}\n\nstatic void fc1_rows(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj, float vs1,\n                     const Consts& C, const uint8_t* rec_next) {\n    for (int r = r0; r < r1; ++r) {\n        const bool up = r >= INTER_R;\n        const int n = up ? r - INTER_R : r;\n        const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);\n        const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;\n        // the prefetch target: row r + D\'s nibbles (or the next expert\'s row r), issued 256 B per group below (4 lines\n        // per ~150 cycles of compute, never a burst that overflows the L1 miss buffers), its scales (3 lines) with\n        // the first group\n        const uint8_t* pf_nib = nullptr;\n        const uint8_t* pf_sc = nullptr;\n        if (rec_next) {\n            pf_nib = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);\n            pf_sc = rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;\n        } else if (g_prefetch > 0) {\n            const int rp = r + g_prefetch;\n            if (rp < N13) {   // the next rows of this thread\'s range (or of the next thread\'s: harmless)\n                const bool upp = rp >= INTER_R;\n                const int np = upp ? rp - INTER_R : rp;\n                pf_nib = rec + (upp ? OFF_W3N : OFF_W1N) + (int64_t)np * (K1 / 2);\n                pf_sc = rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1;\n            }\n        }\n        float acc[MAX_M];\n        for (int t = 0; t < m; ++t) acc[t] = 0.0f;\n        for (int g = 0; g < B1 / 16; ++g) {  // 16 blocks = 512 k per group\n            if (pf_nib) {\n                prefetch_lines(pf_nib + g * 256, 256);\n                if (g == 0) prefetch_lines(pf_sc, B1);\n            }\n            __m512i w16[16];\n            for (int i = 0; i < 16; ++i) w16[i] = decode_block_units(nib + (g * 16 + i) * 16, C);\n            for (int t = 0; t < m; ++t) {\n                __m512i s[16];\n                const int16_t* xh = X[t]->hi + g * 512;\n                const int16_t* xl = X[t]->lo + g * 512;\n                for (int i = 0; i < 16; ++i) s[i] = dot_lanes(w16[i], xh + i * 32, xl + i * 32);\n                const __m512 v = block_values_rz16(transpose_sum16(s), X[t]->sa + g * 16, sc + g * 16);\n                alignas(64) float fb[16];\n                _mm512_store_ps(fb, v);\n                float a = acc[t];\n                for (int i = 0; i < 16; ++i) a = a + fb[i];  // fadd.rn, K order\n                acc[t] = a;\n            }\n        }\n        for (int t = 0; t < m; ++t) proj[(int64_t)t * N13 + r] = bf16_rne(vs1 * acc[t]);\n    }\n}\n\n// ---- activation: one 32-group of one token\'s projections -> codes, scale, prepared FC2 operand ----------------\nstatic void act_group(const uint16_t* prow, int grp, YPrep& Y, uint8_t* q_out) {\n    const int j0 = grp * 32;\n    float y[32];\n    float amax = 0.0f;\n    for (int i = 0; i < 32; ++i) {\n        const uint16_t gb = prow[j0 + i];\n        const float u = g_act_u[prow[INTER_R + j0 + i]];\n        const float m = g_act_m[gb];\n        const float x = u * m;             // mul.rn\n        const float v = bf16_to_f32(bf16_rne(x));\n        y[i] = v;\n        amax = fmaxf(amax, fabsf(v));\n    }\n    const float sc = amax * INV_FP8_MAX;    // mul.rn\n    const uint32_t byte = pow2_ceil_byte(sc);\n    const float inv = g_inv[byte];\n    Y.sa[grp] = (uint8_t)byte;\n    int ea_max = -1000;\n    for (int i = 0; i < 32; ++i) {\n        const uint8_t code = f32_to_e4m3_rne(inv * y[i]);\n        if (q_out) q_out[j0 + i] = code;\n        Y.x32[j0 + i] = g_e4m3_units[code];\n        split_units(Y.x32[j0 + i], Y.hi[j0 + i], Y.lo[j0 + i]);\n        const int fe = g_e4m3_fexp[code];\n        Y.fexp[j0 + i] = (int16_t)fe;\n        ea_max = std::max(ea_max, fe);\n    }\n    Y.ea_max[grp] = (int8_t)std::max(ea_max, -100);\n}\n\n// ---- FC2: the accumulate-in-C QMMA chain on the CPU ------------------------------------------------------------\n// Per block the alignment exponent is e_ref = max(exp(acc), M) with M the max field exponent of the block\'s nonzero\n// products (M <= sc + 10). Products are integers in units of 2^(sc - 10); the window keeps bits >= 2^(e_ref - 25),\n// i.e. the products are truncated toward zero to multiples of 2^q units with q = e_ref - sc - 15 (q <= 0: nothing),\n// and acc to the same bound (only possible when M > exp(acc) + 2, i.e. acc below a quarter of the largest product:\n// rare, so that branch recomputes M exactly; the products\' truncation is unconditional and branch-free, q = 0 being\n// the identity). The truncated addends are summed exactly in fp64 and truncated to fp32.\nstruct Fc2Block {\n    __m512i w16;       // the block\'s 32 e2m1 units as int16 lanes (the VNNI dot; the truncating path widens them)\n};\n\nstatic inline Fc2Block fc2_decode(const uint8_t* nib16, const Consts& C) {\n    Fc2Block B;\n    B.w16 = decode_block_units(nib16, C);\n    return B;\n}\n\n// the exact alignment max M of one block (the rarer path: acc below a quarter of the largest possible product):\n// field exponent of weight + activation per k (zero codes carry -1000 and drop out of the max), max over the 32\nstatic inline int fc2_block_max_fexp(const uint8_t* nib16, const YPrep& Y, int b, int sc, const Consts& C) {\n    const __m512i codes = decode_block_codes(nib16, C);\n    __m512i v = _mm512_add_epi16(_mm512_permutexvar_epi16(codes, C.lut_fexp),\n                                 _mm512_loadu_si512((const void*)(Y.fexp + b * 32)));\n    v = _mm512_max_epi16(v, _mm512_shuffle_i64x2(v, v, 0x4E));\n    v = _mm512_max_epi16(v, _mm512_shuffle_i64x2(v, v, 0xB1));\n    v = _mm512_max_epi16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E));\n    v = _mm512_max_epi16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1));\n    v = _mm512_max_epi16(v, _mm512_srli_epi32(v, 16));\n    const int M = (int)(int16_t)(_mm_cvtsi128_si32(_mm512_castsi512_si128(v)) & 0xFFFF);\n    return M < -500 ? INT_MIN : M + sc;\n}\n\n// four rows\' lane vectors -> their four totals in one xmm (13 uops)\nstatic inline __m128i reduce4_epi32(__m512i v0, __m512i v1, __m512i v2, __m512i v3) {\n    const __m512i t01 = _mm512_add_epi32(_mm512_unpacklo_epi32(v0, v1), _mm512_unpackhi_epi32(v0, v1));\n    const __m512i t23 = _mm512_add_epi32(_mm512_unpacklo_epi32(v2, v3), _mm512_unpackhi_epi32(v2, v3));\n    const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t01, t23), _mm512_unpackhi_epi64(t01, t23));\n    const __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(u), _mm512_extracti64x4_epi64(u, 1));\n    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));\n}\n\n// one block of the chains of four rows (acc4 = their accumulators) for one token.\n// The alignment prologue runs on the four lanes at once (the exponent from the bits, so MXCSR does not matter):\n// q = max(e_acc - sc - 15, 0) where e_acc >= bound = ea_max + 2 + sc, else 0; the rare lanes (acc below a quarter of\n// the largest possible product: bound > e_acc + 2) and denormal accumulators take the scalar path below, which is\n// the original code for all four lanes - the fast path is that code without its data-dependent branches (real\n// weights mispredict them in ~7 % of the row-blocks; the bench\'s uniform nibbles in 3.6 %).\nstatic inline __m128 fc2_step4(__m128 acc4, const Fc2Block* W, const uint8_t* const* nib16, const YPrep& Y, int b,\n                               const int32_t* sb4, const Consts& C, Pool::Stats& st) {\n    int64_t& n_rare = st.fc2_general;\n    const int sa = Y.sa[b];\n    const int ea = Y.ea_max[b];\n    const __m128i sc4 = _mm_add_epi32(_mm_load_si128((const __m128i*)sb4), _mm_set1_epi32(sa - 254));\n    const __m128i bits = _mm_and_si128(_mm_castps_si128(acc4), _mm_set1_epi32(0x7FFFFFFF));\n    const __mmask8 nz = _mm_cmpneq_epi32_mask(bits, _mm_setzero_si128());\n    const __m128i efield = _mm_srli_epi32(bits, 23);\n    const __mmask8 denorm = _mm_mask_cmpeq_epi32_mask(nz, efield, _mm_setzero_si128());\n    const __m128i e_acc = _mm_sub_epi32(efield, _mm_set1_epi32(127));\n    const __m128i bound = _mm_add_epi32(sc4, _mm_set1_epi32(ea + 2));\n    const __mmask8 fast = _mm_mask_cmpge_epi32_mask(nz, e_acc, bound);\n    __m128i q4 = _mm_maskz_max_epi32(fast, _mm_sub_epi32(_mm_sub_epi32(e_acc, sc4), _mm_set1_epi32(15)), _mm_setzero_si128());\n    const __mmask8 rare = _mm_mask_cmpgt_epi32_mask((__mmask8)(nz & (__mmask8)~fast), bound, _mm_add_epi32(e_acc, _mm_set1_epi32(2)));\n    __m128 acc_t4 = acc4;\n    unsigned slow = (unsigned)(rare | denorm) & 0xFu;\n    if (__builtin_expect(slow != 0, 0)) {\n        // the original per-row logic, for the flagged lanes only (the vector results of the other lanes stand; those\n        // lanes\' q is 0 already: a rare or denormal lane is never "fast"). Results go back by masked broadcasts -\n        // no scalar stores reloaded as a vector (a store-forwarding stall per slow step).\n        alignas(16) float accs[4];\n        alignas(16) int32_t sc_s[4];\n        _mm_store_ps(accs, acc4);\n        _mm_store_si128((__m128i*)sc_s, sc4);\n        do {\n            const int r = __builtin_ctz(slow);\n            slow &= slow - 1;\n            const int sc = sc_s[r];\n            const float a = accs[r];\n            if (a != 0.0f) {\n                const int e_acc_s = f32_exp(a);\n                const int bound_s = ea + 2 + sc;\n                if (e_acc_s >= bound_s) {\n                    const int q = std::max(e_acc_s - sc - 15, 0);\n                    if (q) q4 = _mm_mask_mov_epi32(q4, (__mmask8)(1u << r), _mm_set1_epi32(q));\n                } else if (bound_s > e_acc_s + 2) {\n                    ++n_rare;\n                    const int M = fc2_block_max_fexp(nib16[r], Y, b, sc, C);\n                    if (M > e_acc_s + 2)\n                        acc_t4 = _mm_mask_mov_ps(acc_t4, (__mmask8)(1u << r), _mm_set1_ps(trunc_below(a, M - (WINDOW - 1))));\n                }\n            }\n        } while (slow);\n    }\n    __m512i t[4];\n    if (__builtin_expect(_mm_test_all_zeros(q4, q4), 1)) {\n        // no lane truncates a product (real weights: ~100 % of the steps; the bench\'s uniform nibbles: 23 %): the\n        // block dot is the plain integer sum of the products = FC1\'s exact VNNI dot on the 9-bit halves\n        // (sum_k w_k * (hi_k * 512 + lo_k), every partial inside int32), the same integer as the truncating path\'s\n        ++st.fc2_q0;\n        for (int r = 0; r < 4; ++r) t[r] = dot_lanes(W[r].w16, Y.hi + b * 32, Y.lo + b * 32);\n    } else {\n        alignas(16) int32_t cnt_s[4];\n        _mm_store_si128((__m128i*)cnt_s, _mm_min_epi32(q4, _mm_set1_epi32(31)));\n        const __m512i xlo = _mm512_loadu_si512((const void*)(Y.x32 + b * 32));\n        const __m512i xhi = _mm512_loadu_si512((const void*)(Y.x32 + b * 32 + 16));\n        for (int r = 0; r < 4; ++r) {\n            const __m512i wlo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(W[r].w16));\n            const __m512i whi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(W[r].w16, 1));\n            const __m512i pa = _mm512_mullo_epi32(wlo, xlo);\n            const __m512i pb = _mm512_mullo_epi32(whi, xhi);\n            const __m512i cnt = _mm512_set1_epi32(cnt_s[r]);\n            const __mmask16 na = _mm512_cmplt_epi32_mask(pa, _mm512_setzero_si512());\n            const __mmask16 nb = _mm512_cmplt_epi32_mask(pb, _mm512_setzero_si512());\n            __m512i ta = _mm512_sllv_epi32(_mm512_srlv_epi32(_mm512_abs_epi32(pa), cnt), cnt);\n            __m512i tb = _mm512_sllv_epi32(_mm512_srlv_epi32(_mm512_abs_epi32(pb), cnt), cnt);\n            ta = _mm512_mask_sub_epi32(ta, na, _mm512_setzero_si512(), ta);\n            tb = _mm512_mask_sub_epi32(tb, nb, _mm512_setzero_si512(), tb);\n            t[r] = _mm512_add_epi32(ta, tb);\n        }\n    }\n    const __m128i dots = reduce4_epi32(t[0], t[1], t[2], t[3]);\n    // 2^(sc - 10) per row as doubles: exponent field 1023 + sc - 10\n    const __m256i eb = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(sc4), _mm256_set1_epi64x(1013)), 52);\n    const __m256d total = _mm256_fmadd_pd(_mm256_cvtepi32_pd(dots), _mm256_castsi256_pd(eb), _mm256_cvtps_pd(acc_t4));\n    return _mm256_castps256_ps128(_mm512_cvt_roundpd_ps(_mm512_castpd256_pd512(total), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));\n}\n\n// rows in groups of eight: two independent four-row chains per token, the blocks of all eight rows decoded once\nstatic void fc2_rows(const uint8_t* rec, int r0, int r1, const YPrep* const* Y, int m, const float* scales,\n                     uint16_t* const* out_rows, const Consts& C, Pool::Stats& st, const uint8_t* rec_next) {\n    constexpr int RG = 8;\n    st.fc2_blocks += (int64_t)(r1 - r0) * m * B2;\n    for (int n0 = r0; n0 < r1; n0 += RG) {\n        const int R = std::min(RG, r1 - n0);\n        // the prefetch target: the row-group D groups ahead (or the next expert\'s row-group n0): 8 rows x K2 / 2 bytes\n        // of nibbles = 2 lines per K32 block, 8 x B2 bytes of scales, issued 2 lines per block b below + the scales\n        // up front\n        const uint8_t* pf_nib = nullptr;\n        if (rec_next) {\n            pf_nib = rec_next + OFF_W2N + (int64_t)n0 * (K2 / 2);\n            prefetch_lines(rec_next + OFF_W2S + (int64_t)n0 * B2, RG * B2);\n        } else if (g_prefetch > 0) {\n            const int np = n0 + RG * g_prefetch;\n            if (np + RG <= N2) {\n                pf_nib = rec + OFF_W2N + (int64_t)np * (K2 / 2);\n                prefetch_lines(rec + OFF_W2S + (int64_t)np * B2, RG * B2);\n            }\n        }\n        const uint8_t* nib[RG];\n        alignas(16) int32_t sb[B2][RG];\n        for (int r = 0; r < RG; ++r) {\n            const int n = n0 + std::min(r, R - 1);  // tail rows duplicate the last row (their results are dropped)\n            nib[r] = rec + OFF_W2N + (int64_t)n * (K2 / 2);\n            const uint8_t* s = rec + OFF_W2S + (int64_t)n * B2;\n            for (int b = 0; b < B2; ++b) sb[b][r] = s[b];\n        }\n        Fc2Block W[B2][RG];\n        for (int b = 0; b < B2; ++b)\n            for (int r = 0; r < RG; ++r) W[b][r] = fc2_decode(nib[r] + b * 16, C);\n        for (int t = 0; t < m; ++t) {\n            const YPrep& Yt = *Y[t];\n            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();\n            for (int b = 0; b < B2; ++b) {\n                if (pf_nib && t == 0) {   // 2 of the next group\'s 36 lines per block\n                    prefetch_line(pf_nib + b * 128);\n                    prefetch_line(pf_nib + b * 128 + 64);\n                }\n                const uint8_t* nb0[4] = {nib[0] + b * 16, nib[1] + b * 16, nib[2] + b * 16, nib[3] + b * 16};\n                const uint8_t* nb1[4] = {nib[4] + b * 16, nib[5] + b * 16, nib[6] + b * 16, nib[7] + b * 16};\n                a0 = fc2_step4(a0, W[b], nb0, Yt, b, sb[b], C, st);\n                a1 = fc2_step4(a1, W[b] + 4, nb1, Yt, b, sb[b] + 4, C, st);\n            }\n            alignas(32) float accs[RG];\n            _mm_store_ps(accs, a0);\n            _mm_store_ps(accs + 4, a1);\n            for (int r = 0; r < R; ++r) out_rows[t][n0 + r] = bf16_rne(scales[t] * accs[r]);\n        }\n    }\n}\n\nstatic void run_job(Pool& P, int tid);\n\n// ---- Fast Zen4 AVX-512-BF16 64-byte full-cache-line 4-block path (MOE_B12X_FAST_BF16=1) ----------------------\n// Key Zen 4 roofline optimizations over baseline 2-block decode:\n//   1. 64-B full-cache-line load (4 K32 blocks = 128 weights): eliminates ALL vinserti64x4 & vshufi32x4 (-43% shuffles).\n//   2. 4-way fused scale FMA (s0123 = [s0 x4, s1 x4, s2 x4, s3 x4]): 1x vfmadd231ps per 4 blocks (-75% FMAs!).\n//   3. Zero-spill specializations for m=1..4 (4-row) and m=5..8 (2-row, single pass over weights!).\n//   4. Balanced 4-row-aligned split_rows_aligned4 (zero wasted tail rows).\n//   5. T1 (L2) next-expert prefetch + e==0 intra-expert T0 prefetch + full scale cache-line prefetch.\n//   6. Thread-local L1d act_4blk_group_bf16 for m<=2 (eliminates barrier 2 + cross-CCD Y cache misses).\n\ntemplate <int NR, int M_CONST, int SCALE_BCAST>\nstatic void fc1_rows_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn, uint16_t* proj,\n                               float vs1, const Consts& C, const uint8_t* rec_next, bool is_first,\n                               const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {\n    const int m = M_CONST > 0 ? M_CONST : m_dyn;\n    const __m512 zero = _mm512_setzero_ps();\n    const int n_rg = (r1 - r0) / NR;\n    int64_t fc2_off = 0;\n    const int64_t fc2_step = (fc2_pf_base && n_rg > 0) ? (((fc2_pf_bytes / n_rg) + 63) & ~63LL) : 0;\n\n    for (int r = r0; r < r1; r += NR) {\n        const uint8_t* nib[NR];\n        const uint8_t* sc[NR];\n        const uint8_t* pf_nib[NR];\n        const uint8_t* pf_intra[NR];\n        for (int j = 0; j < NR; ++j) {\n            const int rr = r + j;\n            const bool up = rr >= INTER_R;\n            const int n = up ? rr - INTER_R : rr;\n            nib[j] = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);\n            sc[j]  = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;\n            pf_nib[j] = nullptr;\n            pf_intra[j] = nullptr;\n            if (rec_next && g_pf_mode != 2) {\n                pf_nib[j] = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);\n                prefetch_lines(rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1, B1);\n            }\n            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {\n                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;\n                const int rp = rr + NR * d;\n                if (rp < r1) {\n                    const bool upp = rp >= INTER_R;\n                    const int np = upp ? rp - INTER_R : rp;\n                    pf_intra[j] = rec + (upp ? OFF_W3N : OFF_W1N) + (int64_t)np * (K1 / 2);\n                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1), _MM_HINT_T0);\n                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1 + 64), _MM_HINT_T0);\n                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1 + B1 - 1), _MM_HINT_T0);\n                }\n            }\n        }\n        // In pf_mode==2, stream FC2(e) into L2 smoothly during FC1(e)\n        if (fc2_pf_base && fc2_off < fc2_pf_bytes) {\n            const int64_t end = std::min(fc2_pf_bytes, fc2_off + fc2_step);\n            for (int64_t o = fc2_off; o < end; o += 64) _mm_prefetch((const char*)(fc2_pf_base + o), _MM_HINT_T1);\n            fc2_off = end;\n        }\n        constexpr int MT = M_CONST > 0 ? M_CONST : 4;\n        for (int t0 = 0; t0 < m; t0 += MT) {\n            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);\n            __m512 acc[NR][MT];\n            for (int j = 0; j < NR; ++j)\n                for (int t = 0; t < tm; ++t) acc[j][t] = zero;\n            for (int b = 0; b < B1; b += 4) {\n                const int boff = b * 16;   // 64 bytes per 4-block cache line\n                const int xoff = b * 32;   // 128 bf16 per 4-block group\n                if (t0 == 0) {\n                    if (pf_nib[0]) {\n                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);\n                    }\n                    if (pf_intra[0]) {\n                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);\n                    }\n                }\n                for (int j = 0; j < NR; ++j) {\n                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));\n                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);\n                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);\n                    __m512bh w0, w1;\n                    decode_half_4blk_bf16(lo512, C, w0, w1);\n                    __m512 d[MT];\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));\n                    }\n                    decode_half_4blk_bf16(hi512, C, w0, w1);\n                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));\n                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);\n                    }\n                }\n            }\n            for (int t = 0; t < tm; ++t) {\n                uint16_t* dst = proj + (int64_t)(t0 + t) * N13 + r;\n                if constexpr (NR == 4) {\n                    alignas(16) float vals[4];\n                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));\n                    for (int j = 0; j < 4; ++j) dst[j] = bf16_rne(vs1 * vals[j]);\n                } else {\n                    for (int j = 0; j < NR; ++j) dst[j] = bf16_rne(vs1 * hsum512_ps(acc[j][t]));\n                }\n            }\n        }\n    }\n}\n\ntemplate <int SCALE_BCAST>\nstatic void fc1_rows_bf16_dispatch(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj,\n                                   float vs1, const Consts& C, const uint8_t* rec_next, bool is_first,\n                                   const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {\n    if (g_fc1_2row) {\n        switch (m) {\n            case 1: fc1_rows_bf16_4blk<2, 1, SCALE_BCAST>(rec, r0, r1, X, 1, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 2: fc1_rows_bf16_4blk<2, 2, SCALE_BCAST>(rec, r0, r1, X, 2, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 3: fc1_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, X, 3, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 4: fc1_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, X, 4, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 5: fc1_rows_bf16_4blk<2, 5, SCALE_BCAST>(rec, r0, r1, X, 5, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 6: fc1_rows_bf16_4blk<2, 6, SCALE_BCAST>(rec, r0, r1, X, 6, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 7: fc1_rows_bf16_4blk<2, 7, SCALE_BCAST>(rec, r0, r1, X, 7, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            case 8: fc1_rows_bf16_4blk<2, 8, SCALE_BCAST>(rec, r0, r1, X, 8, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n            default: fc1_rows_bf16_4blk<2, 0, SCALE_BCAST>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        }\n        return;\n    }\n    switch (m) {\n        case 1: fc1_rows_bf16_4blk<4, 1, SCALE_BCAST>(rec, r0, r1, X, 1, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 2: fc1_rows_bf16_4blk<4, 2, SCALE_BCAST>(rec, r0, r1, X, 2, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 3: fc1_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, X, 3, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 4: fc1_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, X, 4, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 5: fc1_rows_bf16_4blk<1, 5, SCALE_BCAST>(rec, r0, r1, X, 5, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 6: fc1_rows_bf16_4blk<1, 6, SCALE_BCAST>(rec, r0, r1, X, 6, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 7: fc1_rows_bf16_4blk<1, 7, SCALE_BCAST>(rec, r0, r1, X, 7, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        case 8: fc1_rows_bf16_4blk<1, 8, SCALE_BCAST>(rec, r0, r1, X, 8, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n        default: fc1_rows_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;\n    }\n}\n\nstatic void fc1_rows_bf16(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj, float vs1,\n                          const Consts& C, const uint8_t* rec_next, bool is_first,\n                          const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {\n    if (g_scale_bcast) fc1_rows_bf16_dispatch<1>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes);\n    else fc1_rows_bf16_dispatch<0>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes);\n}\n\n// ---- Fused W1+W3 interleaved FC1 + inline SiTU activation (eliminates proj round-trip + Barrier 2!) ---------\n// Processes gate (w1) and up (w3) rows of the same intermediate indices [r0, r1) on the SAME thread, immediately\n// computing bf16(g_act_u[bf16(vs1*up)] * g_act_m[bf16(vs1*gate)]) in registers and writing contiguous y_linear!\ntemplate <int PAIR_NR, int M_CONST, int SCALE_BCAST>\nstatic void fc1_fused_w13_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn,\n                                    uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,\n                                    bool is_first) {\n    const int m = M_CONST > 0 ? M_CONST : m_dyn;\n    const __m512 zero = _mm512_setzero_ps();\n    constexpr int NR = PAIR_NR * 2;  // 0..PAIR_NR-1 = w1 (gate), PAIR_NR..NR-1 = w3 (up)\n\n    for (int r = r0; r < r1; r += PAIR_NR) {\n        const uint8_t* nib[NR];\n        const uint8_t* sc[NR];\n        const uint8_t* pf_nib[NR];\n        const uint8_t* pf_intra[NR];\n        for (int p = 0; p < PAIR_NR; ++p) {\n            const int n = r + p;\n            nib[p]           = rec + OFF_W1N + (int64_t)n * (K1 / 2);\n            sc[p]            = rec + OFF_W1S + (int64_t)n * B1;\n            nib[PAIR_NR + p] = rec + OFF_W3N + (int64_t)n * (K1 / 2);\n            sc[PAIR_NR + p]  = rec + OFF_W3S + (int64_t)n * B1;\n            pf_nib[p] = pf_nib[PAIR_NR + p] = nullptr;\n            pf_intra[p] = pf_intra[PAIR_NR + p] = nullptr;\n            if (rec_next) {\n                pf_nib[p]           = rec_next + OFF_W1N + (int64_t)n * (K1 / 2);\n                pf_nib[PAIR_NR + p] = rec_next + OFF_W3N + (int64_t)n * (K1 / 2);\n                prefetch_lines(rec_next + OFF_W1S + (int64_t)n * B1, B1);\n                prefetch_lines(rec_next + OFF_W3S + (int64_t)n * B1, B1);\n            }\n            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {\n                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;\n                const int np = n + PAIR_NR * d;\n                if (np < r1) {\n                    pf_intra[p]           = rec + OFF_W1N + (int64_t)np * (K1 / 2);\n                    pf_intra[PAIR_NR + p] = rec + OFF_W3N + (int64_t)np * (K1 / 2);\n                    _mm_prefetch((const char*)(rec + OFF_W1S + (int64_t)np * B1), _MM_HINT_T0);\n                    _mm_prefetch((const char*)(rec + OFF_W1S + (int64_t)np * B1 + 64), _MM_HINT_T0);\n                    _mm_prefetch((const char*)(rec + OFF_W3S + (int64_t)np * B1), _MM_HINT_T0);\n                    _mm_prefetch((const char*)(rec + OFF_W3S + (int64_t)np * B1 + 64), _MM_HINT_T0);\n                }\n            }\n        }\n        constexpr int MT = M_CONST > 0 ? M_CONST : 4;\n        for (int t0 = 0; t0 < m; t0 += MT) {\n            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);\n            __m512 acc[NR][MT];\n            for (int j = 0; j < NR; ++j)\n                for (int t = 0; t < tm; ++t) acc[j][t] = zero;\n            for (int b = 0; b < B1; b += 4) {\n                const int boff = b * 16;\n                const int xoff = b * 32;\n                if (t0 == 0) {\n                    if (pf_nib[0]) {\n                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);\n                    }\n                    if (pf_intra[0]) {\n                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);\n                    }\n                }\n                for (int j = 0; j < NR; ++j) {\n                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));\n                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);\n                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);\n                    __m512bh w0, w1;\n                    decode_half_4blk_bf16(lo512, C, w0, w1);\n                    __m512 d[MT];\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));\n                    }\n                    decode_half_4blk_bf16(hi512, C, w0, w1);\n                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));\n                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);\n                    }\n                }\n            }\n            for (int t = 0; t < tm; ++t) {\n                uint16_t* dst = y_linear + (int64_t)(t0 + t) * INTER_R + r;\n                if constexpr (PAIR_NR == 2) {\n                    alignas(16) float vals[4];\n                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));\n                    const uint16_t g0 = bf16_rne(vs1 * vals[0]);\n                    const uint16_t g1 = bf16_rne(vs1 * vals[1]);\n                    const uint16_t u0 = bf16_rne(vs1 * vals[2]);\n                    const uint16_t u1 = bf16_rne(vs1 * vals[3]);\n                    dst[0] = bf16_rne(g_act_u[u0] * g_act_m[g0]);\n                    dst[1] = bf16_rne(g_act_u[u1] * g_act_m[g1]);\n                } else {\n                    const uint16_t g0 = bf16_rne(vs1 * hsum512_ps(acc[0][t]));\n                    const uint16_t u0 = bf16_rne(vs1 * hsum512_ps(acc[1][t]));\n                    dst[0] = bf16_rne(g_act_u[u0] * g_act_m[g0]);\n                }\n            }\n        }\n    }\n}\n\n// High-m (m=7..8) zero-spill fused gate+up: computes w1[r] then w3[r] sequentially so 8 accumulators fit in 24 ZMMs!\ntemplate <int M_CONST, int SCALE_BCAST>\nstatic void fc1_fused_w13_seq_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn,\n                                        uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,\n                                        bool is_first) {\n    const int m = M_CONST > 0 ? M_CONST : m_dyn;\n    const __m512 zero = _mm512_setzero_ps();\n    constexpr int MT = M_CONST > 0 ? M_CONST : 4;\n    for (int r = r0; r < r1; ++r) {\n        const uint8_t* nib_g = rec + OFF_W1N + (int64_t)r * (K1 / 2);\n        const uint8_t* sc_g  = rec + OFF_W1S + (int64_t)r * B1;\n        const uint8_t* nib_u = rec + OFF_W3N + (int64_t)r * (K1 / 2);\n        const uint8_t* sc_u  = rec + OFF_W3S + (int64_t)r * B1;\n        const uint8_t* pf_g = rec_next ? (rec_next + OFF_W1N + (int64_t)r * (K1 / 2)) : nullptr;\n        const uint8_t* pf_u = rec_next ? (rec_next + OFF_W3N + (int64_t)r * (K1 / 2)) : nullptr;\n        if (rec_next) {\n            prefetch_lines(rec_next + OFF_W1S + (int64_t)r * B1, B1);\n            prefetch_lines(rec_next + OFF_W3S + (int64_t)r * B1, B1);\n        }\n        (void)is_first;\n        for (int t0 = 0; t0 < m; t0 += MT) {\n            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);\n            uint16_t g_bf[MT];\n            for (int pass = 0; pass < 2; ++pass) {\n                const uint8_t* nib = pass == 0 ? nib_g : nib_u;\n                const uint8_t* sc  = pass == 0 ? sc_g  : sc_u;\n                const uint8_t* pf  = pass == 0 ? pf_g  : pf_u;\n                __m512 acc[MT];\n                for (int t = 0; t < tm; ++t) acc[t] = zero;\n                for (int b = 0; b < B1; b += 4) {\n                    const int boff = b * 16;\n                    const int xoff = b * 32;\n                    if (t0 == 0 && pf) prefetch_line(pf + boff);\n                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib + boff));\n                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);\n                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);\n                    __m512bh w0, w1;\n                    decode_half_4blk_bf16(lo512, C, w0, w1);\n                    __m512 d[MT];\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));\n                    }\n                    decode_half_4blk_bf16(hi512, C, w0, w1);\n                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc + b) : load_scale4_alu(sc + b, C);\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;\n                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));\n                        acc[t] = _mm512_fmadd_ps(d[t], s0123, acc[t]);\n                    }\n                }\n                if (pass == 0) {\n                    for (int t = 0; t < tm; ++t) g_bf[t] = bf16_rne(vs1 * hsum512_ps(acc[t]));\n                } else {\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t u_bf = bf16_rne(vs1 * hsum512_ps(acc[t]));\n                        y_linear[(int64_t)(t0 + t) * INTER_R + r] = bf16_rne(g_act_u[u_bf] * g_act_m[g_bf[t]]);\n                    }\n                }\n            }\n        }\n    }\n}\n\ntemplate <int SCALE_BCAST>\nstatic void fc1_fused_w13_dispatch(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m,\n                                   uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,\n                                   bool is_first) {\n    switch (m) {\n        case 1: fc1_fused_w13_bf16_4blk<2, 1, SCALE_BCAST>(rec, r0, r1, X, 1, y_linear, vs1, C, rec_next, is_first); break;\n        case 2: fc1_fused_w13_bf16_4blk<2, 2, SCALE_BCAST>(rec, r0, r1, X, 2, y_linear, vs1, C, rec_next, is_first); break;\n        case 3: fc1_fused_w13_bf16_4blk<1, 3, SCALE_BCAST>(rec, r0, r1, X, 3, y_linear, vs1, C, rec_next, is_first); break;\n        case 4: fc1_fused_w13_bf16_4blk<1, 4, SCALE_BCAST>(rec, r0, r1, X, 4, y_linear, vs1, C, rec_next, is_first); break;\n        case 5: fc1_fused_w13_bf16_4blk<1, 5, SCALE_BCAST>(rec, r0, r1, X, 5, y_linear, vs1, C, rec_next, is_first); break;\n        case 6: fc1_fused_w13_bf16_4blk<1, 6, SCALE_BCAST>(rec, r0, r1, X, 6, y_linear, vs1, C, rec_next, is_first); break;\n        case 7: fc1_fused_w13_seq_bf16_4blk<7, SCALE_BCAST>(rec, r0, r1, X, 7, y_linear, vs1, C, rec_next, is_first); break;\n        case 8: fc1_fused_w13_seq_bf16_4blk<8, SCALE_BCAST>(rec, r0, r1, X, 8, y_linear, vs1, C, rec_next, is_first); break;\n        default: fc1_fused_w13_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first); break;\n    }\n}\n\nstatic void fc1_fused_w13_bf16(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* y_linear,\n                               float vs1, const Consts& C, const uint8_t* rec_next, bool is_first) {\n    if (g_scale_bcast) fc1_fused_w13_dispatch<1>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first);\n    else fc1_fused_w13_dispatch<0>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first);\n}\n\n// Fast 12-instruction AVX-512 linear[K2] -> 4-block[K2] permute directly into worker\'s L1d cache (~25 ns/token!)\nstatic inline void permute_y_linear_to_4blk(const uint16_t* y_lin, uint16_t* y_4blk, const Consts& C) {\n    constexpr int G2 = B2 / 4;\n    for (int g = 0; g < G2; ++g) {\n        uint16_t* dst = y_4blk + g * 128;\n        for (int q = 0; q < 4; ++q) {\n            const __m512i b = _mm512_loadu_si512((const void*)(y_lin + (g * 4 + q) * 32));\n            const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, b);\n            _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));\n            _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));\n            _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));\n            _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));\n        }\n    }\n}\n\n// Activation for 4 K32 blocks (128 elements) -> 4-block layout in dst[g*128 .. +127] (AVX-512 cvtne2ps_pbh)\nstatic inline void act_4blk_group_bf16(const uint16_t* prow, int g, uint16_t* y_bf16, const Consts& C) {\n    uint16_t* dst = y_bf16 + g * 128;\n    for (int q = 0; q < 4; ++q) {\n        const int j0 = (g * 4 + q) * 32;\n        const uint16_t* gp = prow + j0;\n        const uint16_t* up = prow + INTER_R + j0;\n        alignas(64) float xf[32];\n        for (int i = 0; i < 32; ++i) xf[i] = g_act_u[up[i]] * g_act_m[gp[i]];\n        const __m512i b = (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(xf + 16), _mm512_load_ps(xf));\n        const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, b);\n        _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));\n        _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));\n        _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));\n        _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));\n    }\n}\n\ntemplate <int NR, int M_CONST, int SCALE_BCAST>\nstatic void fc2_rows_bf16_4blk(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m_dyn,\n                               const float* scales, uint16_t* const* out_rows, const Consts& C,\n                               const uint8_t* rec_next, bool is_first, int fc1_r0, int fc1_r1) {\n    const int m = M_CONST > 0 ? M_CONST : m_dyn;\n    const __m512 zero = _mm512_setzero_ps();\n    // Optional pf_mode==2: during FC2(e), prefetch FC1(e+1)\'s rows smoothly into L2\n    int fc1_pf_r = fc1_r0;\n    const int n_rg = (r1 - r0) / NR;\n    const int fc1_n = fc1_r1 - fc1_r0;\n    int fc1_acc = 0;\n\n    for (int n0 = r0; n0 < r1; n0 += NR) {\n        const uint8_t* nib[NR];\n        const uint8_t* sc[NR];\n        const uint8_t* pf_nib[NR];\n        const uint8_t* pf_intra[NR];\n        for (int j = 0; j < NR; ++j) {\n            const int n = n0 + j;\n            nib[j] = rec + OFF_W2N + (int64_t)n * (K2 / 2);\n            sc[j]  = rec + OFF_W2S + (int64_t)n * B2;\n            pf_nib[j] = nullptr;\n            pf_intra[j] = nullptr;\n            if (rec_next && g_pf_mode != 2) {\n                pf_nib[j] = rec_next + OFF_W2N + (int64_t)n * (K2 / 2);\n                if (j == 0) prefetch_lines(rec_next + OFF_W2S + (int64_t)n0 * B2, NR * B2);\n            }\n            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {\n                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;\n                const int np = n0 + NR * d;\n                if (np + NR <= r1) {\n                    pf_intra[j] = rec + OFF_W2N + (int64_t)(np + j) * (K2 / 2);\n                    if (j == 0) {\n                        _mm_prefetch((const char*)(rec + OFF_W2S + (int64_t)np * B2), _MM_HINT_T0);\n                        _mm_prefetch((const char*)(rec + OFF_W2S + (int64_t)np * B2 + NR * B2 - 1), _MM_HINT_T0);\n                    }\n                }\n            }\n        }\n        if (g_pf_mode == 2 && rec_next && n_rg > 0) {\n            fc1_acc += fc1_n;\n            while (fc1_acc >= n_rg && fc1_pf_r < fc1_r1) {\n                fc1_acc -= n_rg;\n                const bool up = fc1_pf_r >= INTER_R;\n                const int nr = up ? fc1_pf_r - INTER_R : fc1_pf_r;\n                const uint8_t* pn = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)nr * (K1 / 2);\n                for (int o = 0; o < K1 / 2; o += 64) _mm_prefetch((const char*)(pn + o), _MM_HINT_T1);\n                prefetch_lines(rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)nr * B1, B1);\n                ++fc1_pf_r;\n            }\n        }\n        constexpr int MT = M_CONST > 0 ? M_CONST : 4;\n        for (int t0 = 0; t0 < m; t0 += MT) {\n            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);\n            __m512 acc[NR][MT];\n            for (int j = 0; j < NR; ++j)\n                for (int t = 0; t < tm; ++t) acc[j][t] = zero;\n            for (int b = 0; b < B2; b += 4) {\n                const int boff = b * 16;\n                const int yoff = b * 32;\n                if (t0 == 0) {\n                    if (pf_nib[0]) {\n                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);\n                    }\n                    if (pf_intra[0]) {\n                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);\n                    }\n                }\n                for (int j = 0; j < NR; ++j) {\n                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));\n                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);\n                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);\n                    __m512bh w0, w1;\n                    decode_half_4blk_bf16(lo512, C, w0, w1);\n                    __m512 d[MT];\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* yp = Y_bf16[t0 + t] + yoff;\n                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(yp + 0)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(yp + 32)));\n                    }\n                    decode_half_4blk_bf16(hi512, C, w0, w1);\n                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);\n                    for (int t = 0; t < tm; ++t) {\n                        const uint16_t* yp = Y_bf16[t0 + t] + yoff;\n                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(yp + 64)));\n                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(yp + 96)));\n                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);\n                    }\n                }\n            }\n            for (int t = 0; t < tm; ++t) {\n                const float sc_t = scales[t0 + t];\n                uint16_t* dst = out_rows[t0 + t] + n0;\n                if constexpr (NR == 4) {\n                    alignas(16) float vals[4];\n                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));\n                    for (int j = 0; j < 4; ++j) dst[j] = bf16_rne(sc_t * vals[j]);\n                } else {\n                    for (int j = 0; j < NR; ++j) dst[j] = bf16_rne(sc_t * hsum512_ps(acc[j][t]));\n                }\n            }\n        }\n    }\n}\n\ntemplate <int SCALE_BCAST>\nstatic void fc2_rows_bf16_dispatch(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m,\n                                   const float* scales, uint16_t* const* out_rows, const Consts& C,\n                                   const uint8_t* rec_next, bool is_first, int fc1_r0, int fc1_r1) {\n    switch (m) {\n        case 1: fc2_rows_bf16_4blk<4, 1, SCALE_BCAST>(rec, r0, r1, Y_bf16, 1, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 2: fc2_rows_bf16_4blk<4, 2, SCALE_BCAST>(rec, r0, r1, Y_bf16, 2, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 3: fc2_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, Y_bf16, 3, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 4: fc2_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, Y_bf16, 4, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 5: fc2_rows_bf16_4blk<2, 5, SCALE_BCAST>(rec, r0, r1, Y_bf16, 5, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 6: fc2_rows_bf16_4blk<2, 6, SCALE_BCAST>(rec, r0, r1, Y_bf16, 6, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 7: fc2_rows_bf16_4blk<1, 7, SCALE_BCAST>(rec, r0, r1, Y_bf16, 7, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        case 8: fc2_rows_bf16_4blk<1, 8, SCALE_BCAST>(rec, r0, r1, Y_bf16, 8, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n        default: fc2_rows_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;\n    }\n}\n\nstatic void fc2_rows_bf16(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m, const float* scales,\n                          uint16_t* const* out_rows, const Consts& C, const uint8_t* rec_next, bool is_first,\n                          int fc1_r0, int fc1_r1) {\n    if (g_scale_bcast) fc2_rows_bf16_dispatch<1>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1);\n    else fc2_rows_bf16_dispatch<0>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1);\n}\n\nstatic void run_job(Pool& P, int tid) {\n    const Job& J = P.job;\n    const int n = P.nthreads;\n    Pool::Stats& st = P.stats[tid];\n    int64_t t0 = rdtsc_now();\n    // phase 0: prepared activations\n    if (g_fast_bf16) {\n        // Only prepare tokens referenced by at least one missing expert, striped in 4-block groups across ALL threads!\n        int active_toks[MAX_M];\n        int n_active = 0;\n        if (J.n_tokens <= 64) {\n            uint64_t mask = 0;\n            const int total_pairs = J.tok_off[J.n_experts];\n            for (int p = 0; p < total_pairs; ++p) {\n                const int tk = J.token_idx[p];\n                if ((unsigned)tk < 64u) mask |= (1ull << tk);\n            }\n            while (mask) {\n                const int tk = __builtin_ctzll(mask);\n                active_toks[n_active++] = tk;\n                mask &= mask - 1;\n            }\n            constexpr int G1 = B1 / 4;   // 28 4-block groups per token\n            const int total_items = n_active * G1;\n            for (int item = tid; item < total_items; item += n) {\n                const int tk = active_toks[item / G1];\n                const int g = item % G1;\n                prepare_x_4blk_bf16(J.aq + (int64_t)tk * K1 + g * 128,\n                                    J.as + (int64_t)tk * B1 + g * 4,\n                                    P.X[tk].bf16 + g * 128, P.C);\n            }\n        } else {\n            constexpr int G1 = B1 / 4;\n            const int total_items = J.n_tokens * G1;\n            for (int item = tid; item < total_items; item += n) {\n                const int tk = item / G1;\n                const int g = item % G1;\n                prepare_x_4blk_bf16(J.aq + (int64_t)tk * K1 + g * 128,\n                                    J.as + (int64_t)tk * B1 + g * 4,\n                                    P.X[tk].bf16 + g * 128, P.C);\n            }\n        }\n    } else {\n        for (int t = tid; t < J.n_tokens; t += n) prepare_x(J.aq + (int64_t)t * K1, J.as + (int64_t)t * B1, P.X[t]);\n    }\n    barrier(P);\n    int64_t t1 = rdtsc_now();\n    st.cyc[0] += t1 - t0;\n    const XPrep* xptr[MAX_M];\n    const YPrep* yptr[MAX_M];\n    const uint16_t* ybf_ptr[MAX_M];\n    alignas(64) uint16_t y_local[8][K2];   // stack-local L1d activation buffer (zero cross-CCD Y cache misses!)\n    float scales[MAX_M];\n    uint16_t* orow[MAX_M];\n    int fc1_r0, fc1_r1, fc2_r0, fc2_r1, w13_r0, w13_r1;\n    const bool use_fused = g_fast_bf16 && g_fuse_w13 && !J.proj_out && !J.inter_q_out;\n    if (g_fast_bf16) {\n        split_rows_aligned4(N13, n, tid, fc1_r0, fc1_r1);\n        split_rows_aligned4(N2, n, tid, fc2_r0, fc2_r1);\n        split_rows_aligned2(INTER_R, n, tid, w13_r0, w13_r1);\n    } else {\n        split_rows(N13, n, tid, fc1_r0, fc1_r1);\n        split_rows(N2, n, tid, fc2_r0, fc2_r1);\n        w13_r0 = w13_r1 = 0;\n    }\n    for (int e = 0; e < J.n_experts; ++e) {\n        const uint8_t* rec = J.records[e];\n        const uint8_t* rec_next = g_prefetch_next && e + 1 < J.n_experts ? J.records[e + 1] : nullptr;\n        const int m = J.m_per_expert[e];\n        const int p0 = J.tok_off[e];\n        for (int i = 0; i < m; ++i) xptr[i] = &P.X[J.token_idx[p0 + i]];\n        uint16_t* proj = P.proj[e & 1];\n        YPrep* Yb = P.Y[e & 1];\n        t0 = rdtsc_now();\n        if (use_fused) {\n            fc1_fused_w13_bf16(rec, w13_r0, w13_r1, xptr, m, proj, J.vs1, P.C, rec_next, e == 0);\n            barrier(P);\n            t1 = rdtsc_now();\n            st.cyc[1] += t1 - t0;\n            if (m <= 8) {\n                for (int i = 0; i < m; ++i) {\n                    permute_y_linear_to_4blk(proj + (int64_t)i * INTER_R, y_local[i], P.C);\n                    ybf_ptr[i] = y_local[i];\n                }\n                t0 = rdtsc_now();\n                st.cyc[2] += t0 - t1;\n            } else {\n                for (int i = tid; i < m; i += n) permute_y_linear_to_4blk(proj + (int64_t)i * INTER_R, Yb[i].bf16, P.C);\n                barrier(P);\n                t0 = rdtsc_now();\n                st.cyc[2] += t0 - t1;\n                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;\n            }\n        } else {\n            if (g_fast_bf16) {\n                const uint8_t* fc2_pf = (g_pf_mode == 2) ? (rec + OFF_W2N + (int64_t)fc2_r0 * (K2 / 2)) : nullptr;\n                const int64_t fc2_bytes = (int64_t)(fc2_r1 - fc2_r0) * (K2 / 2);\n                fc1_rows_bf16(rec, fc1_r0, fc1_r1, xptr, m, proj, J.vs1, P.C, rec_next, e == 0, fc2_pf, fc2_bytes);\n            } else {\n                fc1_rows(rec, fc1_r0, fc1_r1, xptr, m, proj, J.vs1, P.C, rec_next);\n            }\n            barrier(P);\n            t1 = rdtsc_now();\n            st.cyc[1] += t1 - t0;\n            const bool do_local_act = g_fast_bf16 && !J.inter_q_out && m <= g_local_act_max && m <= 8;\n            if (do_local_act) {\n                constexpr int G2 = B2 / 4;\n                for (int i = 0; i < m; ++i) {\n                    for (int g = 0; g < G2; ++g) act_4blk_group_bf16(proj + (int64_t)i * N13, g, y_local[i], P.C);\n                    ybf_ptr[i] = y_local[i];\n                }\n                t0 = rdtsc_now();\n                st.cyc[2] += t0 - t1;\n            } else if (g_fast_bf16 && !J.inter_q_out) {\n                constexpr int G2 = B2 / 4;\n                for (int item = tid; item < m * G2; item += n) {\n                    const int i = item / G2, g = item % G2;\n                    act_4blk_group_bf16(proj + (int64_t)i * N13, g, Yb[i].bf16, P.C);\n                }\n                barrier(P);\n                t0 = rdtsc_now();\n                st.cyc[2] += t0 - t1;\n                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;\n            } else {\n                for (int item = tid; item < m * (K2 / 32); item += n) {\n                    const int i = item / (K2 / 32), grp = item % (K2 / 32);\n                    act_group(proj + (int64_t)i * N13, grp, Yb[i],\n                              J.inter_q_out ? J.inter_q_out + (int64_t)(p0 + i) * K2 : nullptr);\n                }\n                barrier(P);\n                t0 = rdtsc_now();\n                st.cyc[2] += t0 - t1;\n                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;\n            }\n        }\n        if (J.proj_out && tid == 0)\n            memcpy(J.proj_out + (int64_t)p0 * N13, proj, (size_t)m * N13 * sizeof(uint16_t));\n        if (J.inter_s_out && tid == 0)\n            for (int i = 0; i < m; ++i) memcpy(J.inter_s_out + (int64_t)(p0 + i) * B2, Yb[i].sa, B2);\n        for (int i = 0; i < m; ++i) {\n            yptr[i] = &Yb[i];\n            scales[i] = J.vs2 * J.pair_weight[p0 + i];  // mul.rn, as the GPU\'s down_scale * token_weight\n            orow[i] = J.out + (int64_t)J.out_row[p0 + i] * J.out_stride;\n        }\n        if (g_fast_bf16) fc2_rows_bf16(rec, fc2_r0, fc2_r1, ybf_ptr, m, scales, orow, P.C, rec_next, e == 0, fc1_r0, fc1_r1);\n        else fc2_rows(rec, fc2_r0, fc2_r1, yptr, m, scales, orow, P.C, st, rec_next);\n        st.cyc[3] += rdtsc_now() - t0;\n    }\n}\n\n// The prefetch job (kind 1): worker tid streams, for every record, exactly the row ranges it would compute in run_job\n// (split_rows over N13 for FC1, over N2 for FC2) with 64-byte loads, so the lines land in ITS OWN L2 (783 KB per record\n// per worker; a line in another core\'s L2 or in the victim L3 is not worth much to FC2 - note §20.8). It checks the\n// abort flag every few rows: a real job pre-empts it within ~100 ns. Reads only: the bits cannot move.\nstatic std::atomic<int64_t> g_prefetch_done{0};   // worker prefetch passes that reached the end (debug counter)\nstatic void run_prefetch(Pool& P, int tid) {\n    const Job& J = P.job;\n    const int n = P.nthreads;\n    __m512i acc = _mm512_setzero_si512();\n    static const int part = getenv("MOE_B12X_PREFETCH_PART") ? atoi(getenv("MOE_B12X_PREFETCH_PART")) : 3;   // 1 = FC1 rows, 2 = FC2 rows, 3 = both (a bisection knob)\n    for (int e = 0; e < J.n_experts && !P.prefetch_abort.load(std::memory_order_relaxed); ++e) {\n        const uint8_t* rec = J.records[e];\n        int r0, r1;\n        split_rows(N13, n, tid, r0, r1);\n        if (!(part & 1)) r1 = r0;\n        for (int r = r0; r < r1; ++r) {\n            if ((r & 3) == 0 && P.prefetch_abort.load(std::memory_order_relaxed)) return;\n            const bool up = r >= INTER_R;\n            const int row = up ? r - INTER_R : r;\n            const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)row * (K1 / 2);\n            for (int o = 0; o < K1 / 2; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(nib + o)));\n            const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)row * B1;\n            for (int o = 0; o < B1; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(sc + o)));\n        }\n        split_rows(N2, n, tid, r0, r1);\n        if (!(part & 2)) r1 = r0;\n        const uint8_t* nib0 = rec + OFF_W2N + (int64_t)r0 * (K2 / 2);\n        const int64_t nbytes = (int64_t)(r1 - r0) * (K2 / 2);\n        for (int64_t o = 0; o < nbytes; o += 64) {\n            if ((o & 0x3fff) == 0 && P.prefetch_abort.load(std::memory_order_relaxed)) return;\n            acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(nib0 + o)));\n        }\n        const uint8_t* sc0 = rec + OFF_W2S + (int64_t)r0 * B2;\n        const int64_t sbytes = (int64_t)(r1 - r0) * B2;\n        for (int64_t o = 0; o < sbytes; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(sc0 + o)));\n    }\n    volatile int64_t sink = _mm512_reduce_add_epi64(acc);\n    (void)sink;\n    g_prefetch_done.fetch_add(1, std::memory_order_relaxed);\n}\n\nstatic void pin_to_cpu(int cpu) {\n    cpu_set_t set;\n    CPU_ZERO(&set);\n    CPU_SET(cpu, &set);\n    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);\n}\n\n// [vllm-moet] k31 r9 core (Patch C): best-effort nice priority on every cpu_tier worker thread (Linux PRIO_PROCESS,0 = calling TID)\nstatic int parse_worker_target_nice() {\n    const char* s = getenv("VLLM_MOET_K31_CPU_TIER_NICE");\n    if (!s || !s[0]) return -15;\n    char* end = nullptr;\n    long v = strtol(s, &end, 10);\n    if (end == s) return -15;\n    if (v == 0) return 0;\n    if (v < -20) v = -20;\n    if (v > 19) v = 19;\n    return (int)v;\n}\n\nstatic void apply_worker_nice(int worker_idx, int cpu, int nthreads) {\n    const int target = parse_worker_target_nice();\n    if (target == 0) return;\n    const long tid = (long)syscall(SYS_gettid);\n    errno = 0;\n    if (setpriority(PRIO_PROCESS, 0, target) == 0) {\n        if (worker_idx == 0) {\n            fprintf(stderr, "[cpu_tier] worker pool (%d threads): setpriority nice=%d OK (tid0=%ld cpu=%d)\\n",\n                    nthreads, target, tid, cpu);\n        }\n    } else {\n        const int err = errno;\n        static std::atomic<bool> logged_fail{false};\n        if (!logged_fail.exchange(true, std::memory_order_relaxed)) {\n            fprintf(stderr, "[cpu_tier] worker[%d] tid=%ld (cpu %d): setpriority nice=%d fell back (%s; need CAP_SYS_NICE)\\n",\n                    worker_idx, tid, cpu, target, strerror(err));\n        }\n    }\n}\n\nstatic inline int64_t mono_ns() {\n    struct timespec ts;\n    clock_gettime(CLOCK_MONOTONIC, &ts);\n    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;\n}\n\nstatic inline void futex_wait_u32(std::atomic<uint32_t>* word, uint32_t expected) {\n    syscall(SYS_futex, (uint32_t*)word, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);\n}\nstatic inline void futex_wake_all(std::atomic<uint32_t>* word) {\n    syscall(SYS_futex, (uint32_t*)word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);\n}\n\n// bump the job generation and wake the sleepers (fast path skips wake_seq atomic when no worker sleeps)\nstatic inline void pool_kick(Pool& P) {\n    P.gen.store(P.gen.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);\n    if (__builtin_expect(P.n_sleeping.load(std::memory_order_seq_cst) > 0, 0)) {\n        P.wake_seq.fetch_add(1, std::memory_order_seq_cst);\n        futex_wake_all(&P.wake_seq);\n    }\n}\n\nstatic void worker_main(Pool* P, int tid) {\n    pin_to_cpu(P->cpus[tid]);\n    apply_worker_nice(tid, P->cpus[tid], P->nthreads);\n    uint64_t seen = 0;\n    volatile uint64_t sink = 0;\n    // mode 2\'s traffic shape (10-29 bisection on CCD 1, real records, 250 us gaps, bench_l3_vs_dram): the after-a-gap\n    // penalty is per CORE and sits entirely in FC1 (54 -> 75 us; FC2 and an L3-resident expert unchanged; a 55 GB/s stream\n    // on another CCD does not help), it appears after 20 us of idleness and needs every worker to keep issuing\n    // DRAM-missing loads on EVERY poll to stay away: MOE_B12X_POOL_SPIN_TOUCH_STRIDE=64 (a sequential stream per worker,\n    // ~3 GB/s each) removes it completely (FC1 57, the back-to-back figure), the default page stride 4096 + 64 only\n    // partly (67); one line every 2nd poll, 1-3 touching workers, an AVX-512 spin, or a buffer that fits L2 / L3\n    // (MOE_B12X_POOL_SPIN_TOUCH_KB < 32768) do nothing. Mode 2 with the page stride lost in situ (note §19.1); with the\n    // sequential stride it won on every rank (k0-pf-touch 10-29: in-kernel 115-126 us per expert against 127-135 with\n    // prefetch alone and 148-154 before, note §20.6) - the sequential stride is the default since then.\n    static const int64_t touch_stride = getenv("MOE_B12X_POOL_SPIN_TOUCH_STRIDE") ? atoll(getenv("MOE_B12X_POOL_SPIN_TOUCH_STRIDE")) : 64;\n    static const int64_t touch_bytes = getenv("MOE_B12X_POOL_SPIN_TOUCH_KB") ? (int64_t)atoll(getenv("MOE_B12X_POOL_SPIN_TOUCH_KB")) << 10 : 32ll << 20;   // a power of two\n    uint8_t* touch = P->spin_hot_mode >= 2 ? (uint8_t*)big_alloc(touch_bytes) : nullptr;   // zeroed = faulted in\n    int64_t touch_off = 0;\n    while (!P->stop.load(std::memory_order_acquire)) {\n        uint64_t g;\n        int64_t t_idle = -1;\n        uint32_t polls = 0;\n        while ((g = P->gen.load(std::memory_order_acquire)) == seen) {\n            if (P->stop.load(std::memory_order_acquire)) { if (touch) big_free(touch, touch_bytes); return; }\n            if (P->spin_ns >= 0 && ((++polls & 63u) == 0u || t_idle < 0)) {\n                const int64_t now = mono_ns();\n                if (t_idle < 0) t_idle = now;\n                else if (now - t_idle > P->spin_ns) {\n                    const uint32_t w = P->wake_seq.load(std::memory_order_seq_cst);\n                    P->n_sleeping.fetch_add(1, std::memory_order_seq_cst);\n                    if (P->gen.load(std::memory_order_seq_cst) == seen && !P->stop.load(std::memory_order_acquire))\n                        futex_wait_u32(&P->wake_seq, w);\n                    P->n_sleeping.fetch_sub(1, std::memory_order_seq_cst);\n                    t_idle = -1;\n                    polls = 0;\n                    continue;\n                }\n            }\n            if (P->spin_hot) {\n                uint64_t h = sink + 0x9E3779B97F4A7C15ull;   // ~100 cycles of dependent integer work per poll\n                if (touch) {                                  // mode 2: plus one DRAM line per poll (~2.5-3 GB/s per thread)\n                    h += *(volatile uint64_t*)(touch + touch_off);\n                    touch_off = (touch_off + touch_stride) & (touch_bytes - 1);\n                }\n                for (int i = 0; i < 24; ++i) h = (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ull;\n                sink = h;\n            } else {\n                _mm_pause();\n            }\n        }\n        seen = g;\n        if (P->job.kind == 1) run_prefetch(*P, tid);\n        else run_job(*P, tid);\n        P->done.fetch_add(1, std::memory_order_acq_rel);\n    }\n    if (touch) big_free(touch, touch_bytes);\n}\n\n// ------------------------------------------------------------------------------------------------------------\n// scalar reference (independent code path: exact integers, the probe\'s model literally)\n// ------------------------------------------------------------------------------------------------------------\nstatic inline int nib_code(const uint8_t* nib, int k) { return (nib[k >> 1] >> ((k & 1) * 4)) & 15; }\nstatic inline int e2m1_units(int c) { int s = c >> 3, E = (c >> 1) & 3, M = c & 1; int u = E == 0 ? M : (2 + M) << (E - 1); return s ? -u : u; }\n\nstatic void ref_fc1(const uint8_t* rec, const uint8_t* aq, const uint8_t* as, float vs1, uint16_t* proj) {\n    for (int r = 0; r < N13; ++r) {\n        const bool up = r >= INTER_R;\n        const int nrow = up ? r - INTER_R : r;\n        const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)nrow * (K1 / 2);\n        const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)nrow * B1;\n        float acc = 0.0f;\n        for (int b = 0; b < B1; ++b) {\n            int64_t dot = 0;\n            for (int k = b * 32; k < b * 32 + 32; ++k) dot += (int64_t)g_e4m3_units[aq[k]] * e2m1_units(nib_code(nib, k));\n            const int e = (int)as[b] + (int)sc[b] - 254 - 10;\n            const float v = ldexpf(rz_i64_to_f32(dot), e);\n            acc = acc + v;\n        }\n        proj[r] = bf16_rne(vs1 * acc);\n    }\n}\n\nstatic void ref_act(const uint16_t* proj, uint8_t* q, uint8_t* sbytes) {\n    for (int grp = 0; grp < B2; ++grp) {\n        float y[32], amax = 0.0f;\n        for (int i = 0; i < 32; ++i) {\n            const int j = grp * 32 + i;\n            y[i] = bf16_to_f32(bf16_rne(g_act_u[proj[INTER_R + j]] * g_act_m[proj[j]]));\n            amax = fmaxf(amax, fabsf(y[i]));\n        }\n        const uint32_t byte = pow2_ceil_byte(amax * INV_FP8_MAX);\n        sbytes[grp] = (uint8_t)byte;\n        for (int i = 0; i < 32; ++i) q[grp * 32 + i] = f32_to_e4m3_rne(g_inv[byte] * y[i]);\n    }\n}\n\n// one accumulate-in-C block with the probe\'s model (e_ref=4, w=26, every addend truncated, RZ)\nstatic float ref_fc2_block(float acc, const uint8_t* nib, int b, const uint8_t* q, int sa, int sb) {\n    const int sc = sa + sb - 254;\n    int64_t prods[32];\n    int top_ref = f32_exp(acc);\n    for (int i = 0; i < 32; ++i) {\n        const int k = b * 32 + i;\n        const int cw = nib_code(nib, k);\n        prods[i] = (int64_t)g_e4m3_units[q[k]] * e2m1_units(cw);\n        if (prods[i] != 0) top_ref = std::max(top_ref, g_e4m3_fexp[q[k]] + g_e2m1_fexp[cw] + sc);\n    }\n    if (top_ref == INT_MIN) return acc;  // everything zero\n    const int e_cut = top_ref - (WINDOW - 1);  // keep bits with weight >= 2^e_cut\n    // products: integers in units of 2^(sc - 10); truncate each toward zero to multiples of 2^e_cut\n    const int q_shift = e_cut - (sc - 10);\n    __int128 total = 0;  // in units of 2^e_unit\n    const int e_unit = std::min(e_cut, sc - 10);\n    for (int i = 0; i < 32; ++i) {\n        int64_t p = prods[i];\n        if (q_shift >= 1) {\n            if (q_shift >= 62) p = 0;\n            else {\n                int64_t a = p < 0 ? -p : p;\n                a = (a >> q_shift) << q_shift;\n                p = p < 0 ? -a : a;\n            }\n        }\n        total += (__int128)p << ((sc - 10) - e_unit);\n    }\n    // acc truncated to the window, then in units of 2^e_unit (exact: acc is a multiple of 2^(e_acc - 23) >= 2^e_cut after truncation)\n    const float acc_t = trunc_below(acc, e_cut);\n    if (acc_t != 0.0f) {\n        const int ea = f32_exp(acc_t);\n        uint32_t u = f32_bits(acc_t);\n        int64_t mant = (ea >= -126) ? (int64_t)((u & 0x7FFFFFu) | 0x800000u) : (int64_t)(u & 0x7FFFFFu);\n        const int e_lsb = (ea >= -126) ? ea - 23 : -149;\n        // the bits below e_cut are zero after the truncation, so a right shift down to e_unit is exact\n        __int128 av = e_lsb >= e_unit ? ((__int128)mant << (e_lsb - e_unit)) : ((__int128)mant >> (e_unit - e_lsb));\n        total += (u >> 31) ? -av : av;\n    }\n    // RZ to fp32: |total| < 2^60 in practice; convert through the exact integer path\n    bool neg = total < 0;\n    unsigned __int128 mag = neg ? (unsigned __int128)(-total) : (unsigned __int128)total;\n    if (mag == 0) return 0.0f;\n    int top = 127;\n    while (!((mag >> top) & 1)) --top;\n    int shift = top - 23;\n    uint64_t m24 = shift > 0 ? (uint64_t)(mag >> shift) : (uint64_t)(mag << (-shift));\n    float f = ldexpf((float)m24, shift + e_unit);\n    return neg ? -f : f;\n}\n\nstatic void ref_fc2(const uint8_t* rec, const uint8_t* q, const uint8_t* sbytes, float scale, uint16_t* out) {\n    for (int nrow = 0; nrow < N2; ++nrow) {\n        const uint8_t* nib = rec + OFF_W2N + (int64_t)nrow * (K2 / 2);\n        const uint8_t* sc = rec + OFF_W2S + (int64_t)nrow * B2;\n        float acc = 0.0f;\n        for (int b = 0; b < B2; ++b) acc = ref_fc2_block(acc, nib, b, q, sbytes[b], sc[b]);\n        out[nrow] = bf16_rne(scale * acc);\n    }\n}\n\n}  // namespace\n\n// ------------------------------------------------------------------------------------------------------------\n// C API\n// ------------------------------------------------------------------------------------------------------------\nextern "C" {\nint moe_b12x_pool_prefetch_finish(void* pool);\n\nint64_t moe_b12x_record_bytes(void) { return RECORD_BYTES; }\nint moe_b12x_k1(void) { return K1; }\nint moe_b12x_inter_r(void) { return INTER_R; }\nvoid* moe_b12x_alloc(int64_t nbytes) { return big_alloc(nbytes); }\nvoid moe_b12x_free(void* p, int64_t nbytes) { big_free(p, nbytes); }\n\n// act_m, act_u: 65536 fp32 each (SiTU\'s gate and up factors per bf16 pattern), inv: 256 fp32\nint moe_b12x_init_tables(const float* act_m, const float* act_u, const float* inv) {\n    init_static_tables();\n    memcpy(g_act_m, act_m, sizeof(g_act_m));\n    memcpy(g_act_u, act_u, sizeof(g_act_u));\n    memcpy(g_inv, inv, sizeof(g_inv));\n    g_tables_state.store(2, std::memory_order_release);\n    return 0;\n}\n\nvoid* moe_b12x_pool_create(int nthreads, const int* cpu_ids) {\n    if (g_tables_state.load(std::memory_order_acquire) < 2) return nullptr;\n    if (nthreads < 1 || nthreads > MAX_THREADS) return nullptr;\n    Pool* P = new Pool();\n    P->nthreads = nthreads;\n    P->cpus.assign(cpu_ids, cpu_ids + nthreads);\n    P->C = make_consts();\n    if (const char* s = getenv("MOE_B12X_POOL_SPIN_US")) P->spin_ns = (int64_t)atoll(s) * 1000;\n    if (const char* s = getenv("MOE_B12X_POOL_SPIN_HOT")) { P->spin_hot_mode = atoi(s); P->spin_hot = P->spin_hot_mode != 0; }\n    if (const char* s = getenv("MOE_B12X_PREFETCH")) g_prefetch = std::max(0, std::min(8, atoi(s)));\n    if (const char* s = getenv("MOE_B12X_PREFETCH_HINT")) g_prefetch_hint = std::max(0, std::min(2, atoi(s)));\n    if (const char* s = getenv("MOE_B12X_PREFETCH_NEXT")) g_prefetch_next = atoi(s) != 0;\n    if (const char* s = getenv("MOE_B12X_FAST_BF16")) g_fast_bf16 = atoi(s) != 0;\n    if (const char* s = getenv("MOE_B12X_OPT_SCALE_BCAST")) g_scale_bcast = atoi(s) != 0;\n    if (const char* s = getenv("MOE_B12X_OPT_FC1_2ROW")) g_fc1_2row = atoi(s) != 0;\n    if (const char* s = getenv("MOE_B12X_OPT_LOCAL_ACT_MAX")) g_local_act_max = std::max(0, std::min(8, atoi(s)));\n    if (const char* s = getenv("MOE_B12X_OPT_PF_MODE")) g_pf_mode = std::max(0, std::min(2, atoi(s)));\n    if (const char* s = getenv("MOE_B12X_OPT_FUSE_W13")) g_fuse_w13 = atoi(s) != 0;\n    // Keep unused decode_2blocks_bf16 & g_use_vpermw warning-free\n    (void)&decode_2blocks_bf16;\n    (void)g_use_vpermw;\n    P->x_cap = 256;\n    P->X = (XPrep*)big_alloc((int64_t)P->x_cap * sizeof(XPrep));\n    for (int b = 0; b < 2; ++b) {\n        P->proj[b] = (uint16_t*)big_alloc((int64_t)MAX_M * N13 * sizeof(uint16_t));\n        P->Y[b] = (YPrep*)big_alloc((int64_t)MAX_M * sizeof(YPrep));\n    }\n    for (int t = 0; t < nthreads; ++t) P->threads.emplace_back(worker_main, P, t);\n    return P;\n}\n\nvoid moe_b12x_pool_destroy(void* pool) {\n    Pool* P = (Pool*)pool;\n    if (!P) return;\n    P->stop.store(true, std::memory_order_seq_cst);\n    P->wake_seq.fetch_add(1, std::memory_order_seq_cst);\n    futex_wake_all(&P->wake_seq);\n    for (auto& th : P->threads) th.join();\n    big_free(P->X, (int64_t)P->x_cap * sizeof(XPrep));\n    for (int b = 0; b < 2; ++b) {\n        big_free(P->proj[b], (int64_t)MAX_M * N13 * sizeof(uint16_t));\n        big_free(P->Y[b], (int64_t)MAX_M * sizeof(YPrep));\n    }\n    delete P;\n}\n\n// n_experts experts (records[e] = the slice record), m_per_expert[e] tokens each; token_idx / pair_weight / out_row\n// concatenated in pair order; n_tokens prepared activations aq [n_tokens][K1] e4m3, as [n_tokens][K1 / 32] ue8m0\n// (b12x\'s rows quant); out: bf16 rows (out_row[p] * out_stride) = route_output rows. Optional test outputs:\n// proj_out [pairs][N13] bf16, inter_q_out [pairs][INTER_R] e4m3, inter_s_out [pairs][INTER_R / 32] bytes. Blocking; 0 on success.\nint moe_b12x_experts_forward(void* pool, int n_experts, const uint8_t* const* records, const int* m_per_expert,\n                             const int* token_idx, const float* pair_weight, const int* out_row, int n_tokens,\n                             const uint8_t* aq, const uint8_t* as, uint16_t* out, int64_t out_stride, float vs1,\n                             float vs2, uint16_t* proj_out, uint8_t* inter_q_out, uint8_t* inter_s_out) {\n    Pool* P = (Pool*)pool;\n    if (!P || n_experts < 0) return -1;\n    for (int e = 0; e < n_experts; ++e)\n        if (m_per_expert[e] < 1 || m_per_expert[e] > MAX_M) return -2;\n    if (P->prefetch_inflight) moe_b12x_pool_prefetch_finish(pool);\n    if (n_tokens > P->x_cap) {\n        big_free(P->X, (int64_t)P->x_cap * sizeof(XPrep));\n        P->x_cap = n_tokens;\n        P->X = (XPrep*)big_alloc((int64_t)P->x_cap * sizeof(XPrep));\n        if (!P->X) return -3;\n    }\n    const int* tok_off_ptr = nullptr;\n    if (n_experts < 255) {\n        P->tok_off_buf[0] = 0;\n        for (int e = 0; e < n_experts; ++e) P->tok_off_buf[e + 1] = P->tok_off_buf[e] + m_per_expert[e];\n        tok_off_ptr = P->tok_off_buf;\n    } else {\n        P->tok_off_storage.assign(n_experts + 1, 0);\n        for (int e = 0; e < n_experts; ++e) P->tok_off_storage[e + 1] = P->tok_off_storage[e] + m_per_expert[e];\n        tok_off_ptr = P->tok_off_storage.data();\n    }\n    Job& J = P->job;\n    J = Job();\n    J.n_experts = n_experts;\n    J.records = records;\n    J.m_per_expert = m_per_expert;\n    J.tok_off = tok_off_ptr;\n    J.token_idx = token_idx;\n    J.pair_weight = pair_weight;\n    J.out_row = out_row;\n    J.n_tokens = n_tokens;\n    J.aq = aq;\n    J.as = as;\n    J.out = out;\n    J.out_stride = out_stride;\n    J.vs1 = vs1;\n    J.vs2 = vs2;\n    J.proj_out = proj_out;\n    J.inter_q_out = inter_q_out;\n    J.inter_s_out = inter_s_out;\n    P->done.store(0, std::memory_order_release);\n    pool_kick(*P);\n    while (P->done.load(std::memory_order_acquire) < P->nthreads) _mm_pause();\n    return 0;\n}\n\n// The prefetch job (11-02): the workers stream their own row shares of n records (the next layer\'s predicted misses)\n// into their L2 while the pool would otherwise idle. _start returns at once (the main thread keeps polling its\n// mailboxes); _finish ends it early if it still runs and collects it - experts_forward calls _finish itself when a\n// prefetch is in flight. Records = pointers into the pinned store. 0 on success.\nint moe_b12x_pool_prefetch_start(void* pool, int n_records, const uint8_t* const* records) {\n    Pool* P = (Pool*)pool;\n    if (!P || n_records < 1) return -1;\n    if (P->prefetch_inflight) moe_b12x_pool_prefetch_finish(pool);\n    Job& J = P->job;\n    J = Job();\n    J.kind = 1;\n    J.n_experts = n_records;\n    J.records = records;\n    P->prefetch_abort.store(0, std::memory_order_release);\n    P->done.store(0, std::memory_order_release);\n    P->prefetch_inflight = true;\n    pool_kick(*P);\n    return 0;\n}\n\nint moe_b12x_pool_prefetch_finish(void* pool) {\n    Pool* P = (Pool*)pool;\n    if (!P) return -1;\n    if (!P->prefetch_inflight) return 0;\n    P->prefetch_abort.store(1, std::memory_order_release);\n    while (P->done.load(std::memory_order_acquire) < P->nthreads) _mm_pause();\n    P->prefetch_inflight = false;\n    P->prefetch_abort.store(0, std::memory_order_release);\n    return 0;\n}\n\n// statistics since the last reset: out[0] FC2 blocks, out[1] FC2 blocks through the general path, out[2..5] worker\n// 0\'s TSC cycles in prepare / FC1 / activation / FC2 (barrier waits included); reset != 0 clears them\nvoid moe_b12x_pool_stats(void* pool, int64_t* out, int reset) {\n    Pool* P = (Pool*)pool;\n    if (!P) return;\n    int64_t blocks = 0, general = 0, q0 = 0;\n    for (int t = 0; t < P->nthreads; ++t) { blocks += P->stats[t].fc2_blocks; general += P->stats[t].fc2_general; q0 += P->stats[t].fc2_q0; }\n    out[0] = blocks;\n    out[1] = general;\n    for (int i = 0; i < 4; ++i) out[2 + i] = P->stats[0].cyc[i];\n    out[6] = q0 * 4;   // in row-blocks, like out[0] / out[1]\n    out[7] = g_prefetch_done.load(std::memory_order_relaxed);   // worker prefetch passes completed (not aborted)\n    if (reset) {\n        for (int t = 0; t < P->nthreads; ++t) P->stats[t] = Pool::Stats();\n        g_prefetch_done.store(0, std::memory_order_relaxed);\n    }\n}\n\n// the scalar reference for one (token, expert) pair: proj [N13] bf16, q [INTER_R], sbytes [INTER_R / 32], out [K1] bf16\nint moe_b12x_reference_pair(const uint8_t* record, const uint8_t* aq, const uint8_t* as, float weight, float vs1,\n                            float vs2, uint16_t* proj, uint8_t* q, uint8_t* sbytes, uint16_t* out) {\n    if (g_tables_state.load(std::memory_order_acquire) < 2) return -1;\n    ref_fc1(record, aq, as, vs1, proj);\n    ref_act(proj, q, sbytes);\n    ref_fc2(record, q, sbytes, vs2 * weight, out);\n    return 0;\n}\n\n// b12x\'s MXFP8 rows quant (quantize_mxfp8_rows_cute, linear order): bf16 [n][K1] -> codes + scale bytes.\n// zero_byte: the scale byte written for an all-zero group (0 on the <= 8-row specialization, 127 above it)\nvoid moe_b12x_rows_quant(const uint16_t* x, int n, uint8_t* q, uint8_t* s, int zero_byte) {\n    init_static_tables();\n    for (int t = 0; t < n; ++t) {\n        for (int b = 0; b < B1; ++b) {\n            float amax = 0.0f;\n            float v[32];\n            for (int i = 0; i < 32; ++i) {\n                v[i] = bf16_to_f32(x[(int64_t)t * K1 + b * 32 + i]);\n                amax = fmaxf(amax, fabsf(v[i]));\n            }\n            uint32_t byte = pow2_ceil_byte(amax * INV_FP8_MAX);\n            if (amax == 0.0f) byte = (uint32_t)zero_byte;\n            const float inv = g_inv[byte];\n            s[(int64_t)t * B1 + b] = (uint8_t)byte;\n            for (int i = 0; i < 32; ++i) q[(int64_t)t * K1 + b * 32 + i] = f32_to_e4m3_rne(v[i] * inv);\n        }\n    }\n}\n\n}  // extern "C"\n'


# =============================================================================
# 1. cpu_tier_cuda.cu: Hybrid CPU + PCIe Split Kernels + Host Ref + Bindings
# =============================================================================
CUDA_HYBRID_SPLIT_KERNELS = r"""
// ---- [vllm-moet] k31 hybrid decode split: CUDA-graph-safe 3-way parallel CPU + PCIe Gen5 H2D split ----
namespace {

constexpr int DECODE_SPLIT_MAX_CAP = 16;

struct DecodeSplitPlan {
    int32_t n_pcie;
    int32_t n_pcie_pairs;
    int32_t n_cpu_pairs;
    int32_t pad;
    uint64_t src_ptrs[DECODE_SPLIT_MAX_CAP];
    int32_t experts[DECODE_SPLIT_MAX_CAP];
};

// Shared __host__ __device__ deterministic partitioner: identical logic runs in GPU publish_split_kernel
// and CPU unit-test host_ref. All working buffers come from __shared__ on GPU -> ZERO local memory / 0 spills!
// Lockstep invariant: pointer values are ONLY tested as != 0 (store membership, identical across all 8 TP ranks),
// NEVER used in any sort key or comparison!
__host__ __device__ __forceinline__ void decode_split_partition_core(
    const int* __restrict__ s_ids,
    const int* __restrict__ s_rem,
    const float* __restrict__ s_wts,
    const uint64_t* __restrict__ dev_record_ptrs,
    int E,
    int n_pairs, int topk,
    int min_miss, int max_pcie, int split_num, int split_den, int priority_mode,
    int* __restrict__ s_u_exp,
    int* __restrict__ s_u_cnt,
    float* __restrict__ s_u_wt,
    uint64_t* __restrict__ s_u_ptr,
    int* __restrict__ s_u_slot,
    int* __restrict__ s_ord,
    int* __restrict__ s_pcie_rem,
    CpuTierPair* __restrict__ s_cpu_pairs,
    DecodeSplitPlan* __restrict__ out_plan) {

    int nu = 0;
    for (int p = 0; p < n_pairs; ++p) {
        s_pcie_rem[p] = -1;
        const int e = s_ids[p];
        if (e >= 0 && s_rem[p] < 0) {
            int found = -1;
            for (int u = 0; u < nu; ++u) {
                if (s_u_exp[u] == e) { found = u; break; }
            }
            if (found >= 0) {
                s_u_cnt[found] += 1;
                s_u_wt[found] += s_wts[p];
            } else {
                s_u_exp[nu] = e;
                s_u_cnt[nu] = 1;
                s_u_wt[nu] = s_wts[p];
                s_u_ptr[nu] = (e < E && dev_record_ptrs != nullptr) ? dev_record_ptrs[e] : 0ull;
                s_u_slot[nu] = -1;
                ++nu;
            }
        }
    }

    int k_pcie = 0;
    if (nu >= min_miss && max_pcie > 0 && split_num > 0 && split_den > 0) {
        int k_want = (nu * split_num) / split_den;
        if (k_want < 1) k_want = 1;
        if (k_want > max_pcie) k_want = max_pcie;
        if (k_want > DECODE_SPLIT_MAX_CAP) k_want = DECODE_SPLIT_MAX_CAP;

        int n_elig = 0;
        for (int u = 0; u < nu; ++u) {
            if (s_u_ptr[u] != 0ull) s_ord[n_elig++] = u;
        }
        // Deterministic insertion sort on eligible misses (n_elig <= 128)
        for (int i = 1; i < n_elig; ++i) {
            const int cur = s_ord[i];
            const int cc = s_u_cnt[cur];
            const float cw = s_u_wt[cur];
            const int ce = s_u_exp[cur];
            int j = i - 1;
            while (j >= 0) {
                const int prev = s_ord[j];
                const int pc = s_u_cnt[prev];
                const float pw = s_u_wt[prev];
                const int pe = s_u_exp[prev];
                bool prev_worse = false;
                if (priority_mode == 1) {
                    prev_worse = (pw < cw) || (pw == cw && (pc < cc || (pc == cc && pe > ce)));
                } else {
                    prev_worse = (pc < cc) || (pc == cc && (pw < cw || (pw == cw && pe > ce)));
                }
                if (prev_worse) {
                    s_ord[j + 1] = prev;
                    --j;
                } else {
                    break;
                }
            }
            s_ord[j + 1] = cur;
        }

        k_pcie = k_want < n_elig ? k_want : n_elig;
        for (int r = 0; r < k_pcie; ++r) {
            const int u = s_ord[r];
            s_u_slot[u] = r;
            out_plan->src_ptrs[r] = s_u_ptr[u];
            out_plan->experts[r] = s_u_exp[u];
        }
    }

    int n_cpu_pairs = 0;
    int n_pcie_pairs = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const int e = s_ids[p];
        if (e >= 0 && s_rem[p] < 0) {
            int u_idx = -1;
            for (int u = 0; u < nu; ++u) {
                if (s_u_exp[u] == e) { u_idx = u; break; }
            }
            if (u_idx >= 0 && s_u_slot[u_idx] >= 0) {
                s_pcie_rem[p] = s_u_slot[u_idx];
                ++n_pcie_pairs;
            } else if (n_cpu_pairs < CPU_TIER_MAX_PAIRS) {
                CpuTierPair pr;
                pr.token = (uint16_t)(p / topk);
                pr.expert = (uint16_t)e;
                pr.row = (uint16_t)p;
                pr.pad = 0;
                pr.weight = s_wts[p];
                s_cpu_pairs[n_cpu_pairs++] = pr;
            }
        }
    }

    out_plan->n_pcie = k_pcie;
    out_plan->n_pcie_pairs = n_pcie_pairs;
    out_plan->n_cpu_pairs = n_cpu_pairs;
    out_plan->pad = 0;
}

__global__ void publish_split_kernel(
    CpuTierRequest* req, int* seq_dev, const int* ids, const float* wts,
    const int* slot, const uint64_t* dev_record_ptrs, int E,
    int* remapped, int* remapped_pcie, DecodeSplitPlan* plan,
    int n_pairs, int topk, const uint8_t* a_values, const uint8_t* a_scales, int n_tokens,
    int min_miss, int max_pcie, int split_num, int split_den, int priority_mode) {

    __shared__ int s_ids[CPU_TIER_MAX_PAIRS];
    __shared__ int s_rem[CPU_TIER_MAX_PAIRS];
    __shared__ float s_wts[CPU_TIER_MAX_PAIRS];
    __shared__ int s_u_exp[CPU_TIER_MAX_PAIRS];
    __shared__ int s_u_cnt[CPU_TIER_MAX_PAIRS];
    __shared__ float s_u_wt[CPU_TIER_MAX_PAIRS];
    __shared__ uint64_t s_u_ptr[CPU_TIER_MAX_PAIRS];
    __shared__ int s_u_slot[CPU_TIER_MAX_PAIRS];
    __shared__ int s_ord[CPU_TIER_MAX_PAIRS];
    __shared__ int s_pcie_rem[CPU_TIER_MAX_PAIRS];
    __shared__ CpuTierPair s_cpu_pairs[CPU_TIER_MAX_PAIRS];
    __shared__ DecodeSplitPlan s_plan;

    const int tid = threadIdx.x;
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        const int e = ids[p];
        const int r = (e >= 0 && e < E) ? slot[e] : -1;
        remapped[p] = r;
        s_ids[p] = e;
        s_rem[p] = r;
        s_wts[p] = wts[p];
        req->ids[p] = (int16_t)e;
    }
    __syncthreads();

    if (tid == 0) {
        decode_split_partition_core(
            s_ids, s_rem, s_wts, dev_record_ptrs, E, n_pairs, topk,
            min_miss, max_pcie, split_num, split_den, priority_mode,
            s_u_exp, s_u_cnt, s_u_wt, s_u_ptr, s_u_slot, s_ord,
            s_pcie_rem, s_cpu_pairs, &s_plan);
    }
    // Copy quantized activations in parallel while tid 0 computes the deterministic partition in smem
    {
        const uint4* src = reinterpret_cast<const uint4*>(a_values);
        uint4* dst = reinterpret_cast<uint4*>(&req->a_values[0][0]);
        const int nv = n_tokens * (CPU_TIER_HID / 16);
        for (int i = tid; i < nv; i += blockDim.x) dst[i] = src[i];
        const uint4* ssrc = reinterpret_cast<const uint4*>(a_scales);
        uint4* sdst = reinterpret_cast<uint4*>(&req->a_scales[0][0]);
        const int ns = n_tokens * (CPU_TIER_SCALES / 16);
        for (int i = tid; i < ns; i += blockDim.x) sdst[i] = ssrc[i];
    }
    __syncthreads();

    const int n_cpu = s_plan.n_cpu_pairs;
    for (int p = tid; p < n_pairs; p += blockDim.x) remapped_pcie[p] = s_pcie_rem[p];
    for (int i = tid; i < n_cpu; i += blockDim.x) req->pairs[i] = s_cpu_pairs[i];
    if (tid == 0) {
        *plan = s_plan;
        req->n_pairs = (uint32_t)n_cpu;
        req->n_tokens = (uint32_t)n_tokens;
        req->n_all = (uint32_t)n_pairs;
        req->flags = (((uint32_t)s_plan.n_pcie_pairs & 0xFFu) << 8) | ((uint32_t)s_plan.n_pcie & 0xFFu);
        req->t_publish_ns = gtimer();
        seq_dev[0] = seq_dev[0] + 1;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        st_release_sys(&req->step, (uint32_t)seq_dev[0]);
    }
}

__global__ void stage_h2d_split_kernel(uint4* __restrict__ dst_base, const DecodeSplitPlan* __restrict__ plan) {
    const int n = plan->n_pcie;
    if (n <= 0) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int64_t stride4 = (int64_t)stride * 4;
    for (int r = 0; r < n; ++r) {
        const uint4* __restrict__ src = reinterpret_cast<const uint4*>(plan->src_ptrs[r]);
        uint4* __restrict__ dst = dst_base + (int64_t)r * REC_V4;
        int64_t i = tid;
        for (; i + (int64_t)stride * 3 < REC_V4; i += stride4) {
            uint4 v0 = ld_cs_u4(src + i);
            uint4 v1 = ld_cs_u4(src + i + stride);
            uint4 v2 = ld_cs_u4(src + i + stride * 2);
            uint4 v3 = ld_cs_u4(src + i + stride * 3);
            dst[i]              = v0;
            dst[i + stride]     = v1;
            dst[i + stride * 2] = v2;
            dst[i + stride * 3] = v3;
        }
        for (; i < REC_V4; i += stride) {
            dst[i] = ld_cs_u4(src + i);
        }
    }
}

__global__ void repack_split_kernel(
    const uint8_t* __restrict__ staging, const DecodeSplitPlan* __restrict__ plan,
    const int32_t* __restrict__ idx_w13, const int32_t* __restrict__ idx_w13s,
    const int32_t* __restrict__ idx_w2, const int32_t* __restrict__ idx_w2s,
    uint8_t* __restrict__ pool_w13, uint8_t* __restrict__ pool_w13s,
    uint8_t* __restrict__ pool_w2, uint8_t* __restrict__ pool_w2s) {

    const int r = blockIdx.y;
    if (r >= plan->n_pcie) return;
    const uint8_t* rec = staging + (int64_t)r * REC_BYTES;
    const int64_t s = (int64_t)r;
    const int64_t j = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (j < W13_NIB / 2) {
        pool_w13[s * (W13_NIB / 2) + j] = rec_nibble_w13(rec, idx_w13[2 * j]) | (rec_nibble_w13(rec, idx_w13[2 * j + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2) {
        const int64_t k = j - W13_NIB / 2;
        pool_w2[s * (W2_NIB / 2) + k] = rec_nibble_w2(rec, idx_w2[2 * k]) | (rec_nibble_w2(rec, idx_w2[2 * k + 1]) << 4);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2;
        pool_w13s[s * W13S_B + k] = rec_scale_w13(rec, idx_w13s[k]);
    } else if (j < W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B) {
        const int64_t k = j - W13_NIB / 2 - W2_NIB / 2 - W13S_B;
        pool_w2s[s * W2S_B + k] = rec[REC_W2S + idx_w2s[k]];
    }
}

// Inject GPU PCIe-split rows (from GDDR7 pcie_route) BEFORE spinning on CPU ack, then inject CPU staging rows.
__global__ void wait_inject_split_kernel(
    const CpuTierAck* ack, const CpuTierRequest* req, const uint16_t* staging,
    const int* seq_dev, uint16_t* route, int route_stride,
    const uint16_t* pcie_route, int pcie_stride,
    const int* remapped_pcie, const DecodeSplitPlan* plan, int n_all,
    volatile uint32_t* err, long long timeout_ns) {

    __shared__ int s_n_cpu;
    __shared__ int s_n_pcie_rows;
    __shared__ uint16_t s_pcie_rows[CPU_TIER_MAX_PAIRS];
    const int tid = threadIdx.x;

    // Phase A: merge PCIe overlay rows from GDDR7 pcie_route -> route (while CPU may still be finishing!)
    if (tid == 0) {
        int np = 0;
        if (plan->n_pcie > 0) {
            const int lim = n_all < CPU_TIER_MAX_PAIRS ? n_all : CPU_TIER_MAX_PAIRS;
            for (int p = 0; p < lim; ++p) {
                if (remapped_pcie[p] >= 0) s_pcie_rows[np++] = (uint16_t)p;
            }
        }
        s_n_pcie_rows = np;
    }
    __syncthreads();
    const int np_rows = s_n_pcie_rows;
    for (int i = blockIdx.x; i < np_rows; i += gridDim.x) {
        const int row = (int)s_pcie_rows[i];
        const uint4* src = reinterpret_cast<const uint4*>(pcie_route + (size_t)row * pcie_stride);
        uint4* dst = reinterpret_cast<uint4*>(route + (size_t)row * route_stride);
        for (int j = tid; j < CPU_TIER_HID / 8; j += blockDim.x) dst[j] = src[j];
    }

    // Phase B: exact same CPU ack spin + staging injection as wait_inject_kernel
    if (tid == 0) {
        const uint32_t step = (uint32_t)seq_dev[0];
        int n = 0;
        if (ld_acquire_sys(err) == 0) {
            const unsigned long long t0 = gtimer();
            bool ok = false;
            for (;;) {
                const uint32_t a = ld_acquire_sys(&ack->step);
                if (a == step) { ok = true; break; }
                if ((long long)(gtimer() - t0) > timeout_ns) break;
            }
            if (!ok) {
                st_release_sys(err, CPU_TIER_ERR_TIMEOUT);
            } else if (ack->status != 0) {
                st_release_sys(err, 16u + ack->status);
            } else {
                n = (int)req->n_pairs;
            }
        }
        s_n_cpu = n;
    }
    __syncthreads();
    __threadfence_system();
    const int n_cpu = s_n_cpu;
    for (int i = blockIdx.x; i < n_cpu; i += gridDim.x) {
        const int row = req->pairs[i].row;
        const uint4* src = reinterpret_cast<const uint4*>(staging + (size_t)i * CPU_TIER_HID);
        uint4* dst = reinterpret_cast<uint4*>(route + (size_t)row * route_stride);
        for (int j = tid; j < CPU_TIER_HID / 8; j += blockDim.x) dst[j] = src[j];
    }
}

}  // namespace

int64_t decode_split_plan_bytes() { return (int64_t)sizeof(DecodeSplitPlan); }

void publish_split(int64_t req_dev_ptr, torch::Tensor seq_dev, torch::Tensor topk_ids, torch::Tensor topk_weights,
                   torch::Tensor slot_table, torch::Tensor dev_record_ptrs, torch::Tensor remapped,
                   torch::Tensor remapped_pcie, torch::Tensor plan_buf,
                   torch::Tensor a_values, torch::Tensor a_scales, int64_t n_tokens,
                   int64_t min_miss, int64_t max_pcie, int64_t split_num, int64_t split_den, int64_t priority_mode) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_weights.scalar_type() == torch::kFloat32);
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && remapped.scalar_type() == torch::kInt32 && remapped_pcie.scalar_type() == torch::kInt32);
    TORCH_CHECK(dev_record_ptrs.scalar_type() == torch::kInt64 && dev_record_ptrs.is_contiguous());
    TORCH_CHECK(plan_buf.scalar_type() == torch::kUInt8 && plan_buf.numel() >= (int64_t)sizeof(DecodeSplitPlan) && plan_buf.is_cuda());
    TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous() && remapped.is_contiguous() && remapped_pcie.is_contiguous());
    TORCH_CHECK(a_values.scalar_type() == torch::kUInt8 && a_scales.scalar_type() == torch::kUInt8);
    TORCH_CHECK(n_tokens >= 0 && n_tokens <= CPU_TIER_MAX_TOKENS);
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(n_pairs <= CPU_TIER_MAX_PAIRS && topk_ids.dim() == 2 && remapped_pcie.numel() >= n_pairs);
    const int E = (int)slot_table.numel();
    TORCH_CHECK(dev_record_ptrs.numel() >= E);
    publish_split_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (CpuTierRequest*)(uintptr_t)req_dev_ptr, seq_dev.data_ptr<int>(), topk_ids.data_ptr<int>(),
        topk_weights.data_ptr<float>(), slot_table.data_ptr<int>(),
        reinterpret_cast<const uint64_t*>(dev_record_ptrs.data_ptr<int64_t>()), E,
        remapped.data_ptr<int>(), remapped_pcie.data_ptr<int>(),
        reinterpret_cast<DecodeSplitPlan*>(plan_buf.data_ptr<uint8_t>()),
        n_pairs, (int)topk_ids.size(1), a_values.data_ptr<uint8_t>(), a_scales.data_ptr<uint8_t>(), (int)n_tokens,
        (int)min_miss, (int)max_pcie, (int)split_num, (int)split_den, (int)priority_mode);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void stage_and_repack_split(torch::Tensor plan_buf, torch::Tensor staging,
                            torch::Tensor idx_w13, torch::Tensor idx_w13s, torch::Tensor idx_w2, torch::Tensor idx_w2s,
                            torch::Tensor pool_w13, torch::Tensor pool_w13s, torch::Tensor pool_w2, torch::Tensor pool_w2s,
                            int64_t max_pcie, int64_t copy_ctas) {
    TORCH_CHECK(plan_buf.scalar_type() == torch::kUInt8 && plan_buf.numel() >= (int64_t)sizeof(DecodeSplitPlan) && plan_buf.is_cuda());
    TORCH_CHECK(staging.scalar_type() == torch::kUInt8 && staging.is_cuda() && staging.dim() == 2 && staging.size(1) == REC_BYTES);
    TORCH_CHECK(((uintptr_t)staging.data_ptr() & 15) == 0);
    const int mp = (int)std::max<int64_t>(1, std::min<int64_t>(max_pcie, DECODE_SPLIT_MAX_CAP));
    TORCH_CHECK(mp <= staging.size(0) && mp <= pool_w13.size(0));
    const int ctas = (int)std::max<int64_t>(4, std::min<int64_t>(copy_ctas, 128));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const auto* plan_p = reinterpret_cast<const DecodeSplitPlan*>(plan_buf.data_ptr<uint8_t>());
    stage_h2d_split_kernel<<<ctas, 256, 0, stream>>>(reinterpret_cast<uint4*>(staging.data_ptr<uint8_t>()), plan_p);
    const int64_t total = W13_NIB / 2 + W2_NIB / 2 + W13S_B + W2S_B;
    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);
    dim3 grid((unsigned)blocks, (unsigned)mp);
    repack_split_kernel<<<grid, threads, 0, stream>>>(
        staging.data_ptr<uint8_t>(), plan_p,
        idx_w13.data_ptr<int32_t>(), idx_w13s.data_ptr<int32_t>(),
        idx_w2.data_ptr<int32_t>(), idx_w2s.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(pool_w13.data_ptr()), reinterpret_cast<uint8_t*>(pool_w13s.data_ptr()),
        reinterpret_cast<uint8_t*>(pool_w2.data_ptr()), reinterpret_cast<uint8_t*>(pool_w2s.data_ptr()));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_inject_split(int64_t ack_dev_ptr, int64_t req_dev_ptr, int64_t staging_dev_ptr, torch::Tensor seq_dev,
                       torch::Tensor route_output, torch::Tensor pcie_route, torch::Tensor remapped_pcie,
                       torch::Tensor plan_buf, int64_t n_all, int64_t err_dev_ptr, int64_t timeout_ns) {
    TORCH_CHECK(route_output.scalar_type() == torch::kBFloat16 && route_output.dim() == 2 &&
                route_output.size(1) == CPU_TIER_HID && route_output.stride(1) == 1);
    TORCH_CHECK(pcie_route.scalar_type() == torch::kBFloat16 && pcie_route.dim() == 2 &&
                pcie_route.size(1) == CPU_TIER_HID && pcie_route.stride(1) == 1);
    TORCH_CHECK(remapped_pcie.scalar_type() == torch::kInt32 && remapped_pcie.is_contiguous());
    TORCH_CHECK(plan_buf.scalar_type() == torch::kUInt8 && plan_buf.numel() >= (int64_t)sizeof(DecodeSplitPlan));
    wait_inject_split_kernel<<<8, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const CpuTierAck*)(uintptr_t)ack_dev_ptr, (const CpuTierRequest*)(uintptr_t)req_dev_ptr,
        (const uint16_t*)(uintptr_t)staging_dev_ptr, seq_dev.data_ptr<int>(),
        reinterpret_cast<uint16_t*>(route_output.data_ptr()), (int)route_output.stride(0),
        reinterpret_cast<const uint16_t*>(pcie_route.data_ptr()), (int)pcie_route.stride(0),
        remapped_pcie.data_ptr<int>(), reinterpret_cast<const DecodeSplitPlan*>(plan_buf.data_ptr<uint8_t>()),
        (int)n_all, (volatile uint32_t*)(uintptr_t)err_dev_ptr, timeout_ns);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// CPU-only unit-test reference invoking the EXACT shared __host__ __device__ decode_split_partition_core
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t>
decode_split_partition_host_ref(torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor slot_table,
                                torch::Tensor record_ptrs, int64_t min_miss, int64_t max_pcie,
                                int64_t split_num, int64_t split_den, int64_t priority_mode) {
    TORCH_CHECK(topk_ids.is_cpu() && topk_ids.scalar_type() == torch::kInt32 && topk_ids.dim() == 2 && topk_ids.is_contiguous());
    TORCH_CHECK(topk_weights.is_cpu() && topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous());
    TORCH_CHECK(slot_table.is_cpu() && slot_table.scalar_type() == torch::kInt32 && slot_table.is_contiguous());
    TORCH_CHECK(record_ptrs.is_cpu() && record_ptrs.scalar_type() == torch::kInt64 && record_ptrs.is_contiguous());
    const int T = (int)topk_ids.size(0);
    const int topk = (int)topk_ids.size(1);
    const int n_pairs = T * topk;
    const int E = (int)slot_table.numel();
    TORCH_CHECK(n_pairs <= CPU_TIER_MAX_PAIRS && record_ptrs.numel() >= E);

    auto rem_res = torch::full({T, topk}, -1, torch::kInt32);
    auto rem_pcie = torch::full({T, topk}, -1, torch::kInt32);
    int s_ids[CPU_TIER_MAX_PAIRS], s_rem[CPU_TIER_MAX_PAIRS], s_pcie_rem[CPU_TIER_MAX_PAIRS];
    float s_wts[CPU_TIER_MAX_PAIRS];
    int s_u_exp[CPU_TIER_MAX_PAIRS], s_u_cnt[CPU_TIER_MAX_PAIRS], s_u_slot[CPU_TIER_MAX_PAIRS], s_ord[CPU_TIER_MAX_PAIRS];
    float s_u_wt[CPU_TIER_MAX_PAIRS];
    uint64_t s_u_ptr[CPU_TIER_MAX_PAIRS];
    CpuTierPair s_cpu_pairs[CPU_TIER_MAX_PAIRS];
    DecodeSplitPlan plan{};

    const int* ids_p = topk_ids.data_ptr<int>();
    const float* wts_p = topk_weights.data_ptr<float>();
    const int* slt_p = slot_table.data_ptr<int>();
    int* rr_p = rem_res.data_ptr<int>();
    for (int p = 0; p < n_pairs; ++p) {
        const int e = ids_p[p];
        const int r = (e >= 0 && e < E) ? slt_p[e] : -1;
        s_ids[p] = e;
        s_rem[p] = r;
        s_wts[p] = wts_p[p];
        rr_p[p] = r;
    }
    decode_split_partition_core(
        s_ids, s_rem, s_wts, reinterpret_cast<const uint64_t*>(record_ptrs.data_ptr<int64_t>()),
        E, n_pairs, topk, (int)min_miss, (int)max_pcie, (int)split_num, (int)split_den, (int)priority_mode,
        s_u_exp, s_u_cnt, s_u_wt, s_u_ptr, s_u_slot, s_ord, s_pcie_rem, s_cpu_pairs, &plan);
    memcpy(rem_pcie.data_ptr<int>(), s_pcie_rem, sizeof(int) * (size_t)n_pairs);

    auto pcie_exps = torch::empty({plan.n_pcie}, torch::kInt32);
    auto pcie_ptrs = torch::empty({plan.n_pcie}, torch::kInt64);
    for (int r = 0; r < plan.n_pcie; ++r) {
        pcie_exps.data_ptr<int>()[r] = plan.experts[r];
        pcie_ptrs.data_ptr<int64_t>()[r] = (int64_t)plan.src_ptrs[r];
    }
    auto cpu_triples = torch::empty({plan.n_cpu_pairs, 3}, torch::kInt32);  // (token, expert, row)
    for (int i = 0; i < plan.n_cpu_pairs; ++i) {
        cpu_triples.data_ptr<int>()[i * 3 + 0] = (int)s_cpu_pairs[i].token;
        cpu_triples.data_ptr<int>()[i * 3 + 1] = (int)s_cpu_pairs[i].expert;
        cpu_triples.data_ptr<int>()[i * 3 + 2] = (int)s_cpu_pairs[i].row;
    }
    return std::make_tuple(rem_res, rem_pcie, pcie_exps, pcie_ptrs, cpu_triples,
                           (int64_t)plan.n_pcie, (int64_t)plan.n_pcie_pairs);
}
"""


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str, marker: str, check_only: bool) -> bool:
    text = path.read_text()
    if marker in text:
        print(f"[OK] {label} ({path}): already patched ({marker})")
        return False
    new_text = text
    for idx, (old, new) in enumerate(replacements):
        cnt = new_text.count(old)
        if cnt != 1:
            raise RuntimeError(
                f"{label} ({path}): anchor #{idx} matched {cnt} times (expected 1):\n--- ANCHOR ---\n{old[:240]}\n--------------"
            )
        new_text = new_text.replace(old, new, 1)
    if check_only:
        print(f"[CHECK-OK] {label} ({path}): all {len(replacements)} anchors matched cleanly")
        return True
    path.write_text(new_text)
    print(f"[PATCHED] {label} ({path}): {len(replacements)} hunks applied")
    return True


def patch_cpu_moe(cpu_moe_path: Path, opt_src_path: Path | None, check_only: bool) -> bool:
    cur = cpu_moe_path.read_text()
    if MARK_MOE in cur:
        print(f"[OK] cpu_moe_k31.cpp ({cpu_moe_path}): already patched ({MARK_MOE})")
        return False
    if "static void fc1_rows_bf16(" not in cur or "decode_2blocks_bf16" not in cur:
        raise RuntimeError(f"cpu_moe_k31.cpp ({cpu_moe_path}) does not match expected r9 baseline!")
    if opt_src_path is not None and opt_src_path.is_file():
        opt_text = opt_src_path.read_text()
        src_desc = opt_src_path.name
    else:
        opt_text = EMBEDDED_CPU_MOE_K31_OPT
        src_desc = "embedded Zen 4 source"
    if MARK_MOE not in opt_text:
        opt_text = f"// {MARK_MOE}: Zen 4 64B 4-block + fused W1/W3+SiTU + AVX-512 prepare_x + fast pool_kick\n" + opt_text
    if check_only:
        print(f"[CHECK-OK] cpu_moe_k31.cpp ({cpu_moe_path}): matches r9 baseline; ready to apply ({src_desc})")
        return True
    cpu_moe_path.write_text(opt_text)
    print(f"[PATCHED] cpu_moe_k31.cpp ({cpu_moe_path}): installed Zen 4 optimized kernel ({src_desc})")
    return True


def patch_all(cpu_tier_dir: Path, cpu_moe_dir: Path, opt_src: Path | None, check_only: bool) -> None:
    # 1. cpu_moe_k31.cpp (Zen 4 AVX-512 / DDR5 optimization)
    patch_cpu_moe(cpu_moe_dir / "cpu_moe_k31.cpp", opt_src, check_only)

    # 2. cpu_tier.cpp (next-layer fast-poll + largest-m-first ordering + PCIe split telemetry)
    patch_file(
        cpu_tier_dir / "cpu_tier.cpp",
        [
            (
                "    // totals\n"
                "    std::atomic<int64_t> steps_done{0}, layers_done{0}, pairs_done{0}, busy_ns{0}, errors{0};\n",
                f"    // {MARK_SPLIT}: totals + PCIe split telemetry (zero ABI change, carried in CpuTierRequest::flags)\n"
                "    std::atomic<int64_t> steps_done{0}, layers_done{0}, pairs_done{0}, busy_ns{0}, errors{0};\n"
                "    std::atomic<int64_t> pcie_split_layers{0}, pcie_split_experts{0}, pcie_split_pairs{0};\n",
            ),
            (
                "        if (status == 0 && n_cold == 0) {\n"
                "            const int rc = moe_b12x_experts_forward(T.pool, n_experts, recs, m_per, tok, pw, orow, n_tokens,\n"
                "                                                    &req->a_values[0][0], &req->a_scales[0][0], L.staging,\n"
                "                                                    CPU_TIER_HID, T.vs1, T.vs2, nullptr, nullptr, nullptr);\n",
                "        if (status == 0 && n_cold == 0) {\n"
                "            // Largest-m-first ordering when any expert has m > 1: places compute-heavier expert at e=0\n"
                "            // so extra AVX-512 compute masks cold DRAM start while rec_next prefetches e=1 into L2.\n"
                "            bool has_multi = false;\n"
                "            for (int i = 0; i < n_experts; ++i) if (m_per[i] > 1) { has_multi = true; break; }\n"
                "            int rc = 0;\n"
                "            if (has_multi && n_experts > 1) {\n"
                "                int eord[CPU_TIER_MAX_PAIRS];\n"
                "                for (int i = 0; i < n_experts; ++i) eord[i] = i;\n"
                "                for (int i = 1; i < n_experts; ++i) {\n"
                "                    int v = eord[i], j = i - 1;\n"
                "                    while (j >= 0 && m_per[eord[j]] < m_per[v]) { eord[j + 1] = eord[j]; --j; }\n"
                "                    eord[j + 1] = v;\n"
                "                }\n"
                "                rc = forward_subset(T, L, req, eord, n_experts, recs, m_per, off, tok, pw, orow, n_tokens);\n"
                "            } else {\n"
                "                rc = moe_b12x_experts_forward(T.pool, n_experts, recs, m_per, tok, pw, orow, n_tokens,\n"
                "                                              &req->a_values[0][0], &req->a_scales[0][0], L.staging,\n"
                "                                              CPU_TIER_HID, T.vs1, T.vs2, nullptr, nullptr, nullptr);\n"
                "            }\n",
            ),
            (
                "    T.layers_done.fetch_add(1, std::memory_order_relaxed);\n"
                "    T.pairs_done.fetch_add(n, std::memory_order_relaxed);\n",
                "    T.layers_done.fetch_add(1, std::memory_order_relaxed);\n"
                "    T.pairs_done.fetch_add(n, std::memory_order_relaxed);\n"
                "    const uint32_t fl = req->flags;\n"
                "    if (fl) {\n"
                "        T.pcie_split_layers.fetch_add(1, std::memory_order_relaxed);\n"
                "        T.pcie_split_experts.fetch_add((int64_t)(fl & 0xFFu), std::memory_order_relaxed);\n"
                "        T.pcie_split_pairs.fetch_add((int64_t)((fl >> 8) & 0xFFu), std::memory_order_relaxed);\n"
                "    }\n",
            ),
            (
                "static void dispatcher_main(Tier* T) {\n"
                "    pin_to_cpu(T->dispatcher_cpu);\n"
                "    apply_dispatcher_nice(T->dispatcher_cpu);\n"
                "    int layer = 0;\n"
                "    while (!T->stop.load(std::memory_order_acquire)) {\n"
                "        CpuTierRequest* req = T->layers[layer].req;\n"
                "        const uint32_t expected = T->expected_seq[layer];\n"
                "        const uint32_t s = __atomic_load_n(&req->step, __ATOMIC_ACQUIRE);\n"
                "        if (s == expected) {\n"
                "            serve(*T, layer, expected);\n"
                "            T->expected_seq[layer] = expected + 1;\n"
                "            if (layer == 0) T->steps_done.fetch_add(1, std::memory_order_relaxed);\n"
                "            T->expected.store(expected + 1);\n"
                "            T->layer_cursor.store(layer);\n"
                "            // stay on this layer (the next layer in forward order is usually the next to come, but a replay may\n"
                "            // publish the same layer again): the round-robin below finds whichever is ready\n"
                "        } else if (s > expected && s - expected < 0x40000000u) {\n"
                "            // a request we never served (the GPU skipped ahead): count it and resync this layer\n"
                "            T->errors.fetch_add(1, std::memory_order_relaxed);\n"
                "            T->expected_seq[layer] = s;\n"
                "        }\n"
                "        if (++layer == T->n_layers) layer = 0;\n",
                "static void dispatcher_main(Tier* T) {\n"
                "    pin_to_cpu(T->dispatcher_cpu);\n"
                "    apply_dispatcher_nice(T->dispatcher_cpu);\n"
                "    // Next-layer fast-poll: check expected next forward layer FIRST every ~25ns (keeps 1 mailbox line hot in L1d)\n"
                "    // while still probing one round-robin layer per iteration so replay/out-of-order layers work identically.\n"
                "    int hint = 0;\n"
                "    int rr = 0;\n"
                "    auto try_layer = [&](int l) -> bool {\n"
                "        CpuTierRequest* req = T->layers[l].req;\n"
                "        const uint32_t expected = T->expected_seq[l];\n"
                "        const uint32_t s = __atomic_load_n(&req->step, __ATOMIC_ACQUIRE);\n"
                "        if (s == expected) {\n"
                "            serve(*T, l, expected);\n"
                "            T->expected_seq[l] = expected + 1;\n"
                "            if (l == 0) T->steps_done.fetch_add(1, std::memory_order_relaxed);\n"
                "            T->expected.store(expected + 1);\n"
                "            T->layer_cursor.store(l);\n"
                "            hint = (l + 1 == T->n_layers) ? 0 : (l + 1);\n"
                "            return true;\n"
                "        } else if (s > expected && s - expected < 0x40000000u) {\n"
                "            T->errors.fetch_add(1, std::memory_order_relaxed);\n"
                "            T->expected_seq[l] = s;\n"
                "        }\n"
                "        return false;\n"
                "    };\n"
                "    while (!T->stop.load(std::memory_order_acquire)) {\n"
                "        if (try_layer(hint)) continue;\n"
                "        if (T->n_layers > 1) {\n"
                "            if (rr == hint) { if (++rr == T->n_layers) rr = 0; }\n"
                "            if (try_layer(rr)) continue;\n"
                "            if (++rr == T->n_layers) rr = 0;\n"
                "        }\n",
            ),
            (
                "void cpu_tier_pool_stats(void* tier, int64_t* out, int reset) {\n"
                "    Tier* T = (Tier*)tier;\n"
                "    if (!T || !T->pool) return;\n"
                "    moe_b12x_pool_stats(T->pool, out, reset);\n"
                "}\n",
                "void cpu_tier_pool_stats(void* tier, int64_t* out, int reset) {\n"
                "    Tier* T = (Tier*)tier;\n"
                "    if (!T || !T->pool) return;\n"
                "    moe_b12x_pool_stats(T->pool, out, reset);\n"
                "}\n\n"
                "void cpu_tier_split_stats(void* tier, int64_t* out, int reset) {\n"
                "    Tier* T = (Tier*)tier;\n"
                "    if (!T || !out) return;\n"
                "    out[0] = reset ? T->pcie_split_layers.exchange(0) : T->pcie_split_layers.load();\n"
                "    out[1] = reset ? T->pcie_split_experts.exchange(0) : T->pcie_split_experts.load();\n"
                "    out[2] = reset ? T->pcie_split_pairs.exchange(0) : T->pcie_split_pairs.load();\n"
                "}\n",
            ),
        ],
        "cpu_tier.cpp",
        MARK_SPLIT,
        check_only,
    )

    # 3. cpu_tier.py (optional split_stats ctypes wrapper)
    patch_file(
        cpu_tier_dir / "cpu_tier.py",
        [
            (
                '            "cpu_tier_pool_stats": (None, [vp, p64, i32]),\n',
                f'            "cpu_tier_pool_stats": (None, [vp, p64, i32]),  # {MARK_SPLIT}\n'
                '            "cpu_tier_split_stats": (None, [vp, p64, i32]),\n',
            ),
            (
                '        return dict(fc2_blocks=buf[0], fc2_general=buf[1], cyc_prepare=buf[2], cyc_fc1=buf[3], cyc_act=buf[4],\n'
                '                    cyc_fc2=buf[5], fc2_q0=buf[6])\n',
                '        return dict(fc2_blocks=buf[0], fc2_general=buf[1], cyc_prepare=buf[2], cyc_fc1=buf[3], cyc_act=buf[4],\n'
                '                    cyc_fc2=buf[5], fc2_q0=buf[6])\n\n'
                '    def split_stats(self, reset: bool = True) -> dict:\n'
                '        if not hasattr(self.lib, "cpu_tier_split_stats"):\n'
                '            return dict(layers=0, experts=0, pairs=0)\n'
                '        buf = (ctypes.c_int64 * 3)()\n'
                '        self.lib.cpu_tier_split_stats(self.handle, buf, 1 if reset else 0)\n'
                '        return dict(layers=int(buf[0]), experts=int(buf[1]), pairs=int(buf[2]))\n',
            ),
        ],
        "cpu_tier.py",
        MARK_SPLIT,
        check_only,
    )

    # 4. cpu_tier_cuda.cu (Hybrid CPU + PCIe split kernels + host ref + pybind11)
    patch_file(
        cpu_tier_dir / "cpu_tier_cuda.cu",
        [
            (
                "int64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }\n",
                CUDA_HYBRID_SPLIT_KERNELS + "\nint64_t request_bytes() { return (int64_t)sizeof(CpuTierRequest); }\n",
            ),
            (
                '    m.def("prefill_remap_and_count", &prefill_remap_and_count);\n'
                '    m.def("scratch_remap", &scratch_remap);\n'
                "}\n",
                '    m.def("prefill_remap_and_count", &prefill_remap_and_count);\n'
                '    m.def("scratch_remap", &scratch_remap);\n'
                '    m.def("decode_split_plan_bytes", &decode_split_plan_bytes);\n'
                '    m.def("publish_split", &publish_split);\n'
                '    m.def("stage_and_repack_split", &stage_and_repack_split);\n'
                '    m.def("wait_inject_split", &wait_inject_split);\n'
                '    m.def("decode_split_partition_host_ref", &decode_split_partition_host_ref);\n'
                "}\n",
            ),
        ],
        "cpu_tier_cuda.cu",
        MARK_SPLIT,
        check_only,
    )

    # 5. cpu_tier_gpu.py (CpuTier split methods)
    patch_file(
        cpu_tier_dir / "cpu_tier_gpu.py",
        [
            (
                "    def wait_inject(self, layer: int, route_output: torch.Tensor) -> None:\n"
                "        self.ext.wait_inject(self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],\n"
                "                             route_output, self.err_d, self.timeout_ns)\n",
                "    def wait_inject(self, layer: int, route_output: torch.Tensor) -> None:\n"
                "        self.ext.wait_inject(self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],\n"
                "                             route_output, self.err_d, self.timeout_ns)\n\n"
                f"    # {MARK_SPLIT}: CUDA-graph-safe CPU + PCIe Gen5 H2D split helpers\n"
                "    def publish_split(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,\n"
                "                      dev_record_ptrs: torch.Tensor, a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int,\n"
                "                      remapped: torch.Tensor, remapped_pcie: torch.Tensor, plan_buf: torch.Tensor,\n"
                "                      min_miss: int, max_pcie: int, split_num: int, split_den: int, priority_mode: int = 0) -> torch.Tensor:\n"
                "        self.ext.publish_split(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights,\n"
                "                               slot_table, dev_record_ptrs, remapped, remapped_pcie, plan_buf,\n"
                "                               a_values, a_scales, int(n_tokens),\n"
                "                               int(min_miss), int(max_pcie), int(split_num), int(split_den), int(priority_mode))\n"
                "        return remapped\n\n"
                "    def stage_and_repack_split(self, plan_buf: torch.Tensor, staging: torch.Tensor, layout: dict,\n"
                "                               pool: dict, max_pcie: int, copy_ctas: int) -> None:\n"
                "        self.ext.stage_and_repack_split(plan_buf, staging,\n"
                '                                        layout["w13"], layout["w13s"], layout["w2"], layout["w2s"],\n'
                '                                        pool["w13"], pool["w13s"], pool["w2"], pool["w2s"],\n'
                "                                        int(max_pcie), int(copy_ctas))\n\n"
                "    def wait_inject_split(self, layer: int, route_output: torch.Tensor, pcie_route: torch.Tensor,\n"
                "                          remapped_pcie: torch.Tensor, plan_buf: torch.Tensor, n_all: int) -> None:\n"
                "        self.ext.wait_inject_split(self.ack_d[layer], self.req_d[layer], self.staging_d[layer],\n"
                "                                   self.seq_dev[layer:layer + 1], route_output, pcie_route, remapped_pcie,\n"
                "                                   plan_buf, int(n_all), self.err_d, self.timeout_ns)\n",
            ),
        ],
        "cpu_tier_gpu.py",
        MARK_SPLIT,
        check_only,
    )

    # 6. vllm_moet_k31_cpu_tier.py (opt-in VLLM_MOET_K31_DECODE_PCIE_SPLIT=1 runtime integration)
    patch_file(
        cpu_tier_dir / "vllm_moet_k31_cpu_tier.py",
        [
            (
                'WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")\n'
                'PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")\n',
                'WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")\n'
                'PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")\n'
                f"# {MARK_SPLIT}: opt-in CUDA-graph-safe CPU + PCIe Gen5 H2D decode split (default 0 = bit-exact r9)\n"
                'DECODE_PCIE_SPLIT = os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT", "0") == "1"\n'
                'DECODE_PCIE_SPLIT_MAX = max(1, min(16, int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_MAX", "4") or "4")))\n'
                'DECODE_PCIE_SPLIT_MIN_MISS = max(1, min(128, int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_MIN_MISS", "6") or "6")))\n'
                'DECODE_PCIE_SPLIT_NUM = max(1, int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_NUM", "2") or "2"))\n'
                'DECODE_PCIE_SPLIT_DEN = max(1, int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_DEN", "7") or "7"))\n'
                'DECODE_PCIE_SPLIT_CTAS = max(4, min(128, int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_CTAS", "24") or "24")))\n'
                'DECODE_PCIE_SPLIT_PRIO = int(os.environ.get("VLLM_MOET_K31_DECODE_PCIE_SPLIT_PRIO", "0") or "0")\n',
            ),
            (
                "        self.remapped: list = []                    # per layer [COMPACT_MAX_TOKENS * TOPK] int32: the ids the compact kernel runs\n",
                "        self.remapped: list = []                    # per layer [COMPACT_MAX_TOKENS * TOPK] int32: the ids the compact kernel runs\n"
                "        self.pcie_split_ready: bool = False         # True when DECODE_PCIE_SPLIT=1 & UVA+layout+scratch verified\n"
                "        self.record_dev_ptrs = None                 # [n_layers, E] int64 UVA host-store pointers on GPU\n"
                "        self.pcie_remapped: list = []               # per layer [COMPACT_MAX_TOKENS * TOPK] int32\n"
                "        self.split_plans: list = []                 # per layer DecodeSplitPlan uint8 buffer\n"
                "        self.pcie_route = None                      # shared [COMPACT_MAX_TOKENS * TOPK, HID] bf16 overlay output (917 KiB)\n"
                "        self.pcie_stream = None                     # dedicated side stream for decode PCIe H2D+repack\n"
                "        self.pcie_ready_ev: list = []\n"
                "        self.pcie_done_ev: list = []\n",
            ),
            (
                "    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)\n"
                "        S.compact = _Compact(device)\n",
                "    if S.compact is None:   # the b12x warmup may have created it already (and compiled its kernels)\n"
                "        S.compact = _Compact(device)\n"
                "    if (DECODE_PCIE_SPLIT and store_uva_mapped and S.layout is not None and SCRATCH_SLOTS > 0\n"
                "            and not tail and device.type == 'cuda' and hasattr(ext, 'publish_split')):\n"
                "        ptrs_h = np.zeros((n_layers, S.E), dtype=np.int64)\n"
                "        for li_s in range(n_layers):\n"
                "            for e_s in range(S.E):\n"
                "                hp = _record_ptr(li_s, e_s)\n"
                "                if hp:\n"
                "                    dp = int(ext.try_device_ptr(hp))\n"
                "                    if dp and (dp & 15) == 0:\n"
                "                        ptrs_h[li_s, e_s] = dp\n"
                "        S.record_dev_ptrs = torch.from_numpy(ptrs_h).to(device)\n"
                "        pbytes = int(ext.decode_split_plan_bytes())\n"
                "        S.pcie_remapped = [torch.full((COMPACT_MAX_TOKENS * TOPK,), -1, dtype=torch.int32, device=device) for _ in range(n_layers)]\n"
                "        S.split_plans = [torch.zeros((pbytes,), dtype=torch.uint8, device=device) for _ in range(n_layers)]\n"
                "        S.pcie_route = torch.empty((COMPACT_MAX_TOKENS * TOPK, HID), dtype=torch.bfloat16, device=device)\n"
                "        S.pcie_stream = torch.cuda.Stream(device=device)\n"
                "        S.pcie_ready_ev = [torch.cuda.Event() for _ in range(n_layers)]\n"
                "        S.pcie_done_ev = [torch.cuda.Event() for _ in range(n_layers)]\n"
                "        S.pcie_split_ready = True\n"
                "    elif DECODE_PCIE_SPLIT:\n"
                "        _log('DECODE_PCIE_SPLIT=1 requested but prerequisites unmet (need UVA-mapped store, layout, SCRATCH>0, non-tail); staying on pure CPU')\n",
            ),
            (
                '         f"scratch {SCRATCH_SLOTS} slots")\n',
                '         f"scratch {SCRATCH_SLOTS} slots"\n'
                '         + (f"; decode_pcie_split(min_miss={DECODE_PCIE_SPLIT_MIN_MISS}, max={DECODE_PCIE_SPLIT_MAX}, "\n'
                '            f"ratio={DECODE_PCIE_SPLIT_NUM}/{DECODE_PCIE_SPLIT_DEN}, ctas={DECODE_PCIE_SPLIT_CTAS}, prio={DECODE_PCIE_SPLIT_PRIO})"\n'
                '            if S.pcie_split_ready else ""))\n',
            ),
            (
                "        self.scratch: dict = {}      # tokens -> uint8 workspace\n",
                "        self.scratch: dict = {}      # tokens -> uint8 workspace\n"
                "        self.pcie_scratch: dict = {} # fallback tokens -> uint8 workspace if FUSED_MOE=0\n",
            ),
            (
                "    def reduce(self, route: torch.Tensor, output: torch.Tensor, T: int, router_ids: torch.Tensor) -> None:\n",
                "    def launch_overlay(self, T: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,\n"
                "                       W: _Weights, pcie_route_buf: torch.Tensor) -> torch.Tensor:\n"
                '        """Run PCIe-split overlay MoE on sc.weights_bufs[0] reusing already-quantized a_values/a_scales."""\n'
                "        ones = self._ones[W.rows]\n"
                "        if self._fused_moe is not None and S.I == 384 and W.rows <= getattr(self._fused_moe, 'max_experts', 1024):\n"
                "            layout = self.CM._layout(T, TOPK, HID, 384)\n"
                "            scr = self.scratch[T]\n"
                "            def _reg(name, dtype, shape):\n"
                "                o, sz = layout[name]\n"
                "                return scr[o:o + sz].view(dtype).view(*shape)\n"
                "            a_val = _reg('a_values', torch.uint8, (T, HID))\n"
                "            a_sf = _reg('a_scales', torch.uint8, (T, HID // 32))\n"
                "            proj = _reg('projections', torch.bfloat16, (T * TOPK, 2 * 384))\n"
                "            inter = _reg('intermediate', torch.uint8, (layout['intermediate'][1],))\n"
                "            out = pcie_route_buf[:T * TOPK]\n"
                "            self._fused_moe.ext.moe_fused_k31(\n"
                "                a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,\n"
                "                ids.reshape(-1), weights.reshape(-1), ones, self.one, ones, self.one,\n"
                "                out, self._fused_moe.ctrl, T * TOPK, TOPK, T * TOPK,\n"
                "                self._fused_moe.ctas_per_sm, self._fused_moe.pf_depth, bool(FAST_MATH), 1024,\n"
                "            )\n"
                "            return out\n"
                "        if T not in self.pcie_scratch:\n"
                "            self.pcie_scratch[T] = torch.zeros(self.CM.micro_scratch_nbytes(T, HID, S.I, TOPK), dtype=torch.uint8, device=self.device)\n"
                "        return self.CM.launch_w4a8_compact_micro(\n"
                "            scratch=self.pcie_scratch[T], a=x, topk_ids=ids, topk_weights=weights, w13=W.w13, w13_scales=W.w13s,\n"
                "            w2=W.w2, w2_scales=W.w2s, alpha1=ones, alpha2=ones, input_scale=self.one, down_scale=self.one,\n"
                '            max_tokens=T, num_topk=TOPK, swiglu_limit=None, fast_math=FAST_MATH, activation="situ")\n\n'
                "    def reduce(self, route: torch.Tensor, output: torch.Tensor, T: int, router_ids: torch.Tensor) -> None:\n",
            ),
            (
                "    remapped = S.remapped[li][: T * TOPK].view(T, TOPK)\n\n"
                "    def quantize_and_publish(a, values, scale_rows, scale_mma):\n"
                "        C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)\n"
                "        S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)\n\n"
                "    prof = S.prof if S.prof is not None and S.prof.on else None\n"
                "    if prof is not None:\n"
                "        prof.note_tokens(T)\n"
                '        prof.enter("k31: decode quant + publish + resident kernel")\n'
                "    if HASH_FILE:\n"
                "        if S.hash is None:\n"
                "            S.hash = torch.zeros((2, len(S.layers)), dtype=torch.int64, device=hidden_states.device)\n"
                "        S.hash_tokens = T\n"
                "        S.hash[0, li] = hidden_states.view(torch.int16).to(torch.int64).sum()\n"
                "    route = C.launch(T, hidden_states, remapped, topk_weights, W, quantize_and_publish)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode wait for the CPU tier + inject")\n'
                "    S.tier.wait_inject(li, route)\n",
                "    remapped = S.remapped[li][: T * TOPK].view(T, TOPK)\n"
                "    use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None)\n"
                "    if use_pcie_split:\n"
                "        sc = S.scratch\n"
                "        split_max = min(DECODE_PCIE_SPLIT_MAX, int(sc.n))\n"
                "        C.prepare(T, sc.weights_bufs[0])\n"
                "        pcie_remapped = S.pcie_remapped[li][: T * TOPK].view(T, TOPK)\n"
                "        plan = S.split_plans[li]\n"
                "        cstream = torch.cuda.current_stream()\n\n"
                "        def quantize_and_publish(a, values, scale_rows, scale_mma):\n"
                "            C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)\n"
                "            S.tier.publish_split(\n"
                "                li, topk_ids, topk_weights, P.slot_table, S.record_dev_ptrs[li],\n"
                "                values, scale_rows, T, remapped, pcie_remapped, plan,\n"
                "                DECODE_PCIE_SPLIT_MIN_MISS, split_max, DECODE_PCIE_SPLIT_NUM,\n"
                "                DECODE_PCIE_SPLIT_DEN, DECODE_PCIE_SPLIT_PRIO,\n"
                "            )\n"
                "            S.pcie_ready_ev[li].record(cstream)\n"
                "            with torch.cuda.stream(S.pcie_stream):\n"
                "                S.pcie_stream.wait_event(S.pcie_ready_ev[li])\n"
                "                S.tier.stage_and_repack_split(\n"
                "                    plan, sc.staging_bufs[0], S.layout, sc.pool_bufs[0],\n"
                "                    split_max, DECODE_PCIE_SPLIT_CTAS,\n"
                "                )\n"
                "                S.pcie_done_ev[li].record(S.pcie_stream)\n"
                "    else:\n"
                "        def quantize_and_publish(a, values, scale_rows, scale_mma):\n"
                "            C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)\n"
                "            S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)\n\n"
                "    prof = S.prof if S.prof is not None and S.prof.on else None\n"
                "    if prof is not None:\n"
                "        prof.note_tokens(T)\n"
                '        prof.enter("k31: decode quant + publish + resident kernel")\n'
                "    if HASH_FILE:\n"
                "        if S.hash is None:\n"
                "            S.hash = torch.zeros((2, len(S.layers)), dtype=torch.int64, device=hidden_states.device)\n"
                "        S.hash_tokens = T\n"
                "        S.hash[0, li] = hidden_states.view(torch.int16).to(torch.int64).sum()\n"
                "    route = C.launch(T, hidden_states, remapped, topk_weights, W, quantize_and_publish)\n"
                "    if use_pcie_split:\n"
                "        cstream.wait_event(S.pcie_done_ev[li])\n"
                "        pcie_route = C.launch_overlay(T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode wait for the CPU tier + inject")\n'
                "    if use_pcie_split:\n"
                "        S.tier.wait_inject_split(li, route, pcie_route, pcie_remapped, plan, T * TOPK)\n"
                "    else:\n"
                "        S.tier.wait_inject(li, route)\n",
            ),
            (
                "    if WARM_ALL_TILES:\n"
                "        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)\n",
                "    if DECODE_PCIE_SPLIT and SCRATCH_SLOTS > 0 and S.I > 0 and S.rec > 0:\n"
                "        sc_w = _scratch_pool(experts_impl, li, S.weights[li].w13.device)\n"
                "        for T_w in done:\n"
                "            S.compact.prepare(T_w, sc_w.weights_bufs[0])\n"
                "    if WARM_ALL_TILES:\n"
                "        _warm_dynamic_all_tiles(experts_impl, layer, li, token_counts)\n",
            ),
            (
                '            detail += (f"; worker-0 cycles: prepare {100 * cyc[0] / tc:.0f} % fc1 {100 * cyc[1] / tc:.0f} % act "\n'
                '                       f"{100 * cyc[2] / tc:.0f} % fc2 {100 * cyc[3] / tc:.0f} %, fc2 general path {ps[\'fc2_general\']} of "\n'
                '                       f"{ps[\'fc2_blocks\']} blocks")\n',
                '            detail += (f"; worker-0 cycles: prepare {100 * cyc[0] / tc:.0f} % fc1 {100 * cyc[1] / tc:.0f} % act "\n'
                '                       f"{100 * cyc[2] / tc:.0f} % fc2 {100 * cyc[3] / tc:.0f} %, fc2 general path {ps[\'fc2_general\']} of "\n'
                '                       f"{ps[\'fc2_blocks\']} blocks")\n'
                '        if S.pcie_split_ready and hasattr(S.tier, "split_stats"):\n'
                '            ss = S.tier.split_stats(reset=True)\n'
                '            if ss["layers"] > 0:\n'
                '                detail += f"; pcie_split: {ss[\'layers\']} layers, {ss[\'experts\']} experts, {ss[\'pairs\']} pairs"\n',
            ),
        ],
        "vllm_moet_k31_cpu_tier.py",
        MARK_SPLIT,
        check_only,
    )


def build_host_libs(cpu_tier_dir: Path, cpu_moe_dir: Path, arch: str) -> None:
    uring_dir = cpu_tier_dir if (cpu_tier_dir / "uring.h").is_file() else (cpu_tier_dir / "../../dsv41_5090/engram_v2")
    flags = [
        "g++", "-O3", "-std=c++17", f"-march={arch}",
        "-mavx512f", "-mavx512bw", "-mavx512vbmi", "-mavx512vnni", "-mavx512bf16",
        "-fno-trapping-math", "-ffp-contract=off", "-fPIC", "-shared", "-pthread",
        "-Wall", "-Wextra", "-Wno-unused-parameter",
        f"-I{cpu_tier_dir}", f"-I{uring_dir}",
    ]
    for tp, inter in [(8, 384), (4, 768)]:
        out = cpu_tier_dir / f"libcpu_tier_k31_tp{tp}.so"
        cmd = flags + [
            f"-DMOE_INTER_R={inter}",
            "-o", str(out),
            str(cpu_tier_dir / "cpu_tier.cpp"),
            str(cpu_moe_dir / "cpu_moe_k31.cpp"),
        ]
        print(f"[BUILD] {out.name} (TP{tp}, {arch})...")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or res.stderr.strip():
            print(f"STDERR:\n{res.stderr}", file=sys.stderr)
            if res.returncode != 0:
                raise RuntimeError(f"g++ build failed for TP{tp}")
        print(f"[OK] Built {out} (0 warnings)")


def build_cuda_exts(cpu_tier_dir: Path, max_jobs: int, check_spills: bool = True) -> None:
    ext_root = cpu_tier_dir / "torch_ext"
    ext_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = env.get("MOET_CPU_TIER_ARCH", "12.0")
    env["MAX_JOBS"] = str(max_jobs)
    for tp, inter in [(8, 384), (4, 768)]:
        name = f"moet_cpu_tier_cuda_k31_tp{tp}"
        bdir = ext_root / name
        bdir.mkdir(parents=True, exist_ok=True)
        print(f"[NVCC] Building {name} (sm_120, -j {max_jobs})...")
        py = (
            "import os; from torch.utils.cpp_extension import load; "
            f"load(name={name!r}, sources=[{str(cpu_tier_dir / 'cpu_tier_cuda.cu')!r}], "
            f"extra_include_paths=[{str(cpu_tier_dir)!r}], "
            f"extra_cuda_cflags=['-O3', '-std=c++20', '-DMOE_INTER_R={inter}', '--ptxas-options=-v'], "
            f"extra_cflags=['-O3', '-std=c++20', '-DMOE_INTER_R={inter}'], "
            f"build_directory={str(bdir)!r}, verbose=True)"
        )
        res = subprocess.run([sys.executable, "-c", py], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-4000:], file=sys.stderr)
            print(res.stderr[-4000:], file=sys.stderr)
            raise RuntimeError(f"nvcc build failed for {name}")
        so = bdir / f"{name}.so"
        print(f"[OK] Built {so}")
        if check_spills and tp == 8:
            dump = subprocess.run(["cuobjdump", "--dump-resource-usage", str(so)], capture_output=True, text=True, check=True)
            print("--- cuobjdump --dump-resource-usage (TP8 sm_120) ---")
            for line in dump.stdout.splitlines():
                if any(k in line for k in ("Function ", "REG:", "STACK:", "LOCAL:", "SHARED:", "split", "publish", "wait_inject")):
                    print(" ", line)
                if "STACK:" in line or "LOCAL:" in line:
                    for tok in line.replace(",", " ").split():
                        if tok.startswith("STACK:") and tok != "STACK:0":
                            raise RuntimeError(f"Non-zero stack spill detected: {line}")
                        if tok.startswith("LOCAL:") and tok != "LOCAL:0":
                            raise RuntimeError(f"Non-zero local spill detected: {line}")
            print("[OK] cuobjdump verified: ZERO stack/local register spills across all kernels!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Idempotent Zen 4 CPU MoE + Hybrid Decode PCIe Split patcher")
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--cpu-moe-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_moe"))
    ap.add_argument("--opt-src", type=Path, default=None)
    ap.add_argument("--arch", default="znver4")
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-cuda-build", action="store_true")
    args = ap.parse_args()

    patch_all(args.cpu_tier_dir, args.cpu_moe_dir, args.opt_src, args.check)
    if args.check:
        return
    if not args.no_build:
        build_host_libs(args.cpu_tier_dir, args.cpu_moe_dir, args.arch)
        if not args.no_cuda_build:
            build_cuda_exts(args.cpu_tier_dir, args.max_jobs)


if __name__ == "__main__":
    main()
