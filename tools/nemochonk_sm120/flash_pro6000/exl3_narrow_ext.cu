// SPDX-License-Identifier: Apache-2.0
// exl3_narrow_ext_v4.cu — Wave-5 Worker 19b SM120 Blackwell CUDA/SASS Runtime V4
//
// Drop-in ABI-compatible replacement for exl3_narrow_ext.cu with Mission 3 + Mission 4 upgrades:
//   1. SM120 Dual-Stream Co-Residency Carveout Fix:
//      - NEVER calls cudaFuncSetAttribute(PreferredSharedMemoryCarveout, 33 or 0) on 0B-SMEM kernels!
//      - Eliminates +15..18 us/call (M=4) and +189..190 us/call (M=16) stalls under || moe_w4a8_v5!
//   2. Zero Stack Spills (STACK=0, LOCAL=0) & Zero COM-006/COM-011 across 100% of kernels:
//      - Eliminates legacy DenseSuhTable/DenseSvhTable (which caused 40B/56B stack spills & 26 COM-006 criticals).
//   3. Optimized `epilogue_reduce` (bf16, clamped_relu2, mxfp8):
//      - Supports WPC in {1, 2, 4, 8} (32t, 64t, 128t, 256t).
//      - Pipelined L1::no_allocate.L2::evict_first weak global loads (PDL ACQBULK-safe, zero L2 pollution!).
//      - Exact sequential SK reduction order -> 100% BIT-EXACT (0 bit diffs vs r12 v0 / ref_quant_mxfp8!).
//      - Variant 1: 32-lane 1D Packed FastDiv (g_nb-grouped across rows -> L1 svh reuse, 0 wasted warps) + LDG.E.128.EF
//      - Variant 2: 16-lane Half-Warp 256-bit LDG.E.256.EF + STG.E.128 (bf16/relu2) / STG.E.64 (mxfp8), 4 SHFL.XOR
//      - Variant 3: 32-lane Multi-Row-Per-Warp (loads svh ONCE into regs, loops M rows) + LDG.E.128.EF
//      - Variant 4: 16-lane Half-Warp 256-bit Multi-Row-Per-Half-Warp (loads svh ONCE, LDG.E.256.EF + STG.E.128)
//   4. Optimized `stage_in` (variants 0..9):
//      - Variants 0..5: Zero-spill versions of r12 v0..v5
//      - Variant 6: 16-lane 128-bit Multi-Shard (loads X ONCE across 3-4 shards for gdp_wqkv_gate / dsa_wqkv!)
//      - Variant 7: 8-lane 256-bit LDG.E.256 + STG.E.256 (16 elems/lane, ONLY 3 SHFL.XOR, 4 kchunks/warp)
//      - Variant 8: 8-lane 256-bit Multi-Row-Per-Quarter-Warp (loads suh ONCE across all M rows!)
//      - Variant 9: 8-lane 256-bit 4-Rows-Per-Warp + Multi-Shard (L1 suh broadcast + 1x X load across shards!)

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr float R_SCALE = 0.088388347648f;  // 1/sqrt(128)

struct __align__(8) half4 {
    half2 x;
    half2 y;
};

struct __align__(8) bf16x4 {
    __nv_bfloat162 x;
    __nv_bfloat162 y;
};

struct __align__(32) u32x8 {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
};

struct FastDiv {
    uint32_t mul;
    uint32_t d;
};

inline FastDiv make_fastdiv(int d) {
    FastDiv fd;
    fd.d = (uint32_t)d;
    fd.mul = (d <= 1) ? 0u : (uint32_t)(((1ULL << 32) + (uint64_t)d - 1ULL) / (uint64_t)d);
    return fd;
}

__device__ __forceinline__ int fastdiv_q(int n, FastDiv fd) {
    return (fd.d == 1u) ? n : (int)__umulhi((uint32_t)n, fd.mul);
}

// Zero-spill scalar-field structs (never dynamically indexed -> 0 STL/LDL stack spills!)
struct SuhArgs {
    const half* s0;
    const half* s1;
    const half* s2;
    const half* s3;
    int num_shards;
};

struct SvhArgs {
    const half* s0;
    const half* s1;
    const half* s2;
    const half* s3;
    int e0;
    int e1;
    int e2;
    int num_shards;
};

__device__ __forceinline__ const half* pick_suh(const SuhArgs& a, int shard) {
    if (shard == 0) return a.s0;
    if (shard == 1) return a.s1;
    if (shard == 2) return a.s2;
    return a.s3;
}

__device__ __forceinline__ const half* pick_svh(const SvhArgs& a, int g_nb, int& local_nb) {
    if (a.num_shards == 1 || g_nb < a.e0) {
        local_nb = g_nb;
        return a.s0;
    }
    if (a.num_shards == 2 || g_nb < a.e1) {
        local_nb = g_nb - a.e0;
        return a.s1;
    }
    if (a.num_shards == 3 || g_nb < a.e2) {
        local_nb = g_nb - a.e1;
        return a.s2;
    }
    local_nb = g_nb - a.e2;
    return a.s3;
}

// ============================================================================
// Weak (non-constant) global loads with L1::no_allocate.L2::evict_first
// Strictly PDL ACQBULK-safe (NEVER emits .CONSTANT!) + zero L2 weight eviction!
// ============================================================================
__device__ __forceinline__ uint2 ld_weak_ef_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_weak_ef_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_weak_ef_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_weak_ef_u8(const void* ptr) {
    u32x8 v;
    asm volatile("ld.global.L1::no_allocate.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(v.w0), "=r"(v.w1), "=r"(v.w2), "=r"(v.w3),
                   "=r"(v.w4), "=r"(v.w5), "=r"(v.w6), "=r"(v.w7)
                 : "l"(ptr));
    return v;
}

// Cached global loads for immutable suh / svh / reused X
__device__ __forceinline__ uint2 ld_u2_ca(const void* ptr) {
    uint2 v;
    asm("ld.global.ca.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_u4_ca(const void* ptr) {
    uint4 v;
    asm("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ u32x8 ld_u8_ca(const void* ptr) {
    u32x8 v;
    asm("ld.global.ca.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.w0), "=r"(v.w1), "=r"(v.w2), "=r"(v.w3),
          "=r"(v.w4), "=r"(v.w5), "=r"(v.w6), "=r"(v.w7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_u8(void* ptr, const u32x8& v) {
    asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};"
                 :: "l"(ptr),
                    "r"(v.w0), "r"(v.w1), "r"(v.w2), "r"(v.w3),
                    "r"(v.w4), "r"(v.w5), "r"(v.w6), "r"(v.w7)
                 : "memory");
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// ============================================================================
// Exact MXFP8 & ClampedReLU2 helpers (bit-exact with moe_w4a8 & gdp_fused)
// ============================================================================
__device__ __forceinline__ uint32_t amax_to_ue8m0(float amax, float& inv_scale) {
    float sc = __fmul_rn(amax, 1.0f / 448.0f);
    uint32_t bits = __float_as_uint(sc);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    uint32_t e8m0 = exp + round_up;
    if (e8m0 > 254u) e8m0 = 254u;
    inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
    return e8m0;
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
    return r;
}

__device__ __forceinline__ float clamped_relu2_elem(float x, float scale, float inv_scale) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_scale));
    float c = scale * t;
    float r;
    asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(c));
    return r * r;
}

// ============================================================================
// Exact Bit-Identical Hadamard-128 Helpers:
//   - 32-lane x 4-elem  (5 SHFL.XOR)
//   - 16-lane x 8-elem  (4 SHFL.XOR)
//   -  8-lane x 16-elem (3 SHFL.XOR)
// All 3 execute butterfly bits 0..6 in identical order -> 0 ULP, 0 BIT DIFFS!
// ============================================================================
__device__ __forceinline__ void shuffle_had_f4x32(
    float& h0, float& h1, float& h2, float& h3, const int lane
) {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, h0, i);
        float o1 = __shfl_xor_sync(0xffffffffu, h1, i);
        float o2 = __shfl_xor_sync(0xffffffffu, h2, i);
        float o3 = __shfl_xor_sync(0xffffffffu, h3, i);
        bool neg = (lane & i) != 0;
        h0 = neg ? (o0 - h0) : (h0 + o0);
        h1 = neg ? (o1 - h1) : (h1 + o1);
        h2 = neg ? (o2 - h2) : (h2 + o2);
        h3 = neg ? (o3 - h3) : (h3 + o3);
    }
}

__device__ __forceinline__ void had128_reg(
    float& v0, float& v1, float& v2, float& v3, const int lane
) {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, lane);
    v0 = h0 * R_SCALE;
    v1 = h1 * R_SCALE;
    v2 = h2 * R_SCALE;
    v3 = h3 * R_SCALE;
}

__device__ __forceinline__ void had128_reg_f8x16(
    float (&v)[8], const int hl
) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    float c0 = b0 + b4, c1 = b1 + b5, c2 = b2 + b6, c3 = b3 + b7;
    float c4 = b0 - b4, c5 = b1 - b5, c6 = b2 - b6, c7 = b3 - b7;

#pragma unroll
    for (int i = 1; i < 16; i <<= 1) {
        float o0 = __shfl_xor_sync(0xffffffffu, c0, i, 16);
        float o1 = __shfl_xor_sync(0xffffffffu, c1, i, 16);
        float o2 = __shfl_xor_sync(0xffffffffu, c2, i, 16);
        float o3 = __shfl_xor_sync(0xffffffffu, c3, i, 16);
        float o4 = __shfl_xor_sync(0xffffffffu, c4, i, 16);
        float o5 = __shfl_xor_sync(0xffffffffu, c5, i, 16);
        float o6 = __shfl_xor_sync(0xffffffffu, c6, i, 16);
        float o7 = __shfl_xor_sync(0xffffffffu, c7, i, 16);
        bool neg = (hl & i) != 0;
        c0 = neg ? (o0 - c0) : (c0 + o0);
        c1 = neg ? (o1 - c1) : (c1 + o1);
        c2 = neg ? (o2 - c2) : (c2 + o2);
        c3 = neg ? (o3 - c3) : (c3 + o3);
        c4 = neg ? (o4 - c4) : (c4 + o4);
        c5 = neg ? (o5 - c5) : (c5 + o5);
        c6 = neg ? (o6 - c6) : (c6 + o6);
        c7 = neg ? (o7 - c7) : (c7 + o7);
    }
    v[0] = c0 * R_SCALE; v[1] = c1 * R_SCALE;
    v[2] = c2 * R_SCALE; v[3] = c3 * R_SCALE;
    v[4] = c4 * R_SCALE; v[5] = c5 * R_SCALE;
    v[6] = c6 * R_SCALE; v[7] = c7 * R_SCALE;
}

__device__ __forceinline__ void had128_reg_f16x8(
    float (&v)[16], const int ql
) {
    float a[16], b[16], c[16], d[16];
    // Stage 0 (bit 0)
#pragma unroll
    for (int k = 0; k < 16; k += 2) {
        a[k]     = v[k] + v[k + 1];
        a[k + 1] = v[k] - v[k + 1];
    }
    // Stage 1 (bit 1)
#pragma unroll
    for (int k = 0; k < 16; k += 4) {
        b[k]     = a[k]     + a[k + 2];
        b[k + 1] = a[k + 1] + a[k + 3];
        b[k + 2] = a[k]     - a[k + 2];
        b[k + 3] = a[k + 1] - a[k + 3];
    }
    // Stage 2 (bit 2)
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            c[k + j]     = b[k + j] + b[k + 4 + j];
            c[k + 4 + j] = b[k + j] - b[k + 4 + j];
        }
    }
    // Stage 3 (bit 3)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j]     = c[j] + c[8 + j];
        d[8 + j] = c[j] - c[8 + j];
    }
    // Stages 4..6 (bits 4..6 via 8-lane quarter-warp SHFL.BFLY!)
#pragma unroll
    for (int i = 1; i < 8; i <<= 1) {
        const bool neg = (ql & i) != 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, d[j], i, 8);
            d[j] = neg ? (o - d[j]) : (d[j] + o);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        v[j] = d[j] * R_SCALE;
    }
}

// ============================================================================
// A_had Store Helpers (4 / 8 / 16 FP16 elements per lane)
// ============================================================================
template <int M_PAD>
__device__ __forceinline__ void store_ahad_4(
    half* dst_shard, int m, int K, int off, int lane, half2 h01, half2 h23
) {
    if constexpr (M_PAD == 8) {
        half4 o{h01, h23};
        ((half4*)(dst_shard + (size_t)m * K + off))[lane] = o;
    } else {
        const int r8 = m & 7;
        const int hi = m >> 3;
        const int kp0 = (off >> 1) + (lane << 1);
        half* row_base = dst_shard + (size_t)r8 * (2 * K) + (size_t)hi * 2;
        *reinterpret_cast<half2*>(row_base + (size_t)kp0 * 4)       = h01;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 1) * 4) = h23;
    }
}

template <int M_PAD>
__device__ __forceinline__ void store_ahad_8(
    half* dst_shard, int m, int K, int off, int hl,
    half2 h01, half2 h23, half2 h45, half2 h67
) {
    if constexpr (M_PAD == 8) {
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&h01);
        out.y = *reinterpret_cast<uint32_t*>(&h23);
        out.z = *reinterpret_cast<uint32_t*>(&h45);
        out.w = *reinterpret_cast<uint32_t*>(&h67);
        reinterpret_cast<uint4*>(dst_shard + (size_t)m * K + off)[hl] = out;
    } else {
        const int r8 = m & 7;
        const int hi = m >> 3;
        const int kp0 = (off >> 1) + (hl << 2);
        half* row_base = dst_shard + (size_t)r8 * (2 * K) + (size_t)hi * 2;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 0) * 4) = h01;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 1) * 4) = h23;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 2) * 4) = h45;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 3) * 4) = h67;
    }
}

template <int M_PAD>
__device__ __forceinline__ void store_ahad_16(
    half* dst_shard, int m, int K, int off, int ql, const float (&v)[16]
) {
    half2 h0 = __floats2half2_rn(v[0],  v[1]);
    half2 h1 = __floats2half2_rn(v[2],  v[3]);
    half2 h2 = __floats2half2_rn(v[4],  v[5]);
    half2 h3 = __floats2half2_rn(v[6],  v[7]);
    half2 h4 = __floats2half2_rn(v[8],  v[9]);
    half2 h5 = __floats2half2_rn(v[10], v[11]);
    half2 h6 = __floats2half2_rn(v[12], v[13]);
    half2 h7 = __floats2half2_rn(v[14], v[15]);
    if constexpr (M_PAD == 8) {
        u32x8 out;
        out.w0 = *reinterpret_cast<uint32_t*>(&h0);
        out.w1 = *reinterpret_cast<uint32_t*>(&h1);
        out.w2 = *reinterpret_cast<uint32_t*>(&h2);
        out.w3 = *reinterpret_cast<uint32_t*>(&h3);
        out.w4 = *reinterpret_cast<uint32_t*>(&h4);
        out.w5 = *reinterpret_cast<uint32_t*>(&h5);
        out.w6 = *reinterpret_cast<uint32_t*>(&h6);
        out.w7 = *reinterpret_cast<uint32_t*>(&h7);
        st_u8(dst_shard + (size_t)m * K + off + (ql << 4), out);
    } else {
        const int r8 = m & 7;
        const int hi = m >> 3;
        const int kp0 = (off >> 1) + (ql << 3);
        half* row_base = dst_shard + (size_t)r8 * (2 * K) + (size_t)hi * 2;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 0) * 4) = h0;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 1) * 4) = h1;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 2) * 4) = h2;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 3) * 4) = h3;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 4) * 4) = h4;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 5) * 4) = h5;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 6) * 4) = h6;
        *reinterpret_cast<half2*>(row_base + (size_t)(kp0 + 7) * 4) = h7;
    }
}

__device__ __forceinline__ void unpack_u8_f16(const u32x8& raw_s, float (&sc)[16]) {
    const half2 s0 = *reinterpret_cast<const half2*>(&raw_s.w0);
    const half2 s1 = *reinterpret_cast<const half2*>(&raw_s.w1);
    const half2 s2 = *reinterpret_cast<const half2*>(&raw_s.w2);
    const half2 s3 = *reinterpret_cast<const half2*>(&raw_s.w3);
    const half2 s4 = *reinterpret_cast<const half2*>(&raw_s.w4);
    const half2 s5 = *reinterpret_cast<const half2*>(&raw_s.w5);
    const half2 s6 = *reinterpret_cast<const half2*>(&raw_s.w6);
    const half2 s7 = *reinterpret_cast<const half2*>(&raw_s.w7);
    sc[0]  = __low2float(s0);  sc[1]  = __high2float(s0);
    sc[2]  = __low2float(s1);  sc[3]  = __high2float(s1);
    sc[4]  = __low2float(s2);  sc[5]  = __high2float(s2);
    sc[6]  = __low2float(s3);  sc[7]  = __high2float(s3);
    sc[8]  = __low2float(s4);  sc[9]  = __high2float(s4);
    sc[10] = __low2float(s5);  sc[11] = __high2float(s5);
    sc[12] = __low2float(s6);  sc[13] = __high2float(s6);
    sc[14] = __low2float(s7);  sc[15] = __high2float(s7);
}

__device__ __forceinline__ void unpack_u8_bf16(const u32x8& raw_x, float (&x)[16]) {
    x[0]  = __uint_as_float(raw_x.w0 << 16);
    x[1]  = __uint_as_float(raw_x.w0 & 0xFFFF0000u);
    x[2]  = __uint_as_float(raw_x.w1 << 16);
    x[3]  = __uint_as_float(raw_x.w1 & 0xFFFF0000u);
    x[4]  = __uint_as_float(raw_x.w2 << 16);
    x[5]  = __uint_as_float(raw_x.w2 & 0xFFFF0000u);
    x[6]  = __uint_as_float(raw_x.w3 << 16);
    x[7]  = __uint_as_float(raw_x.w3 & 0xFFFF0000u);
    x[8]  = __uint_as_float(raw_x.w4 << 16);
    x[9]  = __uint_as_float(raw_x.w4 & 0xFFFF0000u);
    x[10] = __uint_as_float(raw_x.w5 << 16);
    x[11] = __uint_as_float(raw_x.w5 & 0xFFFF0000u);
    x[12] = __uint_as_float(raw_x.w6 << 16);
    x[13] = __uint_as_float(raw_x.w6 & 0xFFFF0000u);
    x[14] = __uint_as_float(raw_x.w7 << 16);
    x[15] = __uint_as_float(raw_x.w7 & 0xFFFF0000u);
}

// ============================================================================
// Stage 0 (`stage_in`) Variants 0..9 — ALL ZERO-SPILL (STACK=0, LOCAL=0)!
// ============================================================================

// Variant 1 (and 0): Zero-div + Zero-spill 3D grid (32-lane u2)
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v1_nodiv_nospill_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int kc = (WARPS_PER_CTA == 1)
                 ? (int)blockIdx.x
                 : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    if (kc >= kchunks) return;

    const int m = (int)blockIdx.y;
    const int shard = (int)blockIdx.z;
    const int off = kc << 7;
    const int lane = threadIdx.x & 31;

    const half* suh_p = pick_suh(suh_a, shard);
    const uint2 raw_s = ld_u2_ca(suh_p + off + (lane << 2));
    const uint2 raw_x = ld_u2_ca(X + (size_t)m * K + off + (lane << 2));
    const half4 sc = *reinterpret_cast<const half4*>(&raw_s);

    float v0 = __uint_as_float(raw_x.x << 16) * __low2float(sc.x);
    float v1 = __uint_as_float(raw_x.x & 0xFFFF0000u) * __high2float(sc.x);
    float v2 = __uint_as_float(raw_x.y << 16) * __low2float(sc.y);
    float v3 = __uint_as_float(raw_x.y & 0xFFFF0000u) * __high2float(sc.y);
    had128_reg(v0, v1, v2, v3, lane);
    store_ahad_4<M_PAD>(A_had + (size_t)shard * M_PAD * K, m, K, off, lane,
                        __floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3));
}

// Variant 2: 32-lane u2 Multi-row-per-warp (loads suh ONCE, reuses across ALL M rows!)
template <int M_PAD, bool PDL, int WARPS_PER_CTA, int M_SPEC>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v2_multirow_u2_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int M_dyn, int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int kc = (WARPS_PER_CTA == 1)
                 ? (int)blockIdx.x
                 : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    if (kc >= kchunks) return;

    const int shard = (int)blockIdx.y;
    const int off = kc << 7;
    const int lane = threadIdx.x & 31;

    const half* suh_p = pick_suh(suh_a, shard);
    const uint2 raw_s = ld_u2_ca(suh_p + off + (lane << 2));
    const half4 sc = *reinterpret_cast<const half4*>(&raw_s);
    const float s0 = __low2float(sc.x);
    const float s1 = __high2float(sc.x);
    const float s2 = __low2float(sc.y);
    const float s3 = __high2float(sc.y);

    half* dst_shard = A_had + (size_t)shard * M_PAD * K;
    const int M_eff = (M_SPEC > 0) ? M_SPEC : M_dyn;

    if constexpr (M_SPEC > 0) {
        uint2 rx[M_SPEC];
#pragma unroll
        for (int m = 0; m < M_SPEC; ++m) {
            rx[m] = ld_u2_ca(X + (size_t)m * K + off + (lane << 2));
        }
#pragma unroll
        for (int m = 0; m < M_SPEC; ++m) {
            float v0 = __uint_as_float(rx[m].x << 16) * s0;
            float v1 = __uint_as_float(rx[m].x & 0xFFFF0000u) * s1;
            float v2 = __uint_as_float(rx[m].y << 16) * s2;
            float v3 = __uint_as_float(rx[m].y & 0xFFFF0000u) * s3;
            had128_reg(v0, v1, v2, v3, lane);
            store_ahad_4<M_PAD>(dst_shard, m, K, off, lane,
                                __floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3));
        }
    } else {
        for (int m = 0; m < M_eff; ++m) {
            const uint2 rx = ld_u2_ca(X + (size_t)m * K + off + (lane << 2));
            float v0 = __uint_as_float(rx.x << 16) * s0;
            float v1 = __uint_as_float(rx.x & 0xFFFF0000u) * s1;
            float v2 = __uint_as_float(rx.y << 16) * s2;
            float v3 = __uint_as_float(rx.y & 0xFFFF0000u) * s3;
            had128_reg(v0, v1, v2, v3, lane);
            store_ahad_4<M_PAD>(dst_shard, m, K, off, lane,
                                __floats2half2_rn(v0, v1), __floats2half2_rn(v2, v3));
        }
    }
}

// Variant 3: 16-lane 128-bit uint4 (2 kchunks/warp, 1 row/half-warp)
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v3_u4_1row_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int hw_in_cta = threadIdx.x >> 4;
    const int kc = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + hw_in_cta);
    const bool valid = (kc < kchunks);
    if (__all_sync(0xffffffffu, !valid)) return;

    const int hl = threadIdx.x & 15;
    const int m = (int)blockIdx.y;
    const int shard = (int)blockIdx.z;
    const int off = (valid ? kc : 0) << 7;

    const half* suh_p = pick_suh(suh_a, shard);
    const uint4 raw_s = ld_u4_ca(suh_p + off + (hl << 3));
    const uint4 raw_x = ld_u4_ca(X + (size_t)m * K + off + (hl << 3));

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_s.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_s.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_s.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_s.w);

    float v[8];
    v[0] = __uint_as_float(raw_x.x << 16)          * __low2float(s01);
    v[1] = __uint_as_float(raw_x.x & 0xFFFF0000u)  * __high2float(s01);
    v[2] = __uint_as_float(raw_x.y << 16)          * __low2float(s23);
    v[3] = __uint_as_float(raw_x.y & 0xFFFF0000u)  * __high2float(s23);
    v[4] = __uint_as_float(raw_x.z << 16)          * __low2float(s45);
    v[5] = __uint_as_float(raw_x.z & 0xFFFF0000u)  * __high2float(s45);
    v[6] = __uint_as_float(raw_x.w << 16)          * __low2float(s67);
    v[7] = __uint_as_float(raw_x.w & 0xFFFF0000u)  * __high2float(s67);

    had128_reg_f8x16(v, hl);

    if (valid) {
        store_ahad_8<M_PAD>(
            A_had + (size_t)shard * M_PAD * K, m, K, off, hl,
            __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
            __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])
        );
    }
}

// Variant 4: 16-lane 128-bit uint4 Multi-row-per-half-warp (loads suh ONCE for ALL M rows!)
template <int M_PAD, bool PDL, int WARPS_PER_CTA, int M_SPEC>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v4_u4_multirow_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int M_dyn, int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int hw_in_cta = threadIdx.x >> 4;
    const int kc = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + hw_in_cta);
    const bool valid = (kc < kchunks);
    if (__all_sync(0xffffffffu, !valid)) return;

    const int hl = threadIdx.x & 15;
    const int shard = (int)blockIdx.y;
    const int off = (valid ? kc : 0) << 7;

    const half* suh_p = pick_suh(suh_a, shard);
    const uint4 raw_s = ld_u4_ca(suh_p + off + (hl << 3));
    const half2 s01 = *reinterpret_cast<const half2*>(&raw_s.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_s.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_s.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_s.w);
    const float sc[8] = {
        __low2float(s01), __high2float(s01), __low2float(s23), __high2float(s23),
        __low2float(s45), __high2float(s45), __low2float(s67), __high2float(s67),
    };

    half* dst_shard = A_had + (size_t)shard * M_PAD * K;
    const int M_eff = (M_SPEC > 0) ? M_SPEC : M_dyn;

    if constexpr (M_SPEC > 0 && M_SPEC <= 4) {
        uint4 rx[M_SPEC];
#pragma unroll
        for (int m = 0; m < M_SPEC; ++m) {
            rx[m] = ld_u4_ca(X + (size_t)m * K + off + (hl << 3));
        }
#pragma unroll
        for (int m = 0; m < M_SPEC; ++m) {
            float v[8];
            v[0] = __uint_as_float(rx[m].x << 16)         * sc[0];
            v[1] = __uint_as_float(rx[m].x & 0xFFFF0000u) * sc[1];
            v[2] = __uint_as_float(rx[m].y << 16)         * sc[2];
            v[3] = __uint_as_float(rx[m].y & 0xFFFF0000u) * sc[3];
            v[4] = __uint_as_float(rx[m].z << 16)         * sc[4];
            v[5] = __uint_as_float(rx[m].z & 0xFFFF0000u) * sc[5];
            v[6] = __uint_as_float(rx[m].w << 16)         * sc[6];
            v[7] = __uint_as_float(rx[m].w & 0xFFFF0000u) * sc[7];
            had128_reg_f8x16(v, hl);
            if (valid) {
                store_ahad_8<M_PAD>(
                    dst_shard, m, K, off, hl,
                    __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
                    __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])
                );
            }
        }
    } else {
        for (int m = 0; m < M_eff; ++m) {
            const uint4 rx = ld_u4_ca(X + (size_t)m * K + off + (hl << 3));
            float v[8];
            v[0] = __uint_as_float(rx.x << 16)         * sc[0];
            v[1] = __uint_as_float(rx.x & 0xFFFF0000u) * sc[1];
            v[2] = __uint_as_float(rx.y << 16)         * sc[2];
            v[3] = __uint_as_float(rx.y & 0xFFFF0000u) * sc[3];
            v[4] = __uint_as_float(rx.z << 16)         * sc[4];
            v[5] = __uint_as_float(rx.z & 0xFFFF0000u) * sc[5];
            v[6] = __uint_as_float(rx.w << 16)         * sc[6];
            v[7] = __uint_as_float(rx.w & 0xFFFF0000u) * sc[7];
            had128_reg_f8x16(v, hl);
            if (valid) {
                store_ahad_8<M_PAD>(
                    dst_shard, m, K, off, hl,
                    __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
                    __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])
                );
            }
        }
    }
}

// Variant 5: 16-lane 128-bit uint4 2-rows-per-warp (L1 suh broadcast)
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v5_u4_2rows_per_warp_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int M, int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int kc = (WARPS_PER_CTA == 1)
                 ? (int)blockIdx.x
                 : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    if (kc >= kchunks) return;

    const int lane = threadIdx.x & 31;
    const int hl = lane & 15;
    const int m = (int)blockIdx.y * 2 + (lane >> 4);
    const int shard = (int)blockIdx.z;
    const int off = kc << 7;

    const bool valid_m = (m < M);
    const int safe_m = valid_m ? m : 0;

    const half* suh_p = pick_suh(suh_a, shard);
    const uint4 raw_s = ld_u4_ca(suh_p + off + (hl << 3));
    const uint4 raw_x = ld_u4_ca(X + (size_t)safe_m * K + off + (hl << 3));

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_s.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_s.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_s.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_s.w);

    float v[8];
    v[0] = __uint_as_float(raw_x.x << 16)          * __low2float(s01);
    v[1] = __uint_as_float(raw_x.x & 0xFFFF0000u)  * __high2float(s01);
    v[2] = __uint_as_float(raw_x.y << 16)          * __low2float(s23);
    v[3] = __uint_as_float(raw_x.y & 0xFFFF0000u)  * __high2float(s23);
    v[4] = __uint_as_float(raw_x.z << 16)          * __low2float(s45);
    v[5] = __uint_as_float(raw_x.z & 0xFFFF0000u)  * __high2float(s45);
    v[6] = __uint_as_float(raw_x.w << 16)          * __low2float(s67);
    v[7] = __uint_as_float(raw_x.w & 0xFFFF0000u)  * __high2float(s67);

    had128_reg_f8x16(v, hl);

    if (valid_m) {
        store_ahad_8<M_PAD>(
            A_had + (size_t)shard * M_PAD * K, m, K, off, hl,
            __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
            __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])
        );
    }
}

// Variant 6 (NEW): 16-lane 128-bit Multi-Shard (loads X ONCE across 1..4 shards!)
// Ideal for 40x gdp_wqkv_gate (4 shards) and dsa_wqkv (3 shards): 3-4x fewer X reads & CTAs!
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v6_u4_multishard_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int hw_in_cta = threadIdx.x >> 4;
    const int kc = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + hw_in_cta);
    const bool valid = (kc < kchunks);
    if (__all_sync(0xffffffffu, !valid)) return;

    const int hl = threadIdx.x & 15;
    const int m = (int)blockIdx.y;
    const int off = (valid ? kc : 0) << 7;

    const uint4 raw_x = ld_u4_ca(X + (size_t)m * K + off + (hl << 3));
    const float xf[8] = {
        __uint_as_float(raw_x.x << 16),         __uint_as_float(raw_x.x & 0xFFFF0000u),
        __uint_as_float(raw_x.y << 16),         __uint_as_float(raw_x.y & 0xFFFF0000u),
        __uint_as_float(raw_x.z << 16),         __uint_as_float(raw_x.z & 0xFFFF0000u),
        __uint_as_float(raw_x.w << 16),         __uint_as_float(raw_x.w & 0xFFFF0000u),
    };

    for (int shard = 0; shard < suh_a.num_shards; ++shard) {
        const half* suh_p = pick_suh(suh_a, shard);
        const uint4 raw_s = ld_u4_ca(suh_p + off + (hl << 3));
        const half2 s01 = *reinterpret_cast<const half2*>(&raw_s.x);
        const half2 s23 = *reinterpret_cast<const half2*>(&raw_s.y);
        const half2 s45 = *reinterpret_cast<const half2*>(&raw_s.z);
        const half2 s67 = *reinterpret_cast<const half2*>(&raw_s.w);

        float v[8];
        v[0] = xf[0] * __low2float(s01);  v[1] = xf[1] * __high2float(s01);
        v[2] = xf[2] * __low2float(s23);  v[3] = xf[3] * __high2float(s23);
        v[4] = xf[4] * __low2float(s45);  v[5] = xf[5] * __high2float(s45);
        v[6] = xf[6] * __low2float(s67);  v[7] = xf[7] * __high2float(s67);

        had128_reg_f8x16(v, hl);

        if (valid) {
            store_ahad_8<M_PAD>(
                A_had + (size_t)shard * M_PAD * K, m, K, off, hl,
                __floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3]),
                __floats2half2_rn(v[4], v[5]), __floats2half2_rn(v[6], v[7])
            );
        }
    }
}

// Variant 7 (NEW): SM120 8-lane 256-bit LDG.E.256 + STG.E.256 (4 kchunks/warp, 3 SHFL.XOR!)
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v7_u8_1row_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int qw_in_cta = threadIdx.x >> 3;  // 0 .. 4*WPC - 1
    const int kc = (int)(blockIdx.x * (WARPS_PER_CTA * 4) + qw_in_cta);
    const bool valid = (kc < kchunks);
    if (__all_sync(0xffffffffu, !valid)) return;

    const int ql = threadIdx.x & 7;
    const int m = (int)blockIdx.y;
    const int shard = (int)blockIdx.z;
    const int off = (valid ? kc : 0) << 7;

    const half* suh_p = pick_suh(suh_a, shard);
    const u32x8 raw_s = ld_u8_ca(suh_p + off + (ql << 4));
    const u32x8 raw_x = ld_u8_ca(X + (size_t)m * K + off + (ql << 4));

    float sc[16], v[16];
    unpack_u8_f16(raw_s, sc);
    unpack_u8_bf16(raw_x, v);
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= sc[j];

    had128_reg_f16x8(v, ql);

    if (valid) {
        store_ahad_16<M_PAD>(A_had + (size_t)shard * M_PAD * K, m, K, off, ql, v);
    }
}

// Variant 8 (NEW): SM120 8-lane 256-bit Multi-Row-Per-Quarter-Warp (loads suh ONCE!)
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v8_u8_multirow_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int M, int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int qw_in_cta = threadIdx.x >> 3;
    const int kc = (int)(blockIdx.x * (WARPS_PER_CTA * 4) + qw_in_cta);
    const bool valid = (kc < kchunks);
    if (__all_sync(0xffffffffu, !valid)) return;

    const int ql = threadIdx.x & 7;
    const int shard = (int)blockIdx.y;
    const int off = (valid ? kc : 0) << 7;

    const half* suh_p = pick_suh(suh_a, shard);
    const u32x8 raw_s = ld_u8_ca(suh_p + off + (ql << 4));
    float sc[16];
    unpack_u8_f16(raw_s, sc);

    half* dst_shard = A_had + (size_t)shard * M_PAD * K;
    for (int m = 0; m < M; ++m) {
        const u32x8 raw_x = ld_u8_ca(X + (size_t)m * K + off + (ql << 4));
        float v[16];
        unpack_u8_bf16(raw_x, v);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= sc[j];
        had128_reg_f16x8(v, ql);
        if (valid) {
            store_ahad_16<M_PAD>(dst_shard, m, K, off, ql, v);
        }
    }
}

// Variant 9 (NEW): SM120 8-lane 256-bit 4-Rows-Per-Warp + Multi-Shard!
// Lanes 0..7 = row 4r+0, 8..15 = row 4r+1, 16..23 = row 4r+2, 24..31 = row 4r+3 on SAME kchunk!
// Loads X ONCE across all shards AND broadcasts suh across 4 rows in L1!
template <int M_PAD, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void stage_in_v9_u8_4rows_multishard_kernel(
    const __nv_bfloat16* __restrict__ X,
    half* __restrict__ A_had,
    const SuhArgs suh_a,
    int M, int K
) {
    if constexpr (PDL) {
        pdl_launch_dependents();
    }
    const int kchunks = K >> 7;
    const int kc = (WARPS_PER_CTA == 1)
                 ? (int)blockIdx.x
                 : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    if (kc >= kchunks) return;

    const int lane = threadIdx.x & 31;
    const int ql = lane & 7;
    const int m = (int)blockIdx.y * 4 + (lane >> 3);
    const int off = kc << 7;
    const bool valid_m = (m < M);
    const int safe_m = valid_m ? m : 0;

    const u32x8 raw_x = ld_u8_ca(X + (size_t)safe_m * K + off + (ql << 4));
    float xf[16];
    unpack_u8_bf16(raw_x, xf);

    for (int shard = 0; shard < suh_a.num_shards; ++shard) {
        const half* suh_p = pick_suh(suh_a, shard);
        const u32x8 raw_s = ld_u8_ca(suh_p + off + (ql << 4));
        float sc[16], v[16];
        unpack_u8_f16(raw_s, sc);
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = xf[j] * sc[j];
        had128_reg_f16x8(v, ql);
        if (valid_m) {
            store_ahad_16<M_PAD>(A_had + (size_t)shard * M_PAD * K, m, K, off, ql, v);
        }
    }
}

// ============================================================================
// Pipelined Bit-Exact Split-K Load+Reduce Helpers (LDG.E.128.EF & LDG.E.256.EF)
// Accumulates slices s = 0..SK-1 in EXACT sequential order -> 0 ULP, 0 BIT DIFFS!
// ============================================================================
template <int SK, bool IN_FP32>
__device__ __forceinline__ void reduce_sk_32lane(
    const void* C_in, size_t row_col_off, size_t slice_stride,
    float& v0, float& v1, float& v2, float& v3
) {
    v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
    if constexpr (IN_FP32) {
        const float* cf = reinterpret_cast<const float*>(C_in) + row_col_off;
        if constexpr (SK <= 6) {
            float4 t[SK];
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                t[s] = ld_weak_ef_f4(cf + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                v0 += t[s].x; v1 += t[s].y; v2 += t[s].z; v3 += t[s].w;
            }
        } else {
            // Sliding-window 4-deep LDG.E.128.EF prefetch (16 regs -> REG <= 48, 0 spills!)
            float4 q[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                q[s] = ld_weak_ef_f4(cf + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const float4 cur = q[s & 3];
                v0 += cur.x; v1 += cur.y; v2 += cur.z; v3 += cur.w;
                if (s + 4 < SK) {
                    q[s & 3] = ld_weak_ef_f4(cf + (size_t)(s + 4) * slice_stride);
                }
            }
        }
    } else {
        const half* ch = reinterpret_cast<const half*>(C_in) + row_col_off;
        if constexpr (SK <= 6) {
            uint2 r[SK];
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                r[s] = ld_weak_ef_u2(ch + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const half4 cv = *reinterpret_cast<const half4*>(&r[s]);
                v0 += __low2float(cv.x); v1 += __high2float(cv.x);
                v2 += __low2float(cv.y); v3 += __high2float(cv.y);
            }
        } else {
            uint2 q[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                q[s] = ld_weak_ef_u2(ch + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const half4 cv = *reinterpret_cast<const half4*>(&q[s & 3]);
                v0 += __low2float(cv.x); v1 += __high2float(cv.x);
                v2 += __low2float(cv.y); v3 += __high2float(cv.y);
                if (s + 4 < SK) {
                    q[s & 3] = ld_weak_ef_u2(ch + (size_t)(s + 4) * slice_stride);
                }
            }
        }
    }
}

template <int SK, bool IN_FP32>
__device__ __forceinline__ void reduce_sk_16lane_256b(
    const void* C_in, size_t row_col_off, size_t slice_stride,
    float (&v)[8]
) {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = 0.0f;
    if constexpr (IN_FP32) {
        const float* cf = reinterpret_cast<const float*>(C_in) + row_col_off;
        if constexpr (SK <= 3) {
            u32x8 t[SK];
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                t[s] = ld_weak_ef_u8(cf + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                v[0] += __uint_as_float(t[s].w0); v[1] += __uint_as_float(t[s].w1);
                v[2] += __uint_as_float(t[s].w2); v[3] += __uint_as_float(t[s].w3);
                v[4] += __uint_as_float(t[s].w4); v[5] += __uint_as_float(t[s].w5);
                v[6] += __uint_as_float(t[s].w6); v[7] += __uint_as_float(t[s].w7);
            }
        } else {
            // Sliding-window 3-deep LDG.E.256.EF prefetch (24 regs, 96B/thread in flight!)
            u32x8 q[3];
            q[0] = ld_weak_ef_u8(cf);
            q[1] = ld_weak_ef_u8(cf + slice_stride);
            q[2] = ld_weak_ef_u8(cf + 2 * slice_stride);
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const int slot = s % 3;
                const u32x8 cur = q[slot];
                v[0] += __uint_as_float(cur.w0); v[1] += __uint_as_float(cur.w1);
                v[2] += __uint_as_float(cur.w2); v[3] += __uint_as_float(cur.w3);
                v[4] += __uint_as_float(cur.w4); v[5] += __uint_as_float(cur.w5);
                v[6] += __uint_as_float(cur.w6); v[7] += __uint_as_float(cur.w7);
                if (s + 3 < SK) {
                    q[slot] = ld_weak_ef_u8(cf + (size_t)(s + 3) * slice_stride);
                }
            }
        }
    } else {
        const half* ch = reinterpret_cast<const half*>(C_in) + row_col_off;
        if constexpr (SK <= 4) {
            uint4 r[SK];
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                r[s] = ld_weak_ef_u4(ch + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const half2 h0 = *reinterpret_cast<const half2*>(&r[s].x);
                const half2 h1 = *reinterpret_cast<const half2*>(&r[s].y);
                const half2 h2 = *reinterpret_cast<const half2*>(&r[s].z);
                const half2 h3 = *reinterpret_cast<const half2*>(&r[s].w);
                v[0] += __low2float(h0); v[1] += __high2float(h0);
                v[2] += __low2float(h1); v[3] += __high2float(h1);
                v[4] += __low2float(h2); v[5] += __high2float(h2);
                v[6] += __low2float(h3); v[7] += __high2float(h3);
            }
        } else {
            uint4 q[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                q[s] = ld_weak_ef_u4(ch + (size_t)s * slice_stride);
            }
#pragma unroll
            for (int s = 0; s < SK; ++s) {
                const uint4 cur = q[s & 3];
                const half2 h0 = *reinterpret_cast<const half2*>(&cur.x);
                const half2 h1 = *reinterpret_cast<const half2*>(&cur.y);
                const half2 h2 = *reinterpret_cast<const half2*>(&cur.z);
                const half2 h3 = *reinterpret_cast<const half2*>(&cur.w);
                v[0] += __low2float(h0); v[1] += __high2float(h0);
                v[2] += __low2float(h1); v[3] += __high2float(h1);
                v[4] += __low2float(h2); v[5] += __high2float(h2);
                v[6] += __low2float(h3); v[7] += __high2float(h3);
                if (s + 4 < SK) {
                    q[s & 3] = ld_weak_ef_u4(ch + (size_t)(s + 4) * slice_stride);
                }
            }
        }
    }
}

// ============================================================================
// Stage 2A: Optimized BF16 Epilogue Variants 1..4 (ALL ZERO-SPILL, L2::EF, PDL!)
// ============================================================================

// Epi Variant 1: 32-lane 1D Packed FastDiv (g_nb-grouped across M rows -> L1 svh reuse, 0 wasted warps!)
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_bf16_v1_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int wid = (WARPS_PER_CTA == 1)
                  ? (int)blockIdx.x
                  : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    const bool active = (wid < M * total_nb);
    const int g_nb = active ? fastdiv_q(wid, fd_m) : 0;
    const int m = active ? (wid - g_nb * M) : 0;
    const int lane = threadIdx.x & 31;

    uint2 raw_sv{0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u2_ca(sv_p + local_nb * 128 + (lane << 2));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (!active) return;

    const half4 sv = *reinterpret_cast<const half4*>(&raw_sv);
    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(lane << 2);

    float v0, v1, v2, v3;
    reduce_sk_32lane<SK, IN_FP32>(C_in, row_col_off, slice_stride, v0, v1, v2, v3);

    had128_reg(v0, v1, v2, v3, lane);
    v0 *= __low2float(sv.x);
    v1 *= __high2float(sv.x);
    v2 *= __low2float(sv.y);
    v3 *= __high2float(sv.y);

    bf16x4 o;
    o.x = __floats2bfloat162_rn(v0, v1);
    o.y = __floats2bfloat162_rn(v2, v3);
    ((bf16x4*)(Y + (size_t)m * total_out + g_nb * 128))[lane] = o;
}

// Epi Variant 2: 16-lane Half-Warp 256-bit LDG.E.256.EF + STG.E.128 (2 tiles/warp, 4 SHFL.XOR!)
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_bf16_v2_u8_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int hwid = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + (threadIdx.x >> 4));
    const bool active = (hwid < M * total_nb);
    const int g_nb = active ? fastdiv_q(hwid, fd_m) : 0;
    const int m = active ? (hwid - g_nb * M) : 0;
    const int hl = threadIdx.x & 15;

    uint4 raw_sv{0u, 0u, 0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u4_ca(sv_p + local_nb * 128 + (hl << 3));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (__all_sync(0xffffffffu, !active)) return;

    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(hl << 3);

    float v[8];
    reduce_sk_16lane_256b<SK, IN_FP32>(C_in, row_col_off, slice_stride, v);
    had128_reg_f8x16(v, hl);

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_sv.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_sv.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_sv.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_sv.w);
    v[0] *= __low2float(s01); v[1] *= __high2float(s01);
    v[2] *= __low2float(s23); v[3] *= __high2float(s23);
    v[4] *= __low2float(s45); v[5] *= __high2float(s45);
    v[6] *= __low2float(s67); v[7] *= __high2float(s67);

    if (active) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&b0);
        out.y = *reinterpret_cast<uint32_t*>(&b1);
        out.z = *reinterpret_cast<uint32_t*>(&b2);
        out.w = *reinterpret_cast<uint32_t*>(&b3);
        reinterpret_cast<uint4*>(Y + (size_t)m * total_out + g_nb * 128)[hl] = out;
    }
}

// Epi Variant 3: 32-lane Multi-Row-Per-Warp (loads svh ONCE into regs, loops M rows!)
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_bf16_v3_multirow_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out
) {
    const int total_nb = total_out >> 7;
    const int g_nb = (WARPS_PER_CTA == 1)
                   ? (int)blockIdx.x
                   : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    const bool active = (g_nb < total_nb);
    const int lane = threadIdx.x & 31;

    uint2 raw_sv{0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u2_ca(sv_p + local_nb * 128 + (lane << 2));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (!active) return;

    const half4 sv = *reinterpret_cast<const half4*>(&raw_sv);
    const float s0 = __low2float(sv.x);
    const float s1 = __high2float(sv.x);
    const float s2 = __low2float(sv.y);
    const float s3 = __high2float(sv.y);
    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t col_off = (size_t)g_nb * 128 + (size_t)(lane << 2);

    for (int m = 0; m < M; ++m) {
        float v0, v1, v2, v3;
        reduce_sk_32lane<SK, IN_FP32>(C_in, (size_t)m * total_out + col_off, slice_stride, v0, v1, v2, v3);
        had128_reg(v0, v1, v2, v3, lane);
        bf16x4 o;
        o.x = __floats2bfloat162_rn(v0 * s0, v1 * s1);
        o.y = __floats2bfloat162_rn(v2 * s2, v3 * s3);
        ((bf16x4*)(Y + (size_t)m * total_out + g_nb * 128))[lane] = o;
    }
}

// Epi Variant 4: 16-lane Half-Warp 256-bit Multi-Row-Per-Half-Warp (loads svh ONCE!)
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_bf16_v4_u8_multirow_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out
) {
    const int total_nb = total_out >> 7;
    const int g_nb = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + (threadIdx.x >> 4));
    const bool active = (g_nb < total_nb);
    const int hl = threadIdx.x & 15;
    const int safe_gnb = active ? g_nb : 0;

    uint4 raw_sv{0u, 0u, 0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u4_ca(sv_p + local_nb * 128 + (hl << 3));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (__all_sync(0xffffffffu, !active)) return;

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_sv.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_sv.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_sv.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_sv.w);
    const float sc[8] = {
        __low2float(s01), __high2float(s01), __low2float(s23), __high2float(s23),
        __low2float(s45), __high2float(s45), __low2float(s67), __high2float(s67),
    };
    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t col_off = (size_t)safe_gnb * 128 + (size_t)(hl << 3);

    for (int m = 0; m < M; ++m) {
        float v[8];
        reduce_sk_16lane_256b<SK, IN_FP32>(C_in, (size_t)m * total_out + col_off, slice_stride, v);
        had128_reg_f8x16(v, hl);
        if (active) {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0] * sc[0], v[1] * sc[1]);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2] * sc[2], v[3] * sc[3]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4] * sc[4], v[5] * sc[5]);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6] * sc[6], v[7] * sc[7]);
            uint4 out;
            out.x = *reinterpret_cast<uint32_t*>(&b0);
            out.y = *reinterpret_cast<uint32_t*>(&b1);
            out.z = *reinterpret_cast<uint32_t*>(&b2);
            out.w = *reinterpret_cast<uint32_t*>(&b3);
            reinterpret_cast<uint4*>(Y + (size_t)m * total_out + g_nb * 128)[hl] = out;
        }
    }
}

// ============================================================================
// Stage 2B: Optimized Fused Split-K Epilogue + MXFP8 Quantizer (Variants 1 & 2)
//   - 100.000% BIT-EXACT (0 bit diffs on q_out, sf_out, optional y_bf16)
//   - Pipelined L2::evict_first loads, WPC in {1, 2, 4, 8}, 0-carveout, PDL!
// ============================================================================
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA, bool WRITE_BF16>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_mxfp8_v1_kernel(
    const void* C_in,
    uint32_t* __restrict__ q_out,
    uint32_t* __restrict__ sf_out,
    __nv_bfloat16* __restrict__ y_bf16,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int wid = (WARPS_PER_CTA == 1)
                  ? (int)blockIdx.x
                  : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    const bool active = (wid < M * total_nb);
    const int g_nb = active ? fastdiv_q(wid, fd_m) : 0;
    const int m = active ? (wid - g_nb * M) : 0;
    const int lane = threadIdx.x & 31;

    uint2 raw_sv{0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u2_ca(sv_p + local_nb * 128 + (lane << 2));
    }

    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    if (!active) return;

    const half4 sv = *reinterpret_cast<const half4*>(&raw_sv);
    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(lane << 2);

    float v0, v1, v2, v3;
    reduce_sk_32lane<SK, IN_FP32>(C_in, row_col_off, slice_stride, v0, v1, v2, v3);

    had128_reg(v0, v1, v2, v3, lane);
    v0 *= __low2float(sv.x);
    v1 *= __high2float(sv.x);
    v2 *= __low2float(sv.y);
    v3 *= __high2float(sv.y);

    bf16x4 o;
    o.x = __floats2bfloat162_rn(v0, v1);
    o.y = __floats2bfloat162_rn(v2, v3);
    if constexpr (WRITE_BF16) {
        ((bf16x4*)(y_bf16 + (size_t)m * total_out + g_nb * 128))[lane] = o;
    }

    const uint2 raw_bf = *reinterpret_cast<const uint2*>(&o);
    const float b0 = __uint_as_float(raw_bf.x << 16);
    const float b1 = __uint_as_float(raw_bf.x & 0xFFFF0000u);
    const float b2 = __uint_as_float(raw_bf.y << 16);
    const float b3 = __uint_as_float(raw_bf.y & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
#pragma unroll
    for (int sh = 1; sh <= 4; sh <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    }
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    const uint16_t lo = pack_e4m3x2(__fmul_rn(b0, inv), __fmul_rn(b1, inv));
    const uint16_t hi = pack_e4m3x2(__fmul_rn(b2, inv), __fmul_rn(b3, inv));
    q_out[(int64_t)m * (total_out >> 2) + g_nb * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, e8m0, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, e8m0, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, e8m0, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, e8m0, 24);
    if (lane == 0) {
        sf_out[(int64_t)m * total_nb + g_nb] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// MXFP8 Variant 2: 16-lane Half-Warp 256-bit LDG.E.256.EF + STG.E.64 (q_out) + ONLY 2 SHFL.XOR for amax!
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA, bool WRITE_BF16>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_mxfp8_v2_u8_kernel(
    const void* C_in,
    uint32_t* __restrict__ q_out,
    uint32_t* __restrict__ sf_out,
    __nv_bfloat16* __restrict__ y_bf16,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int hwid = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + (threadIdx.x >> 4));
    const bool active = (hwid < M * total_nb);
    const int g_nb = active ? fastdiv_q(hwid, fd_m) : 0;
    const int m = active ? (hwid - g_nb * M) : 0;
    const int hl = threadIdx.x & 15;

    uint4 raw_sv{0u, 0u, 0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u4_ca(sv_p + local_nb * 128 + (hl << 3));
    }

    if constexpr (PDL) {
        pdl_wait();
        pdl_launch_dependents();
    }
    if (__all_sync(0xffffffffu, !active)) return;

    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(hl << 3);

    float v[8];
    reduce_sk_16lane_256b<SK, IN_FP32>(C_in, row_col_off, slice_stride, v);
    had128_reg_f8x16(v, hl);

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_sv.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_sv.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_sv.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_sv.w);
    v[0] *= __low2float(s01); v[1] *= __high2float(s01);
    v[2] *= __low2float(s23); v[3] *= __high2float(s23);
    v[4] *= __low2float(s45); v[5] *= __high2float(s45);
    v[6] *= __low2float(s67); v[7] *= __high2float(s67);

    __nv_bfloat162 bf0 = __floats2bfloat162_rn(v[0], v[1]);
    __nv_bfloat162 bf1 = __floats2bfloat162_rn(v[2], v[3]);
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(v[4], v[5]);
    __nv_bfloat162 bf3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 raw_bf;
    raw_bf.x = *reinterpret_cast<uint32_t*>(&bf0);
    raw_bf.y = *reinterpret_cast<uint32_t*>(&bf1);
    raw_bf.z = *reinterpret_cast<uint32_t*>(&bf2);
    raw_bf.w = *reinterpret_cast<uint32_t*>(&bf3);
    if constexpr (WRITE_BF16) {
        if (active) {
            reinterpret_cast<uint4*>(y_bf16 + (size_t)m * total_out + g_nb * 128)[hl] = raw_bf;
        }
    }

    const float b0 = __uint_as_float(raw_bf.x << 16);
    const float b1 = __uint_as_float(raw_bf.x & 0xFFFF0000u);
    const float b2 = __uint_as_float(raw_bf.y << 16);
    const float b3 = __uint_as_float(raw_bf.y & 0xFFFF0000u);
    const float b4 = __uint_as_float(raw_bf.z << 16);
    const float b5 = __uint_as_float(raw_bf.z & 0xFFFF0000u);
    const float b6 = __uint_as_float(raw_bf.w << 16);
    const float b7 = __uint_as_float(raw_bf.w & 0xFFFF0000u);

    float am_lo = fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3)));
    float am_hi = fmaxf(fmaxf(fabsf(b4), fabsf(b5)), fmaxf(fabsf(b6), fabsf(b7)));
    float amax = fmaxf(am_lo, am_hi);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 16));

    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    const uint16_t p0 = pack_e4m3x2(__fmul_rn(b0, inv), __fmul_rn(b1, inv));
    const uint16_t p1 = pack_e4m3x2(__fmul_rn(b2, inv), __fmul_rn(b3, inv));
    const uint16_t p2 = pack_e4m3x2(__fmul_rn(b4, inv), __fmul_rn(b5, inv));
    const uint16_t p3 = pack_e4m3x2(__fmul_rn(b6, inv), __fmul_rn(b7, inv));

    const uint32_t s0 = __shfl_sync(0xffffffffu, e8m0, 0, 16);
    const uint32_t s1 = __shfl_sync(0xffffffffu, e8m0, 4, 16);
    const uint32_t s2 = __shfl_sync(0xffffffffu, e8m0, 8, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, e8m0, 12, 16);

    if (active) {
        uint2 qpack;
        qpack.x = (uint32_t)p0 | ((uint32_t)p1 << 16);
        qpack.y = (uint32_t)p2 | ((uint32_t)p3 << 16);
        reinterpret_cast<uint2*>(q_out + (int64_t)m * (total_out >> 2) + g_nb * 32)[hl] = qpack;
        if (hl == 0) {
            sf_out[(int64_t)m * total_nb + g_nb] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    }
}

// ============================================================================
// Stage 2C: Optimized Fused Split-K Epilogue + ClampedReLU2 (Variants 1 & 2)
// ============================================================================
template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA, bool PRE_BF16_ROUND>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_clamped_relu2_v1_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    float clamp_scale, float inv_clamp_scale,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int wid = (WARPS_PER_CTA == 1)
                  ? (int)blockIdx.x
                  : (int)(blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5));
    const bool active = (wid < M * total_nb);
    const int g_nb = active ? fastdiv_q(wid, fd_m) : 0;
    const int m = active ? (wid - g_nb * M) : 0;
    const int lane = threadIdx.x & 31;

    uint2 raw_sv{0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u2_ca(sv_p + local_nb * 128 + (lane << 2));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (!active) return;

    const half4 sv = *reinterpret_cast<const half4*>(&raw_sv);
    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(lane << 2);

    float v0, v1, v2, v3;
    reduce_sk_32lane<SK, IN_FP32>(C_in, row_col_off, slice_stride, v0, v1, v2, v3);

    had128_reg(v0, v1, v2, v3, lane);
    v0 *= __low2float(sv.x);
    v1 *= __high2float(sv.x);
    v2 *= __low2float(sv.y);
    v3 *= __high2float(sv.y);

    if constexpr (PRE_BF16_ROUND) {
        bf16x4 tmp;
        tmp.x = __floats2bfloat162_rn(v0, v1);
        tmp.y = __floats2bfloat162_rn(v2, v3);
        const uint2 raw_bf = *reinterpret_cast<const uint2*>(&tmp);
        v0 = __uint_as_float(raw_bf.x << 16);
        v1 = __uint_as_float(raw_bf.x & 0xFFFF0000u);
        v2 = __uint_as_float(raw_bf.y << 16);
        v3 = __uint_as_float(raw_bf.y & 0xFFFF0000u);
    }

    v0 = clamped_relu2_elem(v0, clamp_scale, inv_clamp_scale);
    v1 = clamped_relu2_elem(v1, clamp_scale, inv_clamp_scale);
    v2 = clamped_relu2_elem(v2, clamp_scale, inv_clamp_scale);
    v3 = clamped_relu2_elem(v3, clamp_scale, inv_clamp_scale);

    bf16x4 o;
    o.x = __floats2bfloat162_rn(v0, v1);
    o.y = __floats2bfloat162_rn(v2, v3);
    ((bf16x4*)(Y + (size_t)m * total_out + g_nb * 128))[lane] = o;
}

template <int SK, bool IN_FP32, bool PDL, int WARPS_PER_CTA, bool PRE_BF16_ROUND>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void epilogue_reduce_clamped_relu2_v2_u8_kernel(
    const void* C_in,
    __nv_bfloat16* __restrict__ Y,
    const SvhArgs svh_a,
    int M, int m_pad, int total_out,
    float clamp_scale, float inv_clamp_scale,
    FastDiv fd_m
) {
    const int total_nb = total_out >> 7;
    const int hwid = (int)(blockIdx.x * (WARPS_PER_CTA * 2) + (threadIdx.x >> 4));
    const bool active = (hwid < M * total_nb);
    const int g_nb = active ? fastdiv_q(hwid, fd_m) : 0;
    const int m = active ? (hwid - g_nb * M) : 0;
    const int hl = threadIdx.x & 15;

    uint4 raw_sv{0u, 0u, 0u, 0u};
    if (active) {
        int local_nb = 0;
        const half* sv_p = pick_svh(svh_a, g_nb, local_nb);
        raw_sv = ld_u4_ca(sv_p + local_nb * 128 + (hl << 3));
    }

    if constexpr (PDL) {
        pdl_wait();
    }
    if (__all_sync(0xffffffffu, !active)) return;

    const size_t slice_stride = (size_t)m_pad * (size_t)total_out;
    const size_t row_col_off = (size_t)m * (size_t)total_out + (size_t)g_nb * 128 + (size_t)(hl << 3);

    float v[8];
    reduce_sk_16lane_256b<SK, IN_FP32>(C_in, row_col_off, slice_stride, v);
    had128_reg_f8x16(v, hl);

    const half2 s01 = *reinterpret_cast<const half2*>(&raw_sv.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&raw_sv.y);
    const half2 s45 = *reinterpret_cast<const half2*>(&raw_sv.z);
    const half2 s67 = *reinterpret_cast<const half2*>(&raw_sv.w);
    v[0] *= __low2float(s01); v[1] *= __high2float(s01);
    v[2] *= __low2float(s23); v[3] *= __high2float(s23);
    v[4] *= __low2float(s45); v[5] *= __high2float(s45);
    v[6] *= __low2float(s67); v[7] *= __high2float(s67);

    if constexpr (PRE_BF16_ROUND) {
        __nv_bfloat162 bf0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 bf1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 bf2 = __floats2bfloat162_rn(v[4], v[5]);
        __nv_bfloat162 bf3 = __floats2bfloat162_rn(v[6], v[7]);
        uint32_t r0 = *reinterpret_cast<uint32_t*>(&bf0);
        uint32_t r1 = *reinterpret_cast<uint32_t*>(&bf1);
        uint32_t r2 = *reinterpret_cast<uint32_t*>(&bf2);
        uint32_t r3 = *reinterpret_cast<uint32_t*>(&bf3);
        v[0] = __uint_as_float(r0 << 16); v[1] = __uint_as_float(r0 & 0xFFFF0000u);
        v[2] = __uint_as_float(r1 << 16); v[3] = __uint_as_float(r1 & 0xFFFF0000u);
        v[4] = __uint_as_float(r2 << 16); v[5] = __uint_as_float(r2 & 0xFFFF0000u);
        v[6] = __uint_as_float(r3 << 16); v[7] = __uint_as_float(r3 & 0xFFFF0000u);
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = clamped_relu2_elem(v[j], clamp_scale, inv_clamp_scale);
    }

    if (active) {
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
        uint4 out;
        out.x = *reinterpret_cast<uint32_t*>(&b0);
        out.y = *reinterpret_cast<uint32_t*>(&b1);
        out.z = *reinterpret_cast<uint32_t*>(&b2);
        out.w = *reinterpret_cast<uint32_t*>(&b3);
        reinterpret_cast<uint4*>(Y + (size_t)m * total_out + g_nb * 128)[hl] = out;
    }
}

// Reference copy of quant_bf16_to_mxfp8_kernel (0-carveout!)
__global__ void ref_quant_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ q_out,
    uint32_t* __restrict__ sf_out,
    int M, int K, FastDiv fd_k128
) {
    const int k128 = K >> 7;
    const int bid = blockIdx.x;
    const int row = fastdiv_q(bid, fd_k128);
    const int s = bid - row * k128;
    const int lane = threadIdx.x;
    const int g = lane >> 3;
    const int pos = (lane & 7) * 4;

    const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t)row * K + s * 128 + g * 32 + pos);
    const float v0 = __uint_as_float(raw.x << 16);
    const float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float v2 = __uint_as_float(raw.y << 16);
    const float v3 = __uint_as_float(raw.y & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int sh = 1; sh <= 4; sh <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    }
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    const uint16_t lo = pack_e4m3x2(__fmul_rn(v0, inv), __fmul_rn(v1, inv));
    const uint16_t hi = pack_e4m3x2(__fmul_rn(v2, inv), __fmul_rn(v3, inv));
    q_out[(int64_t)row * (K >> 2) + s * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, e8m0, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, e8m0, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, e8m0, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, e8m0, 24);
    if (lane == 0) {
        sf_out[(int64_t)row * k128 + s] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    pdl_launch_dependents();
}

// ============================================================================
// CUDA Driver API loader with cuLaunchKernelEx (PDL attr=6) support
// ============================================================================
using fn_cuModuleLoad = CUresult (*)(CUmodule*, const char*);
using fn_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel = CUresult (*)(
    CUfunction, unsigned, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);
using fn_cuLaunchKernelEx = CUresult (*)(
    const CUlaunchConfig*, CUfunction, void**, void**);

struct DrvApi {
    fn_cuModuleLoad load = nullptr;
    fn_cuModuleGetFunction getfn = nullptr;
    fn_cuLaunchKernel launch = nullptr;
    fn_cuLaunchKernelEx launch_ex = nullptr;
    bool ok = false;
    DrvApi() {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        load = (fn_cuModuleLoad)dlsym(h, "cuModuleLoad");
        getfn = (fn_cuModuleGetFunction)dlsym(h, "cuModuleGetFunction");
        launch = (fn_cuLaunchKernel)dlsym(h, "cuLaunchKernel");
        launch_ex = (fn_cuLaunchKernelEx)dlsym(h, "cuLaunchKernelEx");
        ok = (load && getfn && launch);
    }
};

DrvApi& drv() { static DrvApi api; return api; }

struct LoadedCubin {
    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    bool ok = false;
};

std::mutex g_mu;
std::unordered_map<std::string, LoadedCubin> g_cubins;

LoadedCubin* get_cubin(int dev, const std::string& path, const std::string& sym) {
    std::string key = std::to_string(dev) + "|" + path + "|" + sym;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_cubins.find(key);
    if (it != g_cubins.end()) return it->second.ok ? &it->second : nullptr;

    LoadedCubin& c = g_cubins[key];
    if (!drv().ok) return nullptr;
    if (drv().load(&c.mod, path.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&c.fn, c.mod, sym.c_str()) != CUDA_SUCCESS) return nullptr;
    c.ok = true;
    return &c;
}

// SM120 CO-RESIDENCY LAW (W18/W19):
// 0B-SMEM kernels MUST leave cudaFuncAttributePreferredSharedMemoryCarveout at
// cudaSharedmemCarveoutDefault (-1). Setting 33% or 0% causes +15..190 us stalls
// under concurrent || moe_w4a8_v5 (MaxShared)! Therefore launch_rt_kernel NEVER
// overrides carveout on these 0B-SMEM kernels.
template <typename Fn, typename... Args>
void launch_rt_kernel(
    dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, Fn fn, Args... args
) {
    if (use_pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
    } else {
        fn<<<grid, block, 0, stream>>>(args...);
    }
}

void launch_cubin_raw(
    CUfunction fn, unsigned grid_x, unsigned block_x, cudaStream_t stream, bool use_pdl, void** args
) {
    CUresult rc;
    if (use_pdl && drv().launch_ex) {
        CUlaunchAttribute attr[1];
        attr[0].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
        attr[0].value.programmaticStreamSerializationAllowed = 1;
        CUlaunchConfig cfg = {};
        cfg.gridDimX = grid_x; cfg.gridDimY = 1; cfg.gridDimZ = 1;
        cfg.blockDimX = block_x; cfg.blockDimY = 1; cfg.blockDimZ = 1;
        cfg.sharedMemBytes = 0;
        cfg.hStream = (CUstream)stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        rc = drv().launch_ex(&cfg, fn, args, nullptr);
    } else {
        rc = drv().launch(fn, grid_x, 1, 1, block_x, 1, 1, 0, (CUstream)stream, args, nullptr);
    }
    TORCH_CHECK(rc == CUDA_SUCCESS, "cuLaunchKernel(Ex) failed rc=", (int)rc);
}

// ---------------- Stage 0 unified dispatcher (Variants 0..9, WPC 1,2,4,8) ----------------
template <int M_PAD, bool PDL, int WPC>
void launch_stage_in_impl(
    int variant, cudaStream_t stream,
    const __nv_bfloat16* xp, half* ap,
    const SuhArgs& suh_a, int M, int K
) {
    const int kchunks = K >> 7;
    const dim3 b(WPC * 32, 1, 1);
    if (variant <= 1) {
        dim3 g((kchunks + WPC - 1) / WPC, M, suh_a.num_shards);
        stage_in_v1_nodiv_nospill_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, K);
    } else if (variant == 2) {
        dim3 g((kchunks + WPC - 1) / WPC, suh_a.num_shards, 1);
        if (M == 1)      stage_in_v2_multirow_u2_kernel<M_PAD, PDL, WPC, 1><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
        else if (M == 4) stage_in_v2_multirow_u2_kernel<M_PAD, PDL, WPC, 4><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
        else if (M == 8) stage_in_v2_multirow_u2_kernel<M_PAD, PDL, WPC, 8><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
        else             stage_in_v2_multirow_u2_kernel<M_PAD, PDL, WPC, 0><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
    } else if (variant == 3) {
        const int hws = WPC * 2;
        dim3 g((kchunks + hws - 1) / hws, M, suh_a.num_shards);
        stage_in_v3_u4_1row_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, K);
    } else if (variant == 4) {
        const int hws = WPC * 2;
        dim3 g((kchunks + hws - 1) / hws, suh_a.num_shards, 1);
        if (M == 1)      stage_in_v4_u4_multirow_kernel<M_PAD, PDL, WPC, 1><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
        else if (M == 4) stage_in_v4_u4_multirow_kernel<M_PAD, PDL, WPC, 4><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
        else             stage_in_v4_u4_multirow_kernel<M_PAD, PDL, WPC, 0><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
    } else if (variant == 5) {
        dim3 g((kchunks + WPC - 1) / WPC, (M + 1) / 2, suh_a.num_shards);
        stage_in_v5_u4_2rows_per_warp_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
    } else if (variant == 6) {
        const int hws = WPC * 2;
        dim3 g((kchunks + hws - 1) / hws, M, 1);
        stage_in_v6_u4_multishard_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, K);
    } else if (variant == 7) {
        const int qws = WPC * 4;
        dim3 g((kchunks + qws - 1) / qws, M, suh_a.num_shards);
        stage_in_v7_u8_1row_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, K);
    } else if (variant == 8) {
        const int qws = WPC * 4;
        dim3 g((kchunks + qws - 1) / qws, suh_a.num_shards, 1);
        stage_in_v8_u8_multirow_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
    } else {
        dim3 g((kchunks + WPC - 1) / WPC, (M + 3) / 4, 1);
        stage_in_v9_u8_4rows_multishard_kernel<M_PAD, PDL, WPC><<<g, b, 0, stream>>>(xp, ap, suh_a, M, K);
    }
}

template <int M_PAD, bool PDL>
void dispatch_stage_in_v4(
    int variant, int wpc, cudaStream_t stream,
    const __nv_bfloat16* xp, half* ap,
    const SuhArgs& suh_a, int M, int K
) {
    if (wpc == 1)      launch_stage_in_impl<M_PAD, PDL, 1>(variant, stream, xp, ap, suh_a, M, K);
    else if (wpc == 2) launch_stage_in_impl<M_PAD, PDL, 2>(variant, stream, xp, ap, suh_a, M, K);
    else if (wpc == 8) launch_stage_in_impl<M_PAD, PDL, 8>(variant, stream, xp, ap, suh_a, M, K);
    else               launch_stage_in_impl<M_PAD, PDL, 4>(variant, stream, xp, ap, suh_a, M, K);
}

// ---------------- Stage 2 BF16 dispatcher (Variants 1..4, WPC 1,2,4,8) ----------------
template <bool IN_FP32, bool PDL, int WPC>
void dispatch_epi_bf16_impl(
    int epi_variant, int sk, cudaStream_t stream,
    const void* c_in, __nv_bfloat16* y, const SvhArgs& svh_a,
    int M, int m_pad, int total_out
) {
    const int total_nb = total_out >> 7;
    const FastDiv fd_m = make_fastdiv(M);
    const dim3 b(WPC * 32, 1, 1);

    if (epi_variant == 2) {
        const int tiles = M * total_nb;
        const dim3 g((tiles + WPC * 2 - 1) / (WPC * 2), 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_bf16_v2_u8_kernel<S, IN_FP32, PDL, WPC>, c_in, y, svh_a, M, m_pad, total_out, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_bf16_v2: ", sk);
        }
#undef CASE_SK
    } else if (epi_variant == 3) {
        const dim3 g((total_nb + WPC - 1) / WPC, 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_bf16_v3_multirow_kernel<S, IN_FP32, PDL, WPC>, c_in, y, svh_a, M, m_pad, total_out); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_bf16_v3: ", sk);
        }
#undef CASE_SK
    } else if (epi_variant == 4) {
        const dim3 g((total_nb + WPC * 2 - 1) / (WPC * 2), 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_bf16_v4_u8_multirow_kernel<S, IN_FP32, PDL, WPC>, c_in, y, svh_a, M, m_pad, total_out); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_bf16_v4: ", sk);
        }
#undef CASE_SK
    } else {
        const int warps = M * total_nb;
        const dim3 g((warps + WPC - 1) / WPC, 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_bf16_v1_kernel<S, IN_FP32, PDL, WPC>, c_in, y, svh_a, M, m_pad, total_out, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_bf16_v1: ", sk);
        }
#undef CASE_SK
    }
}

void launch_epi_bf16(
    int epi_variant, int wpc, bool c_is_fp32, bool use_pdl, int sk, cudaStream_t stream,
    const void* c_in, __nv_bfloat16* y, const SvhArgs& svh_a,
    int M, int m_pad, int total_out
) {
    auto run = [&](auto f_tag, auto p_tag) {
        constexpr bool F = decltype(f_tag)::value;
        constexpr bool P = decltype(p_tag)::value;
        if (wpc == 1)      dispatch_epi_bf16_impl<F, P, 1>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out);
        else if (wpc == 2) dispatch_epi_bf16_impl<F, P, 2>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out);
        else if (wpc == 8) dispatch_epi_bf16_impl<F, P, 8>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out);
        else               dispatch_epi_bf16_impl<F, P, 4>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out);
    };
    if (c_is_fp32) {
        if (use_pdl) run(std::true_type{}, std::true_type{});
        else         run(std::true_type{}, std::false_type{});
    } else {
        if (use_pdl) run(std::false_type{}, std::true_type{});
        else         run(std::false_type{}, std::false_type{});
    }
}

// ---------------- Stage 2 MXFP8 dispatcher (Variants 1 & 2, WPC 1,2,4,8) ----------------
template <bool IN_FP32, bool PDL, int WPC, bool WRITE_BF16>
void dispatch_epi_mxfp8_impl(
    int epi_variant, int sk, cudaStream_t stream,
    const void* c_in, uint32_t* q_out, uint32_t* sf_out, __nv_bfloat16* y_bf16,
    const SvhArgs& svh_a, int M, int m_pad, int total_out
) {
    const int total_nb = total_out >> 7;
    const FastDiv fd_m = make_fastdiv(M);
    const dim3 b(WPC * 32, 1, 1);

    if (epi_variant == 2) {
        const int tiles = M * total_nb;
        const dim3 g((tiles + WPC * 2 - 1) / (WPC * 2), 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_mxfp8_v2_u8_kernel<S, IN_FP32, PDL, WPC, WRITE_BF16>, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_mxfp8_v2: ", sk);
        }
#undef CASE_SK
    } else {
        const int warps = M * total_nb;
        const dim3 g((warps + WPC - 1) / WPC, 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_mxfp8_v1_kernel<S, IN_FP32, PDL, WPC, WRITE_BF16>, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_mxfp8_v1: ", sk);
        }
#undef CASE_SK
    }
}

void launch_epi_mxfp8(
    int epi_variant, int wpc, bool c_is_fp32, bool use_pdl, bool write_bf16, int sk, cudaStream_t stream,
    const void* c_in, uint32_t* q_out, uint32_t* sf_out, __nv_bfloat16* y_bf16,
    const SvhArgs& svh_a, int M, int m_pad, int total_out
) {
    auto run = [&](auto f_tag, auto p_tag, auto w_tag) {
        constexpr bool F = decltype(f_tag)::value;
        constexpr bool P = decltype(p_tag)::value;
        constexpr bool WB = decltype(w_tag)::value;
        if (wpc == 1)      dispatch_epi_mxfp8_impl<F, P, 1, WB>(epi_variant, sk, stream, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out);
        else if (wpc == 2) dispatch_epi_mxfp8_impl<F, P, 2, WB>(epi_variant, sk, stream, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out);
        else if (wpc == 8) dispatch_epi_mxfp8_impl<F, P, 8, WB>(epi_variant, sk, stream, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out);
        else               dispatch_epi_mxfp8_impl<F, P, 4, WB>(epi_variant, sk, stream, c_in, q_out, sf_out, y_bf16, svh_a, M, m_pad, total_out);
    };
    auto run_wb = [&](auto f_tag, auto p_tag) {
        if (write_bf16) run(f_tag, p_tag, std::true_type{});
        else            run(f_tag, p_tag, std::false_type{});
    };
    if (c_is_fp32) {
        if (use_pdl) run_wb(std::true_type{}, std::true_type{});
        else         run_wb(std::true_type{}, std::false_type{});
    } else {
        if (use_pdl) run_wb(std::false_type{}, std::true_type{});
        else         run_wb(std::false_type{}, std::false_type{});
    }
}

// ---------------- Stage 2 ClampedReLU2 dispatcher (Variants 1 & 2, WPC 1,2,4,8) ----------------
template <bool IN_FP32, bool PDL, int WPC, bool PRE_BF16_ROUND>
void dispatch_epi_relu2_impl(
    int epi_variant, int sk, cudaStream_t stream,
    const void* c_in, __nv_bfloat16* y, const SvhArgs& svh_a,
    int M, int m_pad, int total_out, float cs, float ics
) {
    const int total_nb = total_out >> 7;
    const FastDiv fd_m = make_fastdiv(M);
    const dim3 b(WPC * 32, 1, 1);

    if (epi_variant == 2) {
        const int tiles = M * total_nb;
        const dim3 g((tiles + WPC * 2 - 1) / (WPC * 2), 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_clamped_relu2_v2_u8_kernel<S, IN_FP32, PDL, WPC, PRE_BF16_ROUND>, c_in, y, svh_a, M, m_pad, total_out, cs, ics, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_clamped_relu2_v2: ", sk);
        }
#undef CASE_SK
    } else {
        const int warps = M * total_nb;
        const dim3 g((warps + WPC - 1) / WPC, 1, 1);
#define CASE_SK(S) case S: launch_rt_kernel(g, b, stream, PDL, epilogue_reduce_clamped_relu2_v1_kernel<S, IN_FP32, PDL, WPC, PRE_BF16_ROUND>, c_in, y, svh_a, M, m_pad, total_out, cs, ics, fd_m); return;
        switch (sk) {
            CASE_SK(1) CASE_SK(2) CASE_SK(3) CASE_SK(4) CASE_SK(5) CASE_SK(6)
            CASE_SK(7) CASE_SK(8) CASE_SK(11) CASE_SK(12) CASE_SK(16) CASE_SK(22)
            default: TORCH_CHECK(false, "Unsupported SK in epilogue_reduce_clamped_relu2_v1: ", sk);
        }
#undef CASE_SK
    }
}

void launch_epi_relu2(
    int epi_variant, int wpc, bool c_is_fp32, bool use_pdl, bool pre_bf16_round, int sk, cudaStream_t stream,
    const void* c_in, __nv_bfloat16* y, const SvhArgs& svh_a,
    int M, int m_pad, int total_out, float cs, float ics
) {
    auto run = [&](auto f_tag, auto p_tag, auto r_tag) {
        constexpr bool F = decltype(f_tag)::value;
        constexpr bool P = decltype(p_tag)::value;
        constexpr bool R = decltype(r_tag)::value;
        if (wpc == 1)      dispatch_epi_relu2_impl<F, P, 1, R>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out, cs, ics);
        else if (wpc == 2) dispatch_epi_relu2_impl<F, P, 2, R>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out, cs, ics);
        else if (wpc == 8) dispatch_epi_relu2_impl<F, P, 8, R>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out, cs, ics);
        else               dispatch_epi_relu2_impl<F, P, 4, R>(epi_variant, sk, stream, c_in, y, svh_a, M, m_pad, total_out, cs, ics);
    };
    auto run_r = [&](auto f_tag, auto p_tag) {
        if (pre_bf16_round) run(f_tag, p_tag, std::true_type{});
        else                run(f_tag, p_tag, std::false_type{});
    };
    if (c_is_fp32) {
        if (use_pdl) run_r(std::true_type{}, std::true_type{});
        else         run_r(std::true_type{}, std::false_type{});
    } else {
        if (use_pdl) run_r(std::false_type{}, std::true_type{});
        else         run_r(std::false_type{}, std::false_type{});
    }
}

void build_suh_svh(
    const std::vector<int64_t>& suh_ptrs,
    const std::vector<int64_t>& svh_ptrs,
    const std::vector<int64_t>& out_widths,
    SuhArgs& suh_a, SvhArgs& svh_a
) {
    const int nshards = (int)suh_ptrs.size();
    suh_a = {}; suh_a.num_shards = nshards;
    svh_a = {}; svh_a.num_shards = nshards;
    int nb_acc = 0;
    for (int s = 0; s < nshards; ++s) {
        const half* up = reinterpret_cast<const half*>(suh_ptrs[s]);
        const half* vp = reinterpret_cast<const half*>(svh_ptrs[s]);
        nb_acc += (int)out_widths[s] >> 7;
        if (s == 0) { suh_a.s0 = up; svh_a.s0 = vp; svh_a.e0 = nb_acc; }
        else if (s == 1) { suh_a.s1 = up; svh_a.s1 = vp; svh_a.e1 = nb_acc; }
        else if (s == 2) { suh_a.s2 = up; svh_a.s2 = vp; svh_a.e2 = nb_acc; }
        else if (s == 3) { suh_a.s3 = up; svh_a.s3 = vp; }
    }
}

}  // namespace

// ============================================================================
// Python bindings (100% ABI-compatible drop-in replacement for exl3_narrow_ext.cu)
// ============================================================================
int exl3_splitk_preload(int dev, const std::string& cubin_path, const std::string& sym) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);
    return get_cubin(dev, cubin_path, sym) ? 0 : -2;
}

void exl3_stage_in_bench(
    torch::Tensor x,
    torch::Tensor a_had,
    std::vector<int64_t> suh_ptrs,
    int64_t m_pad,
    int64_t variant,
    int64_t wpc,
    bool use_pdl,
    int64_t carveout_pct
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    std::vector<int64_t> dummy_svh(suh_ptrs.size(), 0);
    std::vector<int64_t> dummy_w(suh_ptrs.size(), 128);
    SuhArgs suh_a; SvhArgs svh_a;
    build_suh_svh(suh_ptrs, dummy_svh, dummy_w, suh_a, svh_a);

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
    if (m_pad == 8) {
        if (use_pdl) dispatch_stage_in_v4<8, true>((int)variant, (int)wpc, stream, xp, ap, suh_a, M, K);
        else         dispatch_stage_in_v4<8, false>((int)variant, (int)wpc, stream, xp, ap, suh_a, M, K);
    } else {
        if (use_pdl) dispatch_stage_in_v4<16, true>((int)variant, (int)wpc, stream, xp, ap, suh_a, M, K);
        else         dispatch_stage_in_v4<16, false>((int)variant, (int)wpc, stream, xp, ap, suh_a, M, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_epilogue_bench(
    torch::Tensor c_buf,
    torch::Tensor y,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t M,
    int64_t m_pad,
    int64_t sk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t epi_variant,
    int64_t epi_wpc
) {
    if (M == 0) return;
    int total_out = 0;
    for (auto w : out_widths) total_out += (int)w;
    const c10::cuda::OptionalCUDAGuard guard(y.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    std::vector<int64_t> dummy_suh(svh_ptrs.size(), 0);
    SuhArgs suh_a; SvhArgs svh_a;
    build_suh_svh(dummy_suh, svh_ptrs, out_widths, suh_a, svh_a);

    launch_epi_bf16(
        (int)epi_variant, (int)epi_wpc, c_is_fp32, use_pdl, (int)sk, stream,
        c_buf.data_ptr(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        svh_a, (int)M, (int)m_pad, total_out
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_fused_bf16(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor d_desc,
    torch::Tensor a_had,
    std::vector<int64_t> suh_ptrs,
    int64_t m_pad,
    int64_t total_warps,
    bool use_pdl,
    int64_t carveout_pct,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t stage_variant = 2,
    int64_t stage_wpc = 4,
    int64_t stage_mask = 3,
    int64_t sk = 1,
    c10::optional<torch::Tensor> partials_opt = c10::nullopt,
    c10::optional<torch::Tensor> counters_opt = c10::nullopt
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const int total_out = (int)y.size(1);
    const int dev = x.device().index();

    LoadedCubin* cub = nullptr;
    if (stage_mask & 2) {
        cub = get_cubin(dev, cubin_path, sym);
        TORCH_CHECK(cub != nullptr, "exl3_dense_sass_fused_bf16: cubin load failed: ", cubin_path, " sym=", sym);
    }

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    if (stage_mask & 1) {
        std::vector<int64_t> dummy_svh(suh_ptrs.size(), 0);
        std::vector<int64_t> dummy_w(suh_ptrs.size(), 128);
        SuhArgs suh_a; SvhArgs svh_a;
        build_suh_svh(suh_ptrs, dummy_svh, dummy_w, suh_a, svh_a);
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
        if (m_pad == 8) {
            if (use_pdl) dispatch_stage_in_v4<8, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<8, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        } else {
            if (use_pdl) dispatch_stage_in_v4<16, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<16, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        }
    }

    if (stage_mask & 2) {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        uint64_t y_p = (uint64_t)y.data_ptr();
        uint32_t out_stride = (uint32_t)(total_out * 2);
        uint32_t m_act = (uint32_t)M;
        const unsigned grid_x = (unsigned)((total_out >> 7) * (int)sk);
        const unsigned block_x = (unsigned)(total_warps * 32);
        if (sk <= 1) {
            void* args[] = { (void*)&desc_p, (void*)&y_p, (void*)&out_stride, (void*)&m_act };
            launch_cubin_raw(cub->fn, grid_x, block_x, stream, use_pdl, args);
        } else {
            TORCH_CHECK(partials_opt.has_value() && counters_opt.has_value(),
                        "SK > 1 fused SASS requires partials and counters tensors");
            uint64_t part_p = (uint64_t)partials_opt->data_ptr();
            uint64_t ctr_p = (uint64_t)counters_opt->data_ptr();
            void* args[] = {
                (void*)&desc_p, (void*)&y_p, (void*)&out_stride, (void*)&m_act,
                (void*)&part_p, (void*)&ctr_p,
            };
            launch_cubin_raw(cub->fn, grid_x, block_x, stream, use_pdl, args);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_k7_splitk_bf16(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor d_desc,
    torch::Tensor a_had,
    torch::Tensor c_buf,
    std::vector<int64_t> suh_ptrs,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,
    int64_t sk,
    int64_t wk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t carveout_pct,
    int64_t epi_warps_per_cta,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t stage_warps_per_cta = 4,
    int64_t stage_mask = 7,
    int64_t cols_per_cta = 32,
    int64_t stage_variant = 0,
    int64_t epi_variant = 1
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const int total_out = (int)y.size(1);
    const int dev = x.device().index();

    LoadedCubin* cub = nullptr;
    if (stage_mask & 2) {
        cub = get_cubin(dev, cubin_path, sym);
        TORCH_CHECK(cub != nullptr, "exl3_dense_sass_k7_splitk_bf16: cubin load failed: ", cubin_path, " sym=", sym);
    }

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    SuhArgs suh_a; SvhArgs svh_a;
    build_suh_svh(suh_ptrs, svh_ptrs, out_widths, suh_a, svh_a);

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>());
    half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
    const void* cp = c_buf.data_ptr();

    if (stage_mask & 1) {
        if (m_pad == 8) {
            if (use_pdl) dispatch_stage_in_v4<8, true>((int)stage_variant, (int)stage_warps_per_cta, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<8, false>((int)stage_variant, (int)stage_warps_per_cta, stream, xp, ap, suh_a, M, K);
        } else {
            if (use_pdl) dispatch_stage_in_v4<16, true>((int)stage_variant, (int)stage_warps_per_cta, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<16, false>((int)stage_variant, (int)stage_warps_per_cta, stream, xp, ap, suh_a, M, K);
        }
    }

    if (stage_mask & 2) {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        void* args[] = { (void*)&desc_p };
        const unsigned grid_x = (unsigned)((total_out / (int)cols_per_cta) * sk);
        const unsigned block_x = (unsigned)(wk * 32);
        launch_cubin_raw(cub->fn, grid_x, block_x, stream, use_pdl, args);
    }

    if (stage_mask & 4) {
        launch_epi_bf16((int)epi_variant, (int)epi_warps_per_cta, c_is_fp32, use_pdl, (int)sk, stream,
                        cp, yp, svh_a, M, (int)m_pad, total_out);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_splitk_mxfp8(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor sf_out,
    c10::optional<torch::Tensor> y_bf16_opt,
    torch::Tensor d_desc,
    torch::Tensor a_had,
    torch::Tensor c_buf,
    std::vector<int64_t> suh_ptrs,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,
    int64_t sk,
    int64_t wk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t carveout_pct,
    int64_t epi_warps_per_cta,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t stage_variant = 2,
    int64_t stage_wpc = 4,
    int64_t stage_mask = 7,
    int64_t epi_variant = 1
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    int total_out = 0;
    for (auto w : out_widths) total_out += (int)w;
    const int dev = x.device().index();

    LoadedCubin* cub = nullptr;
    if (stage_mask & 2) {
        cub = get_cubin(dev, cubin_path, sym);
        TORCH_CHECK(cub != nullptr, "exl3_dense_sass_splitk_mxfp8: cubin load failed: ", cubin_path);
    }

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    SuhArgs suh_a; SvhArgs svh_a;
    build_suh_svh(suh_ptrs, svh_ptrs, out_widths, suh_a, svh_a);

    if (stage_mask & 1) {
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
        if (m_pad == 8) {
            if (use_pdl) dispatch_stage_in_v4<8, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<8, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        } else {
            if (use_pdl) dispatch_stage_in_v4<16, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<16, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        }
    }

    if (stage_mask & 2) {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        void* args[] = { (void*)&desc_p };
        launch_cubin_raw(cub->fn, (unsigned)((total_out / 32) * sk), (unsigned)(wk * 32), stream, use_pdl, args);
    }

    if (stage_mask & 4) {
        const bool write_bf16 = y_bf16_opt.has_value() && y_bf16_opt->defined();
        __nv_bfloat16* yp = write_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_bf16_opt->data_ptr<at::BFloat16>()) : nullptr;
        launch_epi_mxfp8(
            (int)epi_variant, (int)epi_warps_per_cta, c_is_fp32, use_pdl, write_bf16, (int)sk, stream,
            c_buf.data_ptr(), reinterpret_cast<uint32_t*>(q_out.data_ptr()),
            reinterpret_cast<uint32_t*>(sf_out.data_ptr()), yp,
            svh_a, M, (int)m_pad, total_out
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_splitk_clamped_relu2(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor d_desc,
    torch::Tensor a_had,
    torch::Tensor c_buf,
    std::vector<int64_t> suh_ptrs,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,
    int64_t sk,
    int64_t wk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t carveout_pct,
    int64_t epi_warps_per_cta,
    double clamp_scale,
    bool pre_bf16_round,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t stage_variant = 2,
    int64_t stage_wpc = 4,
    int64_t stage_mask = 7,
    int64_t epi_variant = 1
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int K = (int)x.size(1);
    const int total_out = (int)y.size(1);
    const int dev = x.device().index();

    LoadedCubin* cub = nullptr;
    if (stage_mask & 2) {
        cub = get_cubin(dev, cubin_path, sym);
        TORCH_CHECK(cub != nullptr, "exl3_dense_sass_splitk_clamped_relu2: cubin load failed: ", cubin_path);
    }

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    SuhArgs suh_a; SvhArgs svh_a;
    build_suh_svh(suh_ptrs, svh_ptrs, out_widths, suh_a, svh_a);

    if (stage_mask & 1) {
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        half* ap = reinterpret_cast<half*>(a_had.data_ptr<at::Half>());
        if (m_pad == 8) {
            if (use_pdl) dispatch_stage_in_v4<8, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<8, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        } else {
            if (use_pdl) dispatch_stage_in_v4<16, true>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
            else         dispatch_stage_in_v4<16, false>((int)stage_variant, (int)stage_wpc, stream, xp, ap, suh_a, M, K);
        }
    }

    if (stage_mask & 2) {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        void* args[] = { (void*)&desc_p };
        launch_cubin_raw(cub->fn, (unsigned)((total_out / 32) * sk), (unsigned)(wk * 32), stream, use_pdl, args);
    }

    if (stage_mask & 4) {
        const float cs = (float)clamp_scale;
        const float ics = 1.0f / cs;
        launch_epi_relu2(
            (int)epi_variant, (int)epi_warps_per_cta, c_is_fp32, use_pdl, pre_bf16_round, (int)sk, stream,
            c_buf.data_ptr(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            svh_a, M, (int)m_pad, total_out, cs, ics
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void ref_quant_bf16_to_mxfp8(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out, bool use_pdl = true) {
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    if (M == 0) return;
    const int k128 = K >> 7;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    dim3 grid(M * k128, 1, 1), block(32, 1, 1);
    launch_rt_kernel(
        grid, block, stream, use_pdl, ref_quant_bf16_to_mxfp8_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint32_t*>(q_out.data_ptr()),
        reinterpret_cast<uint32_t*>(sf_out.data_ptr()),
        M, K, make_fastdiv(k128)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// Wave-4 Worker 14b compatibility entrypoints (upgraded to V4 zero-spill epilogues!)
// ============================================================================
void exl3_dense_sass_1launch_bf16(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor d_desc,
    int64_t total_warps,
    bool use_pdl,
    const std::string& cubin_path,
    const std::string& sym
) {
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int total_out = (int)y.size(1);
    const int dev = x.device().index();

    LoadedCubin* cub = get_cubin(dev, cubin_path, sym);
    TORCH_CHECK(cub != nullptr, "exl3_dense_sass_1launch_bf16: cubin load failed: ", cubin_path, " sym=", sym);

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    uint64_t desc_p = (uint64_t)d_desc.data_ptr();
    uint64_t x_p = (uint64_t)x.data_ptr();
    uint64_t y_p = (uint64_t)y.data_ptr();
    uint32_t out_stride = (uint32_t)(total_out * 2);
    uint32_t m_act = (uint32_t)M;
    const unsigned grid_x = (unsigned)(total_out >> 7);
    const unsigned block_x = (unsigned)(total_warps * 32);
    void* args[] = { (void*)&desc_p, (void*)&x_p, (void*)&y_p, (void*)&out_stride, (void*)&m_act };
    launch_cubin_raw(cub->fn, grid_x, block_x, stream, use_pdl, args);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_splitk_nostage_bf16(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor d_desc,
    torch::Tensor c_buf,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,
    int64_t sk,
    int64_t wk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t carveout_pct,
    int64_t epi_warps_per_cta,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t epi_variant = 1
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    const int total_out = (int)y.size(1);
    const int dev = x.device().index();

    LoadedCubin* cub = get_cubin(dev, cubin_path, sym);
    TORCH_CHECK(cub != nullptr, "exl3_dense_sass_splitk_nostage_bf16: cubin load failed: ", cubin_path, " sym=", sym);

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        uint64_t x_p = (uint64_t)x.data_ptr();
        uint32_t m_act = (uint32_t)M;
        void* args[] = { (void*)&desc_p, (void*)&x_p, (void*)&m_act };
        launch_cubin_raw(cub->fn, (unsigned)((total_out / 32) * sk), (unsigned)(wk * 32), stream, use_pdl, args);
    }

    {
        std::vector<int64_t> dummy_suh(svh_ptrs.size(), 0);
        SuhArgs suh_a; SvhArgs svh_a;
        build_suh_svh(dummy_suh, svh_ptrs, out_widths, suh_a, svh_a);
        launch_epi_bf16(
            (int)epi_variant, (int)epi_warps_per_cta, c_is_fp32, use_pdl, (int)sk, stream,
            c_buf.data_ptr(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
            svh_a, M, (int)m_pad, total_out
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dense_sass_splitk_nostage_mxfp8(
    torch::Tensor x,
    torch::Tensor q_out,
    torch::Tensor sf_out,
    c10::optional<torch::Tensor> y_bf16_opt,
    torch::Tensor d_desc,
    torch::Tensor c_buf,
    std::vector<int64_t> svh_ptrs,
    std::vector<int64_t> out_widths,
    int64_t m_pad,
    int64_t sk,
    int64_t wk,
    bool c_is_fp32,
    bool use_pdl,
    int64_t carveout_pct,
    int64_t epi_warps_per_cta,
    const std::string& cubin_path,
    const std::string& sym,
    int64_t epi_variant = 1
) {
    (void)carveout_pct;
    const int M = (int)x.size(0);
    if (M == 0) return;
    int total_out = 0;
    for (auto w : out_widths) total_out += (int)w;
    const int dev = x.device().index();

    LoadedCubin* cub = get_cubin(dev, cubin_path, sym);
    TORCH_CHECK(cub != nullptr, "exl3_dense_sass_splitk_nostage_mxfp8: cubin load failed: ", cubin_path);

    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    {
        uint64_t desc_p = (uint64_t)d_desc.data_ptr();
        uint64_t x_p = (uint64_t)x.data_ptr();
        uint32_t m_act = (uint32_t)M;
        void* args[] = { (void*)&desc_p, (void*)&x_p, (void*)&m_act };
        launch_cubin_raw(cub->fn, (unsigned)((total_out / 32) * sk), (unsigned)(wk * 32), stream, use_pdl, args);
    }

    {
        std::vector<int64_t> dummy_suh(svh_ptrs.size(), 0);
        SuhArgs suh_a; SvhArgs svh_a;
        build_suh_svh(dummy_suh, svh_ptrs, out_widths, suh_a, svh_a);
        const bool write_bf16 = y_bf16_opt.has_value() && y_bf16_opt->defined();
        __nv_bfloat16* yp = write_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_bf16_opt->data_ptr<at::BFloat16>()) : nullptr;
        launch_epi_mxfp8(
            (int)epi_variant, (int)epi_warps_per_cta, c_is_fp32, use_pdl, write_bf16, (int)sk, stream,
            c_buf.data_ptr(), reinterpret_cast<uint32_t*>(q_out.data_ptr()),
            reinterpret_cast<uint32_t*>(sf_out.data_ptr()), yp,
            svh_a, M, (int)m_pad, total_out
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------- Dual-Stream Background SM/GDDR7 Traffic Simulator ----------------
namespace {
volatile int* g_bg_host_flag = nullptr;
int* g_bg_dev_flag = nullptr;
cudaStream_t g_bg_stream = nullptr;
bool g_bg_running = false;

__global__ void bg_traffic_worker_kernel(
    const uint4* __restrict__ buf,
    size_t n_u4,
    float* __restrict__ sink,
    volatile int* stop_flag,
    int max_outer
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t idx = (size_t)bid * blockDim.x + tid;
    __shared__ int s_stop;
    if (tid == 0) s_stop = 0;
    __syncthreads();

    float acc = 0.0f;
    for (int outer = 0; outer < max_outer; ++outer) {
        if (tid == 0) {
            int f;
            asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(f) : "l"(stop_flag));
            s_stop = f;
        }
        __syncthreads();
        if (s_stop != 0) break;

        #pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            size_t pos = idx % n_u4;
            uint4 v = __ldcs(buf + pos);
            float f0 = __uint_as_float((v.x & 0x007FFFFFu) | 0x3F800000u);
            float f1 = __uint_as_float((v.y & 0x007FFFFFu) | 0x3F800000u);
            float f2 = __uint_as_float((v.z & 0x007FFFFFu) | 0x3F800000u);
            float f3 = __uint_as_float((v.w & 0x007FFFFFu) | 0x3F800000u);
            acc = fmaf(f0, f1, acc);
            acc = fmaf(f2, f3, acc);
            idx += stride;
        }
    }
    if (tid == 0) sink[bid] = acc;
}
}  // namespace

void bg_load_start(torch::Tensor buf, torch::Tensor sink, int64_t num_ctas = 80, int64_t threads = 256, int64_t max_outer = 2000000) {
    const c10::cuda::OptionalCUDAGuard guard(buf.device());
    if (!g_bg_host_flag) {
        int* h = nullptr;
        TORCH_CHECK(cudaHostAlloc(&h, sizeof(int), cudaHostAllocMapped) == cudaSuccess, "cudaHostAlloc failed");
        TORCH_CHECK(cudaHostGetDevicePointer(&g_bg_dev_flag, h, 0) == cudaSuccess, "cudaHostGetDevicePointer failed");
        g_bg_host_flag = h;
    }
    if (!g_bg_stream) {
        TORCH_CHECK(cudaStreamCreateWithFlags(&g_bg_stream, cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreate failed");
    }
    TORCH_CHECK(!g_bg_running, "bg_load already running");
    *g_bg_host_flag = 0;
    __sync_synchronize();
    size_t n_u4 = (size_t)buf.nbytes() / sizeof(uint4);
    bg_traffic_worker_kernel<<<(unsigned)num_ctas, (unsigned)threads, 0, g_bg_stream>>>(
        reinterpret_cast<const uint4*>(buf.data_ptr()),
        n_u4,
        sink.data_ptr<float>(),
        g_bg_dev_flag,
        (int)max_outer
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    g_bg_running = true;
}

void bg_load_stop() {
    if (!g_bg_running) return;
    *g_bg_host_flag = 1;
    __sync_synchronize();
    if (g_bg_stream) {
        cudaStreamSynchronize(g_bg_stream);
    }
    g_bg_running = false;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_splitk_preload", &exl3_splitk_preload,
          "Preload a verified cubit SM120 SASS cubin before CUDA graph capture");
    m.def("exl3_stage_in_bench", &exl3_stage_in_bench,
          "Run stage_in variant 0..9 for Mission 3 benchmarking",
          py::arg("x"), py::arg("a_had"), py::arg("suh_ptrs"),
          py::arg("m_pad"), py::arg("variant"), py::arg("wpc"),
          py::arg("use_pdl"), py::arg("carveout_pct"));
    m.def("exl3_epilogue_bench", &exl3_epilogue_bench,
          "Run epilogue_reduce_bf16 variant 1..4 for Mission 3 benchmarking",
          py::arg("c_buf"), py::arg("y"), py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("M"), py::arg("m_pad"), py::arg("sk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"),
          py::arg("epi_variant"), py::arg("epi_wpc"));
    m.def("exl3_dense_sass_1launch_bf16", &exl3_dense_sass_1launch_bf16,
          "1-LAUNCH SM120 Direct SASS EXL3 (COLS=128, ZERO-ATOMIC SK=1, 0 stage_in, 0 epilogue_reduce!)",
          py::arg("x"), py::arg("y"), py::arg("d_desc"),
          py::arg("total_warps"), py::arg("use_pdl"),
          py::arg("cubin_path"), py::arg("sym"));
    m.def("exl3_dense_sass_splitk_nostage_bf16", &exl3_dense_sass_splitk_nostage_bf16,
          "2-launch Split-K SM120 Direct SASS (in-CTA a_had, 0 stage_in!) + V4 epilogue_reduce",
          py::arg("x"), py::arg("y"), py::arg("d_desc"), py::arg("c_buf"),
          py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("m_pad"), py::arg("sk"), py::arg("wk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("epi_warps_per_cta"), py::arg("cubin_path"), py::arg("sym"),
          py::arg("epi_variant") = 1);
    m.def("exl3_dense_sass_splitk_nostage_mxfp8", &exl3_dense_sass_splitk_nostage_mxfp8,
          "2-launch Split-K SM120 Direct SASS (in-CTA a_had, 0 stage_in!) + V4 fused epilogue_reduce_mxfp8",
          py::arg("x"), py::arg("q_out"), py::arg("sf_out"), py::arg("y_bf16_opt"),
          py::arg("d_desc"), py::arg("c_buf"),
          py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("m_pad"), py::arg("sk"), py::arg("wk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("epi_warps_per_cta"), py::arg("cubin_path"), py::arg("sym"),
          py::arg("epi_variant") = 1);
    m.def("bg_load_start", &bg_load_start,
          "Start concurrent dual-stream background SM+GDDR7 traffic simulator on non-blocking stream",
          py::arg("buf"), py::arg("sink"), py::arg("num_ctas") = 80, py::arg("threads") = 256, py::arg("max_outer") = 2000000);
    m.def("bg_load_stop", &bg_load_stop,
          "Stop concurrent dual-stream background traffic simulator");
    m.def("exl3_dense_sass_fused_bf16", &exl3_dense_sass_fused_bf16,
          "2-stage Fused-Epilogue SM120 Direct SASS COLS=128 (SK=1 zero-atomic OR SK>1 1-kernel Split-K Fused!)",
          py::arg("x"), py::arg("y"), py::arg("d_desc"), py::arg("a_had"),
          py::arg("suh_ptrs"), py::arg("m_pad"), py::arg("total_warps"),
          py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("cubin_path"), py::arg("sym"),
          py::arg("stage_variant") = 2, py::arg("stage_wpc") = 4, py::arg("stage_mask") = 3,
          py::arg("sk") = 1, py::arg("partials_opt") = c10::nullopt, py::arg("counters_opt") = c10::nullopt);
    m.def("exl3_dense_sass_k7_splitk_bf16", &exl3_dense_sass_k7_splitk_bf16,
          "Zero-atomic SM120 direct SASS Split-K BF16 forward (V4 zero-spill L2::EF 0-carveout)",
          py::arg("x"), py::arg("y"), py::arg("d_desc"), py::arg("a_had"), py::arg("c_buf"),
          py::arg("suh_ptrs"), py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("m_pad"), py::arg("sk"), py::arg("wk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("epi_warps_per_cta"), py::arg("cubin_path"), py::arg("sym"),
          py::arg("stage_warps_per_cta") = 4, py::arg("stage_mask") = 7,
          py::arg("cols_per_cta") = 32, py::arg("stage_variant") = 0,
          py::arg("epi_variant") = 1);
    m.def("exl3_dense_sass_splitk_mxfp8", &exl3_dense_sass_splitk_mxfp8,
          "Split-K SASS + V4 Fused (epilogue_reduce + quant_bf16_to_mxfp8)",
          py::arg("x"), py::arg("q_out"), py::arg("sf_out"), py::arg("y_bf16_opt"),
          py::arg("d_desc"), py::arg("a_had"), py::arg("c_buf"),
          py::arg("suh_ptrs"), py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("m_pad"), py::arg("sk"), py::arg("wk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("epi_warps_per_cta"), py::arg("cubin_path"), py::arg("sym"),
          py::arg("stage_variant") = 2, py::arg("stage_wpc") = 4, py::arg("stage_mask") = 7,
          py::arg("epi_variant") = 1);
    m.def("exl3_dense_sass_splitk_clamped_relu2", &exl3_dense_sass_splitk_clamped_relu2,
          "Split-K SASS + V4 Fused (epilogue_reduce + ClampedReLU2)",
          py::arg("x"), py::arg("y"), py::arg("d_desc"), py::arg("a_had"), py::arg("c_buf"),
          py::arg("suh_ptrs"), py::arg("svh_ptrs"), py::arg("out_widths"),
          py::arg("m_pad"), py::arg("sk"), py::arg("wk"),
          py::arg("c_is_fp32"), py::arg("use_pdl"), py::arg("carveout_pct"),
          py::arg("epi_warps_per_cta"), py::arg("clamp_scale"), py::arg("pre_bf16_round"),
          py::arg("cubin_path"), py::arg("sym"),
          py::arg("stage_variant") = 2, py::arg("stage_wpc") = 4, py::arg("stage_mask") = 7,
          py::arg("epi_variant") = 1);
    m.def("ref_quant_bf16_to_mxfp8", &ref_quant_bf16_to_mxfp8,
          "Exact reference copy of nemochonk_moe_w4a8 quant_bf16_to_mxfp8_kernel for Mission 4 parity",
          py::arg("x"), py::arg("q_out"), py::arg("sf_out"), py::arg("use_pdl") = true);
}
