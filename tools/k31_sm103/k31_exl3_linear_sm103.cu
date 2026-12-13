// SM103a (NVIDIA B300 SXM6 AC, 148 SMs, CUDA 13.x) Mixed-Precision EXL3 (L=16, K in {4, 5, 6}, mul1, H128)
// Linear Runtime for Kimi-K3.1-Pro (1-Launch Fused1 + Dual-Weight + SM103a Direct-SASS K=6 + cuBLAS tcgen05 Prefill).
//
// Format matches exllamav3 (K in {4, 5, 6}, mul1=0x83DCD12D, H128) & qwentin exl3.cuh:
//   W [M, K] (M % 128 == 0, K % 128 == 0):
//     trellis : int16/uint16 [M/16, K/16, 16*KB]  (64->K=4, 80->K=5, 96->K=6; M-major tiles for contiguous K-walk!)
//     suh     : fp16 [K]  (input sign-Hadamard scales)
//     svh     : fp16 [M]  (output sign-Hadamard scales)
//   Forward: xh = H128(x * suh) -> y_hat = xh @ W_hat^T -> y = H128(y_hat) * svh.
//
// Kernels:
//   1. k_exl3_bfrag_bf16          : x [T, K] bf16 -> H128(x * suh) fp16 mma.m16n8k16 B-fragments
//   2. k_exl3_gemv<KB, NG, MODE>  : Streaming 4/5/6-bpw EXL3 GEMV/skinny-GEMM (T <= 16, 4-tile ring, mma.m16n8k16)
//   3. k_exl3_reduce_had128       : Deterministic split-K reduce + fused H128 * svh -> store / addmm / scatter
//   4. k_exl3_dequant_bf16<KB>    : Legacy tiled 128x128 double-H128 EXL3 -> BF16 dequantizer (reference/tests)
//   5. k_exl3_had128_in           : Fast prefill input rotation xh [T, K] = H128(x * suh) (unscaled BF16/FP16)
//   6. k_exl3_had128_in_fp16_dyn  : Fused power-of-2 per-token dynamic-scaled H128(x * suh) -> FP16 (zero overflow/underflow!)
//   7. k_exl3_unpack_raw<KB, BF>  : Fast prefill raw W_hat [M, K] unpacker (ZERO H128 on weights, warp-private smem, K-fast)
//   8. k_exl3_had128_out          : Fast prefill output rotation out (= or +=) H128(y_hat) * svh * inv_scale (orig_m tail & scatter safe)
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
// [vllm-moet] k31 r13 exl3-sass-k6: dynamic dlopen("libcuda.so.1") driver-API loader (0 link-time libcuda dependency)
#include <cuda.h>
#include <dlfcn.h>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>
#include <cstring>  // [vllm-moet] k31 r17 exl3-fused1

namespace k31_exl3 {

constexpr float RSCALE = 0.08838834764831845f;  // 1 / sqrt(128)

static __device__ __forceinline__ uint32_t mul1x2(uint32_t x0, uint32_t x1) {
    x0 *= 0x83DCD12Du;
    x1 *= 0x83DCD12Du;
    const uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t p = __byte_perm(s0, s1, 0x5410);
    const __half2 h = __hfma2(
        *reinterpret_cast<const __half2*>(&p),
        __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
        __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

static __device__ __forceinline__ uint32_t f16x2_to_bf16x2(uint32_t h2_bits) {
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_bits));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x, f2.y);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

static __device__ __forceinline__ uint32_t pack_f16x2(__half lo, __half hi) {
    return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// [vllm-moet] k31 r10 L2+KDA: SM120 L2::evict_first cache policy descriptor (0x12f00000_00000000)
static __device__ __forceinline__ uint64_t exl3_policy_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ uint32_t exl3_ld_cs_l2ef(const uint32_t* p, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.cs.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

// Templated EXL3 trellis bit-window extractor for KB in {4, 5, 6}:
//   - KB=4: NW=32 uint32 (64 u16/tile), NCW=8, NGRP=1, RW=2
//   - KB=5: NW=40 uint32 (80 u16/tile), NCW=4, NGRP=2, RW=4
//   - KB=6: NW=48 uint32 (96 u16/tile), NCW=4, NGRP=2, RW=4
template <int KB>
struct Exl3Win {
    static_assert(KB == 4 || KB == 5 || KB == 6, "Exl3Win supports KB in {4, 5, 6}");
    static constexpr int NW = 8 * KB;
    static constexpr int NCW = (KB <= 4) ? 8 : 4;
    static constexpr int NGRP = 8 / NCW;
    static constexpr int RW = 2 * NGRP;

    int ia[NGRP], ib[NGRP], s2[NGRP];

    __device__ __forceinline__ void init(int lane) {
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
            const int t = lane * 8 + g * NCW;
            const int b0 = (t + 257) * KB - 16;
            const int b2 = b0 + (NCW - 1) * KB + 16;
            const int i0 = b0 >> 5;
            const int i2 = (b2 - 1) >> 5;
            s2[g] = ((i2 + 1) << 5) - b2;
            ia[g] = i0 % NW;
            ib[g] = i2 % NW;
        }
    }

    template <bool STREAM = true, bool L2_EF = false>
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t* r, uint64_t pol_ef = 0ull) const {
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
            if constexpr (STREAM && L2_EF) {
                r[2 * g] = exl3_ld_cs_l2ef(tile + ia[g], pol_ef);
                r[2 * g + 1] = exl3_ld_cs_l2ef(tile + ib[g], pol_ef);
            } else if constexpr (STREAM) {
                r[2 * g] = __ldcs(tile + ia[g]);
                r[2 * g + 1] = __ldcs(tile + ib[g]);
            } else {
                r[2 * g] = __ldg(tile + ia[g]);
                r[2 * g + 1] = __ldg(tile + ib[g]);
            }
        }
    }

    __device__ __forceinline__ void frag(const uint32_t* r,
                                         uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        uint32_t cw[8];
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
            const uint64_t m = ((uint64_t)r[2 * g] << 32) | (uint64_t)r[2 * g + 1];
#pragma unroll
            for (int j = 0; j < NCW; ++j) {
                cw[g * NCW + j] = (uint32_t)(m >> (s2[g] + (NCW - 1 - j) * KB)) & 0xFFFFu;
            }
        }
        a0 = mul1x2(cw[0], cw[1]);
        a2 = mul1x2(cw[2], cw[3]);
        a1 = mul1x2(cw[4], cw[5]);
        a3 = mul1x2(cw[6], cw[7]);
    }
};

// 128-point Sylvester Hadamard across 1 warp (4 elements/lane), matching exllamav3 shuffle_had_f4x32
static __device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float s0 = v0 + v1, d0 = v0 - v1;
    const float s1 = v2 + v3, d1 = v2 - v3;
    v0 = s0 + s1;
    v1 = d0 + d1;
    v2 = s0 - s1;
    v3 = d0 - d1;
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, i);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, i);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, i);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, i);
        const float sg = (lane & i) ? -1.0f : 1.0f;
        v0 = sg * v0 + p0;
        v1 = sg * v1 + p1;
        v2 = sg * v2 + p2;
        v3 = sg * v3 + p3;
    }
}

// 128-point Sylvester Hadamard across a 16-lane half-warp (8 elements/lane -> 128-bit uint4 I/O!).
static __device__ __forceinline__ void had128_halfwarp(float v[8], int lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    const float a4 = v[4] + v[5], a5 = v[4] - v[5];
    const float a6 = v[6] + v[7], a7 = v[6] - v[7];

    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;

#pragma unroll
    for (int i = 1; i < 16; i <<= 1) {
        const float sg = (lane & i) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], i);
            v[j] = sg * v[j] + p;
        }
    }
}

// Helper: load 8 BF16 elements from xp into floats f[0..7] with 128-bit/64-bit/scalar alignment dispatch.
static __device__ __forceinline__ void load_bf16x8(
    const __nv_bfloat16* __restrict__ xp, bool vec16, bool vec8, float f[8]) {
    if (vec16) {
        const uint4 xv = *reinterpret_cast<const uint4*>(xp);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
        f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
        f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
    } else if (vec8) {
        const uint2 xv0 = *reinterpret_cast<const uint2*>(xp);
        const uint2 xv1 = *reinterpret_cast<const uint2*>(xp + 4);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv0.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.x));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv1.y));
        f[0] = f0.x; f[1] = f0.y; f[2] = f1.x; f[3] = f1.y;
        f[4] = f2.x; f[5] = f2.y; f[6] = f3.x; f[7] = f3.y;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) f[j] = __bfloat162float(xp[j]);
    }
}

// ================================================================================================================
// 1. Input H128(x * suh) -> fp16 mma.m16n8k16 B-fragments (T <= 16 -> GP = 1)
//    Layout: bfrag[kt][lane][4] (where words [0,1] = tokens 0..7, words [2,3] = tokens 8..15)
// ================================================================================================================
__global__ void __launch_bounds__(128)
k_exl3_bfrag_bf16(const __nv_bfloat16* __restrict__ x,  // [T, K]
                  const uint16_t* __restrict__ suh,     // [K] fp16
                  uint32_t* __restrict__ bfrag,         // [Kt16, 32, 4]
                  int T, int K, int64_t x_stride, int Npad) {
    const int wg = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const int n = wg / nblk;
    const int bk = wg - n * nblk;
    if (n >= Npad) return;

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (n < T) {
        const __nv_bfloat16* xp = x + (size_t)n * x_stride + bk * 128 + lane * 4;
        const uint16_t* sp = suh + bk * 128 + lane * 4;
        v0 = __bfloat162float(xp[0]) * fp16_bits_to_f32(sp[0]);
        v1 = __bfloat162float(xp[1]) * fp16_bits_to_f32(sp[1]);
        v2 = __bfloat162float(xp[2]) * fp16_bits_to_f32(sp[2]);
        v3 = __bfloat162float(xp[3]) * fp16_bits_to_f32(sp[3]);
        had128_warp(v0, v1, v2, v3, lane);
    }
    const __half h0 = __float2half_rn(v0 * RSCALE);
    const __half h1 = __float2half_rn(v1 * RSCALE);
    const __half h2 = __float2half_rn(v2 * RSCALE);
    const __half h3 = __float2half_rn(v3 * RSCALE);

    const int kt = bk * 8 + (lane >> 2);
    const int w = (lane & 2) ? 1 : 0;
    const int tig = (lane & 1) * 2;
    const int g = n >> 3;   // 0 (toks 0..7) or 1 (toks 8..15)
    const int r = n & 7;
    uint32_t* dst = bfrag + ((size_t)kt * 32 + r * 4 + tig) * 4 + g * 2 + w;
    dst[0] = pack_f16x2(h0, h1);
    dst[4] = pack_f16x2(h2, h3);  // next lane (tig + 1), same group
}

// Epilogue helper: write 4 bf16 values from H128(y_hat) * svh into store / addmm / scatter target
template <int MODE>
static __device__ __forceinline__ void write_epilogue_4(
    __nv_bfloat16* __restrict__ out,
    int64_t out_stride,
    int tok, int m_base, int orig_m, int col_offset,
    float v0, float v1, float v2, float v3,
    const uint16_t* __restrict__ svh) {
    const float o0 = v0 * RSCALE * fp16_bits_to_f32(svh[0]);
    const float o1 = v1 * RSCALE * fp16_bits_to_f32(svh[1]);
    const float o2 = v2 * RSCALE * fp16_bits_to_f32(svh[2]);
    const float o3 = v3 * RSCALE * fp16_bits_to_f32(svh[3]);

    __nv_bfloat16* dst = out + (size_t)tok * out_stride + col_offset + m_base;
    if constexpr (MODE == 0) {
        if (m_base + 3 < orig_m) {
            dst[0] = __float2bfloat16_rn(o0);
            dst[1] = __float2bfloat16_rn(o1);
            dst[2] = __float2bfloat16_rn(o2);
            dst[3] = __float2bfloat16_rn(o3);
        } else {
            if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(o0);
            if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(o1);
            if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(o2);
            if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(o3);
        }
    } else if constexpr (MODE == 1) {
        if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(__bfloat162float(dst[0]) + o0);
        if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(__bfloat162float(dst[1]) + o1);
        if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(__bfloat162float(dst[2]) + o2);
        if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(__bfloat162float(dst[3]) + o3);
    }
}

// ================================================================================================================
// 2. Streaming 4/5/6-bpw EXL3 Decode GEMV / Skinny-GEMM (NG = 1 for T <= 8, NG = 2 for 9 <= T <= 16)
//    Grid: (MB = M/128, k_splits), Block: 256 (8 warps = 8 x 16 = 128 output features)
//    Deterministic split-K (ZERO atomics, 100% CUDA-graph-safe, 4-tile register prefetch ring!)
// ================================================================================================================
template <int KB, int NG, int MODE, bool L2_EF = true>
__global__ void __launch_bounds__(256, 4)
k_exl3_gemv(
    const uint16_t* __restrict__ trellis,   // [M/16, K/16, 16*KB]
    const uint32_t* __restrict__ bfrag,     // [K/16, 32, 4]
    const uint16_t* __restrict__ svh,       // [M] fp16
    __nv_bfloat16* __restrict__ out,        // [T, out_cols] (used when k_splits == 1)
    float* __restrict__ partials,           // [k_splits, T, M] (used when k_splits > 1)
    int T, int M, int orig_m, int Kt16, int k_splits, int per,
    int64_t out_stride, int col_offset) {
    constexpr int PF = 4;
    constexpr int NW = Exl3Win<KB>::NW;
    constexpr int RW = Exl3Win<KB>::RW;
    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;

    const int bm = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tig = lane & 3;
    const int gid = lane >> 2;
    const int nt = bm * 8 + warp;

    const int t0 = split * per;
    const int t1 = min(t0 + per, Kt16);

    const uint32_t* tr = reinterpret_cast<const uint32_t*>(trellis) + (size_t)nt * Kt16 * NW;
    Exl3Win<KB> win;
    win.init(lane);

    float c[NG][4];
#pragma unroll
    for (int g = 0; g < NG; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.0f;

    uint32_t pf[PF][RW];
#pragma unroll
    for (int d = 0; d < PF; ++d) {
        if (t0 + d < t1) win.template load<true, L2_EF>(tr + (size_t)(t0 + d) * NW, pf[d], pol_ef);
    }

    auto mma_tile = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int kt) {
        const uint32_t* bp = bfrag + ((size_t)kt * 32 + lane) * 4;
        if constexpr (NG == 1) {
            const uint2 q = __ldg(reinterpret_cast<const uint2*>(bp));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
        } else {
            const uint4 q = __ldg(reinterpret_cast<const uint4*>(bp));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.z), "r"(q.w));
        }
    };

    int kt = t0;
    for (; kt + 2 * PF <= t1; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            uint32_t r[RW];
#pragma unroll
            for (int q = 0; q < RW; ++q) r[q] = pf[d][q];
            win.template load<true, L2_EF>(tr + (size_t)(kt + d + PF) * NW, pf[d], pol_ef);
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            mma_tile(a0, a1, a2, a3, kt + d);
        }
    }
    for (; kt < t1; kt += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            if (kt + d >= t1) break;
            uint32_t r[RW];
#pragma unroll
            for (int q = 0; q < RW; ++q) r[q] = pf[d][q];
            if (kt + d + PF < t1) win.template load<true, L2_EF>(tr + (size_t)(kt + d + PF) * NW, pf[d], pol_ef);
            uint32_t a0, a1, a2, a3;
            win.frag(r, a0, a1, a2, a3);
            mma_tile(a0, a1, a2, a3, kt + d);
        }
    }

    if (k_splits > 1) {
        const int row0 = nt * 16 + gid;
        const int row1 = row0 + 8;
        float* pout = partials + (size_t)split * T * M;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const int tok0 = g * 8 + 2 * tig;
            const int tok1 = tok0 + 1;
            if (tok0 < T) {
                pout[(size_t)tok0 * M + row0] = c[g][0];
                pout[(size_t)tok0 * M + row1] = c[g][2];
            }
            if (tok1 < T) {
                pout[(size_t)tok1 * M + row0] = c[g][1];
                pout[(size_t)tok1 * M + row1] = c[g][3];
            }
        }
        return;
    }

    __shared__ __align__(16) float s_red[8][128];
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g * 8 >= T) break;
        s_red[2 * tig][f0] = c[g][0];
        s_red[2 * tig + 1][f0] = c[g][1];
        s_red[2 * tig][f1] = c[g][2];
        s_red[2 * tig + 1][f1] = c[g][3];
        __syncthreads();
        const int tok = g * 8 + warp;
        if (tok < T) {
            float4 v = *reinterpret_cast<const float4*>(&s_red[warp][lane * 4]);
            had128_warp(v.x, v.y, v.z, v.w, lane);
            const int m_base = bm * 128 + lane * 4;
            write_epilogue_4<MODE>(out, out_stride, tok, m_base, orig_m, col_offset,
                                   v.x, v.y, v.z, v.w, svh + m_base);
        }
        __syncthreads();
    }
}

// ================================================================================================================
// 3. Deterministic Split-K Reduction + Fused H128 * svh Epilogue (1 warp per (tok, 128-feature block))
// ================================================================================================================
template <int MODE>
__global__ void __launch_bounds__(128)
k_exl3_reduce_had128(
    const float* __restrict__ partials,  // [k_splits, partial_t_stride, M]
    const uint16_t* __restrict__ svh,    // [M] fp16
    __nv_bfloat16* __restrict__ out,     // [T, out_cols]
    int T, int M, int orig_m, int k_splits,
    int64_t out_stride, int col_offset,
    int partial_t_stride) {  // [vllm-moet] k31 r13 exl3-sass-k6: T for CUDA gemv, 8 for SASS cubins
    const int wg = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int MB = M >> 7;
    if (wg >= T * MB) return;
    const int tok = wg / MB;
    const int bm = wg - tok * MB;
    const int m_base = bm * 128 + lane * 4;

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    const size_t stride = (size_t)partial_t_stride * M;  // [vllm-moet] k31 r13 exl3-sass-k6
    const size_t off = (size_t)tok * M + m_base;
    for (int s = 0; s < k_splits; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(partials + (size_t)s * stride + off);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
    }
    had128_warp(v0, v1, v2, v3, lane);
    write_epilogue_4<MODE>(out, out_stride, tok, m_base, orig_m, col_offset,
                           v0, v1, v2, v3, svh + m_base);
}

// ================================================================================================================
// 4. Legacy Tiled 128x128 4/5/6-bpw EXL3 -> BF16 Dequantizer (kept for unit-test parity & A/B comparison)
//    Grid: (M/128, K/128), Block: 256 (8 warps), Smem: 33.8 KB (3 CTAs/SM!)
// ================================================================================================================
constexpr int DQ_STRIDE = 136;

template <int KB>
__global__ void __launch_bounds__(256, 3)
k_exl3_dequant_bf16(
    const uint16_t* __restrict__ trellis,  // [M/16, K/16, 16*KB]
    const uint16_t* __restrict__ suh,      // [K] fp16
    const uint16_t* __restrict__ svh,      // [M] fp16
    __nv_bfloat16* __restrict__ dst,       // [M, K] bf16
    int M, int K) {
    constexpr int NW = Exl3Win<KB>::NW;
    constexpr int RW = Exl3Win<KB>::RW;
    __shared__ __align__(16) uint16_t s_tile[128][DQ_STRIDE];

    const int bm = blockIdx.x;
    const int bk = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int Kt16 = K >> 4;

    Exl3Win<KB> win;
    win.init(lane);

    const int nt = bm * 8 + warp;
    const uint32_t* tr_row = reinterpret_cast<const uint32_t*>(trellis) + (size_t)nt * Kt16 * NW;
    const int r0 = warp * 16 + gid;
    const int r1 = r0 + 8;
#pragma unroll
    for (int subk = 0; subk < 8; ++subk) {
        const int kt = bk * 8 + subk;
        uint32_t r[RW];
        win.template load<false>(tr_row + (size_t)kt * NW, r);
        uint32_t a0, a1, a2, a3;
        win.frag(r, a0, a1, a2, a3);
        const int c0 = subk * 16 + 2 * tig;
        *reinterpret_cast<uint32_t*>(&s_tile[r0][c0]) = a0;
        *reinterpret_cast<uint32_t*>(&s_tile[r1][c0]) = a1;
        *reinterpret_cast<uint32_t*>(&s_tile[r0][c0 + 8]) = a2;
        *reinterpret_cast<uint32_t*>(&s_tile[r1][c0 + 8]) = a3;
    }
    __syncthreads();

    const uint16_t* su_blk = suh + bk * 128 + lane * 4;
    const float su0 = fp16_bits_to_f32(su_blk[0]) * RSCALE;
    const float su1 = fp16_bits_to_f32(su_blk[1]) * RSCALE;
    const float su2 = fp16_bits_to_f32(su_blk[2]) * RSCALE;
    const float su3 = fp16_bits_to_f32(su_blk[3]) * RSCALE;
#pragma unroll
    for (int ri = 0; ri < 16; ++ri) {
        const int row = warp * 16 + ri;
        const uint2 raw = *reinterpret_cast<const uint2*>(&s_tile[row][lane * 4]);
        const __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
        const __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
        float v0 = __low2float(h01), v1 = __high2float(h01);
        float v2 = __low2float(h23), v3 = __high2float(h23);
        had128_warp(v0, v1, v2, v3, lane);
        const __half2 o01 = __floats2half2_rn(v0 * su0, v1 * su1);
        const __half2 o23 = __floats2half2_rn(v2 * su2, v3 * su3);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&o01);
        out2.y = *reinterpret_cast<const uint32_t*>(&o23);
        *reinterpret_cast<uint2*>(&s_tile[row][lane * 4]) = out2;
    }
    __syncthreads();

    const uint16_t* sv_blk = svh + bm * 128 + lane * 4;
    const float sv0 = fp16_bits_to_f32(sv_blk[0]) * RSCALE;
    const float sv1 = fp16_bits_to_f32(sv_blk[1]) * RSCALE;
    const float sv2 = fp16_bits_to_f32(sv_blk[2]) * RSCALE;
    const float sv3 = fp16_bits_to_f32(sv_blk[3]) * RSCALE;
#pragma unroll
    for (int ci = 0; ci < 16; ++ci) {
        const int col = warp * 16 + ci;
        float v0 = fp16_bits_to_f32(s_tile[lane * 4 + 0][col]);
        float v1 = fp16_bits_to_f32(s_tile[lane * 4 + 1][col]);
        float v2 = fp16_bits_to_f32(s_tile[lane * 4 + 2][col]);
        float v3 = fp16_bits_to_f32(s_tile[lane * 4 + 3][col]);
        had128_warp(v0, v1, v2, v3, lane);
        s_tile[lane * 4 + 0][col] = __bfloat16_as_ushort(__float2bfloat16_rn(v0 * sv0));
        s_tile[lane * 4 + 1][col] = __bfloat16_as_ushort(__float2bfloat16_rn(v1 * sv1));
        s_tile[lane * 4 + 2][col] = __bfloat16_as_ushort(__float2bfloat16_rn(v2 * sv2));
        s_tile[lane * 4 + 3][col] = __bfloat16_as_ushort(__float2bfloat16_rn(v3 * sv3));
    }
    __syncthreads();

    const int r_in_tile = tid >> 4;
    const int c_vec = tid & 15;
#pragma unroll
    for (int rb = 0; rb < 128; rb += 16) {
        const int row = rb + r_in_tile;
        const uint4 v = *reinterpret_cast<const uint4*>(&s_tile[row][c_vec * 8]);
        *reinterpret_cast<uint4*>(dst + (size_t)(bm * 128 + row) * K + bk * 128 + c_vec * 8) = v;
    }
}

// ================================================================================================================
// 5. Fast Prefill Input Rotation (Unscaled BF16/FP16): xh [T, K] = H128(x * suh)
// ================================================================================================================
template <bool OUT_FP16>
__global__ void __launch_bounds__(128)
k_exl3_had128_in(
    const __nv_bfloat16* __restrict__ x,    // [T, K] bf16
    const uint16_t* __restrict__ suh,       // [K] fp16
    uint16_t* __restrict__ xh,              // [T, K] bf16 or fp16
    int T, int K, int64_t x_stride) {
    const int bk = blockIdx.x;
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 31;
    const int hlane = lane & 15;
    const int tok = blockIdx.y * 8 + hw;
    if ((blockIdx.y * 8 + (hw & ~1)) >= T) return;

    const int col = bk * 128 + hlane * 8;
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
    const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
    const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
    const float s[8] = {
        sf0.x * RSCALE, sf0.y * RSCALE, sf1.x * RSCALE, sf1.y * RSCALE,
        sf2.x * RSCALE, sf2.y * RSCALE, sf3.x * RSCALE, sf3.y * RSCALE
    };

    const bool vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    const bool vec8  = ((x_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 7) == 0);

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (tok < T) {
        load_bf16x8(x + (size_t)tok * x_stride + col, vec16, vec8, v);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= s[j];
    }

    had128_halfwarp(v, lane);

    if (tok < T) {
        uint4 ov;
        if constexpr (OUT_FP16) {
            const __half2 o0 = __floats2half2_rn(v[0], v[1]);
            const __half2 o1 = __floats2half2_rn(v[2], v[3]);
            const __half2 o2 = __floats2half2_rn(v[4], v[5]);
            const __half2 o3 = __floats2half2_rn(v[6], v[7]);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
        } else {
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
        }
        *reinterpret_cast<uint4*>(xh + (size_t)tok * K + col) = ov;
    }
}

// ================================================================================================================
// 6. Fused Power-of-2 Dynamic-Scaled Input Rotation -> FP16:
//      xh [T, K] fp16 = H128(x * suh * scale[tok]),  inv_scale[tok] = 1 / scale[tok]
//    Overflow/underflow-proof over [1e-35, 1e35] with exact 2^k scaling (zero mantissa loss!).
// ================================================================================================================
__global__ void __launch_bounds__(256)
k_exl3_had128_in_fp16_dyn(
    const __nv_bfloat16* __restrict__ x,    // [T, K] bf16
    const uint16_t* __restrict__ suh,       // [K] fp16
    uint16_t* __restrict__ xh,              // [T, K] fp16
    float* __restrict__ inv_scale_out,      // [T] fp32
    int T, int K, int64_t x_stride) {
    __shared__ float s_amax[8];
    __shared__ float s_scale;

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hlane = lane & 15;
    const int nblk = K >> 7;
    const int nblk_even = (nblk + 1) & ~1;

    const __nv_bfloat16* x_row = x + (size_t)tok * x_stride;
    uint16_t* xh_row = xh + (size_t)tok * K;
    const bool vec16 = ((x_stride & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0);
    const bool vec8  = ((x_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 7) == 0);

    float local_max = 0.0f;
    for (int blk = hw; blk < nblk; blk += 16) {
        const int col = blk * 128 + hlane * 8;
        float fx[8];
        load_bf16x8(x_row + col, vec16, vec8, fx);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
        const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
        const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
        local_max = fmaxf(local_max, fabsf(fx[0] * sf0.x));
        local_max = fmaxf(local_max, fabsf(fx[1] * sf0.y));
        local_max = fmaxf(local_max, fabsf(fx[2] * sf1.x));
        local_max = fmaxf(local_max, fabsf(fx[3] * sf1.y));
        local_max = fmaxf(local_max, fabsf(fx[4] * sf2.x));
        local_max = fmaxf(local_max, fabsf(fx[5] * sf2.y));
        local_max = fmaxf(local_max, fabsf(fx[6] * sf3.x));
        local_max = fmaxf(local_max, fabsf(fx[7] * sf3.y));
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_amax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float amax = s_amax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) amax = fmaxf(amax, s_amax[w]);
        float sc = 1.0f;
        float inv_sc = 1.0f;
        if (isfinite(amax) && amax > 0.0f && (amax > 4.0f || amax < 0.0625f)) {
            const int exp_unbiased = (int)((__float_as_uint(amax) >> 23) & 0xFFu) - 127;
            int shift = exp_unbiased - 1;
            if (shift > 125) shift = 125;
            if (shift < -125) shift = -125;
            sc = __uint_as_float((uint32_t)(127 - shift) << 23);
            inv_sc = __uint_as_float((uint32_t)(127 + shift) << 23);
        }
        s_scale = sc;
        inv_scale_out[tok] = inv_sc;
    }
    __syncthreads();

    const float sc_rscale = s_scale * RSCALE;

    for (int blk = hw; blk < nblk_even; blk += 16) {
        float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int col = blk * 128 + hlane * 8;
        if (blk < nblk) {
            load_bf16x8(x_row + col, vec16, vec8, v);
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(suh + col));
            const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
            const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
            const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
            const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
            v[0] *= sf0.x * sc_rscale; v[1] *= sf0.y * sc_rscale;
            v[2] *= sf1.x * sc_rscale; v[3] *= sf1.y * sc_rscale;
            v[4] *= sf2.x * sc_rscale; v[5] *= sf2.y * sc_rscale;
            v[6] *= sf3.x * sc_rscale; v[7] *= sf3.y * sc_rscale;
        }
        had128_halfwarp(v, lane);
        if (blk < nblk) {
            const __half2 o0 = __floats2half2_rn(v[0], v[1]);
            const __half2 o1 = __floats2half2_rn(v[2], v[3]);
            const __half2 o2 = __floats2half2_rn(v[4], v[5]);
            const __half2 o3 = __floats2half2_rn(v[6], v[7]);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint4*>(xh_row + col) = ov;
        }
    }
}

// ================================================================================================================
// 7. Fast Prefill Raw W_hat [M, K] Unpacker for KB in {4, 5, 6} (ZERO H128 on weights!)
//    Grid: (K/128, M/64) [K-fast], Block: 128 (4 warps), Warp-private smem [4][16][68] u32 (0 barriers, 0 conflicts!)
// ================================================================================================================
template <int KB, bool TO_BF16, bool L2_EF = true>
__global__ void __launch_bounds__(128)
k_exl3_unpack_raw(
    const uint16_t* __restrict__ trellis,  // [M/16, K/16, 16*KB]
    uint16_t* __restrict__ dst,            // [M, K] fp16 or bf16
    int M, int K) {
    constexpr int NW = Exl3Win<KB>::NW;
    constexpr int RW = Exl3Win<KB>::RW;
    __shared__ __align__(16) uint32_t s_tile[4][16][68];
    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;

    const int warp = threadIdx.x >> 5;
    const int bk = blockIdx.x;
    const int nt = blockIdx.y * 4 + warp;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int Kt16 = K >> 4;

    Exl3Win<KB> win;
    win.init(lane);

    const uint32_t* tr_row = reinterpret_cast<const uint32_t*>(trellis) + (size_t)nt * Kt16 * NW;
    uint32_t pf[2][RW];
    win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + 0) * NW, pf[0], pol_ef);
    win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + 1) * NW, pf[1], pol_ef);

    const int r0 = gid;
    const int r1 = gid + 8;
#pragma unroll
    for (int subk = 0; subk < 8; ++subk) {
        const int cur = subk & 1;
        uint32_t r[RW];
#pragma unroll
        for (int q = 0; q < RW; ++q) r[q] = pf[cur][q];
        if (subk + 2 < 8) {
            win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + subk + 2) * NW, pf[cur], pol_ef);
        }
        uint32_t a0, a1, a2, a3;
        win.frag(r, a0, a1, a2, a3);
        if constexpr (TO_BF16) {
            a0 = f16x2_to_bf16x2(a0);
            a1 = f16x2_to_bf16x2(a1);
            a2 = f16x2_to_bf16x2(a2);
            a3 = f16x2_to_bf16x2(a3);
        }
        const int w0 = subk * 8 + tig;
        s_tile[warp][r0][w0] = a0;
        s_tile[warp][r1][w0] = a1;
        s_tile[warp][r0][w0 + 4] = a2;
        s_tile[warp][r1][w0 + 4] = a3;
    }
    __syncwarp();

    const int r_off = lane >> 4;
    const int c_vec = lane & 15;
    uint16_t* dst_base = dst + (size_t)(nt * 16 + r_off) * K + bk * 128 + c_vec * 8;
#pragma unroll
    for (int rb = 0; rb < 16; rb += 2) {
        const uint4 v = *reinterpret_cast<const uint4*>(&s_tile[warp][rb + r_off][c_vec * 4]);
        *reinterpret_cast<uint4*>(dst_base + (size_t)rb * K) = v;
    }
}

// ================================================================================================================
// 8. Fast Prefill Output Rotation:
//      out[:, col_offset:col_offset+orig_m] (= or +=) H128(y_hat) * svh * inv_scale[tok]
// ================================================================================================================
template <bool IN_FP16, int MODE>
__global__ void __launch_bounds__(128)
k_exl3_had128_out(
    const uint16_t* __restrict__ y_hat,    // [T, M] fp16 or bf16
    const uint16_t* __restrict__ svh,      // [M] fp16
    const float* __restrict__ inv_scale,   // [T] fp32 or nullptr
    __nv_bfloat16* __restrict__ out,       // [T, out_cols] bf16
    int T, int M, int orig_m, int64_t out_stride, int col_offset) {
    const int bm = blockIdx.x;
    const int hw = threadIdx.x >> 4;
    const int lane = threadIdx.x & 31;
    const int hlane = lane & 15;
    const int tok = blockIdx.y * 8 + hw;
    if ((blockIdx.y * 8 + (hw & ~1)) >= T) return;

    const int m_base = bm * 128 + hlane * 8;
    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(svh + m_base));
    const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
    const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
    const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
    const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
    const float t_inv = (inv_scale != nullptr && tok < T) ? __ldg(inv_scale + tok) : 1.0f;
    const float r_inv = RSCALE * t_inv;
    const float s[8] = {
        sf0.x * r_inv, sf0.y * r_inv, sf1.x * r_inv, sf1.y * r_inv,
        sf2.x * r_inv, sf2.y * r_inv, sf3.x * r_inv, sf3.y * r_inv
    };

    const bool vec16 = ((out_stride & 7) == 0) && ((col_offset & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    const bool vec8  = ((out_stride & 3) == 0) && ((col_offset & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 7) == 0);

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (tok < T) {
        const uint4 yv = *reinterpret_cast<const uint4*>(y_hat + (size_t)tok * M + m_base);
        if constexpr (IN_FP16) {
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&yv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&yv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&yv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&yv.w));
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        } else {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yv.w));
            v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
            v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
        }
    }

    had128_halfwarp(v, lane);

    if (tok < T && m_base < orig_m) {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= s[j];
        __nv_bfloat16* dst = out + (size_t)tok * out_stride + col_offset + m_base;
        if (vec16 && m_base + 7 < orig_m) {
            if constexpr (MODE == 1) {
                const uint4 bv = *reinterpret_cast<const uint4*>(dst);
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.z));
                const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.w));
                v[0] += b0.x; v[1] += b0.y; v[2] += b1.x; v[3] += b1.y;
                v[4] += b2.x; v[5] += b2.y; v[6] += b3.x; v[7] += b3.y;
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
            uint4 ov;
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint4*>(dst) = ov;
        } else if (vec8 && m_base + 7 < orig_m) {
            if constexpr (MODE == 1) {
                const uint2 bv0 = *reinterpret_cast<const uint2*>(dst);
                const uint2 bv1 = *reinterpret_cast<const uint2*>(dst + 4);
                const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv0.x));
                const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv0.y));
                const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv1.x));
                const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv1.y));
                v[0] += b0.x; v[1] += b0.y; v[2] += b1.x; v[3] += b1.y;
                v[4] += b2.x; v[5] += b2.y; v[6] += b3.x; v[7] += b3.y;
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(v[0], v[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(v[2], v[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(v[4], v[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(v[6], v[7]);
            uint2 ov0, ov1;
            ov0.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov0.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov1.x = *reinterpret_cast<const uint32_t*>(&o2);
            ov1.y = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint2*>(dst) = ov0;
            *reinterpret_cast<uint2*>(dst + 4) = ov1;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (m_base + j < orig_m) {
                    if constexpr (MODE == 0) {
                        dst[j] = __float2bfloat16_rn(v[j]);
                    } else {
                        dst[j] = __float2bfloat16_rn(__bfloat162float(dst[j]) + v[j]);
                    }
                }
            }
        }
    }
}

template <int KB, bool L2_EF>
static inline void launch_gemv_kb(
    dim3 grid, cudaStream_t stream,
    const uint16_t* tp, const uint32_t* bp, const uint16_t* svp,
    __nv_bfloat16* op, float* pp,
    int T, int M, int orig_m, int Kt16, int k_splits, int per,
    int64_t out_stride, int col_offset, int64_t mode) {
    if (T <= 8) {
        if (mode == 0) {
            k_exl3_gemv<KB, 1, 0, L2_EF><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        } else {
            k_exl3_gemv<KB, 1, 1, L2_EF><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        }
    } else {
        if (mode == 0) {
            k_exl3_gemv<KB, 2, 0, L2_EF><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        } else {
            k_exl3_gemv<KB, 2, 1, L2_EF><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        }
    }
}

template <bool TO_BF16, bool L2_EF>
static inline void launch_unpack_raw_kb(
    int64_t tile_u16, dim3 grid, cudaStream_t stream,
    const uint16_t* trp, uint16_t* dst, int M, int K) {
    if (tile_u16 == 96) {
        k_exl3_unpack_raw<6, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    } else if (tile_u16 == 80) {
        k_exl3_unpack_raw<5, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    } else {
        k_exl3_unpack_raw<4, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    }
}


// ================================================================================================================
// [vllm-moet] k31 r17 exl3-fused1: 1-Launch Fused SM120 EXL3 K=6 GEMV + Scatter-Zeroing + Dual-Weight Launch (T <= 8, 4 CTAs/SM)
//   - Eliminates Stage 1 (k_exl3_bfrag_bf16): inline bit-exact H128_K(x * suh) * RSCALE -> swizzled s_bfrag[2][8][32]
//   - Stage 2: coalesced cp.async.cg.shared.global(.L2::cache_hint) into w_ring[8][2][128] + 3-word SHF.R.U64 decode
//   - Eliminates Stage 3 (k_exl3_reduce_had128): union SMEM red[8][132] -> st.global.cg.v4.f32 partials[MB,ks,T,128]
//     -> fence.acq_rel.gpu (all warps) -> __syncthreads() -> thread 0 atom.acq_rel.gpu.global.add.u32 on 128B-padded
//     arrival_cnt[bm*32] -> self-reset st.release.gpu.global.u32(..., 0) -> deterministic s=0..ks-1 ld.global.cg.v4.f32
//     -> had128_warp * RSCALE * svh -> vectorized uint2 BF16 store (MODE=0 store / MODE=1 addmm).
//   - ZERO_SCATTER=true: cooperatively zeroes [0, col_offset) U [col_offset+orig_m, scatter_total_m) on split==0!
//   - Dual-weight 1-launch: grid(MB1+MB2, ks) sharing L2-resident x[T, K] with zero repacking & 0 extra VRAM!
//   - Resource budget: REG <= 64, STACK = 0, LOCAL = 0, SHARED = 12288 B (<= 16384 B, 4 CTAs/SM = 752 CTAs/wave).
// ================================================================================================================

static __host__ __device__ __forceinline__ uint32_t exl3_shf_r_u64(
    uint32_t lo, uint32_t hi, uint32_t sh) {
    // Explicit 64-bit right-shift -> SHF.R.U64 on SM120 (safe for sh in {32, 36} on odd lanes; NEVER __funnelshift_r!)
    return static_cast<uint32_t>((((uint64_t)hi << 32) | (uint64_t)lo) >> sh);
}

static __host__ __device__ __forceinline__ void exl3_k6_3word_params(
    int lane, int& i0, int& i1, uint32_t& s_hi) {
    const int b0 = lane * 48 + 1526;
    const int i0_raw = b0 >> 5;
    i0 = (i0_raw >= 48) ? (i0_raw - 48) : i0_raw;
    i1 = i0_raw - 47;
    s_hi = static_cast<uint32_t>(((-b0) & 31) + 10);  // 20 (even lane) or 36 (odd lane)
}

static __host__ __device__ __forceinline__ void exl3_k6_3word_extract_cw(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s_hi, uint32_t cw[8]) {
    const uint32_t r8  = exl3_shf_r_u64(w1, w0, s_hi);
    const uint32_t r9  = exl3_shf_r_u64(w1, w0, s_hi - 18u);
    const uint32_t r54 = exl3_shf_r_u64(w2, w1, s_hi - 4u);
    cw[7] = r54 & 0xFFFFu;
    cw[6] = (r54 >> 6) & 0xFFFFu;
    cw[5] = (r54 >> 12) & 0xFFFFu;
    cw[4] = r9 & 0xFFFFu;
    cw[3] = (r9 >> 6) & 0xFFFFu;
    cw[2] = (r9 >> 12) & 0xFFFFu;
    cw[1] = r8 & 0xFFFFu;
    cw[0] = (r8 >> 6) & 0xFFFFu;
}

template <bool L2_EF>
static __device__ __forceinline__ void exl3_cp_async_16(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t pol_ef) {
    if constexpr (L2_EF) {
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
            : : "r"(smem_addr), "l"(gmem_ptr), "l"(pol_ef) : "memory");
    } else {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
    }
}

static __device__ __forceinline__ void exl3_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
static __device__ __forceinline__ void exl3_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
}

static __device__ __forceinline__ void exl3_st_global_cg_f4(float* ptr, float4 v) {
    asm volatile(
        "st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
        : : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

static __device__ __forceinline__ float4 exl3_ld_global_cg_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

union Fused1Smem {
    struct {
        uint2 bfrag[2][8][32];       // 4096 B: double-buffered zero-bank-conflict swizzled B-fragments
        uint32_t w_ring[8][2][128];  // 8192 B: per-warp 2-slot x 512 B (2 K=6 tiles/slot) cp.async ring
    } main;
    float red[8][132];               // 4224 B: padded reduction tile (red[0][128] reuses padding for s_is_last)
};
static_assert(sizeof(Fused1Smem) == 12288, "Fused1Smem must be 12288 B (<= 16384 B for 4 CTAs/SM)");

static __device__ __forceinline__ void exl3_load_bfrag_blk_smem(
    uint2 (&dst_bfrag)[8][32],
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ suh,
    int64_t x_stride, int T, int bk, int warp, int lane) {
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (warp < T) {
        const __nv_bfloat16* xp = x + (size_t)warp * x_stride + bk * 128 + lane * 4;
        const uint16_t* sp = suh + bk * 128 + lane * 4;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sp));
        const float2 sf01 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sf23 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        if ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0u) {
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp));
            const float2 xf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 xf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            v0 = xf01.x * sf01.x;
            v1 = xf01.y * sf01.y;
            v2 = xf23.x * sf23.x;
            v3 = xf23.y * sf23.y;
        } else {
            v0 = __bfloat162float(xp[0]) * sf01.x;
            v1 = __bfloat162float(xp[1]) * sf01.y;
            v2 = __bfloat162float(xp[2]) * sf23.x;
            v3 = __bfloat162float(xp[3]) * sf23.y;
        }
        had128_warp(v0, v1, v2, v3, lane);
    }
    const __half h0 = __float2half_rn(v0 * RSCALE);
    const __half h1 = __float2half_rn(v1 * RSCALE);
    const __half h2 = __float2half_rn(v2 * RSCALE);
    const __half h3 = __float2half_rn(v3 * RSCALE);

    const int subk = lane >> 2;
    const int swz = ((subk & 3) << 2) | (subk >> 2);
    const int w = (lane >> 1) & 1;
    const int l0 = (warp << 2) | ((lane & 1) << 1);
    uint32_t* row_u32 = reinterpret_cast<uint32_t*>(dst_bfrag[subk]);
    row_u32[((l0 ^ swz) << 1) | w] = pack_f16x2(h0, h1);
    row_u32[(((l0 + 1) ^ swz) << 1) | w] = pack_f16x2(h2, h3);
}

template <int SUBK>
static __device__ __forceinline__ void exl3_k6_decode_mma_tile(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s_hi,
    const uint2 (&cur_bfrag)[8][32], int lane,
    float& c0, float& c1, float& c2, float& c3) {
    uint32_t cw[8];
    exl3_k6_3word_extract_cw(w0, w1, w2, s_hi, cw);
    const uint32_t a0 = mul1x2(cw[0], cw[1]);
    const uint32_t a2 = mul1x2(cw[2], cw[3]);
    const uint32_t a1 = mul1x2(cw[4], cw[5]);
    const uint32_t a3 = mul1x2(cw[6], cw[7]);
    constexpr int SWZ = ((SUBK & 3) << 2) | (SUBK >> 2);
    const uint2 q = cur_bfrag[SUBK][lane ^ SWZ];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
}

template <int MODE>
static __device__ __forceinline__ void write_epilogue_4_vec(
    __nv_bfloat16* __restrict__ out,
    int64_t out_stride,
    int tok, int m_base, int orig_m, int col_offset,
    float v0, float v1, float v2, float v3,
    const uint16_t* __restrict__ svh) {
    const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(svh));
    const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
    const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
    const float o0 = v0 * RSCALE * sv01.x;
    const float o1 = v1 * RSCALE * sv01.y;
    const float o2 = v2 * RSCALE * sv23.x;
    const float o3 = v3 * RSCALE * sv23.y;

    __nv_bfloat16* dst = out + (size_t)tok * out_stride + col_offset + m_base;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    if constexpr (MODE == 0) {
        if (m_base + 3 < orig_m && aligned8) {
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
            uint2 out2;
            out2.x = *reinterpret_cast<const uint32_t*>(&b01);
            out2.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(dst) = out2;
        } else {
            if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(o0);
            if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(o1);
            if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(o2);
            if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(o3);
        }
    } else if constexpr (MODE == 1) {
        if (m_base + 3 < orig_m && aligned8) {
            const uint2 cur2 = *reinterpret_cast<const uint2*>(dst);
            const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur2.x));
            const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur2.y));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(c01.x + o0, c01.y + o1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(c23.x + o2, c23.y + o3);
            uint2 out2;
            out2.x = *reinterpret_cast<const uint32_t*>(&b01);
            out2.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(dst) = out2;
        } else {
            if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(__bfloat162float(dst[0]) + o0);
            if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(__bfloat162float(dst[1]) + o1);
            if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(__bfloat162float(dst[2]) + o2);
            if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(__bfloat162float(dst[3]) + o3);
        }
    }
}

static __device__ __forceinline__ void exl3_zero_scatter_non_owned(
    __nv_bfloat16* __restrict__ out, int64_t out_stride,
    int T, int col_offset, int orig_m, int scatter_total_m,
    int bm, int MB, int warp, int lane) {
    const int Z = scatter_total_m - orig_m;
    if (Z <= 0 || warp >= T) return;
    __nv_bfloat16* row = out + (size_t)warp * out_stride;
    const bool vec16 = ((col_offset & 7) == 0) && ((orig_m & 7) == 0) &&
                       ((scatter_total_m & 7) == 0) && ((out_stride & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec16) {
        const int L8 = col_offset >> 3;
        const int O8 = orig_m >> 3;
        const int Z8 = Z >> 3;
        uint4* row_v4 = reinterpret_cast<uint4*>(row);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int z = bm * 32 + lane; z < Z8; z += MB * 32) {
            const int c8 = (z < L8) ? z : (z + O8);
            row_v4[c8] = z4;
        }
    } else {
        const __nv_bfloat16 z0 = __float2bfloat16_rn(0.0f);
        for (int z = bm * 32 + lane; z < Z; z += MB * 32) {
            const int c = (z < col_offset) ? z : (z + orig_m);
            row[c] = z0;
        }
    }
}

template <bool L2_EF>
static __device__ __forceinline__ void exl3_k6_fused1_mainloop(
    Fused1Smem& smem,
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ trellis,
    int64_t x_stride, int T, int nblk, int blk_per,
    int bm_loc, int split, int warp, int lane,
    float& c0, float& c1, float& c2, float& c3) {
    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;
    const int bk_start = split * blk_per;
    const int bk_end = bk_start + blk_per;
    const int Kt16 = nblk << 3;
    const int nt_loc = bm_loc * 8 + warp;
    const int ld_lane = (lane < 24) ? lane : (lane - 8);

    const char* tr_ptr = reinterpret_cast<const char*>(trellis) +
                         ((size_t)nt_loc * Kt16 + (size_t)bk_start * 8) * 192 +
                         ld_lane * 16;

    const uint32_t smem_dst0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.main.w_ring[warp][0][lane * 4]));
    const uint32_t smem_dst1 = smem_dst0 + 512u;

    // Prologue: prime pairs 0 & 1 via cp.async while computing block 0's swizzled H128 B-fragments!
    exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
    exl3_cp_async_commit();
    tr_ptr += 384;
    exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
    exl3_cp_async_commit();
    tr_ptr += 384;

    exl3_load_bfrag_blk_smem(smem.main.bfrag[0], x, suh, x_stride, T, bk_start, warp, lane);
    __syncthreads();

    int i0, i1;
    uint32_t s_hi;
    exl3_k6_3word_params(lane, i0, i1, s_hi);
    const int i2 = i1 + 1;
    const uint32_t* s0 = smem.main.w_ring[warp][0];
    const uint32_t* s1 = smem.main.w_ring[warp][1];

    c0 = c1 = c2 = c3 = 0.0f;
    int cur_b = 0;

    for (int bk = bk_start; bk < bk_end; ++bk) {
        const int nxt_b = cur_b ^ 1;
        const bool has_next = (bk + 1 < bk_end);

        // Pair 0 (slot 0 -> subk 0, 1) + refill slot 0 with Pair 2
        exl3_cp_async_wait<1>();
        __syncwarp();
        {
            const uint32_t w0 = s0[i0];
            const uint32_t w1 = s0[i1];
            const uint32_t w2 = s0[i2];
            exl3_k6_decode_mma_tile<0>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }
        {
            const uint32_t w0 = s0[i0 + 48];
            const uint32_t w1 = s0[i1 + 48];
            const uint32_t w2 = s0[i2 + 48];
            __syncwarp();
            exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
            exl3_cp_async_commit();
            tr_ptr += 384;
            exl3_k6_decode_mma_tile<1>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }

        // Pair 1 (slot 1 -> subk 2, 3) + refill slot 1 with Pair 3
        exl3_cp_async_wait<1>();
        __syncwarp();
        {
            const uint32_t w0 = s1[i0];
            const uint32_t w1 = s1[i1];
            const uint32_t w2 = s1[i2];
            exl3_k6_decode_mma_tile<2>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }
        {
            const uint32_t w0 = s1[i0 + 48];
            const uint32_t w1 = s1[i1 + 48];
            const uint32_t w2 = s1[i2 + 48];
            __syncwarp();
            exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
            exl3_cp_async_commit();
            tr_ptr += 384;
            exl3_k6_decode_mma_tile<3>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }

        // Overlap next block's H128 B-fragment preparation into double buffer nxt_b while pairs 2 & 3 stream!
        if (has_next) {
            exl3_load_bfrag_blk_smem(smem.main.bfrag[nxt_b], x, suh, x_stride, T, bk + 1, warp, lane);
        }

        // Pair 2 (slot 0 -> subk 4, 5) + optional refill slot 0 with next block's Pair 0
        exl3_cp_async_wait<1>();
        __syncwarp();
        {
            const uint32_t w0 = s0[i0];
            const uint32_t w1 = s0[i1];
            const uint32_t w2 = s0[i2];
            exl3_k6_decode_mma_tile<4>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }
        {
            const uint32_t w0 = s0[i0 + 48];
            const uint32_t w1 = s0[i1 + 48];
            const uint32_t w2 = s0[i2 + 48];
            if (has_next) {
                __syncwarp();
                exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
                exl3_cp_async_commit();
                tr_ptr += 384;
            }
            exl3_k6_decode_mma_tile<5>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }

        // Pair 3 (slot 1 -> subk 6, 7) + optional refill slot 1 with next block's Pair 1
        if (has_next) {
            exl3_cp_async_wait<1>();
        } else {
            exl3_cp_async_wait<0>();
        }
        __syncwarp();
        {
            const uint32_t w0 = s1[i0];
            const uint32_t w1 = s1[i1];
            const uint32_t w2 = s1[i2];
            exl3_k6_decode_mma_tile<6>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }
        {
            const uint32_t w0 = s1[i0 + 48];
            const uint32_t w1 = s1[i1 + 48];
            const uint32_t w2 = s1[i2 + 48];
            if (has_next) {
                __syncwarp();
                exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
                exl3_cp_async_commit();
                tr_ptr += 384;
            }
            exl3_k6_decode_mma_tile<7>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }

        if (has_next) {
            __syncthreads();
            cur_b = nxt_b;
        }
    }
}

template <int MODE>
static __device__ __forceinline__ void exl3_k6_fused1_epilogue(
    Fused1Smem& smem,
    const uint16_t* __restrict__ svh,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partials,
    uint32_t* __restrict__ arrival_cnt,
    int T, int orig_m, int k_splits,
    int64_t out_stride, int col_offset,
    int bm_global, int bm_loc, int split, int warp, int lane,
    float c0, float c1, float c2, float c3) {
    // Wait until all warps finish reading main-loop SMEM before reusing union red[8][132]
    __syncthreads();
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    smem.red[2 * tig][f0]     = c0;
    smem.red[2 * tig + 1][f0] = c1;
    smem.red[2 * tig][f1]     = c2;
    smem.red[2 * tig + 1][f1] = c3;
    __syncthreads();

    // Fast path: k_splits == 1 skips partials & atomics completely!
    if (k_splits == 1) {
        if (warp < T) {
            const float4 v = *reinterpret_cast<const float4*>(&smem.red[warp][lane * 4]);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            had128_warp(v0, v1, v2, v3, lane);
            const int m_base = bm_loc * 128 + lane * 4;
            write_epilogue_4_vec<MODE>(out, out_stride, warp, m_base, orig_m, col_offset,
                                       v0, v1, v2, v3, svh + m_base);
        }
        return;
    }

    // Coalesced L2-cached store to partials[MB, k_splits, T, 128]
    if (warp < T) {
        const float4 v = *reinterpret_cast<const float4*>(&smem.red[warp][lane * 4]);
        float* p_dst = partials + (((size_t)bm_global * k_splits + split) * T + warp) * 128 + lane * 4;
        exl3_st_global_cg_f4(p_dst, v);
    }

    // GPU-scope release fence on ALL warps -> CTA barrier -> thread 0 atomic arrival & self-reset!
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t prev;
        uint32_t* cnt_ptr = arrival_cnt + (size_t)bm_global * 32;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\n"
                     : "=r"(prev) : "l"(cnt_ptr) : "memory");
        const uint32_t is_last = (prev == static_cast<uint32_t>(k_splits - 1)) ? 1u : 0u;
        if (is_last) {
            asm volatile("st.release.gpu.global.u32 [%0], 0;\n"
                         : : "l"(cnt_ptr) : "memory");
        }
        *reinterpret_cast<uint32_t*>(&smem.red[0][128]) = is_last;
    }
    __syncthreads();
    if (*reinterpret_cast<const uint32_t*>(&smem.red[0][128]) == 0u) return;

    // Last arriving CTA deterministically reduces s = 0..k_splits-1 -> H128 * RSCALE * svh -> BF16 store
    if (warp < T) {
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        const float* p_base = partials + ((size_t)bm_global * k_splits * T + warp) * 128 + lane * 4;
        const size_t s_stride = (size_t)T * 128;
        for (int s = 0; s < k_splits; ++s) {
            const float4 p = exl3_ld_global_cg_f4(p_base + (size_t)s * s_stride);
            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        }
        had128_warp(v0, v1, v2, v3, lane);
        const int m_base = bm_loc * 128 + lane * 4;
        write_epilogue_4_vec<MODE>(out, out_stride, warp, m_base, orig_m, col_offset,
                                   v0, v1, v2, v3, svh + m_base);
    }
}

template <int MODE, bool L2_EF, bool ZERO_SCATTER>
__global__ void __launch_bounds__(256, 4)
k_exl3_gemv_k6_fused1(
    const __nv_bfloat16* __restrict__ x,      // [T, K] bf16 (T <= 8)
    const uint16_t* __restrict__ trellis,     // [M/16, K/16, 96] uint16
    const uint16_t* __restrict__ suh,         // [K] fp16
    const uint16_t* __restrict__ svh,         // [M] fp16
    __nv_bfloat16* __restrict__ out,          // [T, out_cols] bf16
    float* __restrict__ partials,             // [MB, k_splits, T, 128] fp32
    uint32_t* __restrict__ arrival_cnt,       // [MB * 32] uint32 (128B-padded, self-resetting)
    int T, int nblk, int blk_per, int orig_m, int k_splits,
    int64_t x_stride, int64_t out_stride, int col_offset, int scatter_total_m) {
    __shared__ __align__(16) Fused1Smem smem;
    const int bm = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if constexpr (ZERO_SCATTER && MODE == 0) {
        if (split == 0) {
            exl3_zero_scatter_non_owned(out, out_stride, T, col_offset, orig_m, scatter_total_m,
                                        bm, gridDim.x, warp, lane);
        }
    }

    float c0, c1, c2, c3;
    exl3_k6_fused1_mainloop<L2_EF>(
        smem, x, suh, trellis, x_stride, T, nblk, blk_per, bm, split, warp, lane,
        c0, c1, c2, c3);

    exl3_k6_fused1_epilogue<MODE>(
        smem, svh, out, partials, arrival_cnt, T, orig_m, k_splits,
        out_stride, col_offset, bm, bm, split, warp, lane, c0, c1, c2, c3);
}

template <bool L2_EF>
__global__ void __launch_bounds__(256, 4)
k_exl3_gemv_k6_fused1_dual(
    const __nv_bfloat16* __restrict__ x,      // [T, K] bf16 (shared L2-resident input, T <= 8)
    const uint16_t* __restrict__ trellis1,    // [M1/16, K/16, 96]
    const uint16_t* __restrict__ suh1,        // [K]
    const uint16_t* __restrict__ svh1,        // [M1]
    __nv_bfloat16* __restrict__ out1,         // [T, out1_stride]
    int orig_m1, int64_t out1_stride, int MB1,
    const uint16_t* __restrict__ trellis2,    // [M2/16, K/16, 96]
    const uint16_t* __restrict__ suh2,        // [K]
    const uint16_t* __restrict__ svh2,        // [M2]
    __nv_bfloat16* __restrict__ out2,         // [T, out2_stride]
    int orig_m2, int64_t out2_stride,
    float* __restrict__ partials,             // [MB1 + MB2, k_splits, T, 128]
    uint32_t* __restrict__ arrival_cnt,       // [(MB1 + MB2) * 32]
    int T, int nblk, int blk_per, int k_splits, int64_t x_stride) {
    __shared__ __align__(16) Fused1Smem smem;
    const int bm = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float c0, c1, c2, c3;
    {
        const bool sec = (bm >= MB1);
        const int bm_loc = sec ? (bm - MB1) : bm;
        const uint16_t* tr = sec ? trellis2 : trellis1;
        const uint16_t* su = sec ? suh2 : suh1;
        exl3_k6_fused1_mainloop<L2_EF>(
            smem, x, su, tr, x_stride, T, nblk, blk_per, bm_loc, split, warp, lane,
            c0, c1, c2, c3);
    }

    // Reload epilogue descriptors from constant memory (zero live registers carried across main loop!)
    const bool sec = (bm >= MB1);
    const int bm_loc = sec ? (bm - MB1) : bm;
    const uint16_t* sv = sec ? svh2 : svh1;
    __nv_bfloat16* op = sec ? out2 : out1;
    const int64_t o_stride = sec ? out2_stride : out1_stride;
    const int om = sec ? orig_m2 : orig_m1;

    exl3_k6_fused1_epilogue<0>(
        smem, sv, op, partials, arrival_cnt, T, om, k_splits,
        o_stride, 0, bm, bm_loc, split, warp, lane, c0, c1, c2, c3);
}

static std::atomic<int> g_fused1_ks_override{-1};
static std::atomic<int> g_fused1_keep_sass{-1};
static std::atomic<uint64_t> g_fused1_launches{0};
static std::atomic<uint64_t> g_fused1_dual_launches{0};

static inline int fused1_get_ks_override() {
    int v = g_fused1_ks_override.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* raw = std::getenv("VLLM_MOET_K31_EXL3_FUSED1_KS");
        v = (raw && *raw) ? std::atoi(raw) : 0;
        if (v < 0) v = 0;
        g_fused1_ks_override.store(v, std::memory_order_relaxed);
    }
    return v;
}

static inline bool fused1_keep_sass_enabled() {
    int v = g_fused1_keep_sass.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* raw = std::getenv("VLLM_MOET_K31_EXL3_FUSED1_KEEP_SASS");
        v = (raw && raw[0] == '1' && raw[1] == '\0') ? 1 : 0;
        g_fused1_keep_sass.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

static inline int query_device_sm_count(int dev_idx) {
    static std::atomic<int> cached_sms[16];
    if (dev_idx >= 0 && dev_idx < 16) {
        int s = cached_sms[dev_idx].load(std::memory_order_relaxed);
        if (s > 0) return s;
        int val = 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev_idx) == cudaSuccess && val > 0) {
            cached_sms[dev_idx].store(val, std::memory_order_relaxed);
            return val;
        }
    }
    return 148;  // B300 (sm_103a) default SM count
}

static inline int pick_k_splits_fused1(int M, int K, int64_t partials_cap, int sms = 148) {
    const int MB = M >> 7;
    const int nblk = K >> 7;
    if (MB <= 0 || nblk <= 0) return 1;
    if (sms <= 0) sms = 148;

    // Optional explicit matched-ks override (for exact 0-bit-diff parity testing vs 3-stage!)
    const int ov = fused1_get_ks_override();
    if (ov > 0 && ov <= nblk && (nblk % ov) == 0 &&
        (ov == 1 || (int64_t)ov * 8 * M <= partials_cap)) {
        return ov;
    }

    // Strict Wave-1 occupancy cap: MB * ks <= sms * 4 (B300: 148 SMs x 4 CTAs/SM = 592 CTAs/wave), ks <= 32, nblk % ks == 0
    const int wave_cap = sms * 4;
    const int max_wave = (MB <= wave_cap) ? (wave_cap / MB) : 1;
    const int max_ks = std::min(32, std::min(nblk, std::max(1, max_wave)));

    int best_b2 = 1;  // Largest valid divisor with blk_per = nblk/ks >= 2 (full double-buffering)
    int best_b1 = 1;  // Largest valid divisor with blk_per >= 1
    for (int ks = 1; ks <= max_ks; ++ks) {
        if ((nblk % ks) != 0) continue;
        if (ks > 1 && (int64_t)ks * 8 * M > partials_cap) continue;
        best_b1 = ks;
        if ((nblk / ks) >= 2) best_b2 = ks;
    }
    // Prefer full double-buffering (blk_per >= 2) once we saturate >= 1 CTA/SM (148 CTAs on B300);
    // otherwise allow blk_per == 1 (up to max_ks) so tiny-M / short-K shapes fill all SMs!
    if ((int64_t)MB * best_b2 < sms && best_b1 > best_b2) {
        return best_b1;
    }
    return best_b2;
}

template <int MODE, bool L2_EF, bool ZERO_SCATTER>
static inline void launch_gemv_k6_fused1_t(
    dim3 grid, cudaStream_t stream,
    const __nv_bfloat16* xp, const uint16_t* tp, const uint16_t* sup, const uint16_t* svp,
    __nv_bfloat16* op, float* pp, uint32_t* acp,
    int T, int nblk, int blk_per, int orig_m, int k_splits,
    int64_t x_stride, int64_t out_stride, int col_offset, int scatter_total_m) {
    k_exl3_gemv_k6_fused1<MODE, L2_EF, ZERO_SCATTER><<<grid, 256, 0, stream>>>(
        xp, tp, sup, svp, op, pp, acp,
        T, nblk, blk_per, orig_m, k_splits,
        x_stride, out_stride, col_offset, scatter_total_m);
}

// ================================================================================================================
// [vllm-moet] k31 r13 exl3-sass-k6: Native C++ Driver-API Dispatch for 8 Verified SM120 Direct-SASS EXL3 K=6 Cubins
//   - Zero link-time libcuda.so dependency (lazy dlopen("libcuda.so.1"))
//   - CUDA-graph capture-safe: cuModuleLoadData ONLY inside exl3_sass_k6_warmup (never on hot path!)
//   - Per-(device, CUcontext) lock-free lookup table + SM == 120 guard
//   - Env gate VLLM_MOET_K31_EXL3_SASS_K6: "0" (default, off) | "1"/"all" (8 shapes) | "large" (M*K >= 4096*7168)
// ================================================================================================================
struct SassK6ShapeDesc {
    int M;
    int K;
    int k_splits;
    const char* name;
    const char* kernel_name;
    bool is_large;
};

constexpr int kNumSassK6Shapes = 8;
constexpr SassK6ShapeDesc kSassK6Shapes[kNumSassK6Shapes] = {
    {6144, 7168,  8, "kda_in_proj_qkvgfab", "k31_exl3_k6_m8_m6144_k7168_s8",  true},
    {7168, 1536,  4, "o_proj",              "k31_exl3_k6_m8_m7168_k1536_s4",  false},
    {1536, 7168, 16, "shared_gate_up",      "k31_exl3_k6_m8_m1536_k7168_s16", false},
    {7168,  768,  4, "shared_down",         "k31_exl3_k6_m8_m7168_k768_s4",   false},
    { 512, 7168, 16, "routed_down",         "k31_exl3_k6_m8_m512_k7168_s16",  false},
    { 896, 3584, 16, "routed_up",           "k31_exl3_k6_m8_m896_k3584_s16",  false},
    {2304, 1536,  8, "mla_q_b_proj",        "k31_exl3_k6_m8_m2304_k1536_s8",  false},
    {4096, 1536,  6, "dsa_indexer_wq",      "k31_exl3_k6_m8_m4096_k1536_s6",  false},
};

using fn_cuModuleLoadData     = CUresult (*)(CUmodule*, const void*);
using fn_cuModuleGetFunction  = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel       = CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                             unsigned, unsigned, unsigned, unsigned,
                                             CUstream, void**, void**);
using fn_cuCtxGetCurrent      = CUresult (*)(CUcontext*);
using fn_cuCtxGetDevice       = CUresult (*)(CUdevice*);
using fn_cuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);

struct SassK6DrvApi {
    fn_cuModuleLoadData     module_load_data     = nullptr;
    fn_cuModuleGetFunction  module_get_function  = nullptr;
    fn_cuLaunchKernel       launch_kernel        = nullptr;
    fn_cuCtxGetCurrent      ctx_get_current      = nullptr;
    fn_cuCtxGetDevice       ctx_get_device       = nullptr;
    fn_cuDeviceGetAttribute device_get_attribute = nullptr;
    bool ok = false;

    SassK6DrvApi() {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        module_load_data     = reinterpret_cast<fn_cuModuleLoadData>(dlsym(h, "cuModuleLoadData"));
        module_get_function  = reinterpret_cast<fn_cuModuleGetFunction>(dlsym(h, "cuModuleGetFunction"));
        launch_kernel        = reinterpret_cast<fn_cuLaunchKernel>(dlsym(h, "cuLaunchKernel"));
        ctx_get_current      = reinterpret_cast<fn_cuCtxGetCurrent>(dlsym(h, "cuCtxGetCurrent"));
        ctx_get_device       = reinterpret_cast<fn_cuCtxGetDevice>(dlsym(h, "cuCtxGetDevice"));
        device_get_attribute = reinterpret_cast<fn_cuDeviceGetAttribute>(dlsym(h, "cuDeviceGetAttribute"));
        ok = (module_load_data && module_get_function && launch_kernel &&
              ctx_get_current && ctx_get_device && device_get_attribute);
    }
};

static const SassK6DrvApi& sass_drv() {
    static const SassK6DrvApi api;
    return api;
}

static int parse_sass_k6_mode_str(const char* raw) {
    if (!raw || !*raw) return 0;
    std::string s;
    for (const char* p = raw; *p; ++p) {
        if (!std::isspace(static_cast<unsigned char>(*p))) {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }
    }
    if (s == "1" || s == "all" || s == "on" || s == "true") return 1;
    if (s == "large") return 2;
    return 0;
}

static const char* sass_k6_mode_name(int m) {
    if (m == 1) return "all";
    if (m == 2) return "large";
    return "0";
}

static std::atomic<int> g_sass_k6_mode{-1};
static std::atomic<uint64_t> g_sass_k6_launches{0};

static inline int sass_k6_get_mode() {
    int m = g_sass_k6_mode.load(std::memory_order_relaxed);
    if (m < 0) {
        m = parse_sass_k6_mode_str(std::getenv("VLLM_MOET_K31_EXL3_SASS_K6"));
        g_sass_k6_mode.store(m, std::memory_order_relaxed);
    }
    return m;
}

static inline int sass_k6_set_mode_impl(const std::string& mode_str) {
    int m = parse_sass_k6_mode_str(mode_str.c_str());
    g_sass_k6_mode.store(m, std::memory_order_release);
    return m;
}

static inline int find_sass_k6_shape(int M, int K, int mode) {
    if (mode <= 0) return -1;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {
        if (kSassK6Shapes[i].M == M && kSassK6Shapes[i].K == K) {
            if (mode == 2 && !kSassK6Shapes[i].is_large) return -1;
            return i;
        }
    }
    return -1;
}

constexpr int kMaxSassK6Ctxs = 32;

struct SassK6CtxSlot {
    std::atomic<CUcontext> ctx{nullptr};
    std::atomic<int> device{-1};
    std::atomic<bool> is_sm103{false};
    CUmodule mods[kNumSassK6Shapes] = {};
    std::atomic<CUfunction> funcs[kNumSassK6Shapes];

    SassK6CtxSlot() {
        for (int i = 0; i < kNumSassK6Shapes; ++i) {
            funcs[i].store(nullptr, std::memory_order_relaxed);
        }
    }
};

static std::mutex g_sass_k6_mu;
static SassK6CtxSlot g_sass_k6_ctxs[kMaxSassK6Ctxs];
static std::atomic<int> g_sass_k6_num_ctxs{0};

static inline CUfunction find_cached_sass_k6_fn(int dev, CUcontext ctx, int shape_idx) {
    const int n = g_sass_k6_num_ctxs.load(std::memory_order_acquire);
    for (int c = 0; c < n; ++c) {
        if (g_sass_k6_ctxs[c].ctx.load(std::memory_order_relaxed) == ctx &&
            g_sass_k6_ctxs[c].device.load(std::memory_order_relaxed) == dev) {
            if (!g_sass_k6_ctxs[c].is_sm103.load(std::memory_order_relaxed)) return nullptr;
            return g_sass_k6_ctxs[c].funcs[shape_idx].load(std::memory_order_acquire);
        }
    }
    return nullptr;
}

static bool read_cubin_file(const std::string& path, std::vector<char>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(out.data(), sz));
}

}  // namespace k31_exl3

// ---- PyBind11 entry points -------------------------------------------------------------------------------------

static int pick_k_splits(int M, int K, int T, int sms = 148) {
    const int MB = M >> 7;
    const int Kt16 = K >> 4;
    if (sms <= 0) sms = 148;
    int target = (T <= 4) ? (3 * sms) : (2 * sms);
    int ks = (target + MB - 1) / MB;
    if (ks < 1) ks = 1;
    if (ks > 16) ks = 16;
    while (ks > 1 && (Kt16 / ks) < 16) --ks;
    return ks;
}

void exl3_gemv_sm120(
    torch::Tensor x,            // [T, K] bf16 (T <= 16)
    torch::Tensor trellis,      // [M/16, K/16, 16*KB] int16 (64->K=4, 80->K=5, 96->K=6)
    torch::Tensor suh,          // [K] fp16
    torch::Tensor svh,          // [M] fp16
    torch::Tensor out,          // [T, out_cols] bf16
    torch::Tensor bfrag,        // scratch uint32 [>= Kt16 * 128]
    torch::Tensor partials,     // scratch fp32 [>= 16 * T * M]
    int64_t orig_m,
    int64_t mode,               // 0 = store, 1 = addmm
    int64_t col_offset,
    bool l2_evict_first = true,
    c10::optional<torch::Tensor> arrival_cnt = c10::nullopt,
    bool use_fused1 = false,
    bool scatter_zero = false) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M = (int)svh.size(0);
    if (T == 0) return;
    TORCH_CHECK(T <= 16 && (K & 127) == 0 && (M & 127) == 0);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());

    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_gemv_sm120: unsupported trellis width ", tile_u16, " (expected 64/80/96)");

    const int Kt16 = K >> 4;
    const int MB = M >> 7;
    const int Npad = (T <= 8) ? 8 : 16;
    const int nblk = K >> 7;
    const int tot_warps = Npad * nblk;

    // [vllm-moet] k31 r17 exl3-fused1: 1-launch fused SM120 EXL3 K=6 fast path (T <= 8); bypasses 3-stage SASS unless KEEP_SASS=1
    if (use_fused1 && tile_u16 == 96 && T <= 8 &&
        trellis.size(0) == (M >> 4) && trellis.size(1) == Kt16 &&
        x.stride(1) == 1 && out.stride(1) == 1 &&
        ((reinterpret_cast<uintptr_t>(trellis.data_ptr()) & 15u) == 0u)) {
        bool defer_to_sass = false;
        if (fused1_keep_sass_enabled()) {
            const int sm = sass_k6_get_mode();
            const int s_idx = find_sass_k6_shape(M, K, sm);
            if (s_idx >= 0) {
                const auto& drv = sass_drv();
                CUcontext cur_ctx = nullptr;
                int dev_idx = x.device().index();
                if (dev_idx < 0) cudaGetDevice(&dev_idx);
                if (drv.ok && dev_idx >= 0 &&
                    drv.ctx_get_current(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr &&
                    find_cached_sass_k6_fn(dev_idx, cur_ctx, s_idx) != nullptr) {
                    defer_to_sass = true;
                }
            }
        }
        if (!defer_to_sass) {
            const int sms = query_device_sm_count(x.device().index());
            const int k_splits = pick_k_splits_fused1(M, K, partials.numel(), sms);
            const int blk_per = nblk / k_splits;
            const bool need_ac = (k_splits > 1);
            const bool ac_ok = !need_ac || (
                arrival_cnt.has_value() && arrival_cnt->is_cuda() &&
                arrival_cnt->is_contiguous() && arrival_cnt->numel() >= (int64_t)MB * 32);
            if (ac_ok) {
                const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
                const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
                const uint16_t* sup = reinterpret_cast<const uint16_t*>(suh.data_ptr());
                const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
                __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
                float* pp = partials.data_ptr<float>();
                uint32_t* acp = need_ac ? reinterpret_cast<uint32_t*>(arrival_cnt->data_ptr()) : nullptr;
                const int scatter_total_m = (scatter_zero && mode == 0) ? (int)out.size(1) : 0;
                const bool do_sz = (scatter_total_m > (int)orig_m);
                if (do_sz) {
                    TORCH_CHECK(col_offset >= 0 && col_offset + orig_m <= scatter_total_m,
                                "exl3_gemv_sm120: scatter_zero range out of bounds");
                }
                dim3 grid(MB, k_splits);
                if (mode == 0) {
                    if (do_sz) {
                        if (l2_evict_first) launch_gemv_k6_fused1_t<0, true,  true >(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, scatter_total_m);
                        else                launch_gemv_k6_fused1_t<0, false, true >(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, scatter_total_m);
                    } else {
                        if (l2_evict_first) launch_gemv_k6_fused1_t<0, true,  false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                        else                launch_gemv_k6_fused1_t<0, false, false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                    }
                } else {
                    if (l2_evict_first) launch_gemv_k6_fused1_t<1, true,  false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                    else                launch_gemv_k6_fused1_t<1, false, false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                }
                g_fused1_launches.fetch_add(1, std::memory_order_relaxed);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }
        }
    }
    // Safety net: if caller passed uninitialized out with scatter_zero=true and we fell back to 3-stage, zero out first!
    if (scatter_zero && mode == 0) {
        out.zero_();
    }

    k_exl3_bfrag_bf16<<<(tot_warps + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(suh.data_ptr()),
        reinterpret_cast<uint32_t*>(bfrag.data_ptr()),
        T, K, x.stride(0), Npad);

    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(bfrag.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* pp = partials.data_ptr<float>();

    int k_splits = 0;
    int partial_t_stride = T;
    bool used_sass = false;

    // [vllm-moet] k31 r13 exl3-sass-k6: capture-safe SM120 direct-SASS K=6 dispatch (NEVER calls cuModuleLoadData here!)
    const int sass_mode = sass_k6_get_mode();
    if (sass_mode > 0 && tile_u16 == 96 && T <= 8 &&
        trellis.size(0) == (M >> 4) && trellis.size(1) == Kt16) {
        const int s_idx = find_sass_k6_shape(M, K, sass_mode);
        if (s_idx >= 0) {
            const int cubin_splits = kSassK6Shapes[s_idx].k_splits;
            const int64_t need_partials = (int64_t)cubin_splits * 8 * M;
            const int64_t need_bfrag = (int64_t)Kt16 * 128;
            if (partials.numel() >= need_partials &&
                bfrag.numel() >= need_bfrag &&
                ((reinterpret_cast<uintptr_t>(tp) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(bp) & 7u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(pp) & 15u) == 0u)) {
                const auto& drv = sass_drv();
                CUcontext cur_ctx = nullptr;
                int dev_idx = x.device().index();
                if (dev_idx < 0) cudaGetDevice(&dev_idx);
                if (drv.ok && dev_idx >= 0 &&
                    drv.ctx_get_current(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr) {
                    CUfunction sass_fn = find_cached_sass_k6_fn(dev_idx, cur_ctx, s_idx);
                    if (sass_fn != nullptr) {
                        uint64_t arg_tr = reinterpret_cast<uint64_t>(tp);
                        uint64_t arg_bf = reinterpret_cast<uint64_t>(bp);
                        uint64_t arg_pp = reinterpret_cast<uint64_t>(pp);
                        void* params[3] = { &arg_tr, &arg_bf, &arg_pp };
                        CUresult rc = drv.launch_kernel(
                            sass_fn,
                            static_cast<unsigned>(MB),
                            static_cast<unsigned>(cubin_splits),
                            1u,
                            256u, 1u, 1u,
                            0u,
                            reinterpret_cast<CUstream>(stream),
                            params,
                            nullptr);
                        if (rc == CUDA_SUCCESS) {
                            k_splits = cubin_splits;
                            partial_t_stride = 8;
                            used_sass = true;
                            g_sass_k6_launches.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }

    if (!used_sass) {
        k_splits = pick_k_splits(M, K, T, query_device_sm_count(x.device().index()));
        const int per = (Kt16 + k_splits - 1) / k_splits;
        dim3 grid(MB, k_splits);
        if (l2_evict_first) {
            if (tile_u16 == 96)      launch_gemv_kb<6, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else if (tile_u16 == 80) launch_gemv_kb<5, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else                     launch_gemv_kb<4, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        } else {
            if (tile_u16 == 96)      launch_gemv_kb<6, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else if (tile_u16 == 80) launch_gemv_kb<5, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else                     launch_gemv_kb<4, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        }
    }

    if (k_splits > 1) {
        const int r_warps = T * MB;
        if (mode == 0) {
            k_exl3_reduce_had128<0><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset, partial_t_stride);
        } else {
            k_exl3_reduce_had128<1><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset, partial_t_stride);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_dequant_bf16_sm120(
    torch::Tensor trellis,    // [M/16, K/16, 16*KB] int16
    torch::Tensor suh,        // [K] fp16
    torch::Tensor svh,        // [M] fp16
    torch::Tensor dst) {      // [M, K] bf16
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(trellis.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int M = (int)svh.size(0);
    const int K = (int)suh.size(0);
    TORCH_CHECK((M & 127) == 0 && (K & 127) == 0);
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());
    TORCH_CHECK(dst.scalar_type() == torch::kBFloat16 && dst.size(0) == M && dst.size(1) == K && dst.is_contiguous());
    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_dequant_bf16_sm120: unsupported trellis width ", tile_u16);
    dim3 grid(M >> 7, K >> 7);
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    const uint16_t* sup = reinterpret_cast<const uint16_t*>(suh.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* dp = reinterpret_cast<__nv_bfloat16*>(dst.data_ptr());
    if (tile_u16 == 96) {
        k_exl3_dequant_bf16<6><<<grid, 256, 0, stream>>>(tp, sup, svp, dp, M, K);
    } else if (tile_u16 == 80) {
        k_exl3_dequant_bf16<5><<<grid, 256, 0, stream>>>(tp, sup, svp, dp, M, K);
    } else {
        k_exl3_dequant_bf16<4><<<grid, 256, 0, stream>>>(tp, sup, svp, dp, M, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_had128_in_sm120(
    torch::Tensor x,
    torch::Tensor suh,
    torch::Tensor xh,
    c10::optional<torch::Tensor> inv_scale_opt) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    if (T == 0) return;
    TORCH_CHECK((K & 127) == 0 && x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1);
    TORCH_CHECK(xh.size(0) == T && xh.size(1) == K && xh.is_contiguous());
    const bool out_fp16 = (xh.scalar_type() == torch::kFloat16);
    TORCH_CHECK(out_fp16 || xh.scalar_type() == torch::kBFloat16);
    if (inv_scale_opt.has_value()) {
        TORCH_CHECK(out_fp16, "dynamic power-of-2 scaling requires FP16 xh");
        auto inv_sc = inv_scale_opt.value();
        TORCH_CHECK(inv_sc.scalar_type() == torch::kFloat32 && inv_sc.numel() >= T && inv_sc.is_contiguous());
        k_exl3_had128_in_fp16_dyn<<<T, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint16_t*>(suh.data_ptr()),
            reinterpret_cast<uint16_t*>(xh.data_ptr()),
            inv_sc.data_ptr<float>(),
            T, K, x.stride(0));
    } else {
        dim3 grid(K >> 7, (T + 7) >> 3);
        if (out_fp16) {
            k_exl3_had128_in<true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const uint16_t*>(suh.data_ptr()),
                reinterpret_cast<uint16_t*>(xh.data_ptr()),
                T, K, x.stride(0));
        } else {
            k_exl3_had128_in<false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const uint16_t*>(suh.data_ptr()),
                reinterpret_cast<uint16_t*>(xh.data_ptr()),
                T, K, x.stride(0));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_unpack_raw_sm120(
    torch::Tensor trellis,    // [M/16, K/16, 16*KB] int16
    torch::Tensor dst,        // [M, K] fp16 or bf16
    bool l2_evict_first = true) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(trellis.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int M = (int)dst.size(0);
    const int K = (int)dst.size(1);
    TORCH_CHECK((M & 127) == 0 && (K & 127) == 0 && dst.is_contiguous());
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());
    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_unpack_raw_sm120: unsupported trellis width ", tile_u16);
    const bool to_bf16 = (dst.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(to_bf16 || dst.scalar_type() == torch::kFloat16);
    dim3 grid(K >> 7, M >> 6);
    const uint16_t* trp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    uint16_t* dp = reinterpret_cast<uint16_t*>(dst.data_ptr());
    if (l2_evict_first) {
        if (to_bf16) launch_unpack_raw_kb<true, true>(tile_u16, grid, stream, trp, dp, M, K);
        else         launch_unpack_raw_kb<false, true>(tile_u16, grid, stream, trp, dp, M, K);
    } else {
        if (to_bf16) launch_unpack_raw_kb<true, false>(tile_u16, grid, stream, trp, dp, M, K);
        else         launch_unpack_raw_kb<false, false>(tile_u16, grid, stream, trp, dp, M, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_had128_out_sm120(
    torch::Tensor y_hat,
    torch::Tensor svh,
    torch::Tensor out,
    int64_t orig_m,
    int64_t mode,
    int64_t col_offset,
    c10::optional<torch::Tensor> inv_scale_opt) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(y_hat.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)y_hat.size(0);
    const int M = (int)y_hat.size(1);
    if (T == 0) return;
    TORCH_CHECK((M & 127) == 0 && y_hat.is_contiguous() && out.scalar_type() == torch::kBFloat16 && out.stride(1) == 1);
    const bool in_fp16 = (y_hat.scalar_type() == torch::kFloat16);
    TORCH_CHECK(in_fp16 || y_hat.scalar_type() == torch::kBFloat16);
    const float* inv_p = nullptr;
    if (inv_scale_opt.has_value()) {
        auto inv_sc = inv_scale_opt.value();
        TORCH_CHECK(inv_sc.scalar_type() == torch::kFloat32 && inv_sc.numel() >= T && inv_sc.is_contiguous());
        inv_p = inv_sc.data_ptr<float>();
    }
    dim3 grid(M >> 7, (T + 7) >> 3);
    const uint16_t* yp = reinterpret_cast<const uint16_t*>(y_hat.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (in_fp16) {
        if (mode == 0) {
            k_exl3_had128_out<true, 0><<<grid, 128, 0, stream>>>(
                yp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        } else {
            k_exl3_had128_out<true, 1><<<grid, 128, 0, stream>>>(
                yp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        }
    } else {
        if (mode == 0) {
            k_exl3_had128_out<false, 0><<<grid, 128, 0, stream>>>(
                yp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        } else {
            k_exl3_had128_out<false, 1><<<grid, 128, 0, stream>>>(
                yp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_sm120(
    torch::Tensor x,          // [T, K] bf16
    torch::Tensor trellis,    // [M/16, K/16, 16*KB] int16 (64/80/96)
    torch::Tensor suh,        // [K] fp16
    torch::Tensor svh,        // [M] fp16
    torch::Tensor out,        // [T, out_cols] bf16
    torch::Tensor xh_buf,     // scratch [T, K] or flat 1D [>= T*K] fp16 (recommended) or bf16
    torch::Tensor w_raw_buf,  // scratch [M, K] or flat 1D [>= M*K] fp16 (recommended) or bf16
    torch::Tensor y_hat_buf,  // scratch [T, M] or flat 1D [>= T*M] fp16 (recommended) or bf16
    int64_t orig_m,
    int64_t mode,             // 0 = store, 1 = addmm
    int64_t col_offset,
    c10::optional<torch::Tensor> inv_scale_opt) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M = (int)svh.size(0);
    if (T == 0) return;
    const bool use_fp16 = (w_raw_buf.scalar_type() == torch::kFloat16);
    TORCH_CHECK((M & 127) == 0 && (K & 127) == 0);
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());
    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_prefill_sm120: unsupported trellis width ", tile_u16);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1);
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.stride(1) == 1);
    TORCH_CHECK(xh_buf.is_contiguous() && w_raw_buf.is_contiguous() && y_hat_buf.is_contiguous());
    TORCH_CHECK(xh_buf.numel() >= (int64_t)T * K && w_raw_buf.numel() >= (int64_t)M * K && y_hat_buf.numel() >= (int64_t)T * M);
    TORCH_CHECK(xh_buf.scalar_type() == w_raw_buf.scalar_type() && y_hat_buf.scalar_type() == w_raw_buf.scalar_type());
    TORCH_CHECK(use_fp16 || w_raw_buf.scalar_type() == torch::kBFloat16);

    torch::Tensor xh = (xh_buf.dim() == 2 && xh_buf.size(0) == T && xh_buf.size(1) == K)
        ? xh_buf : xh_buf.view({-1}).narrow(0, 0, (int64_t)T * K).view({T, K});
    torch::Tensor w_raw = (w_raw_buf.dim() == 2 && w_raw_buf.size(0) == M && w_raw_buf.size(1) == K)
        ? w_raw_buf : w_raw_buf.view({-1}).narrow(0, 0, (int64_t)M * K).view({M, K});
    torch::Tensor y_hat = (y_hat_buf.dim() == 2 && y_hat_buf.size(0) == T && y_hat_buf.size(1) == M)
        ? y_hat_buf : y_hat_buf.view({-1}).narrow(0, 0, (int64_t)T * M).view({T, M});

    float* inv_p = nullptr;
    if (inv_scale_opt.has_value()) {
        TORCH_CHECK(use_fp16, "inv_scale requires FP16 prefill scratch");
        auto inv_sc = inv_scale_opt.value();
        TORCH_CHECK(inv_sc.scalar_type() == torch::kFloat32 && inv_sc.numel() >= T && inv_sc.is_contiguous());
        inv_p = inv_sc.data_ptr<float>();
    }

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint16_t* sup = reinterpret_cast<const uint16_t*>(suh.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    const uint16_t* trp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    uint16_t* xhp = reinterpret_cast<uint16_t*>(xh.data_ptr());
    uint16_t* wrp = reinterpret_cast<uint16_t*>(w_raw.data_ptr());
    uint16_t* yhp = reinterpret_cast<uint16_t*>(y_hat.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    // 1. Input rotation FIRST so reading x does not evict W_hat from SM120's 128 MB L2!
    if (use_fp16 && inv_p != nullptr) {
        k_exl3_had128_in_fp16_dyn<<<T, 256, 0, stream>>>(xp, sup, xhp, inv_p, T, K, x.stride(0));
    } else {
        dim3 g_in(K >> 7, (T + 7) >> 3);
        if (use_fp16) {
            k_exl3_had128_in<true><<<g_in, 128, 0, stream>>>(xp, sup, xhp, T, K, x.stride(0));
        } else {
            k_exl3_had128_in<false><<<g_in, 128, 0, stream>>>(xp, sup, xhp, T, K, x.stride(0));
        }
    }

    // 2. Unpack raw W_hat directly into L2-resident scratch (ZERO H128 on weights, K in {4, 5, 6}!)
    dim3 g_up(K >> 7, M >> 6);
    if (use_fp16) {
        launch_unpack_raw_kb<false, true>(tile_u16, g_up, stream, trp, wrp, M, K);
    } else {
        launch_unpack_raw_kb<true, true>(tile_u16, g_up, stream, trp, wrp, M, K);
    }

    // 3. cuBLAS Tensor Core GEMM on full [M, K] so y_hat has all M cols for exact H128 along M!
    at::mm_out(y_hat, xh, w_raw.t());

    // 4. Output rotation + unscale + store/addmm/scatter
    dim3 g_out(M >> 7, (T + 7) >> 3);
    if (use_fp16) {
        if (mode == 0) {
            k_exl3_had128_out<true, 0><<<g_out, 128, 0, stream>>>(
                yhp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        } else {
            k_exl3_had128_out<true, 1><<<g_out, 128, 0, stream>>>(
                yhp, svp, inv_p, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        }
    } else {
        if (mode == 0) {
            k_exl3_had128_out<false, 0><<<g_out, 128, 0, stream>>>(
                yhp, svp, nullptr, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        } else {
            k_exl3_had128_out<false, 1><<<g_out, 128, 0, stream>>>(
                yhp, svp, nullptr, op, T, M, (int)orig_m, out.stride(0), (int)col_offset);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// [vllm-moet] k31 r17 exl3-fused1: 1-Launch Dual-Weight EXL3 K=6 Entrypoint + Pure C++ CPU Verification Helpers
void exl3_gemv_k6_fused1_dual_sm120(
    torch::Tensor x,            // [T, K] bf16 (T <= 8)
    torch::Tensor trellis1,     // [M1/16, K/16, 96] int16
    torch::Tensor suh1,         // [K] fp16
    torch::Tensor svh1,         // [M1] fp16
    torch::Tensor out1,         // [T, out1_cols] bf16
    int64_t orig_m1,
    torch::Tensor trellis2,     // [M2/16, K/16, 96] int16
    torch::Tensor suh2,         // [K] fp16
    torch::Tensor svh2,         // [M2] fp16
    torch::Tensor out2,         // [T, out2_cols] bf16
    int64_t orig_m2,
    torch::Tensor partials,     // scratch fp32
    torch::Tensor arrival_cnt,  // scratch int32/uint32 [>= (MB1 + MB2) * 32], initialized to 0
    bool l2_evict_first = true) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M1 = (int)svh1.size(0);
    const int M2 = (int)svh2.size(0);
    if (T == 0) return;
    TORCH_CHECK(T >= 1 && T <= 8 && (K & 127) == 0 && (M1 & 127) == 0 && (M2 & 127) == 0);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1);
    TORCH_CHECK(out1.scalar_type() == torch::kBFloat16 && out1.stride(1) == 1);
    TORCH_CHECK(out2.scalar_type() == torch::kBFloat16 && out2.stride(1) == 1);
    TORCH_CHECK(trellis1.dim() == 3 && trellis1.is_contiguous() && trellis1.size(-1) == 96);
    TORCH_CHECK(trellis2.dim() == 3 && trellis2.is_contiguous() && trellis2.size(-1) == 96);
    TORCH_CHECK(suh1.is_contiguous() && svh1.is_contiguous() && suh2.is_contiguous() && svh2.is_contiguous());

    const int MB1 = M1 >> 7;
    const int MB2 = M2 >> 7;
    const int MB_tot = MB1 + MB2;
    const int nblk = K >> 7;
    const int sms = query_device_sm_count(x.device().index());
    const int k_splits = pick_k_splits_fused1(M1 + M2, K, partials.numel(), sms);
    const int blk_per = nblk / k_splits;

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint16_t* tp1 = reinterpret_cast<const uint16_t*>(trellis1.data_ptr());
    const uint16_t* su1 = reinterpret_cast<const uint16_t*>(suh1.data_ptr());
    const uint16_t* sv1 = reinterpret_cast<const uint16_t*>(svh1.data_ptr());
    __nv_bfloat16* op1 = reinterpret_cast<__nv_bfloat16*>(out1.data_ptr());
    const uint16_t* tp2 = reinterpret_cast<const uint16_t*>(trellis2.data_ptr());
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(suh2.data_ptr());
    const uint16_t* sv2 = reinterpret_cast<const uint16_t*>(svh2.data_ptr());
    __nv_bfloat16* op2 = reinterpret_cast<__nv_bfloat16*>(out2.data_ptr());

    TORCH_CHECK(((reinterpret_cast<uintptr_t>(tp1) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(tp2) & 15u) == 0u),
                "exl3_gemv_k6_fused1_dual_sm120: trellis must be 16-byte aligned");
    float* pp = partials.data_ptr<float>();
    uint32_t* acp = nullptr;
    if (k_splits > 1) {
        TORCH_CHECK(partials.numel() >= (int64_t)k_splits * T * (M1 + M2),
                    "exl3_gemv_k6_fused1_dual_sm120: partials buffer too small");
        TORCH_CHECK(arrival_cnt.is_cuda() && arrival_cnt.is_contiguous() &&
                    arrival_cnt.numel() >= (int64_t)MB_tot * 32,
                    "exl3_gemv_k6_fused1_dual_sm120: arrival_cnt must have >= (MB1+MB2)*32 u32 elements");
        acp = reinterpret_cast<uint32_t*>(arrival_cnt.data_ptr());
    }

    dim3 grid(MB_tot, k_splits);
    if (l2_evict_first) {
        k_exl3_gemv_k6_fused1_dual<true><<<grid, 256, 0, stream>>>(
            xp, tp1, su1, sv1, op1, (int)orig_m1, out1.stride(0), MB1,
            tp2, su2, sv2, op2, (int)orig_m2, out2.stride(0),
            pp, acp, T, nblk, blk_per, k_splits, x.stride(0));
    } else {
        k_exl3_gemv_k6_fused1_dual<false><<<grid, 256, 0, stream>>>(
            xp, tp1, su1, sv1, op1, (int)orig_m1, out1.stride(0), MB1,
            tp2, su2, sv2, op2, (int)orig_m2, out2.stride(0),
            pp, acp, T, nblk, blk_per, k_splits, x.stride(0));
    }
    g_fused1_dual_launches.fetch_add(1, std::memory_order_relaxed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t pick_k_splits_fused1_host(int64_t M, int64_t K, int64_t partials_cap, int64_t sms = 148) {
    return static_cast<int64_t>(k31_exl3::pick_k_splits_fused1((int)M, (int)K, partials_cap, (int)sms));
}

torch::Tensor exl3_k6_3word_decode_host_ref(torch::Tensor tiles_u16) {
    // Pure C++ CPU verifier for exact 24+8 lane SMEM slot packing + 3-word SHF.R.U64 codeword extraction!
    // Accepts CPU int16/uint16 tensor of shape [96] (1 tile) or [N, 96] (N tiles; consecutive pairs simulate
    // exact 24+8 lane 512B w_ring slot). Returns int32 [32, 8] (or [N, 32, 8]) of extracted 16-bit codewords.
    TORCH_CHECK(tiles_u16.is_cpu() && tiles_u16.is_contiguous(), "tiles_u16 must be contiguous CPU tensor");
    TORCH_CHECK(tiles_u16.scalar_type() == torch::kInt16 || tiles_u16.scalar_type() == torch::kUInt16,
                "tiles_u16 must be int16 or uint16");
    const bool was_1d = (tiles_u16.dim() == 1);
    TORCH_CHECK(was_1d || tiles_u16.dim() == 2, "tiles_u16 must be 1D [96] or 2D [N, 96]");
    TORCH_CHECK(tiles_u16.size(-1) == 96, "tiles_u16 last dim must be 96 u16 (192 bytes / K=6 tile)");
    const int64_t N = was_1d ? 1 : tiles_u16.size(0);
    auto out = torch::empty({N, 32, 8}, torch::TensorOptions().dtype(torch::kInt32));
    const uint8_t* raw_bytes = reinterpret_cast<const uint8_t*>(tiles_u16.data_ptr());
    int32_t* out_p = out.data_ptr<int32_t>();

    for (int64_t t = 0; t < N; t += 2) {
        // Simulate exact 32-lane 24+8 cp.async.cg 16B copy into 128-uint32 (512B) SMEM slot!
        uint32_t slot[128];
        for (int i = 0; i < 128; ++i) slot[i] = 0xA5A5A5A5u;  // sentinel proves lane=31 never depends on word 48!
        const bool has_pair = (t + 1 < N);
        uint8_t pair_buf[384];
        std::memcpy(pair_buf, raw_bytes + t * 192, 192);
        if (has_pair) {
            std::memcpy(pair_buf + 192, raw_bytes + (t + 1) * 192, 192);
        } else {
            std::memset(pair_buf + 192, 0xA5, 192);
        }
        uint8_t* slot_b = reinterpret_cast<uint8_t*>(slot);
        for (int ln = 0; ln < 32; ++ln) {
            const int ld_lane = (ln < 24) ? ln : (ln - 8);
            std::memcpy(slot_b + ln * 16, pair_buf + ld_lane * 16, 16);
        }

        const int sub_cnt = has_pair ? 2 : 1;
        for (int sub = 0; sub < sub_cnt; ++sub) {
            const uint32_t* s_tile = slot + sub * 48;
            int32_t* dst = out_p + (t + sub) * 32 * 8;
            for (int lane = 0; lane < 32; ++lane) {
                int i0, i1;
                uint32_t s_hi;
                k31_exl3::exl3_k6_3word_params(lane, i0, i1, s_hi);
                uint32_t cw[8];
                k31_exl3::exl3_k6_3word_extract_cw(s_tile[i0], s_tile[i1], s_tile[i1 + 1], s_hi, cw);
                for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = static_cast<int32_t>(cw[j]);
            }
        }
    }
    return was_1d ? out.squeeze(0) : out;
}

int exl3_fused1_set_ks(int ks) {
    int v = (ks > 0) ? ks : 0;
    k31_exl3::g_fused1_ks_override.store(v, std::memory_order_release);
    return v;
}

bool exl3_fused1_set_keep_sass(bool keep) {
    k31_exl3::g_fused1_keep_sass.store(keep ? 1 : 0, std::memory_order_release);
    return keep;
}

py::dict exl3_fused1_info() {
    py::dict d;
    d["ks_override"] = k31_exl3::fused1_get_ks_override();
    d["keep_sass"] = k31_exl3::fused1_keep_sass_enabled();
    d["launches"] = k31_exl3::g_fused1_launches.load(std::memory_order_relaxed);
    d["dual_launches"] = k31_exl3::g_fused1_dual_launches.load(std::memory_order_relaxed);
    return d;
}

// [vllm-moet] k31 r13 exl3-sass-k6: eager pre-capture warmup & diagnostics
int exl3_sass_k6_warmup(const std::string& cubin_dir) {
    using namespace k31_exl3;
    const int mode = sass_k6_get_mode();
    if (mode <= 0 || cubin_dir.empty()) return 0;

    const auto& drv = sass_drv();
    if (!drv.ok) return 0;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;

    cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cur_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return 0;  // Strictly forbid cuModuleLoadData during CUDA graph capture!
    }

    CUcontext ctx = nullptr;
    if (drv.ctx_get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) {
        if (cudaFree(nullptr) != cudaSuccess) return 0;
        if (drv.ctx_get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) return 0;
    }

    CUdevice cu_dev = 0;
    if (drv.ctx_get_device(&cu_dev) != CUDA_SUCCESS) return 0;
    int cc_major = 0, cc_minor = 0;
    if (drv.device_get_attribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev) != CUDA_SUCCESS ||
        drv.device_get_attribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev) != CUDA_SUCCESS) {
        return 0;
    }
    const bool is_sm103 = (cc_major == 10 && cc_minor == 3);

    std::lock_guard<std::mutex> lk(g_sass_k6_mu);
    int n = g_sass_k6_num_ctxs.load(std::memory_order_relaxed);
    int slot_idx = -1;
    for (int c = 0; c < n; ++c) {
        if (g_sass_k6_ctxs[c].ctx.load(std::memory_order_relaxed) == ctx &&
            g_sass_k6_ctxs[c].device.load(std::memory_order_relaxed) == dev) {
            slot_idx = c;
            break;
        }
    }
    if (slot_idx < 0) {
        if (n >= kMaxSassK6Ctxs) return 0;
        slot_idx = n;
        g_sass_k6_ctxs[slot_idx].device.store(dev, std::memory_order_relaxed);
        g_sass_k6_ctxs[slot_idx].ctx.store(ctx, std::memory_order_relaxed);
        g_sass_k6_ctxs[slot_idx].is_sm103.store(is_sm103, std::memory_order_relaxed);
        g_sass_k6_num_ctxs.store(n + 1, std::memory_order_release);
    } else {
        g_sass_k6_ctxs[slot_idx].is_sm103.store(is_sm103, std::memory_order_relaxed);
    }

    if (!is_sm103) return 0;

    SassK6CtxSlot& slot = g_sass_k6_ctxs[slot_idx];
    int loaded = 0;
    std::vector<char> buf;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {
        if (mode == 2 && !kSassK6Shapes[i].is_large) continue;
        if (slot.funcs[i].load(std::memory_order_relaxed) != nullptr) {
            ++loaded;
            continue;
        }
        const std::string path = cubin_dir + "/" + kSassK6Shapes[i].kernel_name + ".cubin";
        if (!read_cubin_file(path, buf)) continue;
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        if (drv.module_load_data(&mod, buf.data()) != CUDA_SUCCESS) continue;
        if (drv.module_get_function(&fn, mod, kSassK6Shapes[i].kernel_name) != CUDA_SUCCESS) continue;
        slot.mods[i] = mod;
        slot.funcs[i].store(fn, std::memory_order_release);
        ++loaded;
    }
    return loaded;
}

int exl3_sass_k6_set_mode(const std::string& mode_str) {
    return k31_exl3::sass_k6_set_mode_impl(mode_str);
}

py::dict exl3_sass_k6_info() {
    using namespace k31_exl3;
    py::dict d;
    const int mode = sass_k6_get_mode();
    d["mode"] = mode;
    d["mode_str"] = std::string(sass_k6_mode_name(mode));
    d["launches"] = g_sass_k6_launches.load(std::memory_order_relaxed);
    const int n = g_sass_k6_num_ctxs.load(std::memory_order_acquire);
    d["tracked_contexts"] = n;
    py::list shapes;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {
        py::dict s;
        s["name"] = std::string(kSassK6Shapes[i].name);
        s["M"] = kSassK6Shapes[i].M;
        s["K"] = kSassK6Shapes[i].K;
        s["k_splits"] = kSassK6Shapes[i].k_splits;
        s["kernel_name"] = std::string(kSassK6Shapes[i].kernel_name);
        s["is_large"] = kSassK6Shapes[i].is_large;
        shapes.append(s);
    }
    d["shapes"] = shapes;
    return d;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_sass_k6_warmup", &exl3_sass_k6_warmup, py::arg("cubin_dir"));
    m.def("exl3_sass_k6_set_mode", &exl3_sass_k6_set_mode, py::arg("mode"));
    m.def("exl3_sass_k6_info", &exl3_sass_k6_info);
    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true,
          py::arg("arrival_cnt") = py::none(),
          py::arg("use_fused1") = false,
          py::arg("scatter_zero") = false);
    m.def("exl3_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_had128_in_sm120", &exl3_had128_in_sm120,
          py::arg("x"), py::arg("suh"), py::arg("xh"), py::arg("inv_scale") = py::none());
    m.def("exl3_unpack_raw_sm120", &exl3_unpack_raw_sm120,
          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);
    m.def("exl3_had128_out_sm120", &exl3_had128_out_sm120,
          py::arg("y_hat"), py::arg("svh"), py::arg("out"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
    m.def("exl3_prefill_sm120", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
    // Backward-compatible aliases (auto-dispatch by trellis.size(-1) -> 64/80/96)
    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true,
          py::arg("arrival_cnt") = py::none(),
          py::arg("use_fused1") = false,
          py::arg("scatter_zero") = false);
    m.def("exl3_k6_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120,
          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);
    m.def("exl3_k6_prefill_sm120", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
    // [vllm-moet] k31 r17 exl3-fused1: dual-weight 1-launch + pure C++ CPU helpers + runtime diagnostics
    m.def("exl3_gemv_k6_fused1_dual_sm120", &exl3_gemv_k6_fused1_dual_sm120,
          py::arg("x"),
          py::arg("trellis1"), py::arg("suh1"), py::arg("svh1"), py::arg("out1"), py::arg("orig_m1"),
          py::arg("trellis2"), py::arg("suh2"), py::arg("svh2"), py::arg("out2"), py::arg("orig_m2"),
          py::arg("partials"), py::arg("arrival_cnt"),
          py::arg("l2_evict_first") = true);
    m.def("pick_k_splits_fused1_host", &pick_k_splits_fused1_host,
          py::arg("M"), py::arg("K"), py::arg("partials_cap"), py::arg("sms") = 148);
    m.def("exl3_k6_3word_decode_host_ref", &exl3_k6_3word_decode_host_ref,
          py::arg("tiles_u16"));
    m.def("exl3_fused1_set_ks", &exl3_fused1_set_ks, py::arg("ks"));
    m.def("exl3_fused1_set_keep_sass", &exl3_fused1_set_keep_sass, py::arg("keep"));
    m.def("exl3_fused1_info", &exl3_fused1_info);
    // Native SM103a (B300) aliases
    m.def("exl3_gemv_sm103", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true,
          py::arg("arrival_cnt") = py::none(),
          py::arg("use_fused1") = false,
          py::arg("scatter_zero") = false);
    m.def("exl3_gemv_k6_fused1_dual_sm103", &exl3_gemv_k6_fused1_dual_sm120,
          py::arg("x"),
          py::arg("trellis1"), py::arg("suh1"), py::arg("svh1"), py::arg("out1"), py::arg("orig_m1"),
          py::arg("trellis2"), py::arg("suh2"), py::arg("svh2"), py::arg("out2"), py::arg("orig_m2"),
          py::arg("partials"), py::arg("arrival_cnt"),
          py::arg("l2_evict_first") = true);
    m.def("exl3_dequant_bf16_sm103", &exl3_dequant_bf16_sm120);
    m.def("exl3_unpack_raw_sm103", &exl3_unpack_raw_sm120,
          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);
    m.def("exl3_prefill_sm103", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
}
