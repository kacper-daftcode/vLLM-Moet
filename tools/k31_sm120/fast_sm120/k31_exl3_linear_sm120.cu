// SM120 Blackwell Mixed-Precision EXL3 (L=16, K in {4, 5, 6}, mul1, H128) Linear Runtime for Kimi-K3.1-Pro + DSpark.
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

    template <bool STREAM = true>
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t* r) const {
#pragma unroll
        for (int g = 0; g < NGRP; ++g) {
            if constexpr (STREAM) {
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
template <int KB, int NG, int MODE>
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
        if (t0 + d < t1) win.template load<true>(tr + (size_t)(t0 + d) * NW, pf[d]);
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
            win.template load<true>(tr + (size_t)(kt + d + PF) * NW, pf[d]);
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
            if (kt + d + PF < t1) win.template load<true>(tr + (size_t)(kt + d + PF) * NW, pf[d]);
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
    const float* __restrict__ partials,  // [k_splits, T, M]
    const uint16_t* __restrict__ svh,    // [M] fp16
    __nv_bfloat16* __restrict__ out,     // [T, out_cols]
    int T, int M, int orig_m, int k_splits,
    int64_t out_stride, int col_offset) {
    const int wg = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int MB = M >> 7;
    if (wg >= T * MB) return;
    const int tok = wg / MB;
    const int bm = wg - tok * MB;
    const int m_base = bm * 128 + lane * 4;

    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    const size_t stride = (size_t)T * M;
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
template <int KB, bool TO_BF16>
__global__ void __launch_bounds__(128)
k_exl3_unpack_raw(
    const uint16_t* __restrict__ trellis,  // [M/16, K/16, 16*KB]
    uint16_t* __restrict__ dst,            // [M, K] fp16 or bf16
    int M, int K) {
    constexpr int NW = Exl3Win<KB>::NW;
    constexpr int RW = Exl3Win<KB>::RW;
    __shared__ __align__(16) uint32_t s_tile[4][16][68];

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
    win.template load<true>(tr_row + (size_t)(bk * 8 + 0) * NW, pf[0]);
    win.template load<true>(tr_row + (size_t)(bk * 8 + 1) * NW, pf[1]);

    const int r0 = gid;
    const int r1 = gid + 8;
#pragma unroll
    for (int subk = 0; subk < 8; ++subk) {
        const int cur = subk & 1;
        uint32_t r[RW];
#pragma unroll
        for (int q = 0; q < RW; ++q) r[q] = pf[cur][q];
        if (subk + 2 < 8) {
            win.template load<true>(tr_row + (size_t)(bk * 8 + subk + 2) * NW, pf[cur]);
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

template <int KB>
static inline void launch_gemv_kb(
    dim3 grid, cudaStream_t stream,
    const uint16_t* tp, const uint32_t* bp, const uint16_t* svp,
    __nv_bfloat16* op, float* pp,
    int T, int M, int orig_m, int Kt16, int k_splits, int per,
    int64_t out_stride, int col_offset, int64_t mode) {
    if (T <= 8) {
        if (mode == 0) {
            k_exl3_gemv<KB, 1, 0><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        } else {
            k_exl3_gemv<KB, 1, 1><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        }
    } else {
        if (mode == 0) {
            k_exl3_gemv<KB, 2, 0><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        } else {
            k_exl3_gemv<KB, 2, 1><<<grid, 256, 0, stream>>>(
                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);
        }
    }
}

template <bool TO_BF16>
static inline void launch_unpack_raw_kb(
    int64_t tile_u16, dim3 grid, cudaStream_t stream,
    const uint16_t* trp, uint16_t* dst, int M, int K) {
    if (tile_u16 == 96) {
        k_exl3_unpack_raw<6, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    } else if (tile_u16 == 80) {
        k_exl3_unpack_raw<5, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    } else {
        k_exl3_unpack_raw<4, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);
    }
}

}  // namespace k31_exl3

// ---- PyBind11 entry points -------------------------------------------------------------------------------------

static int pick_k_splits(int M, int K, int T) {
    const int MB = M >> 7;
    const int Kt16 = K >> 4;
    int target = (T <= 4) ? 564 : 376;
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
    int64_t col_offset) {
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

    k_exl3_bfrag_bf16<<<(tot_warps + 3) / 4, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint16_t*>(suh.data_ptr()),
        reinterpret_cast<uint32_t*>(bfrag.data_ptr()),
        T, K, x.stride(0), Npad);

    const int k_splits = pick_k_splits(M, K, T);
    const int per = (Kt16 + k_splits - 1) / k_splits;
    dim3 grid(MB, k_splits);

    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(bfrag.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* pp = partials.data_ptr<float>();

    if (tile_u16 == 96) {
        launch_gemv_kb<6>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
    } else if (tile_u16 == 80) {
        launch_gemv_kb<5>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
    } else {
        launch_gemv_kb<4>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
    }

    if (k_splits > 1) {
        const int r_warps = T * MB;
        if (mode == 0) {
            k_exl3_reduce_had128<0><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset);
        } else {
            k_exl3_reduce_had128<1><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset);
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
    torch::Tensor dst) {      // [M, K] fp16 or bf16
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
    if (to_bf16) {
        launch_unpack_raw_kb<true>(tile_u16, grid, stream, trp, dp, M, K);
    } else {
        launch_unpack_raw_kb<false>(tile_u16, grid, stream, trp, dp, M, K);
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
        launch_unpack_raw_kb<false>(tile_u16, g_up, stream, trp, wrp, M, K);
    } else {
        launch_unpack_raw_kb<true>(tile_u16, g_up, stream, trp, wrp, M, K);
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_gemv_sm120", &exl3_gemv_sm120);
    m.def("exl3_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_had128_in_sm120", &exl3_had128_in_sm120,
          py::arg("x"), py::arg("suh"), py::arg("xh"), py::arg("inv_scale") = py::none());
    m.def("exl3_unpack_raw_sm120", &exl3_unpack_raw_sm120);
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
    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120);
    m.def("exl3_k6_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120);
    m.def("exl3_k6_prefill_sm120", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
}
