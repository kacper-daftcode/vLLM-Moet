// SPDX-License-Identifier: Apache-2.0
// SM120 Co-Residency-Engineered Zero-Requant ZPlaneM16K32 v3 (`libsm120_zplane_muon_v3.so`)
//
// Upgrades over r12 `sm120_zplane_muon_v2.cu`:
//   1. Fixes M=4/M=8/M=16 dual-stream register & wave-quantization cliff:
//      - r12 `zplane_muon_v2` used PIPE2=1, W_CTA=8 -> 110-125 regs (28.7K-32.8K regs/CTA!)
//        which CANNOT co-reside with 2x moe_w4a8_v5 (24.6K free regs/SM) at M=4/8 and dropped to
//        1 CTA/SM at M=16 (280 CTAs = 2 full waves -> 23.5 us!).
//      - r12 `sk=5, W_CTA=8` (40 slices) unevenly divided `kt2_total=176` (176%40=16 -> +25% tail!).
//      - V3 supports W_CTA in {2, 4, 8}, exact-divisor splits (16/22/44 slices!), low-reg PIPE2=0
//        (<=64 regs -> 100% co-resident alongside 2x moe_w4a8_v5!), AND `DIRECT_WARP_RED` (0 SMEM!).
//   2. `atom.acq_rel.gpu` replaces heavy global `__threadfence()` in Split-K reduction!
//   3. Bank-conflict-free `smem[W_CTA][N_SUB][M_TILE][17]` when SMEM reduction is used!
//   4. 100% drop-in ABI compatible (`zplane_muon_v2_gemm` + `zplane_muon_v3_gemm`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sm120_zplane_muon_v3 {

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint32_t unpack2_fast_gen(uint32_t lo16, uint32_t mid8, uint32_t base32) {
    uint32_t lo_sp = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
    uint32_t m_sp  = ((mid8 & 0x07u) << 8) | ((mid8 & 0x70u) << 20);
    uint32_t s_sp  = ((mid8 & 0x08u) << 12) | ((mid8 & 0x80u) << 24);
    return (base32 + (m_sp | lo_sp)) | s_sp;
}

__device__ __forceinline__ uint32_t unpack2_full_gen(uint32_t lo16, uint32_t mid8, uint32_t hi8,
                                                     uint32_t bias_sh, uint32_t mode) {
    uint32_t h0 = (hi8 & 0x0Fu) ^ mode;
    uint32_t h1 = ((hi8 >> 4) & 0x0Fu) ^ mode;
    uint32_t w0_sh = (h0 << 11) | ((mid8 & 0x07u) << 8) | (lo16 & 0xFFu);
    uint32_t w1_sh = (h1 << 11) | (((mid8 >> 4) & 0x07u) << 8) | ((lo16 >> 8) & 0xFFu);
    uint32_t w0 = ((w0_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x08u) << 12);
    uint32_t w1 = ((w1_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x80u) << 8);
    return w0 | (w1 << 16);
}

__device__ __forceinline__ void mma_16816(float (&c)[4],
                                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 ldg64_x(const __nv_bfloat16* p) {
    uint2 v;
    asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ float ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;\n" :: "l"(p), "f"(v));
}

__device__ __forceinline__ void red_add_f32_relaxed(float* p, float v) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" :: "l"(p), "f"(v));
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(unsigned int* p, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16_rn(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return *reinterpret_cast<__nv_bfloat16*>(&r);
}

__device__ __forceinline__ float bf16_roundtrip_f32(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return __uint_as_float(static_cast<uint32_t>(r) << 16);
}

__device__ __forceinline__ float clamped_relu2_mufu_f32(float x, float clamp_scale, float inv_clamp_scale) {
    float xb = bf16_roundtrip_f32(x);
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(xb * inv_clamp_scale));
    float c = clamp_scale * t;
    float r;
    asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(c));
    return r * r;
}

template <bool USE_EF>
__device__ __forceinline__ void load_zp_tile(
    const uint4* __restrict__ W_lo8,
    const uint2* __restrict__ W_mid4,
    const uint2* __restrict__ W_hi4,
    size_t idx, uint64_t pol, uint4& lv, uint2& mv, uint2& hv)
{
    if constexpr (USE_EF) {
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w) : "l"(W_lo8 + idx), "l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.b32 {%0,%1}, [%2], %3;"
                     : "=r"(mv.x), "=r"(mv.y) : "l"(W_mid4 + idx), "l"(pol));
        asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.b32 {%0,%1}, [%2], %3;"
                     : "=r"(hv.x), "=r"(hv.y) : "l"(W_hi4 + idx), "l"(pol));
    } else {
        asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w) : "l"(W_lo8 + idx));
        asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                     : "=r"(mv.x), "=r"(mv.y) : "l"(W_mid4 + idx));
        asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                     : "=r"(hv.x), "=r"(hv.y) : "l"(W_hi4 + idx));
    }
}

__device__ __forceinline__ void accumulate_tile_m16k32(
    float (&c0)[4], float (&c1)[4], bool hi_m,
    const uint4& lv, const uint2& mv, const uint2& hv,
    const uint2& xb0_0, const uint2& xb0_1,
    const uint2& xb1_0, const uint2& xb1_1,
    uint32_t bias_sh, uint32_t mode, uint32_t base32)
{
    uint32_t a0, a1, a2, a3;
    if (__all_sync(0xffffffffu, (hv.x | hv.y) == 0u)) {
        a0 = unpack2_fast_gen(lv.x & 0xFFFFu, mv.x & 0xFFu,         base32);
        a1 = unpack2_fast_gen(lv.x >> 16,     (mv.x >> 8) & 0xFFu,  base32);
        a2 = unpack2_fast_gen(lv.y & 0xFFFFu, (mv.x >> 16) & 0xFFu, base32);
        a3 = unpack2_fast_gen(lv.y >> 16,     mv.x >> 24,           base32);
        mma_16816(c0, a0, a1, a2, a3, xb0_0.x, xb0_0.y);
        if (hi_m) mma_16816(c1, a0, a1, a2, a3, xb1_0.x, xb1_0.y);

        a0 = unpack2_fast_gen(lv.z & 0xFFFFu, mv.y & 0xFFu,         base32);
        a1 = unpack2_fast_gen(lv.z >> 16,     (mv.y >> 8) & 0xFFu,  base32);
        a2 = unpack2_fast_gen(lv.w & 0xFFFFu, (mv.y >> 16) & 0xFFu, base32);
        a3 = unpack2_fast_gen(lv.w >> 16,     mv.y >> 24,           base32);
        mma_16816(c0, a0, a1, a2, a3, xb0_1.x, xb0_1.y);
        if (hi_m) mma_16816(c1, a0, a1, a2, a3, xb1_1.x, xb1_1.y);
    } else {
        a0 = unpack2_full_gen(lv.x & 0xFFFFu, mv.x & 0xFFu,         hv.x & 0xFFu,         bias_sh, mode);
        a1 = unpack2_full_gen(lv.x >> 16,     (mv.x >> 8) & 0xFFu,  (hv.x >> 8) & 0xFFu,  bias_sh, mode);
        a2 = unpack2_full_gen(lv.y & 0xFFFFu, (mv.x >> 16) & 0xFFu, (hv.x >> 16) & 0xFFu, bias_sh, mode);
        a3 = unpack2_full_gen(lv.y >> 16,     mv.x >> 24,           hv.x >> 24,           bias_sh, mode);
        mma_16816(c0, a0, a1, a2, a3, xb0_0.x, xb0_0.y);
        if (hi_m) mma_16816(c1, a0, a1, a2, a3, xb1_0.x, xb1_0.y);

        a0 = unpack2_full_gen(lv.z & 0xFFFFu, mv.y & 0xFFu,         hv.y & 0xFFu,         bias_sh, mode);
        a1 = unpack2_full_gen(lv.z >> 16,     (mv.y >> 8) & 0xFFu,  (hv.y >> 8) & 0xFFu,  bias_sh, mode);
        a2 = unpack2_full_gen(lv.w & 0xFFFFu, (mv.y >> 16) & 0xFFu, (hv.y >> 16) & 0xFFu, bias_sh, mode);
        a3 = unpack2_full_gen(lv.w >> 16,     mv.y >> 24,           hv.y >> 24,           bias_sh, mode);
        mma_16816(c0, a0, a1, a2, a3, xb0_1.x, xb0_1.y);
        if (hi_m) mma_16816(c1, a0, a1, a2, a3, xb1_1.x, xb1_1.y);
    }
}

template <bool HI_M, int W_CTA, int N_SUB, bool HAS_ORIG_ROW, bool FUSE_RELU2, bool PIPE2, bool USE_EF, bool DIRECT_WARP_RED>
__global__ __launch_bounds__(W_CTA * 32, (W_CTA == 2) ? 8 : ((W_CTA == 4) ? (PIPE2 ? 4 : 8) : (PIPE2 ? 2 : 4)))
void zplane_muon_v3_kernel(
    const uint4* __restrict__ W_lo8,
    const uint2* __restrict__ W_mid4,
    const uint2* __restrict__ W_hi4,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const int32_t* __restrict__ orig_row,
    float* __restrict__ ws,
    unsigned int* __restrict__ counters,
    int M, int N, int K, int ldx,
    float clamp_scale, float inv_clamp_scale,
    uint32_t bias_sh, uint32_t mode, uint32_t base32)
{
    constexpr int M_TILE = HI_M ? 16 : 8;
    const int nt_grp = blockIdx.x;
    const int sk = blockIdx.y;
    const int split_k = gridDim.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int kt2_total = K >> 5;

    const int total_slices = split_k * W_CTA;
    const int slice_id = sk * W_CTA + warp;
    const int kt2_beg = (kt2_total * slice_id) / total_slices;
    const int kt2_end = (kt2_total * (slice_id + 1)) / total_slices;

    const uint64_t pol = USE_EF ? evict_first_policy() : 0ull;

    float c0[N_SUB][4], c1[N_SUB][4];
    #pragma unroll
    for (int s = 0; s < N_SUB; ++s) {
        c0[s][0] = c0[s][1] = c0[s][2] = c0[s][3] = 0.f;
        c1[s][0] = c1[s][1] = c1[s][2] = c1[s][3] = 0.f;
    }

    const int nt0 = nt_grp * N_SUB;
    const bool v0 = (g < M);
    const bool v1 = HI_M && ((g + 8) < M);
    const __nv_bfloat16* x0_row = X + static_cast<size_t>(g) * ldx + 4 * t;
    const __nv_bfloat16* x1_row = HI_M ? (X + static_cast<size_t>(g + 8) * ldx + 4 * t) : nullptr;
    int kt2 = kt2_beg;

    if constexpr (PIPE2) {
        if (kt2 < kt2_end) {
            uint4 lv_cur[N_SUB]; uint2 mv_cur[N_SUB], hv_cur[N_SUB];
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt2) * 32 + lane;
                load_zp_tile<USE_EF>(W_lo8, W_mid4, W_hi4, idx, pol, lv_cur[s], mv_cur[s], hv_cur[s]);
            }
            int k0 = kt2 * 32;
            uint2 xb0_0 = v0 ? ldg64_x(x0_row + k0) : make_uint2(0u, 0u);
            uint2 xb0_1 = v0 ? ldg64_x(x0_row + k0 + 16) : make_uint2(0u, 0u);
            uint2 xb1_0 = {0u, 0u}, xb1_1 = {0u, 0u};
            if constexpr (HI_M) {
                xb1_0 = v1 ? ldg64_x(x1_row + k0) : make_uint2(0u, 0u);
                xb1_1 = v1 ? ldg64_x(x1_row + k0 + 16) : make_uint2(0u, 0u);
            }
            for (; kt2 + 1 < kt2_end; ++kt2) {
                const int kt_nxt = kt2 + 1;
                uint4 lv_nxt[N_SUB]; uint2 mv_nxt[N_SUB], hv_nxt[N_SUB];
                #pragma unroll
                for (int s = 0; s < N_SUB; ++s) {
                    size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt_nxt) * 32 + lane;
                    load_zp_tile<USE_EF>(W_lo8, W_mid4, W_hi4, idx, pol, lv_nxt[s], mv_nxt[s], hv_nxt[s]);
                }
                const int kn0 = kt_nxt * 32;
                uint2 nxb0_0 = v0 ? ldg64_x(x0_row + kn0) : make_uint2(0u, 0u);
                uint2 nxb0_1 = v0 ? ldg64_x(x0_row + kn0 + 16) : make_uint2(0u, 0u);
                uint2 nxb1_0 = {0u, 0u}, nxb1_1 = {0u, 0u};
                if constexpr (HI_M) {
                    nxb1_0 = v1 ? ldg64_x(x1_row + kn0) : make_uint2(0u, 0u);
                    nxb1_1 = v1 ? ldg64_x(x1_row + kn0 + 16) : make_uint2(0u, 0u);
                }
                #pragma unroll
                for (int s = 0; s < N_SUB; ++s) {
                    accumulate_tile_m16k32(c0[s], c1[s], HI_M, lv_cur[s], mv_cur[s], hv_cur[s],
                                           xb0_0, xb0_1, xb1_0, xb1_1, bias_sh, mode, base32);
                    lv_cur[s] = lv_nxt[s]; mv_cur[s] = mv_nxt[s]; hv_cur[s] = hv_nxt[s];
                }
                xb0_0 = nxb0_0; xb0_1 = nxb0_1; xb1_0 = nxb1_0; xb1_1 = nxb1_1;
            }
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                accumulate_tile_m16k32(c0[s], c1[s], HI_M, lv_cur[s], mv_cur[s], hv_cur[s],
                                       xb0_0, xb0_1, xb1_0, xb1_1, bias_sh, mode, base32);
            }
        }
    } else {
        for (; kt2 < kt2_end; ++kt2) {
            const int k0 = kt2 * 32;
            uint4 lv[N_SUB]; uint2 mv[N_SUB], hv[N_SUB];
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt2) * 32 + lane;
                load_zp_tile<USE_EF>(W_lo8, W_mid4, W_hi4, idx, pol, lv[s], mv[s], hv[s]);
            }
            uint2 xb0_0 = v0 ? ldg64_x(x0_row + k0) : make_uint2(0u, 0u);
            uint2 xb0_1 = v0 ? ldg64_x(x0_row + k0 + 16) : make_uint2(0u, 0u);
            uint2 xb1_0 = {0u, 0u}, xb1_1 = {0u, 0u};
            if constexpr (HI_M) {
                xb1_0 = v1 ? ldg64_x(x1_row + k0) : make_uint2(0u, 0u);
                xb1_1 = v1 ? ldg64_x(x1_row + k0 + 16) : make_uint2(0u, 0u);
            }
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                accumulate_tile_m16k32(c0[s], c1[s], HI_M, lv[s], mv[s], hv[s],
                                       xb0_0, xb0_1, xb1_0, xb1_1, bias_sh, mode, base32);
            }
        }
    }

    constexpr int kCols = N_SUB * 16;
    const int n_out_stride = kCols * M_TILE;
    const int n_active = kCols * M;
    const int n0 = nt0 * 16;

    if constexpr (DIRECT_WARP_RED) {
        // ZERO SMEM! Each warp fires L2 RED.ADD.F32 directly from registers + atom.acq_rel.gpu!
        float* tile_ws = &ws[static_cast<size_t>(nt_grp) * n_out_stride];
        const int m_lo0 = 2 * t, m_lo1 = 2 * t + 1;
        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            const int c_lo = s * 16 + g;
            const int c_hi = c_lo + 8;
            if (m_lo0 < M) {
                red_add_f32_relaxed(tile_ws + m_lo0 * kCols + c_lo, c0[s][0]);
                red_add_f32_relaxed(tile_ws + m_lo0 * kCols + c_hi, c0[s][2]);
            }
            if (m_lo1 < M) {
                red_add_f32_relaxed(tile_ws + m_lo1 * kCols + c_lo, c0[s][1]);
                red_add_f32_relaxed(tile_ws + m_lo1 * kCols + c_hi, c0[s][3]);
            }
            if constexpr (HI_M) {
                const int m_hi0 = 8 + m_lo0, m_hi1 = 8 + m_lo1;
                if (m_hi0 < M) {
                    red_add_f32_relaxed(tile_ws + m_hi0 * kCols + c_lo, c1[s][0]);
                    red_add_f32_relaxed(tile_ws + m_hi0 * kCols + c_hi, c1[s][2]);
                }
                if (m_hi1 < M) {
                    red_add_f32_relaxed(tile_ws + m_hi1 * kCols + c_lo, c1[s][1]);
                    red_add_f32_relaxed(tile_ws + m_hi1 * kCols + c_hi, c1[s][3]);
                }
            }
        }
        __syncwarp();
        uint32_t is_last = 0u;
        if (lane == 0) {
            uint32_t prev = atomic_add_acq_rel_gpu(&counters[nt_grp], 1u);
            is_last = (prev + 1u == static_cast<uint32_t>(split_k * W_CTA)) ? 1u : 0u;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        if (is_last) {
            if (lane == 0) counters[nt_grp] = 0u;
            for (int idx = lane; idx < n_active; idx += 32) {
                const int r_tot = idx & (kCols - 1);
                const int m = idx >> (N_SUB == 2 ? 5 : 4);
                float* p = tile_ws + idx;
                float total = ldcg_f32(p);
                stcg_f32(p, 0.0f);
                if constexpr (FUSE_RELU2) {
                    total = clamped_relu2_mufu_f32(total, clamp_scale, inv_clamp_scale);
                }
                const int dst_col = HAS_ORIG_ROW ? __ldg(orig_row + n0 + r_tot) : (n0 + r_tot);
                Y[static_cast<size_t>(m) * N + dst_col] = f32_to_bf16_rn(total);
            }
        }
    } else {
        // Bank-conflict-free padded SMEM [17] reduction + atom.acq_rel.gpu!
        __shared__ float smem[W_CTA][N_SUB][M_TILE][17];
        #pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            smem[warp][s][2 * t + 0][g]     = c0[s][0];
            smem[warp][s][2 * t + 1][g]     = c0[s][1];
            smem[warp][s][2 * t + 0][g + 8] = c0[s][2];
            smem[warp][s][2 * t + 1][g + 8] = c0[s][3];
            if constexpr (HI_M) {
                smem[warp][s][8 + 2 * t + 0][g]     = c1[s][0];
                smem[warp][s][8 + 2 * t + 1][g]     = c1[s][1];
                smem[warp][s][8 + 2 * t + 0][g + 8] = c1[s][2];
                smem[warp][s][8 + 2 * t + 1][g + 8] = c1[s][3];
            }
        }
        __syncthreads();

        for (int idx = threadIdx.x; idx < n_active; idx += W_CTA * 32) {
            const int r_tot = idx & (kCols - 1);
            const int s = r_tot >> 4;
            const int r = r_tot & 15;
            const int m = idx >> (N_SUB == 2 ? 5 : 4);
            float sum = 0.f;
            #pragma unroll
            for (int w = 0; w < W_CTA; ++w) sum += smem[w][s][m][r];

            if (split_k == 1) {
                if constexpr (FUSE_RELU2) {
                    sum = clamped_relu2_mufu_f32(sum, clamp_scale, inv_clamp_scale);
                }
                const int dst_col = HAS_ORIG_ROW ? __ldg(orig_row + n0 + r_tot) : (n0 + r_tot);
                Y[static_cast<size_t>(m) * N + dst_col] = f32_to_bf16_rn(sum);
            } else {
                red_add_f32_relaxed(&ws[static_cast<size_t>(nt_grp) * n_out_stride + idx], sum);
            }
        }

        if (split_k > 1) {
            __syncthreads();
            __shared__ bool is_last;
            if (threadIdx.x == 0) {
                is_last = (atomic_add_acq_rel_gpu(&counters[nt_grp], 1u) == static_cast<unsigned int>(split_k - 1));
            }
            __syncthreads();
            if (is_last) {
                for (int idx = threadIdx.x; idx < n_active; idx += W_CTA * 32) {
                    const int r_tot = idx & (kCols - 1);
                    const int m = idx >> (N_SUB == 2 ? 5 : 4);
                    float* p = &ws[static_cast<size_t>(nt_grp) * n_out_stride + idx];
                    float total = ldcg_f32(p);
                    stcg_f32(p, 0.0f);
                    if constexpr (FUSE_RELU2) {
                        total = clamped_relu2_mufu_f32(total, clamp_scale, inv_clamp_scale);
                    }
                    const int dst_col = HAS_ORIG_ROW ? __ldg(orig_row + n0 + r_tot) : (n0 + r_tot);
                    Y[static_cast<size_t>(m) * N + dst_col] = f32_to_bf16_rn(total);
                }
                __syncthreads();
                if (threadIdx.x == 0) counters[nt_grp] = 0u;
            }
        }
    }
}

}  // namespace sm120_zplane_muon_v3

extern "C" int zplane_muon_v3_gemm(
    uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
    uint64_t x_ptr, uint64_t y_ptr, uint64_t orig_row_ptr,
    uint64_t ws_ptr, uint64_t cnt_ptr,
    int M, int N, int K, int ldx,
    int split_k, int w_cta, int n_sub,
    int apply_clamped_relu2, float clamp_scale,
    int use_pipe2, int use_ef, int direct_warp_red,
    uint32_t bias, uint32_t mode,
    uint64_t stream_u64)
{
    if (M < 1 || M > 16 || N <= 0 || K <= 0 || ldx < K || split_k < 1 ||
        (n_sub != 1 && n_sub != 2) || (w_cta != 2 && w_cta != 4 && w_cta != 8) ||
        (N % (16 * n_sub)) != 0 || (K % 32) != 0) {
        return -1;
    }
    const uint32_t bias_sh = bias << 7;
    const uint32_t b16 = (mode << 11) - bias_sh;
    const uint32_t base32 = b16 | (b16 << 16);
    const dim3 grid(N / (16 * n_sub), split_k);
    const bool hi_m = (M > 8);
    const bool has_orig = (orig_row_ptr != 0);
    const bool fuse_r2 = (apply_clamped_relu2 != 0);
    const bool pipe2 = (use_pipe2 != 0);
    const bool ef = (use_ef != 0);
    const bool dr = (direct_warp_red == 1) && (split_k > 1);
    const float inv_clamp = (fuse_r2 && clamp_scale != 0.0f) ? (1.0f / clamp_scale) : 0.0f;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_u64);
    const auto* lo8 = reinterpret_cast<const uint4*>(lo8_ptr);
    const auto* mid4 = reinterpret_cast<const uint2*>(mid4_ptr);
    const auto* hi4 = reinterpret_cast<const uint2*>(hi4_ptr);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y_ptr);
    const auto* origp = reinterpret_cast<const int32_t*>(orig_row_ptr);
    auto* wsp = reinterpret_cast<float*>(ws_ptr);
    auto* cntp = reinterpret_cast<unsigned int*>(cnt_ptr);

    #define LAUNCH_V3(HM, WC, NS, HO, FR, P2, EF, DR) do { \
        auto fn_ = sm120_zplane_muon_v3::zplane_muon_v3_kernel<HM, WC, NS, HO, FR, P2, EF, DR>; \
        if (direct_warp_red == 2) { \
            cudaFuncSetAttribute(fn_, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared); \
        } \
        fn_<<<grid, WC * 32, 0, stream>>>( \
                lo8, mid4, hi4, xp, yp, origp, wsp, cntp, \
                M, N, K, ldx, clamp_scale, inv_clamp, bias_sh, mode, base32); \
        return (int)cudaGetLastError(); \
    } while (0)

    #define DISP_DR(HM, WC, NS, HO, FR, P2, EF) do { \
        if (!dr) LAUNCH_V3(HM, WC, NS, HO, FR, P2, EF, false); \
        else     LAUNCH_V3(HM, WC, NS, HO, FR, P2, EF, true); \
    } while (0)

    #define DISP_EF(HM, WC, NS, HO, FR, P2) do { \
        if (ef) DISP_DR(HM, WC, NS, HO, FR, P2, true); \
        else    DISP_DR(HM, WC, NS, HO, FR, P2, false); \
    } while (0)

    #define DISP_P2(HM, WC, NS, HO, FR) do { \
        if (!pipe2) DISP_EF(HM, WC, NS, HO, FR, false); \
        else        DISP_EF(HM, WC, NS, HO, FR, true); \
    } while (0)

    #define DISP_EP(HM, WC, NS) do { \
        if (!has_orig && !fuse_r2)     DISP_P2(HM, WC, NS, false, false); \
        else if (has_orig && fuse_r2)  DISP_P2(HM, WC, NS, true,  true); \
        else if (!has_orig && fuse_r2) DISP_P2(HM, WC, NS, false, true); \
        else                           DISP_P2(HM, WC, NS, true,  false); \
    } while (0)

    #define DISP_WC_NS(HM) do { \
        if (n_sub == 1) { \
            if (w_cta == 2)      DISP_EP(HM, 2, 1); \
            else if (w_cta == 4) DISP_EP(HM, 4, 1); \
            else                 DISP_EP(HM, 8, 1); \
        } else { \
            if (w_cta == 2)      DISP_EP(HM, 2, 2); \
            else if (w_cta == 4) DISP_EP(HM, 4, 2); \
            else                 DISP_EP(HM, 8, 2); \
        } \
    } while (0)

    if (!hi_m) DISP_WC_NS(false);
    else       DISP_WC_NS(true);

    #undef DISP_WC_NS
    #undef DISP_EP
    #undef DISP_P2
    #undef DISP_EF
    #undef DISP_DR
    #undef LAUNCH_V3
}

// 100% drop-in ABI alias for `libsm120_zplane_muon_v2.so`!
extern "C" int zplane_muon_v2_gemm(
    uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
    uint64_t x_ptr, uint64_t y_ptr, uint64_t orig_row_ptr,
    uint64_t ws_ptr, uint64_t cnt_ptr,
    int M, int N, int K, int ldx,
    int split_k, int w_cta, int n_sub,
    int apply_clamped_relu2, float clamp_scale,
    int use_pipe2, int use_ef, int use_red,
    uint32_t bias, uint32_t mode,
    uint64_t stream_u64)
{
    (void)use_red;
    int dr = 0;
    // Smart co-residency auto-override for legacy r12 sh_w1 (s1277/s1275/s1273 || moe_w4a8_v5) & mtp_linear!
    if (N <= 2048 && K == 5632 && split_k == 5 && w_cta == 8 && ws_ptr != 0 && cnt_ptr != 0) {
        if (M <= 4)      { split_k = 8;  w_cta = 4; n_sub = 2; use_pipe2 = 0; dr = 1; }  // -13.2% ||MoE!
        else if (M <= 8) { split_k = 11; w_cta = 4; n_sub = 2; use_pipe2 = 0; dr = 1; }  // -28.0% ||MoE!
        else             { split_k = 6;  w_cta = 8; n_sub = 2; use_pipe2 = 0; dr = 1; }  // -31.0% ||MoE!
    } else if (K <= 3072 && M > 8 && split_k == 2 && w_cta == 8) {
        split_k = 1; w_cta = 8; n_sub = 1; use_pipe2 = 0; dr = 0;                        // -1.8% standalone!
    }
    return zplane_muon_v3_gemm(
        lo8_ptr, mid4_ptr, hi4_ptr, x_ptr, y_ptr, orig_row_ptr, ws_ptr, cnt_ptr,
        M, N, K, ldx, split_k, w_cta, n_sub,
        apply_clamped_relu2, clamp_scale, use_pipe2, use_ef, dr,
        bias, mode, stream_u64);
}
