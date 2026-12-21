// SPDX-License-Identifier: Apache-2.0
// SM120 Zero-Requant ZPlaneM16K32 for Muon BF16 Outliers (`libsm120_zplane_muon.so`)
//
// Features:
//   - Binary-compatible `m16k32` 12+4 Zero-Plane weight packing (Blackwell L2-ROP COMP_GENERIC=1)
//   - In-epilogue `orig_row[r]` scatter un-permute (`Y[m * N + orig_row[r]]`) so offline
//     outlier-sorted `w1` rows produce original-order outputs with ZERO changes to EXL3 `w2`!
//     Supports `orig_row == nullptr` for non-permuted layers (`mtp_linear`).
//   - Optional fused in-register `ClampedReLU2(x, clamp_scale=16.0)` matching vLLM's
//     `_clamped_relu2_kernel` (`relu(scale * tanh(x / scale))^2 -> bf16`) with exact NaN propagation.
//   - Optional 2-stage software pipelining (`PIPE2`) overlapping `kt2+1` loads with `kt2` HMMA.
//   - Optional Programmatic Dependent Launch (`PDL`, `griddepcontrol.wait / launch_dependents`).
//
// Build:
//   nvcc -O3 -std=c++20 -arch=sm_120a -shared -Xcompiler -fPIC \
//        sm120_zplane_muon.cu -o libsm120_zplane_muon.so

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace sm120_zplane_muon {

// -----------------------------------------------------------------------------
// Bit-exact BF16 12+4 unpack helpers (bias in 0..15, mode in 1..15)
// -----------------------------------------------------------------------------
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
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ float ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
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

// Exact match to vLLM `_clamped_relu2_kernel`:
//   x_bf = bf16(sum) -> f32
//   clamped = clamp_scale * tanh(x_bf * inv_clamp_scale)
//   relu = max(0.0f, clamped) with NaN propagation
//   out = relu * relu
// Uses exact libdevice `tanhf` (matching Triton `tldevice.tanh` bit-for-bit across all 65,536 BF16 values!).
__device__ __forceinline__ float clamped_relu2_exact_f32(float x, float clamp_scale, float inv_clamp_scale) {
    float xb = bf16_roundtrip_f32(x);
    if (xb <= 0.0f) return 0.0f;  // NaN evaluates false -> falls through & propagates NaN
    float t = tanhf(xb * inv_clamp_scale);
    float c = clamp_scale * t;
    return c * c;
}

__device__ __forceinline__ void load_zp_tile(
    const uint4* __restrict__ W_lo8,
    const uint2* __restrict__ W_mid4,
    const uint2* __restrict__ W_hi4,
    size_t idx, uint4& lv, uint2& mv, uint2& hv)
{
    asm volatile("ld.global.ca.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(lv.x), "=r"(lv.y), "=r"(lv.z), "=r"(lv.w) : "l"(W_lo8 + idx));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                 : "=r"(mv.x), "=r"(mv.y) : "l"(W_mid4 + idx));
    asm volatile("ld.global.ca.L2::256B.v2.b32 {%0,%1}, [%2];"
                 : "=r"(hv.x), "=r"(hv.y) : "l"(W_hi4 + idx));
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

// -----------------------------------------------------------------------------
// Un-DCE'd Cold-L2 flush kernel (256-bit .v8.b32)
// -----------------------------------------------------------------------------
__global__ void flush_l2_kernel(const uint4* __restrict__ p, size_t n_u4, uint64_t* __restrict__ out) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t a = 0;
    for (size_t i = tid; i < (n_u4 >> 1); i += st) {
        uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
        asm volatile(
            "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
            : "l"(reinterpret_cast<const char*>(p) + (i << 5)));
        a ^= static_cast<uint64_t>(r0 ^ r1 ^ r2 ^ r3) ^ (static_cast<uint64_t>(r4 ^ r5 ^ r6 ^ r7) << 32);
    }
    for (int off = 16; off > 0; off >>= 1) {
        a ^= __shfl_down_sync(0xffffffffu, a, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(reinterpret_cast<unsigned long long*>(&out[blockIdx.x & 255]),
                  static_cast<unsigned long long>(a));
    }
}

// -----------------------------------------------------------------------------
// m16k32 Packer (identical binary layout to sm120_zplane `pack_m16k32_zplane_kernel`)
// -----------------------------------------------------------------------------
__global__ void pack_m16k32_zplane_kernel(
    const uint16_t* __restrict__ W,
    uint4* __restrict__ W_lo8,
    uint2* __restrict__ W_mid4,
    uint2* __restrict__ W_hi4,
    int N, int K, uint32_t bias_sh, uint32_t mode,
    unsigned long long* __restrict__ zero_lines128_out)
{
    int kt2_total = K >> 5;
    int total_tiles = (N >> 4) * kt2_total;
    int lane = threadIdx.x & 31;
    int warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int total_warps = gridDim.x * (blockDim.x >> 5);
    int g = lane >> 2, t = lane & 3;
    unsigned long long local_z128 = 0;

    for (int tile = warp_id; tile < total_tiles; tile += total_warps) {
        int nt = tile / kt2_total;
        int kt2 = tile % kt2_total;
        int n0 = nt * 16;
        int k0 = kt2 * 32;

        uint32_t lx[4] = {}, mv[2] = {}, hv[2] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint16_t* r0 = W + static_cast<size_t>(n0 + g) * K + k0 + h * 16 + 4 * t;
            const uint16_t* r1 = W + static_cast<size_t>(n0 + g + 8) * K + k0 + h * 16 + 4 * t;
            uint32_t u[8] = {
                r0[0], r0[1], r1[0], r1[1],
                r0[2], r0[3], r1[2], r1[3],
            };
            uint32_t lo_a = 0, lo_b = 0, mid = 0, hi = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t ms = ((u[i] & 0x7FFFu) + bias_sh) & 0x7FFFu;
                uint32_t b_lo = ms & 0xFFu;
                if (i < 4) lo_a |= (b_lo << (i * 8));
                else       lo_b |= (b_lo << ((i - 4) * 8));
                uint32_t m_nib = ((ms >> 8) & 7u) | ((u[i] >> 12) & 8u);
                uint32_t h_nib = ((ms >> 11) & 15u) ^ mode;
                mid |= (m_nib << (i * 4));
                hi  |= (h_nib << (i * 4));
            }
            lx[h * 2 + 0] = lo_a;
            lx[h * 2 + 1] = lo_b;
            mv[h] = mid;
            hv[h] = hi;
        }
        size_t idx = static_cast<size_t>(tile) * 32 + lane;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(W_lo8 + idx), "r"(lx[0]), "r"(lx[1]), "r"(lx[2]), "r"(lx[3]));
        asm volatile("st.global.v2.b32 [%0], {%1,%2};"
                     :: "l"(W_mid4 + idx), "r"(mv[0]), "r"(mv[1]));
        asm volatile("st.global.v2.b32 [%0], {%1,%2};"
                     :: "l"(W_hi4 + idx), "r"(hv[0]), "r"(hv[1]));

        unsigned m0 = __ballot_sync(0xffffffffu, (hv[0] | hv[1]) != 0u);
        if (lane == 0) {
            if ((m0 & 0x0000FFFFu) == 0u) local_z128++;
            if ((m0 & 0xFFFF0000u) == 0u) local_z128++;
        }
    }
    if (lane == 0 && local_z128 && zero_lines128_out) {
        atomicAdd(zero_lines128_out, local_z128);
    }
}

// -----------------------------------------------------------------------------
// ZPlaneM16K32 Split-K HMMA with In-Epilogue `orig_row` Un-Permute + Fused ClampedReLU2
// -----------------------------------------------------------------------------
template <bool HI_M, int W_CTA, int N_SUB, bool HAS_ORIG_ROW, bool FUSE_RELU2, bool PIPE2, bool PDL>
__global__ __launch_bounds__(W_CTA * 32, (PIPE2 && W_CTA == 8) ? 2 : 4)
void zplane_muon_m16k32_kernel(
    const uint4* __restrict__ W_lo8,
    const uint2* __restrict__ W_mid4,
    const uint2* __restrict__ W_hi4,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    const int32_t* __restrict__ orig_row,  // [N] or nullptr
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

    if constexpr (PDL) {
        uint4 lv0[N_SUB]; uint2 mv0[N_SUB], hv0[N_SUB];
        if (kt2 < kt2_end) {
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt2) * 32 + lane;
                load_zp_tile(W_lo8, W_mid4, W_hi4, idx, lv0[s], mv0[s], hv0[s]);
            }
        }
        pdl_wait();
        if (kt2 < kt2_end) {
            const int k0 = kt2 * 32;
            uint2 xb0_0 = v0 ? ldg64_x(x0_row + k0) : make_uint2(0u, 0u);
            uint2 xb0_1 = v0 ? ldg64_x(x0_row + k0 + 16) : make_uint2(0u, 0u);
            uint2 xb1_0 = {0u, 0u}, xb1_1 = {0u, 0u};
            if constexpr (HI_M) {
                xb1_0 = v1 ? ldg64_x(x1_row + k0) : make_uint2(0u, 0u);
                xb1_1 = v1 ? ldg64_x(x1_row + k0 + 16) : make_uint2(0u, 0u);
            }
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                accumulate_tile_m16k32(c0[s], c1[s], HI_M, lv0[s], mv0[s], hv0[s],
                                       xb0_0, xb0_1, xb1_0, xb1_1, bias_sh, mode, base32);
            }
            ++kt2;
        }
    }

    if constexpr (PIPE2) {
        if (kt2 < kt2_end) {
            uint4 lv_cur[N_SUB]; uint2 mv_cur[N_SUB], hv_cur[N_SUB];
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt2) * 32 + lane;
                load_zp_tile(W_lo8, W_mid4, W_hi4, idx, lv_cur[s], mv_cur[s], hv_cur[s]);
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
                    load_zp_tile(W_lo8, W_mid4, W_hi4, idx, lv_nxt[s], mv_nxt[s], hv_nxt[s]);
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
                    lv_cur[s] = lv_nxt[s];
                    mv_cur[s] = mv_nxt[s];
                    hv_cur[s] = hv_nxt[s];
                }
                xb0_0 = nxb0_0; xb0_1 = nxb0_1;
                xb1_0 = nxb1_0; xb1_1 = nxb1_1;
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
            uint2 xb0_0 = v0 ? ldg64_x(x0_row + k0) : make_uint2(0u, 0u);
            uint2 xb0_1 = v0 ? ldg64_x(x0_row + k0 + 16) : make_uint2(0u, 0u);
            uint2 xb1_0 = {0u, 0u}, xb1_1 = {0u, 0u};
            if constexpr (HI_M) {
                xb1_0 = v1 ? ldg64_x(x1_row + k0) : make_uint2(0u, 0u);
                xb1_1 = v1 ? ldg64_x(x1_row + k0 + 16) : make_uint2(0u, 0u);
            }
            uint4 lv[N_SUB]; uint2 mv[N_SUB], hv[N_SUB];
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                size_t idx = (static_cast<size_t>(nt0 + s) * kt2_total + kt2) * 32 + lane;
                load_zp_tile(W_lo8, W_mid4, W_hi4, idx, lv[s], mv[s], hv[s]);
            }
            #pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                accumulate_tile_m16k32(c0[s], c1[s], HI_M, lv[s], mv[s], hv[s],
                                       xb0_0, xb0_1, xb1_0, xb1_1, bias_sh, mode, base32);
            }
        }
    }

    __shared__ float smem[W_CTA][N_SUB][M_TILE][16];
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

    constexpr int kCols = N_SUB * 16;
    const int n_out_stride = kCols * M_TILE;
    const int n_active = kCols * M;
    const int n0 = nt0 * 16;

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
                sum = clamped_relu2_exact_f32(sum, clamp_scale, inv_clamp_scale);
            }
            const int dst_col = HAS_ORIG_ROW ? __ldg(orig_row + n0 + r_tot) : (n0 + r_tot);
            Y[static_cast<size_t>(m) * N + dst_col] = f32_to_bf16_rn(sum);
        } else {
            ws[(static_cast<size_t>(nt_grp) * split_k + sk) * n_out_stride + idx] = sum;
        }
    }

    if (split_k > 1) {
        __threadfence();
        __syncthreads();
        __shared__ bool is_last;
        if (threadIdx.x == 0) {
            is_last = (atomicAdd(&counters[nt_grp], 1u) == static_cast<unsigned int>(split_k - 1));
        }
        __syncthreads();
        if (is_last) {
            for (int idx = threadIdx.x; idx < n_active; idx += W_CTA * 32) {
                const int r_tot = idx & (kCols - 1);
                const int m = idx >> (N_SUB == 2 ? 5 : 4);
                float total = 0.f;
                for (int k = 0; k < split_k; ++k) {
                    total += ldcg_f32(&ws[(static_cast<size_t>(nt_grp) * split_k + k) * n_out_stride + idx]);
                }
                if constexpr (FUSE_RELU2) {
                    total = clamped_relu2_exact_f32(total, clamp_scale, inv_clamp_scale);
                }
                const int dst_col = HAS_ORIG_ROW ? __ldg(orig_row + n0 + r_tot) : (n0 + r_tot);
                Y[static_cast<size_t>(m) * N + dst_col] = f32_to_bf16_rn(total);
            }
            __syncthreads();
            if (threadIdx.x == 0) counters[nt_grp] = 0u;
        }
    }
}

template <bool HI_M, int W_CTA, int N_SUB, bool HAS_ORIG_ROW, bool FUSE_RELU2, bool PIPE2>
cudaError_t launch_zplane_muon(
    dim3 grid, bool pdl, cudaStream_t stream,
    const uint4* lo8, const uint2* mid4, const uint2* hi4,
    const __nv_bfloat16* X, __nv_bfloat16* Y, const int32_t* orig_row,
    float* ws, unsigned int* cnt,
    int M, int N, int K, int ldx,
    float clamp_scale, float inv_clamp_scale,
    uint32_t bias_sh, uint32_t mode, uint32_t base32)
{
    if (!pdl) {
        zplane_muon_m16k32_kernel<HI_M, W_CTA, N_SUB, HAS_ORIG_ROW, FUSE_RELU2, PIPE2, false>
            <<<grid, W_CTA * 32, 0, stream>>>(
                lo8, mid4, hi4, X, Y, orig_row, ws, cnt,
                M, N, K, ldx, clamp_scale, inv_clamp_scale, bias_sh, mode, base32);
        return cudaGetLastError();
    }
    auto* kern = zplane_muon_m16k32_kernel<HI_M, W_CTA, N_SUB, HAS_ORIG_ROW, FUSE_RELU2, PIPE2, true>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(W_CTA * 32, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kern,
                              lo8, mid4, hi4, X, Y, orig_row, ws, cnt,
                              M, N, K, ldx, clamp_scale, inv_clamp_scale, bias_sh, mode, base32);
}

}  // namespace sm120_zplane_muon

extern "C" {

int zplane_muon_flush_l2(uint64_t buf_ptr, size_t nbytes, uint64_t sink_ptr, uint64_t stream_u64) {
    sm120_zplane_muon::flush_l2_kernel<<<188 * 2, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint4*>(buf_ptr), nbytes >> 4, reinterpret_cast<uint64_t*>(sink_ptr));
    return static_cast<int>(cudaGetLastError());
}

int zplane_muon_pack_m16k32(uint64_t src_ptr, uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
                            int N, int K, uint32_t bias, uint32_t mode,
                            uint64_t zero_lines128_ptr, uint64_t stream_u64) {
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 32) != 0 || bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    sm120_zplane_muon::pack_m16k32_zplane_kernel<<<188 * 4, 256, 0, reinterpret_cast<cudaStream_t>(stream_u64)>>>(
        reinterpret_cast<const uint16_t*>(src_ptr),
        reinterpret_cast<uint4*>(lo8_ptr),
        reinterpret_cast<uint2*>(mid4_ptr),
        reinterpret_cast<uint2*>(hi4_ptr),
        N, K, bias << 7, mode, reinterpret_cast<unsigned long long*>(zero_lines128_ptr));
    return static_cast<int>(cudaGetLastError());
}

int zplane_muon_gemm_m16k32(
    uint64_t lo8_ptr, uint64_t mid4_ptr, uint64_t hi4_ptr,
    uint64_t x_ptr, uint64_t y_ptr, uint64_t orig_row_ptr,
    uint64_t ws_ptr, uint64_t cnt_ptr,
    int M, int N, int K, int ldx,
    int split_k, int w_cta, int n_sub,
    int apply_clamped_relu2, float clamp_scale,
    int use_pipe2, int use_pdl,
    uint32_t bias, uint32_t mode,
    uint64_t stream_u64)
{
    if (M < 1 || M > 16 || N <= 0 || K <= 0 || ldx < K || split_k < 1 ||
        (n_sub != 1 && n_sub != 2) || (w_cta != 4 && w_cta != 8) ||
        (N % (16 * n_sub)) != 0 || (K % 32) != 0 ||
        bias > 15 || mode < 1 || mode > 15) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const uint32_t bias_sh = bias << 7;
    const uint32_t b16 = (mode << 11) - bias_sh;
    const uint32_t base32 = b16 | (b16 << 16);
    const dim3 grid(N / (16 * n_sub), split_k);
    const bool hi_m = (M > 8);
    const bool has_orig = (orig_row_ptr != 0);
    const bool fuse_r2 = (apply_clamped_relu2 != 0);
    const bool pipe2 = (use_pipe2 != 0);
    const bool pdl = (use_pdl != 0);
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

    #define DO_LAUNCH(HM, WC, NS, HO, FR, P2) \
        return static_cast<int>(sm120_zplane_muon::launch_zplane_muon<HM, WC, NS, HO, FR, P2>( \
            grid, pdl, stream, lo8, mid4, hi4, xp, yp, origp, wsp, cntp, \
            M, N, K, ldx, clamp_scale, inv_clamp, bias_sh, mode, base32))

    #define DISP_EP(HM, WC, NS, P2) do { \
        if      (!has_orig && !fuse_r2) DO_LAUNCH(HM, WC, NS, false, false, P2); \
        else if (!has_orig &&  fuse_r2) DO_LAUNCH(HM, WC, NS, false, true,  P2); \
        else if ( has_orig && !fuse_r2) DO_LAUNCH(HM, WC, NS, true,  false, P2); \
        else                            DO_LAUNCH(HM, WC, NS, true,  true,  P2); \
    } while (0)

    #define DISP_PIPE(HM, WC, NS) do { \
        if (!pipe2) DISP_EP(HM, WC, NS, false); \
        else        DISP_EP(HM, WC, NS, true);  \
    } while (0)

    #define DISP_HM(WC, NS) do { \
        if (!hi_m) DISP_PIPE(false, WC, NS); \
        else       DISP_PIPE(true,  WC, NS); \
    } while (0)

    if (n_sub == 1) {
        if (w_cta == 4) DISP_HM(4, 1);
        else            DISP_HM(8, 1);
    } else {
        if (w_cta == 4) DISP_HM(4, 2);
        else            DISP_HM(8, 2);
    }

    #undef DISP_HM
    #undef DISP_PIPE
    #undef DISP_EP
    #undef DO_LAUNCH
}

}  // extern "C"
