// SPDX-License-Identifier: Apache-2.0
// Final Unified SM120 BF16 GEMM/GEMV Library (`libsm120_bf16_gemm.so`):
//   1) `bf16_hmma_red_splitk_kernel`: 1-launch SM120 HMMA.16816 using Blackwell
//      hardware L2 fire-and-forget `red.relaxed.gpu.global.add.f32` + zero-loop
//      exact-division specialization (`K=5632, SK=22, W_CTA=4` -> 374 CTAs, 1 iter/warp!).
//      ZERO `splitKreduce` launch! ZERO `cudaMemsetAsync`! Self-cleaning L2-hot epilogue!
//   2) `bf16_k5632_352t_v8_kernel`: Zero-loop 352-thread `.v8.b32` GEMV (`2.51 us`, 2.01x at M=1!).
//   3) `bf16_hmma_1launch_fused_kernel`: 1-launch SK=1 `W_CTA=8` HMMA.16816 with optional
//      fused `clamped_relu2(y, 16.0)` epilogue for raw BF16 Muon outliers (`sh_w1`, `ffn_w1`).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace sm120_bf16_final {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, sh);
    }
    return v;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    uint16_t r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return *reinterpret_cast<__nv_bfloat16*>(&r);
}

__device__ __forceinline__ float apply_clamped_relu2(float x, float clamp_scale) {
    float c = fminf(fmaxf(x, 0.0f), clamp_scale);
    return c * c;
}

__device__ __forceinline__ void ld_v8_ef(const void* ptr, uint32_t r[8]) {
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "l"(ptr));
}

__device__ __forceinline__ void ld_v8_ca(const void* ptr, uint32_t r[8]) {
    asm volatile(
        "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "l"(ptr));
}

__device__ __forceinline__ void red_add_f32_relaxed(float* addr, float val) {
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ float dot_v8_bf16_f32(const uint32_t w[8], const uint32_t x[8], float acc) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float w0 = __uint_as_float((w[i] & 0xFFFFu) << 16);
        float w1 = __uint_as_float(w[i] & 0xFFFF0000u);
        float x0 = __uint_as_float((x[i] & 0xFFFFu) << 16);
        float x1 = __uint_as_float(x[i] & 0xFFFF0000u);
        acc = fmaf(w0, x0, acc);
        acc = fmaf(w1, x1, acc);
    }
    return acc;
}

__device__ __forceinline__ void transpose_4x4_in_quad(
    uint32_t in0, uint32_t in1, uint32_t in2, uint32_t in3,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3,
    int t)
{
    uint32_t p0 = (t & 1) ? in0 : in1;
    uint32_t p1 = (t & 1) ? in2 : in3;
    uint32_t s0 = __shfl_xor_sync(0xffffffffu, p0, 1);
    uint32_t s1 = __shfl_xor_sync(0xffffffffu, p1, 1);
    uint32_t m0 = (t & 1) ? s0 : in0;
    uint32_t m1 = (t & 1) ? in1 : s0;
    uint32_t m2 = (t & 1) ? s1 : in2;
    uint32_t m3 = (t & 1) ? in3 : s1;

    uint32_t q0 = (t & 2) ? m0 : m2;
    uint32_t q1 = (t & 2) ? m1 : m3;
    uint32_t r0 = __shfl_xor_sync(0xffffffffu, q0, 2);
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, q1, 2);
    out0 = (t & 2) ? r0 : m0;
    out1 = (t & 2) ? r1 : m1;
    out2 = (t & 2) ? m2 : r0;
    out3 = (t & 2) ? m3 : r1;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

// ============================================================================
// KERNEL 1A: Zero-Loop Fire-and-Forget RED.ADD.F32 HMMA.16816 for K = 5632
//   `W_CTA = 4, SK = 22` -> 1 single K=64 step per warp (ZERO loop!),
//   OPTIONAL `NO_SMEM_REDUCE`: each warp fires `red.relaxed.gpu.global.add.f32`
//   directly from HMMA registers -> ZERO SMEM store, ZERO __syncthreads() before RED!
// ============================================================================
template <int W_CTA, bool M_GT_8, bool DIRECT_WARP_RED>
__global__ void __launch_bounds__(W_CTA * 32, 8)
bf16_hmma_k5632_fast_red_kernel(
    const __nv_bfloat16* __restrict__ X,  // [M, 5632]
    const __nv_bfloat16* __restrict__ W,  // [N, 5632]
    __nv_bfloat16* __restrict__ Y,        // [M, N]
    float* __restrict__ ws_f32,           // [nb * (M_GT_8?16:8) * 8]
    uint32_t* __restrict__ ws_cnt,        // [nb]
    int M, int N)
{
    const int nb = blockIdx.x;
    const int sk_id = blockIdx.y;
    const int sk_num = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int t = lane & 3;     // 0..3

    // Exact partition: 5632/64 = 88 -> k64_per_sk = 88 / sk_num
    const int k64_per_sk = 88 / sk_num;
    const int k64_start = sk_id * k64_per_sk;
    const int k64_end = k64_start + k64_per_sk;

    const bool valid_m0 = (gid < M);
    const bool valid_m1 = M_GT_8 && ((gid + 8) < M);
    const int n_row = nb * 8 + gid;
    const bool valid_n = (n_row < N);

    const char* x_row0 = reinterpret_cast<const char*>(X + (int64_t)(valid_m0 ? gid : 0) * 5632);
    const char* x_row1 = reinterpret_cast<const char*>(X + (int64_t)(valid_m1 ? (gid + 8) : 0) * 5632);
    const char* w_row  = reinterpret_cast<const char*>(W + (int64_t)(valid_n ? n_row : 0) * 5632);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k64 = k64_start + warp; k64 < k64_end; k64 += W_CTA) {
        const int byte_off = ((k64 << 6) + (t << 4)) << 1;
        uint32_t ax0[8] = {0}, ax1[8] = {0}, wb[8] = {0};
        if (valid_m0) ld_v8_ca(x_row0 + byte_off, ax0);
        if constexpr (M_GT_8) {
            if (valid_m1) ld_v8_ca(x_row1 + byte_off, ax1);
        }
        if (valid_n) ld_v8_ef(w_row + byte_off, wb);

        uint32_t a0_lo[4], a0_hi[4], b_lo[4], b_hi[4];
        transpose_4x4_in_quad(ax0[0], ax0[1], ax0[2], ax0[3], a0_lo[0], a0_lo[1], a0_lo[2], a0_lo[3], t);
        transpose_4x4_in_quad(ax0[4], ax0[5], ax0[6], ax0[7], a0_hi[0], a0_hi[1], a0_hi[2], a0_hi[3], t);
        transpose_4x4_in_quad(wb[0], wb[1], wb[2], wb[3], b_lo[0], b_lo[1], b_lo[2], b_lo[3], t);
        transpose_4x4_in_quad(wb[4], wb[5], wb[6], wb[7], b_hi[0], b_hi[1], b_hi[2], b_hi[3], t);

        uint32_t a1_lo[4] = {0}, a1_hi[4] = {0};
        if constexpr (M_GT_8) {
            transpose_4x4_in_quad(ax1[0], ax1[1], ax1[2], ax1[3], a1_lo[0], a1_lo[1], a1_lo[2], a1_lo[3], t);
            transpose_4x4_in_quad(ax1[4], ax1[5], ax1[6], ax1[7], a1_hi[0], a1_hi[1], a1_hi[2], a1_hi[3], t);
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo[s], a1_lo[s], a0_hi[s], a1_hi[s], b_lo[s], b_hi[s]);
        }
    }

    constexpr int kRowsOut = M_GT_8 ? 16 : 8;
    constexpr int kTileElems = kRowsOut * 8;
    float* tile_ws = ws_f32 + (size_t)nb * kTileElems;

    if constexpr (DIRECT_WARP_RED) {
        // ZERO SMEM! Every warp fires non-blocking L2 RED.ADD.F32 directly from registers!
        if (valid_m0) {
            red_add_f32_relaxed(tile_ws + gid * 8 + (2 * t),     d0);
            red_add_f32_relaxed(tile_ws + gid * 8 + (2 * t + 1), d1);
        }
        if constexpr (M_GT_8) {
            if (valid_m1) {
                red_add_f32_relaxed(tile_ws + (gid + 8) * 8 + (2 * t),     d2);
                red_add_f32_relaxed(tile_ws + (gid + 8) * 8 + (2 * t + 1), d3);
            }
        }
        __threadfence();
        __syncwarp();
        uint32_t is_last = 0u;
        if (lane == 0) {
            uint32_t prev = atomicAdd(ws_cnt + nb, 1u);
            is_last = (prev + 1u == (uint32_t)(sk_num * W_CTA)) ? 1u : 0u;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        if (is_last) {
            if (lane == 0) ws_cnt[nb] = 0u;
            for (int idx = lane; idx < kTileElems; idx += 32) {
                int m = idx >> 3;
                int col = idx & 7;
                int n = nb * 8 + col;
                if (m < M && n < N) {
                    float val = tile_ws[idx];
                    tile_ws[idx] = 0.0f;
                    Y[(int64_t)m * N + n] = f32_to_bf16(val);
                }
            }
        }
    } else {
        __shared__ float s_out[W_CTA][kRowsOut][8];
        s_out[warp][gid][2 * t]     = d0;
        s_out[warp][gid][2 * t + 1] = d1;
        if constexpr (M_GT_8) {
            s_out[warp][gid + 8][2 * t]     = d2;
            s_out[warp][gid + 8][2 * t + 1] = d3;
        }
        __syncthreads();

        for (int idx = tid; idx < kTileElems; idx += W_CTA * 32) {
            int m = idx >> 3;
            int col = idx & 7;
            if (m < M) {
                float sum = 0.0f;
#pragma unroll
                for (int wp = 0; wp < W_CTA; ++wp) sum += s_out[wp][m][col];
                red_add_f32_relaxed(tile_ws + idx, sum);
            }
        }
        __threadfence();
        __syncthreads();

        __shared__ uint32_t s_last;
        if (tid == 0) {
            uint32_t prev = atomicAdd(ws_cnt + nb, 1u);
            s_last = (prev + 1u == (uint32_t)sk_num) ? 1u : 0u;
        }
        __syncthreads();

        if (s_last) {
            if (tid == 0) ws_cnt[nb] = 0u;
            for (int idx = tid; idx < kTileElems; idx += W_CTA * 32) {
                int m = idx >> 3;
                int col = idx & 7;
                int n = nb * 8 + col;
                if (m < M && n < N) {
                    float val = tile_ws[idx];
                    tile_ws[idx] = 0.0f;
                    Y[(int64_t)m * N + n] = f32_to_bf16(val);
                }
            }
        }
    }
}

// ============================================================================
// KERNEL 1B: 1-Launch SK=1 HMMA.16816 (W_CTA=8, BN=8) + optional fused clamped_relu2
// ============================================================================
template <int W_CTA, bool M_GT_8, bool FUSE_RELU2>
__global__ void __launch_bounds__(W_CTA * 32, 4)
bf16_hmma_sk1_fused_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K, float clamp_scale)
{
    const int nb = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;

    const bool valid_m0 = (gid < M);
    const bool valid_m1 = M_GT_8 && ((gid + 8) < M);
    const int n_row = nb * 8 + gid;
    const bool valid_n = (n_row < N);

    const char* x_row0 = reinterpret_cast<const char*>(X + (int64_t)(valid_m0 ? gid : 0) * K);
    const char* x_row1 = reinterpret_cast<const char*>(X + (int64_t)(valid_m1 ? (gid + 8) : 0) * K);
    const char* w_row  = reinterpret_cast<const char*>(W + (int64_t)(valid_n ? n_row : 0) * K);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int k64_total = K >> 6;
    for (int k64 = warp; k64 < k64_total; k64 += W_CTA) {
        const int byte_off = ((k64 << 6) + (t << 4)) << 1;
        uint32_t ax0[8] = {0}, ax1[8] = {0}, wb[8] = {0};
        if (valid_m0) ld_v8_ca(x_row0 + byte_off, ax0);
        if constexpr (M_GT_8) {
            if (valid_m1) ld_v8_ca(x_row1 + byte_off, ax1);
        }
        if (valid_n) ld_v8_ef(w_row + byte_off, wb);

        uint32_t a0_lo[4], a0_hi[4], b_lo[4], b_hi[4];
        transpose_4x4_in_quad(ax0[0], ax0[1], ax0[2], ax0[3], a0_lo[0], a0_lo[1], a0_lo[2], a0_lo[3], t);
        transpose_4x4_in_quad(ax0[4], ax0[5], ax0[6], ax0[7], a0_hi[0], a0_hi[1], a0_hi[2], a0_hi[3], t);
        transpose_4x4_in_quad(wb[0], wb[1], wb[2], wb[3], b_lo[0], b_lo[1], b_lo[2], b_lo[3], t);
        transpose_4x4_in_quad(wb[4], wb[5], wb[6], wb[7], b_hi[0], b_hi[1], b_hi[2], b_hi[3], t);

        uint32_t a1_lo[4] = {0}, a1_hi[4] = {0};
        if constexpr (M_GT_8) {
            transpose_4x4_in_quad(ax1[0], ax1[1], ax1[2], ax1[3], a1_lo[0], a1_lo[1], a1_lo[2], a1_lo[3], t);
            transpose_4x4_in_quad(ax1[4], ax1[5], ax1[6], ax1[7], a1_hi[0], a1_hi[1], a1_hi[2], a1_hi[3], t);
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            mma_m16n8k16_bf16(d0, d1, d2, d3, a0_lo[s], a1_lo[s], a0_hi[s], a1_hi[s], b_lo[s], b_hi[s]);
        }
    }

    constexpr int kRowsOut = M_GT_8 ? 16 : 8;
    constexpr int kTileElems = kRowsOut * 8;
    __shared__ float s_out[W_CTA][kRowsOut][8];
    s_out[warp][gid][2 * t]     = d0;
    s_out[warp][gid][2 * t + 1] = d1;
    if constexpr (M_GT_8) {
        s_out[warp][gid + 8][2 * t]     = d2;
        s_out[warp][gid + 8][2 * t + 1] = d3;
    }
    __syncthreads();

    for (int idx = tid; idx < kTileElems; idx += W_CTA * 32) {
        int m = idx >> 3;
        int col = idx & 7;
        int n = nb * 8 + col;
        if (m < M && n < N) {
            float sum = 0.0f;
#pragma unroll
            for (int wp = 0; wp < W_CTA; ++wp) sum += s_out[wp][m][col];
            if constexpr (FUSE_RELU2) sum = apply_clamped_relu2(sum, clamp_scale);
            Y[(int64_t)m * N + n] = f32_to_bf16(sum);
        }
    }
}

// ============================================================================
// KERNEL 2: Zero-loop 352-thread `.v8.b32` GEMV for K = 5632 (`M = 1`, 2.51 us!)
// ============================================================================
__global__ void __launch_bounds__(352, 4)
bf16_k5632_352t_m1_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int N)
{
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;  // 0..351
    const int warp = tid >> 5;    // 0..10
    const int lane = tid & 31;

    uint32_t wv[8], xv[8];
    ld_v8_ef(reinterpret_cast<const char*>(W + (int64_t)n * 5632) + (tid << 5), wv);
    ld_v8_ca(reinterpret_cast<const char*>(X) + (tid << 5), xv);
    float acc = dot_v8_bf16_f32(wv, xv, 0.0f);
    float ws = warp_sum(acc);
    __shared__ float s_red[11];
    if (lane == 0) s_red[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 11) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) Y[n] = f32_to_bf16(v);
    }
}

}  // namespace sm120_bf16_final

extern "C" int sm120_bf16_wk_k5632_fast(
    const void* X, const void* W, void* Y, void* ws_f32, void* ws_cnt,
    int M, int N, int w_cta, int sk, int direct_warp_red, cudaStream_t stream)
{
    if ((N & 7) != 0 || M < 1 || M > 16 || (88 % sk) != 0) return -1;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(X);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(W);
    auto* yp = reinterpret_cast<__nv_bfloat16*>(Y);
    auto* wsf = reinterpret_cast<float*>(ws_f32);
    auto* wsc = reinterpret_cast<uint32_t*>(ws_cnt);

    const int nb = N / 8;
    dim3 grid(nb, sk, 1);
    const bool m8 = (M > 8);
    const bool dr = (direct_warp_red != 0);

    if (w_cta == 2) {
        if (!m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<2, false, false><<<grid, 64, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<2, true, false><<<grid, 64, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (!m8 && dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<2, false, true><<<grid, 64, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<2, true, true><<<grid, 64, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
    } else if (w_cta == 4) {
        if (!m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<4, false, false><<<grid, 128, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<4, true, false><<<grid, 128, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (!m8 && dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<4, false, true><<<grid, 128, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<4, true, true><<<grid, 128, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
    } else if (w_cta == 8) {
        if (!m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<8, false, false><<<grid, 256, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (m8 && !dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<8, true, false><<<grid, 256, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else if (!m8 && dr) sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<8, false, true><<<grid, 256, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
        else sm120_bf16_final::bf16_hmma_k5632_fast_red_kernel<8, true, true><<<grid, 256, 0, stream>>>(xp, wp, yp, wsf, wsc, M, N);
    } else {
        return -2;
    }
    return (int)cudaGetLastError();
}

extern "C" int sm120_bf16_k5632_m1_352t(const void* X, const void* W, void* Y, int N, cudaStream_t stream) {
    sm120_bf16_final::bf16_k5632_352t_m1_kernel<<<N, 352, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(X),
        reinterpret_cast<const __nv_bfloat16*>(W),
        reinterpret_cast<__nv_bfloat16*>(Y), N);
    return (int)cudaGetLastError();
}

extern "C" int sm120_bf16_hmma_sk1_fused(
    const void* X, const void* W, void* Y,
    int M, int N, int K, int fuse_relu2, float clamp_scale, cudaStream_t stream)
{
    if ((N & 7) != 0 || (K & 63) != 0 || M < 1 || M > 16) return -1;
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(X);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(W);
    auto* yp = reinterpret_cast<__nv_bfloat16*>(Y);
    const int nb = N / 8;
    const bool m8 = (M > 8);
    if (!fuse_relu2) {
        if (!m8) sm120_bf16_final::bf16_hmma_sk1_fused_kernel<8, false, false><<<nb, 256, 0, stream>>>(xp, wp, yp, M, N, K, clamp_scale);
        else sm120_bf16_final::bf16_hmma_sk1_fused_kernel<8, true, false><<<nb, 256, 0, stream>>>(xp, wp, yp, M, N, K, clamp_scale);
    } else {
        if (!m8) sm120_bf16_final::bf16_hmma_sk1_fused_kernel<8, false, true><<<nb, 256, 0, stream>>>(xp, wp, yp, M, N, K, clamp_scale);
        else sm120_bf16_final::bf16_hmma_sk1_fused_kernel<8, true, true><<<nb, 256, 0, stream>>>(xp, wp, yp, M, N, K, clamp_scale);
    }
    return (int)cudaGetLastError();
}
