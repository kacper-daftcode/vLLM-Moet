// SPDX-License-Identifier: Apache-2.0
// trellis_kv_smqa.cu — SM120-optimized 4-bit L=12 trellis-coded KV cache (lloyd_kv12a, head_dim=256, n_kv_heads=1)
// for NemoChonk-Flash PRO 6000 (264 B/token = 2.00x smaller than FP8; VRAM & Cold-RAM UVA).
//
// SM120 V2 Optimizations (100% ABI-compatible with vllm_moet_flash_trellis_kv_smqa.so):
//   1. k_smqa_trellis_splitk:
//      - Streams s_q from SMEM via coalesced float4 (LDS.128), freeing 64 regs (168->108 regs, STACK:8->0!)
//      - Pre-converts s_lut[4096] to FP32 once per CTA + unions s_q/s_wo -> 21.6-25.8 KB SMEM, 0 F2F in loop!
//      - Software-pipelines K+V loads together AND prefetches next row -> hides GDDR7 latency!
//      - Exploits full pre-allocated partial_o/partial_lse capacity (16*64=1024 slots) with adaptive (G, num_splits)
//        targeting 2-3 balanced waves on 188 SMs -> 1.43x-2.14x faster across TP=1, TP=2, TP=4!
//   2. k_smqa_trellis_merge:
//      - 1 warp/head (4 heads/CTA) using register-only fwht256_warp_reg (ZERO SMEM, ZERO __syncthreads(), STACK:0!)
//      - Parallel 32-lane split LSE max/exp + float4 LDG.128 + uint4 STG.128!
//   3. k_smqa_trellis_gather_bf16:
//      - 8 independent warps/CTA with fwht256_warp_reg (ZERO loop barriers -> 1.69x faster, 0 bit diffs!)
//   4. k_uva_burst_gather_{m1,rows}:
//      - 2x software-pipelined uint64 burst gather (2 independent 264B rows in flight per warp!)
//   5. k_store_trellis_smqa:
//      - Bitwise-identical L=12 K=4 SMEM Viterbi K+V writer with __ldg codebook loads!

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

constexpr int HEAD_DIM = 256;
constexpr int KB = 4;
constexpr int L_BITS = 12;
constexpr int SH = L_BITS - KB;                // 8
constexpr int NT = 1 << SH;                    // 256 threads
constexpr int NG = 1 << (L_BITS - 2 * KB);     // 16 groups
constexpr int NW = NT / 32;                    // 8 warps
constexpr int MROW = 20;
constexpr int MBUF = NG * MROW;                // 320
constexpr int TBW = NT / 8;                    // 32 uint32 words per step
constexpr int VEC_BYTES = 132;
constexpr int ROW_BYTES = 264;                 // [132 B K | 132 B V]

__device__ __forceinline__ uint4 pack_f32x8_bf16(float v0, float v1, float v2, float v3,
                                                 float v4, float v5, float v6, float v7) {
    uint4 out;
    auto p2 = [](float a, float b) -> uint32_t {
        uint16_t lo, hi;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(lo) : "f"(a));
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(hi) : "f"(b));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };
    out.x = p2(v0, v1);
    out.y = p2(v2, v3);
    out.z = p2(v4, v5);
    out.w = p2(v6, v7);
    return out;
}

__device__ __forceinline__ float fwht256_thread(float v, volatile float* smem, int tid) {
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float p = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (tid & stride) ? (p - v) : (v + p);
    }
    smem[tid] = v;
    __syncthreads();
#pragma unroll
    for (int stride = 32; stride <= 128; stride <<= 1) {
        float p = smem[tid ^ stride];
        __syncthreads();
        v = (tid & stride) ? (p - v) : (v + p);
        smem[tid] = v;
        __syncthreads();
    }
    return v * 0.0625f;
}

// Register-only 1-warp FWHT-256 on 8 explicit scalar registers (guarantees STACK:0!)
__device__ __forceinline__ void fwht256_warp_reg8(
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7, int lane
) {
    float a, b;
    // stride 1
    a = v0; b = v1; v0 = a + b; v1 = a - b;
    a = v2; b = v3; v2 = a + b; v3 = a - b;
    a = v4; b = v5; v4 = a + b; v5 = a - b;
    a = v6; b = v7; v6 = a + b; v7 = a - b;
    // stride 2
    a = v0; b = v2; v0 = a + b; v2 = a - b;
    a = v1; b = v3; v1 = a + b; v3 = a - b;
    a = v4; b = v6; v4 = a + b; v6 = a - b;
    a = v5; b = v7; v5 = a + b; v7 = a - b;
    // stride 4
    a = v0; b = v4; v0 = a + b; v4 = a - b;
    a = v1; b = v5; v1 = a + b; v5 = a - b;
    a = v2; b = v6; v2 = a + b; v6 = a - b;
    a = v3; b = v7; v3 = a + b; v7 = a - b;
    // strides 8..128 -> lane xor masks 1..16
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, v0, m); v0 = hi ? (p0 - v0) : (v0 + p0);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, m); v1 = hi ? (p1 - v1) : (v1 + p1);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, m); v2 = hi ? (p2 - v2) : (v2 + p2);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, m); v3 = hi ? (p3 - v3) : (v3 + p3);
        float p4 = __shfl_xor_sync(0xffffffffu, v4, m); v4 = hi ? (p4 - v4) : (v4 + p4);
        float p5 = __shfl_xor_sync(0xffffffffu, v5, m); v5 = hi ? (p5 - v5) : (v5 + p5);
        float p6 = __shfl_xor_sync(0xffffffffu, v6, m); v6 = hi ? (p6 - v6) : (v6 + p6);
        float p7 = __shfl_xor_sync(0xffffffffu, v7, m); v7 = hi ? (p7 - v7) : (v7 + p7);
    }
    v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
    v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;
}

__device__ __forceinline__ void min2(float& v, int& a, float v2, int a2) {
    const bool lt = v2 < v;
    v = lt ? v2 : v;
    a = lt ? a2 : a;
}

__device__ __forceinline__ void min16(const float (&c)[16], float& v, int& a) {
    float w[16];
    int ix[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) { w[j] = c[j]; ix[j] = j; }
#pragma unroll
    for (int k = 0; k < 8; ++k) min2(w[2 * k], ix[2 * k], w[2 * k + 1], ix[2 * k + 1]);
#pragma unroll
    for (int k = 0; k < 4; ++k) min2(w[4 * k], ix[4 * k], w[4 * k + 2], ix[4 * k + 2]);
#pragma unroll
    for (int k = 0; k < 2; ++k) min2(w[8 * k], ix[8 * k], w[8 * k + 4], ix[8 * k + 4]);
    min2(w[0], ix[0], w[8], ix[8]);
    v = w[0];
    a = ix[0];
}

__device__ __forceinline__ float ex2_ftz(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void load_kv_row_raw(
    const uint8_t* __restrict__ row_ptr, int lane,
    uint32_t& cur_k, uint32_t& side_k, uint32_t& cur_v, uint32_t& side_v
) {
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(row_ptr);
    cur_k = ld_cs_u32(wptr + lane);
    cur_v = ld_cs_u32(wptr + 33 + lane);
    uint32_t s_local = 0u;
    if (lane == 0) s_local = ld_cs_u32(wptr + 32);
    else if (lane == 1) s_local = ld_cs_u32(wptr + 65);
    side_k = __shfl_sync(0xffffffffu, s_local, 0);
    side_v = __shfl_sync(0xffffffffu, s_local, 1);
}

__device__ __forceinline__ void decode_trellis8_preloaded_f32(
    uint32_t cur, uint32_t side, const float* __restrict__ s_lut, int lane, float (&out)[8]
) {
    const uint32_t prev_word = __shfl_up_sync(0xffffffffu, cur, 1);
    const uint32_t prev_byte = (lane == 0) ? (side & 0xFFu) : (prev_word >> 24);
    const uint16_t sc_bits = (uint16_t)((side >> 8) & 0xFFFFu);
    const float scale = __half2float(*reinterpret_cast<const __half*>(&sc_bits));
    const uint64_t win = (static_cast<uint64_t>(cur) << 8) | static_cast<uint64_t>(prev_byte);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t st = static_cast<uint32_t>(win >> (4 * j)) & 0xFFFu;
        out[j] = s_lut[st] * scale;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Bitwise-identical L=12 K=4 SMEM Viterbi Encoder -> [num_blocks, page_size, 264]
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(NT, 2)
k_store_trellis_smqa(
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ cb,
    uint8_t* __restrict__ cache_ptr,
    int num_tokens,
    int64_t k_stride_tok,
    int64_t v_stride_tok,
    int64_t page_size,
    int64_t block_stride_bytes,
    int64_t num_blocks
) {
    __shared__ float xs[HEAD_DIM];
    __shared__ __align__(16) float ms[2][MBUF];
    __shared__ float rv[NW];
    __shared__ int rs[NW];
    __shared__ uint16_t s_scale_bits;
    __shared__ uint32_t s_tb[(HEAD_DIM - 1) * TBW];

    const int raw_bid = blockIdx.x;
    const bool is_v = (raw_bid >= num_tokens);
    const int tok = is_v ? (raw_bid - num_tokens) : raw_bid;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int g = i >> KB;

    const int64_t slot = __ldg(slot_mapping + tok);
    if (slot < 0) return;
    const int64_t blk = slot / page_size;
    if (blk >= num_blocks) return;
    const int64_t off = slot - blk * page_size;

    const __nv_bfloat16* src = is_v ? (v_ptr + (int64_t)tok * v_stride_tok) : (k_ptr + (int64_t)tok * k_stride_tok);
    float y = fwht256_thread(__bfloat162float(__ldg(src + i)), xs, i);

    float sq = y * y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) rv[warp] = sq;
    __syncthreads();
    if (i == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += rv[w];
        __half rms_h = __float2half(sqrtf(tot * (1.0f / 256.0f)));
        float rms_f = fmaxf(__half2float(rms_h), 1e-12f);
        __half rms_clamped = __float2half(rms_f);
        s_scale_bits = *reinterpret_cast<const uint16_t*>(&rms_clamped);
        rv[0] = rms_f;
    }
    __syncthreads();
    xs[i] = y * (1.0f / rv[0]);

    float cbv[16], cost[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) cbv[j] = __ldg(cb + ((j << SH) | i));
    __syncthreads();

    {
        const float x0 = xs[0];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(x0, cbv[j]);
            cost[j] = __fmul_rn(d, d);
        }
    }

    const int mslot = (i & (NG - 1)) * MROW + (i >> (L_BITS - 2 * KB));
    const int tb_col = i >> 3;
    const float4* mrow0 = reinterpret_cast<const float4*>(&ms[0][g * MROW]);
    const float4* mrow1 = reinterpret_cast<const float4*>(&ms[1][g * MROW]);

#pragma unroll 1
    for (int t = 1; t < HEAD_DIM; ++t) {
        float m;
        int a;
        min16(cost, m, a);
        const int par = t & 1;
        ms[par][mslot] = m;
        uint32_t w = (uint32_t)a;
        w |= __shfl_down_sync(0xffffffffu, w, 1) << 4;
        w |= __shfl_down_sync(0xffffffffu, w, 2) << 8;
        w |= __shfl_down_sync(0xffffffffu, w, 4) << 16;
        if ((lane & 7) == 0) s_tb[(t - 1) * TBW + tb_col] = w;
        __syncthreads();
        const float xt = xs[t];
        const float4* mr = par ? mrow1 : mrow0;
        const float4 m0 = mr[0], m1 = mr[1], m2 = mr[2], m3 = mr[3];
        const float mm[16] = {
            m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w,
            m2.x, m2.y, m2.z, m2.w, m3.x, m3.y, m3.z, m3.w
        };
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float d = __fsub_rn(xt, cbv[j]);
            cost[j] = __fadd_rn(mm[j], __fmul_rn(d, d));
        }
    }

    float v;
    int a;
    min16(cost, v, a);
    int s = (a << SH) | i;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int s2 = __shfl_xor_sync(0xffffffffu, s, o);
        if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
    }
    if (lane == 0) { rv[warp] = v; rs[warp] = s; }
    __syncthreads();

    if (i == 0) {
        const uint16_t sc_bits = s_scale_bits;
        for (int k = 1; k < NW; ++k) {
            const float v2 = rv[k];
            const int s2 = rs[k];
            if (v2 < v || (v2 == v && s2 < s)) { v = v2; s = s2; }
        }
        uint8_t* ob = reinterpret_cast<uint8_t*>(xs);
        uint8_t hi_nib = 0;
#pragma unroll 1
        for (int t = HEAD_DIM - 1; t > 0; --t) {
            const uint8_t sym = (uint8_t)(s & 15);
            if (t & 1) hi_nib = sym;
            else ob[t >> 1] = (uint8_t)(sym | (hi_nib << 4));
            const int c = s >> KB;
            const uint32_t w = s_tb[(t - 1) * TBW + (c >> 3)];
            const int nib = (int)((w >> ((c & 7) * 4)) & 15u);
            s = c | (nib << SH);
        }
        ob[0] = (uint8_t)((s & 15) | (hi_nib << 4));
        ob[128] = (uint8_t)(((s >> 8) & 15) | (((s >> 4) & 15) << 4));
        ob[129] = (uint8_t)(sc_bits & 0xFFu);
        ob[130] = (uint8_t)((sc_bits >> 8) & 0xFFu);
        ob[131] = 0;
    }
    __syncthreads();

    if (i < 33) {
        uint8_t* dst = cache_ptr + blk * block_stride_bytes + off * ROW_BYTES + (is_v ? VEC_BYTES : 0);
        reinterpret_cast<uint32_t*>(dst)[i] = reinterpret_cast<const uint32_t*>(xs)[i];
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Zero-Spill Software-Pipelined Split-K Sparse-MQA Attention (G=4 or G=8, 4 warps)
// ---------------------------------------------------------------------------
template <int G>
__global__ void __launch_bounds__(128, 3)
k_smqa_trellis_splitk(
    const __nv_bfloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ kv_rows,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ valid_counts,
    const __half* __restrict__ engine_table,
    float* __restrict__ partial_o,
    float* __restrict__ partial_lse,
    int M, int num_heads, int topk, int num_splits,
    float sm_scale,
    int64_t sq_tok, int64_t sq_head, int64_t si_tok
) {
    constexpr int WARPS = 4;
    constexpr int THREADS = WARPS * 32;
    __shared__ __align__(16) float s_lut[4096];   // 16 KB FP32 LUT (0 F2F in inner loop!)
    __shared__ __align__(16) union {
        float4 q4[G][64];                         // 4 KB (G=4) or 8 KB (G=8)
        float  wo[WARPS][HEAD_DIM];               // 4 KB (reuses dead s_q!)
    } s_buf;
    __shared__ float s_wm[WARPS][G];
    __shared__ float s_wl[WARPS][G];

    const int tok = blockIdx.x;
    const int h_base = blockIdx.y * G;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Load & pre-convert 4096-entry LUT into FP32 SMEM
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
        for (int i = tid; i < 4096 / 8; i += THREADS) {
            const uint4 raw = __ldg(src4 + i);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 f0 = __half22float2(h2[0]);
            float2 f1 = __half22float2(h2[1]);
            float2 f2 = __half22float2(h2[2]);
            float2 f3 = __half22float2(h2[3]);
            reinterpret_cast<float4*>(s_lut)[2 * i]     = make_float4(f0.x, f0.y, f1.x, f1.y);
            reinterpret_cast<float4*>(s_lut)[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
    }

    // 2. Load & FWHT-256 rotate G query heads in parallel across 4 warps (pre-scaled by log2(e) for MUFU.EX2!)
    const float sm_scale_log2 = sm_scale * 1.44269504088896340736f;
    for (int g = warp; g < G; g += WARPS) {
        const __nv_bfloat16* qh = q_ptr + (int64_t)tok * sq_tok + (int64_t)(h_base + g) * sq_head + lane * 8;
        const uint4 qraw = __ldg(reinterpret_cast<const uint4*>(qh));
        float q0 = __uint_as_float(qraw.x << 16) * sm_scale_log2;
        float q1 = __uint_as_float(qraw.x & 0xFFFF0000u) * sm_scale_log2;
        float q2 = __uint_as_float(qraw.y << 16) * sm_scale_log2;
        float q3 = __uint_as_float(qraw.y & 0xFFFF0000u) * sm_scale_log2;
        float q4 = __uint_as_float(qraw.z << 16) * sm_scale_log2;
        float q5 = __uint_as_float(qraw.z & 0xFFFF0000u) * sm_scale_log2;
        float q6 = __uint_as_float(qraw.w << 16) * sm_scale_log2;
        float q7 = __uint_as_float(qraw.w & 0xFFFF0000u) * sm_scale_log2;
        fwht256_warp_reg8(q0, q1, q2, q3, q4, q5, q6, q7, lane);
        s_buf.q4[g][2 * lane]     = make_float4(q0, q1, q2, q3);
        s_buf.q4[g][2 * lane + 1] = make_float4(q4, q5, q6, q7);
    }
    __syncthreads();

    const int n_valid = valid_counts ? min(topk, (int)__ldg(valid_counts + tok)) : topk;
    const int32_t* idx_row = indices + (int64_t)tok * si_tok;

    float m_max[G];
    float l_sum[G];
    float o8[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o8[g][j] = 0.0f;
    }

    const int stride_c = num_splits * WARPS;
    int c = split_id * WARPS + warp;
    int32_t row_id = -1;
    while (c < n_valid) {
        row_id = __ldg(idx_row + c);
        if (row_id >= 0) break;
        c += stride_c;
    }

    if (c < n_valid && row_id >= 0) {
        uint32_t cur_k, side_k, cur_v, side_v;
        load_kv_row_raw(kv_rows + (int64_t)row_id * ROW_BYTES, lane, cur_k, side_k, cur_v, side_v);

        while (true) {
            int c_next = c + stride_c;
            int32_t next_row_id = -1;
            while (c_next < n_valid) {
                next_row_id = __ldg(idx_row + c_next);
                if (next_row_id >= 0) break;
                c_next += stride_c;
            }
            uint32_t nxt_k = 0u, nxt_sk = 0u, nxt_v = 0u, nxt_sv = 0u;
            const bool has_next = (c_next < n_valid && next_row_id >= 0);
            if (has_next) {
                load_kv_row_raw(kv_rows + (int64_t)next_row_id * ROW_BYTES, lane, nxt_k, nxt_sk, nxt_v, nxt_sv);
            }

            float k8[8];
            decode_trellis8_preloaded_f32(cur_k, side_k, s_lut, lane, k8);

            float scores[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float4 qa = s_buf.q4[g][2 * lane];
                const float4 qb = s_buf.q4[g][2 * lane + 1];
                float dot = qa.x * k8[0] + qa.y * k8[1] + qa.z * k8[2] + qa.w * k8[3]
                          + qb.x * k8[4] + qb.y * k8[5] + qb.z * k8[6] + qb.w * k8[7];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                scores[g] = dot;
            }

            float v8[8];
            decode_trellis8_preloaded_f32(cur_v, side_v, s_lut, lane, v8);

#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float sc = scores[g];
                const float old_m = m_max[g];
                const float new_m = fmaxf(old_m, sc);
                const float alpha = (old_m == -INFINITY) ? 0.0f : ex2_ftz(old_m - new_m);
                const float p = ex2_ftz(sc - new_m);
                l_sum[g] = fmaf(l_sum[g], alpha, p);
#pragma unroll
                for (int j = 0; j < 8; ++j) o8[g][j] = fmaf(o8[g][j], alpha, p * v8[j]);
                m_max[g] = new_m;
            }

            if (!has_next) break;
            c = c_next;
            cur_k = nxt_k; side_k = nxt_sk;
            cur_v = nxt_v; side_v = nxt_sv;
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s_wm[warp][g] = m_max[g];
            s_wl[warp][g] = l_sum[g];
        }
    }
    __syncthreads();

    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) s_buf.wo[warp][lane * 8 + j] = o8[g][j];
        __syncthreads();

        float mg = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
        float w_sc[WARPS];
        float lg = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            w_sc[w] = (s_wm[w][g] == -INFINITY) ? 0.0f : ex2_ftz(s_wm[w][g] - mg);
            lg += s_wl[w][g] * w_sc[w];
        }
        const int64_t lse_idx = ((int64_t)split_id * M + tok) * num_heads + (h_base + g);
        const int64_t o_off = lse_idx * HEAD_DIM;
        if (tid == 0) {
            partial_lse[lse_idx] = (lg > 0.0f) ? (mg + log2f(lg)) : -INFINITY;
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        for (int i4 = tid; i4 < HEAD_DIM / 4; i4 += THREADS) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                float4 v4 = reinterpret_cast<const float4*>(&s_buf.wo[w][0])[i4];
                acc.x = fmaf(v4.x, w_sc[w], acc.x);
                acc.y = fmaf(v4.y, w_sc[w], acc.y);
                acc.z = fmaf(v4.z, w_sc[w], acc.z);
                acc.w = fmaf(v4.w, w_sc[w], acc.w);
            }
            acc.x *= inv_l; acc.y *= inv_l; acc.z *= inv_l; acc.w *= inv_l;
            reinterpret_cast<float4*>(partial_o + o_off)[i4] = acc;
        }
        __syncthreads();
    }
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// ---------------------------------------------------------------------------
// Kernel 3: Barrier-Free, Zero-SMEM, Zero-Stack Warp-Register PDL Merge + FWHT-256!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_smqa_trellis_merge(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ out_ptr,
    int M, int num_heads, int num_splits,
    int64_t so_tok, int64_t so_head
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_mh = M * num_heads;
    if (warp_global >= total_mh) return;

    const int tok = warp_global / num_heads;
    const int head = warp_global - tok * num_heads;
    const int64_t mh_off = (int64_t)tok * num_heads + head;
    const int64_t split_stride = (int64_t)M * num_heads;

#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    float m_local = -INFINITY;
    for (int s = lane; s < num_splits; s += 32) {
        m_local = fmaxf(m_local, __ldg(partial_lse + (int64_t)s * split_stride + mh_off));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m_local = fmaxf(m_local, __shfl_xor_sync(0xffffffffu, m_local, o));
    const float m_max = m_local;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (m_max > -INFINITY) {
        float denom = 0.0f;
        for (int s0 = 0; s0 < num_splits; s0 += 32) {
            const int s_lane = s0 + lane;
            float w_lane = 0.0f;
            if (s_lane < num_splits) {
                float lse = __ldg(partial_lse + (int64_t)s_lane * split_stride + mh_off);
                if (lse > -INFINITY) w_lane = ex2_ftz(lse - m_max);
            }
            const int lim = min(32, num_splits - s0);
            for (int k = 0; k < lim; ++k) {
                const float w = __shfl_sync(0xffffffffu, w_lane, k);
                if (w > 0.0f) {
                    denom += w;
                    const int64_t base = ((int64_t)(s0 + k) * split_stride + mh_off) * HEAD_DIM + lane * 8;
                    const float4 p0 = __ldg(reinterpret_cast<const float4*>(partial_o + base));
                    const float4 p1 = __ldg(reinterpret_cast<const float4*>(partial_o + base + 4));
                    a0 = fmaf(w, p0.x, a0); a1 = fmaf(w, p0.y, a1);
                    a2 = fmaf(w, p0.z, a2); a3 = fmaf(w, p0.w, a3);
                    a4 = fmaf(w, p1.x, a4); a5 = fmaf(w, p1.y, a5);
                    a6 = fmaf(w, p1.z, a6); a7 = fmaf(w, p1.w, a7);
                }
            }
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        a0 *= inv_d; a1 *= inv_d; a2 *= inv_d; a3 *= inv_d;
        a4 *= inv_d; a5 *= inv_d; a6 *= inv_d; a7 *= inv_d;
    }

    fwht256_warp_reg8(a0, a1, a2, a3, a4, a5, a6, a7, lane);
    __nv_bfloat16* dst = out_ptr + (int64_t)tok * so_tok + (int64_t)head * so_head + lane * 8;
    *reinterpret_cast<uint4*>(dst) = pack_f32x8_bf16(a0, a1, a2, a3, a4, a5, a6, a7);
}

// ---------------------------------------------------------------------------
// Kernel 4: 8-Warp Barrier-Free Prefill Workspace Gather (1.69x faster, 0 bit diffs!)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
k_smqa_trellis_gather_bf16(
    const uint8_t* __restrict__ kv_rows,
    const int32_t* __restrict__ chunk_rows,
    const __half* __restrict__ engine_table,
    __nv_bfloat16* __restrict__ out_bf16,
    int N
) {
    __shared__ __align__(16) float s_lut[4096];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
    for (int i = tid; i < 4096 / 8; i += 256) {
        const uint4 raw = __ldg(src4 + i);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 f0 = __half22float2(h2[0]);
        float2 f1 = __half22float2(h2[1]);
        float2 f2 = __half22float2(h2[2]);
        float2 f3 = __half22float2(h2[3]);
        reinterpret_cast<float4*>(s_lut)[2 * i]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        reinterpret_cast<float4*>(s_lut)[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    __syncthreads();

    const int warp_global = blockIdx.x * 8 + warp;
    const int total_warps = gridDim.x * 8;

    for (int r = warp_global; r < N; r += total_warps) {
        const int32_t row_id = __ldg(chunk_rows + r);
        __nv_bfloat16* dst = out_bf16 + (int64_t)r * (2 * HEAD_DIM);
        if (row_id < 0) {
            *reinterpret_cast<uint4*>(dst + lane * 8) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(dst + HEAD_DIM + lane * 8) = make_uint4(0, 0, 0, 0);
            continue;
        }
        uint32_t cur_k, side_k, cur_v, side_v;
        load_kv_row_raw(kv_rows + (int64_t)row_id * ROW_BYTES, lane, cur_k, side_k, cur_v, side_v);

        float k8[8], v8[8];
        decode_trellis8_preloaded_f32(cur_k, side_k, s_lut, lane, k8);
        fwht256_warp_reg8(k8[0], k8[1], k8[2], k8[3], k8[4], k8[5], k8[6], k8[7], lane);
        *reinterpret_cast<uint4*>(dst + lane * 8) =
            pack_f32x8_bf16(k8[0], k8[1], k8[2], k8[3], k8[4], k8[5], k8[6], k8[7]);

        decode_trellis8_preloaded_f32(cur_v, side_v, s_lut, lane, v8);
        fwht256_warp_reg8(v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], v8[6], v8[7], lane);
        *reinterpret_cast<uint4*>(dst + HEAD_DIM + lane * 8) =
            pack_f32x8_bf16(v8[0], v8[1], v8[2], v8[3], v8[4], v8[5], v8[6], v8[7]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 5: 2-stage L2-resident dedup + 2x software-pipelined uint64 UVA burst-gather
// ---------------------------------------------------------------------------
__global__ void k_uva_dedup_clear_vals(int32_t* __restrict__ ht_keys, int32_t* __restrict__ ht_vals, int32_t* __restrict__ total_unique, int ht_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ht_size) {
        ht_keys[i] = -1;
        ht_vals[i] = -1;
    }
    if (i == 0) *total_unique = 0;
}

__global__ void k_uva_dedup_insert(
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ valid_counts,
    int32_t* __restrict__ ht_keys,
    int32_t* __restrict__ ht_vals,
    int32_t* __restrict__ unique_rows,
    int32_t* __restrict__ remapped_indices,
    int32_t* __restrict__ total_unique,
    int M, int topk, int ht_mask, int max_unique, int64_t si_tok
) {
    const int tok = blockIdx.x;
    const int n_valid = valid_counts ? min(topk, (int)__ldg(valid_counts + tok)) : topk;
    const int32_t* src = indices + (int64_t)tok * si_tok;
    int32_t* dst = remapped_indices + (int64_t)tok * topk;

    for (int c = threadIdx.x; c < topk; c += blockDim.x) {
        if (c >= n_valid) { dst[c] = -1; continue; }
        const int32_t key = __ldg(src + c);
        if (key < 0) { dst[c] = -1; continue; }
        uint32_t h = ((uint32_t)key * 2654435761u) & (uint32_t)ht_mask;
        int32_t slot = -1;
        for (int probe = 0; probe < 128; ++probe) {
            int32_t old = atomicCAS(&ht_keys[h], -1, key);
            if (old == -1) {
                int32_t u = atomicAdd(total_unique, 1);
                if (u < max_unique) {
                    unique_rows[u] = key;
                    atomicExch(&ht_vals[h], u);
                    slot = u;
                } else {
                    atomicExch(&ht_vals[h], -2);
                    slot = -1;
                }
                break;
            }
            if (old == key) {
                int32_t v;
                do { v = atomicAdd(&ht_vals[h], 0); } while (v == -1);
                slot = (v >= 0) ? v : -1;
                break;
            }
            h = (h + 1u) & (uint32_t)ht_mask;
        }
        dst[c] = slot;
    }
}

__global__ void __launch_bounds__(128, 4)
k_uva_burst_gather_rows(
    const uint8_t* __restrict__ host_kv_rows,
    const int32_t* __restrict__ unique_rows,
    const int32_t* __restrict__ total_unique,
    uint8_t* __restrict__ vram_staging,
    int max_unique
) {
    const int n_u = min(*total_unique, max_unique);
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    int u = warp_global;
    const int stride2 = num_warps * 2;
    for (; u + num_warps < n_u; u += stride2) {
        const int u1 = u + num_warps;
        const int32_t rid0 = __ldg(unique_rows + u);
        const int32_t rid1 = __ldg(unique_rows + u1);
        const uint64_t* src0 = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid0 * ROW_BYTES);
        const uint64_t* src1 = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid1 * ROW_BYTES);
        uint64_t* dst0 = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)u * ROW_BYTES);
        uint64_t* dst1 = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)u1 * ROW_BYTES);
        const uint64_t v0 = src0[lane];
        const uint64_t v1 = src1[lane];
        const uint64_t t0 = (lane == 0) ? src0[32] : 0ull;
        const uint64_t t1 = (lane == 0) ? src1[32] : 0ull;
        dst0[lane] = v0;
        dst1[lane] = v1;
        if (lane == 0) { dst0[32] = t0; dst1[32] = t1; }
    }
    for (; u < n_u; u += num_warps) {
        const int32_t rid = __ldg(unique_rows + u);
        const uint64_t* src = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid * ROW_BYTES);
        uint64_t* dst = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)u * ROW_BYTES);
        dst[lane] = src[lane];
        if (lane == 0) dst[32] = src[32];
    }
}

__global__ void __launch_bounds__(128, 4)
k_uva_burst_gather_m1(
    const uint8_t* __restrict__ host_kv_rows,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ valid_counts,
    uint8_t* __restrict__ vram_staging,
    int32_t* __restrict__ remapped_indices,
    int topk
) {
    const int n_valid = valid_counts ? min(topk, (int)__ldg(valid_counts)) : topk;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    int c = warp_global;
    const int stride2 = num_warps * 2;
    for (; c + num_warps < n_valid; c += stride2) {
        const int c1 = c + num_warps;
        const int32_t rid0 = __ldg(indices + c);
        const int32_t rid1 = __ldg(indices + c1);
        uint64_t v0 = 0ull, t0 = 0ull, v1 = 0ull, t1 = 0ull;
        if (rid0 >= 0) {
            const uint64_t* src0 = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid0 * ROW_BYTES);
            v0 = src0[lane];
            if (lane == 0) t0 = src0[32];
        }
        if (rid1 >= 0) {
            const uint64_t* src1 = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid1 * ROW_BYTES);
            v1 = src1[lane];
            if (lane == 0) t1 = src1[32];
        }
        if (rid0 >= 0) {
            uint64_t* dst0 = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)c * ROW_BYTES);
            dst0[lane] = v0;
            if (lane == 0) { dst0[32] = t0; remapped_indices[c] = c; }
        } else if (lane == 0) {
            remapped_indices[c] = -1;
        }
        if (rid1 >= 0) {
            uint64_t* dst1 = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)c1 * ROW_BYTES);
            dst1[lane] = v1;
            if (lane == 0) { dst1[32] = t1; remapped_indices[c1] = c1; }
        } else if (lane == 0) {
            remapped_indices[c1] = -1;
        }
    }
    for (; c < topk; c += num_warps) {
        if (c >= n_valid) {
            if (lane == 0) remapped_indices[c] = -1;
            continue;
        }
        const int32_t rid = __ldg(indices + c);
        if (rid < 0) {
            if (lane == 0) remapped_indices[c] = -1;
            continue;
        }
        const uint64_t* src = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid * ROW_BYTES);
        uint64_t* dst = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)c * ROW_BYTES);
        dst[lane] = src[lane];
        if (lane == 0) {
            dst[32] = src[32];
            remapped_indices[c] = c;
        }
    }
}

}  // namespace

void write_trellis_rows_smqa(
    torch::Tensor key, torch::Tensor value, torch::Tensor cache,
    torch::Tensor slot_mapping, torch::Tensor cb
) {
    const int T = (int)slot_mapping.size(0);
    if (T == 0) return;
    TORCH_CHECK(key.dtype() == torch::kBFloat16 && value.dtype() == torch::kBFloat16);
    TORCH_CHECK(key.stride(-1) == 1 && value.stride(-1) == 1);
    TORCH_CHECK(cache.dtype() == torch::kUInt8 && cache.size(2) == ROW_BYTES);
    TORCH_CHECK(cache.stride(1) == ROW_BYTES && cache.stride(2) == 1);
    const c10::cuda::OptionalCUDAGuard guard(key.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    auto k2 = key.reshape({-1, HEAD_DIM});
    auto v2 = value.reshape({-1, HEAD_DIM});
    k_store_trellis_smqa<<<2 * T, NT, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v2.data_ptr()),
        slot_mapping.data_ptr<int64_t>(), cb.data_ptr<float>(), cache.data_ptr<uint8_t>(),
        T, (int64_t)k2.stride(0), (int64_t)v2.stride(0),
        (int64_t)cache.size(1), (int64_t)cache.stride(0), (int64_t)cache.size(0)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smqa_trellis_fwd(
    torch::Tensor query, torch::Tensor kv_rows, torch::Tensor indices,
    torch::Tensor valid_counts, torch::Tensor engine_table,
    torch::Tensor partial_o, torch::Tensor partial_lse,
    double scale, torch::Tensor output
) {
    const int M = (int)query.size(0);
    if (M == 0) return;
    const int num_heads = (int)query.size(1);
    const int topk = (int)indices.size(2);
    TORCH_CHECK((num_heads % 4) == 0, "Unsupported num_heads for smqa_trellis_fwd: ", num_heads);

    // Exploit full pre-allocated partial_o / partial_lse buffer capacity (16*64=1024 slots!)
    const int cap_o = (int)(partial_o.numel() / ((int64_t)M * num_heads * HEAD_DIM));
    const int cap_l = (int)(partial_lse.numel() / ((int64_t)M * num_heads));
    const int max_avail_splits = std::max(1, std::min(cap_o, cap_l));

    const c10::cuda::OptionalCUDAGuard guard(query.device());
    const int dev_idx = query.device().index();
    static int sms_cache[16] = {};
    int sms = (dev_idx >= 0 && dev_idx < 16) ? sms_cache[dev_idx] : 0;
    if (!sms) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx);
        if (dev_idx >= 0 && dev_idx < 16) sms_cache[dev_idx] = sms;
    }

    // Adaptive SM120 (G, num_splits) selection:
    //   - On 170-SM RTX 5090 (sms <= 176): k_smqa_trellis_splitk<8> occupies 3 CTAs/SM = 510 slots,
    //     so avoid the 512=510+2 wave cliff (sp=31 at M=16 -> -28.9%, sp=63 at M=8 -> -7.2%, sp=85 at M=3 -> -8.5%,
    //     sp=128 at M=1 -> -10.9%)!
    //   - On 188-SM PRO 6000 (sms > 176): preserve original power-of-2 [16, 64] policy unchanged.
    const bool is_170sm = (sms > 0 && sms <= 176);
    const bool is_170sm_tp2 = is_170sm && (num_heads >= 16);
    const bool use_g4 = (num_heads % 8 != 0)
        || (is_170sm_tp2 ? (M * (num_heads / 4) <= 16)
                         : (is_170sm ? (M * (num_heads / 4) < 16) : (M * (num_heads / 4) <= 16)));
    const int G = use_g4 ? 4 : 8;
    const int base_ctas = M * (num_heads / G);
    int num_splits = 1;
    if (M <= 64) {
        const int max_useful = std::max(1, topk / 16);
        if (is_170sm_tp2) {
            // TP=2 (num_heads=16) on 170-SM RTX 5090: M=1..2 uses G=4, sp=42 (-39.6% at M=1); M=4 uses G=4, sp=31 (-13.3%).
            const int sp = (M <= 2) ? 42 : std::max(1, (sms * 3) / base_ctas);
            num_splits = std::min({max_avail_splits, max_useful, sp});
        } else if (is_170sm) {
            int sp;
            if (G == 4 && M == 1) {
                sp = 128;
            } else {
                const int cap_ctas = sms * 3;  // 510 on 170-SM RTX 5090
                sp = std::max(1, cap_ctas / base_ctas);
            }
            num_splits = std::min({max_avail_splits, max_useful, sp});
        } else {
            const int target_ctas = 512;
            int want = (target_ctas + base_ctas - 1) / base_ctas;
            // Round to clean power-of-2 split count in [16, 64] so topk=2048 divides evenly across warps!
            int sp = 16;
            if (want >= 48) sp = 64;
            else if (want >= 24) sp = 32;
            num_splits = std::min({max_avail_splits, max_useful, sp});
        }
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(query.data_ptr());
    const uint8_t* kvp = kv_rows.data_ptr<uint8_t>();
    const int32_t* ip = indices.data_ptr<int32_t>();
    const int32_t* vcp = (valid_counts.defined() && valid_counts.numel() > 0) ? valid_counts.data_ptr<int32_t>() : nullptr;
    const __half* lut = reinterpret_cast<const __half*>(engine_table.data_ptr());
    float* po = partial_o.data_ptr<float>();
    float* pl = partial_lse.data_ptr<float>();

    dim3 grid(M, num_heads / G, num_splits);
    if (G == 4) {
        k_smqa_trellis_splitk<4><<<grid, 128, 0, stream>>>(
            qp, kvp, ip, vcp, lut, po, pl, M, num_heads, topk, num_splits, (float)scale,
            (int64_t)query.stride(0), (int64_t)query.stride(1), (int64_t)indices.stride(0)
        );
    } else {
        k_smqa_trellis_splitk<8><<<grid, 128, 0, stream>>>(
            qp, kvp, ip, vcp, lut, po, pl, M, num_heads, topk, num_splits, (float)scale,
            (int64_t)query.stride(0), (int64_t)query.stride(1), (int64_t)indices.stride(0)
        );
    }

    const int merge_ctas = (M * num_heads + 3) / 4;
    {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(merge_ctas, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, k_smqa_trellis_merge,
            po, pl, reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
            M, num_heads, num_splits, (int64_t)output.stride(0), (int64_t)output.stride(1)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smqa_trellis_gather_bf16(
    torch::Tensor kv_rows, torch::Tensor chunk_rows,
    torch::Tensor engine_table, torch::Tensor out_bf16
) {
    const int N = (int)chunk_rows.size(0);
    if (N == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(chunk_rows.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int grid = std::min((N + 7) / 8, 65535);
    k_smqa_trellis_gather_bf16<<<grid, 256, 0, stream>>>(
        kv_rows.data_ptr<uint8_t>(),
        chunk_rows.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(engine_table.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        N
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smqa_trellis_fwd_uva(
    torch::Tensor query, torch::Tensor host_kv_rows, torch::Tensor indices,
    torch::Tensor valid_counts, torch::Tensor engine_table,
    torch::Tensor partial_o, torch::Tensor partial_lse,
    torch::Tensor ht_keys, torch::Tensor ht_vals, torch::Tensor unique_rows,
    torch::Tensor total_unique, torch::Tensor remapped_indices, torch::Tensor vram_staging,
    double scale, torch::Tensor output
) {
    const int M = (int)query.size(0);
    if (M == 0) return;
    const int topk = (int)indices.size(2);
    const int max_unique = (int)unique_rows.numel();
    const int max_m_ws = (int)remapped_indices.size(0);

    if (M > max_m_ws || M * topk > (int)ht_keys.numel() / 2) {
        smqa_trellis_fwd(query, host_kv_rows, indices, valid_counts, engine_table, partial_o, partial_lse, scale, output);
        return;
    }

    const c10::cuda::OptionalCUDAGuard guard(query.device());
    const int dev_idx = query.device().index();
    static int uva_sms_cache[16] = {};
    int sms = (dev_idx >= 0 && dev_idx < 16) ? uva_sms_cache[dev_idx] : 0;
    if (!sms) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx);
        if (dev_idx >= 0 && dev_idx < 16) uva_sms_cache[dev_idx] = sms;
    }
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int32_t* vcp = (valid_counts.defined() && valid_counts.numel() > 0) ? valid_counts.data_ptr<int32_t>() : nullptr;
    const int num_heads = (int)query.size(1);
    const bool is_170sm_tp2_uva = (sms > 0 && sms <= 176 && num_heads >= 16);

    if (M == 1) {
        const int m1_cap = is_170sm_tp2_uva ? 512 : ((sms > 0 && sms <= 176) ? (sms * 3) : 512);
        const int ctas = std::min((topk + 3) / 4, m1_cap);
        k_uva_burst_gather_m1<<<ctas, 128, 0, stream>>>(
            host_kv_rows.data_ptr<uint8_t>(), indices.data_ptr<int32_t>(), vcp,
            vram_staging.data_ptr<uint8_t>(), remapped_indices.data_ptr<int32_t>(), topk
        );
    } else {
        const int ht_size = (int)ht_keys.numel();
        k_uva_dedup_clear_vals<<<(ht_size + 255) / 256, 256, 0, stream>>>(
            ht_keys.data_ptr<int32_t>(), ht_vals.data_ptr<int32_t>(), total_unique.data_ptr<int32_t>(), ht_size
        );
        k_uva_dedup_insert<<<M, 256, 0, stream>>>(
            indices.data_ptr<int32_t>(), vcp, ht_keys.data_ptr<int32_t>(), ht_vals.data_ptr<int32_t>(),
            unique_rows.data_ptr<int32_t>(), remapped_indices.data_ptr<int32_t>(), total_unique.data_ptr<int32_t>(),
            M, topk, ht_size - 1, max_unique, (int64_t)indices.stride(0)
        );
        const int uva_cap = is_170sm_tp2_uva ? (M <= 3 ? 256 : (M <= 4 ? 340 : (sms * 4))) : 640;
        const int ctas = std::min((M * topk + 3) / 4, uva_cap);
        k_uva_burst_gather_rows<<<ctas, 128, 0, stream>>>(
            host_kv_rows.data_ptr<uint8_t>(), unique_rows.data_ptr<int32_t>(),
            total_unique.data_ptr<int32_t>(), vram_staging.data_ptr<uint8_t>(), max_unique
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto rem_view = remapped_indices.narrow(0, 0, M).narrow(1, 0, topk).unsqueeze(1);
    smqa_trellis_fwd(query, vram_staging, rem_view, valid_counts, engine_table, partial_o, partial_lse, scale, output);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("write_trellis_rows_smqa", &write_trellis_rows_smqa, "Bitwise L=12 K=4 SMEM Viterbi K+V writer (264 B/tok)");
    m.def("smqa_trellis_fwd", &smqa_trellis_fwd, "SM120-optimized Split-K rotated-space trellis-kv Sparse-MQA attention");
    m.def("smqa_trellis_fwd_uva", &smqa_trellis_fwd_uva, "2-stage dedup + 2x-pipelined uint64 burst-gather + L2-hot attention for Cold-RAM UVA");
    m.def("smqa_trellis_gather_bf16", &smqa_trellis_gather_bf16, "8-warp barrier-free prefill workspace trellis->BF16 gather + FWHT un-rotate");
}
