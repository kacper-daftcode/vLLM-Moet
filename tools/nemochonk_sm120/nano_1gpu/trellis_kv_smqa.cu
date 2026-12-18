// SPDX-License-Identifier: Apache-2.0
// trellis_kv_smqa.cu — 4-bit L=12 trellis-coded KV cache (lloyd_kv12a, head_dim=256, n_kv_heads=1)
// for Mistral 5 Sparse-MQA (NemoChonk-Nano-95B-A7B, 8+1 DSA layers, 264 B/token = 2.00x smaller than FP8!).
//
// Row layout per token (264 bytes contiguous):
//   bytes [  0..131] : K trellis vector (128 symbol bytes + 4-byte side [prefix, fp16_rms, pad])
//   bytes [132..263] : V trellis vector (128 symbol bytes + 4-byte side [prefix, fp16_rms, pad])
//
// Kernels (CUDA-graph safe, works on BOTH GPU VRAM and NUMA-local pinned Host RAM UVA):
//   1. k_store_trellis_smqa       : fused 36.3 KB SMEM FWHT-256 + RMS + exact L=12 K=4 Viterbi -> 264 B/tok
//   2. k_smqa_trellis_splitk      : Split-K rotated-space attention (G=8 head groups amortized over 16 heads)
//   3. k_smqa_trellis_merge       : Split-K LSE combine + FWHT-256 un-rotate -> BF16 output
//   4. k_smqa_trellis_gather_bf16 : fast prefill workspace decode + FWHT-256 un-rotate -> [N, 1, 512] BF16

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

// In-CTA normalized Sylvester FWHT-256 (self-inverse; smem must NOT be __restrict__ for nvcc 13)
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

// 1-warp (32 lanes, 8 consecutive elements per lane) exact normalized Sylvester FWHT-256 in REGISTERS!
// Zero SMEM traffic, ZERO __syncthreads()!
// Lane l holds elements [8*l + 0 .. 8*l + 7]:
//   - strides 1, 2, 4: purely in-register butterflies across the 8 elements!
//   - strides 8, 16, 32, 64, 128: __shfl_xor_sync across lanes (mask = 1, 2, 4, 8, 16)!
__device__ __forceinline__ void fwht256_warp_reg(float (&v)[8], int lane) {
    // stride 1 (bit 0)
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j] = a + b;
        v[j + 1] = a - b;
    }
    // stride 2 (bit 1)
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
        float a0 = v[j], b0 = v[j + 2], a1 = v[j + 1], b1 = v[j + 3];
        v[j] = a0 + b0; v[j + 2] = a0 - b0;
        v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
    }
    // stride 4 (bit 2)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = v[j], b = v[j + 4];
        v[j] = a + b;
        v[j + 4] = a - b;
    }
    // strides 8, 16, 32, 64, 128 -> lane xor masks 1, 2, 4, 8, 16
#pragma unroll
    for (int m = 1; m <= 16; m <<= 1) {
        const bool hi = (lane & m) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= 0.0625f;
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

// Coalesced 132 B warp decode (exact match to trellis_kv_qsa.cu::decode_trellis8_warp)
__device__ __forceinline__ void decode_trellis8_warp(
    const uint8_t* __restrict__ vec_ptr,
    const __half* __restrict__ s_lut,
    int lane,
    float (&out)[8]
) {
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(vec_ptr);
    const uint32_t cur = wptr[lane];
    uint32_t side = 0;
    if (lane == 0) side = wptr[32];
    side = __shfl_sync(0xffffffffu, side, 0);

    const uint32_t prev_word = __shfl_up_sync(0xffffffffu, cur, 1);
    const uint32_t prev_byte = (lane == 0) ? (side & 0xFFu) : (prev_word >> 24);
    const uint16_t sc_bits = (uint16_t)((side >> 8) & 0xFFFFu);
    const float scale = __half2float(*reinterpret_cast<const __half*>(&sc_bits));

    const uint64_t win = (static_cast<uint64_t>(cur) << 8) | static_cast<uint64_t>(prev_byte);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t st = static_cast<uint32_t>(win >> (4 * j)) & 0xFFFu;
        out[j] = __half2float(s_lut[st]) * scale;
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused 36.3 KB SMEM K+V Viterbi Encoder -> [num_blocks, page_size, 264]
// Grid: (2 * num_tokens), Block: 256 threads. Bitwise identical to trellis-kv reference!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(NT, 2)
k_store_trellis_smqa(
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ cb,
    uint8_t* __restrict__ cache_ptr,     // [num_blocks, page_size, 264]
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

    const int64_t slot = slot_mapping[tok];
    if (slot < 0) return;
    const int64_t blk = slot / page_size;
    if (blk >= num_blocks) return;
    const int64_t off = slot - blk * page_size;

    const __nv_bfloat16* src = is_v ? (v_ptr + (int64_t)tok * v_stride_tok) : (k_ptr + (int64_t)tok * k_stride_tok);
    float y = fwht256_thread(__bfloat162float(src[i]), xs, i);

    // Per-vector fp16 RMS scale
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
    for (int j = 0; j < 16; ++j) cbv[j] = cb[(j << SH) | i];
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
// Kernel 2: Split-K Rotated-Space Sparse-MQA Attention (G=8 or 4 heads/CTA, 4 warps = 128 threads)
// Grid: (M, num_heads / G, num_splits)
// ---------------------------------------------------------------------------
template <int G>
__global__ void __launch_bounds__(128, 3)
k_smqa_trellis_splitk(
    const __nv_bfloat16* __restrict__ q_ptr,     // [M, num_heads, 256]
    const uint8_t* __restrict__ kv_rows,         // [total_rows, 264] (VRAM or Host-RAM UVA!)
    const int32_t* __restrict__ indices,         // [M, topk] (-1 padded)
    const int32_t* __restrict__ valid_counts,    // [M] or nullptr
    const __half* __restrict__ engine_table,     // [4096]
    float* __restrict__ partial_o,               // [num_splits, M, num_heads, 256]
    float* __restrict__ partial_lse,             // [num_splits, M, num_heads]
    int M, int num_heads, int topk, int num_splits,
    float sm_scale,
    int64_t sq_tok, int64_t sq_head, int64_t si_tok
) {
    constexpr int WARPS = 4;
    constexpr int THREADS = WARPS * 32;
    __shared__ __half s_lut[4096];               // 8 KB
    __shared__ float s_q[G][HEAD_DIM];           // 8 KB (G=8)
    __shared__ float s_wm[WARPS][G];
    __shared__ float s_wl[WARPS][G];
    __shared__ float s_wo[WARPS][HEAD_DIM];      // 4 KB (total ~20.5 KB -> 4 CTA/SM!)

    const int tok = blockIdx.x;
    const int h_base = blockIdx.y * G;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 1. Load 8 KB engine_table into SMEM
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
        uint4* dst4 = reinterpret_cast<uint4*>(s_lut);
        for (int i = tid; i < 4096 / 8; i += THREADS) dst4[i] = src4[i];
    }

    // 2. Load & FWHT-256 rotate G query heads in parallel across the 4 warps (0 barriers during FWHT!)
    for (int g = warp; g < G; g += WARPS) {
        const __nv_bfloat16* qh = q_ptr + (int64_t)tok * sq_tok + (int64_t)(h_base + g) * sq_head + lane * 8;
        float qr[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) qr[j] = __bfloat162float(qh[j]) * sm_scale;
        fwht256_warp_reg(qr, lane);
#pragma unroll
        for (int j = 0; j < 8; ++j) s_q[g][lane * 8 + j] = qr[j];
    }
    __syncthreads();

    const int n_valid = valid_counts ? min(topk, (int)valid_counts[tok]) : topk;
    const int32_t* idx_row = indices + (int64_t)tok * si_tok;

    // Online softmax state per head for this warp (each lane holds 8 dims of O!)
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

    // Load this lane's 8 elements of s_q[g] into registers for zero-SMEM-conflict dot products!
    float q8[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) q8[g][j] = s_q[g][lane * 8 + j];
    }

    const int stride_c = num_splits * WARPS;
    for (int c = split_id * WARPS + warp; c < n_valid; c += stride_c) {
        const int32_t row_id = idx_row[c];
        if (row_id < 0) continue;
        const uint8_t* row_ptr = kv_rows + (int64_t)row_id * ROW_BYTES;

        // Decode K once for all G heads!
        float k8[8];
        decode_trellis8_warp(row_ptr, s_lut, lane, k8);

        float scores[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) dot += q8[g][j] * k8[j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            scores[g] = dot;
        }

        // Decode V once for all G heads!
        float v8[8];
        decode_trellis8_warp(row_ptr + VEC_BYTES, s_lut, lane, v8);

#pragma unroll
        for (int g = 0; g < G; ++g) {
            float sc = scores[g];
            float new_m = fmaxf(m_max[g], sc);
            float alpha = (m_max[g] == -INFINITY) ? 0.0f : expf(m_max[g] - new_m);
            float p = expf(sc - new_m);
            l_sum[g] = l_sum[g] * alpha + p;
#pragma unroll
            for (int j = 0; j < 8; ++j) o8[g][j] = o8[g][j] * alpha + p * v8[j];
            m_max[g] = new_m;
        }
    }

    // Reduce across the 4 warps in this CTA into partial_o[split_id, tok, h_base+g] & partial_lse
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s_wm[warp][g] = m_max[g];
            s_wl[warp][g] = l_sum[g];
        }
    }
    __syncthreads();

    for (int g = 0; g < G; ++g) {
        // Write warp's unnormalized o8 into s_wo[warp][lane*8..+7]
#pragma unroll
        for (int j = 0; j < 8; ++j) s_wo[warp][lane * 8 + j] = o8[g][j];
        __syncthreads();

        float mg = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
        float w_sc[WARPS];
        float lg = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            w_sc[w] = (s_wm[w][g] == -INFINITY) ? 0.0f : expf(s_wm[w][g] - mg);
            lg += s_wl[w][g] * w_sc[w];
        }
        const int64_t lse_idx = ((int64_t)split_id * M + tok) * num_heads + (h_base + g);
        const int64_t o_off = lse_idx * HEAD_DIM;
        if (tid == 0) {
            partial_lse[lse_idx] = (lg > 0.0f) ? (mg + logf(lg)) : -INFINITY;
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        for (int i = tid; i < HEAD_DIM; i += THREADS) {
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) acc += s_wo[w][i] * w_sc[w];
            partial_o[o_off + i] = acc * inv_l;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Split-K Merge + FWHT-256 Un-rotate -> BF16 output [M, num_heads, 256]
// Grid: (M, num_heads), Block: 256 threads
// ---------------------------------------------------------------------------
__global__ void k_smqa_trellis_merge(
    const float* __restrict__ partial_o,     // [num_splits, M, num_heads, 256]
    const float* __restrict__ partial_lse,   // [num_splits, M, num_heads]
    __nv_bfloat16* __restrict__ out_ptr,     // [M, num_heads, 256]
    int M, int num_heads, int num_splits,
    int64_t so_tok, int64_t so_head
) {
    __shared__ float s_fwht[HEAD_DIM];
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    const int i = threadIdx.x;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float lse = partial_lse[((int64_t)s * M + tok) * num_heads + head];
        m_max = fmaxf(m_max, lse);
    }
    float denom = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int s = 0; s < num_splits; ++s) {
            int64_t base = ((int64_t)s * M + tok) * num_heads + head;
            float lse = partial_lse[base];
            if (lse > -INFINITY) {
                float w = expf(lse - m_max);
                denom += w;
                acc += w * partial_o[base * HEAD_DIM + i];
            }
        }
        acc = (denom > 0.0f) ? (acc / denom) : 0.0f;
    }

    // Un-rotate via self-inverse FWHT-256!
    float v = fwht256_thread(acc, s_fwht, i);
    out_ptr[(int64_t)tok * so_tok + (int64_t)head * so_head + i] = __float2bfloat16_rn(v);
}

// ---------------------------------------------------------------------------
// Kernel 4: Prefill Workspace Gather — decode N selected trellis rows + FWHT-256 -> [N, 1, 512] BF16
// Grid: min(N, 65535), Block: 256 threads
// ---------------------------------------------------------------------------
__global__ void k_smqa_trellis_gather_bf16(
    const uint8_t* __restrict__ kv_rows,     // [total_rows, 264]
    const int32_t* __restrict__ chunk_rows,  // [N]
    const __half* __restrict__ engine_table, // [4096]
    __nv_bfloat16* __restrict__ out_bf16,    // [N, 512] ([K(256) | V(256)])
    int N
) {
    __shared__ __half s_lut[4096];
    __shared__ float s_fwht[HEAD_DIM];
    const int tid = threadIdx.x;
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
        uint4* dst4 = reinterpret_cast<uint4*>(s_lut);
        for (int i = tid; i < 4096 / 8; i += 256) dst4[i] = src4[i];
    }
    __syncthreads();

    for (int r = blockIdx.x; r < N; r += gridDim.x) {
        const int32_t row_id = chunk_rows[r];
        __nv_bfloat16* dst = out_bf16 + (int64_t)r * (2 * HEAD_DIM);
        if (row_id < 0) {
            dst[tid] = __float2bfloat16_rn(0.0f);
            dst[HEAD_DIM + tid] = __float2bfloat16_rn(0.0f);
            continue;
        }
        const uint8_t* rp = kv_rows + (int64_t)row_id * ROW_BYTES;
        // Decode K with warp 0 -> s_fwht -> FWHT-256 with all 256 threads
        if (tid < 32) {
            float k8[8];
            decode_trellis8_warp(rp, s_lut, tid, k8);
#pragma unroll
            for (int j = 0; j < 8; ++j) s_fwht[tid * 8 + j] = k8[j];
        }
        __syncthreads();
        float kv_k = fwht256_thread(s_fwht[tid], s_fwht, tid);
        dst[tid] = __float2bfloat16_rn(kv_k);
        __syncthreads();

        // Decode V with warp 0 -> s_fwht -> FWHT-256 with all 256 threads
        if (tid < 32) {
            float v8[8];
            decode_trellis8_warp(rp + VEC_BYTES, s_lut, tid, v8);
#pragma unroll
            for (int j = 0; j < 8; ++j) s_fwht[tid * 8 + j] = v8[j];
        }
        __syncthreads();
        float kv_v = fwht256_thread(s_fwht[tid], s_fwht, tid);
        dst[HEAD_DIM + tid] = __float2bfloat16_rn(kv_v);
        __syncthreads();
    }
}

}  // namespace

void write_trellis_rows_smqa(
    torch::Tensor key,          // [T, 256] bf16
    torch::Tensor value,        // [T, 256] bf16
    torch::Tensor cache,        // [num_blocks, page_size, 264] uint8
    torch::Tensor slot_mapping, // [T] int64
    torch::Tensor cb            // [4096] fp32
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
        slot_mapping.data_ptr<int64_t>(),
        cb.data_ptr<float>(),
        cache.data_ptr<uint8_t>(),
        T,
        (int64_t)k2.stride(0),
        (int64_t)v2.stride(0),
        (int64_t)cache.size(1),
        (int64_t)cache.stride(0),
        (int64_t)cache.size(0)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smqa_trellis_fwd(
    torch::Tensor query,         // [M, num_heads, 256] bf16
    torch::Tensor kv_rows,       // [total_rows, 1, 264] uint8
    torch::Tensor indices,       // [M, 1, topk] int32
    torch::Tensor valid_counts,  // [M] int32
    torch::Tensor engine_table,  // [4096] fp16
    torch::Tensor partial_o,     // [max_splits, max_M, num_heads, 256] fp32
    torch::Tensor partial_lse,   // [max_splits, max_M, num_heads] fp32
    double scale,
    torch::Tensor output         // [M, num_heads, 256] bf16
) {
    const int M = (int)query.size(0);
    if (M == 0) return;
    const int num_heads = (int)query.size(1);
    const int topk = (int)indices.size(2);
    const int max_splits = (int)partial_o.size(0);
    int num_splits = (M <= 4) ? 16 : ((M <= 16) ? 8 : ((M <= 64) ? 4 : 1));
    num_splits = std::min(num_splits, max_splits);

    const c10::cuda::OptionalCUDAGuard guard(query.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(query.data_ptr());
    const uint8_t* kvp = kv_rows.data_ptr<uint8_t>();
    const int32_t* ip = indices.data_ptr<int32_t>();
    const int32_t* vcp = (valid_counts.defined() && valid_counts.numel() > 0) ? valid_counts.data_ptr<int32_t>() : nullptr;
    const __half* lut = reinterpret_cast<const __half*>(engine_table.data_ptr());
    float* po = partial_o.data_ptr<float>();
    float* pl = partial_lse.data_ptr<float>();

    if (num_heads % 8 == 0) {
        dim3 grid(M, num_heads / 8, num_splits);
        k_smqa_trellis_splitk<8><<<grid, 128, 0, stream>>>(
            qp, kvp, ip, vcp, lut, po, pl, M, num_heads, topk, num_splits, (float)scale,
            (int64_t)query.stride(0), (int64_t)query.stride(1), (int64_t)indices.stride(0)
        );
    } else if (num_heads % 4 == 0) {
        dim3 grid(M, num_heads / 4, num_splits);
        k_smqa_trellis_splitk<4><<<grid, 128, 0, stream>>>(
            qp, kvp, ip, vcp, lut, po, pl, M, num_heads, topk, num_splits, (float)scale,
            (int64_t)query.stride(0), (int64_t)query.stride(1), (int64_t)indices.stride(0)
        );
    } else {
        TORCH_CHECK(false, "Unsupported num_heads for smqa_trellis_fwd: ", num_heads);
    }

    dim3 mgrid(M, num_heads, 1);
    k_smqa_trellis_merge<<<mgrid, HEAD_DIM, 0, stream>>>(
        po, pl, reinterpret_cast<__nv_bfloat16*>(output.data_ptr()),
        M, num_heads, num_splits, (int64_t)output.stride(0), (int64_t)output.stride(1)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smqa_trellis_gather_bf16(
    torch::Tensor kv_rows,       // [total_rows, 1, 264] uint8
    torch::Tensor chunk_rows,    // [N] int32
    torch::Tensor engine_table,  // [4096] fp16
    torch::Tensor out_bf16       // [N, 1, 512] bf16
) {
    const int N = (int)chunk_rows.size(0);
    if (N == 0) return;
    const c10::cuda::OptionalCUDAGuard guard(chunk_rows.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int grid = std::min(N, 65535);
    k_smqa_trellis_gather_bf16<<<grid, HEAD_DIM, 0, stream>>>(
        kv_rows.data_ptr<uint8_t>(),
        chunk_rows.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(engine_table.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        N
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// Kernel 5: 2-stage L2-resident dedup + coalesced uint64 burst-gather for Cold-RAM UVA
// Turns M=1..16 PCIe random reads (546-1175 us) into single ~560 KB coalesced PCIe 5.0 bursts (~70 us)!
// ---------------------------------------------------------------------------
namespace {

__global__ void k_uva_dedup_clear(int32_t* __restrict__ ht_keys, int32_t* __restrict__ total_unique, int ht_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ht_size) ht_keys[i] = -1;
    if (i == 0) *total_unique = 0;
}

__global__ void k_uva_dedup_insert(
    const int32_t* __restrict__ indices,       // [M, topk]
    const int32_t* __restrict__ valid_counts,  // [M] or nullptr
    int32_t* __restrict__ ht_keys,             // [ht_size]
    int32_t* __restrict__ ht_vals,             // [ht_size]
    int32_t* __restrict__ unique_rows,         // [max_unique]
    int32_t* __restrict__ remapped_indices,    // [M, topk]
    int32_t* __restrict__ total_unique,        // [1]
    int M, int topk, int ht_mask, int max_unique, int64_t si_tok
) {
    const int tok = blockIdx.x;
    const int n_valid = valid_counts ? min(topk, (int)valid_counts[tok]) : topk;
    const int32_t* src = indices + (int64_t)tok * si_tok;
    int32_t* dst = remapped_indices + (int64_t)tok * topk;

    for (int c = threadIdx.x; c < topk; c += blockDim.x) {
        if (c >= n_valid) {
            dst[c] = -1;
            continue;
        }
        const int32_t key = src[c];
        if (key < 0) {
            dst[c] = -1;
            continue;
        }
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
                // Spin briefly until owner publishes ht_vals[h]
                int32_t v;
                do {
                    v = atomicAdd(&ht_vals[h], 0);
                } while (v == -1);
                slot = (v >= 0) ? v : -1;
                break;
            }
            h = (h + 1u) & (uint32_t)ht_mask;
        }
        dst[c] = slot;
    }
}

__global__ void k_uva_dedup_clear_vals(int32_t* __restrict__ ht_keys, int32_t* __restrict__ ht_vals, int32_t* __restrict__ total_unique, int ht_size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ht_size) {
        ht_keys[i] = -1;
        ht_vals[i] = -1;
    }
    if (i == 0) *total_unique = 0;
}

// Persistent-CTA coalesced uint64 burst-gather: 4 warps/CTA, each warp copies one 264 B row (33 x uint64_t)!
__global__ void __launch_bounds__(128, 4)
k_uva_burst_gather_rows(
    const uint8_t* __restrict__ host_kv_rows,  // [total_rows, 264] in Host RAM UVA
    const int32_t* __restrict__ unique_rows,   // [max_unique]
    const int32_t* __restrict__ total_unique,  // [1]
    uint8_t* __restrict__ vram_staging,        // [max_unique, 264] in GPU VRAM (L2-hot!)
    int max_unique
) {
    const int n_u = min(*total_unique, max_unique);
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int u = warp_global; u < n_u; u += num_warps) {
        const int32_t rid = unique_rows[u];
        const uint64_t* src = reinterpret_cast<const uint64_t*>(host_kv_rows + (int64_t)rid * ROW_BYTES);
        uint64_t* dst = reinterpret_cast<uint64_t*>(vram_staging + (int64_t)u * ROW_BYTES);
        dst[lane] = src[lane];
        if (lane == 0) dst[32] = src[32];
    }
}

// Fast M=1 gather (no hash table!): copies indices[0, c] directly into staging[c]!
__global__ void __launch_bounds__(128, 4)
k_uva_burst_gather_m1(
    const uint8_t* __restrict__ host_kv_rows,
    const int32_t* __restrict__ indices,       // [topk]
    const int32_t* __restrict__ valid_counts,  // [1] or nullptr
    uint8_t* __restrict__ vram_staging,        // [topk, 264]
    int32_t* __restrict__ remapped_indices,    // [topk]
    int topk
) {
    const int n_valid = valid_counts ? min(topk, (int)valid_counts[0]) : topk;
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int num_warps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;

    for (int c = warp_global; c < topk; c += num_warps) {
        if (c >= n_valid) {
            if (lane == 0) remapped_indices[c] = -1;
            continue;
        }
        const int32_t rid = indices[c];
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

void smqa_trellis_fwd_uva(
    torch::Tensor query,            // [M, num_heads, 256] bf16
    torch::Tensor host_kv_rows,     // [total_rows, 1, 264] uint8 (Host-RAM UVA)
    torch::Tensor indices,          // [M, 1, topk] int32
    torch::Tensor valid_counts,     // [M] int32
    torch::Tensor engine_table,     // [4096] fp16
    torch::Tensor partial_o,
    torch::Tensor partial_lse,
    torch::Tensor ht_keys,          // [ht_size] int32 (power of 2, e.g. 65536)
    torch::Tensor ht_vals,          // [ht_size] int32
    torch::Tensor unique_rows,      // [max_unique] int32
    torch::Tensor total_unique,     // [1] int32
    torch::Tensor remapped_indices, // [max_M, topk] int32
    torch::Tensor vram_staging,     // [max_unique, 1, 264] uint8
    double scale,
    torch::Tensor output
) {
    const int M = (int)query.size(0);
    if (M == 0) return;
    const int topk = (int)indices.size(2);
    const int max_unique = (int)unique_rows.numel();
    const int max_m_ws = (int)remapped_indices.size(0);

    // Fallback to direct UVA kernel if prefill M exceeds staging budget
    if (M > max_m_ws || M * topk > (int)ht_keys.numel() / 2) {
        smqa_trellis_fwd(query, host_kv_rows, indices, valid_counts, engine_table, partial_o, partial_lse, scale, output);
        return;
    }

    const c10::cuda::OptionalCUDAGuard guard(query.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int32_t* vcp = (valid_counts.defined() && valid_counts.numel() > 0) ? valid_counts.data_ptr<int32_t>() : nullptr;

    if (M == 1) {
        const int ctas = std::min((topk + 3) / 4, 512);
        k_uva_burst_gather_m1<<<ctas, 128, 0, stream>>>(
            host_kv_rows.data_ptr<uint8_t>(),
            indices.data_ptr<int32_t>(),
            vcp,
            vram_staging.data_ptr<uint8_t>(),
            remapped_indices.data_ptr<int32_t>(),
            topk
        );
    } else {
        const int ht_size = (int)ht_keys.numel();
        k_uva_dedup_clear_vals<<<(ht_size + 255) / 256, 256, 0, stream>>>(
            ht_keys.data_ptr<int32_t>(),
            ht_vals.data_ptr<int32_t>(),
            total_unique.data_ptr<int32_t>(),
            ht_size
        );
        k_uva_dedup_insert<<<M, 256, 0, stream>>>(
            indices.data_ptr<int32_t>(),
            vcp,
            ht_keys.data_ptr<int32_t>(),
            ht_vals.data_ptr<int32_t>(),
            unique_rows.data_ptr<int32_t>(),
            remapped_indices.data_ptr<int32_t>(),
            total_unique.data_ptr<int32_t>(),
            M, topk, ht_size - 1, max_unique, (int64_t)indices.stride(0)
        );
        const int ctas = std::min((M * topk + 3) / 4, 640);
        k_uva_burst_gather_rows<<<ctas, 128, 0, stream>>>(
            host_kv_rows.data_ptr<uint8_t>(),
            unique_rows.data_ptr<int32_t>(),
            total_unique.data_ptr<int32_t>(),
            vram_staging.data_ptr<uint8_t>(),
            max_unique
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto rem_view = remapped_indices.narrow(0, 0, M).narrow(1, 0, topk).unsqueeze(1);
    smqa_trellis_fwd(query, vram_staging, rem_view, valid_counts, engine_table, partial_o, partial_lse, scale, output);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("write_trellis_rows_smqa", &write_trellis_rows_smqa, "Bitwise L=12 K=4 SMEM Viterbi K+V writer (264 B/tok)");
    m.def("smqa_trellis_fwd", &smqa_trellis_fwd, "Split-K rotated-space trellis-kv Sparse-MQA attention");
    m.def("smqa_trellis_fwd_uva", &smqa_trellis_fwd_uva, "2-stage dedup + coalesced uint64 burst-gather + L2-hot attention for Cold-RAM UVA");
    m.def("smqa_trellis_gather_bf16", &smqa_trellis_gather_bf16, "Prefill workspace trellis->BF16 gather + FWHT un-rotate");
}
