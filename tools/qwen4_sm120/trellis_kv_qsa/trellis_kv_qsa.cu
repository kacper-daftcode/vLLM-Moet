// SPDX-License-Identifier: Apache-2.0
// trellis_kv_qsa.cu — 4-bit trellis-coded KV cache (L=12, K=4, FWHT-256, 132 B/vector)
// for Qwen4Exp QSA (Qwen Sparse Attention) in vLLM on SM120 (RTX 5090 / RTX PRO 6000).
//
// Engine layout per (token, kv_head) 256-dim vector (exact match to kacper-daftcode/trellis-kv):
//   bytes [0..127]  : 128 packed symbol bytes (b_0 | (b_1 << 4), ..., b_254 | (b_255 << 4))
//   byte  128       : prefix byte p_0 | (p_1 << 4), where p_0 = (s_0 >> 8) & 15, p_1 = (s_0 >> 4) & 15
//   bytes [129..130]: little-endian fp16 RMS scale (clamped >= 1e-12)
//   byte  131       : pad byte (0)
//
// Encode path (k_store_forward + k_store_walk):
//   - Fused in-CTA FWHT-256 (normalized Sylvester Hadamard H_256) + fp16 RMS scale
//   - Bitwise-identical L=12 K=4 Viterbi search (no FMA contraction, first-occurrence ties)
//     reproducing kacper-daftcode/trellis-kv's reference.py & trellis.cu
//   - Writes 132 B directly into vLLM's paged KV cache via slot_mapping (CUDA-graph safe)
//
// Attention path (k_qsa_trellis_splitk + k_qsa_trellis_merge):
//   - Rotates Q once by FWHT-256; attends over QSA sparse selections (block_ids + causal tail)
//   - 128-byte coalesced K/V code loads (32 lanes x uint32), __shfl_up_sync for 12-bit windows,
//     8 KB shared-memory fp16 engine_table lookup, amortized across all GQA heads in a group (G=8)
//   - Split-K online softmax in rotated space; un-rotates final O once by FWHT-256 + sigmoid gate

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
constexpr int MROW = 20;                       // padded transposed m row stride
constexpr int MBUF = NG * MROW;                // 320 floats
constexpr int TBW = NT / 8;                    // 32 uint32 words per step (128 B)
constexpr int CACHE_BYTES = 132;               // 128 code bytes + 4-byte side word

#ifndef KTC_MINB12
#define KTC_MINB12 5
#endif

// ---------------------------------------------------------------------------
// In-CTA normalized Sylvester FWHT-256 (256 threads, 1 element per thread)
// Matches trellis_kv.reference.hadamard(256) = H_256 / 16.
// NOTE: `smem` MUST NOT be `__restrict__` (nvcc 13 DSE eliminates cross-thread
//       writes to smem[tid] before smem[tid ^ stride] reads if marked __restrict__).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fwht256_thread(float v, volatile float* smem, int tid) {
    // Stages 0..4 (stride 1, 2, 4, 8, 16): intra-warp shuffles
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float p = __shfl_xor_sync(0xffffffffu, v, stride);
        v = (tid & stride) ? (p - v) : (v + p);
    }
    smem[tid] = v;
    __syncthreads();
    // Stages 5..7 (stride 32, 64, 128): cross-warp via shared memory
#pragma unroll
    for (int stride = 32; stride <= 128; stride <<= 1) {
        float p = smem[tid ^ stride];
        __syncthreads();
        v = (tid & stride) ? (p - v) : (v + p);
        smem[tid] = v;
        __syncthreads();
    }
    return v * 0.0625f;  // 1 / sqrt(256)
}

// First-occurrence min: keep (v, a) on ties; callers guarantee a < a2.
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

template <typename scalar_t>
__device__ __forceinline__ float load_as_fp32(const scalar_t* p);

template <>
__device__ __forceinline__ float load_as_fp32<at::BFloat16>(const at::BFloat16* p) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

template <>
__device__ __forceinline__ float load_as_fp32<at::Half>(const at::Half* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

template <>
__device__ __forceinline__ float load_as_fp32<float>(const float* p) {
    return *p;
}

// ---------------------------------------------------------------------------
// Kernel 1 (FUSED SMEM): FWHT-256 + RMS + exact L=12 K=4 Viterbi + SMEM
// traceback + coalesced 132 B paged store — ZERO global scratch, ONE launch.
// Supports single-tensor (K or V) AND fused dual-tensor (K + V in one grid).
// ---------------------------------------------------------------------------
template <typename scalar_t, bool DUAL_KV>
__global__ void __launch_bounds__(NT, 2)
k_store_fused_smem(
    const scalar_t* __restrict__ k_rows,
    const scalar_t* __restrict__ v_rows,
    const int64_t* __restrict__ slot_mapping,
    const float* __restrict__ cb,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int n_tiles_per_tensor,
    int num_kv_heads,
    int64_t k_stride_row, int64_t k_stride_head, int64_t k_stride_dim,
    int64_t v_stride_row, int64_t v_stride_head, int64_t v_stride_dim,
    int64_t page_size, int64_t num_blocks,
    int64_t kc_stride_blk, int64_t kc_stride_tok, int64_t kc_stride_head,
    int64_t vc_stride_blk, int64_t vc_stride_tok, int64_t vc_stride_head,
    bool do_rotate)
{
    __shared__ float xs[HEAD_DIM];              // 1,024 B (also reused for 132 B output staging)
    __shared__ __align__(16) float ms[2][MBUF]; // 2,560 B
    __shared__ float rv[NW];                    //    32 B
    __shared__ int rs[NW];                      //    32 B
    __shared__ uint16_t s_scale_bits;           //     2 B
    __shared__ uint32_t s_tb[(HEAD_DIM - 1) * TBW]; // 32,640 B (total ~36.3 KB <= 48 KB)

    const int raw_tile = blockIdx.x;
    const bool is_v = DUAL_KV && (raw_tile >= n_tiles_per_tensor);
    const int tile = is_v ? (raw_tile - n_tiles_per_tensor) : raw_tile;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int warp = i >> 5;
    const int g = i >> KB;

    const int64_t row_idx = tile / num_kv_heads;
    const int head_idx = tile % num_kv_heads;

    const int64_t slot = slot_mapping[row_idx];
    if (slot < 0 || (slot / page_size) >= num_blocks) {
        return;
    }

    const scalar_t* rows = is_v ? v_rows : k_rows;
    const int64_t stride_row = is_v ? v_stride_row : k_stride_row;
    const int64_t stride_head = is_v ? v_stride_head : k_stride_head;
    const int64_t stride_dim = is_v ? v_stride_dim : k_stride_dim;

    // 1. Load element i and apply FWHT-256 (if requested)
    const scalar_t* rptr = rows + row_idx * stride_row + (int64_t)head_idx * stride_head;
    float y = load_as_fp32(rptr + (int64_t)i * stride_dim);
    if (do_rotate) {
        y = fwht256_thread(y, xs, i);
    }

    // 2. Per-vector fp16 RMS scale (matching trellis_kv.reference.rms_scale)
    float sq = y * y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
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
    const float inv_rms = 1.0f / rv[0];
    xs[i] = y * inv_rms;

    // 3. Load codebook entries for thread i's 16 states and run exact L=12 Viterbi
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

    // 4. Argmin over all 4096 states (first occurrence on ties)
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

    // 5. In-SMEM traceback by thread 0 into xs[0..32] (132 B), then coalesced store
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
            if (t & 1) {
                hi_nib = sym;
            } else {
                ob[t >> 1] = (uint8_t)(sym | (hi_nib << 4));
            }
            const int c = s >> KB;
            const uint32_t w = s_tb[(t - 1) * TBW + (c >> 3)];
            const int nib = (int)((w >> ((c & 7) * 4)) & 15u);
            s = c | (nib << SH);
        }
        ob[0] = (uint8_t)((s & 15) | (hi_nib << 4));
        const uint8_t p0 = (uint8_t)((s >> 8) & 15);
        const uint8_t p1 = (uint8_t)((s >> 4) & 15);
        ob[128] = (uint8_t)(p0 | (p1 << 4));
        ob[129] = (uint8_t)(sc_bits & 0xFFu);
        ob[130] = (uint8_t)((sc_bits >> 8) & 0xFFu);
        ob[131] = 0;
    }
    __syncthreads();

    if (i < 33) {
        const int64_t page = slot / page_size;
        const int64_t tok_off = slot % page_size;
        uint8_t* dst = is_v
            ? (v_cache + page * vc_stride_blk + tok_off * vc_stride_tok + (int64_t)head_idx * vc_stride_head)
            : (k_cache + page * kc_stride_blk + tok_off * kc_stride_tok + (int64_t)head_idx * kc_stride_head);
        if ((((uintptr_t)dst) & 3u) == 0u) {
            reinterpret_cast<uint32_t*>(dst)[i] = reinterpret_cast<const uint32_t*>(xs)[i];
        } else {
            const uint8_t* ob = reinterpret_cast<const uint8_t*>(xs);
            dst[4 * i + 0] = ob[4 * i + 0];
            dst[4 * i + 1] = ob[4 * i + 1];
            dst[4 * i + 2] = ob[4 * i + 2];
            dst[4 * i + 3] = ob[4 * i + 3];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: QSA Sparse Paged Attention over trellis-kv (Split-K, GQA amortized)
// ---------------------------------------------------------------------------
// Exact QSA selection helper matching vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py:
//   seq_len        = max(position + 1, 0)
//   visible        = seq_len / compress_ratio
//   expanded_count = min(visible, block_topk) * compress_ratio
//   tail_start     = visible * compress_ratio
//   tail_count     = seq_len - tail_start
//   valid_count    = expanded_count + tail_count
__device__ __forceinline__ int qsa_token_at(
    const int32_t* __restrict__ block_ids_row,
    int col,
    int expanded_count,
    int tail_start,
    int compress_ratio)
{
    if (col < expanded_count) {
        int blk = block_ids_row[col / compress_ratio];
        return (blk >= 0) ? (blk * compress_ratio + (col % compress_ratio)) : -1;
    }
    return tail_start + (col - expanded_count);
}

// Decode 8 consecutive elements owned by `lane` (dims 8*lane .. 8*lane+7) from a 132-byte
// trellis vector using one coalesced uint32 load + __shfl_up_sync + 8 smem LUT gathers.
__device__ __forceinline__ void decode_trellis8_warp(
    const uint8_t* __restrict__ vec_ptr,
    const __half* __restrict__ s_lut,
    int lane,
    float (&out)[8])
{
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

template <int G, int WARPS_PER_CTA, bool WRITE_FINAL>
__global__ void k_qsa_trellis_attn(
    const at::BFloat16* __restrict__ q_ptr,         // [num_rows, num_heads, 256]
    const uint8_t* __restrict__ k_cache,            // [num_blocks, page_size, num_kv_heads, 132]
    const uint8_t* __restrict__ v_cache,            // [num_blocks, page_size, num_kv_heads, 132]
    const int32_t* __restrict__ block_ids,          // [num_rows, block_topk]
    const int32_t* __restrict__ block_table,        // [num_reqs, max_blocks_per_req]
    const int32_t* __restrict__ token_to_req,       // [num_rows]
    const int64_t* __restrict__ positions,          // [num_rows]
    const __half* __restrict__ engine_table,        // [4096]
    const at::BFloat16* __restrict__ gate_ptr,      // [num_rows, num_heads, 256] (used if WRITE_FINAL)
    at::BFloat16* __restrict__ out_ptr,             // [num_rows, num_heads, 256] (used if WRITE_FINAL)
    float* __restrict__ partial_o,                  // [num_splits, num_rows, num_heads, 256] (if !WRITE_FINAL)
    float* __restrict__ partial_lse,                // [num_splits, num_rows, num_heads] (if !WRITE_FINAL)
    int num_rows,
    int num_heads,
    int num_kv_heads,
    int num_reqs,
    int num_cache_blocks,
    int page_size,
    int page_table_width,
    int block_topk,
    int compress_ratio,
    int num_splits,
    float sm_scale,
    int64_t sq_row, int64_t sq_head,
    int64_t sk_blk, int64_t sk_tok, int64_t sk_head,
    int64_t sv_blk, int64_t sv_tok, int64_t sv_head,
    int64_t sbi_row,
    int64_t sbt_req,
    int64_t sgate_row, int64_t sgate_head,
    int64_t sout_row, int64_t sout_head)
{
    static_assert(WARPS_PER_CTA == 8 || WARPS_PER_CTA == 4, "WARPS_PER_CTA must be 4 or 8");
    constexpr int THREADS = WARPS_PER_CTA * 32;

    __shared__ __half s_lut[4096];
    __shared__ float s_q[G][HEAD_DIM];
    __shared__ float s_fwht[HEAD_DIM];
    __shared__ float s_wm[WARPS_PER_CTA][G];
    __shared__ float s_wl[WARPS_PER_CTA][G];
    // Warp output reduction buffer (one head at a time during final reduction -> tiny 8 KB)
    __shared__ float s_wo[WARPS_PER_CTA][HEAD_DIM];

    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int first_head = kv_head * G;

    // 1. Load 8 KB fp16 codebook LUT into shared memory (vectorized uint4 = 8 halfs)
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
        uint4* dst4 = reinterpret_cast<uint4*>(s_lut);
        for (int idx = tid; idx < 4096 / 8; idx += THREADS) {
            dst4[idx] = src4[idx];
        }
    }

    // 2. Load & FWHT-256 rotate all G query heads for this kv_head, pre-scaled by sm_scale
    for (int g = 0; g < G; ++g) {
        const at::BFloat16* qh = q_ptr + (int64_t)row * sq_row + (int64_t)(first_head + g) * sq_head;
        if constexpr (THREADS == 256) {
            float v = load_as_fp32(qh + tid);
            v = fwht256_thread(v, s_fwht, tid);
            s_q[g][tid] = v * sm_scale;
        } else {
            // 128 threads -> 2 elements per thread via smem FWHT
            s_fwht[tid] = load_as_fp32(qh + tid);
            s_fwht[tid + 128] = load_as_fp32(qh + tid + 128);
            __syncthreads();
            for (int stride = 1; stride <= 128; stride <<= 1) {
                int pair0 = ((tid / stride) * 2 * stride) + (tid % stride);
                int pair1 = pair0 + stride;
                float a = s_fwht[pair0];
                float b = s_fwht[pair1];
                __syncthreads();
                s_fwht[pair0] = a + b;
                s_fwht[pair1] = a - b;
                __syncthreads();
            }
            s_q[g][tid] = s_fwht[tid] * (0.0625f * sm_scale);
            s_q[g][tid + 128] = s_fwht[tid + 128] * (0.0625f * sm_scale);
            __syncthreads();
        }
    }
    __syncthreads();

    // 3. Determine QSA valid token range for this row
    const int req = token_to_req[row];
    const int64_t pos = positions[row];
    const int seq_len = (req >= 0 && req < num_reqs && pos >= 0) ? (int)(pos + 1) : 0;
    const int visible = seq_len / compress_ratio;
    const int expanded_count = min(visible, block_topk) * compress_ratio;
    const int tail_start = visible * compress_ratio;
    const int tail_count = seq_len - tail_start;
    const int valid_count = expanded_count + tail_count;

    const int32_t* bi_row = block_ids + (int64_t)row * sbi_row;
    const int32_t* bt_row = (req >= 0 && req < num_reqs) ? (block_table + (int64_t)req * sbt_req) : nullptr;

    // Per-warp online softmax state across G query heads, 8 dims per lane
    // Use finite sentinel (-1e30f) + l_w == 0 check so no -INF - (-INF) = NaN is ever possible.
    constexpr float NEG_INF = -1.0e30f;
    float m_w[G];
    float l_w[G];
    float acc_w[G][8];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        m_w[g] = NEG_INF;
        l_w[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc_w[g][j] = 0.0f;
    }

    // Load this lane's rotated Q slices into registers for all G heads (only G*8 = 64 floats for G=8)
    // Keeping Q in smem (s_q) saves registers; s_q[g][8*lane+j] is L1/smem hit with 0 bank conflicts
    const int col_stride = num_splits * WARPS_PER_CTA;
    for (int col = split_id * WARPS_PER_CTA + warp; col < valid_count; col += col_stride) {
        const int tok = qsa_token_at(bi_row, col, expanded_count, tail_start, compress_ratio);
        if (tok < 0) continue;
        const int log_page = tok / page_size;
        if (log_page >= page_table_width) continue;
        const int phys_page = bt_row[log_page];
        if (phys_page < 0 || phys_page >= num_cache_blocks) continue;
        const int page_off = tok % page_size;

        // Decode K (once for all G heads!)
        const uint8_t* kptr = k_cache + (int64_t)phys_page * sk_blk
                            + (int64_t)page_off * sk_tok
                            + (int64_t)kv_head * sk_head;
        float kv[8];
        decode_trellis8_warp(kptr, s_lut, lane, kv);

        // Compute scores for all G query heads
        float p_w[G];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float dot = 0.0f;
            const float* qg = &s_q[g][lane * 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) dot = fmaf(qg[j], kv[j], dot);
            // Warp sum over 32 lanes
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, o);
            }
            const bool first = (l_w[g] == 0.0f);
            const float m_new = first ? dot : fmaxf(m_w[g], dot);
            const float alpha = first ? 0.0f : expf(m_w[g] - m_new);
            const float prob = first ? 1.0f : expf(dot - m_new);
            l_w[g] = l_w[g] * alpha + prob;
            m_w[g] = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc_w[g][j] *= alpha;
            p_w[g] = prob;
        }

        // Decode V (once for all G heads!) and accumulate P * V in rotated space
        const uint8_t* vptr = v_cache + (int64_t)phys_page * sv_blk
                            + (int64_t)page_off * sv_tok
                            + (int64_t)kv_head * sv_head;
        float vv[8];
        decode_trellis8_warp(vptr, s_lut, lane, vv);

#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float prob = p_w[g];
#pragma unroll
            for (int j = 0; j < 8; ++j) acc_w[g][j] = fmaf(prob, vv[j], acc_w[g][j]);
        }
    }

    // 4. Merge the WARPS_PER_CTA warps in this CTA (unrolled so acc_w[g] stays in registers, 0 stack frame)
    if (lane == 0) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            s_wm[warp][g] = m_w[g];
            s_wl[warp][g] = l_w[g];
        }
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < G; ++g) {
        // Compute merged max & normalizer across warps
        float m_tot = NEG_INF;
        bool any_warp = false;
#pragma unroll
        for (int w = 0; w < WARPS_PER_CTA; ++w) {
            if (s_wl[w][g] > 0.0f) {
                m_tot = any_warp ? fmaxf(m_tot, s_wm[w][g]) : s_wm[w][g];
                any_warp = true;
            }
        }

        float l_tot = 0.0f;
        float w_scale[WARPS_PER_CTA];
#pragma unroll
        for (int w = 0; w < WARPS_PER_CTA; ++w) {
            float sc = (any_warp && s_wl[w][g] > 0.0f) ? expf(s_wm[w][g] - m_tot) : 0.0f;
            w_scale[w] = sc;
            l_tot += s_wl[w][g] * sc;
        }

        // Write this warp's scaled acc into s_wo[warp][8*lane..8*lane+7]
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_wo[warp][lane * 8 + j] = acc_w[g][j] * w_scale[warp];
        }
        __syncthreads();

        const int head_idx = first_head + g;
        const bool has_vals = any_warp && (l_tot > 0.0f);
        const float inv_l = has_vals ? (1.0f / l_tot) : 0.0f;

        if constexpr (WRITE_FINAL) {
            // Sum across warps, un-rotate by FWHT-256, BF16 round + sigmoid gate -> out
            if constexpr (THREADS == 256) {
                float sum_v = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_CTA; ++w) sum_v += s_wo[w][tid];
                float o_rot = has_vals ? (sum_v * inv_l) : 0.0f;
                __syncthreads();
                float o_val = fwht256_thread(o_rot, s_fwht, tid);
                // Preserve BF16 attention-output rounding before applying sigmoid gate in FP32
                float o_bf16 = __bfloat162float(__float2bfloat16(o_val));
                const at::BFloat16* gp = gate_ptr + (int64_t)row * sgate_row + (int64_t)head_idx * sgate_head;
                float gv = load_as_fp32(gp + tid);
                float gated = o_bf16 * (1.0f / (1.0f + expf(-gv)));
                at::BFloat16* op = out_ptr + (int64_t)row * sout_row + (int64_t)head_idx * sout_head;
                *reinterpret_cast<__nv_bfloat16*>(op + tid) = __float2bfloat16(gated);
            } else {
                // 128 threads
                for (int off = 0; off < 256; off += 128) {
                    int d = tid + off;
                    float sum_v = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS_PER_CTA; ++w) sum_v += s_wo[w][d];
                    s_fwht[d] = has_vals ? (sum_v * inv_l) : 0.0f;
                }
                __syncthreads();
                for (int stride = 1; stride <= 128; stride <<= 1) {
                    int pair0 = ((tid / stride) * 2 * stride) + (tid % stride);
                    int pair1 = pair0 + stride;
                    float a = s_fwht[pair0];
                    float b = s_fwht[pair1];
                    __syncthreads();
                    s_fwht[pair0] = a + b;
                    s_fwht[pair1] = a - b;
                    __syncthreads();
                }
                const at::BFloat16* gp = gate_ptr + (int64_t)row * sgate_row + (int64_t)head_idx * sgate_head;
                at::BFloat16* op = out_ptr + (int64_t)row * sout_row + (int64_t)head_idx * sout_head;
                for (int off = 0; off < 256; off += 128) {
                    int d = tid + off;
                    float o_bf16 = __bfloat162float(__float2bfloat16(s_fwht[d] * 0.0625f));
                    float gv = load_as_fp32(gp + d);
                    float gated = o_bf16 * (1.0f / (1.0f + expf(-gv)));
                    *reinterpret_cast<__nv_bfloat16*>(op + d) = __float2bfloat16(gated);
                }
            }
        } else {
            // Write split's rotated partial output & LSE (natural log)
            const int64_t p_row = (int64_t)split_id * num_rows + row;
            float* po = partial_o + (p_row * num_heads + head_idx) * HEAD_DIM;
            for (int d = tid; d < HEAD_DIM; d += THREADS) {
                float sum_v = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_CTA; ++w) sum_v += s_wo[w][d];
                po[d] = has_vals ? (sum_v * inv_l) : 0.0f;
            }
            if (tid == 0) {
                partial_lse[p_row * num_heads + head_idx] = has_vals ? (m_tot + logf(l_tot)) : NEG_INF;
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 2b: Merge split-K rotated partials, un-rotate ONCE via FWHT-256,
//            apply BF16 round + sigmoid(gate) -> out
// ---------------------------------------------------------------------------
__global__ void k_qsa_trellis_merge(
    const float* __restrict__ partial_o,       // [num_splits, num_rows, num_heads, 256]
    const float* __restrict__ partial_lse,     // [num_splits, num_rows, num_heads]
    const at::BFloat16* __restrict__ gate_ptr, // [num_rows, num_heads, 256]
    at::BFloat16* __restrict__ out_ptr,        // [num_rows, num_heads, 256]
    int num_rows,
    int num_heads,
    int num_splits,
    int64_t sgate_row, int64_t sgate_head,
    int64_t sout_row, int64_t sout_head)
{
    constexpr float NEG_INF = -1.0e30f;
    constexpr float EMPTY_THRESH = -0.5e30f;
    __shared__ float s_fwht[HEAD_DIM];
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255

    float lse_max = NEG_INF;
    bool any_split = false;
    for (int s = 0; s < num_splits; ++s) {
        const float v = partial_lse[((int64_t)s * num_rows + row) * num_heads + head];
        if (v > EMPTY_THRESH) {
            lse_max = any_split ? fmaxf(lse_max, v) : v;
            any_split = true;
        }
    }

    float denom = 0.0f;
    float acc = 0.0f;
    if (any_split) {
        for (int s = 0; s < num_splits; ++s) {
            const int64_t idx = ((int64_t)s * num_rows + row) * num_heads + head;
            const float lse = partial_lse[idx];
            if (lse > EMPTY_THRESH) {
                const float w = expf(lse - lse_max);
                denom += w;
                acc = fmaf(w, partial_o[idx * HEAD_DIM + tid], acc);
            }
        }
    }
    const float o_rot = (denom > 0.0f) ? (acc / denom) : 0.0f;
    const float o_val = fwht256_thread(o_rot, s_fwht, tid);
    const float o_bf16 = __bfloat162float(__float2bfloat16(o_val));
    const at::BFloat16* gp = gate_ptr + (int64_t)row * sgate_row + (int64_t)head * sgate_head;
    const float gv = load_as_fp32(gp + tid);
    const float gated = o_bf16 * (1.0f / (1.0f + expf(-gv)));
    at::BFloat16* op = out_ptr + (int64_t)row * sout_row + (int64_t)head * sout_head;
    *reinterpret_cast<__nv_bfloat16*>(op + tid) = __float2bfloat16(gated);
}

// ---------------------------------------------------------------------------
// Kernel 3 (diagnostic/test): Decode stored trellis cache vectors to fp32
// ---------------------------------------------------------------------------
__global__ void k_decode_trellis_rows(
    const uint8_t* __restrict__ cache_rows,  // [T, 132] contiguous
    const __half* __restrict__ engine_table, // [4096]
    float* __restrict__ out,                 // [T, 256]
    bool do_unrotate,
    int T)
{
    __shared__ __half s_lut[4096];
    __shared__ float s_fwht[HEAD_DIM];
    const int tile = blockIdx.x;
    if (tile >= T) return;
    const int tid = threadIdx.x;  // 0..255

    const uint4* src4 = reinterpret_cast<const uint4*>(engine_table);
    uint4* dst4 = reinterpret_cast<uint4*>(s_lut);
    for (int idx = tid; idx < 4096 / 8; idx += 256) dst4[idx] = src4[idx];
    __syncthreads();

    if (tid < 32) {
        float vals[8];
        decode_trellis8_warp(cache_rows + (int64_t)tile * CACHE_BYTES, s_lut, tid, vals);
#pragma unroll
        for (int j = 0; j < 8; ++j) s_fwht[tid * 8 + j] = vals[j];
    }
    __syncthreads();

    float v = s_fwht[tid];
    if (do_unrotate) {
        v = fwht256_thread(v, s_fwht, tid);
    }
    out[(int64_t)tile * HEAD_DIM + tid] = v;
}

}  // namespace

// ---------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------
void store_trellis_cache(
    torch::Tensor cache,        // [num_blocks, page_size, num_kv_heads, 132] uint8
    torch::Tensor slot_mapping, // [T] int64
    torch::Tensor rows,         // [T, num_kv_heads, 256] bf16/fp16/fp32
    torch::Tensor cb,           // [4096] fp32
    torch::Tensor tb_scratch,   // [max_chunk_tiles * 256 * 32] int32
    torch::Tensor best_scratch, // [max_chunk_tiles] int32
    torch::Tensor scale_scratch,// [max_chunk_tiles] uint16/int16
    bool do_rotate)
{
    TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == torch::kUInt8 && cache.dim() == 4,
                "cache must be CUDA uint8 [B, page, H_kv, 132]");
    TORCH_CHECK(cache.size(3) == CACHE_BYTES && cache.stride(3) == 1,
                "cache last dim must be 132 contiguous");
    TORCH_CHECK(rows.is_cuda() && rows.dim() == 3 && rows.size(2) == HEAD_DIM,
                "rows must be CUDA [T, H_kv, 256]");
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.scalar_type() == torch::kInt64,
                "slot_mapping must be CUDA int64");
    TORCH_CHECK(cb.is_cuda() && cb.scalar_type() == torch::kFloat32 && cb.numel() == 4096 && cb.is_contiguous(),
                "cb must be contiguous CUDA fp32 [4096]");

    const int64_t T = slot_mapping.size(0);
    if (T == 0) return;
    const int num_kv_heads = (int)rows.size(1);
    TORCH_CHECK(cache.size(2) == num_kv_heads && rows.size(0) >= T, "rows/cache shape mismatch");

    const c10::cuda::OptionalCUDAGuard guard(cache.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    const int n_tiles = (int)(T * num_kv_heads);
    const float* cbp = cb.data_ptr<float>();
    if (rows.scalar_type() == torch::kBFloat16) {
        k_store_fused_smem<at::BFloat16, false><<<n_tiles, NT, 0, stream>>>(
            rows.data_ptr<at::BFloat16>(), nullptr, slot_mapping.data_ptr<int64_t>(), cbp,
            cache.data_ptr<uint8_t>(), nullptr,
            n_tiles, num_kv_heads,
            rows.stride(0), rows.stride(1), rows.stride(2),
            0, 0, 0,
            cache.size(1), cache.size(0),
            cache.stride(0), cache.stride(1), cache.stride(2),
            0, 0, 0,
            do_rotate);
    } else if (rows.scalar_type() == torch::kHalf) {
        k_store_fused_smem<at::Half, false><<<n_tiles, NT, 0, stream>>>(
            rows.data_ptr<at::Half>(), nullptr, slot_mapping.data_ptr<int64_t>(), cbp,
            cache.data_ptr<uint8_t>(), nullptr,
            n_tiles, num_kv_heads,
            rows.stride(0), rows.stride(1), rows.stride(2),
            0, 0, 0,
            cache.size(1), cache.size(0),
            cache.stride(0), cache.stride(1), cache.stride(2),
            0, 0, 0,
            do_rotate);
    } else if (rows.scalar_type() == torch::kFloat32) {
        k_store_fused_smem<float, false><<<n_tiles, NT, 0, stream>>>(
            rows.data_ptr<float>(), nullptr, slot_mapping.data_ptr<int64_t>(), cbp,
            cache.data_ptr<uint8_t>(), nullptr,
            n_tiles, num_kv_heads,
            rows.stride(0), rows.stride(1), rows.stride(2),
            0, 0, 0,
            cache.size(1), cache.size(0),
            cache.stride(0), cache.stride(1), cache.stride(2),
            0, 0, 0,
            do_rotate);
    } else {
        TORCH_CHECK(false, "unsupported rows dtype for store_trellis_cache");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_trellis_kv_cache(
    torch::Tensor k_cache,      // [num_blocks, page_size, num_kv_heads, 132] uint8
    torch::Tensor v_cache,      // [num_blocks, page_size, num_kv_heads, 132] uint8
    torch::Tensor slot_mapping, // [T] int64
    torch::Tensor k_rows,       // [T, num_kv_heads, 256] bf16/fp16/fp32
    torch::Tensor v_rows,       // [T, num_kv_heads, 256] bf16/fp16/fp32
    torch::Tensor cb,           // [4096] fp32
    bool do_rotate)
{
    TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() &&
                k_cache.scalar_type() == torch::kUInt8 && v_cache.scalar_type() == torch::kUInt8 &&
                k_cache.dim() == 4 && v_cache.dim() == 4,
                "k_cache/v_cache must be CUDA uint8 [B, page, H_kv, 132]");
    TORCH_CHECK(k_cache.size(3) == CACHE_BYTES && v_cache.size(3) == CACHE_BYTES &&
                k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
                "cache last dim must be 132 contiguous");
    TORCH_CHECK(k_rows.is_cuda() && v_rows.is_cuda() && k_rows.dim() == 3 && v_rows.dim() == 3 &&
                k_rows.size(2) == HEAD_DIM && v_rows.size(2) == HEAD_DIM &&
                k_rows.scalar_type() == v_rows.scalar_type(),
                "k_rows/v_rows must be matching CUDA [T, H_kv, 256]");
    TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.scalar_type() == torch::kInt64,
                "slot_mapping must be CUDA int64");
    TORCH_CHECK(cb.is_cuda() && cb.scalar_type() == torch::kFloat32 && cb.numel() == 4096 && cb.is_contiguous(),
                "cb must be contiguous CUDA fp32 [4096]");

    const int64_t T = slot_mapping.size(0);
    if (T == 0) return;
    const int num_kv_heads = (int)k_rows.size(1);
    TORCH_CHECK(k_cache.size(2) == num_kv_heads && v_cache.size(2) == num_kv_heads &&
                k_rows.size(0) >= T && v_rows.size(0) >= T, "rows/cache shape mismatch");

    const c10::cuda::OptionalCUDAGuard guard(k_cache.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    const int n_tiles = (int)(T * num_kv_heads);
    const float* cbp = cb.data_ptr<float>();

    if (k_rows.scalar_type() == torch::kBFloat16) {
        k_store_fused_smem<at::BFloat16, true><<<2 * n_tiles, NT, 0, stream>>>(
            k_rows.data_ptr<at::BFloat16>(), v_rows.data_ptr<at::BFloat16>(),
            slot_mapping.data_ptr<int64_t>(), cbp,
            k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
            n_tiles, num_kv_heads,
            k_rows.stride(0), k_rows.stride(1), k_rows.stride(2),
            v_rows.stride(0), v_rows.stride(1), v_rows.stride(2),
            k_cache.size(1), k_cache.size(0),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            do_rotate);
    } else if (k_rows.scalar_type() == torch::kHalf) {
        k_store_fused_smem<at::Half, true><<<2 * n_tiles, NT, 0, stream>>>(
            k_rows.data_ptr<at::Half>(), v_rows.data_ptr<at::Half>(),
            slot_mapping.data_ptr<int64_t>(), cbp,
            k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
            n_tiles, num_kv_heads,
            k_rows.stride(0), k_rows.stride(1), k_rows.stride(2),
            v_rows.stride(0), v_rows.stride(1), v_rows.stride(2),
            k_cache.size(1), k_cache.size(0),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            do_rotate);
    } else if (k_rows.scalar_type() == torch::kFloat32) {
        k_store_fused_smem<float, true><<<2 * n_tiles, NT, 0, stream>>>(
            k_rows.data_ptr<float>(), v_rows.data_ptr<float>(),
            slot_mapping.data_ptr<int64_t>(), cbp,
            k_cache.data_ptr<uint8_t>(), v_cache.data_ptr<uint8_t>(),
            n_tiles, num_kv_heads,
            k_rows.stride(0), k_rows.stride(1), k_rows.stride(2),
            v_rows.stride(0), v_rows.stride(1), v_rows.stride(2),
            k_cache.size(1), k_cache.size(0),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            do_rotate);
    } else {
        TORCH_CHECK(false, "unsupported rows dtype for store_trellis_kv_cache");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qsa_trellis_attention(
    torch::Tensor q,              // [num_rows, num_heads, 256] bf16
    torch::Tensor k_cache,        // [num_blocks, page_size, num_kv_heads, 132] uint8
    torch::Tensor v_cache,        // [num_blocks, page_size, num_kv_heads, 132] uint8
    torch::Tensor block_ids,      // [num_rows, block_topk] int32
    torch::Tensor block_table,    // [num_reqs, page_table_width] int32
    torch::Tensor token_to_req,   // [num_rows] int32
    torch::Tensor positions,      // [num_rows] int64
    torch::Tensor engine_table,   // [4096] fp16
    torch::Tensor output_gate,    // [num_rows, num_heads, 256] bf16
    torch::Tensor out,            // [num_rows, num_heads, 256] bf16
    torch::Tensor partial_o,      // [max_splits, num_rows, num_heads, 256] fp32 (or empty if splits==1)
    torch::Tensor partial_lse,    // [max_splits, num_rows, num_heads] fp32 (or empty if splits==1)
    int64_t compress_ratio,
    double sm_scale,
    int64_t num_splits)
{
    const int num_rows = (int)q.size(0);
    if (num_rows == 0) return;
    const int num_heads = (int)q.size(1);
    const int num_kv_heads = (int)k_cache.size(2);
    TORCH_CHECK(q.size(2) == HEAD_DIM && k_cache.size(3) == CACHE_BYTES && v_cache.size(3) == CACHE_BYTES,
                "invalid head/cache dim");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16 &&
                output_gate.scalar_type() == torch::kBFloat16, "q/out/gate must be bf16");
    TORCH_CHECK(q.stride(2) == 1 && out.stride(2) == 1 && output_gate.stride(2) == 1 &&
                k_cache.stride(3) == 1 && v_cache.stride(3) == 1 && block_ids.stride(1) == 1 &&
                block_table.stride(1) == 1, "last dims must be contiguous");
    TORCH_CHECK(engine_table.scalar_type() == torch::kHalf && engine_table.numel() == 4096 &&
                engine_table.is_contiguous(), "engine_table must be contiguous fp16 [4096]");
    TORCH_CHECK(num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads");

    const int G = num_heads / num_kv_heads;
    const int splits = (int)std::max<int64_t>(1, num_splits);
    const c10::cuda::OptionalCUDAGuard guard(q.device());
    auto stream = c10::cuda::getCurrentCUDAStream();

    auto pos64 = (positions.scalar_type() == torch::kInt64) ? positions : positions.to(torch::kInt64);
    auto t2r32 = (token_to_req.scalar_type() == torch::kInt32) ? token_to_req : token_to_req.to(torch::kInt32);
    auto bi32 = (block_ids.scalar_type() == torch::kInt32) ? block_ids : block_ids.to(torch::kInt32);
    auto bt32 = (block_table.scalar_type() == torch::kInt32) ? block_table : block_table.to(torch::kInt32);

    dim3 grid(num_rows, num_kv_heads, splits);
    const int num_reqs = (int)bt32.size(0);
    const int num_cache_blocks = (int)k_cache.size(0);
    const int page_size = (int)k_cache.size(1);
    const int page_table_width = (int)bt32.size(1);
    const int block_topk = (int)bi32.size(1);

    auto launch = [&](auto g_tag, auto final_tag) {
        constexpr int GG = decltype(g_tag)::value;
        constexpr bool WF = decltype(final_tag)::value;
        constexpr int W = (GG <= 4) ? 8 : 4;  // 4 warps for G=8 keeps regs/CTA compact for high SM120 occupancy
        k_qsa_trellis_attn<GG, W, WF><<<grid, W * 32, 0, stream>>>(
            q.data_ptr<at::BFloat16>(),
            k_cache.data_ptr<uint8_t>(),
            v_cache.data_ptr<uint8_t>(),
            bi32.data_ptr<int32_t>(),
            bt32.data_ptr<int32_t>(),
            t2r32.data_ptr<int32_t>(),
            pos64.data_ptr<int64_t>(),
            reinterpret_cast<const __half*>(engine_table.data_ptr<at::Half>()),
            output_gate.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            WF ? nullptr : partial_o.data_ptr<float>(),
            WF ? nullptr : partial_lse.data_ptr<float>(),
            num_rows, num_heads, num_kv_heads, num_reqs, num_cache_blocks,
            page_size, page_table_width, block_topk, (int)compress_ratio, splits, (float)sm_scale,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            bi32.stride(0), bt32.stride(0),
            output_gate.stride(0), output_gate.stride(1),
            out.stride(0), out.stride(1));
    };

    if (splits == 1) {
        switch (G) {
            case 1: launch(std::integral_constant<int, 1>{}, std::true_type{}); break;
            case 2: launch(std::integral_constant<int, 2>{}, std::true_type{}); break;
            case 4: launch(std::integral_constant<int, 4>{}, std::true_type{}); break;
            case 8: launch(std::integral_constant<int, 8>{}, std::true_type{}); break;
            default: TORCH_CHECK(false, "unsupported GQA group size G=", G);
        }
    } else {
        TORCH_CHECK(partial_o.numel() >= (int64_t)splits * num_rows * num_heads * HEAD_DIM,
                    "partial_o too small");
        TORCH_CHECK(partial_lse.numel() >= (int64_t)splits * num_rows * num_heads,
                    "partial_lse too small");
        switch (G) {
            case 1: launch(std::integral_constant<int, 1>{}, std::false_type{}); break;
            case 2: launch(std::integral_constant<int, 2>{}, std::false_type{}); break;
            case 4: launch(std::integral_constant<int, 4>{}, std::false_type{}); break;
            case 8: launch(std::integral_constant<int, 8>{}, std::false_type{}); break;
            default: TORCH_CHECK(false, "unsupported GQA group size G=", G);
        }
        dim3 mgrid(num_rows, num_heads);
        k_qsa_trellis_merge<<<mgrid, 256, 0, stream>>>(
            partial_o.data_ptr<float>(),
            partial_lse.data_ptr<float>(),
            output_gate.data_ptr<at::BFloat16>(),
            out.data_ptr<at::BFloat16>(),
            num_rows, num_heads, splits,
            output_gate.stride(0), output_gate.stride(1),
            out.stride(0), out.stride(1));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor decode_trellis_rows(
    torch::Tensor cache_rows,    // [T, 132] uint8 contiguous
    torch::Tensor engine_table,  // [4096] fp16 contiguous
    bool do_unrotate)
{
    TORCH_CHECK(cache_rows.is_cuda() && cache_rows.scalar_type() == torch::kUInt8 &&
                cache_rows.dim() == 2 && cache_rows.size(1) == CACHE_BYTES && cache_rows.is_contiguous(),
                "cache_rows must be contiguous CUDA uint8 [T, 132]");
    const int64_t T = cache_rows.size(0);
    auto out = torch::empty({T, HEAD_DIM}, cache_rows.options().dtype(torch::kFloat32));
    if (T == 0) return out;
    const c10::cuda::OptionalCUDAGuard guard(cache_rows.device());
    auto stream = c10::cuda::getCurrentCUDAStream();
    k_decode_trellis_rows<<<(int)T, 256, 0, stream>>>(
        cache_rows.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(engine_table.data_ptr<at::Half>()),
        out.data_ptr<float>(),
        do_unrotate,
        (int)T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("store_trellis_cache", &store_trellis_cache,
          "Fused SMEM FWHT-256 + RMS + L=12 K=4 Viterbi encode directly into vLLM paged cache (132 B/vec)");
    m.def("store_trellis_kv_cache", &store_trellis_kv_cache,
          "Single-launch fused SMEM K+V trellis-kv encode directly into paged caches (132 B/vec)");
    m.def("qsa_trellis_attention", &qsa_trellis_attention,
          "QSA sparse paged attention over 4-bit trellis-coded KV cache with fused FWHT + sigmoid gate");
    m.def("decode_trellis_rows", &decode_trellis_rows,
          "Decode contiguous [T, 132] trellis cache rows to fp32 [T, 256]");
}
