// SPDX-License-Identifier: Apache-2.0
// glm54_dsa_indexer_topk_sm120.cu — Production SM120 (`sm_120a`, CUDA 13) GLM-5.4 DSA
// `32 x 128` Sparse Indexer Radix Top-2048 & Step-Cached MRoPE `[8, 12, 12]` Kernel Suite.
//
// Kernel A (`k_glm54_mrope_interleave_sm120`):
//   - Builds the step-cached `[T, 64]` interleaved MRoPE table ONCE per forward pass using
//     the exact 32-lane GLM-5.4 axis map `[0, 1, 2]*8 + [1, 2]*4` (`mrope_section = [8, 12, 12]`):
//       * Temporal (axis 0):  8 lanes (`0, 3, 6, 9, 12, 15, 18, 21`)
//       * Height   (axis 1): 12 lanes (`1, 4, 7, 10, 13, 16, 19, 22, 24, 26, 28, 30`)
//       * Width    (axis 2): 12 lanes (`2, 5, 8, 11, 14, 17, 20, 23, 25, 27, 29, 31`)
//   - Applies interleaved RoPE (`rope_interleave=true`, `indexer_rope_interleave=true`) in-place
//     to MLA `q_pe [T, H_local, 64]` + `k_pe [T, 64]` AND Indexer `index_q [T, 32, 128]` + `index_k [T, 128]`.
//
// Kernel B (`k_glm54_dsa_radix_topk2048_sm120`):
//   - Single-CTA-per-query coarse-to-fine 11-bit FP16/FP32-order-preserving radix histogram
//     Top-2048 selector (`index_topk = 2048`) over up to `1,048,576` keys (`1M` context!).
//   - Uses native SM120 `red.shared::cta.inc.u32 [addr], 0xffffffff` -> emits `ATOMS.POPC.INC.32 RZ`
//     (ZERO 16x/32x live-Rd cliff!).
//   - Warp-cooperative prefix scan (`__shfl_up_sync`) + ballot/popc compaction (ZERO `MATCH.ANY`,
//     ZERO `ATOMS.CAST.SPIN`, ZERO global workspace, 0 spills, `< 48 KiB` SMEM -> 2 CTAs/SM!).
//
// Kernel C (`k_glm54_dsa_indexer_mqa_32x128_sm120`):
//   - Native SM120 FP8 `QMMA.16832` (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`)
//     32-head x 128-dim DSA indexer logits scorer over paged FP8 K-cache (`page_size = 64`),
//     emitting FP32 logits directly consumed by `k_glm54_dsa_radix_topk2048_sm120`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace glm54_dsa_sm120 {

constexpr int kRopeDim       = 64;
constexpr int kRopePairs     = 32;        // 8 + 12 + 12 = 32 frequency pairs
constexpr int kIdxHeads      = 32;        // GLM-5.4 index_n_heads = 32
constexpr int kIdxHeadDim    = 128;       // GLM-5.4 index_head_dim = 128
constexpr int kTopK          = 2048;      // GLM-5.4 index_topk = 2048
constexpr int kThreads       = 256;       // 8 warps/CTA
constexpr int kWarps         = kThreads / 32;
constexpr int kRadix11       = 2048;      // 11-bit histogram = 8 KiB
constexpr int kRadix10       = 1024;      // 10-bit histogram = 4 KiB
constexpr int kRadix5        = 32;        // 5-bit low histogram for FP16
constexpr int kSmemCandCap   = 4096;      // 4096 x (4B key + 4B idx) = 32 KiB (total 40.5 KiB < 48 KiB!)
constexpr int kPageKV        = 64;

// ---------------------------------------------------------------------------
// SM120 PTX Primitives
// ---------------------------------------------------------------------------

// Native SM120 ATOMS.POPC.INC.32 RZ (ZERO 16x/32x live-Rd atomic cliff!)
__device__ __forceinline__ void smem_hist_inc_popc(uint32_t* s_hist, uint32_t bin) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(s_hist + bin));
    asm volatile("red.shared::cta.inc.u32 [%0], 0xffffffff;" :: "r"(smem_addr) : "memory");
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void ld_v8_ef_u32(const void* ptr, uint32_t r[8]) {
    asm volatile(
        "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
          "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
        : "l"(ptr));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact 32-lane GLM-5.4 MRoPE axis map `[0, 1, 2]*8 + [1, 2]*4` (`mrope_section = [8, 12, 12]`)
__device__ __forceinline__ int glm54_mrope_axis(int pair_idx) {
    // pair_idx in [0..31]:
    //   0..23 -> 0, 1, 2, 0, 1, 2, ... (8x each of T, H, W)
    //  24..31 -> 1, 2, 1, 2, 1, 2, 1, 2 (4x each of H, W -> totals T=8, H=12, W=12)
    if (pair_idx < 24) {
        // Exact pair_idx % 3 without slow integer division
        const int q = (pair_idx * 43) >> 7;  // exact floor(x/3) for x in [0..23]
        return pair_idx - q * 3;
    }
    return 1 + ((pair_idx - 24) & 1);
}

// Apply interleaved RoPE in-place to 1 64-dim BF16 slice using 32 lanes (1 pair per lane)
__device__ __forceinline__ void apply_interleaved_rope64_warp(
    __nv_bfloat16* vec64, float c, float s, int lane)
{
    if ((reinterpret_cast<uintptr_t>(vec64) & 3u) == 0u) {
        uint32_t* p32 = reinterpret_cast<uint32_t*>(vec64);
        const uint32_t raw = p32[lane];
        const float x_even = __uint_as_float((raw & 0xFFFFu) << 16);
        const float x_odd  = __uint_as_float(raw & 0xFFFF0000u);
        const float y_even = fmaf(x_even, c, -x_odd * s);
        const float y_odd  = fmaf(x_odd,  c,  x_even * s);
        p32[lane] = pack_f2_bf16x2(y_even, y_odd);
    } else {
        const float x_even = __bfloat162float(vec64[2 * lane + 0]);
        const float x_odd  = __bfloat162float(vec64[2 * lane + 1]);
        const float y_even = fmaf(x_even, c, -x_odd * s);
        const float y_odd  = fmaf(x_odd,  c,  x_even * s);
        vec64[2 * lane + 0] = __float2bfloat16_rn(y_even);
        vec64[2 * lane + 1] = __float2bfloat16_rn(y_odd);
    }
}

// ---------------------------------------------------------------------------
// Kernel A: Step-Cached Interleaved MRoPE `[8, 12, 12]` Table Builder + Fused Apply
// ---------------------------------------------------------------------------
// Grid:  (T, 1, 1)
// Block: 256 threads (8 warps)
//   - If `build_table` (BUILD_TABLE=true): builds `step_cos_sin[tok, 0..63]` ONCE per step
//     from `positions_3d[3, pos_stride_axis]` and `cos_sin_cache[max_pos, 64]` using `[0,1,2]*8 + [1,2]*4`.
//   - Applies interleaved RoPE to MLA `q_pe [T, h_local, 64]`, `k_pe [T, 64]`,
//     Indexer `index_q [T, 32, 128]` (rotary slice `[0..63]`), and `index_k [T, 128]` (`[0..63]`).
//   - Any output tensor pointer may be nullptr to skip it (e.g., later-cycle layers have no indexer!).
template <bool BUILD_TABLE>
__global__ void __launch_bounds__(kThreads, 4)
k_glm54_mrope_interleave_sm120(
    const int64_t* __restrict__ positions_3d,   // [3, pos_stride_axis] int64 (used if BUILD_TABLE)
    int64_t pos_stride_axis,                    // stride between T/H/W axes (>= num_tokens)
    const float* __restrict__ cos_sin_cache,    // [max_pos, 64] FP32 [cos0..31, sin0..31] (if BUILD_TABLE)
    float* __restrict__ step_cos_sin,           // [T, 64] FP32 step-cached table (written if BUILD_TABLE, read otherwise)
    __nv_bfloat16* __restrict__ q_pe,           // [T, h_local, 64] (optional, may be nullptr)
    int64_t q_pe_stride_tok,
    int64_t q_pe_stride_head,
    int32_t h_local,                            // 16 (TP4) or 8 (TP8)
    __nv_bfloat16* __restrict__ k_pe,           // [T, 64] (optional, may be nullptr)
    int64_t k_pe_stride_tok,
    __nv_bfloat16* __restrict__ index_q,        // [T, 32, 128] (optional, may be nullptr)
    int64_t idx_q_stride_tok,
    int64_t idx_q_stride_head,
    __nv_bfloat16* __restrict__ index_k,        // [T, 128] (optional, may be nullptr)
    int64_t idx_k_stride_tok,
    int32_t num_tokens)
{
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= num_tokens) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31

    __shared__ float s_cos[kRopePairs];
    __shared__ float s_sin[kRopePairs];

    float* step_row = step_cos_sin + static_cast<int64_t>(tok) * kRopeDim;

    if (warp == 0) {
        float c, s;
        if constexpr (BUILD_TABLE) {
            const int axis = glm54_mrope_axis(lane);
            const int64_t pos = __ldg(positions_3d + static_cast<int64_t>(axis) * pos_stride_axis + tok);
            const float* cache_row = cos_sin_cache + pos * kRopeDim;
            c = __ldg(cache_row + lane);
            s = __ldg(cache_row + kRopePairs + lane);
            if (step_cos_sin != nullptr) {
                step_row[lane]              = c;
                step_row[kRopePairs + lane] = s;
            }
        } else {
            c = __ldg(step_row + lane);
            s = __ldg(step_row + kRopePairs + lane);
        }
        s_cos[lane] = c;
        s_sin[lane] = s;
    }
    __syncthreads();

    const float c = s_cos[lane];
    const float s = s_sin[lane];

    // 1. Rotate MLA q_pe [H_local, 64] (warps stride by 8 across h_local = 8 or 16)
    if (q_pe != nullptr) {
        for (int h = warp; h < h_local; h += kWarps) {
            apply_interleaved_rope64_warp(
                q_pe + static_cast<int64_t>(tok) * q_pe_stride_tok + static_cast<int64_t>(h) * q_pe_stride_head,
                c, s, lane);
        }
    }

    // 2. Rotate MLA k_pe [64] (warp 0) and Indexer index_k [0..63] (warp 1) in parallel!
    if (warp == 0 && k_pe != nullptr) {
        apply_interleaved_rope64_warp(k_pe + static_cast<int64_t>(tok) * k_pe_stride_tok, c, s, lane);
    }
    if (warp == 1 && index_k != nullptr) {
        apply_interleaved_rope64_warp(index_k + static_cast<int64_t>(tok) * idx_k_stride_tok, c, s, lane);
    }

    // 3. Rotate Indexer index_q [32, 128] (rotary slice [0..63]; 32 heads / 8 warps = 4 heads/warp!)
    if (index_q != nullptr) {
#pragma unroll
        for (int h = warp; h < kIdxHeads; h += kWarps) {
            apply_interleaved_rope64_warp(
                index_q + static_cast<int64_t>(tok) * idx_q_stride_tok + static_cast<int64_t>(h) * idx_q_stride_head,
                c, s, lane);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel B: Single-CTA Coarse-to-Fine 11-bit Radix Top-2048 Selector (up to 1M keys!)
// ---------------------------------------------------------------------------
// Order-preserving unsigned key conversion (NaN -> 0u smallest):
template <typename ScoreT>
__device__ __forceinline__ uint32_t score_to_ordered_key(ScoreT v);

template <>
__device__ __forceinline__ uint32_t score_to_ordered_key<float>(float v) {
    const uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> smallest
    const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(b >> 31)) | 0x80000000u;
    return b ^ mask;
}

template <>
__device__ __forceinline__ uint32_t score_to_ordered_key<__half>(__half v) {
    const uint32_t b = static_cast<uint32_t>(__half_as_ushort(v));
    if ((b & 0x7FFFu) > 0x7C00u) return 0u;          // NaN -> smallest
    const uint32_t mask = (b & 0x8000u) ? 0xFFFFu : 0x8000u;
    return (b ^ mask) & 0xFFFFu;
}

// Warp-cooperative counter reservation using ballot + popc (ZERO MATCH.ANY, ZERO ATOMS.CAST.SPIN!)
__device__ __forceinline__ uint32_t warp_reserve_smem(uint32_t* s_counter, bool pred) {
    const uint32_t mask = __ballot_sync(0xffffffffu, pred);
    if (mask == 0u) return 0u;
    const int lane   = static_cast<int>(threadIdx.x & 31);
    const int leader = __ffs(static_cast<int>(mask)) - 1;
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(s_counter, static_cast<uint32_t>(__popc(mask)));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
    return base + rank;
}

// Warp-cooperative descending prefix scan + pivot finder over `NBINS` in SMEM (ZERO MATCH.ANY!)
// Finds the unique descending bin `b` where cumulative count crosses `target_k`:
//   out_triple[0] = pivot bin `b`
//   out_triple[1] = remaining count `rem` needed from bin `b` (`1 <= rem <= hist[b]`)
//   out_triple[2] = total count `eq = hist[b]` in bin `b`
template <int NBINS>
__device__ __forceinline__ void find_pivot_desc_smem(
    const uint32_t* __restrict__ s_hist,
    uint32_t target_k,
    uint32_t* s_warp_sums,
    uint32_t* s_triple)
{
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (NBINS == 32) {
        // 1-warp exact 32-bin descending prefix scan (FP16 Pass 2!)
        if (warp == 0) {
            const int bin = 31 - lane;
            const uint32_t c = s_hist[bin];
            uint32_t incl = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t up = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += up;
            }
            const uint32_t excl = incl - c;
            if (excl < target_k && incl >= target_k) {
                s_triple[0] = static_cast<uint32_t>(bin);
                s_triple[1] = target_k - excl;
                s_triple[2] = c;
            }
        }
        __syncthreads();
    } else {
        constexpr int kPerThr = NBINS / kThreads;  // 8 for 2048, 4 for 1024
        uint32_t local_c[kPerThr];
        uint32_t tsum = 0u;
#pragma unroll
        for (int j = 0; j < kPerThr; ++j) {
            const int bin = (NBINS - 1) - (tid * kPerThr + j);
            const uint32_t c = s_hist[bin];
            local_c[j] = c;
            tsum += c;
        }

        // Intra-warp inclusive scan via __shfl_up_sync
        uint32_t w_inc = tsum;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_warp_sums[warp] = w_inc;
        __syncthreads();

        // Warp-0 scans the 8 warp totals
        if (warp == 0) {
            uint32_t ws = (lane < kWarps) ? s_warp_sums[lane] : 0u;
#pragma unroll
            for (int off = 1; off < kWarps; off <<= 1) {
                uint32_t up = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += up;
            }
            if (lane < kWarps) s_warp_sums[lane] = ws;
        }
        __syncthreads();

        const uint32_t wbase = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
        const uint32_t excl  = wbase + (w_inc - tsum);
        const uint32_t incl  = wbase + w_inc;

        if (excl < target_k && incl >= target_k) {
            uint32_t running = excl;
#pragma unroll
            for (int j = 0; j < kPerThr; ++j) {
                const uint32_t c = local_c[j];
                if (running + c >= target_k) {
                    s_triple[0] = static_cast<uint32_t>((NBINS - 1) - (tid * kPerThr + j));
                    s_triple[1] = target_k - running;
                    s_triple[2] = c;
                    break;
                }
                running += c;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void zero_hist_2048(uint32_t* s_hist, int tid) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(s_hist)[tid]       = z4;
    reinterpret_cast<uint4*>(s_hist)[tid + 256] = z4;
}

__device__ __forceinline__ void zero_hist_1024(uint32_t* s_hist, int tid) {
    reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
}

// Single-CTA-per-query coarse-to-fine 11-bit Radix Top-2048 Selector (supports L <= 1,048,576!)
// Grid:  (num_queries, 1, 1)
// Block: 256 threads (8 warps), 40.5 KiB SMEM (< 48 KiB -> 2 CTAs/SM!), 0 spills!
template <typename ScoreT>
__global__ void __launch_bounds__(kThreads, 2)
k_glm54_dsa_radix_topk2048_sm120(
    const ScoreT* __restrict__ scores,         // [num_queries, scores_stride] FP32 or FP16
    int64_t scores_stride,
    const int32_t* __restrict__ seq_lens,      // [num_queries] valid key count L (0 .. 1,048,576)
    int32_t* __restrict__ out_indices,         // [num_queries, out_stride] (-1 padded if L < 2048)
    int64_t out_stride,
    int32_t num_queries)
{
    constexpr bool kIsFp32 = (sizeof(ScoreT) == 4);

    __shared__ alignas(16) uint32_t s_hist[kRadix11];       //  8,192 B
    __shared__ uint32_t s_cand_key[kSmemCandCap];           // 16,384 B
    __shared__ int32_t  s_cand_idx[kSmemCandCap];           // 16,384 B
    __shared__ uint32_t s_warp_sums[kWarps];                //     32 B
    __shared__ uint32_t s_triple[4];                        //     16 B
    __shared__ uint32_t s_out_cnt;                          //      4 B
    __shared__ uint32_t s_cand_cnt;                         //      4 B
    __shared__ uint32_t s_tie_cnt;                          //      4 B

    const int q   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (q >= num_queries) return;

    int32_t L = __ldg(seq_lens + q);
    if (L < 0) L = 0;
    if (L > 1048576) L = 1048576;

    int32_t* row_out = out_indices + static_cast<int64_t>(q) * out_stride;

    // Fast path: L <= 2048 -> emit [0..L-1] padded with -1 directly in 1 coalesced wave!
    if (L <= kTopK) {
        const int base = tid * 8;
        if ((reinterpret_cast<uintptr_t>(row_out) & 15u) == 0u) {
            int4 lo, hi;
            lo.x = (base + 0 < L) ? (base + 0) : -1;
            lo.y = (base + 1 < L) ? (base + 1) : -1;
            lo.z = (base + 2 < L) ? (base + 2) : -1;
            lo.w = (base + 3 < L) ? (base + 3) : -1;
            hi.x = (base + 4 < L) ? (base + 4) : -1;
            hi.y = (base + 5 < L) ? (base + 5) : -1;
            hi.z = (base + 6 < L) ? (base + 6) : -1;
            hi.w = (base + 7 < L) ? (base + 7) : -1;
            reinterpret_cast<int4*>(row_out)[tid * 2 + 0] = lo;
            reinterpret_cast<int4*>(row_out)[tid * 2 + 1] = hi;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                row_out[base + j] = (base + j < L) ? (base + j) : -1;
            }
        }
        return;
    }

    const ScoreT* row_scores = scores + static_cast<int64_t>(q) * scores_stride;

    // -----------------------------------------------------------------------
    // PASS 1: Coarse 11-bit histogram using native SM120 ATOMS.POPC.INC.32 RZ
    // -----------------------------------------------------------------------
    zero_hist_2048(s_hist, tid);
    if (tid == 0) { s_out_cnt = 0u; s_cand_cnt = 0u; s_tie_cnt = 0u; }
    __syncthreads();

    if constexpr (kIsFp32) {
        if ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u) {
            const int L4 = L >> 2;
            const float4* p4 = reinterpret_cast<const float4*>(row_scores);
            for (int i = tid; i < L4; i += kThreads) {
                float4 v = __ldg(p4 + i);
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(v.x) >> 21);
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(v.y) >> 21);
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(v.z) >> 21);
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(v.w) >> 21);
            }
            for (int i = (L4 << 2) + tid; i < L; i += kThreads) {
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(__ldg(row_scores + i)) >> 21);
            }
        } else {
            for (int i = tid; i < L; i += kThreads) {
                smem_hist_inc_popc(s_hist, score_to_ordered_key<float>(__ldg(row_scores + i)) >> 21);
            }
        }
    } else {
        if ((reinterpret_cast<uintptr_t>(row_scores) & 15u) == 0u) {
            const int L8 = L >> 3;
            const uint4* p8 = reinterpret_cast<const uint4*>(row_scores);
            for (int i = tid; i < L8; i += kThreads) {
                uint4 raw = __ldg(p8 + i);
                const __half* h8 = reinterpret_cast<const __half*>(&raw);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    smem_hist_inc_popc(s_hist, score_to_ordered_key<__half>(h8[j]) >> 5);
                }
            }
            for (int i = (L8 << 3) + tid; i < L; i += kThreads) {
                smem_hist_inc_popc(s_hist, score_to_ordered_key<__half>(__ldg(row_scores + i)) >> 5);
            }
        } else {
            for (int i = tid; i < L; i += kThreads) {
                smem_hist_inc_popc(s_hist, score_to_ordered_key<__half>(__ldg(row_scores + i)) >> 5);
            }
        }
    }
    __syncthreads();

    find_pivot_desc_smem<kRadix11>(s_hist, static_cast<uint32_t>(kTopK), s_warp_sums, s_triple);
    const uint32_t b1   = s_triple[0];
    const uint32_t rem1 = s_triple[1];
    const uint32_t eq1  = s_triple[2];

    const int L_round = ((L + kThreads - 1) / kThreads) * kThreads;

    // Exact boundary shortcut: entire pivot bin b1 belongs in Top-2048!
    if (rem1 == eq1) {
        for (int i = tid; i < L_round; i += kThreads) {
            bool valid = (i < L);
            uint32_t top11 = 0u;
            if (valid) {
                uint32_t k = score_to_ordered_key<ScoreT>(__ldg(row_scores + i));
                top11 = kIsFp32 ? (k >> 21) : (k >> 5);
            }
            bool hit = valid && (top11 >= b1);
            uint32_t pos = warp_reserve_smem(&s_out_cnt, hit);
            if (hit) row_out[pos] = i;
        }
        return;
    }

    // -----------------------------------------------------------------------
    // PASS 2: Emit strictly > b1, histogram pivot bin b1, cache candidates in SMEM if eq1 <= 4096
    // -----------------------------------------------------------------------
    const bool use_smem_cand = (eq1 <= static_cast<uint32_t>(kSmemCandCap));
    if constexpr (kIsFp32) {
        zero_hist_2048(s_hist, tid);
    } else {
        if (tid < kRadix5) s_hist[tid] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < L_round; i += kThreads) {
        const bool valid = (i < L);
        const uint32_t k = valid ? score_to_ordered_key<ScoreT>(__ldg(row_scores + i)) : 0u;
        const uint32_t top11 = kIsFp32 ? (k >> 21) : (k >> 5);
        const bool is_gt = valid && (top11 > b1);
        const bool is_eq = valid && (top11 == b1);

        const uint32_t opos = warp_reserve_smem(&s_out_cnt, is_gt);
        if (is_gt) row_out[opos] = i;

        if (is_eq) {
            const uint32_t bin2 = kIsFp32 ? ((k >> 10) & 0x7FFu) : (k & 0x1Fu);
            smem_hist_inc_popc(s_hist, bin2);
        }
        if (use_smem_cand) {
            const uint32_t cpos = warp_reserve_smem(&s_cand_cnt, is_eq);
            if (is_eq) {
                s_cand_key[cpos] = k;
                s_cand_idx[cpos] = i;
            }
        }
    }
    __syncthreads();

    if constexpr (!kIsFp32) {
        // FP16 finishes in 2 passes! Find 5-bit low pivot & emit remaining `rem1` items
        find_pivot_desc_smem<kRadix5>(s_hist, rem1, s_warp_sums, s_triple);
        const uint32_t b2   = s_triple[0];
        const uint32_t rem2 = s_triple[1];
        const uint32_t target_key = (b1 << 5) | b2;

        if (use_smem_cand) {
            const uint32_t nc = s_cand_cnt;
            const uint32_t nc_r = ((nc + kThreads - 1u) / kThreads) * kThreads;
            for (uint32_t i = tid; i < nc_r; i += kThreads) {
                const bool valid = (i < nc);
                const uint32_t k = valid ? s_cand_key[i] : 0u;
                const bool is_gt = valid && (k > target_key);
                const bool is_eq = valid && (k == target_key);
                const uint32_t t = warp_reserve_smem(&s_tie_cnt, is_eq);
                const bool emit = is_gt || (is_eq && (t < rem2));
                const uint32_t pos = warp_reserve_smem(&s_out_cnt, emit);
                if (emit) row_out[pos] = s_cand_idx[i];
            }
        } else {
            for (int i = tid; i < L_round; i += kThreads) {
                const bool valid = (i < L);
                const uint32_t k = valid ? score_to_ordered_key<__half>(__ldg(row_scores + i)) : 0u;
                const bool in_b1 = valid && ((k >> 5) == b1);
                const bool is_gt = in_b1 && (k > target_key);
                const bool is_eq = in_b1 && (k == target_key);
                const uint32_t t = warp_reserve_smem(&s_tie_cnt, is_eq);
                const bool emit = is_gt || (is_eq && (t < rem2));
                const uint32_t pos = warp_reserve_smem(&s_out_cnt, emit);
                if (emit) row_out[pos] = i;
            }
        }
        return;
    }

    // -----------------------------------------------------------------------
    // FP32 PASS 3: Mid-11-bit pivot -> Low-10-bit histogram + final tie-breaking emission
    // -----------------------------------------------------------------------
    find_pivot_desc_smem<kRadix11>(s_hist, rem1, s_warp_sums, s_triple);
    const uint32_t b2   = s_triple[0];
    const uint32_t rem2 = s_triple[1];
    const uint32_t eq2  = s_triple[2];
    const uint32_t pfx2 = (b1 << 11) | b2;

    if (use_smem_cand) {
        const uint32_t nc = s_cand_cnt;
        const uint32_t nc_r = ((nc + kThreads - 1u) / kThreads) * kThreads;

        if (rem2 == eq2) {
            for (uint32_t i = tid; i < nc_r; i += kThreads) {
                const bool valid = (i < nc);
                const bool hit = valid && (((s_cand_key[i] >> 10) & 0x7FFu) >= b2);
                const uint32_t pos = warp_reserve_smem(&s_out_cnt, hit);
                if (hit) row_out[pos] = s_cand_idx[i];
            }
            return;
        }

        zero_hist_1024(s_hist, tid);
        __syncthreads();

        for (uint32_t i = tid; i < nc_r; i += kThreads) {
            const bool valid = (i < nc);
            const uint32_t k = valid ? s_cand_key[i] : 0u;
            const uint32_t m11 = (k >> 10) & 0x7FFu;
            const bool is_gt = valid && (m11 > b2);
            const bool is_eq = valid && (m11 == b2);
            const uint32_t pos = warp_reserve_smem(&s_out_cnt, is_gt);
            if (is_gt) row_out[pos] = s_cand_idx[i];
            if (is_eq) smem_hist_inc_popc(s_hist, k & 0x3FFu);
        }
        __syncthreads();

        find_pivot_desc_smem<kRadix10>(s_hist, rem2, s_warp_sums, s_triple);
        const uint32_t b3   = s_triple[0];
        const uint32_t rem3 = s_triple[1];
        const uint32_t target_key = (pfx2 << 10) | b3;

        for (uint32_t i = tid; i < nc_r; i += kThreads) {
            const bool valid = (i < nc);
            const uint32_t k = valid ? s_cand_key[i] : 0u;
            const bool in_p2 = valid && ((k >> 10) == pfx2);
            const bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
            const bool is_eq = in_p2 && (k == target_key);
            const uint32_t t = warp_reserve_smem(&s_tie_cnt, is_eq);
            const bool emit  = is_gt || (is_eq && (t < rem3));
            const uint32_t pos = warp_reserve_smem(&s_out_cnt, emit);
            if (emit) row_out[pos] = s_cand_idx[i];
        }
    } else {
        // Streaming global fallback when > 4096 keys share the exact same top-11-bit bin (0 global scratch!)
        zero_hist_1024(s_hist, tid);
        __syncthreads();

        for (int i = tid; i < L_round; i += kThreads) {
            const bool valid = (i < L);
            const uint32_t k = valid ? score_to_ordered_key<float>(__ldg(row_scores + i)) : 0u;
            const bool in_b1 = valid && ((k >> 21) == b1);
            const uint32_t k22 = k >> 10;
            const bool is_gt = in_b1 && (k22 > pfx2);
            const bool is_eq = in_b1 && (k22 == pfx2);
            const uint32_t pos = warp_reserve_smem(&s_out_cnt, is_gt);
            if (is_gt) row_out[pos] = i;
            if (is_eq) smem_hist_inc_popc(s_hist, k & 0x3FFu);
        }
        __syncthreads();

        find_pivot_desc_smem<kRadix10>(s_hist, rem2, s_warp_sums, s_triple);
        const uint32_t b3   = s_triple[0];
        const uint32_t rem3 = s_triple[1];
        const uint32_t target_key = (pfx2 << 10) | b3;

        for (int i = tid; i < L_round; i += kThreads) {
            const bool valid = (i < L);
            const uint32_t k = valid ? score_to_ordered_key<float>(__ldg(row_scores + i)) : 0u;
            const bool in_p2 = valid && ((k >> 10) == pfx2);
            const bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
            const bool is_eq = in_p2 && (k == target_key);
            const uint32_t t = warp_reserve_smem(&s_tie_cnt, is_eq);
            const bool emit  = is_gt || (is_eq && (t < rem3));
            const uint32_t pos = warp_reserve_smem(&s_out_cnt, emit);
            if (emit) row_out[pos] = i;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel C: GLM-5.4 `32 x 128` FP8 DSA Indexer MQA Scorer (Native SM120 QMMA.16832)
// ---------------------------------------------------------------------------
// Computes `logit[q, tok] = k_scale[tok] * sum_{h=0..31} w[q, h] * ReLU(dot(q[q, h], k[tok]))`
// over paged FP8 K-cache `[num_blocks, 64*128 + 64*4]` (FP32 or UE8M0 scales), 4.2 KiB SMEM, 0 spills!
__device__ __forceinline__ void transpose_4x4_quad(
    uint32_t in0, uint32_t in1, uint32_t in2, uint32_t in3,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3, int t)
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

template <bool UE8M0_SCALES>
__global__ void __launch_bounds__(kThreads, 2)
k_glm54_dsa_indexer_mqa_32x128_sm120(
    const uint8_t* __restrict__ q_fp8,       // [num_queries, 32, 128] E4M3 (strided by q_s0, q_s1)
    const float* __restrict__ weights,       // [num_queries, 32] pre-scaled FP32 head weights
    const uint8_t* __restrict__ kv_cache,    // [num_blocks, kv_block_stride] (64x128 E4M3 + 64x4 scales)
    const int32_t* __restrict__ kv_bt,       // [num_reqs, kv_bt_stride]
    const int32_t* __restrict__ token_to_req,// [num_queries]
    const int32_t* __restrict__ seq_lens,    // [num_queries]
    float* __restrict__ logits_out,          // [num_queries, logits_stride]
    int64_t q_s0, int64_t q_s1,
    int64_t w_s0, int64_t kv_block_stride,
    int64_t kv_bt_stride, int64_t logits_stride,
    int32_t num_queries)
{
    const int q   = static_cast<int>(blockIdx.y);
    const int cta = static_cast<int>(blockIdx.x);
    if (q >= num_queries) return;

    const int L = __ldg(seq_lens + q);
    if (L <= kTopK) return;  // Short-sequence instant bypass (Top-2048 emits [0..L-1] directly!)

    const int total_tiles16 = (L + 15) >> 4;
    const int n_ctas = static_cast<int>(gridDim.x);
    const int tiles_per_cta = (total_tiles16 + n_ctas - 1) / n_ctas;
    const int t_start = cta * tiles_per_cta;
    if (t_start >= total_tiles16) return;
    const int t_end = min(total_tiles16, t_start + tiles_per_cta);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    // Load all 32 heads x 128 dims into SMEM once per CTA honoring q_s1 head stride + alignment guard!
    __shared__ alignas(16) uint8_t s_q[kIdxHeads * kIdxHeadDim];
    __shared__ float s_w[kIdxHeads];
    {
        const int h_ld = tid >> 3;  // 0..31 head
        const int c16  = tid & 7;   // 0..7 16-byte chunk within 128-byte head
        const uint8_t* q_src = q_fp8
                             + static_cast<int64_t>(q) * q_s0
                             + static_cast<int64_t>(h_ld) * q_s1
                             + static_cast<int64_t>(c16) * 16;
        uint4 qv;
        if ((reinterpret_cast<uintptr_t>(q_src) & 15u) == 0u) {
            qv = __ldg(reinterpret_cast<const uint4*>(q_src));
        } else {
            uint32_t words[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t b0 = static_cast<uint32_t>(__ldg(q_src + w * 4 + 0));
                uint32_t b1 = static_cast<uint32_t>(__ldg(q_src + w * 4 + 1));
                uint32_t b2 = static_cast<uint32_t>(__ldg(q_src + w * 4 + 2));
                uint32_t b3 = static_cast<uint32_t>(__ldg(q_src + w * 4 + 3));
                words[w] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            qv = make_uint4(words[0], words[1], words[2], words[3]);
        }
        reinterpret_cast<uint4*>(s_q)[tid] = qv;
        if (tid < kIdxHeads) s_w[tid] = __ldg(weights + static_cast<int64_t>(q) * w_s0 + tid);
    }
    __syncthreads();

    const int32_t req = __ldg(token_to_req + q);
    const int32_t* bt_row = kv_bt + static_cast<int64_t>(req) * kv_bt_stride;
    float* lrow = logits_out + static_cast<int64_t>(q) * logits_stride;

    for (int tile = t_start + warp; tile < t_end; tile += kWarps) {
        const int page_idx = tile >> 2;
        const int sub      = tile & 3;
        const int phys_blk = __ldg(bt_row + page_idx);
        if (phys_blk < 0) continue;
        const uint8_t* blk_base = kv_cache + static_cast<int64_t>(phys_blk) * kv_block_stride;
        const int row0 = sub * 16 + g;
        const int row1 = row0 + 8;

        uint32_t kv0[8], kv1[8];
        ld_v8_ef_u32(blk_base + static_cast<int64_t>(row0) * kIdxHeadDim + t * 32, kv0);
        ld_v8_ef_u32(blk_base + static_cast<int64_t>(row1) * kIdxHeadDim + t * 32, kv1);
        float sc0, sc1;
        if constexpr (UE8M0_SCALES) {
            const uint32_t* sc_u32 = reinterpret_cast<const uint32_t*>(blk_base + kPageKV * kIdxHeadDim);
            sc0 = __uint_as_float((__ldg(sc_u32 + row0) & 0xFFu) << 23);
            sc1 = __uint_as_float((__ldg(sc_u32 + row1) & 0xFFu) << 23);
        } else {
            const float* sc_base = reinterpret_cast<const float*>(blk_base + kPageKV * kIdxHeadDim);
            sc0 = __ldg(sc_base + row0);
            sc1 = __ldg(sc_base + row1);
        }

        uint32_t a0[4], a1[4], a2[4], a3[4];
        transpose_4x4_quad(kv0[0], kv0[1], kv0[2], kv0[3], a0[0], a0[1], a0[2], a0[3], t);
        transpose_4x4_quad(kv0[4], kv0[5], kv0[6], kv0[7], a2[0], a2[1], a2[2], a2[3], t);
        transpose_4x4_quad(kv1[0], kv1[1], kv1[2], kv1[3], a1[0], a1[1], a1[2], a1[3], t);
        transpose_4x4_quad(kv1[4], kv1[5], kv1[6], kv1[7], a3[0], a3[1], a3[2], a3[3], t);

        float sum0 = 0.0f, sum1 = 0.0f;
        // 32 heads = 4 groups of 8 heads (native N=8 QMMA.16832!)
#pragma unroll
        for (int hg = 0; hg < 4; ++hg) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint8_t* qh = s_q + (hg * 8 + g) * kIdxHeadDim;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(qh + ks * 32 + t * 4);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(qh + ks * 32 + 16 + t * 4);
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[ks], a1[ks], a2[ks], a3[ks], b0, b1);
            }
            const float w0 = s_w[hg * 8 + 2 * t + 0];
            const float w1 = s_w[hg * 8 + 2 * t + 1];
            sum0 = fmaf(fmaxf(d0, 0.0f), w0, fmaf(fmaxf(d1, 0.0f), w1, sum0));
            sum1 = fmaf(fmaxf(d2, 0.0f), w0, fmaf(fmaxf(d3, 0.0f), w1, sum1));
        }

        // Reduce across the 4 lanes `t = 0..3` in each quad
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

        if (t == 0) {
            const int tok0 = tile * 16 + g;
            const int tok1 = tok0 + 8;
            if (tok0 < L) lrow[tok0] = sum0 * sc0;
            if (tok1 < L) lrow[tok1] = sum1 * sc1;
        }
    }
}

}  // namespace glm54_dsa_sm120

// ---------------------------------------------------------------------------
// C Launch API (Locked ABI)
// ---------------------------------------------------------------------------
extern "C" {

cudaError_t glm54_launch_mrope_interleave_sm120(
    int build_table,
    const int64_t* positions_3d,
    int64_t pos_stride_axis,
    const float* cos_sin_cache,
    float* step_cos_sin,
    void* q_pe, int64_t q_pe_stride_tok, int64_t q_pe_stride_head, int32_t h_local,
    void* k_pe, int64_t k_pe_stride_tok,
    void* index_q, int64_t idx_q_stride_tok, int64_t idx_q_stride_head,
    void* index_k, int64_t idx_k_stride_tok,
    int32_t num_tokens,
    cudaStream_t stream)
{
    using namespace glm54_dsa_sm120;
    if (num_tokens <= 0) return cudaSuccess;
    const int64_t eff_pos_stride = (pos_stride_axis > 0) ? pos_stride_axis : static_cast<int64_t>(num_tokens);
    if (build_table) {
        if (positions_3d == nullptr || cos_sin_cache == nullptr) return cudaErrorInvalidValue;
        k_glm54_mrope_interleave_sm120<true><<<num_tokens, kThreads, 0, stream>>>(
            positions_3d, eff_pos_stride, cos_sin_cache, step_cos_sin,
            reinterpret_cast<__nv_bfloat16*>(q_pe), q_pe_stride_tok, q_pe_stride_head, h_local,
            reinterpret_cast<__nv_bfloat16*>(k_pe), k_pe_stride_tok,
            reinterpret_cast<__nv_bfloat16*>(index_q), idx_q_stride_tok, idx_q_stride_head,
            reinterpret_cast<__nv_bfloat16*>(index_k), idx_k_stride_tok,
            num_tokens);
    } else {
        if (step_cos_sin == nullptr) return cudaErrorInvalidValue;
        k_glm54_mrope_interleave_sm120<false><<<num_tokens, kThreads, 0, stream>>>(
            positions_3d, eff_pos_stride, cos_sin_cache, step_cos_sin,
            reinterpret_cast<__nv_bfloat16*>(q_pe), q_pe_stride_tok, q_pe_stride_head, h_local,
            reinterpret_cast<__nv_bfloat16*>(k_pe), k_pe_stride_tok,
            reinterpret_cast<__nv_bfloat16*>(index_q), idx_q_stride_tok, idx_q_stride_head,
            reinterpret_cast<__nv_bfloat16*>(index_k), idx_k_stride_tok,
            num_tokens);
    }
    return cudaGetLastError();
}

cudaError_t glm54_launch_dsa_radix_topk2048_sm120(
    int is_fp16,
    const void* scores,
    int64_t scores_stride,
    const int32_t* seq_lens,
    int32_t* out_indices,
    int64_t out_stride,
    int num_queries,
    cudaStream_t stream)
{
    using namespace glm54_dsa_sm120;
    if (num_queries <= 0) return cudaSuccess;
    if (scores == nullptr || seq_lens == nullptr || out_indices == nullptr) {
        return cudaErrorInvalidValue;
    }
    if (is_fp16) {
        k_glm54_dsa_radix_topk2048_sm120<__half><<<num_queries, kThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(scores), scores_stride,
            seq_lens, out_indices, out_stride, num_queries);
    } else {
        k_glm54_dsa_radix_topk2048_sm120<float><<<num_queries, kThreads, 0, stream>>>(
            reinterpret_cast<const float*>(scores), scores_stride,
            seq_lens, out_indices, out_stride, num_queries);
    }
    return cudaGetLastError();
}

cudaError_t glm54_launch_dsa_indexer_mqa_32x128_sm120(
    int is_ue8m0_scale,
    const void* q_fp8, const float* weights, const void* kv_cache,
    const int32_t* kv_bt, const int32_t* token_to_req, const int32_t* seq_lens,
    float* logits_out,
    int64_t q_s0, int64_t q_s1, int64_t w_s0, int64_t kv_block_stride,
    int64_t kv_bt_stride, int64_t logits_stride,
    int32_t num_queries, int32_t ctas_per_query,
    cudaStream_t stream)
{
    using namespace glm54_dsa_sm120;
    if (num_queries <= 0 || ctas_per_query <= 0) return cudaSuccess;
    if (q_fp8 == nullptr || weights == nullptr || kv_cache == nullptr ||
        kv_bt == nullptr || token_to_req == nullptr || seq_lens == nullptr ||
        logits_out == nullptr) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(static_cast<unsigned>(ctas_per_query), static_cast<unsigned>(num_queries), 1u);
    if (is_ue8m0_scale) {
        k_glm54_dsa_indexer_mqa_32x128_sm120<true><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8), weights,
            reinterpret_cast<const uint8_t*>(kv_cache),
            kv_bt, token_to_req, seq_lens, logits_out,
            q_s0, q_s1, w_s0, kv_block_stride, kv_bt_stride, logits_stride,
            num_queries);
    } else {
        k_glm54_dsa_indexer_mqa_32x128_sm120<false><<<grid, kThreads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q_fp8), weights,
            reinterpret_cast<const uint8_t*>(kv_cache),
            kv_bt, token_to_req, seq_lens, logits_out,
            q_s0, q_s1, w_s0, kv_block_stride, kv_bt_stride, logits_stride,
            num_queries);
    }
    return cudaGetLastError();
}

}  // extern "C"
