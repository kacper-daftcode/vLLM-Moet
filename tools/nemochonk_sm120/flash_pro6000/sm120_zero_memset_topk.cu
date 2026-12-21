// SPDX-License-Identifier: Apache-2.0
// SM120 Zero-Memset Adaptive Radix Top-K (K = 2048) for DSA Sparse-MQA Indexer (v2).
//
// Eliminates the 15x `cudaMemsetAsync` Copy-Engine graph node that triggers a
// 7.0-7.5 us Compute->Memset->Compute cross-engine stall before `persistent_topk_kernel`
// in multi-stream CUDA graphs on RTX PRO 6000 Blackwell (SM120).
//
// v2 improvements:
//   - Warp-aggregated atomics (`__ballot_sync` + `__popc`) for `out_cnt` and `cand_cnt`
//     (up to 32x fewer global atomic operations on hot counters).
//   - Multi-CTA parallel radix activates immediately at `L > 2048` with `cdiv(L, 1024)`
//     active CTAs/row (eliminating the single-CTA bottleneck at `L = 4096..8192`).
//   - ZERO `cudaMemsetAsync` calls (workspace is self-cleaning in-kernel while hot in L2).
//   - Lightweight footprint: 256 threads/CTA, ~8.5 KiB static SMEM (vs 1024 threads,
//     35,968 B dynamic SMEM in vLLM's `persistent_topk_kernel`).

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace sm120_topk {

constexpr int kTopK = 2048;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8
constexpr int kRadix11 = 2048;
constexpr int kRadix10 = 1024;
constexpr int kMaxCand = 8192;  // per-row fast-path candidate buffer (64 KiB)

struct alignas(128) RowState {
    uint32_t hist1[kRadix11];    // 8 KiB
    uint32_t hist2[kRadix11];    // 8 KiB
    uint32_t arr1;
    uint32_t arr2;
    uint32_t arr3;
    uint32_t arr4;
    uint32_t gen1;
    uint32_t gen2;
    uint32_t gen3;
    uint32_t out_cnt;
    uint32_t cand_cnt;
    uint32_t eq3_taken;
    uint32_t b1;
    uint32_t rem1;
    uint32_t eq1;
    uint32_t b2;
    uint32_t rem2;
    uint32_t eq2;
    uint32_t b3;
    uint32_t rem3;
    uint32_t pad[14];
    uint32_t cand_key[kMaxCand]; // 32 KiB
    int32_t  cand_idx[kMaxCand]; // 32 KiB
};

static_assert(sizeof(RowState) % 128 == 0, "RowState must be 128B aligned");

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;  // NaN -> smallest
    uint32_t mask = -int32_t(b >> 31) | 0x80000000u;
    return b ^ mask;
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_rel_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

// Warp-aggregated atomic reserve: all active lanes with pred==true receive unique contiguous offsets.
__device__ __forceinline__ uint32_t warp_atomic_inc(uint32_t* counter, bool pred) {
    uint32_t mask = __ballot_sync(0xffffffffu, pred);
    if (mask == 0u) return 0u;
    int lane = threadIdx.x & 31;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) {
        base = atomicAdd(counter, (uint32_t)__popc(mask));
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    uint32_t rank = (uint32_t)__popc(mask & ((1u << lane) - 1u));
    return base + rank;
}

template <int NBINS>
__device__ __forceinline__ void find_pivot_desc(
    const uint32_t* __restrict__ hist,
    uint32_t target_k,
    uint32_t* s_warp_sums,
    uint32_t* s_out_triple)
{
    constexpr int kPerThread = NBINS / kThreads;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t local_cnt[kPerThread];
    uint32_t tsum = 0;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        int bin = (NBINS - 1) - (tid * kPerThread + j);
        uint32_t c = hist[bin];
        local_cnt[j] = c;
        tsum += c;
    }

    uint32_t w_inc = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += up;
    }
    if (lane == 31) s_warp_sums[warp] = w_inc;
    __syncthreads();

    if (warp == 0) {
        uint32_t ws = (lane < kWarps) ? s_warp_sums[lane] : 0u;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t up = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += up;
        }
        if (lane < kWarps) s_warp_sums[lane] = ws;
    }
    __syncthreads();

    uint32_t warp_base = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
    uint32_t thread_excl = warp_base + (w_inc - tsum);
    uint32_t thread_incl = warp_base + w_inc;

    if (thread_excl < target_k && thread_incl >= target_k) {
        uint32_t running = thread_excl;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            uint32_t c = local_cnt[j];
            if (running + c >= target_k) {
                uint32_t bin = (uint32_t)((NBINS - 1) - (tid * kPerThread + j));
                s_out_triple[0] = bin;
                s_out_triple[1] = target_k - running;
                s_out_triple[2] = c;
                break;
            }
            running += c;
        }
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads, 4)
sm120_zero_memset_topk_kernel(
    const float* __restrict__ logits,
    int64_t logits_stride0,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_idx,
    RowState* __restrict__ states,
    int num_rows,
    int max_seq_len,
    int max_ctas_per_row)
{
    const int row = blockIdx.y;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= num_rows) return;

    int L = __ldg(row_ends + row);
    if (L > max_seq_len) L = max_seq_len;
    if (L < 0) L = 0;

    int32_t* row_out = out_idx + (int64_t)row * kTopK;

    // --- FAST PATH 1: L <= 2048 (vectorized int4 fill by CTA 0, zero workspace touched!) ---
    if (L <= kTopK) {
        if (cta != 0) return;
        int4* out4 = reinterpret_cast<int4*>(row_out);
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int vec_idx = iter * kThreads + tid;
            int base = vec_idx << 2;
            int4 v;
            v.x = (base + 0 < L) ? (base + 0) : -1;
            v.y = (base + 1 < L) ? (base + 1) : -1;
            v.z = (base + 2 < L) ? (base + 2) : -1;
            v.w = (base + 3 < L) ? (base + 3) : -1;
            out4[vec_idx] = v;
        }
        return;
    }

    // --- PATH 2: L > 2048 (Multi-CTA parallel radix, ZERO cudaMemsetAsync!) ---
    int active_ctas = (L + 1023) >> 10;
    if (active_ctas > max_ctas_per_row) active_ctas = max_ctas_per_row;
    if (active_ctas < 1) active_ctas = 1;
    if (cta >= active_ctas) return;

    __shared__ uint32_t s_hist[kRadix11];  // 8192 B
    __shared__ uint32_t s_warp[kWarps];    // 32 B
    __shared__ uint32_t s_triple[4];       // 16 B
    __shared__ uint32_t s_local_cnt;
    __shared__ uint32_t s_g1, s_g2, s_g3, s_is_last;

    const float* row_logits = logits + (int64_t)row * logits_stride0;
    RowState* st = states + row;

    if (tid == 0) {
        s_g1 = ld_acq_u32(&st->gen1);
        s_g2 = ld_acq_u32(&st->gen2);
        s_g3 = ld_acq_u32(&st->gen3);
    }
    for (int i = tid; i < kRadix11; i += kThreads) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t g1_cur = s_g1;
    const uint32_t g2_cur = s_g2;
    const uint32_t g3_cur = s_g3;

    const bool aligned16 = (reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0;
    const int L4 = L >> 2;
    const int vecs_per_cta = (L4 + active_ctas - 1) / active_ctas;
    const int v_start = cta * vecs_per_cta;
    const int v_end = min(L4, v_start + vecs_per_cta);
    const int e_start = v_start << 2;
    const int e_end = (cta == active_ctas - 1) ? L : (v_end << 2);

    // --- Pass 1: Parallel coalesced float4 scan -> SMEM hist1 -> global hist1 ---
    if (aligned16) {
        const float4* p4 = reinterpret_cast<const float4*>(row_logits);
        for (int i = v_start + tid; i < v_end; i += kThreads) {
            float4 v = __ldg(p4 + i);
            atomicAdd(&s_hist[float_to_ordered_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(v.w) >> 21], 1u);
        }
        if (cta == active_ctas - 1) {
            for (int i = (L4 << 2) + tid; i < L; i += kThreads) {
                atomicAdd(&s_hist[float_to_ordered_u32(__ldg(row_logits + i)) >> 21], 1u);
            }
        }
    } else {
        for (int i = e_start + tid; i < e_end; i += kThreads) {
            atomicAdd(&s_hist[float_to_ordered_u32(__ldg(row_logits + i)) >> 21], 1u);
        }
    }
    __syncthreads();

    if (active_ctas == 1) {
        find_pivot_desc<kRadix11>(s_hist, kTopK, s_warp, s_triple);
    } else {
        for (int i = tid; i < kRadix11; i += kThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist1[i], c);
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr1, 1u);
            s_is_last = (prev + 1u == (uint32_t)active_ctas) ? 1u : 0u;
        }
        __syncthreads();

        if (s_is_last) {
            find_pivot_desc<kRadix11>(st->hist1, kTopK, s_warp, s_triple);
            for (int i = tid; i < kRadix11; i += kThreads) st->hist1[i] = 0u;
            if (tid == 0) {
                st->b1 = s_triple[0];
                st->rem1 = s_triple[1];
                st->eq1 = s_triple[2];
                st->arr1 = 0u;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen1, g1_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen1) == g1_cur) {}
                s_triple[0] = st->b1;
                s_triple[1] = st->rem1;
                s_triple[2] = st->eq1;
            }
            __syncthreads();
        }
    }

    const uint32_t b1 = s_triple[0];
    const uint32_t rem1 = s_triple[1];
    const uint32_t eq1 = s_triple[2];

    // Special exact boundary after Pass 1: rem1 == eq1 -> emit all >= b1 and reset out_cnt!
    if (rem1 == eq1) {
        int lim = ((e_end - e_start + kThreads - 1) / kThreads) * kThreads;
        for (int off = tid; off < lim; off += kThreads) {
            int i = e_start + off;
            bool hit = (i < e_end) && ((float_to_ordered_u32(__ldg(row_logits + i)) >> 21) >= b1);
            uint32_t pos = warp_atomic_inc(&st->out_cnt, hit);
            if (hit) row_out[pos] = i;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr2, 1u);
            if (prev + 1u == (uint32_t)active_ctas) {
                st->out_cnt = 0u;
                st->arr2 = 0u;
            }
        }
        return;
    }

    // --- Pass 2: Parallel scan with warp-aggregated atomics! ---
    const bool use_cand = (eq1 <= (uint32_t)kMaxCand);
    for (int i = tid; i < kRadix11; i += kThreads) s_hist[i] = 0u;
    __syncthreads();

    if (aligned16) {
        const float4* p4 = reinterpret_cast<const float4*>(row_logits);
        int nv = v_end - v_start;
        int nv_round = ((nv + kThreads - 1) / kThreads) * kThreads;
        for (int off = tid; off < nv_round; off += kThreads) {
            int i = v_start + off;
            bool valid_v = (i < v_end);
            uint32_t ks[4] = {0u, 0u, 0u, 0u};
            if (valid_v) {
                float4 v = __ldg(p4 + i);
                ks[0] = float_to_ordered_u32(v.x);
                ks[1] = float_to_ordered_u32(v.y);
                ks[2] = float_to_ordered_u32(v.z);
                ks[3] = float_to_ordered_u32(v.w);
            }
            int base = i << 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t t11 = ks[j] >> 21;
                bool is_gt = valid_v && (t11 > b1);
                bool is_eq = valid_v && (t11 == b1);
                uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
                if (is_gt) row_out[opos] = base + j;
                if (is_eq) atomicAdd(&s_hist[(ks[j] >> 10) & 0x7FFu], 1u);
                if (use_cand) {
                    uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                    if (is_eq) {
                        st->cand_key[cpos] = ks[j];
                        st->cand_idx[cpos] = base + j;
                    }
                }
            }
        }
        if (cta == active_ctas - 1) {
            int tail_start = L4 << 2;
            int tail_n = L - tail_start;
            if (tail_n > 0) {
                int i = tail_start + tid;
                bool valid_t = (i < L);
                uint32_t k = valid_t ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
                uint32_t t11 = k >> 21;
                bool is_gt = valid_t && (t11 > b1);
                bool is_eq = valid_t && (t11 == b1);
                uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
                if (is_gt) row_out[opos] = i;
                if (is_eq) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (use_cand) {
                    uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                    if (is_eq) {
                        st->cand_key[cpos] = k;
                        st->cand_idx[cpos] = i;
                    }
                }
            }
        }
    } else {
        int lim = ((e_end - e_start + kThreads - 1) / kThreads) * kThreads;
        for (int off = tid; off < lim; off += kThreads) {
            int i = e_start + off;
            bool valid_e = (i < e_end);
            uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
            uint32_t t11 = k >> 21;
            bool is_gt = valid_e && (t11 > b1);
            bool is_eq = valid_e && (t11 == b1);
            uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
            if (is_gt) row_out[opos] = i;
            if (is_eq) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
            if (use_cand) {
                uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
                if (is_eq) {
                    st->cand_key[cpos] = k;
                    st->cand_idx[cpos] = i;
                }
            }
        }
    }
    __syncthreads();

    if (active_ctas > 1) {
        for (int i = tid; i < kRadix11; i += kThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist2[i], c);
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr2, 1u);
            s_is_last = (prev + 1u == (uint32_t)active_ctas) ? 1u : 0u;
        }
        __syncthreads();
    } else {
        if (tid == 0) s_is_last = 1u;
        __syncthreads();
    }

    if (use_cand) {
        if (!s_is_last) return;

        const uint32_t* h2_src = (active_ctas > 1) ? st->hist2 : s_hist;
        find_pivot_desc<kRadix11>(h2_src, rem1, s_warp, s_triple);
        if (active_ctas > 1) {
            for (int i = tid; i < kRadix11; i += kThreads) st->hist2[i] = 0u;
        }
        const uint32_t b2 = s_triple[0];
        const uint32_t rem2 = s_triple[1];
        const uint32_t eq2 = s_triple[2];
        const uint32_t n_cand = st->cand_cnt;
        const uint32_t pfx2 = (b1 << 11) | b2;

        if (tid == 0) {
            s_local_cnt = st->out_cnt;
            st->arr2 = 0u;
            st->out_cnt = 0u;
            st->cand_cnt = 0u;
        }
        __syncthreads();

        uint32_t n_cand_round = ((n_cand + kThreads - 1) / kThreads) * kThreads;
        if (rem2 == eq2) {
            for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
                bool hit = (i < n_cand) && (((st->cand_key[i] >> 10) & 0x7FFu) >= b2);
                uint32_t pos = warp_atomic_inc(&s_local_cnt, hit);
                if (hit) row_out[pos] = st->cand_idx[i];
            }
            return;
        }

        // Pass 3 in SMEM over compacted n_cand (<= 8192)!
        for (int i = tid; i < kRadix10; i += kThreads) s_hist[i] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
            bool valid_c = (i < n_cand);
            uint32_t k = valid_c ? st->cand_key[i] : 0u;
            uint32_t m11 = (k >> 10) & 0x7FFu;
            bool is_gt = valid_c && (m11 > b2);
            bool is_eq = valid_c && (m11 == b2);
            uint32_t pos = warp_atomic_inc(&s_local_cnt, is_gt);
            if (is_gt) row_out[pos] = st->cand_idx[i];
            if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
        __syncthreads();

        find_pivot_desc<kRadix10>(s_hist, rem2, s_warp, s_triple);
        const uint32_t b3 = s_triple[0];
        const uint32_t rem3 = s_triple[1];
        const uint32_t target_key = (pfx2 << 10) | b3;
        if (tid == 0) s_triple[3] = 0u;
        __syncthreads();

        for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
            bool valid_c = (i < n_cand);
            uint32_t k = valid_c ? st->cand_key[i] : 0u;
            bool in_p2 = valid_c && ((k >> 10) == pfx2);
            bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
            bool is_eq = in_p2 && (k == target_key);
            uint32_t t = warp_atomic_inc(&s_triple[3], is_eq);
            bool emit = is_gt || (is_eq && (t < rem3));
            uint32_t pos = warp_atomic_inc(&s_local_cnt, emit);
            if (emit) row_out[pos] = st->cand_idx[i];
        }
        return;
    }

    // --- OVERFLOW-PROOF FALLBACK PATH (eq1 > kMaxCand) ---
    if (active_ctas > 1) {
        if (s_is_last) {
            find_pivot_desc<kRadix11>(st->hist2, rem1, s_warp, s_triple);
            for (int i = tid; i < kRadix11; i += kThreads) st->hist2[i] = 0u;
            if (tid == 0) {
                st->b2 = s_triple[0];
                st->rem2 = s_triple[1];
                st->eq2 = s_triple[2];
                st->arr2 = 0u;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen2, g2_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen2) == g2_cur) {}
                s_triple[0] = st->b2;
                s_triple[1] = st->rem2;
                s_triple[2] = st->eq2;
            }
            __syncthreads();
        }
    } else {
        find_pivot_desc<kRadix11>(s_hist, rem1, s_warp, s_triple);
    }

    const uint32_t b2 = s_triple[0];
    const uint32_t rem2 = s_triple[1];
    const uint32_t pfx2 = (b1 << 11) | b2;

    for (int i = tid; i < kRadix10; i += kThreads) s_hist[i] = 0u;
    __syncthreads();

    int lim = ((e_end - e_start + kThreads - 1) / kThreads) * kThreads;
    for (int off = tid; off < lim; off += kThreads) {
        int i = e_start + off;
        bool valid_e = (i < e_end);
        uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
        bool in_b1 = valid_e && ((k >> 21) == b1);
        uint32_t k22 = k >> 10;
        bool is_gt = in_b1 && (k22 > pfx2);
        bool is_eq = in_b1 && (k22 == pfx2);
        uint32_t pos = warp_atomic_inc(&st->out_cnt, is_gt);
        if (is_gt) row_out[pos] = i;
        if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();

    if (active_ctas > 1) {
        for (int i = tid; i < kRadix10; i += kThreads) {
            uint32_t c = s_hist[i];
            if (c) atomicAdd(&st->hist1[i], c);
        }
        __threadfence();
        __syncthreads();

        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->arr3, 1u);
            s_is_last = (prev + 1u == (uint32_t)active_ctas) ? 1u : 0u;
        }
        __syncthreads();

        if (s_is_last) {
            find_pivot_desc<kRadix10>(st->hist1, rem2, s_warp, s_triple);
            for (int i = tid; i < kRadix10; i += kThreads) st->hist1[i] = 0u;
            if (tid == 0) {
                st->b3 = s_triple[0];
                st->rem3 = s_triple[1];
                st->arr3 = 0u;
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) st_rel_u32(&st->gen3, g3_cur + 1u);
        } else {
            if (tid == 0) {
                while (ld_acq_u32(&st->gen3) == g3_cur) {}
                s_triple[0] = st->b3;
                s_triple[1] = st->rem3;
            }
            __syncthreads();
        }
    } else {
        find_pivot_desc<kRadix10>(s_hist, rem2, s_warp, s_triple);
    }

    const uint32_t b3 = s_triple[0];
    const uint32_t rem3 = s_triple[1];
    const uint32_t target_key = (pfx2 << 10) | b3;

    for (int off = tid; off < lim; off += kThreads) {
        int i = e_start + off;
        bool valid_e = (i < e_end);
        uint32_t k = valid_e ? float_to_ordered_u32(__ldg(row_logits + i)) : 0u;
        bool in_p2 = valid_e && ((k >> 10) == pfx2);
        bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
        bool is_eq = in_p2 && (k == target_key);
        uint32_t t = warp_atomic_inc(&st->eq3_taken, is_eq);
        bool emit = is_gt || (is_eq && (t < rem3));
        uint32_t pos = warp_atomic_inc(&st->out_cnt, emit);
        if (emit) row_out[pos] = i;
    }
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        uint32_t prev = atomicAdd(&st->arr4, 1u);
        if (prev + 1u == (uint32_t)active_ctas) {
            st->out_cnt = 0u;
            st->eq3_taken = 0u;
            st->arr4 = 0u;
        }
    }
}

}  // namespace sm120_topk

extern "C" size_t sm120_zero_memset_topk_workspace_bytes(int max_rows) {
    return (size_t)max_rows * sizeof(sm120_topk::RowState);
}

extern "C" int sm120_zero_memset_topk_f32(
    const float* logits,
    int64_t logits_stride0,
    const int32_t* row_ends,
    int32_t* out_idx,
    void* workspace,
    int num_rows,
    int max_seq_len,
    int topk,
    cudaStream_t stream)
{
    if (topk != 2048 || num_rows <= 0) return -1;
    int ctas_per_row = 128 / num_rows;
    if (ctas_per_row > 32) ctas_per_row = 32;
    if (ctas_per_row < 1) ctas_per_row = 1;
    if (max_seq_len <= sm120_topk::kTopK) {
        ctas_per_row = 1;
    }
    dim3 grid(ctas_per_row, num_rows, 1);
    dim3 block(sm120_topk::kThreads, 1, 1);
    sm120_topk::sm120_zero_memset_topk_kernel<<<grid, block, 0, stream>>>(
        logits,
        logits_stride0,
        row_ends,
        out_idx,
        reinterpret_cast<sm120_topk::RowState*>(workspace),
        num_rows,
        max_seq_len,
        ctas_per_row);
    return (int)cudaGetLastError();
}
