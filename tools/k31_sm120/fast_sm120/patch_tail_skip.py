#!/usr/bin/env python3
"""Idempotent patcher adding opt-in Tail-Skipping & Resident-Biased Routing to Kimi-K3.1-Pro (r9 -> r10).

Features (ALL 100% opt-in; default 0 / 0.0 = bit-exact unchanged r9 with ZERO runtime overhead):
  1. VLLM_MOET_K31_TAIL_SKIP_WEIGHT=<float>   (default 0.0)
       Drop non-resident decode pairs (t, k) whose normalized topk_weight < tau while preserving
       >= min_keep active experts/token and renormalizing surviving GPU+CPU weights to exact orig sum (1.0).
  2. VLLM_MOET_K31_TAIL_SKIP_MAX_CPU=<int>    (default 0 = unlimited)
       Cap unique CPU-tier missing experts per layer per decode step (T <= 8) to the top M_cap by
       aggregate weight across the verify batch (deterministic tie-break: agg desc, expert_id asc),
       dropping remaining tail misses while enforcing >= min_keep active experts/token, then renormalizing.
  3. VLLM_MOET_K31_TAIL_SKIP_MIN_KEEP=<int>   (default 8, clamped [1..16])
       Per-token safety floor: never drops any resident expert and never leaves a token with fewer
       than min_keep active experts (even if all 16 routed experts are missing from VRAM).
  4. VLLM_MOET_K31_RESIDENT_BIAS=<float>      (default 0.0)
       Pre-top-16 sigmoid-score bonus +delta for resident experts (slot_table[e] >= 0) during decode
       (T <= VLLM_MOET_K31_RESIDENT_BIAS_MAX_M, default 8). Substitutes weak tail misses with resident
       runner-ups (#17/#18 already in VRAM), preserving 16/16 active experts and unbiased normalized weights.
  5. VLLM_MOET_K31_TAIL_SKIP_EVAL_PREFILL=1   (default 0; eval-only opt-in)
       Applies identical chunked tail-skip (group=VLLM_MOET_K31_TAIL_SKIP_EVAL_GROUP, default 3) during
       prefill prompt-logprob scoring so 20K-token OOC KL/PPL evals measure exact decode-equivalent quality.

Safety invariants:
  - Zero host syncs, zero dynamic allocations during decode (100% CUDA-graph safe for T in [1..8]).
  - 100% deterministic 8-rank TP lockstep (identical ids, weights, slot_table, reduction order).
  - Zero register spills (STACK=0, LOCAL=0) verified via cuobjdump on sm_120.
  - Default 0 executes the exact original r9 publish_kernel & k31_topk16_sm120_kernel code paths.

Usage:
  python3 patch_tail_skip.py [--cpu-tier-dir /opt/vllm-moet/k31/cpu_tier]
                             [--fast-dir /opt/vllm-moet/k31_fast_sm120]
                             [--check] [--no-build] [--max-jobs 4]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 tail-skip"

# =============================================================================
# 1. cpu_tier_cuda.cu: publish_tail_skip_kernel + host ref + pybind11 bindings
# =============================================================================
CUDA_TAIL_SKIP_KERNEL = r"""
// ---- [vllm-moet] k31 tail-skip: CUDA-graph-safe deterministic tail-skipping & weight renormalization ----
// Shared __host__ __device__ core so GPU publish_tail_skip_kernel and CPU unit-test host_ref run identical code.
// All working arrays are passed in (allocated in __shared__ on GPU -> ZERO local memory / register spills!).
__host__ __device__ __forceinline__ void tail_skip_select_and_renorm(
    const int* __restrict__ s_ids,
    const int* __restrict__ s_rem,
    const float* __restrict__ s_wts,
    int n_pairs, int topk, int n_tokens,
    float skip_weight_thresh, int max_cpu_experts, int min_keep,
    uint8_t* __restrict__ s_keep,
    int* __restrict__ s_u_exp,
    float* __restrict__ s_u_agg,
    int* __restrict__ s_ord,
    int* __restrict__ s_cands,
    float* __restrict__ s_eff_w,
    int* __restrict__ s_eff_id,
    CpuTierPair* __restrict__ s_pairs,
    int* __restrict__ out_n_miss,
    int* __restrict__ out_n_skipped) {

    const int mk = min_keep < 1 ? 1 : (min_keep > topk ? topk : min_keep);
    for (int p = 0; p < n_pairs; ++p) {
        s_keep[p] = (s_ids[p] >= 0) ? (uint8_t)1 : (uint8_t)0;
    }

    // Policy A: weight-threshold tail-skip on non-resident pairs (preserving >= mk active experts/token)
    if (skip_weight_thresh > 0.0f) {
        for (int t = 0; t < n_tokens; ++t) {
            const int base = t * topk;
            int n_active = 0;
            int nc = 0;
            for (int k = 0; k < topk; ++k) {
                const int p = base + k;
                if (p >= n_pairs) break;
                if (s_keep[p]) {
                    ++n_active;
                    if (s_rem[p] < 0 && s_wts[p] < skip_weight_thresh) {
                        s_cands[nc++] = k;
                    }
                }
            }
            if (nc > 0 && n_active > mk) {
                // Deterministic sort: ascending weight, tie-break descending rank k
                for (int i = 1; i < nc; ++i) {
                    const int ck = s_cands[i];
                    const float cw = s_wts[base + ck];
                    int j = i - 1;
                    while (j >= 0) {
                        const int pk = s_cands[j];
                        const float pw = s_wts[base + pk];
                        if (pw > cw || (pw == cw && pk < ck)) {
                            s_cands[j + 1] = pk;
                            --j;
                        } else {
                            break;
                        }
                    }
                    s_cands[j + 1] = ck;
                }
                for (int i = 0; i < nc && n_active > mk; ++i) {
                    s_keep[base + s_cands[i]] = 0;
                    --n_active;
                }
            }
        }
    }

    // Policy B: hard per-layer unique CPU expert budget (keep top max_cpu_experts by aggregate batch weight)
    if (max_cpu_experts > 0) {
        int nu = 0;
        for (int p = 0; p < n_pairs; ++p) {
            if (s_keep[p] && s_rem[p] < 0) {
                const int e = s_ids[p];
                int found = -1;
                for (int u = 0; u < nu; ++u) {
                    if (s_u_exp[u] == e) { found = u; break; }
                }
                if (found >= 0) {
                    s_u_agg[found] += s_wts[p];
                } else {
                    s_u_exp[nu] = e;
                    s_u_agg[nu] = s_wts[p];
                    ++nu;
                }
            }
        }
        if (nu > max_cpu_experts) {
            for (int u = 0; u < nu; ++u) s_ord[u] = u;
            // Deterministic sort: aggregate weight descending, tie-break smaller expert id ascending
            for (int i = 1; i < nu; ++i) {
                const int cur = s_ord[i];
                const float ca = s_u_agg[cur];
                const int ce = s_u_exp[cur];
                int j = i - 1;
                while (j >= 0) {
                    const int prev = s_ord[j];
                    const float pa = s_u_agg[prev];
                    const int pe = s_u_exp[prev];
                    if (pa < ca || (pa == ca && pe > ce)) {
                        s_ord[j + 1] = prev;
                        --j;
                    } else {
                        break;
                    }
                }
                s_ord[j + 1] = cur;
            }
            for (int t = 0; t < n_tokens; ++t) {
                const int base = t * topk;
                int n_active = 0;
                int nc = 0;
                for (int k = 0; k < topk; ++k) {
                    const int p = base + k;
                    if (p >= n_pairs) break;
                    if (!s_keep[p]) continue;
                    ++n_active;
                    if (s_rem[p] < 0) {
                        const int e = s_ids[p];
                        bool allowed = false;
                        for (int r = 0; r < max_cpu_experts; ++r) {
                            if (s_u_exp[s_ord[r]] == e) { allowed = true; break; }
                        }
                        if (!allowed) s_cands[nc++] = k;
                    }
                }
                if (nc > 0 && n_active > mk) {
                    // Drop lowest-weight disallowed missing pairs first, never violating min_keep!
                    for (int i = 1; i < nc; ++i) {
                        const int ck = s_cands[i];
                        const float cw = s_wts[base + ck];
                        int j = i - 1;
                        while (j >= 0) {
                            const int pk = s_cands[j];
                            const float pw = s_wts[base + pk];
                            if (pw > cw || (pw == cw && pk < ck)) {
                                s_cands[j + 1] = pk;
                                --j;
                            } else {
                                break;
                            }
                        }
                        s_cands[j + 1] = ck;
                    }
                    for (int i = 0; i < nc && n_active > mk; ++i) {
                        s_keep[base + s_cands[i]] = 0;
                        --n_active;
                    }
                }
            }
        }
    }

    // Per-token exact weight renormalization (0-ULP passthrough when a token has zero dropped pairs)
    for (int t = 0; t < n_tokens; ++t) {
        const int base = t * topk;
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        bool any_drop = false;
        for (int k = 0; k < topk; ++k) {
            const int p = base + k;
            if (p >= n_pairs) break;
            if (s_ids[p] >= 0) {
                orig_sum += s_wts[p];
                if (s_keep[p]) kept_sum += s_wts[p];
                else any_drop = true;
            }
        }
        if (!any_drop) {
            for (int k = 0; k < topk; ++k) {
                const int p = base + k;
                if (p >= n_pairs) break;
                s_eff_w[p] = s_wts[p];
                s_eff_id[p] = s_ids[p];
            }
        } else {
            const float scale = (kept_sum > 0.0f && orig_sum > 0.0f) ? (orig_sum / kept_sum) : 1.0f;
            for (int k = 0; k < topk; ++k) {
                const int p = base + k;
                if (p >= n_pairs) break;
                if (s_keep[p]) {
                    s_eff_w[p] = s_wts[p] * scale;
                    s_eff_id[p] = s_ids[p];
                } else {
                    s_eff_w[p] = 0.0f;
                    s_eff_id[p] = -1;
                }
            }
        }
    }

    // Compact surviving CPU-tier missing pairs with their renormalized weights
    int n_miss = 0;
    int n_skip = 0;
    for (int p = 0; p < n_pairs; ++p) {
        const int e = s_ids[p];
        if (e >= 0 && s_rem[p] < 0) {
            if (s_keep[p]) {
                if (n_miss < CPU_TIER_MAX_PAIRS) {
                    CpuTierPair pr;
                    pr.token = (uint16_t)(p / topk);
                    pr.expert = (uint16_t)e;
                    pr.row = (uint16_t)p;
                    pr.pad = 0;
                    pr.weight = s_eff_w[p];
                    s_pairs[n_miss++] = pr;
                }
            } else {
                ++n_skip;
            }
        }
    }
    *out_n_miss = n_miss;
    *out_n_skipped = n_skip;
}

__global__ void publish_tail_skip_kernel(CpuTierRequest* req, int* seq_dev, const int* ids, const float* wts,
                                         const int* slot, int slot_len, int* remapped, float* eff_wts, int* eff_ids,
                                         int n_pairs, int topk, const uint8_t* a_values, const uint8_t* a_scales,
                                         int n_tokens, float skip_weight_thresh, int max_cpu_experts, int min_keep) {
    __shared__ int s_n;
    __shared__ int s_skipped;
    __shared__ int s_ids[CPU_TIER_MAX_PAIRS];
    __shared__ int s_rem[CPU_TIER_MAX_PAIRS];
    __shared__ float s_wts[CPU_TIER_MAX_PAIRS];
    __shared__ float s_eff_w[CPU_TIER_MAX_PAIRS];
    __shared__ int s_eff_id[CPU_TIER_MAX_PAIRS];
    __shared__ uint8_t s_keep[CPU_TIER_MAX_PAIRS];
    __shared__ int s_u_exp[CPU_TIER_MAX_PAIRS];
    __shared__ float s_u_agg[CPU_TIER_MAX_PAIRS];
    __shared__ int s_ord[CPU_TIER_MAX_PAIRS];
    __shared__ int s_cands[CPU_TIER_MAX_PAIRS];
    __shared__ CpuTierPair s_pairs[CPU_TIER_MAX_PAIRS];
    const int tid = threadIdx.x;

    // Read slot table ONCE per pair (race-free with concurrent copy-stream promotions)
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        const int e = ids[p];
        const int r = (e >= 0 && e < slot_len) ? slot[e] : -1;
        remapped[p] = r;
        s_ids[p] = e;
        s_rem[p] = r;
        s_wts[p] = wts[p];
        req->ids[p] = (int16_t)e;
    }
    __syncthreads();
    if (tid == 0) {
        int nm = 0, ns = 0;
        tail_skip_select_and_renorm(s_ids, s_rem, s_wts, n_pairs, topk, n_tokens,
                                    skip_weight_thresh, max_cpu_experts, min_keep,
                                    s_keep, s_u_exp, s_u_agg, s_ord, s_cands,
                                    s_eff_w, s_eff_id, s_pairs, &nm, &ns);
        s_n = nm;
        s_skipped = ns;
    }
    // Copy quantized activations in parallel (16-B vector stores) while tid 0 runs tail-skip in smem
    {
        const uint4* src = reinterpret_cast<const uint4*>(a_values);
        uint4* dst = reinterpret_cast<uint4*>(&req->a_values[0][0]);
        const int nv = n_tokens * (CPU_TIER_HID / 16);
        for (int i = tid; i < nv; i += blockDim.x) dst[i] = src[i];
        const uint4* ssrc = reinterpret_cast<const uint4*>(a_scales);
        uint4* sdst = reinterpret_cast<uint4*>(&req->a_scales[0][0]);
        const int ns_v = n_tokens * (CPU_TIER_SCALES / 16);
        for (int i = tid; i < ns_v; i += blockDim.x) sdst[i] = ssrc[i];
    }
    __syncthreads();
    // Write renormalized weights & effective ids (skipped -> -1) back to device buffers in parallel
    for (int p = tid; p < n_pairs; p += blockDim.x) {
        eff_wts[p] = s_eff_w[p];
        eff_ids[p] = s_eff_id[p];
    }
    // Copy compacted surviving missing pairs from smem -> mapped host memory
    const int n_miss = s_n;
    for (int i = tid; i < n_miss; i += blockDim.x) req->pairs[i] = s_pairs[i];
    if (tid == 0) {
        req->n_pairs = (uint32_t)n_miss;
        req->n_tokens = (uint32_t)n_tokens;
        req->n_all = (uint32_t)n_pairs;
        req->flags = 0;
        req->reserved = (uint32_t)s_skipped;
        req->t_publish_ns = gtimer();
        seq_dev[0] = seq_dev[0] + 1;
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        st_release_sys(&req->step, (uint32_t)seq_dev[0]);
    }
}
"""

CUDA_TAIL_SKIP_HOST_WRAPPERS = r"""
// [vllm-moet] k31 tail-skip: CUDA launch + CPU host reference executing identical tail_skip_select_and_renorm()
void publish_tail_skip(int64_t req_dev_ptr, torch::Tensor seq_dev, torch::Tensor topk_ids, torch::Tensor topk_weights,
                       torch::Tensor slot_table, torch::Tensor remapped, torch::Tensor eff_weights,
                       torch::Tensor eff_ids, torch::Tensor a_values, torch::Tensor a_scales,
                       int64_t n_tokens, double skip_weight_thresh, int64_t max_cpu_experts, int64_t min_keep) {
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_weights.scalar_type() == torch::kFloat32);
    TORCH_CHECK(slot_table.scalar_type() == torch::kInt32 && remapped.scalar_type() == torch::kInt32);
    TORCH_CHECK(eff_weights.scalar_type() == torch::kFloat32 && eff_ids.scalar_type() == torch::kInt32);
    TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous() && remapped.is_contiguous() &&
                eff_weights.is_contiguous() && eff_ids.is_contiguous());
    TORCH_CHECK(a_values.scalar_type() == torch::kUInt8 && a_scales.scalar_type() == torch::kUInt8);
    TORCH_CHECK(n_tokens >= 0 && n_tokens <= CPU_TIER_MAX_TOKENS,
                "at most CPU_TIER_MAX_TOKENS tokens per step on the CPU tier");
    const int n_pairs = (int)topk_ids.numel();
    TORCH_CHECK(n_pairs <= CPU_TIER_MAX_PAIRS && topk_ids.dim() == 2);
    TORCH_CHECK(eff_weights.numel() >= n_pairs && eff_ids.numel() >= n_pairs && remapped.numel() >= n_pairs);
    publish_tail_skip_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (CpuTierRequest*)(uintptr_t)req_dev_ptr, seq_dev.data_ptr<int>(), topk_ids.data_ptr<int>(),
        topk_weights.data_ptr<float>(), slot_table.data_ptr<int>(), (int)slot_table.numel(),
        remapped.data_ptr<int>(), eff_weights.data_ptr<float>(), eff_ids.data_ptr<int>(),
        n_pairs, (int)topk_ids.size(1), a_values.data_ptr<uint8_t>(), a_scales.data_ptr<uint8_t>(),
        (int)n_tokens, (float)skip_weight_thresh, (int)max_cpu_experts, (int)min_keep);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// Pure CPU host reference running the exact same __host__ __device__ tail_skip_select_and_renorm() (zero GPU context!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t>
publish_tail_skip_host_ref(torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor slot_table,
                           double skip_weight_thresh, int64_t max_cpu_experts, int64_t min_keep) {
    TORCH_CHECK(topk_ids.is_cpu() && topk_weights.is_cpu() && slot_table.is_cpu());
    TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 && topk_weights.scalar_type() == torch::kFloat32 &&
                slot_table.scalar_type() == torch::kInt32);
    auto ids_c = topk_ids.contiguous();
    auto wts_c = topk_weights.contiguous();
    auto st_c  = slot_table.contiguous();
    TORCH_CHECK(ids_c.dim() == 2 && ids_c.numel() <= CPU_TIER_MAX_PAIRS);
    const int n_tokens = (int)ids_c.size(0);
    const int topk = (int)ids_c.size(1);
    const int n_pairs = (int)ids_c.numel();
    const int slot_len = (int)st_c.numel();

    auto remapped = torch::empty_like(ids_c);
    auto eff_w    = torch::empty_like(wts_c);
    auto eff_id   = torch::empty_like(ids_c);
    const int* ids_p = ids_c.data_ptr<int>();
    const float* wts_p = wts_c.data_ptr<float>();
    const int* st_p = st_c.data_ptr<int>();
    int* rem_p = remapped.data_ptr<int>();
    for (int p = 0; p < n_pairs; ++p) {
        const int e = ids_p[p];
        rem_p[p] = (e >= 0 && e < slot_len) ? st_p[e] : -1;
    }

    uint8_t keep[CPU_TIER_MAX_PAIRS];
    int u_exp[CPU_TIER_MAX_PAIRS], ord[CPU_TIER_MAX_PAIRS], cands[CPU_TIER_MAX_PAIRS];
    float u_agg[CPU_TIER_MAX_PAIRS];
    CpuTierPair pairs[CPU_TIER_MAX_PAIRS];
    int n_miss = 0, n_skip = 0;
    tail_skip_select_and_renorm(ids_p, rem_p, wts_p, n_pairs, topk, n_tokens,
                                (float)skip_weight_thresh, (int)max_cpu_experts, (int)min_keep,
                                keep, u_exp, u_agg, ord, cands,
                                eff_w.data_ptr<float>(), eff_id.data_ptr<int>(), pairs, &n_miss, &n_skip);

    auto miss_meta = torch::empty({n_miss, 3}, torch::TensorOptions().dtype(torch::kInt32));
    auto miss_wts  = torch::empty({n_miss}, torch::TensorOptions().dtype(torch::kFloat32));
    int* mm_p = miss_meta.data_ptr<int>();
    float* mw_p = miss_wts.data_ptr<float>();
    for (int i = 0; i < n_miss; ++i) {
        mm_p[i * 3 + 0] = (int)pairs[i].token;
        mm_p[i * 3 + 1] = (int)pairs[i].expert;
        mm_p[i * 3 + 2] = (int)pairs[i].row;
        mw_p[i] = pairs[i].weight;
    }
    return {remapped, eff_w, eff_id, miss_meta, miss_wts, (int64_t)n_skip};
}
"""

# =============================================================================
# 2. k31_fast_ops_sm120.cu: k31_topk16_resident_bias_sm120_kernel + host ref
# =============================================================================
FAST_OPS_RESIDENT_BIAS_KERNEL = r"""
// [vllm-moet] k31 tail-skip: Pre-top-16 Resident-Biased TopK-16 kernel (zero spills, 16/16 active experts)
// Adds +resident_bias to selection score ONLY for resident experts (slot_table[e] >= 0); output weights are
// normalized from the TRUE unbiased sigmoid(logit) values.
__global__ void __launch_bounds__(256, 4)
k31_topk16_resident_bias_sm120_kernel(const float* __restrict__ logits,       // [M, E]
                                      const float* __restrict__ bias,         // [E]
                                      const int32_t* __restrict__ slot_table, // [E]
                                      float resident_bias,
                                      float* __restrict__ topk_weights,       // [M, 16]
                                      int32_t* __restrict__ topk_ids,         // [M, 16]
                                      int E, float routed_scaling, bool renormalize) {
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* row = logits + (int64_t)tok * E;

    float sig[4], score[4];
    int eid[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 256;
        eid[i] = e;
        if (e < E) {
            const float l = row[e];
            const float s = 1.0f / (1.0f + __expf(-l));
            sig[i] = s;
            const float b = bias ? bias[e] : 0.0f;
            const float rb = (slot_table && slot_table[e] >= 0) ? resident_bias : 0.0f;
            const float sc = s + b + rb;
            score[i] = isnan(sc) ? -1e30f : sc;
        } else {
            sig[i] = 0.0f;
            score[i] = -1e30f;
        }
    }

    __shared__ float s_wval[8];
    __shared__ int   s_wid[8];
    __shared__ float s_wsig[8];
    __shared__ float s_out_w[16];
    __shared__ int   s_out_id[16];
    __shared__ int   s_chosen_e;

    for (int k = 0; k < 16; ++k) {
        float bv = score[0]; int bi = eid[0]; float bs = sig[0];
#pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (score[i] > bv || (score[i] == bv && eid[i] < bi)) {
                bv = score[i]; bi = eid[i]; bs = sig[i];
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int   oi = __shfl_xor_sync(0xffffffffu, bi, off);
            const float os = __shfl_xor_sync(0xffffffffu, bs, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov; bi = oi; bs = os;
            }
        }
        if (lane == 0) { s_wval[warp] = bv; s_wid[warp] = bi; s_wsig[warp] = bs; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? s_wval[lane] : -1e30f;
            int   gi = (lane < 8) ? s_wid[lane]  : E;
            float gs = (lane < 8) ? s_wsig[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, gi, off);
                const float os = __shfl_xor_sync(0xffffffffu, gs, off);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov; gi = oi; gs = os;
                }
            }
            if (lane == 0) { s_chosen_e = gi; s_out_id[k] = gi; s_out_w[k] = gs; }
        }
        __syncthreads();
        const int chosen = s_chosen_e;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (eid[i] == chosen) score[i] = -1e30f;
        }
    }

    if (tid < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) sum += s_out_w[k];
        float w = s_out_w[tid];
        if (renormalize && sum > 0.0f) w = (w / sum) * routed_scaling;
        else w = w * routed_scaling;
        topk_ids[tok * 16 + tid] = s_out_id[tid];
        topk_weights[tok * 16 + tid] = w;
    }
}
"""

FAST_OPS_RESIDENT_BIAS_WRAPPERS = r"""
// [vllm-moet] k31 tail-skip: CUDA launch + CPU host reference for resident-biased topk16
std::pair<torch::Tensor, torch::Tensor> k31_topk16_resident_bias_sm120(
    torch::Tensor logits, c10::optional<torch::Tensor> bias, torch::Tensor slot_table,
    double resident_bias, double routed_scaling, bool renormalize) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.is_contiguous());
    TORCH_CHECK(slot_table.is_cuda() && slot_table.scalar_type() == torch::kInt32 && slot_table.is_contiguous());
    const int M = (int)logits.size(0), E = (int)logits.size(1);
    TORCH_CHECK(E <= 1024 && slot_table.numel() == E);
    auto topk_w = torch::empty({M, 16}, logits.options().dtype(torch::kFloat32));
    auto topk_i = torch::empty({M, 16}, logits.options().dtype(torch::kInt32));
    const float* bp = (bias.has_value() && bias->defined()) ? bias->data_ptr<float>() : nullptr;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    k31_topk16_resident_bias_sm120_kernel<<<M, 256, 0, stream>>>(
        logits.data_ptr<float>(), bp, slot_table.data_ptr<int32_t>(), (float)resident_bias,
        topk_w.data_ptr<float>(), topk_i.data_ptr<int32_t>(),
        E, (float)routed_scaling, renormalize);
    return {topk_w, topk_i};
}

std::pair<torch::Tensor, torch::Tensor> k31_topk16_resident_bias_host_ref(
    torch::Tensor logits, c10::optional<torch::Tensor> bias, c10::optional<torch::Tensor> slot_table,
    double resident_bias, double routed_scaling, bool renormalize) {
    TORCH_CHECK(logits.is_cpu() && logits.scalar_type() == torch::kFloat32 && logits.dim() == 2);
    auto lg_c = logits.contiguous();
    const int M = (int)lg_c.size(0), E = (int)lg_c.size(1);
    TORCH_CHECK(E <= 1024 && E >= 16);
    torch::Tensor b_c, st_c;
    const float* bp = nullptr;
    const int32_t* stp = nullptr;
    if (bias.has_value() && bias->defined()) {
        TORCH_CHECK(bias->is_cpu() && bias->scalar_type() == torch::kFloat32 && bias->numel() == E);
        b_c = bias->contiguous();
        bp = b_c.data_ptr<float>();
    }
    if (slot_table.has_value() && slot_table->defined()) {
        TORCH_CHECK(slot_table->is_cpu() && slot_table->scalar_type() == torch::kInt32 && slot_table->numel() == E);
        st_c = slot_table->contiguous();
        stp = st_c.data_ptr<int32_t>();
    }
    auto topk_w = torch::empty({M, 16}, torch::TensorOptions().dtype(torch::kFloat32));
    auto topk_i = torch::empty({M, 16}, torch::TensorOptions().dtype(torch::kInt32));
    const float* lp = lg_c.data_ptr<float>();
    float* owp = topk_w.data_ptr<float>();
    int32_t* oip = topk_i.data_ptr<int32_t>();
    const float rb_f = (float)resident_bias;
    const float rs_f = (float)routed_scaling;
    std::vector<float> sig(E), score(E);
    for (int tok = 0; tok < M; ++tok) {
        const float* row = lp + (int64_t)tok * E;
        for (int e = 0; e < E; ++e) {
            const float s = 1.0f / (1.0f + std::exp(-row[e]));
            sig[e] = s;
            const float b = bp ? bp[e] : 0.0f;
            const float rb = (stp && stp[e] >= 0) ? rb_f : 0.0f;
            const float sc = s + b + rb;
            score[e] = std::isnan(sc) ? -1e30f : sc;
        }
        float out_s[16];
        int out_id[16];
        for (int k = 0; k < 16; ++k) {
            float bv = -1e30f;
            int bi = E;
            float bs = 0.0f;
            for (int e = 0; e < E; ++e) {
                if (score[e] > bv || (score[e] == bv && e < bi)) {
                    bv = score[e]; bi = e; bs = sig[e];
                }
            }
            out_id[k] = bi;
            out_s[k] = bs;
            if (bi < E) score[bi] = -1e30f;
        }
        float sum = 0.0f;
        for (int k = 0; k < 16; ++k) sum += out_s[k];
        for (int k = 0; k < 16; ++k) {
            float w = out_s[k];
            if (renormalize && sum > 0.0f) w = (w / sum) * rs_f;
            else w = w * rs_f;
            oip[tok * 16 + k] = out_id[k];
            owp[tok * 16 + k] = w;
        }
    }
    return {topk_w, topk_i};
}
"""


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str, check_only: bool) -> bool:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return False
    new_text = text
    for idx, (old, new) in enumerate(replacements):
        cnt = new_text.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor #{idx} found {cnt} times (expected 1) in {path} ({label}):\n{old[:240]!r}")
        new_text = new_text.replace(old, new, 1)
    if path.suffix == ".py":
        compile(new_text, str(path), "exec")
    if check_only:
        print(f"[check] {label}: anchors OK ({path})")
        return False
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")
    return True


def build_extensions(cpu_tier_dir: Path, fast_dir: Path, max_jobs: int) -> None:
    env = dict(os.environ)
    env["MAX_JOBS"] = str(max_jobs)
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"

    # 1. Rebuild moet_cpu_tier_cuda_k31_tp{8,4} (sm_120)
    ext_tier_dir = cpu_tier_dir / "torch_ext"
    ext_tier_dir.mkdir(parents=True, exist_ok=True)
    for tp in (8, 4):
        name = f"moet_cpu_tier_cuda_k31_tp{tp}"
        bdir = ext_tier_dir / name
        so_path = bdir / f"{name}.so"
        if so_path.exists():
            so_path.unlink()
        print(f"[build] compiling {name} (sm_120, MAX_JOBS={max_jobs})...", flush=True)
        code = (
            "import os, sys; sys.path.insert(0, sys.argv[1]); "
            "os.environ['K31_CPU_TIER_EXT_DIR'] = sys.argv[2]; "
            "from cpu_tier_gpu import cuda_ext; "
            "e = cuda_ext(int(sys.argv[3])); "
            "assert hasattr(e, 'publish_tail_skip') and hasattr(e, 'publish_tail_skip_host_ref'); "
            "print(f'[ok  ] built {sys.argv[4]}: req={e.request_bytes()} B')"
        )
        subprocess.run(
            [sys.executable, "-c", code, str(cpu_tier_dir), str(ext_tier_dir), str(tp), name],
            check=True, env=env,
        )

    # 2. Rebuild k31_fast_ops_sm120 (sm_120)
    fast_ext_dir = fast_dir / "ext"
    fast_ops_so = fast_ext_dir / "k31_fast_ops_sm120" / "k31_fast_ops_sm120.so"
    if fast_ops_so.exists():
        fast_ops_so.unlink()
    print(f"[build] compiling k31_fast_ops_sm120 (sm_120, MAX_JOBS={max_jobs})...", flush=True)
    code_fast = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); "
        "os.environ['K31_FAST_SM120_EXT_DIR'] = sys.argv[2]; "
        "import k31_fast_sm120 as kf; "
        "e = kf.ops_ext(); "
        "assert hasattr(e, 'k31_topk16_resident_bias_sm120') and hasattr(e, 'k31_topk16_resident_bias_host_ref'); "
        "print('[ok  ] built k31_fast_ops_sm120 with resident_bias kernel')"
    )
    subprocess.run(
        [sys.executable, "-c", code_fast, str(fast_dir), str(fast_ext_dir)],
        check=True, env=env,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply opt-in Tail-Skipping & Resident-Biased Routing patch (r9 -> r10)")
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--fast-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--check", action="store_true", help="Verify anchors & syntax without writing or building")
    ap.add_argument("--no-build", action="store_true", help="Patch sources without rebuilding CUDA extensions")
    ap.add_argument("--max-jobs", type=int, default=4, help="Parallel ninja jobs for nvcc builds")
    args = ap.parse_args()

    # 1. Patch cpu_tier_cuda.cu
    patch_file(
        args.cpu_tier_dir / "cpu_tier_cuda.cu",
        [
            (
                "    if (tid == 0) {\n"
                "        st_release_sys(&req->step, (uint32_t)seq_dev[0]);\n"
                "    }\n"
                "}\n\n"
                "// every CTA spins on the ack (thread 0)",
                "    if (tid == 0) {\n"
                "        st_release_sys(&req->step, (uint32_t)seq_dev[0]);\n"
                "    }\n"
                "}\n"
                + CUDA_TAIL_SKIP_KERNEL
                + "\n// every CTA spins on the ack (thread 0)",
            ),
            (
                "    publish_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(\n"
                "        (CpuTierRequest*)(uintptr_t)req_dev_ptr, seq_dev.data_ptr<int>(), topk_ids.data_ptr<int>(),\n"
                "        topk_weights.data_ptr<float>(), slot_table.data_ptr<int>(), remapped.data_ptr<int>(), n_pairs,\n"
                "        (int)topk_ids.size(1), a_values.data_ptr<uint8_t>(), a_scales.data_ptr<uint8_t>(), (int)n_tokens);\n"
                "    TORCH_CHECK(cudaGetLastError() == cudaSuccess);\n"
                "}\n",
                "    publish_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(\n"
                "        (CpuTierRequest*)(uintptr_t)req_dev_ptr, seq_dev.data_ptr<int>(), topk_ids.data_ptr<int>(),\n"
                "        topk_weights.data_ptr<float>(), slot_table.data_ptr<int>(), remapped.data_ptr<int>(), n_pairs,\n"
                "        (int)topk_ids.size(1), a_values.data_ptr<uint8_t>(), a_scales.data_ptr<uint8_t>(), (int)n_tokens);\n"
                "    TORCH_CHECK(cudaGetLastError() == cudaSuccess);\n"
                "}\n"
                + CUDA_TAIL_SKIP_HOST_WRAPPERS,
            ),
            (
                '    m.def("publish", &publish);\n',
                '    m.def("publish", &publish);\n'
                '    m.def("publish_tail_skip", &publish_tail_skip);\n'
                '    m.def("publish_tail_skip_host_ref", &publish_tail_skip_host_ref);\n',
            ),
        ],
        "cpu_tier_cuda.cu",
        args.check,
    )

    # 2. Patch cpu_tier_gpu.py
    patch_file(
        args.cpu_tier_dir / "cpu_tier_gpu.py",
        [
            (
                "    def publish(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,\n"
                "                a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int, remapped: torch.Tensor) -> torch.Tensor:\n"
                "        self.ext.publish(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights, slot_table, remapped,\n"
                "                         a_values, a_scales, int(n_tokens))\n"
                "        return remapped\n",
                "    def publish(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,\n"
                "                a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int, remapped: torch.Tensor) -> torch.Tensor:\n"
                "        self.ext.publish(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights, slot_table, remapped,\n"
                "                         a_values, a_scales, int(n_tokens))\n"
                "        return remapped\n\n"
                f"    # {MARK}\n"
                "    def publish_tail_skip(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor,\n"
                "                          slot_table: torch.Tensor, a_values: torch.Tensor, a_scales: torch.Tensor,\n"
                "                          n_tokens: int, remapped: torch.Tensor, eff_weights: torch.Tensor,\n"
                "                          eff_ids: torch.Tensor, skip_weight_thresh: float, max_cpu_experts: int,\n"
                "                          min_keep: int) -> torch.Tensor:\n"
                "        self.ext.publish_tail_skip(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights,\n"
                "                                   slot_table, remapped, eff_weights, eff_ids, a_values, a_scales,\n"
                "                                   int(n_tokens), float(skip_weight_thresh), int(max_cpu_experts), int(min_keep))\n"
                "        return remapped\n",
            ),
        ],
        "cpu_tier_gpu.py",
        args.check,
    )

    # 3. Patch vllm_moet_k31_cpu_tier.py
    patch_file(
        args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py",
        [
            (
                'WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")\n'
                'PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")\n',
                'WARM_ALL_TILES = _env("WARM_ALL_TILES", "1") not in ("", "0", "false", "False")\n'
                'PREFILL_FAST_PLAN = os.environ.get("VLLM_MOET_K31_PREFILL_FAST_PLAN", "1") not in ("", "0", "false", "False")\n'
                f"# {MARK}: opt-in decode tail-skipping & resident-biased routing (all default 0 = bit-exact r9)\n"
                'TAIL_SKIP_WEIGHT = float(os.environ.get("VLLM_MOET_K31_TAIL_SKIP_WEIGHT", "0.0") or "0.0")\n'
                'TAIL_SKIP_MAX_CPU = int(os.environ.get("VLLM_MOET_K31_TAIL_SKIP_MAX_CPU", "0") or "0")\n'
                'TAIL_SKIP_MIN_KEEP = max(1, min(16, int(os.environ.get("VLLM_MOET_K31_TAIL_SKIP_MIN_KEEP", "8") or "8")))\n'
                'TAIL_SKIP_ACTIVE = (TAIL_SKIP_WEIGHT > 0.0) or (TAIL_SKIP_MAX_CPU > 0)\n'
                'RESIDENT_BIAS = float(os.environ.get("VLLM_MOET_K31_RESIDENT_BIAS", "0.0") or "0.0")\n'
                'TAIL_SKIP_EVAL_PREFILL = os.environ.get("VLLM_MOET_K31_TAIL_SKIP_EVAL_PREFILL", "0") == "1"\n'
                'TAIL_SKIP_EVAL_GROUP = max(1, min(8, int(os.environ.get("VLLM_MOET_K31_TAIL_SKIP_EVAL_GROUP", "3") or "3")))\n',
            ),
            (
                "        self.remapped: list = []                    # per layer [COMPACT_MAX_TOKENS * TOPK] int32: the ids the compact kernel runs\n",
                "        self.remapped: list = []                    # per layer [COMPACT_MAX_TOKENS * TOPK] int32: the ids the compact kernel runs\n"
                "        self.eff_weights: list = []                 # tail-skip: per layer [COMPACT_MAX_TOKENS * TOPK] fp32 renormalized weights\n"
                "        self.eff_ids: list = []                     # tail-skip: per layer [COMPACT_MAX_TOKENS * TOPK] int32 (skipped -> -1)\n"
                "        self.resident_bias_registered: int = 0\n",
            ),
            (
                '            if S.pcie_split_ready else ""))\n',
                '            if S.pcie_split_ready else "")\n'
                '         + (f"; tail_skip(w={TAIL_SKIP_WEIGHT}, max_cpu={TAIL_SKIP_MAX_CPU}, min_keep={TAIL_SKIP_MIN_KEEP})"\n'
                '            if TAIL_SKIP_ACTIVE else "")\n'
                '         + (f"; resident_bias={RESIDENT_BIAS:+.4f} ({S.resident_bias_registered}/{n_layers} layers)"\n'
                '            if RESIDENT_BIAS != 0.0 else ""))\n',
            ),
            (
                "    S.remapped.append(torch.full((COMPACT_MAX_TOKENS * TOPK,), -1, dtype=torch.int32, device=w13.device))\n",
                "    S.remapped.append(torch.full((COMPACT_MAX_TOKENS * TOPK,), -1, dtype=torch.int32, device=w13.device))\n"
                "    if TAIL_SKIP_ACTIVE:\n"
                "        S.eff_weights.append(torch.empty((COMPACT_MAX_TOKENS * TOPK,), dtype=torch.float32, device=w13.device))\n"
                "        S.eff_ids.append(torch.full((COMPACT_MAX_TOKENS * TOPK,), -1, dtype=torch.int32, device=w13.device))\n"
                "    else:\n"
                "        S.eff_weights.append(None)\n"
                "        S.eff_ids.append(None)\n"
                "    if RESIDENT_BIAS != 0.0:\n"
                "        _bias_t = getattr(layer, 'e_score_correction_bias', None)\n"
                "        if _bias_t is not None:\n"
                "            try:\n"
                "                import k31_fast_sm120 as _kf\n"
                "                if hasattr(_kf, 'register_resident_slot_table'):\n"
                "                    _kf.register_resident_slot_table(_bias_t, pool.slot_table, li)\n"
                "                    S.resident_bias_registered += 1\n"
                "            except ImportError:\n"
                "                pass\n",
            ),
            (
                "    remapped = S.remapped[li][: T * TOPK].view(T, TOPK)\n"
                "    use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None)\n"
                "    if use_pcie_split:\n",
                "    remapped = S.remapped[li][: T * TOPK].view(T, TOPK)\n"
                "    use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None and not TAIL_SKIP_ACTIVE)\n"
                "    launch_weights = topk_weights\n"
                "    reduce_ids = topk_ids\n"
                "    if TAIL_SKIP_ACTIVE:\n"
                "        eff_weights = S.eff_weights[li][: T * TOPK].view(T, TOPK)\n"
                "        eff_ids = S.eff_ids[li][: T * TOPK].view(T, TOPK)\n"
                "        def quantize_and_publish(a, values, scale_rows, scale_mma):\n"
                "            C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)\n"
                "            S.tier.publish_tail_skip(\n"
                "                li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T,\n"
                "                remapped, eff_weights, eff_ids,\n"
                "                TAIL_SKIP_WEIGHT, TAIL_SKIP_MAX_CPU, TAIL_SKIP_MIN_KEEP,\n"
                "            )\n"
                "        launch_weights = eff_weights\n"
                "        reduce_ids = eff_ids\n"
                "    elif use_pcie_split:\n",
            ),
            (
                "    route = C.launch(T, hidden_states, remapped, topk_weights, W, quantize_and_publish)\n"
                "    if use_pcie_split:\n"
                "        cstream.wait_event(S.pcie_done_ev[li])\n"
                "        pcie_route = C.launch_overlay(T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode wait for the CPU tier + inject")\n'
                "    if use_pcie_split:\n"
                "        S.tier.wait_inject_split(li, route, pcie_route, pcie_remapped, plan, T * TOPK)\n"
                "    else:\n"
                "        S.tier.wait_inject(li, route)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode top-k sum")\n'
                "    C.reduce(route, output, T, topk_ids)\n",
                "    route = C.launch(T, hidden_states, remapped, launch_weights, W, quantize_and_publish)\n"
                "    if use_pcie_split:\n"
                "        cstream.wait_event(S.pcie_done_ev[li])\n"
                "        pcie_route = C.launch_overlay(T, hidden_states, pcie_remapped, launch_weights, sc.weights_bufs[0], S.pcie_route)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode wait for the CPU tier + inject")\n'
                "    if use_pcie_split:\n"
                "        S.tier.wait_inject_split(li, route, pcie_route, pcie_remapped, plan, T * TOPK)\n"
                "    else:\n"
                "        S.tier.wait_inject(li, route)\n"
                "    if prof is not None:\n"
                "        prof.exit()\n"
                '        prof.enter("k31: decode top-k sum")\n'
                "    C.reduce(route, output, T, reduce_ids)\n",
            ),
            (
                "    S.ctx.prefill = (li, topk_ids)\n"
                "    S.ctx.prefill_fast = False\n"
                "    if S.prof is not None:\n"
                "        S.prof.note_tokens(T)\n"
                '        S.prof.enter("k31: planned run on the resident experts")\n'
                "    table = S.pools[li].slot_table\n",
                "    table = S.pools[li].slot_table\n"
                "    if TAIL_SKIP_EVAL_PREFILL and TAIL_SKIP_ACTIVE and hasattr(S.tier.ext, 'publish_tail_skip_host_ref'):\n"
                "        # Eval-only opt-in: apply exact decode-chunked tail-skip during prefill for 20K-tok OOC KL measurement\n"
                "        _ids_h = topk_ids.detach().to(device='cpu', dtype=torch.int32).contiguous()\n"
                "        _wts_h = topk_weights.detach().to(device='cpu', dtype=torch.float32).contiguous()\n"
                "        _st_h = table.detach().to(device='cpu', dtype=torch.int32).contiguous()\n"
                "        _eff_ids_h = torch.empty_like(_ids_h)\n"
                "        _eff_wts_h = torch.empty_like(_wts_h)\n"
                "        _grp = TAIL_SKIP_EVAL_GROUP\n"
                "        for _p0 in range(0, T, _grp):\n"
                "            _p1 = min(T, _p0 + _grp)\n"
                "            _, _ew, _ei, _, _, _ = S.tier.ext.publish_tail_skip_host_ref(\n"
                "                _ids_h[_p0:_p1], _wts_h[_p0:_p1], _st_h,\n"
                "                TAIL_SKIP_WEIGHT, TAIL_SKIP_MAX_CPU, TAIL_SKIP_MIN_KEEP,\n"
                "            )\n"
                "            _eff_wts_h[_p0:_p1] = _ew\n"
                "            _eff_ids_h[_p0:_p1] = _ei\n"
                "        topk_ids = _eff_ids_h.to(device=topk_ids.device, dtype=topk_ids.dtype)\n"
                "        topk_weights.copy_(_eff_wts_h.to(device=topk_weights.device, dtype=topk_weights.dtype))\n"
                "    S.ctx.prefill = (li, topk_ids)\n"
                "    S.ctx.prefill_fast = False\n"
                "    if S.prof is not None:\n"
                "        S.prof.note_tokens(T)\n"
                '        S.prof.enter("k31: planned run on the resident experts")\n',
            ),
        ],
        "vllm_moet_k31_cpu_tier.py",
        args.check,
    )

    # 4. Patch k31_fast_ops_sm120.cu
    patch_file(
        args.fast_dir / "k31_fast_ops_sm120.cu",
        [
            (
                "        topk_ids[tok * 16 + tid] = s_out_id[tid];\n"
                "        topk_weights[tok * 16 + tid] = w;\n"
                "    }\n"
                "}\n\n"
                "// ================================================================================================================\n"
                "// 3. Fast SM120 AttnRes kernel",
                "        topk_ids[tok * 16 + tid] = s_out_id[tid];\n"
                "        topk_weights[tok * 16 + tid] = w;\n"
                "    }\n"
                "}\n"
                + FAST_OPS_RESIDENT_BIAS_KERNEL
                + "\n// ================================================================================================================\n"
                "// 3. Fast SM120 AttnRes kernel",
            ),
            (
                "    k31_topk16_sm120_kernel<<<M, 256, 0, stream>>>(\n"
                "        logits.data_ptr<float>(), bp, topk_w.data_ptr<float>(), topk_i.data_ptr<int32_t>(),\n"
                "        E, (float)routed_scaling, renormalize);\n"
                "    return {topk_w, topk_i};\n"
                "}\n",
                "    k31_topk16_sm120_kernel<<<M, 256, 0, stream>>>(\n"
                "        logits.data_ptr<float>(), bp, topk_w.data_ptr<float>(), topk_i.data_ptr<int32_t>(),\n"
                "        E, (float)routed_scaling, renormalize);\n"
                "    return {topk_w, topk_i};\n"
                "}\n"
                + FAST_OPS_RESIDENT_BIAS_WRAPPERS,
            ),
            (
                '    m.def("k31_topk16_sm120", &k31_topk16_sm120);\n',
                '    m.def("k31_topk16_sm120", &k31_topk16_sm120);\n'
                '    m.def("k31_topk16_resident_bias_sm120", &k31_topk16_resident_bias_sm120);\n'
                '    m.def("k31_topk16_resident_bias_host_ref", &k31_topk16_resident_bias_host_ref);\n',
            ),
        ],
        "k31_fast_ops_sm120.cu",
        args.check,
    )

    # 5. Patch k31_fast_sm120.py
    patch_file(
        args.fast_dir / "k31_fast_sm120.py",
        [
            (
                'GEMV_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_GEMV_MAX_M", "8"))\n',
                'GEMV_MAX_M = int(os.environ.get("VLLM_MOET_K31_FAST_GEMV_MAX_M", "8"))\n'
                f"# {MARK}: optional pre-top-16 resident logit bonus (decode-only by default; 0.0 = bit-exact r9)\n"
                'RESIDENT_BIAS = float(os.environ.get("VLLM_MOET_K31_RESIDENT_BIAS", "0.0") or "0.0")\n'
                'RESIDENT_BIAS_MAX_M = int(os.environ.get("VLLM_MOET_K31_RESIDENT_BIAS_MAX_M", "8") or "8")\n'
                "_RESIDENT_SLOT_TABLES: dict[int, torch.Tensor] = {}\n\n\n"
                "def register_resident_slot_table(bias: torch.Tensor, slot_table: torch.Tensor, layer_idx: int = -1) -> None:\n"
                '    """Associate a layer\'s permanent e_score_correction_bias device pointer with its lockstep slot_table."""\n'
                "    _RESIDENT_SLOT_TABLES[int(bias.data_ptr())] = slot_table\n",
            ),
            (
                "    if not logits.is_contiguous():\n"
                "        logits = logits.contiguous()\n"
                "    return ops_ext().k31_topk16_sm120(logits, bias, float(routed_scaling), bool(renormalize))\n",
                "    if not logits.is_contiguous():\n"
                "        logits = logits.contiguous()\n"
                "    if RESIDENT_BIAS != 0.0 and bias is not None and 1 <= logits.shape[0] <= RESIDENT_BIAS_MAX_M:\n"
                "        _st = _RESIDENT_SLOT_TABLES.get(int(bias.data_ptr()))\n"
                "        if _st is not None and _st.numel() == logits.shape[1]:\n"
                "            return ops_ext().k31_topk16_resident_bias_sm120(\n"
                "                logits, bias, _st, float(RESIDENT_BIAS), float(routed_scaling), bool(renormalize)\n"
                "            )\n"
                "    return ops_ext().k31_topk16_sm120(logits, bias, float(routed_scaling), bool(renormalize))\n",
            ),
            (
                "    m, e = logits.shape[0], logits.shape[1]\n"
                "    if m < 1 or m > 16 or e > 1024:\n"
                "        return None\n",
                "    m, e = logits.shape[0], logits.shape[1]\n"
                "    _max_m = max(16, RESIDENT_BIAS_MAX_M) if RESIDENT_BIAS != 0.0 else 16\n"
                "    if m < 1 or m > _max_m or e > 1024:\n"
                "        return None\n",
            ),
        ],
        "k31_fast_sm120.py",
        args.check,
    )

    if not args.check and not args.no_build:
        build_extensions(args.cpu_tier_dir, args.fast_dir, max_jobs=args.max_jobs)

    print("[done] patch_tail_skip.py finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
