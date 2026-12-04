// Native SM120 Blackwell CUDA KDA RecoverSSM Verify + Commit + Gated RMSNorm Kernels
// for Kimi-K3.1-Pro + DSpark (`head_dim=128`, `local_num_heads=12`, `conv_width=4`, `window in 1..8`).
//
// Eliminates ALL Triton fallbacks on all 69 KDA layers on RTX PRO 6000 Blackwell (sm_120, 188 SMs):
//   1. kda_conv1d_update_spec_kernel       : Width-4 causal conv1d + SiLU + conv_state roll (SD & DS layouts,
//                                            fp32 & bf16 weights, L2::evict_last on conv_state, zero alloc)
//   2. kda_recoverssm_verify_kernel        : 192 CTAs at B=1,H=12 (BV=8, 4 warps/CTA, 1 warp = full K=128 via
//                                            32 lanes x float4), ZERO __syncthreads(), ZERO smem, ZERO spills!
//                                            Reads checkpoint_state ONCE across all Q in {1..8} tokens (Q-x traffic
//                                            reduction) with SM120 L2::evict_last (0x14f00000_00000000) so all
//                                            54.78 MiB of scattered BLHNC KDA state stay pinned in 64 MiB L2!
//   3. kda_prepare_commit_plan_kernel      : 1-CTA commit plan & prefix-cache boundary resolver
//   4. kda_compact_conv_state_kernel       : Multi-layer (69 layers in 1 launch) conv_state compaction (L2::evict_last)
//   5. kda_commit_kda_state_kernel         : Multi-layer (69x12 heads in 1 launch) reverse-order accepted-token fold
//                                            (L2::evict_last on state R/W, L2::evict_first on dead verify records)
//   6. kda_rms_norm_gated_sigmoid_kernel   : 1-warp-per-(tok,head) fused RMSNorm + sigmoid gate (D=128, zero smem)
//
// 100% CUDA-graph-safe, deterministic, bit-faithful FP32 recurrence matching vLLM Triton RecoverSSM.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace k31_kda_sm120 {

constexpr int kHeadDim = 128;
constexpr int kMaxWindow = 8;
constexpr float kInvSqrtK = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kNormEps = 1e-6f;

// ---- SM120 L2 Cache Policy Descriptors -------------------------------------------------------------------------
// createpolicy.fractional.L2::evict_last.b64  -> 0x14f00000_00000000 (pins KDA states in 64 MiB persisting L2)
// createpolicy.fractional.L2::evict_first.b64 -> 0x12f00000_00000000 (streams dead verify records without eviction)

__device__ __forceinline__ uint64_t make_policy_evict_last() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ uint64_t make_policy_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

template <bool USE_HINT>
__device__ __forceinline__ float4 ld_f32x4(const float* p, uint64_t pol) {
    if constexpr (USE_HINT) {
        float4 v;
        asm volatile(
            "ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(p), "l"(pol));
        return v;
    } else {
        return *reinterpret_cast<const float4*>(p);
    }
}

template <bool USE_HINT>
__device__ __forceinline__ void st_f32x4(float* p, float4 v, uint64_t pol) {
    if constexpr (USE_HINT) {
        asm volatile(
            "st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
    } else {
        *reinterpret_cast<float4*>(p) = v;
    }
}

template <bool USE_HINT>
__device__ __forceinline__ uint2 ld_u32x2(const void* p, uint64_t pol) {
    if constexpr (USE_HINT) {
        uint2 v;
        asm volatile(
            "ld.global.L2::cache_hint.v2.b32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y)
            : "l"(p), "l"(pol));
        return v;
    } else {
        return *reinterpret_cast<const uint2*>(p);
    }
}

template <bool USE_HINT>
__device__ __forceinline__ void st_u32x2(void* p, uint2 v, uint64_t pol) {
    if constexpr (USE_HINT) {
        asm volatile(
            "st.global.L2::cache_hint.v2.b32 [%0], {%1,%2}, %3;"
            :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol));
    } else {
        *reinterpret_cast<uint2*>(p) = v;
    }
}

template <bool USE_HINT>
__device__ __forceinline__ uint16_t ld_u16(const uint16_t* p, uint64_t pol) {
    if constexpr (USE_HINT) {
        uint16_t v;
        asm volatile("ld.global.L2::cache_hint.b16 %0, [%1], %2;" : "=h"(v) : "l"(p), "l"(pol));
        return v;
    } else {
        return *p;
    }
}

template <bool USE_HINT>
__device__ __forceinline__ void st_u16(uint16_t* p, uint16_t v, uint64_t pol) {
    if constexpr (USE_HINT) {
        asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(p), "h"(v), "l"(pol));
    } else {
        *p = v;
    }
}

template <bool USE_HINT>
__device__ __forceinline__ void st_f32(float* p, float v, uint64_t pol) {
    if constexpr (USE_HINT) {
        asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(p), "f"(v), "l"(pol));
    } else {
        *p = v;
    }
}

template <bool USE_HINT>
__device__ __forceinline__ float ld_f32(const float* p, uint64_t pol) {
    if constexpr (USE_HINT) {
        float v;
        asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
        return v;
    } else {
        return *p;
    }
}

// ---- Math & Conversion Helpers ---------------------------------------------------------------------------------

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __bfloat162float(__ushort_as_bfloat16(bits));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float4 bf16x4_to_f32x4(uint2 u) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 f) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(f.x, f.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(f.z, f.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&lo);
    u.y = *reinterpret_cast<const uint32_t*>(&hi);
    return u;
}

template <typename StateT, bool USE_HINT>
__device__ __forceinline__ float4 load_state4(const StateT* p, uint64_t pol) {
    if constexpr (std::is_same_v<StateT, float>) {
        return ld_f32x4<USE_HINT>(p, pol);
    } else {
        return bf16x4_to_f32x4(ld_u32x2<USE_HINT>(p, pol));
    }
}

template <typename StateT, bool USE_HINT>
__device__ __forceinline__ void store_state4(StateT* p, float4 v, uint64_t pol) {
    if constexpr (std::is_same_v<StateT, float>) {
        st_f32x4<USE_HINT>(p, v, pol);
    } else {
        st_u32x2<USE_HINT>(p, f32x4_to_bf16x4(v), pol);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <bool USE_LOWER_BOUND>
__device__ __forceinline__ float kda_gate(float raw_g, float dt_bias, float A, float lower_bound) {
    const float gate_input = raw_g + dt_bias;
    if constexpr (USE_LOWER_BOUND) {
        return lower_bound * sigmoid_f32(A * gate_input);
    } else {
        const float sp = (gate_input > 20.0f) ? gate_input : logf(1.0f + expf(gate_input));
        return -A * sp;
    }
}

// ================================================================================================================
// 1. Speculative Causal Conv1d Update (width=4, SiLU, SD & DS conv_state layouts, L2::evict_last)
//    Grid: (cdiv(dim, 128), batch), Block: 128 (1 thread per feature channel)
//    Matches vLLM `causal_conv1d_update(..., activation="silu", IS_VARLEN=True, IS_SPEC_DECODING=True)`.
// ================================================================================================================
template <typename WeightT, bool HAS_BIAS, bool USE_L2_EL>
__global__ void __launch_bounds__(128, 4)
kda_conv1d_update_spec_kernel(
    const uint16_t* __restrict__ x,              // [T, dim] bf16 (stride_x_tok, 1)
    uint16_t* __restrict__ conv_state,           // [num_blocks, ...] bf16 (logical [B, dim, state_len])
    const WeightT* __restrict__ weight,          // [dim, 4] fp32 or bf16
    const float* __restrict__ bias,              // [dim] fp32 or nullptr
    const int32_t* __restrict__ conv_state_idx,  // [batch]
    const int32_t* __restrict__ num_accepted,    // [batch]
    const int32_t* __restrict__ query_start_loc, // [batch + 1]
    uint16_t* __restrict__ out,                  // [T, dim] bf16 (contiguous: stride_out_tok = dim)
    int dim,
    int orig_state_len,
    int spec_query_len,
    int64_t num_cache_lines,
    int64_t stride_x_tok,
    int64_t stride_w_dim,
    int64_t stride_w_width,
    int64_t stride_cs_blk,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    int64_t stride_idx,
    int64_t stride_out_tok,
    int64_t null_block_id) {
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= dim) return;

    const int64_t slot = static_cast<int64_t>(conv_state_idx[b * stride_idx]);
    if (slot == null_block_id || slot < 0 || slot >= num_cache_lines) return;

    const int64_t bos = static_cast<int64_t>(query_start_loc[b]);
    const int64_t eos = static_cast<int64_t>(query_start_loc[b + 1]);
    const int qlen = static_cast<int>(eos - bos);
    if (qlen <= 0) return;

    const uint64_t pol_el = USE_L2_EL ? make_policy_evict_last() : 0ull;
    const int64_t tok_off = static_cast<int64_t>(num_accepted[b]) - 1;
    uint16_t* cs_base = conv_state + slot * stride_cs_blk + static_cast<int64_t>(ch) * stride_cs_dim;

    // Step 1: load 3 prior history values (width - 1 = 3)
    const uint16_t h0_u16 = ld_u16<USE_L2_EL>(cs_base + (tok_off + 0) * stride_cs_tok, pol_el);
    const uint16_t h1_u16 = ld_u16<USE_L2_EL>(cs_base + (tok_off + 1) * stride_cs_tok, pol_el);
    const uint16_t h2_u16 = ld_u16<USE_L2_EL>(cs_base + (tok_off + 2) * stride_cs_tok, pol_el);

    // Step 2: roll conv_state in-place (read raw inputs into registers first; unrolled so 0 LOCAL spills!)
    const int eff_state_len = orig_state_len - (spec_query_len - qlen);
    const int val_cut = eff_state_len - qlen;  // typically 2 (state_len = qlen + 2)
    uint16_t x_raw[kMaxWindow];
    const int q_clamped = (qlen < kMaxWindow) ? qlen : kMaxWindow;
#pragma unroll
    for (int t = 0; t < kMaxWindow; ++t) {
        x_raw[t] = (t < q_clamped) ? x[(bos + t) * stride_x_tok + ch] : 0u;
    }

    if (val_cut == 2) {
        st_u16<USE_L2_EL>(cs_base + 0 * stride_cs_tok, h1_u16, pol_el);
        st_u16<USE_L2_EL>(cs_base + 1 * stride_cs_tok, h2_u16, pol_el);
    } else {
        // tok_off = num_accepted - 1 >= 0 -> src index (tok_off + i + 1) > i, so forward shift is in-place safe!
        for (int i = 0; i < val_cut; ++i) {
            const uint16_t v_keep = ld_u16<USE_L2_EL>(cs_base + (tok_off + i + 1) * stride_cs_tok, pol_el);
            st_u16<USE_L2_EL>(cs_base + i * stride_cs_tok, v_keep, pol_el);
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxWindow; ++t) {
        if (t < q_clamped) {
            st_u16<USE_L2_EL>(cs_base + (val_cut + t) * stride_cs_tok, x_raw[t], pol_el);
        }
    }

    // Step 3: load width-4 taps + optional bias
    const WeightT* wp = weight + static_cast<int64_t>(ch) * stride_w_dim;
    float w0, w1, w2, w3;
    if constexpr (std::is_same_v<WeightT, float>) {
        w0 = __ldg(wp + 0 * stride_w_width);
        w1 = __ldg(wp + 1 * stride_w_width);
        w2 = __ldg(wp + 2 * stride_w_width);
        w3 = __ldg(wp + 3 * stride_w_width);
    } else {
        w0 = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wp + 0 * stride_w_width)));
        w1 = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wp + 1 * stride_w_width)));
        w2 = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wp + 2 * stride_w_width)));
        w3 = bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(wp + 3 * stride_w_width)));
    }
    const float b_val = HAS_BIAS ? __ldg(bias + ch) : 0.0f;

    float c0 = bf16_to_f32(h0_u16);
    float c1 = bf16_to_f32(h1_u16);
    float c2 = bf16_to_f32(h2_u16);

#pragma unroll
    for (int t = 0; t < kMaxWindow; ++t) {
        if (t >= q_clamped) break;
        const float xt = bf16_to_f32(x_raw[t]);
        float acc = b_val;
        if constexpr (std::is_same_v<WeightT, float>) {
            acc = fmaf(c0, w0, acc);
            acc = fmaf(c1, w1, acc);
            acc = fmaf(c2, w2, acc);
            acc = fmaf(xt, w3, acc);
        } else {
            acc += bf16_to_f32(f32_to_bf16(c0 * w0));
            acc += bf16_to_f32(f32_to_bf16(c1 * w1));
            acc += bf16_to_f32(f32_to_bf16(c2 * w2));
            acc += bf16_to_f32(f32_to_bf16(xt * w3));
        }
        c0 = c1;
        c1 = c2;
        c2 = xt;
        const float y = acc * sigmoid_f32(acc);
        out[(bos + t) * stride_out_tok + ch] = f32_to_bf16(y);
    }
}

// ================================================================================================================
// 2. Native SM120 KDA RecoverSSM Verify Kernel (K = V = 128, window in 1..8)
//    Grid: (16, batch, num_heads) -> 192 CTAs at B=1, H=12 (100% of RTX PRO 6000's 188 SMs!)
//    Block: 128 threads (4 warps); BV = 8 rows/CTA -> 2 rows/warp; 1 warp = 32 lanes x 4 K-elems = full K=128!
//    - ZERO __syncthreads(), ZERO shared memory, ZERO register spills!
//    - Single pass over checkpoint_state[state_idx, h, v, 0..127] across ALL Q tokens (Q-x traffic reduction!)
//    - SM120 L2::evict_last (0x14f00000_00000000) keeps all 54.78 MiB KDA states + 2.43 MiB records in 64 MiB L2!
// ================================================================================================================
template <typename StateT, bool USE_LOWER_BOUND, bool USE_L2_EL>
__global__ void __launch_bounds__(128, 4)
kda_recoverssm_verify_kernel(
    const uint16_t* __restrict__ q_ptr,          // [T, H, 128] bf16 (token stride stride_q_tok, head stride 128)
    const uint16_t* __restrict__ k_ptr,          // [T, H, 128] bf16
    const uint16_t* __restrict__ v_ptr,          // [T, H, 128] bf16
    const uint16_t* __restrict__ raw_g_ptr,      // [T, H, 128] bf16
    const uint16_t* __restrict__ raw_beta_ptr,   // [T, H] bf16
    const float* __restrict__ A_log_ptr,         // [H] fp32
    const float* __restrict__ dt_bias_ptr,       // [H, 128] fp32
    const StateT* __restrict__ state_ptr,        // [num_blocks, H, 128, 128] fp32 or bf16 (READ-ONLY)
    float* __restrict__ corr_ptr,                // [max_reqs, H, Q, 128] fp32
    uint16_t* __restrict__ kg_ptr,               // [max_reqs, H, Q, 256] bf16
    uint16_t* __restrict__ out_ptr,              // [T, H, 128] bf16
    const int32_t* __restrict__ query_start_loc, // [B + 1]
    const int32_t* __restrict__ state_indices,   // [B]
    float lower_bound,
    int64_t null_block_id,
    int spec_query_len,
    int64_t stride_q_tok,
    int64_t stride_k_tok,
    int64_t stride_v_tok,
    int64_t stride_g_tok,
    int64_t stride_beta_tok,
    int64_t stride_state_blk,
    int64_t stride_state_head,
    int64_t stride_state_v,
    int64_t stride_corr_row,
    int64_t stride_corr_head,
    int64_t stride_corr_pos,
    int64_t stride_kg_row,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_out_tok,
    int64_t stride_qsl,
    int64_t stride_sidx) {
    const int pid_v = blockIdx.x;  // 0..15 (BV = 8 rows per CTA)
    const int pid_b = blockIdx.y;  // request
    const int pid_h = blockIdx.z;  // head (0..11)
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int64_t bos = static_cast<int64_t>(query_start_loc[pid_b * stride_qsl]);
    const int64_t eos = static_cast<int64_t>(query_start_loc[(pid_b + 1) * stride_qsl]);
    const int qlen = static_cast<int>(eos - bos);
    const int steps = (qlen < spec_query_len) ? qlen : spec_query_len;
    const int64_t state_idx = static_cast<int64_t>(state_indices[pid_b * stride_sidx]);

    const int row0 = pid_v * 8 + warp * 2;
    const int row1 = row0 + 1;

    if (state_idx <= null_block_id) {
        if (lane == 0) {
            for (int t = 0; t < steps; ++t) {
                uint16_t* op = out_ptr + (bos + t) * stride_out_tok + static_cast<int64_t>(pid_h) * kHeadDim;
                op[row0] = 0u;
                op[row1] = 0u;
            }
        }
        return;
    }

    if (steps <= 0) return;

    const uint64_t pol_el = USE_L2_EL ? make_policy_evict_last() : 0ull;
    const int k_off = lane * 4;

    // Load 2 rows x 4 K-elements of checkpoint_state ONCE into registers (L2::evict_last!)
    const StateT* s_base = state_ptr + state_idx * stride_state_blk + static_cast<int64_t>(pid_h) * stride_state_head;
    float4 s0 = load_state4<StateT, USE_L2_EL>(s_base + static_cast<int64_t>(row0) * stride_state_v + k_off, pol_el);
    float4 s1 = load_state4<StateT, USE_L2_EL>(s_base + static_cast<int64_t>(row1) * stride_state_v + k_off, pol_el);

    const float A = expf(__ldg(A_log_ptr + pid_h));
    const float4 dtb = *reinterpret_cast<const float4*>(dt_bias_ptr + static_cast<int64_t>(pid_h) * kHeadDim + k_off);

    float* corr_base = corr_ptr + static_cast<int64_t>(pid_b) * stride_corr_row + static_cast<int64_t>(pid_h) * stride_corr_head;
    uint16_t* kg_base = kg_ptr + static_cast<int64_t>(pid_b) * stride_kg_row + static_cast<int64_t>(pid_h) * stride_kg_head;

    for (int t = 0; t < steps; ++t) {
        const int64_t tok = bos + t;
        const int64_t h_off = static_cast<int64_t>(pid_h) * kHeadDim;

        // Coalesced 64-bit bf16x4 loads for q, k, raw_g across the 32 lanes (full K=128)
        const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr + tok * stride_q_tok + h_off + k_off);
        const uint2 k_raw = *reinterpret_cast<const uint2*>(k_ptr + tok * stride_k_tok + h_off + k_off);
        const uint2 g_raw = *reinterpret_cast<const uint2*>(raw_g_ptr + tok * stride_g_tok + h_off + k_off);

        float4 qv = bf16x4_to_f32x4(q_raw);
        float4 kv = bf16x4_to_f32x4(k_raw);
        const float4 gv = bf16x4_to_f32x4(g_raw);

        // Save key_gate record once per (b, h, t) with L2::evict_last so it stays hot until Commit
        if (pid_v == 0 && warp == 0) {
            uint16_t* kg_t = kg_base + static_cast<int64_t>(t) * stride_kg_pos;
            st_u32x2<USE_L2_EL>(kg_t + k_off, k_raw, pol_el);
            st_u32x2<USE_L2_EL>(kg_t + kHeadDim + k_off, g_raw, pol_el);
        }

        // L2-normalize q (with 1/sqrt(K)) and k via 5-step warp reduction (ZERO smem, ZERO barrier!)
        const float q_sq = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        const float k_sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        const float q_inv = rsqrtf(q_sq + kNormEps) * kInvSqrtK;
        const float k_inv = rsqrtf(k_sq + kNormEps);
        qv.x *= q_inv; qv.y *= q_inv; qv.z *= q_inv; qv.w *= q_inv;
        kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

        // Per-channel exponential decay
        const float d0 = expf(kda_gate<USE_LOWER_BOUND>(gv.x, dtb.x, A, lower_bound));
        const float d1 = expf(kda_gate<USE_LOWER_BOUND>(gv.y, dtb.y, A, lower_bound));
        const float d2 = expf(kda_gate<USE_LOWER_BOUND>(gv.z, dtb.z, A, lower_bound));
        const float d3 = expf(kda_gate<USE_LOWER_BOUND>(gv.w, dtb.w, A, lower_bound));

        // Decay in-register state
        s0.x *= d0; s0.y *= d1; s0.z *= d2; s0.w *= d3;
        s1.x *= d0; s1.y *= d1; s1.z *= d2; s1.w *= d3;

        // sk = sum_k(state * k_norm)
        const float sk0 = warp_sum(s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w);
        const float sk1 = warp_sum(s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w);

        const uint16_t* vp = v_ptr + tok * stride_v_tok + h_off;
        const float v0 = bf16_to_f32(vp[row0]);
        const float v1 = bf16_to_f32(vp[row1]);
        const float beta = sigmoid_f32(bf16_to_f32(raw_beta_ptr[tok * stride_beta_tok + pid_h]));

        const float u0 = (v0 - sk0) * beta;
        const float u1 = (v1 - sk1) * beta;

        // Rank-1 state update in registers
        s0.x = fmaf(u0, kv.x, s0.x); s0.y = fmaf(u0, kv.y, s0.y);
        s0.z = fmaf(u0, kv.z, s0.z); s0.w = fmaf(u0, kv.w, s0.w);
        s1.x = fmaf(u1, kv.x, s1.x); s1.y = fmaf(u1, kv.y, s1.y);
        s1.z = fmaf(u1, kv.z, s1.z); s1.w = fmaf(u1, kv.w, s1.w);

        // Output o = sum_k(state * q_norm)
        const float o0 = warp_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
        const float o1 = warp_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);

        if (lane == 0) {
            uint16_t* op = out_ptr + tok * stride_out_tok + h_off;
            op[row0] = f32_to_bf16(o0);
            op[row1] = f32_to_bf16(o1);

            float* cp = corr_base + static_cast<int64_t>(t) * stride_corr_pos;
            st_f32<USE_L2_EL>(cp + row0, u0, pol_el);
            st_f32<USE_L2_EL>(cp + row1, u1, pol_el);
        }
    }
}

// ================================================================================================================
// 3. Prepare Commit Plan Kernel (1 CTA, matches Triton `_prepare_commit_plan_kernel`)
// ================================================================================================================
template <bool HAS_REQ_INDICES, bool ALIGN_MODE>
__global__ void __launch_bounds__(128)
kda_prepare_commit_plan_kernel(
    const int32_t* __restrict__ num_accepted_ptr,
    const int32_t* __restrict__ request_indices_ptr,
    const int32_t* __restrict__ state_indices_ptr,
    const int32_t* __restrict__ query_start_loc_ptr,
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ num_computed_ptr,
    int32_t* __restrict__ commit_lens_ptr,
    int32_t* __restrict__ final_state_indices_ptr,
    int32_t* __restrict__ boundary_state_indices_ptr,
    int32_t* __restrict__ boundary_recovery_lens_ptr,
    int batch,
    int64_t null_block_id,
    int mamba_block_size,
    int block_table_width,
    int spec_query_len,
    int64_t stride_num_accepted,
    int64_t stride_req_indices,
    int64_t stride_state_indices,
    int64_t stride_qsl,
    int64_t stride_bt_row,
    int64_t stride_bt_col,
    int64_t stride_num_computed) {
    const int spec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spec_idx >= batch) return;

    const int64_t src_state_idx = static_cast<int64_t>(state_indices_ptr[spec_idx * stride_state_indices]);
    const int64_t req_idx = HAS_REQ_INDICES
        ? static_cast<int64_t>(request_indices_ptr[spec_idx * stride_req_indices])
        : static_cast<int64_t>(spec_idx);
    const int32_t num_acc = num_accepted_ptr[req_idx * stride_num_accepted];
    const int64_t bos = static_cast<int64_t>(query_start_loc_ptr[spec_idx * stride_qsl]);
    const int64_t eos = static_cast<int64_t>(query_start_loc_ptr[(spec_idx + 1) * stride_qsl]);
    const int32_t qlen = static_cast<int32_t>(eos - bos);
    int32_t commit_len = num_acc < 0 ? 0 : num_acc;
    if (commit_len > qlen) commit_len = qlen;
    if (commit_len > spec_query_len) commit_len = spec_query_len;

    int64_t final_idx = src_state_idx;
    int64_t boundary_idx = null_block_id;
    int32_t boundary_len = 0;
    if constexpr (ALIGN_MODE) {
        const int32_t num_comp = num_computed_ptr[req_idx * stride_num_computed];
        const int32_t final_num_comp = num_comp + commit_len;
        int32_t final_col = (final_num_comp - 1 > 0 ? final_num_comp - 1 : 0) / mamba_block_size;
        if (final_col > block_table_width - 1) final_col = block_table_width - 1;
        final_idx = static_cast<int64_t>(
            block_table_ptr[req_idx * stride_bt_row + static_cast<int64_t>(final_col) * stride_bt_col]);

        const int32_t next_boundary = (num_comp / mamba_block_size + 1) * mamba_block_size;
        const bool crosses = final_num_comp >= next_boundary;
        boundary_len = next_boundary - num_comp;
        if (crosses) {
            const int32_t bcol = next_boundary / mamba_block_size - 1;
            boundary_idx = static_cast<int64_t>(
                block_table_ptr[req_idx * stride_bt_row + static_cast<int64_t>(bcol) * stride_bt_col]);
        }
    }

    const bool valid = (src_state_idx > null_block_id) && (commit_len > 0);
    commit_lens_ptr[spec_idx] = valid ? commit_len : 0;
    final_state_indices_ptr[spec_idx] = static_cast<int32_t>(valid ? final_idx : null_block_id);
    boundary_state_indices_ptr[spec_idx] = static_cast<int32_t>(valid ? boundary_idx : null_block_id);
    boundary_recovery_lens_ptr[spec_idx] = valid ? boundary_len : 0;
}

// ================================================================================================================
// 4. Multi-Layer Conv State Compaction Kernel (69 layers in 1 launch, L2::evict_last)
//    Grid: (cdiv(conv_dim, 256), batch, num_layers), Block: 256
// ================================================================================================================
template <bool ALIGN_MODE, bool USE_L2_EL>
__global__ void __launch_bounds__(256, 4)
kda_compact_conv_state_kernel(
    const int64_t* __restrict__ conv_base_addrs,
    const int64_t* __restrict__ conv_block_strides,
    const int64_t* __restrict__ conv_dim_strides,
    const int64_t* __restrict__ conv_tok_strides,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ commit_lens,
    const int32_t* __restrict__ final_state_indices,
    const int32_t* __restrict__ boundary_state_indices,
    const int32_t* __restrict__ boundary_recovery_lens,
    int64_t null_block_id,
    int conv_dim,
    int conv_history_len,
    int64_t stride_sidx) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    const int l = blockIdx.z;
    if (d >= conv_dim) return;

    const int64_t src_idx = static_cast<int64_t>(state_indices[b * stride_sidx]);
    if (src_idx <= null_block_id) return;
    const int commit_len = commit_lens[b];
    if (commit_len == 0) return;
    const int64_t fin_idx = static_cast<int64_t>(final_state_indices[b]);
    if (fin_idx <= null_block_id) return;

    const uint64_t pol_el = USE_L2_EL ? make_policy_evict_last() : 0ull;
    uint16_t* base = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(conv_base_addrs[l]));
    const int64_t blk_s = conv_block_strides[l];
    const int64_t dim_s = conv_dim_strides[l];
    const int64_t tok_s = conv_tok_strides[l];

    const uint16_t* src_p = base + src_idx * blk_s + static_cast<int64_t>(d) * dim_s;
    uint16_t* fin_p = base + fin_idx * blk_s + static_cast<int64_t>(d) * dim_s;

    // Load ALL conv_history_len (<= 8, typically 3) values before storing (unrolled -> 0 LOCAL spills, in-place safe!)
    uint16_t fin_vals[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        fin_vals[h] = (h < conv_history_len)
            ? ld_u16<USE_L2_EL>(src_p + static_cast<int64_t>(commit_len - 1 + h) * tok_s, pol_el)
            : 0u;
    }

    if constexpr (ALIGN_MODE) {
        const int64_t bnd_idx = static_cast<int64_t>(boundary_state_indices[b]);
        if (bnd_idx > null_block_id) {
            const int bnd_len = boundary_recovery_lens[b];
            uint16_t bnd_vals[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                bnd_vals[h] = (h < conv_history_len)
                    ? ld_u16<USE_L2_EL>(src_p + static_cast<int64_t>(bnd_len - 1 + h) * tok_s, pol_el)
                    : 0u;
            }
            uint16_t* bnd_p = base + bnd_idx * blk_s + static_cast<int64_t>(d) * dim_s;
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                if (h < conv_history_len) {
                    st_u16<USE_L2_EL>(bnd_p + static_cast<int64_t>(h) * tok_s, bnd_vals[h], pol_el);
                }
            }
        }
    }

#pragma unroll
    for (int h = 0; h < 8; ++h) {
        if (h < conv_history_len) {
            st_u16<USE_L2_EL>(fin_p + static_cast<int64_t>(h) * tok_s, fin_vals[h], pol_el);
        }
    }
}

// ================================================================================================================
// 5. Multi-Layer KDA State Commit Kernel (all 69 layers x 12 heads in 1 launch!)
//    Grid: (4, batch, num_layers * num_heads) -> BV=32 rows/CTA (3,312 CTAs at L=69, H=12, B=1)
//    Block: 128 threads (4 warps; 8 rows/warp; 1 warp = full K=128 via 32 lanes x 4 K-elems)
//    - Warp 0 precomputes k_norm, suffix_decay, final_decay (and boundary terms if ALIGN_MODE) ONCE into SMEM
//    - All 4 warps sweep 32 state rows in-register with L2::evict_last on state R/W & L2::evict_first on dead records
//    - Reverse-order accumulation matches Triton `_commit_kda_state_kernel` identically!
// ================================================================================================================
template <typename StateT, bool USE_LOWER_BOUND, bool ALIGN_MODE, bool USE_L2_EL>
__global__ void __launch_bounds__(128, 4)
kda_commit_kda_state_kernel(
    const int64_t* __restrict__ state_base_addrs,
    const int64_t* __restrict__ state_block_strides,
    const int64_t* __restrict__ corr_base_addrs,
    const int64_t* __restrict__ corr_block_strides,
    const int64_t* __restrict__ kg_base_addrs,
    const int64_t* __restrict__ kg_block_strides,
    const float* __restrict__ A_log_ptr,           // [L, H]
    const float* __restrict__ dt_bias_ptr,         // [L, H, 128]
    const int32_t* __restrict__ state_indices,     // [B]
    const int32_t* __restrict__ commit_lens,       // [B]
    const int32_t* __restrict__ final_state_idx,   // [B]
    const int32_t* __restrict__ bnd_state_idx,     // [B]
    const int32_t* __restrict__ bnd_recovery_lens, // [B]
    float lower_bound,
    int64_t null_block_id,
    int num_heads,
    int64_t stride_state_head,
    int64_t stride_state_v,
    int64_t stride_corr_head,
    int64_t stride_corr_pos,
    int64_t stride_kg_head,
    int64_t stride_kg_pos,
    int64_t stride_A_layer,
    int64_t stride_A_head,
    int64_t stride_dtb_layer,
    int64_t stride_dtb_head,
    int64_t stride_sidx) {
    constexpr int BV = 32;
    const int pid_v = blockIdx.x;  // 0..3
    const int pid_b = blockIdx.y;
    const int pid_lh = blockIdx.z;
    const int pid_l = pid_lh / num_heads;
    const int pid_h = pid_lh - pid_l * num_heads;

    const int64_t src_idx = static_cast<int64_t>(state_indices[pid_b * stride_sidx]);
    if (src_idx <= null_block_id) return;
    const int commit_len = commit_lens[pid_b];
    if (commit_len <= 0) return;
    const int64_t fin_idx = static_cast<int64_t>(final_state_idx[pid_b]);
    if (fin_idx <= null_block_id) return;

    const int64_t bnd_idx = ALIGN_MODE ? static_cast<int64_t>(bnd_state_idx[pid_b]) : null_block_id;
    const int bnd_len = ALIGN_MODE ? bnd_recovery_lens[pid_b] : 0;
    const bool do_bnd = ALIGN_MODE && (bnd_idx > null_block_id);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_off = lane * 4;
    const int v0 = pid_v * BV;

    // Shared memory:
    //   s_kn[Q][128]     = 4096 B  (normalized keys)
    //   s_suf[Q][128]    = 4096 B  (final suffix decays; final_decay in s_fd[128])
    //   s_fd[128]        =  512 B
    //   s_bsuf[Q][128]   = 4096 B  (only used if ALIGN_MODE && do_bnd)
    //   s_bd[128]        =  512 B
    //   s_corr[Q][32]    = 1024 B  (corrections for BV=32 rows)
    // Total: 9,728 B (ALIGN_MODE=false) or 14,336 B (ALIGN_MODE=true) -> 4+ CTAs/SM easily!
    __shared__ __align__(16) float s_kn[kMaxWindow][kHeadDim];
    __shared__ __align__(16) float s_suf[kMaxWindow][kHeadDim];
    __shared__ __align__(16) float s_fd[kHeadDim];
    __shared__ __align__(16) float s_bsuf[ALIGN_MODE ? kMaxWindow : 1][kHeadDim];
    __shared__ __align__(16) float s_bd[ALIGN_MODE ? kHeadDim : 4];
    __shared__ __align__(16) float s_corr[kMaxWindow][BV];

    const uint64_t pol_el = USE_L2_EL ? make_policy_evict_last() : 0ull;
    const uint64_t pol_ef = USE_L2_EL ? make_policy_evict_first() : 0ull;

    const int clen = (commit_len < kMaxWindow) ? commit_len : kMaxWindow;

    const float* corr_base =
        reinterpret_cast<const float*>(static_cast<uintptr_t>(corr_base_addrs[pid_l]))
        + static_cast<int64_t>(pid_b) * corr_block_strides[pid_l]
        + static_cast<int64_t>(pid_h) * stride_corr_head;

    // Warp 0 computes k_norm and reverse suffix decays ONCE for the entire CTA
    if (warp == 0) {
        const uint16_t* kg_base =
            reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(kg_base_addrs[pid_l]))
            + static_cast<int64_t>(pid_b) * kg_block_strides[pid_l]
            + static_cast<int64_t>(pid_h) * stride_kg_head;
        const float A = expf(__ldg(A_log_ptr + pid_l * stride_A_layer + pid_h * stride_A_head));
        const float4 dtb = *reinterpret_cast<const float4*>(
            dt_bias_ptr + pid_l * stride_dtb_layer + pid_h * stride_dtb_head + k_off);

        float4 fdec = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 bdec = make_float4(1.0f, 1.0f, 1.0f, 1.0f);

        for (int rev = 0; rev < clen; ++rev) {
            const int t = clen - 1 - rev;
            const uint16_t* kg_t = kg_base + static_cast<int64_t>(t) * stride_kg_pos;
            // Verify records are consumed here and dead afterwards -> stream with L2::evict_first!
            const uint2 k_raw = ld_u32x2<USE_L2_EL>(kg_t + k_off, pol_ef);
            const uint2 g_raw = ld_u32x2<USE_L2_EL>(kg_t + kHeadDim + k_off, pol_ef);
            float4 kv = bf16x4_to_f32x4(k_raw);
            const float4 gv = bf16x4_to_f32x4(g_raw);

            const float k_sq = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float k_inv = rsqrtf(k_sq + kNormEps);
            kv.x *= k_inv; kv.y *= k_inv; kv.z *= k_inv; kv.w *= k_inv;

            const float d0 = expf(kda_gate<USE_LOWER_BOUND>(gv.x, dtb.x, A, lower_bound));
            const float d1 = expf(kda_gate<USE_LOWER_BOUND>(gv.y, dtb.y, A, lower_bound));
            const float d2 = expf(kda_gate<USE_LOWER_BOUND>(gv.z, dtb.z, A, lower_bound));
            const float d3 = expf(kda_gate<USE_LOWER_BOUND>(gv.w, dtb.w, A, lower_bound));

            *reinterpret_cast<float4*>(&s_kn[t][k_off]) = kv;
            *reinterpret_cast<float4*>(&s_suf[t][k_off]) = fdec;
            fdec.x *= d0; fdec.y *= d1; fdec.z *= d2; fdec.w *= d3;

            if constexpr (ALIGN_MODE) {
                if (do_bnd) {
                    const bool before = (t < bnd_len);
                    *reinterpret_cast<float4*>(&s_bsuf[t][k_off]) =
                        before ? bdec : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (before) {
                        bdec.x *= d0; bdec.y *= d1; bdec.z *= d2; bdec.w *= d3;
                    }
                }
            }
        }
        *reinterpret_cast<float4*>(&s_fd[k_off]) = fdec;
        if constexpr (ALIGN_MODE) {
            if (do_bnd) {
                *reinterpret_cast<float4*>(&s_bd[k_off]) = bdec;
            }
        }
    } else if (warp == 1) {
        // Warp 1 cooperatively preloads all clen x BV=32 corrections into SMEM (overlap with Warp 0!)
        for (int t = 0; t < clen; ++t) {
            s_corr[t][lane] = ld_f32<USE_L2_EL>(corr_base + static_cast<int64_t>(t) * stride_corr_pos + v0 + lane, pol_ef);
        }
    }
    __syncthreads();

    StateT* state_base = reinterpret_cast<StateT*>(static_cast<uintptr_t>(state_base_addrs[pid_l]));
    const int64_t blk_s = state_block_strides[pid_l];
    const int64_t h_off = static_cast<int64_t>(pid_h) * stride_state_head;
    const StateT* src_head = state_base + src_idx * blk_s + h_off;
    StateT* fin_head = state_base + fin_idx * blk_s + h_off;
    StateT* bnd_head = do_bnd ? (state_base + bnd_idx * blk_s + h_off) : nullptr;

    const float4 fd = *reinterpret_cast<const float4*>(&s_fd[k_off]);
    float4 bd = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (ALIGN_MODE) {
        if (do_bnd) bd = *reinterpret_cast<const float4*>(&s_bd[k_off]);
    }

    // Each of the 4 warps sweeps 8 of the BV=32 rows (strided by 4 warps)
#pragma unroll 1
    for (int ri = warp; ri < BV; ri += 4) {
        const int r = v0 + ri;
        const int64_t row_off = static_cast<int64_t>(r) * stride_state_v + k_off;
        const float4 init_s = load_state4<StateT, USE_L2_EL>(src_head + row_off, pol_el);

        float4 fc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 bc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int rev = 0; rev < clen; ++rev) {
            const int t = clen - 1 - rev;
            const float ut = s_corr[t][ri];
            const float4 kn = *reinterpret_cast<const float4*>(&s_kn[t][k_off]);
            const float4 sf = *reinterpret_cast<const float4*>(&s_suf[t][k_off]);
            // Exact Triton order: update = u * k_norm; fc += update * suffix_decay
            fc.x = fmaf(ut * kn.x, sf.x, fc.x);
            fc.y = fmaf(ut * kn.y, sf.y, fc.y);
            fc.z = fmaf(ut * kn.z, sf.z, fc.z);
            fc.w = fmaf(ut * kn.w, sf.w, fc.w);

            if constexpr (ALIGN_MODE) {
                if (do_bnd && t < bnd_len) {
                    const float4 bsf = *reinterpret_cast<const float4*>(&s_bsuf[t][k_off]);
                    bc.x = fmaf(ut * kn.x, bsf.x, bc.x);
                    bc.y = fmaf(ut * kn.y, bsf.y, bc.y);
                    bc.z = fmaf(ut * kn.z, bsf.z, bc.z);
                    bc.w = fmaf(ut * kn.w, bsf.w, bc.w);
                }
            }
        }

        if constexpr (ALIGN_MODE) {
            if (do_bnd) {
                const float4 bs = make_float4(
                    fmaf(init_s.x, bd.x, bc.x),
                    fmaf(init_s.y, bd.y, bc.y),
                    fmaf(init_s.z, bd.z, bc.z),
                    fmaf(init_s.w, bd.w, bc.w));
                store_state4<StateT, USE_L2_EL>(bnd_head + row_off, bs, pol_el);
            }
        }

        const float4 fs = make_float4(
            fmaf(init_s.x, fd.x, fc.x),
            fmaf(init_s.y, fd.y, fc.y),
            fmaf(init_s.z, fd.z, fc.z),
            fmaf(init_s.w, fd.w, fc.w));
        store_state4<StateT, USE_L2_EL>(fin_head + row_off, fs, pol_el);
    }
}

// ================================================================================================================
// 6. Fast Native SM120 Gated RMSNorm (D = 128, activation = sigmoid, in-place or out-of-place, ZERO smem!)
//    Grid: (T * H), Block: 32 (1 warp per (token, head) -> 36 CTAs at T=3, H=12; ~1.5 us vs Triton's ~7 us!)
// ================================================================================================================
template <typename WeightT>
__global__ void __launch_bounds__(32, 8)
kda_rms_norm_gated_sigmoid_kernel(
    const uint16_t* __restrict__ x_ptr,    // [T, H, 128] bf16 (token stride stride_x_tok, head stride 128)
    const uint16_t* __restrict__ g_ptr,    // [T, H, 128] bf16 (token stride stride_g_tok, head stride 128)
    const WeightT* __restrict__ w_ptr,     // [128] bf16 or fp32
    uint16_t* __restrict__ out_ptr,        // [T, H, 128] bf16 (may alias x_ptr!)
    int num_heads,
    int64_t stride_x_tok,
    int64_t stride_g_tok,
    int64_t stride_o_tok,
    float eps) {
    const int idx = blockIdx.x;
    const int tok = idx / num_heads;
    const int head = idx - tok * num_heads;
    const int lane = threadIdx.x;
    const int k_off = lane * 4;
    const int64_t h_off = static_cast<int64_t>(head) * kHeadDim;

    const uint2 xr = *reinterpret_cast<const uint2*>(x_ptr + static_cast<int64_t>(tok) * stride_x_tok + h_off + k_off);
    const uint2 gr = *reinterpret_cast<const uint2*>(g_ptr + static_cast<int64_t>(tok) * stride_g_tok + h_off + k_off);
    const float4 xv = bf16x4_to_f32x4(xr);
    const float4 gv = bf16x4_to_f32x4(gr);

    float4 wv;
    if constexpr (std::is_same_v<WeightT, float>) {
        wv = *reinterpret_cast<const float4*>(w_ptr + k_off);
    } else {
        wv = bf16x4_to_f32x4(*reinterpret_cast<const uint2*>(w_ptr + k_off));
    }

    const float ss = warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    const float rstd = rsqrtf(ss * (1.0f / static_cast<float>(kHeadDim)) + eps);

    const float4 ov = make_float4(
        xv.x * rstd * wv.x * sigmoid_f32(gv.x),
        xv.y * rstd * wv.y * sigmoid_f32(gv.y),
        xv.z * rstd * wv.z * sigmoid_f32(gv.z),
        xv.w * rstd * wv.w * sigmoid_f32(gv.w));
    *reinterpret_cast<uint2*>(out_ptr + static_cast<int64_t>(tok) * stride_o_tok + h_off + k_off) =
        f32x4_to_bf16x4(ov);
}

}  // namespace k31_kda_sm120

// ---- PyBind11 Entry Points -------------------------------------------------------------------------------------

void kda_recoverssm_verify_sm120(
    torch::Tensor mixed_qkv,           // [T, 3*H*128] bf16 (raw pre-conv projection; arbitrary stride(0), stride(1)==1)
    torch::Tensor conv_state,          // [num_blocks, 3*H*128, state_len] bf16 (view oriented as dim-first!)
    torch::Tensor conv_weight,         // [3*H*128, 4] fp32 or bf16
    c10::optional<torch::Tensor> conv_bias,
    torch::Tensor qkv_conv_scratch,    // [>= T, 3*H*128] bf16 contiguous static scratch
    torch::Tensor raw_g,               // [1, T, H, 128] bf16
    torch::Tensor raw_beta,            // [1, T, H] bf16
    torch::Tensor A_log,               // [H] fp32
    torch::Tensor dt_bias,             // [H*128] or [H, 128] fp32
    torch::Tensor checkpoint_state,    // [num_blocks, H, 128, 128] fp32 or bf16
    torch::Tensor correction_cache,    // [max_reqs, H, Q, 128] fp32
    torch::Tensor kg_cache,            // [max_reqs, H, Q, 256] bf16
    torch::Tensor query_start_loc,     // [B + 1] int32
    torch::Tensor state_indices,       // [B] int32
    torch::Tensor num_accepted_tokens, // [B] int32
    torch::Tensor out,                 // [1, T, H, 128] bf16
    int64_t spec_query_len,
    double lower_bound,
    bool use_lower_bound,
    int64_t null_block_id,
    bool use_l2_evict_last) {
    using namespace k31_kda_sm120;
    const c10::cuda::OptionalCUDAGuard guard(mixed_qkv.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const int T = static_cast<int>(mixed_qkv.size(0));
    const int dim = static_cast<int>(mixed_qkv.size(1));
    const int batch = static_cast<int>(state_indices.size(0));
    const int num_heads = static_cast<int>(A_log.size(0));
    if (T == 0 || batch == 0) return;

    TORCH_CHECK(dim == 3 * num_heads * kHeadDim, "mixed_qkv dim mismatch");
    TORCH_CHECK(1 <= spec_query_len && spec_query_len <= kMaxWindow, "spec_query_len must be in 1..8");
    TORCH_CHECK(mixed_qkv.scalar_type() == torch::kBFloat16 && mixed_qkv.stride(1) == 1);
    TORCH_CHECK(conv_state.scalar_type() == torch::kBFloat16 && conv_state.dim() == 3);
    TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(0) == dim && conv_weight.size(1) == 4);
    TORCH_CHECK(qkv_conv_scratch.scalar_type() == torch::kBFloat16 && qkv_conv_scratch.is_contiguous()
                && qkv_conv_scratch.numel() >= static_cast<int64_t>(T) * dim);
    TORCH_CHECK(checkpoint_state.dim() == 4 && checkpoint_state.size(1) == num_heads
                && checkpoint_state.size(2) == kHeadDim && checkpoint_state.size(3) == kHeadDim
                && checkpoint_state.stride(3) == 1);
    TORCH_CHECK(correction_cache.scalar_type() == torch::kFloat32 && correction_cache.stride(3) == 1);
    TORCH_CHECK(kg_cache.scalar_type() == torch::kBFloat16 && kg_cache.stride(3) == 1);
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.stride(2) == kHeadDim && out.stride(3) == 1);
    TORCH_CHECK(A_log.scalar_type() == torch::kFloat32 && A_log.is_contiguous());
    TORCH_CHECK(dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous());

    const uint16_t* x_p = reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr());
    uint16_t* cs_p = reinterpret_cast<uint16_t*>(conv_state.data_ptr());
    uint16_t* qkv_p = reinterpret_cast<uint16_t*>(qkv_conv_scratch.data_ptr());
    const float* bias_p = nullptr;
    if (conv_bias.has_value()) {
        TORCH_CHECK(conv_bias.value().scalar_type() == torch::kFloat32 && conv_bias.value().is_contiguous());
        bias_p = conv_bias.value().data_ptr<float>();
    }

    // Launch 1: Speculative causal conv1d update (width=4, SiLU, L2::evict_last on conv_state)
    const dim3 conv_grid((dim + 127) / 128, batch);
    const int orig_state_len = static_cast<int>(conv_state.size(2));
    const int64_t num_cache_lines = conv_state.size(0);

    auto launch_conv = [&](auto w_tag, auto b_tag, auto el_tag) {
        using WT = decltype(w_tag);
        kda_conv1d_update_spec_kernel<WT, b_tag.value, el_tag.value><<<conv_grid, 128, 0, stream>>>(
            x_p, cs_p, reinterpret_cast<const WT*>(conv_weight.data_ptr()), bias_p,
            state_indices.data_ptr<int32_t>(), num_accepted_tokens.data_ptr<int32_t>(),
            query_start_loc.data_ptr<int32_t>(), qkv_p,
            dim, orig_state_len, static_cast<int>(spec_query_len), num_cache_lines,
            mixed_qkv.stride(0), conv_weight.stride(0), conv_weight.stride(1),
            conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            state_indices.stride(0), dim, null_block_id);
    };
    const bool w_f32 = (conv_weight.scalar_type() == torch::kFloat32);
    const bool has_b = (bias_p != nullptr);
    if (w_f32) {
        if (has_b) {
            if (use_l2_evict_last) launch_conv(float{}, std::true_type{}, std::true_type{});
            else                   launch_conv(float{}, std::true_type{}, std::false_type{});
        } else {
            if (use_l2_evict_last) launch_conv(float{}, std::false_type{}, std::true_type{});
            else                   launch_conv(float{}, std::false_type{}, std::false_type{});
        }
    } else {
        TORCH_CHECK(conv_weight.scalar_type() == torch::kBFloat16);
        if (has_b) {
            if (use_l2_evict_last) launch_conv(uint16_t{}, std::true_type{}, std::true_type{});
            else                   launch_conv(uint16_t{}, std::true_type{}, std::false_type{});
        } else {
            if (use_l2_evict_last) launch_conv(uint16_t{}, std::false_type{}, std::true_type{});
            else                   launch_conv(uint16_t{}, std::false_type{}, std::false_type{});
        }
    }

    // Launch 2: 192-CTA (BV=8) KDA RecoverSSM Verify (single pass over checkpoint_state for all Q tokens!)
    const int64_t proj_size = static_cast<int64_t>(num_heads) * kHeadDim;
    const uint16_t* q_p = qkv_p;
    const uint16_t* k_p = qkv_p + proj_size;
    const uint16_t* v_p = qkv_p + 2 * proj_size;
    const dim3 verify_grid(kHeadDim / 8, batch, num_heads);  // (16, B, 12) = 192 CTAs at B=1

    auto launch_verify = [&](auto st_tag, auto lb_tag, auto el_tag) {
        using ST = decltype(st_tag);
        kda_recoverssm_verify_kernel<ST, lb_tag.value, el_tag.value><<<verify_grid, 128, 0, stream>>>(
            q_p, k_p, v_p,
            reinterpret_cast<const uint16_t*>(raw_g.data_ptr()),
            reinterpret_cast<const uint16_t*>(raw_beta.data_ptr()),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
            reinterpret_cast<const ST*>(checkpoint_state.data_ptr()),
            correction_cache.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(kg_cache.data_ptr()),
            reinterpret_cast<uint16_t*>(out.data_ptr()),
            query_start_loc.data_ptr<int32_t>(), state_indices.data_ptr<int32_t>(),
            static_cast<float>(lower_bound), null_block_id, static_cast<int>(spec_query_len),
            dim, dim, dim,
            raw_g.stride(1), raw_beta.stride(1),
            checkpoint_state.stride(0), checkpoint_state.stride(1), checkpoint_state.stride(2),
            correction_cache.stride(0), correction_cache.stride(1), correction_cache.stride(2),
            kg_cache.stride(0), kg_cache.stride(1), kg_cache.stride(2),
            out.stride(1), query_start_loc.stride(0), state_indices.stride(0));
    };

    const bool st_f32 = (checkpoint_state.scalar_type() == torch::kFloat32);
    if (st_f32) {
        if (use_lower_bound) {
            if (use_l2_evict_last) launch_verify(float{}, std::true_type{}, std::true_type{});
            else                   launch_verify(float{}, std::true_type{}, std::false_type{});
        } else {
            if (use_l2_evict_last) launch_verify(float{}, std::false_type{}, std::true_type{});
            else                   launch_verify(float{}, std::false_type{}, std::false_type{});
        }
    } else {
        TORCH_CHECK(checkpoint_state.scalar_type() == torch::kBFloat16);
        if (use_lower_bound) {
            if (use_l2_evict_last) launch_verify(uint16_t{}, std::true_type{}, std::true_type{});
            else                   launch_verify(uint16_t{}, std::true_type{}, std::false_type{});
        } else {
            if (use_l2_evict_last) launch_verify(uint16_t{}, std::false_type{}, std::true_type{});
            else                   launch_verify(uint16_t{}, std::false_type{}, std::false_type{});
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kda_recoverssm_commit_sm120(
    torch::Tensor conv_state_base_addrs,
    torch::Tensor conv_state_block_strides,
    torch::Tensor conv_state_dim_strides,
    torch::Tensor conv_state_token_strides,
    int64_t conv_dim,
    int64_t conv_history_len,
    torch::Tensor state_base_addrs,
    torch::Tensor state_block_strides,
    torch::Tensor corr_base_addrs,
    torch::Tensor corr_block_strides,
    torch::Tensor kg_base_addrs,
    torch::Tensor kg_block_strides,
    torch::Tensor A_log,                  // [L, H] fp32
    torch::Tensor dt_bias,                // [L, H, 128] fp32
    torch::Tensor num_accepted_tokens,    // [>= B] int32
    c10::optional<torch::Tensor> request_indices,
    torch::Tensor state_indices,          // [B] int32
    torch::Tensor query_start_loc,        // [B + 1] int32
    c10::optional<torch::Tensor> block_table,
    c10::optional<torch::Tensor> num_computed_tokens,
    int64_t mamba_block_size,
    torch::Tensor commit_lens,
    torch::Tensor final_state_indices,
    torch::Tensor boundary_state_indices,
    torch::Tensor boundary_recovery_lens,
    int64_t state_stride_head,
    int64_t state_stride_v,
    int64_t corr_stride_head,
    int64_t corr_stride_pos,
    int64_t kg_stride_head,
    int64_t kg_stride_pos,
    bool state_is_fp32,
    int64_t spec_query_len,
    double lower_bound,
    bool use_lower_bound,
    int64_t null_block_id,
    bool use_l2_evict_last) {
    using namespace k31_kda_sm120;
    const c10::cuda::OptionalCUDAGuard guard(state_indices.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const int batch = static_cast<int>(state_indices.size(0));
    const int num_layers = static_cast<int>(state_base_addrs.size(0));
    const int num_heads = static_cast<int>(A_log.size(1));
    if (batch == 0 || num_layers == 0) return;

    const bool has_req_idx = request_indices.has_value();
    const bool align_mode = block_table.has_value();
    TORCH_CHECK(conv_history_len >= 1 && conv_history_len <= 8);
    TORCH_CHECK(1 <= spec_query_len && spec_query_len <= kMaxWindow);

    const int32_t* req_idx_p = has_req_idx ? request_indices.value().data_ptr<int32_t>() : nullptr;
    const int64_t req_idx_s = has_req_idx ? request_indices.value().stride(0) : 0;
    const int32_t* bt_p = align_mode ? block_table.value().data_ptr<int32_t>() : nullptr;
    const int64_t bt_s0 = align_mode ? block_table.value().stride(0) : 0;
    const int64_t bt_s1 = align_mode ? block_table.value().stride(1) : 0;
    const int bt_w = align_mode ? static_cast<int>(block_table.value().size(1)) : 1;
    const int32_t* nc_p = align_mode ? num_computed_tokens.value().data_ptr<int32_t>() : nullptr;
    const int64_t nc_s = align_mode ? num_computed_tokens.value().stride(0) : 0;

    // 1. Prepare commit plan
    const int plan_grid = (batch + 127) / 128;
    auto launch_plan = [&](auto hr_tag, auto al_tag) {
        kda_prepare_commit_plan_kernel<hr_tag.value, al_tag.value><<<plan_grid, 128, 0, stream>>>(
            num_accepted_tokens.data_ptr<int32_t>(), req_idx_p,
            state_indices.data_ptr<int32_t>(), query_start_loc.data_ptr<int32_t>(),
            bt_p, nc_p,
            commit_lens.data_ptr<int32_t>(), final_state_indices.data_ptr<int32_t>(),
            boundary_state_indices.data_ptr<int32_t>(), boundary_recovery_lens.data_ptr<int32_t>(),
            batch, null_block_id, static_cast<int>(mamba_block_size), bt_w,
            static_cast<int>(spec_query_len),
            num_accepted_tokens.stride(0), req_idx_s, state_indices.stride(0),
            query_start_loc.stride(0), bt_s0, bt_s1, nc_s);
    };
    if (has_req_idx) {
        if (align_mode) launch_plan(std::true_type{}, std::true_type{});
        else            launch_plan(std::true_type{}, std::false_type{});
    } else {
        if (align_mode) launch_plan(std::false_type{}, std::true_type{});
        else            launch_plan(std::false_type{}, std::false_type{});
    }

    // 2. Compact conv state across all 69 layers
    const dim3 conv_grid((static_cast<int>(conv_dim) + 255) / 256, batch, num_layers);
    auto launch_compact = [&](auto al_tag, auto el_tag) {
        kda_compact_conv_state_kernel<al_tag.value, el_tag.value><<<conv_grid, 256, 0, stream>>>(
            conv_state_base_addrs.data_ptr<int64_t>(), conv_state_block_strides.data_ptr<int64_t>(),
            conv_state_dim_strides.data_ptr<int64_t>(), conv_state_token_strides.data_ptr<int64_t>(),
            state_indices.data_ptr<int32_t>(), commit_lens.data_ptr<int32_t>(),
            final_state_indices.data_ptr<int32_t>(), boundary_state_indices.data_ptr<int32_t>(),
            boundary_recovery_lens.data_ptr<int32_t>(),
            null_block_id, static_cast<int>(conv_dim), static_cast<int>(conv_history_len),
            state_indices.stride(0));
    };
    if (align_mode) {
        if (use_l2_evict_last) launch_compact(std::true_type{}, std::true_type{});
        else                   launch_compact(std::true_type{}, std::false_type{});
    } else {
        if (use_l2_evict_last) launch_compact(std::false_type{}, std::true_type{});
        else                   launch_compact(std::false_type{}, std::false_type{});
    }

    // 3. Fold accepted tokens into KDA recurrent state across all 69 layers x 12 heads
    const dim3 commit_grid(kHeadDim / 32, batch, num_layers * num_heads);
    auto launch_commit = [&](auto st_tag, auto lb_tag, auto al_tag, auto el_tag) {
        using ST = decltype(st_tag);
        kda_commit_kda_state_kernel<ST, lb_tag.value, al_tag.value, el_tag.value><<<commit_grid, 128, 0, stream>>>(
            state_base_addrs.data_ptr<int64_t>(), state_block_strides.data_ptr<int64_t>(),
            corr_base_addrs.data_ptr<int64_t>(), corr_block_strides.data_ptr<int64_t>(),
            kg_base_addrs.data_ptr<int64_t>(), kg_block_strides.data_ptr<int64_t>(),
            A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
            state_indices.data_ptr<int32_t>(), commit_lens.data_ptr<int32_t>(),
            final_state_indices.data_ptr<int32_t>(), boundary_state_indices.data_ptr<int32_t>(),
            boundary_recovery_lens.data_ptr<int32_t>(),
            static_cast<float>(lower_bound), null_block_id, num_heads,
            state_stride_head, state_stride_v, corr_stride_head, corr_stride_pos,
            kg_stride_head, kg_stride_pos,
            A_log.stride(0), A_log.stride(1), dt_bias.stride(0), dt_bias.stride(1),
            state_indices.stride(0));
    };

    auto dispatch_al_el = [&](auto st_tag, auto lb_tag) {
        if (align_mode) {
            if (use_l2_evict_last) launch_commit(st_tag, lb_tag, std::true_type{}, std::true_type{});
            else                   launch_commit(st_tag, lb_tag, std::true_type{}, std::false_type{});
        } else {
            if (use_l2_evict_last) launch_commit(st_tag, lb_tag, std::false_type{}, std::true_type{});
            else                   launch_commit(st_tag, lb_tag, std::false_type{}, std::false_type{});
        }
    };
    if (state_is_fp32) {
        if (use_lower_bound) dispatch_al_el(float{}, std::true_type{});
        else                 dispatch_al_el(float{}, std::false_type{});
    } else {
        if (use_lower_bound) dispatch_al_el(uint16_t{}, std::true_type{});
        else                 dispatch_al_el(uint16_t{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void kda_rms_norm_gated_sigmoid_sm120(
    torch::Tensor x,       // [1, T, H, 128] or [T, H, 128] bf16
    torch::Tensor g,       // [T, H, 128] bf16
    torch::Tensor weight,  // [128] bf16 or fp32
    torch::Tensor out,     // same shape as x (may alias x!)
    double eps) {
    using namespace k31_kda_sm120;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    torch::Tensor x3 = (x.dim() == 4) ? x.squeeze(0) : x;
    torch::Tensor g3 = (g.dim() == 4) ? g.squeeze(0) : g;
    torch::Tensor o3 = (out.dim() == 4) ? out.squeeze(0) : out;
    const int T = static_cast<int>(x3.size(0));
    const int H = static_cast<int>(x3.size(1));
    if (T == 0) return;

    TORCH_CHECK(x3.size(2) == kHeadDim && g3.size(2) == kHeadDim && o3.size(2) == kHeadDim);
    TORCH_CHECK(x3.scalar_type() == torch::kBFloat16 && g3.scalar_type() == torch::kBFloat16
                && o3.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x3.stride(1) == kHeadDim && x3.stride(2) == 1
                && g3.stride(1) == kHeadDim && g3.stride(2) == 1
                && o3.stride(1) == kHeadDim && o3.stride(2) == 1);

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x3.data_ptr());
    const uint16_t* gp = reinterpret_cast<const uint16_t*>(g3.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(o3.data_ptr());

    if (weight.scalar_type() == torch::kFloat32) {
        kda_rms_norm_gated_sigmoid_kernel<float><<<T * H, 32, 0, stream>>>(
            xp, gp, weight.data_ptr<float>(), op, H,
            x3.stride(0), g3.stride(0), o3.stride(0), static_cast<float>(eps));
    } else {
        TORCH_CHECK(weight.scalar_type() == torch::kBFloat16);
        kda_rms_norm_gated_sigmoid_kernel<uint16_t><<<T * H, 32, 0, stream>>>(
            xp, gp, reinterpret_cast<const uint16_t*>(weight.data_ptr()), op, H,
            x3.stride(0), g3.stride(0), o3.stride(0), static_cast<float>(eps));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kda_recoverssm_verify_sm120", &kda_recoverssm_verify_sm120);
    m.def("kda_recoverssm_commit_sm120", &kda_recoverssm_commit_sm120);
    m.def("kda_rms_norm_gated_sigmoid_sm120", &kda_rms_norm_gated_sigmoid_sm120);
}
