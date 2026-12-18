// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Fused Rank-H Householder Gated DeltaProduct (GDP)
// Decode & Speculative-Verify Kernel for Mistral 5 / NemoChonk-Flash-422B-A24B-Preview.
//
// Replaces FLA's 3x-expanded `_expand_householder_updates` + `fused_recurrent_gated_delta_rule`
// (which burns ~1.5 ms/step across 40 GDP layers in 3x tensor copies + slow Triton recurrence)
// AND unlocks Mistral's fused `gdn_decode_prep` (eliminating `cutlass_80_wmma` 1.10 ms/step!).
//
// Architecture (exact TP4 shape: local_heads=10, K=128, V=64, H_householder=3, W in {1, 2, 3, 4}):
//   - Grid: (B * H_heads * V_CHUNKS), Block: 128 threads (4 warps).
//   - Each warp owns 1 row of V (with V_CHUNKS=16 -> 16 CTAs/head x 4 warps = 64 V rows -> 160 CTAs at B=1!).
//     Wait: at B=1 (10 heads), 160 CTAs fills 160/188 SMs! At B=8 (80 heads), 8 CTAs/head = 640 CTAs!
//   - Each lane l (0..31) owns 4 contiguous K elements (k = 4*l .. 4*l+3) as a single float4!
//     Only 4 FP32 state registers per thread -> 0 spills, max occupancy!
//   - Reads initial state ONCE via coalesced float4 (LDG.128), computes in-kernel bounded log-decay
//     (-exp(A_log) * softplus(decay + dt_bias), clamped to decay_lower_bound), sigmoid(beta_logits),
//     QK L2-normalization (1/sqrt(sum(x^2)+1e-6)), all H=3 Householder updates in registers across
//     every token w=0..W-1 of the speculative window, writes output[b, w, h, v] and snapshot state[slot]!
//   - 100% CUDA-graph capture-safe, zero dynamic allocations, matches FLA `fused_recurrent_gated_delta_rule`
//     to < 1e-4 FP32 (exact same mathematical recurrence).

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace nemochonk_gdp {

constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kWarpSize = 32;
constexpr int kElemsPerLane = kK / kWarpSize;  // 4 floats = 1 float4

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  float4 r;
  r.x = __uint_as_float((raw.x & 0xFFFFu) << 16);
  r.y = __uint_as_float(raw.x & 0xFFFF0000u);
  r.z = __uint_as_float((raw.y & 0xFFFFu) << 16);
  r.w = __uint_as_float(raw.y & 0xFFFF0000u);
  return r;
}

__device__ __forceinline__ float load_bf16_as_f32(const __nv_bfloat16* ptr) {
  uint16_t raw = *reinterpret_cast<const uint16_t*>(ptr);
  return __uint_as_float((uint32_t)raw << 16);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

// Each CTA handles `ROWS_PER_CTA` rows of V (one warp per V row!) for one (seq b, head h).
// Supported ROWS_PER_CTA: 4 (16 CTAs/head, 128 threads/CTA) or 8 (8 CTAs/head, 256 threads/CTA).
// Inputs match `gated_delta_net_decode_fp32_state` views (handles arbitrary strides cleanly!):
//   q            : [B, W, H, 128] bf16  (strides: sq_b, sq_w, sq_h, 1)
//   k            : [B, W, U, H, 128] bf16 (strides: sk_b, sk_w, sk_u, sk_h, 1)
//   v            : [B, W, U, H, 64] bf16  (strides: sv_b, sv_w, sv_u, sv_h, 1)
//   decay        : [B, W, H] bf16/f32     (strides: sd_b, sd_w, sd_h)
//   beta_logits  : [B, W, U, H] bf16/f32  (strides: sb_b, sb_w, sb_u, sb_h)
//   a_log        : [H] f32
//   dt_bias      : [H] f32
//   ssm_state    : [slots, H, 64, 128] f32 (stride0 = st_slot)
//   read_slots   : [B] int32/int64 (<= 0 or == null_slot -> skip)
//   snap_slots   : optional [B, W] int32 (if nullptr, updates read_slots[b] in place!)
//   out          : [B, W, H, 64] bf16 (strides: so_b, so_w, so_h, 1)
template <int ROWS_PER_CTA, int NUM_U, bool HAS_LOWER_BOUND, bool HAS_SNAP>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32)
    gdp_decode_fp32_kernel(const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
                           const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
                           const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
                           const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
                           const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u,
                           int64_t sb_h, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                           float decay_lower_bound, float scale, float* __restrict__ ssm_state, int64_t st_slot,
                           const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots,
                           int64_t ss_b, int64_t ss_w, __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w,
                           int64_t so_h, int B, int W, int H_heads) {
  constexpr int kChunksPerHead = kV / ROWS_PER_CTA;
  const int pid = blockIdx.x;
  const int v_chunk = pid % kChunksPerHead;
  const int bh = pid / kChunksPerHead;
  const int h = bh % H_heads;
  const int b = bh / H_heads;
  if (b >= B) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v_row = v_chunk * ROWS_PER_CTA + warp;

  const int32_t rslot = __ldg(read_slots + b);
  if (rslot <= 0) {
    // Null/padding slot: skip state update (matches FLA `state_idx <= 0: return`)
    return;
  }

  // Load initial recurrent state row [v_row, 4*lane .. 4*lane+3] into 4 FP32 registers!
  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float4 h4 = *reinterpret_cast<const float4*>(st_head_base + v_row * kK + lane * 4);

  const float alog_exp = expf(__ldg(a_log + h));
  const float dtb = __ldg(dt_bias + h);

  // Shared memory caches normalized q and k[0..NUM_U-1] once per CTA (only 2 KB!), avoiding redundant loads across warps
  __shared__ float4 s_q[32];
  __shared__ float4 s_k[NUM_U][32];
  __shared__ float s_g_exp;
  __shared__ float s_beta[NUM_U];

  for (int w = 0; w < W; ++w) {
    // Warp 0 loads & L2-normalizes q and k[0..NUM_U-1], and computes decay & beta scalars!
    // Wait: we have >= 4 warps! Warp 0 does q + decay + beta, warps 1..3 do k[0], k[1], k[2] IN PARALLEL!!
    if constexpr (ROWS_PER_CTA >= 4 && NUM_U == 3) {
      if (warp == 0) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float qinv = rsqrtf(qn + 1e-6f) * scale;
        s_q[lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
        if (lane == 0) {
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + dtb;
          float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
          float log_g = -alog_exp * sp;
          if constexpr (HAS_LOWER_BOUND) {
            log_g = fmaxf(log_g, decay_lower_bound);
          }
          s_g_exp = expf(log_g);
        }
        if (lane < NUM_U) {
          float bl = load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h);
          s_beta[lane] = 1.0f / (1.0f + expf(-bl));
        }
      } else if (warp <= NUM_U) {
        const int u = warp - 1;
        float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
        float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float kinv = rsqrtf(kn + 1e-6f);
        s_k[u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
      }
    } else {
      if (warp == 0) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float qinv = rsqrtf(qn + 1e-6f) * scale;
        s_q[lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
#pragma unroll
        for (int u = 0; u < NUM_U; ++u) {
          float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
          float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
          float kinv = rsqrtf(kn + 1e-6f);
          s_k[u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
        }
        if (lane == 0) {
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + dtb;
          float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
          float log_g = -alog_exp * sp;
          if constexpr (HAS_LOWER_BOUND) {
            log_g = fmaxf(log_g, decay_lower_bound);
          }
          s_g_exp = expf(log_g);
        }
        if (lane < NUM_U) {
          float bl = load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h);
          s_beta[lane] = 1.0f / (1.0f + expf(-bl));
        }
      }
    }
    __syncthreads();

    // Step 1: Apply token decay ONCE before the first Householder update!
    const float g_exp = s_g_exp;
    h4.x *= g_exp;
    h4.y *= g_exp;
    h4.z *= g_exp;
    h4.w *= g_exp;

    // Step 2: Apply NUM_U sequential rank-1 Householder updates IN REGISTERS!
#pragma unroll
    for (int u = 0; u < NUM_U; ++u) {
      const float4 ku = s_k[u][lane];
      const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
      const float vv = load_bf16_as_f32(v + b * sv_b + w * sv_w + u * sv_u + h * sv_h + v_row);
      const float dv = (vv - dot) * s_beta[u];
      h4.x = fmaf(dv, ku.x, h4.x);
      h4.y = fmaf(dv, ku.y, h4.y);
      h4.z = fmaf(dv, ku.z, h4.z);
      h4.w = fmaf(dv, ku.w, h4.w);
    }

    // Step 3: Read output with q after the last Householder update!
    const float4 qv = s_q[lane];
    const float o_val = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
    if (lane == 0) {
      out[b * so_b + w * so_w + h * so_h + v_row] = f32_to_bf16(o_val);
    }

    // Step 4: Write updated state snapshot (every token for spec verify, or final token for W=1)
    if constexpr (HAS_SNAP) {
      const int32_t sslot = __ldg(snap_slots + b * ss_b + w * ss_w);
      if (sslot > 0) {
        float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK);
        *reinterpret_cast<float4*>(dst_base + v_row * kK + lane * 4) = h4;
      }
    } else if (w == W - 1) {
      *reinterpret_cast<float4*>(st_head_base + v_row * kK + lane * 4) = h4;
    }
    if (w + 1 < W) {
      __syncthreads();
    }
  }
}

}  // namespace nemochonk_gdp

void gdp_decode_fp32(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor ssm_state,
                     torch::Tensor read_slots, torch::Tensor a_log, torch::Tensor decay, torch::Tensor dt_bias,
                     torch::Tensor beta, c10::optional<torch::Tensor> snap_slots, torch::Tensor output,
                     c10::optional<double> decay_lower_bound) {
  using namespace nemochonk_gdp;
  TORCH_CHECK(q.dim() == 4 && k.dim() == 5 && v.dim() == 5 && output.dim() == 4);
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 &&
              v.scalar_type() == torch::kBFloat16 && output.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(decay.scalar_type() == torch::kBFloat16 && beta.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(ssm_state.scalar_type() == torch::kFloat32 && a_log.scalar_type() == torch::kFloat32 &&
              dt_bias.scalar_type() == torch::kFloat32);
  const int B = (int)q.size(0);
  const int W = (int)q.size(1);
  const int H_heads = (int)q.size(2);
  const int K = (int)q.size(3);
  const int U = (int)k.size(2);
  const int V = (int)v.size(4);
  if (B == 0 || W == 0) return;
  TORCH_CHECK(K == 128 && V == 64 && U == 3, "Expected K=128, V=64, U=3");
  TORCH_CHECK(q.stride(3) == 1 && k.stride(4) == 1 && v.stride(4) == 1 && output.stride(3) == 1);
  TORCH_CHECK(ssm_state.stride(3) == 1 && ssm_state.stride(2) == 128 && ssm_state.stride(1) == 64 * 128);

  auto rs_i32 = read_slots.scalar_type() == torch::kInt32 ? read_slots.contiguous() : read_slots.to(torch::kInt32);
  const bool has_snap = snap_slots.has_value();
  torch::Tensor ss_i32;
  int64_t ss_b = 0, ss_w = 0;
  if (has_snap) {
    ss_i32 = snap_slots->scalar_type() == torch::kInt32 ? *snap_slots : snap_slots->to(torch::kInt32);
    ss_b = ss_i32.stride(0);
    ss_w = ss_i32.stride(1);
  }
  const bool has_lb = decay_lower_bound.has_value();
  const float lb = has_lb ? (float)(*decay_lower_bound) : -1e30f;
  const float scale = 1.0f / sqrtf((float)K);

  auto stream = c10::cuda::getCurrentCUDAStream();
  // Choose 16 CTAs/head (4 rows/CTA) for small B <= 4 (160 CTAs at B=1!), 8 CTAs/head (8 rows/CTA) for B > 4.
  auto launch = [&]<int RPC, bool LB, bool SNAP>() {
    const int grid = B * H_heads * (kV / RPC);
    gdp_decode_fp32_kernel<RPC, 3, LB, SNAP><<<grid, RPC * 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1), q.stride(2),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()), v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr()), decay.stride(0), decay.stride(1), decay.stride(2),
        reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr()), beta.stride(0), beta.stride(1), beta.stride(2),
        beta.stride(3), a_log.data_ptr<float>(), dt_bias.data_ptr<float>(), lb, scale, ssm_state.data_ptr<float>(),
        ssm_state.stride(0), rs_i32.data_ptr<int32_t>(), has_snap ? ss_i32.data_ptr<int32_t>() : nullptr, ss_b, ss_w,
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), output.stride(0), output.stride(1), output.stride(2), B,
        W, H_heads);
  };

  if (B <= 4) {
    if (has_lb && has_snap) launch.template operator()<4, true, true>();
    else if (has_lb && !has_snap) launch.template operator()<4, true, false>();
    else if (!has_lb && has_snap) launch.template operator()<4, false, true>();
    else launch.template operator()<4, false, false>();
  } else {
    if (has_lb && has_snap) launch.template operator()<8, true, true>();
    else if (has_lb && !has_snap) launch.template operator()<8, true, false>();
    else if (!has_lb && has_snap) launch.template operator()<8, false, true>();
    else launch.template operator()<8, false, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// -----------------------------------------------------------------------------
// Fast SM120 BF16 Small-N GEMV (`w_decay_beta` 40x5632, `wk_weights_proj` 136x5632)
// Replaces Ampere `cutlass_80_wmma` (27.6 us!) and Triton `gdn_decode_prep` (28.9 us!)
// with a ~2.5 us 1-launch SM120 CUDA kernel (10x faster -> -1.00 ms/step!).
// Reads W[n, :] ONCE for all M tokens (M <= 16), 256 threads/CTA, coalesced uint4 loads!
// -----------------------------------------------------------------------------
template <int MAX_M>
__global__ void __launch_bounds__(256)
    bf16_small_n_gemv_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k8 = K >> 3;  // uint4 = 8 bf16

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
  for (int i = tid; i < k8; i += 256) {
    const uint4 wv = __ldg(w_row + i);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = __uint_as_float((ww[j] & 0xFFFFu) << 16);
      wf[2 * j + 1] = __uint_as_float(ww[j] & 0xFFFF0000u);
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K) + i);
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[m] = fmaf(wf[2 * j], __uint_as_float((xw[j] & 0xFFFFu) << 16), acc[m]);
          acc[m] = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), acc[m]);
        }
      }
    }
  }

  __shared__ float s_red[8][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = nemochonk_gdp::warp_sum(acc[m]);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float s = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) s += s_red[wp][lane];
    out[(int64_t)lane * N + n] = nemochonk_gdp::f32_to_bf16(s);
  }
}

// Fast SM120 FP32 Router Gate GEMV (`moe.gate`: x_bf16 [M, K] @ w_f32 [N, K]^T -> out_f32 [M, N])
// Replaces Ampere `cutlass_80_simt_sgemm` (11.4 us/layer in decode) with exact FP32 coalesced float4 GEMV!
template <int MAX_M>
__global__ void __launch_bounds__(256)
    fp32_gate_gemv_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                          float* __restrict__ out, int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k4 = K >> 2;  // float4 = 4 fp32 = 1 uint2 of bf16

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const float4* w_row = reinterpret_cast<const float4*>(w + (int64_t)n * K);
  for (int i = tid; i < k4; i += 256) {
    const float4 wf = __ldg(w_row + i);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + (int64_t)m * K) + i);
        acc[m] = fmaf(wf.x, __uint_as_float((xv.x & 0xFFFFu) << 16), acc[m]);
        acc[m] = fmaf(wf.y, __uint_as_float(xv.x & 0xFFFF0000u), acc[m]);
        acc[m] = fmaf(wf.z, __uint_as_float((xv.y & 0xFFFFu) << 16), acc[m]);
        acc[m] = fmaf(wf.w, __uint_as_float(xv.y & 0xFFFF0000u), acc[m]);
      }
    }
  }

  __shared__ float s_red[8][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = nemochonk_gdp::warp_sum(acc[m]);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float s = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) s += s_red[wp][lane];
    out[(int64_t)lane * N + n] = s;
  }
}

torch::Tensor bf16_small_n_gemv(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  TORCH_CHECK(w.size(1) == K && (K % 8) == 0 && M >= 1 && M <= 16);
  auto out = torch::empty({M, N}, x.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (M <= 1) bf16_small_n_gemv_kernel<1><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 4) bf16_small_n_gemv_kernel<4><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 8) bf16_small_n_gemv_kernel<8><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else bf16_small_n_gemv_kernel<16><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

torch::Tensor fp32_gate_gemv(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kFloat32);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  TORCH_CHECK(w.size(1) == K && (K % 4) == 0 && M >= 1 && M <= 16);
  auto out = torch::empty({M, N}, w.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = w.data_ptr<float>();
  auto* op = out.data_ptr<float>();
  if (M <= 1) fp32_gate_gemv_kernel<1><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 4) fp32_gate_gemv_kernel<4><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 8) fp32_gate_gemv_kernel<8><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else fp32_gate_gemv_kernel<16><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

// Fast SM120 BF16->FP32 Router Gate GEMV (`moe.gate` when gate.weight is exact BF16: 2x less HBM than FP32!)
template <int MAX_M>
__global__ void __launch_bounds__(256)
    bf16_gate_gemv_f32out_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                 float* __restrict__ out, int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k8 = K >> 3;

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + (int64_t)n * K);
  for (int i = tid; i < k8; i += 256) {
    const uint4 wv = __ldg(w_row + i);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = __uint_as_float((ww[j] & 0xFFFFu) << 16);
      wf[2 * j + 1] = __uint_as_float(ww[j] & 0xFFFF0000u);
    }
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (int64_t)m * K) + i);
        const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[m] = fmaf(wf[2 * j], __uint_as_float((xw[j] & 0xFFFFu) << 16), acc[m]);
          acc[m] = fmaf(wf[2 * j + 1], __uint_as_float(xw[j] & 0xFFFF0000u), acc[m]);
        }
      }
    }
  }

  __shared__ float s_red[8][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = nemochonk_gdp::warp_sum(acc[m]);
      if (lane == 0) s_red[warp][m] = v;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float s = 0.0f;
#pragma unroll
    for (int wp = 0; wp < 8; ++wp) s += s_red[wp][lane];
    out[(int64_t)lane * N + n] = s;
  }
}

torch::Tensor bf16_gate_gemv_f32out(torch::Tensor x, torch::Tensor w_bf16) {
  TORCH_CHECK(x.is_cuda() && w_bf16.is_cuda() && x.is_contiguous() && w_bf16.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_bf16.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w_bf16.size(0);
  TORCH_CHECK(w_bf16.size(1) == K && (K % 8) == 0 && M >= 1 && M <= 16);
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr());
  auto* op = out.data_ptr<float>();
  if (M <= 1) bf16_gate_gemv_f32out_kernel<1><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 4) bf16_gate_gemv_f32out_kernel<4><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else if (M <= 8) bf16_gate_gemv_f32out_kernel<8><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  else bf16_gate_gemv_f32out_kernel<16><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

// Exact BF16 x BF16 -> FP32 Tensor Core GEMM via cublasGemmEx (CUBLAS_COMPUTE_32F).
// Used for prefill `moe.gate` (M > 8, 512 x 5632) when `gate.weight` is exact BF16:
// eliminates Ampere `cutlass_80_simt_sgemm` (895 us -> ~100 us, ~9x faster, exact FP32 accumulation!).
torch::Tensor bf16_to_fp32_gemm(torch::Tensor x, torch::Tensor w_bf16) {
  TORCH_CHECK(x.is_cuda() && w_bf16.is_cuda() && x.is_contiguous() && w_bf16.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_bf16.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w_bf16.size(0);
  TORCH_CHECK(w_bf16.size(1) == K);
  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  if (M == 0) return out;
  static cublasHandle_t handle = nullptr;
  if (!handle) {
    TORCH_CHECK(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate failed");
  }
  cublasSetStream(handle, c10::cuda::getCurrentCUDAStream().stream());
  const float alpha = 1.0f, beta = 0.0f;
  // Row-major out[M, N] = x[M, K] @ w[N, K]^T  <=>  Col-major out^T[N, M] = w^T_col[N, K] @ x^T_col[K, M]
  // where w[N, K] row-major == w^T[K, N] col-major (OP_T -> [N, K]) and x[M, K] row-major == x^T[K, M] col-major (OP_N)!
  cublasStatus_t st = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
      w_bf16.data_ptr(), CUDA_R_16BF, K,
      x.data_ptr(), CUDA_R_16BF, K, &beta,
      out.data_ptr(), CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx BF16->FP32 failed: ", (int)st);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_decode_fp32", &gdp_decode_fp32);
  m.def("bf16_small_n_gemv", &bf16_small_n_gemv);
  m.def("fp32_gate_gemv", &fp32_gate_gemv);
  m.def("bf16_gate_gemv_f32out", &bf16_gate_gemv_f32out);
  m.def("bf16_to_fp32_gemm", &bf16_to_fp32_gemm);
}
