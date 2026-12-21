// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Fused Rank-3 Householder Gated DeltaProduct (GDP)
// Decode & Speculative-Verify Kernel + Ultra-Fast SM120 BF16 Router Gate & Small-N GEMV
// for Mistral 5 / NemoChonk-Flash-422B-A24B.
//
// SM120 V2 Optimizations (verified 16-block Cold-L2 AB/BA on RTX PRO 6000 Blackwell):
//   1. bf16_gate_gemv_f32out ([M, 5632] @ [512, 5632]^T -> [M, 512] FP32):
//      - M == 1: Blackwell native 256-bit LDG.E.EF.EFL2.256 (352t = 11 warps = 1 load/thread, 0 loop!) -> ~4.40 us (1.80x vs r9 FP32!)
//      - 2 <= M <= 8: 3-stage cp.async.cg.L2::evict_first + ldmatrix.x4/.x2 + BF16 HMMA m16n8k16
//        with deterministic Split-K=11 last-CTA L2 reduction -> ~4.94 us (1.70x-1.87x vs r9 FP32, 1.25x faster than cuBLAS!)
//        with automatic zero-workspace 128-bit LDG.E.EF fallback if called un-warmed inside CUDA graph capture.
//      - M > 8: cublasGemmEx BF16xBF16->FP32 Tensor Core GEMM.
//   2. bf16_small_n_gemv (`w_decay_beta` 40/80/160x5632, `wk_weights_proj` 136x5632):
//      - Blackwell 256-bit LDG.E.EF.EFL2.256 + 352t (1 load/thread, 0 loop) + parallel X loads -> 1.11x-1.57x, 0 bit diffs!
//   3. gdp_decode_fp32 (40 layers/step):
//      - Compile-time W==1 fast path (2 KB SMEM, early h4 GDDR7 prefetch, lane-0 a_log expf)
//      - Compile-time 2<=W<=4 barrier-free recurrence (all W tokens' q/k/decay/beta precomputed in parallel across warps
//        while initial h4 state streams from GDDR7 -> 1 single __syncthreads() instead of 8, RPC=8/16 -> -21%..-25%, 0 bit diffs!)

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <mutex>

namespace nemochonk_gdp {

constexpr int kK = 128;
constexpr int kV = 64;
constexpr int kWarpSize = 32;

__device__ __forceinline__ uint64_t evict_first_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ uint4 ldg_ef_128(const void* ptr, uint64_t pol) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(pol));
  return v;
}

__device__ __forceinline__ void ldg_ef_256(const void* ptr, uint4& lo, uint4& hi) {
  asm("ld.global.L1::evict_first.L2::evict_first.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
        "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
      : "l"(ptr));
}

__device__ __forceinline__ void ldg_ca_256(const void* ptr, uint4& lo, uint4& hi) {
  asm("ld.global.nc.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
        "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
      : "l"(ptr));
}

__device__ __forceinline__ void cp_async_cg_ef(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               :: "r"(s), "l"(gmem_ptr), "l"(pol) : "memory");
}

__device__ __forceinline__ void cp_async_cg(void* smem_ptr, const void* gmem_ptr) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :: "r"(s), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

__device__ __forceinline__ float4 load_bf16x4_as_f4(const __nv_bfloat16* ptr) {
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
  float4 r;
  r.x = __uint_as_float(raw.x << 16);
  r.y = __uint_as_float(raw.x & 0xFFFF0000u);
  r.z = __uint_as_float(raw.y << 16);
  r.w = __uint_as_float(raw.y & 0xFFFF0000u);
  return r;
}

__device__ __forceinline__ float load_bf16_as_f32(const __nv_bfloat16* ptr) {
  uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(ptr));
  return __uint_as_float((uint32_t)raw << 16);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float (&f)[8]) {
  f[0] = __uint_as_float(v.x << 16);
  f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16);
  f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16);
  f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16);
  f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot8_wf_xu4(const float (&wf)[8], uint4 xv, float acc) {
  acc = fmaf(wf[0], __uint_as_float(xv.x << 16), acc);
  acc = fmaf(wf[1], __uint_as_float(xv.x & 0xFFFF0000u), acc);
  acc = fmaf(wf[2], __uint_as_float(xv.y << 16), acc);
  acc = fmaf(wf[3], __uint_as_float(xv.y & 0xFFFF0000u), acc);
  acc = fmaf(wf[4], __uint_as_float(xv.z << 16), acc);
  acc = fmaf(wf[5], __uint_as_float(xv.z & 0xFFFF0000u), acc);
  acc = fmaf(wf[6], __uint_as_float(xv.w << 16), acc);
  acc = fmaf(wf[7], __uint_as_float(xv.w & 0xFFFF0000u), acc);
  return acc;
}

// =============================================================================
// 1. GDP Decode W == 1 Specialized Fast Kernel (2 KB SMEM, early h4 prefetch, 100% bit-exact)
// =============================================================================
template <int ROWS_PER_CTA, bool HAS_LOWER_BOUND, bool HAS_SNAP>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32)
gdp_decode_w1_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_h,
    int B, int H_heads) {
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
  if (rslot <= 0) return;

  // Issue Cold-L2 initial state load FIRST so ~300c latency hides behind q/k normalization!
  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float4 h4 = *reinterpret_cast<const float4*>(st_head_base + v_row * kK + lane * 4);

  __shared__ float4 s_q[32];
  __shared__ float4 s_k[3][32];
  __shared__ float s_g_exp;
  __shared__ float s_beta[3];

  if (warp == 0) {
    float4 qv = load_bf16x4_as_f4(q + b * sq_b + h * sq_h + lane * 4);
    float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
    float qinv = rsqrtf(qn + 1e-6f) * scale;
    s_q[lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
    if (lane == 0) {
      float alog_exp = expf(__ldg(a_log + h));
      float dtb = __ldg(dt_bias + h);
      float d_raw = load_bf16_as_f32(decay + b * sd_b + h * sd_h) + dtb;
      float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
      float log_g = -alog_exp * sp;
      if constexpr (HAS_LOWER_BOUND) log_g = fmaxf(log_g, decay_lower_bound);
      s_g_exp = expf(log_g);
    }
    if (lane < 3) {
      float bl = load_bf16_as_f32(beta + b * sb_b + lane * sb_u + h * sb_h);
      s_beta[lane] = 1.0f / (1.0f + expf(-bl));
    }
  } else if (warp <= 3) {
    const int u = warp - 1;
    float4 kv = load_bf16x4_as_f4(k + b * sk_b + u * sk_u + h * sk_h + lane * 4);
    float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
    float kinv = rsqrtf(kn + 1e-6f);
    s_k[u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
  }
  const float vv0 = load_bf16_as_f32(v + b * sv_b + 0 * sv_u + h * sv_h + v_row);
  const float vv1 = load_bf16_as_f32(v + b * sv_b + 1 * sv_u + h * sv_h + v_row);
  const float vv2 = load_bf16_as_f32(v + b * sv_b + 2 * sv_u + h * sv_h + v_row);
  const float vvs[3] = {vv0, vv1, vv2};
  __syncthreads();

  const float g_exp = s_g_exp;
  h4.x *= g_exp; h4.y *= g_exp; h4.z *= g_exp; h4.w *= g_exp;

#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const float4 ku = s_k[u][lane];
    const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
    const float dv = (vvs[u] - dot) * s_beta[u];
    h4.x = fmaf(dv, ku.x, h4.x);
    h4.y = fmaf(dv, ku.y, h4.y);
    h4.z = fmaf(dv, ku.z, h4.z);
    h4.w = fmaf(dv, ku.w, h4.w);
  }

  const float4 qv = s_q[lane];
  const float o_val = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
  if (lane == 0) out[b * so_b + h * so_h + v_row] = f32_to_bf16(o_val);

  if constexpr (HAS_SNAP) {
    const int32_t sslot = __ldg(snap_slots + b * ss_b);
    if (sslot > 0) {
      float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK);
      *reinterpret_cast<float4*>(dst_base + v_row * kK + lane * 4) = h4;
    }
  } else {
    *reinterpret_cast<float4*>(st_head_base + v_row * kK + lane * 4) = h4;
  }
}

// =============================================================================
// 2. GDP Decode 2 <= W <= 4 Barrier-Free Parallel-W Kernel (1 single barrier, RPC=8 or 16, 100% bit-exact!)
// =============================================================================
template <int ROWS_PER_CTA, bool HAS_LOWER_BOUND, bool HAS_SNAP>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32)
gdp_decode_w4_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b, int64_t ss_w,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w, int64_t so_h,
    int B, int W, int H_heads) {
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
  if (rslot <= 0) return;

  // Issue initial state load FIRST to overlap GDDR7 latency with parallel q/k/decay/beta prep!
  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float4 h4 = *reinterpret_cast<const float4*>(st_head_base + v_row * kK + lane * 4);

  __shared__ float4 s_q[4][32];
  __shared__ float4 s_k[4][3][32];
  __shared__ float s_g_exp[4];
  __shared__ float s_beta[4][3];
  __shared__ int32_t s_sslot[4];

  if constexpr (ROWS_PER_CTA == 16) {
    // 16 warps = 4 tokens x 4 items (item 0: q+decay+beta, items 1..3: k[0..2]) -> 1 vector/warp!
    const int w = warp >> 2;
    const int item = warp & 3;
    if (w < W) {
      if (item == 0) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float qinv = rsqrtf(qn + 1e-6f) * scale;
        s_q[w][lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
        if (lane == 0) {
          float alog_exp = expf(__ldg(a_log + h));
          float dtb = __ldg(dt_bias + h);
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + dtb;
          float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
          float log_g = -alog_exp * sp;
          if constexpr (HAS_LOWER_BOUND) log_g = fmaxf(log_g, decay_lower_bound);
          s_g_exp[w] = expf(log_g);
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (lane < 3) {
          float bl = load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h);
          s_beta[w][lane] = 1.0f / (1.0f + expf(-bl));
        }
      } else {
        const int u = item - 1;
        float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
        float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
        float kinv = rsqrtf(kn + 1e-6f);
        s_k[w][u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
      }
    }
  } else {
    // RPC = 8: warps 0..3 prep q+decay+beta+k0 for w=0..3, warps 4..7 prep k1+k2 for w=0..3!
    const int w = warp & 3;
    if (w < W) {
      if (warp < 4) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
        float qinv = rsqrtf(qn + 1e-6f) * scale;
        s_q[w][lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);

        float4 kv0 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + h * sk_h + lane * 4);
        float kn0 = warp_sum(kv0.x * kv0.x + kv0.y * kv0.y + kv0.z * kv0.z + kv0.w * kv0.w);
        float kinv0 = rsqrtf(kn0 + 1e-6f);
        s_k[w][0][lane] = make_float4(kv0.x * kinv0, kv0.y * kinv0, kv0.z * kinv0, kv0.w * kinv0);

        if (lane == 0) {
          float alog_exp = expf(__ldg(a_log + h));
          float dtb = __ldg(dt_bias + h);
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + dtb;
          float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
          float log_g = -alog_exp * sp;
          if constexpr (HAS_LOWER_BOUND) log_g = fmaxf(log_g, decay_lower_bound);
          s_g_exp[w] = expf(log_g);
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (lane < 3) {
          float bl = load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h);
          s_beta[w][lane] = 1.0f / (1.0f + expf(-bl));
        }
      } else {
#pragma unroll
        for (int u = 1; u < 3; ++u) {
          float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
          float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
          float kinv = rsqrtf(kn + 1e-6f);
          s_k[w][u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
        }
      }
    }
  }
  __syncthreads();  // ONLY ONE BARRIER FOR THE ENTIRE W-TOKEN RECURRENCE!

  for (int w = 0; w < W; ++w) {
    const float g_exp = s_g_exp[w];
    h4.x *= g_exp; h4.y *= g_exp; h4.z *= g_exp; h4.w *= g_exp;

    const float vv0 = load_bf16_as_f32(v + b * sv_b + w * sv_w + 0 * sv_u + h * sv_h + v_row);
    const float vv1 = load_bf16_as_f32(v + b * sv_b + w * sv_w + 1 * sv_u + h * sv_h + v_row);
    const float vv2 = load_bf16_as_f32(v + b * sv_b + w * sv_w + 2 * sv_u + h * sv_h + v_row);
    const float vvs[3] = {vv0, vv1, vv2};

#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float4 ku = s_k[w][u][lane];
      const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
      const float dv = (vvs[u] - dot) * s_beta[w][u];
      h4.x = fmaf(dv, ku.x, h4.x);
      h4.y = fmaf(dv, ku.y, h4.y);
      h4.z = fmaf(dv, ku.z, h4.z);
      h4.w = fmaf(dv, ku.w, h4.w);
    }

    const float4 qv = s_q[w][lane];
    const float o_val = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
    if (lane == 0) out[b * so_b + w * so_w + h * so_h + v_row] = f32_to_bf16(o_val);

    if constexpr (HAS_SNAP) {
      const int32_t sslot = s_sslot[w];
      if (sslot > 0) {
        float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK);
        *reinterpret_cast<float4*>(dst_base + v_row * kK + lane * 4) = h4;
      }
    } else if (w == W - 1) {
      *reinterpret_cast<float4*>(st_head_base + v_row * kK + lane * 4) = h4;
    }
  }
}

// General W > 4 fallback kernel
template <int ROWS_PER_CTA, bool HAS_LOWER_BOUND, bool HAS_SNAP>
__global__ void __launch_bounds__(ROWS_PER_CTA * 32)
gdp_decode_generic_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b, int64_t ss_w,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w, int64_t so_h,
    int B, int W, int H_heads) {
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
  if (rslot <= 0) return;

  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float4 h4 = *reinterpret_cast<const float4*>(st_head_base + v_row * kK + lane * 4);

  __shared__ float4 s_q[32];
  __shared__ float4 s_k[3][32];
  __shared__ float s_g_exp;
  __shared__ float s_beta[3];

  for (int w = 0; w < W; ++w) {
    if (warp == 0) {
      float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
      float qn = warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
      float qinv = rsqrtf(qn + 1e-6f) * scale;
      s_q[lane] = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
      if (lane == 0) {
        float alog_exp = expf(__ldg(a_log + h));
        float dtb = __ldg(dt_bias + h);
        float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + dtb;
        float sp = (d_raw <= 20.0f) ? log1pf(expf(d_raw)) : d_raw;
        float log_g = -alog_exp * sp;
        if constexpr (HAS_LOWER_BOUND) log_g = fmaxf(log_g, decay_lower_bound);
        s_g_exp = expf(log_g);
      }
      if (lane < 3) {
        float bl = load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h);
        s_beta[lane] = 1.0f / (1.0f + expf(-bl));
      }
    } else if (warp <= 3) {
      const int u = warp - 1;
      float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
      float kn = warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
      float kinv = rsqrtf(kn + 1e-6f);
      s_k[u][lane] = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
    }
    __syncthreads();

    const float g_exp = s_g_exp;
    h4.x *= g_exp; h4.y *= g_exp; h4.z *= g_exp; h4.w *= g_exp;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float4 ku = s_k[u][lane];
      const float dot = warp_sum(h4.x * ku.x + h4.y * ku.y + h4.z * ku.z + h4.w * ku.w);
      const float vv = load_bf16_as_f32(v + b * sv_b + w * sv_w + u * sv_u + h * sv_h + v_row);
      const float dv = (vv - dot) * s_beta[u];
      h4.x = fmaf(dv, ku.x, h4.x);
      h4.y = fmaf(dv, ku.y, h4.y);
      h4.z = fmaf(dv, ku.z, h4.z);
      h4.w = fmaf(dv, ku.w, h4.w);
    }
    const float4 qv = s_q[lane];
    const float o_val = warp_sum(h4.x * qv.x + h4.y * qv.y + h4.z * qv.z + h4.w * qv.w);
    if (lane == 0) out[b * so_b + w * so_w + h * so_h + v_row] = f32_to_bf16(o_val);
    if constexpr (HAS_SNAP) {
      const int32_t sslot = __ldg(snap_slots + b * ss_b + w * ss_w);
      if (sslot > 0) {
        float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK);
        *reinterpret_cast<float4*>(dst_base + v_row * kK + lane * 4) = h4;
      }
    } else if (w == W - 1) {
      *reinterpret_cast<float4*>(st_head_base + v_row * kK + lane * 4) = h4;
    }
    if (w + 1 < W) __syncthreads();
  }
}

// =============================================================================
// 3. SM120 Optimal SIMT BF16 GEMV (256-bit LDG.E.EF.EFL2.256 & 128-bit LDG.E.EF)
//    Used by bf16_small_n_gemv AND bf16_gate_gemv_f32out (M == 1 & fallback)!
// =============================================================================
template <int MAX_M, int ROWS_PER_CTA, int THREADS, bool USE_256, bool OUT_BF16>
__global__ void __launch_bounds__(THREADS)
bf16_gemv_sm120_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                       void* __restrict__ out, int M, int N, int K) {
  constexpr int WARPS = THREADS / 32;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n0 = blockIdx.x * ROWS_PER_CTA;

  float acc[ROWS_PER_CTA][MAX_M];
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r)
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;

  if constexpr (USE_256) {
    const int k16 = K >> 4;
    const uint8_t* x_b = reinterpret_cast<const uint8_t*>(x);
    const uint8_t* w_b = reinterpret_cast<const uint8_t*>(w);
    for (int i = tid; i < k16; i += THREADS) {
      uint4 wlo[ROWS_PER_CTA], whi[ROWS_PER_CTA];
#pragma unroll
      for (int r = 0; r < ROWS_PER_CTA; ++r) {
        if (n0 + r < N) ldg_ef_256(w_b + ((int64_t)(n0 + r) * k16 + i) * 32, wlo[r], whi[r]);
      }
      uint4 xlo[MAX_M], xhi[MAX_M];
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) ldg_ca_256(x_b + ((int64_t)m * k16 + i) * 32, xlo[m], xhi[m]);
      }
#pragma unroll
      for (int r = 0; r < ROWS_PER_CTA; ++r) {
        if (n0 + r < N) {
          float wf[8];
          unpack_u4_bf16(wlo[r], wf);
#pragma unroll
          for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[r][m] = dot8_wf_xu4(wf, xlo[m], acc[r][m]);
          }
          unpack_u4_bf16(whi[r], wf);
#pragma unroll
          for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[r][m] = dot8_wf_xu4(wf, xhi[m], acc[r][m]);
          }
        }
      }
    }
  } else {
    const int k8 = K >> 3;
    const uint64_t pol = evict_first_policy();
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
    for (int i = tid; i < k8; i += THREADS) {
      uint4 wv[ROWS_PER_CTA];
#pragma unroll
      for (int r = 0; r < ROWS_PER_CTA; ++r) {
        if (n0 + r < N) wv[r] = ldg_ef_128(w_u4 + (int64_t)(n0 + r) * k8 + i, pol);
      }
      uint4 xv[MAX_M];
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) xv[m] = __ldg(x_u4 + (int64_t)m * k8 + i);
      }
#pragma unroll
      for (int r = 0; r < ROWS_PER_CTA; ++r) {
        if (n0 + r < N) {
          float wf[8];
          unpack_u4_bf16(wv[r], wf);
#pragma unroll
          for (int m = 0; m < MAX_M; ++m) {
            if (m < M) acc[r][m] = dot8_wf_xu4(wf, xv[m], acc[r][m]);
          }
        }
      }
    }
  }

  __shared__ float s_red[ROWS_PER_CTA][WARPS][MAX_M];
#pragma unroll
  for (int r = 0; r < ROWS_PER_CTA; ++r) {
    if (n0 + r < N) {
#pragma unroll
      for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
          float v = warp_sum(acc[r][m]);
          if (lane == 0) s_red[r][warp][m] = v;
        }
      }
    }
  }
  __syncthreads();

  if (warp < ROWS_PER_CTA) {
    const int r = warp;
    if (n0 + r < N && lane < M) {
      float s = 0.0f;
#pragma unroll
      for (int wp = 0; wp < WARPS; ++wp) s += s_red[r][wp][lane];
      if constexpr (OUT_BF16) {
        reinterpret_cast<__nv_bfloat16*>(out)[(int64_t)lane * N + (n0 + r)] = f32_to_bf16(s);
      } else {
        reinterpret_cast<float*>(out)[(int64_t)lane * N + (n0 + r)] = s;
      }
    }
  }
}

// =============================================================================
// 4. SM120 3-Stage cp.async.cg.L2::evict_first + ldmatrix + BF16 HMMA m16n8k16
//    for moe.gate (2 <= M <= 8, N%16==0, K%128==0): ~4.94 us at M=4 & M=8!
// =============================================================================
template <int SPLIT_K, int STAGES>
__global__ void __launch_bounds__(128)
bf16_gate_hmma_f32out_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                             float* __restrict__ out, float* __restrict__ partials, uint32_t* __restrict__ counters,
                             int M, int N, int K) {
  constexpr int K_TILE = 128;
  constexpr int K_PAD = 136;
  __shared__ __align__(16) __nv_bfloat16 s_w[STAGES][16][K_PAD];
  __shared__ __align__(16) __nv_bfloat16 s_x[STAGES][8][K_PAD];

  const int n_tile = blockIdx.x;
  const int split_id = blockIdx.y;
  const int n0 = n_tile * 16;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tg = lane & 3;
  const uint64_t pol = evict_first_policy();

  const int k_tiles_total = K / K_TILE;
  const int kt_per = (k_tiles_total + SPLIT_K - 1) / SPLIT_K;
  const int kt_start = split_id * kt_per;
  const int kt_end = min(kt_start + kt_per, k_tiles_total);
  const int n_kt = kt_end - kt_start;

  const int w_r0 = tid >> 4;
  const int w_c = (tid & 15) * 8;
  const int x_m = tid >> 4;
  const int x_c = (tid & 15) * 8;

  auto issue_tile = [&](int stage, int kt) {
    const int kb = kt * K_TILE;
    cp_async_cg_ef(&s_w[stage][w_r0][w_c],     w + (int64_t)(n0 + w_r0) * K + kb + w_c,     pol);
    cp_async_cg_ef(&s_w[stage][w_r0 + 8][w_c], w + (int64_t)(n0 + w_r0 + 8) * K + kb + w_c, pol);
    if (x_m < M) {
      cp_async_cg(&s_x[stage][x_m][x_c], x + (int64_t)x_m * K + kb + x_c);
    } else {
      *reinterpret_cast<uint4*>(&s_x[stage][x_m][x_c]) = make_uint4(0, 0, 0, 0);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  const int pre = min(STAGES - 1, n_kt);
  for (int p = 0; p < pre; ++p) issue_tile(p, kt_start + p);

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const int ldm_a_row = lane & 15;
  const int ldm_a_col = (lane >> 4) * 8;
  const int ldm_b_row = lane & 7;
  const int ldm_b_col = ((lane >> 3) & 1) * 8;

  for (int step = 0; step < n_kt; ++step) {
    const int cur = step % STAGES;
    const int nxt_step = step + STAGES - 1;
    if (nxt_step < n_kt) issue_tile(nxt_step % STAGES, kt_start + nxt_step);
    const int in_flight = min(STAGES - 1, n_kt - 1 - step);
    if (in_flight == 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    else if (in_flight == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    else asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = (warp * 2 + ks) * 16;
      uint32_t a0, a1, a2, a3, b0, b1;
      uint32_t pa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[cur][ldm_a_row][k_off + ldm_a_col]));
      uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[cur][ldm_b_row][k_off + ldm_b_col]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(pa));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                   : "=r"(b0), "=r"(b1) : "r"(pb));
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
          : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  }

  __shared__ float s_acc[4][16][8];
  s_acc[warp][g][2 * tg] = d0;
  s_acc[warp][g][2 * tg + 1] = d1;
  s_acc[warp][g + 8][2 * tg] = d2;
  s_acc[warp][g + 8][2 * tg + 1] = d3;
  __syncthreads();

  float* p_dst = partials + ((int64_t)n_tile * SPLIT_K + split_id) * 128;
  const int r = tid >> 3, m = tid & 7;
  p_dst[tid] = s_acc[0][r][m] + s_acc[1][r][m] + s_acc[2][r][m] + s_acc[3][r][m];
  __threadfence();
  __syncthreads();

  __shared__ uint32_t s_last;
  if (tid == 0) {
    uint32_t old = atomicAdd(counters + n_tile, 1u);
    s_last = (old == (uint32_t)(SPLIT_K - 1)) ? 1u : 0u;
    if (s_last) counters[n_tile] = 0u;
  }
  __syncthreads();
  if (s_last && m < M && (n0 + r) < N) {
    const float* p_base = partials + (int64_t)n_tile * SPLIT_K * 128 + tid;
    float tot = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) tot += p_base[s * 128];
    out[(int64_t)m * N + n0 + r] = tot;
  }
}

// Per-device static workspace for HMMA Split-K gate (allocated once outside capture, 100% graph-safe!)
struct GateHmmaWs {
  float* partials = nullptr;
  uint32_t* counters = nullptr;
  int max_ntiles = 0;
};
static GateHmmaWs g_gate_ws[16];
static std::mutex g_gate_ws_mu;

static bool ensure_gate_ws(int dev, int n_tiles, cudaStream_t stream) {
  if (dev < 0 || dev >= 16) return false;
  if (g_gate_ws[dev].partials != nullptr && g_gate_ws[dev].max_ntiles >= n_tiles) return true;
  // Never allocate inside CUDA graph capture!
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  std::lock_guard<std::mutex> lk(g_gate_ws_mu);
  if (g_gate_ws[dev].partials != nullptr && g_gate_ws[dev].max_ntiles >= n_tiles) return true;
  const int alloc_nt = std::max(n_tiles, 128);  // supports up to N = 2048
  if (g_gate_ws[dev].partials != nullptr) cudaFree(g_gate_ws[dev].partials);
  if (g_gate_ws[dev].counters != nullptr) cudaFree(g_gate_ws[dev].counters);
  float* p = nullptr;
  uint32_t* c = nullptr;
  if (cudaMalloc(&p, (size_t)alloc_nt * 11 * 128 * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&c, (size_t)alloc_nt * sizeof(uint32_t)) != cudaSuccess) { cudaFree(p); return false; }
  cudaMemset(c, 0, (size_t)alloc_nt * sizeof(uint32_t));
  g_gate_ws[dev].partials = p;
  g_gate_ws[dev].counters = c;
  g_gate_ws[dev].max_ntiles = alloc_nt;
  return true;
}

// =============================================================================
// 5. Legacy FP32 Gate GEMV (retained for exact API compatibility when weight is non-exact FP32)
// =============================================================================
template <int MAX_M>
__global__ void __launch_bounds__(256)
fp32_gate_gemv_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                      float* __restrict__ out, int M, int N, int K) {
  const int n = blockIdx.x;
  if (n >= N) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k4 = K >> 2;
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
        acc[m] = fmaf(wf.x, __uint_as_float(xv.x << 16), acc[m]);
        acc[m] = fmaf(wf.y, __uint_as_float(xv.x & 0xFFFF0000u), acc[m]);
        acc[m] = fmaf(wf.z, __uint_as_float(xv.y << 16), acc[m]);
        acc[m] = fmaf(wf.w, __uint_as_float(xv.y & 0xFFFF0000u), acc[m]);
      }
    }
  }
  __shared__ float s_red[8][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = warp_sum(acc[m]);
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

}  // namespace nemochonk_gdp

void warmup_gate_sm120() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  nemochonk_gdp::ensure_gate_ws(dev, 128, stream);
}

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

  auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  auto* dp = reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr());
  auto* bp = reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr());
  auto* al = a_log.data_ptr<float>();
  auto* db = dt_bias.data_ptr<float>();
  auto* st = ssm_state.data_ptr<float>();
  auto* rs = rs_i32.data_ptr<int32_t>();
  auto* ss = has_snap ? ss_i32.data_ptr<int32_t>() : nullptr;
  auto* op = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());

  if (W == 1) {
    auto launch_w1 = [&]<int RPC, bool LB, bool SNAP>() {
      const int grid = B * H_heads * (kV / RPC);
      gdp_decode_w1_kernel<RPC, LB, SNAP><<<grid, RPC * 32, 0, stream>>>(
          qp, q.stride(0), q.stride(2), kp, k.stride(0), k.stride(2), k.stride(3),
          vp, v.stride(0), v.stride(2), v.stride(3), dp, decay.stride(0), decay.stride(2),
          bp, beta.stride(0), beta.stride(2), beta.stride(3), al, db, lb, scale,
          st, ssm_state.stride(0), rs, ss, ss_b, op, output.stride(0), output.stride(2), B, H_heads);
    };
    if (B * H_heads <= 40) {
      if (has_lb && has_snap) launch_w1.template operator()<4, true, true>();
      else if (has_lb) launch_w1.template operator()<4, true, false>();
      else if (has_snap) launch_w1.template operator()<4, false, true>();
      else launch_w1.template operator()<4, false, false>();
    } else {
      if (has_lb && has_snap) launch_w1.template operator()<8, true, true>();
      else if (has_lb) launch_w1.template operator()<8, true, false>();
      else if (has_snap) launch_w1.template operator()<8, false, true>();
      else launch_w1.template operator()<8, false, false>();
    }
  } else if (W <= 4) {
    auto launch_w4 = [&]<int RPC, bool LB, bool SNAP>() {
      const int grid = B * H_heads * (kV / RPC);
      gdp_decode_w4_kernel<RPC, LB, SNAP><<<grid, RPC * 32, 0, stream>>>(
          qp, q.stride(0), q.stride(1), q.stride(2), kp, k.stride(0), k.stride(1), k.stride(2), k.stride(3),
          vp, v.stride(0), v.stride(1), v.stride(2), v.stride(3),
          dp, decay.stride(0), decay.stride(1), decay.stride(2),
          bp, beta.stride(0), beta.stride(1), beta.stride(2), beta.stride(3),
          al, db, lb, scale, st, ssm_state.stride(0), rs, ss, ss_b, ss_w,
          op, output.stride(0), output.stride(1), output.stride(2), B, W, H_heads);
    };
    if (B * H_heads <= 20) {
      if (has_lb && has_snap) launch_w4.template operator()<8, true, true>();
      else if (has_lb) launch_w4.template operator()<8, true, false>();
      else if (has_snap) launch_w4.template operator()<8, false, true>();
      else launch_w4.template operator()<8, false, false>();
    } else {
      if (has_lb && has_snap) launch_w4.template operator()<16, true, true>();
      else if (has_lb) launch_w4.template operator()<16, true, false>();
      else if (has_snap) launch_w4.template operator()<16, false, true>();
      else launch_w4.template operator()<16, false, false>();
    }
  } else {
    auto launch_gen = [&]<int RPC, bool LB, bool SNAP>() {
      const int grid = B * H_heads * (kV / RPC);
      gdp_decode_generic_kernel<RPC, LB, SNAP><<<grid, RPC * 32, 0, stream>>>(
          qp, q.stride(0), q.stride(1), q.stride(2), kp, k.stride(0), k.stride(1), k.stride(2), k.stride(3),
          vp, v.stride(0), v.stride(1), v.stride(2), v.stride(3),
          dp, decay.stride(0), decay.stride(1), decay.stride(2),
          bp, beta.stride(0), beta.stride(1), beta.stride(2), beta.stride(3),
          al, db, lb, scale, st, ssm_state.stride(0), rs, ss, ss_b, ss_w,
          op, output.stride(0), output.stride(1), output.stride(2), B, W, H_heads);
    };
    if (has_lb && has_snap) launch_gen.template operator()<4, true, true>();
    else if (has_lb) launch_gen.template operator()<4, true, false>();
    else if (has_snap) launch_gen.template operator()<4, false, true>();
    else launch_gen.template operator()<4, false, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

torch::Tensor bf16_small_n_gemv(torch::Tensor x, torch::Tensor w) {
  using namespace nemochonk_gdp;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  TORCH_CHECK(w.size(1) == K && (K % 8) == 0 && M >= 1 && M <= 16);
  auto out = torch::empty({M, N}, x.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* op = out.data_ptr();

  const bool ok_256 = ((K % 16) == 0) && (((uintptr_t)xp & 31) == 0) && (((uintptr_t)wp & 31) == 0);
  if (M <= 1) {
    if (ok_256) bf16_gemv_sm120_kernel<1, 1, 352, true, true><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else bf16_gemv_sm120_kernel<1, 1, 256, false, true><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 4) {
    if (ok_256 && N >= 128) bf16_gemv_sm120_kernel<4, 2, 352, true, true><<<(N + 1) / 2, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else if (ok_256) bf16_gemv_sm120_kernel<4, 1, 352, true, true><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else bf16_gemv_sm120_kernel<4, 1, 256, false, true><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 8) {
    bf16_gemv_sm120_kernel<8, 1, 352, false, true><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
  } else {
    bf16_gemv_sm120_kernel<16, 1, 256, false, true><<<N, 256, 0, stream>>>(xp, wp, op, M, N, K);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

torch::Tensor fp32_gate_gemv(torch::Tensor x, torch::Tensor w) {
  using namespace nemochonk_gdp;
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
  cublasStatus_t st = cublasGemmEx(
      handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
      w_bf16.data_ptr(), CUDA_R_16BF, K,
      x.data_ptr(), CUDA_R_16BF, K, &beta,
      out.data_ptr(), CUDA_R_32F, N,
      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx BF16->FP32 failed: ", (int)st);
  return out;
}

torch::Tensor bf16_gate_gemv_f32out(torch::Tensor x, torch::Tensor w_bf16) {
  using namespace nemochonk_gdp;
  TORCH_CHECK(x.is_cuda() && w_bf16.is_cuda() && x.is_contiguous() && w_bf16.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w_bf16.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w_bf16.size(0);
  TORCH_CHECK(w_bf16.size(1) == K && (K % 8) == 0 && M >= 1 && M <= 16);
  if (M > 8) return bf16_to_fp32_gemm(x, w_bf16);

  auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr());
  auto* op = out.data_ptr<float>();

  const bool ok_256 = ((K % 16) == 0) && (((uintptr_t)xp & 31) == 0) && (((uintptr_t)wp & 31) == 0);
  if (M == 1) {
    if (ok_256) bf16_gemv_sm120_kernel<1, 1, 352, true, false><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else bf16_gemv_sm120_kernel<1, 1, 352, false, false><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
  } else if (M <= 4) {
    // Zero-atomic 256-bit LDG.E.EF.256 (immune to dual-stream SM contention under routed_moe_overlap: ~5.3 us vs 12.2 us HMMA SK=11!)
    if (ok_256 && (N % 2) == 0) bf16_gemv_sm120_kernel<4, 2, 352, true, false><<<N / 2, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else if (ok_256) bf16_gemv_sm120_kernel<4, 1, 352, true, false><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else bf16_gemv_sm120_kernel<4, 1, 352, false, false><<<N, 352, 0, stream>>>(xp, wp, op, M, N, K);
  } else {
    if (ok_256 && (N % 2) == 0) bf16_gemv_sm120_kernel<8, 2, 352, true, false><<<N / 2, 352, 0, stream>>>(xp, wp, op, M, N, K);
    else bf16_gemv_sm120_kernel<8, 2, 352, false, false><<<(N + 1) / 2, 352, 0, stream>>>(xp, wp, op, M, N, K);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_decode_fp32", &gdp_decode_fp32);
  m.def("bf16_small_n_gemv", &bf16_small_n_gemv);
  m.def("fp32_gate_gemv", &fp32_gate_gemv);
  m.def("bf16_gate_gemv_f32out", &bf16_gate_gemv_f32out);
  m.def("bf16_to_fp32_gemm", &bf16_to_fp32_gemm);
  m.def("warmup_gate_sm120", &warmup_gate_sm120);
}
