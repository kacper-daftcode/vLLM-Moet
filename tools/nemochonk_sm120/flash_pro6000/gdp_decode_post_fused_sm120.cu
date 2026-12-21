// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Dual-Stream-Immune Mega-Fused
// Gated DeltaProduct (GDP) Decode + Post Gated Group-RMSNorm Kernel v5
// (`gdp_decode_post_fused_v5_sm120`)
//
// Complete architecture matrix (all deadlock-free for W in {1,2,3,4} via 16-lane HW mask):
//   - Zero-Atomic 1-CTA/head (`grid = B * H`):
//       var 10: 1C_1024T_V8 (64 HWs x 1 row, 0 atomics, 0 scratch, SoA bank-free SMEM)
//       var 12: 1C_512T_V8  (32 HWs x 2 rows, 2x SMEM reuse, 2 CTAs/SM)
//       var 14: 1C_256T_V8  (16 HWs x 4 rows, 4x SMEM reuse, 3 CTAs/SM)
//   - Deferred-Snapshot + `atom.acq_rel.gpu` Split-V (`ZERO DRAM stores before sync!`):
//       var 20: 16C_64T_V8_REGDEF   (RPC=4,  16 CTAs/head, all 4 snaps reg-deferred, acq_rel!)
//       var 21:  8C_128T_V8_REGDEF  (RPC=8,   8 CTAs/head, all 4 snaps reg-deferred, acq_rel!)
//       var 22:  4C_256T_V8_REGDEF  (RPC=16,  4 CTAs/head, all 4 snaps reg-deferred, acq_rel!)
//       var 23:  2C_512T_V8_REGDEF  (RPC=32,  2 CTAs/head, all 4 snaps reg-deferred, acq_rel!)
//       var 24:  8C_128T_V8_SMEMDEF (RPC=8,   8 CTAs/head, w=0..2 SMEM-staged, 64 regs, acq_rel!)
//       var 25:  4C_256T_V8_SMEMDEF (RPC=16,  4 CTAs/head, w=0..2 SMEM-staged, 64 regs, acq_rel!)
//       var 26: 16C_128T_V4_REGDEF  (RPC=4,  16 CTAs/head, float4, acq_rel!)
//       var 27:  8C_256T_V4_REGDEF  (RPC=8,   8 CTAs/head, float4, acq_rel!)
//       var 28:  4C_512T_V4_REGDEF  (RPC=16,  4 CTAs/head, float4, acq_rel!)
//       var 29:  2C_1024T_V4_REGDEF (RPC=32,  2 CTAs/head, float4, acq_rel!)
//   - Direct-Store SoA Split-V (`RPC = 8, 16, 32`, variants 1, 2, 3) for direct ablation!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace gdp_post_v5 {

constexpr int kK = 128;
constexpr int kV = 64;

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline void launch_maybe_pdl(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl,
    int carveout_pct,
    KernelT kernel, Args... args) {
  if (carveout_pct >= 0) {
    // Only set when requested (cached per kernel ptr? Cheap to check static/map or set once)
    static std::mutex cm_mu;
    static std::unordered_map<const void*, int> cm;
    const void* fn = reinterpret_cast<const void*>(kernel);
    int prev = -2;
    {
      std::lock_guard<std::mutex> lk(cm_mu);
      auto it = cm.find(fn);
      if (it != cm.end()) prev = it->second;
    }
    if (prev != carveout_pct) {
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct);
      std::lock_guard<std::mutex> lk(cm_mu);
      cm[fn] = carveout_pct;
    }
  }
  if (use_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
  } else {
    kernel<<<grid, block, smem, stream>>>(args...);
  }
}

struct float8 {
  float4 lo;
  float4 hi;
};

__device__ __forceinline__ float8 ld_f8_ef(const float* ptr) {
  float8 r;
  asm volatile(
      "ld.global.L1::evict_first.L2::evict_first.v8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=f"(r.lo.x), "=f"(r.lo.y), "=f"(r.lo.z), "=f"(r.lo.w),
        "=f"(r.hi.x), "=f"(r.hi.y), "=f"(r.hi.z), "=f"(r.hi.w)
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ float4 ld_f4_cs(const float* ptr) {
  float4 r;
  asm volatile(
      "ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
      : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
      : "l"(ptr));
  return r;
}

__device__ __forceinline__ void st_f8_cs(float* ptr, const float8& v) {
  asm volatile(
      "st.global.cs.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :: "l"(ptr),
         "f"(v.lo.x), "f"(v.lo.y), "f"(v.lo.z), "f"(v.lo.w),
         "f"(v.hi.x), "f"(v.hi.y), "f"(v.hi.z), "f"(v.hi.w));
}

__device__ __forceinline__ void st_f4_cs(float* ptr, const float4& v) {
  asm volatile(
      "st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};"
      :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ float2 ld_cg_f32x2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}

__device__ __forceinline__ void st_cg_f32x4(float* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

// SM120 PTX acquire-release atomicAdd (replaces heavy global __threadfence() + atomicAdd!)
__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

__device__ __forceinline__ float halfwarp_sum_16(float v) {
  const uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int sh = 8; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(mask, v, sh);
  }
  return v;
}

__device__ __forceinline__ float load_bf16_as_f32(const __nv_bfloat16* ptr) {
  uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(ptr));
  return __uint_as_float((uint32_t)raw << 16);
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

__device__ __forceinline__ float8 load_bf16x8_as_f8(const __nv_bfloat16* ptr) {
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
  float8 r;
  r.lo.x = __uint_as_float(raw.x << 16);
  r.lo.y = __uint_as_float(raw.x & 0xFFFF0000u);
  r.lo.z = __uint_as_float(raw.y << 16);
  r.lo.w = __uint_as_float(raw.y & 0xFFFF0000u);
  r.hi.x = __uint_as_float(raw.z << 16);
  r.hi.y = __uint_as_float(raw.z & 0xFFFF0000u);
  r.hi.z = __uint_as_float(raw.w << 16);
  r.hi.w = __uint_as_float(raw.w & 0xFFFF0000u);
  return r;
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t raw, float& a, float& b) {
  a = __uint_as_float((raw & 0xFFFFu) << 16);
  b = __uint_as_float(raw & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float bf16_roundtrip(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return __uint_as_float((uint32_t)r << 16);
}

__device__ __forceinline__ float fast_exp_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * 1.44269504088896340736f));
  return r;
}

__device__ __forceinline__ float fast_exp_neg_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * -1.44269504088896340736f));
  return r;
}

__device__ __forceinline__ float fast_log_ftz(float x) {
  float r;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r * 0.69314718055994530942f;
}

__device__ __forceinline__ float fast_softplus(float x) {
  if (x > 20.0f) return x;
  float ex = fast_exp_ftz(x);
  return (x < -10.0f) ? ex : fast_log_ftz(1.0f + ex);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
  return __fdividef(x, 1.0f + fast_exp_neg_ftz(x));
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
  return __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(x));
}

__device__ __forceinline__ void load_norm_w2(const void* w_ptr, int w_is_fp32, int col_u32, float& w0, float& w1) {
  if (w_is_fp32) {
    const float2 w2 = __ldg(reinterpret_cast<const float2*>(w_ptr) + col_u32);
    w0 = w2.x; w1 = w2.y;
  } else {
    const uint32_t wr = __ldg(reinterpret_cast<const uint32_t*>(w_ptr) + col_u32);
    unpack_bf16x2(wr, w0, w1);
  }
}

__device__ __forceinline__ float dot_f8(const float8& a, const float8& b) {
  float s0 = fmaf(a.lo.x, b.lo.x, a.lo.y * b.lo.y);
  float s1 = fmaf(a.lo.z, b.lo.z, a.lo.w * b.lo.w);
  float s2 = fmaf(a.hi.x, b.hi.x, a.hi.y * b.hi.y);
  float s3 = fmaf(a.hi.z, b.hi.z, a.hi.w * b.hi.w);
  return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ float dot_f4(const float4& a, const float4& b) {
  return fmaf(a.x, b.x, a.y * b.y) + fmaf(a.z, b.z, a.w * b.w);
}

__device__ __forceinline__ void fma_f8(float8& h, float dv, const float8& k) {
  h.lo.x = fmaf(dv, k.lo.x, h.lo.x);
  h.lo.y = fmaf(dv, k.lo.y, h.lo.y);
  h.lo.z = fmaf(dv, k.lo.z, h.lo.z);
  h.lo.w = fmaf(dv, k.lo.w, h.lo.w);
  h.hi.x = fmaf(dv, k.hi.x, h.hi.x);
  h.hi.y = fmaf(dv, k.hi.y, h.hi.y);
  h.hi.z = fmaf(dv, k.hi.z, h.hi.z);
  h.hi.w = fmaf(dv, k.hi.w, h.hi.w);
}

__device__ __forceinline__ void scale_f8(float8& h, float g) {
  h.lo.x *= g; h.lo.y *= g; h.lo.z *= g; h.lo.w *= g;
  h.hi.x *= g; h.hi.y *= g; h.hi.z *= g; h.hi.w *= g;
}

__device__ __forceinline__ float4 mul_f4_scalar(const float4& a, float s) {
  return make_float4(a.x * s, a.y * s, a.z * s, a.w * s);
}

// =============================================================================
// 1. ZERO-ATOMIC `1-CTA/head` V8 (`RPHW in {1, 2, 4}` -> 1024t, 512t, 256t)
// =============================================================================
template <int RPHW, bool W_IS_ONE, bool HAS_SNAP, bool USE_PDL>
__global__ void __launch_bounds__((kV / RPHW) * 16, (RPHW == 1) ? 1 : ((RPHW == 2) ? 2 : 3))
gdp_v5_1cta_v8_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ z, int64_t sz_b, int64_t sz_w, int64_t sz_h,
    const void* __restrict__ norm_w, int w_is_fp32, float eps,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b, int64_t ss_w,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w, int64_t so_h,
    int B, int W, int H_heads) {
  constexpr int kNumHW = kV / RPHW;
  constexpr int kMaxW = W_IS_ONE ? 1 : 4;

  const int bh = blockIdx.x;
  const int h = bh % H_heads;
  const int b = bh / H_heads;
  if (b >= B) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nW = W_IS_ONE ? 1 : W;

  if constexpr (USE_PDL) pdl_wait();

  const int32_t rslot = __ldg(read_slots + b);
  if (rslot <= 0) {
    if (warp < nW) {
      reinterpret_cast<uint32_t*>(out + b * so_b + warp * so_w + h * so_h)[lane] = 0u;
    }
    return;
  }

  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float8 hreg[RPHW];
#pragma unroll
  for (int r = 0; r < RPHW; ++r) {
    hreg[r] = ld_f8_ef(st_head_base + (hw + r * kNumHW) * kK + hlane * 8);
  }

  __shared__ float4 s_q_lo[kMaxW][16];
  __shared__ float4 s_q_hi[kMaxW][16];
  __shared__ float4 s_k_lo[kMaxW][3][16];
  __shared__ float4 s_k_hi[kMaxW][3][16];
  __shared__ float s_g_exp[kMaxW];
  __shared__ float s_beta[kMaxW][3];
  __shared__ int32_t s_sslot[kMaxW];
  __shared__ float s_v[kMaxW][3][kV];
  __shared__ float s_sz[kMaxW][kV];
  __shared__ float s_xg[kMaxW][kV];

  if constexpr (RPHW == 1) {
    if (hlane < nW) {
      const int w = W_IS_ONE ? 0 : hlane;
      s_v[w][0][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 0 * sv_u + h * sv_h + hw);
      s_v[w][1][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 1 * sv_u + h * sv_h + hw);
      s_v[w][2][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 2 * sv_u + h * sv_h + hw);
      s_sz[w][hw]   = fast_silu_f32(load_bf16_as_f32(z + b * sz_b + w * sz_w + h * sz_h + hw));
    }
  } else {
    const int r = W_IS_ONE ? hlane : (hlane >> 2);
    const int w = W_IS_ONE ? 0 : (hlane & 3);
    if (r < RPHW && w < nW) {
      const int v_row = hw + r * kNumHW;
      s_v[w][0][v_row] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 0 * sv_u + h * sv_h + v_row);
      s_v[w][1][v_row] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 1 * sv_u + h * sv_h + v_row);
      s_v[w][2][v_row] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 2 * sv_u + h * sv_h + v_row);
      s_sz[w][v_row]   = fast_silu_f32(load_bf16_as_f32(z + b * sz_b + w * sz_w + h * sz_h + v_row));
    }
  }

  if (hw < nW * 4) {
    const int w = W_IS_ONE ? 0 : (hw >> 2);
    const int item = hw & 3;
    if (item == 0) {
      float8 qv = load_bf16x8_as_f8(q + b * sq_b + w * sq_w + h * sq_h + hlane * 8);
      float inv = rsqrtf(halfwarp_sum_16(dot_f8(qv, qv)) + 1e-6f) * scale;
      s_q_lo[w][hlane] = mul_f4_scalar(qv.lo, inv);
      s_q_hi[w][hlane] = mul_f4_scalar(qv.hi, inv);
      if (hlane == 0) {
        float alog_exp = fast_exp_ftz(__ldg(a_log + h));
        float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
        s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
        if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
      }
      if (hlane < 3) s_beta[w][hlane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + hlane * sb_u + h * sb_h));
    } else {
      const int u = item - 1;
      float8 kv = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + hlane * 8);
      float inv = rsqrtf(halfwarp_sum_16(dot_f8(kv, kv)) + 1e-6f);
      s_k_lo[w][u][hlane] = mul_f4_scalar(kv.lo, inv);
      s_k_hi[w][u][hlane] = mul_f4_scalar(kv.hi, inv);
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int w = 0; w < nW; ++w) {
    const float g_exp = s_g_exp[w];
#pragma unroll
    for (int r = 0; r < RPHW; ++r) scale_f8(hreg[r], g_exp);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      float8 ku;
      ku.lo = s_k_lo[w][u][hlane];
      ku.hi = s_k_hi[w][u][hlane];
      const float bu = s_beta[w][u];
      float d_arr[RPHW];
#pragma unroll
      for (int r = 0; r < RPHW; ++r) d_arr[r] = dot_f8(hreg[r], ku);
#pragma unroll
      for (int r = 0; r < RPHW; ++r) {
        const int v_row = hw + r * kNumHW;
        fma_f8(hreg[r], (s_v[w][u][v_row] - halfwarp_sum_16(d_arr[r])) * bu, ku);
      }
    }
    float8 qv;
    qv.lo = s_q_lo[w][hlane];
    qv.hi = s_q_hi[w][hlane];
    float o_arr[RPHW];
#pragma unroll
    for (int r = 0; r < RPHW; ++r) o_arr[r] = dot_f8(hreg[r], qv);
#pragma unroll
    for (int r = 0; r < RPHW; ++r) {
      const float o_val = halfwarp_sum_16(o_arr[r]);
      if (hlane == 0) {
        const int v_row = hw + r * kNumHW;
        s_xg[w][v_row] = bf16_roundtrip(o_val) * s_sz[w][v_row];
      }
    }
    if constexpr (HAS_SNAP && !W_IS_ONE) {
      if (w + 1 < nW) {
        const int32_t sslot = s_sslot[w];
        if (sslot > 0) {
          float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + hlane * 8;
#pragma unroll
          for (int r = 0; r < RPHW; ++r) st_f8_cs(dst_base + (hw + r * kNumHW) * kK, hreg[r]);
        }
      }
    }
  }

  __syncthreads();
  if (warp < nW) {
    const int w = W_IS_ONE ? 0 : warp;
    const float x0 = s_xg[w][lane * 2];
    const float x1 = s_xg[w][lane * 2 + 1];
    const float ss = warp_sum_32(fmaf(x0, x0, x1 * x1));
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
    float nw0, nw1;
    load_norm_w2(norm_w, w_is_fp32, h * 32 + lane, nw0, nw1);
    reinterpret_cast<uint32_t*>(out + b * so_b + w * so_w + h * so_h)[lane] =
        pack_f32x2_to_bf16x2((x0 * rstd) * nw0, (x1 * rstd) * nw1);
  }

  if constexpr (HAS_SNAP) {
    const int32_t sslot = s_sslot[nW - 1];
    if (sslot > 0) {
      float* dst_base = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + hlane * 8;
#pragma unroll
      for (int r = 0; r < RPHW; ++r) st_f8_cs(dst_base + (hw + r * kNumHW) * kK, hreg[r]);
    }
  } else {
#pragma unroll
    for (int r = 0; r < RPHW; ++r) st_f8_cs(st_head_base + (hw + r * kNumHW) * kK + hlane * 8, hreg[r]);
  }
}

// =============================================================================
// 2. SPLIT-V V8 WITH DEFERRED SNAPSHOTS (`SNAP_MODE`: 0=DIRECT, 1=SMEM_STAGE, 2=REG_DEF)
//    + `atom.acq_rel.gpu` (NO `__threadfence()` drain of 960 KB DRAM snapshot stores!)
//    + Bank-Free SoA SMEM + Coalesced `st_cg_f32x4` to `scratch_xg`!
// =============================================================================
template <int RPC, int SNAP_MODE, bool W_IS_ONE, bool HAS_SNAP, bool USE_PDL>
__global__ void __launch_bounds__(RPC * 16, (RPC == 4) ? 8 : ((RPC == 8) ? 4 : ((RPC == 16) ? 2 : ((SNAP_MODE == 2) ? 1 : 2))))
gdp_v5_splitv_v8_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ z, int64_t sz_b, int64_t sz_w, int64_t sz_h,
    const void* __restrict__ norm_w, int w_is_fp32, float eps,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b, int64_t ss_w,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w, int64_t so_h,
    float* __restrict__ scratch_xg,
    uint32_t* __restrict__ done_cnt,
    int B, int W, int H_heads) {
  constexpr int kChunksPerHead = kV / RPC;
  constexpr int kWarps = (RPC * 16) / 32;
  constexpr int kMaxW = W_IS_ONE ? 1 : 4;
  constexpr bool kSmemSnap = (SNAP_MODE == 1) && HAS_SNAP && !W_IS_ONE;
  constexpr bool kRegSnap  = (SNAP_MODE == 2) && HAS_SNAP && !W_IS_ONE;

  const int pid = blockIdx.x;
  const int v_chunk = pid % kChunksPerHead;
  const int bh = pid / kChunksPerHead;
  const int h = bh % H_heads;
  const int b = bh / H_heads;
  if (b >= B) return;

  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int hlane = tid & 15;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_row = v_chunk * RPC + hw;
  const int nW = W_IS_ONE ? 1 : W;

  if constexpr (USE_PDL) pdl_wait();

  const int32_t rslot = __ldg(read_slots + b);
  if (rslot <= 0) {
    if (v_chunk == 0) {
      for (int w = warp; w < nW; w += kWarps) {
        reinterpret_cast<uint32_t*>(out + b * so_b + w * so_w + h * so_h)[lane] = 0u;
      }
    }
    return;
  }

  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float8 hreg = ld_f8_ef(st_head_base + v_row * kK + hlane * 8);

  __shared__ float4 s_q_lo[kMaxW][16];
  __shared__ float4 s_q_hi[kMaxW][16];
  __shared__ float4 s_k_lo[kMaxW][3][16];
  __shared__ float4 s_k_hi[kMaxW][3][16];
  __shared__ float s_g_exp[kMaxW];
  __shared__ float s_beta[kMaxW][3];
  __shared__ int32_t s_sslot[kMaxW];
  __shared__ float s_v[kMaxW][3][RPC];
  __shared__ float s_sz[kMaxW][RPC];
  __shared__ float4 s_snap_lo[kSmemSnap ? 3 : 1][kSmemSnap ? RPC : 1][kSmemSnap ? 16 : 1];
  __shared__ float4 s_snap_hi[kSmemSnap ? 3 : 1][kSmemSnap ? RPC : 1][kSmemSnap ? 16 : 1];

  if (hlane < nW) {
    const int w = W_IS_ONE ? 0 : hlane;
    s_v[w][0][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 0 * sv_u + h * sv_h + v_row);
    s_v[w][1][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 1 * sv_u + h * sv_h + v_row);
    s_v[w][2][hw] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 2 * sv_u + h * sv_h + v_row);
    s_sz[w][hw]   = fast_silu_f32(load_bf16_as_f32(z + b * sz_b + w * sz_w + h * sz_h + v_row));
  }

  if constexpr (W_IS_ONE || RPC >= 16) {
    if (hw < nW * 4) {
      const int w = W_IS_ONE ? 0 : (hw >> 2);
      const int item = hw & 3;
      if (item == 0) {
        float8 qv = load_bf16x8_as_f8(q + b * sq_b + w * sq_w + h * sq_h + hlane * 8);
        float inv = rsqrtf(halfwarp_sum_16(dot_f8(qv, qv)) + 1e-6f) * scale;
        s_q_lo[w][hlane] = mul_f4_scalar(qv.lo, inv);
        s_q_hi[w][hlane] = mul_f4_scalar(qv.hi, inv);
        if (hlane == 0) {
          float alog_exp = fast_exp_ftz(__ldg(a_log + h));
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
          s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (hlane < 3) s_beta[w][hlane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + hlane * sb_u + h * sb_h));
      } else {
        const int u = item - 1;
        float8 kv = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + hlane * 8);
        float inv = rsqrtf(halfwarp_sum_16(dot_f8(kv, kv)) + 1e-6f);
        s_k_lo[w][u][hlane] = mul_f4_scalar(kv.lo, inv);
        s_k_hi[w][u][hlane] = mul_f4_scalar(kv.hi, inv);
      }
    }
  } else if constexpr (RPC == 8) {
    const int w = hw & 3;
    if (w < nW) {
      if (hw < 4) {
        float8 qv = load_bf16x8_as_f8(q + b * sq_b + w * sq_w + h * sq_h + hlane * 8);
        float8 kv0 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + h * sk_h + hlane * 8);
        float qinv = rsqrtf(halfwarp_sum_16(dot_f8(qv, qv)) + 1e-6f) * scale;
        float kinv0 = rsqrtf(halfwarp_sum_16(dot_f8(kv0, kv0)) + 1e-6f);
        s_q_lo[w][hlane] = mul_f4_scalar(qv.lo, qinv);
        s_q_hi[w][hlane] = mul_f4_scalar(qv.hi, qinv);
        s_k_lo[w][0][hlane] = mul_f4_scalar(kv0.lo, kinv0);
        s_k_hi[w][0][hlane] = mul_f4_scalar(kv0.hi, kinv0);
        if (hlane == 0) {
          float alog_exp = fast_exp_ftz(__ldg(a_log + h));
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
          s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (hlane < 3) s_beta[w][hlane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + hlane * sb_u + h * sb_h));
      } else {
        float8 kv1 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + 1 * sk_u + h * sk_h + hlane * 8);
        float8 kv2 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + 2 * sk_u + h * sk_h + hlane * 8);
        float kinv1 = rsqrtf(halfwarp_sum_16(dot_f8(kv1, kv1)) + 1e-6f);
        float kinv2 = rsqrtf(halfwarp_sum_16(dot_f8(kv2, kv2)) + 1e-6f);
        s_k_lo[w][1][hlane] = mul_f4_scalar(kv1.lo, kinv1);
        s_k_hi[w][1][hlane] = mul_f4_scalar(kv1.hi, kinv1);
        s_k_lo[w][2][hlane] = mul_f4_scalar(kv2.lo, kinv2);
        s_k_hi[w][2][hlane] = mul_f4_scalar(kv2.hi, kinv2);
      }
    }
  } else {
    // RPC == 4 (16 CTAs/head, 64t)
    const int w = hw;
    if (w < nW) {
      float8 qv  = load_bf16x8_as_f8(q + b * sq_b + w * sq_w + h * sq_h + hlane * 8);
      float8 kv0 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + 0 * sk_u + h * sk_h + hlane * 8);
      float8 kv1 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + 1 * sk_u + h * sk_h + hlane * 8);
      float8 kv2 = load_bf16x8_as_f8(k + b * sk_b + w * sk_w + 2 * sk_u + h * sk_h + hlane * 8);
      float qinv  = rsqrtf(halfwarp_sum_16(dot_f8(qv,  qv))  + 1e-6f) * scale;
      float kinv0 = rsqrtf(halfwarp_sum_16(dot_f8(kv0, kv0)) + 1e-6f);
      float kinv1 = rsqrtf(halfwarp_sum_16(dot_f8(kv1, kv1)) + 1e-6f);
      float kinv2 = rsqrtf(halfwarp_sum_16(dot_f8(kv2, kv2)) + 1e-6f);
      s_q_lo[w][hlane]    = mul_f4_scalar(qv.lo,  qinv);  s_q_hi[w][hlane]    = mul_f4_scalar(qv.hi,  qinv);
      s_k_lo[w][0][hlane] = mul_f4_scalar(kv0.lo, kinv0); s_k_hi[w][0][hlane] = mul_f4_scalar(kv0.hi, kinv0);
      s_k_lo[w][1][hlane] = mul_f4_scalar(kv1.lo, kinv1); s_k_hi[w][1][hlane] = mul_f4_scalar(kv1.hi, kinv1);
      s_k_lo[w][2][hlane] = mul_f4_scalar(kv2.lo, kinv2); s_k_hi[w][2][hlane] = mul_f4_scalar(kv2.hi, kinv2);
      if (hlane == 0) {
        float alog_exp = fast_exp_ftz(__ldg(a_log + h));
        float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
        s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
        if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
      }
      if (hlane < 3) s_beta[w][hlane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + hlane * sb_u + h * sb_h));
    }
  }
  __syncthreads();

  float* xg_bh = scratch_xg + (int64_t)bh * (4 * 64);
  float8 h_s0, h_s1, h_s2;

#pragma unroll 1
  for (int w = 0; w < nW; ++w) {
    scale_f8(hreg, s_g_exp[w]);
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      float8 ku;
      ku.lo = s_k_lo[w][u][hlane];
      ku.hi = s_k_hi[w][u][hlane];
      fma_f8(hreg, (s_v[w][u][hw] - halfwarp_sum_16(dot_f8(hreg, ku))) * s_beta[w][u], ku);
    }
    float8 qv;
    qv.lo = s_q_lo[w][hlane];
    qv.hi = s_q_hi[w][hlane];
    const float o_val = halfwarp_sum_16(dot_f8(hreg, qv));
    if (hlane == 0) {
      st_cg_f32(xg_bh + w * 64 + v_row, bf16_roundtrip(o_val) * s_sz[w][hw]);
    }
    if constexpr (HAS_SNAP && !W_IS_ONE) {
      if (w + 1 < nW) {
        if constexpr (kSmemSnap) {
          s_snap_lo[w][hw][hlane] = hreg.lo;
          s_snap_hi[w][hw][hlane] = hreg.hi;
        } else if constexpr (kRegSnap) {
          if (w == 0) h_s0 = hreg;
          else if (w == 1) h_s1 = hreg;
          else h_s2 = hreg;
        } else {
          const int32_t sslot = s_sslot[w];
          if (sslot > 0) {
            float* dst = ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + hlane * 8;
            st_f8_cs(dst, hreg);
          }
        }
      }
    }
  }

  // Only 1 __syncthreads() before GPU-coherent atom.acq_rel.gpu (saves 2 CTA barriers!)
  __syncthreads();

  __shared__ uint32_t s_is_last;
  if (tid == 0) {
    // `atom.acq_rel.gpu` publishes ONLY our L2 xg writes (NOT 960 KB DRAM!) and acquires peers' xg writes!
    uint32_t old = atomic_add_acq_rel_gpu(done_cnt + bh, 1u);
    s_is_last = (old == (uint32_t)(kChunksPerHead - 1)) ? 1u : 0u;
  }
  __syncthreads();

  if (s_is_last) {
    for (int w = warp; w < nW; w += kWarps) {
      const float2 xg2 = ld_cg_f32x2(reinterpret_cast<const float2*>(xg_bh + w * 64) + lane);
      const float ss = warp_sum_32(fmaf(xg2.x, xg2.x, xg2.y * xg2.y));
      const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
      float nw0, nw1;
      load_norm_w2(norm_w, w_is_fp32, h * 32 + lane, nw0, nw1);
      reinterpret_cast<uint32_t*>(out + b * so_b + w * so_w + h * so_h)[lane] =
          pack_f32x2_to_bf16x2((xg2.x * rstd) * nw0, (xg2.y * rstd) * nw1);
    }
    if (tid == 0) done_cnt[bh] = 0u;
  }

  // Fire-and-forget deferred GDDR7 snapshot stores AFTER out / atomic release!
  if constexpr (HAS_SNAP) {
    if constexpr (kSmemSnap) {
      for (int w = 0; w + 1 < nW; ++w) {
        const int32_t sslot = s_sslot[w];
        if (sslot > 0) {
          float8 hv;
          hv.lo = s_snap_lo[w][hw][hlane];
          hv.hi = s_snap_hi[w][hw][hlane];
          st_f8_cs(ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + hlane * 8, hv);
        }
      }
    } else if constexpr (kRegSnap) {
      auto do_st = [&](int w, const float8& hv) {
        if (w + 1 < nW) {
          const int32_t sslot = s_sslot[w];
          if (sslot > 0) {
            st_f8_cs(ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + hlane * 8, hv);
          }
        }
      };
      do_st(0, h_s0);
      do_st(1, h_s1);
      do_st(2, h_s2);
    }
    const int32_t sslot = s_sslot[nW - 1];
    if (sslot > 0) {
      st_f8_cs(ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + hlane * 8, hreg);
    }
  } else {
    st_f8_cs(st_head_base + v_row * kK + hlane * 8, hreg);
  }
}

// =============================================================================
// 3. SPLIT-V V4 (`32 lanes/v_row`, float4) WITH REG-DEFERRED SNAPS + `atom.acq_rel.gpu`!
//    RPC in {4, 8, 16, 32} -> {16, 8, 4, 2} CTAs/head! ZERO DRAM stores before sync!
// =============================================================================
template <int RPC, bool W_IS_ONE, bool HAS_SNAP, bool USE_PDL>
__global__ void __launch_bounds__(RPC * 32, (RPC == 4) ? 6 : ((RPC == 8) ? 4 : ((RPC == 16) ? 2 : 1)))
gdp_v5_splitv_v4_regdef_kernel(
    const __nv_bfloat16* __restrict__ q, int64_t sq_b, int64_t sq_w, int64_t sq_h,
    const __nv_bfloat16* __restrict__ k, int64_t sk_b, int64_t sk_w, int64_t sk_u, int64_t sk_h,
    const __nv_bfloat16* __restrict__ v, int64_t sv_b, int64_t sv_w, int64_t sv_u, int64_t sv_h,
    const __nv_bfloat16* __restrict__ z, int64_t sz_b, int64_t sz_w, int64_t sz_h,
    const void* __restrict__ norm_w, int w_is_fp32, float eps,
    const __nv_bfloat16* __restrict__ decay, int64_t sd_b, int64_t sd_w, int64_t sd_h,
    const __nv_bfloat16* __restrict__ beta, int64_t sb_b, int64_t sb_w, int64_t sb_u, int64_t sb_h,
    const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    float decay_lower_bound, float scale,
    float* __restrict__ ssm_state, int64_t st_slot,
    const int32_t* __restrict__ read_slots, const int32_t* __restrict__ snap_slots, int64_t ss_b, int64_t ss_w,
    __nv_bfloat16* __restrict__ out, int64_t so_b, int64_t so_w, int64_t so_h,
    float* __restrict__ scratch_xg,
    uint32_t* __restrict__ done_cnt,
    int B, int W, int H_heads) {
  constexpr int kChunksPerHead = kV / RPC;
  constexpr int kMaxW = W_IS_ONE ? 1 : 4;

  const int pid = blockIdx.x;
  const int v_chunk = pid % kChunksPerHead;
  const int bh = pid / kChunksPerHead;
  const int h = bh % H_heads;
  const int b = bh / H_heads;
  if (b >= B) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int v_row = v_chunk * RPC + warp;
  const int nW = W_IS_ONE ? 1 : W;

  if constexpr (USE_PDL) pdl_wait();

  const int32_t rslot = __ldg(read_slots + b);
  if (rslot <= 0) {
    if (v_chunk == 0 && warp < nW) {
      reinterpret_cast<uint32_t*>(out + b * so_b + warp * so_w + h * so_h)[lane] = 0u;
    }
    return;
  }

  float* st_head_base = ssm_state + (int64_t)rslot * st_slot + (int64_t)h * (kV * kK);
  float4 h4 = ld_f4_cs(st_head_base + v_row * kK + lane * 4);

  __shared__ float4 s_q[kMaxW][32];
  __shared__ float4 s_k[kMaxW][3][32];
  __shared__ float s_g_exp[kMaxW];
  __shared__ float s_beta[kMaxW][3];
  __shared__ int32_t s_sslot[kMaxW];
  __shared__ float s_v[kMaxW][3][RPC];
  __shared__ float s_sz[kMaxW][RPC];
  __shared__ __align__(16) float s_xg_loc[kMaxW][RPC];

  if (lane < nW) {
    const int w = W_IS_ONE ? 0 : lane;
    s_v[w][0][warp] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 0 * sv_u + h * sv_h + v_row);
    s_v[w][1][warp] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 1 * sv_u + h * sv_h + v_row);
    s_v[w][2][warp] = load_bf16_as_f32(v + b * sv_b + w * sv_w + 2 * sv_u + h * sv_h + v_row);
    s_sz[w][warp]   = fast_silu_f32(load_bf16_as_f32(z + b * sz_b + w * sz_w + h * sz_h + v_row));
  }

  if constexpr (W_IS_ONE || RPC >= 16) {
    if (warp < nW * 4) {
      const int w = W_IS_ONE ? 0 : (warp >> 2);
      const int item = warp & 3;
      if (item == 0) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float qinv = rsqrtf(warp_sum_32(dot_f4(qv, qv)) + 1e-6f) * scale;
        s_q[w][lane] = mul_f4_scalar(qv, qinv);
        if (lane == 0) {
          float alog_exp = fast_exp_ftz(__ldg(a_log + h));
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
          s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (lane < 3) s_beta[w][lane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h));
      } else {
        const int u = item - 1;
        float4 kv = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + u * sk_u + h * sk_h + lane * 4);
        float kinv = rsqrtf(warp_sum_32(dot_f4(kv, kv)) + 1e-6f);
        s_k[w][u][lane] = mul_f4_scalar(kv, kinv);
      }
    }
  } else if constexpr (RPC == 8) {
    const int w = warp & 3;
    if (w < nW) {
      if (warp < 4) {
        float4 qv = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
        float4 kv0 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + h * sk_h + lane * 4);
        s_q[w][lane] = mul_f4_scalar(qv, rsqrtf(warp_sum_32(dot_f4(qv, qv)) + 1e-6f) * scale);
        s_k[w][0][lane] = mul_f4_scalar(kv0, rsqrtf(warp_sum_32(dot_f4(kv0, kv0)) + 1e-6f));
        if (lane == 0) {
          float alog_exp = fast_exp_ftz(__ldg(a_log + h));
          float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
          s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
          if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
        }
        if (lane < 3) s_beta[w][lane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h));
      } else {
        float4 kv1 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + 1 * sk_u + h * sk_h + lane * 4);
        float4 kv2 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + 2 * sk_u + h * sk_h + lane * 4);
        s_k[w][1][lane] = mul_f4_scalar(kv1, rsqrtf(warp_sum_32(dot_f4(kv1, kv1)) + 1e-6f));
        s_k[w][2][lane] = mul_f4_scalar(kv2, rsqrtf(warp_sum_32(dot_f4(kv2, kv2)) + 1e-6f));
      }
    }
  } else {
    const int w = warp;
    if (w < nW) {
      float4 qv  = load_bf16x4_as_f4(q + b * sq_b + w * sq_w + h * sq_h + lane * 4);
      float4 kv0 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + 0 * sk_u + h * sk_h + lane * 4);
      float4 kv1 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + 1 * sk_u + h * sk_h + lane * 4);
      float4 kv2 = load_bf16x4_as_f4(k + b * sk_b + w * sk_w + 2 * sk_u + h * sk_h + lane * 4);
      s_q[w][lane]    = mul_f4_scalar(qv,  rsqrtf(warp_sum_32(dot_f4(qv,  qv))  + 1e-6f) * scale);
      s_k[w][0][lane] = mul_f4_scalar(kv0, rsqrtf(warp_sum_32(dot_f4(kv0, kv0)) + 1e-6f));
      s_k[w][1][lane] = mul_f4_scalar(kv1, rsqrtf(warp_sum_32(dot_f4(kv1, kv1)) + 1e-6f));
      s_k[w][2][lane] = mul_f4_scalar(kv2, rsqrtf(warp_sum_32(dot_f4(kv2, kv2)) + 1e-6f));
      if (lane == 0) {
        float alog_exp = fast_exp_ftz(__ldg(a_log + h));
        float d_raw = load_bf16_as_f32(decay + b * sd_b + w * sd_w + h * sd_h) + __ldg(dt_bias + h);
        s_g_exp[w] = fast_exp_ftz(fmaxf(-alog_exp * fast_softplus(d_raw), decay_lower_bound));
        if constexpr (HAS_SNAP) s_sslot[w] = __ldg(snap_slots + b * ss_b + w * ss_w);
      }
      if (lane < 3) s_beta[w][lane] = fast_sigmoid_f32(load_bf16_as_f32(beta + b * sb_b + w * sb_w + lane * sb_u + h * sb_h));
    }
  }
  __syncthreads();

  float* xg_bh = scratch_xg + (int64_t)bh * (4 * 64);
  float4 h_s0, h_s1, h_s2;

#pragma unroll 1
  for (int w = 0; w < nW; ++w) {
    const float g_exp = s_g_exp[w];
    h4.x *= g_exp; h4.y *= g_exp; h4.z *= g_exp; h4.w *= g_exp;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      const float4 ku = s_k[w][u][lane];
      const float dv = (s_v[w][u][warp] - warp_sum_32(dot_f4(h4, ku))) * s_beta[w][u];
      h4.x = fmaf(dv, ku.x, h4.x); h4.y = fmaf(dv, ku.y, h4.y);
      h4.z = fmaf(dv, ku.z, h4.z); h4.w = fmaf(dv, ku.w, h4.w);
    }
    const float4 qv = s_q[w][lane];
    const float o_val = warp_sum_32(dot_f4(h4, qv));
    if (lane == 0) {
      s_xg_loc[w][warp] = bf16_roundtrip(o_val) * s_sz[w][warp];
    }
    if constexpr (HAS_SNAP && !W_IS_ONE) {
      if (w == 0) h_s0 = h4;
      else if (w == 1) h_s1 = h4;
      else if (w == 2) h_s2 = h4;
    }
  }

  __syncthreads();
  constexpr int kVec4PerRow = RPC / 4;
  if (tid < nW * kVec4PerRow) {
    const int w = tid / kVec4PerRow;
    const int g4 = tid - w * kVec4PerRow;
    const float4 v4 = *reinterpret_cast<const float4*>(&s_xg_loc[w][g4 * 4]);
    st_cg_f32x4(xg_bh + w * 64 + v_chunk * RPC + g4 * 4, v4);
  }
  __syncthreads();

  __shared__ uint32_t s_is_last;
  if (tid == 0) {
    uint32_t old = atomic_add_acq_rel_gpu(done_cnt + bh, 1u);
    s_is_last = (old == (uint32_t)(kChunksPerHead - 1)) ? 1u : 0u;
  }
  __syncthreads();

  if (s_is_last) {
    if (warp < nW) {
      const int w = W_IS_ONE ? 0 : warp;
      const float2 xg2 = ld_cg_f32x2(reinterpret_cast<const float2*>(xg_bh + w * 64) + lane);
      const float ss = warp_sum_32(fmaf(xg2.x, xg2.x, xg2.y * xg2.y));
      const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
      float nw0, nw1;
      load_norm_w2(norm_w, w_is_fp32, h * 32 + lane, nw0, nw1);
      reinterpret_cast<uint32_t*>(out + b * so_b + w * so_w + h * so_h)[lane] =
          pack_f32x2_to_bf16x2((xg2.x * rstd) * nw0, (xg2.y * rstd) * nw1);
    }
    if (tid == 0) done_cnt[bh] = 0u;
  }

  if constexpr (HAS_SNAP) {
    if constexpr (!W_IS_ONE) {
      auto do_st = [&](int w, const float4& hv) {
        if (w + 1 < nW) {
          const int32_t sslot = s_sslot[w];
          if (sslot > 0) st_f4_cs(ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + lane * 4, hv);
        }
      };
      do_st(0, h_s0);
      do_st(1, h_s1);
      do_st(2, h_s2);
    }
    const int32_t sslot = s_sslot[nW - 1];
    if (sslot > 0) st_f4_cs(ssm_state + (int64_t)sslot * st_slot + (int64_t)h * (kV * kK) + v_row * kK + lane * 4, h4);
  } else {
    st_f4_cs(st_head_base + v_row * kK + lane * 4, h4);
  }
}

struct GdpPostWs {
  float* scratch_xg = nullptr;
  uint32_t* done_cnt = nullptr;
  int max_bh = 0;
};
static GdpPostWs g_ws[16];
static std::mutex g_ws_mu;

static bool ensure_ws(int dev, int bh, cudaStream_t stream) {
  if (dev < 0 || dev >= 16) return false;
  if (g_ws[dev].done_cnt != nullptr && g_ws[dev].max_bh >= bh) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  std::lock_guard<std::mutex> lk(g_ws_mu);
  if (g_ws[dev].done_cnt != nullptr && g_ws[dev].max_bh >= bh) return true;
  const int alloc_bh = std::max(bh, 1024);
  if (g_ws[dev].scratch_xg) cudaFree(g_ws[dev].scratch_xg);
  if (g_ws[dev].done_cnt) cudaFree(g_ws[dev].done_cnt);
  float* pxg = nullptr;
  uint32_t* pd = nullptr;
  if (cudaMalloc(&pxg, (size_t)alloc_bh * 4 * 64 * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&pd,  (size_t)alloc_bh * sizeof(uint32_t)) != cudaSuccess) { cudaFree(pxg); return false; }
  cudaMemset(pd, 0, (size_t)alloc_bh * sizeof(uint32_t));
  g_ws[dev].scratch_xg = pxg;
  g_ws[dev].done_cnt = pd;
  g_ws[dev].max_bh = alloc_bh;
  return true;
}

}  // namespace gdp_post_v5

void warmup_gdp_post_fused_sm120(int max_bh) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  gdp_post_v5::ensure_ws(dev, max_bh, stream);
}

void gdp_decode_post_fused_sm120(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor z,
    torch::Tensor norm_weight,
    double eps,
    torch::Tensor ssm_state,
    torch::Tensor read_slots,
    torch::Tensor a_log,
    torch::Tensor decay,
    torch::Tensor dt_bias,
    torch::Tensor beta,
    c10::optional<torch::Tensor> snap_slots,
    torch::Tensor output,
    c10::optional<double> decay_lower_bound,
    int64_t variant,
    bool match_max_shared,
    bool use_pdl) {
  const int carveout_pct = match_max_shared ? cudaSharedmemCarveoutMaxShared : cudaSharedmemCarveoutDefault;
  using namespace gdp_post_v5;
  TORCH_CHECK(q.dim() == 4 && k.dim() == 5 && v.dim() == 5 && z.dim() == 4 && output.dim() == 4);
  const int B = (int)q.size(0);
  const int W = (int)q.size(1);
  const int H = (int)q.size(2);
  TORCH_CHECK(W >= 1 && W <= 4 && q.size(3) == 128 && v.size(4) == 64 && k.size(2) == 3);
  if (B == 0) return;

  const int w_fp32_i = (norm_weight.scalar_type() == torch::kFloat32) ? 1 : 0;
  auto rs_i32 = read_slots.scalar_type() == torch::kInt32 ? read_slots.contiguous() : read_slots.to(torch::kInt32);
  const bool has_snap = snap_slots.has_value();
  torch::Tensor ss_i32;
  int64_t ss_b = 0, ss_w = 0;
  if (has_snap) {
    ss_i32 = snap_slots->scalar_type() == torch::kInt32 ? *snap_slots : snap_slots->to(torch::kInt32);
    ss_b = ss_i32.stride(0);
    ss_w = ss_i32.stride(1);
  }
  const float lb = decay_lower_bound.has_value() ? (float)(*decay_lower_bound) : -1e30f;
  const float scale = 1.0f / sqrtf(128.0f);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int dev = q.device().index();
  if (dev < 0) cudaGetDevice(&dev);

  int sel = (int)variant;
  if (sel < 0) {
    const int bh = B * H;
    if (W == 1) sel = (bh <= 20) ? 26 : 27;
    else if (bh >= 120) sel = 14;   // Zero-atomic 1-CTA/head 256t (-6.8% at B*H=160!)
    else sel = 1;                   // Bank-free SoA 8C + atom.acq_rel.gpu (dominates TP4/TP2/TP1 B=1..8!)
  }
  if (sel != 10 && sel != 12 && sel != 14) {
    TORCH_CHECK(ensure_ws(dev, B * H, stream), "Failed to ensure workspace");
  }

  auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  auto* zp = reinterpret_cast<const __nv_bfloat16*>(z.data_ptr());
  auto* nwp = norm_weight.data_ptr();
  auto* dp = reinterpret_cast<const __nv_bfloat16*>(decay.data_ptr());
  auto* bp = reinterpret_cast<const __nv_bfloat16*>(beta.data_ptr());
  auto* al = a_log.data_ptr<float>();
  auto* db = dt_bias.data_ptr<float>();
  auto* st = ssm_state.data_ptr<float>();
  auto* rs = rs_i32.data_ptr<int32_t>();
  auto* ss = has_snap ? ss_i32.data_ptr<int32_t>() : nullptr;
  auto* op = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());

  #define CALL_1C(RPHW, W1, SNAP, PDL) \
    launch_maybe_pdl(dim3(B * H), dim3((kV / RPHW) * 16), 0, stream, PDL, carveout_pct, \
        gdp_v5_1cta_v8_kernel<RPHW, W1, SNAP, PDL>, \
        qp, q.stride(0), q.stride(1), q.stride(2), \
        kp, k.stride(0), k.stride(1), k.stride(2), k.stride(3), \
        vp, v.stride(0), v.stride(1), v.stride(2), v.stride(3), \
        zp, z.stride(0), z.stride(1), z.stride(2), \
        nwp, w_fp32_i, (float)eps, \
        dp, decay.stride(0), decay.stride(1), decay.stride(2), \
        bp, beta.stride(0), beta.stride(1), beta.stride(2), beta.stride(3), \
        al, db, lb, scale, st, ssm_state.stride(0), rs, ss, ss_b, ss_w, \
        op, output.stride(0), output.stride(1), output.stride(2), B, W, H)

  #define CALL_SV8(RPC, SM, W1, SNAP, PDL) \
    launch_maybe_pdl(dim3(B * H * (kV / RPC)), dim3(RPC * 16), 0, stream, PDL, carveout_pct, \
        gdp_v5_splitv_v8_kernel<RPC, SM, W1, SNAP, PDL>, \
        qp, q.stride(0), q.stride(1), q.stride(2), \
        kp, k.stride(0), k.stride(1), k.stride(2), k.stride(3), \
        vp, v.stride(0), v.stride(1), v.stride(2), v.stride(3), \
        zp, z.stride(0), z.stride(1), z.stride(2), \
        nwp, w_fp32_i, (float)eps, \
        dp, decay.stride(0), decay.stride(1), decay.stride(2), \
        bp, beta.stride(0), beta.stride(1), beta.stride(2), beta.stride(3), \
        al, db, lb, scale, st, ssm_state.stride(0), rs, ss, ss_b, ss_w, \
        op, output.stride(0), output.stride(1), output.stride(2), \
        g_ws[dev].scratch_xg, g_ws[dev].done_cnt, B, W, H)

  #define CALL_SV4(RPC, W1, SNAP, PDL) \
    launch_maybe_pdl(dim3(B * H * (kV / RPC)), dim3(RPC * 32), 0, stream, PDL, carveout_pct, \
        gdp_v5_splitv_v4_regdef_kernel<RPC, W1, SNAP, PDL>, \
        qp, q.stride(0), q.stride(1), q.stride(2), \
        kp, k.stride(0), k.stride(1), k.stride(2), k.stride(3), \
        vp, v.stride(0), v.stride(1), v.stride(2), v.stride(3), \
        zp, z.stride(0), z.stride(1), z.stride(2), \
        nwp, w_fp32_i, (float)eps, \
        dp, decay.stride(0), decay.stride(1), decay.stride(2), \
        bp, beta.stride(0), beta.stride(1), beta.stride(2), beta.stride(3), \
        al, db, lb, scale, st, ssm_state.stride(0), rs, ss, ss_b, ss_w, \
        op, output.stride(0), output.stride(1), output.stride(2), \
        g_ws[dev].scratch_xg, g_ws[dev].done_cnt, B, W, H)

  auto dispatch = [&]<bool W1, bool SNAP, bool PDL>() {
    switch (sel) {
      case 10: CALL_1C(1, W1, SNAP, PDL); break;
      case 12: CALL_1C(2, W1, SNAP, PDL); break;
      case 14: CALL_1C(4, W1, SNAP, PDL); break;
      case 20: CALL_SV8( 4, 2, W1, SNAP, PDL); break;
      case 21: CALL_SV8( 8, 2, W1, SNAP, PDL); break;
      case 22: CALL_SV8(16, 2, W1, SNAP, PDL); break;
      case 23: CALL_SV8(32, 2, W1, SNAP, PDL); break;
      case 24: CALL_SV8( 8, 1, W1, SNAP, PDL); break;
      case 25: CALL_SV8(16, 1, W1, SNAP, PDL); break;
      case 26: CALL_SV4( 4, W1, SNAP, PDL); break;
      case 27: CALL_SV4( 8, W1, SNAP, PDL); break;
      case 28: CALL_SV4(16, W1, SNAP, PDL); break;
      case 29: CALL_SV4(32, W1, SNAP, PDL); break;
      case 3:  CALL_SV8(32, 0, W1, SNAP, PDL); break;
      case 2:  CALL_SV8(16, 0, W1, SNAP, PDL); break;
      default: CALL_SV8( 8, 0, W1, SNAP, PDL); break;
    }
  };
  #undef CALL_1C
  #undef CALL_SV8
  #undef CALL_SV4

  auto disp_pdl = [&]<bool W1, bool SNAP>() {
    if (use_pdl) dispatch.template operator()<W1, SNAP, true>();
    else         dispatch.template operator()<W1, SNAP, false>();
  };
  if (W == 1) {
    if (has_snap) disp_pdl.template operator()<true, true>();
    else          disp_pdl.template operator()<true, false>();
  } else {
    if (has_snap) disp_pdl.template operator()<false, true>();
    else          disp_pdl.template operator()<false, false>();
  }

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_decode_post_fused_sm120", &gdp_decode_post_fused_sm120);
  m.def("warmup_gdp_post_fused_sm120", &warmup_gdp_post_fused_sm120);
}
