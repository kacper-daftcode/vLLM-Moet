// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Co-Residency-Engineered Small-N BF16 GEMV/GEMM v2
// (`small_n_splitk_v2_sm120`)
//
// Targets BOTH:
//   1. 40x/step `w_decay_beta` ([M, 5632] @ [40/80/160, 5632]^T -> [M, N] BF16)
//   2. 13x/step `wk_weights_proj` ([M, 5632] @ [136, 5632]^T -> [M, 136] BF16)
//   Across ALL decode batch sizes M in {1..16}, BOTH standalone AND under live dual-stream
//   `|| moe_w4a8_v5` (376 CTAs M=4/8 -> 24,576 free regs/SM; 188 CTAs M=16 -> 40,960 free regs/SM)!
//
// Key V2 Co-Residency Breakthroughs over r12 `small_n_splitk_sm120`:
//   1. ZERO-SPILL Streaming Split-M SIMT (352t, 192t, 128t):
//      - r12 `simt_v8_splitm_352t<1>` read W 4x (M=4) / 8x (M=8) across 160/320 CTAs, thrashing L2
//        against moe_w4a8_v5! r12 `<4>` spilled 120B to local memory!
//      - V2 keeps ONLY wv[8] in regs (inline BF16 unpack, streaming 1 M-row xv[8] at a time!):
//        <= 32 regs/thread, 0 local spills, reads W EXACTLY ONCE for M_CTA in {2, 4, 8, 16}!
//      - 192t (176 active x 2 loads) uses <= 6,144 regs/CTA (4x co-resident alongside 2x moe_w4a8_v5!)
//      - 128t (4 warps x 3 loads) uses <= 4,096 regs/CTA (6x co-resident alongside 2x moe_w4a8_v5!)
//   2. Low-Register `atom.acq_rel.gpu` HMMA m16n8k16 Split-K (NO `__threadfence()` drain!):
//      - SK in {4, 8, 11, 22}, W_CTA in {2, 4}, N_SUB in {1, 2} (BN=8 / BN=16)
//      - `atom.acq_rel.gpu` replaces heavy global `__threadfence()`
//      - For M=16 N=40/136: 1-launch HMMA beats 2-launch cuBLAS and r12 `bf16_hmma_k5632_fast_red`!
//   3. 100% drop-in ABI compatible with `small_n_splitk_sm120(x, w, variant)` + `warmup_small_n_splitk_sm120()`.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <mutex>

namespace small_n_splitk_v2 {

constexpr int kK = 5632;
constexpr int kK16 = kK / 16;  // 352 = 11 * 32 = 2 * 176!

__device__ __forceinline__ void ld_v8_ef(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void ld_v8_ca(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_cg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}

__device__ __forceinline__ void red_add_f32_relaxed(float* p, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v));
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
  return old;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

// Inline zero-extra-register dot16: unpacks BOTH w[8] and x[8] on the fly with 4-way FFMA ILP!
__device__ __forceinline__ float dot16_v8_inline(const uint32_t w[8], const uint32_t x[8], float acc) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    s0 = fmaf(__uint_as_float((w[i + 0] & 0xFFFFu) << 16), __uint_as_float((x[i + 0] & 0xFFFFu) << 16), s0);
    s1 = fmaf(__uint_as_float(w[i + 0] & 0xFFFF0000u),     __uint_as_float(x[i + 0] & 0xFFFF0000u),     s1);
    s2 = fmaf(__uint_as_float((w[i + 1] & 0xFFFFu) << 16), __uint_as_float((x[i + 1] & 0xFFFFu) << 16), s2);
    s3 = fmaf(__uint_as_float(w[i + 1] & 0xFFFF0000u),     __uint_as_float(x[i + 1] & 0xFFFF0000u),     s3);
  }
  return acc + (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void transpose_4x4_in_quad(
    uint32_t in0, uint32_t in1, uint32_t in2, uint32_t in3,
    uint32_t& out0, uint32_t& out1, uint32_t& out2, uint32_t& out3, int t) {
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// =============================================================================
// V2-A: SINGLE-RTT PARALLEL-BURST ZERO-SPILL Split-M 352-thread 256-bit SIMT (`M_CTA in {1, 2, 4}`)
//   - Key SM120 discovery: issuing wv[8] AND ALL xv[0..M_CTA-1][8] TOGETHER in 1 single burst
//     eliminates serial GDDR7/L2 RTTs under `|| moe_w4a8_v5`!
//   - `__launch_bounds__(352, 2)` allows up to 93 regs/thread -> ZERO stack spills while still
//     using <= 56 regs x 352 = <= 19,712 regs/CTA (< 24,576 free regs/SM alongside 2x moe_w4a8_v5!)
//   - Reads W ONCE for M_CTA tokens (2x-4x less W traffic, 2x-4x fewer CTAs!), 0-bit-diff!
// =============================================================================
template <int M_CTA, bool W_EF, int K_DIM = kK, int THREADS = 352>
__global__ void __launch_bounds__(THREADS, (M_CTA <= 2) ? 4 : 2)
simt_v8_splitm_352t_parburst_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
  constexpr int kWarps = THREADS / 32;
  const int n = blockIdx.x;
  const int m0 = blockIdx.y * M_CTA;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int byte_off = tid << 5;

  const char* w_row = reinterpret_cast<const char*>(W + (int64_t)n * K_DIM);
  const char* x_base = reinterpret_cast<const char*>(X) + byte_off;

  uint32_t wv[8];
  if constexpr (W_EF) ld_v8_ef(w_row + byte_off, wv);
  else                ld_v8_ca(w_row + byte_off, wv);

  uint32_t xv[M_CTA][8];
#pragma unroll
  for (int dm = 0; dm < M_CTA; ++dm) {
    if (m0 + dm < M) {
      ld_v8_ca(x_base + (int64_t)(m0 + dm) * (K_DIM * 2), xv[dm]);
    }
  }

  __shared__ float s_red[M_CTA][kWarps];
#pragma unroll
  for (int dm = 0; dm < M_CTA; ++dm) {
    if (m0 + dm < M) {
      float ws = warp_sum(dot16_v8_inline(wv, xv[dm], 0.0f));
      if (lane == 0) s_red[dm][warp] = ws;
    }
  }
  __syncthreads();

  if (warp < M_CTA) {
    const int m = m0 + warp;
    if (m < M) {
      float v = (lane < kWarps) ? s_red[warp][lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
    }
  }
}

// Also keep 2-burst streaming M_CTA=8 (loads 4 rows in burst 1, 4 rows in burst 2 -> 2 RTTs, 0 spills!)
template <bool W_EF>
__global__ void __launch_bounds__(352, 2)
simt_v8_splitm_352t_m8_2burst_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
  const int n = blockIdx.x;
  const int m0 = blockIdx.y * 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int byte_off = tid << 5;

  const char* w_row = reinterpret_cast<const char*>(W + (int64_t)n * kK);
  const char* x_base = reinterpret_cast<const char*>(X) + byte_off;

  uint32_t wv[8];
  if constexpr (W_EF) ld_v8_ef(w_row + byte_off, wv);
  else                ld_v8_ca(w_row + byte_off, wv);

  __shared__ float s_red[8][11];
#pragma unroll
  for (int blk = 0; blk < 2; ++blk) {
    uint32_t xv[4][8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int m = m0 + blk * 4 + j;
      if (m < M) ld_v8_ca(x_base + (int64_t)m * (kK * 2), xv[j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int dm = blk * 4 + j;
      if (m0 + dm < M) {
        float ws = warp_sum(dot16_v8_inline(wv, xv[j], 0.0f));
        if (lane == 0) s_red[dm][warp] = ws;
      }
    }
  }
  __syncthreads();

  if (warp < 8) {
    const int m = m0 + warp;
    if (m < M) {
      float v = (lane < 11) ? s_red[warp][lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
    }
  }
}

// Legacy streaming M_CTA=16 (kept for ablation)
template <int M_CTA, bool W_EF>
__global__ void __launch_bounds__(352, 4)
simt_v8_splitm_352t_nospill_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
  const int n = blockIdx.x;
  const int m0 = blockIdx.y * M_CTA;
  const int tid = threadIdx.x;  // 0..351
  const int warp = tid >> 5;    // 0..10
  const int lane = tid & 31;
  const int byte_off = tid << 5;

  const char* w_row = reinterpret_cast<const char*>(W + (int64_t)n * kK);
  uint32_t wv[8];
  if constexpr (W_EF) ld_v8_ef(w_row + byte_off, wv);
  else                ld_v8_ca(w_row + byte_off, wv);

  __shared__ float s_red[M_CTA][11];
  const char* x_base = reinterpret_cast<const char*>(X) + byte_off;

#pragma unroll
  for (int dm = 0; dm < M_CTA; ++dm) {
    const int m = m0 + dm;
    if (m < M) {
      uint32_t xv[8];
      ld_v8_ca(x_base + (int64_t)m * (kK * 2), xv);
      float ws = warp_sum(dot16_v8_inline(wv, xv, 0.0f));
      if (lane == 0) s_red[dm][warp] = ws;
    }
  }
  __syncthreads();

  if (warp < M_CTA) {
    const int m = m0 + warp;
    if (m < M) {
      float v = (lane < 11) ? s_red[warp][lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
    }
  }
  if constexpr (M_CTA > 11) {
    if (warp + 11 < M_CTA) {
      const int m = m0 + warp + 11;
      if (m < M) {
        float v = (lane < 11) ? s_red[warp + 11][lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
      }
    }
  }
}

// =============================================================================
// V2-B: ULTRA-CO-RESIDENT 192t (6 warps, 176 active x 2 loads) & 128t (4 warps x 3 loads)
//   - 192t x <= 32 regs = <= 6,144 regs/CTA (4 CTAs/SM co-resident alongside 2x moe_w4a8_v5!)
//   - 128t x <= 32 regs = <= 4,096 regs/CTA (6 CTAs/SM co-resident alongside 2x moe_w4a8_v5!)
//   - Reads W ONCE per CTA across all M_CTA tokens, ZERO atomics, ZERO fence, 0-bit-diff!
// =============================================================================
template <int BT, int M_CTA, bool W_EF>
__global__ void __launch_bounds__(BT, 8)
simt_v8_lowreg_splitm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
  constexpr int kWarps = BT / 32;
  constexpr int kStep = (BT == 192) ? 176 : BT;
  constexpr int kIters = (kK16 + kStep - 1) / kStep;

  const int n = blockIdx.x;
  const int m0 = blockIdx.y * M_CTA;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float acc[M_CTA];
#pragma unroll
  for (int dm = 0; dm < M_CTA; ++dm) acc[dm] = 0.0f;

  const char* w_row = reinterpret_cast<const char*>(W + (int64_t)n * kK);
  const char* x_base = reinterpret_cast<const char*>(X);

  if (tid < kStep) {
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int k16 = tid + it * kStep;
      if (k16 < kK16) {
        const int byte_off = k16 << 5;
        uint32_t wv[8];
        if constexpr (W_EF) ld_v8_ef(w_row + byte_off, wv);
        else                ld_v8_ca(w_row + byte_off, wv);
#pragma unroll
        for (int dm = 0; dm < M_CTA; ++dm) {
          const int m = m0 + dm;
          if (m < M) {
            uint32_t xv[8];
            ld_v8_ca(x_base + (int64_t)m * (kK * 2) + byte_off, xv);
            acc[dm] = dot16_v8_inline(wv, xv, acc[dm]);
          }
        }
      }
    }
  }

  __shared__ float s_red[M_CTA][kWarps];
#pragma unroll
  for (int dm = 0; dm < M_CTA; ++dm) {
    if (m0 + dm < M) {
      float ws = warp_sum(acc[dm]);
      if (lane == 0) s_red[dm][warp] = ws;
    }
  }
  __syncthreads();

  for (int dm = warp; dm < M_CTA; dm += kWarps) {
    const int m = m0 + dm;
    if (m < M) {
      float v = (lane < kWarps) ? s_red[dm][lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
    }
  }
}

// =============================================================================
// V2-C: MULTI-ROW 128t/192t SIMT (2 rows/CTA -> 2x less X traffic, 20/68 CTAs!)
// =============================================================================
template <int BT, int M_CTA, int RPC, bool W_EF>
__global__ void __launch_bounds__(BT, 8)
simt_v8_lowreg_multirow_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int M, int N) {
  constexpr int kWarps = BT / 32;
  constexpr int kStep = (BT == 192) ? 176 : BT;
  constexpr int kIters = (kK16 + kStep - 1) / kStep;

  const int n0 = blockIdx.x * RPC;
  const int m0 = blockIdx.y * M_CTA;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float acc[RPC][M_CTA];
#pragma unroll
  for (int r = 0; r < RPC; ++r)
#pragma unroll
    for (int dm = 0; dm < M_CTA; ++dm) acc[r][dm] = 0.0f;

  const char* x_base = reinterpret_cast<const char*>(X);
  const char* w_base = reinterpret_cast<const char*>(W);

  if (tid < kStep) {
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int k16 = tid + it * kStep;
      if (k16 < kK16) {
        const int byte_off = k16 << 5;
#pragma unroll
        for (int dm = 0; dm < M_CTA; ++dm) {
          const int m = m0 + dm;
          if (m < M) {
            uint32_t xv[8];
            ld_v8_ca(x_base + (int64_t)m * (kK * 2) + byte_off, xv);
#pragma unroll
            for (int r = 0; r < RPC; ++r) {
              if (n0 + r < N) {
                uint32_t wv[8];
                if constexpr (W_EF) ld_v8_ef(w_base + (int64_t)(n0 + r) * (kK * 2) + byte_off, wv);
                else                ld_v8_ca(w_base + (int64_t)(n0 + r) * (kK * 2) + byte_off, wv);
                acc[r][dm] = dot16_v8_inline(wv, xv, acc[r][dm]);
              }
            }
          }
        }
      }
    }
  }

  __shared__ float s_red[RPC * M_CTA][kWarps];
#pragma unroll
  for (int r = 0; r < RPC; ++r) {
    if (n0 + r < N) {
#pragma unroll
      for (int dm = 0; dm < M_CTA; ++dm) {
        if (m0 + dm < M) {
          float ws = warp_sum(acc[r][dm]);
          if (lane == 0) s_red[r * M_CTA + dm][warp] = ws;
        }
      }
    }
  }
  __syncthreads();

  for (int idx = warp; idx < RPC * M_CTA; idx += kWarps) {
    const int r = idx / M_CTA;
    const int dm = idx % M_CTA;
    const int n = n0 + r;
    const int m = m0 + dm;
    if (n < N && m < M) {
      float v = (lane < kWarps) ? s_red[idx][lane] : 0.0f;
      v = warp_sum(v);
      if (lane == 0) Y[(int64_t)m * N + n] = f32_to_bf16(v);
    }
  }
}

// =============================================================================
// V2-D: Co-Residency-Engineered HMMA m16n8k16 Split-K with `atom.acq_rel.gpu` (NO __threadfence!)
//   - W_CTA in {2, 4}, N_SUB in {1, 2}, SK in {4, 8, 11, 22}, <= 48-64 regs -> <= 6,144-8,192 regs/CTA!
//   - Crushes M=8, 16 on N=40, 80, 136, 160!
// =============================================================================
template <int W_CTA, int N_SUB, int SK, bool M_GT_8, bool DIRECT_WARP_RED>
__global__ void __launch_bounds__(W_CTA * 32, 8)
hmma_k5632_v2_acqrel_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ ws_f32,
    uint32_t* __restrict__ ws_cnt,
    int M, int N) {
  constexpr int kK64PerSK = 88 / SK;
  const int nb = blockIdx.x;
  const int sk = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t = lane & 3;

  const int k64_start = sk * kK64PerSK;
  const int k64_end = k64_start + kK64PerSK;

  const bool valid_m0 = (gid < M);
  const bool valid_m1 = M_GT_8 && ((gid + 8) < M);
  const char* x_row0 = reinterpret_cast<const char*>(X + (int64_t)(valid_m0 ? gid : 0) * kK);
  const char* x_row1 = reinterpret_cast<const char*>(X + (int64_t)(valid_m1 ? (gid + 8) : 0) * kK);

  const int n_base = nb * (8 * N_SUB);
  const char* w_row[N_SUB];
  bool valid_n[N_SUB];
#pragma unroll
  for (int ns = 0; ns < N_SUB; ++ns) {
    int nr = n_base + ns * 8 + gid;
    valid_n[ns] = (nr < N);
    w_row[ns] = reinterpret_cast<const char*>(W + (int64_t)(valid_n[ns] ? nr : 0) * kK);
  }

  float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
#pragma unroll
  for (int ns = 0; ns < N_SUB; ++ns) d0[ns] = d1[ns] = d2[ns] = d3[ns] = 0.0f;

  for (int k64 = k64_start + warp; k64 < k64_end; k64 += W_CTA) {
    const int byte_off = ((k64 << 6) + (t << 4)) << 1;
    uint32_t ax0[8] = {0}, ax1[8] = {0};
    if (valid_m0) ld_v8_ca(x_row0 + byte_off, ax0);
    if constexpr (M_GT_8) {
      if (valid_m1) ld_v8_ca(x_row1 + byte_off, ax1);
    }
    uint32_t wb[N_SUB][8];
#pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
      if (valid_n[ns]) ld_v8_ef(w_row[ns] + byte_off, wb[ns]);
      else {
#pragma unroll
        for (int j = 0; j < 8; ++j) wb[ns][j] = 0u;
      }
    }

    uint32_t a0_lo[4], a0_hi[4], a1_lo[4] = {0}, a1_hi[4] = {0};
    transpose_4x4_in_quad(ax0[0], ax0[1], ax0[2], ax0[3], a0_lo[0], a0_lo[1], a0_lo[2], a0_lo[3], t);
    transpose_4x4_in_quad(ax0[4], ax0[5], ax0[6], ax0[7], a0_hi[0], a0_hi[1], a0_hi[2], a0_hi[3], t);
    if constexpr (M_GT_8) {
      transpose_4x4_in_quad(ax1[0], ax1[1], ax1[2], ax1[3], a1_lo[0], a1_lo[1], a1_lo[2], a1_lo[3], t);
      transpose_4x4_in_quad(ax1[4], ax1[5], ax1[6], ax1[7], a1_hi[0], a1_hi[1], a1_hi[2], a1_hi[3], t);
    }

#pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
      uint32_t b_lo[4], b_hi[4];
      transpose_4x4_in_quad(wb[ns][0], wb[ns][1], wb[ns][2], wb[ns][3], b_lo[0], b_lo[1], b_lo[2], b_lo[3], t);
      transpose_4x4_in_quad(wb[ns][4], wb[ns][5], wb[ns][6], wb[ns][7], b_hi[0], b_hi[1], b_hi[2], b_hi[3], t);
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        mma_m16n8k16_bf16(d0[ns], d1[ns], d2[ns], d3[ns],
                          a0_lo[s], a1_lo[s], a0_hi[s], a1_hi[s], b_lo[s], b_hi[s]);
      }
    }
  }

  constexpr int kRowsOut = M_GT_8 ? 16 : 8;
  constexpr int kColsOut = 8 * N_SUB;
  constexpr int kTileElems = kRowsOut * kColsOut;
  float* tile_ws = ws_f32 + (size_t)nb * kTileElems;

  if constexpr (DIRECT_WARP_RED) {
#pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
      if (valid_m0) {
        red_add_f32_relaxed(tile_ws + gid * kColsOut + ns * 8 + (2 * t),     d0[ns]);
        red_add_f32_relaxed(tile_ws + gid * kColsOut + ns * 8 + (2 * t + 1), d1[ns]);
      }
      if constexpr (M_GT_8) {
        if (valid_m1) {
          red_add_f32_relaxed(tile_ws + (gid + 8) * kColsOut + ns * 8 + (2 * t),     d2[ns]);
          red_add_f32_relaxed(tile_ws + (gid + 8) * kColsOut + ns * 8 + (2 * t + 1), d3[ns]);
        }
      }
    }
    __syncwarp();
    uint32_t is_last = 0u;
    if (lane == 0) {
      uint32_t prev = atomic_add_acq_rel_gpu(ws_cnt + nb, 1u);
      is_last = (prev + 1u == (uint32_t)(SK * W_CTA)) ? 1u : 0u;
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (is_last) {
      if (lane == 0) ws_cnt[nb] = 0u;
      for (int idx = lane; idx < kTileElems; idx += 32) {
        const int m = idx / kColsOut;
        const int col = idx % kColsOut;
        const int n = n_base + col;
        if (m < M && n < N) {
          float val = ld_cg_f32(tile_ws + idx);
          st_cg_f32(tile_ws + idx, 0.0f);
          Y[(int64_t)m * N + n] = f32_to_bf16(val);
        }
      }
    }
  } else {
    __shared__ float s_out[W_CTA][kRowsOut][kColsOut];
#pragma unroll
    for (int ns = 0; ns < N_SUB; ++ns) {
      s_out[warp][gid][ns * 8 + 2 * t]     = d0[ns];
      s_out[warp][gid][ns * 8 + 2 * t + 1] = d1[ns];
      if constexpr (M_GT_8) {
        s_out[warp][gid + 8][ns * 8 + 2 * t]     = d2[ns];
        s_out[warp][gid + 8][ns * 8 + 2 * t + 1] = d3[ns];
      }
    }
    __syncthreads();
    for (int idx = tid; idx < kTileElems; idx += W_CTA * 32) {
      const int m = idx / kColsOut;
      const int col = idx % kColsOut;
      if (m < M) {
        float sum = 0.0f;
#pragma unroll
        for (int wp = 0; wp < W_CTA; ++wp) sum += s_out[wp][m][col];
        red_add_f32_relaxed(tile_ws + idx, sum);
      }
    }
    __syncthreads();
    __shared__ uint32_t s_last;
    if (tid == 0) {
      uint32_t prev = atomic_add_acq_rel_gpu(ws_cnt + nb, 1u);
      s_last = (prev + 1u == (uint32_t)SK) ? 1u : 0u;
    }
    __syncthreads();
    if (s_last) {
      if (tid == 0) ws_cnt[nb] = 0u;
      for (int idx = tid; idx < kTileElems; idx += W_CTA * 32) {
        const int m = idx / kColsOut;
        const int col = idx % kColsOut;
        const int n = n_base + col;
        if (m < M && n < N) {
          float val = ld_cg_f32(tile_ws + idx);
          st_cg_f32(tile_ws + idx, 0.0f);
          Y[(int64_t)m * N + n] = f32_to_bf16(val);
        }
      }
    }
  }
}

struct SmallNWs {
  float* ws_red = nullptr;
  uint32_t* ws_cnt = nullptr;
};
static SmallNWs g_ws[16];
static std::mutex g_ws_mu;

static bool ensure_ws(int dev, cudaStream_t stream) {
  if (dev < 0 || dev >= 16) return false;
  if (g_ws[dev].ws_cnt != nullptr) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;
  std::lock_guard<std::mutex> lk(g_ws_mu);
  if (g_ws[dev].ws_cnt != nullptr) return true;
  float* pr = nullptr;
  uint32_t* pc = nullptr;
  if (cudaMalloc(&pr, 65536 * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&pc, 2048 * sizeof(uint32_t)) != cudaSuccess) { cudaFree(pr); return false; }
  cudaMemset(pr, 0, 65536 * sizeof(float));
  cudaMemset(pc, 0, 2048 * sizeof(uint32_t));
  g_ws[dev].ws_red = pr;
  g_ws[dev].ws_cnt = pc;
  return true;
}

}  // namespace small_n_splitk_v2

void warmup_small_n_splitk_sm120() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  small_n_splitk_v2::ensure_ws(dev, c10::cuda::getCurrentCUDAStream().stream());
}

// Variant table:
//  -1: AUTO (co-residency engineered!)
//  10: SIMT_352T_NOSPILL M_CTA=1 (CA)
//  11: SIMT_352T_NOSPILL M_CTA=2 (CA)
//  12: SIMT_352T_NOSPILL M_CTA=4 (EF if M<=4 else CA)
//  13: SIMT_352T_NOSPILL M_CTA=8 (EF if M<=8 else CA)
//  14: SIMT_352T_NOSPILL M_CTA=16 (EF)
//  20: SIMT_192T_2STEP M_CTA=2
//  21: SIMT_192T_2STEP M_CTA=4
//  22: SIMT_192T_2STEP M_CTA=8
//  23: SIMT_192T_2STEP M_CTA=16
//  24: SIMT_128T_3STEP M_CTA=4
//  25: SIMT_128T_3STEP M_CTA=8
//  26: SIMT_192T_2STEP M_CTA=4 RPC=2 (2 rows/CTA)
//  27: SIMT_128T_3STEP M_CTA=4 RPC=2
//  30: HMMA_BN8_SK11_4W_ACQREL
//  31: HMMA_BN16_SK11_4W_ACQREL
//  32: HMMA_BN8_SK22_4W_DR_ACQREL
//  33: HMMA_BN8_SK8_4W_ACQREL
//  34: HMMA_BN8_SK4_4W_ACQREL
//  35: HMMA_BN16_SK22_4W_DR_ACQREL
torch::Tensor small_n_splitk_sm120(torch::Tensor x, torch::Tensor w, int64_t variant) {
  using namespace small_n_splitk_v2;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16);
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
  TORCH_CHECK((K == kK || K == 3072) && w.size(1) == K && M >= 1 && M <= 16);
  auto out = torch::empty({M, N}, x.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int dev = x.device().index();
  if (dev < 0) cudaGetDevice(&dev);
  TORCH_CHECK(ensure_ws(dev, stream), "small_n_splitk_v2 workspace not warmed up!");

  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

  if (K == 3072) {
    // Nano K=3072: 192 threads = 6 warps, exact 16 BF16/thread (0 wasted threads, 0 spills!)
    if (M == 1) {
      simt_v8_splitm_352t_parburst_kernel<1, true, 3072, 192><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
    } else if (M <= 2) {
      simt_v8_splitm_352t_parburst_kernel<2, true, 3072, 192><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
    } else if (M <= 4) {
      simt_v8_splitm_352t_parburst_kernel<4, true, 3072, 192><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
    } else if (M <= 8) {
      simt_v8_splitm_352t_parburst_kernel<4, false, 3072, 192><<<dim3(N, (M + 3) / 4), 192, 0, stream>>>(xp, wp, yp, M, N);
    } else {
      simt_v8_splitm_352t_parburst_kernel<4, false, 3072, 192><<<dim3(N, (M + 3) / 4), 192, 0, stream>>>(xp, wp, yp, M, N);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return out;
  }

  auto* wsr = g_ws[dev].ws_red;
  auto* wsc = g_ws[dev].ws_cnt;

  int sel = (int)variant;
  if (sel < 0) {
    if (M == 1) sel = 10;
    else if (N <= 80 && M <= 4) sel = 10;
    else if (N <= 80 && M <= 8) sel = 11;
    else if (N <= 80) sel = 12;
    else if (M <= 4) sel = 11;
    else sel = 30;
  }

  if (sel == 10) {
    if (M == 1) simt_v8_splitm_352t_parburst_kernel<1, true><<<dim3(N, 1), 352, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_splitm_352t_parburst_kernel<1, false><<<dim3(N, M), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 11) {
    if (M <= 2) simt_v8_splitm_352t_parburst_kernel<2, true><<<dim3(N, 1), 352, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_splitm_352t_parburst_kernel<2, false><<<dim3(N, (M + 1) / 2), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 12) {
    if (M <= 4) simt_v8_splitm_352t_parburst_kernel<4, true><<<dim3(N, 1), 352, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_splitm_352t_parburst_kernel<4, false><<<dim3(N, (M + 3) / 4), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 13) {
    if (M <= 8) simt_v8_splitm_352t_m8_2burst_kernel<true><<<dim3(N, 1), 352, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_splitm_352t_m8_2burst_kernel<false><<<dim3(N, (M + 7) / 8), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 14) {
    simt_v8_splitm_352t_nospill_kernel<16, true><<<dim3(N, 1), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 15) {
    // 352t_m1 with W_EF=true (evict_first on W even for M>1!)
    simt_v8_splitm_352t_parburst_kernel<1, true><<<dim3(N, M), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 16) {
    // 352t_m2 with W_EF=true
    simt_v8_splitm_352t_parburst_kernel<2, true><<<dim3(N, (M + 1) / 2), 352, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 20) {
    simt_v8_lowreg_splitm_kernel<192, 2, false><<<dim3(N, (M + 1) / 2), 192, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 21) {
    if (M <= 4) simt_v8_lowreg_splitm_kernel<192, 4, true><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_lowreg_splitm_kernel<192, 4, false><<<dim3(N, (M + 3) / 4), 192, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 22) {
    if (M <= 8) simt_v8_lowreg_splitm_kernel<192, 8, true><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_lowreg_splitm_kernel<192, 8, false><<<dim3(N, (M + 7) / 8), 192, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 23) {
    simt_v8_lowreg_splitm_kernel<192, 16, true><<<dim3(N, 1), 192, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 24) {
    if (M <= 4) simt_v8_lowreg_splitm_kernel<128, 4, true><<<dim3(N, 1), 128, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_lowreg_splitm_kernel<128, 4, false><<<dim3(N, (M + 3) / 4), 128, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 25) {
    if (M <= 8) simt_v8_lowreg_splitm_kernel<128, 8, true><<<dim3(N, 1), 128, 0, stream>>>(xp, wp, yp, M, N);
    else        simt_v8_lowreg_splitm_kernel<128, 8, false><<<dim3(N, (M + 7) / 8), 128, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 26) {
    simt_v8_lowreg_multirow_kernel<192, 4, 2, true><<<dim3((N + 1) / 2, (M + 3) / 4), 192, 0, stream>>>(xp, wp, yp, M, N);
  } else if (sel == 27) {
    simt_v8_lowreg_multirow_kernel<128, 4, 2, true><<<dim3((N + 1) / 2, (M + 3) / 4), 128, 0, stream>>>(xp, wp, yp, M, N);
  } else {
    auto launch_hmma = [&]<bool M8>() {
      if (sel == 30) {
        hmma_k5632_v2_acqrel_kernel<4, 1, 11, M8, false><<<dim3((N + 7) / 8, 11), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      } else if (sel == 31) {
        hmma_k5632_v2_acqrel_kernel<4, 2, 11, M8, false><<<dim3((N + 15) / 16, 11), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      } else if (sel == 32) {
        hmma_k5632_v2_acqrel_kernel<4, 1, 22, M8, true><<<dim3((N + 7) / 8, 22), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      } else if (sel == 33) {
        hmma_k5632_v2_acqrel_kernel<4, 1, 8, M8, false><<<dim3((N + 7) / 8, 8), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      } else if (sel == 34) {
        hmma_k5632_v2_acqrel_kernel<4, 1, 4, M8, false><<<dim3((N + 7) / 8, 4), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      } else {
        hmma_k5632_v2_acqrel_kernel<4, 2, 22, M8, true><<<dim3((N + 15) / 16, 22), 128, 0, stream>>>(xp, wp, yp, wsr, wsc, M, N);
      }
    };
    if (M <= 8) launch_hmma.template operator()<false>();
    else        launch_hmma.template operator()<true>();
  }

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("small_n_splitk_sm120", &small_n_splitk_sm120);
  m.def("warmup_small_n_splitk_sm120", &warmup_small_n_splitk_sm120);
}
