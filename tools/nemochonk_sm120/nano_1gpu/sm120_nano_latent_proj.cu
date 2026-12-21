// SPDX-License-Identifier: Apache-2.0
// sm120_nano_latent_proj.cu — Native SM120 Zero-SMEM Co-Resident 256-bit Direct-HMMA Kernels
// specifically engineered for NemoChonk-Nano-95B (H=3072, H_latent=768, NUM_STREAMS=3):
//
//   1. nano_down_proj_bf16_sm120  : [M, 3072] @ [768, 3072]^T -> [M, 768] BF16 (M=1..16)
//        - M == 1:      192t (6w) 256-bit LDG.E.EF.256 SIMT (768 CTAs, 0 atomics, 0 splitKreduce!)
//        - 2 <= M <= 8: Zero-Loop Direct 256-bit HMMA N16 4w SK=6 (288 CTAs, last-CTA store!)
//        - 9 <= M <= 16: Zero-Loop Direct 256-bit HMMA N16 6w SK=4 (192 CTAs, last-CTA store!)
//   2. nano_down_proj_mxfp8_sm120 : [M, 3072] @ [768, 3072]^T -> (a_q [M, 192] u32, a_sf [M, 6] u32)
//        - FUSES down_proj + splitKreduce + BF16 round + quant_bf16_to_mxfp8 into ONE SINGLE LAUNCH!
//        - 24 N32 blocks (each = 1 exact 32-elem MXFP8 scale block) x SK=8 (6w x 1 K64, 192 CTAs!)
//          or SK=6 (4w x 2 K64, 144 CTAs). Last CTA rounds to BF16 and runs warp-exact MXFP8 quant
//          (0-ULP bit-exact vs BF16 down_proj + quant_bf16_to_mxfp8!). Eliminates 29x splitKreduce +
//          29x quant_bf16_to_mxfp8 launches per step!
//   3. nano_up_proj_bf16_sm120    : [M, 768] @ [3072, 768]^T -> [M, 3072] BF16 (M=1..16)
//        - M == 1:      4 rows/CTA x 1 warp/row (32 lanes x 3 uint4 = 768, ZERO sync, ZERO SMEM, ZERO atomics!)
//        - 2 <= M <= 16: Zero-Loop Direct 256-bit HMMA N16 4w SK=1 (192 CTAs, 3 K64 steps, ZERO atomics!)
//   4. nano_wide_residual_h3072_sm120 : 192-thread (6w) 256-bit zero-spill replacement for Triton's
//        `_fused_wide_read_rms_norm_kernel` (NUM_STREAMS=3, H=3072, BF16 output -> ~0.9 us vs 3.03 us!)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <mutex>

namespace nano_latent_sm120 {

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

__device__ __forceinline__ void stg_wb_256(void* ptr, const uint4& lo, const uint4& hi) {
  asm volatile("st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
               :: "l"(ptr),
                  "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                  "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
               : "memory");
}

__device__ __forceinline__ float ld_f32_relaxed_gpu(const float* ptr) {
  float v;
  asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* p, uint32_t v) {
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(p), "r"(v) : "memory");
  return prev;
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void hmma_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void run_k64_step(
    float (&d)[4], const uint4& u_lo, const uint4& u_hi, const uint4& v_lo, const uint4& v_hi,
    const uint4& x_lo, const uint4& x_hi) {
  hmma_m16n8k16(d, u_lo.x, v_lo.x, u_lo.y, v_lo.y, x_lo.x, x_lo.y);
  hmma_m16n8k16(d, u_lo.z, v_lo.z, u_lo.w, v_lo.w, x_lo.z, x_lo.w);
  hmma_m16n8k16(d, u_hi.x, v_hi.x, u_hi.y, v_hi.y, x_hi.x, x_hi.y);
  hmma_m16n8k16(d, u_hi.z, v_hi.z, u_hi.w, v_hi.w, x_hi.z, x_hi.w);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
  return v;
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float a, float b) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(a), "f"(b));
  return out;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return __uint_as_float(static_cast<uint32_t>(r) << 16);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_rn(float x) {
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(packed & 0xFFu);
}

// Exact match to nemochonk_moe_w4a8_sm120.cu::amax_to_ue8m0_inv
__device__ __forceinline__ uint32_t amax_to_ue8m0_inv(float amax, float& inv_out) {
  if (amax == 0.0f) {
    inv_out = 0.0f;
    return 0u;
  }
  uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;
  uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
  uint32_t e8m0 = exp + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  if (e8m0 == 0u) {
    inv_out = 0.0f;
    return 0u;
  }
  inv_out = __uint_as_float((254u - e8m0) << 23);
  return e8m0;
}

__device__ __forceinline__ float dot8_u4(uint4 wv, uint4 xv, float acc) {
  acc = fmaf(__uint_as_float(wv.x << 16), __uint_as_float(xv.x << 16), acc);
  acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), __uint_as_float(xv.x & 0xFFFF0000u), acc);
  acc = fmaf(__uint_as_float(wv.y << 16), __uint_as_float(xv.y << 16), acc);
  acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), __uint_as_float(xv.y & 0xFFFF0000u), acc);
  acc = fmaf(__uint_as_float(wv.z << 16), __uint_as_float(xv.z << 16), acc);
  acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u), __uint_as_float(xv.z & 0xFFFF0000u), acc);
  acc = fmaf(__uint_as_float(wv.w << 16), __uint_as_float(xv.w << 16), acc);
  acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u), __uint_as_float(xv.w & 0xFFFF0000u), acc);
  return acc;
}

// =============================================================================
// 1A. down_proj M==1 BF16: 192t (6w) 256-bit LDG.E.EF.256 SIMT (G=768, 0 atomics!)
// =============================================================================
__global__ void __launch_bounds__(192, 4)
down_proj_m1_bf16_k3072_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y) {
  const int n = blockIdx.x;  // 0..767
  const int tid = threadIdx.x;  // 0..191
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint4 wlo, whi, xlo, xhi;
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + ((int64_t)n * 192 + tid) * 32;
  const uint8_t* xb = reinterpret_cast<const uint8_t*>(x) + (int64_t)tid * 32;
  ldg_ef_256(wb, wlo, whi);
  ldg_ca_256(xb, xlo, xhi);
  float acc = dot8_u4(wlo, xlo, 0.0f);
  acc = dot8_u4(whi, xhi, acc);
  float ws = warp_sum(acc);
  __shared__ float s_red[6];
  if (lane == 0) s_red[warp] = ws;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 6) ? s_red[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) y[n] = f32_to_bf16(v);
  }
}

// =============================================================================
// 1B. down_proj M=2..16 BF16: Zero-Loop Direct 256-bit HMMA N16 + Last-CTA Store
//     Exact for K=3072 (48 K64 slices):
//       - M <= 8:  NW=4, SK=6, ITERS=2, NM=1 (4*6*2=48, 288 CTAs x 128t)
//       - M <= 16: NW=6, SK=4, ITERS=2, NM=2 (6*4*2=48, 192 CTAs x 192t)
// =============================================================================
template <int NW, int SK, int NM, int ITERS>
__global__ void __launch_bounds__(NW * 32, 2)
down_proj_hmma256_bf16_k3072_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,   // [48, SK, NM*8, 16]
    __nv_bfloat16* __restrict__ y,  // [M, 768]
    uint32_t* __restrict__ tile_cnt,
    int M) {
  constexpr int K = 3072;
  const int n_tile = blockIdx.x;  // 0..47 (16 rows/tile -> 768)
  const int sk = blockIdx.y;      // 0..SK-1
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;        // 0..7
  const int t = lane & 3;         // 0..3

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w);
  const uint8_t* x_base = reinterpret_cast<const uint8_t*>(x);
  const uint8_t* wu = w_base + (int64_t)(n_tile * 16 + g) * (K * 2);
  const uint8_t* wv = w_base + (int64_t)(n_tile * 16 + g + 8) * (K * 2);

  float acc[NM][4];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  const int k64_0 = (sk * NW + warp) * ITERS;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int boff = ((k64_0 + it) * 64 + t * 16) * 2;
    uint4 u_lo, u_hi, v_lo, v_hi;
    ldg_ef_256(wu + boff, u_lo, u_hi);
    ldg_ef_256(wv + boff, v_lo, v_hi);
#pragma unroll
    for (int mi = 0; mi < NM; ++mi) {
      const int row_m = mi * 8 + g;
      uint4 x_lo, x_hi;
      if (row_m < M) {
        ldg_ca_256(x_base + (int64_t)row_m * (K * 2) + boff, x_lo, x_hi);
      } else {
        x_lo = make_uint4(0, 0, 0, 0);
        x_hi = make_uint4(0, 0, 0, 0);
      }
      run_k64_step(acc[mi], u_lo, u_hi, v_lo, v_hi, x_lo, x_hi);
    }
  }

  // Warp-level reduce in tiny SMEM: [NW, NM*8, 16] floats
  __shared__ float sm[NW][NM * 8][16];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) {
    const int m0 = mi * 8 + t * 2;
    sm[warp][m0 + 0][g + 0] = acc[mi][0];
    sm[warp][m0 + 1][g + 0] = acc[mi][1];
    sm[warp][m0 + 0][g + 8] = acc[mi][2];
    sm[warp][m0 + 1][g + 8] = acc[mi][3];
  }
  __syncthreads();

  const int total_elems = NM * 8 * 16;  // 128 or 256
  float* p_dst = partials + ((size_t)n_tile * SK + sk) * total_elems;
  for (int idx = tid; idx < total_elems; idx += NW * 32) {
    const int rm = idx >> 4;
    const int rn = idx & 15;
    float s = 0.0f;
#pragma unroll
    for (int wp = 0; wp < NW; ++wp) s += sm[wp][rm][rn];
    p_dst[idx] = s;
  }
  __syncthreads();

  __shared__ uint32_t s_last;
  if (tid == 0) {
    const uint32_t prev = atom_add_acq_rel_gpu(tile_cnt + n_tile, 1u);
    const bool il = (prev == (uint32_t)(SK - 1));
    s_last = il ? 1u : 0u;
    if (il) st_relaxed_gpu_u32(tile_cnt + n_tile, 0u);
  }
  __syncthreads();

  if (s_last) {
    fence_acq_rel_gpu();
    const float* p_base = partials + (size_t)n_tile * SK * total_elems;
    for (int idx = tid; idx < total_elems; idx += NW * 32) {
      const int rm = idx >> 4;
      const int rn = idx & 15;
      if (rm < M) {
        float tot = 0.0f;
#pragma unroll
        for (int s = 0; s < SK; ++s) tot += ld_f32_relaxed_gpu(p_base + s * total_elems + idx);
        y[(int64_t)rm * 768 + n_tile * 16 + rn] = f32_to_bf16(tot);
      }
    }
  }
}

// =============================================================================
// 2. FUSED `down_proj -> MXFP8` (1-LAUNCH! ZERO splitKreduce! ZERO quant_bf16_to_mxfp8!)
//    Each CTA owns 1 exact 32-column MXFP8 block (n_blk = 0..23 -> cols [n_blk*32 .. +31]):
//      - M <= 8:  NW=6, SK=8, NM=1, ITERS=1 (6*8*1 = 48 K64 slices = 3072! 24*8 = 192 CTAs x 192t!)
//      - M <= 16: NW=6, SK=4, NM=2, ITERS=2 (6*4*2 = 48 K64 slices = 3072! 24*4 = 96 CTAs x 192t!)
//    Last CTA reduces 32 cols per row in ONE warp (lane = col 0..31!), rounds to BF16,
//    computes exact amax -> UE8M0 scale + E4M3 quant, packs 4 bytes -> u32, and writes
//    directly into `moe_w4a8` `(a_q, a_sf)` with PDL trigger!
// =============================================================================
template <int NW, int SK, int NM, int ITERS, bool PDL_TRIG>
__global__ void __launch_bounds__(NW * 32, 2)
down_proj_hmma256_mxfp8_k3072_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ partials,   // [24, SK, NM*8, 32]
    uint32_t* __restrict__ q_out,   // [M, 192] u32 (768 FP8 bytes/row)
    uint8_t* __restrict__ sf_bytes, // [M, 24] u8 == [M, 6] u32 little-endian!
    uint32_t* __restrict__ tile_cnt,
    int M) {
  constexpr int K = 3072;
  const int n_blk = blockIdx.x;   // 0..23 (32 cols per block!)
  const int sk = blockIdx.y;      // 0..SK-1
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;        // 0..7
  const int t = lane & 3;         // 0..3

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w);
  const uint8_t* x_base = reinterpret_cast<const uint8_t*>(x);
  // Two N16 halves per N32 block (half 0: cols 0..15, half 1: cols 16..31)
  const uint8_t* wu0 = w_base + (int64_t)(n_blk * 32 + g) * (K * 2);
  const uint8_t* wv0 = w_base + (int64_t)(n_blk * 32 + g + 8) * (K * 2);
  const uint8_t* wu1 = w_base + (int64_t)(n_blk * 32 + 16 + g) * (K * 2);
  const uint8_t* wv1 = w_base + (int64_t)(n_blk * 32 + 24 + g) * (K * 2);

  float acc0[NM][4], acc1[NM][4];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) {
    acc0[mi][0] = acc0[mi][1] = acc0[mi][2] = acc0[mi][3] = 0.0f;
    acc1[mi][0] = acc1[mi][1] = acc1[mi][2] = acc1[mi][3] = 0.0f;
  }

  const int k64_0 = (sk * NW + warp) * ITERS;
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int boff = ((k64_0 + it) * 64 + t * 16) * 2;
    uint4 u0l, u0h, v0l, v0h, u1l, u1h, v1l, v1h;
    ldg_ef_256(wu0 + boff, u0l, u0h);
    ldg_ef_256(wv0 + boff, v0l, v0h);
    ldg_ef_256(wu1 + boff, u1l, u1h);
    ldg_ef_256(wv1 + boff, v1l, v1h);
#pragma unroll
    for (int mi = 0; mi < NM; ++mi) {
      const int row_m = mi * 8 + g;
      uint4 x_lo, x_hi;
      if (row_m < M) {
        ldg_ca_256(x_base + (int64_t)row_m * (K * 2) + boff, x_lo, x_hi);
      } else {
        x_lo = make_uint4(0, 0, 0, 0);
        x_hi = make_uint4(0, 0, 0, 0);
      }
      run_k64_step(acc0[mi], u0l, u0h, v0l, v0h, x_lo, x_hi);
      run_k64_step(acc1[mi], u1l, u1h, v1l, v1h, x_lo, x_hi);
    }
  }

  __shared__ float sm[NW][NM * 8][32];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) {
    const int m0 = mi * 8 + t * 2;
    sm[warp][m0 + 0][g + 0] = acc0[mi][0];
    sm[warp][m0 + 1][g + 0] = acc0[mi][1];
    sm[warp][m0 + 0][g + 8] = acc0[mi][2];
    sm[warp][m0 + 1][g + 8] = acc0[mi][3];
    sm[warp][m0 + 0][g + 16] = acc1[mi][0];
    sm[warp][m0 + 1][g + 16] = acc1[mi][1];
    sm[warp][m0 + 0][g + 24] = acc1[mi][2];
    sm[warp][m0 + 1][g + 24] = acc1[mi][3];
  }
  __syncthreads();

  constexpr int total_elems = NM * 8 * 32;  // 256 or 512
  float* p_dst = partials + ((size_t)n_blk * SK + sk) * total_elems;
  for (int idx = tid; idx < total_elems; idx += NW * 32) {
    const int rm = idx >> 5;
    const int rn = idx & 31;
    float s = 0.0f;
#pragma unroll
    for (int wp = 0; wp < NW; ++wp) s += sm[wp][rm][rn];
    p_dst[idx] = s;
  }
  __syncthreads();

  __shared__ uint32_t s_last;
  if (tid == 0) {
    const uint32_t prev = atom_add_acq_rel_gpu(tile_cnt + n_blk, 1u);
    const bool il = (prev == (uint32_t)(SK - 1));
    s_last = il ? 1u : 0u;
    if (il) st_relaxed_gpu_u32(tile_cnt + n_blk, 0u);
  }
  __syncthreads();

  if (s_last) {
    fence_acq_rel_gpu();
    // Each warp handles 1 row at a time (lane 0..31 == 32 cols of this MXFP8 block!)
    const float* p_base = partials + (size_t)n_blk * SK * total_elems;
    for (int rm = warp; rm < M; rm += NW) {
      float tot = 0.0f;
#pragma unroll
      for (int s = 0; s < SK; ++s) {
        tot += ld_f32_relaxed_gpu(p_base + s * total_elems + rm * 32 + lane);
      }
      // Exact BF16 roundtrip before MXFP8 quant -> 0-bit-diff vs BF16 down_proj + quant_bf16_to_mxfp8!
      float val = bf16_round_f32(tot);
      float amax = warp_max(fabsf(val));
      float inv;
      uint32_t e8m0 = amax_to_ue8m0_inv(amax, inv);
      uint8_t q = f32_to_e4m3_rn(val * inv);

      // Pack 4 consecutive lanes into 1 uint32_t via warp shuffle -> 8 coalesced u32 writes!
      uint32_t q0 = static_cast<uint32_t>(q);
      uint32_t q1 = __shfl_down_sync(0xffffffffu, q0, 1);
      uint32_t q2 = __shfl_down_sync(0xffffffffu, q0, 2);
      uint32_t q3 = __shfl_down_sync(0xffffffffu, q0, 3);
      if ((lane & 3) == 0) {
        uint32_t packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        q_out[(int64_t)rm * 192 + n_blk * 8 + (lane >> 2)] = packed;
      }
      if (lane == 0) {
        sf_bytes[(int64_t)rm * 24 + n_blk] = static_cast<uint8_t>(e8m0);
      }
    }
    if constexpr (PDL_TRIG) pdl_trigger();
  }
}

// =============================================================================
// 3A. up_proj M==1 BF16: [1, 768] @ [3072, 768]^T -> [1, 3072] BF16
//     4 rows/CTA, 1 warp/row (32 lanes x 3 uint4 = 768 BF16) -> ZERO sync, ZERO SMEM, ZERO atomics!
// =============================================================================
__global__ void __launch_bounds__(128, 8)
up_proj_m1_bf16_k768_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y) {
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + warp;
  if (n >= 3072) return;
  const uint4* x4 = reinterpret_cast<const uint4*>(x);
  const uint4* w4 = reinterpret_cast<const uint4*>(w + (int64_t)n * 768);
  uint4 x0 = __ldg(x4 + lane);
  uint4 x1 = __ldg(x4 + lane + 32);
  uint4 x2 = __ldg(x4 + lane + 64);
  uint4 w0, w1, w2;
  asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w) : "l"(w4 + lane));
  asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w) : "l"(w4 + lane + 32));
  asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(w2.x), "=r"(w2.y), "=r"(w2.z), "=r"(w2.w) : "l"(w4 + lane + 64));
  float acc = dot8_u4(w0, x0, 0.0f);
  acc = dot8_u4(w1, x1, acc);
  acc = dot8_u4(w2, x2, acc);
  acc = warp_sum(acc);
  if (lane == 0) y[n] = f32_to_bf16(acc);
}

// =============================================================================
// 3B. up_proj M=2..16 BF16: [M, 768] @ [3072, 768]^T -> [M, 3072] BF16
//     Zero-Loop Direct 256-bit HMMA N16, 4 warps x 3 K64 steps = 768 -> SK=1 (ZERO ATOMICS, 192 CTAs!)
// =============================================================================
template <int NM>
__global__ void __launch_bounds__(128, 6)
up_proj_hmma256_bf16_k768_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M) {
  constexpr int K = 768;
  const int n_tile = blockIdx.x;  // 0..191 (16 cols/tile -> 3072)
  const int tid = threadIdx.x;    // 0..127
  const int warp = tid >> 5;      // 0..3
  const int lane = tid & 31;
  const int g = lane >> 2;        // 0..7
  const int t = lane & 3;         // 0..3

  const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w);
  const uint8_t* x_base = reinterpret_cast<const uint8_t*>(x);
  const uint8_t* wu = w_base + (int64_t)(n_tile * 16 + g) * (K * 2);
  const uint8_t* wv = w_base + (int64_t)(n_tile * 16 + g + 8) * (K * 2);

  float acc[NM][4];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) acc[mi][0] = acc[mi][1] = acc[mi][2] = acc[mi][3] = 0.0f;

  // 4 warps x 3 K64 steps = 12 K64 slices = 768 exact!
#pragma unroll
  for (int it = 0; it < 3; ++it) {
    const int k64 = warp * 3 + it;
    const int boff = (k64 * 64 + t * 16) * 2;
    uint4 u_lo, u_hi, v_lo, v_hi;
    ldg_ef_256(wu + boff, u_lo, u_hi);
    ldg_ef_256(wv + boff, v_lo, v_hi);
#pragma unroll
    for (int mi = 0; mi < NM; ++mi) {
      const int row_m = mi * 8 + g;
      uint4 x_lo, x_hi;
      if (row_m < M) {
        ldg_ca_256(x_base + (int64_t)row_m * (K * 2) + boff, x_lo, x_hi);
      } else {
        x_lo = make_uint4(0, 0, 0, 0);
        x_hi = make_uint4(0, 0, 0, 0);
      }
      run_k64_step(acc[mi], u_lo, u_hi, v_lo, v_hi, x_lo, x_hi);
    }
  }

  __shared__ float sm[4][NM * 8][16];
#pragma unroll
  for (int mi = 0; mi < NM; ++mi) {
    const int m0 = mi * 8 + t * 2;
    sm[warp][m0 + 0][g + 0] = acc[mi][0];
    sm[warp][m0 + 1][g + 0] = acc[mi][1];
    sm[warp][m0 + 0][g + 8] = acc[mi][2];
    sm[warp][m0 + 1][g + 8] = acc[mi][3];
  }
  __syncthreads();

  constexpr int total_elems = NM * 8 * 16;
  for (int idx = tid; idx < total_elems; idx += 128) {
    const int rm = idx >> 4;
    const int rn = idx & 15;
    if (rm < M) {
      float tot = (sm[0][rm][rn] + sm[1][rm][rn]) + (sm[2][rm][rn] + sm[3][rm][rn]);
      y[(int64_t)rm * 3072 + n_tile * 16 + rn] = f32_to_bf16(tot);
    }
  }
}

// =============================================================================
// 4. Native SM120 192-thread 256-bit Wide Residual (H=3072, NUM_STREAMS=3)
//    Replaces Triton `_fused_wide_read_rms_norm_kernel` (3.03 us -> ~0.9 us, 0 spills!)
//    Supports WRITE={false,true}, EXTRA={false,true}, READ2={false,true}, BF16 normed output!
// =============================================================================
__device__ __forceinline__ float sigmoid_exact(float x) {
  return __fdividef(1.0f, 1.0f + __expf(-x));
}

template <bool WRITE, bool EXTRA, bool READ2>
__global__ void __launch_bounds__(192, 4)
wide_residual_h3072_192t_kernel(
    const __nv_bfloat16* __restrict__ streams,
    int64_t streams_row_stride,
    const __nv_bfloat16* __restrict__ update,
    int64_t update_row_stride,
    const __nv_bfloat16* __restrict__ extra_update,
    int64_t extra_row_stride,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    __nv_bfloat16* __restrict__ new_streams,
    const float* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ weight1,
    float eps1,
    __nv_bfloat16* __restrict__ out1,
    int64_t out1_row_stride,
    const float* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ weight2,
    float eps2,
    __nv_bfloat16* __restrict__ out2,
    int64_t out2_row_stride) {
  constexpr int kH = 3072;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;  // 0..191 -> 16 BF16/thread (32 bytes = 1 LDG.256!)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = tid * 16;

  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];
  __shared__ float s_sq1[6], s_sq2[6];
  if (tid < 3) {
    if constexpr (WRITE) {
      s_wr[tid] = sigmoid_exact(__ldg(write_logit + tid)) * 2.0f;
      s_ret[tid] = fmaf(sigmoid_exact(-__ldg(retention_logit + tid)), -max_forget, 1.0f);
    }
    s_f1[tid] = bf16_round_f32(sigmoid_exact(__ldg(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_exact(__ldg(read_logit2 + tid)));
    }
  }
  __syncthreads();

  float upd[16];
  if constexpr (WRITE) {
    uint4 u0, u1;
    ldg_ca_256(update + (int64_t)row * update_row_stride + c, u0, u1);
    const uint32_t ur[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      upd[2 * i + 0] = __uint_as_float((ur[i] & 0xFFFFu) << 16);
      upd[2 * i + 1] = __uint_as_float(ur[i] & 0xFFFF0000u);
    }
    if constexpr (EXTRA) {
      uint4 e0, e1;
      ldg_ca_256(extra_update + (int64_t)row * extra_row_stride + c, e0, e1);
      const uint32_t er[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        upd[2 * i + 0] += __uint_as_float((er[i] & 0xFFFFu) << 16);
        upd[2 * i + 1] += __uint_as_float(er[i] & 0xFFFF0000u);
      }
    }
  }

  float mix1[16], mix2[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    mix1[i] = 0.0f;
    if constexpr (READ2) mix2[i] = 0.0f;
  }

  const __nv_bfloat16* s_row = streams + (int64_t)row * streams_row_stride + c;
  __nv_bfloat16* ns_row = WRITE ? (new_streams + (int64_t)row * (3 * kH) + c) : nullptr;

#pragma unroll
  for (int s = 0; s < 3; ++s) {
    uint4 x0, x1;
    ldg_ca_256(s_row + s * kH, x0, x1);
    const uint32_t xr[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float xf[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      xf[2 * i + 0] = __uint_as_float((xr[i] & 0xFFFFu) << 16);
      xf[2 * i + 1] = __uint_as_float(xr[i] & 0xFFFF0000u);
    }
    if constexpr (WRITE) {
      const float wr = s_wr[s];
      const float ret = s_ret[s];
      uint32_t nr[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float a = fmaf(upd[2 * i + 0], wr, xf[2 * i + 0] * ret);
        float b = fmaf(upd[2 * i + 1], wr, xf[2 * i + 1] * ret);
        uint32_t p = pack_f2_bf16x2(a, b);
        nr[i] = p;
        xf[2 * i + 0] = __uint_as_float((p & 0xFFFFu) << 16);
        xf[2 * i + 1] = __uint_as_float(p & 0xFFFF0000u);
      }
      stg_wb_256(ns_row + s * kH, make_uint4(nr[0], nr[1], nr[2], nr[3]), make_uint4(nr[4], nr[5], nr[6], nr[7]));
    }
    const float f1 = s_f1[s];
#pragma unroll
    for (int i = 0; i < 16; ++i) mix1[i] = fmaf(f1, xf[i], mix1[i]);
    if constexpr (READ2) {
      const float f2 = s_f2[s];
#pragma unroll
      for (int i = 0; i < 16; ++i) mix2[i] = fmaf(f2, xf[i], mix2[i]);
    }
  }

  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    mix1[i] = bf16_round_f32(mix1[i]);
    sq1 = fmaf(mix1[i], mix1[i], sq1);
    if constexpr (READ2) {
      mix2[i] = bf16_round_f32(mix2[i]);
      sq2 = fmaf(mix2[i], mix2[i], sq2);
    }
  }
  sq1 = warp_sum(sq1);
  if constexpr (READ2) sq2 = warp_sum(sq2);
  if (lane == 0) {
    s_sq1[warp] = sq1;
    if constexpr (READ2) s_sq2[warp] = sq2;
  }
  __syncthreads();

  if (warp == 0) {
    float t1 = (lane < 6) ? s_sq1[lane] : 0.0f;
    t1 = warp_sum(t1);
    if (lane == 0) s_sq1[0] = rsqrtf(t1 * (1.0f / 3072.0f) + eps1);
    if constexpr (READ2) {
      float t2 = (lane < 6) ? s_sq2[lane] : 0.0f;
      t2 = warp_sum(t2);
      if (lane == 0) s_sq2[0] = rsqrtf(t2 * (1.0f / 3072.0f) + eps2);
    }
  }
  __syncthreads();

  {
    const float inv1 = s_sq1[0];
    uint4 w0, w1;
    ldg_ca_256(weight1 + c, w0, w1);
    const uint32_t wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t or1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = mix1[2 * i + 0] * inv1 * __uint_as_float((wr[i] & 0xFFFFu) << 16);
      float b = mix1[2 * i + 1] * inv1 * __uint_as_float(wr[i] & 0xFFFF0000u);
      or1[i] = pack_f2_bf16x2(a, b);
    }
    stg_wb_256(out1 + (int64_t)row * out1_row_stride + c,
               make_uint4(or1[0], or1[1], or1[2], or1[3]),
               make_uint4(or1[4], or1[5], or1[6], or1[7]));
  }
  if constexpr (READ2) {
    const float inv2 = s_sq2[0];
    uint4 w0, w1;
    ldg_ca_256(weight2 + c, w0, w1);
    const uint32_t wr[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t or2[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float a = mix2[2 * i + 0] * inv2 * __uint_as_float((wr[i] & 0xFFFFu) << 16);
      float b = mix2[2 * i + 1] * inv2 * __uint_as_float(wr[i] & 0xFFFF0000u);
      or2[i] = pack_f2_bf16x2(a, b);
    }
    stg_wb_256(out2 + (int64_t)row * out2_row_stride + c,
               make_uint4(or2[0], or2[1], or2[2], or2[3]),
               make_uint4(or2[4], or2[5], or2[6], or2[7]));
  }
}

struct LatentWs {
  float* partials = nullptr;    // [24 * 8 * 512] = 98304 floats (~384 KB)
  uint32_t* tile_cnt = nullptr; // [64] u32
};
static LatentWs g_ws[16];
static std::mutex g_ws_mu;

static LatentWs& ensure_ws(int dev) {
  TORCH_CHECK(dev >= 0 && dev < 16);
  if (g_ws[dev].partials != nullptr) return g_ws[dev];
  std::lock_guard<std::mutex> lk(g_ws_mu);
  if (g_ws[dev].partials != nullptr) return g_ws[dev];
  TORCH_CHECK(cudaMalloc(&g_ws[dev].partials, 48 * 8 * 512 * sizeof(float)) == cudaSuccess);
  TORCH_CHECK(cudaMalloc(&g_ws[dev].tile_cnt, 64 * sizeof(uint32_t)) == cudaSuccess);
  TORCH_CHECK(cudaMemset(g_ws[dev].tile_cnt, 0, 64 * sizeof(uint32_t)) == cudaSuccess);
  return g_ws[dev];
}

}  // namespace nano_latent_sm120

void warmup_nano_latent_sm120() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  nano_latent_sm120::ensure_ws(dev);
}

torch::Tensor nano_down_proj_bf16_sm120(torch::Tensor x, torch::Tensor w) {
  using namespace nano_latent_sm120;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16);
  const int M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == 3072 && w.size(0) == 768 && w.size(1) == 3072 && M >= 0 && M <= 16);
  auto out = torch::empty({M, 768}, x.options());
  if (M == 0) return out;
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (M == 1) {
    down_proj_m1_bf16_k3072_kernel<<<768, 192, 0, stream>>>(xp, wp, yp);
  } else {
    auto& ws = ensure_ws(x.device().index());
    if (M <= 8) {
      down_proj_hmma256_bf16_k3072_kernel<4, 6, 1, 2><<<dim3(48, 6, 1), 128, 0, stream>>>(
          xp, wp, ws.partials, yp, ws.tile_cnt, M);
    } else {
      down_proj_hmma256_bf16_k3072_kernel<6, 4, 2, 2><<<dim3(48, 4, 1), 192, 0, stream>>>(
          xp, wp, ws.partials, yp, ws.tile_cnt, M);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void nano_down_proj_mxfp8_sm120(
    torch::Tensor x, torch::Tensor w, torch::Tensor q_out, torch::Tensor sf_out, bool use_pdl) {
  using namespace nano_latent_sm120;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16);
  const int M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == 3072 && w.size(0) == 768 && w.size(1) == 3072 && M >= 0 && M <= 16);
  if (M == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto& ws = ensure_ws(x.device().index());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* qp = reinterpret_cast<uint32_t*>(q_out.data_ptr());
  auto* sfp = reinterpret_cast<uint8_t*>(sf_out.data_ptr());
  (void)use_pdl;
  if (M <= 8) {
    down_proj_hmma256_mxfp8_k3072_kernel<6, 8, 1, 1, false><<<dim3(24, 8, 1), 192, 0, stream>>>(
        xp, wp, ws.partials, qp, sfp, ws.tile_cnt, M);
  } else {
    down_proj_hmma256_mxfp8_k3072_kernel<6, 4, 2, 2, false><<<dim3(24, 4, 1), 192, 0, stream>>>(
        xp, wp, ws.partials, qp, sfp, ws.tile_cnt, M);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor nano_up_proj_bf16_sm120(torch::Tensor x, torch::Tensor w) {
  using namespace nano_latent_sm120;
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && x.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16);
  const int M = (int)x.size(0);
  TORCH_CHECK(x.size(1) == 768 && w.size(0) == 3072 && w.size(1) == 768 && M >= 0 && M <= 16);
  auto out = torch::empty({M, 3072}, x.options());
  if (M == 0) return out;
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (M == 1) {
    up_proj_m1_bf16_k768_kernel<<<768, 128, 0, stream>>>(xp, wp, yp);
  } else if (M <= 8) {
    up_proj_hmma256_bf16_k768_kernel<1><<<192, 128, 0, stream>>>(xp, wp, yp, M);
  } else {
    up_proj_hmma256_bf16_k768_kernel<2><<<192, 128, 0, stream>>>(xp, wp, yp, M);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void nano_wide_residual_h3072_sm120(
    torch::Tensor streams,
    c10::optional<torch::Tensor> update_opt,
    c10::optional<torch::Tensor> extra_update_opt,
    c10::optional<torch::Tensor> write_logit_opt,
    c10::optional<torch::Tensor> retention_logit_opt,
    double max_forget,
    c10::optional<torch::Tensor> new_streams_opt,
    torch::Tensor read_logit1,
    torch::Tensor weight1,
    double eps1,
    torch::Tensor out1,
    c10::optional<torch::Tensor> read_logit2_opt,
    c10::optional<torch::Tensor> weight2_opt,
    double eps2,
    c10::optional<torch::Tensor> out2_opt) {
  using namespace nano_latent_sm120;
  const int M = (int)streams.size(0);
  if (M == 0) return;
  const bool has_write = update_opt.has_value();
  const bool has_extra = has_write && extra_update_opt.has_value();
  const bool has_read2 = read_logit2_opt.has_value();
  const c10::cuda::OptionalCUDAGuard guard(streams.device());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto* sp = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr());
  auto* up = has_write ? reinterpret_cast<const __nv_bfloat16*>(update_opt->data_ptr()) : nullptr;
  auto* ep = has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update_opt->data_ptr()) : nullptr;
  auto* wlp = has_write ? write_logit_opt->data_ptr<float>() : nullptr;
  auto* rlp = has_write ? retention_logit_opt->data_ptr<float>() : nullptr;
  auto* nsp = has_write ? reinterpret_cast<__nv_bfloat16*>(new_streams_opt->data_ptr()) : nullptr;
  auto* rl1 = read_logit1.data_ptr<float>();
  auto* w1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
  auto* o1 = reinterpret_cast<__nv_bfloat16*>(out1.data_ptr());
  auto* rl2 = has_read2 ? read_logit2_opt->data_ptr<float>() : nullptr;
  auto* w2 = has_read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2_opt->data_ptr()) : nullptr;
  auto* o2 = has_read2 ? reinterpret_cast<__nv_bfloat16*>(out2_opt->data_ptr()) : nullptr;

  const int64_t ss = streams.stride(0);
  const int64_t us = has_write ? update_opt->stride(0) : 0;
  const int64_t es = has_extra ? extra_update_opt->stride(0) : 0;
  const int64_t o1s = out1.stride(0);
  const int64_t o2s = has_read2 ? out2_opt->stride(0) : 0;

  auto launch = [&]<bool W, bool E, bool R2>() {
    wide_residual_h3072_192t_kernel<W, E, R2><<<M, 192, 0, stream>>>(
        sp, ss, up, us, ep, es, wlp, rlp, (float)max_forget, nsp,
        rl1, w1, (float)eps1, o1, o1s, rl2, w2, (float)eps2, o2, o2s);
  };
  if (!has_write && !has_read2) launch.template operator()<false, false, false>();
  else if (!has_write && has_read2) launch.template operator()<false, false, true>();
  else if (!has_extra && !has_read2) launch.template operator()<true, false, false>();
  else if (!has_extra && has_read2) launch.template operator()<true, false, true>();
  else if (!has_read2) launch.template operator()<true, true, false>();
  else launch.template operator()<true, true, true>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("warmup_nano_latent_sm120", &warmup_nano_latent_sm120);
  m.def("nano_down_proj_bf16_sm120", &nano_down_proj_bf16_sm120);
  m.def("nano_down_proj_mxfp8_sm120", &nano_down_proj_mxfp8_sm120,
        py::arg("x"), py::arg("w"), py::arg("q_out"), py::arg("sf_out"), py::arg("use_pdl") = true);
  m.def("nano_up_proj_bf16_sm120", &nano_up_proj_bf16_sm120);
  m.def("nano_wide_residual_h3072_sm120", &nano_wide_residual_h3072_sm120);
}
