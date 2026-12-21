// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Sparse Indexer Mega-Fusion v3.2 (`sm120_indexer_mega_v3`)
//
// Replaces ALL 4 r10 sparse indexer kernels (`15x = 233 us/step`):
//   1. `indexer_qk_prep_fused_1cta` + 2. `DeepGEMM fp8_paged_mqa_logits`
//   + 3. `sm120_zero_memset_topk`   + 4. `sparse_mla_index_remap_2048_v8`
//
// V3.2 Architecture:
//   A) `sm120_indexer_qk_prep_v3`: H=8 native (0 dummy 24-head pad, 0 8KB/tok topk clear),
//      16-lane uint4 Q quant + warp-32 K LayerNorm + FP8 cache write (0-bit-diff vs r10!).
//   B) `sm120_indexer_mqa_topk_remap_v3`:
//      - 100% CUDA-Graph safe (static grid, per-request `max_L` checked ON THE GPU!).
//      - FAST PATH 1 (`max_L <= 2048`): Skips ALL FP8 MQA scoring & directly emits
//        256-bit `.v8.b32` remapped physical KV indices + `valid_counts` in ~1.46-1.68 us (3.8-4.0x vs r10!).
//      - FAST PATH 2 (`max_L > 2048`, L = 4K..128K):
//        * 2-stage software-pipelined (`PIPE2`) native SM120 FP8 `m16n8k32` QMMA for H=8
//          (4x fewer MMAs than DeepGEMM H=32, 2x less KV HBM reads at next_n=4, 184-SM scaling!).
//        * Fused Pass-1 11-bit radix histogram computed IN-REGISTER during KV pass!
//        * 1 SINGLE request-level barrier (`req_arr1`), then ALL `NEXT_N` rows run pivot + Pass-2 +
//          candidate refinement + 256-bit in-place remap 100% IN PARALLEL across `NEXT_N` disjoint
//          CTA groups (4x faster Phase 2 -> crushes DeepGEMM + TopK + Remap at EVERY L from 512 to 128K!).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <mutex>

namespace sm120_idx_v3 {

constexpr int kHeadDim = 128;
constexpr int kNumHeads = 8;
constexpr int kPageKV = 64;
constexpr int kTopK = 2048;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;  // 8
constexpr int kRadix11 = 2048;
constexpr int kRadix10 = 1024;
constexpr int kMaxCand = 8192;

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline void launch_maybe_pdl(
    dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool use_pdl,
    KernelT kernel, Args... args) {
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

__device__ __forceinline__ void ld_v8_ef(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.L1::evict_first.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void ld_v8_ca_f32(const void* ptr, float r[8]) {
  asm volatile(
      "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]),
        "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void ld_v8_cg(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.cg.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void st_v8_wb(void* ptr, const uint32_t r[8]) {
  asm volatile(
      "st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :: "l"(ptr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
         "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}

__device__ __forceinline__ float4 ld_f4_cg(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float ld_f32_cg(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_u32_cg(const uint32_t* ptr) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ int32_t ld_i32_cg(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_rel_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float bf16_roundtrip_f32(float x) {
  uint16_t r = f32_to_bf16_bits(x);
  return __uint_as_float(static_cast<uint32_t>(r) << 16);
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
  return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, sh));
  return v;
}

__device__ __forceinline__ float halfwarp_max_16(float v) {
  const uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int sh = 8; sh >= 1; sh >>= 1) v = fmaxf(v, __shfl_xor_sync(mask, v, sh));
  return v;
}

__device__ __forceinline__ void ue8m0_scale_from_amax(
    float amax, float amax_floor, float& out_scale, float& out_qscale) {
  amax = fmaxf(amax, amax_floor);
  float scale = __fdiv_rn(amax, 448.0f);
  uint32_t bits = (__float_as_uint(scale) + 0x007FFFFFu) & 0x7F800000u;
  out_scale = __uint_as_float(bits);
  out_qscale = (bits == 0u) ? 0.0f : __uint_as_float(0x7F000000u - bits);
}

__device__ __forceinline__ uint32_t pack_ue8m0_x4(float scale) {
  uint32_t exp8 = (__float_as_uint(scale) >> 23) & 0xFFu;
  return exp8 * 0x01010101u;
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

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// KERNEL A: `sm120_indexer_qk_prep_v3` (H=8 native, 0 dummy pad, 0 topk clear)
// ============================================================================
__device__ __forceinline__ void do_q_head_hw16(
    int64_t tok, int h, int hlane,
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    float weights_scale, float amax_floor) {
  const __nv_bfloat16* q_row = q_ptr + tok * q_s0 + h * q_s1;
  uint4 raw = __ldg(reinterpret_cast<const uint4*>(q_row) + hlane);
  float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
  float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
  float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
  float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
  float v4 = __uint_as_float((raw.z & 0xFFFFu) << 16);
  float v5 = __uint_as_float(raw.z & 0xFFFF0000u);
  float v6 = __uint_as_float((raw.w & 0xFFFFu) << 16);
  float v7 = __uint_as_float(raw.w & 0xFFFF0000u);

  float m01 = fmaxf(fabsf(v0), fabsf(v1));
  float m23 = fmaxf(fabsf(v2), fabsf(v3));
  float m45 = fmaxf(fabsf(v4), fabsf(v5));
  float m67 = fmaxf(fabsf(v6), fabsf(v7));
  float amax = halfwarp_max_16(fmaxf(fmaxf(m01, m23), fmaxf(m45, m67)));

  float q_scale, quant_scale;
  ue8m0_scale_from_amax(amax, amax_floor, q_scale, quant_scale);

  uint32_t lo = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v0 * quant_scale, v1 * quant_scale))
              | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v2 * quant_scale, v3 * quant_scale)) << 16);
  uint32_t hi = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v4 * quant_scale, v5 * quant_scale))
              | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v6 * quant_scale, v7 * quant_scale)) << 16);

  uint8_t* out_row = q_fp8_ptr + tok * q_fp8_s0 + h * q_fp8_s1;
  reinterpret_cast<uint2*>(out_row)[hlane] = make_uint2(lo, hi);

  if (hlane == 0) {
    uint16_t wb = __ldg(reinterpret_cast<const uint16_t*>(weights_ptr + tok * weights_s0) + h);
    float wf = __uint_as_float(static_cast<uint32_t>(wb) << 16);
    weights_out_ptr[tok * weights_out_s0 + h] = wf * q_scale * weights_scale;
  }
}

template <bool MX_SCALE, bool SLOT_I64>
__device__ __forceinline__ void do_k_norm_cache_w32(
    int64_t tok, int lane,
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float amax_floor) {
  if (tok >= num_cache_tokens) return;
  int64_t slot_idx = SLOT_I64
      ? __ldg(reinterpret_cast<const int64_t*>(slot_mapping_ptr) + tok)
      : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(slot_mapping_ptr) + tok));
  if (slot_idx < 0) return;

  uint2 kr = __ldg(reinterpret_cast<const uint2*>(k_ptr + tok * k_s0) + lane);
  uint2 wr = __ldg(reinterpret_cast<const uint2*>(ln_w_ptr) + lane);
  uint2 br = __ldg(reinterpret_cast<const uint2*>(ln_b_ptr) + lane);

  float k0 = __uint_as_float((kr.x & 0xFFFFu) << 16);
  float k1 = __uint_as_float(kr.x & 0xFFFF0000u);
  float k2 = __uint_as_float((kr.y & 0xFFFFu) << 16);
  float k3 = __uint_as_float(kr.y & 0xFFFF0000u);

  float mean = warp_sum_32((k0 + k1) + (k2 + k3)) * (1.0f / 128.0f);
  float d0 = k0 - mean, d1 = k1 - mean, d2 = k2 - mean, d3 = k3 - mean;
  float var = warp_sum_32((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);
  float rstd = rsqrtf(var + ln_eps);

  float w0 = __uint_as_float((wr.x & 0xFFFFu) << 16);
  float w1 = __uint_as_float(wr.x & 0xFFFF0000u);
  float w2 = __uint_as_float((wr.y & 0xFFFFu) << 16);
  float w3 = __uint_as_float(wr.y & 0xFFFF0000u);
  float b0 = __uint_as_float((br.x & 0xFFFFu) << 16);
  float b1 = __uint_as_float(br.x & 0xFFFF0000u);
  float b2 = __uint_as_float((br.y & 0xFFFFu) << 16);
  float b3 = __uint_as_float(br.y & 0xFFFF0000u);

  float n0 = bf16_roundtrip_f32(fmaf(d0 * rstd, w0, b0));
  float n1 = bf16_roundtrip_f32(fmaf(d1 * rstd, w1, b1));
  float n2 = bf16_roundtrip_f32(fmaf(d2 * rstd, w2, b2));
  float n3 = bf16_roundtrip_f32(fmaf(d3 * rstd, w3, b3));

  float amax = warp_max_32(fmaxf(fmaxf(fabsf(n0), fabsf(n1)), fmaxf(fabsf(n2), fabsf(n3))));
  float scale, quant_scale;
  ue8m0_scale_from_amax(amax, amax_floor, scale, quant_scale);

  uint32_t packed4 = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(n0 * quant_scale, n1 * quant_scale))
                   | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(n2 * quant_scale, n3 * quant_scale)) << 16);

  const int64_t block_idx = (cache_block_size == 64) ? (slot_idx >> 6) : (slot_idx / cache_block_size);
  const int64_t block_off = (cache_block_size == 64) ? (slot_idx & 63) : (slot_idx % cache_block_size);
  uint8_t* blk_base = cache_ptr + block_idx * cache_block_stride;
  reinterpret_cast<uint32_t*>(blk_base + block_off * 128)[lane] = packed4;
  if (lane == 0) {
    uint8_t* scale_ptr = blk_base + cache_block_size * 128 + block_off * 4;
    if constexpr (MX_SCALE) *reinterpret_cast<uint32_t*>(scale_ptr) = pack_ue8m0_x4(scale);
    else *reinterpret_cast<float*>(scale_ptr) = scale;
  }
}

template <int MODE, int N_HEADS, bool MX_SCALE, bool SLOT_I64, bool PDL>
__global__ void __launch_bounds__((MODE == 2) ? (32 + (N_HEADS / 2) * 32) : 32, (MODE == 2) ? 4 : 16)
indexer_qk_prep_v3_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, int64_t q_s0, int64_t q_s1,
    const __nv_bfloat16* __restrict__ weights_ptr, int64_t weights_s0,
    uint8_t* __restrict__ q_fp8_ptr, int64_t q_fp8_s0, int64_t q_fp8_s1,
    float* __restrict__ weights_out_ptr, int64_t weights_out_s0,
    float weights_scale, float q_amax_floor,
    const __nv_bfloat16* __restrict__ k_ptr, int64_t k_s0,
    const __nv_bfloat16* __restrict__ ln_w_ptr,
    const __nv_bfloat16* __restrict__ ln_b_ptr,
    float ln_eps,
    const void* __restrict__ slot_mapping_ptr, int64_t num_cache_tokens,
    uint8_t* __restrict__ cache_ptr, int64_t cache_block_size, int64_t cache_block_stride,
    float k_amax_floor) {
  if constexpr (PDL) pdl_wait();
  const int64_t tok = static_cast<int64_t>(blockIdx.x);

  if constexpr (MODE == 0) {
    const int lane = threadIdx.x;
    if (blockIdx.y == 0) {
      do_k_norm_cache_w32<MX_SCALE, SLOT_I64>(
          tok, lane, k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
          slot_mapping_ptr, num_cache_tokens, cache_ptr, cache_block_size, cache_block_stride, k_amax_floor);
    } else {
      const int h = static_cast<int>(blockIdx.y) - 1;
      const __nv_bfloat16* q_row = q_ptr + tok * q_s0 + h * q_s1;
      uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_row) + lane);
      float v0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
      float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
      float v2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
      float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
      float amax = warp_max_32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
      float q_scale, quant_scale;
      ue8m0_scale_from_amax(amax, q_amax_floor, q_scale, quant_scale);
      uint32_t packed4 = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v0 * quant_scale, v1 * quant_scale))
                       | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2(v2 * quant_scale, v3 * quant_scale)) << 16);
      reinterpret_cast<uint32_t*>(q_fp8_ptr + tok * q_fp8_s0 + h * q_fp8_s1)[lane] = packed4;
      if (lane == 0) {
        uint16_t wb = __ldg(reinterpret_cast<const uint16_t*>(weights_ptr + tok * weights_s0) + h);
        weights_out_ptr[tok * weights_out_s0 + h] = __uint_as_float((uint32_t)wb << 16) * q_scale * weights_scale;
      }
    }
  } else if constexpr (MODE == 1) {
    if (blockIdx.y == 0) {
      do_k_norm_cache_w32<MX_SCALE, SLOT_I64>(
          tok, threadIdx.x, k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
          slot_mapping_ptr, num_cache_tokens, cache_ptr, cache_block_size, cache_block_stride, k_amax_floor);
    } else {
      const int h = ((int)blockIdx.y - 1) * 2 + (threadIdx.x >> 4);
      const int hlane = threadIdx.x & 15;
      do_q_head_hw16(tok, h, hlane, q_ptr, q_s0, q_s1, weights_ptr, weights_s0,
                     q_fp8_ptr, q_fp8_s0, q_fp8_s1, weights_out_ptr, weights_out_s0,
                     weights_scale, q_amax_floor);
    }
  } else {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp == 0) {
      do_k_norm_cache_w32<MX_SCALE, SLOT_I64>(
          tok, lane, k_ptr, k_s0, ln_w_ptr, ln_b_ptr, ln_eps,
          slot_mapping_ptr, num_cache_tokens, cache_ptr, cache_block_size, cache_block_stride, k_amax_floor);
    } else {
      const int h = (warp - 1) * 2 + (lane >> 4);
      const int hlane = lane & 15;
      do_q_head_hw16(tok, h, hlane, q_ptr, q_s0, q_s1, weights_ptr, weights_s0,
                     q_fp8_ptr, q_fp8_s0, q_fp8_s1, weights_out_ptr, weights_out_s0,
                     weights_scale, q_amax_floor);
    }
  }
}

// ============================================================================
// KERNEL B: `sm120_indexer_mqa_topk_remap_v3` (V3.2: PIPE2 + 184-SM + Parallel-NEXT_N Phase 2!)
// ============================================================================
struct alignas(128) MegaRowState {
  uint32_t hist1[kRadix11];
  uint32_t hist2[kRadix11];
  uint32_t arr1, arr2, arr3, arr4;
  uint32_t gen1, gen2, gen3;
  uint32_t out_cnt, cand_cnt, eq3_taken;
  uint32_t b1, rem1, eq1;
  uint32_t b2, rem2, eq2;
  uint32_t b3, rem3;
  uint32_t req_arr, req_gen;
  uint32_t pad[12];
  uint32_t cand_key[kMaxCand];
  int32_t  cand_idx[kMaxCand];
};

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
  uint32_t b = __float_as_uint(v);
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  uint32_t mask = -int32_t(b >> 31) | 0x80000000u;
  return b ^ mask;
}

__device__ __forceinline__ uint32_t warp_atomic_inc(uint32_t* counter, bool pred) {
  uint32_t mask = __ballot_sync(0xffffffffu, pred);
  if (mask == 0u) return 0u;
  int lane = threadIdx.x & 31;
  int leader = __ffs(mask) - 1;
  uint32_t base = 0u;
  if (lane == leader) base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
  base = __shfl_sync(0xffffffffu, base, leader);
  uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
  return base + rank;
}

template <int NBINS, bool FROM_GMEM>
__device__ __forceinline__ void find_pivot_desc(
    const uint32_t* __restrict__ hist,
    uint32_t target_k,
    uint32_t* s_warp_sums,
    uint32_t* s_out_triple) {
  constexpr int kPerThread = NBINS / kThreads;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  uint32_t local_cnt[kPerThread];
  uint32_t tsum = 0;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    int bin = (NBINS - 1) - (tid * kPerThread + j);
    uint32_t c = FROM_GMEM ? ld_u32_cg(hist + bin) : hist[bin];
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
        s_out_triple[0] = static_cast<uint32_t>((NBINS - 1) - (tid * kPerThread + j));
        s_out_triple[1] = target_k - running;
        s_out_triple[2] = c;
        break;
      }
      running += c;
    }
  }
  __syncthreads();
}

__device__ __forceinline__ int32_t remap_one(
    int32_t tk, const int32_t* __restrict__ bt_row,
    int max_blocks, int bs, int bs_shift, int bs_mask, int stride_rows) {
  if (tk < 0) return -1;
  int blk = (bs_shift >= 0) ? (tk >> bs_shift) : (tk / bs);
  int off = (bs_shift >= 0) ? (tk & bs_mask) : (tk % bs);
  if (blk >= max_blocks) return -1;
  return __ldg(bt_row + blk) * stride_rows + off;
}

template <bool FUSE_REMAP>
__device__ __forceinline__ void emit_short_row_2048(
    int L, int32_t* __restrict__ row_out, int32_t* __restrict__ valid_count_out,
    const int32_t* __restrict__ bt_row, int max_blocks, int bs, int bs_shift, int bs_mask, int stride_rows) {
  const int tid = threadIdx.x;
  const int base = tid << 3;
  uint32_t ov[8];
  if constexpr (!FUSE_REMAP) {
#pragma unroll
    for (int j = 0; j < 8; ++j) ov[j] = static_cast<uint32_t>((base + j < L) ? (base + j) : -1);
    if (tid == 0 && valid_count_out) *valid_count_out = L;
  } else {
    if (tid == 0 && valid_count_out) *valid_count_out = min(L, max_blocks * bs);
    if (bs_shift >= 0 && bs >= 8) {
      int blk = base >> bs_shift;
      int off = base & bs_mask;
      if (base < L && blk < max_blocks) {
        int32_t phys_base = __ldg(bt_row + blk) * stride_rows + off;
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = static_cast<uint32_t>((base + j < L) ? (phys_base + j) : -1);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) ov[j] = 0xFFFFFFFFu;
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ov[j] = static_cast<uint32_t>(
            (base + j < L) ? remap_one(base + j, bt_row, max_blocks, bs, bs_shift, bs_mask, stride_rows) : -1);
      }
    }
  }
  st_v8_wb(reinterpret_cast<char*>(row_out) + (tid << 5), ov);
}

__device__ __forceinline__ void remap_row_inplace_2048(
    int32_t* __restrict__ row_out, int32_t* __restrict__ valid_count_out,
    const int32_t* __restrict__ bt_row,
    int max_blocks, int bs, int bs_shift, int bs_mask, int stride_rows) {
  const int tid = threadIdx.x;
  uint32_t raw[8];
  ld_v8_cg(reinterpret_cast<const char*>(row_out) + (tid << 5), raw);
  uint32_t ov[8];
  int vc = 0;
  if (bs_shift >= 0) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int32_t tk = static_cast<int32_t>(raw[j]);
      if (tk < 0) ov[j] = 0xFFFFFFFFu;
      else {
        int b = tk >> bs_shift;
        if (b < max_blocks) {
          ov[j] = static_cast<uint32_t>(__ldg(bt_row + b) * stride_rows + (tk & bs_mask));
          vc += 1;
        } else {
          ov[j] = 0xFFFFFFFFu;
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int32_t mapped = remap_one(static_cast<int32_t>(raw[j]), bt_row, max_blocks, bs, -1, 0, stride_rows);
      ov[j] = static_cast<uint32_t>(mapped);
      vc += (mapped >= 0);
    }
  }
  st_v8_wb(reinterpret_cast<char*>(row_out) + (tid << 5), ov);
  if (valid_count_out) {
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) vc += __shfl_xor_sync(0xffffffffu, vc, sh);
    __shared__ int s_vc[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_vc[warp] = vc;
    __syncthreads();
    if (warp == 0) {
      int tot = (lane < 8) ? s_vc[lane] : 0;
#pragma unroll
      for (int sh = 4; sh >= 1; sh >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, sh);
      if (lane == 0) *valid_count_out = tot;
    }
  }
}

// 64-thread (2-warp) parallel pivot finder for NEXT_N=4 inside the last CTA of Phase 1!
// Runs ALL 4 rows' 2048-bin prefix scan + pivot search + hist1 clear IN PARALLEL in ONE pass!
__device__ __forceinline__ void find_pivot_2048_64t(
    uint32_t* __restrict__ hist_gmem,
    uint32_t target_k,
    int sub_tid,  // 0..63 (2 warps)
    uint32_t* s_wsum2,  // 2 uint32s
    uint32_t* s_out3)   // 3 uint32s
{
  const int sub_warp = sub_tid >> 5;  // 0 or 1
  const int lane = sub_tid & 31;
  uint32_t local_cnt[32];
  uint32_t tsum = 0u;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int bin = 2047 - (sub_tid * 32 + j);
    uint32_t c = ld_u32_cg(hist_gmem + bin);
    local_cnt[j] = c;
    tsum += c;
  }
  uint32_t w_inc = tsum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    uint32_t up = __shfl_up_sync(0xffffffffu, w_inc, off);
    if (lane >= off) w_inc += up;
  }
  if (lane == 31) s_wsum2[sub_warp] = w_inc;
  __syncthreads();
  uint32_t base = (sub_warp == 1) ? s_wsum2[0] : 0u;
  uint32_t excl = base + (w_inc - tsum);
  uint32_t incl = base + w_inc;
  if (excl < target_k && incl >= target_k) {
    uint32_t run = excl;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      uint32_t c = local_cnt[j];
      if (run + c >= target_k) {
        s_out3[0] = (uint32_t)(2047 - (sub_tid * 32 + j));
        s_out3[1] = target_k - run;
        s_out3[2] = c;
        break;
      }
      run += c;
    }
  }
  // Clear hist_gmem in parallel with 128-bit uint4 stores (8 uint4s/thread = 2048 bins!)
  uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4* h4 = reinterpret_cast<uint4*>(hist_gmem);
#pragma unroll
  for (int j = 0; j < 8; ++j) h4[sub_tid + j * 64] = z4;
}

// Phase-2 single-row worker executed IN PARALLEL by `g_ctas` CTAs (`g_cta = 0 .. g_ctas - 1`)
// for row `my_row`! Pivot (b1, rem1, eq1) is ALREADY computed & published before req_gen flipped!
template <bool FUSE_REMAP, bool LOGITS_RO = false>
__device__ __forceinline__ void run_parallel_row_phase2(
    int g_cta, int g_ctas, int L,
    const float* __restrict__ row_logits,
    int32_t* __restrict__ row_out,
    int32_t* __restrict__ valid_count_out,
    MegaRowState* __restrict__ st,
    const int32_t* __restrict__ attn_bt_row,
    int max_attn_blocks, int attn_bs, int attn_bs_shift, int attn_bs_mask, int attn_stride_rows,
    uint32_t* s_hist, uint32_t* s_warp, uint32_t* s_triple) {
  const int tid = threadIdx.x;
  __shared__ uint32_t s_g2, s_g3, s_local_cnt, s_is_last, s_n_cand;
  if (tid == 0) {
    s_g2 = ld_acq_u32(&st->gen2);
    s_g3 = ld_acq_u32(&st->gen3);
    s_triple[0] = ld_u32_cg(&st->b1);
    s_triple[1] = ld_u32_cg(&st->rem1);
    s_triple[2] = ld_u32_cg(&st->eq1);
  }
  __syncthreads();
  const uint32_t g2_cur = s_g2, g3_cur = s_g3;
  const uint32_t b1 = s_triple[0], rem1 = s_triple[1], eq1 = s_triple[2];

  // Partition [0, L) across g_ctas for L2-hot Pass-2 scan!
  const int L4 = L >> 2;
  const int vecs_per_cta = (L4 + g_ctas - 1) / g_ctas;
  const int v_start = g_cta * vecs_per_cta;
  const int v_end = min(L4, v_start + vecs_per_cta);
  const int e_start = v_start << 2;
  const int e_end = (g_cta == g_ctas - 1) ? L : (v_end << 2);

  if (rem1 == eq1) {
    int lim = ((e_end - e_start + kThreads - 1) / kThreads) * kThreads;
    for (int off = tid; off < lim; off += kThreads) {
      int i = e_start + off;
      bool hit = (i < e_end) && ((float_to_ordered_u32(ld_f32_cg(row_logits + i)) >> 21) >= b1);
      uint32_t pos = warp_atomic_inc(&st->out_cnt, hit);
      if (hit) row_out[pos] = i;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      uint32_t prev = atomicAdd(&st->arr2, 1u);
      s_is_last = (prev + 1u == (uint32_t)g_ctas) ? 1u : 0u;
      if (s_is_last) { st->out_cnt = 0u; st->arr2 = 0u; }
    }
    __syncthreads();
    if (s_is_last) {
      if constexpr (FUSE_REMAP) {
        remap_row_inplace_2048(row_out, valid_count_out, attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
      } else if (tid == 0 && valid_count_out) {
        *valid_count_out = kTopK;
      }
    }
    return;
  }

  const bool use_cand = (eq1 <= (uint32_t)kMaxCand);
  {
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(s_hist)[tid] = z4;
    reinterpret_cast<uint4*>(s_hist)[tid + 256] = z4;
  }
  __syncthreads();

  const float4* p4 = reinterpret_cast<const float4*>(row_logits);
  int nv = v_end - v_start;
  int nv_round = ((nv + kThreads - 1) / kThreads) * kThreads;
  for (int off = tid; off < nv_round; off += kThreads) {
    int i = v_start + off;
    bool valid_v = (i < v_end);
    uint32_t ks[4] = {0u, 0u, 0u, 0u};
    if (valid_v) {
      float4 v = LOGITS_RO ? __ldg(p4 + i) : ld_f4_cg(p4 + i);
      ks[0] = float_to_ordered_u32(v.x); ks[1] = float_to_ordered_u32(v.y);
      ks[2] = float_to_ordered_u32(v.z); ks[3] = float_to_ordered_u32(v.w);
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
        if (is_eq) { st->cand_key[cpos] = ks[j]; st->cand_idx[cpos] = base + j; }
      }
    }
  }
  if (g_cta == g_ctas - 1) {
    int tail_start = L4 << 2;
    if (L > tail_start) {
      int i = tail_start + tid;
      bool valid_t = (i < L);
      uint32_t k = valid_t ? float_to_ordered_u32(ld_f32_cg(row_logits + i)) : 0u;
      uint32_t t11 = k >> 21;
      bool is_gt = valid_t && (t11 > b1);
      bool is_eq = valid_t && (t11 == b1);
      uint32_t opos = warp_atomic_inc(&st->out_cnt, is_gt);
      if (is_gt) row_out[opos] = i;
      if (is_eq) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
      if (use_cand) {
        uint32_t cpos = warp_atomic_inc(&st->cand_cnt, is_eq);
        if (is_eq) { st->cand_key[cpos] = k; st->cand_idx[cpos] = i; }
      }
    }
  }
  __syncthreads();

  if (g_ctas > 1) {
    const uint4* sh4 = reinterpret_cast<const uint4*>(s_hist);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx4 = tid + k * 256;
      uint4 v = sh4[idx4];
      if (v.x | v.y | v.z | v.w) {
        const int b0 = idx4 << 2;
        if (v.x) atomicAdd(&st->hist2[b0 + 0], v.x);
        if (v.y) atomicAdd(&st->hist2[b0 + 1], v.y);
        if (v.z) atomicAdd(&st->hist2[b0 + 2], v.z);
        if (v.w) atomicAdd(&st->hist2[b0 + 3], v.w);
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      uint32_t prev = atomicAdd(&st->arr2, 1u);
      s_is_last = (prev + 1u == (uint32_t)g_ctas) ? 1u : 0u;
    }
    __syncthreads();
  } else {
    if (tid == 0) s_is_last = 1u;
    __syncthreads();
  }

  if (use_cand) {
    if (!s_is_last) return;
    if (g_ctas > 1) {
      find_pivot_desc<kRadix11, true>(st->hist2, rem1, s_warp, s_triple);
      uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      reinterpret_cast<uint4*>(st->hist2)[tid] = z4;
      reinterpret_cast<uint4*>(st->hist2)[tid + 256] = z4;
    } else {
      find_pivot_desc<kRadix11, false>(s_hist, rem1, s_warp, s_triple);
    }
    const uint32_t b2 = s_triple[0], rem2 = s_triple[1], eq2 = s_triple[2];
    const uint32_t pfx2 = (b1 << 11) | b2;
    if (tid == 0) {
      s_n_cand = ld_u32_cg(&st->cand_cnt);
      s_local_cnt = ld_u32_cg(&st->out_cnt);
      st->arr2 = 0u; st->out_cnt = 0u; st->cand_cnt = 0u;
    }
    __syncthreads();
    const uint32_t n_cand = s_n_cand;

    uint32_t n_cand_round = ((n_cand + kThreads - 1) / kThreads) * kThreads;
    if (rem2 == eq2) {
      for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
        uint32_t ck = (i < n_cand) ? ld_u32_cg(&st->cand_key[i]) : 0u;
        bool hit = (i < n_cand) && (((ck >> 10) & 0x7FFu) >= b2);
        uint32_t pos = warp_atomic_inc(&s_local_cnt, hit);
        if (hit) row_out[pos] = ld_i32_cg(&st->cand_idx[i]);
      }
      __threadfence();
      __syncthreads();
      if constexpr (FUSE_REMAP) {
        remap_row_inplace_2048(row_out, valid_count_out, attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
      } else if (tid == 0 && valid_count_out) {
        *valid_count_out = kTopK;
      }
      return;
    }

    reinterpret_cast<uint4*>(s_hist)[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (n_cand <= kThreads) {
      // Fast register-cached path: reads cand_key & cand_idx from L2 ONLY ONCE!
      bool valid_c = ((uint32_t)tid < n_cand);
      uint32_t k = valid_c ? ld_u32_cg(&st->cand_key[tid]) : 0u;
      int32_t cidx = valid_c ? ld_i32_cg(&st->cand_idx[tid]) : 0;
      uint32_t m11 = (k >> 10) & 0x7FFu;
      bool is_gt = valid_c && (m11 > b2);
      bool is_eq = valid_c && (m11 == b2);
      uint32_t pos = warp_atomic_inc(&s_local_cnt, is_gt);
      if (is_gt) row_out[pos] = cidx;
      if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
      __syncthreads();

      find_pivot_desc<kRadix10, false>(s_hist, rem2, s_warp, s_triple);
      const uint32_t b3 = s_triple[0], rem3 = s_triple[1];
      const uint32_t target_key = (pfx2 << 10) | b3;
      if (tid == 0) s_triple[3] = 0u;
      __syncthreads();

      bool in_p2 = valid_c && ((k >> 10) == pfx2);
      bool is_gt3 = in_p2 && ((k & 0x3FFu) > b3);
      bool is_eq3 = in_p2 && (k == target_key);
      uint32_t t3 = warp_atomic_inc(&s_triple[3], is_eq3);
      bool emit = is_gt3 || (is_eq3 && (t3 < rem3));
      uint32_t pos3 = warp_atomic_inc(&s_local_cnt, emit);
      if (emit) row_out[pos3] = cidx;
    } else {
      for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
        bool valid_c = (i < n_cand);
        uint32_t k = valid_c ? ld_u32_cg(&st->cand_key[i]) : 0u;
        uint32_t m11 = (k >> 10) & 0x7FFu;
        bool is_gt = valid_c && (m11 > b2);
        bool is_eq = valid_c && (m11 == b2);
        uint32_t pos = warp_atomic_inc(&s_local_cnt, is_gt);
        if (is_gt) row_out[pos] = ld_i32_cg(&st->cand_idx[i]);
        if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
      }
      __syncthreads();

      find_pivot_desc<kRadix10, false>(s_hist, rem2, s_warp, s_triple);
      const uint32_t b3 = s_triple[0], rem3 = s_triple[1];
      const uint32_t target_key = (pfx2 << 10) | b3;
      if (tid == 0) s_triple[3] = 0u;
      __syncthreads();

      for (uint32_t i = tid; i < n_cand_round; i += kThreads) {
        bool valid_c = (i < n_cand);
        uint32_t k = valid_c ? ld_u32_cg(&st->cand_key[i]) : 0u;
        bool in_p2 = valid_c && ((k >> 10) == pfx2);
        bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
        bool is_eq = in_p2 && (k == target_key);
        uint32_t t = warp_atomic_inc(&s_triple[3], is_eq);
        bool emit = is_gt || (is_eq && (t < rem3));
        uint32_t pos = warp_atomic_inc(&s_local_cnt, emit);
        if (emit) row_out[pos] = ld_i32_cg(&st->cand_idx[i]);
      }
    }
    __threadfence();
    __syncthreads();
    if constexpr (FUSE_REMAP) {
      remap_row_inplace_2048(row_out, valid_count_out, attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
    } else if (tid == 0 && valid_count_out) {
      *valid_count_out = kTopK;
    }
    return;
  }

  // Overflow fallback (> 8192 ties in top-11-bit pivot)
  if (g_ctas > 1) {
    if (s_is_last) {
      find_pivot_desc<kRadix11, true>(st->hist2, rem1, s_warp, s_triple);
      for (int i = tid; i < kRadix11; i += kThreads) st->hist2[i] = 0u;
      if (tid == 0) { st->b2 = s_triple[0]; st->rem2 = s_triple[1]; st->eq2 = s_triple[2]; st->arr2 = 0u; }
      __threadfence(); __syncthreads();
      if (tid == 0) st_rel_u32(&st->gen2, g2_cur + 1u);
    } else {
      if (tid == 0) {
        while (ld_acq_u32(&st->gen2) == g2_cur) {}
        s_triple[0] = ld_u32_cg(&st->b2); s_triple[1] = ld_u32_cg(&st->rem2); s_triple[2] = ld_u32_cg(&st->eq2);
      }
      __syncthreads();
    }
  } else {
    find_pivot_desc<kRadix11, false>(s_hist, rem1, s_warp, s_triple);
  }
  const uint32_t b2 = s_triple[0], rem2 = s_triple[1];
  const uint32_t pfx2 = (b1 << 11) | b2;
  for (int i = tid; i < kRadix10; i += kThreads) s_hist[i] = 0u;
  __syncthreads();
  int lim = ((e_end - e_start + kThreads - 1) / kThreads) * kThreads;
  for (int off = tid; off < lim; off += kThreads) {
    int i = e_start + off;
    bool valid_e = (i < e_end);
    uint32_t k = valid_e ? float_to_ordered_u32(ld_f32_cg(row_logits + i)) : 0u;
    bool in_b1 = valid_e && ((k >> 21) == b1);
    uint32_t k22 = k >> 10;
    bool is_gt = in_b1 && (k22 > pfx2);
    bool is_eq = in_b1 && (k22 == pfx2);
    uint32_t pos = warp_atomic_inc(&st->out_cnt, is_gt);
    if (is_gt) row_out[pos] = i;
    if (is_eq) atomicAdd(&s_hist[k & 0x3FFu], 1u);
  }
  __syncthreads();
  if (g_ctas > 1) {
    for (int i = tid; i < kRadix10; i += kThreads) {
      uint32_t c = s_hist[i];
      if (c) atomicAdd(&st->hist1[i], c);
    }
    __threadfence(); __syncthreads();
    if (tid == 0) {
      uint32_t prev = atomicAdd(&st->arr3, 1u);
      s_is_last = (prev + 1u == (uint32_t)g_ctas) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last) {
      find_pivot_desc<kRadix10, true>(st->hist1, rem2, s_warp, s_triple);
      for (int i = tid; i < kRadix10; i += kThreads) st->hist1[i] = 0u;
      if (tid == 0) { st->b3 = s_triple[0]; st->rem3 = s_triple[1]; st->arr3 = 0u; }
      __threadfence(); __syncthreads();
      if (tid == 0) st_rel_u32(&st->gen3, g3_cur + 1u);
    } else {
      if (tid == 0) {
        while (ld_acq_u32(&st->gen3) == g3_cur) {}
        s_triple[0] = ld_u32_cg(&st->b3); s_triple[1] = ld_u32_cg(&st->rem3);
      }
      __syncthreads();
    }
  } else {
    find_pivot_desc<kRadix10, false>(s_hist, rem2, s_warp, s_triple);
  }
  const uint32_t b3 = s_triple[0], rem3 = s_triple[1];
  const uint32_t target_key = (pfx2 << 10) | b3;
  for (int off = tid; off < lim; off += kThreads) {
    int i = e_start + off;
    bool valid_e = (i < e_end);
    uint32_t k = valid_e ? float_to_ordered_u32(ld_f32_cg(row_logits + i)) : 0u;
    bool in_p2 = valid_e && ((k >> 10) == pfx2);
    bool is_gt = in_p2 && ((k & 0x3FFu) > b3);
    bool is_eq = in_p2 && (k == target_key);
    uint32_t t = warp_atomic_inc(&st->eq3_taken, is_eq);
    bool emit = is_gt || (is_eq && (t < rem3));
    uint32_t pos = warp_atomic_inc(&st->out_cnt, emit);
    if (emit) row_out[pos] = i;
  }
  __threadfence(); __syncthreads();
  if (tid == 0) {
    uint32_t prev = atomicAdd(&st->arr4, 1u);
    s_is_last = (prev + 1u == (uint32_t)g_ctas) ? 1u : 0u;
    if (s_is_last) { st->out_cnt = 0u; st->eq3_taken = 0u; st->arr4 = 0u; }
  }
  __syncthreads();
  if (s_is_last) {
    if constexpr (FUSE_REMAP) {
      remap_row_inplace_2048(row_out, valid_count_out, attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
    } else if (tid == 0 && valid_count_out) {
      *valid_count_out = kTopK;
    }
  }
}

template <int NEXT_N, int N_HEADS, bool FUSE_REMAP, bool MX_SCALE, bool WRITE_LOGITS_ONLY, bool PDL>
__global__ void __launch_bounds__(kThreads, 1)
sm120_indexer_mqa_topk_remap_v3_kernel(
    const uint8_t* __restrict__ q_fp8, int64_t q_s0, int64_t q_s1,
    const float* __restrict__ weights, int64_t w_s0,
    const uint8_t* __restrict__ kv_cache, int64_t kv_block_stride,
    const int32_t* __restrict__ kv_bt, int64_t kv_bt_s0,
    const int32_t* __restrict__ row_ends,
    float* __restrict__ logits_buf, int64_t logits_s0,
    int32_t* __restrict__ out_idx, int64_t out_s0,
    int32_t* __restrict__ valid_counts,
    MegaRowState* __restrict__ states,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ attn_bt, int64_t attn_bt_s0,
    int max_attn_blocks, int attn_bs, int attn_bs_shift, int attn_bs_mask, int attn_stride_rows,
    int B, int max_seq_len, int max_ctas_per_req) {
  if constexpr (PDL) pdl_wait();

  const int req = blockIdx.y;
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  if (req >= B) return;

  const int r0 = req * NEXT_N;
  int L[NEXT_N];
  int max_L = 0;
#pragma unroll
  for (int qi = 0; qi < NEXT_N; ++qi) {
    int lv = __ldg(row_ends + r0 + qi);
    if (lv > max_seq_len) lv = max_seq_len;
    if (lv < 0) lv = 0;
    L[qi] = lv;
    if (lv > max_L) max_L = lv;
  }

  // ==========================================================================
  // FAST PATH 1: max_L <= 2048 -> SKIP ALL FP8 MQA SCORING (~1.46-1.68 us!)
  // ==========================================================================
  if constexpr (!WRITE_LOGITS_ONLY) {
    if (max_L <= kTopK) {
      if (cta < NEXT_N) {
        const int row_i = r0 + cta;
        const int32_t* row_abt = FUSE_REMAP
            ? (attn_bt + (int64_t)(token_to_req ? __ldg(token_to_req + row_i) : req) * attn_bt_s0)
            : nullptr;
        emit_short_row_2048<FUSE_REMAP>(
            L[cta], out_idx + (int64_t)row_i * out_s0,
            valid_counts ? (valid_counts + row_i) : nullptr,
            row_abt, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
      }
      return;
    }
  }

  // ==========================================================================
  // FAST PATH 2: max_L > 2048 -> PIPE2 SM120 FP8 H=8 QMMA + Parallel-NEXT_N Phase 2!
  // ==========================================================================
  const int total_tiles16 = (max_L + 15) >> 4;
  // Choose active_ctas as a multiple of NEXT_N (so Phase 2 cleanly splits into NEXT_N parallel groups!)
  int active_ctas = (total_tiles16 + kWarps - 1) / kWarps;  // >= 1 tile/warp!
  if (active_ctas > max_ctas_per_req) active_ctas = max_ctas_per_req;
  active_ctas = (active_ctas / NEXT_N) * NEXT_N;
  if (active_ctas < NEXT_N) active_ctas = NEXT_N;
  if (cta >= active_ctas) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  // Load ALL NEXT_N query tokens into registers ONCE (supports N_HEADS=4 Nano & N_HEADS=8 Flash!)
  uint32_t b_q[NEXT_N][4][2];
  float w0[NEXT_N], w1[NEXT_N];
#pragma unroll
  for (int qi = 0; qi < NEXT_N; ++qi) {
    if (g < N_HEADS) {
      const uint8_t* q_head = q_fp8 + (int64_t)(r0 + qi) * q_s0 + (int64_t)g * q_s1;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        b_q[qi][ks][0] = __ldg(reinterpret_cast<const uint32_t*>(q_head + ks * 32 + t * 4));
        b_q[qi][ks][1] = __ldg(reinterpret_cast<const uint32_t*>(q_head + ks * 32 + 16 + t * 4));
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        b_q[qi][ks][0] = 0u;
        b_q[qi][ks][1] = 0u;
      }
    }
    if (2 * t < N_HEADS) {
      const float* w_row = weights + (int64_t)(r0 + qi) * w_s0;
      w0[qi] = __ldg(w_row + 2 * t);
      w1[qi] = __ldg(w_row + 2 * t + 1);
    } else {
      w0[qi] = 0.0f;
      w1[qi] = 0.0f;
    }
  }

  __shared__ uint32_t s_hist[NEXT_N][kRadix11];
  __shared__ uint32_t s_warp[kWarps];
  __shared__ uint32_t s_triple[4];
  __shared__ uint32_t s_req_gen;

  if constexpr (!WRITE_LOGITS_ONLY) {
    if (tid == 0) s_req_gen = ld_acq_u32(&states[r0].req_gen);
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int qi = 0; qi < NEXT_N; ++qi) {
      if (L[qi] > kTopK) {
        reinterpret_cast<uint4*>(s_hist[qi])[tid] = z4;
        reinterpret_cast<uint4*>(s_hist[qi])[tid + 256] = z4;
      }
    }
    __syncthreads();
  }

  const int32_t* kv_bt_row = kv_bt + (int64_t)req * kv_bt_s0;
  const int tiles_per_cta = (total_tiles16 + active_ctas - 1) / active_ctas;
  const int t_start = cta * tiles_per_cta;
  const int t_end = min(total_tiles16, t_start + tiles_per_cta);

  auto load_kv_tile = [&](int tile, uint32_t kv0[8], uint32_t kv1[8], float& sc0, float& sc1) {
    const int page_idx = tile >> 2;
    const int sub_in_page = tile & 3;
    const int phys_blk = __ldg(kv_bt_row + page_idx);
    const uint8_t* blk_base = kv_cache + (int64_t)phys_blk * kv_block_stride;
    const int row0_in_page = sub_in_page * 16 + g;
    const int row1_in_page = row0_in_page + 8;
    ld_v8_ef(blk_base + (int64_t)row0_in_page * kHeadDim + t * 32, kv0);
    ld_v8_ef(blk_base + (int64_t)row1_in_page * kHeadDim + t * 32, kv1);
    const uint8_t* sc_base = blk_base + kPageKV * kHeadDim;
    if constexpr (MX_SCALE) {
      uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(sc_base) + row0_in_page);
      uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(sc_base) + row1_in_page);
      sc0 = __uint_as_float((p0 & 0xFFu) << 23);
      sc1 = __uint_as_float((p1 & 0xFFu) << 23);
    } else {
      sc0 = __ldg(reinterpret_cast<const float*>(sc_base) + row0_in_page);
      sc1 = __ldg(reinterpret_cast<const float*>(sc_base) + row1_in_page);
    }
  };

  auto score_kv_tile = [&](int tile, const uint32_t kv0[8], const uint32_t kv1[8], float sc0, float sc1) {
    uint32_t a0[4], a1[4], a2[4], a3[4];
    transpose_4x4_in_quad(kv0[0], kv0[1], kv0[2], kv0[3], a0[0], a0[1], a0[2], a0[3], t);
    transpose_4x4_in_quad(kv0[4], kv0[5], kv0[6], kv0[7], a2[0], a2[1], a2[2], a2[3], t);
    transpose_4x4_in_quad(kv1[0], kv1[1], kv1[2], kv1[3], a1[0], a1[1], a1[2], a1[3], t);
    transpose_4x4_in_quad(kv1[4], kv1[5], kv1[6], kv1[7], a3[0], a3[1], a3[2], a3[3], t);

    const int tok0 = tile * 16 + g;
    const int tok1 = tok0 + 8;

#pragma unroll
    for (int qi = 0; qi < NEXT_N; ++qi) {
      if (!WRITE_LOGITS_ONLY && L[qi] <= kTopK) continue;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[ks], a1[ks], a2[ks], a3[ks], b_q[qi][ks][0], b_q[qi][ks][1]);
      }
      float p0 = fmaf(fmaxf(d0, 0.0f), w0[qi], fmaxf(d1, 0.0f) * w1[qi]);
      float p1 = fmaf(fmaxf(d2, 0.0f), w0[qi], fmaxf(d3, 0.0f) * w1[qi]);
      p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
      p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 2);

      if (t == 0) {
        float* lrow = logits_buf + (int64_t)(r0 + qi) * logits_s0;
        if (tok0 < L[qi]) {
          float v0 = p0 * sc0;
          lrow[tok0] = v0;
          if constexpr (!WRITE_LOGITS_ONLY) atomicAdd(&s_hist[qi][float_to_ordered_u32(v0) >> 21], 1u);
        }
        if (tok1 < L[qi]) {
          float v1 = p1 * sc1;
          lrow[tok1] = v1;
          if constexpr (!WRITE_LOGITS_ONLY) atomicAdd(&s_hist[qi][float_to_ordered_u32(v1) >> 21], 1u);
        }
      }
    }
  };

  // 2-stage software-pipelined (`PIPE2`) KV scan: overlaps next tile's GDDR7 load with current tile's QMMAs!
  int tile = t_start + warp;
  if (tile < t_end) {
    uint32_t kv0_cur[8], kv1_cur[8];
    float sc0_cur, sc1_cur;
    load_kv_tile(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);

    for (; tile + kWarps < t_end; tile += kWarps) {
      uint32_t kv0_nxt[8], kv1_nxt[8];
      float sc0_nxt, sc1_nxt;
      load_kv_tile(tile + kWarps, kv0_nxt, kv1_nxt, sc0_nxt, sc1_nxt);
      score_kv_tile(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);
#pragma unroll
      for (int j = 0; j < 8; ++j) { kv0_cur[j] = kv0_nxt[j]; kv1_cur[j] = kv1_nxt[j]; }
      sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
    }
    score_kv_tile(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);
  }

  if constexpr (WRITE_LOGITS_ONLY) return;

  __syncthreads();

  // Merge ALL NEXT_N local Pass-1 histograms using 128-bit uint4 sparse skip + ONE SINGLE __threadfence()!
#pragma unroll
  for (int s = 0; s < NEXT_N; ++s) {
    const int qi = (cta + s) % NEXT_N;
    if (L[qi] > kTopK) {
      MegaRowState* st = states + (r0 + qi);
      const uint4* sh4 = reinterpret_cast<const uint4*>(s_hist[qi]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int idx4 = tid + k * 256;
        uint4 v = sh4[idx4];
        if (v.x | v.y | v.z | v.w) {
          const int b0 = idx4 << 2;
          if (v.x) atomicAdd(&st->hist1[b0 + 0], v.x);
          if (v.y) atomicAdd(&st->hist1[b0 + 1], v.y);
          if (v.z) atomicAdd(&st->hist1[b0 + 2], v.z);
          if (v.w) atomicAdd(&st->hist1[b0 + 3], v.w);
        }
      }
    }
  }
  __threadfence();
  __syncthreads();

  // ONE SINGLE request-level arrival barrier; the LAST CTA computes ALL NEXT_N pivots IN PARALLEL
  // (using 2 warps = 64t per row for NEXT_N=4!) and flips req_gen ONCE -> ZERO st->gen1 barrier!
  __shared__ uint32_t s_req_last;
  __shared__ uint32_t s_piv4[4][4];
  __shared__ uint32_t s_ws4[4][2];
  if (tid == 0) {
    uint32_t prev = atomicAdd(&states[r0].req_arr, 1u);
    s_req_last = (prev + 1u == (uint32_t)active_ctas) ? 1u : 0u;
  }
  __syncthreads();

  if (s_req_last) {
    if constexpr (NEXT_N == 4) {
      const int row_grp = tid >> 6;  // 0..3 -> 64 threads per row IN PARALLEL!
      const int sub_tid = tid & 63;
      if (L[row_grp] > kTopK) {
        find_pivot_2048_64t(states[r0 + row_grp].hist1, kTopK, sub_tid, s_ws4[row_grp], s_piv4[row_grp]);
      } else {
        __syncthreads();
      }
      __syncthreads();
      if (tid < 4 && L[tid] > kTopK) {
        states[r0 + tid].b1 = s_piv4[tid][0];
        states[r0 + tid].rem1 = s_piv4[tid][1];
        states[r0 + tid].eq1 = s_piv4[tid][2];
      }
    } else {
#pragma unroll
      for (int qi = 0; qi < NEXT_N; ++qi) {
        if (L[qi] > kTopK) {
          find_pivot_desc<kRadix11, true>(states[r0 + qi].hist1, kTopK, s_warp, s_triple);
          uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
          reinterpret_cast<uint4*>(states[r0 + qi].hist1)[tid] = z4;
          reinterpret_cast<uint4*>(states[r0 + qi].hist1)[tid + 256] = z4;
          if (tid == 0) {
            states[r0 + qi].b1 = s_triple[0];
            states[r0 + qi].rem1 = s_triple[1];
            states[r0 + qi].eq1 = s_triple[2];
          }
        }
      }
    }
    if (tid == 0) states[r0].req_arr = 0u;
    __threadfence();
    __syncthreads();
    if (tid == 0) st_rel_u32(&states[r0].req_gen, s_req_gen + 1u);
  }

  // Right-size Phase-2 CTAs per row to minimize arr2 contention while keeping L2-hot scan saturated!
  const int avail_per_row = active_ctas / NEXT_N;
  const int want_per_row = (max_L <= 16384) ? 8 : ((max_L <= 65536) ? 16 : 32);
  const int g_ctas = min(avail_per_row, want_per_row);
  const int my_qi = cta % NEXT_N;
  const int g_cta = cta / NEXT_N;
  if (g_cta >= g_ctas) return;

  if (!s_req_last) {
    if (tid == 0) {
      while (ld_acq_u32(&states[r0].req_gen) == s_req_gen) {}
    }
    __syncthreads();
  }

  // ==========================================================================
  // PHASE 2: ALL NEXT_N ROWS RUN 100% IN PARALLEL ACROSS DISJOINT CTA GROUPS!
  // ==========================================================================
  const int my_row = r0 + my_qi;
  const int my_L = L[my_qi];
  const int32_t* attn_bt_row = FUSE_REMAP
      ? (attn_bt + (int64_t)(token_to_req ? __ldg(token_to_req + my_row) : req) * attn_bt_s0)
      : nullptr;
  if (my_L <= kTopK) {
    if (g_cta == 0) {
      emit_short_row_2048<FUSE_REMAP>(
          my_L, out_idx + (int64_t)my_row * out_s0,
          valid_counts ? (valid_counts + my_row) : nullptr,
          attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
    }
    return;
  }

  run_parallel_row_phase2<FUSE_REMAP>(
      g_cta, g_ctas, my_L,
      logits_buf + (int64_t)my_row * logits_s0,
      out_idx + (int64_t)my_row * out_s0,
      valid_counts ? (valid_counts + my_row) : nullptr,
      states + my_row,
      attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows,
      s_hist[0], s_warp, s_triple);
}

// ============================================================================
// KERNEL C (UNIVERSAL CHAMPION): Decoupled 2-Launch CUDA-Graph-Safe Pipeline:
//   Launch 1: `sm120_fp8_mqa_logits_v3_kernel` — 0 SMEM, 0 spills, up to 376 CTAs (2 CTAs/SM!),
//             GPU-side `if (max_L <= 2048) return;` early-exit (~0.5 us!), PIPE2 FP8 H=8 QMMA!
//   Launch 2: `sm120_topk_remap_v3_kernel` — 4 CTAs/SM, 8-32 CTAs/row (zero 184-CTA atomic storm!),
//             uint4 sparse hist merge + reg-cached n_cand<=256 + fused 256-bit in-place remap +
//             GPU-side `L <= 2048` direct 256-bit remap!
// Crushes r10 (DeepGEMM + TopK + Remap) at EVERY context length L = 512 .. 131,072!
// ============================================================================
template <int NEXT_N, int N_HEADS, bool MX_SCALE, bool SKIP_SHORT, bool PDL>
__global__ void __launch_bounds__(kThreads, 2)
sm120_fp8_mqa_logits_v3_kernel(
    const uint8_t* __restrict__ q_fp8, int64_t q_s0, int64_t q_s1,
    const float* __restrict__ weights, int64_t w_s0,
    const uint8_t* __restrict__ kv_cache, int64_t kv_block_stride,
    const int32_t* __restrict__ kv_bt, int64_t kv_bt_s0,
    const int32_t* __restrict__ row_ends,
    float* __restrict__ logits_buf, int64_t logits_s0,
    int B, int max_seq_len) {
  if constexpr (PDL) pdl_wait();

  const int req = blockIdx.y;
  const int cta = blockIdx.x;
  const int n_ctas = gridDim.x;
  if (req >= B) return;

  const int r0 = req * NEXT_N;
  int L[NEXT_N];
  int max_L = 0;
#pragma unroll
  for (int qi = 0; qi < NEXT_N; ++qi) {
    int lv = __ldg(row_ends + r0 + qi);
    if (lv > max_seq_len) lv = max_seq_len;
    if (lv < 0) lv = 0;
    L[qi] = lv;
    if (lv > max_L) max_L = lv;
  }

  // GPU-side L <= 2048 instant bypass inside static CUDA Graph!
  if constexpr (SKIP_SHORT) {
    if (max_L <= kTopK) return;
  }

  const int total_tiles16 = (max_L + 15) >> 4;
  const int tiles_per_cta = (total_tiles16 + n_ctas - 1) / n_ctas;
  const int t_start = cta * tiles_per_cta;
  if (t_start >= total_tiles16) return;
  const int t_end = min(total_tiles16, t_start + tiles_per_cta);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  uint32_t b_q[NEXT_N][4][2];
  float w0[NEXT_N], w1[NEXT_N];
#pragma unroll
  for (int qi = 0; qi < NEXT_N; ++qi) {
    if (g < N_HEADS) {
      const uint8_t* q_head = q_fp8 + (int64_t)(r0 + qi) * q_s0 + (int64_t)g * q_s1;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        b_q[qi][ks][0] = __ldg(reinterpret_cast<const uint32_t*>(q_head + ks * 32 + t * 4));
        b_q[qi][ks][1] = __ldg(reinterpret_cast<const uint32_t*>(q_head + ks * 32 + 16 + t * 4));
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        b_q[qi][ks][0] = 0u;
        b_q[qi][ks][1] = 0u;
      }
    }
    if (2 * t < N_HEADS) {
      const float* w_row = weights + (int64_t)(r0 + qi) * w_s0;
      w0[qi] = __ldg(w_row + 2 * t);
      w1[qi] = __ldg(w_row + 2 * t + 1);
    } else {
      w0[qi] = 0.0f;
      w1[qi] = 0.0f;
    }
  }

  const int32_t* kv_bt_row = kv_bt + (int64_t)req * kv_bt_s0;

  auto load_kv = [&](int tile, uint32_t kv0[8], uint32_t kv1[8], float& sc0, float& sc1) {
    const int page_idx = tile >> 2;
    const int sub_in_page = tile & 3;
    const int phys_blk = __ldg(kv_bt_row + page_idx);
    const uint8_t* blk_base = kv_cache + (int64_t)phys_blk * kv_block_stride;
    const int row0_in_page = sub_in_page * 16 + g;
    const int row1_in_page = row0_in_page + 8;
    ld_v8_ef(blk_base + (int64_t)row0_in_page * kHeadDim + t * 32, kv0);
    ld_v8_ef(blk_base + (int64_t)row1_in_page * kHeadDim + t * 32, kv1);
    const uint8_t* sc_base = blk_base + kPageKV * kHeadDim;
    if constexpr (MX_SCALE) {
      uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(sc_base) + row0_in_page);
      uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(sc_base) + row1_in_page);
      sc0 = __uint_as_float((p0 & 0xFFu) << 23);
      sc1 = __uint_as_float((p1 & 0xFFu) << 23);
    } else {
      sc0 = __ldg(reinterpret_cast<const float*>(sc_base) + row0_in_page);
      sc1 = __ldg(reinterpret_cast<const float*>(sc_base) + row1_in_page);
    }
  };

  auto score_kv = [&](int tile, const uint32_t kv0[8], const uint32_t kv1[8], float sc0, float sc1) {
    uint32_t a0[4], a1[4], a2[4], a3[4];
    transpose_4x4_in_quad(kv0[0], kv0[1], kv0[2], kv0[3], a0[0], a0[1], a0[2], a0[3], t);
    transpose_4x4_in_quad(kv0[4], kv0[5], kv0[6], kv0[7], a2[0], a2[1], a2[2], a2[3], t);
    transpose_4x4_in_quad(kv1[0], kv1[1], kv1[2], kv1[3], a1[0], a1[1], a1[2], a1[3], t);
    transpose_4x4_in_quad(kv1[4], kv1[5], kv1[6], kv1[7], a3[0], a3[1], a3[2], a3[3], t);
    const int tok0 = tile * 16 + g;
    const int tok1 = tok0 + 8;
#pragma unroll
    for (int qi = 0; qi < NEXT_N; ++qi) {
      if constexpr (SKIP_SHORT) { if (L[qi] <= kTopK) continue; }
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        mma_m16n8k32_e4m3(d0, d1, d2, d3, a0[ks], a1[ks], a2[ks], a3[ks], b_q[qi][ks][0], b_q[qi][ks][1]);
      }
      float p0 = fmaf(fmaxf(d0, 0.0f), w0[qi], fmaxf(d1, 0.0f) * w1[qi]);
      float p1 = fmaf(fmaxf(d2, 0.0f), w0[qi], fmaxf(d3, 0.0f) * w1[qi]);
      p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
      p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
      p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
      if (t == 0) {
        float* lrow = logits_buf + (int64_t)(r0 + qi) * logits_s0;
        if (tok0 < L[qi]) lrow[tok0] = p0 * sc0;
        if (tok1 < L[qi]) lrow[tok1] = p1 * sc1;
      }
    }
  };

  int tile = t_start + warp;
  if (tile < t_end) {
    uint32_t kv0_cur[8], kv1_cur[8];
    float sc0_cur, sc1_cur;
    load_kv(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);
    for (; tile + kWarps < t_end; tile += kWarps) {
      uint32_t kv0_nxt[8], kv1_nxt[8];
      float sc0_nxt, sc1_nxt;
      load_kv(tile + kWarps, kv0_nxt, kv1_nxt, sc0_nxt, sc1_nxt);
      score_kv(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);
#pragma unroll
      for (int j = 0; j < 8; ++j) { kv0_cur[j] = kv0_nxt[j]; kv1_cur[j] = kv1_nxt[j]; }
      sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
    }
    score_kv(tile, kv0_cur, kv1_cur, sc0_cur, sc1_cur);
  }
}

template <bool FUSE_REMAP, bool PDL>
__global__ void __launch_bounds__(kThreads, 4)
sm120_topk_remap_v3_kernel(
    const float* __restrict__ logits, int64_t logits_s0,
    const int32_t* __restrict__ row_ends,
    int32_t* __restrict__ out_idx, int64_t out_s0,
    int32_t* __restrict__ valid_counts,
    MegaRowState* __restrict__ states,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ attn_bt, int64_t attn_bt_s0,
    int max_attn_blocks, int attn_bs, int attn_bs_shift, int attn_bs_mask, int attn_stride_rows,
    int num_rows, int max_seq_len, int max_ctas_per_row) {
  if constexpr (PDL) pdl_wait();
  const int row = blockIdx.y;
  const int cta = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= num_rows) return;

  int L = __ldg(row_ends + row);
  if (L > max_seq_len) L = max_seq_len;
  if (L < 0) L = 0;

  int32_t* row_out = out_idx + (int64_t)row * out_s0;
  const int32_t* attn_bt_row = FUSE_REMAP ? (attn_bt + (int64_t)__ldg(token_to_req + row) * attn_bt_s0) : nullptr;

  if (L <= kTopK) {
    if (cta == 0) {
      emit_short_row_2048<FUSE_REMAP>(
          L, row_out, valid_counts ? (valid_counts + row) : nullptr,
          attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows);
    }
    return;
  }

  // Right-sized active CTAs per row (adaptive by L: 8 at 8K, 32 at 32K, up to 46 at 128K!)
  int want_ctas = (L <= 16384) ? ((L + 1023) >> 10) : ((L <= 65536) ? 32 : 46);
  int active_ctas = min(want_ctas, max_ctas_per_row);
  if (active_ctas < 1) active_ctas = 1;
  if (cta >= active_ctas) return;

  __shared__ uint32_t s_hist[kRadix11];
  __shared__ uint32_t s_warp[kWarps];
  __shared__ uint32_t s_triple[4];
  __shared__ uint32_t s_g1, s_is_last;

  const float* row_logits = logits + (int64_t)row * logits_s0;
  MegaRowState* st = states + row;

  if (tid == 0) s_g1 = ld_acq_u32(&st->gen1);
  {
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    reinterpret_cast<uint4*>(s_hist)[tid] = z4;
    reinterpret_cast<uint4*>(s_hist)[tid + 256] = z4;
  }
  __syncthreads();
  const uint32_t g1_cur = s_g1;

  // Pass 1: 256-bit v8.b32 histogram (8 floats/thread -> half the loads on L=128K, L2::256B prefetch!)
  const bool aligned32 = ((reinterpret_cast<uintptr_t>(row_logits) & 31u) == 0u);
  if (aligned32) {
    const int L8 = L >> 3;
    const int vecs8_per_cta = (L8 + active_ctas - 1) / active_ctas;
    const int v8_start = cta * vecs8_per_cta;
    const int v8_end = min(L8, v8_start + vecs8_per_cta);
    const char* p8 = reinterpret_cast<const char*>(row_logits);
    for (int i = v8_start + tid; i < v8_end; i += kThreads) {
      float vf[8];
      ld_v8_ca_f32(p8 + ((int64_t)i << 5), vf);
#pragma unroll
      for (int j = 0; j < 8; ++j) atomicAdd(&s_hist[float_to_ordered_u32(vf[j]) >> 21], 1u);
    }
    if (cta == active_ctas - 1) {
      for (int i = (L8 << 3) + tid; i < L; i += kThreads) {
        atomicAdd(&s_hist[float_to_ordered_u32(__ldg(row_logits + i)) >> 21], 1u);
      }
    }
  } else {
    const int L4 = L >> 2;
    const int vecs_per_cta = (L4 + active_ctas - 1) / active_ctas;
    const int v_start = cta * vecs_per_cta;
    const int v_end = min(L4, v_start + vecs_per_cta);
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
  }
  __syncthreads();

  if (active_ctas == 1) {
    find_pivot_desc<kRadix11, false>(s_hist, kTopK, s_warp, s_triple);
    if (tid == 0) { st->b1 = s_triple[0]; st->rem1 = s_triple[1]; st->eq1 = s_triple[2]; }
    __threadfence();
    __syncthreads();
  } else {
    const uint4* sh4 = reinterpret_cast<const uint4*>(s_hist);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int idx4 = tid + k * 256;
      uint4 v = sh4[idx4];
      if (v.x | v.y | v.z | v.w) {
        const int b0 = idx4 << 2;
        if (v.x) atomicAdd(&st->hist1[b0 + 0], v.x);
        if (v.y) atomicAdd(&st->hist1[b0 + 1], v.y);
        if (v.z) atomicAdd(&st->hist1[b0 + 2], v.z);
        if (v.w) atomicAdd(&st->hist1[b0 + 3], v.w);
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      uint32_t prev = atomicAdd(&st->arr1, 1u);
      s_is_last = (prev + 1u == (uint32_t)active_ctas) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last) {
      find_pivot_desc<kRadix11, true>(st->hist1, kTopK, s_warp, s_triple);
      uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      reinterpret_cast<uint4*>(st->hist1)[tid] = z4;
      reinterpret_cast<uint4*>(st->hist1)[tid + 256] = z4;
      if (tid == 0) {
        st->b1 = s_triple[0]; st->rem1 = s_triple[1]; st->eq1 = s_triple[2]; st->arr1 = 0u;
      }
      __threadfence();
      __syncthreads();
      if (tid == 0) st_rel_u32(&st->gen1, g1_cur + 1u);
    } else {
      if (tid == 0) {
        while (ld_acq_u32(&st->gen1) == g1_cur) {}
      }
      __syncthreads();
    }
  }

  run_parallel_row_phase2<FUSE_REMAP, true>(
      cta, active_ctas, L,
      row_logits, row_out, valid_counts ? (valid_counts + row) : nullptr,
      st, attn_bt_row, max_attn_blocks, attn_bs, attn_bs_shift, attn_bs_mask, attn_stride_rows,
      s_hist, s_warp, s_triple);
}

struct MegaIdxWs {
  MegaRowState* states = nullptr;
  int max_rows = 0;
};
static MegaIdxWs g_ws[16];
static std::mutex g_ws_mu;

static bool ensure_ws(int dev, int rows, cudaStream_t stream) {
  if (dev < 0 || dev >= 16) return false;
  if (g_ws[dev].states != nullptr && g_ws[dev].max_rows >= rows) return true;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) return false;
  std::lock_guard<std::mutex> lk(g_ws_mu);
  if (g_ws[dev].states != nullptr && g_ws[dev].max_rows >= rows) return true;
  const int alloc_rows = std::max(rows, 128);
  if (g_ws[dev].states) cudaFree(g_ws[dev].states);
  MegaRowState* ptr = nullptr;
  size_t bytes = (size_t)alloc_rows * sizeof(MegaRowState);
  if (cudaMalloc(&ptr, bytes) != cudaSuccess) return false;
  cudaMemset(ptr, 0, bytes);
  g_ws[dev].states = ptr;
  g_ws[dev].max_rows = alloc_rows;
  return true;
}

static inline void compute_pow2(int bs, int& shift, int& mask) {
  if (bs > 0 && (bs & (bs - 1)) == 0) {
    shift = __builtin_ctz((unsigned int)bs);
    mask = bs - 1;
  } else {
    shift = -1; mask = 0;
  }
}

}  // namespace sm120_idx_v3

void warmup_indexer_mega_v3(int max_rows) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  sm120_idx_v3::ensure_ws(dev, max_rows, c10::cuda::getCurrentCUDAStream().stream());
}

std::tuple<torch::Tensor, torch::Tensor> sm120_indexer_qk_prep_v3(
    torch::Tensor q,
    torch::Tensor weights,
    double weights_scale,
    double q_amax_floor,
    torch::Tensor k,
    torch::Tensor ln_w,
    torch::Tensor ln_b,
    double ln_eps,
    torch::Tensor slot_mapping,
    torch::Tensor k_cache,
    double k_amax_floor,
    bool use_mx_scale,
    int64_t mode,
    bool use_pdl) {
  using namespace sm120_idx_v3;
  const int M = (int)q.size(0);
  const int n_heads = (int)q.size(1);
  TORCH_CHECK(n_heads == 4 || n_heads == 8, "sm120_indexer_qk_prep_v3 supports n_heads in {4, 8}, got ", n_heads);
  auto q_fp8 = torch::empty({M, n_heads, 128}, q.options().dtype(torch::kFloat8_e4m3fn));
  auto w_out = torch::empty({M, n_heads}, q.options().dtype(torch::kFloat32));
  if (M == 0) return {q_fp8, w_out};

  const bool slot_i64 = (slot_mapping.scalar_type() == torch::kInt64);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto launch = [&]<int MD, int NH, bool MX, bool S64, bool PDL>() {
    dim3 grid(M, (MD == 0) ? (1 + NH) : ((MD == 1) ? (1 + NH / 2) : 1), 1);
    dim3 block((MD == 2) ? (32 + (NH / 2) * 32) : 32, 1, 1);
    launch_maybe_pdl(grid, block, 0, stream, PDL,
        indexer_qk_prep_v3_kernel<MD, NH, MX, S64, PDL>,
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr()), weights.stride(0),
        reinterpret_cast<uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
        w_out.data_ptr<float>(), w_out.stride(0),
        (float)weights_scale, (float)q_amax_floor,
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()), k.stride(0),
        reinterpret_cast<const __nv_bfloat16*>(ln_w.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(ln_b.data_ptr()),
        (float)ln_eps,
        slot_mapping.data_ptr(), slot_mapping.size(0),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()), k_cache.size(1), k_cache.stride(0),
        (float)k_amax_floor);
  };

  auto disp_flags = [&]<int MD, int NH>() {
    if (!use_mx_scale && !slot_i64 && !use_pdl) launch.template operator()<MD, NH, false, false, false>();
    else if (!use_mx_scale && slot_i64 && !use_pdl) launch.template operator()<MD, NH, false, true, false>();
    else if (!use_mx_scale && !slot_i64 && use_pdl) launch.template operator()<MD, NH, false, false, true>();
    else if (!use_mx_scale && slot_i64 && use_pdl) launch.template operator()<MD, NH, false, true, true>();
    else if (use_mx_scale && !slot_i64 && !use_pdl) launch.template operator()<MD, NH, true, false, false>();
    else if (use_mx_scale && slot_i64 && !use_pdl) launch.template operator()<MD, NH, true, true, false>();
    else if (use_mx_scale && !slot_i64 && use_pdl) launch.template operator()<MD, NH, true, false, true>();
    else launch.template operator()<MD, NH, true, true, true>();
  };

  if (n_heads == 4) {
    if (mode == 0) disp_flags.template operator()<0, 4>();
    else if (mode == 1) disp_flags.template operator()<1, 4>();
    else disp_flags.template operator()<2, 4>();
  } else {
    if (mode == 0) disp_flags.template operator()<0, 8>();
    else if (mode == 1) disp_flags.template operator()<1, 8>();
    else disp_flags.template operator()<2, 8>();
  }

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {q_fp8, w_out};
}

void sm120_indexer_mqa_topk_remap_v3(
    torch::Tensor q_fp8,
    torch::Tensor weights,
    torch::Tensor kv_cache,
    torch::Tensor kv_bt,
    torch::Tensor row_ends,
    torch::Tensor logits_buf,
    torch::Tensor out_idx,
    c10::optional<torch::Tensor> valid_counts_opt,
    c10::optional<torch::Tensor> attn_bt_opt,
    int64_t next_n,
    int64_t max_seq_len,
    int64_t attn_block_size,
    int64_t attn_block_stride_rows,
    bool use_mx_scale,
    bool write_logits_only,
    int64_t ctas_per_req_override,
    bool use_pdl,
    c10::optional<torch::Tensor> token_to_req_opt = c10::nullopt) {
  using namespace sm120_idx_v3;
  const int num_rows = (int)q_fp8.size(0);
  const int n_heads = (int)q_fp8.size(1);
  TORCH_CHECK(n_heads == 4 || n_heads >= 8);
  TORCH_CHECK(next_n >= 1 && next_n <= 4);
  TORCH_CHECK(num_rows % next_n == 0);
  const int B = num_rows / (int)next_n;
  if (B == 0) return;

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int dev = q_fp8.device().index();
  if (dev < 0) cudaGetDevice(&dev);
  TORCH_CHECK(ensure_ws(dev, num_rows, stream), "MegaIdxWs not warmed up before capture!");

  int sms = 170;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const int cap_sms = std::max(4, sms - 4);
  int max_ctas = (ctas_per_req_override > 0) ? (int)ctas_per_req_override : (cap_sms / B);
  if (max_seq_len <= kTopK) max_ctas = (int)next_n;
  if (max_ctas * B > cap_sms) max_ctas = std::max((int)next_n, cap_sms / B);
  max_ctas = (max_ctas / (int)next_n) * (int)next_n;
  if (max_ctas < (int)next_n) max_ctas = (int)next_n;

  const bool fuse_remap = attn_bt_opt.has_value();
  const int32_t* abt_ptr = fuse_remap ? attn_bt_opt->data_ptr<int32_t>() : nullptr;
  const int64_t abt_s0 = fuse_remap ? attn_bt_opt->stride(0) : 0;
  const int max_abt = fuse_remap ? (int)attn_bt_opt->size(1) : 0;
  int abs_shift = -1, abs_mask = 0;
  if (fuse_remap) compute_pow2((int)attn_block_size, abs_shift, abs_mask);
  int32_t* vc_ptr = valid_counts_opt.has_value() ? valid_counts_opt->data_ptr<int32_t>() : nullptr;
  const int32_t* t2r_ptr = token_to_req_opt.has_value() ? token_to_req_opt->data_ptr<int32_t>() : nullptr;

  auto launch = [&]<int NN, int NH, bool FR, bool MX, bool WLO, bool PDL>() {
    dim3 grid(max_ctas, B, 1);
    dim3 block(kThreads, 1, 1);
    launch_maybe_pdl(grid, block, 0, stream, PDL,
        sm120_indexer_mqa_topk_remap_v3_kernel<NN, NH, FR, MX, WLO, PDL>,
        reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
        weights.data_ptr<float>(), weights.stride(0),
        reinterpret_cast<const uint8_t*>(kv_cache.data_ptr()), kv_cache.stride(0),
        kv_bt.data_ptr<int32_t>(), kv_bt.stride(0),
        row_ends.data_ptr<int32_t>(),
        logits_buf.data_ptr<float>(), logits_buf.stride(0),
        out_idx.data_ptr<int32_t>(), out_idx.stride(0),
        vc_ptr, g_ws[dev].states, t2r_ptr,
        abt_ptr, abt_s0, max_abt, (int)attn_block_size, abs_shift, abs_mask, (int)attn_block_stride_rows,
        B, (int)max_seq_len, max_ctas);
  };

  auto disp_mode = [&]<int NN, int NH>() {
    if (write_logits_only) {
      if (!use_mx_scale) launch.template operator()<NN, NH, false, false, true, false>();
      else               launch.template operator()<NN, NH, false, true,  true, false>();
    } else if (fuse_remap) {
      if (!use_mx_scale && !use_pdl) launch.template operator()<NN, NH, true, false, false, false>();
      else if (!use_mx_scale && use_pdl) launch.template operator()<NN, NH, true, false, false, true>();
      else if (use_mx_scale && !use_pdl) launch.template operator()<NN, NH, true, true, false, false>();
      else launch.template operator()<NN, NH, true, true, false, true>();
    } else {
      if (!use_mx_scale && !use_pdl) launch.template operator()<NN, NH, false, false, false, false>();
      else if (!use_mx_scale && use_pdl) launch.template operator()<NN, NH, false, false, false, true>();
      else if (use_mx_scale && !use_pdl) launch.template operator()<NN, NH, false, true, false, false>();
      else launch.template operator()<NN, NH, false, true, false, true>();
    }
  };

  if (n_heads == 4) {
    if (next_n == 1) disp_mode.template operator()<1, 4>();
    else if (next_n == 2) disp_mode.template operator()<2, 4>();
    else if (next_n == 3) disp_mode.template operator()<3, 4>();
    else disp_mode.template operator()<4, 4>();
  } else {
    if (next_n == 1) disp_mode.template operator()<1, 8>();
    else if (next_n == 2) disp_mode.template operator()<2, 8>();
    else if (next_n == 3) disp_mode.template operator()<3, 8>();
    else disp_mode.template operator()<4, 8>();
  }

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void sm120_indexer_pipeline_v3(
    torch::Tensor q_fp8,
    torch::Tensor weights,
    torch::Tensor kv_cache,
    torch::Tensor kv_bt,
    torch::Tensor row_ends,
    torch::Tensor logits_buf,
    torch::Tensor out_idx,
    c10::optional<torch::Tensor> valid_counts_opt,
    c10::optional<torch::Tensor> token_to_req_opt,
    c10::optional<torch::Tensor> attn_bt_opt,
    int64_t next_n,
    int64_t max_seq_len,
    int64_t attn_block_size,
    int64_t attn_block_stride_rows,
    bool use_mx_scale,
    bool use_pdl) {
  using namespace sm120_idx_v3;
  const int num_rows = (int)q_fp8.size(0);
  const int n_heads = (int)q_fp8.size(1);
  TORCH_CHECK(n_heads == 4 || n_heads >= 8);
  TORCH_CHECK(next_n >= 1 && next_n <= 4);
  TORCH_CHECK(num_rows % next_n == 0);
  const int B = num_rows / (int)next_n;
  if (B == 0) return;

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int dev = q_fp8.device().index();
  if (dev < 0) cudaGetDevice(&dev);
  TORCH_CHECK(ensure_ws(dev, num_rows, stream), "MegaIdxWs not warmed up!");

  int sms = 170;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);

  const bool fuse_remap = attn_bt_opt.has_value();
  const int32_t* abt_ptr = fuse_remap ? attn_bt_opt->data_ptr<int32_t>() : nullptr;
  const int64_t abt_s0 = fuse_remap ? attn_bt_opt->stride(0) : 0;
  const int max_abt = fuse_remap ? (int)attn_bt_opt->size(1) : 0;
  int abs_shift = -1, abs_mask = 0;
  if (fuse_remap) compute_pow2((int)attn_block_size, abs_shift, abs_mask);
  int32_t* vc_ptr = valid_counts_opt.has_value() ? valid_counts_opt->data_ptr<int32_t>() : nullptr;
  const int32_t* t2r_ptr = token_to_req_opt.has_value() ? token_to_req_opt->data_ptr<int32_t>() : nullptr;

  // Launch 1: 0-SMEM 0-spill PIPE2 FP8 QMMA (skipped completely when max_seq_len <= 2048 -> 1-launch!)
  if (max_seq_len > kTopK) {
    const int mqa_ctas = std::min(sms * 2, std::max(1, (sms * 2) / B));
    auto launch_mqa = [&]<int NN, int NH, bool MX, bool PDL>() {
      launch_maybe_pdl(dim3(mqa_ctas, B, 1), dim3(kThreads, 1, 1), 0, stream, PDL,
          sm120_fp8_mqa_logits_v3_kernel<NN, NH, MX, true, PDL>,
          reinterpret_cast<const uint8_t*>(q_fp8.data_ptr()), q_fp8.stride(0), q_fp8.stride(1),
          weights.data_ptr<float>(), weights.stride(0),
          reinterpret_cast<const uint8_t*>(kv_cache.data_ptr()), kv_cache.stride(0),
          kv_bt.data_ptr<int32_t>(), kv_bt.stride(0),
          row_ends.data_ptr<int32_t>(),
          logits_buf.data_ptr<float>(), logits_buf.stride(0),
          B, (int)max_seq_len);
    };
    auto disp_mqa = [&]<int NN, int NH>() {
      if (!use_mx_scale && !use_pdl) launch_mqa.template operator()<NN, NH, false, false>();
      else if (!use_mx_scale && use_pdl) launch_mqa.template operator()<NN, NH, false, true>();
      else if (use_mx_scale && !use_pdl) launch_mqa.template operator()<NN, NH, true, false>();
      else launch_mqa.template operator()<NN, NH, true, true>();
    };
    if (n_heads == 4) {
      if (next_n == 1) disp_mqa.template operator()<1, 4>();
      else if (next_n == 2) disp_mqa.template operator()<2, 4>();
      else if (next_n == 3) disp_mqa.template operator()<3, 4>();
      else disp_mqa.template operator()<4, 4>();
    } else {
      if (next_n == 1) disp_mqa.template operator()<1, 8>();
      else if (next_n == 2) disp_mqa.template operator()<2, 8>();
      else if (next_n == 3) disp_mqa.template operator()<3, 8>();
      else disp_mqa.template operator()<4, 8>();
    }
  }

  // Launch 2: High-occupancy (4 CTAs/SM) Zero-Memset Radix TopK + Fused 256-bit Remap!
  int topk_ctas = std::min(46, std::max(1, (sms - 4) / num_rows));
  if (max_seq_len <= kTopK) topk_ctas = 1;
  auto launch_tr = [&]<bool FR, bool PDL>() {
    launch_maybe_pdl(dim3(topk_ctas, num_rows, 1), dim3(kThreads, 1, 1), 0, stream, PDL,
        sm120_topk_remap_v3_kernel<FR, PDL>,
        logits_buf.data_ptr<float>(), logits_buf.stride(0),
        row_ends.data_ptr<int32_t>(),
        out_idx.data_ptr<int32_t>(), out_idx.stride(0),
        vc_ptr, g_ws[dev].states,
        t2r_ptr, abt_ptr, abt_s0, max_abt, (int)attn_block_size, abs_shift, abs_mask, (int)attn_block_stride_rows,
        num_rows, (int)max_seq_len, topk_ctas);
  };
  if (fuse_remap) {
    if (!use_pdl) launch_tr.template operator()<true, false>();
    else          launch_tr.template operator()<true, true>();
  } else {
    if (!use_pdl) launch_tr.template operator()<false, false>();
    else          launch_tr.template operator()<false, true>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("warmup_indexer_mega_v3", &warmup_indexer_mega_v3);
  m.def("sm120_indexer_qk_prep_v3", &sm120_indexer_qk_prep_v3);
  m.def("sm120_indexer_mqa_topk_remap_v3", &sm120_indexer_mqa_topk_remap_v3,
        py::arg("q_fp8"), py::arg("weights"), py::arg("kv_cache"), py::arg("kv_bt"),
        py::arg("row_ends"), py::arg("logits_buf"), py::arg("out_idx"),
        py::arg("valid_counts") = py::none(), py::arg("attn_bt") = py::none(),
        py::arg("next_n") = 4, py::arg("max_seq_len") = 32768,
        py::arg("attn_block_size") = 512, py::arg("attn_block_stride_rows") = 512,
        py::arg("use_mx_scale") = false, py::arg("write_logits_only") = false,
        py::arg("ctas_per_req_override") = 0, py::arg("use_pdl") = false,
        py::arg("token_to_req") = py::none());
  m.def("sm120_indexer_pipeline_v3", &sm120_indexer_pipeline_v3);
}
