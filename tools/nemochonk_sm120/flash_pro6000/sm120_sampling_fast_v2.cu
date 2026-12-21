// SPDX-License-Identifier: Apache-2.0
// sm120_sampling_fast_v2.cu — Wave-4 W15 Production Wire-Ready SM120 Sampling Suite V2
//
// Drop-in native SM120 replacements for all 3 hot r11 Triton sampling kernels (`43.6 us/step` on stream 17):
//   1. `apply_grammar_bitmask_sm120_v2`:
//        - Single-wave grid `(cdiv(bm_stride, 256), num_masks)` <= 188 SMs, overlapped UVA loads.
//        - 2-pass native 256-bit LDG.256/STG.256 for BF16 (4-pass 256-bit for FP32) with branchless
//          register blend on mixed masks (eliminates 8x scalar 2B write txns!) + 0-traffic skip on 0xFFFFFFFF!
//   2. `compute_local_logits_stats_sm120_v2`:
//        - Native 256-bit LDG.256 + MUFU.EX2 (`ex2.approx.ftz.f32`) + streamlined increasing-index greedy loop.
//        - Supports BOTH int32 & int64 `expanded_idx_mapping`, safely guards `req_state_idx < 0`!
//   3. `resample_sm120_v2` AND 1-Kernel Fused `resample_and_insert_sm120_v2`:
//        - Supports BOTH int32 & int64 `draft_sampled` (r11 uses int32!), `expanded_idx_mapping`, `pos`, `cu_num_logits`!
//        - Safely guards `req_state_idx < 0` (dummy/padded CUDA-graph requests)!
//        - Native 256-bit LDG.256 (`BLOCK_SIZE=2048`, 128 threads = 1 single LDG.256/thread, 128 CTAs = 1 wave!).
//        - Unconditional warp-level all-`-inf` fast skip (`__all_sync`, 0 warp divergence, mathematically exact!).
//        - `resample_and_insert_sm120_v2` fuses `_resample_kernel` + `_insert_resampled_kernel` into ONE launch
//          with ZERO intermediate tensor allocations (last-CTA atomic reduction, 0 COM-011, 0 STACK)!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <mutex>
#include <unordered_map>

namespace sm120_sampling_v2 {

struct __align__(32) u32x8 {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ u32x8 ld256_global(const void* p) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p));
  r.lo.x = (uint32_t)a; r.lo.y = (uint32_t)(a >> 32);
  r.lo.z = (uint32_t)b; r.lo.w = (uint32_t)(b >> 32);
  r.hi.x = (uint32_t)c; r.hi.y = (uint32_t)(c >> 32);
  r.hi.z = (uint32_t)d; r.hi.w = (uint32_t)(d >> 32);
  return r;
}

__device__ __forceinline__ void st256_global(void* p, u32x8 r) {
  const uint64_t a = (uint64_t)r.lo.x | ((uint64_t)r.lo.y << 32);
  const uint64_t b = (uint64_t)r.lo.z | ((uint64_t)r.lo.w << 32);
  const uint64_t c = (uint64_t)r.hi.x | ((uint64_t)r.hi.y << 32);
  const uint64_t d = (uint64_t)r.hi.z | ((uint64_t)r.hi.w << 32);
  asm volatile("st.global.v4.u64 [%0], {%1, %2, %3, %4};"
               ::"l"(p), "l"(a), "l"(b), "l"(c), "l"(d) : "memory");
}

__device__ __forceinline__ void fence_release_gpu() {
  asm volatile("fence.release.gpu;" ::: "memory");
}

__device__ __forceinline__ unsigned atom_acq_rel_gpu_add_u32(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

// Helpers to read int32 or int64 index tensors transparently (0 overhead!)
__device__ __forceinline__ int64_t load_idx_any(const void* ptr, bool is_i64, int64_t idx) {
  return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

// =============================================================================
// 1. Single-Wave 256-bit Branchless-Blend Overlapped-UVA Grammar Bitmask V2
// =============================================================================
template <typename T>
__global__ void __launch_bounds__(256)
    sm120_apply_grammar_bitmask_v2_kernel(
        T* __restrict__ logits,
        int64_t logits_stride,
        const int32_t* __restrict__ logits_indices,
        const int32_t* __restrict__ cu_num_logits,
        const int32_t* __restrict__ bitmask,
        int64_t bitmask_stride,
        int vocab_size,
        int mask_stride) {
  const int bitmask_idx = blockIdx.y;
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int word_base = blockIdx.x * 256 + warp_in_cta * 32;  // 256 words = 8192 tokens/CTA
  const int my_word_idx = word_base + lane;

  // Issue BOTH PCIe UVA reads concurrently at entry!
  const int mapping_idx = logits_indices[bitmask_idx];
  const uint32_t w = (my_word_idx < bitmask_stride)
                         ? static_cast<uint32_t>(bitmask[(int64_t)bitmask_idx * bitmask_stride + my_word_idx])
                         : 0xFFFFFFFFu;

  const uint32_t dirty = __ballot_sync(0xffffffffu, w != 0xFFFFFFFFu);
  if (dirty == 0u) return;

  const int req_idx = mapping_idx / mask_stride;
  const int position_idx = mapping_idx - req_idx * mask_stride;
  const int base_logit_idx = cu_num_logits[req_idx];
  const int num_req_logits = cu_num_logits[req_idx + 1] - base_logit_idx;
  if (position_idx >= num_req_logits) return;

  T* row = logits + (int64_t)(base_logit_idx + position_idx) * logits_stride;
  const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);

  if constexpr (sizeof(T) == 2) {
    constexpr uint32_t kInf2 = 0xFF80FF80u;
    const u32x8 v_inf256 = {make_uint4(kInf2, kInf2, kInf2, kInf2), make_uint4(kInf2, kInf2, kInf2, kInf2)};
    const __nv_bfloat16 neg_inf = __ushort_as_bfloat16(0xFF80u);
    // 2-pass 256-bit (16 BF16 tokens = 32B per lane per pass -> 512 tokens/warp/pass!)
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      if (((dirty >> (pass * 16)) & 0xFFFFu) == 0u) continue;
      const uint32_t wk = __shfl_sync(0xffffffffu, w, pass * 16 + (lane >> 1));
      const uint32_t m16 = (wk >> ((lane & 1) << 4)) & 0xFFFFu;
      if (m16 == 0xFFFFu) continue;
      const int tok0 = ((word_base + pass * 16) << 5) + (lane << 4);
      if (aligned32 && tok0 + 16 <= vocab_size) {
        if (m16 == 0u) {
          st256_global(row + tok0, v_inf256);
        } else {
          u32x8 orig = ld256_global(row + tok0);
          uint32_t* ow = reinterpret_cast<uint32_t*>(&orig);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const uint32_t klo = ((m16 >> (2 * k)) & 1u) ? 0x0000FFFFu : 0x00000000u;
            const uint32_t khi = ((m16 >> (2 * k + 1)) & 1u) ? 0xFFFF0000u : 0x00000000u;
            const uint32_t keep = klo | khi;
            ow[k] = (ow[k] & keep) | (kInf2 & ~keep);
          }
          st256_global(row + tok0, orig);
        }
      } else {
#pragma unroll
        for (int b = 0; b < 16; ++b) {
          if (((m16 >> b) & 1u) == 0u && tok0 + b < vocab_size) row[tok0 + b] = neg_inf;
        }
      }
    }
  } else {
    constexpr uint32_t kInfF = 0xFF800000u;
    const u32x8 v_inf256 = {make_uint4(kInfF, kInfF, kInfF, kInfF), make_uint4(kInfF, kInfF, kInfF, kInfF)};
    // 4-pass 256-bit (8 FP32 tokens = 32B per lane per pass -> 256 tokens/warp/pass!)
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
      if (((dirty >> (pass * 8)) & 0xFFu) == 0u) continue;
      const uint32_t wk = __shfl_sync(0xffffffffu, w, pass * 8 + (lane >> 2));
      const uint32_t m8 = (wk >> ((lane & 3) << 3)) & 0xFFu;
      if (m8 == 0xFFu) continue;
      const int tok0 = ((word_base + pass * 8) << 5) + (lane << 3);
      if (aligned32 && tok0 + 8 <= vocab_size) {
        if (m8 == 0u) {
          st256_global(row + tok0, v_inf256);
        } else {
          u32x8 orig = ld256_global(row + tok0);
          uint32_t* ow = reinterpret_cast<uint32_t*>(&orig);
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            ow[k] = ((m8 >> k) & 1u) ? ow[k] : kInfF;
          }
          st256_global(row + tok0, orig);
        }
      } else {
#pragma unroll
        for (int b = 0; b < 8; ++b) {
          if (((m8 >> b) & 1u) == 0u && tok0 + b < vocab_size) row[tok0 + b] = -INFINITY;
        }
      }
    }
  }
}

// =============================================================================
// Vectorized 16-element BF16 / FP32 Loaders (Native 256-bit LDG.256!)
// =============================================================================
template <typename T>
__device__ __forceinline__ void load16_as_f32_aligned32(const T* ptr, float (&out)[16]) {
  if constexpr (sizeof(T) == 2) {
    const u32x8 raw = ld256_global(ptr);
    out[0] = __uint_as_float(raw.lo.x << 16);
    out[1] = __uint_as_float(raw.lo.x & 0xFFFF0000u);
    out[2] = __uint_as_float(raw.lo.y << 16);
    out[3] = __uint_as_float(raw.lo.y & 0xFFFF0000u);
    out[4] = __uint_as_float(raw.lo.z << 16);
    out[5] = __uint_as_float(raw.lo.z & 0xFFFF0000u);
    out[6] = __uint_as_float(raw.lo.w << 16);
    out[7] = __uint_as_float(raw.lo.w & 0xFFFF0000u);
    out[8] = __uint_as_float(raw.hi.x << 16);
    out[9] = __uint_as_float(raw.hi.x & 0xFFFF0000u);
    out[10] = __uint_as_float(raw.hi.y << 16);
    out[11] = __uint_as_float(raw.hi.y & 0xFFFF0000u);
    out[12] = __uint_as_float(raw.hi.z << 16);
    out[13] = __uint_as_float(raw.hi.z & 0xFFFF0000u);
    out[14] = __uint_as_float(raw.hi.w << 16);
    out[15] = __uint_as_float(raw.hi.w & 0xFFFF0000u);
  } else {
    const u32x8 a = ld256_global(ptr);
    const u32x8 b = ld256_global(ptr + 8);
    out[0] = __uint_as_float(a.lo.x); out[1] = __uint_as_float(a.lo.y);
    out[2] = __uint_as_float(a.lo.z); out[3] = __uint_as_float(a.lo.w);
    out[4] = __uint_as_float(a.hi.x); out[5] = __uint_as_float(a.hi.y);
    out[6] = __uint_as_float(a.hi.z); out[7] = __uint_as_float(a.hi.w);
    out[8] = __uint_as_float(b.lo.x); out[9] = __uint_as_float(b.lo.y);
    out[10] = __uint_as_float(b.lo.z); out[11] = __uint_as_float(b.lo.w);
    out[12] = __uint_as_float(b.hi.x); out[13] = __uint_as_float(b.hi.y);
    out[14] = __uint_as_float(b.hi.z); out[15] = __uint_as_float(b.hi.w);
  }
}

template <typename T>
__device__ __forceinline__ void load16_as_f32_safe(const T* base, int idx, int limit, bool aligned32, float (&out)[16]) {
  if (aligned32 && idx + 16 <= limit) {
    load16_as_f32_aligned32<T>(base + idx, out);
  } else {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      if constexpr (sizeof(T) == 2) out[k] = (idx + k < limit) ? __bfloat162float(base[idx + k]) : -INFINITY;
      else out[k] = (idx + k < limit) ? base[idx + k] : -INFINITY;
    }
  }
}

template <typename T>
__device__ __forceinline__ void load8_as_f32_safe(const T* base, int idx, int limit, bool aligned16, float (&out)[8]) {
  if (aligned16 && idx + 8 <= limit) {
    if constexpr (sizeof(T) == 2) {
      const uint4 raw = *reinterpret_cast<const uint4*>(base + idx);
      out[0] = __uint_as_float(raw.x << 16);
      out[1] = __uint_as_float(raw.x & 0xFFFF0000u);
      out[2] = __uint_as_float(raw.y << 16);
      out[3] = __uint_as_float(raw.y & 0xFFFF0000u);
      out[4] = __uint_as_float(raw.z << 16);
      out[5] = __uint_as_float(raw.z & 0xFFFF0000u);
      out[6] = __uint_as_float(raw.w << 16);
      out[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    } else {
      const float4 a = *reinterpret_cast<const float4*>(base + idx);
      const float4 b = *reinterpret_cast<const float4*>(base + idx + 4);
      out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
      out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if constexpr (sizeof(T) == 2) out[k] = (idx + k < limit) ? __bfloat162float(base[idx + k]) : -INFINITY;
      else out[k] = (idx + k < limit) ? base[idx + k] : -INFINITY;
    }
  }
}

// =============================================================================
// 2. Fast Local Logits Stats Kernel V2 (Native LDG.256 + MUFU.EX2 + i32/i64 safe)
// =============================================================================
template <typename T, int BLOCK_SIZE>
__global__ void __launch_bounds__(256)
    sm120_compute_local_logits_stats_v2_kernel(
        int64_t* __restrict__ target_local_argmax, int64_t argmax_stride,
        float* __restrict__ target_local_max, int64_t max_stride,
        float* __restrict__ target_local_sumexp, int64_t sumexp_stride,
        const T* __restrict__ target_logits, int64_t logits_stride,
        const void* __restrict__ expanded_idx_mapping, bool idx_map_i64,
        const int32_t* __restrict__ expanded_local_pos,
        const float* __restrict__ temp_ptr,
        int vocab_size, int num_logits) {
  const int logit_idx = blockIdx.y;
  const int next_local_pos = (logit_idx + 1 < num_logits) ? expanded_local_pos[logit_idx + 1] : 0;
  if (next_local_pos == 0) return;

  const int64_t req_state_idx = load_idx_any(expanded_idx_mapping, idx_map_i64, logit_idx);
  const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
  const int block_idx = blockIdx.x;
  const int base_col = block_idx * BLOCK_SIZE;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const T* row = target_logits + (int64_t)logit_idx * logits_stride;
  const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
  const bool full_blk = aligned32 && (base_col + BLOCK_SIZE <= vocab_size);

  constexpr int kWarps = 8;
  __shared__ float s_val[kWarps];
  __shared__ int s_idx[kWarps];

  constexpr int kChunks = BLOCK_SIZE / (256 * 16);  // 1 for 4096, 2 for 8192

  if (temp == 0.0f) {
    float best_v = -INFINITY;
    int best_i = base_col + tid * 16;
    bool has_val = false;
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
      const int col = base_col + (ch * 256 + tid) * 16;
      float vals[16];
      if (full_blk) load16_as_f32_aligned32<T>(row + col, vals);
      else load16_as_f32_safe<T>(row, col, vocab_size, aligned32, vals);
      // Strictly increasing token index within each chunk and across chunks ->
      // only `>` (or NaN) can replace `best_v` (automatically preserves lowest index on ties!)
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const float v = vals[k];
        const int i = col + k;
        if (!has_val || v > best_v || (v != v && !(best_v != best_v))) {
          best_v = v; best_i = i; has_val = true;
        }
      }
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, sh);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, sh);
      if (ov > best_v || (ov == best_v && oi < best_i) || (ov != ov && !(best_v != best_v))) {
        best_v = ov; best_i = oi;
      }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < kWarps) ? s_val[lane] : -INFINITY;
      int i = (lane < kWarps) ? s_idx[lane] : (vocab_size + 1);
#pragma unroll
      for (int sh = 4; sh >= 1; sh >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, sh);
        const int oi = __shfl_xor_sync(0xffffffffu, i, sh);
        if (ov > v || (ov == v && oi < i) || (ov != ov && !(v != v))) { v = ov; i = oi; }
      }
      if (lane == 0) {
        target_local_argmax[(int64_t)logit_idx * argmax_stride + block_idx] = (int64_t)i;
        target_local_max[(int64_t)logit_idx * max_stride + block_idx] = v;
      }
    }
  } else {
    float buf[kChunks][16];
    float lmax = -INFINITY;
#pragma unroll
    for (int ch = 0; ch < kChunks; ++ch) {
      const int col = base_col + (ch * 256 + tid) * 16;
      if (full_blk) load16_as_f32_aligned32<T>(row + col, buf[ch]);
      else load16_as_f32_safe<T>(row, col, vocab_size, aligned32, buf[ch]);
#pragma unroll
      for (int k = 0; k < 16; ++k) lmax = fmaxf(lmax, buf[ch][k]);
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, sh));
    if (lane == 0) s_val[warp] = lmax;
    __syncthreads();
    if (warp == 0) {
      float m = (lane < kWarps) ? s_val[lane] : -INFINITY;
#pragma unroll
      for (int sh = 4; sh >= 1; sh >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, sh));
      if (lane == 0) s_val[0] = m;
    }
    __syncthreads();
    const float bmax = s_val[0];

    float lsum = 0.0f;
    if (bmax > -INFINITY) {
      constexpr float kLog2e = 1.4426950408889634f;
      const float neg_bmax_l2e = -bmax * kLog2e;
#pragma unroll
      for (int ch = 0; ch < kChunks; ++ch) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          float e;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(fmaf(buf[ch][k], kLog2e, neg_bmax_l2e)));
          lsum += e;
        }
      }
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, sh);
    if (lane == 0) s_val[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
      float s = (lane < kWarps) ? s_val[lane] : 0.0f;
#pragma unroll
      for (int sh = 4; sh >= 1; sh >>= 1) s += __shfl_xor_sync(0xffffffffu, s, sh);
      if (lane == 0) {
        target_local_max[(int64_t)logit_idx * max_stride + block_idx] = bmax;
        target_local_sumexp[(int64_t)logit_idx * sumexp_stride + block_idx] = (bmax > -INFINITY) ? s : 0.0f;
      }
    }
  }
}

// =============================================================================
// 3. Fast SM120 Resample V4 (LDG.256, 128t/CTA single-wave, warp -inf fast skip)
//    + 1-Kernel Fused Resample + Insert (`FUSE_INSERT = true`)!
// =============================================================================
__device__ __forceinline__ uint32_t rotl32(uint32_t v, int sh) { return (v << sh) | (v >> (32 - sh)); }

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_prefix(int64_t seed, int64_t pos, uint32_t domain = 0u) {
  uint32_t h = domain;
  h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>((static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFull));
  h = murmur3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFull));
  return h;
}

__device__ __forceinline__ uint32_t murmur3_finish(uint32_t h_prefix, uint32_t offset) {
  return murmur3_fmix32(murmur3_mix(h_prefix, offset) ^ 16u);
}

__device__ __forceinline__ float murmur3_uniform32_fast(uint32_t h_prefix, uint32_t offset) {
  const uint32_t r = murmur3_finish(h_prefix, offset);
  const float hi = static_cast<float>(static_cast<int32_t>(r >> 16));
  const float lo = static_cast<float>(static_cast<int32_t>(r & 0xFFFFu));
  return fmaf(hi, 1.52587890625e-05f, fmaf(lo, 2.3283064365386963e-10f, 1.1641532182693481e-10f));
}

__device__ __forceinline__ double murmur3_uniform64_fast(uint32_t h_lo, uint32_t h_hi, uint32_t offset) {
  const uint64_t lo = murmur3_finish(h_lo, offset);
  const uint64_t hi = murmur3_finish(h_hi, offset);
  const uint64_t r53 = ((hi << 32) | lo) >> 11;
  double u = (static_cast<double>(r53) + 0.5) * 1.1102230246251565e-16;
  return (u == 1.0) ? (u - 1.1102230246251565e-16) : u;
}

__device__ __forceinline__ float fast_ln_f32(float x) {
  float lg2;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg2) : "f"(x));
  return lg2 * 0.6931471805599453f;
}

__device__ __forceinline__ float gumbel_noise_f32_branchless(uint32_t h_prefix, uint32_t token_id) {
  const float u = murmur3_uniform32_fast(h_prefix, token_id);
  float p = fmaf(u, 1.0f / 8.0f, 1.0f / 7.0f);
  p = fmaf(u, p, 1.0f / 6.0f);
  p = fmaf(u, p, 1.0f / 5.0f);
  p = fmaf(u, p, 1.0f / 4.0f);
  p = fmaf(u, p, 1.0f / 3.0f);
  p = fmaf(u, p, 1.0f / 2.0f);
  p = fmaf(u, p, 1.0f);
  const float series = -u * p;
  const float direct = fast_ln_f32(fmaxf(1.0f - u, 5.960464477539063e-08f));
  const float l1p = (u < 0.25f) ? series : direct;
  return -fast_ln_f32(-l1p);
}

// Unified Resample V2 Kernel:
//   - BLOCK_SIZE=1024 -> 128 threads x 8 elems (LDG.128)
//   - BLOCK_SIZE=2048 -> 128 threads x 16 elems (1 single LDG.256/thread! 128 CTAs = 1 wave!)
//   - FUSE_INSERT=false: writes `[num_reqs, num_blocks]` local argmax/max (100% drop-in for _resample_kernel)
//   - FUSE_INSERT=true:  writes into internal workspace + last CTA reduces & writes `sampled[req, num_sampled]`
//                        AND increments `num_sampled[req] += 1` (replaces BOTH _resample_kernel + _insert_resampled_kernel!)
template <typename T, typename AccT, int BLOCK_SIZE, bool FUSE_INSERT>
__global__ void __launch_bounds__(128)
    sm120_resample_v4_kernel(
        int64_t* __restrict__ resampled_local_argmax, int64_t argmax_stride,
        AccT* __restrict__ resampled_local_max, int64_t max_stride,
        int64_t* __restrict__ sampled_out, int64_t sampled_stride,
        unsigned* __restrict__ done_cnt,
        const T* __restrict__ target_logits, int64_t logits_stride,
        int32_t* __restrict__ rejected_step,  // == num_sampled in vLLM!
        const int32_t* __restrict__ cu_num_logits,
        const void* __restrict__ expanded_idx_mapping, bool idx_map_i64,
        const void* __restrict__ draft_sampled, bool draft_i64,
        const float* __restrict__ temp_ptr,
        const int64_t* __restrict__ seed_ptr,
        const void* __restrict__ pos_ptr, bool pos_i64,
        int vocab_size) {
  const int req_idx = blockIdx.y;
  const int block_idx = blockIdx.x;
  const int num_blocks = gridDim.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const int resample_idx = rejected_step[req_idx];
  const int start_idx = cu_num_logits[req_idx];
  const int end_idx = cu_num_logits[req_idx + 1];
  const int resample_token_idx = start_idx + resample_idx;
  const int64_t req_state_idx = load_idx_any(expanded_idx_mapping, idx_map_i64, resample_token_idx);
  const float temp = (req_state_idx >= 0) ? temp_ptr[req_state_idx] : 0.0f;
  const bool is_bonus = (resample_token_idx == end_idx - 1);
  if (temp == 0.0f && !is_bonus) {
    if constexpr (FUSE_INSERT) {
      if (block_idx == 0 && tid == 0) {
        rejected_step[req_idx] = resample_idx + 1;
      }
    }
    return;
  }

  const int64_t rej_draft = is_bonus ? -1ll : load_idx_any(draft_sampled, draft_i64, resample_token_idx + 1);
  const int base_col = block_idx * BLOCK_SIZE;
  const T* row = target_logits + (int64_t)resample_token_idx * logits_stride;
  const bool aligned32 = ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);

  constexpr int kWarps = 4;  // 128 threads = 4 warps!
  __shared__ AccT s_val[kWarps];
  __shared__ int s_idx[kWarps];
  __shared__ int s_is_last;

  constexpr int kElems = BLOCK_SIZE / 128;  // 8 for 1024, 16 for 2048
  const int idx = base_col + tid * kElems;
  float vals[kElems];
  if constexpr (kElems == 16) {
    if (aligned32 && base_col + BLOCK_SIZE <= vocab_size) load16_as_f32_aligned32<T>(row + idx, vals);
    else load16_as_f32_safe<T>(row, idx, vocab_size, aligned32, vals);
  } else {
    load8_as_f32_safe<T>(row, idx, vocab_size, aligned16, vals);
  }

  AccT best_v = static_cast<AccT>(-INFINITY);
  int best_i = idx;
  bool cta_all_neginf = false;

  if (temp != 0.0f) {
    // CTA-level all-`-inf` fast exit (skips ALL Murmur3, MUFU.LG2, warp shuffles & SMEM reductions!)
    // Mathematically 100% exact because gumbel_noise is strictly finite -> (-inf + finite == -inf)!
    const bool blk_has_rej = (rej_draft >= base_col && rej_draft < base_col + BLOCK_SIZE);
    bool any_non_neginf = false;
#pragma unroll
    for (int k = 0; k < kElems; ++k) {
      if (blk_has_rej && (idx + k) == rej_draft) vals[k] = -INFINITY;
      if (vals[k] != -INFINITY) any_non_neginf = true;
    }
    if (!__syncthreads_or(any_non_neginf)) {
      cta_all_neginf = true;
      if (tid == 0) {
        resampled_local_argmax[(int64_t)req_idx * argmax_stride + block_idx] = (int64_t)base_col;
        resampled_local_max[(int64_t)req_idx * max_stride + block_idx] = static_cast<AccT>(-INFINITY);
        if constexpr (FUSE_INSERT) {
          fence_release_gpu();
          const unsigned done = atom_acq_rel_gpu_add_u32(done_cnt + req_idx, 1u);
          if (done == (unsigned)num_blocks - 1u) {
            done_cnt[req_idx] = 0u;
            s_is_last = 1;
          } else {
            s_is_last = 0;
          }
        }
      }
      if constexpr (!FUSE_INSERT) return;
    } else if (__any_sync(0xffffffffu, any_non_neginf)) {
      const int64_t seed = (req_state_idx >= 0) ? seed_ptr[req_state_idx] : 0ll;
      const int64_t pos = load_idx_any(pos_ptr, pos_i64, resample_token_idx);
      const uint32_t h_lo = murmur3_prefix(seed, pos, 0u);
      const uint32_t h_hi = (sizeof(AccT) == 8) ? murmur3_prefix(seed, pos, 0x9E3779B9u) : 0u;
      const bool full_blk = (base_col + BLOCK_SIZE <= vocab_size);
#pragma unroll
      for (int k = 0; k < kElems; ++k) {
        const int tok = idx + k;
        const float lv = vals[k];
        AccT val;
        if ((full_blk || tok < vocab_size) && lv != -INFINITY) {
          if constexpr (sizeof(AccT) == 8) {
            const double u = murmur3_uniform64_fast(h_lo, h_hi, (uint32_t)tok);
            val = static_cast<double>(lv) + (-log(-log(u)));
          } else {
            val = lv + gumbel_noise_f32_branchless(h_lo, (uint32_t)tok);
          }
        } else {
          val = static_cast<AccT>(-INFINITY);
        }
        // Strictly increasing `tok` -> only `>` or NaN beats `best_v`!
        if (k == 0 || val > best_v || (val != val && !(best_v != best_v))) {
          best_v = val; best_i = tok;
        }
      }
    } else {
      best_v = static_cast<AccT>(-INFINITY);
      best_i = idx;
    }
  } else {
    const bool blk_has_rej = (rej_draft >= base_col && rej_draft < base_col + BLOCK_SIZE);
#pragma unroll
    for (int k = 0; k < kElems; ++k) {
      const int tok = idx + k;
      const AccT val = static_cast<AccT>((blk_has_rej && tok == rej_draft) ? -INFINITY : vals[k]);
      if (k == 0 || val > best_v || (val != val && !(best_v != best_v))) {
        best_v = val; best_i = tok;
      }
    }
  }

  if (!cta_all_neginf) {
    // 4-warp CTA reduction (only 2 inter-warp shuffle steps!)
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
      const AccT ov = __shfl_xor_sync(0xffffffffu, best_v, sh);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, sh);
      if (ov > best_v || (ov == best_v && oi < best_i) || (ov != ov && !(best_v != best_v))) {
        best_v = ov; best_i = oi;
      }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
      AccT v = (lane < kWarps) ? s_val[lane] : static_cast<AccT>(-INFINITY);
      int i = (lane < kWarps) ? s_idx[lane] : (vocab_size + 1);
#pragma unroll
      for (int sh = 2; sh >= 1; sh >>= 1) {
        const AccT ov = __shfl_xor_sync(0xffffffffu, v, sh);
        const int oi = __shfl_xor_sync(0xffffffffu, i, sh);
        if (ov > v || (ov == v && oi < i) || (ov != ov && !(v != v))) { v = ov; i = oi; }
      }
      if (lane == 0) {
        resampled_local_argmax[(int64_t)req_idx * argmax_stride + block_idx] = (int64_t)i;
        resampled_local_max[(int64_t)req_idx * max_stride + block_idx] = v;
        if constexpr (FUSE_INSERT) {
          fence_release_gpu();
          const unsigned done = atom_acq_rel_gpu_add_u32(done_cnt + req_idx, 1u);
          if (done == (unsigned)num_blocks - 1u) {
            done_cnt[req_idx] = 0u;
            s_is_last = 1;
          } else {
            s_is_last = 0;
          }
        }
      }
    }
  }

  if constexpr (FUSE_INSERT) {
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA reduces ALL `num_blocks` entries across its 128 threads -> 1 single launch total!
    // Matches _insert_resampled_kernel: map NaN local_max to -inf so lowest-index finite max wins!
    AccT g_v = static_cast<AccT>(-INFINITY);
    int g_blk = num_blocks;
    for (int b = tid; b < num_blocks; b += 128) {
      AccT bv = resampled_local_max[(int64_t)req_idx * max_stride + b];
      if (bv != bv) bv = static_cast<AccT>(-INFINITY);  // exact _insert_resampled_kernel NaN handling
      if (b == tid || bv > g_v || (bv == g_v && b < g_blk)) {
        g_v = bv;
        g_blk = b;
      }
    }
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
      const AccT ov = __shfl_xor_sync(0xffffffffu, g_v, sh);
      const int ob = __shfl_xor_sync(0xffffffffu, g_blk, sh);
      if (ov > g_v || (ov == g_v && ob < g_blk)) { g_v = ov; g_blk = ob; }
    }
    if (lane == 0) { s_val[warp] = g_v; s_idx[warp] = g_blk; }
    __syncthreads();
    if (warp == 0) {
      AccT v = (lane < kWarps) ? s_val[lane] : static_cast<AccT>(-INFINITY);
      int b = (lane < kWarps) ? s_idx[lane] : num_blocks;
#pragma unroll
      for (int sh = 2; sh >= 1; sh >>= 1) {
        const AccT ov = __shfl_xor_sync(0xffffffffu, v, sh);
        const int ob = __shfl_xor_sync(0xffffffffu, b, sh);
        if (ov > v || (ov == v && ob < b)) { v = ov; b = ob; }
      }
      if (lane == 0) {
        const int win_b = (b < num_blocks) ? b : 0;
        const int64_t win_tok = resampled_local_argmax[(int64_t)req_idx * argmax_stride + win_b];
        sampled_out[(int64_t)req_idx * sampled_stride + resample_idx] = win_tok;
        rejected_step[req_idx] = resample_idx + 1;
      }
    }
  }
}

// Persistent static workspace per CUDA device for 1-kernel fused `resample_and_insert_sm120_v2`
struct ResampleWs {
  int64_t* argmax = nullptr;
  double* max_buf = nullptr;  // sized for double (also fits float)
  unsigned* cnt = nullptr;
  int max_reqs = 0;
  int max_blocks = 0;
};

static ResampleWs& get_ws(int dev, int req_reqs, int req_blocks) {
  static std::mutex mu;
  static std::unordered_map<int, ResampleWs> map;
  std::lock_guard<std::mutex> lk(mu);
  ResampleWs& ws = map[dev];
  if (ws.max_reqs < req_reqs || ws.max_blocks < req_blocks) {
    if (ws.argmax) cudaFree(ws.argmax);
    if (ws.max_buf) cudaFree(ws.max_buf);
    if (ws.cnt) cudaFree(ws.cnt);
    ws.max_reqs = std::max(req_reqs, 128);
    ws.max_blocks = std::max(req_blocks, 256);
    TORCH_CHECK(cudaMalloc(&ws.argmax, (size_t)ws.max_reqs * ws.max_blocks * sizeof(int64_t)) == cudaSuccess);
    TORCH_CHECK(cudaMalloc(&ws.max_buf, (size_t)ws.max_reqs * ws.max_blocks * sizeof(double)) == cudaSuccess);
    TORCH_CHECK(cudaMalloc(&ws.cnt, (size_t)ws.max_reqs * sizeof(unsigned)) == cudaSuccess);
    TORCH_CHECK(cudaMemset(ws.cnt, 0, (size_t)ws.max_reqs * sizeof(unsigned)) == cudaSuccess);
  }
  return ws;
}

}  // namespace sm120_sampling_v2

void warmup_sampling_v2(int64_t max_reqs = 128, int64_t max_blocks = 256) {
  int dev = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  (void)sm120_sampling_v2::get_ws(dev, (int)max_reqs, (int)max_blocks);
}

void apply_grammar_bitmask_sm120_v2(torch::Tensor logits, torch::Tensor logits_indices,
                                    torch::Tensor cu_num_logits, torch::Tensor bitmask, int64_t mask_stride) {
  using namespace sm120_sampling_v2;
  const int num_masks = (int)bitmask.size(0);
  const int bm_stride = (int)bitmask.stride(0);
  const int vocab_size = (int)logits.size(1);
  if (num_masks == 0 || vocab_size == 0) return;
  TORCH_CHECK(logits.stride(1) == 1 && bitmask.stride(1) == 1);
  const int gx = (bm_stride + 255) / 256;
  dim3 g(gx, num_masks, 1), b(256, 1, 1);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  if (logits.dtype() == torch::kBFloat16) {
    sm120_apply_grammar_bitmask_v2_kernel<__nv_bfloat16><<<g, b, 0, st>>>(
        reinterpret_cast<__nv_bfloat16*>(logits.data_ptr()), logits.stride(0),
        logits_indices.data_ptr<int32_t>(), cu_num_logits.data_ptr<int32_t>(),
        bitmask.data_ptr<int32_t>(), bm_stride, vocab_size, (int)mask_stride);
  } else {
    TORCH_CHECK(logits.dtype() == torch::kFloat32);
    sm120_apply_grammar_bitmask_v2_kernel<float><<<g, b, 0, st>>>(
        logits.data_ptr<float>(), logits.stride(0),
        logits_indices.data_ptr<int32_t>(), cu_num_logits.data_ptr<int32_t>(),
        bitmask.data_ptr<int32_t>(), bm_stride, vocab_size, (int)mask_stride);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void compute_local_logits_stats_sm120_v2(
    torch::Tensor target_local_argmax, torch::Tensor target_local_max, torch::Tensor target_local_sumexp,
    torch::Tensor target_logits, torch::Tensor expanded_idx_mapping, torch::Tensor expanded_local_pos,
    torch::Tensor temp, int64_t vocab_size, int64_t block_size = 8192) {
  using namespace sm120_sampling_v2;
  const int num_logits = (int)target_logits.size(0);
  if (num_logits == 0 || vocab_size == 0) return;
  TORCH_CHECK(target_logits.stride(1) == 1);
  TORCH_CHECK(expanded_idx_mapping.dtype() == torch::kInt32 || expanded_idx_mapping.dtype() == torch::kInt64);
  const bool idx_i64 = (expanded_idx_mapping.dtype() == torch::kInt64);
  const int num_blocks = ((int)vocab_size + (int)block_size - 1) / (int)block_size;
  dim3 g(num_blocks, num_logits, 1), b(256, 1, 1);
  auto st = c10::cuda::getCurrentCUDAStream().stream();

  auto launch = [&]<typename T, int BS>() {
    sm120_compute_local_logits_stats_v2_kernel<T, BS><<<g, b, 0, st>>>(
        target_local_argmax.data_ptr<int64_t>(), target_local_argmax.stride(0),
        target_local_max.data_ptr<float>(), target_local_max.stride(0),
        target_local_sumexp.data_ptr<float>(), target_local_sumexp.stride(0),
        reinterpret_cast<const T*>(target_logits.data_ptr()), target_logits.stride(0),
        expanded_idx_mapping.data_ptr(), idx_i64,
        expanded_local_pos.data_ptr<int32_t>(),
        temp.data_ptr<float>(), (int)vocab_size, num_logits);
  };
  if (target_logits.dtype() == torch::kBFloat16) {
    if (block_size == 4096) launch.template operator()<__nv_bfloat16, 4096>();
    else { TORCH_CHECK(block_size == 8192); launch.template operator()<__nv_bfloat16, 8192>(); }
  } else {
    TORCH_CHECK(target_logits.dtype() == torch::kFloat32);
    if (block_size == 4096) launch.template operator()<float, 4096>();
    else { TORCH_CHECK(block_size == 8192); launch.template operator()<float, 8192>(); }
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void resample_sm120_v2(
    torch::Tensor resampled_local_argmax, torch::Tensor resampled_local_max,
    torch::Tensor target_logits, torch::Tensor rejected_step, torch::Tensor cu_num_logits,
    torch::Tensor expanded_idx_mapping, torch::Tensor draft_sampled, torch::Tensor temp,
    torch::Tensor seed, torch::Tensor pos, int64_t vocab_size, int64_t block_size = 1024) {
  using namespace sm120_sampling_v2;
  const int num_reqs = (int)rejected_step.size(0);
  if (num_reqs == 0 || vocab_size == 0) return;
  TORCH_CHECK(target_logits.stride(1) == 1);
  TORCH_CHECK(expanded_idx_mapping.dtype() == torch::kInt32 || expanded_idx_mapping.dtype() == torch::kInt64);
  TORCH_CHECK(draft_sampled.dtype() == torch::kInt32 || draft_sampled.dtype() == torch::kInt64);
  TORCH_CHECK(pos.dtype() == torch::kInt32 || pos.dtype() == torch::kInt64);
  const bool idx_i64 = (expanded_idx_mapping.dtype() == torch::kInt64);
  const bool draft_i64 = (draft_sampled.dtype() == torch::kInt64);
  const bool pos_i64 = (pos.dtype() == torch::kInt64);
  const int num_blocks = ((int)vocab_size + (int)block_size - 1) / (int)block_size;
  dim3 g(num_blocks, num_reqs, 1), b(128, 1, 1);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  const bool use_fp64 = (resampled_local_max.dtype() == torch::kFloat64);

  auto run = [&]<typename T, typename AccT, int BS>() {
    sm120_resample_v4_kernel<T, AccT, BS, false><<<g, b, 0, st>>>(
        resampled_local_argmax.data_ptr<int64_t>(), resampled_local_argmax.stride(0),
        resampled_local_max.data_ptr<AccT>(), resampled_local_max.stride(0),
        nullptr, 0, nullptr,
        reinterpret_cast<const T*>(target_logits.data_ptr()), target_logits.stride(0),
        rejected_step.data_ptr<int32_t>(), cu_num_logits.data_ptr<int32_t>(),
        expanded_idx_mapping.data_ptr(), idx_i64,
        draft_sampled.data_ptr(), draft_i64,
        temp.data_ptr<float>(), seed.data_ptr<int64_t>(),
        pos.data_ptr(), pos_i64, (int)vocab_size);
  };
  auto run_bs = [&]<typename T, typename AccT>() {
    if (block_size == 1024) run.template operator()<T, AccT, 1024>();
    else { TORCH_CHECK(block_size == 2048); run.template operator()<T, AccT, 2048>(); }
  };
  if (target_logits.dtype() == torch::kBFloat16) {
    if (use_fp64) run_bs.template operator()<__nv_bfloat16, double>();
    else run_bs.template operator()<__nv_bfloat16, float>();
  } else {
    TORCH_CHECK(target_logits.dtype() == torch::kFloat32);
    if (use_fp64) run_bs.template operator()<float, double>();
    else run_bs.template operator()<float, float>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// 1-Kernel Fused Resample + Insert (replaces BOTH _resample_kernel AND _insert_resampled_kernel!)
void resample_and_insert_sm120_v2(
    torch::Tensor sampled, torch::Tensor num_sampled,
    torch::Tensor target_logits, torch::Tensor cu_num_logits,
    torch::Tensor expanded_idx_mapping, torch::Tensor draft_sampled, torch::Tensor temp,
    torch::Tensor seed, torch::Tensor pos, int64_t vocab_size, bool use_fp64 = false) {
  using namespace sm120_sampling_v2;
  const int num_reqs = (int)num_sampled.size(0);
  if (num_reqs == 0 || vocab_size == 0) return;
  TORCH_CHECK(target_logits.stride(1) == 1);
  TORCH_CHECK(expanded_idx_mapping.dtype() == torch::kInt32 || expanded_idx_mapping.dtype() == torch::kInt64);
  TORCH_CHECK(draft_sampled.dtype() == torch::kInt32 || draft_sampled.dtype() == torch::kInt64);
  TORCH_CHECK(pos.dtype() == torch::kInt32 || pos.dtype() == torch::kInt64);
  const bool idx_i64 = (expanded_idx_mapping.dtype() == torch::kInt64);
  const bool draft_i64 = (draft_sampled.dtype() == torch::kInt64);
  const bool pos_i64 = (pos.dtype() == torch::kInt64);
  constexpr int BS = 2048;  // 128 CTAs for V=262144 -> 1 single wave on 188 SMs!
  const int num_blocks = ((int)vocab_size + BS - 1) / BS;
  int dev = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  ResampleWs& ws = get_ws(dev, num_reqs, num_blocks);
  dim3 g(num_blocks, num_reqs, 1), b(128, 1, 1);
  auto st = c10::cuda::getCurrentCUDAStream().stream();

  auto run = [&]<typename T, typename AccT>() {
    sm120_resample_v4_kernel<T, AccT, BS, true><<<g, b, 0, st>>>(
        ws.argmax, ws.max_blocks,
        reinterpret_cast<AccT*>(ws.max_buf), ws.max_blocks,
        sampled.data_ptr<int64_t>(), sampled.stride(0),
        ws.cnt,
        reinterpret_cast<const T*>(target_logits.data_ptr()), target_logits.stride(0),
        num_sampled.data_ptr<int32_t>(), cu_num_logits.data_ptr<int32_t>(),
        expanded_idx_mapping.data_ptr(), idx_i64,
        draft_sampled.data_ptr(), draft_i64,
        temp.data_ptr<float>(), seed.data_ptr<int64_t>(),
        pos.data_ptr(), pos_i64, (int)vocab_size);
  };
  if (target_logits.dtype() == torch::kBFloat16) {
    if (use_fp64) run.template operator()<__nv_bfloat16, double>();
    else run.template operator()<__nv_bfloat16, float>();
  } else {
    TORCH_CHECK(target_logits.dtype() == torch::kFloat32);
    if (use_fp64) run.template operator()<float, double>();
    else run.template operator()<float, float>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("warmup_sampling_v2", &warmup_sampling_v2,
        py::arg("max_reqs") = 128, py::arg("max_blocks") = 256);
  m.def("apply_grammar_bitmask_sm120_v2", &apply_grammar_bitmask_sm120_v2);
  m.def("compute_local_logits_stats_sm120_v2", &compute_local_logits_stats_sm120_v2,
        py::arg("target_local_argmax"), py::arg("target_local_max"), py::arg("target_local_sumexp"),
        py::arg("target_logits"), py::arg("expanded_idx_mapping"), py::arg("expanded_local_pos"),
        py::arg("temp"), py::arg("vocab_size"), py::arg("block_size") = 8192);
  m.def("resample_sm120_v2", &resample_sm120_v2,
        py::arg("resampled_local_argmax"), py::arg("resampled_local_max"),
        py::arg("target_logits"), py::arg("rejected_step"), py::arg("cu_num_logits"),
        py::arg("expanded_idx_mapping"), py::arg("draft_sampled"), py::arg("temp"),
        py::arg("seed"), py::arg("pos"), py::arg("vocab_size"),
        py::arg("block_size") = 1024);
  m.def("resample_and_insert_sm120_v2", &resample_and_insert_sm120_v2,
        py::arg("sampled"), py::arg("num_sampled"),
        py::arg("target_logits"), py::arg("cu_num_logits"),
        py::arg("expanded_idx_mapping"), py::arg("draft_sampled"), py::arg("temp"),
        py::arg("seed"), py::arg("pos"), py::arg("vocab_size"),
        py::arg("use_fp64") = false);
}
