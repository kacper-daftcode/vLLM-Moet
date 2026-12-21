// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Fused GDP Pre/Post Pipeline + MoE Router/Act Kernels
// for Mistral 5 / NemoChonk-Flash-422B-A24B-Preview.
//
// V2 SM120 Micro-Architectural Optimizations:
//   - Hardware PDL (`cudaLaunchAttributeProgrammaticStreamSerialization` + `griddepcontrol`)
//   - Single-instruction `__fdividef` (`MUFU.RCP`) + `__expf` (`MUFU.EX2`) in SiLU (0 branches!)
//   - Pre-sorted register-shift + `REDUX.SYNC.MAX.U32` (`__reduce_max_sync`) branchless Top-10
//     of 512 (0 stack, 0 BSSY/BSYNC, 1 BAR vs Triton's 11 BARs!)
//   - Single-instruction SM120 `max.NaN.f32` + `tanh.approx.f32` in `clamped_relu2_sm120`

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace nemochonk_gdp_fused {

// -----------------------------------------------------------------------------
// SM120 Hardware PDL helpers (CUDA-Graph capture safe on SM90/SM100/SM120)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline void launch_pdl_kernel(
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

// -----------------------------------------------------------------------------
// Fast BF16 <-> FP32 bit helpers (zero UB, exact IEEE bit conversion)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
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

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_exp_neg_ftz(float x) {
  // Single raw MUFU.EX2 (eliminates COM-018 4-insn non-FTZ halving/squaring wrapper!)
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * -1.44269504088896340736f));
  return r;
}

__device__ __forceinline__ float fast_silu_f32(float x) {
  // Single MUFU.EX2 + MUFU.RCP (0 branches, 0 COM-018 wrappers!)
  return __fdividef(x, 1.0f + fast_exp_neg_ftz(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, sh);
  }
  return v;
}

// =============================================================================
// KERNEL FAMILY 1: `gdp_pre_fused_sm120`
// Fused width-4 causal_conv1d_update + SiLU (strided x in-place or out-of-place)
// + fused `cake_window_slots` (`snapshot_slots` & `read_slots`).
// =============================================================================

template <typename IdxT>
__device__ __forceinline__ int64_t load_idx_t(const IdxT* ptr, int64_t off) {
  // Plain global load (no __ldg / LDG.E.CONSTANT) to stay 100% safe under SM120 PDL (COM-007).
  return (int64_t)ptr[off];
}

// Fast vectorized kernel (`stride_cs_dim == 1`, `dim % 2 == 0`).
// Prefetches static `conv_weight` BEFORE `pdl_wait()`, and avoids `const __restrict__` / `__ldg`
// on dynamic predecessor-written `x_u32` so ptxas NEVER hoists dynamic loads above ACQBULK (COM-007)!
template <int BLOCK_THREADS, bool IS_SPEC, bool COMPUTE_SLOTS, bool HAS_INIT_MASK, bool USE_PDL, typename IdxT>
__global__ void __launch_bounds__(BLOCK_THREADS)
gdp_pre_fused_vec2_kernel(
    uint32_t* x_u32,
    uint32_t* out_u32,
    uint32_t* conv_state_u32,
    const uint4* __restrict__ conv_weight_u4,
    const IdxT* state_indices,
    const IdxT* query_start_loc,
    const IdxT* num_accepted,
    const uint8_t* has_init_state,
    int32_t* __restrict__ snapshot_slots_out,
    int32_t* __restrict__ read_slots_out,
    int64_t stride_x_tok_u32,
    int64_t stride_o_tok_u32,
    int64_t stride_cs_seq_u32,
    int64_t stride_cs_tok_u32,
    int64_t si_sb,
    int64_t si_sw,
    int dim_pairs,
    int num_cache_lines,
    int B,
    int W,
    int64_t null_block_id,
    int64_t pad_slot_id) {
  const int b = blockIdx.x;
  if (b >= B) {
    return;
  }

  // Prefetch independent inputs BEFORE `pdl_wait()`: conv_weight, state_indices, conv_state!
  const int pair_idx = blockIdx.y * BLOCK_THREADS + threadIdx.x;

  // Step 0: Fused `cake_window_slots` in CTA (b, 0) — does NOT depend on wqkv_gate!
  if constexpr (COMPUTE_SLOTS) {
    if (blockIdx.y == 0) {
      for (int w = threadIdx.x; w < W; w += BLOCK_THREADS) {
        int64_t raw = load_idx_t(state_indices, (int64_t)b * si_sb + (int64_t)w * si_sw);
        int32_t s = (raw == null_block_id || raw == pad_slot_id) ? -1 : (int32_t)raw;
        snapshot_slots_out[(int64_t)b * W + w] = s;
      }
      if (threadIdx.x == 0) {
        int64_t acc_idx = 0;
        if constexpr (IS_SPEC) {
          acc_idx = load_idx_t(num_accepted, b) - 1;
          if (acc_idx < 0) acc_idx = 0;
          if (acc_idx >= W) acc_idx = W - 1;
        }
        int64_t raw_r = load_idx_t(state_indices, (int64_t)b * si_sb + acc_idx * si_sw);
        read_slots_out[b] = (raw_r == null_block_id || raw_r == pad_slot_id) ? -1 : (int32_t)raw_r;
      }
    }
  }

  if (pair_idx >= dim_pairs) {
    return;
  }

  const int64_t slot = load_idx_t(state_indices, (int64_t)b * si_sb);
  if (slot == null_block_id || slot == pad_slot_id || slot < 0 || slot >= num_cache_lines) {
    return;
  }

  int64_t q_start, seqlen, offset;
  if constexpr (IS_SPEC) {
    q_start = load_idx_t(query_start_loc, b);
    int64_t q_end = load_idx_t(query_start_loc, b + 1);
    seqlen = q_end - q_start;
    if (seqlen <= 0) {
      return;
    }
    offset = load_idx_t(num_accepted, b) - 1;
    if (offset < 0) offset = 0;
  } else {
    q_start = b;
    seqlen = 1;
    offset = 0;
  }

  // Prefetch weights + prior conv_state BEFORE waiting on `wqkv_gate` (`x_u32`)!
  const uint4 w_raw = __ldg(conv_weight_u4 + pair_idx);
  uint32_t* cs_base = conv_state_u32 + slot * stride_cs_seq_u32 + pair_idx;
  uint32_t s0_u = 0u, s1_u = 0u, s2_u = 0u;
  bool has_init = true;
  if constexpr (HAS_INIT_MASK) {
    has_init = (has_init_state[b] != 0);
  }
  if (has_init) {
    const uint32_t* cs_prior = cs_base + offset * stride_cs_tok_u32;
    s0_u = cs_prior[0];
    s1_u = cs_prior[stride_cs_tok_u32];
    s2_u = cs_prior[2 * stride_cs_tok_u32];
  }

  float w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3;
  unpack_bf16x2(w_raw.x, w0_0, w0_1);
  unpack_bf16x2(w_raw.y, w0_2, w0_3);
  unpack_bf16x2(w_raw.z, w1_0, w1_1);
  unpack_bf16x2(w_raw.w, w1_2, w1_3);

  float s0_0, s0_1, s1_0, s1_1, s2_0, s2_1;
  unpack_bf16x2(s0_u, s0_0, s0_1);
  unpack_bf16x2(s1_u, s1_0, s1_1);
  unpack_bf16x2(s2_u, s2_0, s2_1);

  cs_base[0] = s1_u;
  cs_base[stride_cs_tok_u32] = s2_u;

  // Wait for preceding `wqkv_gate` epilogue before reading `x_u32`.
  if constexpr (USE_PDL) {
    pdl_wait();
  }

  if constexpr (!IS_SPEC) {
    const uint32_t x_u = x_u32[q_start * stride_x_tok_u32 + pair_idx];
    cs_base[2 * stride_cs_tok_u32] = x_u;
    float x0, x1;
    unpack_bf16x2(x_u, x0, x1);
    float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
    float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
    out_u32[q_start * stride_o_tok_u32 + pair_idx] =
        pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
  } else {
    const uint32_t* x_ptr = x_u32 + q_start * stride_x_tok_u32 + pair_idx;
    uint32_t* o_ptr = out_u32 + q_start * stride_o_tok_u32 + pair_idx;
    uint32_t* cs_dst = cs_base + 2 * stride_cs_tok_u32;

    if (seqlen == 4) {
      const uint32_t xv0 = x_ptr[0];
      const uint32_t xv1 = x_ptr[stride_x_tok_u32];
      const uint32_t xv2 = x_ptr[2 * stride_x_tok_u32];
      const uint32_t xv3 = x_ptr[3 * stride_x_tok_u32];

      cs_dst[0] = xv0;
      cs_dst[stride_cs_tok_u32] = xv1;
      cs_dst[2 * stride_cs_tok_u32] = xv2;
      cs_dst[3 * stride_cs_tok_u32] = xv3;

      float x0, x1;
      unpack_bf16x2(xv0, x0, x1);
      {
        float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
        float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
        o_ptr[0] = pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
        s0_0 = s1_0; s1_0 = s2_0; s2_0 = x0;
        s0_1 = s1_1; s1_1 = s2_1; s2_1 = x1;
      }
      unpack_bf16x2(xv1, x0, x1);
      {
        float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
        float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
        o_ptr[stride_o_tok_u32] = pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
        s0_0 = s1_0; s1_0 = s2_0; s2_0 = x0;
        s0_1 = s1_1; s1_1 = s2_1; s2_1 = x1;
      }
      unpack_bf16x2(xv2, x0, x1);
      {
        float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
        float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
        o_ptr[2 * stride_o_tok_u32] = pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
        s0_0 = s1_0; s1_0 = s2_0; s2_0 = x0;
        s0_1 = s1_1; s1_1 = s2_1; s2_1 = x1;
      }
      unpack_bf16x2(xv3, x0, x1);
      {
        float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
        float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
        o_ptr[3 * stride_o_tok_u32] = pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
      }
    } else {
      for (int64_t t = 0; t < seqlen; ++t) {
        const uint32_t xv = x_ptr[t * stride_x_tok_u32];
        cs_dst[t * stride_cs_tok_u32] = xv;
        float x0, x1;
        unpack_bf16x2(xv, x0, x1);
        float a0 = fmaf(x0, w0_3, fmaf(s2_0, w0_2, fmaf(s1_0, w0_1, s0_0 * w0_0)));
        float a1 = fmaf(x1, w1_3, fmaf(s2_1, w1_2, fmaf(s1_1, w1_1, s0_1 * w1_0)));
        o_ptr[t * stride_o_tok_u32] = pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
        s0_0 = s1_0; s1_0 = s2_0; s2_0 = x0;
        s0_1 = s1_1; s1_1 = s2_1; s2_1 = x1;
      }
    }
  }
}

// General fallback kernel (handles dim-first conv_state, odd dim, arbitrary strides)
template <int BLOCK_THREADS, bool IS_SPEC, bool COMPUTE_SLOTS, bool HAS_INIT_MASK, typename IdxT>
__global__ void __launch_bounds__(BLOCK_THREADS)
gdp_pre_fused_general_kernel(
    const uint16_t* __restrict__ x_u16,
    uint16_t* __restrict__ out_u16,
    uint16_t* __restrict__ conv_state_u16,
    const uint16_t* __restrict__ conv_weight_u16,
    const IdxT* __restrict__ state_indices,
    const IdxT* __restrict__ query_start_loc,
    const IdxT* __restrict__ num_accepted,
    const uint8_t* __restrict__ has_init_state,
    int32_t* __restrict__ snapshot_slots_out,
    int32_t* __restrict__ read_slots_out,
    int64_t stride_x_tok,
    int64_t stride_o_tok,
    int64_t stride_cs_seq,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    int64_t si_sb,
    int64_t si_sw,
    int dim,
    int num_cache_lines,
    int B,
    int W,
    int64_t null_block_id,
    int64_t pad_slot_id) {
  const int b = blockIdx.x;
  if (b >= B) return;

  if constexpr (COMPUTE_SLOTS) {
    if (blockIdx.y == 0) {
      for (int w = threadIdx.x; w < W; w += BLOCK_THREADS) {
        int64_t raw = load_idx_t(state_indices, (int64_t)b * si_sb + (int64_t)w * si_sw);
        int32_t s = (raw == null_block_id || raw == pad_slot_id) ? -1 : (int32_t)raw;
        snapshot_slots_out[(int64_t)b * W + w] = s;
      }
      if (threadIdx.x == 0) {
        int64_t acc_idx = 0;
        if constexpr (IS_SPEC) {
          acc_idx = load_idx_t(num_accepted, b) - 1;
          if (acc_idx < 0) acc_idx = 0;
          if (acc_idx >= W) acc_idx = W - 1;
        }
        int64_t raw_r = load_idx_t(state_indices, (int64_t)b * si_sb + acc_idx * si_sw);
        read_slots_out[b] = (raw_r == null_block_id || raw_r == pad_slot_id) ? -1 : (int32_t)raw_r;
      }
    }
  }

  const int c = blockIdx.y * BLOCK_THREADS + threadIdx.x;
  if (c >= dim) return;

  const int64_t slot = load_idx_t(state_indices, (int64_t)b * si_sb);
  if (slot == null_block_id || slot == pad_slot_id || slot < 0 || slot >= num_cache_lines) {
    return;
  }

  int64_t q_start, seqlen, offset;
  if constexpr (IS_SPEC) {
    q_start = load_idx_t(query_start_loc, b);
    int64_t q_end = load_idx_t(query_start_loc, b + 1);
    seqlen = q_end - q_start;
    if (seqlen <= 0) return;
    offset = load_idx_t(num_accepted, b) - 1;
    if (offset < 0) offset = 0;
  } else {
    q_start = b;
    seqlen = 1;
    offset = 0;
  }

  const uint16_t* w_p = conv_weight_u16 + (int64_t)c * 4;
  const float w0 = bf16_bits_to_f32(__ldg(w_p + 0));
  const float w1 = bf16_bits_to_f32(__ldg(w_p + 1));
  const float w2 = bf16_bits_to_f32(__ldg(w_p + 2));
  const float w3 = bf16_bits_to_f32(__ldg(w_p + 3));

  uint16_t* cs_base = conv_state_u16 + slot * stride_cs_seq + (int64_t)c * stride_cs_dim;
  uint16_t s0_u = 0, s1_u = 0, s2_u = 0;
  bool has_init = true;
  if constexpr (HAS_INIT_MASK) {
    has_init = (has_init_state[b] != 0);
  }
  if (has_init) {
    const uint16_t* cs_prior = cs_base + offset * stride_cs_tok;
    s0_u = cs_prior[0];
    s1_u = cs_prior[stride_cs_tok];
    s2_u = cs_prior[2 * stride_cs_tok];
  }
  cs_base[0] = s1_u;
  cs_base[stride_cs_tok] = s2_u;

  float s0 = bf16_bits_to_f32(s0_u);
  float s1 = bf16_bits_to_f32(s1_u);
  float s2 = bf16_bits_to_f32(s2_u);

  for (int64_t t = 0; t < seqlen; ++t) {
    const uint16_t xv_u = x_u16[(q_start + t) * stride_x_tok + c];
    cs_base[(2 + t) * stride_cs_tok] = xv_u;
    const float xv = bf16_bits_to_f32(xv_u);
    float acc = fmaf(xv, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)));
    out_u16[(q_start + t) * stride_o_tok + c] = f32_to_bf16_bits(fast_silu_f32(acc));
    s0 = s1;
    s1 = s2;
    s2 = xv;
  }
}

// =============================================================================
// KERNEL FAMILY 2: `gdp_post_norm_gate_sm120`
// Fused Gated Group RMSNorm (group_size=64 fast path) reading strided `z` (gate)
// directly from `wqkv_gate` output — ZERO `direct_copy`, ZERO `rstd` alloc/store,
// prefetches `w` and `z` BEFORE `pdl_wait()` on `x` (output of `gdp_decode`)!
// =============================================================================

// Variant 0: 1 warp (32 threads) per CTA, 1 (m, g) group of 64 elements per CTA.
template <bool NORM_BEFORE_GATE, bool W_IS_FP32, bool USE_PDL>
__global__ void __launch_bounds__(32)
gdp_post_norm_gate_g64_1w_kernel(
    uint32_t* x_u32,
    uint32_t* z_u32,
    const void* __restrict__ w_ptr,
    uint32_t* y_u32,
    int64_t stride_x_u32,
    int64_t stride_z_u32,
    int64_t stride_y_u32,
    float eps,
    int M,
    int G,
    int num_valid_tokens) {
  const int pid = blockIdx.x;
  const int g = pid % G;
  const int m = pid / G;
  if (m >= M) {
    if constexpr (USE_PDL) {
    }
    return;
  }

  const int lane = threadIdx.x;
  const int col_u32 = g * 32 + lane;

  if (m >= num_valid_tokens) {
    if constexpr (USE_PDL) pdl_wait();
    y_u32[(int64_t)m * stride_y_u32 + col_u32] = 0u;
    if constexpr (USE_PDL) {
    }
    return;
  }

  // Prefetch independent `z` (from earlier wqkv_gate) and static `w` before waiting on `gdp_decode` (`x`)!
  const uint32_t z_raw = z_u32[(int64_t)m * stride_z_u32 + col_u32];
  float w0, w1;
  if constexpr (W_IS_FP32) {
    const float2 w2 = __ldg(reinterpret_cast<const float2*>(w_ptr) + col_u32);
    w0 = w2.x;
    w1 = w2.y;
  } else {
    const uint32_t w_raw = __ldg(reinterpret_cast<const uint32_t*>(w_ptr) + col_u32);
    unpack_bf16x2(w_raw, w0, w1);
  }
  float z0, z1;
  unpack_bf16x2(z_raw, z0, z1);
  const float sz0 = fast_silu_f32(z0);
  const float sz1 = fast_silu_f32(z1);

  if constexpr (USE_PDL) pdl_wait();

  const uint32_t x_raw = x_u32[(int64_t)m * stride_x_u32 + col_u32];
  float x0, x1;
  unpack_bf16x2(x_raw, x0, x1);

  float y0, y1;
  if constexpr (!NORM_BEFORE_GATE) {
    const float xg0 = x0 * sz0;
    const float xg1 = x1 * sz1;
    const float ss = warp_sum(fmaf(xg0, xg0, xg1 * xg1));
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
    y0 = (xg0 * rstd) * w0;
    y1 = (xg1 * rstd) * w1;
  } else {
    const float ss = warp_sum(fmaf(x0, x0, x1 * x1));
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
    y0 = ((x0 * rstd) * w0) * sz0;
    y1 = ((x1 * rstd) * w1) * sz1;
  }

  y_u32[(int64_t)m * stride_y_u32 + col_u32] = pack_f32x2_to_bf16x2(y0, y1);
  if constexpr (USE_PDL) {}
}

// Variant 1: 4 warps (128 threads) per CTA, 4 tokens of same group `g` sharing L1 `w`!
template <int WARPS_PER_CTA, bool NORM_BEFORE_GATE, bool W_IS_FP32, bool USE_PDL>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32)
gdp_post_norm_gate_g64_mw_kernel(
    uint32_t* x_u32,
    uint32_t* z_u32,
    const void* __restrict__ w_ptr,
    uint32_t* y_u32,
    int64_t stride_x_u32,
    int64_t stride_z_u32,
    int64_t stride_y_u32,
    float eps,
    int M,
    int G,
    int num_valid_tokens) {
  const int g = blockIdx.y;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int m = blockIdx.x * WARPS_PER_CTA + warp;
  if (m >= M) {
    if constexpr (USE_PDL) {
    }
    return;
  }

  const int col_u32 = g * 32 + lane;
  if (m >= num_valid_tokens) {
    if constexpr (USE_PDL) pdl_wait();
    y_u32[(int64_t)m * stride_y_u32 + col_u32] = 0u;
    if constexpr (USE_PDL) {
    }
    return;
  }

  // Prefetch independent `z` and static `w` + compute `silu(z)` BEFORE `pdl_wait()` on `x`!
  const uint32_t z_raw = z_u32[(int64_t)m * stride_z_u32 + col_u32];
  float w0, w1;
  if constexpr (W_IS_FP32) {
    const float2 w2 = __ldg(reinterpret_cast<const float2*>(w_ptr) + col_u32);
    w0 = w2.x;
    w1 = w2.y;
  } else {
    const uint32_t w_raw = __ldg(reinterpret_cast<const uint32_t*>(w_ptr) + col_u32);
    unpack_bf16x2(w_raw, w0, w1);
  }
  float z0, z1;
  unpack_bf16x2(z_raw, z0, z1);
  const float sz0 = fast_silu_f32(z0);
  const float sz1 = fast_silu_f32(z1);

  if constexpr (USE_PDL) pdl_wait();

  const uint32_t x_raw = x_u32[(int64_t)m * stride_x_u32 + col_u32];
  float x0, x1;
  unpack_bf16x2(x_raw, x0, x1);

  float y0, y1;
  if constexpr (!NORM_BEFORE_GATE) {
    const float xg0 = x0 * sz0;
    const float xg1 = x1 * sz1;
    const float ss = warp_sum(fmaf(xg0, xg0, xg1 * xg1));
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
    y0 = (xg0 * rstd) * w0;
    y1 = (xg1 * rstd) * w1;
  } else {
    const float ss = warp_sum(fmaf(x0, x0, x1 * x1));
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, eps));
    y0 = ((x0 * rstd) * w0) * sz0;
    y1 = ((x1 * rstd) * w1) * sz1;
  }

  y_u32[(int64_t)m * stride_y_u32 + col_u32] = pack_f32x2_to_bf16x2(y0, y1);
  if constexpr (USE_PDL) {}
}

// =============================================================================
// KERNEL FAMILY 3: `sigmoid_bias_topk_sm120`
// Native SM120 64-bit `IMNMX.S64` / `SEL.64` 4-Warp (128-thread, 1-BARRIER!) Top-10 of 512!
//   - Variant 0 (`4w_bitonic_ilp4`): 4-way pipelined `SHFL.BFLY` ILP + native `int64_t`
//     packed `(ordered << 32) | (511 - idx)` (100% bit-exact ties & NaN=+inf), ONLY 1 BAR.SYNC
//     (vs Triton's 11 BAR.SYNCs!), early PDL, and hardware `__expf` (`MUFU.EX2`).
//   - Variant 1 (`4w_redux_reg`): Branchless pre-sorted `REDUX.SYNC.MAX.U32` Phase 1 +
//     zero-LDS register-only Phase 2, 1 BAR.SYNC, early PDL, and hardware `__expf`.
// =============================================================================

__device__ __forceinline__ int64_t pack_s64_key(float key, int idx) {
  // Exact Triton moe.py lines 75-78 bit-for-bit!
  if (isnan(key)) key = __int_as_float(0x7f800000);
  int32_t bits = __float_as_int(key);
  int32_t ordered = (bits < 0) ? (bits ^ 0x7FFFFFFF) : bits;
  return (((int64_t)ordered) << 32) | (int64_t)(511 - idx);
}

constexpr int64_t kInt64Min = (-9223372036854775807LL - 1LL);

__device__ __forceinline__ int64_t shfl_xor_s64(int64_t v, int dist) {
  uint32_t lo = (uint32_t)(v & 0xFFFFFFFFULL);
  uint32_t hi = (uint32_t)((uint64_t)v >> 32);
  lo = __shfl_xor_sync(0xffffffffu, lo, dist);
  hi = __shfl_xor_sync(0xffffffffu, hi, dist);
  return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
}

__device__ __forceinline__ int64_t shfl_idx_s64(int64_t v, int src_lane) {
  uint32_t lo = (uint32_t)(v & 0xFFFFFFFFULL);
  uint32_t hi = (uint32_t)((uint64_t)v >> 32);
  lo = __shfl_sync(0xffffffffu, lo, src_lane);
  hi = __shfl_sync(0xffffffffu, hi, src_lane);
  return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
}

__device__ __forceinline__ int64_t bitonic_sel_s64(int64_t a, int64_t b, bool want_max) {
  // Compiles to SM120 native IMNMX.S64 / ISETP.GT.S64 + SEL.64!
  int64_t mx = (a > b) ? a : b;
  int64_t mn = (a > b) ? b : a;
  return want_max ? mx : mn;
}

// 4-way pipelined bitonic step: issues 4 independent SHFL.BFLY pairs back-to-back to hide MIO latency!
__device__ __forceinline__ void warp_bitonic_step_4x(
    int64_t& a, int64_t& b, int64_t& c, int64_t& d, int dist, bool dir_desc, int lane) {
  const bool want_max = (((lane & dist) == 0) == dir_desc);
  int64_t oa = shfl_xor_s64(a, dist);
  int64_t ob = shfl_xor_s64(b, dist);
  int64_t oc = shfl_xor_s64(c, dist);
  int64_t od = shfl_xor_s64(d, dist);
  a = bitonic_sel_s64(a, oa, want_max);
  b = bitonic_sel_s64(b, ob, want_max);
  c = bitonic_sel_s64(c, oc, want_max);
  d = bitonic_sel_s64(d, od, want_max);
}

// 2-way pipelined bitonic step!
__device__ __forceinline__ void warp_bitonic_step_2x(
    int64_t& a, int64_t& b, int dist, bool dir_desc, int lane) {
  const bool want_max = (((lane & dist) == 0) == dir_desc);
  int64_t oa = shfl_xor_s64(a, dist);
  int64_t ob = shfl_xor_s64(b, dist);
  a = bitonic_sel_s64(a, oa, want_max);
  b = bitonic_sel_s64(b, ob, want_max);
}

__device__ __forceinline__ void warp_bitonic_step_1x(
    int64_t& a, int dist, bool dir_desc, int lane) {
  const bool want_max = (((lane & dist) == 0) == dir_desc);
  int64_t oa = shfl_xor_s64(a, dist);
  a = bitonic_sel_s64(a, oa, want_max);
}

__device__ __forceinline__ void warp_bitonic_sort32_4x_desc(
    int64_t& a, int64_t& b, int64_t& c, int64_t& d, int lane) {
  warp_bitonic_step_4x(a, b, c, d, 1, (lane & 2) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 2, (lane & 4) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 1, (lane & 4) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 4, (lane & 8) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 2, (lane & 8) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 1, (lane & 8) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 8, (lane & 16) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 4, (lane & 16) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 2, (lane & 16) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 1, (lane & 16) == 0, lane);
  warp_bitonic_step_4x(a, b, c, d, 16, true, lane);
  warp_bitonic_step_4x(a, b, c, d, 8, true, lane);
  warp_bitonic_step_4x(a, b, c, d, 4, true, lane);
  warp_bitonic_step_4x(a, b, c, d, 2, true, lane);
  warp_bitonic_step_4x(a, b, c, d, 1, true, lane);
}

__device__ __forceinline__ void warp_bitonic_merge32_2x_desc(int64_t& a, int64_t& b, int lane) {
  warp_bitonic_step_2x(a, b, 16, true, lane);
  warp_bitonic_step_2x(a, b, 8, true, lane);
  warp_bitonic_step_2x(a, b, 4, true, lane);
  warp_bitonic_step_2x(a, b, 2, true, lane);
  warp_bitonic_step_2x(a, b, 1, true, lane);
}

__device__ __forceinline__ void warp_bitonic_merge32_1x_desc(int64_t& a, int lane) {
  warp_bitonic_step_1x(a, 16, true, lane);
  warp_bitonic_step_1x(a, 8, true, lane);
  warp_bitonic_step_1x(a, 4, true, lane);
  warp_bitonic_step_1x(a, 2, true, lane);
  warp_bitonic_step_1x(a, 1, true, lane);
}

__device__ __forceinline__ void warp_bitonic_sort16_4x_alt(
    int64_t& p0, int64_t& p1, int64_t& p2, int64_t& p3, int lane) {
  // Sorts 16-lane sub-warps (0..15 and 16..31) in parallel (ONLY 10 stages!):
  // p0, p2 -> descending; p1, p3 -> ascending (so max(p0,p1) & max(p2,p3) merge in-lane with 0 SHFL!).
  auto step = [&](int dist, bool d_even) {
    const bool wm_even = (((lane & dist) == 0) == d_even);
    const bool wm_odd  = (((lane & dist) == 0) == (!d_even));
    int64_t o0 = shfl_xor_s64(p0, dist);
    int64_t o1 = shfl_xor_s64(p1, dist);
    int64_t o2 = shfl_xor_s64(p2, dist);
    int64_t o3 = shfl_xor_s64(p3, dist);
    p0 = bitonic_sel_s64(p0, o0, wm_even);
    p1 = bitonic_sel_s64(p1, o1, wm_odd);
    p2 = bitonic_sel_s64(p2, o2, wm_even);
    p3 = bitonic_sel_s64(p3, o3, wm_odd);
  };
  step(1, (lane & 2) == 0);
  step(2, (lane & 4) == 0);
  step(1, (lane & 4) == 0);
  step(4, (lane & 8) == 0);
  step(2, (lane & 8) == 0);
  step(1, (lane & 8) == 0);
  step(8, true);
  step(4, true);
  step(2, true);
  step(1, true);
}

__device__ __forceinline__ void warp_bitonic_merge16_2x_alt(int64_t& a, int64_t& b, int lane) {
  // Finishes 16-element bitonic merge: `a` descending, `b` ascending (ONLY 4 stages!)
  auto step = [&](int dist) {
    const bool wm_a = ((lane & dist) == 0);
    const bool wm_b = !wm_a;
    int64_t oa = shfl_xor_s64(a, dist);
    int64_t ob = shfl_xor_s64(b, dist);
    a = bitonic_sel_s64(a, oa, wm_a);
    b = bitonic_sel_s64(b, ob, wm_b);
  };
  step(8);
  step(4);
  step(2);
  step(1);
}

__device__ __forceinline__ void warp_bitonic_merge16_1x_halfalt(int64_t& c, int lane) {
  // Finishes 16-element bitonic merge: lanes 0..15 descending, lanes 16..31 ascending (ONLY 4 stages!)
  const bool d = (lane < 16);
  warp_bitonic_step_1x(c, 8, d, lane);
  warp_bitonic_step_1x(c, 4, d, lane);
  warp_bitonic_step_1x(c, 2, d, lane);
  warp_bitonic_step_1x(c, 1, d, lane);
}

// Variant 0: 4-warp (128 threads) 1-BARRIER In-Lane Half-Cleaner Bitonic Top-10!
// Only 137 SHFL (fewer than Triton's 148!) and ONLY 1 BAR.SYNC (vs Triton's 11!)
template <int TOPK, bool BIAS_ON_LOGITS, bool HAS_PADDING, bool USE_PDL>
__global__ void __launch_bounds__(128)
sigmoid_bias_topk_e512_4w_inlane_bitonic_kernel(
    float* logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const uint8_t* is_padding,
    int64_t logits_stride,
    float routed_scale,
    int M) {
  const int row = blockIdx.x;
  if (row >= M) {
    if constexpr (USE_PDL) {
    }
    return;
  }
  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31
  const int base = tid * 4;

  const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + base));

  if constexpr (USE_PDL) {
    pdl_wait();
  }

  if constexpr (HAS_PADDING) {
    if (is_padding[row] != 0) {
      if (tid < TOPK) {
        topk_ids[(int64_t)row * TOPK + tid] = -1;
        topk_weights[(int64_t)row * TOPK + tid] = 0.0f;
      }
      return;
    }
  }

  float* row_ptr = logits + (int64_t)row * logits_stride;
  const float4 l4 = *reinterpret_cast<const float4*>(row_ptr + base);

  float k0, k1, k2, k3;
  if constexpr (BIAS_ON_LOGITS) {
    k0 = l4.x + b4.x;
    k1 = l4.y + b4.y;
    k2 = l4.z + b4.z;
    k3 = l4.w + b4.w;
  } else {
    k0 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.x)) + b4.x;
    k1 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.y)) + b4.y;
    k2 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.z)) + b4.z;
    k3 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.w)) + b4.w;
  }

  int64_t p0 = pack_s64_key(k0, base + 0);
  int64_t p1 = pack_s64_key(k1, base + 1);
  int64_t p2 = pack_s64_key(k2, base + 2);
  int64_t p3 = pack_s64_key(k3, base + 3);

  // Stage 1: 16-lane sub-warp sort (10 stages, 4-way ILP): p0/p2 desc, p1/p3 asc!
  warp_bitonic_sort16_4x_alt(p0, p1, p2, p3, lane);

  // Stage 2: In-lane half-cleaner (0 SHFL!) + 4-stage 2-way ILP merge: a desc, b asc!
  int64_t a = (p0 > p1) ? p0 : p1;
  int64_t b = (p2 > p3) ? p2 : p3;
  warp_bitonic_merge16_2x_alt(a, b, lane);

  // Stage 3: In-lane half-cleaner (0 SHFL!) + 4-stage half-alt merge (0..15 desc, 16..31 asc)!
  int64_t c = (a > b) ? a : b;
  warp_bitonic_merge16_1x_halfalt(c, lane);

  // Stage 4: Merge sub-warp 0..15 (desc) & 16..31 (asc) -> warp Top-16 in lanes 0..15 (5 stages)!
  warp_bitonic_merge32_1x_desc(c, lane);

  __shared__ int64_t s_top[4 * 16];
  if (lane < 16) {
    s_top[warp * 16 + lane] = c;
  }

  __syncthreads();  // ONLY ONE BARRIER IN THE ENTIRE KERNEL!

  // Stage 5: Warp 0 merges all 4 lists using IN-LANE half-cleaner + 4 + 5 = 9 stages!
  if (warp == 0) {
    const int half = lane >> 4;          // 0 or 1
    const int sub = lane & 15;           // 0..15
    const int64_t x = s_top[(half * 2 + 0) * 16 + sub];
    const int64_t y = s_top[(half * 2 + 1) * 16 + (15 - sub)];
    int64_t fin = (x > y) ? x : y;
    warp_bitonic_merge16_1x_halfalt(fin, lane);
    warp_bitonic_merge32_1x_desc(fin, lane);

    const int32_t my_id = 511 - (int32_t)(fin & 0xFFFFFFFFLL);
    float my_sig = 0.0f;
    if (lane < TOPK) {
      const float lv = row_ptr[my_id];
      my_sig = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(lv));
    }
    const float sum_sig = warp_sum(my_sig);
    if (lane < TOPK) {
      topk_ids[(int64_t)row * TOPK + lane] = my_id;
      topk_weights[(int64_t)row * TOPK + lane] = __fdividef(my_sig, sum_sig) * routed_scale;
    }
  }
}

// Variant 1: 4-warp (128 threads) 1-BARRIER 4-way ILP `int64_t` Bitonic Top-10!
template <int TOPK, bool BIAS_ON_LOGITS, bool HAS_PADDING, bool USE_PDL>
__global__ void __launch_bounds__(128)
sigmoid_bias_topk_e512_4w_bitonic_ilp4_kernel(
    float* logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const uint8_t* is_padding,
    int64_t logits_stride,
    float routed_scale,
    int M) {
  const int row = blockIdx.x;
  if (row >= M) {
    if constexpr (USE_PDL) {
    }
    return;
  }
  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31
  const int base = tid * 4;

  // Prefetch independent `bias` before PDL wait on `logits`!
  const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + base));

  if constexpr (USE_PDL) {
    pdl_wait();
  }

  if constexpr (HAS_PADDING) {
    if (is_padding[row] != 0) {
      if (tid < TOPK) {
        topk_ids[(int64_t)row * TOPK + tid] = -1;
        topk_weights[(int64_t)row * TOPK + tid] = 0.0f;
      }
      return;
    }
  }

  float* row_ptr = logits + (int64_t)row * logits_stride;
  const float4 l4 = *reinterpret_cast<const float4*>(row_ptr + base);

  float k0, k1, k2, k3;
  if constexpr (BIAS_ON_LOGITS) {
    k0 = l4.x + b4.x;
    k1 = l4.y + b4.y;
    k2 = l4.z + b4.z;
    k3 = l4.w + b4.w;
  } else {
    k0 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.x)) + b4.x;
    k1 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.y)) + b4.y;
    k2 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.z)) + b4.z;
    k3 = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(l4.w)) + b4.w;
  }

  int64_t p0 = pack_s64_key(k0, base + 0);
  int64_t p1 = pack_s64_key(k1, base + 1);
  int64_t p2 = pack_s64_key(k2, base + 2);
  int64_t p3 = pack_s64_key(k3, base + 3);

  // Stage 1: Sort all 4 streams (p0, p1, p2, p3) across 32 lanes IN PARALLEL (4-way ILP)!
  warp_bitonic_sort32_4x_desc(p0, p1, p2, p3, lane);

  // Stage 2: Merge (p0, p1) -> m01 AND (p2, p3) -> m23 IN PARALLEL (2-way ILP, 5 steps)!
  int64_t p1_rev = shfl_idx_s64(p1, 31 - lane);
  int64_t p3_rev = shfl_idx_s64(p3, 31 - lane);
  int64_t m01 = (lane < 16) ? p0 : p1_rev;
  int64_t m23 = (lane < 16) ? p2 : p3_rev;
  warp_bitonic_merge32_2x_desc(m01, m23, lane);

  // Stage 3: Merge (m01, m23) -> warp's EXACT Top-16 in lanes 0..15 (5 steps)!
  int64_t m23_rev = shfl_idx_s64(m23, 31 - lane);
  int64_t wtop = (lane < 16) ? m01 : m23_rev;
  warp_bitonic_merge32_1x_desc(wtop, lane);

  __shared__ int64_t s_top[4 * 16];
  if (lane < 16) {
    s_top[warp * 16 + lane] = wtop;
  }

  __syncthreads();  // ONLY ONE BARRIER IN THE ENTIRE KERNEL (vs Triton's 11)!

  // Stage 4: Warp 0 merges 4 sorted Top-16s using 2-way ILP (5 + 5 = 10 steps)!
  if (warp == 0) {
    const int off01 = (lane < 16) ? (0 * 16 + lane) : (1 * 16 + (31 - lane));
    const int off23 = (lane < 16) ? (2 * 16 + lane) : (3 * 16 + (31 - lane));
    int64_t a = s_top[off01];
    int64_t b = s_top[off23];
    warp_bitonic_merge32_2x_desc(a, b, lane);

    int64_t b_rev = shfl_idx_s64(b, 31 - lane);
    int64_t fin = (lane < 16) ? a : b_rev;
    warp_bitonic_merge32_1x_desc(fin, lane);

    const int32_t my_id = 511 - (int32_t)(fin & 0xFFFFFFFFLL);
    float my_sig = 0.0f;
    if (lane < TOPK) {
      const float lv = row_ptr[my_id];
      my_sig = __fdividef(1.0f, 1.0f + fast_exp_neg_ftz(lv));
    }
    const float sum_sig = warp_sum(my_sig);
    if (lane < TOPK) {
      topk_ids[(int64_t)row * TOPK + lane] = my_id;
      topk_weights[(int64_t)row * TOPK + lane] = __fdividef(my_sig, sum_sig) * routed_scale;
    }
  }
}

// Variant 1: 4-warp pre-sorted REDUX.SYNC Phase 1 + ZERO-LDS register Phase 2 + early PDL + __expf!
__device__ __forceinline__ uint32_t float_to_monotonic_u32(float key) {
  if (isnan(key)) key = __int_as_float(0x7f800000);
  int32_t bits = __float_as_int(key);
  int32_t ordered = (bits < 0) ? (bits ^ 0x7FFFFFFF) : bits;
  return (uint32_t)ordered ^ 0x80000000u;
}

__device__ __forceinline__ void cswap_desc(uint32_t& ua, int32_t& ia, uint32_t& ub, int32_t& ib) {
  const bool sw = (ub > ua);
  const uint32_t tu = sw ? ub : ua;
  const uint32_t tv = sw ? ua : ub;
  const int32_t ti = sw ? ib : ia;
  const int32_t tj = sw ? ia : ib;
  ua = tu; ub = tv;
  ia = ti; ib = tj;
}

template <int TOPK, bool BIAS_ON_LOGITS, bool HAS_PADDING, bool USE_PDL>
__global__ void __launch_bounds__(128)
sigmoid_bias_topk_e512_4w_redux_reg_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ is_padding,
    int64_t logits_stride,
    float routed_scale,
    int M) {
  const int row = blockIdx.x;
  if (row >= M) {
    if constexpr (USE_PDL) {
    }
    return;
  }
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = tid * 4;

  const float4 b4 = __ldg(reinterpret_cast<const float4*>(bias + base));

  if constexpr (USE_PDL) {
    pdl_wait();
  }

  if constexpr (HAS_PADDING) {
    if (__ldg(is_padding + row) != 0) {
      if (tid < TOPK) {
        topk_ids[(int64_t)row * TOPK + tid] = -1;
        topk_weights[(int64_t)row * TOPK + tid] = 0.0f;
      }
      return;
    }
  }

  const float* row_ptr = logits + (int64_t)row * logits_stride;
  const float4 l4 = __ldg(reinterpret_cast<const float4*>(row_ptr + base));

  float k0, k1, k2, k3;
  if constexpr (BIAS_ON_LOGITS) {
    k0 = l4.x + b4.x;
    k1 = l4.y + b4.y;
    k2 = l4.z + b4.z;
    k3 = l4.w + b4.w;
  } else {
    k0 = __fdividef(1.0f, 1.0f + __expf(-l4.x)) + b4.x;
    k1 = __fdividef(1.0f, 1.0f + __expf(-l4.y)) + b4.y;
    k2 = __fdividef(1.0f, 1.0f + __expf(-l4.z)) + b4.z;
    k3 = __fdividef(1.0f, 1.0f + __expf(-l4.w)) + b4.w;
  }

  uint32_t u0 = float_to_monotonic_u32(k0);
  uint32_t u1 = float_to_monotonic_u32(k1);
  uint32_t u2 = float_to_monotonic_u32(k2);
  uint32_t u3 = float_to_monotonic_u32(k3);
  int32_t i0 = base + 0;
  int32_t i1 = base + 1;
  int32_t i2 = base + 2;
  int32_t i3 = base + 3;

  cswap_desc(u0, i0, u1, i1);
  cswap_desc(u2, i2, u3, i3);
  cswap_desc(u0, i0, u2, i2);
  cswap_desc(u1, i1, u3, i3);
  cswap_desc(u1, i1, u2, i2);

  __shared__ uint32_t s_u[4 * TOPK];
  __shared__ int32_t s_id[4 * TOPK];

#pragma unroll
  for (int k = 0; k < TOPK; ++k) {
    const uint32_t best = __reduce_max_sync(0xffffffffu, u0);
    const int win_lane = __ffs(__ballot_sync(0xffffffffu, u0 == best)) - 1;
    const bool is_win = (lane == win_lane);
    if (is_win) {
      s_u[warp * TOPK + k] = best;
      s_id[warp * TOPK + k] = i0;
    }
    u0 = is_win ? u1 : u0;
    i0 = is_win ? i1 : i0;
    u1 = is_win ? u2 : u1;
    i1 = is_win ? i2 : i1;
    u2 = is_win ? u3 : u2;
    i2 = is_win ? i3 : i2;
    u3 = is_win ? 0u : u3;
  }

  __syncthreads();  // ONLY 1 BAR.SYNC!

  // Phase 2: ZERO serial LDS! Load all 40 candidates into registers once across lanes 0..19!
  if (warp == 0) {
    constexpr int N_CAND = 4 * TOPK;
    const int idx0 = lane * 2;
    const int idx1 = idx0 + 1;
    uint32_t c0 = (idx0 < N_CAND) ? s_u[idx0] : 0u;
    uint32_t c1 = (idx1 < N_CAND) ? s_u[idx1] : 0u;
    int32_t id0 = (idx0 < N_CAND) ? s_id[idx0] : 0;
    int32_t id1 = (idx1 < N_CAND) ? s_id[idx1] : 0;
    int32_t my_id = 0;

#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const uint32_t lmax = max(c0, c1);
      const uint32_t best = __reduce_max_sync(0xffffffffu, lmax);
      const int win_lane = __ffs(__ballot_sync(0xffffffffu, lmax == best)) - 1;
      const bool take0 = (c0 == best);
      const int32_t cand_id = take0 ? id0 : id1;
      const int32_t win_id = __shfl_sync(0xffffffffu, cand_id, win_lane);
      const bool is_win = (lane == win_lane);
      c0 = (is_win && take0) ? 0u : c0;
      c1 = (is_win && !take0) ? 0u : c1;
      if (lane == k) my_id = win_id;
    }

    float my_sig = 0.0f;
    if (lane < TOPK) {
      const float lv = __ldg(row_ptr + my_id);
      my_sig = __fdividef(1.0f, 1.0f + __expf(-lv));
    }
    const float sum_sig = warp_sum(my_sig);
    if (lane < TOPK) {
      topk_ids[(int64_t)row * TOPK + lane] = my_id;
      topk_weights[(int64_t)row * TOPK + lane] = __fdividef(my_sig, sum_sig) * routed_scale;
    }
  }
}

// =============================================================================
// KERNEL FAMILY 4: `clamped_relu2_sm120`
// Vectorized uint4 (8 BF16/thread), SM120 `tanh.approx.f32` + `max.NaN.f32` + PDL!
// =============================================================================
__device__ __forceinline__ float clamped_relu2_elem(float x, float scale, float inv_scale) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_scale));
  float c = scale * t;
  // Single-instruction NaN-propagating max(0.0, c) matching `tl.maximum(0.0, c, PropagateNan.ALL)`!
  float r;
  asm("max.NaN.f32 %0, %1, 0f00000000;" : "=f"(r) : "f"(c));
  return r * r;
}

template <bool USE_PDL>
__global__ void __launch_bounds__(128)
clamped_relu2_vec8_kernel(
    uint4* x_u4,
    uint4* out_u4,
    int64_t num_vec8,
    float scale,
    float inv_scale) {
  const int64_t idx = (int64_t)blockIdx.x * 128 + threadIdx.x;
  if constexpr (USE_PDL) {
    pdl_wait();
  }
  if (idx < num_vec8) {
    const uint4 in = x_u4[idx];
    uint4 out;
    float a, b;
    unpack_bf16x2(in.x, a, b);
    out.x = pack_f32x2_to_bf16x2(clamped_relu2_elem(a, scale, inv_scale),
                                 clamped_relu2_elem(b, scale, inv_scale));
    unpack_bf16x2(in.y, a, b);
    out.y = pack_f32x2_to_bf16x2(clamped_relu2_elem(a, scale, inv_scale),
                                 clamped_relu2_elem(b, scale, inv_scale));
    unpack_bf16x2(in.z, a, b);
    out.z = pack_f32x2_to_bf16x2(clamped_relu2_elem(a, scale, inv_scale),
                                 clamped_relu2_elem(b, scale, inv_scale));
    unpack_bf16x2(in.w, a, b);
    out.w = pack_f32x2_to_bf16x2(clamped_relu2_elem(a, scale, inv_scale),
                                 clamped_relu2_elem(b, scale, inv_scale));
    out_u4[idx] = out;
  }
}

__global__ void __launch_bounds__(128)
clamped_relu2_scalar_kernel(
    const uint16_t* __restrict__ x_u16,
    uint16_t* __restrict__ out_u16,
    int64_t num_elems,
    float scale,
    float inv_scale) {
  const int64_t idx = (int64_t)blockIdx.x * 128 + threadIdx.x;
  if (idx >= num_elems) return;
  float x = bf16_bits_to_f32(__ldg(x_u16 + idx));
  out_u16[idx] = f32_to_bf16_bits(clamped_relu2_elem(x, scale, inv_scale));
}

}  // namespace nemochonk_gdp_fused

// =============================================================================
// C++ / PyTorch Dispatch Wrappers
// =============================================================================

void gdp_pre_fused_sm120(
    torch::Tensor mixed_qkv,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> query_start_loc,
    c10::optional<torch::Tensor> num_accepted_tokens,
    c10::optional<torch::Tensor> has_initial_state,
    c10::optional<torch::Tensor> out_qkv,
    c10::optional<torch::Tensor> snapshot_slots_out,
    c10::optional<torch::Tensor> read_slots_out,
    int64_t null_block_id,
    int64_t pad_slot_id,
    int64_t block_threads,
    bool use_pdl) {
  using namespace nemochonk_gdp_fused;
  TORCH_CHECK(mixed_qkv.is_cuda() && mixed_qkv.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(conv_state.is_cuda() && conv_state.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(conv_weight.is_cuda() && conv_weight.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(mixed_qkv.dim() == 2 && mixed_qkv.stride(1) == 1);
  TORCH_CHECK(conv_state.dim() == 3);
  TORCH_CHECK(conv_weight.dim() == 2 && conv_weight.size(1) == 4 && conv_weight.is_contiguous());

  torch::Tensor out = out_qkv.has_value() ? *out_qkv : mixed_qkv;
  TORCH_CHECK(out.dim() == 2 && out.stride(1) == 1 && out.scalar_type() == torch::kBFloat16);

  const int dim = (int)mixed_qkv.size(1);
  const int num_cache_lines = (int)conv_state.size(0);
  const int B = (int)state_indices.size(0);
  const int W = state_indices.dim() == 2 ? (int)state_indices.size(1) : 1;
  if (B == 0 || dim == 0) return;

  const bool is_spec = query_start_loc.has_value();
  TORCH_CHECK(is_spec == num_accepted_tokens.has_value(),
              "Spec mode requires both query_start_loc and num_accepted_tokens");
  const bool compute_slots = snapshot_slots_out.has_value() && read_slots_out.has_value();
  const bool has_init = has_initial_state.has_value();

  int64_t si_sb = state_indices.stride(0);
  int64_t si_sw = state_indices.dim() == 2 ? state_indices.stride(1) : 0;

  const int64_t stride_x_tok = mixed_qkv.stride(0);
  const int64_t stride_o_tok = out.stride(0);
  const int64_t stride_cs_seq = conv_state.stride(0);
  const int64_t stride_cs_dim = conv_state.stride(1);
  const int64_t stride_cs_tok = conv_state.stride(2);

  const bool idx_is_i32 = (state_indices.scalar_type() == torch::kInt32);
  TORCH_CHECK(idx_is_i32 || state_indices.scalar_type() == torch::kInt64);
  if (is_spec) {
    TORCH_CHECK(query_start_loc->scalar_type() == state_indices.scalar_type() &&
                num_accepted_tokens->scalar_type() == state_indices.scalar_type());
    TORCH_CHECK(query_start_loc->is_contiguous() && num_accepted_tokens->is_contiguous());
  }
  if (compute_slots) {
    TORCH_CHECK(snapshot_slots_out->scalar_type() == torch::kInt32 && snapshot_slots_out->is_contiguous());
    TORCH_CHECK(read_slots_out->scalar_type() == torch::kInt32 && read_slots_out->is_contiguous());
  }

  const bool can_vec2 = (stride_cs_dim == 1) && ((dim & 1) == 0) &&
                        ((stride_x_tok & 1) == 0) && ((stride_o_tok & 1) == 0) &&
                        ((stride_cs_seq & 1) == 0) && ((stride_cs_tok & 1) == 0) &&
                        (((uintptr_t)mixed_qkv.data_ptr() & 3u) == 0) &&
                        (((uintptr_t)out.data_ptr() & 3u) == 0) &&
                        (((uintptr_t)conv_state.data_ptr() & 3u) == 0) &&
                        (((uintptr_t)conv_weight.data_ptr() & 15u) == 0);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int32_t* snap_ptr = compute_slots ? snapshot_slots_out->data_ptr<int32_t>() : nullptr;
  int32_t* read_ptr = compute_slots ? read_slots_out->data_ptr<int32_t>() : nullptr;
  const uint8_t* init_ptr = has_init ? reinterpret_cast<const uint8_t*>(has_initial_state->data_ptr()) : nullptr;

  if (can_vec2 && idx_is_i32) {
    const int dim_pairs = dim >> 1;
    auto launch_vec2 = [&]<int BT, bool SPEC, bool SLOTS, bool INIT, bool PDL>() {
      dim3 grid(B, (dim_pairs + BT - 1) / BT, 1);
      dim3 block(BT, 1, 1);
      launch_pdl_kernel(
          grid, block, 0, stream, PDL,
          gdp_pre_fused_vec2_kernel<BT, SPEC, SLOTS, INIT, PDL, int32_t>,
          reinterpret_cast<uint32_t*>(mixed_qkv.data_ptr()),
          reinterpret_cast<uint32_t*>(out.data_ptr()),
          reinterpret_cast<uint32_t*>(conv_state.data_ptr()),
          reinterpret_cast<const uint4*>(conv_weight.data_ptr()),
          state_indices.data_ptr<int32_t>(),
          is_spec ? query_start_loc->data_ptr<int32_t>() : nullptr,
          is_spec ? num_accepted_tokens->data_ptr<int32_t>() : nullptr,
          init_ptr,
          snap_ptr,
          read_ptr,
          stride_x_tok >> 1,
          stride_o_tok >> 1,
          stride_cs_seq >> 1,
          stride_cs_tok >> 1,
          si_sb,
          si_sw,
          dim_pairs,
          num_cache_lines,
          B,
          W,
          null_block_id,
          pad_slot_id);
    };

    auto dispatch_bt = [&]<bool SPEC, bool SLOTS, bool INIT, bool PDL>() {
      if (block_threads <= 32) launch_vec2.template operator()<32, SPEC, SLOTS, INIT, PDL>();
      else if (block_threads <= 64) launch_vec2.template operator()<64, SPEC, SLOTS, INIT, PDL>();
      else launch_vec2.template operator()<128, SPEC, SLOTS, INIT, PDL>();
    };

    auto dispatch_pdl = [&]<bool SPEC, bool SLOTS, bool INIT>() {
      if (use_pdl) dispatch_bt.template operator()<SPEC, SLOTS, INIT, true>();
      else dispatch_bt.template operator()<SPEC, SLOTS, INIT, false>();
    };

    if (is_spec && compute_slots && !has_init) dispatch_pdl.template operator()<true, true, false>();
    else if (is_spec && !compute_slots && !has_init) dispatch_pdl.template operator()<true, false, false>();
    else if (!is_spec && !compute_slots && !has_init) dispatch_pdl.template operator()<false, false, false>();
    else if (is_spec && compute_slots && has_init) dispatch_pdl.template operator()<true, true, true>();
    else if (is_spec && !compute_slots && has_init) dispatch_pdl.template operator()<true, false, true>();
    else if (!is_spec && !compute_slots && has_init) dispatch_pdl.template operator()<false, false, true>();
    else if (!is_spec && compute_slots && !has_init) dispatch_pdl.template operator()<false, true, false>();
    else dispatch_pdl.template operator()<false, true, true>();
  } else {
    constexpr int BT = 128;
    dim3 grid(B, (dim + BT - 1) / BT, 1);
    auto launch_gen = [&]<bool SPEC, bool SLOTS, bool INIT, typename IdxT>() {
      gdp_pre_fused_general_kernel<BT, SPEC, SLOTS, INIT, IdxT><<<grid, BT, 0, stream>>>(
          reinterpret_cast<const uint16_t*>(mixed_qkv.data_ptr()),
          reinterpret_cast<uint16_t*>(out.data_ptr()),
          reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
          reinterpret_cast<const uint16_t*>(conv_weight.data_ptr()),
          state_indices.data_ptr<IdxT>(),
          is_spec ? query_start_loc->data_ptr<IdxT>() : nullptr,
          is_spec ? num_accepted_tokens->data_ptr<IdxT>() : nullptr,
          init_ptr,
          snap_ptr,
          read_ptr,
          stride_x_tok,
          stride_o_tok,
          stride_cs_seq,
          stride_cs_dim,
          stride_cs_tok,
          si_sb,
          si_sw,
          dim,
          num_cache_lines,
          B,
          W,
          null_block_id,
          pad_slot_id);
    };
    auto dispatch_gen = [&]<typename IdxT>() {
      if (is_spec && compute_slots && !has_init) launch_gen.template operator()<true, true, false, IdxT>();
      else if (is_spec && !compute_slots && !has_init) launch_gen.template operator()<true, false, false, IdxT>();
      else if (!is_spec && !compute_slots && !has_init) launch_gen.template operator()<false, false, false, IdxT>();
      else if (is_spec && compute_slots && has_init) launch_gen.template operator()<true, true, true, IdxT>();
      else if (is_spec && !compute_slots && has_init) launch_gen.template operator()<true, false, true, IdxT>();
      else if (!is_spec && !compute_slots && has_init) launch_gen.template operator()<false, false, true, IdxT>();
      else if (!is_spec && compute_slots && !has_init) launch_gen.template operator()<false, true, false, IdxT>();
      else launch_gen.template operator()<false, true, true, IdxT>();
    };
    if (idx_is_i32) dispatch_gen.template operator()<int32_t>();
    else dispatch_gen.template operator()<int64_t>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

torch::Tensor gdp_post_norm_gate_sm120(
    torch::Tensor x,
    torch::Tensor z,
    torch::Tensor weight,
    double eps,
    int64_t group_size,
    bool norm_before_gate,
    c10::optional<torch::Tensor> out_opt,
    int64_t num_valid_tokens,
    int64_t variant,
    bool use_pdl) {
  using namespace nemochonk_gdp_fused;
  TORCH_CHECK(x.is_cuda() && z.is_cuda() && weight.is_cuda());
  TORCH_CHECK(x.dim() == 2 && z.dim() == 2 && x.sizes() == z.sizes());
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && z.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(x.stride(1) == 1 && z.stride(1) == 1 && weight.is_contiguous());
  TORCH_CHECK(group_size == 64, "Fast SM120 path requires group_size=64");
  const int M = (int)x.size(0);
  const int N = (int)x.size(1);
  TORCH_CHECK(N % 64 == 0 && weight.numel() == N);
  const int G = N / 64;
  const int valid_m = (num_valid_tokens < 0 || num_valid_tokens > M) ? M : (int)num_valid_tokens;

  torch::Tensor y = out_opt.has_value() ? *out_opt : torch::empty({M, N}, x.options());
  TORCH_CHECK(y.dim() == 2 && y.size(0) == M && y.size(1) == N && y.stride(1) == 1 &&
              y.scalar_type() == torch::kBFloat16);
  if (M == 0 || N == 0) return y;

  TORCH_CHECK((x.stride(0) & 1) == 0 && (z.stride(0) & 1) == 0 && (y.stride(0) & 1) == 0);
  const bool w_fp32 = (weight.scalar_type() == torch::kFloat32);
  TORCH_CHECK(w_fp32 || weight.scalar_type() == torch::kBFloat16);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto launch = [&]<bool NBG, bool WFP32, bool PDL>() {
    if (variant == 0) {
      launch_pdl_kernel(
          dim3(M * G, 1, 1), dim3(32, 1, 1), 0, stream, PDL,
          gdp_post_norm_gate_g64_1w_kernel<NBG, WFP32, PDL>,
          reinterpret_cast<uint32_t*>(x.data_ptr()),
          reinterpret_cast<uint32_t*>(z.data_ptr()),
          weight.data_ptr(),
          reinterpret_cast<uint32_t*>(y.data_ptr()),
          x.stride(0) >> 1,
          z.stride(0) >> 1,
          y.stride(0) >> 1,
          (float)eps,
          M,
          G,
          valid_m);
    } else {
      launch_pdl_kernel(
          dim3((M + 3) / 4, G, 1), dim3(128, 1, 1), 0, stream, PDL,
          gdp_post_norm_gate_g64_mw_kernel<4, NBG, WFP32, PDL>,
          reinterpret_cast<uint32_t*>(x.data_ptr()),
          reinterpret_cast<uint32_t*>(z.data_ptr()),
          weight.data_ptr(),
          reinterpret_cast<uint32_t*>(y.data_ptr()),
          x.stride(0) >> 1,
          z.stride(0) >> 1,
          y.stride(0) >> 1,
          (float)eps,
          M,
          G,
          valid_m);
    }
  };

  if (!norm_before_gate && !w_fp32) {
    if (use_pdl) launch.template operator()<false, false, true>();
    else launch.template operator()<false, false, false>();
  } else if (!norm_before_gate && w_fp32) {
    if (use_pdl) launch.template operator()<false, true, true>();
    else launch.template operator()<false, true, false>();
  } else if (norm_before_gate && !w_fp32) {
    if (use_pdl) launch.template operator()<true, false, true>();
    else launch.template operator()<true, false, false>();
  } else {
    if (use_pdl) launch.template operator()<true, true, true>();
    else launch.template operator()<true, true, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return y;
}

std::tuple<torch::Tensor, torch::Tensor> sigmoid_bias_topk_sm120(
    torch::Tensor logits,
    torch::Tensor bias,
    int64_t topk,
    double routed_scale,
    bool bias_on_logits,
    c10::optional<torch::Tensor> is_padding,
    int64_t variant,
    bool use_pdl) {
  using namespace nemochonk_gdp_fused;
  TORCH_CHECK(logits.is_cuda() && bias.is_cuda());
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 && bias.scalar_type() == torch::kFloat32);
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 512 && logits.stride(1) == 1);
  TORCH_CHECK(bias.dim() == 1 && bias.size(0) == 512 && bias.is_contiguous());
  TORCH_CHECK(topk == 10, "Specialized SM120 kernel currently targets E=512, topk=10");

  const int M = (int)logits.size(0);
  auto topk_weights = torch::empty({M, topk}, logits.options());
  auto topk_ids = torch::empty({M, topk}, logits.options().dtype(torch::kInt32));
  if (M == 0) return {topk_weights, topk_ids};

  const bool has_pad = is_padding.has_value();
  const uint8_t* pad_ptr = has_pad ? reinterpret_cast<const uint8_t*>(is_padding->data_ptr()) : nullptr;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto launch = [&]<bool BOL, bool HPAD, bool PDL>() {
    if (variant == 0) {
      launch_pdl_kernel(
          dim3(M, 1, 1), dim3(128, 1, 1), 0, stream, PDL,
          sigmoid_bias_topk_e512_4w_inlane_bitonic_kernel<10, BOL, HPAD, PDL>,
          logits.data_ptr<float>(),
          bias.data_ptr<float>(),
          topk_weights.data_ptr<float>(),
          topk_ids.data_ptr<int32_t>(),
          pad_ptr,
          logits.stride(0),
          (float)routed_scale,
          M);
    } else {
      launch_pdl_kernel(
          dim3(M, 1, 1), dim3(128, 1, 1), 0, stream, PDL,
          sigmoid_bias_topk_e512_4w_bitonic_ilp4_kernel<10, BOL, HPAD, PDL>,
          logits.data_ptr<float>(),
          bias.data_ptr<float>(),
          topk_weights.data_ptr<float>(),
          topk_ids.data_ptr<int32_t>(),
          pad_ptr,
          logits.stride(0),
          (float)routed_scale,
          M);
    }
  };

  auto dispatch_pdl = [&]<bool BOL, bool HPAD>() {
    if (use_pdl) launch.template operator()<BOL, HPAD, true>();
    else launch.template operator()<BOL, HPAD, false>();
  };

  if (bias_on_logits && !has_pad) dispatch_pdl.template operator()<true, false>();
  else if (bias_on_logits && has_pad) dispatch_pdl.template operator()<true, true>();
  else if (!bias_on_logits && !has_pad) dispatch_pdl.template operator()<false, false>();
  else dispatch_pdl.template operator()<false, true>();

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {topk_weights, topk_ids};
}

torch::Tensor clamped_relu2_sm120(torch::Tensor x, double clamp_scale, bool use_pdl) {
  using namespace nemochonk_gdp_fused;
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous());
  auto out = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;

  const float scale = (float)clamp_scale;
  const float inv_scale = 1.0f / scale;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  if ((n & 7) == 0 && (((uintptr_t)x.data_ptr() & 15u) == 0) && (((uintptr_t)out.data_ptr() & 15u) == 0)) {
    const int64_t n8 = n >> 3;
    const int grid = (int)((n8 + 127) / 128);
    if (use_pdl) {
      launch_pdl_kernel(
          dim3(grid, 1, 1), dim3(128, 1, 1), 0, stream, true,
          clamped_relu2_vec8_kernel<true>,
          reinterpret_cast<uint4*>(x.data_ptr()),
          reinterpret_cast<uint4*>(out.data_ptr()),
          n8,
          scale,
          inv_scale);
    } else {
      clamped_relu2_vec8_kernel<false><<<grid, 128, 0, stream>>>(
          reinterpret_cast<uint4*>(x.data_ptr()),
          reinterpret_cast<uint4*>(out.data_ptr()),
          n8,
          scale,
          inv_scale);
    }
  } else {
    const int grid = (int)((n + 127) / 128);
    clamped_relu2_scalar_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        n,
        scale,
        inv_scale);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_pre_fused_sm120", &gdp_pre_fused_sm120,
        "SM120 fused GDP pre-recurrence (causal_conv1d_update + SiLU + cake_window_slots)");
  m.def("gdp_post_norm_gate_sm120", &gdp_post_norm_gate_sm120,
        "SM120 fused GDP post-recurrence (strided-gate group RMSNorm + SiLU)");
  m.def("sigmoid_bias_topk_sm120", &sigmoid_bias_topk_sm120,
        "SM120 branchless pre-sorted REDUX.SYNC Top-10 of 512 MoE router");
  m.def("clamped_relu2_sm120", &clamped_relu2_sm120,
        "SM120 vectorized tanh.approx + max.NaN + PDL clamped squared-ReLU");
}
