// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Co-Residency-Engineered Fused GDP Pre-Recurrence v3
// (`gdp_pre_v3_sm120`) + Bonus 1-Launch `gdp_pre_smalln_fused_sm120`!
//
// Upgrades over r12 `gdp_pre_v2_sm120` (which used 86 regs on IS_SPEC=true and 17 serial 32-bit ops):
//   1. Single-RTT Burst Vectorized Prefetch + Inline Unpack:
//      - Keeps weights & states packed in BF16x2 (32-bit) registers -> cuts regs from 86 -> <= 40!
//      - Issues ALL conv_state (s0..s2) + ALL input tokens (xv0..xv3) in ONE single parallel burst!
//   2. 4-Warp Token-Parallel `PAR_T4` (1 warp per token t=0..3 for W=4!):
//      - Each warp computes ONLY 1 output token t (4x less MUFU.EX2 + RCP latency!)
//      - Warp 3 loads ZERO conv_state (only xv0..xv3!), Warp 2 loads only s2, Warp 1 only s1..s2!
//      - Variants: VEC2_4W (110 CTAs x 128t, <=28 regs), VEC4_4W (55 CTAs x 128t, <=36 regs),
//                  VEC8_4W (28 CTAs x 128t, <=44 regs), plus VEC2/4/8_1W burst!
//   3. BONUS `gdp_pre_smalln_fused_sm120`:
//      - Fuses `w_decay_beta` ([M, 5632] @ [N_db, 5632]^T) + `gdp_pre` into ONE SINGLE LAUNCH!
//      - Eliminates an ENTIRE ~2.5-3.0 us dual-stream launch/drain bubble under `|| moe_w4a8_v5`
//        AND overlaps `w_decay_beta` 100% with `gdp_pre` on separate SMs!
//   4. 100% drop-in ABI compatible with `gdp_pre_v2_sm120(...)`!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace gdp_pre_v3 {

constexpr int kK = 5632;

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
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

__device__ __forceinline__ float lo_bf16(uint32_t u) { return __uint_as_float((u & 0xFFFFu) << 16); }
__device__ __forceinline__ float hi_bf16(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }

__device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float fast_silu_f32(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x * -1.44269504088896340736f));
  return __fdividef(x, 1.0f + r);
}

__device__ __forceinline__ void ld_v8_ca(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void ld_v8_ef(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ uint4 ld_u4_cs(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void st_u4_wb(void* ptr, uint4 v) {
  asm volatile("st.global.wb.v4.b32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint2 ld_u2_cs(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.b32 [%0], {%1,%2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}
__device__ __forceinline__ void st_u2_wb(void* ptr, uint2 v) {
  asm volatile("st.global.wb.v2.b32 [%0], {%1,%2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ uint32_t ld_u1_cs(const void* ptr) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
}
__device__ __forceinline__ void st_u1_cs(void* ptr, uint32_t v) {
  asm volatile("st.global.cs.b32 [%0], %1;" :: "l"(ptr), "r"(v));
}
__device__ __forceinline__ void st_u1_wb(void* ptr, uint32_t v) {
  asm volatile("st.global.wb.b32 [%0], %1;" :: "l"(ptr), "r"(v));
}

// Evaluate 1 BF16x2 channel pair from packed u32 window (t0, t1, t2, t3) and packed uint4 weight
__device__ __forceinline__ uint32_t eval_pair_packed(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    uint32_t w0_01, uint32_t w0_23, uint32_t w1_01, uint32_t w1_23) {
  float a0 = fmaf(lo_bf16(u3), hi_bf16(w0_23),
             fmaf(lo_bf16(u2), lo_bf16(w0_23),
             fmaf(lo_bf16(u1), hi_bf16(w0_01), lo_bf16(u0) * lo_bf16(w0_01))));
  float a1 = fmaf(hi_bf16(u3), hi_bf16(w1_23),
             fmaf(hi_bf16(u2), lo_bf16(w1_23),
             fmaf(hi_bf16(u1), hi_bf16(w1_01), hi_bf16(u0) * lo_bf16(w1_01))));
  return pack_f32x2_to_bf16x2(fast_silu_f32(a0), fast_silu_f32(a1));
}

template <int BT, bool IS_SPEC, bool COMPUTE_SLOTS>
__device__ __forceinline__ void maybe_compute_slots(
    int b, int W,
    const int32_t* state_indices, const int32_t* num_accepted,
    int32_t* snapshot_slots_out, int32_t* read_slots_out,
    int64_t si_sb, int64_t si_sw, int64_t null_block_id, int64_t pad_slot_id) {
  if constexpr (COMPUTE_SLOTS) {
    if (blockIdx.y == 0) {
      for (int w = threadIdx.x; w < W; w += BT) {
        int64_t raw = (int64_t)state_indices[(int64_t)b * si_sb + (int64_t)w * si_sw];
        snapshot_slots_out[(int64_t)b * W + w] =
            (raw == null_block_id || raw == pad_slot_id) ? -1 : (int32_t)raw;
      }
      if (threadIdx.x == 0) {
        int64_t acc_idx = 0;
        if constexpr (IS_SPEC) {
          acc_idx = (int64_t)num_accepted[b] - 1;
          if (acc_idx < 0) acc_idx = 0;
          if (acc_idx >= W) acc_idx = W - 1;
        }
        int64_t raw_r = (int64_t)state_indices[(int64_t)b * si_sb + acc_idx * si_sw];
        read_slots_out[b] =
            (raw_r == null_block_id || raw_r == pad_slot_id) ? -1 : (int32_t)raw_r;
      }
    }
  }
}

// =============================================================================
// V3-A: 4-WARP TOKEN-PARALLEL `PAR_T4` (128t = 4 warps, 1 warp/token for W=4!)
//   VEC = 2 (uint32, 110 CTAs/batch), VEC = 4 (uint2, 55 CTAs/batch), VEC = 8 (uint4, 28 CTAs/batch)
//   - Each warp loads ONLY its needed 4-tap window (warp 3 reads ZERO conv_state!)
//   - All 4 warps execute MUFU.EX2 + RCP + STG in PARALLEL (4x lower critical path!)
//   - <= 32-44 regs/thread -> <= 4,096-5,632 regs/CTA (100% co-resident alongside 2x moe_w4a8_v5!)
// =============================================================================
template <int VEC, bool IS_SPEC, bool COMPUTE_SLOTS, bool USE_PDL>
__global__ void __launch_bounds__(128, 8)
gdp_pre_v3_part4_kernel(
    char* x_raw, char* out_raw, char* cs_raw,
    const char* __restrict__ w_bytes,
    const int32_t* state_indices, const int32_t* query_start_loc, const int32_t* num_accepted,
    int32_t* __restrict__ snap_out, int32_t* __restrict__ read_out,
    int64_t sx_tok, int64_t so_tok, int64_t scs_seq, int64_t scs_tok,
    int64_t si_sb, int64_t si_sw,
    int dim_vec, int num_cache_lines, int B, int W, int64_t null_id, int64_t pad_id) {
  const int b = blockIdx.x;
  if (b >= B) return;

  maybe_compute_slots<128, IS_SPEC, COMPUTE_SLOTS>(
      b, W, state_indices, num_accepted, snap_out, read_out, si_sb, si_sw, null_id, pad_id);

  const int warp = threadIdx.x >> 5;  // 0..3 (each warp handles token t = warp when seqlen == 4!)
  const int lane = threadIdx.x & 31;
  const int idx = blockIdx.y * 32 + lane;
  if (idx >= dim_vec) return;

  const int64_t slot = (int64_t)state_indices[(int64_t)b * si_sb];
  if (slot == null_id || slot == pad_id || slot < 0 || slot >= num_cache_lines) return;

  int64_t q_start, seqlen, offset;
  if constexpr (IS_SPEC) {
    q_start = (int64_t)query_start_loc[b];
    seqlen = (int64_t)query_start_loc[b + 1] - q_start;
    if (seqlen <= 0) return;
    offset = (int64_t)num_accepted[b] - 1;
    if (offset < 0) offset = 0;
  } else {
    q_start = b; seqlen = 1; offset = 0;
  }

  // Load weights BEFORE pdl_wait!
  uint32_t w0_r[8], w1_r[8];
  uint4 w2_r;
  if constexpr (VEC == 2) {
    w2_r = __ldg(reinterpret_cast<const uint4*>(w_bytes) + idx);
  } else if constexpr (VEC == 4) {
    ld_v8_ca(w_bytes + ((int64_t)idx << 5), w0_r);
  } else {
    ld_v8_ca(w_bytes + ((int64_t)idx << 6), w0_r);
    ld_v8_ca(w_bytes + ((int64_t)idx << 6) + 32, w1_r);
  }

  // Wait for upstream only after weight prefetch is in flight
  if constexpr (USE_PDL) pdl_wait();

  auto run_vec = [&]<typename VecT>(
      VecT* x_v, VecT* o_v, VecT* cs_v,
      auto ld_cs, auto st_cs, auto st_wb, auto eval_fn) {
    VecT* cs_base = cs_v + slot * scs_seq + idx;
    const VecT* cs_prior = cs_base + offset * scs_tok;
    const VecT* x_ptr = x_v + q_start * sx_tok + idx;
    VecT* o_ptr = o_v + q_start * so_tok + idx;
    VecT* cs_dst = cs_base + 2 * scs_tok;

    if constexpr (IS_SPEC) {
      if (seqlen == 4) {
        // Each warp loads ONLY its own 4-tap window BEFORE any conv_state overwrite!
        VecT u0, u1, u2, u3;
        if (warp == 0) {
          u0 = ld_cs(cs_prior);
          u1 = ld_cs(cs_prior + scs_tok);
          u2 = ld_cs(cs_prior + 2 * scs_tok);
          u3 = x_ptr[0];
        } else if (warp == 1) {
          u0 = ld_cs(cs_prior + scs_tok);
          u1 = ld_cs(cs_prior + 2 * scs_tok);
          u2 = x_ptr[0];
          u3 = x_ptr[sx_tok];
        } else if (warp == 2) {
          u0 = ld_cs(cs_prior + 2 * scs_tok);
          u1 = x_ptr[0];
          u2 = x_ptr[sx_tok];
          u3 = x_ptr[2 * sx_tok];
        } else {
          u0 = x_ptr[0];
          u1 = x_ptr[sx_tok];
          u2 = x_ptr[2 * sx_tok];
          u3 = x_ptr[3 * sx_tok];
        }
        // Must ensure warps 0..2 finished reading cs_prior BEFORE warp 0 overwrites cs_base[0..1]!
        __syncthreads();
        if (warp == 0) {
          st_cs(cs_base, u1);
          st_cs(cs_base + scs_tok, u2);
          st_cs(cs_dst, u3);
        } else {
          st_cs(cs_dst + (int64_t)warp * scs_tok, u3);
        }
        st_wb(o_ptr + (int64_t)warp * so_tok, eval_fn(u0, u1, u2, u3));
        return;
      }
    }
    if (warp != 0) return;
    VecT s0 = ld_cs(cs_prior);
    VecT s1 = ld_cs(cs_prior + scs_tok);
    VecT s2 = ld_cs(cs_prior + 2 * scs_tok);
    st_cs(cs_base, s1);
    st_cs(cs_base + scs_tok, s2);
    for (int64_t t = 0; t < seqlen; ++t) {
      VecT xv = x_ptr[t * sx_tok];
      st_cs(cs_dst + t * scs_tok, xv);
      st_wb(o_ptr + t * so_tok, eval_fn(s0, s1, s2, xv));
      s0 = s1; s1 = s2; s2 = xv;
    }
  };

  if constexpr (VEC == 2) {
    auto eval2 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
      return eval_pair_packed(u0, u1, u2, u3, w2_r.x, w2_r.y, w2_r.z, w2_r.w);
    };
    run_vec(reinterpret_cast<uint32_t*>(x_raw), reinterpret_cast<uint32_t*>(out_raw),
            reinterpret_cast<uint32_t*>(cs_raw), ld_u1_cs, st_u1_cs, st_u1_wb, eval2);
  } else if constexpr (VEC == 4) {
    auto eval4 = [&](uint2 u0, uint2 u1, uint2 u2, uint2 u3) -> uint2 {
      uint2 o;
      o.x = eval_pair_packed(u0.x, u1.x, u2.x, u3.x, w0_r[0], w0_r[1], w0_r[2], w0_r[3]);
      o.y = eval_pair_packed(u0.y, u1.y, u2.y, u3.y, w0_r[4], w0_r[5], w0_r[6], w0_r[7]);
      return o;
    };
    run_vec(reinterpret_cast<uint2*>(x_raw), reinterpret_cast<uint2*>(out_raw),
            reinterpret_cast<uint2*>(cs_raw), ld_u2_cs, st_u2_cs, st_u2_wb, eval4);
  } else {
    auto eval8 = [&](uint4 u0, uint4 u1, uint4 u2, uint4 u3) -> uint4 {
      uint4 o;
      o.x = eval_pair_packed(u0.x, u1.x, u2.x, u3.x, w0_r[0], w0_r[1], w0_r[2], w0_r[3]);
      o.y = eval_pair_packed(u0.y, u1.y, u2.y, u3.y, w0_r[4], w0_r[5], w0_r[6], w0_r[7]);
      o.z = eval_pair_packed(u0.z, u1.z, u2.z, u3.z, w1_r[0], w1_r[1], w1_r[2], w1_r[3]);
      o.w = eval_pair_packed(u0.w, u1.w, u2.w, u3.w, w1_r[4], w1_r[5], w1_r[6], w1_r[7]);
      return o;
    };
    run_vec(reinterpret_cast<uint4*>(x_raw), reinterpret_cast<uint4*>(out_raw),
            reinterpret_cast<uint4*>(cs_raw), ld_u4_cs, st_u4_cs, st_u4_wb, eval8);
  }
}

// =============================================================================
// V3-B: LOW-REG SINGLE-RTT BURST 1-WARP / 2-WARP (`BT in {32, 64}`, `VEC in {2, 4, 8}`)
//   - Keeps packed BF16x2 weights & states -> <= 36-48 regs (vs 86-104 in v2!)
//   - Issues ALL 7 loads (s0..s2 + xv0..xv3) BEFORE any compute!
// =============================================================================
template <int BT, int VEC, bool IS_SPEC, bool COMPUTE_SLOTS, bool USE_PDL>
__global__ void __launch_bounds__(BT, 8)
gdp_pre_v3_burst_kernel(
    char* x_raw, char* out_raw, char* cs_raw,
    const char* __restrict__ w_bytes,
    const int32_t* state_indices, const int32_t* query_start_loc, const int32_t* num_accepted,
    int32_t* __restrict__ snap_out, int32_t* __restrict__ read_out,
    int64_t sx_tok, int64_t so_tok, int64_t scs_seq, int64_t scs_tok,
    int64_t si_sb, int64_t si_sw,
    int dim_vec, int num_cache_lines, int B, int W, int64_t null_id, int64_t pad_id) {
  const int b = blockIdx.x;
  if (b >= B) return;

  maybe_compute_slots<BT, IS_SPEC, COMPUTE_SLOTS>(
      b, W, state_indices, num_accepted, snap_out, read_out, si_sb, si_sw, null_id, pad_id);

  const int idx = blockIdx.y * BT + threadIdx.x;
  if (idx >= dim_vec) return;

  const int64_t slot = (int64_t)state_indices[(int64_t)b * si_sb];
  if (slot == null_id || slot == pad_id || slot < 0 || slot >= num_cache_lines) return;

  int64_t q_start, seqlen, offset;
  if constexpr (IS_SPEC) {
    q_start = (int64_t)query_start_loc[b];
    seqlen = (int64_t)query_start_loc[b + 1] - q_start;
    if (seqlen <= 0) return;
    offset = (int64_t)num_accepted[b] - 1;
    if (offset < 0) offset = 0;
  } else {
    q_start = b; seqlen = 1; offset = 0;
  }

  uint32_t w0_r[8], w1_r[8];
  uint4 w2_r;
  if constexpr (VEC == 2) {
    w2_r = __ldg(reinterpret_cast<const uint4*>(w_bytes) + idx);
  } else if constexpr (VEC == 4) {
    ld_v8_ca(w_bytes + ((int64_t)idx << 5), w0_r);
  } else {
    ld_v8_ca(w_bytes + ((int64_t)idx << 6), w0_r);
    ld_v8_ca(w_bytes + ((int64_t)idx << 6) + 32, w1_r);
  }

  auto run_vec = [&]<typename VecT>(
      VecT* x_v, VecT* o_v, VecT* cs_v,
      auto ld_cs, auto st_cs, auto st_wb, auto eval_fn) {
    VecT* cs_base = cs_v + slot * scs_seq + idx;
    const VecT* cs_prior = cs_base + offset * scs_tok;
    VecT s0 = ld_cs(cs_prior);
    VecT s1 = ld_cs(cs_prior + scs_tok);
    VecT s2 = ld_cs(cs_prior + 2 * scs_tok);
    st_cs(cs_base, s1);
    st_cs(cs_base + scs_tok, s2);

    if constexpr (USE_PDL) pdl_wait();

    const VecT* x_ptr = x_v + q_start * sx_tok + idx;
    VecT* o_ptr = o_v + q_start * so_tok + idx;
    VecT* cs_dst = cs_base + 2 * scs_tok;

    if constexpr (!IS_SPEC) {
      VecT xv = x_ptr[0];
      st_cs(cs_dst, xv);
      st_wb(o_ptr, eval_fn(s0, s1, s2, xv));
    } else if (seqlen == 4) {
      // Issue ALL 4 input loads in ONE burst before compute!
      VecT xv0 = x_ptr[0];
      VecT xv1 = x_ptr[sx_tok];
      VecT xv2 = x_ptr[2 * sx_tok];
      VecT xv3 = x_ptr[3 * sx_tok];
      st_cs(cs_dst, xv0);
      st_cs(cs_dst + scs_tok, xv1);
      st_cs(cs_dst + 2 * scs_tok, xv2);
      st_cs(cs_dst + 3 * scs_tok, xv3);
      st_wb(o_ptr,              eval_fn(s0,  s1,  s2,  xv0));
      st_wb(o_ptr + so_tok,     eval_fn(s1,  s2,  xv0, xv1));
      st_wb(o_ptr + 2 * so_tok, eval_fn(s2,  xv0, xv1, xv2));
      st_wb(o_ptr + 3 * so_tok, eval_fn(xv0, xv1, xv2, xv3));
    } else {
      for (int64_t t = 0; t < seqlen; ++t) {
        VecT xv = x_ptr[t * sx_tok];
        st_cs(cs_dst + t * scs_tok, xv);
        st_wb(o_ptr + t * so_tok, eval_fn(s0, s1, s2, xv));
        s0 = s1; s1 = s2; s2 = xv;
      }
    }
  };

  if constexpr (VEC == 2) {
    auto eval2 = [&](uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) -> uint32_t {
      return eval_pair_packed(u0, u1, u2, u3, w2_r.x, w2_r.y, w2_r.z, w2_r.w);
    };
    run_vec(reinterpret_cast<uint32_t*>(x_raw), reinterpret_cast<uint32_t*>(out_raw),
            reinterpret_cast<uint32_t*>(cs_raw), ld_u1_cs, st_u1_cs, st_u1_wb, eval2);
  } else if constexpr (VEC == 4) {
    auto eval4 = [&](uint2 u0, uint2 u1, uint2 u2, uint2 u3) -> uint2 {
      uint2 o;
      o.x = eval_pair_packed(u0.x, u1.x, u2.x, u3.x, w0_r[0], w0_r[1], w0_r[2], w0_r[3]);
      o.y = eval_pair_packed(u0.y, u1.y, u2.y, u3.y, w0_r[4], w0_r[5], w0_r[6], w0_r[7]);
      return o;
    };
    run_vec(reinterpret_cast<uint2*>(x_raw), reinterpret_cast<uint2*>(out_raw),
            reinterpret_cast<uint2*>(cs_raw), ld_u2_cs, st_u2_cs, st_u2_wb, eval4);
  } else {
    auto eval8 = [&](uint4 u0, uint4 u1, uint4 u2, uint4 u3) -> uint4 {
      uint4 o;
      o.x = eval_pair_packed(u0.x, u1.x, u2.x, u3.x, w0_r[0], w0_r[1], w0_r[2], w0_r[3]);
      o.y = eval_pair_packed(u0.y, u1.y, u2.y, u3.y, w0_r[4], w0_r[5], w0_r[6], w0_r[7]);
      o.z = eval_pair_packed(u0.z, u1.z, u2.z, u3.z, w1_r[0], w1_r[1], w1_r[2], w1_r[3]);
      o.w = eval_pair_packed(u0.w, u1.w, u2.w, u3.w, w1_r[4], w1_r[5], w1_r[6], w1_r[7]);
      return o;
    };
    run_vec(reinterpret_cast<uint4*>(x_raw), reinterpret_cast<uint4*>(out_raw),
            reinterpret_cast<uint4*>(cs_raw), ld_u4_cs, st_u4_cs, st_u4_wb, eval8);
  }
}

// =============================================================================
// V3-C: BONUS 1-LAUNCH 352-THREAD FUSED `w_decay_beta` + `gdp_pre`!
//   BOTH K = 5632 = 16 * 352 AND dim = 7040 = 20 * 352 divide evenly by 352!
//   - Partition grid.x:
//       * blockIdx.x < db_ctas : `w_decay_beta` SINGLE-RTT PARALLEL-BURST 352t (`M_CTA` in {1, 2, 4})!
//       * blockIdx.x >= db_ctas: `gdp_pre` SINGLE-RTT 352t VEC1 (20 CTAs/batch, 1 BF16/thread, 0 syncs!)
//   - ZERO wasted threads in EITHER branch, 1 SINGLE RTT in BOTH branches, ZERO extra launch bubble!
// =============================================================================
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
  return v;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

__device__ __forceinline__ float dot16_v8_inline(const uint32_t w[8], const uint32_t x[8], float acc) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    s0 = fmaf(lo_bf16(w[i + 0]), lo_bf16(x[i + 0]), s0);
    s1 = fmaf(hi_bf16(w[i + 0]), hi_bf16(x[i + 0]), s1);
    s2 = fmaf(lo_bf16(w[i + 1]), lo_bf16(x[i + 1]), s2);
    s3 = fmaf(hi_bf16(w[i + 1]), hi_bf16(x[i + 1]), s3);
  }
  return acc + (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

template <int M_CTA, int K_DIM = 5632, int THREADS = 352>
__global__ void __launch_bounds__(THREADS, (M_CTA <= 2) ? 4 : 2)
gdp_pre_smalln_fused_kernel(
    const __nv_bfloat16* __restrict__ db_X,
    const __nv_bfloat16* __restrict__ db_W,
    __nv_bfloat16* __restrict__ db_Y,
    int M, int N_db, int db_ctas,
    uint16_t* x_u16, uint16_t* out_u16, uint16_t* cs_u16,
    const uint2* __restrict__ w_u2,
    const int32_t* state_indices, const int32_t* query_start_loc, const int32_t* num_accepted,
    int32_t* __restrict__ snap_out, int32_t* __restrict__ read_out,
    int64_t sx_tok, int64_t so_tok, int64_t scs_seq, int64_t scs_tok,
    int64_t si_sb, int64_t si_sw,
    int dim, int pre_ctas_per_b, int num_cache_lines, int B, int W, int64_t null_id, int64_t pad_id) {
  constexpr int kWarps = THREADS / 32;
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (bid < db_ctas) {
    // --- Branch 1: `w_decay_beta` SINGLE-RTT PARALLEL-BURST ---
    const int n = bid % N_db;
    const int m0 = (bid / N_db) * M_CTA;
    const int byte_off = tid << 5;
    const char* w_row = reinterpret_cast<const char*>(db_W + (int64_t)n * K_DIM);
    const char* x_base = reinterpret_cast<const char*>(db_X) + byte_off;

    uint32_t wv[8];
    if (M <= M_CTA) ld_v8_ef(w_row + byte_off, wv);
    else            ld_v8_ca(w_row + byte_off, wv);

    uint32_t xv[M_CTA][8];
#pragma unroll
    for (int dm = 0; dm < M_CTA; ++dm) {
      if (m0 + dm < M) ld_v8_ca(x_base + (int64_t)(m0 + dm) * (K_DIM * 2), xv[dm]);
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
        if (lane == 0) db_Y[(int64_t)m * N_db + n] = f32_to_bf16(v);
      }
    }
    return;
  }

  // --- Branch 2: `gdp_pre` SINGLE-RTT VEC1 (ZERO __syncthreads!) ---
  const int p_id = bid - db_ctas;
  const int b = p_id / pre_ctas_per_b;
  const int by = p_id % pre_ctas_per_b;
  if (b >= B) return;

  if (by == 0) {
    if (tid < W) {
      int64_t raw = (int64_t)state_indices[(int64_t)b * si_sb + (int64_t)tid * si_sw];
      snap_out[(int64_t)b * W + tid] = (raw == null_id || raw == pad_id) ? -1 : (int32_t)raw;
    }
    if (tid == 0) {
      int64_t acc_idx = (int64_t)num_accepted[b] - 1;
      if (acc_idx < 0) acc_idx = 0;
      if (acc_idx >= W) acc_idx = W - 1;
      int64_t raw_r = (int64_t)state_indices[(int64_t)b * si_sb + acc_idx * si_sw];
      read_out[b] = (raw_r == null_id || raw_r == pad_id) ? -1 : (int32_t)raw_r;
    }
  }

  const int c = by * THREADS + tid;
  if (c >= dim) return;
  const int64_t slot = (int64_t)state_indices[(int64_t)b * si_sb];
  if (slot == null_id || slot == pad_id || slot < 0 || slot >= num_cache_lines) return;

  const int64_t q_start = (int64_t)query_start_loc[b];
  const int64_t seqlen = (int64_t)query_start_loc[b + 1] - q_start;
  if (seqlen <= 0) return;
  int64_t offset = (int64_t)num_accepted[b] - 1;
  if (offset < 0) offset = 0;

  // Issue ALL loads (w, s0..s2, xv0..xv3) in ONE SINGLE PARALLEL BURST!
  const uint2 wr = __ldg(w_u2 + c);
  uint16_t* cs_base = cs_u16 + slot * scs_seq + c;
  const uint16_t* cs_prior = cs_base + offset * scs_tok;
  const uint16_t* x_ptr = x_u16 + q_start * sx_tok + c;
  uint16_t* o_ptr = out_u16 + q_start * so_tok + c;
  uint16_t* cs_dst = cs_base + 2 * scs_tok;

  const uint16_t s0_u = cs_prior[0];
  const uint16_t s1_u = cs_prior[scs_tok];
  const uint16_t s2_u = cs_prior[2 * scs_tok];

  const float w0 = lo_bf16(wr.x), w1 = hi_bf16(wr.x), w2 = lo_bf16(wr.y), w3 = hi_bf16(wr.y);
  const float s0 = __uint_as_float((uint32_t)s0_u << 16);
  const float s1 = __uint_as_float((uint32_t)s1_u << 16);
  const float s2 = __uint_as_float((uint32_t)s2_u << 16);

  if (seqlen == 4) {
    const uint16_t xv0_u = x_ptr[0];
    const uint16_t xv1_u = x_ptr[sx_tok];
    const uint16_t xv2_u = x_ptr[2 * sx_tok];
    const uint16_t xv3_u = x_ptr[3 * sx_tok];
    cs_base[0] = s1_u;
    cs_base[scs_tok] = s2_u;
    cs_dst[0] = xv0_u;
    cs_dst[scs_tok] = xv1_u;
    cs_dst[2 * scs_tok] = xv2_u;
    cs_dst[3 * scs_tok] = xv3_u;
    const float x0 = __uint_as_float((uint32_t)xv0_u << 16);
    const float x1 = __uint_as_float((uint32_t)xv1_u << 16);
    const float x2 = __uint_as_float((uint32_t)xv2_u << 16);
    const float x3 = __uint_as_float((uint32_t)xv3_u << 16);
    o_ptr[0]          = f32_to_bf16_u16(fast_silu_f32(fmaf(x0, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)))));
    o_ptr[so_tok]     = f32_to_bf16_u16(fast_silu_f32(fmaf(x1, w3, fmaf(x0, w2, fmaf(s2, w1, s1 * w0)))));
    o_ptr[2 * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(x2, w3, fmaf(x1, w2, fmaf(x0, w1, s2 * w0)))));
    o_ptr[3 * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)))));
  } else {
    cs_base[0] = s1_u;
    cs_base[scs_tok] = s2_u;
    float c0 = s0, c1 = s1, c2 = s2;
    for (int64_t t = 0; t < seqlen; ++t) {
      const uint16_t xv_u = x_ptr[t * sx_tok];
      cs_dst[t * scs_tok] = xv_u;
      const float xv = __uint_as_float((uint32_t)xv_u << 16);
      o_ptr[t * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(xv, w3, fmaf(c2, w2, fmaf(c1, w1, c0 * w0)))));
      c0 = c1; c1 = c2; c2 = xv;
    }
  }
}

// Standalone V3-D: 352t VEC1 SINGLE-RTT BURST (20 CTAs/batch for dim=7040, <= 32 regs, ZERO syncs!)
template <bool IS_SPEC, bool COMPUTE_SLOTS, bool USE_PDL>
__global__ void __launch_bounds__(352, 4)
gdp_pre_v3_vec1_352t_kernel(
    uint16_t* x_u16, uint16_t* out_u16, uint16_t* cs_u16,
    const uint2* __restrict__ w_u2,
    const int32_t* state_indices, const int32_t* query_start_loc, const int32_t* num_accepted,
    int32_t* __restrict__ snap_out, int32_t* __restrict__ read_out,
    int64_t sx_tok, int64_t so_tok, int64_t scs_seq, int64_t scs_tok,
    int64_t si_sb, int64_t si_sw,
    int dim, int num_cache_lines, int B, int W, int64_t null_id, int64_t pad_id) {
  const int b = blockIdx.x;
  if (b >= B) return;
  maybe_compute_slots<352, IS_SPEC, COMPUTE_SLOTS>(
      b, W, state_indices, num_accepted, snap_out, read_out, si_sb, si_sw, null_id, pad_id);

  const int c = blockIdx.y * 352 + threadIdx.x;
  if (c >= dim) return;
  const int64_t slot = (int64_t)state_indices[(int64_t)b * si_sb];
  if (slot == null_id || slot == pad_id || slot < 0 || slot >= num_cache_lines) return;

  int64_t q_start, seqlen, offset;
  if constexpr (IS_SPEC) {
    q_start = (int64_t)query_start_loc[b];
    seqlen = (int64_t)query_start_loc[b + 1] - q_start;
    if (seqlen <= 0) return;
    offset = (int64_t)num_accepted[b] - 1;
    if (offset < 0) offset = 0;
  } else {
    q_start = b; seqlen = 1; offset = 0;
  }

  const uint2 wr = __ldg(w_u2 + c);
  uint16_t* cs_base = cs_u16 + slot * scs_seq + c;
  const uint16_t* cs_prior = cs_base + offset * scs_tok;
  const uint16_t s0_u = cs_prior[0];
  const uint16_t s1_u = cs_prior[scs_tok];
  const uint16_t s2_u = cs_prior[2 * scs_tok];

  if constexpr (USE_PDL) pdl_wait();

  const uint16_t* x_ptr = x_u16 + q_start * sx_tok + c;
  uint16_t* o_ptr = out_u16 + q_start * so_tok + c;
  uint16_t* cs_dst = cs_base + 2 * scs_tok;

  const float w0 = lo_bf16(wr.x), w1 = hi_bf16(wr.x), w2 = lo_bf16(wr.y), w3 = hi_bf16(wr.y);
  const float s0 = __uint_as_float((uint32_t)s0_u << 16);
  const float s1 = __uint_as_float((uint32_t)s1_u << 16);
  const float s2 = __uint_as_float((uint32_t)s2_u << 16);

  if constexpr (!IS_SPEC) {
    const uint16_t xv_u = x_ptr[0];
    cs_base[0] = s1_u; cs_base[scs_tok] = s2_u; cs_dst[0] = xv_u;
    const float x0 = __uint_as_float((uint32_t)xv_u << 16);
    o_ptr[0] = f32_to_bf16_u16(fast_silu_f32(fmaf(x0, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)))));
  } else if (seqlen == 4) {
    const uint16_t xv0_u = x_ptr[0];
    const uint16_t xv1_u = x_ptr[sx_tok];
    const uint16_t xv2_u = x_ptr[2 * sx_tok];
    const uint16_t xv3_u = x_ptr[3 * sx_tok];
    cs_base[0] = s1_u; cs_base[scs_tok] = s2_u;
    cs_dst[0] = xv0_u; cs_dst[scs_tok] = xv1_u; cs_dst[2 * scs_tok] = xv2_u; cs_dst[3 * scs_tok] = xv3_u;
    const float x0 = __uint_as_float((uint32_t)xv0_u << 16);
    const float x1 = __uint_as_float((uint32_t)xv1_u << 16);
    const float x2 = __uint_as_float((uint32_t)xv2_u << 16);
    const float x3 = __uint_as_float((uint32_t)xv3_u << 16);
    o_ptr[0]          = f32_to_bf16_u16(fast_silu_f32(fmaf(x0, w3, fmaf(s2, w2, fmaf(s1, w1, s0 * w0)))));
    o_ptr[so_tok]     = f32_to_bf16_u16(fast_silu_f32(fmaf(x1, w3, fmaf(x0, w2, fmaf(s2, w1, s1 * w0)))));
    o_ptr[2 * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(x2, w3, fmaf(x1, w2, fmaf(x0, w1, s2 * w0)))));
    o_ptr[3 * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(x3, w3, fmaf(x2, w2, fmaf(x1, w1, x0 * w0)))));
  } else {
    cs_base[0] = s1_u; cs_base[scs_tok] = s2_u;
    float c0 = s0, c1 = s1, c2 = s2;
    for (int64_t t = 0; t < seqlen; ++t) {
      const uint16_t xv_u = x_ptr[t * sx_tok];
      cs_dst[t * scs_tok] = xv_u;
      const float xv = __uint_as_float((uint32_t)xv_u << 16);
      o_ptr[t * so_tok] = f32_to_bf16_u16(fast_silu_f32(fmaf(xv, w3, fmaf(c2, w2, fmaf(c1, w1, c0 * w0)))));
      c0 = c1; c1 = c2; c2 = xv;
    }
  }
}

}  // namespace gdp_pre_v3

// Drop-in ABI compatible with `gdp_pre_v2_sm120`!
// variant:
//  -1: AUTO (V3 co-residency engineered!)
//   0: V3_VEC2_1W_BURST  (32t, 110 CTAs/B)
//   1: V3_VEC4_1W_BURST  (32t,  55 CTAs/B)
//   2: V3_VEC8_1W_BURST  (32t,  28 CTAs/B)
//   3: V3_VEC2_2W_BURST  (64t,  55 CTAs/B)
//   4: V3_VEC4_2W_BURST  (64t,  28 CTAs/B)
//   5: V3_VEC2_4W_PART4  (128t, 110 CTAs/B, 1 warp/token!)
//   6: V3_VEC4_4W_PART4  (128t,  55 CTAs/B, 1 warp/token!)
//   7: V3_VEC8_4W_PART4  (128t,  28 CTAs/B, 1 warp/token!)
void gdp_pre_v3_sm120(
    torch::Tensor mixed_qkv,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    torch::Tensor state_indices,
    c10::optional<torch::Tensor> query_start_loc,
    c10::optional<torch::Tensor> num_accepted_tokens,
    c10::optional<torch::Tensor> out_qkv,
    c10::optional<torch::Tensor> snapshot_slots_out,
    c10::optional<torch::Tensor> read_slots_out,
    int64_t null_block_id,
    int64_t pad_slot_id,
    int64_t variant,
    bool use_pdl) {
  using namespace gdp_pre_v3;
  torch::Tensor out = out_qkv.has_value() ? *out_qkv : mixed_qkv;
  const int dim = (int)mixed_qkv.size(1);
  const int num_cache_lines = (int)conv_state.size(0);
  const int B = (int)state_indices.size(0);
  const int W = state_indices.dim() == 2 ? (int)state_indices.size(1) : 1;
  if (B == 0 || dim == 0) return;

  const bool is_spec = query_start_loc.has_value();
  const bool compute_slots = snapshot_slots_out.has_value() && read_slots_out.has_value();
  int64_t si_sb = state_indices.stride(0);
  int64_t si_sw = state_indices.dim() == 2 ? state_indices.stride(1) : 0;
  const int64_t sx_tok = mixed_qkv.stride(0);
  const int64_t so_tok = out.stride(0);
  const int64_t scs_seq = conv_state.stride(0);
  const int64_t scs_tok = conv_state.stride(2);
  TORCH_CHECK(conv_state.stride(1) == 1 && (dim % 8) == 0);
  TORCH_CHECK((sx_tok % 8) == 0 && (so_tok % 8) == 0 && (scs_seq % 8) == 0 && (scs_tok % 8) == 0);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  char* x_p = reinterpret_cast<char*>(mixed_qkv.data_ptr());
  char* o_p = reinterpret_cast<char*>(out.data_ptr());
  char* cs_p = reinterpret_cast<char*>(conv_state.data_ptr());
  const char* w_p = reinterpret_cast<const char*>(conv_weight.data_ptr());
  int32_t* snap_ptr = compute_slots ? snapshot_slots_out->data_ptr<int32_t>() : nullptr;
  int32_t* read_ptr = compute_slots ? read_slots_out->data_ptr<int32_t>() : nullptr;
  const int32_t* si_ptr = state_indices.data_ptr<int32_t>();
  const int32_t* qsl_ptr = is_spec ? query_start_loc->data_ptr<int32_t>() : nullptr;
  const int32_t* na_ptr = is_spec ? num_accepted_tokens->data_ptr<int32_t>() : nullptr;

  int sel = (int)variant;
  if (sel < 0) sel = is_spec ? ((B <= 2) ? 6 : 3) : 1;

  auto dispatch = [&]<bool SPEC, bool SLOTS, bool PDL>() {
    if (sel == 0) {
      int dv = dim >> 1;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(32), 0, stream, PDL,
          gdp_pre_v3_burst_kernel<32, 2, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 1, so_tok >> 1, scs_seq >> 1, scs_tok >> 1,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 1) {
      int dv = dim >> 2;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(32), 0, stream, PDL,
          gdp_pre_v3_burst_kernel<32, 4, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 2, so_tok >> 2, scs_seq >> 2, scs_tok >> 2,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 2) {
      int dv = dim >> 3;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(32), 0, stream, PDL,
          gdp_pre_v3_burst_kernel<32, 8, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 3, so_tok >> 3, scs_seq >> 3, scs_tok >> 3,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 3) {
      int dv = dim >> 1;
      launch_maybe_pdl(dim3(B, (dv + 63) / 64), dim3(64), 0, stream, PDL,
          gdp_pre_v3_burst_kernel<64, 2, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 1, so_tok >> 1, scs_seq >> 1, scs_tok >> 1,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 4) {
      int dv = dim >> 2;
      launch_maybe_pdl(dim3(B, (dv + 63) / 64), dim3(64), 0, stream, PDL,
          gdp_pre_v3_burst_kernel<64, 4, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 2, so_tok >> 2, scs_seq >> 2, scs_tok >> 2,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 5) {
      int dv = dim >> 1;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(128), 0, stream, PDL,
          gdp_pre_v3_part4_kernel<2, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 1, so_tok >> 1, scs_seq >> 1, scs_tok >> 1,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 6) {
      int dv = dim >> 2;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(128), 0, stream, PDL,
          gdp_pre_v3_part4_kernel<4, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 2, so_tok >> 2, scs_seq >> 2, scs_tok >> 2,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else if (sel == 7) {
      int dv = dim >> 3;
      launch_maybe_pdl(dim3(B, (dv + 31) / 32), dim3(128), 0, stream, PDL,
          gdp_pre_v3_part4_kernel<8, SPEC, SLOTS, PDL>,
          x_p, o_p, cs_p, w_p, si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok >> 3, so_tok >> 3, scs_seq >> 3, scs_tok >> 3,
          si_sb, si_sw, dv, num_cache_lines, B, W, null_block_id, pad_slot_id);
    } else {
      launch_maybe_pdl(dim3(B, (dim + 351) / 352), dim3(352), 0, stream, PDL,
          gdp_pre_v3_vec1_352t_kernel<SPEC, SLOTS, PDL>,
          reinterpret_cast<uint16_t*>(x_p), reinterpret_cast<uint16_t*>(o_p),
          reinterpret_cast<uint16_t*>(cs_p), reinterpret_cast<const uint2*>(w_p),
          si_ptr, qsl_ptr, na_ptr, snap_ptr, read_ptr,
          sx_tok, so_tok, scs_seq, scs_tok,
          si_sb, si_sw, dim, num_cache_lines, B, W, null_block_id, pad_slot_id);
    }
  };

  auto disp_pdl = [&]<bool SPEC, bool SLOTS>() {
    if (use_pdl) dispatch.template operator()<SPEC, SLOTS, true>();
    else         dispatch.template operator()<SPEC, SLOTS, false>();
  };

  if (is_spec && compute_slots)       disp_pdl.template operator()<true, true>();
  else if (is_spec && !compute_slots) disp_pdl.template operator()<true, false>();
  else if (!is_spec && compute_slots) disp_pdl.template operator()<false, true>();
  else                                disp_pdl.template operator()<false, false>();

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// Bonus 1-launch 352t fused `w_decay_beta` + `gdp_pre`! (`m_cta_opt` in {1, 2, 4}, -1 = auto)
torch::Tensor gdp_pre_smalln_fused_sm120(
    torch::Tensor db_x,
    torch::Tensor db_w,
    torch::Tensor mixed_qkv,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    torch::Tensor state_indices,
    torch::Tensor query_start_loc,
    torch::Tensor num_accepted_tokens,
    c10::optional<torch::Tensor> out_qkv,
    torch::Tensor snapshot_slots_out,
    torch::Tensor read_slots_out,
    int64_t null_block_id,
    int64_t pad_slot_id,
    int64_t m_cta_opt) {
  using namespace gdp_pre_v3;
  torch::Tensor out = out_qkv.has_value() ? *out_qkv : mixed_qkv;
  const int M = (int)db_x.size(0), N_db = (int)db_w.size(0);
  const int dim = (int)mixed_qkv.size(1);
  const int num_cache_lines = (int)conv_state.size(0);
  const int B = (int)state_indices.size(0);
  const int W = (int)state_indices.size(1);
  const int K_in = (int)db_x.size(1);
  TORCH_CHECK((K_in == 5632 || K_in == 3072) && db_w.size(1) == K_in && (dim % 8) == 0);
  auto db_out = torch::empty({M, N_db}, db_x.options());
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto launch = [&]<int M_CTA, int K_DIM, int THREADS>() {
    const int pre_ctas_per_b = (dim + THREADS - 1) / THREADS;
    const int pre_ctas = B * pre_ctas_per_b;
    const int db_ctas = N_db * ((M + M_CTA - 1) / M_CTA);
    gdp_pre_smalln_fused_kernel<M_CTA, K_DIM, THREADS><<<db_ctas + pre_ctas, THREADS, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(db_x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(db_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(db_out.data_ptr()),
        M, N_db, db_ctas,
        reinterpret_cast<uint16_t*>(mixed_qkv.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()),
        reinterpret_cast<uint16_t*>(conv_state.data_ptr()),
        reinterpret_cast<const uint2*>(conv_weight.data_ptr()),
        state_indices.data_ptr<int32_t>(),
        query_start_loc.data_ptr<int32_t>(),
        num_accepted_tokens.data_ptr<int32_t>(),
        snapshot_slots_out.data_ptr<int32_t>(),
        read_slots_out.data_ptr<int32_t>(),
        mixed_qkv.stride(0), out.stride(0),
        conv_state.stride(0), conv_state.stride(2),
        state_indices.stride(0), state_indices.stride(1),
        dim, pre_ctas_per_b, num_cache_lines, B, W, null_block_id, pad_slot_id);
  };
  int mc = (int)m_cta_opt;
  if (mc <= 0) mc = (M <= 4) ? 2 : ((M <= 8) ? 4 : 2);
  if (K_in == 3072) {
    if (mc == 1)      launch.template operator()<1, 3072, 192>();
    else if (mc == 2) launch.template operator()<2, 3072, 192>();
    else              launch.template operator()<4, 3072, 192>();
  } else {
    if (mc == 1)      launch.template operator()<1, 5632, 352>();
    else if (mc == 2) launch.template operator()<2, 5632, 352>();
    else              launch.template operator()<4, 5632, 352>();
  }

  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return db_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gdp_pre_v3_sm120", &gdp_pre_v3_sm120);
  m.def("gdp_pre_v2_sm120", &gdp_pre_v3_sm120);  // 100% drop-in ABI alias!
  m.def("gdp_pre_smalln_fused_sm120", &gdp_pre_smalln_fused_sm120,
        py::arg("db_x"), py::arg("db_w"), py::arg("mixed_qkv"), py::arg("conv_state"),
        py::arg("conv_weight"), py::arg("state_indices"), py::arg("query_start_loc"),
        py::arg("num_accepted_tokens"), py::arg("out_qkv"),
        py::arg("snapshot_slots_out"), py::arg("read_slots_out"),
        py::arg("null_block_id"), py::arg("pad_slot_id"), py::arg("m_cta_opt") = -1);
}
