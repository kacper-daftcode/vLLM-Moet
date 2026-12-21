// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) Co-Residency-Engineered 1-Launch Sparse-MQA FP8 v3.1
// (`nemochonk_sparse_mqa_fp8_v3_sm120`)
//
// Major SM120 breakthroughs over r12 `nemochonk_sparse_mqa_fp8_sm120.cu`:
//   1. CO-RESIDENT SMEM + REGISTER BUDGET:
//      - BN=32: `33,984 B` dynamic SMEM (-8.4 KB vs r12's 42.4 KB!) + `<= 96` regs (12,288 regs/CTA!)
//        -> 100% co-resident alongside 2 CTAs/SM of moe_w4a8_v5 (63 KB SMEM, 40.96K regs)!
//      - BN=16: `17,088 B` dynamic SMEM + `<= 96` regs -> 2 CTAs/SM alongside 2x moe_w4a8_v5!
//      - 0-way bank-conflict warp-private XOR-swizzled K & V + overlaid `s_qk` & `s_p0`/`s_p1` (0 extra barriers!)
//   2. ULTRA-FAST 2-RTT 1-LAUNCH FUSED MERGE (eliminates ALL 15x `sparse_mqa_fp8_merge_v2_kernel`!):
//      - Packed `float2` `mid_lm` (lse + max in 1 single 64-bit `ld.global.cg.v2.f32`!).
//      - Interleaved BOTH heads (`hh=0` & `hh=1`) in parallel across all 4 warps -> ONLY 2 L2 RTTs total!
//      - Self-skipping SMEM `s_out` init + `atom.acq_rel.gpu` (ZERO `__threadfence()`!) + FP16/FP32 `mid_out`.
//      - Direct 1-split fast path (`active_splits == 1`): ZERO `mid_out`, ZERO atomicAdd, coalesced 128-bit BF16 STG!
//   3. 100% drop-in ABI compatible with `write_fp8_rows_sm120`, `sparse_mqa_fp8_sm120_fwd`, `warmup_workspace_sm120`.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>

namespace nemochonk_sparse_mqa_fp8_v3 {

constexpr int kHeadDim = 256;
constexpr int kGroup = 128;
constexpr int kRowBytes = 528;
constexpr int kThreads = 128;
constexpr int kStages = 2;
constexpr int kQkStride = 10;

constexpr int kSmemBytes32 = kStages * (32 * 256 + 32 * 256 + 32 * 16) + 192;  // 33,984 B
constexpr int kSmemBytes16 = kStages * (16 * 256 + 16 * 256 + 16 * 16) + 192;  // 17,088 B

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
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

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void st_shared_zero16(uint32_t addr) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(addr), "r"(0u));
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_bf16x2(uint16_t fp8x2) {
  uint32_t out;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(fp8x2));
  return out;
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2_sat(float lo, float hi) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
  return out;
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t pack_f32x2_bf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint32_t pack_f32x2_fp16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float2 unpack_fp16x2(uint32_t r) {
  __half2 h = *reinterpret_cast<const __half2*>(&r);
  return __half22float2(h);
}
__device__ __forceinline__ float ex2_ftz(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint16_t ld_sh16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ uint32_t ld_sh32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ float2 ld_f2_cg(const float2* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_f2_cg(float2* p, float a, float b) {
  asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(a), "f"(b));
}
__device__ __forceinline__ float4 ld_f4_cg(const float4* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_f4_cg(float4* p, const float4& v) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}
__device__ __forceinline__ uint4 ld_u4_cg(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_u4_cg(uint4* p, const uint4& v) {
  asm volatile("st.global.cg.v4.b32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* p, uint32_t val) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
  return old;
}
__device__ __forceinline__ void hmma_m16n8k16_bf16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ============================================================================
// Kernel 1: Bit-exact SM120 write_fp8_rows (drop-in)
// ============================================================================
template <typename SlotT, int MODE, bool PDL>
__global__ void __launch_bounds__((MODE == 0) ? 64 : ((MODE == 1) ? 128 : 32), (MODE == 2) ? 16 : 8)
write_fp8_rows_bf16_v3_kernel(
    const __nv_bfloat16* __restrict__ key_ptr,
    const __nv_bfloat16* __restrict__ val_ptr,
    int64_t key_stride, int64_t val_stride,
    uint8_t* __restrict__ cache_ptr, int64_t block_stride,
    const SlotT* __restrict__ slot_mapping_ptr,
    int64_t block_size, int bs_shift, int64_t bs_mask, float amax_floor) {
  if constexpr (PDL) pdl_wait();
  const int64_t token = blockIdx.x;
  const int64_t slot = static_cast<int64_t>(__ldg(slot_mapping_ptr + token));
  if (slot < 0) return;
  const int64_t blk = (bs_shift >= 0) ? (slot >> bs_shift) : (slot / block_size);
  const int64_t off = (bs_shift >= 0) ? (slot & bs_mask) : (slot % block_size);
  uint8_t* row = cache_ptr + blk * block_stride + off * kRowBytes;

  if constexpr (MODE == 0) {
    const int grp = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const __nv_bfloat16* src_base = (grp < 2)
        ? (key_ptr + token * key_stride + (grp & 1) * kGroup)
        : (val_ptr + token * val_stride + (grp & 1) * kGroup);
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src_base) + hlane);
    const float f0 = __uint_as_float(raw.x << 16), f1 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float f2 = __uint_as_float(raw.y << 16), f3 = __uint_as_float(raw.y & 0xFFFF0000u);
    const float f4 = __uint_as_float(raw.z << 16), f5 = __uint_as_float(raw.z & 0xFFFF0000u);
    const float f6 = __uint_as_float(raw.w << 16), f7 = __uint_as_float(raw.w & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                       fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
#pragma unroll
    for (int sh = 8; sh >= 1; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    amax = fmaxf(amax, amax_floor);
    const uint32_t sc_u = (__float_as_uint(__fdiv_rn(amax, 448.0f)) + 0x7FFFFFu) & 0x7F800000u;
    const float scale = __uint_as_float(sc_u);
    const float qscale = (sc_u == 0u) ? 0.0f : __uint_as_float(0x7F000000u - sc_u);
    const uint32_t q_lo = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f0 * qscale, f1 * qscale))
                        | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f2 * qscale, f3 * qscale)) << 16);
    const uint32_t q_hi = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f4 * qscale, f5 * qscale))
                        | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f6 * qscale, f7 * qscale)) << 16);
    *reinterpret_cast<uint2*>(row + grp * kGroup + hlane * 8) = make_uint2(q_lo, q_hi);
    if (hlane == 0) *reinterpret_cast<float*>(row + 512 + grp * 4) = scale;
  } else {
    const int grp = (MODE == 1) ? (threadIdx.x >> 5) : (int)blockIdx.y;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* src_base = (grp < 2)
        ? (key_ptr + token * key_stride + (grp & 1) * kGroup)
        : (val_ptr + token * val_stride + (grp & 1) * kGroup);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(src_base) + lane);
    const float f0 = __uint_as_float(raw.x << 16), f1 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float f2 = __uint_as_float(raw.y << 16), f3 = __uint_as_float(raw.y & 0xFFFF0000u);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
    amax = fmaxf(amax, amax_floor);
    const uint32_t sc_u = (__float_as_uint(__fdiv_rn(amax, 448.0f)) + 0x7FFFFFu) & 0x7F800000u;
    const float scale = __uint_as_float(sc_u);
    const float qscale = (sc_u == 0u) ? 0.0f : __uint_as_float(0x7F000000u - sc_u);
    const uint32_t q4 = static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f0 * qscale, f1 * qscale))
                      | (static_cast<uint32_t>(cvt_f32x2_to_e4m3x2_sat(f2 * qscale, f3 * qscale)) << 16);
    *reinterpret_cast<uint32_t*>(row + grp * kGroup + lane * 4) = q4;
    if (lane == 0) *reinterpret_cast<float*>(row + 512 + grp * 4) = scale;
  }
}

__device__ __forceinline__ int pick_active_splits(int total_tiles, int max_splits, int direct_tiles, int min_tiles_per_split) {
  if (max_splits <= 1 || total_tiles <= direct_tiles) return 1;
  int want = (total_tiles + min_tiles_per_split - 1) / min_tiles_per_split;
  if (want > max_splits) want = max_splits;
  if (want < 1) want = 1;
  return want;
}

// ============================================================================
// Kernel 2: SM120 V3.1 Co-Resident 1-Launch Sparse-MQA FP8 (`REG <= 96`, `SMEM = 33.98 / 17.09 KB`)
//   - `__launch_bounds__(128, 5)` strictly caps registers at <= 96 (12,288 regs/CTA -> 2 CTAs/SM alongside 2x moe_w4a8!)
//   - Packed `float2` `mid_lm` + interleaved `hh=0,1` parallel merge (ONLY 2 L2 RTTs!)
// ============================================================================
template <int BN, bool FUSED_1LAUNCH, bool MID_FP16, bool ALIGNED16, bool USE_PDL>
__global__ void __launch_bounds__(kThreads, 5)
sparse_mqa_fp8_v3_kernel(
    const __nv_bfloat16* __restrict__ q_ptr, int64_t sq_tok, int64_t sq_head,
    const uint8_t* __restrict__ kv_ptr, int64_t skv_tok, int64_t seq_kv,
    const int32_t* __restrict__ idx_ptr, int64_t sidx_tok,
    const int32_t* __restrict__ topk_len_ptr,
    __nv_bfloat16* __restrict__ out_ptr, int64_t so_tok, int64_t so_head,
    float* __restrict__ lse_ptr, float* __restrict__ max_ptr, int64_t sl_tok, int64_t sl_head,
    void* __restrict__ mid_out_raw,
    float2* __restrict__ mid_lm_ptr,
    uint32_t* __restrict__ done_cnt_ptr,
    int64_t sm_tok, int64_t sm_head, int64_t sm_split,
    int64_t sml_tok, int64_t sml_head, int64_t sml_split,
    int h_q, int index_topk, int max_splits, int direct_tiles, int min_tiles_per_split,
    float sm_scale_log2) {
  static_assert(BN == 16 || BN == 32);
  constexpr int kKBytes = BN * 256;
  constexpr int kVBytes = BN * 256;
  constexpr int kScBytes = BN * 16;
  constexpr int kStageBytes = kKBytes + kVBytes + kScBytes;
  constexpr int kWarpKBytes = BN * 64;
  constexpr int kRowsPerWarp = BN / 4;
  constexpr int kBNShift = (BN == 32) ? 5 : 4;

  if constexpr (USE_PDL) pdl_wait();

  const int cur_q = blockIdx.x;
  const int hg = blockIdx.y;
  const int head_base = hg * 8;
  const int split_id = blockIdx.z;
  const int tid = threadIdx.x;

  int eff_topk = index_topk;
  if (topk_len_ptr != nullptr) {
    int tl = __ldg(topk_len_ptr + cur_q);
    if (tl < eff_topk) eff_topk = tl;
  }
  if (eff_topk < 0) eff_topk = 0;

  const int total_tiles = (eff_topk + BN - 1) >> kBNShift;
  const int active_splits = pick_active_splits(total_tiles, max_splits, direct_tiles, min_tiles_per_split);

  if (split_id >= active_splits) {
    if constexpr (!FUSED_1LAUNCH) {
      if (tid < 8) {
        const int h_abs = head_base + tid;
        if (h_abs < h_q) {
          const int64_t off = (int64_t)cur_q * sml_tok + (int64_t)h_abs * sml_head + (int64_t)split_id * sml_split;
          st_f2_cg(mid_lm_ptr + off, -INFINITY, -INFINITY);
        }
      }
    }
    return;
  }

  const int base_t = total_tiles / active_splits;
  const int rem_t = total_tiles - base_t * active_splits;
  const int tile0 = split_id * base_t + min(split_id, rem_t);
  const int num_tiles = base_t + ((split_id < rem_t) ? 1 : 0);
  const int split_start = tile0 * BN;
  const int loop_end = min(eff_topk, (tile0 + num_tiles) * BN);

  extern __shared__ __align__(128) uint8_t smem[];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int q_g = lane >> 2;
  const int c_g = lane & 3;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  uint8_t* aux = smem + kStages * kStageBytes;
  uint8_t* s_mask = aux;
  float* s_emax = reinterpret_cast<float*>(aux + 64);
  float* s_esum = s_emax + 8;
  float* s_rescale = s_esum + 8;
  uint32_t* s_is_last = reinterpret_cast<uint32_t*>(s_rescale + 8);

  const int32_t* q_idx = idx_ptr + (int64_t)cur_q * sidx_tok;

  auto issue_stage = [&](int tile_idx) {
    const int st_id = tile_idx & 1;
    const uint32_t st = sbase + st_id * kStageBytes;
    const int start_n = split_start + tile_idx * BN;

    int32_t my_row = -1;
    if (lane < kRowsPerWarp) {
      const int n = start_n + warp * kRowsPerWarp + lane;
      int32_t r = (n < loop_end) ? __ldg(q_idx + n) : -1;
      if (r < 0 || (int64_t)r >= seq_kv) r = -1;
      my_row = r;
      s_mask[st_id * 32 + warp * kRowsPerWarp + lane] = (r >= 0) ? 1u : 0u;
    }

    const int row_base = warp * kRowsPerWarp;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const int32_t g_row = __shfl_sync(0xffffffffu, my_row, r);
      const uint32_t row = (uint32_t)(row_base + r);
      uint32_t dst_kv;
      if (lane < 16) {
        const uint32_t kc = ((uint32_t)(lane & 3)) ^ ((row >> 1) & 3u);
        dst_kv = st + (uint32_t)(lane >> 2) * kWarpKBytes + row * 64u + (kc << 4);
      } else {
        const uint32_t vc = ((uint32_t)(lane - 16)) ^ ((row & 7u) ^ ((row >> 3) & 1u));
        dst_kv = st + kKBytes + row * 256u + (vc << 4);
      }
      if (g_row >= 0) {
        const uint8_t* src = kv_ptr + (int64_t)g_row * skv_tok + lane * 16;
        if constexpr (ALIGNED16) {
          cp_async16(dst_kv, src);
        } else {
          cp_async4(dst_kv + 0, src + 0); cp_async4(dst_kv + 4, src + 4);
          cp_async4(dst_kv + 8, src + 8); cp_async4(dst_kv + 12, src + 12);
        }
      } else {
        st_shared_zero16(dst_kv);
      }
    }
    if (lane < kRowsPerWarp) {
      const uint32_t dst_sc = st + kKBytes + kVBytes + (row_base + lane) * 16;
      if (my_row >= 0) {
        const uint8_t* src_sc = kv_ptr + (int64_t)my_row * skv_tok + 512;
        if constexpr (ALIGNED16) {
          cp_async16(dst_sc, src_sc);
        } else {
          cp_async4(dst_sc + 0, src_sc + 0); cp_async4(dst_sc + 4, src_sc + 4);
          cp_async4(dst_sc + 8, src_sc + 8); cp_async4(dst_sc + 12, src_sc + 12);
        }
      } else {
        st_shared_zero16(dst_sc);
      }
    }
    cp_async_commit();
  };

  if (num_tiles > 0) issue_stage(0);

  uint32_t q_b0[4], q_b1[4];
  const int h_q_abs = head_base + q_g;
  if (h_q_abs < h_q) {
    const __nv_bfloat16* q_row = q_ptr + (int64_t)cur_q * sq_tok + (int64_t)h_q_abs * sq_head + warp * 64;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      q_b0[ks] = __ldg(reinterpret_cast<const uint32_t*>(q_row + ks * 16 + c_g * 2));
      q_b1[ks] = __ldg(reinterpret_cast<const uint32_t*>(q_row + ks * 16 + 8 + c_g * 2));
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) { q_b0[ks] = 0u; q_b1[ks] = 0u; }
  }

  if (tid < 8) {
    s_emax[tid] = -INFINITY;
    s_esum[tid] = 0.0f;
  }

  float acc_o[4][4];
#pragma unroll
  for (int dt = 0; dt < 4; ++dt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc_o[dt][i] = 0.0f;

  if (num_tiles == 0) __syncthreads();

  for (int ti = 0; ti < num_tiles; ++ti) {
    if (ti + 1 < num_tiles) {
      issue_stage(ti + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    const int st_id = ti & 1;
    const uint32_t st_k = sbase + st_id * kStageBytes;
    const uint32_t st_v = st_k + kKBytes;
    const float4* s_sc = reinterpret_cast<const float4*>(smem + st_id * kStageBytes + kKBytes + kVBytes);

    // --- 1. QKT on warp-private swizzled K ---
    float qk0[4] = {0.f, 0.f, 0.f, 0.f};
    float qk1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t k_wbase = st_k + warp * kWarpKBytes + q_g * 64u;
    const uint32_t k_swz_q = (uint32_t)(q_g >> 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t off0 = ((ks ^ k_swz_q) << 4) + (uint32_t)(c_g * 2);
      const uint32_t off2 = off0 + 8u;
      const uint32_t a0 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + off0));
      const uint32_t a1 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 512u + off0));
      const uint32_t a2 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + off2));
      const uint32_t a3 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 512u + off2));
      hmma_m16n8k16_bf16(qk0, a0, a1, a2, a3, q_b0[ks], q_b1[ks]);
      if constexpr (BN == 32) {
        const uint32_t b0 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 1024u + off0));
        const uint32_t b1 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 1536u + off0));
        const uint32_t b2 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 1024u + off2));
        const uint32_t b3 = cvt_e4m3x2_to_bf16x2(ld_sh16(k_wbase + 1536u + off2));
        hmma_m16n8k16_bf16(qk1, b0, b1, b2, b3, q_b0[ks], q_b1[ks]);
      }
    }

    uint8_t* k_stage_ptr = smem + st_id * kStageBytes;
    float* qk_w = reinterpret_cast<float*>(k_stage_ptr + warp * kWarpKBytes);
    *reinterpret_cast<float2*>(qk_w + (q_g +  0) * kQkStride + c_g * 2) = make_float2(qk0[0], qk0[1]);
    *reinterpret_cast<float2*>(qk_w + (q_g +  8) * kQkStride + c_g * 2) = make_float2(qk0[2], qk0[3]);
    if constexpr (BN == 32) {
      *reinterpret_cast<float2*>(qk_w + (q_g + 16) * kQkStride + c_g * 2) = make_float2(qk1[0], qk1[1]);
      *reinterpret_cast<float2*>(qk_w + (q_g + 24) * kQkStride + c_g * 2) = make_float2(qk1[2], qk1[3]);
    }
    __syncthreads();

    constexpr int kPTailOff = BN * kQkStride * 4;
    uint16_t* s_p0 = reinterpret_cast<uint16_t*>(k_stage_ptr + 0 * kWarpKBytes + kPTailOff);
    uint16_t* s_p1 = reinterpret_cast<uint16_t*>(k_stage_ptr + 1 * kWarpKBytes + kPTailOff);
    const float* qk_w0 = reinterpret_cast<const float*>(k_stage_ptr + 0 * kWarpKBytes);
    const float* qk_w1 = reinterpret_cast<const float*>(k_stage_ptr + 1 * kWarpKBytes);
    const float* qk_w2 = reinterpret_cast<const float*>(k_stage_ptr + 2 * kWarpKBytes);
    const float* qk_w3 = reinterpret_cast<const float*>(k_stage_ptr + 3 * kWarpKBytes);

    // --- 2. Single-Pass Softmax ---
    {
      const int h_loc = tid >> 4;
      const int r0 = tid & 15;
      const bool h_ok = (head_base + h_loc < h_q);
      const bool v0 = h_ok && (s_mask[st_id * 32 + r0] != 0u);
      const float4 sc0 = s_sc[r0];
      float score0 = -INFINITY;
      if (v0) {
        const float d0 = qk_w0[r0 * kQkStride + h_loc] + qk_w1[r0 * kQkStride + h_loc];
        const float d1 = qk_w2[r0 * kQkStride + h_loc] + qk_w3[r0 * kQkStride + h_loc];
        score0 = fmaf(d0, sc0.x, d1 * sc0.y) * sm_scale_log2;
      }

      float score1 = -INFINITY;
      bool v1 = false;
      float4 sc1 = make_float4(0.f, 0.f, 0.f, 0.f);
      if constexpr (BN == 32) {
        const int r1 = r0 + 16;
        v1 = h_ok && (s_mask[st_id * 32 + r1] != 0u);
        sc1 = s_sc[r1];
        if (v1) {
          const float d0 = qk_w0[r1 * kQkStride + h_loc] + qk_w1[r1 * kQkStride + h_loc];
          const float d1 = qk_w2[r1 * kQkStride + h_loc] + qk_w3[r1 * kQkStride + h_loc];
          score1 = fmaf(d0, sc1.x, d1 * sc1.y) * sm_scale_log2;
        }
      }

      float tmax = (BN == 32) ? fmaxf(score0, score1) : score0;
#pragma unroll
      for (int sh = 8; sh >= 1; sh >>= 1) tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, sh));

      const float old_max = s_emax[h_loc];
      const float new_max = fmaxf(tmax, old_max);
      const float safe_max = (new_max == -INFINITY) ? 0.0f : new_max;
      const float rescale = (old_max == -INFINITY) ? 0.0f : ex2_ftz(old_max - safe_max);
      const float pv0 = v0 ? ex2_ftz(score0 - safe_max) : 0.0f;
      const float pv1 = (BN == 32 && v1) ? ex2_ftz(score1 - safe_max) : 0.0f;

      float psum = (BN == 32) ? (pv0 + pv1) : pv0;
#pragma unroll
      for (int sh = 8; sh >= 1; sh >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, sh);

      s_p0[h_loc * BN + r0] = f32_to_bf16_u16(pv0 * sc0.z);
      s_p1[h_loc * BN + r0] = f32_to_bf16_u16(pv0 * sc0.w);
      if constexpr (BN == 32) {
        s_p0[h_loc * BN + r0 + 16] = f32_to_bf16_u16(pv1 * sc1.z);
        s_p1[h_loc * BN + r0 + 16] = f32_to_bf16_u16(pv1 * sc1.w);
      }
      if (r0 == 0) {
        s_emax[h_loc] = new_max;
        s_esum[h_loc] = fmaf(s_esum[h_loc], rescale, psum);
        s_rescale[h_loc] = rescale;
      }
    }
    __syncthreads();

    // --- 3. Rescale + PV ---
    if (ti > 0) {
      const float rs0 = s_rescale[c_g * 2];
      const float rs1 = s_rescale[c_g * 2 + 1];
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        acc_o[dt][0] *= rs0; acc_o[dt][1] *= rs1;
        acc_o[dt][2] *= rs0; acc_o[dt][3] *= rs1;
      }
    }

    const uint16_t* sp_grp = (warp < 2) ? s_p0 : s_p1;
    const uint32_t p0_b0 = *reinterpret_cast<const uint32_t*>(sp_grp + q_g * BN + c_g * 2);
    const uint32_t p0_b1 = *reinterpret_cast<const uint32_t*>(sp_grp + q_g * BN + 8 + c_g * 2);

    const int g4 = q_g & 3;
    const uint32_t v_row_a = (uint32_t)((g4 >> 1) * 8 + c_g * 2);
    const uint32_t v_row_b = v_row_a + 1u;
    const uint32_t swz_va = (v_row_a & 7u) ^ ((v_row_a >> 3) & 1u);
    const uint32_t swz_vb = (v_row_b & 7u) ^ ((v_row_b >> 3) & 1u);
    const uint32_t vt_col_in16 = (uint32_t)((q_g >> 2) * 4 + (g4 & 1) * 8);
    const uint32_t sh16 = (g4 & 1) ? 16u : 0u;
    const bool g4_lo = (g4 < 2);
    const bool g4_odd = ((g4 & 1) != 0);

    auto run_pv_half = [&](uint32_t sv_b, uint32_t pb0, uint32_t pb1) {
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const uint32_t orig_vc = (uint32_t)(warp * 4 + dt);
        const uint32_t r0 = ld_sh32(sv_b + v_row_a * 256u + ((orig_vc ^ swz_va) << 4) + vt_col_in16);
        const uint32_t r1 = ld_sh32(sv_b + v_row_b * 256u + ((orig_vc ^ swz_vb) << 4) + vt_col_in16);
        const uint32_t p01 = __byte_perm(r0, r1, 0x5140);
        const uint32_t p23 = __byte_perm(r0, r1, 0x7362);

        const uint32_t mine  = g4_lo ? p01 : p23;
        const uint32_t other = g4_lo ? p23 : p01;
        const uint32_t x8 = __shfl_xor_sync(0xffffffffu, other, 8);
        const uint32_t m4 = __shfl_xor_sync(0xffffffffu, mine, 4);
        const uint32_t x4 = __shfl_xor_sync(0xffffffffu, x8, 4);

        const uint32_t t0 = g4_odd ? m4 : mine;
        const uint32_t t1 = g4_odd ? mine : m4;
        const uint32_t t2 = g4_odd ? x4 : x8;
        const uint32_t t3 = g4_odd ? x8 : x4;
        const uint32_t w0 = g4_lo ? t0 : t2;
        const uint32_t w1 = g4_lo ? t1 : t3;
        const uint32_t w2 = g4_lo ? t2 : t0;
        const uint32_t w3 = g4_lo ? t3 : t1;

        const uint32_t a0 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w0 >> sh16));
        const uint32_t a1 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w1 >> sh16));
        const uint32_t a2 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w2 >> sh16));
        const uint32_t a3 = cvt_e4m3x2_to_bf16x2(static_cast<uint16_t>(w3 >> sh16));
        hmma_m16n8k16_bf16(acc_o[dt], a0, a1, a2, a3, pb0, pb1);
      }
    };

    run_pv_half(st_v, p0_b0, p0_b1);
    if constexpr (BN == 32) {
      const uint32_t p1_b0 = *reinterpret_cast<const uint32_t*>(sp_grp + q_g * BN + 16 + c_g * 2);
      const uint32_t p1_b1 = *reinterpret_cast<const uint32_t*>(sp_grp + q_g * BN + 24 + c_g * 2);
      run_pv_half(st_v + 16u * 256u, p1_b0, p1_b1);
    }
    if (ti + 1 < num_tiles) __syncthreads();
  }

  // --- 4. Coalesced 128-bit Epilogue Staging through DEAD `smem[0..8191]` ---
  __syncthreads();
  float* s_out = reinterpret_cast<float*>(smem);
  const int h0_loc = c_g * 2;
  const int h1_loc = h0_loc + 1;
  const float es0 = s_esum[h0_loc], es1 = s_esum[h1_loc];
  const float inv0 = (es0 > 0.0f) ? (1.0f / es0) : 0.0f;
  const float inv1 = (es1 > 0.0f) ? (1.0f / es1) : 0.0f;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    const int d0 = warp * 64 + dt * 16 + q_g;
    s_out[h0_loc * 256 + d0]     = acc_o[dt][0] * inv0;
    s_out[h0_loc * 256 + d0 + 8] = acc_o[dt][2] * inv0;
    s_out[h1_loc * 256 + d0]     = acc_o[dt][1] * inv1;
    s_out[h1_loc * 256 + d0 + 8] = acc_o[dt][3] * inv1;
  }
  __syncthreads();

  constexpr float loge2 = 0.6931471805599453f;

  if (FUSED_1LAUNCH && active_splits == 1) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int hl = warp * 2 + hh;
      const int cur_h = head_base + hl;
      if (cur_h < h_q) {
        const float* src = s_out + hl * 256 + lane * 8;
        uint4 pack;
        pack.x = pack_f32x2_bf16x2(src[0], src[1]);
        pack.y = pack_f32x2_bf16x2(src[2], src[3]);
        pack.z = pack_f32x2_bf16x2(src[4], src[5]);
        pack.w = pack_f32x2_bf16x2(src[6], src[7]);
        *reinterpret_cast<uint4*>(out_ptr + (int64_t)cur_q * so_tok + (int64_t)cur_h * so_head + lane * 8) = pack;
      }
    }
    if (tid < 8) {
      const int h_abs = head_base + tid;
      if (h_abs < h_q) {
        const float es = s_esum[tid], em = s_emax[tid];
        const bool hv = (es > 0.0f);
        const int64_t off = (int64_t)cur_q * sl_tok + (int64_t)h_abs * sl_head;
        lse_ptr[off] = hv ? ((em + log2f(es)) * loge2) : INFINITY;
        max_ptr[off] = hv ? (em * loge2) : -INFINITY;
      }
    }
    return;
  }

  if constexpr (!FUSED_1LAUNCH) pdl_launch_dependents();

  // Write `mid_out` (coalesced 128-bit) and packed `float2 mid_lm`!
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int hl = warp * 2 + hh;
    const int cur_h = head_base + hl;
    if (cur_h < h_q) {
      const float* src = s_out + hl * 256 + lane * 8;
      if constexpr (MID_FP16) {
        uint4 pack;
        pack.x = pack_f32x2_fp16x2(src[0], src[1]);
        pack.y = pack_f32x2_fp16x2(src[2], src[3]);
        pack.z = pack_f32x2_fp16x2(src[4], src[5]);
        pack.w = pack_f32x2_fp16x2(src[6], src[7]);
        uint16_t* dst = reinterpret_cast<uint16_t*>(mid_out_raw)
                      + (int64_t)cur_q * sm_tok + (int64_t)cur_h * sm_head + (int64_t)split_id * sm_split + lane * 8;
        st_u4_cg(reinterpret_cast<uint4*>(dst), pack);
      } else {
        float* dst = reinterpret_cast<float*>(mid_out_raw)
                   + (int64_t)cur_q * sm_tok + (int64_t)cur_h * sm_head + (int64_t)split_id * sm_split + lane * 8;
        st_f4_cg(reinterpret_cast<float4*>(dst),     make_float4(src[0], src[1], src[2], src[3]));
        st_f4_cg(reinterpret_cast<float4*>(dst + 4), make_float4(src[4], src[5], src[6], src[7]));
      }
    }
  }
  if (tid < 8) {
    const int h_abs = head_base + tid;
    if (h_abs < h_q) {
      const float es = s_esum[tid], em = s_emax[tid];
      const bool hv = (es > 0.0f);
      const int64_t off = (int64_t)cur_q * sml_tok + (int64_t)h_abs * sml_head + (int64_t)split_id * sml_split;
      st_f2_cg(mid_lm_ptr + off, hv ? (em + log2f(es)) : -INFINITY, hv ? em : -INFINITY);
    }
  }

  if constexpr (!FUSED_1LAUNCH) return;

  // --- 5. V3.1 2-RTT INTERLEAVED LAST-CTA MERGE (BOTH heads loaded simultaneously!) ---
  __syncthreads();
  const int qg_id = cur_q * gridDim.y + hg;
  if (tid == 0) {
    uint32_t old = atomic_add_acq_rel_gpu(done_cnt_ptr + qg_id, 1u);
    *s_is_last = (old == (uint32_t)(active_splits - 1)) ? 1u : 0u;
  }
  __syncthreads();
  if (!(*s_is_last)) return;

  const int hl0 = warp * 2;
  const int hl1 = hl0 + 1;
  const int ch0 = head_base + hl0;
  const int ch1 = head_base + hl1;
  const bool ok0 = (ch0 < h_q);
  const bool ok1 = (ch1 < h_q);

  // RTT #1: Load packed float2 (lse, max) for BOTH heads simultaneously!
  const int64_t ml_b0 = (int64_t)cur_q * sml_tok + (int64_t)ch0 * sml_head;
  const int64_t ml_b1 = (int64_t)cur_q * sml_tok + (int64_t)ch1 * sml_head;
  const float2 lm0 = (ok0 && lane < active_splits) ? ld_f2_cg(mid_lm_ptr + ml_b0 + (int64_t)lane * sml_split) : make_float2(-INFINITY, -INFINITY);
  const float2 lm1 = (ok1 && lane < active_splits) ? ld_f2_cg(mid_lm_ptr + ml_b1 + (int64_t)lane * sml_split) : make_float2(-INFINITY, -INFINITY);

  float em0 = lm0.x, mx0 = lm0.y, em1 = lm1.x, mx1 = lm1.y;
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    em0 = fmaxf(em0, __shfl_xor_sync(0xffffffffu, em0, sh));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
    em1 = fmaxf(em1, __shfl_xor_sync(0xffffffffu, em1, sh));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
  }
  const float sm0 = (em0 == -INFINITY) ? 0.0f : em0;
  const float sm1 = (em1 == -INFINITY) ? 0.0f : em1;
  const float w0_r = (ok0 && lane < active_splits) ? ex2_ftz(lm0.x - sm0) : 0.0f;
  const float w1_r = (ok1 && lane < active_splits) ? ex2_ftz(lm1.x - sm1) : 0.0f;
  float es_a = w0_r, es_b = w1_r;
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    es_a += __shfl_xor_sync(0xffffffffu, es_a, sh);
    es_b += __shfl_xor_sync(0xffffffffu, es_b, sh);
  }
  const float w0 = (es_a > 0.f) ? (w0_r / es_a) : 0.0f;
  const float w1 = (es_b > 0.f) ? (w1_r / es_b) : 0.0f;

  if (lane == 0) {
    if (ok0) {
      const int64_t o0 = (int64_t)cur_q * sl_tok + (int64_t)ch0 * sl_head;
      lse_ptr[o0] = (es_a > 0.f) ? ((em0 + log2f(es_a)) * loge2) : INFINITY;
      max_ptr[o0] = (es_a > 0.f) ? (mx0 * loge2) : -INFINITY;
    }
    if (ok1) {
      const int64_t o1 = (int64_t)cur_q * sl_tok + (int64_t)ch1 * sl_head;
      lse_ptr[o1] = (es_b > 0.f) ? ((em1 + log2f(es_b)) * loge2) : INFINITY;
      max_ptr[o1] = (es_b > 0.f) ? (mx1 * loge2) : -INFINITY;
    }
  }

  // Self-skipping SMEM initialization for BOTH heads simultaneously!
  const float ws0_self = __shfl_sync(0xffffffffu, w0, split_id);
  const float ws1_self = __shfl_sync(0xffffffffu, w1, split_id);
  const float* sp0 = s_out + hl0 * 256 + lane * 8;
  const float* sp1 = s_out + hl1 * 256 + lane * 8;
  float4 a0_0 = make_float4(ws0_self * sp0[0], ws0_self * sp0[1], ws0_self * sp0[2], ws0_self * sp0[3]);
  float4 a0_1 = make_float4(ws0_self * sp0[4], ws0_self * sp0[5], ws0_self * sp0[6], ws0_self * sp0[7]);
  float4 a1_0 = make_float4(ws1_self * sp1[0], ws1_self * sp1[1], ws1_self * sp1[2], ws1_self * sp1[3]);
  float4 a1_1 = make_float4(ws1_self * sp1[4], ws1_self * sp1[5], ws1_self * sp1[6], ws1_self * sp1[7]);

  const int64_t mo0 = (int64_t)cur_q * sm_tok + (int64_t)ch0 * sm_head + lane * 8;
  const int64_t mo1 = (int64_t)cur_q * sm_tok + (int64_t)ch1 * sm_head + lane * 8;

  // RTT #2: Interleaved BOTH heads across splits (2x parallel L2 loads per iteration!)
  if constexpr (MID_FP16) {
    const uint16_t* bp0 = reinterpret_cast<const uint16_t*>(mid_out_raw) + mo0;
    const uint16_t* bp1 = reinterpret_cast<const uint16_t*>(mid_out_raw) + mo1;
    int s = 0;
    for (; s + 1 < active_splits; s += 2) {
      const float wa0 = (ok0 && s + 0 != split_id) ? __shfl_sync(0xffffffffu, w0, s + 0) : 0.f;
      const float wb0 = (ok1 && s + 0 != split_id) ? __shfl_sync(0xffffffffu, w1, s + 0) : 0.f;
      const float wa1 = (ok0 && s + 1 != split_id) ? __shfl_sync(0xffffffffu, w0, s + 1) : 0.f;
      const float wb1 = (ok1 && s + 1 != split_id) ? __shfl_sync(0xffffffffu, w1, s + 1) : 0.f;
      // 4 parallel 128-bit LDG.CG issued simultaneously!
      const uint4 ua0 = (wa0 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp0 + (int64_t)(s + 0) * sm_split)) : make_uint4(0,0,0,0);
      const uint4 ub0 = (wb0 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp1 + (int64_t)(s + 0) * sm_split)) : make_uint4(0,0,0,0);
      const uint4 ua1 = (wa1 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp0 + (int64_t)(s + 1) * sm_split)) : make_uint4(0,0,0,0);
      const uint4 ub1 = (wb1 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp1 + (int64_t)(s + 1) * sm_split)) : make_uint4(0,0,0,0);
      auto acc_h = [](float4& c0, float4& c1, uint4 u, float ws) {
        float2 f0 = unpack_fp16x2(u.x), f1 = unpack_fp16x2(u.y), f2 = unpack_fp16x2(u.z), f3 = unpack_fp16x2(u.w);
        c0.x = fmaf(ws, f0.x, c0.x); c0.y = fmaf(ws, f0.y, c0.y);
        c0.z = fmaf(ws, f1.x, c0.z); c0.w = fmaf(ws, f1.y, c0.w);
        c1.x = fmaf(ws, f2.x, c1.x); c1.y = fmaf(ws, f2.y, c1.y);
        c1.z = fmaf(ws, f3.x, c1.z); c1.w = fmaf(ws, f3.y, c1.w);
      };
      acc_h(a0_0, a0_1, ua0, wa0); acc_h(a1_0, a1_1, ub0, wb0);
      acc_h(a0_0, a0_1, ua1, wa1); acc_h(a1_0, a1_1, ub1, wb1);
    }
    if (s < active_splits) {
      const float wa0 = (ok0 && s != split_id) ? __shfl_sync(0xffffffffu, w0, s) : 0.f;
      const float wb0 = (ok1 && s != split_id) ? __shfl_sync(0xffffffffu, w1, s) : 0.f;
      const uint4 ua0 = (wa0 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp0 + (int64_t)s * sm_split)) : make_uint4(0,0,0,0);
      const uint4 ub0 = (wb0 != 0.f) ? ld_u4_cg(reinterpret_cast<const uint4*>(bp1 + (int64_t)s * sm_split)) : make_uint4(0,0,0,0);
      auto acc_h = [](float4& c0, float4& c1, uint4 u, float ws) {
        float2 f0 = unpack_fp16x2(u.x), f1 = unpack_fp16x2(u.y), f2 = unpack_fp16x2(u.z), f3 = unpack_fp16x2(u.w);
        c0.x = fmaf(ws, f0.x, c0.x); c0.y = fmaf(ws, f0.y, c0.y);
        c0.z = fmaf(ws, f1.x, c0.z); c0.w = fmaf(ws, f1.y, c0.w);
        c1.x = fmaf(ws, f2.x, c1.x); c1.y = fmaf(ws, f2.y, c1.y);
        c1.z = fmaf(ws, f3.x, c1.z); c1.w = fmaf(ws, f3.y, c1.w);
      };
      acc_h(a0_0, a0_1, ua0, wa0); acc_h(a1_0, a1_1, ub0, wb0);
    }
  } else {
    const float* bp0 = reinterpret_cast<const float*>(mid_out_raw) + mo0;
    const float* bp1 = reinterpret_cast<const float*>(mid_out_raw) + mo1;
    for (int s = 0; s < active_splits; ++s) {
      if (s == split_id) continue;
      const float wa = ok0 ? __shfl_sync(0xffffffffu, w0, s) : 0.f;
      const float wb = ok1 ? __shfl_sync(0xffffffffu, w1, s) : 0.f;
      // 4 parallel 128-bit LDG.CG across BOTH heads!
      const float4 x0 = (wa != 0.f) ? ld_f4_cg(reinterpret_cast<const float4*>(bp0 + (int64_t)s * sm_split))     : make_float4(0,0,0,0);
      const float4 x1 = (wa != 0.f) ? ld_f4_cg(reinterpret_cast<const float4*>(bp0 + (int64_t)s * sm_split + 4)) : make_float4(0,0,0,0);
      const float4 y0 = (wb != 0.f) ? ld_f4_cg(reinterpret_cast<const float4*>(bp1 + (int64_t)s * sm_split))     : make_float4(0,0,0,0);
      const float4 y1 = (wb != 0.f) ? ld_f4_cg(reinterpret_cast<const float4*>(bp1 + (int64_t)s * sm_split + 4)) : make_float4(0,0,0,0);
      a0_0.x = fmaf(wa, x0.x, a0_0.x); a0_0.y = fmaf(wa, x0.y, a0_0.y);
      a0_0.z = fmaf(wa, x0.z, a0_0.z); a0_0.w = fmaf(wa, x0.w, a0_0.w);
      a0_1.x = fmaf(wa, x1.x, a0_1.x); a0_1.y = fmaf(wa, x1.y, a0_1.y);
      a0_1.z = fmaf(wa, x1.z, a0_1.z); a0_1.w = fmaf(wa, x1.w, a0_1.w);
      a1_0.x = fmaf(wb, y0.x, a1_0.x); a1_0.y = fmaf(wb, y0.y, a1_0.y);
      a1_0.z = fmaf(wb, y0.z, a1_0.z); a1_0.w = fmaf(wb, y0.w, a1_0.w);
      a1_1.x = fmaf(wb, y1.x, a1_1.x); a1_1.y = fmaf(wb, y1.y, a1_1.y);
      a1_1.z = fmaf(wb, y1.z, a1_1.z); a1_1.w = fmaf(wb, y1.w, a1_1.w);
    }
  }

  if (ok0) {
    uint4 p0 = make_uint4(pack_f32x2_bf16x2(a0_0.x, a0_0.y), pack_f32x2_bf16x2(a0_0.z, a0_0.w),
                          pack_f32x2_bf16x2(a0_1.x, a0_1.y), pack_f32x2_bf16x2(a0_1.z, a0_1.w));
    *reinterpret_cast<uint4*>(out_ptr + (int64_t)cur_q * so_tok + (int64_t)ch0 * so_head + lane * 8) = p0;
  }
  if (ok1) {
    uint4 p1 = make_uint4(pack_f32x2_bf16x2(a1_0.x, a1_0.y), pack_f32x2_bf16x2(a1_0.z, a1_0.w),
                          pack_f32x2_bf16x2(a1_1.x, a1_1.y), pack_f32x2_bf16x2(a1_1.z, a1_1.w));
    *reinterpret_cast<uint4*>(out_ptr + (int64_t)cur_q * so_tok + (int64_t)ch1 * so_head + lane * 8) = p1;
  }
  if (tid == 0) done_cnt_ptr[qg_id] = 0u;
}

// ============================================================================
// Kernel 3: Optimized 2-Launch Merge (packed float2 mid_lm + 4x unrolled!)
// ============================================================================
template <int BN, bool MID_FP16, bool USE_PDL>
__global__ void __launch_bounds__(32, 16)
sparse_mqa_fp8_merge_v3_kernel(
    const void* __restrict__ mid_out_raw,
    const float2* __restrict__ mid_lm_ptr,
    const int32_t* __restrict__ topk_len_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    float* __restrict__ lse_ptr, float* __restrict__ max_ptr,
    int64_t sm_tok, int64_t sm_head, int64_t sm_split,
    int64_t sml_tok, int64_t sml_head, int64_t sml_split,
    int64_t so_tok, int64_t so_head, int64_t sl_tok, int64_t sl_head,
    int index_topk, int max_splits, int direct_tiles, int min_tiles_per_split) {
  constexpr int kBNShift = (BN == 32) ? 5 : 4;
  const int cur_q = blockIdx.x, cur_h = blockIdx.y, half = blockIdx.z, lane = threadIdx.x;
  if constexpr (USE_PDL) pdl_wait();

  int eff_topk = index_topk;
  if (topk_len_ptr != nullptr) { int tl = __ldg(topk_len_ptr + cur_q); if (tl < eff_topk) eff_topk = tl; }
  if (eff_topk < 0) eff_topk = 0;
  const int total_tiles = (eff_topk + BN - 1) >> kBNShift;
  const int active_splits = pick_active_splits(total_tiles, max_splits, direct_tiles, min_tiles_per_split);

  const int64_t ml_base = (int64_t)cur_q * sml_tok + (int64_t)cur_h * sml_head;
  const float2 lm = (lane < active_splits) ? __ldg(mid_lm_ptr + ml_base + (int64_t)lane * sml_split) : make_float2(-INFINITY, -INFINITY);
  float em = lm.x, ml = lm.y;
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    em = fmaxf(em, __shfl_xor_sync(0xffffffffu, em, sh));
    ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, sh));
  }
  const float safe_max = (em == -INFINITY) ? 0.0f : em;
  const float w0_raw = (lane < active_splits) ? ex2_ftz(lm.x - safe_max) : 0.0f;
  float es = w0_raw;
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) es += __shfl_xor_sync(0xffffffffu, es, sh);

  constexpr float loge2 = 0.6931471805599453f;
  const bool hv = (es > 0.0f);
  const float w0 = hv ? (w0_raw / es) : 0.0f;

  if (lane == 0 && half == 0) {
    const int64_t l_off = (int64_t)cur_q * sl_tok + (int64_t)cur_h * sl_head;
    lse_ptr[l_off] = hv ? ((em + log2f(es)) * loge2) : INFINITY;
    max_ptr[l_off] = hv ? (ml * loge2) : -INFINITY;
  }

  const int d_off = half * 128 + lane * 4;
  const int64_t mo_base = (int64_t)cur_q * sm_tok + (int64_t)cur_h * sm_head + d_off;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (!MID_FP16) {
    const float* base_p = reinterpret_cast<const float*>(mid_out_raw) + mo_base;
    int s = 0;
    for (; s + 3 < active_splits; s += 4) {
      const float ws0 = __shfl_sync(0xffffffffu, w0, s + 0);
      const float ws1 = __shfl_sync(0xffffffffu, w0, s + 1);
      const float ws2 = __shfl_sync(0xffffffffu, w0, s + 2);
      const float ws3 = __shfl_sync(0xffffffffu, w0, s + 3);
      const float4 a0 = (ws0 != 0.f) ? *reinterpret_cast<const float4*>(base_p + (int64_t)(s + 0) * sm_split) : make_float4(0,0,0,0);
      const float4 a1 = (ws1 != 0.f) ? *reinterpret_cast<const float4*>(base_p + (int64_t)(s + 1) * sm_split) : make_float4(0,0,0,0);
      const float4 a2 = (ws2 != 0.f) ? *reinterpret_cast<const float4*>(base_p + (int64_t)(s + 2) * sm_split) : make_float4(0,0,0,0);
      const float4 a3 = (ws3 != 0.f) ? *reinterpret_cast<const float4*>(base_p + (int64_t)(s + 3) * sm_split) : make_float4(0,0,0,0);
      acc.x = fmaf(ws0, a0.x, fmaf(ws1, a1.x, fmaf(ws2, a2.x, fmaf(ws3, a3.x, acc.x))));
      acc.y = fmaf(ws0, a0.y, fmaf(ws1, a1.y, fmaf(ws2, a2.y, fmaf(ws3, a3.y, acc.y))));
      acc.z = fmaf(ws0, a0.z, fmaf(ws1, a1.z, fmaf(ws2, a2.z, fmaf(ws3, a3.z, acc.z))));
      acc.w = fmaf(ws0, a0.w, fmaf(ws1, a1.w, fmaf(ws2, a2.w, fmaf(ws3, a3.w, acc.w))));
    }
    for (; s < active_splits; ++s) {
      const float ws = __shfl_sync(0xffffffffu, w0, s);
      if (ws != 0.f) {
        const float4 a = *reinterpret_cast<const float4*>(base_p + (int64_t)s * sm_split);
        acc.x = fmaf(ws, a.x, acc.x); acc.y = fmaf(ws, a.y, acc.y);
        acc.z = fmaf(ws, a.z, acc.z); acc.w = fmaf(ws, a.w, acc.w);
      }
    }
  } else {
    const uint16_t* base_p = reinterpret_cast<const uint16_t*>(mid_out_raw) + mo_base;
    int s = 0;
    for (; s + 3 < active_splits; s += 4) {
      const float ws0 = __shfl_sync(0xffffffffu, w0, s + 0);
      const float ws1 = __shfl_sync(0xffffffffu, w0, s + 1);
      const float ws2 = __shfl_sync(0xffffffffu, w0, s + 2);
      const float ws3 = __shfl_sync(0xffffffffu, w0, s + 3);
      const uint2 u0 = (ws0 != 0.f) ? *reinterpret_cast<const uint2*>(base_p + (int64_t)(s + 0) * sm_split) : make_uint2(0,0);
      const uint2 u1 = (ws1 != 0.f) ? *reinterpret_cast<const uint2*>(base_p + (int64_t)(s + 1) * sm_split) : make_uint2(0,0);
      const uint2 u2 = (ws2 != 0.f) ? *reinterpret_cast<const uint2*>(base_p + (int64_t)(s + 2) * sm_split) : make_uint2(0,0);
      const uint2 u3 = (ws3 != 0.f) ? *reinterpret_cast<const uint2*>(base_p + (int64_t)(s + 3) * sm_split) : make_uint2(0,0);
      auto add2 = [&](uint2 u, float ws) {
        float2 f0 = unpack_fp16x2(u.x), f1 = unpack_fp16x2(u.y);
        acc.x = fmaf(ws, f0.x, acc.x); acc.y = fmaf(ws, f0.y, acc.y);
        acc.z = fmaf(ws, f1.x, acc.z); acc.w = fmaf(ws, f1.y, acc.w);
      };
      add2(u0, ws0); add2(u1, ws1); add2(u2, ws2); add2(u3, ws3);
    }
    for (; s < active_splits; ++s) {
      const float ws = __shfl_sync(0xffffffffu, w0, s);
      if (ws != 0.f) {
        const uint2 u = *reinterpret_cast<const uint2*>(base_p + (int64_t)s * sm_split);
        float2 f0 = unpack_fp16x2(u.x), f1 = unpack_fp16x2(u.y);
        acc.x = fmaf(ws, f0.x, acc.x); acc.y = fmaf(ws, f0.y, acc.y);
        acc.z = fmaf(ws, f1.x, acc.z); acc.w = fmaf(ws, f1.y, acc.w);
      }
    }
  }
  uint2 pack = make_uint2(pack_f32x2_bf16x2(acc.x, acc.y), pack_f32x2_bf16x2(acc.z, acc.w));
  *reinterpret_cast<uint2*>(out_ptr + (int64_t)cur_q * so_tok + (int64_t)cur_h * so_head + d_off) = pack;
}

inline int choose_max_splits_v3(int s_q, int num_head_groups, int eff_cap) {
  if (eff_cap <= 128) return 1;
  const int base_ctas = s_q * num_head_groups;
  if (base_ctas >= 96) return 1;
  int max_s = (eff_cap + 63) / 64;
  if (max_s > 32) max_s = 32;
  if (max_s < 1) max_s = 1;
  if (base_ctas <= 8)       return max_s;
  if (base_ctas <= 24)      return std::min(16, max_s);
  if (base_ctas <= 48)      return std::min(8, max_s);
  return std::min(4, max_s);
}

inline void ensure_smem_attr() {
  static bool done = false;
  if (!done) {
    auto set32 = [](const void* fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes32);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    auto set16 = [](const void* fn) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes16);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    };
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, true,  false, true,  true>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, true,  false, true,  false>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, true,  false, false, false>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, true,  true,  true,  true>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, true,  true,  true,  false>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, false, false, true,  false>);
    set32((const void*)sparse_mqa_fp8_v3_kernel<32, false, true,  true,  false>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, true,  false, true,  true>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, true,  false, true,  false>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, true,  true,  true,  true>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, true,  true,  true,  false>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, false, false, true,  false>);
    set16((const void*)sparse_mqa_fp8_v3_kernel<16, false, true,  true,  false>);
    done = true;
  }
}

struct SmqaWsV3 {
  torch::Tensor mid_out;
  torch::Tensor mid_lm;   // [cap_qhs, 2] float32 (packed float2)
  torch::Tensor done_cnt;
  int64_t cap_qhs = 0;
  int64_t cap_qg = 0;
};

static SmqaWsV3& get_ws(const torch::Device& dev, int s_q, int h_q, int num_splits) {
  static SmqaWsV3 ws;
  const int64_t need = (int64_t)s_q * h_q * num_splits;
  const int64_t need_qg = (int64_t)s_q * ((h_q + 7) / 8);
  if (!ws.mid_out.defined() || ws.mid_out.device() != dev || ws.cap_qhs < need || ws.cap_qg < need_qg) {
    const int64_t alloc_qhs = std::max<int64_t>(need, 64LL * 32 * 64);
    const int64_t alloc_qg = std::max<int64_t>(need_qg, 64LL * 16);
    auto fopts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto uopts = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    ws.mid_out = torch::empty({alloc_qhs, 256}, fopts);
    ws.mid_lm = torch::empty({alloc_qhs, 2}, fopts);
    ws.done_cnt = torch::zeros({alloc_qg}, uopts);
    ws.cap_qhs = alloc_qhs;
    ws.cap_qg = alloc_qg;
  }
  return ws;
}

}  // namespace nemochonk_sparse_mqa_fp8_v3

void write_fp8_rows_sm120(
    torch::Tensor key, torch::Tensor value, torch::Tensor cache, torch::Tensor slot_mapping,
    double scale_floor, int write_mode, bool use_pdl) {
  using namespace nemochonk_sparse_mqa_fp8_v3;
  TORCH_CHECK(key.dtype() == torch::kBFloat16 && value.dtype() == torch::kBFloat16);
  TORCH_CHECK(cache.dtype() == torch::kUInt8 && cache.size(-1) == kRowBytes);
  auto k2 = key.reshape({-1, kHeadDim});
  auto v2 = value.reshape({-1, kHeadDim});
  const int num_tokens = (int)slot_mapping.size(0);
  if (num_tokens == 0) return;

  const c10::cuda::OptionalCUDAGuard guard(key.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const float amax_floor = 448.0f * static_cast<float>(scale_floor);
  const int64_t bs = cache.size(1);
  int bs_shift = -1; int64_t bs_mask = 0;
  if (bs > 0 && (bs & (bs - 1)) == 0) { bs_shift = __builtin_ctzll((unsigned long long)bs); bs_mask = bs - 1; }

  auto launch = [&]<typename SlotT, int MD, bool PDL>() {
    dim3 grid(num_tokens, (MD == 2) ? 4 : 1, 1);
    dim3 block((MD == 0) ? 64 : ((MD == 1) ? 128 : 32), 1, 1);
    launch_maybe_pdl(grid, block, 0, stream, PDL,
        write_fp8_rows_bf16_v3_kernel<SlotT, MD, PDL>,
        reinterpret_cast<const __nv_bfloat16*>(k2.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v2.data_ptr()),
        k2.stride(0), v2.stride(0),
        cache.data_ptr<uint8_t>(), cache.stride(0),
        slot_mapping.data_ptr<SlotT>(), bs, bs_shift, bs_mask, amax_floor);
  };
  const int mode = (write_mode >= 0) ? write_mode : ((num_tokens <= 8) ? 0 : 2);
  auto disp = [&]<typename SlotT>() {
    if (mode == 0) { if (use_pdl) launch.template operator()<SlotT, 0, true>(); else launch.template operator()<SlotT, 0, false>(); }
    else if (mode == 1) { if (use_pdl) launch.template operator()<SlotT, 1, true>(); else launch.template operator()<SlotT, 1, false>(); }
    else { if (use_pdl) launch.template operator()<SlotT, 2, true>(); else launch.template operator()<SlotT, 2, false>(); }
  };
  if (slot_mapping.dtype() == torch::kInt64) disp.template operator()<int64_t>();
  else                                       disp.template operator()<int32_t>();
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// arch_mode:
//  -1: AUTO (co-resident V3.1)
//   0: 1-Launch BN=32 FP32 mid_out (33.98 KB SMEM, <=96 regs)
//   1: 1-Launch BN=32 FP16 mid_out (33.98 KB SMEM, <=96 regs, 2-RTT interleaved merge!)
//   2: 2-Launch BN=32 FP32 mid_out (33.98 KB SMEM, <=96 regs)
//   3: 1-Launch BN=16 FP32 mid_out (17.09 KB SMEM, <=96 regs)
//   4: 1-Launch BN=16 FP16 mid_out (17.09 KB SMEM, <=96 regs, 2-RTT interleaved merge!)
//   5: 2-Launch BN=16 FP32 mid_out (17.09 KB SMEM, <=96 regs)
//   6: 2-Launch BN=32 FP16 mid_out (33.98 KB SMEM + FP16 2x smaller merge!)
//   7: 2-Launch BN=16 FP16 mid_out (17.09 KB SMEM + FP16 2x smaller merge!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> sparse_mqa_fp8_sm120_fwd(
    torch::Tensor q, torch::Tensor kv, torch::Tensor indices, double sm_scale,
    c10::optional<torch::Tensor> topk_length, c10::optional<torch::Tensor> out_opt,
    int num_splits_opt, bool use_pdl, int arch_mode, int direct_tiles, int min_tiles_per_split) {
  using namespace nemochonk_sparse_mqa_fp8_v3;
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && indices.dim() == 3);
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && kv.dtype() == torch::kUInt8);
  const int s_q = (int)q.size(0), h_q = (int)q.size(1), d = (int)q.size(2);
  TORCH_CHECK(d == kHeadDim && kv.size(1) == 1 && kv.size(2) == kRowBytes);
  const int index_topk = (int)indices.size(2);

  torch::Tensor out = out_opt.has_value() ? *out_opt : torch::empty({s_q, h_q, kHeadDim}, q.options());
  auto lse = torch::empty({s_q, h_q}, q.options().dtype(torch::kFloat32));
  auto max_l = torch::empty({s_q, h_q}, q.options().dtype(torch::kFloat32));
  if (s_q == 0) return {out, max_l, lse};

  const c10::cuda::OptionalCUDAGuard guard(q.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  ensure_smem_attr();

  const int num_head_groups = (h_q + 7) / 8;
  const int eff_cap = std::min<int>(index_topk, static_cast<int>(kv.size(0)));
  int eff_arch = arch_mode;
  if (eff_arch < 0) {
    if (eff_cap <= 128 || s_q * num_head_groups >= 96) eff_arch = 1;       // True 1-Launch direct (-14%..-29%)
    else if (s_q >= 12 && eff_cap >= 1024)             eff_arch = 7;       // 2L BN=16 FP16 (17.1 KB SMEM, -10.7%..-13.9% ||MoE)
    else                                               eff_arch = 6;       // 2L BN=32 FP16 (34.0 KB SMEM, -4.4%..-12.7% alone, -2.7%..-5.0% ||MoE)
  }
  const bool use_bn16 = (eff_arch == 3 || eff_arch == 4 || eff_arch == 5 || eff_arch == 7);
  const int max_splits = (num_splits_opt > 0)
      ? std::min(num_splits_opt, 32)
      : ((eff_arch == 7) ? 16 : choose_max_splits_v3(s_q, num_head_groups, eff_cap));
  const int eff_direct = (direct_tiles >= 0) ? direct_tiles : (use_bn16 ? 4 : 2);
  const int eff_min_tiles = (min_tiles_per_split > 0) ? min_tiles_per_split : ((s_q * num_head_groups <= 8) ? 1 : 2);

  const uint8_t* kv_raw = kv.data_ptr<uint8_t>();
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(kv_raw) & 15u) == 0) && ((kv.stride(0) & 15) == 0);
  const float sm_scale_log2 = static_cast<float>(sm_scale) * 1.4426950408889634f;
  const int32_t* tl_ptr = topk_length.has_value() ? topk_length->data_ptr<int32_t>() : nullptr;

  auto& ws = get_ws(q.device(), s_q, h_q, max_splits);
  void* mid_out = ws.mid_out.data_ptr();
  float2* mid_lm = reinterpret_cast<float2*>(ws.mid_lm.data_ptr<float>());
  uint32_t* done_cnt = reinterpret_cast<uint32_t*>(ws.done_cnt.data_ptr<int32_t>());
  const int64_t sm_split = 256;
  const int64_t sm_head = (int64_t)max_splits * sm_split;
  const int64_t sm_tok = (int64_t)h_q * sm_head;
  const int64_t sml_split = 1;
  const int64_t sml_head = (int64_t)max_splits;
  const int64_t sml_tok = (int64_t)h_q * sml_head;

  dim3 grid(s_q, num_head_groups, max_splits);
  const bool is_2l = (eff_arch == 2 || eff_arch == 5 || eff_arch == 6 || eff_arch == 7) && (max_splits > 1);
  const bool is_fp16 = (eff_arch == 1 || eff_arch == 4 || eff_arch == 6 || eff_arch == 7);

  auto launch_main = [&]<int BN, bool F1, bool FP16, bool A16, bool PDL>() {
    const size_t smem_b = (BN == 32) ? kSmemBytes32 : kSmemBytes16;
    launch_maybe_pdl(grid, dim3(kThreads), smem_b, stream, PDL,
        sparse_mqa_fp8_v3_kernel<BN, F1, FP16, A16, PDL>,
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), q.stride(0), q.stride(1),
        kv_raw, kv.stride(0), kv.size(0),
        indices.data_ptr<int32_t>(), indices.stride(0), tl_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), out.stride(0), out.stride(1),
        lse.data_ptr<float>(), max_l.data_ptr<float>(), lse.stride(0), lse.stride(1),
        mid_out, mid_lm, done_cnt,
        sm_tok, sm_head, sm_split, sml_tok, sml_head, sml_split,
        h_q, index_topk, max_splits, eff_direct, eff_min_tiles, sm_scale_log2);
  };

  if (!is_2l) {
    if (!use_bn16) {
      if (!is_fp16) {
        if (aligned16 && use_pdl)       launch_main.template operator()<32, true, false, true,  true>();
        else if (aligned16 && !use_pdl) launch_main.template operator()<32, true, false, true,  false>();
        else                            launch_main.template operator()<32, true, false, false, false>();
      } else {
        if (use_pdl) launch_main.template operator()<32, true, true, true, true>();
        else         launch_main.template operator()<32, true, true, true, false>();
      }
    } else {
      if (!is_fp16) {
        if (use_pdl) launch_main.template operator()<16, true, false, true, true>();
        else         launch_main.template operator()<16, true, false, true, false>();
      } else {
        if (use_pdl) launch_main.template operator()<16, true, true, true, true>();
        else         launch_main.template operator()<16, true, true, true, false>();
      }
    }
  } else {
    dim3 mg(s_q, h_q, 2);
    if (!use_bn16) {
      if (!is_fp16) {
        launch_main.template operator()<32, false, false, true, false>();
        launch_maybe_pdl(mg, dim3(32), 0, stream, use_pdl, sparse_mqa_fp8_merge_v3_kernel<32, false, true>,
            mid_out, mid_lm, tl_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            lse.data_ptr<float>(), max_l.data_ptr<float>(), sm_tok, sm_head, sm_split, sml_tok, sml_head, sml_split,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1), index_topk, max_splits, eff_direct, eff_min_tiles);
      } else {
        launch_main.template operator()<32, false, true, true, false>();
        launch_maybe_pdl(mg, dim3(32), 0, stream, use_pdl, sparse_mqa_fp8_merge_v3_kernel<32, true, true>,
            mid_out, mid_lm, tl_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            lse.data_ptr<float>(), max_l.data_ptr<float>(), sm_tok, sm_head, sm_split, sml_tok, sml_head, sml_split,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1), index_topk, max_splits, eff_direct, eff_min_tiles);
      }
    } else {
      if (!is_fp16) {
        launch_main.template operator()<16, false, false, true, false>();
        launch_maybe_pdl(mg, dim3(32), 0, stream, use_pdl, sparse_mqa_fp8_merge_v3_kernel<16, false, true>,
            mid_out, mid_lm, tl_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            lse.data_ptr<float>(), max_l.data_ptr<float>(), sm_tok, sm_head, sm_split, sml_tok, sml_head, sml_split,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1), index_topk, max_splits, eff_direct, eff_min_tiles);
      } else {
        launch_main.template operator()<16, false, true, true, false>();
        launch_maybe_pdl(mg, dim3(32), 0, stream, use_pdl, sparse_mqa_fp8_merge_v3_kernel<16, true, true>,
            mid_out, mid_lm, tl_ptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            lse.data_ptr<float>(), max_l.data_ptr<float>(), sm_tok, sm_head, sm_split, sml_tok, sml_head, sml_split,
            out.stride(0), out.stride(1), lse.stride(0), lse.stride(1), index_topk, max_splits, eff_direct, eff_min_tiles);
      }
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, max_l, lse};
}

void warmup_workspace_sm120(int max_q, int max_h, int max_splits) {
  nemochonk_sparse_mqa_fp8_v3::get_ws(
      torch::Device(torch::kCUDA, c10::cuda::current_device()), max_q, max_h, max_splits);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("write_fp8_rows_sm120", &write_fp8_rows_sm120,
        py::arg("key"), py::arg("value"), py::arg("cache"), py::arg("slot_mapping"),
        py::arg("scale_floor") = 0.0, py::arg("write_mode") = -1, py::arg("use_pdl") = false);
  m.def("sparse_mqa_fp8_sm120_fwd", &sparse_mqa_fp8_sm120_fwd,
        py::arg("q"), py::arg("kv"), py::arg("indices"), py::arg("sm_scale"),
        py::arg("topk_length") = py::none(), py::arg("out") = py::none(),
        py::arg("num_splits") = 0, py::arg("use_pdl") = true,
        py::arg("arch_mode") = -1, py::arg("direct_tiles") = -1, py::arg("min_tiles_per_split") = 0);
  m.def("warmup_workspace_sm120", &warmup_workspace_sm120,
        py::arg("max_q") = 64, py::arg("max_h") = 32, py::arg("max_splits") = 64);
}
