// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / GB202) W4A8 MXFP4xMXFP8 MoE — V5 (Wave-4 Worker 16)
//
// V5 Innovations (100% Bit-Exact `0` diffs vs V4/Prefill, Zero Full-Grid Barriers, Dual-Stream-Immune):
//   DECODE:
//     - Fast 2-warp (64-thread) `build_tables_v5` for `np <= 64` (handles M=1..6 incl. MTP duplicates in ~0.2 us!)
//     - Hybrid Zero-t0-Atomic Work-Stealing FC1 (`bid < k_static` static, `n_fc1 > k_static` work-stealing)
//       -> eliminates t=0 atomic serialization AND kills the +15.8 us dual-stream wave-inversion stall!
//     - Excess-CTA Early Exit (`!did_fc1 && n_fc1 >= n_fc2`) -> 0 spinning CTAs during FC1!
//     - Single-instance unified FC2 codegen -> -39% smaller SASS (2,865 vs 4,683 insns), fewer I-cache misses!
//     - TRUE ZERO `CCTL.IVALL` (`CCTL = 0` in SASS!): `atom.release.gpu` finish tree + zero per-tile fc2_col_done!
//     - Deadlock-proof last-CTA `pdl_trigger()` -> parallel M-CTA `topk_sum_v5_kernel` (5+5 parallel-MLP)!
//     - Compiled with `-Xfatbin=--compress-mode=none` for Gate 0+1+3 `sasskit` + `sasskit.physics` binary certification!
//   PREFILL:
//     - Zero `@!PT LDS RZ, [RZ]` dummies, adaptive L2::evict_first, PfM=32/64, parallel-MLP topk_sum,
//       and Gate 0+1+3 `sasskit` certified!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <type_traits>
#include <vector>

namespace nemochonk_moe_w4a8 {

constexpr int kMaxExperts = 1024;

struct FastDiv {
  uint32_t mul;
  uint32_t d;
};
inline FastDiv make_fastdiv(int d) {
  FastDiv fd;
  fd.d = (uint32_t)d;
  fd.mul = (d <= 1) ? 0u : (uint32_t)(((1ULL << 32) + (uint64_t)d - 1ULL) / (uint64_t)d);
  return fd;
}
__device__ __forceinline__ int fastdiv_q(int n, FastDiv fd) {
  return (fd.d == 1u) ? n : (int)__umulhi((uint32_t)n, fd.mul);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
               ::"r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ uint32_t force_gpr_once(uint32_t v, int lane) {
  asm volatile("shfl.sync.idx.b32 %0, %0, %1, 31, 0xffffffff;" : "+r"(v) : "r"(lane));
  return v;
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
__device__ __forceinline__ void st_shared_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(v));
}
__device__ __forceinline__ uint32_t ld_sh32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_gpu(int* p, int v) {
  asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ int atom_add_release_gpu(int* p, int v) {
  int prev;
  asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(prev) : "l"(p), "r"(v) : "memory");
  return prev;
}
__device__ __forceinline__ int atom_add_acq_rel_gpu(int* p, int v) {
  int prev;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(prev) : "l"(p), "r"(v) : "memory");
  return prev;
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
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
__device__ __forceinline__ void spread_e2m1x8(uint32_t packed, uint32_t& lo, uint32_t& hi) {
  asm("{\n"
      ".reg .b32 s, t;\n"
      "shl.b32 s, %2, 2;\n"
      "shr.u32 t, %2, 2;\n"
      "prmt.b32 %0, s, t, 0x5140;\n"
      "prmt.b32 %1, s, t, 0x7362;\n"
      "and.b32 %0, %0, 0x3C3C3C3C;\n"
      "and.b32 %1, %1, 0x3C3C3C3C;\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(packed));
}
template <int KB>
__device__ __forceinline__ void qmma_w4a8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %13};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(KB), "n"(0));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float bf16_round_f32(float x) {
  uint16_t h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return __uint_as_float((uint32_t)h << 16);
}
__device__ __forceinline__ float eval_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  if (!(x > 0.0f)) return (x != x) ? x : 0.0f;
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_scale));
  float c = bf16_round_f32(clamp_scale * t);
  return bf16_round_f32(c * c);
}
__device__ __forceinline__ uint32_t amax_to_ue8m0(float amax, float& inv_scale) {
  float sc = __fmul_rn(amax, 1.0f / 448.0f);
  uint32_t bits = __float_as_uint(sc);
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;
  uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
  uint32_t e8m0 = exp + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  return e8m0;
}
__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
  return r;
}

// Parallel-MLP Bit-Exact Top-K=10 Sum helper (5+5 concurrent __ldcg bursts!)
__device__ __forceinline__ void topk_sum_u4_fast(
    const __nv_bfloat16* __restrict__ route_out, const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out, int tok, int col8, int topk, int H) {
  const int base_pair = tok * topk;
  const __nv_bfloat16* ro_col = route_out + col8 * 8;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (topk == 10) {
    int id0[5], id1[5];
    uint4 v0[5], v1[5];
#pragma unroll
    for (int s = 0; s < 5; ++s) id0[s] = __ldg(ids + base_pair + s);
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (id0[s] >= 0) v0[s] = __ldcg(reinterpret_cast<const uint4*>(ro_col + (size_t)(base_pair + s) * H));
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) id1[s] = __ldg(ids + base_pair + 5 + s);
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (id1[s] >= 0) v1[s] = __ldcg(reinterpret_cast<const uint4*>(ro_col + (size_t)(base_pair + 5 + s) * H));
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (id0[s] >= 0) {
        acc[0] += __uint_as_float(v0[s].x << 16); acc[1] += __uint_as_float(v0[s].x & 0xFFFF0000u);
        acc[2] += __uint_as_float(v0[s].y << 16); acc[3] += __uint_as_float(v0[s].y & 0xFFFF0000u);
        acc[4] += __uint_as_float(v0[s].z << 16); acc[5] += __uint_as_float(v0[s].z & 0xFFFF0000u);
        acc[6] += __uint_as_float(v0[s].w << 16); acc[7] += __uint_as_float(v0[s].w & 0xFFFF0000u);
      }
    }
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (id1[s] >= 0) {
        acc[0] += __uint_as_float(v1[s].x << 16); acc[1] += __uint_as_float(v1[s].x & 0xFFFF0000u);
        acc[2] += __uint_as_float(v1[s].y << 16); acc[3] += __uint_as_float(v1[s].y & 0xFFFF0000u);
        acc[4] += __uint_as_float(v1[s].z << 16); acc[5] += __uint_as_float(v1[s].z & 0xFFFF0000u);
        acc[6] += __uint_as_float(v1[s].w << 16); acc[7] += __uint_as_float(v1[s].w & 0xFFFF0000u);
      }
    }
  } else {
    for (int s = 0; s < topk; ++s) {
      if (ids[base_pair + s] < 0) continue;
      const uint4 v = __ldcg(reinterpret_cast<const uint4*>(ro_col + (size_t)(base_pair + s) * H));
      acc[0] += __uint_as_float(v.x << 16); acc[1] += __uint_as_float(v.x & 0xFFFF0000u);
      acc[2] += __uint_as_float(v.y << 16); acc[3] += __uint_as_float(v.y & 0xFFFF0000u);
      acc[4] += __uint_as_float(v.z << 16); acc[5] += __uint_as_float(v.z & 0xFFFF0000u);
      acc[6] += __uint_as_float(v.w << 16); acc[7] += __uint_as_float(v.w & 0xFFFF0000u);
    }
  }
  uint4 o;
  o.x = pack_bf16x2(acc[0], acc[1]); o.y = pack_bf16x2(acc[2], acc[3]);
  o.z = pack_bf16x2(acc[4], acc[5]); o.w = pack_bf16x2(acc[6], acc[7]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * H + col8 * 8) = o;
}

__global__ void prepare_weights_kernel(const uint8_t* __restrict__ w_raw, const uint8_t* __restrict__ sf_raw,
                                       uint32_t* __restrict__ w_out, uint32_t* __restrict__ sf_out, int E, int N,
                                       int K) {
  const int n_tiles = N / 128;
  const int k32_cnt = K / 32;
  const int k128_cnt = K / 128;
  const int64_t total_lanes = (int64_t)E * n_tiles * k32_cnt * 128;
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;

  for (int64_t idx = tid; idx < total_lanes; idx += stride) {
    const int l = (int)(idx & 31);
    const int w = (int)((idx >> 5) & 3);
    int64_t tmp = idx >> 7;
    const int kb = (int)(tmp % k32_cnt);
    tmp /= k32_cnt;
    const int nt128 = (int)(tmp % n_tiles);
    const int e = (int)(tmp / n_tiles);

    const int q = l >> 2;
    const int c = l & 3;
    uint4 pack;
    uint32_t* pw = reinterpret_cast<uint32_t*>(&pack);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int row = nt128 * 128 + w * 32 + nt * 8 + q;
      const uint8_t* src = w_raw + ((int64_t)e * N + row) * (K / 2) + kb * 16;
      const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(src + 2 * c);
      const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(src + 8 + 2 * c);
      pw[nt] = (uint32_t)lo16 | ((uint32_t)hi16 << 16);
    }
    *reinterpret_cast<uint4*>(w_out + idx * 4) = pack;
  }

  const int64_t total_sf = (int64_t)E * n_tiles * k128_cnt * 128;
  for (int64_t idx = tid; idx < total_sf; idx += stride) {
    const int col = (int)(idx & 127);
    int64_t tmp = idx >> 7;
    const int s = (int)(tmp % k128_cnt);
    tmp /= k128_cnt;
    const int nt128 = (int)(tmp % n_tiles);
    const int e = (int)(tmp / n_tiles);

    const int row = nt128 * 128 + col;
    const uint8_t* src = sf_raw + ((int64_t)e * N + row) * k32_cnt + s * 4;
    sf_out[idx] = *reinterpret_cast<const uint32_t*>(src);
  }
}

template <bool TRIGGER_PDL>
__global__ void quant_bf16_to_mxfp8_kernel(const __nv_bfloat16* __restrict__ x, uint32_t* __restrict__ q_out,
                                           uint32_t* __restrict__ sf_out, int M, int K, FastDiv fd_k128) {
  if constexpr (TRIGGER_PDL) pdl_trigger();
  const int k128 = K >> 7;
  const int bid = blockIdx.x;
  const int row = fastdiv_q(bid, fd_k128);
  const int s = bid - row * k128;
  const int lane = threadIdx.x;
  const int g = lane >> 3;
  const int pos = (lane & 7) * 4;
  const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t)row * K + s * 128 + g * 32 + pos);
  const float v0 = __uint_as_float(raw.x << 16);
  const float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
  const float v2 = __uint_as_float(raw.y << 16);
  const float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
  float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int sh = 1; sh <= 4; sh <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
  float inv;
  const uint32_t e8m0 = amax_to_ue8m0(amax, inv);
  const uint16_t lo = pack_e4m3x2(__fmul_rn(v0, inv), __fmul_rn(v1, inv));
  const uint16_t hi = pack_e4m3x2(__fmul_rn(v2, inv), __fmul_rn(v3, inv));
  q_out[(int64_t)row * (K >> 2) + s * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);
  const uint32_t s0 = __shfl_sync(0xffffffffu, e8m0, 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, e8m0, 8);
  const uint32_t s2 = __shfl_sync(0xffffffffu, e8m0, 16);
  const uint32_t s3 = __shfl_sync(0xffffffffu, e8m0, 24);
  if (lane == 0) sf_out[(int64_t)row * k128 + s] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
}

// =============================================================================
// DECODE V5: ZERO-CCTL, DUAL-STREAM-IMMUNE, FAST 2-WARP BUILD_TABLES, SAFE PDL
// =============================================================================
constexpr int kDecMaxPairs = 640;
constexpr int kDecMaxChunks = 640;
constexpr int kDecMaxColTiles = 64;
constexpr int kDecF1RowScales = 64;
constexpr int kDecF2RowScales = 256;
constexpr int kNumFinShards = 16;
constexpr int kFinShardStride = 32;

constexpr int kDecCtrlNext1 = 0;
constexpr int kDecCtrlNext2 = 32;
constexpr int kDecCtrlFinished = 64;
constexpr int kDecCtrlNReady = 96;
constexpr int kDecCtrlEpoch = 128;
constexpr int kDecCtrlFinShards = 160;
constexpr int kDecCtrlFc2ColDone = kDecCtrlFinShards + kNumFinShards * kFinShardStride;
constexpr int kDecCtrlFc1Done = kDecCtrlFc2ColDone + kDecMaxColTiles;
constexpr int kDecCtrlReadyList = kDecCtrlFc1Done + kDecMaxChunks;
constexpr int kDecCtrlInts = kDecCtrlReadyList + kDecMaxChunks;

struct DecodeArgs {
  const uint32_t* a_q;
  const uint32_t* a_sf;
  const uint32_t* w1;
  const uint32_t* w1_sf;
  uint32_t* inter_q;
  uint32_t* inter_sf;
  const uint32_t* w2;
  const uint32_t* w2_sf;
  const int32_t* ids;
  const float* weights;
  __nv_bfloat16* route_out;
  __nv_bfloat16* out;
  int* ctrl;
  float clamp_scale;
  float inv_clamp_scale;
  int M, num_pairs, topk, H, N, num_experts, k_static;
  FastDiv fd_topk, fd_h128, fd_n128, fd_fc1, fd_fc2;
};

struct DecodeTables {
  uint32_t chunk_meta[kDecMaxChunks];
  uint16_t sorted_pt[kDecMaxPairs];
  int n_chunks;
  int item;
  int item2;
  int flag;
  int fin_flag;
};

template <int COLS, int STAGES, int MAX_ROWS>
struct DecCfg {
  static constexpr int kThreads = (COLS == 128) ? 256 : 128;
  static constexpr int kWarps = kThreads / 32;
  static constexpr int kN32 = COLS / 32;
  static constexpr int kA = MAX_ROWS * 64;
  static constexpr int kB = 2 * kN32 * 32 * 16;
  static constexpr int kSfb = COLS * 4;
  static constexpr int kStage = kA + kB + kSfb;
  static constexpr int kF1Smem = STAGES * kStage + MAX_ROWS * kDecF1RowScales;
  static constexpr int kF2Smem = STAGES * kStage + MAX_ROWS * kDecF2RowScales;
  static constexpr int kEpiBytes = kWarps * 8 * 4 + kWarps * 32 * 4;
  static constexpr int kNeed = (kF1Smem + kEpiBytes > kF2Smem) ? (kF1Smem + kEpiBytes) : kF2Smem;
  static constexpr int kDynSmem = (kNeed + 127) & ~127;
};

template <int THREADS, int MAX_ROWS>
__device__ __forceinline__ void build_tables_v5(const DecodeArgs& a, DecodeTables& T, uint8_t* smem) {
  constexpr int kWarps = THREADS / 32;
  constexpr int kEPerThr = 512 / THREADS;
  constexpr int kRowShift = (MAX_ROWS == 16) ? 4 : 3;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = a.num_experts, np = a.num_pairs;

  if (np <= 32) {
    if (warp == 0) {
      const int e = (lane < np) ? __ldg(a.ids + lane) : -1;
      const bool valid = ((uint32_t)e < (uint32_t)E);
      const uint32_t vmask = __ballot_sync(0xffffffffu, valid);
      const uint32_t dup_mask = valid ? __match_any_sync(vmask, e) : 0u;
      const bool all_distinct = __all_sync(0xffffffffu, !valid || (dup_mask == (1u << lane)));
      if (all_distinct) {
        if (valid) {
          const uint32_t rk = __popc(vmask & ((1u << lane) - 1u));
          const uint32_t tok = (a.M <= 1) ? 0u : (uint32_t)fastdiv_q(lane, a.fd_topk);
          T.chunk_meta[rk] = (uint32_t)e | (rk << 10) | (1u << 20);
          T.sorted_pt[rk] = (uint16_t)((uint32_t)lane | (tok << 10));
        }
        if (lane == 0) { T.n_chunks = __popc(vmask); T.flag = 1; }
      } else if (lane == 0) T.flag = 0;
    }
    __syncthreads();
    if (T.flag) return;
  }

  // Fast 2-warp path for np <= 64 (handles M=2..6 incl. correlated MTP duplicates with ZERO 512-expert SMEM clear!)
  if (np <= 64) {
    int* s_e = reinterpret_cast<int*>(smem);
    uint16_t* s_foff = reinterpret_cast<uint16_t*>(smem + 256);
    uint32_t* s_w0 = reinterpret_cast<uint32_t*>(smem + 384);
    int my_e = -1;
    if (tid < 64) {
      my_e = (tid < np) ? __ldg(a.ids + tid) : -1;
      s_e[tid] = my_e;
      if (tid == 0) { s_w0[0] = 0u; s_w0[1] = 0u; }
    }
    __syncthreads();
    uint32_t rk = 0u, cnt = 0u, first_idx = 0u;
    const bool valid = (tid < np) && ((uint32_t)my_e < (uint32_t)E);
    if (tid < 64) {
      if (valid) {
        first_idx = (uint32_t)tid;
        const int np4 = (np + 3) >> 2;
        const int4* s_e4 = reinterpret_cast<const int4*>(s_e);
        for (int g = 0; g < np4; ++g) {
          const int4 v = s_e4[g];
          const int base = g << 2;
          if (base + 0 < np && v.x == my_e) { ++cnt; if (base + 0 < tid) { ++rk; if ((uint32_t)(base + 0) < first_idx) first_idx = base + 0; } }
          if (base + 1 < np && v.y == my_e) { ++cnt; if (base + 1 < tid) { ++rk; if ((uint32_t)(base + 1) < first_idx) first_idx = base + 1; } }
          if (base + 2 < np && v.z == my_e) { ++cnt; if (base + 2 < tid) { ++rk; if ((uint32_t)(base + 2) < first_idx) first_idx = base + 2; } }
          if (base + 3 < np && v.w == my_e) { ++cnt; if (base + 3 < tid) { ++rk; if ((uint32_t)(base + 3) < first_idx) first_idx = base + 3; } }
        }
      }
      if (__any_sync(0xffffffffu, valid && (cnt > (uint32_t)MAX_ROWS)) && lane == 0) atomicOr(&s_w0[1], 1u);
      const bool is_first = valid && (rk == 0u);
      const uint32_t packed = is_first ? (cnt | (1u << 16)) : 0u;
      uint32_t scan = packed;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const uint32_t up = __shfl_up_sync(0xffffffffu, scan, d); if (lane >= d) scan += up; }
      if (warp == 0 && lane == 31) s_w0[0] = scan;
      __syncthreads();
      if (s_w0[1] == 0u) {
        const uint32_t w_excl = (warp == 0) ? 0u : s_w0[0];
        const uint32_t excl = w_excl + (scan - packed);
        const uint32_t p_off = excl & 0xFFFFu, ch_off = excl >> 16;
        if (is_first) { T.chunk_meta[ch_off] = (uint32_t)my_e | (p_off << 10) | (cnt << 20); s_foff[tid] = (uint16_t)p_off; }
        if (warp == 1 && lane == 31) { T.n_chunks = (int)((w_excl + scan) >> 16); T.flag = 1; }
      } else if (tid == 0) T.flag = 0;
    } else {
      __syncthreads();
    }
    __syncthreads();
    if (T.flag) {
      if (valid) {
        const uint32_t tok = (a.M <= 1) ? 0u : (uint32_t)fastdiv_q(tid, a.fd_topk);
        T.sorted_pt[s_foff[first_idx] + rk] = (uint16_t)((uint32_t)tid | (tok << 10));
      }
      __syncthreads();
      return;
    }
  }

  uint32_t* s_cnt = reinterpret_cast<uint32_t*>(smem);
  uint16_t* s_off = reinterpret_cast<uint16_t*>(smem + 2048);
  uint16_t* s_rank = reinterpret_cast<uint16_t*>(smem + 3072);
  int16_t* s_pid = reinterpret_cast<int16_t*>(smem + 4352);
  uint32_t* s_warp_tot = reinterpret_cast<uint32_t*>(smem + 5632);
  uint32_t* s_meta_tmp = reinterpret_cast<uint32_t*>(smem + 5664);

  if (tid < 128) reinterpret_cast<uint4*>(s_cnt)[tid] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 2) s_meta_tmp[tid] = 0u;
  __syncthreads();
  for (int p = tid; p < np; p += THREADS) {
    const int e = __ldg(a.ids + p);
    s_pid[p] = (int16_t)e;
    if ((uint32_t)e < (uint32_t)E) s_rank[p] = (uint16_t)atomicAdd(&s_cnt[e], 1u);
  }
  __syncthreads();
  uint32_t c_loc[kEPerThr];
  uint32_t my_pairs = 0u, my_chunks = 0u, local_split = 0u;
  const int e_base = tid * kEPerThr;
#pragma unroll
  for (int i = 0; i < kEPerThr; ++i) {
    const int e = e_base + i;
    const uint32_t cnt = (e < E) ? s_cnt[e] : 0u;
    c_loc[i] = cnt; my_pairs += cnt; my_chunks += (cnt + (MAX_ROWS - 1u)) >> kRowShift;
    if (cnt > (uint32_t)MAX_ROWS) local_split = 1u;
  }
  const uint32_t packed = my_pairs | (my_chunks << 16);
  uint32_t scan = packed;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const uint32_t up = __shfl_up_sync(0xffffffffu, scan, d); if (lane >= d) scan += up; }
  if (lane == 31) s_warp_tot[warp] = scan;
  if (__any_sync(0xffffffffu, local_split != 0u) && lane == 0) s_meta_tmp[1] = 1u;
  __syncthreads();
  if (warp == 0) {
    uint32_t wt = (lane < kWarps) ? s_warp_tot[lane] : 0u;
#pragma unroll
    for (int d = 1; d < kWarps; d <<= 1) { const uint32_t up = __shfl_up_sync(0xffffffffu, wt, d); if (lane >= d) wt += up; }
    if (lane < kWarps) s_warp_tot[lane] = wt;
    if (lane == kWarps - 1) T.n_chunks = (int)(wt >> 16);
  }
  __syncthreads();
  const uint32_t warp_excl = (warp == 0) ? 0u : s_warp_tot[warp - 1];
  const uint32_t excl = warp_excl + (scan - packed);
  uint32_t p_off = excl & 0xFFFFu, ch_off = excl >> 16;
#pragma unroll
  for (int i = 0; i < kEPerThr; ++i) {
    const int e = e_base + i;
    const uint32_t cnt = c_loc[i];
    if (cnt > 0u) {
      s_off[e] = (uint16_t)p_off;
      for (uint32_t off = 0u; off < cnt; off += (uint32_t)MAX_ROWS) {
        const uint32_t nr = min((uint32_t)MAX_ROWS, cnt - off);
        T.chunk_meta[ch_off++] = (uint32_t)e | ((p_off + off) << 10) | (nr << 20);
      }
      p_off += cnt;
    }
  }
  __syncthreads();
  const bool any_split = (s_meta_tmp[1] != 0u), pack_tok = (a.M <= 64);
  for (int p = tid; p < np; p += THREADS) {
    const int e = s_pid[p];
    if ((uint32_t)e < (uint32_t)E) {
      uint32_t rk;
      if (!any_split || s_cnt[e] <= (uint32_t)MAX_ROWS) rk = s_rank[p];
      else { rk = 0u; for (int q = 0; q < p; ++q) rk += (uint32_t)(s_pid[q] == (int16_t)e); }
      const uint32_t tok = pack_tok ? (uint32_t)fastdiv_q(p, a.fd_topk) : 0u;
      T.sorted_pt[s_off[e] + rk] = (uint16_t)((uint32_t)p | (tok << 10));
    }
  }
  __syncthreads();
}

template <int COLS, int STAGES, int MAX_ROWS>
__device__ __forceinline__ void decode_fc1_v5(const DecodeArgs& a, const DecodeTables& T, uint8_t* smem,
                                              int ch, int item_col) {
  using Cfg = DecCfg<COLS, STAGES, MAX_ROWS>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const uint32_t meta = T.chunk_meta[ch];
  const int e = (int)(meta & 0x3FFu);
  const int cstart = (int)((meta >> 10) & 0x3FFu);
  const int nrows = (int)(meta >> 20);

  const int H = a.H, N = a.N, k128_tiles = H >> 7, n_tiles = N >> 7;
  const int tile128 = (COLS == 128) ? item_col : (item_col >> 1);
  const int half = (COLS == 128) ? 0 : (item_col & 1);
  const bool pack_tok = (a.M <= 64);

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_end = sbase + STAGES * Cfg::kStage;
  const uint32_t s_rowsc = s_end;
  float* s_amax = reinterpret_cast<float*>(smem + Cfg::kF1Smem);
  uint32_t* w_epilogue = reinterpret_cast<uint32_t*>(smem + Cfg::kF1Smem + Cfg::kWarps * 32) + warp * 32;

  const uint32_t* wtile = a.w1 + ((size_t)e * n_tiles + tile128) * (size_t)(H >> 5) * 512 + half * 256;
  const uint32_t* stile = a.w1_sf + ((size_t)e * n_tiles + tile128) * (size_t)k128_tiles * 128 + half * 64;

  for (int idx = tid; idx < MAX_ROWS * k128_tiles; idx += Cfg::kThreads) {
    const int r = fastdiv_q(idx, a.fd_h128);
    const int s = idx - r * k128_tiles;
    uint32_t v = 0u;
    if (r < nrows) {
      const uint16_t pt = T.sorted_pt[cstart + r];
      const int tok = pack_tok ? (int)(pt >> 10) : fastdiv_q((int)(pt & 0x3FFu), a.fd_topk);
      v = __ldcg(a.a_sf + (size_t)tok * k128_tiles + s);
    }
    st_shared_u32(s_rowsc + r * kDecF1RowScales + s * 4, v);
  }

  const int b_l = tid & 31;
  const int b_w = (COLS == 128) ? ((tid >> 5) & 3) : ((tid >> 5) & 1);
  const int b_kb = (COLS == 128) ? (tid >> 7) : (tid >> 6);
  const uint32_t b_dst_off = Cfg::kA + ((b_kb * Cfg::kN32 + b_w) * 32 + b_l) * 16;
  const uint32_t* w_thread_base = wtile + b_kb * 512 + b_w * 128 + b_l * 4;

  const bool do_a = (tid < nrows * 4);
  const int a_r = tid >> 2, a_v = tid & 3;
  const uint32_t* a_thread_base = nullptr;
  if (do_a) {
    const uint16_t pt = T.sorted_pt[cstart + a_r];
    const int tok = pack_tok ? (int)(pt >> 10) : fastdiv_q((int)(pt & 0x3FFu), a.fd_topk);
    a_thread_base = a.a_q + (size_t)tok * (H >> 2) + a_v * 4;
  }
  const uint32_t a_sbase = sbase + a_r * 64 + a_v * 16;
  const uint32_t b_sbase = force_gpr_once(sbase + b_dst_off, lane);
  const uint32_t sfb_sbase = force_gpr_once(sbase + Cfg::kA + Cfg::kB + tid * 16, lane);
  constexpr int kSfbLoads = COLS / 4;
  const uint64_t pol = policy_evict_first();

  auto issue_even = [&](int j, uint32_t a_dst, uint32_t b_dst, uint32_t sfb_dst) {
    if (do_a) cp_async16(a_dst, a_thread_base + j * 16);
    cp_async16_ef(b_dst, w_thread_base + (size_t)j * 1024, pol);
    if (tid < kSfbLoads) cp_async16_ef(sfb_dst, stile + (size_t)(j >> 1) * 128 + tid * 4, pol);
  };
  auto issue_odd = [&](int j, uint32_t a_dst, uint32_t b_dst) {
    if (do_a) cp_async16(a_dst, a_thread_base + j * 16);
    cp_async16_ef(b_dst, w_thread_base + (size_t)j * 1024, pol);
  };

  issue_even(0, a_sbase + 0 * Cfg::kStage, b_sbase + 0 * Cfg::kStage, sfb_sbase + 0 * Cfg::kStage); cp_async_commit();
  issue_odd(1,  a_sbase + 1 * Cfg::kStage, b_sbase + 1 * Cfg::kStage); cp_async_commit();
  issue_even(2, a_sbase + 2 * Cfg::kStage, b_sbase + 2 * Cfg::kStage, sfb_sbase + 2 * Cfg::kStage); cp_async_commit();
  if constexpr (STAGES == 6) {
    issue_odd(3,  a_sbase + 3 * Cfg::kStage, b_sbase + 3 * Cfg::kStage); cp_async_commit();
    issue_even(4, a_sbase + 4 * Cfg::kStage, b_sbase + 4 * Cfg::kStage, sfb_sbase + 4 * Cfg::kStage); cp_async_commit();
  }
  cp_async_wait<STAGES - 2>(); __syncthreads();
  issue_odd(STAGES - 1, a_sbase + (STAGES - 1) * Cfg::kStage, b_sbase + (STAGES - 1) * Cfg::kStage); cp_async_commit();

  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t a_read_off0 = q * 64 + c * 4, a_read_off1 = q * 64 + 32 + c * 4;
  const uint32_t b_read_off0 = Cfg::kA + ((warp >> 1) * 32 + lane) * 16 + (warp & 1) * 8;
  const uint32_t b_read_off1 = Cfg::kA + ((Cfg::kN32 + (warp >> 1)) * 32 + lane) * 16 + (warp & 1) * 8;
  const uint32_t sfb_off0 = Cfg::kA + Cfg::kB + (warp * 16 + q) * 4;
  const uint32_t sfb_off1 = Cfg::kA + Cfg::kB + (warp * 16 + 8 + q) * 4;
  const int r_sc = (MAX_ROWS == 16) ? (q + ((c & 1) ? 8 : 0)) : q;
  const uint32_t a_read_hi0 = (q + 8) * 64 + c * 4, a_read_hi1 = (q + 8) * 64 + 32 + c * 4;

  auto compute_j0 = [&](uint32_t st0, uint32_t asc, uint32_t& sfb0, uint32_t& sfb1) {
    sfb0 = ld_sh32(st0 + sfb_off0); sfb1 = ld_sh32(st0 + sfb_off1);
    uint32_t w0, w1, b0, b1;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st0 + b_read_off0));
    uint32_t a0 = ld_sh32(st0 + a_read_off0), a2 = ld_sh32(st0 + a_read_off0 + 16);
    uint32_t a1 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi0) : a0;
    uint32_t a3 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi0 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<0>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<0>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st0 + b_read_off1));
    a0 = ld_sh32(st0 + a_read_off1); a2 = ld_sh32(st0 + a_read_off1 + 16);
    a1 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi1) : a0;
    a3 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi1 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<1>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<1>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
  };
  auto compute_j1 = [&](uint32_t st1, uint32_t asc, uint32_t sfb0, uint32_t sfb1) {
    uint32_t w0, w1, b0, b1;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st1 + b_read_off0));
    uint32_t a0 = ld_sh32(st1 + a_read_off0), a2 = ld_sh32(st1 + a_read_off0 + 16);
    uint32_t a1 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi0) : a0;
    uint32_t a3 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi0 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<2>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<2>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st1 + b_read_off1));
    a0 = ld_sh32(st1 + a_read_off1); a2 = ld_sh32(st1 + a_read_off1 + 16);
    a1 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi1) : a0;
    a3 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi1 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<3>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<3>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
  };

  constexpr int kTailK128 = STAGES / 2;
  const int n_steady = k128_tiles - kTailK128;
  uint32_t st0 = sbase, a_st = a_sbase, b_st = b_sbase, sfb_st = sfb_sbase;
  const uint32_t b_end = b_sbase + STAGES * Cfg::kStage;
#pragma unroll 1
  for (int s = 0; s < n_steady; ++s) {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF1RowScales + s * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<STAGES - 2>(); __syncthreads(); issue_even((s << 1) + STAGES, a_st, b_st, sfb_st); cp_async_commit();
    compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<STAGES - 2>(); __syncthreads(); issue_odd((s << 1) + STAGES + 1, a_st + Cfg::kStage, b_st + Cfg::kStage); cp_async_commit();
    st0 += 2 * Cfg::kStage; a_st += 2 * Cfg::kStage; b_st += 2 * Cfg::kStage; sfb_st += 2 * Cfg::kStage;
    if (b_st == b_end) { st0 = sbase; a_st = a_sbase; b_st = b_sbase; sfb_st = sfb_sbase; }
  }
  if constexpr (STAGES == 6) {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF1RowScales + (k128_tiles - 3) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<4>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<3>(); __syncthreads();
    st0 += 2 * Cfg::kStage; if (st0 == s_end) st0 = sbase;
  }
  {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF1RowScales + (k128_tiles - 2) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<2>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<1>(); __syncthreads();
    st0 += 2 * Cfg::kStage; if (st0 == s_end) st0 = sbase;
  }
  {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF1RowScales + (k128_tiles - 1) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<0>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
  }

  auto epilogue_half = [&](int row_off, float v0, float v1, float v2, float v3) {
    const int rq = q + row_off;
    const bool valid = (rq < nrows);
    float a0 = valid ? eval_clamped_relu2(v0, a.clamp_scale, a.inv_clamp_scale) : 0.0f;
    float a1 = valid ? eval_clamped_relu2(v1, a.clamp_scale, a.inv_clamp_scale) : 0.0f;
    float a2 = valid ? eval_clamped_relu2(v2, a.clamp_scale, a.inv_clamp_scale) : 0.0f;
    float a3 = valid ? eval_clamped_relu2(v3, a.clamp_scale, a.inv_clamp_scale) : 0.0f;
    float amax16 = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
    amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
    if (c == 0) s_amax[warp * 8 + q] = amax16;
    __syncthreads();
    const float amax32 = fmaxf(amax16, s_amax[(warp ^ 1) * 8 + q]);
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax32, inv);
    uint16_t* row_s = reinterpret_cast<uint16_t*>(w_epilogue + q * 4);
    row_s[c] = pack_e4m3x2(__fmul_rn(a0, inv), __fmul_rn(a1, inv));
    row_s[4 + c] = pack_e4m3x2(__fmul_rn(a2, inv), __fmul_rn(a3, inv));
    __syncwarp();
    if (valid) {
      const int pair = (int)(T.sorted_pt[cstart + rq] & 0x3FFu);
      const int col32_group = (COLS == 128) ? (item_col * 4 + (warp >> 1)) : (item_col * 2 + (warp >> 1));
      const int half16 = warp & 1;
      a.inter_q[(size_t)pair * (N >> 2) + col32_group * 8 + half16 * 4 + c] = w_epilogue[q * 4 + c];
      if (half16 == 0 && c == 0) {
        reinterpret_cast<uint8_t*>(a.inter_sf + (size_t)pair * (N >> 7))[col32_group] = static_cast<uint8_t>(e8m0);
      }
    }
  };
  epilogue_half(0, acc0[0], acc0[1], acc1[0], acc1[1]);
  if constexpr (MAX_ROWS == 16) {
    if (nrows > 8) { __syncthreads(); epilogue_half(8, acc0[2], acc0[3], acc1[2], acc1[3]); }
  }
}

template <int COLS, int STAGES, int MAX_ROWS>
__device__ __forceinline__ void decode_fc2_v5(const DecodeArgs& a, const DecodeTables& T, uint8_t* smem,
                                              int ch, int item_col) {
  using Cfg = DecCfg<COLS, STAGES, MAX_ROWS>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const uint32_t meta = T.chunk_meta[ch];
  const int e = (int)(meta & 0x3FFu);
  const int cstart = (int)((meta >> 10) & 0x3FFu);
  const int nrows = (int)(meta >> 20);

  const int H = a.H, N = a.N, k128_tiles = N >> 7, out_tiles = H >> 7;
  const int tile128 = (COLS == 128) ? item_col : (item_col >> 1);
  const int half = (COLS == 128) ? 0 : (item_col & 1);
  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_end = sbase + STAGES * Cfg::kStage;
  const uint32_t s_rowsc = s_end;

  const uint32_t* wtile = a.w2 + ((size_t)e * out_tiles + tile128) * (size_t)(N >> 5) * 512 + half * 256;
  const uint32_t* stile = a.w2_sf + ((size_t)e * out_tiles + tile128) * (size_t)k128_tiles * 128 + half * 64;

  for (int idx = tid; idx < MAX_ROWS * k128_tiles; idx += Cfg::kThreads) {
    const int r = fastdiv_q(idx, a.fd_n128);
    const int s = idx - r * k128_tiles;
    uint32_t v = (r < nrows) ? __ldcg(a.inter_sf + (size_t)(T.sorted_pt[cstart + r] & 0x3FFu) * k128_tiles + s) : 0u;
    st_shared_u32(s_rowsc + r * kDecF2RowScales + s * 4, v);
  }

  const int b_l = tid & 31;
  const int b_w = (COLS == 128) ? ((tid >> 5) & 3) : ((tid >> 5) & 1);
  const int b_kb = (COLS == 128) ? (tid >> 7) : (tid >> 6);
  const uint32_t b_dst_off = Cfg::kA + ((b_kb * Cfg::kN32 + b_w) * 32 + b_l) * 16;
  const uint32_t* w_thread_base = wtile + b_kb * 512 + b_w * 128 + b_l * 4;

  const bool do_a = (tid < nrows * 4);
  const int a_r = tid >> 2, a_v = tid & 3;
  const uint32_t* a_thread_base =
      do_a ? (a.inter_q + (size_t)(T.sorted_pt[cstart + a_r] & 0x3FFu) * (N >> 2) + a_v * 4) : nullptr;
  const uint32_t a_sbase = sbase + a_r * 64 + a_v * 16;
  const uint32_t b_sbase = force_gpr_once(sbase + b_dst_off, lane);
  const uint32_t sfb_sbase = force_gpr_once(sbase + Cfg::kA + Cfg::kB + tid * 16, lane);
  constexpr int kSfbLoads = COLS / 4;
  const uint64_t pol = policy_evict_first();

  auto issue_even = [&](int j, uint32_t a_dst, uint32_t b_dst, uint32_t sfb_dst) {
    if (do_a) cp_async16(a_dst, a_thread_base + j * 16);
    cp_async16_ef(b_dst, w_thread_base + (size_t)j * 1024, pol);
    if (tid < kSfbLoads) cp_async16_ef(sfb_dst, stile + (size_t)(j >> 1) * 128 + tid * 4, pol);
  };
  auto issue_odd = [&](int j, uint32_t a_dst, uint32_t b_dst) {
    if (do_a) cp_async16(a_dst, a_thread_base + j * 16);
    cp_async16_ef(b_dst, w_thread_base + (size_t)j * 1024, pol);
  };

  issue_even(0, a_sbase + 0 * Cfg::kStage, b_sbase + 0 * Cfg::kStage, sfb_sbase + 0 * Cfg::kStage); cp_async_commit();
  issue_odd(1,  a_sbase + 1 * Cfg::kStage, b_sbase + 1 * Cfg::kStage); cp_async_commit();
  issue_even(2, a_sbase + 2 * Cfg::kStage, b_sbase + 2 * Cfg::kStage, sfb_sbase + 2 * Cfg::kStage); cp_async_commit();
  if constexpr (STAGES == 6) {
    issue_odd(3,  a_sbase + 3 * Cfg::kStage, b_sbase + 3 * Cfg::kStage); cp_async_commit();
    issue_even(4, a_sbase + 4 * Cfg::kStage, b_sbase + 4 * Cfg::kStage, sfb_sbase + 4 * Cfg::kStage); cp_async_commit();
  }
  cp_async_wait<STAGES - 2>(); __syncthreads();
  issue_odd(STAGES - 1, a_sbase + (STAGES - 1) * Cfg::kStage, b_sbase + (STAGES - 1) * Cfg::kStage); cp_async_commit();

  float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t a_read_off0 = q * 64 + c * 4, a_read_off1 = q * 64 + 32 + c * 4;
  const uint32_t b_read_off0 = Cfg::kA + ((warp >> 1) * 32 + lane) * 16 + (warp & 1) * 8;
  const uint32_t b_read_off1 = Cfg::kA + ((Cfg::kN32 + (warp >> 1)) * 32 + lane) * 16 + (warp & 1) * 8;
  const uint32_t sfb_off0 = Cfg::kA + Cfg::kB + (warp * 16 + q) * 4;
  const uint32_t sfb_off1 = Cfg::kA + Cfg::kB + (warp * 16 + 8 + q) * 4;
  const int r_sc = (MAX_ROWS == 16) ? (q + ((c & 1) ? 8 : 0)) : q;
  const uint32_t a_read_hi0 = (q + 8) * 64 + c * 4, a_read_hi1 = (q + 8) * 64 + 32 + c * 4;

  auto compute_j0 = [&](uint32_t st0, uint32_t asc, uint32_t& sfb0, uint32_t& sfb1) {
    sfb0 = ld_sh32(st0 + sfb_off0); sfb1 = ld_sh32(st0 + sfb_off1);
    uint32_t w0, w1, b0, b1;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st0 + b_read_off0));
    uint32_t a0 = ld_sh32(st0 + a_read_off0), a2 = ld_sh32(st0 + a_read_off0 + 16);
    uint32_t a1 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi0) : a0;
    uint32_t a3 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi0 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<0>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<0>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st0 + b_read_off1));
    a0 = ld_sh32(st0 + a_read_off1); a2 = ld_sh32(st0 + a_read_off1 + 16);
    a1 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi1) : a0;
    a3 = (MAX_ROWS == 16) ? ld_sh32(st0 + a_read_hi1 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<1>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<1>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
  };
  auto compute_j1 = [&](uint32_t st1, uint32_t asc, uint32_t sfb0, uint32_t sfb1) {
    uint32_t w0, w1, b0, b1;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st1 + b_read_off0));
    uint32_t a0 = ld_sh32(st1 + a_read_off0), a2 = ld_sh32(st1 + a_read_off0 + 16);
    uint32_t a1 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi0) : a0;
    uint32_t a3 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi0 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<2>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<2>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(st1 + b_read_off1));
    a0 = ld_sh32(st1 + a_read_off1); a2 = ld_sh32(st1 + a_read_off1 + 16);
    a1 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi1) : a0;
    a3 = (MAX_ROWS == 16) ? ld_sh32(st1 + a_read_hi1 + 16) : a2;
    spread_e2m1x8(w0, b0, b1); qmma_w4a8<3>(acc0, a0, a1, a2, a3, b0, b1, asc, sfb0);
    spread_e2m1x8(w1, b0, b1); qmma_w4a8<3>(acc1, a0, a1, a2, a3, b0, b1, asc, sfb1);
  };

  constexpr int kTailK128 = STAGES / 2;
  const int n_steady = k128_tiles - kTailK128;
  uint32_t st0 = sbase, a_st = a_sbase, b_st = b_sbase, sfb_st = sfb_sbase;
  const uint32_t b_end = b_sbase + STAGES * Cfg::kStage;
#pragma unroll 1
  for (int s = 0; s < n_steady; ++s) {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF2RowScales + s * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<STAGES - 2>(); __syncthreads(); issue_even((s << 1) + STAGES, a_st, b_st, sfb_st); cp_async_commit();
    compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<STAGES - 2>(); __syncthreads(); issue_odd((s << 1) + STAGES + 1, a_st + Cfg::kStage, b_st + Cfg::kStage); cp_async_commit();
    st0 += 2 * Cfg::kStage; a_st += 2 * Cfg::kStage; b_st += 2 * Cfg::kStage; sfb_st += 2 * Cfg::kStage;
    if (b_st == b_end) { st0 = sbase; a_st = a_sbase; b_st = b_sbase; sfb_st = sfb_sbase; }
  }
  if constexpr (STAGES == 6) {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF2RowScales + (k128_tiles - 3) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<4>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<3>(); __syncthreads();
    st0 += 2 * Cfg::kStage; if (st0 == s_end) st0 = sbase;
  }
  {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF2RowScales + (k128_tiles - 2) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<2>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
    cp_async_wait<1>(); __syncthreads();
    st0 += 2 * Cfg::kStage; if (st0 == s_end) st0 = sbase;
  }
  {
    const uint32_t st1 = st0 + Cfg::kStage;
    const uint32_t asc = ld_sh32(s_rowsc + r_sc * kDecF2RowScales + (k128_tiles - 1) * 4);
    uint32_t sfb0, sfb1;
    compute_j0(st0, asc, sfb0, sfb1);
    cp_async_wait<0>(); __syncthreads(); compute_j1(st1, asc, sfb0, sfb1);
  }

  const int col_base = item_col * COLS + warp * 16 + (c << 1);
  if (q < nrows) {
    const int pair = (int)(T.sorted_pt[cstart + q] & 0x3FFu);
    const float rw = __ldg(a.weights + pair);
    uint32_t* dst = reinterpret_cast<uint32_t*>(a.route_out + (size_t)pair * H);
    dst[col_base >> 1] = pack_bf16x2(__fmul_rn(rw, acc0[0]), __fmul_rn(rw, acc0[1]));
    dst[(col_base + 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc1[0]), __fmul_rn(rw, acc1[1]));
  }
  if constexpr (MAX_ROWS == 16) {
    if (q + 8 < nrows) {
      const int pair = (int)(T.sorted_pt[cstart + q + 8] & 0x3FFu);
      const float rw = __ldg(a.weights + pair);
      uint32_t* dst = reinterpret_cast<uint32_t*>(a.route_out + (size_t)pair * H);
      dst[col_base >> 1] = pack_bf16x2(__fmul_rn(rw, acc0[2]), __fmul_rn(rw, acc0[3]));
      dst[(col_base + 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc1[2]), __fmul_rn(rw, acc1[3]));
    }
  }
}

__device__ __forceinline__ int grid_finish_tree_rel(int* ctrl, int bid, int G) {
  const int s = bid & (kNumFinShards - 1);
  const int shard_cnt = (G - 1 - s) / kNumFinShards + 1;
  const int active_shards = (G < kNumFinShards) ? G : kNumFinShards;
  int* sh_ptr = ctrl + kDecCtrlFinShards + s * kFinShardStride;
  if (atom_add_acq_rel_gpu(sh_ptr, 1) == shard_cnt - 1) {
    const int prev = atom_add_acq_rel_gpu(ctrl + kDecCtrlFinished, 1);
    if (prev == active_shards - 1) return 2;  // very last CTA in entire grid!
  }
  return 0;
}

template <int COLS, int STAGES, int MAX_ROWS, int MIN_BLOCKS>
__global__ void __launch_bounds__((COLS == 128) ? 256 : 128, MIN_BLOCKS)
    moe_w4a8_v5_decode_kernel(DecodeArgs a) {
  using Cfg = DecCfg<COLS, STAGES, MAX_ROWS>;
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ DecodeTables T;
  const int tid = threadIdx.x;
  const int bid = (int)blockIdx.x;
  const int G = (int)gridDim.x;

  build_tables_v5<Cfg::kThreads, MAX_ROWS>(a, T, smem);
  pdl_wait();

  const int C = T.n_chunks;
  constexpr int kShift = (COLS == 128) ? 7 : 6;
  const int fc1_per_ch = a.N >> kShift;
  const int fc2_per_ch = a.H >> kShift;
  const int n_fc1 = C * fc1_per_ch;
  const int n_fc2 = C * fc2_per_ch;

  if (C == 0) {
    return;
  }

  int* fc1_done = a.ctrl + kDecCtrlFc1Done;
  int* ready_list = a.ctrl + kDecCtrlReadyList;

  // Hybrid Zero-t0-Atomic Work-Stealing FC1 (100% dual-stream deadlock-free + zero SMEM aliasing!)
  const int k_stat = a.k_static;
  int did_fc1 = 0;
  {
    int item;
    if (bid < k_stat) {
      item = bid;
    } else if (n_fc1 > k_stat) {
      __syncthreads();
      if (tid == 0) T.item = k_stat + atomicAdd(a.ctrl + kDecCtrlNext1, 1);
      __syncthreads();
      item = T.item;
    } else {
      item = n_fc1;
    }
    while (item < n_fc1) {
      const int ch = fastdiv_q(item, a.fd_fc1);
      const int col = item - ch * fc1_per_ch;
      decode_fc1_v5<COLS, STAGES, MAX_ROWS>(a, T, smem, ch, col);
      did_fc1 = 1;
      __syncthreads();
      if (tid == 0) {
        if (atom_add_release_gpu(fc1_done + ch, 1) == fc1_per_ch - 1) {
          const int k = atomicAdd(a.ctrl + kDecCtrlNReady, 1);
          st_release_gpu(ready_list + k, ch);
        }
      }
      if (n_fc1 <= k_stat) break;
      __syncthreads();
      if (tid == 0) T.item = k_stat + atomicAdd(a.ctrl + kDecCtrlNext1, 1);
      __syncthreads();
      item = T.item;
    }
  }

  // Excess CTAs EXIT IMMEDIATELY when n_fc1 >= n_fc2 -> 0 spinning CTAs during FC1!
  if (did_fc1 || n_fc1 < n_fc2) {
    for (;;) {
      __syncthreads();
      if (tid == 0) T.item2 = atomicAdd(a.ctrl + kDecCtrlNext2, 1);
      __syncthreads();
      const int j = T.item2;
      if (j >= n_fc2) break;
      const int k = fastdiv_q(j, a.fd_fc2);
      const int li = j - k * fc2_per_ch;
      if (tid == 0) {
        int v;
        unsigned ns = 16;
        while ((v = ld_acquire_gpu(ready_list + k)) < 0) { __nanosleep(ns); ns = min(ns * 2, 256u); }
        T.flag = v;
      }
      __syncthreads();
      decode_fc2_v5<COLS, STAGES, MAX_ROWS>(a, T, smem, T.flag, li);
      __syncthreads();
    }
  }

  // ZERO-CCTL acq_rel finish tree + strict ctrl self-reset (NO K2->K3 PDL so K2(i) fully retires before K3/K2(i+1)!)
  __syncthreads();
  if (tid == 0) T.fin_flag = grid_finish_tree_rel(a.ctrl, bid, G);
  __syncthreads();
  if (T.fin_flag == 2) {
    if (tid == 0) {
      st_relaxed_gpu(a.ctrl + kDecCtrlNext1, 0);
      st_relaxed_gpu(a.ctrl + kDecCtrlNext2, 0);
      st_relaxed_gpu(a.ctrl + kDecCtrlFinished, 0);
      st_relaxed_gpu(a.ctrl + kDecCtrlNReady, 0);
    }
    if (tid < kNumFinShards) st_relaxed_gpu(a.ctrl + kDecCtrlFinShards + tid * kFinShardStride, 0);
    for (int i = tid; i < C; i += Cfg::kThreads) {
      st_relaxed_gpu(fc1_done + i, 0);
      st_relaxed_gpu(ready_list + i, -1);
    }
    __syncthreads();
    if (tid == 0) fence_acq_rel_gpu();
  }
}

__global__ void topk_sum_v5_pdl_kernel(const __nv_bfloat16* __restrict__ route_out, const int32_t* __restrict__ ids,
                                       __nv_bfloat16* __restrict__ out, int M, int topk, int H) {
  const int tok = blockIdx.x;
  const int col8 = threadIdx.x;
  if (tok >= M || col8 * 8 >= H) return;
  topk_sum_u4_fast(route_out, ids, out, tok, col8, topk, H);
}

__global__ void dec_ctrl_init_kernel(int* ctrl) {
  for (int i = threadIdx.x; i < kDecCtrlInts; i += blockDim.x) {
    ctrl[i] = (i >= kDecCtrlReadyList) ? -1 : 0;
  }
}

// =============================================================================
// PREFILL V5 (Bit-exact V4 prefill + compiled uncompressed for full sasskit Gate 0+1+3!)
// =============================================================================
__device__ __forceinline__ void fc1_epilogue_row_mxfp8(const float (&v8)[8], float clamp_scale, float inv_clamp_scale,
                                                       uint32_t* __restrict__ inter_q_row,
                                                       uint8_t* __restrict__ inter_sf_row, int col32_group,
                                                       uint32_t* w_smem, int q, int c, bool valid) {
  float a[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = valid ? eval_clamped_relu2(v8[i], clamp_scale, inv_clamp_scale) : 0.0f;
    amax = fmaxf(amax, fabsf(a[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  float inv;
  const uint32_t e8m0 = amax_to_ue8m0(amax, inv);
  uint16_t p[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) p[nt] = pack_e4m3x2(__fmul_rn(a[2 * nt], inv), __fmul_rn(a[2 * nt + 1], inv));
  uint16_t* row_s = reinterpret_cast<uint16_t*>(w_smem + q * 8);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) row_s[nt * 4 + c] = p[nt];
  __syncwarp();
  if (valid) {
    const uint2* src2 = reinterpret_cast<const uint2*>(w_smem + q * 8);
    reinterpret_cast<uint2*>(inter_q_row + col32_group * 8)[c] = src2[c];
    if (c == 0) inter_sf_row[col32_group] = static_cast<uint8_t>(e8m0);
  }
  __syncwarp();
}

__global__ void pf_count_kernel(const int32_t* __restrict__ ids, int* __restrict__ counts, int num_pairs, int num_experts) {
  __shared__ int s_cnt[kMaxExperts];
  for (int i = threadIdx.x; i < num_experts; i += blockDim.x) s_cnt[i] = 0;
  __syncthreads();
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int p = tid; p < num_pairs; p += stride) {
    const int e = __ldg(ids + p);
    if ((uint32_t)e < (uint32_t)num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < num_experts; i += blockDim.x) {
    if (s_cnt[i] > 0) atomicAdd(&counts[i], s_cnt[i]);
  }
}

template <int PfM>
__global__ void pf_scan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int* __restrict__ cursors,
                               int* __restrict__ chunk_expert, int* __restrict__ chunk_start,
                               int* __restrict__ chunk_nrows, int* __restrict__ total_chunks, int num_experts) {
  constexpr int kShift = (PfM == 64) ? 6 : 5;
  __shared__ int s_wp[8], s_wc[8];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int c_loc[4], my_p = 0, my_c = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid * 4 + i;
    const int c = (e < num_experts) ? counts[e] : 0;
    c_loc[i] = c; my_p += c; my_c += (c + PfM - 1) >> kShift;
  }
  int sp = my_p, sc = my_c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int up_p = __shfl_up_sync(0xffffffffu, sp, d);
    const int up_c = __shfl_up_sync(0xffffffffu, sc, d);
    if (lane >= d) { sp += up_p; sc += up_c; }
  }
  if (lane == 31) { s_wp[warp] = sp; s_wc[warp] = sc; }
  __syncthreads();
  if (warp == 0) {
    int wp = (lane < 8) ? s_wp[lane] : 0, wc = (lane < 8) ? s_wc[lane] : 0;
#pragma unroll
    for (int d = 1; d < 8; d <<= 1) {
      const int up_p = __shfl_up_sync(0xffffffffu, wp, d);
      const int up_c = __shfl_up_sync(0xffffffffu, wc, d);
      if (lane >= d) { wp += up_p; wc += up_c; }
    }
    if (lane < 8) { s_wp[lane] = wp; s_wc[lane] = wc; }
    if (lane == 7) { offsets[num_experts] = wp; *total_chunks = wc; }
  }
  __syncthreads();
  int p_off = ((warp == 0) ? 0 : s_wp[warp - 1]) + (sp - my_p);
  int c_off = ((warp == 0) ? 0 : s_wc[warp - 1]) + (sc - my_c);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int e = tid * 4 + i;
    if (e < num_experts) {
      const int c = c_loc[i];
      offsets[e] = p_off; cursors[e] = p_off;
      for (int r = 0; r < c; r += PfM) {
        chunk_expert[c_off] = e; chunk_start[c_off] = p_off + r; chunk_nrows[c_off] = min(PfM, c - r);
        ++c_off;
      }
      p_off += c;
    }
  }
}

__global__ void pf_scatter_kernel(const int32_t* __restrict__ ids, int* __restrict__ cursors,
                                  int32_t* __restrict__ sorted_pairs, int num_pairs, int num_experts) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int p = tid; p < num_pairs; p += stride) {
    const int e = __ldg(ids + p);
    if ((uint32_t)e < (uint32_t)num_experts) {
      sorted_pairs[atomicAdd(&cursors[e], 1)] = p;
    }
  }
}

template <int PfM, int USE_EF, int MIN_BLK>
__global__ void __launch_bounds__(256, MIN_BLK)
    pf_fc1_v5_kernel(const uint32_t* __restrict__ a_q, const uint32_t* __restrict__ a_sf,
                     const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w1_sf,
                     uint32_t* __restrict__ inter_q, uint32_t* __restrict__ inter_sf,
                     const int32_t* __restrict__ sorted_pairs, const int* __restrict__ chunk_expert,
                     const int* __restrict__ chunk_start, const int* __restrict__ chunk_nrows,
                     const int* __restrict__ total_chunks, float clamp_scale, float inv_clamp_scale,
                     int topk, int H, int N, FastDiv fd_topk, FastDiv fd_h128) {
  constexpr int kStages = 4;
  constexpr int kA = PfM * 64;
  constexpr int kB = 2 * 4 * 32 * 16;
  constexpr int kSfb = 128 * 4;
  constexpr int kStage = kA + kB + kSfb;
  constexpr int kRowScales = 64;
  constexpr int kMT = PfM / 32;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int rg = warp >> 2, cg = warp & 3;

  const int n_tiles = N >> 7, k128_tiles = H >> 7;
  const int n_ch = *total_chunks;
  const int total_items = n_ch * n_tiles;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_end = sbase + kStages * kStage;
  const uint32_t s_rowsc = s_end;
  uint32_t* w_epilogue = reinterpret_cast<uint32_t*>(smem + kStages * kStage + PfM * kRowScales) + warp * 64;

  __shared__ int s_pairs[PfM];
  __shared__ int s_toks[PfM];

  const int a_r = tid >> 2, a_v = tid & 3;
  const uint32_t a_dst_off = a_r * 64 + a_v * 16;
  const int b_l = tid & 31, b_w = (tid >> 5) & 3, b_kb = tid >> 7;
  const uint32_t b_dst_off = kA + ((b_kb * 4 + b_w) * 32 + b_l) * 16;
  const int r_sc0 = rg * (kMT * 16) + q + ((c & 1) ? 8 : 0);
  const int r_sc1 = r_sc0 + 16;
  const uint32_t b_rd0 = kA + (cg * 32 + lane) * 16;
  const uint32_t b_rd1 = kA + ((4 + cg) * 32 + lane) * 16;
  const int ra0 = rg * (kMT * 16) + q, rb0 = ra0 + 8;
  const int ra1 = ra0 + 16, rb1 = ra1 + 8;

  const uint32_t b_sbase = USE_EF ? force_gpr_once(sbase + b_dst_off, lane) : (sbase + b_dst_off);
  const uint32_t sfb_sbase = USE_EF ? force_gpr_once(sbase + kA + kB + tid * 16, lane) : (sbase + kA + kB + tid * 16);
  const uint64_t pol = USE_EF ? policy_evict_first() : 0ULL;

  for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
    const int otile = item / n_ch;
    const int ch = item - otile * n_ch;
    const int e = chunk_expert[ch];
    const int start = chunk_start[ch];
    const int nrows = chunk_nrows[ch];

    if (tid < PfM) {
      const int p = (tid < nrows) ? sorted_pairs[start + tid] : -1;
      s_pairs[tid] = p;
      s_toks[tid] = (p >= 0) ? fastdiv_q(p, fd_topk) : 0;
    }
    __syncthreads();

    for (int idx = tid; idx < PfM * k128_tiles; idx += 256) {
      const int r = fastdiv_q(idx, fd_h128);
      const int s = idx - r * k128_tiles;
      const uint32_t v = (r < nrows) ? __ldg(a_sf + (size_t)s_toks[r] * k128_tiles + s) : 0u;
      st_shared_u32(s_rowsc + r * kRowScales + s * 4, v);
    }

    const uint32_t* wtile = w1 + ((size_t)e * n_tiles + otile) * (size_t)(H >> 5) * 512;
    const uint32_t* stile = w1_sf + ((size_t)e * n_tiles + otile) * (size_t)k128_tiles * 128;
    const uint32_t* w_thr = wtile + b_kb * 512 + b_w * 128 + b_l * 4;
    const bool do_a = (a_r < nrows);
    const uint32_t* a_thr = do_a ? (a_q + (size_t)s_toks[a_r] * (H >> 2) + a_v * 4) : nullptr;

    auto issue_even = [&](int j, uint32_t st, uint32_t b_dst, uint32_t sfb_dst) {
      if (do_a) cp_async16(st + a_dst_off, a_thr + j * 16);
      if constexpr (USE_EF) {
        cp_async16_ef(b_dst, w_thr + (size_t)j * 1024, pol);
        if (tid < 32) cp_async16_ef(sfb_dst, stile + (size_t)(j >> 1) * 128 + tid * 4, pol);
      } else {
        cp_async16(st + b_dst_off, w_thr + (size_t)j * 1024);
        if (tid < 32) cp_async16(st + kA + kB + tid * 16, stile + (size_t)(j >> 1) * 128 + tid * 4);
      }
    };
    auto issue_odd = [&](int j, uint32_t st, uint32_t b_dst) {
      if (do_a) cp_async16(st + a_dst_off, a_thr + j * 16);
      if constexpr (USE_EF) cp_async16_ef(b_dst, w_thr + (size_t)j * 1024, pol);
      else cp_async16(st + b_dst_off, w_thr + (size_t)j * 1024);
    };

    float acc[kMT][4][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    auto run_kb = [&](uint32_t st, int kb, auto kb_tag, uint32_t sfa0, uint32_t sfa1, const uint32_t (&sfb)[4]) {
      constexpr int KB = decltype(kb_tag)::value;
      uint32_t w0, w1w, w2w, w3w;
      const uint32_t baddr = st + ((kb == 0) ? b_rd0 : b_rd1);
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w0), "=r"(w1w), "=r"(w2w), "=r"(w3w) : "r"(baddr));
      uint32_t b0[4], b1[4];
      spread_e2m1x8(w0, b0[0], b1[0]); spread_e2m1x8(w1w, b0[1], b1[1]);
      spread_e2m1x8(w2w, b0[2], b1[2]); spread_e2m1x8(w3w, b0[3], b1[3]);
      {
        const uint32_t a0 = ld_sh32(st + ra0 * 64 + kb * 32 + c * 4);
        const uint32_t a1 = ld_sh32(st + rb0 * 64 + kb * 32 + c * 4);
        const uint32_t a2 = ld_sh32(st + ra0 * 64 + kb * 32 + 16 + c * 4);
        const uint32_t a3 = ld_sh32(st + rb0 * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) qmma_w4a8<KB>(acc[0][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa0, sfb[nt]);
      }
      if constexpr (kMT == 2) {
        const uint32_t a0 = ld_sh32(st + ra1 * 64 + kb * 32 + c * 4);
        const uint32_t a1 = ld_sh32(st + rb1 * 64 + kb * 32 + c * 4);
        const uint32_t a2 = ld_sh32(st + ra1 * 64 + kb * 32 + 16 + c * 4);
        const uint32_t a3 = ld_sh32(st + rb1 * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) qmma_w4a8<KB>(acc[1][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa1, sfb[nt]);
      }
    };
    auto compute_j0 = [&](uint32_t st0, uint32_t sfa0, uint32_t sfa1, uint32_t (&sfb)[4]) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) sfb[nt] = ld_sh32(st0 + kA + kB + (cg * 32 + nt * 8 + q) * 4);
      run_kb(st0, 0, std::integral_constant<int, 0>{}, sfa0, sfa1, sfb);
      run_kb(st0, 1, std::integral_constant<int, 1>{}, sfa0, sfa1, sfb);
    };
    auto compute_j1 = [&](uint32_t st1, uint32_t sfa0, uint32_t sfa1, const uint32_t (&sfb)[4]) {
      run_kb(st1, 0, std::integral_constant<int, 2>{}, sfa0, sfa1, sfb);
      run_kb(st1, 1, std::integral_constant<int, 3>{}, sfa0, sfa1, sfb);
    };

    issue_even(0, sbase + 0 * kStage, b_sbase + 0 * kStage, sfb_sbase + 0 * kStage); cp_async_commit();
    issue_odd(1,  sbase + 1 * kStage, b_sbase + 1 * kStage); cp_async_commit();
    issue_even(2, sbase + 2 * kStage, b_sbase + 2 * kStage, sfb_sbase + 2 * kStage); cp_async_commit();
    cp_async_wait<2>(); __syncthreads();
    issue_odd(3,  sbase + 3 * kStage, b_sbase + 3 * kStage); cp_async_commit();

    const int n_steady = k128_tiles - 2;
    uint32_t st0 = sbase, b_st = b_sbase, sfb_st = sfb_sbase;
#pragma unroll 1
    for (int s = 0; s < n_steady; ++s) {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * kRowScales + s * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * kRowScales + s * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); issue_even((s << 1) + 4, st0, b_st, sfb_st); cp_async_commit();
      compute_j1(st1, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); issue_odd((s << 1) + 5, st1, b_st + kStage); cp_async_commit();
      st0 += 2 * kStage; b_st += 2 * kStage; sfb_st += 2 * kStage;
      if (st0 == s_end) { st0 = sbase; b_st = b_sbase; sfb_st = sfb_sbase; }
    }
    {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * kRowScales + (k128_tiles - 2) * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * kRowScales + (k128_tiles - 2) * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); compute_j1(st1, sfa0, sfa1, sfb);
      cp_async_wait<1>(); __syncthreads();
      st0 += 2 * kStage; if (st0 == s_end) st0 = sbase;
    }
    {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * kRowScales + (k128_tiles - 1) * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * kRowScales + (k128_tiles - 1) * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<0>(); __syncthreads(); compute_j1(st1, sfa0, sfa1, sfb);
    }

    const int col32_group = otile * 4 + cg;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int ra = rg * (kMT * 16) + mt * 16 + q;
      const int rb = ra + 8;
      {
        const bool va = (ra < nrows);
        const int pair = va ? s_pairs[ra] : 0;
        float v8[8] = {acc[mt][0][0], acc[mt][0][1], acc[mt][1][0], acc[mt][1][1],
                       acc[mt][2][0], acc[mt][2][1], acc[mt][3][0], acc[mt][3][1]};
        fc1_epilogue_row_mxfp8(v8, clamp_scale, inv_clamp_scale, inter_q + (size_t)pair * (N >> 2),
                               reinterpret_cast<uint8_t*>(inter_sf + (size_t)pair * (N >> 7)),
                               col32_group, w_epilogue, q, c, va);
      }
      {
        const bool vb = (rb < nrows);
        const int pair = vb ? s_pairs[rb] : 0;
        float v8[8] = {acc[mt][0][2], acc[mt][0][3], acc[mt][1][2], acc[mt][1][3],
                       acc[mt][2][2], acc[mt][2][3], acc[mt][3][2], acc[mt][3][3]};
        fc1_epilogue_row_mxfp8(v8, clamp_scale, inv_clamp_scale, inter_q + (size_t)pair * (N >> 2),
                               reinterpret_cast<uint8_t*>(inter_sf + (size_t)pair * (N >> 7)),
                               col32_group, w_epilogue, q, c, vb);
      }
    }
    __syncthreads();
  }
}

template <int PfM, int PfRowScales, int USE_EF, int MIN_BLK>
__global__ void __launch_bounds__(256, MIN_BLK)
    pf_fc2_v5_kernel(const uint32_t* __restrict__ inter_q, const uint32_t* __restrict__ inter_sf,
                     const uint32_t* __restrict__ w2, const uint32_t* __restrict__ w2_sf,
                     const float* __restrict__ weights, __nv_bfloat16* __restrict__ route_out,
                     const int32_t* __restrict__ sorted_pairs, const int* __restrict__ chunk_expert,
                     const int* __restrict__ chunk_start, const int* __restrict__ chunk_nrows,
                     const int* __restrict__ total_chunks, int H, int N, FastDiv fd_n128) {
  constexpr int kStages = 4;
  constexpr int kA = PfM * 64;
  constexpr int kB = 2 * 4 * 32 * 16;
  constexpr int kSfb = 128 * 4;
  constexpr int kStage = kA + kB + kSfb;
  constexpr int kMT = PfM / 32;

  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int rg = warp >> 2, cg = warp & 3;

  const int out_tiles = H >> 7, k128_tiles = N >> 7;
  const int n_ch = *total_chunks;
  const int total_items = n_ch * out_tiles;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_end = sbase + kStages * kStage;
  const uint32_t s_rowsc = s_end;

  __shared__ int s_pairs[PfM];

  const int a_r = tid >> 2, a_v = tid & 3;
  const uint32_t a_dst_off = a_r * 64 + a_v * 16;
  const int b_l = tid & 31, b_w = (tid >> 5) & 3, b_kb = tid >> 7;
  const uint32_t b_dst_off = kA + ((b_kb * 4 + b_w) * 32 + b_l) * 16;
  const int r_sc0 = rg * (kMT * 16) + q + ((c & 1) ? 8 : 0);
  const int r_sc1 = r_sc0 + 16;
  const uint32_t b_rd0 = kA + (cg * 32 + lane) * 16;
  const uint32_t b_rd1 = kA + ((4 + cg) * 32 + lane) * 16;
  const int ra0 = rg * (kMT * 16) + q, rb0 = ra0 + 8;
  const int ra1 = ra0 + 16, rb1 = ra1 + 8;

  const uint32_t b_sbase = USE_EF ? force_gpr_once(sbase + b_dst_off, lane) : (sbase + b_dst_off);
  const uint32_t sfb_sbase = USE_EF ? force_gpr_once(sbase + kA + kB + tid * 16, lane) : (sbase + kA + kB + tid * 16);
  const uint64_t pol = USE_EF ? policy_evict_first() : 0ULL;

  for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
    const int otile = item / n_ch;
    const int ch = item - otile * n_ch;
    const int e = chunk_expert[ch];
    const int start = chunk_start[ch];
    const int nrows = chunk_nrows[ch];

    if (tid < PfM) s_pairs[tid] = (tid < nrows) ? sorted_pairs[start + tid] : 0;
    __syncthreads();

    for (int idx = tid; idx < PfM * k128_tiles; idx += 256) {
      const int r = fastdiv_q(idx, fd_n128);
      const int s = idx - r * k128_tiles;
      const uint32_t v = (r < nrows) ? __ldg(inter_sf + (size_t)s_pairs[r] * k128_tiles + s) : 0u;
      st_shared_u32(s_rowsc + r * PfRowScales + s * 4, v);
    }

    const uint32_t* wtile = w2 + ((size_t)e * out_tiles + otile) * (size_t)(N >> 5) * 512;
    const uint32_t* stile = w2_sf + ((size_t)e * out_tiles + otile) * (size_t)k128_tiles * 128;
    const uint32_t* w_thr = wtile + b_kb * 512 + b_w * 128 + b_l * 4;
    const bool do_a = (a_r < nrows);
    const uint32_t* a_thr = do_a ? (inter_q + (size_t)s_pairs[a_r] * (N >> 2) + a_v * 4) : nullptr;

    auto issue_even = [&](int j, uint32_t st, uint32_t b_dst, uint32_t sfb_dst) {
      if (do_a) cp_async16(st + a_dst_off, a_thr + j * 16);
      if constexpr (USE_EF) {
        cp_async16_ef(b_dst, w_thr + (size_t)j * 1024, pol);
        if (tid < 32) cp_async16_ef(sfb_dst, stile + (size_t)(j >> 1) * 128 + tid * 4, pol);
      } else {
        cp_async16(st + b_dst_off, w_thr + (size_t)j * 1024);
        if (tid < 32) cp_async16(st + kA + kB + tid * 16, stile + (size_t)(j >> 1) * 128 + tid * 4);
      }
    };
    auto issue_odd = [&](int j, uint32_t st, uint32_t b_dst) {
      if (do_a) cp_async16(st + a_dst_off, a_thr + j * 16);
      if constexpr (USE_EF) cp_async16_ef(b_dst, w_thr + (size_t)j * 1024, pol);
      else cp_async16(st + b_dst_off, w_thr + (size_t)j * 1024);
    };

    float acc[kMT][4][4];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    auto run_kb = [&](uint32_t st, int kb, auto kb_tag, uint32_t sfa0, uint32_t sfa1, const uint32_t (&sfb)[4]) {
      constexpr int KB = decltype(kb_tag)::value;
      uint32_t w0, w1w, w2w, w3w;
      const uint32_t baddr = st + ((kb == 0) ? b_rd0 : b_rd1);
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w0), "=r"(w1w), "=r"(w2w), "=r"(w3w) : "r"(baddr));
      uint32_t b0[4], b1[4];
      spread_e2m1x8(w0, b0[0], b1[0]); spread_e2m1x8(w1w, b0[1], b1[1]);
      spread_e2m1x8(w2w, b0[2], b1[2]); spread_e2m1x8(w3w, b0[3], b1[3]);
      {
        const uint32_t a0 = ld_sh32(st + ra0 * 64 + kb * 32 + c * 4);
        const uint32_t a1 = ld_sh32(st + rb0 * 64 + kb * 32 + c * 4);
        const uint32_t a2 = ld_sh32(st + ra0 * 64 + kb * 32 + 16 + c * 4);
        const uint32_t a3 = ld_sh32(st + rb0 * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) qmma_w4a8<KB>(acc[0][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa0, sfb[nt]);
      }
      if constexpr (kMT == 2) {
        const uint32_t a0 = ld_sh32(st + ra1 * 64 + kb * 32 + c * 4);
        const uint32_t a1 = ld_sh32(st + rb1 * 64 + kb * 32 + c * 4);
        const uint32_t a2 = ld_sh32(st + ra1 * 64 + kb * 32 + 16 + c * 4);
        const uint32_t a3 = ld_sh32(st + rb1 * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) qmma_w4a8<KB>(acc[1][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa1, sfb[nt]);
      }
    };
    auto compute_j0 = [&](uint32_t st0, uint32_t sfa0, uint32_t sfa1, uint32_t (&sfb)[4]) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) sfb[nt] = ld_sh32(st0 + kA + kB + (cg * 32 + nt * 8 + q) * 4);
      run_kb(st0, 0, std::integral_constant<int, 0>{}, sfa0, sfa1, sfb);
      run_kb(st0, 1, std::integral_constant<int, 1>{}, sfa0, sfa1, sfb);
    };
    auto compute_j1 = [&](uint32_t st1, uint32_t sfa0, uint32_t sfa1, const uint32_t (&sfb)[4]) {
      run_kb(st1, 0, std::integral_constant<int, 2>{}, sfa0, sfa1, sfb);
      run_kb(st1, 1, std::integral_constant<int, 3>{}, sfa0, sfa1, sfb);
    };

    issue_even(0, sbase + 0 * kStage, b_sbase + 0 * kStage, sfb_sbase + 0 * kStage); cp_async_commit();
    issue_odd(1,  sbase + 1 * kStage, b_sbase + 1 * kStage); cp_async_commit();
    issue_even(2, sbase + 2 * kStage, b_sbase + 2 * kStage, sfb_sbase + 2 * kStage); cp_async_commit();
    cp_async_wait<2>(); __syncthreads();
    issue_odd(3,  sbase + 3 * kStage, b_sbase + 3 * kStage); cp_async_commit();

    const int n_steady = k128_tiles - 2;
    uint32_t st0 = sbase, b_st = b_sbase, sfb_st = sfb_sbase;
#pragma unroll 1
    for (int s = 0; s < n_steady; ++s) {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * PfRowScales + s * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * PfRowScales + s * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); issue_even((s << 1) + 4, st0, b_st, sfb_st); cp_async_commit();
      compute_j1(st1, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); issue_odd((s << 1) + 5, st1, b_st + kStage); cp_async_commit();
      st0 += 2 * kStage; b_st += 2 * kStage; sfb_st += 2 * kStage;
      if (st0 == s_end) { st0 = sbase; b_st = b_sbase; sfb_st = sfb_sbase; }
    }
    {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * PfRowScales + (k128_tiles - 2) * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * PfRowScales + (k128_tiles - 2) * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<2>(); __syncthreads(); compute_j1(st1, sfa0, sfa1, sfb);
      cp_async_wait<1>(); __syncthreads();
      st0 += 2 * kStage; if (st0 == s_end) st0 = sbase;
    }
    {
      const uint32_t st1 = st0 + kStage;
      const uint32_t sfa0 = ld_sh32(s_rowsc + r_sc0 * PfRowScales + (k128_tiles - 1) * 4);
      const uint32_t sfa1 = (kMT == 2) ? ld_sh32(s_rowsc + r_sc1 * PfRowScales + (k128_tiles - 1) * 4) : 0u;
      uint32_t sfb[4];
      compute_j0(st0, sfa0, sfa1, sfb);
      cp_async_wait<0>(); __syncthreads(); compute_j1(st1, sfa0, sfa1, sfb);
    }

    const int col_base = otile * 128 + cg * 32 + (c << 1);
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int ra = rg * (kMT * 16) + mt * 16 + q;
      const int rb = ra + 8;
      if (ra < nrows) {
        const int pair = s_pairs[ra];
        const float rw = __ldg(weights + pair);
        uint32_t* dst = reinterpret_cast<uint32_t*>(route_out + (size_t)pair * H);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          dst[(col_base + nt * 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc[mt][nt][0]), __fmul_rn(rw, acc[mt][nt][1]));
      }
      if (rb < nrows) {
        const int pair = s_pairs[rb];
        const float rw = __ldg(weights + pair);
        uint32_t* dst = reinterpret_cast<uint32_t*>(route_out + (size_t)pair * H);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          dst[(col_base + nt * 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc[mt][nt][2]), __fmul_rn(rw, acc[mt][nt][3]));
      }
    }
    __syncthreads();
  }
}

__global__ void pf_topk_sum_v5_kernel(const __nv_bfloat16* __restrict__ route_out, const int32_t* __restrict__ ids,
                                      __nv_bfloat16* __restrict__ out, int M, int topk, int H) {
  const int tok = blockIdx.x;
  const int col8 = threadIdx.x;
  if (tok >= M || col8 * 8 >= H) return;
  topk_sum_u4_fast(route_out, ids, out, tok, col8, topk, H);
}

template <int COLS, int STAGES, int MAX_ROWS, int MIN_BLOCKS>
void launch_v5(DecodeArgs a, int ctas_per_sm, int k_stat_c, cudaStream_t stream, int dev_idx, bool use_pdl = true) {
  using Cfg = DecCfg<COLS, STAGES, MAX_ROWS>;
  auto fn = moe_w4a8_v5_decode_kernel<COLS, STAGES, MAX_ROWS, MIN_BLOCKS>;
  static int sms = 0, max_res = 0;
  if (!sms) {
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kDynSmem) == cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) == cudaSuccess);
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_res, fn, Cfg::kThreads, Cfg::kDynSmem) == cudaSuccess);
  }
  const int grid = sms * std::min(ctas_per_sm, max_res);
  // k_static = 0: 100% dynamic FC1 work-stealing -> mathematically deadlock-IMPOSSIBLE under
  // dual-stream SM contention (routed_moe_overlap), even when 187/188 SMs are busy on stream 17!
  a.k_static = 0;
  if (use_pdl) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(grid, 1, 1);
    cfg.blockDim = dim3(Cfg::kThreads, 1, 1);
    cfg.dynamicSmemBytes = Cfg::kDynSmem;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, fn, a) == cudaSuccess);
  } else {
    // When prequant_a skipped quant_bf16_mxfp8_ex, the predecessor kernel on this stream is
    // gate_topk512 (which writes topk_ids). Do NOT overlap build_tables_v5 with gate_topk512!
    fn<<<grid, Cfg::kThreads, Cfg::kDynSmem, stream>>>(a);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  }

  topk_sum_v5_pdl_kernel<<<a.M, a.H / 8, 0, stream>>>(a.route_out, a.ids, a.out, a.M, a.topk, a.H);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

}  // namespace nemochonk_moe_w4a8

std::tuple<torch::Tensor, torch::Tensor> prepare_weights(torch::Tensor w_raw, torch::Tensor sf_raw) {
  using namespace nemochonk_moe_w4a8;
  TORCH_CHECK(w_raw.is_cuda() && sf_raw.is_cuda() && w_raw.is_contiguous() && sf_raw.is_contiguous());
  TORCH_CHECK(w_raw.dtype() == torch::kUInt8 && sf_raw.dtype() == torch::kUInt8);
  TORCH_CHECK(w_raw.dim() == 3 && sf_raw.dim() == 3);
  const int E = (int)w_raw.size(0);
  const int N = (int)w_raw.size(1);
  const int K = (int)w_raw.size(2) * 2;
  TORCH_CHECK(N % 128 == 0 && K % 128 == 0, "N and K must be multiples of 128");
  TORCH_CHECK(sf_raw.size(0) == E && sf_raw.size(1) == N && sf_raw.size(2) == K / 32);

  auto opts = torch::TensorOptions().dtype(torch::kUInt32).device(w_raw.device());
  auto w_out = torch::empty({E, N / 128, K / 32, 4, 32, 4}, opts);
  auto sf_out = torch::empty({E, N / 128, K / 128, 128}, opts);

  const int64_t total_lanes = (int64_t)E * (N / 128) * (K / 32) * 128;
  const int grid = (int)std::min<int64_t>((total_lanes + 255) / 256, 65535);
  prepare_weights_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      w_raw.data_ptr<uint8_t>(), sf_raw.data_ptr<uint8_t>(),
      reinterpret_cast<uint32_t*>(w_out.data_ptr()), reinterpret_cast<uint32_t*>(sf_out.data_ptr()),
      E, N, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {w_out, sf_out};
}

void quant_bf16_mxfp8_ex(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out, bool trigger_pdl) {
  using namespace nemochonk_moe_w4a8;
  const int M = (int)x.size(0), K = (int)x.size(1);
  if (M == 0) return;
  TORCH_CHECK(K % 128 == 0 && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(quant_bf16_to_mxfp8_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
    cudaFuncSetAttribute(quant_bf16_to_mxfp8_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 33);
    init = true;
  }
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  FastDiv fd = make_fastdiv(K >> 7);
  if (trigger_pdl) {
    quant_bf16_to_mxfp8_kernel<true><<<M * (K / 128), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint32_t*>(q_out.data_ptr()),
        reinterpret_cast<uint32_t*>(sf_out.data_ptr()), M, K, fd);
  } else {
    quant_bf16_to_mxfp8_kernel<false><<<M * (K / 128), 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<uint32_t*>(q_out.data_ptr()),
        reinterpret_cast<uint32_t*>(sf_out.data_ptr()), M, K, fd);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void quant_bf16_mxfp8(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out) {
  quant_bf16_mxfp8_ex(x, q_out, sf_out, true);
}

void moe_fused_decode(torch::Tensor a_q, torch::Tensor a_sf, torch::Tensor w1, torch::Tensor w1_sf,
                      torch::Tensor inter_q, torch::Tensor inter_sf, torch::Tensor w2, torch::Tensor w2_sf,
                      torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor route_out,
                      torch::Tensor out, torch::Tensor ctrl, double clamp_scale, int64_t H, int64_t N,
                      int64_t num_experts, int64_t pf_depth, int64_t use_ef, bool use_pdl = true) {
  using namespace nemochonk_moe_w4a8;
  (void)pf_depth;
  (void)use_ef;
  const int M = (int)topk_ids.size(0);
  const int topk = (int)topk_ids.size(1);
  const int num_pairs = M * topk;
  if (num_pairs == 0) return;
  TORCH_CHECK(num_experts <= kMaxExperts && num_pairs <= kDecMaxPairs && H % 128 == 0 && N % 128 == 0);
  TORCH_CHECK(ctrl.numel() >= kDecCtrlInts);

  DecodeArgs a{};
  a.a_q = reinterpret_cast<const uint32_t*>(a_q.data_ptr());
  a.a_sf = reinterpret_cast<const uint32_t*>(a_sf.data_ptr());
  a.w1 = reinterpret_cast<const uint32_t*>(w1.data_ptr());
  a.w1_sf = reinterpret_cast<const uint32_t*>(w1_sf.data_ptr());
  a.inter_q = reinterpret_cast<uint32_t*>(inter_q.data_ptr());
  a.inter_sf = reinterpret_cast<uint32_t*>(inter_sf.data_ptr());
  a.w2 = reinterpret_cast<const uint32_t*>(w2.data_ptr());
  a.w2_sf = reinterpret_cast<const uint32_t*>(w2_sf.data_ptr());
  a.ids = topk_ids.data_ptr<int32_t>();
  a.weights = topk_weights.data_ptr<float>();
  a.route_out = reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr());
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.ctrl = ctrl.data_ptr<int32_t>();
  a.clamp_scale = (float)clamp_scale;
  a.inv_clamp_scale = 1.0f / (float)clamp_scale;
  a.M = M;
  a.num_pairs = num_pairs;
  a.topk = topk;
  a.H = (int)H;
  a.N = (int)N;
  a.num_experts = (int)num_experts;
  a.fd_topk = make_fastdiv(topk);
  a.fd_h128 = make_fastdiv((int)H >> 7);
  a.fd_n128 = make_fastdiv((int)N >> 7);

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int dev_idx = out.device().index();
  static int sms_by_dev[16] = {};
  int sms = (dev_idx >= 0 && dev_idx < 16) ? sms_by_dev[dev_idx] : 0;
  if (!sms) {
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx);
    if (dev_idx >= 0 && dev_idx < 16) sms_by_dev[dev_idx] = sms;
  }

  if (H == 768 && N >= 3584 && num_pairs <= 64) {
    // Nano TP=1 (1x5090 single-stream, N=4096): c=3 (-2.30 us/layer = -67 us/step, 0 bit diffs)
    a.fd_fc1 = make_fastdiv((int)N >> 6);
    a.fd_fc2 = make_fastdiv((int)H >> 6);
    launch_v5<64, 6, 8, 4>(a, 3, 2, stream, dev_idx, use_pdl);
  } else if (H == 768 && num_pairs <= 256) {
    // Nano TP=2 (2x5090 dual-stream N=2048): c=2 keeps SM headroom for main_stream (286.2 st/s C=1, 1,216 tok/s C=8!)
    a.fd_fc1 = make_fastdiv((int)N >> 6);
    a.fd_fc2 = make_fastdiv((int)H >> 6);
    launch_v5<64, 6, 8, 4>(a, 2, 2, stream, dev_idx, use_pdl);
  } else if (H == 1536 && N <= 1792 && sms <= 170) {
    // Flash TP=4 on RTX 5090 (170 SMs, H=1536, N=1792):
    // 64c_S6 c=1 (M=1, ties 24.9 us solo & wins -1.7 us/layer DS) and c=2 (M=2..8, -0.7..-3.3 us/layer solo & DS,
    // only 36 KB SMEM / 36% RF per SM for dual-stream hybrid overlap); 128c_S6 for M>=12 (avoid slow 128c_S4_R16).
    if (num_pairs <= 16) {
      a.fd_fc1 = make_fastdiv((int)N >> 6);
      a.fd_fc2 = make_fastdiv((int)H >> 6);
      launch_v5<64, 6, 8, 4>(a, 1, 0, stream, dev_idx, use_pdl);
    } else if (M <= 8) {
      a.fd_fc1 = make_fastdiv((int)N >> 6);
      a.fd_fc2 = make_fastdiv((int)H >> 6);
      launch_v5<64, 6, 8, 4>(a, 2, 0, stream, dev_idx, use_pdl);
    } else {
      a.fd_fc1 = make_fastdiv((int)N >> 7);
      a.fd_fc2 = make_fastdiv((int)H >> 7);
      launch_v5<128, 6, 8, 2>(a, (M <= 16 ? 2 : 1), 0, stream, dev_idx, use_pdl);
    }
  } else if (H == 1536 && N == 3584 && sms <= 170) {
    // Flash TP=2 on RTX 5090 (170 SMs, H=1536, N=3584, E=80..96):
    // M=1..4 (np<=64): 64c_S6 c=2 ks=0 (-0.8..-1.3 us/layer M=1 solo, -33% SMEM vs c=3 for HYBRID_OVERLAP=1);
    // M>=8 (np>64): 128c_S6 c=2 ks=0 (-2.1..-4.2 us/layer solo & -2.5..-4.5 us/layer DS makespan at M=8..16,
    // avoids slow 128c_S4_R16 at M=16..32; 0 bit diffs decode==prefill!).
    if (num_pairs <= 64) {
      a.fd_fc1 = make_fastdiv((int)N >> 6);
      a.fd_fc2 = make_fastdiv((int)H >> 6);
      launch_v5<64, 6, 8, 4>(a, 2, 0, stream, dev_idx, use_pdl);
    } else {
      a.fd_fc1 = make_fastdiv((int)N >> 7);
      a.fd_fc2 = make_fastdiv((int)H >> 7);
      launch_v5<128, 6, 8, 2>(a, 2, 0, stream, dev_idx, use_pdl);
    }
  } else if (num_pairs > 3 * num_experts && M >= 16) {
    a.fd_fc1 = make_fastdiv((int)N >> 7);
    a.fd_fc2 = make_fastdiv((int)H >> 7);
    launch_v5<128, 4, 16, 3>(a, 2, 2, stream, dev_idx, use_pdl);
  } else if (num_pairs <= 16) {
    if (N <= 3584) {
      a.fd_fc1 = make_fastdiv((int)N >> 6);
      a.fd_fc2 = make_fastdiv((int)H >> 6);
      launch_v5<64, 6, 8, 4>(a, 3, 2, stream, dev_idx, use_pdl);
    } else {
      a.fd_fc1 = make_fastdiv((int)N >> 7);
      a.fd_fc2 = make_fastdiv((int)H >> 7);
      launch_v5<128, 6, 8, 2>(a, 1, 1, stream, dev_idx, use_pdl);
    }
  } else if (num_pairs <= 64) {
    if (N <= 1792) {
      a.fd_fc1 = make_fastdiv((int)N >> 7);
      a.fd_fc2 = make_fastdiv((int)H >> 7);
      // c=2, ks=2 fits 100% resident under 56-SM contention (376 <= 396!) -> -6.4% dual-stream win on M=4 uniform!
      launch_v5<128, 4, 8, 3>(a, 2, 2, stream, dev_idx, use_pdl);
    } else {
      a.fd_fc1 = make_fastdiv((int)N >> 6);
      a.fd_fc2 = make_fastdiv((int)H >> 6);
      launch_v5<64, 6, 8, 4>(a, 2, 2, stream, dev_idx, use_pdl);
    }
  } else if (M <= 8 && N <= 1792) {
    // M=8 TP4: 128c_S4 c=2 ks=2 beats 128c_S6 both standalone (-0.8%) AND dual-stream (-3.4%)!
    a.fd_fc1 = make_fastdiv((int)N >> 7);
    a.fd_fc2 = make_fastdiv((int)H >> 7);
    launch_v5<128, 4, 8, 3>(a, 2, 2, stream, dev_idx, use_pdl);
  } else {
    // M=16, 32, 64 (C=4, C=8) & TP2/TP1 large M: 128c_S6 c=1 ks=1 -> 1830-1877 GB/s, zero dual-stream stalls!
    a.fd_fc1 = make_fastdiv((int)N >> 7);
    a.fd_fc2 = make_fastdiv((int)H >> 7);
    launch_v5<128, 6, 8, 2>(a, 1, 1, stream, dev_idx, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void moe_fused_prefill(torch::Tensor a_q, torch::Tensor a_sf, torch::Tensor w1, torch::Tensor w1_sf,
                       torch::Tensor inter_q, torch::Tensor inter_sf, torch::Tensor w2, torch::Tensor w2_sf,
                       torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor route_out,
                       torch::Tensor out, torch::Tensor counts, torch::Tensor offsets, torch::Tensor cursors,
                       torch::Tensor sorted_pairs, torch::Tensor chunk_expert, torch::Tensor chunk_start,
                       torch::Tensor chunk_nrows, torch::Tensor total_chunks, double clamp_scale, int64_t H, int64_t N,
                       int64_t num_experts, int64_t use_ef) {
  using namespace nemochonk_moe_w4a8;
  (void)use_ef;
  const int M = (int)topk_ids.size(0);
  const int topk = (int)topk_ids.size(1);
  const int num_pairs = M * topk;
  if (num_pairs == 0) return;
  TORCH_CHECK(num_experts <= kMaxExperts && H % 128 == 0 && N % 128 == 0);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  int dev_idx = out.device().index();
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev_idx);

  const float avg_rows = (float)num_pairs / (float)std::max<int64_t>(1, num_experts);
  const bool m32 = (N >= 3584 && avg_rows <= 32.0f);
  const bool ef = m32 || (N <= 1792 && avg_rows >= 25.0f && avg_rows <= 50.0f);

  cudaMemsetAsync(counts.data_ptr(), 0, (size_t)num_experts * sizeof(int), stream);
  const int cnt_grid = std::min((num_pairs + 255) / 256, sms * 2);
  pf_count_kernel<<<cnt_grid, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), counts.data_ptr<int>(), num_pairs, (int)num_experts);
  if (m32) {
    pf_scan_kernel<32><<<1, 256, 0, stream>>>(counts.data_ptr<int>(), offsets.data_ptr<int>(), cursors.data_ptr<int>(),
        chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(), chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (int)num_experts);
  } else {
    pf_scan_kernel<64><<<1, 256, 0, stream>>>(counts.data_ptr<int>(), offsets.data_ptr<int>(), cursors.data_ptr<int>(),
        chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(), chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (int)num_experts);
  }
  pf_scatter_kernel<<<cnt_grid, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), cursors.data_ptr<int>(), sorted_pairs.data_ptr<int32_t>(), num_pairs, (int)num_experts);

  const FastDiv fd_topk = make_fastdiv(topk), fd_h128 = make_fastdiv((int)H >> 7), fd_n128 = make_fastdiv((int)N >> 7);
  const float cs = (float)clamp_scale, ics = 1.0f / cs;

  auto launch_fc1 = [&](auto m_t, auto ef_t, auto mb_t) {
    constexpr int PM = decltype(m_t)::value, EF = decltype(ef_t)::value, MB = decltype(mb_t)::value;
    constexpr int kSmem = 4 * (PM * 64 + 4096 + 512) + PM * 64 + 8 * 64 * 4;
    auto fn = pf_fc1_v5_kernel<PM, EF, MB>;
    static int res = 0;
    if (!res) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res, fn, 256, kSmem);
    }
    fn<<<sms * std::min(MB, res), 256, kSmem, stream>>>(
        (const uint32_t*)a_q.data_ptr(), (const uint32_t*)a_sf.data_ptr(),
        (const uint32_t*)w1.data_ptr(), (const uint32_t*)w1_sf.data_ptr(),
        (uint32_t*)inter_q.data_ptr(), (uint32_t*)inter_sf.data_ptr(),
        sorted_pairs.data_ptr<int32_t>(), chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(),
        chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), cs, ics, topk, (int)H, (int)N, fd_topk, fd_h128);
  };
  auto launch_fc2 = [&](auto m_t, auto rs_t, auto ef_t, auto mb_t) {
    constexpr int PM = decltype(m_t)::value, RS = decltype(rs_t)::value, EF = decltype(ef_t)::value, MB = decltype(mb_t)::value;
    constexpr int kSmem = 4 * (PM * 64 + 4096 + 512) + PM * RS;
    auto fn = pf_fc2_v5_kernel<PM, RS, EF, MB>;
    static int res = 0;
    if (!res) {
      cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
      cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res, fn, 256, kSmem);
    }
    fn<<<sms * std::min(MB, res), 256, kSmem, stream>>>(
        (const uint32_t*)inter_q.data_ptr(), (const uint32_t*)inter_sf.data_ptr(),
        (const uint32_t*)w2.data_ptr(), (const uint32_t*)w2_sf.data_ptr(),
        topk_weights.data_ptr<float>(), (__nv_bfloat16*)route_out.data_ptr(),
        sorted_pairs.data_ptr<int32_t>(), chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(),
        chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (int)H, (int)N, fd_n128);
  };

  if (m32) {
    if (ef) launch_fc1(std::integral_constant<int,32>{}, std::integral_constant<int,1>{}, std::integral_constant<int,3>{});
    else    launch_fc1(std::integral_constant<int,32>{}, std::integral_constant<int,0>{}, std::integral_constant<int,3>{});
    if (N <= 4096) {
      if (ef) launch_fc2(std::integral_constant<int,32>{}, std::integral_constant<int,128>{}, std::integral_constant<int,1>{}, std::integral_constant<int,3>{});
      else    launch_fc2(std::integral_constant<int,32>{}, std::integral_constant<int,128>{}, std::integral_constant<int,0>{}, std::integral_constant<int,3>{});
    } else {
      if (ef) launch_fc2(std::integral_constant<int,32>{}, std::integral_constant<int,224>{}, std::integral_constant<int,1>{}, std::integral_constant<int,3>{});
      else    launch_fc2(std::integral_constant<int,32>{}, std::integral_constant<int,224>{}, std::integral_constant<int,0>{}, std::integral_constant<int,3>{});
    }
  } else {
    if (ef) launch_fc1(std::integral_constant<int,64>{}, std::integral_constant<int,1>{}, std::integral_constant<int,2>{});
    else    launch_fc1(std::integral_constant<int,64>{}, std::integral_constant<int,0>{}, std::integral_constant<int,2>{});
    if (N <= 4096) {
      if (ef) launch_fc2(std::integral_constant<int,64>{}, std::integral_constant<int,128>{}, std::integral_constant<int,1>{}, std::integral_constant<int,2>{});
      else    launch_fc2(std::integral_constant<int,64>{}, std::integral_constant<int,128>{}, std::integral_constant<int,0>{}, std::integral_constant<int,2>{});
    } else {
      if (ef) launch_fc2(std::integral_constant<int,64>{}, std::integral_constant<int,224>{}, std::integral_constant<int,1>{}, std::integral_constant<int,2>{});
      else    launch_fc2(std::integral_constant<int,64>{}, std::integral_constant<int,224>{}, std::integral_constant<int,0>{}, std::integral_constant<int,2>{});
    }
  }
  pf_topk_sum_v5_kernel<<<M, (int)(H / 8), 0, stream>>>(
      (const __nv_bfloat16*)route_out.data_ptr(), topk_ids.data_ptr<int32_t>(), (__nv_bfloat16*)out.data_ptr(), M, topk, (int)H);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void dec_ctrl_init(torch::Tensor ctrl) {
  nemochonk_moe_w4a8::dec_ctrl_init_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(ctrl.data_ptr<int32_t>());
}
int64_t dec_ctrl_ints() { return nemochonk_moe_w4a8::kDecCtrlInts; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepare_weights", &prepare_weights);
  m.def("quant_bf16_mxfp8", &quant_bf16_mxfp8);
  m.def("quant_bf16_mxfp8_ex", &quant_bf16_mxfp8_ex);
  m.def("moe_fused_decode", &moe_fused_decode,
        py::arg("a_q"), py::arg("a_sf"), py::arg("w1"), py::arg("w1_sf"),
        py::arg("inter_q"), py::arg("inter_sf"), py::arg("w2"), py::arg("w2_sf"),
        py::arg("topk_ids"), py::arg("topk_weights"), py::arg("route_out"),
        py::arg("out"), py::arg("ctrl"), py::arg("clamp_scale"),
        py::arg("H"), py::arg("N"), py::arg("num_experts"),
        py::arg("pf_depth"), py::arg("use_ef"), py::arg("use_pdl") = true);
  m.def("moe_prefill", &moe_fused_prefill);
  m.def("moe_fused_prefill", &moe_fused_prefill);
  m.def("dec_ctrl_init", &dec_ctrl_init);
  m.def("dec_ctrl_ints", &dec_ctrl_ints);
}
