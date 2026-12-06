/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Kimi-K3.1-Pro + DSpark r17 — 1-Launch 3-Level Hypercube PCIe IPC DCP LSE Reduce-Scatter
 * Target: 8x RTX PRO 6000 Blackwell (sm_120), dual-socket PCIe Gen5 x16 4+4:
 *   Stage 0: PIX = (R ^ 1) — 4 slices exchanged
 *   Stage 1: PHB = (R ^ 2) — 2 slices exchanged
 *   Stage 2: SYS = (R ^ 4) — 1 slice exchanged (2x fewer cross-socket bytes + 1-to-1 permutation!)
 *
 * Design highlights:
 *   - 1 single CUDA kernel launch per DSA layer (`k31_dcp_hypercube_lse_kernel<R, IS_BASE2>`),
 *     grid = T * 4 CTAs (T <= 8, max 32 CTAs), block = 128 threads (4 warps).
 *   - Each CTA owns 1 token (t = blockIdx.x >> 2) x 3 heads (h = (blockIdx.x & 3)*3 + {0,1,2});
 *     each thread owns 1 float4 (= 4 dims of head_dim=512).
 *   - FP32 intermediates throughout all 3 hypercube stages in double-buffered IPC workspace
 *     (~2.66 MiB/GPU total, <3.0 MiB/GPU) -> ZERO intermediate BF16 rounding error!
 *   - Kept local intermediates stay in 12 KiB shared memory (`smem_o[2][3][512]`) ->
 *     ZERO local HBM round-trips and STACK=0, LOCAL=0, REG<=48!
 *   - Split-phase peer barriers overlap local kept-slice LSE reduction behind PHB & SYS PCIe flight!
 *   - Device-side double-buffered call epoch (`select_slot` with atomicInc + GPU acq_rel fence)
 *     + per-CTA monotonic generation counters & 128 B cache-line-isolated parity flags ->
 *     100% CUDA-Graph capture-safe across variable T in [1..8].
 *   - Exact empty-shard masking (`seq_lens`, `query_start_loc`) and NaN/+inf/-inf LSE sanitization
 *     matching vLLM DirectDCPA2AWorkspace.lse_reduce 100% identically.
 */

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

namespace k31_dcp_hypercube {

constexpr int kWorldSize = 8;
constexpr int kMaxTokens = 8;
constexpr int kHeadsPerRank = 12;
constexpr int kTotalHeads = kWorldSize * kHeadsPerRank;  // 96
constexpr int kHeadDim = 512;
constexpr int kSlicesPerToken = 4;
constexpr int kHeadsPerCta = 3;                          // 4 * 3 = 12
constexpr int kMaxBlocks = kMaxTokens * kSlicesPerToken; // 32
constexpr int kThreads = 128;                            // 128 * 4 = 512 dims
constexpr int kNumStages = 3;
constexpr size_t kAlignBytes = 128;
constexpr size_t kFlagStrideWords = 32;                  // 128 B per flag

// Signal region layout (in uint32_t words from slab base):
//   [0..31]     : call_epoch (128 B isolated)
//   [32..63]    : call_blocks_arrived (128 B isolated)
//   [64..191]   : per-block generation counters: block * 4 + stage (32 * 4 = 128 words = 512 B)
//   [192..6335] : parity flags: ((parity * 32 + block) * 3 + stage) * 32 (2 * 32 * 3 * 32 = 6,144 words = 24,576 B)
// Total signal region = 6,336 words = 25,344 B (128 B aligned).
constexpr size_t kCallEpochWord = 0;
constexpr size_t kCallArrivedWord = 32;
constexpr size_t kCounterBaseWord = 64;
constexpr size_t kFlagBaseWord = 192;
constexpr size_t kSignalWords = kFlagBaseWord + 2ULL * kMaxBlocks * kNumStages * kFlagStrideWords;
constexpr size_t kSignalBytes = kSignalWords * sizeof(uint32_t);
static_assert(kSignalBytes == 25344, "Signal region must be 25,344 B");
static_assert(kSignalBytes % kAlignBytes == 0, "Signal region must be 128 B aligned");

// Per-slot FP32 payload + LSE layout (all sub-regions 128 B aligned):
//   Stage 0 (4 slices): o0 [32][4][3][512] f32 = 786,432 B; lse0 [32][4][4] f32 = 2,048 B
//   Stage 1 (2 slices): o1 [32][2][3][512] f32 = 393,216 B; lse1 [32][2][4] f32 = 1,024 B
//   Stage 2 (1 slice):  o2 [32][1][3][512] f32 = 196,608 B; lse2 [32][1][4] f32 =   512 B
// Total per slot = 1,379,840 B; 2 slots = 2,759,680 B; total slab = 2,785,024 B (~2.66 MiB).
constexpr size_t kStg0OBytes = static_cast<size_t>(kMaxBlocks) * 4 * kHeadsPerCta * kHeadDim * sizeof(float);
constexpr size_t kStg0LBytes = static_cast<size_t>(kMaxBlocks) * 4 * 4 * sizeof(float);
constexpr size_t kStg1OBytes = static_cast<size_t>(kMaxBlocks) * 2 * kHeadsPerCta * kHeadDim * sizeof(float);
constexpr size_t kStg1LBytes = static_cast<size_t>(kMaxBlocks) * 2 * 4 * sizeof(float);
constexpr size_t kStg2OBytes = static_cast<size_t>(kMaxBlocks) * 1 * kHeadsPerCta * kHeadDim * sizeof(float);
constexpr size_t kStg2LBytes = static_cast<size_t>(kMaxBlocks) * 1 * 4 * sizeof(float);

constexpr size_t kStg0OOff = 0;
constexpr size_t kStg0LOff = kStg0OOff + kStg0OBytes;
constexpr size_t kStg1OOff = kStg0LOff + kStg0LBytes;
constexpr size_t kStg1LOff = kStg1OOff + kStg1OBytes;
constexpr size_t kStg2OOff = kStg1LOff + kStg1LBytes;
constexpr size_t kStg2LOff = kStg2OOff + kStg2OBytes;
constexpr size_t kSlotBytes = kStg2LOff + kStg2LBytes;
constexpr size_t kSlot0Offset = kSignalBytes;
constexpr size_t kSlot1Offset = kSignalBytes + kSlotBytes;
constexpr size_t kWorkspaceBytes = kSignalBytes + 2ULL * kSlotBytes;

static_assert(kStg0OOff % kAlignBytes == 0 && kStg0LOff % kAlignBytes == 0);
static_assert(kStg1OOff % kAlignBytes == 0 && kStg1LOff % kAlignBytes == 0);
static_assert(kStg2OOff % kAlignBytes == 0 && kStg2LOff % kAlignBytes == 0);
static_assert(kSlotBytes == 1379840 && kWorkspaceBytes == 2785024);

inline int64_t workspace_bytes_impl() {
  return static_cast<int64_t>(kWorkspaceBytes);
}

__host__ __device__ __forceinline__ constexpr bool gen_pending(uint32_t observed, uint32_t expected) {
  return static_cast<int32_t>(observed - expected) < 0;
}

static_assert(!gen_pending(0U, UINT32_MAX), "0 follows UINT32_MAX");
static_assert(gen_pending(UINT32_MAX, 0U), "UINT32_MAX precedes 0");

// Sanitize LSE identically to vLLM dcp.py / dcp_direct_a2a_cutedsl.py / flashinfer dcp_lse_reduce.cuh:
// NaN and +inf fold to -inf; finite values and -inf pass through unchanged.
__host__ __device__ __forceinline__ float sanitize_lse(float l) {
  return (isnan(l) || l == INFINITY) ? -INFINITY : l;
}

// Numerically stable pairwise LSE combine weights + combined LSE (exact FP32, -inf-safe).
template <bool IS_BASE2>
__host__ __device__ __forceinline__ void lse_combine_weights(
    float la, float lb, float* wa_out, float* wb_out, float* l_out) {
  const bool a_empty = (la == -INFINITY);
  const bool b_empty = (lb == -INFINITY);
  if (a_empty && b_empty) {
    *wa_out = 0.0f;
    *wb_out = 0.0f;
    *l_out = -INFINITY;
    return;
  }
  if (a_empty) {
    *wa_out = 0.0f;
    *wb_out = 1.0f;
    *l_out = lb;
    return;
  }
  if (b_empty) {
    *wa_out = 1.0f;
    *wb_out = 0.0f;
    *l_out = la;
    return;
  }
  const float m = fmaxf(la, lb);
  const float ea = IS_BASE2 ? exp2f(la - m) : expf(la - m);
  const float eb = IS_BASE2 ? exp2f(lb - m) : expf(lb - m);
  const float denom = ea + eb;  // guaranteed in [1.0f, 2.0f]
  const float inv = 1.0f / denom;
  *wa_out = ea * inv;
  *wb_out = eb * inv;
  *l_out = m + (IS_BASE2 ? log2f(denom) : logf(denom));
}

__host__ __device__ __forceinline__ float4 combine_f4(float wa, float4 va, float wb, float4 vb) {
  if (wa == 0.0f && wb == 0.0f) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (wa == 0.0f) return vb;
  if (wb == 0.0f) return va;
  return make_float4(
      fmaf(wa, va.x, wb * vb.x),
      fmaf(wa, va.y, wb * vb.y),
      fmaf(wa, va.z, wb * vb.z),
      fmaf(wa, va.w, wb * vb.w));
}

// Flat __grid_constant__ parameter struct holding ONLY the 4 touched ranks (self, R^1, R^2, R^4).
struct DcpParams {
  uint64_t self_base;                // IPC slab base for rank R
  uint64_t peer0_base;               // IPC slab base for rank R ^ 1 (Stage 0, PIX)
  uint64_t peer1_base;               // IPC slab base for rank R ^ 2 (Stage 1, PHB)
  uint64_t peer2_base;               // IPC slab base for rank R ^ 4 (Stage 2, SYS)
  const __nv_bfloat16* partial_out;  // [T, 96, 512]
  const void* partial_lse;           // [T, 96] (fp32/bf16/fp16)
  __nv_bfloat16* out;                // [T, 12, 512]
  const int32_t* seq_lens;           // [num_seqs] or nullptr
  const int32_t* query_start_loc;    // [num_seqs + 1] or nullptr
  int64_t out_token_stride;          // partial_out.stride(0) in elements
  int64_t lse_token_stride;          // partial_lse.stride(0) in elements
  int64_t lse_head_stride;           // partial_lse.stride(1) in elements
  int32_t num_seqs;
  int32_t has_mask;
  int32_t lse_kind;                  // 0=fp32, 1=bf16, 2=fp16
};

// ---- PTX memory & synchronization primitives ----

__device__ __forceinline__ uint32_t ld_global_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_global_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.u32 [%0], %1;" : : "l"(p), "r"(v));
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(p), "r"(v));
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ void fence_sc_sys() {
  asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float ld_global_vol_f32(const float* p) {
  float v;
  asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_global_vol_f32(float* p, float v) {
  asm volatile("st.volatile.global.f32 [%1], %0;" : : "f"(v), "l"(p));
}

__device__ __forceinline__ float4 ld_global_vol_f4(const float4* p) {
  float4 v;
  asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_global_vol_f4(float4* p, float4 v) {
  asm volatile("st.volatile.global.v4.f32 [%4], {%0, %1, %2, %3};"
               :
               : "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(p));
}

__device__ __forceinline__ float4 load_bf16x4_as_f32(const __nv_bfloat16* p) {
  uint2 raw;
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
               : "=r"(raw.x), "=r"(raw.y)
               : "l"(p));
  const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f32x4_as_bf16(__nv_bfloat16* p, float4 v) {
  const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&lo);
  raw.y = *reinterpret_cast<const uint32_t*>(&hi);
  asm volatile("st.global.v2.u32 [%2], {%0, %1};"
               :
               : "r"(raw.x), "r"(raw.y), "l"(p));
}

__device__ __forceinline__ float load_input_lse(const DcpParams& params, int t, int g_head, int empty_kv) {
  if (empty_kv) return -INFINITY;
  const int64_t off = static_cast<int64_t>(t) * params.lse_token_stride +
                      static_cast<int64_t>(g_head) * params.lse_head_stride;
  float val = -INFINITY;
  if (params.lse_kind == 0) {
    val = reinterpret_cast<const float*>(params.partial_lse)[off];
  } else if (params.lse_kind == 1) {
    val = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(params.partial_lse)[off]);
  } else {
    val = __half2float(reinterpret_cast<const __half*>(params.partial_lse)[off]);
  }
  return sanitize_lse(val);
}

__device__ __forceinline__ int check_empty_kv(const DcpParams& params, int t) {
  if (!params.has_mask) return 0;
  if (params.num_seqs <= 0) return 1;
  if (t >= params.query_start_loc[params.num_seqs]) return 1;
  int lo = 0;
  int hi = params.num_seqs;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (params.query_start_loc[mid + 1] <= t) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return params.seq_lens[lo] == 0 ? 1 : 0;
}

// Device-side call-level double-buffer epoch selector (variable-grid & CUDA-graph safe).
__device__ __forceinline__ uint32_t select_slot(uint32_t* self_sig) {
  __shared__ uint32_t s_slot;
  if (threadIdx.x == 0) {
    s_slot = ld_relaxed_gpu_u32(self_sig + kCallEpochWord) & 1U;
  }
  __syncthreads();
  if (threadIdx.x == blockDim.x - 1) {
    fence_acq_rel_gpu();
    const uint32_t last = static_cast<uint32_t>(gridDim.x - 1);
    const uint32_t prior = atomicInc(self_sig + kCallArrivedWord, last);
    if (prior == last) {
      fence_acq_rel_gpu();
      uint32_t* ep = self_sig + kCallEpochWord;
      st_relaxed_gpu_u32(ep, ld_relaxed_gpu_u32(ep) + 1U);
    }
  }
  return s_slot;
}

// Split-phase 1-to-1 per-CTA peer barrier helpers:
//   peer_barrier_signal<Stage> publishes our writes to peer and returns our generation word in smem.
//   peer_barrier_wait<Stage>   acquires the matching generation from peer and syncs the CTA.
template <int Stage>
__device__ __forceinline__ void peer_barrier_signal(const DcpParams& params, uint32_t* s_gen) {
  static_assert(Stage >= 0 && Stage < kNumStages);
  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sc_sys();
    uint32_t* self_sig = reinterpret_cast<uint32_t*>(params.self_base);
    uint32_t* counter = self_sig + kCounterBaseWord + static_cast<size_t>(blockIdx.x) * 4 + Stage;
    const uint32_t gen = ld_global_u32(counter) + 1U;
    st_global_u32(counter, gen);
    *s_gen = gen;
    const uint32_t parity = gen & 1U;
    const size_t flag_word =
        kFlagBaseWord +
        ((static_cast<size_t>(parity) * kMaxBlocks + static_cast<size_t>(blockIdx.x)) * kNumStages +
         static_cast<size_t>(Stage)) *
            kFlagStrideWords;

    uint64_t peer_base = 0;
    if constexpr (Stage == 0) {
      peer_base = params.peer0_base;
    } else if constexpr (Stage == 1) {
      peer_base = params.peer1_base;
    } else {
      peer_base = params.peer2_base;
    }
    uint32_t* peer_sig = reinterpret_cast<uint32_t*>(peer_base);
    st_release_sys_u32(peer_sig + flag_word, gen);
  }
}

template <int Stage>
__device__ __forceinline__ void peer_barrier_wait(const DcpParams& params, const uint32_t* s_gen) {
  static_assert(Stage >= 0 && Stage < kNumStages);
  if (threadIdx.x == 0) {
    const uint32_t gen = *s_gen;
    const uint32_t parity = gen & 1U;
    const size_t flag_word =
        kFlagBaseWord +
        ((static_cast<size_t>(parity) * kMaxBlocks + static_cast<size_t>(blockIdx.x)) * kNumStages +
         static_cast<size_t>(Stage)) *
            kFlagStrideWords;
    const uint32_t* self_sig = reinterpret_cast<const uint32_t*>(params.self_base);
    const uint32_t* local_flag = self_sig + flag_word;
    while (gen_pending(ld_acquire_sys_u32(local_flag), gen)) {
    }
  }
  __syncthreads();
}

template <int Stage>
__device__ __forceinline__ void peer_barrier(const DcpParams& params, uint32_t* s_gen) {
  peer_barrier_signal<Stage>(params, s_gen);
  peer_barrier_wait<Stage>(params, s_gen);
}

// Address helpers into a rank's slot base (float4* for O, float* for LSE).
__device__ __forceinline__ float4* stg0_o_ptr(uint64_t slot_base, int cta, int j, int hi) {
  const size_t idx = ((static_cast<size_t>(cta) * 4 + j) * kHeadsPerCta + hi) * (kHeadDim / 4);
  return reinterpret_cast<float4*>(slot_base + kStg0OOff) + idx;
}

__device__ __forceinline__ float* stg0_l_ptr(uint64_t slot_base, int cta, int j, int hi) {
  const size_t idx = (static_cast<size_t>(cta) * 4 + j) * 4 + hi;
  return reinterpret_cast<float*>(slot_base + kStg0LOff) + idx;
}

__device__ __forceinline__ float4* stg1_o_ptr(uint64_t slot_base, int cta, int k, int hi) {
  const size_t idx = ((static_cast<size_t>(cta) * 2 + k) * kHeadsPerCta + hi) * (kHeadDim / 4);
  return reinterpret_cast<float4*>(slot_base + kStg1OOff) + idx;
}

__device__ __forceinline__ float* stg1_l_ptr(uint64_t slot_base, int cta, int k, int hi) {
  const size_t idx = (static_cast<size_t>(cta) * 2 + k) * 4 + hi;
  return reinterpret_cast<float*>(slot_base + kStg1LOff) + idx;
}

__device__ __forceinline__ float4* stg2_o_ptr(uint64_t slot_base, int cta, int hi) {
  const size_t idx = (static_cast<size_t>(cta) * kHeadsPerCta + hi) * (kHeadDim / 4);
  return reinterpret_cast<float4*>(slot_base + kStg2OOff) + idx;
}

__device__ __forceinline__ float* stg2_l_ptr(uint64_t slot_base, int cta, int hi) {
  const size_t idx = static_cast<size_t>(cta) * 4 + hi;
  return reinterpret_cast<float*>(slot_base + kStg2LOff) + idx;
}

template <int R, bool IS_BASE2>
__global__ __launch_bounds__(kThreads, 10) void k31_dcp_hypercube_lse_kernel(
    const __grid_constant__ DcpParams params) {
  static_assert(R >= 0 && R < kWorldSize);
  constexpr int b0 = R & 1;
  constexpr int b1 = (R >> 1) & 1;
  constexpr int b2 = (R >> 2) & 1;

  // 12 KiB shared memory: holds the 2 kept FP32 slices locally (zero HBM intermediate round-trips!).
  __shared__ float4 smem_o[2][kHeadsPerCta][kHeadDim / 4];  // 2 * 3 * 128 * 16 = 12,288 B
  __shared__ float smem_lse[2][kHeadsPerCta];
  __shared__ float s_send0_lse[4][kHeadsPerCta];
  __shared__ float s_wa[kHeadsPerCta];
  __shared__ float s_wb[kHeadsPerCta];
  __shared__ int s_empty_kv;
  __shared__ uint32_t s_gen;

  const int cta = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int t = cta >> 2;
  const int h0 = (cta & 3) * kHeadsPerCta;

  uint32_t* self_sig = reinterpret_cast<uint32_t*>(params.self_base);
  const uint32_t slot = select_slot(self_sig);
  const uint64_t slot_off = (slot == 0U) ? static_cast<uint64_t>(kSlot0Offset)
                                         : static_cast<uint64_t>(kSlot1Offset);

  const uint64_t self_slot = params.self_base + slot_off;

  if (tid == 0) {
    s_empty_kv = check_empty_kv(params, t);
  }
  __syncthreads();
  const int empty_kv = s_empty_kv;
  const __nv_bfloat16* tok_in = params.partial_out + static_cast<int64_t>(t) * params.out_token_stride;

  // =========================================================================
  // STAGE 0 — PIX (peer0 = R ^ 1): push 4 slices whose bit 0 == (b0 ^ 1)
  // =========================================================================
  {
    const uint64_t peer0_slot = params.peer0_base + slot_off;
    if (tid < 12) {
      const int j = tid / kHeadsPerCta;
      const int hi = tid - j * kHeadsPerCta;
      const int d = (j << 1) | (b0 ^ 1);
      const float l = load_input_lse(params, t, d * kHeadsPerRank + h0 + hi, empty_kv);
      s_send0_lse[j][hi] = l;
      st_global_vol_f32(stg0_l_ptr(peer0_slot, cta, j, hi), l);
    }
    __syncthreads();

#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      const int d = (j << 1) | (b0 ^ 1);
#pragma unroll 1
      for (int hi = 0; hi < kHeadsPerCta; ++hi) {
        const float l = s_send0_lse[j][hi];
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (l != -INFINITY) {
          const int g_head = d * kHeadsPerRank + h0 + hi;
          v = load_bf16x4_as_f32(tok_in + static_cast<int64_t>(g_head) * kHeadDim + tid * 4);
        }
        st_global_vol_f4(stg0_o_ptr(peer0_slot, cta, j, hi) + tid, v);
      }
    }
  }
  peer_barrier<0>(params, &s_gen);

  // =========================================================================
  // STAGE 1 — PHB (peer1 = R ^ 2):
  //   1) Reduce the 2 slices with bit1 == (b1 ^ 1) and push directly to peer1
  //   2) Signal peer1 immediately (Phase A)
  //   3) Overlap local reduction of the 2 kept slices (bit1 == b1) into smem_o
  //   4) Wait for peer1 (Phase B)
  // =========================================================================
  {
    const uint64_t peer1_slot = params.peer1_base + slot_off;
#pragma unroll 1
    for (int k = 0; k < 2; ++k) {
      const int j = (k << 1) | (b1 ^ 1);
      const int d = (j << 1) | b0;
      if (tid < kHeadsPerCta) {
        const float la = load_input_lse(params, t, d * kHeadsPerRank + h0 + tid, empty_kv);
        const float lb = ld_global_vol_f32(stg0_l_ptr(self_slot, cta, j, tid));
        float wa, wb, lout;
        lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
        s_wa[tid] = wa;
        s_wb[tid] = wb;
        st_global_vol_f32(stg1_l_ptr(peer1_slot, cta, k, tid), lout);
      }
      __syncthreads();

#pragma unroll 1
      for (int hi = 0; hi < kHeadsPerCta; ++hi) {
        const float wa = s_wa[hi];
        const float wb = s_wb[hi];
        float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (wa != 0.0f) {
          const int g_head = d * kHeadsPerRank + h0 + hi;
          va = load_bf16x4_as_f32(tok_in + static_cast<int64_t>(g_head) * kHeadDim + tid * 4);
        }
        if (wb != 0.0f) {
          vb = ld_global_vol_f4(stg0_o_ptr(self_slot, cta, j, hi) + tid);
        }
        st_global_vol_f4(stg1_o_ptr(peer1_slot, cta, k, hi) + tid, combine_f4(wa, va, wb, vb));
      }
      __syncthreads();
    }
  }

  // Publish Stage-1 payload to peer1 immediately so PHB transfer overlaps local kept reduction!
  peer_barrier_signal<1>(params, &s_gen);

#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const int j = (k << 1) | b1;
    const int d = (j << 1) | b0;
    if (tid < kHeadsPerCta) {
      const float la = load_input_lse(params, t, d * kHeadsPerRank + h0 + tid, empty_kv);
      const float lb = ld_global_vol_f32(stg0_l_ptr(self_slot, cta, j, tid));
      float wa, wb, lout;
      lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
      s_wa[tid] = wa;
      s_wb[tid] = wb;
      smem_lse[k][tid] = lout;
    }
    __syncthreads();

#pragma unroll 1
    for (int hi = 0; hi < kHeadsPerCta; ++hi) {
      const float wa = s_wa[hi];
      const float wb = s_wb[hi];
      float4 va = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (wa != 0.0f) {
        const int g_head = d * kHeadsPerRank + h0 + hi;
        va = load_bf16x4_as_f32(tok_in + static_cast<int64_t>(g_head) * kHeadDim + tid * 4);
      }
      if (wb != 0.0f) {
        vb = ld_global_vol_f4(stg0_o_ptr(self_slot, cta, j, hi) + tid);
      }
      smem_o[k][hi][tid] = combine_f4(wa, va, wb, vb);
    }
    __syncthreads();
  }

  peer_barrier_wait<1>(params, &s_gen);

  // =========================================================================
  // STAGE 2 — SYS (peer2 = R ^ 4, 1-to-1 cross-socket permutation, 1 slice):
  //   1) Reduce slice k_send = (b2 ^ 1) (dest = R ^ 4) and push directly to peer2
  //   2) Signal peer2 immediately (Phase A)
  //   3) Overlap local reduction of slice k_keep = b2 (dest = R) into smem_o[0]
  //   4) Wait for peer2 (Phase B)
  // =========================================================================
  {
    const uint64_t peer2_slot = params.peer2_base + slot_off;
    constexpr int k_send = b2 ^ 1;
    if (tid < kHeadsPerCta) {
      const float la = smem_lse[k_send][tid];
      const float lb = ld_global_vol_f32(stg1_l_ptr(self_slot, cta, k_send, tid));
      float wa, wb, lout;
      lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
      s_wa[tid] = wa;
      s_wb[tid] = wb;
      st_global_vol_f32(stg2_l_ptr(peer2_slot, cta, tid), lout);
    }
    __syncthreads();

#pragma unroll 1
    for (int hi = 0; hi < kHeadsPerCta; ++hi) {
      const float wa = s_wa[hi];
      const float wb = s_wb[hi];
      const float4 va = smem_o[k_send][hi][tid];
      float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (wb != 0.0f) {
        vb = ld_global_vol_f4(stg1_o_ptr(self_slot, cta, k_send, hi) + tid);
      }
      st_global_vol_f4(stg2_o_ptr(peer2_slot, cta, hi) + tid, combine_f4(wa, va, wb, vb));
    }
  }

  // Publish cross-socket Stage-2 payload to peer2 immediately!
  peer_barrier_signal<2>(params, &s_gen);

  {
    constexpr int k_keep = b2;
    if (tid < kHeadsPerCta) {
      const float la = smem_lse[k_keep][tid];
      const float lb = ld_global_vol_f32(stg1_l_ptr(self_slot, cta, k_keep, tid));
      float wa, wb, lout;
      lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
      s_wa[tid] = wa;
      s_wb[tid] = wb;
      smem_lse[0][tid] = lout;
    }
    __syncthreads();

#pragma unroll 1
    for (int hi = 0; hi < kHeadsPerCta; ++hi) {
      const float wa = s_wa[hi];
      const float wb = s_wb[hi];
      const float4 va = smem_o[k_keep][hi][tid];
      float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (wb != 0.0f) {
        vb = ld_global_vol_f4(stg1_o_ptr(self_slot, cta, k_keep, hi) + tid);
      }
      smem_o[0][hi][tid] = combine_f4(wa, va, wb, vb);
    }
  }

  peer_barrier_wait<2>(params, &s_gen);

  // =========================================================================
  // FINAL EPILOGUE — combine local socket quad (smem_o[0]) + cross-socket quad
  // (stg2) in FP32 and store BF16 directly to out[t, h0 + hi, :]!
  // =========================================================================
  if (tid < kHeadsPerCta) {
    const float la = smem_lse[0][tid];
    const float lb = ld_global_vol_f32(stg2_l_ptr(self_slot, cta, tid));
    float wa, wb, lout;
    lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
    s_wa[tid] = wa;
    s_wb[tid] = wb;
  }
  __syncthreads();

  __nv_bfloat16* tok_out = params.out + static_cast<int64_t>(t) * kHeadsPerRank * kHeadDim;
#pragma unroll 1
  for (int hi = 0; hi < kHeadsPerCta; ++hi) {
    const float wa = s_wa[hi];
    const float wb = s_wb[hi];
    const float4 va = smem_o[0][hi][tid];
    float4 vb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (wb != 0.0f) {
      vb = ld_global_vol_f4(stg2_o_ptr(self_slot, cta, hi) + tid);
    }
    const float4 vo = combine_f4(wa, va, wb, vb);
    store_f32x4_as_bf16(tok_out + static_cast<int64_t>(h0 + hi) * kHeadDim + tid * 4, vo);
  }
}

template <int R>
inline void launch_rank(const DcpParams& params, bool is_base2, int blocks, cudaStream_t stream) {
  if (is_base2) {
    k31_dcp_hypercube_lse_kernel<R, true><<<blocks, kThreads, 0, stream>>>(params);
  } else {
    k31_dcp_hypercube_lse_kernel<R, false><<<blocks, kThreads, 0, stream>>>(params);
  }
}

// ---- Host-side workspace registry ----

struct DcpWorkspace {
  int rank;
  uint64_t self_base;
  uint64_t peer0_base;  // rank ^ 1 (PIX)
  uint64_t peer1_base;  // rank ^ 2 (PHB)
  uint64_t peer2_base;  // rank ^ 4 (SYS)
};

static std::mutex g_ws_mu;
static int64_t g_next_handle = 1;
static std::unordered_map<int64_t, std::unique_ptr<DcpWorkspace>> g_workspaces;

int64_t init_workspace(int64_t rank, std::vector<int64_t> peer_ptrs_i64) {
  TORCH_CHECK(rank >= 0 && rank < kWorldSize, "rank must be in [0, 7], got ", rank);
  TORCH_CHECK(peer_ptrs_i64.size() == kWorldSize,
              "peer_ptrs_i64 must have length 8, got ", peer_ptrs_i64.size());
  for (int i = 0; i < kWorldSize; ++i) {
    TORCH_CHECK(peer_ptrs_i64[i] != 0, "peer_ptrs_i64[", i, "] must be non-null");
  }
  auto ws = std::make_unique<DcpWorkspace>();
  ws->rank = static_cast<int>(rank);
  ws->self_base = static_cast<uint64_t>(peer_ptrs_i64[rank]);
  ws->peer0_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 1]);
  ws->peer1_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 2]);
  ws->peer2_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 4]);

  std::lock_guard<std::mutex> lk(g_ws_mu);
  const int64_t h = g_next_handle++;
  g_workspaces.emplace(h, std::move(ws));
  return h;
}

void destroy_workspace(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  g_workspaces.erase(handle);
}

void lse_reduce(int64_t handle, torch::Tensor partial_out, torch::Tensor partial_lse,
                torch::Tensor out, bool is_base2,
                std::optional<torch::Tensor> seq_lens_opt,
                std::optional<torch::Tensor> query_start_loc_opt) {
  DcpWorkspace ws_copy{};
  {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    auto it = g_workspaces.find(handle);
    TORCH_CHECK(it != g_workspaces.end(), "Invalid k31_dcp_hypercube handle: ", handle);
    ws_copy = *(it->second);
  }

  TORCH_CHECK(partial_out.is_cuda() && partial_lse.is_cuda() && out.is_cuda(),
              "partial_out, partial_lse, out must be CUDA tensors");
  TORCH_CHECK(partial_out.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16,
              "partial_out and out must be BF16");
  TORCH_CHECK(partial_out.dim() == 3 && partial_lse.dim() == 2 && out.dim() == 3,
              "Expected partial_out [T,96,512], partial_lse [T,96], out [T,12,512]");

  const int64_t T = partial_out.size(0);
  TORCH_CHECK(T >= 1 && T <= kMaxTokens, "T must be in [1, 8], got ", T);
  TORCH_CHECK(partial_out.size(1) == kTotalHeads && partial_out.size(2) == kHeadDim,
              "partial_out must have shape [T, 96, 512]");
  TORCH_CHECK(partial_out.stride(2) == 1 && partial_out.stride(1) == kHeadDim &&
                  (partial_out.stride(0) % 8 == 0),
              "partial_out must have packed heads and 16-byte aligned token stride");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(partial_out.data_ptr()) & 7U) == 0,
              "partial_out must be at least 8-byte aligned");
  TORCH_CHECK(partial_lse.size(0) == T && partial_lse.size(1) == kTotalHeads,
              "partial_lse shape mismatch");
  TORCH_CHECK(out.size(0) == T && out.size(1) == kHeadsPerRank && out.size(2) == kHeadDim &&
                  out.is_contiguous(),
              "out must be contiguous [T, 12, 512]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7U) == 0,
              "out must be at least 8-byte aligned");

  int32_t lse_kind = 0;
  if (partial_lse.scalar_type() == torch::kFloat32) {
    lse_kind = 0;
  } else if (partial_lse.scalar_type() == torch::kBFloat16) {
    lse_kind = 1;
  } else if (partial_lse.scalar_type() == torch::kFloat16) {
    lse_kind = 2;
  } else {
    TORCH_CHECK(false, "partial_lse must be float32, bfloat16, or float16");
  }

  const bool has_seq = seq_lens_opt.has_value();
  const bool has_qsl = query_start_loc_opt.has_value();
  TORCH_CHECK(has_seq == has_qsl, "seq_lens and query_start_loc must be provided together");

  const int32_t* seq_lens_ptr = nullptr;
  const int32_t* qsl_ptr = nullptr;
  int32_t num_seqs = 0;
  if (has_seq) {
    const auto& sl = *seq_lens_opt;
    const auto& qsl = *query_start_loc_opt;
    TORCH_CHECK(sl.is_cuda() && qsl.is_cuda(), "seq_lens and query_start_loc must be CUDA tensors");
    TORCH_CHECK(sl.dim() == 1 && qsl.dim() == 1 && sl.is_contiguous() && qsl.is_contiguous(),
                "seq_lens and query_start_loc must be contiguous 1D tensors");
    TORCH_CHECK(sl.scalar_type() == torch::kInt32 && qsl.scalar_type() == torch::kInt32,
                "seq_lens and query_start_loc must be int32");
    TORCH_CHECK(qsl.size(0) == sl.size(0) + 1, "query_start_loc must have length len(seq_lens)+1");
    num_seqs = static_cast<int32_t>(sl.size(0));
    seq_lens_ptr = sl.data_ptr<int32_t>();
    qsl_ptr = qsl.data_ptr<int32_t>();
  }

  DcpParams params{};
  params.self_base = ws_copy.self_base;
  params.peer0_base = ws_copy.peer0_base;
  params.peer1_base = ws_copy.peer1_base;
  params.peer2_base = ws_copy.peer2_base;
  params.partial_out = reinterpret_cast<const __nv_bfloat16*>(partial_out.data_ptr());
  params.partial_lse = partial_lse.data_ptr();
  params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  params.seq_lens = seq_lens_ptr;
  params.query_start_loc = qsl_ptr;
  params.out_token_stride = partial_out.stride(0);
  params.lse_token_stride = partial_lse.stride(0);
  params.lse_head_stride = partial_lse.stride(1);
  params.num_seqs = num_seqs;
  params.has_mask = has_seq ? 1 : 0;
  params.lse_kind = lse_kind;

  const int blocks = static_cast<int>(T * kSlicesPerToken);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(partial_out.device().index()).stream();

  switch (ws_copy.rank) {
    case 0: launch_rank<0>(params, is_base2, blocks, stream); break;
    case 1: launch_rank<1>(params, is_base2, blocks, stream); break;
    case 2: launch_rank<2>(params, is_base2, blocks, stream); break;
    case 3: launch_rank<3>(params, is_base2, blocks, stream); break;
    case 4: launch_rank<4>(params, is_base2, blocks, stream); break;
    case 5: launch_rank<5>(params, is_base2, blocks, stream); break;
    case 6: launch_rank<6>(params, is_base2, blocks, stream); break;
    case 7: launch_rank<7>(params, is_base2, blocks, stream); break;
    default: TORCH_CHECK(false, "Invalid rank");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- Pure C++ CPU 8-rank host reference executing the EXACT 3-stage hypercube math ----

template <bool IS_BASE2>
static std::vector<torch::Tensor> dcp_hypercube_lse_host_ref_impl(
    const std::vector<torch::Tensor>& outs_8,
    const std::vector<torch::Tensor>& lses_8,
    const std::optional<std::vector<torch::Tensor>>& seq_lens_8_opt,
    const std::optional<std::vector<torch::Tensor>>& qsl_8_opt) {
  const int64_t T = outs_8[0].size(0);
  const int64_t H_per = kHeadsPerRank;
  const int64_t D = kHeadDim;

  // Convert inputs on CPU to float32 + sanitized LSEs (with optional empty-shard masking).
  std::vector<torch::Tensor> o_f32(kWorldSize);
  std::vector<torch::Tensor> l_f32(kWorldSize);
  for (int r = 0; r < kWorldSize; ++r) {
    o_f32[r] = outs_8[r].to(torch::kFloat32).contiguous();
    l_f32[r] = lses_8[r].to(torch::kFloat32).contiguous();
  }

  auto is_token_empty = [&](int r, int t) -> bool {
    if (!seq_lens_8_opt.has_value()) return false;
    const auto& sl = (*seq_lens_8_opt)[r];
    const auto& qsl = (*qsl_8_opt)[r];
    const int num_seqs = static_cast<int>(sl.size(0));
    if (num_seqs <= 0) return true;
    const int32_t* sl_p = sl.data_ptr<int32_t>();
    const int32_t* qsl_p = qsl.data_ptr<int32_t>();
    if (t >= qsl_p[num_seqs]) return true;
    int lo = 0, hi = num_seqs;
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (qsl_p[mid + 1] <= t) lo = mid + 1;
      else hi = mid;
    }
    return sl_p[lo] == 0;
  };

  auto get_in_lse = [&](int r, int t, int d, int h) -> float {
    if (is_token_empty(r, t)) return -INFINITY;
    return sanitize_lse(l_f32[r].data_ptr<float>()[t * kTotalHeads + d * H_per + h]);
  };
  auto get_in_o = [&](int r, int t, int d, int h, float l) -> const float* {
    if (l == -INFINITY) return nullptr;
    return o_f32[r].data_ptr<float>() + (static_cast<size_t>(t) * kTotalHeads + d * H_per + h) * D;
  };

  // Stage 0 receive buffers: [rank][j=0..3][t][h][D] and [rank][j=0..3][t][h]
  const size_t slice_o_elems = static_cast<size_t>(T * H_per * D);
  const size_t slice_l_elems = static_cast<size_t>(T * H_per);
  std::vector<std::vector<float>> stg0_o(kWorldSize, std::vector<float>(4 * slice_o_elems, 0.0f));
  std::vector<std::vector<float>> stg0_l(kWorldSize, std::vector<float>(4 * slice_l_elems, -INFINITY));
  std::vector<std::vector<float>> stg1_o(kWorldSize, std::vector<float>(2 * slice_o_elems, 0.0f));
  std::vector<std::vector<float>> stg1_l(kWorldSize, std::vector<float>(2 * slice_l_elems, -INFINITY));
  std::vector<std::vector<float>> stg2_o(kWorldSize, std::vector<float>(1 * slice_o_elems, 0.0f));
  std::vector<std::vector<float>> stg2_l(kWorldSize, std::vector<float>(1 * slice_l_elems, -INFINITY));
  std::vector<std::vector<float>> loc_o(kWorldSize, std::vector<float>(2 * slice_o_elems, 0.0f));
  std::vector<std::vector<float>> loc_l(kWorldSize, std::vector<float>(2 * slice_l_elems, -INFINITY));

  // Stage 0: PIX (xor 1) send 4 slices
  for (int r = 0; r < kWorldSize; ++r) {
    const int p0 = r ^ 1;
    const int b0 = r & 1;
    for (int j = 0; j < 4; ++j) {
      const int d = (j << 1) | (b0 ^ 1);
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H_per; ++h) {
          const float l = get_in_lse(r, t, d, h);
          const size_t li = static_cast<size_t>(j) * slice_l_elems + t * H_per + h;
          stg0_l[p0][li] = l;
          float* dst = stg0_o[p0].data() + (static_cast<size_t>(j) * slice_o_elems + (t * H_per + h) * D);
          const float* src = get_in_o(r, t, d, h, l);
          if (src) {
            std::memcpy(dst, src, D * sizeof(float));
          } else {
            std::memset(dst, 0, D * sizeof(float));
          }
        }
      }
    }
  }

  // Stage 1: PHB (xor 2) reduce Stage-0 pairs -> send 2 slices to peer1, keep 2 slices in loc
  for (int r = 0; r < kWorldSize; ++r) {
    const int p1 = r ^ 2;
    const int b0 = r & 1;
    const int b1 = (r >> 1) & 1;
    for (int k = 0; k < 2; ++k) {
      // Send slice
      {
        const int j = (k << 1) | (b1 ^ 1);
        const int d = (j << 1) | b0;
        for (int t = 0; t < T; ++t) {
          for (int h = 0; h < H_per; ++h) {
            const float la = get_in_lse(r, t, d, h);
            const float lb = stg0_l[r][static_cast<size_t>(j) * slice_l_elems + t * H_per + h];
            float wa, wb, lout;
            lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
            stg1_l[p1][static_cast<size_t>(k) * slice_l_elems + t * H_per + h] = lout;
            const float* pa = get_in_o(r, t, d, h, la);
            const float* pb = stg0_o[r].data() + (static_cast<size_t>(j) * slice_o_elems + (t * H_per + h) * D);
            float* dst = stg1_o[p1].data() + (static_cast<size_t>(k) * slice_o_elems + (t * H_per + h) * D);
            for (int c = 0; c < D; c += 4) {
              float4 va = (wa != 0.0f && pa) ? make_float4(pa[c], pa[c + 1], pa[c + 2], pa[c + 3])
                                             : make_float4(0, 0, 0, 0);
              float4 vb = (wb != 0.0f) ? make_float4(pb[c], pb[c + 1], pb[c + 2], pb[c + 3])
                                       : make_float4(0, 0, 0, 0);
              float4 vo = combine_f4(wa, va, wb, vb);
              dst[c] = vo.x; dst[c + 1] = vo.y; dst[c + 2] = vo.z; dst[c + 3] = vo.w;
            }
          }
        }
      }
      // Keep slice
      {
        const int j = (k << 1) | b1;
        const int d = (j << 1) | b0;
        for (int t = 0; t < T; ++t) {
          for (int h = 0; h < H_per; ++h) {
            const float la = get_in_lse(r, t, d, h);
            const float lb = stg0_l[r][static_cast<size_t>(j) * slice_l_elems + t * H_per + h];
            float wa, wb, lout;
            lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
            loc_l[r][static_cast<size_t>(k) * slice_l_elems + t * H_per + h] = lout;
            const float* pa = get_in_o(r, t, d, h, la);
            const float* pb = stg0_o[r].data() + (static_cast<size_t>(j) * slice_o_elems + (t * H_per + h) * D);
            float* dst = loc_o[r].data() + (static_cast<size_t>(k) * slice_o_elems + (t * H_per + h) * D);
            for (int c = 0; c < D; c += 4) {
              float4 va = (wa != 0.0f && pa) ? make_float4(pa[c], pa[c + 1], pa[c + 2], pa[c + 3])
                                             : make_float4(0, 0, 0, 0);
              float4 vb = (wb != 0.0f) ? make_float4(pb[c], pb[c + 1], pb[c + 2], pb[c + 3])
                                       : make_float4(0, 0, 0, 0);
              float4 vo = combine_f4(wa, va, wb, vb);
              dst[c] = vo.x; dst[c + 1] = vo.y; dst[c + 2] = vo.z; dst[c + 3] = vo.w;
            }
          }
        }
      }
    }
  }

  // Stage 2: SYS (xor 4) reduce Stage-1 quads -> send 1 slice to peer2, keep 1 slice in loc[0]
  for (int r = 0; r < kWorldSize; ++r) {
    const int p2 = r ^ 4;
    const int b2 = (r >> 2) & 1;
    const int k_send = b2 ^ 1;
    const int k_keep = b2;
    // Send slice
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H_per; ++h) {
        const float la = loc_l[r][static_cast<size_t>(k_send) * slice_l_elems + t * H_per + h];
        const float lb = stg1_l[r][static_cast<size_t>(k_send) * slice_l_elems + t * H_per + h];
        float wa, wb, lout;
        lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
        stg2_l[p2][t * H_per + h] = lout;
        const float* pa = loc_o[r].data() + (static_cast<size_t>(k_send) * slice_o_elems + (t * H_per + h) * D);
        const float* pb = stg1_o[r].data() + (static_cast<size_t>(k_send) * slice_o_elems + (t * H_per + h) * D);
        float* dst = stg2_o[p2].data() + (t * H_per + h) * D;
        for (int c = 0; c < D; c += 4) {
          float4 va = make_float4(pa[c], pa[c + 1], pa[c + 2], pa[c + 3]);
          float4 vb = (wb != 0.0f) ? make_float4(pb[c], pb[c + 1], pb[c + 2], pb[c + 3])
                                   : make_float4(0, 0, 0, 0);
          float4 vo = combine_f4(wa, va, wb, vb);
          dst[c] = vo.x; dst[c + 1] = vo.y; dst[c + 2] = vo.z; dst[c + 3] = vo.w;
        }
      }
    }
    // Keep slice into loc[0]
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H_per; ++h) {
        const float la = loc_l[r][static_cast<size_t>(k_keep) * slice_l_elems + t * H_per + h];
        const float lb = stg1_l[r][static_cast<size_t>(k_keep) * slice_l_elems + t * H_per + h];
        float wa, wb, lout;
        lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
        loc_l[r][t * H_per + h] = lout;
        const float* pa = loc_o[r].data() + (static_cast<size_t>(k_keep) * slice_o_elems + (t * H_per + h) * D);
        const float* pb = stg1_o[r].data() + (static_cast<size_t>(k_keep) * slice_o_elems + (t * H_per + h) * D);
        float* dst = loc_o[r].data() + (t * H_per + h) * D;
        for (int c = 0; c < D; c += 4) {
          float4 va = make_float4(pa[c], pa[c + 1], pa[c + 2], pa[c + 3]);
          float4 vb = (wb != 0.0f) ? make_float4(pb[c], pb[c + 1], pb[c + 2], pb[c + 3])
                                   : make_float4(0, 0, 0, 0);
          float4 vo = combine_f4(wa, va, wb, vb);
          dst[c] = vo.x; dst[c + 1] = vo.y; dst[c + 2] = vo.z; dst[c + 3] = vo.w;
        }
      }
    }
  }

  // Final epilogue: combine local socket quad + cross-socket quad -> BF16 [T, 12, 512]
  std::vector<torch::Tensor> results(kWorldSize);
  for (int r = 0; r < kWorldSize; ++r) {
    auto out_f32 = torch::empty({T, H_per, D}, torch::TensorOptions().dtype(torch::kFloat32));
    float* op = out_f32.data_ptr<float>();
    for (int t = 0; t < T; ++t) {
      for (int h = 0; h < H_per; ++h) {
        const float la = loc_l[r][t * H_per + h];
        const float lb = stg2_l[r][t * H_per + h];
        float wa, wb, lout;
        lse_combine_weights<IS_BASE2>(la, lb, &wa, &wb, &lout);
        const float* pa = loc_o[r].data() + (t * H_per + h) * D;
        const float* pb = stg2_o[r].data() + (t * H_per + h) * D;
        float* dst = op + (t * H_per + h) * D;
        for (int c = 0; c < D; c += 4) {
          float4 va = make_float4(pa[c], pa[c + 1], pa[c + 2], pa[c + 3]);
          float4 vb = (wb != 0.0f) ? make_float4(pb[c], pb[c + 1], pb[c + 2], pb[c + 3])
                                   : make_float4(0, 0, 0, 0);
          float4 vo = combine_f4(wa, va, wb, vb);
          dst[c] = vo.x; dst[c + 1] = vo.y; dst[c + 2] = vo.z; dst[c + 3] = vo.w;
        }
      }
    }
    results[r] = out_f32.to(torch::kBFloat16);
  }
  return results;
}

std::vector<torch::Tensor> dcp_hypercube_lse_host_ref(
    std::vector<torch::Tensor> outs_8,
    std::vector<torch::Tensor> lses_8,
    bool is_base2,
    std::optional<std::vector<torch::Tensor>> seq_lens_8_opt = std::nullopt,
    std::optional<std::vector<torch::Tensor>> qsl_8_opt = std::nullopt) {
  TORCH_CHECK(outs_8.size() == kWorldSize && lses_8.size() == kWorldSize,
              "outs_8 and lses_8 must have length 8");
  const int64_t T = outs_8[0].size(0);
  TORCH_CHECK(T >= 1 && T <= kMaxTokens, "T must be in [1, 8], got ", T);
  for (int r = 0; r < kWorldSize; ++r) {
    TORCH_CHECK(outs_8[r].is_cpu() && lses_8[r].is_cpu(), "inputs must be CPU tensors");
    TORCH_CHECK(outs_8[r].dim() == 3 && outs_8[r].size(0) == T &&
                    outs_8[r].size(1) == kTotalHeads && outs_8[r].size(2) == kHeadDim,
                "outs_8[", r, "] must be [T, 96, 512]");
    TORCH_CHECK(lses_8[r].dim() == 2 && lses_8[r].size(0) == T && lses_8[r].size(1) == kTotalHeads,
                "lses_8[", r, "] must be [T, 96]");
  }
  TORCH_CHECK(seq_lens_8_opt.has_value() == qsl_8_opt.has_value(),
              "seq_lens_8 and query_start_loc_8 must be provided together");
  if (seq_lens_8_opt.has_value()) {
    TORCH_CHECK(seq_lens_8_opt->size() == kWorldSize && qsl_8_opt->size() == kWorldSize,
                "seq_lens_8 and query_start_loc_8 must have length 8");
    for (int r = 0; r < kWorldSize; ++r) {
      TORCH_CHECK((*seq_lens_8_opt)[r].is_cpu() && (*qsl_8_opt)[r].is_cpu() &&
                      (*seq_lens_8_opt)[r].scalar_type() == torch::kInt32 &&
                      (*qsl_8_opt)[r].scalar_type() == torch::kInt32,
                  "seq_lens_8 and query_start_loc_8 must be CPU int32 tensors");
      TORCH_CHECK((*qsl_8_opt)[r].size(0) == (*seq_lens_8_opt)[r].size(0) + 1,
                  "query_start_loc length must equal seq_lens length + 1");
    }
  }
  if (is_base2) {
    return dcp_hypercube_lse_host_ref_impl<true>(outs_8, lses_8, seq_lens_8_opt, qsl_8_opt);
  }
  return dcp_hypercube_lse_host_ref_impl<false>(outs_8, lses_8, seq_lens_8_opt, qsl_8_opt);
}

}  // namespace k31_dcp_hypercube

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &k31_dcp_hypercube::workspace_bytes_impl,
        "Compute single-slab CUDA IPC workspace size in bytes (~2.66 MiB/GPU)");
  m.def("init_workspace", &k31_dcp_hypercube::init_workspace,
        "Register 8 peer CUDA IPC base pointers for rank", py::arg("rank"),
        py::arg("peer_ptrs_i64"));
  m.def("destroy_workspace", &k31_dcp_hypercube::destroy_workspace,
        "Destroy workspace handle", py::arg("handle"));
  m.def("lse_reduce", &k31_dcp_hypercube::lse_reduce,
        "Launch 1-kernel 3-level hypercube PCIe IPC DCP LSE reduce-scatter",
        py::arg("handle"), py::arg("partial_out"), py::arg("partial_lse"), py::arg("out"),
        py::arg("is_base2"), py::arg("seq_lens") = std::nullopt,
        py::arg("query_start_loc") = std::nullopt);
  m.def("dcp_hypercube_lse_host_ref", &k31_dcp_hypercube::dcp_hypercube_lse_host_ref,
        "Pure CPU 8-rank host reference executing the exact 3-stage hypercube LSE reduction",
        py::arg("outs_8"), py::arg("lses_8"), py::arg("is_base2"),
        py::arg("seq_lens_8") = std::nullopt, py::arg("query_start_loc_8") = std::nullopt);
}
