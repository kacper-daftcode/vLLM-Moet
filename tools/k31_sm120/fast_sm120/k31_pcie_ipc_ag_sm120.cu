/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Kimi-K3.1-Pro + DSpark r17 — Unified 3-Stage 4+4 Recursive-Doubling PCIe IPC AllGather
 * Target: 8x RTX PRO 6000 Blackwell (sm_120), dual-socket PCIe Gen5 x16 4+4:
 *   PIX = (R ^ 1), PHB = (R ^ 2), SYS = (R ^ 4).
 *
 * Design highlights:
 *   - 3-stage recursive doubling: xor 4 (SYS, 1S) -> xor 2 (PHB, 2S) -> xor 1 (PIX, 4S).
 *     Minimum possible cross-socket traffic (1 shard/GPU, 1-to-1 permutation, 0 BAR1 contention).
 *   - Flat __grid_constant__ AgParams holding ONLY the 4 touched ranks (self, R^4, R^2, R^1)
 *     -> STACK=0, LOCAL=0, REG<=48 across all 16 kernel instantiations (R in 0..7, MultiRow in {0,1}).
 *   - Device-side double-buffered call epoch (`select_slot` with atomicInc + GPU acq_rel fence),
 *     per-block monotonic generation counters + 128B cache-line-isolated parity flags
 *     (`peer_barrier<0/1/2>` with fence.sc.sys / st.release.sys / ld.acquire.sys / wrap-safe gen_pending).
 *     100% CUDA-Graph capture-safe and deadlock-free across back-to-back variable-grid calls.
 *   - Fused arbitrary-dim output layout (`MultiRow=false` for dim=0 DSA Indexer [T,2048,2] fp32;
 *     `MultiRow=true` for dim=-1 Vocab [T,20480] bf16 -> [T,163840] with 0 transpose copy).
 *   - Compact intra-slot `rank_stride_packs = align8(shard_packs)` for L2 locality;
 *     own shard read directly from `input` via `ld.global.nc.v4.b32`.
 */

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace k31_pcie_ipc_ag {

constexpr int kWorldSize = 8;
constexpr int kMaxBlocks = 64;
constexpr int kThreads = 256;
constexpr int kNumStages = 3;          // Stage 0: xor 4 (SYS), Stage 1: xor 2 (PHB), Stage 2: xor 1 (PIX)
constexpr size_t kPackBytes = 16;      // sizeof(uint4)
constexpr size_t kAlignBytes = 128;    // cache-line isolation
constexpr size_t kFlagStrideWords = 32;  // 128 B = 32 x uint32_t

// Signal region layout (in uint32_t words from slab base):
//   [0..31]      : call_epoch (word 0, isolated on 128 B line)
//   [32..63]     : call_blocks_arrived (word 32, isolated on 128 B line)
//   [64..319]    : per-block generation counters: block * 4 + stage (64 * 4 = 256 words = 1024 B)
//   [320..12607] : parity flags: ((parity * kMaxBlocks + block) * 3 + stage) * 32
//                  (2 * 64 * 3 * 32 = 12,288 words = 49,152 B)
// Total signal region = 12,608 words = 50,432 B (exact multiple of 128 B).
constexpr size_t kCallEpochWord = 0;
constexpr size_t kCallArrivedWord = 32;
constexpr size_t kCounterBaseWord = 64;
constexpr size_t kFlagBaseWord = 320;
constexpr size_t kSignalWords = kFlagBaseWord + 2ULL * kMaxBlocks * kNumStages * kFlagStrideWords;
constexpr size_t kSignalBytes = kSignalWords * sizeof(uint32_t);
static_assert(kSignalBytes == 50432, "Signal region must be 50,432 B");
static_assert(kSignalBytes % kAlignBytes == 0, "Signal region must be 128 B aligned");

__host__ __device__ __forceinline__ constexpr int64_t align8_i64(int64_t x) {
  return (x + 7) & ~int64_t(7);
}

__host__ __device__ __forceinline__ constexpr size_t align128_sz(size_t x) {
  return (x + kAlignBytes - 1) & ~(kAlignBytes - 1);
}

// Wrap-safe generation comparison (valid up to 2^31 calls of skew).
__host__ __device__ __forceinline__ constexpr bool gen_pending(uint32_t observed, uint32_t expected) {
  return static_cast<int32_t>(observed - expected) < 0;
}

static_assert(!gen_pending(0U, UINT32_MAX), "0 follows UINT32_MAX");
static_assert(gen_pending(UINT32_MAX, 0U), "UINT32_MAX precedes 0");
static_assert(!gen_pending(5U, 5U), "equal is not pending");
static_assert(gen_pending(4U, 5U), "4 precedes 5");

// Compute exact single-slab IPC workspace size in bytes for a given max shard size.
// Default max_shard_bytes = 524,288 (512 KiB) -> 8,439,040 B (~8.05 MiB).
inline int64_t workspace_bytes_impl(int64_t max_shard_bytes) {
  TORCH_CHECK(max_shard_bytes > 0 && (max_shard_bytes % static_cast<int64_t>(kPackBytes) == 0),
              "max_shard_bytes must be positive and 16-byte aligned, got ", max_shard_bytes);
  const size_t shard_aligned = align128_sz(static_cast<size_t>(max_shard_bytes));
  const size_t slot_bytes = static_cast<size_t>(kWorldSize) * shard_aligned;
  return static_cast<int64_t>(kSignalBytes + 2ULL * slot_bytes);
}

// Pure deterministic grid selector (identical across all 8 ranks!).
inline int select_grid_impl(int64_t shard_packs) {
  static const int env_blocks = []() {
    const char* v = std::getenv("VLLM_MOET_K31_PCIE_IPC_AG_BLOCKS");
    if (!v || !v[0]) return 0;
    int n = std::atoi(v);
    if (n <= 0) return 0;
    return std::min(kMaxBlocks, std::max(1, n));
  }();
  if (env_blocks > 0) return env_blocks;
  if (shard_packs <= 1024) return 4;
  if (shard_packs <= 2048) return 8;
  if (shard_packs <= 4096) return 16;
  if (shard_packs <= 8192) return 32;
  if (shard_packs <= 16384) return 48;
  return 64;
}

// Flat __grid_constant__ parameter block: holds ONLY the 4 touched ranks (self, R^4, R^2, R^1).
struct AgParams {
  uint64_t self_base;          // IPC slab base for rank R
  uint64_t peer0_base;         // IPC slab base for rank R ^ 4 (Stage 0, SYS)
  uint64_t peer1_base;         // IPC slab base for rank R ^ 2 (Stage 1, PHB)
  uint64_t peer2_base;         // IPC slab base for rank R ^ 1 (Stage 2, PIX)
  const uint4* input;          // local shard input (16B aligned)
  uint4* output;               // gathered output (16B aligned)
  uint32_t shard_packs;        // total 16B packs per rank shard
  uint32_t rank_stride_packs;  // compact intra-slot stride = align8(shard_packs)
  uint32_t staging0_offset;    // byte offset of staging slot 0
  uint32_t staging1_offset;    // byte offset of staging slot 1
  uint32_t row_packs;          // inner packs per row per rank (used when MultiRow=true)
};

// ---- PTX memory & synchronization primitives (SM120 / SM70+) ----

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

__device__ __forceinline__ uint4 ld_global_nc_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_global_vol_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_global_vol_u4(uint4* p, uint4 v) {
  asm volatile("st.volatile.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p));
}

__device__ __forceinline__ void st_global_u4(uint4* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%4], {%0, %1, %2, %3};"
               :
               : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(p));
}

// Device-side call-level double-buffer epoch selector (variable-grid & CUDA-graph safe).
__device__ __forceinline__ uint32_t select_slot(uint32_t* self_sig) {
  __shared__ uint32_t s_slot;
  if (threadIdx.x == 0) {
    s_slot = ld_relaxed_gpu_u32(self_sig + kCallEpochWord) & 1U;
  }
  __syncthreads();
  if (threadIdx.x == blockDim.x - 1) {
    // Ensure every CTA's read of call_epoch happens-before the winning CTA's increment.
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

// 1-to-1 per-CTA symmetric peer barrier for Stage in {0 (SYS), 1 (PHB), 2 (PIX)}.
template <int Stage>
__device__ __forceinline__ void peer_barrier(const AgParams& params) {
  static_assert(Stage >= 0 && Stage < kNumStages);
  __syncthreads();
  if (threadIdx.x == 0) {
    fence_sc_sys();
    uint32_t* self_sig = reinterpret_cast<uint32_t*>(params.self_base);
    uint32_t* counter = self_sig + kCounterBaseWord + static_cast<size_t>(blockIdx.x) * 4 + Stage;
    const uint32_t gen = ld_global_u32(counter) + 1U;
    st_global_u32(counter, gen);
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
    const uint32_t* local_flag = self_sig + flag_word;
    while (gen_pending(ld_acquire_sys_u32(local_flag), gen)) {
    }
  }
  __syncthreads();
}

// Unified output-offset helper (32-bit unsigned pack index -> minimal regs & fast udiv):
//   MultiRow=false (dim=0 or outer==1): output[src * shard_packs + p]
//   MultiRow=true  (dim>0 and outer>1): output[(row * 8 + src) * row_packs + col]
__host__ __device__ __forceinline__ uint32_t out_base_for_pack_u32(
    uint32_t p, uint32_t row_packs, bool multi_row) {
  if (!multi_row) {
    return p;
  }
  const uint32_t row = p / row_packs;
  const uint32_t col = p - row * row_packs;
  return (row * static_cast<uint32_t>(kWorldSize)) * row_packs + col;
}

__host__ __device__ __forceinline__ int64_t out_base_for_pack(
    int64_t p, int64_t row_packs, bool multi_row) {
  if (!multi_row) {
    return p;
  }
  const int64_t row = p / row_packs;
  const int64_t col = p - row * row_packs;
  return (row * kWorldSize) * row_packs + col;
}

template <int R, bool MultiRow>
__global__ __launch_bounds__(kThreads, 5) void k31_pcie_ipc_ag8_kernel(
    const __grid_constant__ AgParams params) {
  static_assert(R >= 0 && R < kWorldSize);

  // Compile-time permutation of the 8 shards received across the 3 recursive-doubling stages:
  constexpr uint32_t S0 = static_cast<uint32_t>(R);       // own shard (from input via ld.global.nc)
  constexpr uint32_t S1 = static_cast<uint32_t>(R ^ 4);   // received Stage 0 from R ^ 4 (SYS)
  constexpr uint32_t S2 = static_cast<uint32_t>(R ^ 2);   // received Stage 1 from R ^ 2 (PHB)
  constexpr uint32_t S3 = static_cast<uint32_t>(R ^ 6);   // received Stage 1 from R ^ 2 (PHB)
  constexpr uint32_t S4 = static_cast<uint32_t>(R ^ 1);   // received Stage 2 from R ^ 1 (PIX)
  constexpr uint32_t S5 = static_cast<uint32_t>(R ^ 5);   // received Stage 2 from R ^ 1 (PIX)
  constexpr uint32_t S6 = static_cast<uint32_t>(R ^ 3);   // received Stage 2 from R ^ 1 (PIX)
  constexpr uint32_t S7 = static_cast<uint32_t>(R ^ 7);   // received Stage 2 from R ^ 1 (PIX)

  uint32_t* self_sig = reinterpret_cast<uint32_t*>(params.self_base);
  const uint32_t slot = select_slot(self_sig);
  const uint32_t stg_off = (slot == 0U) ? params.staging0_offset : params.staging1_offset;

  uint4* self_stg = reinterpret_cast<uint4*>(params.self_base + static_cast<uint64_t>(stg_off));
  const uint4* inp = params.input;
  uint4* out = params.output;
  const uint32_t sp = params.shard_packs;
  const uint32_t rs = params.rank_stride_packs;
  const uint32_t rp = params.row_packs;
  const uint32_t out_rank_stride = MultiRow ? rp : sp;

  const uint32_t tid0 = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kThreads;

  // ---- Stage 0: xor 4 (SYS, 1 shard: S0) ----
  {
    uint4* peer0_stg = reinterpret_cast<uint4*>(params.peer0_base + static_cast<uint64_t>(stg_off));
    for (uint32_t p = tid0; p < sp; p += stride) {
      const uint4 v0 = ld_global_nc_u4(inp + p);
      st_global_vol_u4(peer0_stg + S0 * rs + p, v0);
      const uint32_t ob = out_base_for_pack_u32(p, rp, MultiRow);
      st_global_u4(out + ob + S0 * out_rank_stride, v0);
    }
  }
  peer_barrier<0>(params);

  // ---- Stage 1: xor 2 (PHB, 2 shards: S0, S1) ----
  {
    uint4* peer1_stg = reinterpret_cast<uint4*>(params.peer1_base + static_cast<uint64_t>(stg_off));
    for (uint32_t p = tid0; p < sp; p += stride) {
      const uint4 v0 = ld_global_nc_u4(inp + p);
      st_global_vol_u4(peer1_stg + S0 * rs + p, v0);

      const uint4 v1 = ld_global_vol_u4(self_stg + S1 * rs + p);
      st_global_vol_u4(peer1_stg + S1 * rs + p, v1);

      const uint32_t ob = out_base_for_pack_u32(p, rp, MultiRow);
      st_global_u4(out + ob + S1 * out_rank_stride, v1);
    }
  }
  peer_barrier<1>(params);

  // ---- Stage 2: xor 1 (PIX, 4 shards: S0, S1, S2, S3) ----
  {
    uint4* peer2_stg = reinterpret_cast<uint4*>(params.peer2_base + static_cast<uint64_t>(stg_off));
    for (uint32_t p = tid0; p < sp; p += stride) {
      uint4 v = ld_global_nc_u4(inp + p);
      st_global_vol_u4(peer2_stg + S0 * rs + p, v);

      v = ld_global_vol_u4(self_stg + S1 * rs + p);
      st_global_vol_u4(peer2_stg + S1 * rs + p, v);

      const uint32_t ob = out_base_for_pack_u32(p, rp, MultiRow);

      v = ld_global_vol_u4(self_stg + S2 * rs + p);
      st_global_vol_u4(peer2_stg + S2 * rs + p, v);
      st_global_u4(out + ob + S2 * out_rank_stride, v);

      v = ld_global_vol_u4(self_stg + S3 * rs + p);
      st_global_vol_u4(peer2_stg + S3 * rs + p, v);
      st_global_u4(out + ob + S3 * out_rank_stride, v);
    }
  }
  peer_barrier<2>(params);

  // ---- Final epilogue: copy newly received 4 shards (S4, S5, S6, S7) to output ----
  for (uint32_t p = tid0; p < sp; p += stride) {
    const uint32_t ob = out_base_for_pack_u32(p, rp, MultiRow);
    st_global_u4(out + ob + S4 * out_rank_stride, ld_global_vol_u4(self_stg + S4 * rs + p));
    st_global_u4(out + ob + S5 * out_rank_stride, ld_global_vol_u4(self_stg + S5 * rs + p));
    st_global_u4(out + ob + S6 * out_rank_stride, ld_global_vol_u4(self_stg + S6 * rs + p));
    st_global_u4(out + ob + S7 * out_rank_stride, ld_global_vol_u4(self_stg + S7 * rs + p));
  }
}

template <int R>
inline void launch_rank(const AgParams& params, bool multi_row, int blocks, cudaStream_t stream) {
  if (multi_row) {
    k31_pcie_ipc_ag8_kernel<R, true><<<blocks, kThreads, 0, stream>>>(params);
  } else {
    k31_pcie_ipc_ag8_kernel<R, false><<<blocks, kThreads, 0, stream>>>(params);
  }
}

// ---- Host-side workspace handle table ----

struct AgWorkspace {
  int rank;
  int64_t max_shard_bytes;
  int64_t staging0_offset;
  int64_t staging1_offset;
  uint64_t self_base;
  uint64_t peer0_base;  // rank ^ 4
  uint64_t peer1_base;  // rank ^ 2
  uint64_t peer2_base;  // rank ^ 1
};

static std::mutex g_ws_mu;
static int64_t g_next_handle = 1;
static std::unordered_map<int64_t, std::unique_ptr<AgWorkspace>> g_workspaces;

int64_t init_workspace(int64_t rank, std::vector<int64_t> peer_ptrs_i64, int64_t max_shard_bytes) {
  TORCH_CHECK(rank >= 0 && rank < kWorldSize, "rank must be in [0, 7], got ", rank);
  TORCH_CHECK(peer_ptrs_i64.size() == kWorldSize,
              "peer_ptrs_i64 must have length 8, got ", peer_ptrs_i64.size());
  TORCH_CHECK(max_shard_bytes > 0 && (max_shard_bytes % static_cast<int64_t>(kPackBytes) == 0),
              "max_shard_bytes must be positive and 16B aligned, got ", max_shard_bytes);
  for (int i = 0; i < kWorldSize; ++i) {
    TORCH_CHECK(peer_ptrs_i64[i] != 0, "peer_ptrs_i64[", i, "] must be non-null");
  }

  const size_t shard_aligned = align128_sz(static_cast<size_t>(max_shard_bytes));
  const size_t slot_bytes = static_cast<size_t>(kWorldSize) * shard_aligned;

  auto ws = std::make_unique<AgWorkspace>();
  ws->rank = static_cast<int>(rank);
  ws->max_shard_bytes = max_shard_bytes;
  ws->staging0_offset = static_cast<int64_t>(kSignalBytes);
  ws->staging1_offset = static_cast<int64_t>(kSignalBytes + slot_bytes);
  ws->self_base = static_cast<uint64_t>(peer_ptrs_i64[rank]);
  ws->peer0_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 4]);
  ws->peer1_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 2]);
  ws->peer2_base = static_cast<uint64_t>(peer_ptrs_i64[rank ^ 1]);

  std::lock_guard<std::mutex> lk(g_ws_mu);
  const int64_t h = g_next_handle++;
  g_workspaces.emplace(h, std::move(ws));
  return h;
}

void destroy_workspace(int64_t handle) {
  std::lock_guard<std::mutex> lk(g_ws_mu);
  g_workspaces.erase(handle);
}

void all_gather(int64_t handle, torch::Tensor inp, torch::Tensor out, int64_t row_packs,
                bool multi_row) {
  AgWorkspace ws_copy{};
  {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    auto it = g_workspaces.find(handle);
    TORCH_CHECK(it != g_workspaces.end(), "Invalid k31_pcie_ipc_ag workspace handle: ", handle);
    ws_copy = *(it->second);
  }

  TORCH_CHECK(inp.is_cuda() && out.is_cuda(), "inp and out must be CUDA tensors");
  TORCH_CHECK(inp.is_contiguous() && out.is_contiguous(), "inp and out must be contiguous");
  TORCH_CHECK(inp.scalar_type() == out.scalar_type(), "inp and out dtype mismatch");

  const int64_t shard_bytes = inp.numel() * inp.element_size();
  const int64_t out_bytes = out.numel() * out.element_size();
  TORCH_CHECK(shard_bytes > 0 && shard_bytes <= ws_copy.max_shard_bytes,
              "shard_bytes=", shard_bytes, " out of range (0, ", ws_copy.max_shard_bytes, "]");
  TORCH_CHECK(shard_bytes % static_cast<int64_t>(kPackBytes) == 0,
              "shard_bytes must be a multiple of 16, got ", shard_bytes);
  TORCH_CHECK(out_bytes == shard_bytes * kWorldSize,
              "out_bytes=", out_bytes, " must equal 8 * shard_bytes=", shard_bytes * kWorldSize);
  TORCH_CHECK((reinterpret_cast<uintptr_t>(inp.data_ptr()) & 15U) == 0,
              "inp data_ptr must be 16-byte aligned");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15U) == 0,
              "out data_ptr must be 16-byte aligned");

  const int64_t shard_packs = shard_bytes / static_cast<int64_t>(kPackBytes);
  if (multi_row) {
    TORCH_CHECK(row_packs > 0 && (shard_packs % row_packs == 0),
                "multi_row requires row_packs > 0 dividing shard_packs (", row_packs, " vs ",
                shard_packs, ")");
  } else {
    row_packs = shard_packs;
  }

  AgParams params{};
  params.self_base = ws_copy.self_base;
  params.peer0_base = ws_copy.peer0_base;
  params.peer1_base = ws_copy.peer1_base;
  params.peer2_base = ws_copy.peer2_base;
  params.input = reinterpret_cast<const uint4*>(inp.data_ptr());
  params.output = reinterpret_cast<uint4*>(out.data_ptr());
  params.shard_packs = static_cast<uint32_t>(shard_packs);
  params.rank_stride_packs = static_cast<uint32_t>(align8_i64(shard_packs));
  params.staging0_offset = static_cast<uint32_t>(ws_copy.staging0_offset);
  params.staging1_offset = static_cast<uint32_t>(ws_copy.staging1_offset);
  params.row_packs = static_cast<uint32_t>(row_packs);

  const int blocks = select_grid_impl(shard_packs);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(inp.device().index()).stream();

  switch (ws_copy.rank) {
    case 0: launch_rank<0>(params, multi_row, blocks, stream); break;
    case 1: launch_rank<1>(params, multi_row, blocks, stream); break;
    case 2: launch_rank<2>(params, multi_row, blocks, stream); break;
    case 3: launch_rank<3>(params, multi_row, blocks, stream); break;
    case 4: launch_rank<4>(params, multi_row, blocks, stream); break;
    case 5: launch_rank<5>(params, multi_row, blocks, stream); break;
    case 6: launch_rank<6>(params, multi_row, blocks, stream); break;
    case 7: launch_rank<7>(params, multi_row, blocks, stream); break;
    default: TORCH_CHECK(false, "Invalid rank");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Pure C++ CPU host reference executing the EXACT 3-stage xor 4 -> xor 2 -> xor 1
// recursive-doubling pack schedule + MultiRow output layout across all 8 virtual ranks.
torch::Tensor ag_layout_host_ref(std::vector<torch::Tensor> shards_8, int64_t dim) {
  TORCH_CHECK(shards_8.size() == kWorldSize, "shards_8 must contain 8 tensors");
  const auto& s0 = shards_8[0];
  TORCH_CHECK(s0.is_cpu() && s0.is_contiguous(), "shards must be contiguous CPU tensors");
  const int64_t ndim = s0.dim();
  TORCH_CHECK(ndim >= 1, "shards must be at least 1-D");
  if (dim < 0) dim += ndim;
  TORCH_CHECK(dim >= 0 && dim < ndim, "dim out of range: ", dim);

  for (int r = 1; r < kWorldSize; ++r) {
    TORCH_CHECK(shards_8[r].is_cpu() && shards_8[r].is_contiguous(),
                "shard ", r, " must be contiguous CPU tensor");
    TORCH_CHECK(shards_8[r].sizes() == s0.sizes() && shards_8[r].scalar_type() == s0.scalar_type(),
                "shard ", r, " shape/dtype mismatch");
  }

  int64_t outer = 1;
  for (int64_t i = 0; i < dim; ++i) outer *= s0.size(i);
  int64_t inner_elems = 1;
  for (int64_t i = dim; i < ndim; ++i) inner_elems *= s0.size(i);

  const int64_t inner_bytes = inner_elems * s0.element_size();
  const int64_t shard_bytes = s0.numel() * s0.element_size();
  TORCH_CHECK(shard_bytes > 0 && (inner_bytes % static_cast<int64_t>(kPackBytes) == 0),
              "inner_bytes must be a positive multiple of 16, got ", inner_bytes);

  const int64_t row_packs = inner_bytes / static_cast<int64_t>(kPackBytes);
  const int64_t shard_packs = shard_bytes / static_cast<int64_t>(kPackBytes);
  const int64_t rs = align8_i64(shard_packs);
  const bool multi_row = (outer > 1);
  const int64_t out_rank_stride = multi_row ? row_packs : shard_packs;

  struct Pack16 {
    uint32_t w[4];
  };
  static_assert(sizeof(Pack16) == kPackBytes, "Pack16 must be 16 bytes");

  std::vector<int64_t> out_shape(s0.sizes().begin(), s0.sizes().end());
  out_shape[dim] *= kWorldSize;

  // Per-rank staging & output buffers simulating all 8 GPUs executing the exact kernel schedule.
  std::vector<std::vector<Pack16>> stg(kWorldSize, std::vector<Pack16>(static_cast<size_t>(kWorldSize * rs)));
  std::vector<torch::Tensor> outs(kWorldSize);
  for (int r = 0; r < kWorldSize; ++r) {
    outs[r] = torch::empty(out_shape, s0.options());
  }

  auto in_ptr = [&](int r) -> const Pack16* {
    return reinterpret_cast<const Pack16*>(shards_8[r].data_ptr());
  };
  auto out_ptr = [&](int r) -> Pack16* {
    return reinterpret_cast<Pack16*>(outs[r].data_ptr());
  };

  // Stage 0: xor 4 (SYS, 1 shard: S0 = R)
  for (int r = 0; r < kWorldSize; ++r) {
    const int p0 = r ^ 4;
    const Pack16* inp = in_ptr(r);
    Pack16* out = out_ptr(r);
    for (int64_t p = 0; p < shard_packs; ++p) {
      const Pack16 v0 = inp[p];
      stg[p0][static_cast<size_t>(r * rs + p)] = v0;
      const int64_t ob = out_base_for_pack(p, row_packs, multi_row);
      out[ob + r * out_rank_stride] = v0;
    }
  }

  // Stage 1: xor 2 (PHB, 2 shards: S0 = R, S1 = R^4)
  for (int r = 0; r < kWorldSize; ++r) {
    const int p1 = r ^ 2;
    const int s1 = r ^ 4;
    const Pack16* inp = in_ptr(r);
    Pack16* out = out_ptr(r);
    for (int64_t p = 0; p < shard_packs; ++p) {
      const Pack16 v0 = inp[p];
      const Pack16 v1 = stg[r][static_cast<size_t>(s1 * rs + p)];
      stg[p1][static_cast<size_t>(r * rs + p)] = v0;
      stg[p1][static_cast<size_t>(s1 * rs + p)] = v1;
      const int64_t ob = out_base_for_pack(p, row_packs, multi_row);
      out[ob + s1 * out_rank_stride] = v1;
    }
  }

  // Stage 2: xor 1 (PIX, 4 shards: S0=R, S1=R^4, S2=R^2, S3=R^6)
  for (int r = 0; r < kWorldSize; ++r) {
    const int p2 = r ^ 1;
    const int s1 = r ^ 4;
    const int s2 = r ^ 2;
    const int s3 = r ^ 6;
    const Pack16* inp = in_ptr(r);
    Pack16* out = out_ptr(r);
    for (int64_t p = 0; p < shard_packs; ++p) {
      const Pack16 v0 = inp[p];
      const Pack16 v1 = stg[r][static_cast<size_t>(s1 * rs + p)];
      const Pack16 v2 = stg[r][static_cast<size_t>(s2 * rs + p)];
      const Pack16 v3 = stg[r][static_cast<size_t>(s3 * rs + p)];
      stg[p2][static_cast<size_t>(r * rs + p)] = v0;
      stg[p2][static_cast<size_t>(s1 * rs + p)] = v1;
      stg[p2][static_cast<size_t>(s2 * rs + p)] = v2;
      stg[p2][static_cast<size_t>(s3 * rs + p)] = v3;
      const int64_t ob = out_base_for_pack(p, row_packs, multi_row);
      out[ob + s2 * out_rank_stride] = v2;
      out[ob + s3 * out_rank_stride] = v3;
    }
  }

  // Final epilogue: copy S4=R^1, S5=R^5, S6=R^3, S7=R^7 to output
  for (int r = 0; r < kWorldSize; ++r) {
    const int s4 = r ^ 1;
    const int s5 = r ^ 5;
    const int s6 = r ^ 3;
    const int s7 = r ^ 7;
    Pack16* out = out_ptr(r);
    for (int64_t p = 0; p < shard_packs; ++p) {
      const int64_t ob = out_base_for_pack(p, row_packs, multi_row);
      out[ob + s4 * out_rank_stride] = stg[r][static_cast<size_t>(s4 * rs + p)];
      out[ob + s5 * out_rank_stride] = stg[r][static_cast<size_t>(s5 * rs + p)];
      out[ob + s6 * out_rank_stride] = stg[r][static_cast<size_t>(s6 * rs + p)];
      out[ob + s7 * out_rank_stride] = stg[r][static_cast<size_t>(s7 * rs + p)];
    }
  }

  // Verify bit-identical agreement across all 8 simulated ranks!
  const size_t total_bytes = static_cast<size_t>(outs[0].numel() * outs[0].element_size());
  for (int r = 1; r < kWorldSize; ++r) {
    TORCH_CHECK(std::memcmp(outs[0].data_ptr(), outs[r].data_ptr(), total_bytes) == 0,
                "ag_layout_host_ref mismatch between rank 0 and rank ", r);
  }
  return outs[0];
}

}  // namespace k31_pcie_ipc_ag

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("workspace_bytes", &k31_pcie_ipc_ag::workspace_bytes_impl,
        "Compute single-slab CUDA IPC workspace size in bytes", py::arg("max_shard_bytes"));
  m.def("select_grid", &k31_pcie_ipc_ag::select_grid_impl,
        "Deterministic grid block count for shard_packs", py::arg("shard_packs"));
  m.def("init_workspace", &k31_pcie_ipc_ag::init_workspace,
        "Register 8 peer CUDA IPC base pointers for rank", py::arg("rank"),
        py::arg("peer_ptrs_i64"), py::arg("max_shard_bytes"));
  m.def("destroy_workspace", &k31_pcie_ipc_ag::destroy_workspace,
        "Destroy workspace handle", py::arg("handle"));
  m.def("all_gather", &k31_pcie_ipc_ag::all_gather,
        "Launch 3-stage 4+4 recursive-doubling PCIe IPC AllGather", py::arg("handle"),
        py::arg("inp"), py::arg("out"), py::arg("row_packs"), py::arg("multi_row"));
  m.def("ag_layout_host_ref", &k31_pcie_ipc_ag::ag_layout_host_ref,
        "Pure CPU 8-rank host reference for 3-stage recursive-doubling AllGather",
        py::arg("shards_8"), py::arg("dim"));
}
