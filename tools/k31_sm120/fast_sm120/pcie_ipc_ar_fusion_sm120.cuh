/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * SM120 Blackwell Fused PCIe IPC AllReduce + Residual + RMSNorm / AttnRes
 * for Kimi-K3.1-Pro + DSpark (TP8 4+4 dual-socket pcieswitch-pairs).
 *
 * Shares the EXACT existing FlashInfer PcieIpcAllReduceWorkspace (`ScratchRegion::kPack`
 * sentinel protocol + call-level double-buffered epoch counter `advance_scratch_epoch` +
 * bit-exact 4+4 BF16 reduction tree) so fused and standalone collectives interleave freely
 * on the same CUDA stream and CUDA graph with ZERO extra IPC memory or init barriers.
 *
 * Covered decode sites (T in [1..8], BF16, TP8):
 *   1. ipc_topo_rsag8_push_rmsnorm_kernel<HAS_RES, WRITE_RES, PACKS_PER_THREAD>:
 *        - PACKS_PER_THREAD=1 (H=3584, 448 threads = 14 warps):
 *            92x/step Kimi-K3.1 latent_moe_runner.allreduce_norm_latent_out (no residual)
 *        - PACKS_PER_THREAD=2 (H=7168, 448 threads = 14 warps):
 *            10x/draft (up to 60x/step) DSpark fused_allreduce_rms_norm (with residual)
 *   2. ipc_topo_rsag8_push_attn_res_kernel<OVERWRITE_PREFIX, WRITE_BLOCK, APPLY_OUTPUT_NORM>:
 *        - H=7168, 448 threads = 14 warps, 16 elems/thread (2 x uint4):
 *            93x post-attn + 88x non-aux post-MoE + 1x final = 182x/step
 *            (or 186x with optional ar_out write) KimiDecoderLayer AR + AttnRes!
 *        - Overlaps HBM reads of prefix/norm_w/qk_w with the cross-socket xGMI/PCIe
 *          flight window while keeping the owner->cross_owner critical path at 0 delay!
 */
#ifndef FLASHINFER_COMM_PCIE_IPC_AR_FUSION_SM120_CUH_
#define FLASHINFER_COMM_PCIE_IPC_AR_FUSION_SM120_CUH_

#include "flashinfer/comm/pcie_ipc_all_reduce.cuh"

namespace flashinfer {
namespace comm {
namespace pcie_ipc {

constexpr int kFusedThreads = 448;  // 14 warps; 448*8 = 3584, 448*16 = 7168
constexpr int kFusedWarps = 14;

__device__ __forceinline__ void fused_unpack_u4_bf16_to_f32(uint4 v, float out[8]) {
  const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
  const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
  out[0] = f0.x;
  out[1] = f0.y;
  out[2] = f1.x;
  out[3] = f1.y;
  out[4] = f2.x;
  out[5] = f2.y;
  out[6] = f3.x;
  out[7] = f3.y;
}

__device__ __forceinline__ uint4 fused_pack_f32_to_u4_bf16(const float in[8]) {
  uint4 v;
  const __nv_bfloat162 b0 = __floats2bfloat162_rn(in[0], in[1]);
  const __nv_bfloat162 b1 = __floats2bfloat162_rn(in[2], in[3]);
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(in[4], in[5]);
  const __nv_bfloat162 b3 = __floats2bfloat162_rn(in[6], in[7]);
  v.x = *reinterpret_cast<const uint32_t*>(&b0);
  v.y = *reinterpret_cast<const uint32_t*>(&b1);
  v.z = *reinterpret_cast<const uint32_t*>(&b2);
  v.w = *reinterpret_cast<const uint32_t*>(&b3);
  return v;
}

__device__ __forceinline__ void fused_load8_bf16_f32(const nv_bfloat16* p, float out[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(p);
  fused_unpack_u4_bf16_to_f32(v, out);
}

__device__ __forceinline__ void fused_load16_bf16_f32(const nv_bfloat16* p, float out[16]) {
  const uint4 v0 = *reinterpret_cast<const uint4*>(p);
  const uint4 v1 = *reinterpret_cast<const uint4*>(p + 8);
  fused_unpack_u4_bf16_to_f32(v0, out);
  fused_unpack_u4_bf16_to_f32(v1, out + 8);
}

__device__ __forceinline__ void fused_store8_bf16(nv_bfloat16* p, const float in[8]) {
  *reinterpret_cast<uint4*>(p) = fused_pack_f32_to_u4_bf16(in);
}

__device__ __forceinline__ void fused_store16_bf16(nv_bfloat16* p, const float in[16]) {
  *reinterpret_cast<uint4*>(p) = fused_pack_f32_to_u4_bf16(in);
  *reinterpret_cast<uint4*>(p + 8) = fused_pack_f32_to_u4_bf16(in + 8);
}

// Execute the bit-exact TP8 4+4 sentinel AllReduce protocol on `PACKS_PER_THREAD`
// contiguous 16-byte packs `[idx_base, idx_base + PACKS_PER_THREAD)` owned by this thread.
//
// Invariant: for H in {3584, 7168} and M >= 1, `part = num_packs / 4` is an exact
// multiple of PACKS_PER_THREAD, so all PACKS_PER_THREAD packs share the same island
// `owner` and `cross_owner`.
//
// PCIe One-PCIe-Aperture-Egress Law (SM120 silicon guardrail):
//   Concurrent posted writes across distinct PCIe target apertures (BAR1+BAR1 across peers,
//   BAR1+Host-Pinned SysMem, or CE(peerA)+SM/TMA(peerB)) collapse 12x-18x (1.71-4.47 GB/s;
//   CE itself drops 56.5 -> 3.92 GB/s, 14.4x) on switchless root-port PCIe topologies.
//   Phase 1 (3 island owners across 448 threads) and Phase 3 (interleaved 16 B writes across
//   3 island peers) intentionally rely on tiny decode payloads (T in [1..8], <=112 KB) behind
//   a PCIe switch (4+4 dual-socket switch pairs). Do NOT generalize this unphased multi-peer
//   store pattern to larger payloads or switchless root-port topologies: serialize 1 target
//   aperture per phase, use AsymAltCycle on asymmetric 3-GPU {x8, x16, x16} topologies
//   (30.95 CE / 30.11 STG / 28.85 TMA GB/s BusBW), and isolate concurrent TMA P2P + decode
//   compute via CUDA 13.2 Green Contexts (180+8 SMs: 1,898.4 + 100.04 GB/s).
template <int PACKS_PER_THREAD>
__device__ __forceinline__ void tp8_sentinel_push_packs(
    const uint64_t (&tmp_ptrs)[kMaxWorldSize],
    const uint4* __restrict__ input,
    int rank,
    int stage_offset,
    int rank_stride_packs,
    int part,
    int idx_base,
    uint4 out_packs[PACKS_PER_THREAD]) {
  const int base = rank < 4 ? 0 : 4;
  const int cross_base = base ^ 4;
  const int local_rank = rank - base;
  const int chunk = rsag_owner_for_pack<4>(idx_base, part);
  const int owner = base + chunk;
  auto* local_buffer = reinterpret_cast<uint4*>(tmp_ptrs[rank]);
  auto* owner_buffer = reinterpret_cast<uint4*>(tmp_ptrs[owner]);
  const uint4 reset = {0u, 0u, 0u, 0u};

  // Phase 1: push all local packs into island owner's IPC slab immediately.
#pragma unroll
  for (int p = 0; p < PACKS_PER_THREAD; ++p) {
    const int idx = idx_base + p;
    const int input_offset = stage_offset + rank * rank_stride_packs + idx;
    const uint4 pub = clear_pos_zero_u4_16(input[idx]);
    store_u4_volatile(owner_buffer, input_offset, pub);
  }

  if (local_rank == chunk) {
    uint4 local_sums[PACKS_PER_THREAD];
    const int cross_owner = cross_base + chunk;
    auto* cross_buffer = reinterpret_cast<uint4*>(tmp_ptrs[cross_owner]);

    // Phase 2: gather 4 island peers, reduce, reset slots, push cross-socket IMMEDIATELY.
#pragma unroll
    for (int p = 0; p < PACKS_PER_THREAD; ++p) {
      const int idx = idx_base + p;
      uint4 values[4];
      while (true) {
        bool waiting = false;
#pragma unroll
        for (int peer_local = 0; peer_local < 4; ++peer_local) {
          const int peer = base + peer_local;
          const int offset = stage_offset + peer * rank_stride_packs + idx;
          values[peer_local] = load_u4_volatile(local_buffer, offset);
          waiting |= has_pos_zero_u4_16(values[peer_local]);
        }
        if (!waiting) break;
      }
      uint4 lsum = values[0];
#pragma unroll
      for (int peer_local = 1; peer_local < 4; ++peer_local) {
        lsum = packed_add_u4<nv_bfloat16>(lsum, values[peer_local]);
      }
      local_sums[p] = lsum;
#pragma unroll
      for (int peer_local = 0; peer_local < 4; ++peer_local) {
        const int peer = base + peer_local;
        const int offset = stage_offset + peer * rank_stride_packs + idx;
        store_u4_volatile(local_buffer, offset, reset);
      }
      const int cross_write = stage_offset + rank * rank_stride_packs + idx;
      store_u4_volatile(cross_buffer, cross_write, clear_pos_zero_u4_16(lsum));
    }

    // Phase 3: await cross-socket sum, compute final sum, reset slot, broadcast to island.
#pragma unroll
    for (int p = 0; p < PACKS_PER_THREAD; ++p) {
      const int idx = idx_base + p;
      const int cross_read = stage_offset + cross_owner * rank_stride_packs + idx;
      uint4 cross_sum;
      while (true) {
        cross_sum = load_u4_volatile(local_buffer, cross_read);
        if (!has_pos_zero_u4_16(cross_sum)) break;
      }
      const uint4 final_val = packed_add_u4<nv_bfloat16>(local_sums[p], cross_sum);
      out_packs[p] = final_val;
      store_u4_volatile(local_buffer, cross_read, reset);

      const uint4 pub_final = clear_pos_zero_u4_16(final_val);
#pragma unroll
      for (int peer_local = 0; peer_local < 4; ++peer_local) {
        const int peer = base + peer_local;
        if (peer == rank) continue;
        auto* peer_buffer = reinterpret_cast<uint4*>(tmp_ptrs[peer]);
        const int final_offset = stage_offset + rank * rank_stride_packs + idx;
        store_u4_volatile(peer_buffer, final_offset, pub_final);
      }
    }
  } else {
    // Non-owner ranks: await final broadcast from island owner and reset slot.
#pragma unroll
    for (int p = 0; p < PACKS_PER_THREAD; ++p) {
      const int idx = idx_base + p;
      const int final_offset = stage_offset + owner * rank_stride_packs + idx;
      uint4 final_val;
      while (true) {
        final_val = load_u4_volatile(local_buffer, final_offset);
        if (!has_pos_zero_u4_16(final_val)) break;
      }
      out_packs[p] = final_val;
      store_u4_volatile(local_buffer, final_offset, reset);
    }
  }
}

// ================================================================================
// 1. Fused PCIe IPC TP8 AllReduce + [Optional Residual Add] + RMSNorm
// ================================================================================

struct PcieIpcArRmsNormParams {
  uint64_t tmp_ptrs[kMaxWorldSize];
  const nv_bfloat16* input;       // [M, H] un-reduced partial
  nv_bfloat16* residual;          // [M, H] optional (in-place updated when HAS_RESIDUAL)
  nv_bfloat16* ar_out;            // [M, H] optional (written when !HAS_RESIDUAL && WRITE_AR_OUT)
  const nv_bfloat16* gamma;       // [H] RMSNorm weight
  nv_bfloat16* norm_out;          // [M, H] normalized output
  int32_t* epoch_slots;
  int32_t* scratch_state;
  int num_packs;
  int rank_stride_packs;
  int epoch_stride_packs;
  int rank;
  float eps;
};

template <bool HAS_RESIDUAL, bool WRITE_AR_OUT, int PACKS_PER_THREAD>
__global__ __launch_bounds__(kFusedThreads, 2)
void ipc_topo_rsag8_push_rmsnorm_kernel(
    const PcieIpcArRmsNormParams __grid_constant__ params) {
  static_assert(PACKS_PER_THREAD == 1 || PACKS_PER_THREAD == 2);
  constexpr int ELEMS = PACKS_PER_THREAD * 8;
  constexpr int HIDDEN = kFusedThreads * ELEMS;  // 3584 or 7168
  constexpr float INV_H = 1.0f / static_cast<float>(HIDDEN);

  __shared__ float s_red[16];
  __shared__ float s_rstd;

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  const int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;
  const int part = params.num_packs >> 2;
  const int packs_per_row = kFusedThreads * PACKS_PER_THREAD;
  const int idx_base = row * packs_per_row + tid * PACKS_PER_THREAD;

  uint4 final_packs[PACKS_PER_THREAD];
  tp8_sentinel_push_packs<PACKS_PER_THREAD>(
      params.tmp_ptrs,
      reinterpret_cast<const uint4*>(params.input),
      params.rank,
      stage_offset,
      params.rank_stride_packs,
      part,
      idx_base,
      final_packs);

  const int d0 = tid * ELEMS;
  const int64_t row_off = static_cast<int64_t>(row) * HIDDEN + d0;

  float vals[ELEMS];
#pragma unroll
  for (int p = 0; p < PACKS_PER_THREAD; ++p) {
    fused_unpack_u4_bf16_to_f32(final_packs[p], vals + p * 8);
  }

  if constexpr (HAS_RESIDUAL) {
    float res[ELEMS];
    if constexpr (PACKS_PER_THREAD == 1) {
      fused_load8_bf16_f32(params.residual + row_off, res);
    } else {
      fused_load16_bf16_f32(params.residual + row_off, res);
    }
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      // Match vLLM ops.fused_add_rms_norm: float sum, store bf16 residual, norm on sum
      vals[i] = vals[i] + res[i];
    }
    if constexpr (PACKS_PER_THREAD == 1) {
      fused_store8_bf16(params.residual + row_off, vals);
    } else {
      fused_store16_bf16(params.residual + row_off, vals);
    }
    // Round through bf16 to match unfused `residual = bf16(ar + res); rms_norm(residual)`
#pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      vals[i] = __bfloat162float(__float2bfloat16_rn(vals[i]));
    }
  } else if constexpr (WRITE_AR_OUT) {
    auto* out_u4 = reinterpret_cast<uint4*>(params.ar_out + row_off);
#pragma unroll
    for (int p = 0; p < PACKS_PER_THREAD; ++p) {
      out_u4[p] = final_packs[p];
    }
  }

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    ss = fmaf(vals[i], vals[i], ss);
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 16);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  if (lane == 0) {
    s_red[warp] = ss;
  }
  __syncthreads();

  if (warp == 0) {
    float ts = (lane < kFusedWarps) ? s_red[lane] : 0.0f;
    ts += __shfl_xor_sync(0xffffffffu, ts, 8);
    ts += __shfl_xor_sync(0xffffffffu, ts, 4);
    ts += __shfl_xor_sync(0xffffffffu, ts, 2);
    ts += __shfl_xor_sync(0xffffffffu, ts, 1);
    if (lane == 0) {
      s_rstd = rsqrtf(ts * INV_H + params.eps);
    }
  }
  __syncthreads();

  const float rstd = s_rstd;
  float gw[ELEMS];
  if constexpr (PACKS_PER_THREAD == 1) {
    fused_load8_bf16_f32(params.gamma + d0, gw);
  } else {
    fused_load16_bf16_f32(params.gamma + d0, gw);
  }
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    vals[i] = vals[i] * rstd * gw[i];
  }
  if constexpr (PACKS_PER_THREAD == 1) {
    fused_store8_bf16(params.norm_out + row_off, vals);
  } else {
    fused_store16_bf16(params.norm_out + row_off, vals);
  }

  debug_commit_per_block_epoch(epoch_slot, epoch);
}

// ================================================================================
// 2. Fused PCIe IPC TP8 AllReduce + Kimi-K3.1 AttnRes (H = 7168, 448 threads)
// ================================================================================

struct PcieIpcArAttnResParams {
  uint64_t tmp_ptrs[kMaxWorldSize];
  const nv_bfloat16* input;       // [M, 7168] un-reduced partial (o_proj or mlp)
  nv_bfloat16* prefix;            // [M, 7168] in-place updated prefix_sum
  nv_bfloat16* blocks;            // [M, B, 7168] historical AttnRes block states
  const nv_bfloat16* norm_w;      // [7168] score RMSNorm weight
  const nv_bfloat16* qk_w;        // [7168] score projection vector
  const nv_bfloat16* out_norm_w;  // [7168] optional output RMSNorm weight
  nv_bfloat16* output;            // [M, 7168] AttnRes output
  int64_t stride_prefix_m;
  int64_t stride_block_m;
  int64_t stride_block_r;
  int64_t stride_output_m;
  int32_t* epoch_slots;
  int32_t* scratch_state;
  int num_packs;
  int rank_stride_packs;
  int epoch_stride_packs;
  int rank;
  int num_blocks;
  int block_write_idx;
  float eps;
  float out_norm_eps;
};

template <bool OVERWRITE_PREFIX, bool WRITE_BLOCK, bool APPLY_OUTPUT_NORM>
__global__ __launch_bounds__(kFusedThreads, 2)
void ipc_topo_rsag8_push_attn_res_kernel(
    const PcieIpcArAttnResParams __grid_constant__ params) {
  constexpr float INV_H = 1.0f / 7168.0f;

  // Matches k31_attn_res_sm120_kernel: 1280 B shared memory, 2 barriers total.
  __shared__ float s_red[2][10][16];
  __shared__ float s_weights[10];

  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int d0 = tid * 16;

  int32_t* epoch_slot = params.epoch_slots + blockIdx.x;
  const int epoch = advance_scratch_epoch(params.scratch_state, epoch_slot);
  const int stage_offset = epoch * params.epoch_stride_packs;
  const int part = params.num_packs >> 2;
  const int idx_base = row * 896 + tid * 2;

  // Step 1: Run bit-exact TP8 4+4 PCIe IPC sentinel AllReduce into registers.
  uint4 final_packs[2];
  tp8_sentinel_push_packs<2>(
      params.tmp_ptrs,
      reinterpret_cast<const uint4*>(params.input),
      params.rank,
      stage_offset,
      params.rank_stride_packs,
      part,
      idx_base,
      final_packs);

  float del[16];
  fused_unpack_u4_bf16_to_f32(final_packs[0], del);
  fused_unpack_u4_bf16_to_f32(final_packs[1], del + 8);

  // Step 2: Update prefix_sum (overwrite on block-write post-attn, else bf16(pref + del))
  nv_bfloat16* pref_p = params.prefix + static_cast<int64_t>(row) * params.stride_prefix_m + d0;
  float pref[16];
  if constexpr (OVERWRITE_PREFIX) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      pref[i] = del[i];
    }
    auto* pref_u4 = reinterpret_cast<uint4*>(pref_p);
    pref_u4[0] = final_packs[0];
    pref_u4[1] = final_packs[1];
  } else {
    fused_load16_bf16_f32(pref_p, pref);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      pref[i] = __bfloat162float(__float2bfloat16_rn(pref[i] + del[i]));
    }
    fused_store16_bf16(pref_p, pref);
  }

  if constexpr (WRITE_BLOCK) {
    nv_bfloat16* blk_dst = params.blocks
                           + static_cast<int64_t>(row) * params.stride_block_m
                           + static_cast<int64_t>(params.block_write_idx) * params.stride_block_r
                           + d0;
    fused_store16_bf16(blk_dst, pref);
  }

  // Step 3: Exact 2-barrier register-resident Kimi-K3.1 AttnRes (identical to k31_attn_res_sm120)
  float mixed[16];
  if (params.num_blocks == 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) mixed[i] = pref[i];
  } else {
    float nw[16], qw[16], qkw[16];
    fused_load16_bf16_f32(params.norm_w + d0, nw);
    fused_load16_bf16_f32(params.qk_w + d0, qw);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      qkw[i] = nw[i] * qw[i];
      mixed[i] = 0.0f;
    }
    const int n_src = params.num_blocks + 1;
    for (int s = 0; s < n_src; ++s) {
      float vals[16];
      if (s == params.num_blocks) {
#pragma unroll
        for (int i = 0; i < 16; ++i) vals[i] = pref[i];
      } else {
        fused_load16_bf16_f32(
            params.blocks + static_cast<int64_t>(row) * params.stride_block_m
                + static_cast<int64_t>(s) * params.stride_block_r + d0,
            vals);
      }
      float ss = 0.0f, dot = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        ss = fmaf(vals[i], vals[i], ss);
        dot = fmaf(vals[i], qkw[i], dot);
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 16);
      dot += __shfl_xor_sync(0xffffffffu, dot, 16);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      dot += __shfl_xor_sync(0xffffffffu, dot, 8);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      dot += __shfl_xor_sync(0xffffffffu, dot, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      dot += __shfl_xor_sync(0xffffffffu, dot, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      dot += __shfl_xor_sync(0xffffffffu, dot, 1);
      if (lane == 0) {
        s_red[0][s][warp] = ss;
        s_red[1][s][warp] = dot;
      }
    }
    __syncthreads();

    if (warp == 0) {
      float lg = -1e30f;
      if (lane < n_src) {
        float ts = 0.0f, td = 0.0f;
#pragma unroll
        for (int w = 0; w < kFusedWarps; ++w) {
          ts += s_red[0][lane][w];
          td += s_red[1][lane][w];
        }
        lg = td * rsqrtf(ts * INV_H + params.eps);
      }
      float ml = lg;
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 8));
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 4));
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 2));
      ml = fmaxf(ml, __shfl_xor_sync(0xffffffffu, ml, 1));
      float ew = (lane < n_src) ? __expf(lg - ml) : 0.0f;
      float den = ew;
      den += __shfl_xor_sync(0xffffffffu, den, 8);
      den += __shfl_xor_sync(0xffffffffu, den, 4);
      den += __shfl_xor_sync(0xffffffffu, den, 2);
      den += __shfl_xor_sync(0xffffffffu, den, 1);
      if (lane < n_src) s_weights[lane] = ew / den;
    }
    __syncthreads();

    for (int s = 0; s < params.num_blocks; ++s) {
      const float ws = s_weights[s];
      float vals[16];
      fused_load16_bf16_f32(
          params.blocks + static_cast<int64_t>(row) * params.stride_block_m
              + static_cast<int64_t>(s) * params.stride_block_r + d0,
          vals);
#pragma unroll
      for (int i = 0; i < 16; ++i) mixed[i] = fmaf(ws, vals[i], mixed[i]);
    }
    const float wp = s_weights[params.num_blocks];
#pragma unroll
    for (int i = 0; i < 16; ++i) mixed[i] = fmaf(wp, pref[i], mixed[i]);
  }

  if constexpr (APPLY_OUTPUT_NORM) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(mixed[i], mixed[i], ss);
    ss += __shfl_xor_sync(0xffffffffu, ss, 16);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    if (lane == 0) s_red[0][0][warp] = ss;
    __syncthreads();
    if (warp == 0) {
      float ts = (lane < kFusedWarps) ? s_red[0][0][lane] : 0.0f;
      ts += __shfl_xor_sync(0xffffffffu, ts, 8);
      ts += __shfl_xor_sync(0xffffffffu, ts, 4);
      ts += __shfl_xor_sync(0xffffffffu, ts, 2);
      ts += __shfl_xor_sync(0xffffffffu, ts, 1);
      if (lane == 0) s_weights[0] = rsqrtf(ts * INV_H + params.out_norm_eps);
    }
    __syncthreads();
    const float rstd = s_weights[0];
    float ow[16];
    fused_load16_bf16_f32(params.out_norm_w + d0, ow);
#pragma unroll
    for (int i = 0; i < 16; ++i) mixed[i] = mixed[i] * rstd * ow[i];
  }

  fused_store16_bf16(
      params.output + static_cast<int64_t>(row) * params.stride_output_m + d0, mixed);
  debug_commit_per_block_epoch(epoch_slot, epoch);
}

// ---- Host Launchers ------------------------------------------------------------

inline cudaError_t all_reduce_rmsnorm_bf16(
    const nv_bfloat16* input,
    nv_bfloat16* residual,
    nv_bfloat16* ar_out,
    const nv_bfloat16* gamma,
    nv_bfloat16* norm_out,
    int num_tokens,
    int hidden_size,
    float eps,
    const PeerViews& views,
    int rank,
    int world_size,
    int max_blocks,
    int64_t max_numel,
    cudaStream_t stream) {
  if (world_size != 8 || num_tokens <= 0 || num_tokens > max_blocks) {
    return cudaErrorInvalidValue;
  }
  if (hidden_size != 3584 && hidden_size != 7168) {
    return cudaErrorInvalidValue;
  }
  const int64_t numel = static_cast<int64_t>(num_tokens) * hidden_size;
  if (numel > max_numel) {
    return cudaErrorInvalidValue;
  }

  PcieIpcArRmsNormParams params{};
  for (int peer = 0; peer < 8; ++peer) {
    params.tmp_ptrs[peer] = views.pack[peer];
  }
  params.input = input;
  params.residual = residual;
  params.ar_out = ar_out;
  params.gamma = gamma;
  params.norm_out = norm_out;
  params.epoch_slots = views.self_signal;
  params.scratch_state =
      views.self_signal + scratch_state_offset(max_blocks, 8, ScratchRegion::kPack);
  params.num_packs = static_cast<int>(numel / 8);
  params.rank_stride_packs = static_cast<int>(max_numel / 8);
  params.epoch_stride_packs = 8 * params.rank_stride_packs;
  params.rank = rank;
  params.eps = eps;

  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 cta(kFusedThreads);
  const bool has_res = residual != nullptr;
  const bool write_ar = (!has_res) && (ar_out != nullptr);

  if (hidden_size == 3584) {
    if (has_res) {
      ipc_topo_rsag8_push_rmsnorm_kernel<true, false, 1><<<grid, cta, 0, stream>>>(params);
    } else if (write_ar) {
      ipc_topo_rsag8_push_rmsnorm_kernel<false, true, 1><<<grid, cta, 0, stream>>>(params);
    } else {
      ipc_topo_rsag8_push_rmsnorm_kernel<false, false, 1><<<grid, cta, 0, stream>>>(params);
    }
  } else {
    if (has_res) {
      ipc_topo_rsag8_push_rmsnorm_kernel<true, false, 2><<<grid, cta, 0, stream>>>(params);
    } else if (write_ar) {
      ipc_topo_rsag8_push_rmsnorm_kernel<false, true, 2><<<grid, cta, 0, stream>>>(params);
    } else {
      ipc_topo_rsag8_push_rmsnorm_kernel<false, false, 2><<<grid, cta, 0, stream>>>(params);
    }
  }
  return cudaGetLastError();
}

inline cudaError_t all_reduce_attn_res_bf16(
    const nv_bfloat16* input,
    nv_bfloat16* prefix,
    nv_bfloat16* blocks,
    const nv_bfloat16* norm_w,
    const nv_bfloat16* qk_w,
    const nv_bfloat16* out_norm_w,
    nv_bfloat16* output,
    int num_tokens,
    int64_t stride_prefix_m,
    int64_t stride_block_m,
    int64_t stride_block_r,
    int64_t stride_output_m,
    int num_blocks,
    int block_write_idx,
    bool overwrite_prefix,
    float eps,
    float out_norm_eps,
    const PeerViews& views,
    int rank,
    int world_size,
    int max_blocks,
    int64_t max_numel,
    cudaStream_t stream) {
  if (world_size != 8 || num_tokens <= 0 || num_tokens > max_blocks) {
    return cudaErrorInvalidValue;
  }
  if (num_blocks < 0 || num_blocks > 8) {
    return cudaErrorInvalidValue;
  }
  const int64_t numel = static_cast<int64_t>(num_tokens) * 7168;
  if (numel > max_numel) {
    return cudaErrorInvalidValue;
  }

  PcieIpcArAttnResParams params{};
  for (int peer = 0; peer < 8; ++peer) {
    params.tmp_ptrs[peer] = views.pack[peer];
  }
  params.input = input;
  params.prefix = prefix;
  params.blocks = blocks;
  params.norm_w = norm_w;
  params.qk_w = qk_w;
  params.out_norm_w = out_norm_w;
  params.output = output;
  params.stride_prefix_m = stride_prefix_m;
  params.stride_block_m = stride_block_m;
  params.stride_block_r = stride_block_r;
  params.stride_output_m = stride_output_m;
  params.epoch_slots = views.self_signal;
  params.scratch_state =
      views.self_signal + scratch_state_offset(max_blocks, 8, ScratchRegion::kPack);
  params.num_packs = static_cast<int>(numel / 8);
  params.rank_stride_packs = static_cast<int>(max_numel / 8);
  params.epoch_stride_packs = 8 * params.rank_stride_packs;
  params.rank = rank;
  params.num_blocks = num_blocks;
  params.block_write_idx = block_write_idx;
  params.eps = eps;
  params.out_norm_eps = out_norm_eps;

  const dim3 grid(static_cast<unsigned>(num_tokens));
  const dim3 cta(kFusedThreads);
  const bool write_blk = block_write_idx >= 0;
  const bool apply_on = out_norm_w != nullptr;

#define FI_LAUNCH_AR_ATTN_RES(OP, WB, AON) \
  ipc_topo_rsag8_push_attn_res_kernel<OP, WB, AON><<<grid, cta, 0, stream>>>(params)

  if (overwrite_prefix) {
    if (write_blk) {
      if (apply_on) FI_LAUNCH_AR_ATTN_RES(true, true, true);
      else          FI_LAUNCH_AR_ATTN_RES(true, true, false);
    } else {
      if (apply_on) FI_LAUNCH_AR_ATTN_RES(true, false, true);
      else          FI_LAUNCH_AR_ATTN_RES(true, false, false);
    }
  } else {
    if (write_blk) {
      if (apply_on) FI_LAUNCH_AR_ATTN_RES(false, true, true);
      else          FI_LAUNCH_AR_ATTN_RES(false, true, false);
    } else {
      if (apply_on) FI_LAUNCH_AR_ATTN_RES(false, false, true);
      else          FI_LAUNCH_AR_ATTN_RES(false, false, false);
    }
  }
#undef FI_LAUNCH_AR_ATTN_RES
  return cudaGetLastError();
}

}  // namespace pcie_ipc
}  // namespace comm
}  // namespace flashinfer

#endif  // FLASHINFER_COMM_PCIE_IPC_AR_FUSION_SM120_CUH_
