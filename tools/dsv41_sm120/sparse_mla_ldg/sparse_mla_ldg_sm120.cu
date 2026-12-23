// DeepSeek-V4.1 sparse MLA decode on sm_120 (FlashInfer 0.7.2's sparse_mla_sm120 mixed-cache kernel) with the
// candidate rows gathered by plain loads instead of one cp.async.bulk per row, the fp4 -> fp8 conversion of a tile
// shared by the two producer groups, the first tile's index words loaded before the candidate lengths, and the split
// merge with its loads issued up front. The attention kernel is FlashInfer's own `sparse_mla_decode_dsv4_kernel`
// text (gen_spec_kernel.py copies it from the installed header at build time and inserts the speculative index loads
// - two insertions, verified against the header), compiled with FlashInfer's flags and instantiated with the gather
// schedule below in place of Dsv41MixedCacheDecodeSchedule: the math, the conversion function and every barrier of the
// math group are FlashInfer's; only the producers' data movement and work split differ (the same bytes land in the
// same shared-memory slots, the same handoffs complete). The merge kernel is FlashInfer's
// `sparse_mla_decode_dsv4_merge_kernel` expression by expression, with the partial rows and the attention sink loaded
// before the LSE reductions instead of inside them.
//
// Measured (6 tokens, 128 SWA fp8 + 512 compressed fp4 candidates, 10 splits, cold L2, CUDA graph): decode 10.5 ->
// 7.7 us, merge 2.6 -> 2.1 us; output, LSE and the split scratch bit-identical on 35 random mixed-cache shapes.
//
// Why the gather is faster: the mixed schedule's gather warp issues 32 (fp8) or 64 (fp4) bulk copies of 288-528 B
// per tile; the TMA unit works them off one by one and the tile's bytes land ~2.5 us after the indices arrive. 128
// gather threads loading the same rows as 16-B words (16 lanes per fp4 row, 32 per fp8 row) land them in one DRAM
// round trip (~1 us cold), then store them to the slot and arrive on the slot's mbarrier without transaction bytes.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <cstdlib>
#include <string>

#include "kernels/fp8_decode/decode.cuh"
#include "kernels/dsv41_fp8/decode_schedule.cuh"
#include "execution/attention_params.cuh"
#include "execution/launch_validation.cuh"
#include "execution/merge.cuh"
#include "common/lse.cuh"

namespace flashinfer::sparse_mla_sm120 {

// The mixed-cache decode schedule (kernels/dsv41_fp8/decode_schedule.cuh) with the gather group loading the rows, and
// the fp4 -> fp8 requantization of a tile shared between the convert group and the gather group (which has nothing to
// do once a tile's rows are stored until the next tile's index arrives): 576 independent 32-dim tasks over 256 threads
// instead of 128 (3 rounds per thread instead of 5). Every task is an element-wise function of its 16 packed bytes and 2
// scale bytes writing its own 32 fp8 bytes + 1 scale byte, so the bytes in the slot do not depend on who computes them.
// Both producer groups therefore acquire a KV slot before writing it and publish it when done (384-thread handoffs).
// Bare ld.global.nc.L1::no_allocate.v4.u32 lowers to LDG.E.NA.128 without .ENL2, silently demoting
// L2 fills to a 1/16-way evict-first partition on Blackwell. Attach an explicit L2::evict_normal
// policy descriptor (desc[0x16f00000_00000000]) so KV gather rows bypass L1 while retaining full L2.
__device__ __forceinline__ uint64_t l2_evict_normal_policy() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ uint4 ld_v4_no_allocate(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}

__device__ __forceinline__ uint4 ld_v4_no_allocate(const void* p) {
  return ld_v4_no_allocate(p, l2_evict_normal_policy());
}

template <bool EXTRA_NA = false>
struct LdgMixedCacheDecodeSchedule : kernels::dsv41_fp8::Dsv41MixedCacheDecodeResources {
  using Plan = kernels::dsv41_fp8::Dsv41MixedCacheDecodeResources;
  static constexpr bool RAW_PIPELINE = true;
  // RD13 P0 (II-6): Blackwell 3-WG CTAPOOL enforces a hard hardware ceiling of 504 regs/thread-sum
  // (3 x 168 = 504; any 3-WG sum > 504 such as (160, 176, 176) = 512 silently deadlocks TRY_ALLOC forever!).
  // The launch allocates 168 registers per thread (384 threads, __launch_bounds__(384, 1)): the roles' sum must fit that
  // pool or the math group's setmaxnreg.inc blocks forever; the host checks the allocation (kRegPool).
  // Note: the math warpgroup's setmaxnreg.inc must remain barrier-gated behind producer setmaxnreg.dec
  // (gather_registers_ldg / convert_registers) to avoid RD13's +32.5-44.1 W SM120 / +21.1-29.6 W B300 spin-wait leak.
  static constexpr int kMax3WgCtaPoolRegSum = 504;  // hard Blackwell 3-WG CTAPOOL cap (3 x 168)
  static constexpr int LDG_GATHER_REGS = 144;  // the convert function (112) + a tile's loads in flight
  static constexpr int LAUNCH_REGS = 168;
  static constexpr int kRegPool = BLOCK_THREADS * LAUNCH_REGS;
  static_assert(MATH_REGS + CONVERT_REGS + LDG_GATHER_REGS <= kMax3WgCtaPoolRegSum,
                "RD13 P0: 3-WG CTAPOOL hardware cap is 504 regs/thread-sum (3 x 168); >504 deadlocks TRY_ALLOC");
  static_assert(GROUP_THREADS * (MATH_REGS + CONVERT_REGS + LDG_GATHER_REGS) <= kRegPool);
  __device__ static void gather_registers_ldg() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(LDG_GATHER_REGS));
  }
  // The KV slot handoffs with two producer groups (gather + convert) instead of the convert group alone. The kernel body
  // uses GatherSchedule::KvFree / KvReady, so the math side follows these counts.
  using KvFree = pipeline::SlotRelease<4, 5, 2 * GROUP_THREADS, MATH_THREADS>;
  using KvReady = pipeline::StoreHandoff<6, 7, 2 * GROUP_THREADS, MATH_THREADS>;

  // convert_raw's tasks (row = task / groups, group = task % groups; the same conversion function) for one of the two
  // producer groups: tasks first, first + 256, ... of the BI x CONVERSION_GROUPS_PER_ROW = 576.
  static constexpr int CONVERT_TASKS = BI * CONVERSION_GROUPS_PER_ROW;
  __device__ __forceinline__ static void convert_share(const uint8_t* raw, uint8_t* values, uint8_t* scales,
                                                       int first) {
    for (int task = first; task < CONVERT_TASKS; task += 2 * GROUP_THREADS) {
      const int row = task / CONVERSION_GROUPS_PER_ROW, group = task % CONVERSION_GROUPS_PER_ROW;
      requantize_e2m1_e4m3_g16_to_e4m3_ue8m0_g32(
          *reinterpret_cast<const uint4*>(raw + row * Raw::DATA_BYTES + group * sizeof(uint4)),
          *reinterpret_cast<const uint16_t*>(raw + RAW_SCALE_OFFSET + row * Raw::SCALE_BYTES +
                                             group * sizeof(uint16_t)),
          values + row * KV::KV_SMEM_STRIDE + group * KV::QUANT_TILE,
          scales + row * KV::SCALE_BYTES_PER_TOKEN + group);
    }
  }

  // One tile's rows by plain loads. FAST: power-of-two page size and a 32-bit page stride (shift / mask / one
  // IMAD.WIDE per address); otherwise the generic division path. Row addresses (FooterScaleLayout::data_offset /
  // scale_offset): page = kv + page_idx * stride, data = page + local * A, scales = page + local * B + C with
  // (A, B, C) = interleaved ? (BPT, BPT, DATA) : (DATA, SCALE, pbs * DATA) of the section's record. Rows past the list
  // end (idx < 0) get null pointers: their loads are predicated off and zeros are stored (the original copies a zero
  // row; same bytes).
  template <bool FAST, typename Smem, typename Section>
  __device__ __forceinline__ static void gather_tile(Smem sm, char* scratch, const Section& sec, int buf, int tid,
                                                     int idx_lane) {
    const int lane = tid & 31, warp = tid >> 5;
    const int pbs_shift = __ffs(sec.pbs) - 1;
    const int rec_data = sec.extra ? Raw::DATA_BYTES : Dsv41Fp8Layout::DATA_BYTES;
    const int rec_scale = sec.extra ? Raw::SCALE_BYTES : Dsv41Fp8Layout::SCALE_BYTES;
    const int rec_bpt = rec_data + rec_scale;
    const uint32_t mul_a = sec.interleaved ? rec_bpt : rec_data;
    const uint32_t mul_b = sec.interleaved ? rec_bpt : rec_scale;
    const long long add_c = sec.interleaved ? (long long)rec_data : (long long)sec.pbs * rec_data;
    const uint32_t stride32 = (uint32_t)sec.stride;
    // lane l computes row l's pointers once; the rows a lane loads come by shuffling those pointers
    const uint8_t* data_l = nullptr;
    const uint8_t* scales_l = nullptr;
    if (idx_lane >= 0) {
      const uint8_t* page;
      uint32_t local;
      if constexpr (FAST) {
        const uint32_t page_idx = (uint32_t)idx_lane >> pbs_shift;
        local = (uint32_t)idx_lane & (uint32_t)(sec.pbs - 1);
        page = sec.kv + (uint64_t)page_idx * stride32;
      } else {
        const int page_idx = idx_lane / sec.pbs;
        local = idx_lane - page_idx * sec.pbs;
        page = sec.kv + (size_t)page_idx * sec.stride;
      }
      data_l = page + (uint64_t)local * mul_a;
      scales_l = page + (uint64_t)local * mul_b + add_c;
    }
    auto shfl_ptr = [](const uint8_t* p, int src) -> const uint8_t* {
      const uint64_t v = reinterpret_cast<uint64_t>(p);
      const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)v, src);
      const uint32_t hi = __shfl_sync(0xffffffffu, (uint32_t)(v >> 32), src);
      return reinterpret_cast<const uint8_t*>(((uint64_t)hi << 32) | lo);
    };
    if (sec.extra) {
      // V41_FP4 rows: 256 B data as 16 lanes x 16 B (2 rows per warp instruction, 8 rows per round, 4 rounds),
      // 32 B scales as 2 lanes x 16 B (threads 0..63)
      auto* raw = Plan::raw(scratch, buf);
      uint4 d[4];
      const uint8_t* dp[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) dp[k] = shfl_ptr(data_l, 8 * k + 2 * warp + (lane >> 4));
      const uint8_t* scp = nullptr;
      const int srow = tid >> 1;
      if (warp < 2) scp = shfl_ptr(scales_l, srow & 31);
      const uint64_t na_pol = EXTRA_NA ? l2_evict_normal_policy() : 0ull;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        d[k] = make_uint4(0u, 0u, 0u, 0u);
        if (dp[k] != nullptr) {
          const void* p = dp[k] + (lane & 15) * 16;
          d[k] = EXTRA_NA ? ld_v4_no_allocate(p, na_pol) : *reinterpret_cast<const uint4*>(p);
        }
      }
      uint4 sc = make_uint4(0u, 0u, 0u, 0u);
      if (scp != nullptr) {
        const void* p = scp + (tid & 1) * 16;
        sc = EXTRA_NA ? ld_v4_no_allocate(p, na_pol) : *reinterpret_cast<const uint4*>(p);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k)
        *reinterpret_cast<uint4*>(raw + (8 * k + 2 * warp + (lane >> 4)) * Raw::DATA_BYTES + (lane & 15) * 16) = d[k];
      if (warp < 2) *reinterpret_cast<uint4*>(raw + RAW_SCALE_OFFSET + srow * Raw::SCALE_BYTES + (tid & 1) * 16) = sc;
    } else {
      // DSV4_1 FP8 rows: 512 B data as 32 lanes x 16 B (one row per warp instruction, 4 rows per round, 8 rounds),
      // the 16 B scale word of row r by thread r
      uint4 d[8];
      const uint8_t* dp[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) dp[k] = shfl_ptr(data_l, 4 * k + warp);
      const uint8_t* scp = nullptr;
      if (warp == 0) scp = scales_l;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        d[k] = make_uint4(0u, 0u, 0u, 0u);
        if (dp[k] != nullptr) d[k] = *reinterpret_cast<const uint4*>(dp[k] + lane * 16);
      }
      uint4 sc = make_uint4(0u, 0u, 0u, 0u);
      if (scp != nullptr) sc = __ldg(reinterpret_cast<const uint4*>(scp));
#pragma unroll
      for (int k = 0; k < 8; ++k)
        *reinterpret_cast<uint4*>(sm.kv_fp8(buf) + (4 * k + warp) * KV::KV_SMEM_STRIDE + lane * 16) = d[k];
      if (warp == 0) *reinterpret_cast<uint4*>(sm.kv_sc(buf) + lane * KV::SCALE_BYTES_PER_TOKEN) = sc;
    }
  }

  // Dsv41MixedCacheDecodeSchedule::produce with the gather branch replaced and the conversion shared.
  //   gather, per tile: [acquire the slots if reused] load + store the rows, publish the raw slot (fp4) or the KV slot's
  //     mbarrier (fp8); issue the next tile's index load; convert its share of an fp4 tile; publish KvReady.
  //   convert, per tile: wait for the raw rows (fp4: convert its share) or the fp8 rows; release the raw slot; publish.
  // The gather reads a raw slot only between its own GatherSync of that tile and its stores of the tile after next (which
  // the convert group's RawFree release still gates), so the raw-slot protocol is unchanged.
  // FlashInfer's signature (no speculation) and the spec kernel's: the first tile's index words the kernel loaded
  // before the lengths, with the section starts they were loaded for (-1: none).
  template <typename Smem, typename Section>
  __device__ __forceinline__ static void produce(Smem sm, char* scratch, Section section, int count) {
    produce(sm, scratch, section, count, -1, -1, -1, -1);
  }
  template <typename Smem, typename Section>
  __device__ __forceinline__ static void produce(Smem sm, char* scratch, Section section, int count, int spec_main,
                                                 int spec_main_start, int spec_extra, int spec_extra_start) {
    using pipeline::BulkReady;
    using pipeline::TwoSlotCursor;
    auto* ready = Plan::ready(scratch);
    int tid = Plan::role_tid();
    if (Plan::is_gather()) {
      gather_registers_ldg();
      const int lane = tid & 31;
      // lane l of every warp holds row l's index (one 128 B line); rows are dealt to lanes by shuffles. The first
      // tile's word comes from the speculative load when it was for this section and start (index() masks rows past
      // the list end the same way).
      int idx_next = -1;
      if (count > 0) {
        auto sec0 = section(0);
        if (!sec0.extra && sec0.start == spec_main_start)
          idx_next = sec0.start + lane < sec0.end ? spec_main : -1;
        else if (sec0.extra && sec0.start == spec_extra_start)
          idx_next = sec0.start + lane < sec0.end ? spec_extra : -1;
        else
          idx_next = sec0.index(lane);
      }
      // KvFree (a reused KV slot, 384 participants: both producer groups wait, the math group arrives) must be
      // waited on by both producers at points neither of which depends on the other's progress through the same
      // tile - fp8 tiles: both before the gather's stores (the gather writes the KV slot directly; the convert group
      // waits before its mbarrier wait); fp4 tiles: both after the raw rows are published (the gather after its
      // arrival, the convert after its wait) - otherwise one producer waits for the other's arrival behind a handoff
      // that producer has not reached yet.
      for (int t = 0; t < count; ++t) {
        int buf = TwoSlotCursor::slot(t);
        auto sec = section(t);
        const int idx_lane = idx_next;
        if (TwoSlotCursor::reuses(t)) RawFree::acquire(buf);
        if (!sec.extra && TwoSlotCursor::reuses(t)) KvFree::acquire(buf);
        const bool fast = ((sec.pbs & (sec.pbs - 1)) == 0) && ((sec.stride >> 32) == 0);  // uniform
        if (fast)
          gather_tile<true>(sm, scratch, sec, buf, tid, idx_lane);
        else
          gather_tile<false>(sm, scratch, sec, buf, tid, idx_lane);
        __threadfence_block();
        GatherSync::wait();
        auto* barrier = sec.extra ? ready + buf : sm.mbar_full(buf);
        if (tid == 0) pipeline::CountedHandoff<1>::publish(barrier);  // one arrival, no transaction bytes
        if (t + 1 < count) idx_next = section(t + 1).index(lane);     // in flight during the conversion below
        if (sec.extra) {
          if (TwoSlotCursor::reuses(t)) KvFree::acquire(buf);
          convert_share(Plan::raw(scratch, buf), sm.kv_fp8(buf), sm.kv_sc(buf), GROUP_THREADS + tid);
        }
        KvReady::publish(buf);
      }
    } else {
      Plan::convert_registers();
      pipeline::SelectiveSlotPhases phases;
      for (int t = 0; t < count; ++t) {
        int buf = TwoSlotCursor::slot(t);
        auto sec = section(t);
        if (sec.extra) {
          BulkReady::wait(ready + buf, phases.current(buf));
          phases.advance(buf);
          if (TwoSlotCursor::reuses(t)) KvFree::acquire(buf);
          convert_share(Plan::raw(scratch, buf), sm.kv_fp8(buf), sm.kv_sc(buf), tid);
        } else {
          if (TwoSlotCursor::reuses(t)) KvFree::acquire(buf);  // the gather writes the slot; this group participates
          BulkReady::wait(sm.mbar_full(buf), TwoSlotCursor::phase(t));
        }
        RawFree::release(buf);
        KvReady::publish(buf);
      }
    }
  }
};

// FlashInfer's decode kernel with the speculative index loads (generated from the installed header, see
// gen_spec_kernel.py): sparse_mla_decode_dsv4_spec_kernel<MT, NUM_HEADS, GatherSchedule>.

// Both adjacent B fragments come from one aligned 32-by-16 transposed load.
// Each output retains W-as-A, its K-step order, and its own FP32 accumulator.
template <int KV_STRIDE, int W_STRIDE, int KSTEPS>
__device__ __forceinline__ void pv_fp8_b_transpose_pair_16x16(
    float (&acc)[2][4], const uint8_t* w, const uint8_t* v, int dim, int lane) {
#pragma unroll
  for (int ks = 0; ks < KSTEPS; ks++) {
    uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
    ldmatrix_load_a_packed_16x32_bytes_layout<false>(
        a0, a1, a2, a3, w + ks * 32, W_STRIDE, lane);
    ldmatrix_load_a_packed_16x32_bytes_trans<KV_STRIDE>(
        d0, d1, d2, d3, v, ks * 32, dim, lane);
    MmaFp8Result lo = mma_fp8_m16n8k32(
        a0, a1, a2, a3, d0, d2, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    MmaFp8Result hi = mma_fp8_m16n8k32(
        a0, a1, a2, a3, d1, d3, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
    acc[0][0] = lo.d0; acc[0][1] = lo.d1;
    acc[0][2] = lo.d2; acc[0][3] = lo.d3;
    acc[1][0] = hi.d0; acc[1][1] = hi.d1;
    acc[1][2] = hi.d2; acc[1][3] = hi.d3;
  }
}
#include "sparse_mla_spec_kernel.inc"

// FlashInfer's merge kernel (execution/merge.cuh) with its memory traffic re-scheduled: all splits' partial rows and
// the attention sink are loaded up front (one round trip, before the LSE reductions) instead of one dependent load
// per split inside the accumulation loop and a sink load inside the reduction. The arithmetic is the merge kernel's,
// expression by expression and in the same split order (skipping the same empty splits): identical output bits.
template <int NUM_HEADS, int D_V_VAL, int BLOCK_THREADS, int DIMS_PER_THREAD, int MAX_SPLITS>
static __global__ void __launch_bounds__(BLOCK_THREADS, 8)
    sparse_mla_decode_dsv4_merge_hoisted_kernel(const bf16* __restrict__ mid_out, const float* __restrict__ mid_lse,
                                                bf16* __restrict__ output, float* __restrict__ out_lse,
                                                const float* __restrict__ attn_sink, int num_tokens, int num_splits,
                                                int num_heads, int mid_heads, size_t stride_out_lse, float lse_scale) {
  static_assert(BLOCK_THREADS % 32 == 0, "BLOCK_THREADS must be multiple of 32");
  static_assert(DIMS_PER_THREAD % 8 == 0, "DIMS_PER_THREAD must be multiple of 8 (uint4)");
  static_assert(BLOCK_THREADS * DIMS_PER_THREAD == D_V_VAL, "block must cover the full D_V row");
  constexpr int VECS_PER_THREAD = DIMS_PER_THREAD / 8;
  const int q_heads = (NUM_HEADS == 0) ? num_heads : NUM_HEADS;
  const int m_heads = (NUM_HEADS == 0) ? mid_heads : NUM_HEADS;

  const int t_idx = blockIdx.x;
  const int h = blockIdx.y;
  if (t_idx >= num_tokens || h >= q_heads) return;
  const int tid = threadIdx.x;

  __shared__ float sm_lse[MAX_SPLITS];
  __shared__ float sm_gmax;
  __shared__ float sm_inv_gsum;
  __shared__ float sm_glse;

  const float* lse_ptr = mid_lse + (size_t)t_idx * m_heads * num_splits + (size_t)h * num_splits;
  const bf16* mid_base = mid_out + ((size_t)t_idx * m_heads + h) * (size_t)num_splits * D_V_VAL;
  bf16* out_ptr = output + ((size_t)t_idx * q_heads + h) * D_V_VAL;
  const int dim_base = tid * DIMS_PER_THREAD;

  // the attention sink (a dependent global load the original issues inside the reduction), issued up front
  const float sink_raw = (attn_sink != nullptr) ? __ldg(attn_sink + h) : 0.f;
  // every split's partial row for this thread's dims, issued before anything waits on the LSEs
  uint4 rows[MAX_SPLITS][VECS_PER_THREAD];
#pragma unroll
  for (int sp = 0; sp < MAX_SPLITS; sp++) {
    if (sp < num_splits) {
      const bf16* row_base = mid_base + (size_t)sp * D_V_VAL + dim_base;
#pragma unroll
      for (int v = 0; v < VECS_PER_THREAD; v++) rows[sp][v] = *reinterpret_cast<const uint4*>(row_base + v * 8);
    }
  }

  for (int sp = tid; sp < num_splits; sp += BLOCK_THREADS) {
    sm_lse[sp] = lse_ptr[sp];
  }
  __syncthreads();

  if (tid < 32) {
    float local_max = -1e30f;
    for (int sp = tid; sp < num_splits; sp += 32) {
      local_max = fmaxf(local_max, sm_lse[sp]);
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, s));
    }
    float gmax = (local_max > -1e29f) ? local_max : 0.f;
    float sink_log2 = 0.f;
    if (attn_sink != nullptr) {
      sink_log2 = sink_raw * LOG2E;
      gmax = local_max > -1e29f ? fmaxf(gmax, sink_log2) : sink_log2;
    }

    float local_sum = 0.f;
    for (int sp = tid; sp < num_splits; sp += 32) {
      float lse_sp = sm_lse[sp];
      if (lse_sp > -1e29f) local_sum += exp2f(lse_sp - gmax);
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      local_sum += __shfl_xor_sync(0xffffffff, local_sum, s);
    }
    if (tid == 0) {
      float total_sum = local_sum;
      if (attn_sink != nullptr) total_sum += exp2f(sink_log2 - gmax);
      sm_gmax = gmax;
      sm_inv_gsum = (total_sum > 0.f) ? (1.f / total_sum) : 0.f;
      sm_glse = (total_sum > 0.f) ? (log2f(total_sum) + gmax) : -INFINITY;
    }
  }
  __syncthreads();
  const float global_max = sm_gmax;
  const float inv_global_sum = sm_inv_gsum;

  float acc[DIMS_PER_THREAD];
#pragma unroll
  for (int d = 0; d < DIMS_PER_THREAD; d++) acc[d] = 0.f;

#pragma unroll
  for (int sp = 0; sp < MAX_SPLITS; sp++) {
    if (sp >= num_splits) break;
    float lse_sp = sm_lse[sp];
    if (lse_sp <= -1e29f) continue;
    const float weight = exp2f(lse_sp - global_max);
#pragma unroll
    for (int v = 0; v < VECS_PER_THREAD; v++) {
      const uint4 packed = rows[sp][v];
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const float2 f = __bfloat1622float2(pairs[p]);
        acc[v * 8 + p * 2 + 0] += weight * f.x;
        acc[v * 8 + p * 2 + 1] += weight * f.y;
      }
    }
  }

#pragma unroll
  for (int v = 0; v < VECS_PER_THREAD; v++) {
    uint4 packed;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int p = 0; p < 4; p++) {
      pairs[p] = __floats2bfloat162_rn(acc[v * 8 + p * 2 + 0] * inv_global_sum,
                                       acc[v * 8 + p * 2 + 1] * inv_global_sum);
    }
    *reinterpret_cast<uint4*>(out_ptr + dim_base + v * 8) = packed;
  }
  if (out_lse != nullptr && tid == 0) {
    out_lse[(size_t)t_idx * stride_out_lse + h] = scale_output_lse(sm_glse, lse_scale);
  }
}

// [vllm-moet] SWA-only DSV4_1 sparse MLA decode (DSpark Drafter + Target L0/L1)
__device__ __forceinline__ uint4 ld_v4_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <int KV_STRIDE, int W_STRIDE, int KSTEPS>
__device__ __forceinline__ void pv_fp8_b_transpose_pair_16x16_swa(
    float (&acc)[2][4], const uint8_t* w, const uint8_t* v, int dim, int lane) {
#pragma unroll
  for (int ks = 0; ks < KSTEPS; ks++) {
    uint32_t a0, a1, a2, a3, d0, d1, d2, d3;
    ldmatrix_load_a_packed_16x32_bytes_layout<false>(
        a0, a1, a2, a3, w + ks * 32, W_STRIDE, lane);
    ldmatrix_load_a_packed_16x32_bytes_trans<KV_STRIDE>(
        d0, d1, d2, d3, v, ks * 32, dim, lane);
    MmaFp8Result lo = mma_fp8_m16n8k32(
        a0, a1, a2, a3, d0, d2, acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
    MmaFp8Result hi = mma_fp8_m16n8k32(
        a0, a1, a2, a3, d1, d3, acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
    acc[0][0] = lo.d0; acc[0][1] = lo.d1;
    acc[0][2] = lo.d2; acc[0][3] = lo.d3;
    acc[1][0] = hi.d0; acc[1][1] = hi.d1;
    acc[1][2] = hi.d2; acc[1][3] = hi.d3;
  }
}

struct SwaLdgSmem {
  using KV = KVCacheTraits<ModelType::DSV4_1>;
  static constexpr int N_WARPS = 8;
  static constexpr int BI = 64;
  static constexpr int N_V_CHUNKS = KV::D_NOPE / KV::QUANT_TILE;  // 16
  static constexpr int W_FP8_STRIDE = BI + 16;                    // 80 (0 bank conflicts for ldmatrix)

  static constexpr size_t SMEM_Q_FP8 = HPB * KV::Q_NOPE_STRIDE;          // 8,448
  static constexpr size_t SMEM_Q_SC = HPB * KV::NUM_SCALES * 4;          // 1,024
  static constexpr size_t SMEM_KV_FP8 = BI * KV::KV_SMEM_STRIDE;         // 33,792
  static constexpr size_t SMEM_KV_SC = BI * KV::SCALE_BYTES_PER_TOKEN;   // 1,024
  static constexpr size_t SMEM_REDUCE = 2 * N_WARPS * HPB * 4;           // 1,024
  static constexpr size_t SMEM_W_HEAD_SC = N_V_CHUNKS * HPB * 4;         // 1,024
  static constexpr size_t SMEM_AMAX = N_V_CHUNKS * HPB * N_WARPS * 4;    // 8,192
  static constexpr size_t SMEM_W_ALL = N_V_CHUNKS * HPB * W_FP8_STRIDE;  // 20,480
  static constexpr size_t SMEM_SCRATCH = SMEM_W_ALL > SMEM_AMAX ? SMEM_W_ALL : SMEM_AMAX;

  static constexpr size_t OFF_Q_FP8 = 0;
  static constexpr size_t OFF_Q_SC = OFF_Q_FP8 + SMEM_Q_FP8;
  static constexpr size_t OFF_KV_FP8 = OFF_Q_SC + SMEM_Q_SC;
  static constexpr size_t OFF_KV_SC = OFF_KV_FP8 + SMEM_KV_FP8;
  static constexpr size_t OFF_REDUCE = OFF_KV_SC + SMEM_KV_SC;
  static constexpr size_t OFF_W_HEAD_SC = OFF_REDUCE + SMEM_REDUCE;
  static constexpr size_t OFF_SCRATCH = (OFF_W_HEAD_SC + SMEM_W_HEAD_SC + 127) / 128 * 128;
  static constexpr size_t TOTAL_BYTES = OFF_SCRATCH + SMEM_SCRATCH;
};

// Exact body of FlashInfer's quantize_q_to_smem<ModelType::DSV4_1, 256> WITHOUT trailing bar:2
// (the caller's __syncthreads() right after KV smem stores publishes Q + KV together).
__device__ __forceinline__ void quantize_q_dsv41_256_nobar(uint8_t* q_nope_fp8, float* q_nope_sc,
                                                           const bf16* q_base, int valid_hpb) {
  using KV = KVCacheTraits<ModelType::DSV4_1>;
  constexpr int D_NOPE = KV::D_NOPE;
  constexpr int Q_NOPE_STRIDE = KV::Q_NOPE_STRIDE;
  constexpr int QUANT_TILE = KV::QUANT_TILE;
  constexpr int NUM_SCALES = KV::NUM_SCALES;
  constexpr int DIM = KV::D_QK;
  constexpr int VECS_PER_HEAD = D_NOPE / 8;       // 64
  constexpr int TOTAL_VECS = HPB * VECS_PER_HEAD; // 1024
  constexpr int LANES_PER_TILE = QUANT_TILE / 8;  // 4
  constexpr int MAX_VECS = TOTAL_VECS / 256;      // 4
  const int tid = threadIdx.x;
  const int lane = tid & 31;
#pragma unroll
  for (int k = 0; k < MAX_VECS; k++) {
    const int v = k * 256 + tid;
    const int h = v / VECS_PER_HEAD;
    const int d0 = (v % VECS_PER_HEAD) * 8;
    const bool load = h < valid_hpb;
    uint4 pk = make_uint4(0, 0, 0, 0);
    if (load) pk = *reinterpret_cast<const uint4*>(q_base + h * DIM + d0);
    const bf16* e = reinterpret_cast<const bf16*>(&pk);
    float a = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) a = fmaxf(a, fabsf(__bfloat162float(e[j])));
#pragma unroll
    for (int m = 1; m < LANES_PER_TILE; m <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, m));
    const float raw = fmaxf(a, 1e-4f) / FP8_MAX;
    uint32_t bits = __float_as_uint(raw);
    if (bits & 0x007FFFFF) bits = (bits + 0x00800000) & 0x7F800000;
    const float s = __uint_as_float(bits);
    if ((lane & (LANES_PER_TILE - 1)) == 0) q_nope_sc[h * NUM_SCALES + d0 / QUANT_TILE] = s;
    uint2 out = make_uint2(0, 0);
    if (load) {
      const float si = 1.f / s;
      out.x = cvt_e4m3x4(__bfloat162float(e[0]) * si, __bfloat162float(e[1]) * si,
                         __bfloat162float(e[2]) * si, __bfloat162float(e[3]) * si);
      out.y = cvt_e4m3x4(__bfloat162float(e[4]) * si, __bfloat162float(e[5]) * si,
                         __bfloat162float(e[6]) * si, __bfloat162float(e[7]) * si);
    }
    *reinterpret_cast<uint2*>(q_nope_fp8 + h * Q_NOPE_STRIDE + d0) = out;
  }
}

__device__ __forceinline__ const uint8_t* shfl_ptr_swa(const uint8_t* p, int src) {
  const uint64_t v = reinterpret_cast<uint64_t>(p);
  const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)v, src);
  const uint32_t hi = __shfl_sync(0xffffffffu, (uint32_t)(v >> 32), src);
  return reinterpret_cast<const uint8_t*>(((uint64_t)hi << 32) | lo);
}

template <bool SWA_NA, bool FAST>
__device__ __forceinline__ void gather_swa_fp8_64_issue(
    uint4 (&d)[8], uint4& sc, int& my_idx_out,
    const uint8_t* kv_cache, const int32_t* idx_base, int chunk_start, int topk_len,
    int pbs, size_t page_stride_bytes, bool interleaved, int warp_id, int lane,
    int preloaded_idx, bool has_preloaded) {
  constexpr int DATA_BYTES = Dsv41Fp8Layout::DATA_BYTES;   // 512
  constexpr int SCALE_BYTES = Dsv41Fp8Layout::SCALE_BYTES; // 16
  constexpr int BPT = DATA_BYTES + SCALE_BYTES;            // 528
  const uint32_t mul_a = interleaved ? BPT : DATA_BYTES;
  const uint32_t mul_b = interleaved ? BPT : SCALE_BYTES;
  const long long add_c = interleaved ? (long long)DATA_BYTES : (long long)pbs * DATA_BYTES;
  const uint32_t stride32 = (uint32_t)page_stride_bytes;
  const int pbs_shift = __ffs(pbs) - 1;

  // Warps 0..3 cover rows 0..31 (8 rows/warp); warps 4..7 cover rows 32..63 (8 rows/warp)
  const int half = warp_id >> 2;        // 0 or 1
  const int sub_warp = warp_id & 3;     // 0..3
  const int row_l = half * 32 + lane;   // lane l computes pointer for row (half*32 + l)
  int idx_lane;
  if (has_preloaded) {
    idx_lane = (chunk_start + row_l < topk_len) ? preloaded_idx : -1;
  } else {
    idx_lane = (chunk_start + row_l < topk_len) ? idx_base[chunk_start + row_l] : -1;
  }
  my_idx_out = idx_lane;

  const uint8_t* data_l = nullptr;
  const uint8_t* scales_l = nullptr;
  if (idx_lane >= 0) {
    const uint8_t* page;
    uint32_t local;
    if constexpr (FAST) {
      const uint32_t page_idx = (uint32_t)idx_lane >> pbs_shift;
      local = (uint32_t)idx_lane & (uint32_t)(pbs - 1);
      page = kv_cache + (uint64_t)page_idx * stride32;
    } else {
      const int page_idx = idx_lane / pbs;
      local = idx_lane - page_idx * pbs;
      page = kv_cache + (size_t)page_idx * page_stride_bytes;
    }
    data_l = page + (uint64_t)local * mul_a;
    scales_l = page + (uint64_t)local * mul_b + add_c;
  }

  // Each warp loads 8 rows (sub_warp*8 .. sub_warp*8+7), 32 lanes x 16 B = 512 B per row
  const uint8_t* dp[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) dp[k] = shfl_ptr_swa(data_l, sub_warp * 8 + k);

  const uint64_t na_pol = SWA_NA ? l2_evict_normal_policy() : 0ull;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    d[k] = make_uint4(0u, 0u, 0u, 0u);
    if (dp[k] != nullptr) {
      const void* p = dp[k] + lane * 16;
      d[k] = SWA_NA ? ld_v4_no_allocate(p, na_pol) : ld_v4_nc(p);
    }
  }
  sc = make_uint4(0u, 0u, 0u, 0u);
  if (sub_warp == 0 && scales_l != nullptr) {
    sc = SWA_NA ? ld_v4_no_allocate(scales_l, na_pol) : ld_v4_nc(scales_l);
  }
}

__device__ __forceinline__ void gather_swa_fp8_64_store(
    uint8_t* sm_kv_fp8, uint8_t* sm_kv_sc, const uint4 (&d)[8], uint4 sc, int warp_id, int lane) {
  using KV = KVCacheTraits<ModelType::DSV4_1>;
  const int half = warp_id >> 2;
  const int sub_warp = warp_id & 3;
  const int base_row = half * 32 + sub_warp * 8;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    *reinterpret_cast<uint4*>(sm_kv_fp8 + (size_t)(base_row + k) * KV::KV_SMEM_STRIDE + lane * 16) = d[k];
  }
  if (sub_warp == 0) {
    *reinterpret_cast<uint4*>(sm_kv_sc + (size_t)(half * 32 + lane) * KV::SCALE_BYTES_PER_TOKEN) = sc;
  }
}

template <int NUM_HEADS, bool SWA_NA>
__global__ void __launch_bounds__(256, 1)
    sparse_mla_decode_dsv4_swa_ldg_kernel(
        const bf16* __restrict__ Q,
        const uint8_t* __restrict__ KV_cache,
        const int32_t* __restrict__ indices,
        bf16* __restrict__ mid_out,
        float* __restrict__ mid_lse,
        const int* __restrict__ topk_length_ptr,
        int num_tokens, int num_heads, int topk,
        int scratch_split_stride, int chunks_per_block, float sm_scale,
        size_t page_stride_bytes, size_t indices_stride_elems,
        Dsv41Pages pages) {
  using KV = KVCacheTraits<ModelType::DSV4_1>;
  constexpr int N_WARPS = 8;
  constexpr int BI = 64;
  constexpr int ENTRIES_PER_WARP = 8;
  constexpr int D_NOPE = KV::D_NOPE;
  constexpr int D_V_C = KV::D_V;
  constexpr int QUANT_TILE = KV::QUANT_TILE;
  constexpr int KV_SMEM_STRIDE = KV::KV_SMEM_STRIDE;
  constexpr int SCALE_BYTES_PER_TOKEN = KV::SCALE_BYTES_PER_TOKEN;
  constexpr int N_V_CHUNKS = D_NOPE / QUANT_TILE;  // 16
  constexpr int XV_FOLD = 4;
  constexpr int XV_WARPS = 2;
  constexpr int NT_PER_WARP_XV = 2;
  constexpr int ACC_V_STEPS = 4;
  constexpr int XV_KSTEPS = BI / 32;  // 2
  constexpr int W_FP8_STRIDE = SwaLdgSmem::W_FP8_STRIDE;  // 80
  constexpr int VALID_HPB = NUM_HEADS < HPB ? NUM_HEADS : HPB;

  const int t_idx = blockIdx.x;
  const int h_block_idx = blockIdx.y;
  const int split_idx = blockIdx.z;
  if (t_idx >= num_tokens) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gid = lane >> 2;
  const int tid = lane & 3;
  const int h_start = h_block_idx * HPB;
  const int32_t* idx_base = indices + (size_t)t_idx * indices_stride_elems;

  // Speculative index load for chunk 0 BEFORE topk_length arrives!
  const int chunk_lo = split_idx * chunks_per_block;
  const int spec_pos = chunk_lo * BI + (warp_id >> 2) * 32 + lane;
  int spec_idx = (spec_pos < topk) ? __ldg(idx_base + spec_pos) : -1;

  int topk_len = topk_length_ptr ? __ldg(topk_length_ptr + t_idx) : topk;
  topk_len = topk_len < 0 ? 0 : (topk_len > topk ? topk : topk_len);
  const int num_chunks_total = (topk_len + BI - 1) / BI;
  const int chunk_hi = min(chunk_lo + chunks_per_block, num_chunks_total);

  if (chunk_lo >= num_chunks_total) {
    if (threadIdx.x < VALID_HPB) {
      const int h = h_start + threadIdx.x;
      const size_t lse_off = (size_t)t_idx * NUM_HEADS * scratch_split_stride +
                             (size_t)h * scratch_split_stride + split_idx;
      mid_lse[lse_off] = -1e30f;
    }
    return;
  }

  extern __shared__ __align__(128) char smem_raw[];
  uint8_t* sm_q_fp8 = reinterpret_cast<uint8_t*>(smem_raw + SwaLdgSmem::OFF_Q_FP8);
  float* sm_q_sc = reinterpret_cast<float*>(smem_raw + SwaLdgSmem::OFF_Q_SC);
  uint8_t* sm_kv_fp8 = reinterpret_cast<uint8_t*>(smem_raw + SwaLdgSmem::OFF_KV_FP8);
  uint8_t* sm_kv_sc = reinterpret_cast<uint8_t*>(smem_raw + SwaLdgSmem::OFF_KV_SC);
  float* sm_warp_max = reinterpret_cast<float*>(smem_raw + SwaLdgSmem::OFF_REDUCE);
  float* sm_warp_sum = sm_warp_max + N_WARPS * HPB;
  float* sm_w_head_sc = reinterpret_cast<float*>(smem_raw + SwaLdgSmem::OFF_W_HEAD_SC);
  float* moet_amax = reinterpret_cast<float*>(smem_raw + SwaLdgSmem::OFF_SCRATCH);
  uint8_t* moet_w_all = reinterpret_cast<uint8_t*>(smem_raw + SwaLdgSmem::OFF_SCRATCH);

  const int pbs = pages.size;
  const bool interleaved = pages.interleaved;
  const bool fast_addr = ((pbs & (pbs - 1)) == 0) && ((page_stride_bytes >> 32) == 0);

  // Issue chunk 0's 64 FP8 row loads FIRST so DRAM/L2 RTT overlaps 100% with Q quantization!
  uint4 d[8];
  uint4 sc;
  int row_idx_lane = -1;
  if (fast_addr) {
    gather_swa_fp8_64_issue<SWA_NA, true>(d, sc, row_idx_lane, KV_cache, idx_base, chunk_lo * BI, topk_len,
                                          pbs, page_stride_bytes, interleaved, warp_id, lane, spec_idx, true);
  } else {
    gather_swa_fp8_64_issue<SWA_NA, false>(d, sc, row_idx_lane, KV_cache, idx_base, chunk_lo * BI, topk_len,
                                           pbs, page_stride_bytes, interleaved, warp_id, lane, spec_idx, true);
  }

  // While KV rows are in flight, quantize Q to SMEM (no trailing barrier yet).
  const bf16* q_base = Q + (size_t)t_idx * NUM_HEADS * D_NOPE + (size_t)h_start * D_NOPE;
  quantize_q_dsv41_256_nobar(sm_q_fp8, sm_q_sc, q_base, VALID_HPB);

  // Store the landed KV rows and publish Q + KV together with ONE __syncthreads()!
  gather_swa_fp8_64_store(sm_kv_fp8, sm_kv_sc, d, sc, warp_id, lane);
  __syncthreads();

  float acc_nope[ACC_V_STEPS][NT_PER_WARP_XV][4] = {0};
  float global_max[2] = {-1e30f, -1e30f};
  float global_sum[2] = {0.f, 0.f};

  for (int chunk_idx = chunk_lo; chunk_idx < chunk_hi; ++chunk_idx) {
    const int split_cand_start = chunk_idx * BI;
    const int split_cand_end = min(split_cand_start + BI, topk_len);

    // ── Stage 2 QK (exact FlashInfer helper) ──
    float qk[4] = {0.f, 0.f, 0.f, 0.f};
    qk_fp8_nope_16x8<KV>(qk, sm_q_fp8, sm_q_sc,
                         sm_kv_fp8 + (size_t)warp_id * ENTRIES_PER_WARP * KV_SMEM_STRIDE,
                         sm_kv_sc + warp_id * ENTRIES_PER_WARP * SCALE_BYTES_PER_TOKEN, lane);

    // Mask invalid cands + sm_scale * LOG2E (using already-loaded row_idx_lane via shuffle!)
    const int sub_warp = warp_id & 3;
    const int c0 = sub_warp * ENTRIES_PER_WARP + tid * 2;
    const int c1 = c0 + 1;
    const int idx0 = __shfl_sync(0xffffffffu, row_idx_lane, c0);
    const int idx1 = __shfl_sync(0xffffffffu, row_idx_lane, c1);
    const int abs_c0 = warp_id * ENTRIES_PER_WARP + tid * 2 + split_cand_start;
    const int abs_c1 = abs_c0 + 1;
    const bool valid0 = abs_c0 < split_cand_end && idx0 >= 0;
    const bool valid1 = abs_c1 < split_cand_end && idx1 >= 0;
    qk[0] = valid0 ? qk[0] * (sm_scale * LOG2E) : -1e30f;
    qk[1] = valid1 ? qk[1] * (sm_scale * LOG2E) : -1e30f;
    qk[2] = valid0 ? qk[2] * (sm_scale * LOG2E) : -1e30f;
    qk[3] = valid1 ? qk[3] * (sm_scale * LOG2E) : -1e30f;

    // Per-warp local max / sum (exact FlashInfer expressions)
    float local_max[2] = {fmaxf(qk[0], qk[1]), fmaxf(qk[2], qk[3])};
#pragma unroll
    for (int s = 2; s >= 1; s >>= 1) {
      local_max[0] = fmaxf(local_max[0], __shfl_xor_sync(0xffffffff, local_max[0], s));
      local_max[1] = fmaxf(local_max[1], __shfl_xor_sync(0xffffffff, local_max[1], s));
    }
    float p[4];
    p[0] = valid0 ? exp2f(qk[0] - local_max[0]) : 0.f;
    p[1] = valid1 ? exp2f(qk[1] - local_max[0]) : 0.f;
    p[2] = valid0 ? exp2f(qk[2] - local_max[1]) : 0.f;
    p[3] = valid1 ? exp2f(qk[3] - local_max[1]) : 0.f;
    float local_sum[2] = {p[0] + p[1], p[2] + p[3]};
#pragma unroll
    for (int s = 2; s >= 1; s >>= 1) {
      local_sum[0] += __shfl_xor_sync(0xffffffff, local_sum[0], s);
      local_sum[1] += __shfl_xor_sync(0xffffffff, local_sum[1], s);
    }

    // Cross-warp reduce (1 barrier instead of 2; exact w = 0..7 order + compiler fence)
    if (tid == 0) {
      sm_warp_max[warp_id * HPB + gid] = local_max[0];
      sm_warp_max[warp_id * HPB + gid + 8] = local_max[1];
      sm_warp_sum[warp_id * HPB + gid] = local_sum[0];
      sm_warp_sum[warp_id * HPB + gid + 8] = local_sum[1];
    }
    __syncthreads();

    float block_local_max0, block_local_max1, block_local_sum0, block_local_sum1;
#pragma unroll
    for (int half = 0; half < 2; half++) {
      const int h = gid + half * 8;
      float wmax[N_WARPS], wsum[N_WARPS];
#pragma unroll
      for (int w = 0; w < N_WARPS; w++) {
        wmax[w] = sm_warp_max[w * HPB + h];
        wsum[w] = sm_warp_sum[w * HPB + h];
      }
      float bmax = -1e30f;
#pragma unroll
      for (int w = 0; w < N_WARPS; w++) bmax = fmaxf(bmax, wmax[w]);
      float bsum = 0.f;
#pragma unroll
      for (int w = 0; w < N_WARPS; w++) bsum += wsum[w] * exp2f(wmax[w] - bmax);
      asm volatile("" : "+f"(bmax));
      asm volatile("" : "+f"(bsum));
      if (half == 0) {
        block_local_max0 = bmax;
        block_local_sum0 = bsum;
      } else {
        block_local_max1 = bmax;
        block_local_sum1 = bsum;
      }
    }

    // Online softmax update
    float new_gmax0 = fmaxf(global_max[0], block_local_max0);
    float new_gmax1 = fmaxf(global_max[1], block_local_max1);
    const float alpha0 = (global_max[0] > -1e29f) ? exp2f(global_max[0] - new_gmax0) : 0.f;
    const float alpha1 = (global_max[1] > -1e29f) ? exp2f(global_max[1] - new_gmax1) : 0.f;
    const float block_rescale0 = exp2f(block_local_max0 - new_gmax0);
    const float block_rescale1 = exp2f(block_local_max1 - new_gmax1);
    const float warp_rescale0 = exp2f(local_max[0] - new_gmax0);
    const float warp_rescale1 = exp2f(local_max[1] - new_gmax1);

    if (chunk_idx > chunk_lo) {
#pragma unroll
      for (int vs = 0; vs < ACC_V_STEPS; vs++) {
#pragma unroll
        for (int nt = 0; nt < NT_PER_WARP_XV; nt++) {
          acc_nope[vs][nt][0] *= alpha0;
          acc_nope[vs][nt][1] *= alpha0;
          acc_nope[vs][nt][2] *= alpha1;
          acc_nope[vs][nt][3] *= alpha1;
        }
      }
      global_sum[0] = global_sum[0] * alpha0 + block_local_sum0 * block_rescale0;
      global_sum[1] = global_sum[1] * alpha1 + block_local_sum1 * block_rescale1;
    } else {
      global_sum[0] = block_local_sum0 * block_rescale0;
      global_sum[1] = block_local_sum1 * block_rescale1;
    }
    global_max[0] = new_gmax0;
    global_max[1] = new_gmax1;

    float w_pre[4] = {p[0] * warp_rescale0, p[1] * warp_rescale0,
                      p[2] * warp_rescale1, p[3] * warp_rescale1};

    // ── Stage 3 NoPE FP8 amax (warp-shuffle + smem partials, ZERO atomicMax) ──
    const int cand_e0 = warp_id * ENTRIES_PER_WARP + tid * 2;
    const int cand_e1 = cand_e0 + 1;
    const uint4 scw0 = *reinterpret_cast<const uint4*>(sm_kv_sc + (size_t)cand_e0 * SCALE_BYTES_PER_TOKEN);
    const uint4 scw1 = *reinterpret_cast<const uint4*>(sm_kv_sc + (size_t)cand_e1 * SCALE_BYTES_PER_TOKEN);
    auto scale_byte = [](const uint4& w, int vc) -> uint8_t {
      const uint32_t word = vc < 4 ? w.x : (vc < 8 ? w.y : (vc < 12 ? w.z : w.w));
      return static_cast<uint8_t>(word >> (8 * (vc & 3)));
    };
    {
      float m0[N_V_CHUNKS], m1[N_V_CHUNKS];
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) {
        const float vsc0 = fp32_from_exponent_byte(scale_byte(scw0, vc));
        const float vsc1 = fp32_from_exponent_byte(scale_byte(scw1, vc));
        m0[vc] = fmaxf(fabsf(w_pre[0] * vsc0), fabsf(w_pre[1] * vsc1));
        m1[vc] = fmaxf(fabsf(w_pre[2] * vsc0), fabsf(w_pre[3] * vsc1));
      }
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) m0[vc] = fmaxf(m0[vc], __shfl_xor_sync(0xffffffff, m0[vc], 1));
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) m1[vc] = fmaxf(m1[vc], __shfl_xor_sync(0xffffffff, m1[vc], 1));
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) m0[vc] = fmaxf(m0[vc], __shfl_xor_sync(0xffffffff, m0[vc], 2));
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) m1[vc] = fmaxf(m1[vc], __shfl_xor_sync(0xffffffff, m1[vc], 2));
      if (tid == 0) {
#pragma unroll
        for (int vc = 0; vc < N_V_CHUNKS; vc++) {
          moet_amax[(vc * HPB + gid) * N_WARPS + warp_id] = m0[vc];
          moet_amax[(vc * HPB + gid + 8) * N_WARPS + warp_id] = m1[vc];
        }
      }
    }
    __syncthreads();

    // 256 threads == N_V_CHUNKS * HPB: 1 head-scale per thread, two float4 loads of 8 warp partials
    {
      const int i = threadIdx.x;
      const float4 p0 = *reinterpret_cast<const float4*>(&moet_amax[(size_t)i * N_WARPS]);
      const float4 p1 = *reinterpret_cast<const float4*>(&moet_amax[(size_t)i * N_WARPS + 4]);
      const float m_a = fmaxf(fmaxf(p0.x, p0.y), fmaxf(p0.z, p0.w));
      const float m_b = fmaxf(fmaxf(p1.x, p1.y), fmaxf(p1.z, p1.w));
      sm_w_head_sc[i] = fmaxf(fmaxf(m_a, m_b), 1e-10f) / FP8_MAX;
    }
    __syncthreads();

    // Quantize ALL 16 scale groups into moet_w_all (aliased onto dead moet_amax) before ONE barrier
    {
      float si0[N_V_CHUNKS], si1[N_V_CHUNKS];
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) {
        si0[vc] = 1.f / sm_w_head_sc[vc * HPB + gid];
        si1[vc] = 1.f / sm_w_head_sc[vc * HPB + gid + 8];
      }
#pragma unroll
      for (int vc = 0; vc < N_V_CHUNKS; vc++) {
        uint8_t* sm_w_fp8 = moet_w_all + (size_t)vc * HPB * W_FP8_STRIDE;
        const float vsc0 = fp32_from_exponent_byte(scale_byte(scw0, vc));
        const float vsc1 = fp32_from_exponent_byte(scale_byte(scw1, vc));
        __nv_fp8_e4m3 f00(fmaxf(FP8_MIN, fminf(FP8_MAX, w_pre[0] * vsc0 * si0[vc])));
        __nv_fp8_e4m3 f01(fmaxf(FP8_MIN, fminf(FP8_MAX, w_pre[1] * vsc1 * si0[vc])));
        __nv_fp8_e4m3 f10(fmaxf(FP8_MIN, fminf(FP8_MAX, w_pre[2] * vsc0 * si1[vc])));
        __nv_fp8_e4m3 f11(fmaxf(FP8_MIN, fminf(FP8_MAX, w_pre[3] * vsc1 * si1[vc])));
        sm_w_fp8[(size_t)gid * W_FP8_STRIDE + cand_e0] = f00.__x;
        sm_w_fp8[(size_t)gid * W_FP8_STRIDE + cand_e1] = f01.__x;
        sm_w_fp8[(size_t)(gid + 8) * W_FP8_STRIDE + cand_e0] = f10.__x;
        sm_w_fp8[(size_t)(gid + 8) * W_FP8_STRIDE + cand_e1] = f11.__x;
      }
    }
    __syncthreads();

    // ── Phase 4 FP8 MMA: 4 steps x LDSM.16.MT88.4 paired 16x16 (ZERO intermediate barriers!) ──
#pragma unroll
    for (int vs = 0; vs < ACC_V_STEPS; vs++) {
      const int vc = vs * XV_FOLD + (warp_id / XV_WARPS);
      uint8_t* sm_w_fp8 = moet_w_all + (size_t)vc * HPB * W_FP8_STRIDE;
      const float sc0 = sm_w_head_sc[vc * HPB + gid];
      const float sc1 = sm_w_head_sc[vc * HPB + gid + 8];
      const int dim = vc * QUANT_TILE + (warp_id % XV_WARPS) * 16;
      float xv[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      pv_fp8_b_transpose_pair_16x16_swa<KV_SMEM_STRIDE, W_FP8_STRIDE, XV_KSTEPS>(
          xv, sm_w_fp8, sm_kv_fp8, dim, lane);
#pragma unroll
      for (int nt = 0; nt < NT_PER_WARP_XV; nt++) {
        acc_nope[vs][nt][0] += xv[nt][0] * sc0;
        acc_nope[vs][nt][1] += xv[nt][1] * sc0;
        acc_nope[vs][nt][2] += xv[nt][2] * sc1;
        acc_nope[vs][nt][3] += xv[nt][3] * sc1;
      }
    }

    // Multi-chunk continuation (only taken when cpb > 1, e.g. T=64): overlap next KV loads before sync
    if (chunk_idx + 1 < chunk_hi) {
      const int next_start = (chunk_idx + 1) * BI;
      if (fast_addr) {
        gather_swa_fp8_64_issue<SWA_NA, true>(d, sc, row_idx_lane, KV_cache, idx_base, next_start, topk_len,
                                              pbs, page_stride_bytes, interleaved, warp_id, lane, -1, false);
      } else {
        gather_swa_fp8_64_issue<SWA_NA, false>(d, sc, row_idx_lane, KV_cache, idx_base, next_start, topk_len,
                                               pbs, page_stride_bytes, interleaved, warp_id, lane, -1, false);
      }
      __syncthreads();  // ensure all warps finished reading old sm_kv_fp8 / moet_w_all
      gather_swa_fp8_64_store(sm_kv_fp8, sm_kv_sc, d, sc, warp_id, lane);
      __syncthreads();  // publish new sm_kv_fp8 / sm_kv_sc
    }
  }

  // ── Write per-split partial output + LSE (exact FlashInfer layout & arithmetic) ──
  const float inv_g0 = (global_sum[0] > 0.f) ? (1.f / global_sum[0]) : 0.f;
  const float inv_g1 = (global_sum[1] > 0.f) ? (1.f / global_sum[1]) : 0.f;
  const size_t mid_o_base =
      ((size_t)t_idx * NUM_HEADS + h_start) * (size_t)scratch_split_stride * D_V_C +
      (size_t)split_idx * D_V_C;

#pragma unroll
  for (int vs = 0; vs < ACC_V_STEPS; vs++) {
#pragma unroll
    for (int nt = 0; nt < NT_PER_WARP_XV; nt++) {
      const int vc = vs * XV_FOLD + (warp_id / XV_WARPS);
      const int d0 = vc * QUANT_TILE + (warp_id % XV_WARPS) * 16 + nt * 8 + tid * 2;
      const __nv_bfloat162 pair_lo =
          __floats2bfloat162_rn(acc_nope[vs][nt][0] * inv_g0, acc_nope[vs][nt][1] * inv_g0);
      const __nv_bfloat162 pair_hi =
          __floats2bfloat162_rn(acc_nope[vs][nt][2] * inv_g1, acc_nope[vs][nt][3] * inv_g1);
      *reinterpret_cast<__nv_bfloat162*>(
          &mid_out[mid_o_base + (size_t)gid * scratch_split_stride * D_V_C + d0]) = pair_lo;
      if constexpr (VALID_HPB > 8) {
        *reinterpret_cast<__nv_bfloat162*>(
            &mid_out[mid_o_base + (size_t)(gid + 8) * scratch_split_stride * D_V_C + d0]) = pair_hi;
      }
    }
  }
  if (warp_id == 0 && tid == 0) {
    const float lse0 = (global_sum[0] > 0.f) ? (log2f(global_sum[0]) + global_max[0]) : -1e30f;
    const float lse1 = (global_sum[1] > 0.f) ? (log2f(global_sum[1]) + global_max[1]) : -1e30f;
    const size_t lse_base =
        (size_t)t_idx * NUM_HEADS * scratch_split_stride + (size_t)h_start * scratch_split_stride;
    mid_lse[lse_base + (size_t)gid * scratch_split_stride + split_idx] = lse0;
    if constexpr (VALID_HPB > 8) {
      mid_lse[lse_base + (size_t)(gid + 8) * scratch_split_stride + split_idx] = lse1;
    }
  }
}

template <int NUM_HEADS, int D_V_VAL, int BLOCK_THREADS, int DIMS_PER_THREAD, int MAX_SPLITS>
static __global__ void __launch_bounds__(BLOCK_THREADS, 8)
    sparse_mla_decode_dsv4_merge_hoisted_swa_kernel(
        const bf16* __restrict__ mid_out, const float* __restrict__ mid_lse,
        bf16* __restrict__ output, float* __restrict__ out_lse,
        const float* __restrict__ attn_sink, int num_tokens, int num_splits,
        int num_heads, int mid_heads, size_t stride_out_lse, float lse_scale) {
  constexpr int VECS_PER_THREAD = DIMS_PER_THREAD / 8;
  const int q_heads = (NUM_HEADS == 0) ? num_heads : NUM_HEADS;
  const int m_heads = (NUM_HEADS == 0) ? mid_heads : NUM_HEADS;
  const int t_idx = blockIdx.x, h = blockIdx.y;
  if (t_idx >= num_tokens || h >= q_heads) return;
  const int tid = threadIdx.x;

  __shared__ float sm_lse[MAX_SPLITS];
  __shared__ float sm_gmax;
  __shared__ float sm_inv_gsum;
  __shared__ float sm_glse;

  const float* lse_ptr = mid_lse + (size_t)t_idx * m_heads * num_splits + (size_t)h * num_splits;
  const bf16* mid_base = mid_out + ((size_t)t_idx * m_heads + h) * (size_t)num_splits * D_V_VAL;
  bf16* out_ptr = output + ((size_t)t_idx * q_heads + h) * D_V_VAL;
  const int dim_base = tid * DIMS_PER_THREAD;

  const float sink_raw = (attn_sink != nullptr) ? __ldg(attn_sink + h) : 0.f;
  uint4 rows[MAX_SPLITS][VECS_PER_THREAD];
#pragma unroll
  for (int sp = 0; sp < MAX_SPLITS; sp++) {
    if (sp < num_splits) {
      const bf16* row_base = mid_base + (size_t)sp * D_V_VAL + dim_base;
#pragma unroll
      for (int v = 0; v < VECS_PER_THREAD; v++) rows[sp][v] = *reinterpret_cast<const uint4*>(row_base + v * 8);
    }
  }
  for (int sp = tid; sp < num_splits; sp += BLOCK_THREADS) sm_lse[sp] = lse_ptr[sp];
  __syncthreads();

  if (tid < 32) {
    float local_max = -1e30f;
    for (int sp = tid; sp < num_splits; sp += 32) local_max = fmaxf(local_max, sm_lse[sp]);
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, s));
    float gmax = (local_max > -1e29f) ? local_max : 0.f;
    float sink_log2 = 0.f;
    if (attn_sink != nullptr) {
      sink_log2 = sink_raw * LOG2E;
      gmax = local_max > -1e29f ? fmaxf(gmax, sink_log2) : sink_log2;
    }
    float local_sum = 0.f;
    for (int sp = tid; sp < num_splits; sp += 32) {
      float lse_sp = sm_lse[sp];
      if (lse_sp > -1e29f) local_sum += exp2f(lse_sp - gmax);
    }
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) local_sum += __shfl_xor_sync(0xffffffff, local_sum, s);
    if (tid == 0) {
      float total_sum = local_sum;
      if (attn_sink != nullptr) total_sum += exp2f(sink_log2 - gmax);
      sm_gmax = gmax;
      sm_inv_gsum = (total_sum > 0.f) ? (1.f / total_sum) : 0.f;
      sm_glse = (total_sum > 0.f) ? (log2f(total_sum) + gmax) : -INFINITY;
    }
  }
  __syncthreads();
  const float global_max = sm_gmax;
  const float inv_global_sum = sm_inv_gsum;

  float acc[DIMS_PER_THREAD];
#pragma unroll
  for (int d = 0; d < DIMS_PER_THREAD; d++) acc[d] = 0.f;
#pragma unroll
  for (int sp = 0; sp < MAX_SPLITS; sp++) {
    if (sp >= num_splits) break;
    float lse_sp = sm_lse[sp];
    if (lse_sp <= -1e29f) continue;
    const float weight = exp2f(lse_sp - global_max);
#pragma unroll
    for (int v = 0; v < VECS_PER_THREAD; v++) {
      const uint4 packed = rows[sp][v];
      const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
      for (int p = 0; p < 4; p++) {
        const float2 f = __bfloat1622float2(pairs[p]);
        acc[v * 8 + p * 2 + 0] += weight * f.x;
        acc[v * 8 + p * 2 + 1] += weight * f.y;
      }
    }
  }
#pragma unroll
  for (int v = 0; v < VECS_PER_THREAD; v++) {
    uint4 packed;
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int p = 0; p < 4; p++) {
      pairs[p] = __floats2bfloat162_rn(acc[v * 8 + p * 2 + 0] * inv_global_sum,
                                       acc[v * 8 + p * 2 + 1] * inv_global_sum);
    }
    *reinterpret_cast<uint4*>(out_ptr + dim_base + v * 8) = packed;
  }
  if (out_lse != nullptr && tid == 0) {
    out_lse[(size_t)t_idx * stride_out_lse + h] = scale_output_lse(sm_glse, lse_scale);
  }
}


}  // namespace flashinfer::sparse_mla_sm120

// ------------------------------------------------------------------------------------------------- host side
namespace {

using namespace flashinfer::sparse_mla_sm120;

constexpr ModelType kModel = ModelType::DSV4_1;
constexpr int kHeads = 16;  // the TP4 rank of DeepSeek-V4.1-Flash: the NUM_HEADS=16 instantiation FlashInfer serves
constexpr int kMaxSplits = 16;

struct PagedLayout {
  int page_block_size;
  size_t stride_block;
};

// attention_binding.cu's parse_paged_kv_layout for the 2-4D uint8 caches vLLM passes ([blocks, page, 1, bytes]).
PagedLayout parse_layout(const torch::Tensor& kv, int bpt, const char* name) {
  TORCH_CHECK(kv.scalar_type() == torch::kUInt8 && kv.dim() >= 2 && kv.dim() <= 4, name, ": uint8, 2-4D");
  TORCH_CHECK(kv.stride(-1) == 1 && kv.stride(0) % 16 == 0, name, ": contiguous rows, 16 B block stride");
  if (kv.dim() == 2) {
    TORCH_CHECK(kv.size(1) % bpt == 0, name, ": block width / bytes_per_token");
    return {int(kv.size(1) / bpt), size_t(kv.stride(0))};
  }
  int axis = 1;
  if (kv.dim() == 4) {
    TORCH_CHECK(kv.size(1) == 1 || kv.size(2) == 1, name, ": singleton KV-head axis");
    axis = kv.size(1) == 1 ? 2 : 1;
  }
  TORCH_CHECK(kv.size(-1) >= bpt && kv.stride(axis) == bpt, name, ": tightly packed ", bpt, "-byte rows");
  TORCH_CHECK(kv.stride(0) >= kv.size(axis) * kv.stride(axis), name, ": block stride");
  return {int(kv.size(axis)), size_t(kv.stride(0))};
}

// The restructured XV phase's buffers after the plan's shared memory (the kernel lays them out from the same
// constants: gen_spec_kernel.py's SMEM_BLOCK).
constexpr size_t extra_smem_bytes(size_t plan_shared_bytes) {
  using Cfg = DecodeTileCfg<kModel, true>;
  using KV = KVCacheTraits<kModel>;
  const size_t w_offset = (plan_shared_bytes + 127) / 128 * 128;
  const size_t w_bytes = (size_t)(KV::D_NOPE / KV::QUANT_TILE) * HPB * (Cfg::BI + 16);
  const size_t amax_bytes = (size_t)(KV::D_NOPE / KV::QUANT_TILE) * HPB * Cfg::N_WARPS * sizeof(float);
  return w_offset + w_bytes + amax_bytes - plan_shared_bytes;
}

template <bool EXTRA_NA>
void launch_impl(const execution::AttentionParams& p, int head_blocks, int block_threads, int plan_smem_bytes,
                 bool hoisted_merge, cudaStream_t stream) {
  using S = LdgMixedCacheDecodeSchedule<EXTRA_NA>;
  auto kernel = sparse_mla_decode_dsv4_spec_kernel<kModel, kHeads, S>;
  // the plan's shared bytes must be the schedule's layout total: the kernel places its extra buffers at that offset
  using Layout = Fp8DecodeSharedLayout<kModel, true>;
  constexpr size_t kRawOffset = Layout::OFF_W_FP8 + Layout::W_FP8_SLOTS * Layout::SMEM_W_FP8_BUF;
  constexpr size_t kLayoutTotal = S::template Layout<kRawOffset>::TOTAL_BYTES;
  TORCH_CHECK((size_t)plan_smem_bytes == kLayoutTotal, "sparse MLA decode: the plan's shared bytes ", plan_smem_bytes,
              " differ from the mixed schedule's layout ", kLayoutTotal);
  const int smem_bytes = (int)(kLayoutTotal + extra_smem_bytes(kLayoutTotal));
  static bool attr_set = false;
  if (!attr_set) {
    TORCH_CHECK(execution::validate_mixed_smem(kernel, smem_bytes) == cudaSuccess, "mixed schedule shared memory");
    cudaFuncAttributes fa{};
    TORCH_CHECK(cudaFuncGetAttributes(&fa, kernel) == cudaSuccess);
    TORCH_CHECK((long long)fa.numRegs * block_threads >=
                    (long long)S::GROUP_THREADS * (S::MATH_REGS + S::CONVERT_REGS + S::LDG_GATHER_REGS),
                "sparse MLA decode: the launch allocates ", fa.numRegs, " registers per thread; the roles need ",
                S::MATH_REGS, " + ", S::CONVERT_REGS, " + ", S::LDG_GATHER_REGS, " per group of ", S::GROUP_THREADS);
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess);
    attr_set = true;
  }
  kernel<<<dim3(p.num_tokens, head_blocks, p.allocated_splits), dim3(block_threads), smem_bytes, stream>>>(
      p.q, p.kv, p.indices, p.mid_out, p.mid_lse, p.topk_length, p.extra_kv, p.extra_indices, p.extra_topk_length,
      p.extra_topk, p.extra_page_size, p.extra_page_stride_bytes, p.num_tokens, kHeads, p.topk, p.allocated_splits,
      p.chunks_per_block, p.sm_scale, p.page_stride_bytes, p.indices_stride_elems, p.extra_indices_stride_elems,
      Dsv41Pages{p.page_size, p.interleaved_scales});
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "sparse MLA decode launch: ", cudaGetErrorString(e));
  constexpr int MERGE_THREADS = 64;
  if (hoisted_merge) {
    auto merge = sparse_mla_decode_dsv4_merge_hoisted_kernel<kHeads, KVCacheTraits<kModel>::D_V, MERGE_THREADS,
                                                             KVCacheTraits<kModel>::D_V / MERGE_THREADS, kMaxSplits>;
    merge<<<dim3(p.num_tokens, kHeads), dim3(MERGE_THREADS), 0, stream>>>(
        p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, p.allocated_splits, kHeads,
        head_blocks * HPB, p.out_lse_stride_elems, p.lse_scale);
  } else {
    auto merge = sparse_mla_decode_dsv4_merge_kernel<kHeads, KVCacheTraits<kModel>::D_V, MERGE_THREADS,
                                                     KVCacheTraits<kModel>::D_V / MERGE_THREADS>;
    merge<<<dim3(p.num_tokens, kHeads), dim3(MERGE_THREADS), size_t(p.allocated_splits) * sizeof(float), stream>>>(
        p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, p.allocated_splits, kHeads,
        head_blocks * HPB, p.out_lse_stride_elems, p.lse_scale);
  }
  e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "sparse MLA merge launch: ", cudaGetErrorString(e));
}

void launch(const execution::AttentionParams& p, int head_blocks, int block_threads, int plan_smem_bytes,
            bool hoisted_merge, bool extra_na, cudaStream_t stream) {
  if (extra_na) {
    launch_impl<true>(p, head_blocks, block_threads, plan_smem_bytes, hoisted_merge, stream);
  } else {
    launch_impl<false>(p, head_blocks, block_threads, plan_smem_bytes, hoisted_merge, stream);
  }
}

template <bool SWA_NA>
void launch_swa_impl(const execution::AttentionParams& p, bool hoisted_merge, cudaStream_t stream) {
  auto kernel = sparse_mla_decode_dsv4_swa_ldg_kernel<kHeads, SWA_NA>;
  constexpr int smem_bytes = (int)SwaLdgSmem::TOTAL_BYTES;
  static bool attr_set = false;
  if (!attr_set) {
    TORCH_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess);
    attr_set = true;
  }
  kernel<<<dim3(p.num_tokens, 1, p.allocated_splits), dim3(256), smem_bytes, stream>>>(
      p.q, p.kv, p.indices, p.mid_out, p.mid_lse, p.topk_length,
      p.num_tokens, kHeads, p.topk, p.allocated_splits, p.chunks_per_block, p.sm_scale,
      p.page_stride_bytes, p.indices_stride_elems, Dsv41Pages{p.page_size, p.interleaved_scales});
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "sparse MLA SWA decode launch: ", cudaGetErrorString(e));

  constexpr int MERGE_THREADS = 64;
  constexpr int D_V_VAL = KVCacheTraits<kModel>::D_V;
  if (hoisted_merge) {
    if (p.allocated_splits <= 4) {
      auto merge = sparse_mla_decode_dsv4_merge_hoisted_swa_kernel<kHeads, D_V_VAL, MERGE_THREADS, D_V_VAL / MERGE_THREADS, 4>;
      merge<<<dim3(p.num_tokens, kHeads), dim3(MERGE_THREADS), 0, stream>>>(
          p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, p.allocated_splits,
          kHeads, HPB, p.out_lse_stride_elems, p.lse_scale);
    } else {
      auto merge = sparse_mla_decode_dsv4_merge_hoisted_swa_kernel<kHeads, D_V_VAL, MERGE_THREADS, D_V_VAL / MERGE_THREADS, kMaxSplits>;
      merge<<<dim3(p.num_tokens, kHeads), dim3(MERGE_THREADS), 0, stream>>>(
          p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, p.allocated_splits,
          kHeads, HPB, p.out_lse_stride_elems, p.lse_scale);
    }
  } else {
    auto merge = sparse_mla_decode_dsv4_merge_kernel<kHeads, D_V_VAL, MERGE_THREADS, D_V_VAL / MERGE_THREADS>;
    merge<<<dim3(p.num_tokens, kHeads), dim3(MERGE_THREADS), size_t(p.allocated_splits) * sizeof(float), stream>>>(
        p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, p.num_tokens, p.allocated_splits,
        kHeads, HPB, p.out_lse_stride_elems, p.lse_scale);
  }
  e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "sparse MLA SWA merge launch: ", cudaGetErrorString(e));
}


}  // namespace

// The decode-dsv4 binding's argument derivation (attention_binding.cu) for DSV4_1 / 16 heads / the mixed cache
// (extra_fp4), then the decode kernel with the load-based gather and the merge. `plan_*`: the resolved plan's cpb,
// scratch_split_stride (chunk_capacity = the launched splits), block_threads and shared_bytes (plan.inspect()).
void sparse_mla_decode_ldg(torch::Tensor q, torch::Tensor kv_cache, torch::Tensor indices, torch::Tensor mid_out,
                           torch::Tensor mid_lse, torch::Tensor output, torch::Tensor out_lse, int64_t num_splits,
                           double sm_scale, c10::optional<torch::Tensor> topk_length,
                           c10::optional<torch::Tensor> attn_sink, torch::Tensor extra_kv_cache,
                           torch::Tensor extra_indices, c10::optional<torch::Tensor> extra_topk_length,
                           bool interleaved, double lse_scale, int64_t plan_cpb, int64_t plan_block_threads,
                           int64_t plan_shared_bytes, bool hoisted_merge, bool extra_na = false) {
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.dim() == 3 && q.size(1) == kHeads && q.size(2) == 512 &&
              q.is_contiguous(), "q [tokens, 16, 512] bf16 expected");
  const int num_tokens = (int)q.size(0);
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 && indices.dim() == 2 && indices.size(0) == num_tokens &&
              indices.stride(1) == 1);
  TORCH_CHECK(output.scalar_type() == torch::kBFloat16 && output.sizes() == q.sizes() && output.is_contiguous());
  TORCH_CHECK(out_lse.scalar_type() == torch::kFloat32 && out_lse.dim() == 2 && out_lse.stride(1) == 1);
  TORCH_CHECK(mid_out.scalar_type() == torch::kBFloat16 && mid_out.is_contiguous() &&
              mid_lse.scalar_type() == torch::kFloat32 && mid_lse.is_contiguous());
  TORCH_CHECK(num_splits >= 1 && num_splits <= kMaxSplits, "1-16 splits expected, got ", num_splits);
  TORCH_CHECK(mid_out.numel() >= (int64_t)num_tokens * kHeads * num_splits * 512 &&
              mid_lse.numel() >= (int64_t)num_tokens * kHeads * num_splits);
  constexpr int kMixedThreads = DecodeTileCfg<kModel, true>::block_threads<LdgMixedCacheDecodeSchedule<false>>();
  TORCH_CHECK(plan_block_threads == kMixedThreads, "mixed schedule block threads");
  const int bpt = bytes_per_token(kModel);  // 528
  const PagedLayout kv = parse_layout(kv_cache, bpt, "kv_cache");
  TORCH_CHECK(extra_indices.scalar_type() == torch::kInt32 && extra_indices.dim() == 2 &&
              extra_indices.size(0) == num_tokens && extra_indices.stride(1) == 1);
  const PagedLayout ex = parse_layout(extra_kv_cache, Dsv41Fp4Layout::BYTES_PER_TOKEN, "extra_kv_cache");
  if (topk_length.has_value()) TORCH_CHECK(topk_length->scalar_type() == torch::kInt32 && topk_length->numel() >= num_tokens);
  if (extra_topk_length.has_value())
    TORCH_CHECK(extra_topk_length->scalar_type() == torch::kInt32 && extra_topk_length->numel() >= num_tokens);
  if (attn_sink.has_value()) TORCH_CHECK(attn_sink->scalar_type() == torch::kFloat32 && attn_sink->numel() >= kHeads);

  execution::AttentionParams p{};
  p.num_heads = kHeads;
  p.topk = (int)indices.size(1);
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.kv = static_cast<const uint8_t*>(kv_cache.data_ptr());
  p.indices = indices.data_ptr<int32_t>();
  p.mid_out = reinterpret_cast<bf16*>(mid_out.data_ptr());
  p.mid_lse = mid_lse.data_ptr<float>();
  p.topk_length = topk_length.has_value() ? topk_length->data_ptr<int32_t>() : nullptr;
  p.output = reinterpret_cast<bf16*>(output.data_ptr());
  p.out_lse = out_lse.data_ptr<float>();
  p.attn_sink = attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
  p.extra_kv = static_cast<const uint8_t*>(extra_kv_cache.data_ptr());
  p.extra_indices = extra_indices.data_ptr<int32_t>();
  p.extra_topk_length = extra_topk_length.has_value() ? extra_topk_length->data_ptr<int32_t>() : nullptr;
  p.extra_topk = (int)extra_indices.size(1);
  p.extra_page_size = ex.page_block_size;
  p.extra_page_stride_bytes = ex.stride_block;
  p.num_tokens = num_tokens;
  p.allocated_splits = (int)num_splits;
  p.chunks_per_block = (int)plan_cpb;
  p.sm_scale = (float)sm_scale;
  p.page_stride_bytes = kv.stride_block;
  p.indices_stride_elems = (size_t)indices.stride(0);
  p.extra_indices_stride_elems = (size_t)extra_indices.stride(0);
  p.out_lse_stride_elems = (size_t)out_lse.stride(0);
  p.page_size = kv.page_block_size;
  p.extra_fp4 = true;
  p.lse_scale = (float)lse_scale;
  p.interleaved_scales = interleaved;
  launch(p, /*head_blocks=*/1, (int)plan_block_threads, (int)plan_shared_bytes, hoisted_merge, extra_na,
         c10::cuda::getCurrentCUDAStream());
}

void sparse_mla_decode_ldg_swa(
    torch::Tensor q, torch::Tensor kv_cache, torch::Tensor indices, torch::Tensor mid_out,
    torch::Tensor mid_lse, torch::Tensor output, torch::Tensor out_lse, int64_t num_splits,
    double sm_scale, c10::optional<torch::Tensor> topk_length,
    c10::optional<torch::Tensor> attn_sink, bool interleaved, double lse_scale,
    int64_t plan_cpb, bool hoisted_merge, bool swa_na = false) {
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.dim() == 3 && q.size(1) == kHeads && q.size(2) == 512 &&
              q.is_contiguous(), "q [tokens, 16, 512] bf16 expected");
  const int num_tokens = (int)q.size(0);
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 && indices.dim() == 2 && indices.size(0) == num_tokens &&
              indices.stride(1) == 1);
  TORCH_CHECK(output.scalar_type() == torch::kBFloat16 && output.sizes() == q.sizes() && output.is_contiguous());
  TORCH_CHECK(out_lse.scalar_type() == torch::kFloat32 && out_lse.dim() == 2 && out_lse.stride(1) == 1);
  TORCH_CHECK(mid_out.scalar_type() == torch::kBFloat16 && mid_out.is_contiguous() &&
              mid_lse.scalar_type() == torch::kFloat32 && mid_lse.is_contiguous());
  TORCH_CHECK(num_splits >= 1 && num_splits <= kMaxSplits, "1-16 splits expected, got ", num_splits);
  TORCH_CHECK(mid_out.numel() >= (int64_t)num_tokens * kHeads * num_splits * 512 &&
              mid_lse.numel() >= (int64_t)num_tokens * kHeads * num_splits);
  const int bpt = bytes_per_token(kModel);  // 528
  const PagedLayout kv = parse_layout(kv_cache, bpt, "kv_cache");
  if (topk_length.has_value()) TORCH_CHECK(topk_length->scalar_type() == torch::kInt32 && topk_length->numel() >= num_tokens);
  if (attn_sink.has_value()) TORCH_CHECK(attn_sink->scalar_type() == torch::kFloat32 && attn_sink->numel() >= kHeads);

  execution::AttentionParams p{};
  p.num_heads = kHeads;
  p.topk = (int)indices.size(1);
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.kv = static_cast<const uint8_t*>(kv_cache.data_ptr());
  p.indices = indices.data_ptr<int32_t>();
  p.mid_out = reinterpret_cast<bf16*>(mid_out.data_ptr());
  p.mid_lse = mid_lse.data_ptr<float>();
  p.topk_length = topk_length.has_value() ? topk_length->data_ptr<int32_t>() : nullptr;
  p.output = reinterpret_cast<bf16*>(output.data_ptr());
  p.out_lse = out_lse.data_ptr<float>();
  p.attn_sink = attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr;
  p.num_tokens = num_tokens;
  p.allocated_splits = (int)num_splits;
  p.chunks_per_block = (int)plan_cpb;
  p.sm_scale = (float)sm_scale;
  p.page_stride_bytes = kv.stride_block;
  p.indices_stride_elems = (size_t)indices.stride(0);
  p.out_lse_stride_elems = (size_t)out_lse.stride(0);
  p.page_size = kv.page_block_size;
  p.extra_fp4 = false;
  p.lse_scale = (float)lse_scale;
  p.interleaved_scales = interleaved;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (swa_na) {
    launch_swa_impl<true>(p, hoisted_merge, stream);
  } else {
    launch_swa_impl<false>(p, hoisted_merge, stream);
  }
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_mla_decode_ldg", &sparse_mla_decode_ldg,
        py::arg("q"), py::arg("kv_cache"), py::arg("indices"), py::arg("mid_out"), py::arg("mid_lse"),
        py::arg("output"), py::arg("out_lse"), py::arg("num_splits"), py::arg("sm_scale"),
        py::arg("topk_length"), py::arg("attn_sink"), py::arg("extra_kv_cache"), py::arg("extra_indices"),
        py::arg("extra_topk_length"), py::arg("interleaved"), py::arg("lse_scale"), py::arg("plan_cpb"),
        py::arg("plan_block_threads"), py::arg("plan_shared_bytes"), py::arg("hoisted_merge"),
        py::arg("extra_na") = false);
  m.def("sparse_mla_decode_ldg_swa", &sparse_mla_decode_ldg_swa,
        py::arg("q"), py::arg("kv_cache"), py::arg("indices"), py::arg("mid_out"), py::arg("mid_lse"),
        py::arg("output"), py::arg("out_lse"), py::arg("num_splits"), py::arg("sm_scale"),
        py::arg("topk_length"), py::arg("attn_sink"), py::arg("interleaved"), py::arg("lse_scale"),
        py::arg("plan_cpb"), py::arg("hoisted_merge"), py::arg("swa_na") = true);
}
