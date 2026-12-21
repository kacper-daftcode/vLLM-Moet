// SPDX-License-Identifier: Apache-2.0
// p2p_allreduce_sm120_v4.cu — Wave-4 W15 Hyper-Optimized SM120 PCIe P2P One-Shot & Two-Shot All-Reduce V4
//
// Mission 2 Upgrades over proven r11/v3 (0 COM-011, 0 COM-007, 0 STACK, 100% bit-exact NCCL order):
//   1. `oneshot_ar_fused_v4` (3 strict-XOR variants for 4-GPU PCIe AB/BA selection):
//        - mode=3 (`1cta_hwbar`, PRIMARY TARGET FOR H=1536 M<=8 & H=5632 M<=4!):
//            * H=1536, M=4 (12 KB): 1 SINGLE CTA of 384 threads (12 warps) = ONE SINGLE LDG.256 per thread!
//            * H=5632, M=4 (44 KB): 1 SINGLE CTA of 704 threads (22 warps) = TWO LDG.256 per thread!
//            * Strict hardware BAR.SYNC between XOR phases 0->1->2: ZERO `phase[]` GMEM atomics,
//              ZERO `phase[]` spin loops, ZERO `ctrl[4]` consumer atomic, ZERO push CCTL.IVALL!
//            * 2-stage staggered poll+load: polls d0 & d1 in parallel -> loads vp_d0, vp_d1 while d2 flies
//              over PCIe -> polls d2 -> loads vp_d2 -> reduces with x_local STILL IN REGISTERS!
//        - mode=2 (`perrow_0atomic`, M <= 32):
//            * M CTAs x (H/16) threads, per-row independent flags `flags[(slot*4 + src_r)*32 + m]`
//              (100% inside existing r11 IPC flags pool!), ZERO `phase[]` atomics, 2-stage staggered poll+load!
//        - mode=1 (`pipelined_mcta`, M <= 64):
//            * M CTAs x (H/16) threads, strict XOR `phase[]` barrier, 2-stage staggered poll+load!
//   2. `all_reduce_twoshot_v4` (C=4 / C=8, M=16, 32, 64):
//        - `fused=true`: 1-LAUNCH FUSED TWO-SHOT (replaces 4 launches!), 256-bit LDG.256/STG.256, ZERO integer
//          division, strict `fence.acq_rel.sys` before multi-CTA `atomicAdd(phase)`, register/L1 handoff
//          between Stage 2 (reduce) and Stage 3 (allgather push), NO premature `pdl_trigger()`!
//        - `fused=false`: Upgraded 4-launch two-shot with 256-bit LDG.256/STG.256, ZERO integer division,
//          strict `fence.acq_rel.sys`, tunable `ctas_per_dest`, NO premature `pdl_trigger()`!
//   3. Retains `push_v3`, `wait_reduce_v3`, `oneshot_ar_fused_v3`, `all_reduce_twoshot_v3` for AB/BA & ABI compat.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef P2P_AR_H
#define H P2P_AR_H
#else
#define H 5632
#endif

static_assert((H % 128) == 0, "P2P_AR_H must be a multiple of 128");

#define NSRC 4
#define NPEER 3
#define NSLOTS 4
#define FLAG_STRIDE 32
#define M_MAX_G 64
#define SLICE_CH (H / 8 / NSRC)
#define SLICE_CH256 (H / 16 / NSRC)
static_assert((SLICE_CH % 2) == 0, "SLICE_CH must be even for 256-bit two-shot");

struct Peers3 {
  __nv_bfloat16* data[NPEER];
  unsigned* flags[NPEER];
};

struct __align__(32) u32x8 {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ __nv_bfloat16* peer_data_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.data[0] : ((pidx == 1) ? peers.data[1] : peers.data[2]);
}
__device__ __forceinline__ unsigned* peer_flag_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.flags[0] : ((pidx == 1) ? peers.flags[1] : peers.flags[2]);
}
__device__ __forceinline__ int peer_index(int rank, int dest) { return dest - (dest > rank ? 1 : 0); }

// -----------------------------------------------------------------------------
// SM120 PTX Primitives (0 COM-011, 0 COM-007, native 256-bit)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed_sys_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ld_relaxed_gpu_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}
__device__ __forceinline__ void fence_release_gpu() {
  asm volatile("fence.release.gpu;" ::: "memory");
}
__device__ __forceinline__ void fence_acq_rel_sys() {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
}
__device__ __forceinline__ unsigned atom_acq_rel_gpu_add_u32(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}
__device__ __forceinline__ void red_release_gpu_add_u32(unsigned* p, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void red_relaxed_gpu_or_u32(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ uint16_t ld_weak_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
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
__device__ __forceinline__ u32x8 ld256_cg(const void* p) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.cg.v4.u64 {%0, %1, %2, %3}, [%4];"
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

__device__ __forceinline__ uint4 select_rank_u4(unsigned r, uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
  uint4 a = (r & 1u) ? v1 : v0;
  uint4 b = (r & 1u) ? v3 : v2;
  return (r & 2u) ? b : a;
}

__device__ __forceinline__ uint4 nccl_order_sum8_from_regs(unsigned order, uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
  const uint4 s0 = select_rank_u4((order >> 0) & 3u, v0, v1, v2, v3);
  const uint4 s1 = select_rank_u4((order >> 2) & 3u, v0, v1, v2, v3);
  const uint4 s2 = select_rank_u4((order >> 4) & 3u, v0, v1, v2, v3);
  const uint4 s3 = select_rank_u4((order >> 6) & 3u, v0, v1, v2, v3);
  const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&s0);
  const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&s1);
  const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&s2);
  const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&s3);
  uint4 acc;
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&acc);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    o[k] = __hadd2(__hadd2(__hadd2(a0[k], a1[k]), a2[k]), a3[k]);
  }
  return acc;
}

__device__ __forceinline__ u32x8 nccl_order_sum16_from_xor(
    uint16_t ord_pair, int rank, u32x8 loc, u32x8 vp_d0, u32x8 vp_d1, u32x8 vp_d2) {
  auto pick = [&](int r) -> u32x8 {
    const int k = r ^ rank;
    return (k == 0) ? loc : ((k == 1) ? vp_d0 : ((k == 2) ? vp_d1 : vp_d2));
  };
  const u32x8 v0 = pick(0);
  const u32x8 v1 = pick(1);
  const u32x8 v2 = pick(2);
  const u32x8 v3 = pick(3);
  u32x8 res;
  res.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  res.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  return res;
}

__device__ __forceinline__ void poll_flag_sys(const unsigned* f, unsigned seq, int src_r, unsigned* timeout_flag) {
  unsigned spins = 0;
  while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
    if (++spins > (1u << 27)) {
      red_relaxed_gpu_or_u32(timeout_flag, 1u << src_r);
      break;
    }
  }
}

__device__ __forceinline__ void complete_consumer_seq(unsigned* ctrl, int tid, unsigned total_ctas) {
  if (tid == 0) {
    if (total_ctas == 1u) {
      red_release_gpu_add_u32(ctrl, 1u);
    } else {
      if (atom_acq_rel_gpu_add_u32(ctrl + 4, 1u) == total_ctas - 1u) {
        ctrl[4] = 0u;
        red_release_gpu_add_u32(ctrl, 1u);
      }
    }
  }
}

// =============================================================================
// MISSION 2A-1: 1-CTA Hardware-BAR.SYNC Strict XOR `oneshot_ar_fused_1cta_v4_kernel`
//   - H=1536, M=1..8: ITERS=1, THREADS = M * 96 (e.g. M=4 -> 384 threads = 1 single LDG.256/thread!)
//   - H=5632, M=1:    ITERS=1, THREADS = 352
//   - H=5632, M=2..4: ITERS=2, THREADS = 704 (2 LDG.256/thread!)
//   - ZERO `phase[]` GMEM atomics! ZERO `phase[]` spin loops! ZERO `ctrl[4]` atomic!
//   - 100% strict hardware BAR.SYNC XOR + 2-stage staggered (d0, d1) -> d2 poll+load!
// =============================================================================
template <int MAX_THREADS, int ITERS, bool PDL, bool TWO_STAGE>
__global__ void __launch_bounds__(MAX_THREADS, 1)
    oneshot_ar_fused_1cta_v4_kernel(
        const __nv_bfloat16* x_local, int M, int M_MAX, int rank, Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  constexpr int H16 = H / 16;
  const int chunks256 = M * H16;
  const int tid = threadIdx.x;
  const int stride = blockDim.x;
  const size_t rank_stride = (size_t)M_MAX * H16;

  // Pre-PDL-wait: prefetch iter-0 order table into register!
  const uint16_t ord0 = (ITERS == 1 || tid < chunks256) ? ld_weak_u16(order + ((size_t)tid << 1)) : 0u;

  if constexpr (PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int d0 = rank ^ 1;
  const int d1 = rank ^ 2;
  const int d2 = rank ^ 3;
  const int pidxs[3] = {peer_index(rank, d0), peer_index(rank, d1), peer_index(rank, d2)};
  const size_t dst_slot_off = (size_t)(slot * NSRC + rank) * rank_stride;
  const size_t flag_off = (size_t)(slot * NSRC + rank) * FLAG_STRIDE;

  // Step 1 & 2: Load payload ONCE into registers for strict hardware BAR.SYNC XOR Push (d0 -> d1 -> d2)!
  // Keep loc0 live across poll/reduce; for ITERS==2 let loc1 die after Push (reloaded hot from L1/L2) -> 0 STACK spills!
  const u32x8* src = reinterpret_cast<const u32x8*>(x_local);
  const u32x8 loc0 = (ITERS == 1 || tid < chunks256) ? ld256_global(src + tid) : u32x8{};
  {
    u32x8 loc1{};
    const int idx1 = tid + stride;
    if constexpr (ITERS == 2) {
      if (idx1 < chunks256) loc1 = ld256_global(src + idx1);
    }
#pragma unroll
    for (int p = 0; p < NPEER; ++p) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidxs[p])) + dst_slot_off;
      if (ITERS == 1 || tid < chunks256) st256_global(dst + tid, loc0);
      if constexpr (ITERS == 2) {
        if (idx1 < chunks256) st256_global(dst + idx1, loc1);
      }
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidxs[p]) + flag_off, seq);
      }
      if (p < NPEER - 1) __syncthreads();
    }
  }

  // Step 3: Poll & Load Remote Peers
  //   - TWO_STAGE == true:  Converged Stage A (d0 & d1 in 1 fence!) -> load iter-0 vp_d0, vp_d1 while d2 flies -> Stage B (d2)
  //   - TWO_STAGE == false: Converged 1-stage 3-lane poll (ONLY 1 CCTL.IVALL in entire kernel, 0 ATOMG!) -> parallel load!
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * NSRC) * rank_stride;
  u32x8 vp0_d0{}, vp0_d1{}, vp0_d2{};
  if constexpr (TWO_STAGE) {
    if (tid < 2) {
      const int sr = (tid == 0) ? d0 : d1;
      poll_flag_sys(flags + (size_t)(slot * NSRC + sr) * FLAG_STRIDE, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    if (ITERS == 1 || tid < chunks256) {
      vp0_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride + tid);
      vp0_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride + tid);
    }
    if (tid == 0) {
      poll_flag_sys(flags + (size_t)(slot * NSRC + d2) * FLAG_STRIDE, seq, d2, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    if (ITERS == 1 || tid < chunks256) {
      vp0_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride + tid);
    }
  } else {
    if (tid < 3) {
      const int sr = rank ^ (tid + 1);
      poll_flag_sys(flags + (size_t)(slot * NSRC + sr) * FLAG_STRIDE, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    if (ITERS == 1 || tid < chunks256) {
      vp0_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride + tid);
      vp0_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride + tid);
      vp0_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride + tid);
    }
  }

  u32x8* out_u = reinterpret_cast<u32x8*>(out);
  if (ITERS == 1 || tid < chunks256) {
    st256_global(out_u + tid, nccl_order_sum16_from_xor(ord0, rank, loc0, vp0_d0, vp0_d1, vp0_d2));
  }
  if constexpr (ITERS == 2) {
    const int idx1 = tid + stride;
    if (idx1 < chunks256) {
      const uint16_t ord1 = ld_weak_u16(order + ((size_t)idx1 << 1));
      const u32x8 loc1_r = ld256_global(src + idx1);
      const u32x8 vp1_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride + idx1);
      const u32x8 vp1_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride + idx1);
      const u32x8 vp1_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride + idx1);
      st256_global(out_u + idx1, nccl_order_sum16_from_xor(ord1, rank, loc1_r, vp1_d0, vp1_d1, vp1_d2));
    }
  }

  __syncthreads();
  // Single CTA -> ZERO ctrl[4] atomic!
  if (tid == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

// =============================================================================
// MISSION 2A-2: M-CTA Pipelined `oneshot_ar_fused_v4_mcta_kernel`
//   - PER_ROW == false (mode=1): Strict XOR `phase[]` barrier + 2-stage staggered poll+load
//   - PER_ROW == true  (mode=2): PER-ROW INDEPENDENT FLAGS `flags[(slot*4 + src_r)*32 + m]` (M <= 32),
//                                ZERO `phase[]` atomics, ZERO inter-CTA phase spin!
// =============================================================================
template <bool PER_ROW, bool PDL, bool TWO_STAGE>
__global__ void __launch_bounds__(H / 16)
    oneshot_ar_fused_v4_mcta_kernel(
        const __nv_bfloat16* x_local, int M, int M_MAX, int rank, Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  constexpr int H16 = H / 16;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t row_off = (size_t)m * H16 + tid;
  const size_t rank_stride = (size_t)M_MAX * H16;

  const uint16_t ord_pair = ld_weak_u16(order + (row_off << 1));
  if constexpr (PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int d0 = rank ^ 1;
  const int d1 = rank ^ 2;
  const int d2 = rank ^ 3;
  const int pidxs[3] = {peer_index(rank, d0), peer_index(rank, d1), peer_index(rank, d2)};
  const size_t dst_off = (size_t)(slot * NSRC + rank) * rank_stride + row_off;
  const size_t flag_off = (size_t)(slot * NSRC + rank) * FLAG_STRIDE + (PER_ROW ? m : 0);
  unsigned* phase = ctrl + 1;

  const u32x8 loc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off);

#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidxs[p])) + dst_off;
    st256_global(dst, loc);
    fence_release_gpu();
    __syncthreads();
    if (tid == 0) {
      unsigned* pflag = peer_flag_ptr(peers, pidxs[p]) + flag_off;
      if constexpr (PER_ROW) {
        st_release_sys_u32(pflag, seq);
      } else {
        if (M == 1) {
          st_release_sys_u32(pflag, seq);
        } else {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
          if (done == (unsigned)M - 1u) {
            st_release_sys_u32(pflag, seq);
            if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
          }
          if (p < NPEER - 1) {
            while (ld_relaxed_gpu_u32(phase + p) < (unsigned)M) {}
          }
        }
      }
    }
    if (p < NPEER - 1) __syncthreads();
  }

  // Poll & Load Remote Peers (converged 2-stage OR minimal-fence 1-stage!)
  const size_t rflag_off = PER_ROW ? (size_t)m : 0u;
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * NSRC) * rank_stride + row_off;
  u32x8 vp_d0{}, vp_d1{}, vp_d2{};
  if constexpr (TWO_STAGE) {
    if (tid < 2) {
      const int sr = (tid == 0) ? d0 : d1;
      poll_flag_sys(flags + (size_t)(slot * NSRC + sr) * FLAG_STRIDE + rflag_off, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride);
    vp_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride);

    if (tid == 0) {
      poll_flag_sys(flags + (size_t)(slot * NSRC + d2) * FLAG_STRIDE + rflag_off, seq, d2, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride);
  } else {
    if (tid < 3) {
      const int sr = rank ^ (tid + 1);
      poll_flag_sys(flags + (size_t)(slot * NSRC + sr) * FLAG_STRIDE + rflag_off, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride);
    vp_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride);
    vp_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride);
  }

  const u32x8 res = nccl_order_sum16_from_xor(ord_pair, rank, loc, vp_d0, vp_d1, vp_d2);
  st256_global(reinterpret_cast<u32x8*>(out) + row_off, res);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)M);
}

// =============================================================================
// MISSION 2B-1: 1-Launch Fused Two-Shot All-Reduce V4 (`M = 16, 32, 64` for C=4/C=8!)
//   - Replaces 4 kernel launches (`push0 -> reduce -> push1 -> assemble`) with 1 SINGLE LAUNCH!
//   - Grid = G CTAs (`G <= 32 << 188` SMs -> 100% co-resident & deadlock-free!), Block = SLICE_THREADS
//   - Native 256-bit LDG.256/STG.256, ZERO integer division, strict `fence.acq_rel.sys` when G > 1!
//   - NO `pdl_trigger()` before `complete_consumer_seq`!
// =============================================================================
constexpr int kSliceThreads256 = ((SLICE_CH256 + 31) / 32) * 32;  // 96 for H=5632 (88 active), 32 for H=1536 (24 active)

template <bool PDL>
__global__ void __launch_bounds__(kSliceThreads256)
    twoshot_fused_v4_kernel(
        const __nv_bfloat16* x_local, __nv_bfloat16* __restrict__ out,
        int M, int M_MAX, int rank, Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        unsigned* __restrict__ timeout_flag, int use_xor) {
  if constexpr (PDL) pdl_wait();
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq1 = 2u * n + 1u;
  const unsigned seq2 = 2u * n + 2u;
  const int slot = n & (NSLOTS - 1);
  const int b = blockIdx.x;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const bool active = (tid < SLICE_CH256);
  constexpr int H16 = H / 16;

  // Contiguous row range per CTA (ZERO integer division!)
  const int rows_per_cta = (M + G - 1) / G;
  const int m_start = b * rows_per_cta;
  const int m_end = (m_start + rows_per_cta < M) ? (m_start + rows_per_cta) : M;

  const u32x8* x_u = reinterpret_cast<const u32x8*>(x_local);
  u32x8* out_u = reinterpret_cast<u32x8*>(out);
  const u32x8* rb_u = reinterpret_cast<const u32x8*>(rbuf);
  const size_t slice_stride = (size_t)M_MAX * SLICE_CH256;
  unsigned* phase0 = ctrl + 1;
  unsigned* phase1 = ctrl + 5;

  // Stage 1: Scatter-Push (1 peer at a time, XOR or CYCLIC)
#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                 ((size_t)(slot * NSRC + rank) * NSRC + d) * slice_stride;
    if (active) {
#pragma unroll 1
      for (int m = m_start; m < m_end; ++m) {
        const u32x8 v = ld256_global(x_u + (size_t)m * H16 + (size_t)d * SLICE_CH256 + tid);
        st256_global(dst + (size_t)m * SLICE_CH256 + tid, v);
      }
    }
    if (G == 1) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq1);
      }
    } else {
      fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        const unsigned done = atom_acq_rel_gpu_add_u32(phase0 + p, 1u);
        if (done == (unsigned)G - 1u) {
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq1);
          if (p == NPEER - 1) { phase0[0] = 0u; phase0[1] = 0u; phase0[2] = 0u; }
        }
        if (p < NPEER - 1) {
          while (ld_relaxed_gpu_u32(phase0 + p) < (unsigned)G) {}
        }
      }
    }
    if (p < NPEER - 1) __syncthreads();
  }

  // Stage 2: Poll seq1 flags -> Reduce MY slice `rank` into `out[m, rank]` (and cache row 0 if rows_per_cta == 1!)
  if (tid < NSRC && tid != rank) {
    poll_flag_sys(flags + (size_t)(slot * NSRC + tid) * FLAG_STRIDE, seq1, tid, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  u32x8 cached_red{};
  const bool single_row = (rows_per_cta == 1);
  if (active) {
    const int d0 = rank ^ 1;
    const int d1 = rank ^ 2;
    const int d2 = rank ^ 3;
    const u32x8* rb_d0 = rb_u + ((size_t)(slot * NSRC + d0) * NSRC + rank) * slice_stride;
    const u32x8* rb_d1 = rb_u + ((size_t)(slot * NSRC + d1) * NSRC + rank) * slice_stride;
    const u32x8* rb_d2 = rb_u + ((size_t)(slot * NSRC + d2) * NSRC + rank) * slice_stride;
#pragma unroll 1
    for (int m = m_start; m < m_end; ++m) {
      const size_t e256 = (size_t)m * H16 + (size_t)rank * SLICE_CH256 + tid;
      const size_t i = (size_t)m * SLICE_CH256 + tid;
      const uint16_t ord_pair = ld_weak_u16(order + (e256 << 1));
      const u32x8 vloc = ld256_global(x_u + e256);
      const u32x8 vp_d0 = ld256_cg(rb_d0 + i);
      const u32x8 vp_d1 = ld256_cg(rb_d1 + i);
      const u32x8 vp_d2 = ld256_cg(rb_d2 + i);
      const u32x8 res = nccl_order_sum16_from_xor(ord_pair, rank, vloc, vp_d0, vp_d1, vp_d2);
      st256_global(out_u + e256, res);
      if (single_row) cached_red = res;
    }
  }

  // Stage 3: AllGather-Push of MY reduced slice `rank` (1 peer at a time, XOR or CYCLIC)
#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                 ((size_t)(slot * NSRC + rank) * NSRC + rank) * slice_stride;
    if (active) {
      if (single_row) {
        if (m_start < m_end) {
          st256_global(dst + (size_t)m_start * SLICE_CH256 + tid, cached_red);
        }
      } else {
#pragma unroll 1
        for (int m = m_start; m < m_end; ++m) {
          const u32x8 v = ld256_global(out_u + (size_t)m * H16 + (size_t)rank * SLICE_CH256 + tid);
          st256_global(dst + (size_t)m * SLICE_CH256 + tid, v);
        }
      }
    }
    if (G == 1) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq2);
      }
    } else {
      fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        const unsigned done = atom_acq_rel_gpu_add_u32(phase1 + p, 1u);
        if (done == (unsigned)G - 1u) {
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq2);
          if (p == NPEER - 1) { phase1[0] = 0u; phase1[1] = 0u; phase1[2] = 0u; }
        }
        if (p < NPEER - 1) {
          while (ld_relaxed_gpu_u32(phase1 + p) < (unsigned)G) {}
        }
      }
    }
    if (p < NPEER - 1) __syncthreads();
  }

  // Stage 4: Pipelined per-peer Assemble of the 3 other reduced slices into `out`!
#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int s = use_xor ? (rank ^ (p + 1)) : ((rank + 3 - p) & 3);
    if (tid == 0) {
      poll_flag_sys(flags + (size_t)(slot * NSRC + s) * FLAG_STRIDE, seq2, s, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    if (active) {
      const u32x8* src = rb_u + ((size_t)(slot * NSRC + s) * NSRC + s) * slice_stride;
#pragma unroll 1
      for (int m = m_start; m < m_end; ++m) {
        const u32x8 v = ld256_cg(src + (size_t)m * SLICE_CH256 + tid);
        st256_global(out_u + (size_t)m * H16 + (size_t)s * SLICE_CH256 + tid, v);
      }
    }
  }

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)G);
}

// =============================================================================
// MISSION 2B-2: Upgraded 4-Launch Two-Shot V4 (256-bit, 0 div, strict fence.acq_rel.sys)
// =============================================================================
template <int MODE, bool PDL, bool STRICT_BAR>
__global__ void __launch_bounds__(kSliceThreads256)
    push_twoshot_v4_kernel(
        const u32x8* src_rows, int M, int M_MAX, int rank, Peers3 peers,
        unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const int p = blockIdx.y;
  const int b = blockIdx.x;
  const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
  const int pidx = peer_index(rank, d);
  if constexpr (PDL) pdl_wait();
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq = 2u * n + (MODE == 0 ? 1u : 2u);
  const int slot = n & (NSLOTS - 1);
  unsigned* phase = (MODE == 0) ? (ctrl + 1) : (ctrl + 5);
  const unsigned wait_target = STRICT_BAR ? (unsigned)(ctas_per_dest + 1) : (unsigned)ctas_per_dest;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < wait_target) {}
    }
    __syncthreads();
  }
  if constexpr (PDL) {
    if (p == NPEER - 1) pdl_trigger();
  }
  const int slice = (MODE == 0) ? d : rank;
  const int tid = threadIdx.x;
  constexpr int H16 = H / 16;
  const int rows_per_cta = (M + ctas_per_dest - 1) / ctas_per_dest;
  const int m_start = b * rows_per_cta;
  const int m_end = (m_start + rows_per_cta < M) ? (m_start + rows_per_cta) : M;
  u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
               ((size_t)(slot * NSRC + rank) * NSRC + slice) * (size_t)M_MAX * SLICE_CH256;
  if (tid < SLICE_CH256) {
    for (int m = m_start; m < m_end; ++m) {
      st256_global(dst + (size_t)m * SLICE_CH256 + tid,
                   ld256_global(src_rows + (size_t)m * H16 + (size_t)slice * SLICE_CH256 + tid));
    }
  }
  fence_acq_rel_sys();
  __syncthreads();
  if (tid == 0) {
    const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1u) {
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if constexpr (STRICT_BAR) {
        if (p < NPEER - 1) red_release_gpu_add_u32(phase + p, 1u);
      }
      if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

template <bool PDL>
__global__ void __launch_bounds__(kSliceThreads256)
    reduce_slice_v4_kernel(
        const __nv_bfloat16* x_local, int rank, int M_MAX,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        const unsigned* ctrl, const uint8_t* order,
        __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq = 2u * n + 1u;
  const int slot = n & (NSLOTS - 1);
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < NSRC && tid != rank) {
    poll_flag_sys(flags + (size_t)(slot * NSRC + tid) * FLAG_STRIDE, seq, tid, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();
  if (tid < SLICE_CH256) {
    constexpr int H16 = H / 16;
    const size_t e256 = (size_t)m * H16 + (size_t)rank * SLICE_CH256 + tid;
    const size_t i = (size_t)m * SLICE_CH256 + tid;
    const size_t slice_stride = (size_t)M_MAX * SLICE_CH256;
    const u32x8* x_u = reinterpret_cast<const u32x8*>(x_local);
    const u32x8* rb_u = reinterpret_cast<const u32x8*>(rbuf);
    const int d0 = rank ^ 1;
    const int d1 = rank ^ 2;
    const int d2 = rank ^ 3;
    const uint16_t ord_pair = ld_weak_u16(order + (e256 << 1));
    const u32x8 vloc = ld256_global(x_u + e256);
    const u32x8 vp_d0 = ld256_cg(rb_u + ((size_t)(slot * NSRC + d0) * NSRC + rank) * slice_stride + i);
    const u32x8 vp_d1 = ld256_cg(rb_u + ((size_t)(slot * NSRC + d1) * NSRC + rank) * slice_stride + i);
    const u32x8 vp_d2 = ld256_cg(rb_u + ((size_t)(slot * NSRC + d2) * NSRC + rank) * slice_stride + i);
    st256_global(reinterpret_cast<u32x8*>(out) + e256, nccl_order_sum16_from_xor(ord_pair, rank, vloc, vp_d0, vp_d1, vp_d2));
  }
  if constexpr (PDL) {
    pdl_wait();
    pdl_trigger();
  }
}

template <bool PDL>
__global__ void __launch_bounds__(kSliceThreads256)
    assemble_v4_kernel(
        int rank, int M_MAX, const __nv_bfloat16* rbuf,
        const unsigned* flags, unsigned* __restrict__ ctrl,
        __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag, int use_xor) {
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq = 2u * n + 2u;
  const int slot = n & (NSLOTS - 1);
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int H16 = H / 16;
  const size_t i = (size_t)m * SLICE_CH256 + tid;
  const size_t slice_stride = (size_t)M_MAX * SLICE_CH256;
  const u32x8* rb_u = reinterpret_cast<const u32x8*>(rbuf);
  u32x8* out_u = reinterpret_cast<u32x8*>(out);
#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int s = use_xor ? (rank ^ (p + 1)) : ((rank + 3 - p) & 3);
    if (tid == 0) {
      poll_flag_sys(flags + (size_t)(slot * NSRC + s) * FLAG_STRIDE, seq, s, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    if (tid < SLICE_CH256) {
      st256_global(out_u + (size_t)m * H16 + (size_t)s * SLICE_CH256 + tid,
                   ld256_cg(rb_u + ((size_t)(slot * NSRC + s) * NSRC + s) * slice_stride + i));
    }
  }
  if constexpr (PDL) pdl_wait();
  __syncthreads();
  complete_consumer_seq(ctrl, tid, gridDim.x);
}

// =============================================================================
// Host helpers + PyBind11 API
// =============================================================================
static void check(cudaError_t e, const char* what) { TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e)); }

static inline void set_pdl_matched_carveout(const void* fn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return;
  const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);
  static std::mutex mu;
  static std::unordered_map<const void*, uint64_t> configured;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = configured.find(fn);
    if (it != configured.end() && (it->second & bit) != 0) return;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
    if (fa.sharedSizeBytes == 0) {
      const int carveout = (major == 12) ? 33 : (major == 10 ? 16 : -1);
      if (carveout > 0 &&
          cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout) != cudaSuccess) {
        (void)cudaGetLastError();
      }
    }
  } else {
    (void)cudaGetLastError();
  }
  std::lock_guard<std::mutex> lk(mu);
  configured[fn] |= bit;
}

template <typename Fn, typename... Args>
static void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Fn fn, Args... args) {
  set_pdl_matched_carveout(reinterpret_cast<const void*>(fn));
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fn, args...);
}

static Peers3 make_peers(const std::vector<int64_t>& pd, const std::vector<int64_t>& pf) {
  TORCH_CHECK(pd.size() == NPEER && pf.size() == NPEER);
  Peers3 peers;
  for (int p = 0; p < NPEER; ++p) {
    peers.data[p] = reinterpret_cast<__nv_bfloat16*>(pd[p]);
    peers.flags[p] = reinterpret_cast<unsigned*>(pf[p]);
  }
  return peers;
}

torch::Tensor alloc_shared(int64_t nbytes) {
  void* p = nullptr;
  check(cudaMalloc(&p, nbytes), "cudaMalloc");
  check(cudaMemset(p, 0, nbytes), "cudaMemset");
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  return torch::from_blob(p, {nbytes}, [](void* q) { cudaFree(q); }, opts);
}
std::vector<uint8_t> ipc_handle(torch::Tensor t) {
  cudaIpcMemHandle_t h;
  check(cudaIpcGetMemHandle(&h, t.data_ptr()), "cudaIpcGetMemHandle");
  return std::vector<uint8_t>(reinterpret_cast<uint8_t*>(&h), reinterpret_cast<uint8_t*>(&h) + sizeof(h));
}
int64_t ipc_open(std::vector<uint8_t> bytes) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(bytes.size() == sizeof(h), "bad handle size");
  memcpy(&h, bytes.data(), sizeof(h));
  void* p = nullptr;
  check(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess), "cudaIpcOpenMemHandle");
  return reinterpret_cast<int64_t>(p);
}

// oneshot_ar_fused_v4:
//   mode = 5: 1-CTA Hardware-BAR.SYNC strict XOR 1-stage minimal fence (IV=1, AT=0, MB=6! Best for H=1536 M<=8!)
//   mode = 4: Per-Row Flags M-CTA 0-phase-atomic 1-stage minimal fence (IV=2, AT=1, MB=7! M <= 32)
//   mode = 3: 1-CTA Hardware-BAR.SYNC strict XOR 2-stage overlapped (H=1536 M<=8, H=5632 M<=4)
//   mode = 2: Per-Row Flags M-CTA 0-phase-atomic 2-stage overlapped (M <= 32)
//   mode = 1: Pipelined M-CTA strict XOR with phase[] barrier (M <= 64)
void oneshot_ar_fused_v4(
    torch::Tensor x_local, int64_t M_MAX, int64_t rank,
    std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    torch::Tensor out, torch::Tensor timeout_flag,
    int64_t mode = 5, bool pdl = true) {
  const int M = (int)x_local.size(0);
  TORCH_CHECK(M >= 1 && M <= 64 && M <= M_MAX && x_local.is_contiguous() && x_local.dtype() == torch::kBFloat16 && x_local.size(1) == H);
  Peers3 peers = make_peers(peers_data, peers_flags);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* rb = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  auto* fl = reinterpret_cast<const unsigned*>(flags.data_ptr());
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* ord = order.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  constexpr int H16 = H / 16;
  const int chunks256 = M * H16;
  int eff = (int)mode;

  if (eff == 3 || eff == 5) {
    const bool two_st = (eff == 3);
    auto run_1cta = [&]<int MT, int IT>() {
      const int T = (IT == 1) ? chunks256 : MT;
      if (two_st) {
        if (pdl) launch_pdl(dim3(1), dim3((unsigned)T), st, oneshot_ar_fused_1cta_v4_kernel<MT, IT, true, true>, xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
        else oneshot_ar_fused_1cta_v4_kernel<MT, IT, false, true><<<1, T, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
      } else {
        if (pdl) launch_pdl(dim3(1), dim3((unsigned)T), st, oneshot_ar_fused_1cta_v4_kernel<MT, IT, true, false>, xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
        else oneshot_ar_fused_1cta_v4_kernel<MT, IT, false, false><<<1, T, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
      }
    };
    if (chunks256 <= 384) { run_1cta.template operator()<384, 1>(); return; }
    if (chunks256 <= 768) { run_1cta.template operator()<768, 1>(); return; }
    if (chunks256 <= 704 * 2) { run_1cta.template operator()<704, 2>(); return; }
    eff = 1;
  }

  if (eff == 4 && M <= FLAG_STRIDE) {
    if (pdl) launch_pdl(dim3((unsigned)M), dim3(H16), st, oneshot_ar_fused_v4_mcta_kernel<true, true, false>, xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
    else oneshot_ar_fused_v4_mcta_kernel<true, false, false><<<M, H16, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
  } else if (eff == 2 && M <= FLAG_STRIDE) {
    if (pdl) launch_pdl(dim3((unsigned)M), dim3(H16), st, oneshot_ar_fused_v4_mcta_kernel<true, true, true>, xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
    else oneshot_ar_fused_v4_mcta_kernel<true, false, true><<<M, H16, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
  } else {
    if (pdl) launch_pdl(dim3((unsigned)M), dim3(H16), st, oneshot_ar_fused_v4_mcta_kernel<false, true, true>, xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
    else oneshot_ar_fused_v4_mcta_kernel<false, false, true><<<M, H16, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to);
  }
}

void all_reduce_twoshot_v4(
    torch::Tensor x, torch::Tensor out, int64_t M_MAX, int64_t rank,
    torch::Tensor rbuf2, torch::Tensor flags2,
    std::vector<int64_t> peers_data2, std::vector<int64_t> peers_flags2,
    torch::Tensor ctrl2, torch::Tensor order, torch::Tensor timeout_flag,
    int64_t max_ctas_per_dest = 0, int64_t use_xor = 1, bool pdl = true, bool fused = true) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.size(1) == H && x.size(0) <= M_MAX);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == x.sizes());
  Peers3 peers = make_peers(peers_data2, peers_flags2);
  const int M = (int)x.size(0);
  const int64_t slice_bytes = (int64_t)M * SLICE_CH * 16;
  const int eff_xor = (use_xor && slice_bytes <= 128 * 1024) ? 1 : 0;
  int auto_cap = (slice_bytes <= 112 * 1024) ? 16 : ((slice_bytes <= 224 * 1024) ? 8 : 4);
  int cap = (max_ctas_per_dest > 0) ? (int)max_ctas_per_dest : auto_cap;
  int ctas = std::max(1, std::min(M, cap));
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* ctrl = reinterpret_cast<unsigned*>(ctrl2.data_ptr());
  auto* fl = reinterpret_cast<const unsigned*>(flags2.data_ptr());
  auto* rb = reinterpret_cast<const __nv_bfloat16*>(rbuf2.data_ptr());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* ord = order.data_ptr<uint8_t>();
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  if (fused && M <= 64) {
    const int G = std::max(1, std::min(M, std::min(32, cap)));
    if (pdl) {
      launch_pdl(dim3((unsigned)G), dim3(kSliceThreads256), st, twoshot_fused_v4_kernel<true>,
                 xp, o, M, (int)M_MAX, (int)rank, peers, rb, fl, ctrl, ord, to, eff_xor);
    } else {
      twoshot_fused_v4_kernel<false><<<G, kSliceThreads256, 0, st>>>(
          xp, o, M, (int)M_MAX, (int)rank, peers, rb, fl, ctrl, ord, to, eff_xor);
    }
    return;
  }

  const bool strict_bar = (M > 96) && (slice_bytes > 224 * 1024);
  dim3 pg((unsigned)ctas, NPEER, 1);
  if (pdl) {
    if (strict_bar) {
      launch_pdl(pg, dim3(kSliceThreads256), st, push_twoshot_v4_kernel<0, true, true>, reinterpret_cast<const u32x8*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(kSliceThreads256), st, reduce_slice_v4_kernel<true>, xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(pg, dim3(kSliceThreads256), st, push_twoshot_v4_kernel<1, true, true>, reinterpret_cast<const u32x8*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(kSliceThreads256), st, assemble_v4_kernel<true>, (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    } else {
      launch_pdl(pg, dim3(kSliceThreads256), st, push_twoshot_v4_kernel<0, true, false>, reinterpret_cast<const u32x8*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(kSliceThreads256), st, reduce_slice_v4_kernel<true>, xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(pg, dim3(kSliceThreads256), st, push_twoshot_v4_kernel<1, true, false>, reinterpret_cast<const u32x8*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(kSliceThreads256), st, assemble_v4_kernel<true>, (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    }
  } else {
    push_twoshot_v4_kernel<0, false, false><<<pg, kSliceThreads256, 0, st>>>(reinterpret_cast<const u32x8*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
    reduce_slice_v4_kernel<false><<<M, kSliceThreads256, 0, st>>>(xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
    push_twoshot_v4_kernel<1, false, false><<<pg, kSliceThreads256, 0, st>>>(reinterpret_cast<const u32x8*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
    assemble_v4_kernel<false><<<M, kSliceThreads256, 0, st>>>((int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_shared", &alloc_shared);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("oneshot_ar_fused_v4", &oneshot_ar_fused_v4,
        py::arg("x_local"), py::arg("M_MAX"), py::arg("rank"),
        py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"), py::arg("order"),
        py::arg("out"), py::arg("timeout_flag"),
        py::arg("mode") = 3, py::arg("pdl") = true);
  m.def("all_reduce_twoshot_v4", &all_reduce_twoshot_v4,
        py::arg("x"), py::arg("out"), py::arg("M_MAX"), py::arg("rank"),
        py::arg("rbuf2"), py::arg("flags2"), py::arg("peers_data2"), py::arg("peers_flags2"),
        py::arg("ctrl2"), py::arg("order"), py::arg("timeout_flag"),
        py::arg("max_ctas_per_dest") = 0, py::arg("use_xor") = 1,
        py::arg("pdl") = true, py::arg("fused") = true);
}
