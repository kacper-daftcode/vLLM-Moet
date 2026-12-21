// SPDX-License-Identifier: Apache-2.0
// p2p_allreduce_sm120_v3.cu — Hyper-Optimized SM120 (GB202, RTX PRO 6000 Blackwell) PCIe P2P All-Reduce Suite V3
//
// Drop-in ABI superset of tools/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu, adding:
//   1. `push_oneshot_v3`:
//        - mode=0 (PARALLEL): 0-phase 3*k CTAs, 2D grid (ctas, 3) (0 integer div), native SM120 256-bit LDG.256/STG.256,
//          0 CCTL.IVALL when ctas==1, single st.release.sys per peer (drops redundant __threadfence_system()).
//        - mode=1 (XOR_PHASED): strict 1-peer-at-a-time XOR rotation, 2D grid (0 div), 256-bit LDG.256/STG.256,
//          0 CCTL.IVALL when ctas==1, ld.relaxed.gpu spin + single st.release.sys per phase.
//        - mode=2 (SINGLE_CTA_REGCACHED): 1 single CTA loads x ONCE into registers (for <= 48 KB), writes peers
//          0 -> 1 -> 2 sequentially in XOR order with hardware BAR.SYNC between phases: ZERO phase[] traffic,
//          ZERO atomicAdd, ZERO spin loops, ZERO CCTL.IVALL, 1x read of x instead of 3x!
//   2. `wait_reduce_v3`:
//        - ld_relaxed_gpu_u32(ctrl) (no SYS-scope load on local ctrl), drops dead __threadfence(), 0 COM-011, 0 COM-007.
//        - Order-independent parallel 4-rank 256-bit LDG.256 / LDG.256.CG loads issued concurrently with uint16_t order
//          (eliminates ~80 predicated address-math insns & order->load serial dependency).
//   3. `oneshot_ar_fused_v3`:
//        - Single-launch fused push + wait_reduce for M <= 16 (M CTAs << 188 SMs -> 100% co-resident & deadlock-free!).
//        - Loads x_local ONCE via LDG.256, pushes directly from registers (both parallel & strict XOR-phased modes),
//          polls peer flags, reduces with x_local STILL IN REGISTERS (0 GMEM re-read!), writes out via STG.256.
//   4. `topksum_push_v3` & `topksum_allreduce_fused_v3`:
//        - Native drop-in for nemochonk_moe_w4a8 (H=1536, topk=1..16, optional shared=nullptr), bit-exact with
//          nemochonk_moe_w4a8_sm120.cu's `topk_sum_kernel` (L2::evict_first loads on route_out, exact FP32 sum,
//          native cvt.rn.satfinite.bf16x2.f32, PDL ACQBULK waiting on moe_w4a8_fused_decode_kernel PREEXIT!).
//        - `topksum_allreduce_fused_v3` fuses topk_sum + P2P push + wait_reduce into ONE SINGLE KERNEL (3 -> 1 launch,
//          0 local out GMEM round-trip, SPLIT_H in {1, 3, 6}, parallel or strict XOR-phased, 100% deadlock-free!).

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
// SM120 PTX Primitives (0 COM-011, 0 redundant CCTL.IVALL, native 256-bit)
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
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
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
__device__ __forceinline__ unsigned atom_release_gpu_add_u32(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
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
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 ld128_ef_cg(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ uint16_t ld_weak_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint8_t ld_weak_u8(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u8 %0, [%1];" : "=h"(v) : "l"(p));
  return static_cast<uint8_t>(v);
}
__device__ __forceinline__ u32x8 ld256_global(const void* p) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.v4.u64 {%0, %1, %2, %3}, [%4];"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
               : "l"(p));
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
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d)
               : "l"(p));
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
__device__ __forceinline__ uint32_t pack_bf16x2_sat(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

// Bit-exact NCCL summation order from 4 already-loaded rank vectors (ZERO order->load dependency!)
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
// 1. V3 One-Shot Push Kernels:
//    - MODE 0 (PARALLEL): 2D grid (ctas, 3), 0 phase barrier, 256-bit unrolled
//    - MODE 1 (XOR_PHASED): 2D grid (ctas, 3), strict 1-peer-at-a-time XOR, 0 div, 0 CCTL when ctas==1
//    - MODE 2 (SINGLE_CTA_REGCACHED): 1 CTA loads x ONCE into regs -> sequential XOR push to 3 peers,
//                                     0 atomicAdd, 0 phase[] traffic, 0 CCTL.IVALL!
// =============================================================================
template <int MODE, bool PDL>
__global__ void __launch_bounds__(256)
    push_oneshot_v3_kernel(const __nv_bfloat16* x, int M, int M_MAX, int rank, Peers3 peers,
                           unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int p = blockIdx.y;
  const int b = blockIdx.x;
  const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
  unsigned* phase = ctrl + 1;

  if constexpr (MODE == 1) {
    if (p > 0) {
      if (threadIdx.x == 0) {
        while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
      }
      __syncthreads();
    }
    if constexpr (PDL) {
      if (p == NPEER - 1) pdl_trigger();
    }
  } else {
    if constexpr (PDL) {
      if (p == NPEER - 1) pdl_trigger();
    }
  }

  constexpr int H16 = H / 16;  // 32-byte (256-bit) chunks per row
  const int chunks256 = M * H16;
  const u32x8* src = reinterpret_cast<const u32x8*>(x);
  u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX * H16;
  const int stride = ctas_per_dest * blockDim.x;
  int i = b * blockDim.x + threadIdx.x;
  // Unroll-2 batched 256-bit load-before-store (= 64B/iter/thread, 2 KB/warp!)
  for (; i + stride < chunks256; i += 2 * stride) {
    const u32x8 v0 = ld256_global(src + i);
    const u32x8 v1 = ld256_global(src + i + stride);
    st256_global(dst + i, v0);
    st256_global(dst + i + stride, v1);
  }
  if (i < chunks256) {
    st256_global(dst + i, ld256_global(src + i));
  }

  fence_release_gpu();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE;
    if (ctas_per_dest == 1) {
      // Single CTA per peer: ZERO atomicAdd, ZERO CCTL.IVALL, single MEMBAR.ALL.SYS!
      if constexpr (MODE == 1) {
        if (p < NPEER - 1) {
          // Overlap phase p+1 launch with peer p's release store, OR signal peer first then wake p+1
          st_release_gpu_u32(phase + p, 1u);
          st_release_sys_u32(pflag, seq);
        } else {
          st_release_sys_u32(pflag, seq);
          phase[0] = 0u;
          phase[1] = 0u;
        }
      } else {
        st_release_sys_u32(pflag, seq);
      }
    } else {
      const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
      if (done == (unsigned)ctas_per_dest - 1u) {
        if constexpr (MODE == 0) {
          phase[p] = 0u;
          st_release_sys_u32(pflag, seq);
        } else {
          st_release_sys_u32(pflag, seq);
          if (p == NPEER - 1) {
            phase[0] = 0u;
            phase[1] = 0u;
            phase[2] = 0u;
          }
        }
      }
    }
  }
}

// Single-CTA Register-Cached Sequential 3-Peer XOR Push (M <= 4 for H=5632, M <= 16 for H=1536):
// Reads x ONCE into registers, writes peer 0 -> BAR.SYNC + st.release.sys -> peer 1 -> peer 2!
// ZERO phase[] traffic, ZERO atomicAdd, ZERO spin, ZERO CCTL.IVALL!
template <int THREADS, int MAX_ITERS, bool PDL>
__global__ void __launch_bounds__(THREADS)
    push_single_cta_regcached_v3_kernel(const __nv_bfloat16* x, int M, int M_MAX, int rank, Peers3 peers,
                                        unsigned* __restrict__ ctrl, int use_xor) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  constexpr int H16 = H / 16;
  const int chunks256 = M * H16;
  const int tid = threadIdx.x;
  const u32x8* src = reinterpret_cast<const u32x8*>(x);

  u32x8 reg[MAX_ITERS];
#pragma unroll
  for (int it = 0; it < MAX_ITERS; ++it) {
    const int idx = tid + it * THREADS;
    if (idx < chunks256) {
      reg[it] = ld256_global(src + idx);
    }
  }

#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
    if constexpr (PDL) {
      if (p == NPEER - 1) pdl_trigger();
    }
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX * H16;
#pragma unroll
    for (int it = 0; it < MAX_ITERS; ++it) {
      const int idx = tid + it * THREADS;
      if (idx < chunks256) {
        st256_global(dst + idx, reg[it]);
      }
    }
    fence_release_gpu();
    __syncthreads();
    if (tid == 0) {
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
    }
    if (p < NPEER - 1) __syncthreads();
  }
}

// Multi-CTA (M CTAs x H/16 threads) Register-Cached Sequential 3-Peer XOR Push:
// Each CTA caches 1 full row (1 u32x8 = 8 regs/thread!), writes peer 0 -> phase bar -> peer 1 -> peer 2!
// 1x read of x (instead of 3x), full multi-SM write BW, strict 1-peer-at-a-time XOR!
template <bool PDL>
__global__ void __launch_bounds__(H / 16)
    push_mcta_regcached_v3_kernel(const __nv_bfloat16* x, int M, int M_MAX, int rank, Peers3 peers,
                                  unsigned* __restrict__ ctrl, int use_xor) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int H16 = H / 16;
  const size_t row_off = (size_t)m * H16 + tid;
  const size_t rank_stride = (size_t)M_MAX * H16;
  unsigned* phase = ctrl + 1;

  const u32x8 loc = ld256_global(reinterpret_cast<const u32x8*>(x) + row_off);

#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
    if constexpr (PDL) {
      if (p == NPEER - 1) pdl_trigger();
    }
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * rank_stride + row_off;
    st256_global(dst, loc);
    fence_release_gpu();
    __syncthreads();
    if (tid == 0) {
      unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE;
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
    if (p < NPEER - 1) __syncthreads();
  }
}

// =============================================================================
// 2. V3 Standalone Wait-Reduce Kernel (256-bit, order-independent loads, 0 COM-011/COM-007)
// =============================================================================
template <bool PDL>
__global__ void __launch_bounds__(H / 16)
    wait_reduce_v3_kernel(const __nv_bfloat16* x_local, int rank, int M_MAX,
                          const __nv_bfloat16* rbuf, const unsigned* flags,
                          unsigned* __restrict__ ctrl, const uint8_t* order,
                          __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int m = blockIdx.x;
  const int tid = threadIdx.x;

  if (tid < NSRC && tid != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + tid) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  constexpr int H16 = H / 16;
  const size_t row_off = (size_t)m * H16 + tid;
  const size_t rank_stride = (size_t)M_MAX * H16;
  const u32x8* x_u = reinterpret_cast<const u32x8*>(x_local) + row_off;
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * NSRC) * rank_stride + row_off;

  // Issue ALL 4 rank 256-bit loads IN PARALLEL with ord_pair (0 dependency on order, 0 dynamic branches!)
  const uint16_t ord_pair = ld_weak_u16(order + (row_off << 1));
  const u32x8 v0 = (rank == 0) ? ld256_global(x_u) : ld256_cg(r_slot + 0 * rank_stride);
  const u32x8 v1 = (rank == 1) ? ld256_global(x_u) : ld256_cg(r_slot + 1 * rank_stride);
  const u32x8 v2 = (rank == 2) ? ld256_global(x_u) : ld256_cg(r_slot + 2 * rank_stride);
  const u32x8 v3 = (rank == 3) ? ld256_global(x_u) : ld256_cg(r_slot + 3 * rank_stride);

  u32x8 res;
  res.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  res.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  st256_global(reinterpret_cast<u32x8*>(out) + row_off, res);

  if constexpr (PDL) {
    pdl_wait();
  }
  __syncthreads();
  complete_consumer_seq(ctrl, tid, gridDim.x);
}

// =============================================================================
// 3. Single-Launch Fused One-Shot AllReduce (push + wait_reduce in 1 kernel!)
//    - grid = M CTAs (M <= 16 << 188 SMs -> 100% co-resident & deadlock-free!)
//    - block = H / 16 threads (352 for H=5632, 96 for H=1536)
//    - Loads x_local ONCE into 8 regs (LDG.256), pushes from regs to 3 peers,
//      polls peer flags, loads 3 peers (LDG.256.CG), reduces with x_local IN REGS!
// =============================================================================
template <bool PHASED, bool PDL>
__global__ void __launch_bounds__(H / 16)
    oneshot_ar_fused_v3_kernel(const __nv_bfloat16* x_local, int M, int M_MAX, int rank, Peers3 peers,
                               const __nv_bfloat16* rbuf, const unsigned* flags,
                               unsigned* __restrict__ ctrl, const uint8_t* order,
                               __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag, int use_xor) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int H16 = H / 16;
  const size_t row_off = (size_t)m * H16 + tid;
  const size_t rank_stride = (size_t)M_MAX * H16;
  unsigned* phase = ctrl + 1;

  // Step 1: Load local contribution ONCE into registers (256-bit!)
  const u32x8 loc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off);

  // Step 2: Push loc directly from registers to all 3 peers
  if constexpr (!PHASED) {
#pragma unroll
    for (int p = 0; p < NPEER; ++p) {
      const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * rank_stride + row_off;
      st256_global(dst, loc);
    }
    fence_release_gpu();
    __syncthreads();
    if (tid == 0) {
      if (M == 1) {
#pragma unroll
        for (int p = 0; p < NPEER; ++p) {
          const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
        }
      } else {
        if (atom_acq_rel_gpu_add_u32(phase, 1u) == (unsigned)M - 1u) {
          phase[0] = 0u;
#pragma unroll
          for (int p = 0; p < NPEER; ++p) {
            const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NPEER; ++p) {
      const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * rank_stride + row_off;
      st256_global(dst, loc);
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE;
        if (M == 1) {
          st_release_sys_u32(pflag, seq);
        } else {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
          if (done == (unsigned)M - 1u) {
            st_release_sys_u32(pflag, seq);
            if (p == NPEER - 1) {
              phase[0] = 0u;
              phase[1] = 0u;
              phase[2] = 0u;
            }
          }
          if (p < NPEER - 1) {
            while (ld_relaxed_gpu_u32(phase + p) < (unsigned)M) {}
          }
        }
      }
      if (p < NPEER - 1) __syncthreads();
    }
  }

  // Step 3: Poll remote flags (relaxed sys poll + single fence.acquire.sys)
  if (tid < NSRC && tid != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + tid) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  // Step 4: Load ONLY the 3 remote peers (x_local is ALREADY in `loc`!) in parallel with ord_pair
  const uint16_t ord_pair = ld_weak_u16(order + (row_off << 1));
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * NSRC) * rank_stride + row_off;
  const int r_p0 = (rank == 0) ? 1 : 0;
  const int r_p1 = (rank <= 1) ? 2 : 1;
  const int r_p2 = (rank <= 2) ? 3 : 2;
  const u32x8 vp0 = ld256_cg(r_slot + (size_t)r_p0 * rank_stride);
  const u32x8 vp1 = ld256_cg(r_slot + (size_t)r_p1 * rank_stride);
  const u32x8 vp2 = ld256_cg(r_slot + (size_t)r_p2 * rank_stride);
  const u32x8 v0 = (rank == 0) ? loc : vp0;
  const u32x8 v1 = (rank == 1) ? loc : ((rank == 0) ? vp0 : vp1);
  const u32x8 v2 = (rank == 2) ? loc : ((rank <= 1) ? vp1 : vp2);
  const u32x8 v3 = (rank == 3) ? loc : vp2;

  u32x8 res;
  res.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  res.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  st256_global(reinterpret_cast<u32x8*>(out) + row_off, res);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)M);
}

// =============================================================================
// 4. V3 MoE Top-K Sum + P2P Push AND Single-Kernel Fused Top-K Sum + AllReduce
//    Matches nemochonk_moe_w4a8_sm120.cu's `topk_sum_kernel` 100% BIT-FOR-BIT!
//    - route_out: [M * topk, H] bf16, topk_ids: [M, topk] int32, topk in 1..16
//    - L2::evict_first loads on streaming route_out + PDL ACQBULK after moe_w4a8_fused_decode!
// =============================================================================
template <int SPLIT_H, bool PHASED, bool FUSE_REDUCE, bool PDL>
__global__ void __launch_bounds__((H / 8) / SPLIT_H)
    topksum_p2p_v3_kernel(const __nv_bfloat16* route_out, const int32_t* topk_ids,
                          __nv_bfloat16* __restrict__ out, int M, int M_MAX, int topk,
                          int rank, Peers3 peers, const __nv_bfloat16* rbuf, const unsigned* flags,
                          unsigned* __restrict__ ctrl, const uint8_t* order,
                          unsigned* __restrict__ timeout_flag, int use_xor) {
  constexpr int H8 = H / 8;
  static_assert((H8 % SPLIT_H) == 0, "H/8 must be divisible by SPLIT_H");
  constexpr int kThreads = H8 / SPLIT_H;

  const int tok = blockIdx.x;
  const int col8 = (SPLIT_H > 1) ? (blockIdx.y * kThreads + threadIdx.x) : threadIdx.x;
  const int tid = threadIdx.x;
  const int base_pair = tok * topk;
  const unsigned total_ctas = (unsigned)M * (unsigned)SPLIT_H;

  // Pre-ACQBULK: prefetch immutable topk_ids into registers while moe_w4a8_fused_decode finishes!
  int32_t loc_ids[16];
  if (topk <= 16) {
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      if (s < topk) loc_ids[s] = topk_ids[base_pair + s];
    }
  }
  if constexpr (PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (NSLOTS - 1);
  unsigned* phase = ctrl + 1;
  const uint64_t pol = policy_evict_first();

  // Exact bit-for-bit FP32 accumulation matching nemochonk_moe_w4a8_sm120.cu::topk_sum_kernel
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < topk; ++s) {
    const int id = (topk <= 16) ? loc_ids[s] : topk_ids[base_pair + s];
    if (id < 0) continue;
    const uint4 v = ld128_ef_cg(route_out + (size_t)(base_pair + s) * H + col8 * 8, pol);
    acc[0] += __uint_as_float(v.x << 16);
    acc[1] += __uint_as_float(v.x & 0xFFFF0000u);
    acc[2] += __uint_as_float(v.y << 16);
    acc[3] += __uint_as_float(v.y & 0xFFFF0000u);
    acc[4] += __uint_as_float(v.z << 16);
    acc[5] += __uint_as_float(v.z & 0xFFFF0000u);
    acc[6] += __uint_as_float(v.w << 16);
    acc[7] += __uint_as_float(v.w & 0xFFFF0000u);
  }
  uint4 o;
  o.x = pack_bf16x2_sat(acc[0], acc[1]);
  o.y = pack_bf16x2_sat(acc[2], acc[3]);
  o.z = pack_bf16x2_sat(acc[4], acc[5]);
  o.w = pack_bf16x2_sat(acc[6], acc[7]);

  const size_t row_off8 = (size_t)tok * H8 + col8;
  const size_t rank_stride8 = (size_t)M_MAX * H8;

  // If NOT fusing reduce, write local unreduced sum to `out` for downstream wait_reduce
  if constexpr (!FUSE_REDUCE) {
    reinterpret_cast<uint4*>(out)[row_off8] = o;
  }

  // Push `o` directly from registers to all 3 peers
  if constexpr (!PHASED) {
#pragma unroll
    for (int p = 0; p < NPEER; ++p) {
      const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
      uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * rank_stride8;
      dst[row_off8] = o;
    }
    fence_release_gpu();
    __syncthreads();
    if (tid == 0) {
      if (total_ctas == 1u) {
#pragma unroll
        for (int p = 0; p < NPEER; ++p) {
          const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
        }
      } else {
        if (atom_acq_rel_gpu_add_u32(phase, 1u) == total_ctas - 1u) {
          phase[0] = 0u;
#pragma unroll
          for (int p = 0; p < NPEER; ++p) {
            const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int p = 0; p < NPEER; ++p) {
      const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
      if constexpr (!FUSE_REDUCE && PDL) {
        if (p == NPEER - 1) pdl_trigger();
      }
      uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * rank_stride8;
      dst[row_off8] = o;
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE;
        if (total_ctas == 1u) {
          st_release_sys_u32(pflag, seq);
        } else {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
          if (done == total_ctas - 1u) {
            st_release_sys_u32(pflag, seq);
            if (p == NPEER - 1) {
              phase[0] = 0u;
              phase[1] = 0u;
              phase[2] = 0u;
            }
          }
          if (p < NPEER - 1) {
            while (ld_relaxed_gpu_u32(phase + p) < total_ctas) {}
          }
        }
      }
      if (p < NPEER - 1) __syncthreads();
    }
  }

  if constexpr (!FUSE_REDUCE) {
    if constexpr (!PHASED && PDL) pdl_trigger();
    return;
  }

  // Fused reduce path: poll remote flags -> load 3 peers -> reduce with `o` STILL IN REGISTERS -> write final `out`!
  if (tid < NSRC && tid != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + tid) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  const uint8_t ord = ld_weak_u8(order + row_off8);
  const uint4* r_slot = reinterpret_cast<const uint4*>(rbuf) + (size_t)(slot * NSRC) * rank_stride8 + row_off8;
  const int r_p0 = (rank == 0) ? 1 : 0;
  const int r_p1 = (rank <= 1) ? 2 : 1;
  const int r_p2 = (rank <= 2) ? 3 : 2;
  const uint4 vp0 = __ldcg(r_slot + (size_t)r_p0 * rank_stride8);
  const uint4 vp1 = __ldcg(r_slot + (size_t)r_p1 * rank_stride8);
  const uint4 vp2 = __ldcg(r_slot + (size_t)r_p2 * rank_stride8);
  const uint4 v0 = (rank == 0) ? o : vp0;
  const uint4 v1 = (rank == 1) ? o : ((rank == 0) ? vp0 : vp1);
  const uint4 v2 = (rank == 2) ? o : ((rank <= 1) ? vp1 : vp2);
  const uint4 v3 = (rank == 3) ? o : vp2;

  reinterpret_cast<uint4*>(out)[row_off8] = nccl_order_sum8_from_regs(ord, v0, v1, v2, v3);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, total_ctas);
  if constexpr (PDL) pdl_trigger();
}

// =============================================================================
// 5. V3 Upgraded Two-Shot Contiguous Kernels (0 COM-011, 0 COM-007, 0 dead CCTL)
// =============================================================================
template <int MODE, bool PDL, bool STRICT_BAR>
__global__ void __launch_bounds__(256)
    push_twoshot_contig_v3_kernel(const uint4* src_rows, int M, int M_MAX, int rank, Peers3 peers,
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
  const int chunks = M * SLICE_CH;
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) +
               ((size_t)(slot * NSRC + rank) * NSRC + slice) * M_MAX * SLICE_CH;
  constexpr int H8 = H / 8;
  const int stride = ctas_per_dest * blockDim.x;
  int i = b * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < chunks; i += 4 * stride) {
    const int m0 = i / SLICE_CH, c0 = i - m0 * SLICE_CH;
    const int i1 = i + stride, m1 = i1 / SLICE_CH, c1 = i1 - m1 * SLICE_CH;
    const int i2 = i + 2 * stride, m2 = i2 / SLICE_CH, c2 = i2 - m2 * SLICE_CH;
    const int i3 = i + 3 * stride, m3 = i3 / SLICE_CH, c3 = i3 - m3 * SLICE_CH;
    const uint4 v0 = src_rows[(size_t)m0 * H8 + slice * SLICE_CH + c0];
    const uint4 v1 = src_rows[(size_t)m1 * H8 + slice * SLICE_CH + c1];
    const uint4 v2 = src_rows[(size_t)m2 * H8 + slice * SLICE_CH + c2];
    const uint4 v3 = src_rows[(size_t)m3 * H8 + slice * SLICE_CH + c3];
    dst[i] = v0; dst[i1] = v1; dst[i2] = v2; dst[i3] = v3;
  }
  for (; i < chunks; i += stride) {
    const int m = i / SLICE_CH, c = i - m * SLICE_CH;
    dst[i] = src_rows[(size_t)m * H8 + slice * SLICE_CH + c];
  }
  fence_acq_rel_sys();
  __syncthreads();
  if (threadIdx.x == 0) {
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
__global__ void __launch_bounds__(SLICE_CH)
    reduce_slice_contig_v3_kernel(const __nv_bfloat16* x_local, int rank, int M_MAX,
                                  const __nv_bfloat16* rbuf, const unsigned* flags,
                                  const unsigned* ctrl, const uint8_t* order,
                                  __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq = 2u * n + 1u;
  const int slot = n & (NSLOTS - 1);
  const int m = blockIdx.x;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { red_relaxed_gpu_or_u32(timeout_flag, 1u << threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  const int c = (rank * SLICE_CH + threadIdx.x) * 8;
  const size_t e0 = (size_t)m * H + c;
  const uint4* x_u = reinterpret_cast<const uint4*>(x_local + e0);
  const uint4* rbuf_u4 = reinterpret_cast<const uint4*>(rbuf);
  const size_t i = (size_t)m * SLICE_CH + threadIdx.x;
  const uint8_t ord = ld_weak_u8(order + (e0 >> 3));
  const uint4 v0 = (rank == 0) ? *x_u : __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + 0) * NSRC + rank) * M_MAX * SLICE_CH + i);
  const uint4 v1 = (rank == 1) ? *x_u : __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + 1) * NSRC + rank) * M_MAX * SLICE_CH + i);
  const uint4 v2 = (rank == 2) ? *x_u : __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + 2) * NSRC + rank) * M_MAX * SLICE_CH + i);
  const uint4 v3 = (rank == 3) ? *x_u : __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + 3) * NSRC + rank) * M_MAX * SLICE_CH + i);
  *reinterpret_cast<uint4*>(out + e0) = nccl_order_sum8_from_regs(ord, v0, v1, v2, v3);
  if constexpr (PDL) {
    pdl_wait();
    pdl_trigger();
  }
}

template <bool PDL>
__global__ void __launch_bounds__(SLICE_CH)
    assemble_contig_v3_kernel(int rank, int M_MAX, const __nv_bfloat16* rbuf,
                              const unsigned* flags, unsigned* __restrict__ ctrl,
                              __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag, int use_xor) {
  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq = 2u * n + 2u;
  const int slot = n & (NSLOTS - 1);
  const int m = blockIdx.x;
  const uint4* rbuf_u4 = reinterpret_cast<const uint4*>(rbuf);
  const size_t i = (size_t)m * SLICE_CH + threadIdx.x;
#pragma unroll
  for (int p = 0; p < NPEER; ++p) {
    const int s = use_xor ? (rank ^ (p + 1)) : ((rank + 3 - p) & 3);
    if (threadIdx.x == 0) {
      const unsigned* f = flags + (size_t)(slot * NSRC + s) * FLAG_STRIDE;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
        if (++spins > (1u << 27)) { red_relaxed_gpu_or_u32(timeout_flag, 1u << s); break; }
      }
      fence_acquire_sys();
    }
    __syncthreads();
    const int c = (s * SLICE_CH + threadIdx.x) * 8;
    *reinterpret_cast<uint4*>(out + (size_t)m * H + c) =
        __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + s) * NSRC + s) * M_MAX * SLICE_CH + i);
  }
  if constexpr (PDL) {
    pdl_wait();
  }
  __syncthreads();
  complete_consumer_seq(ctrl, threadIdx.x, gridDim.x);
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

// push_v3: mode 0 = PARALLEL, 1 = XOR_PHASED, 2 = SINGLE_CTA_REGCACHED
void push_v3(torch::Tensor x, int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data,
             std::vector<int64_t> peers_flags, torch::Tensor ctrl, int64_t max_ctas_per_dest,
             int64_t use_xor, bool pdl, int64_t mode) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.size(1) == H && x.size(0) <= M_MAX);
  Peers3 peers = make_peers(peers_data, peers_flags);
  const int M = (int)x.size(0);
  const int chunks256 = M * (H / 16);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* cp = reinterpret_cast<unsigned*>(ctrl.data_ptr());

  if (mode == 3 && M <= 64) {
    if (pdl) launch_pdl(dim3((unsigned)M), dim3(H / 16), st, push_mcta_regcached_v3_kernel<true>, xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
    else push_mcta_regcached_v3_kernel<false><<<M, H / 16, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
    return;
  }

  if (mode == 2 && chunks256 <= 512 * 6) {
    constexpr int T = 512;
    if (chunks256 <= T * 1) {
      if (pdl) launch_pdl(dim3(1), dim3(T), st, push_single_cta_regcached_v3_kernel<T, 1, true>, xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
      else push_single_cta_regcached_v3_kernel<T, 1, false><<<1, T, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
    } else if (chunks256 <= T * 3) {
      if (pdl) launch_pdl(dim3(1), dim3(T), st, push_single_cta_regcached_v3_kernel<T, 3, true>, xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
      else push_single_cta_regcached_v3_kernel<T, 3, false><<<1, T, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
    } else {
      if (pdl) launch_pdl(dim3(1), dim3(T), st, push_single_cta_regcached_v3_kernel<T, 6, true>, xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
      else push_single_cta_regcached_v3_kernel<T, 6, false><<<1, T, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, (int)use_xor);
    }
    return;
  }

  const int block = 256;
  int ctas = (chunks256 + block - 1) / block;
  if (max_ctas_per_dest > 0 && ctas > (int)max_ctas_per_dest) ctas = (int)max_ctas_per_dest;
  if (ctas < 1) ctas = 1;
  dim3 grid((unsigned)ctas, NPEER, 1);
  if (mode == 0) {
    if (pdl) launch_pdl(grid, dim3(block), st, push_oneshot_v3_kernel<0, true>, xp, M, (int)M_MAX, (int)rank, peers, cp, ctas, (int)use_xor);
    else push_oneshot_v3_kernel<0, false><<<grid, block, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, ctas, (int)use_xor);
  } else {
    if (pdl) launch_pdl(grid, dim3(block), st, push_oneshot_v3_kernel<1, true>, xp, M, (int)M_MAX, (int)rank, peers, cp, ctas, (int)use_xor);
    else push_oneshot_v3_kernel<1, false><<<grid, block, 0, st>>>(xp, M, (int)M_MAX, (int)rank, peers, cp, ctas, (int)use_xor);
  }
}

// Drop-in ABI-compatible `push` (defaults to mode=1 XOR_PHASED, ctas capped cleanly)
void push(torch::Tensor x, int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
          torch::Tensor ctrl, int64_t max_ctas_per_dest, int64_t use_xor = 1, bool pdl = false) {
  push_v3(x, M_MAX, rank, peers_data, peers_flags, ctrl, max_ctas_per_dest, use_xor, pdl, 1);
}

void wait_reduce_v3(torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
                    torch::Tensor ctrl, torch::Tensor order, torch::Tensor out, torch::Tensor timeout_flag,
                    bool pdl = false) {
  const int M = (int)x_local.size(0);
  TORCH_CHECK(x_local.is_contiguous() && x_local.dtype() == torch::kBFloat16 && x_local.size(1) == H);
  TORCH_CHECK(order.numel() >= M * (H / 8));
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* rb = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  auto* fl = reinterpret_cast<const unsigned*>(flags.data_ptr());
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* ord = order.data_ptr<uint8_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  if (pdl) {
    launch_pdl(dim3((unsigned)M), dim3(H / 16), st, wait_reduce_v3_kernel<true>, xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, op, to);
  } else {
    wait_reduce_v3_kernel<false><<<M, H / 16, 0, st>>>(xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, op, to);
  }
}

void oneshot_ar_fused_v3(torch::Tensor x_local, int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data,
                         std::vector<int64_t> peers_flags, torch::Tensor rbuf, torch::Tensor flags,
                         torch::Tensor ctrl, torch::Tensor order, torch::Tensor out, torch::Tensor timeout_flag,
                         int64_t use_xor = 1, bool phased = true, bool pdl = false) {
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

  auto run = [&]<bool PH, bool P>() {
    if constexpr (P) {
      launch_pdl(dim3((unsigned)M), dim3(H / 16), st, oneshot_ar_fused_v3_kernel<PH, true>,
                 xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to, (int)use_xor);
    } else {
      oneshot_ar_fused_v3_kernel<PH, false><<<M, H / 16, 0, st>>>(
          xp, M, (int)M_MAX, (int)rank, peers, rb, fl, ct, ord, op, to, (int)use_xor);
    }
  };
  if (phased) {
    if (pdl) run.template operator()<true, true>();
    else run.template operator()<true, false>();
  } else {
    if (pdl) run.template operator()<false, true>();
    else run.template operator()<false, false>();
  }
}

void topksum_p2p_v3(torch::Tensor route_out, torch::Tensor topk_ids, torch::Tensor out,
                    int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                    c10::optional<torch::Tensor> rbuf, c10::optional<torch::Tensor> flags,
                    torch::Tensor ctrl, c10::optional<torch::Tensor> order, c10::optional<torch::Tensor> timeout_flag,
                    int64_t split_h = 3, int64_t use_xor = 1, bool phased = true, bool fuse_reduce = true,
                    bool pdl = false) {
  const int M = (int)out.size(0);
  const int topk = (int)topk_ids.size(1);
  TORCH_CHECK(M >= 1 && M <= 16 && M <= M_MAX && out.is_contiguous() && out.dtype() == torch::kBFloat16 && out.size(1) == H);
  TORCH_CHECK(route_out.is_contiguous() && route_out.dtype() == torch::kBFloat16 && topk_ids.is_contiguous() && topk_ids.dtype() == torch::kInt32);
  TORCH_CHECK(topk >= 1 && topk <= 16);
  Peers3 peers = make_peers(peers_data, peers_flags);
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* ro = reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr());
  auto* ids = topk_ids.data_ptr<int32_t>();
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* rb = rbuf.has_value() ? reinterpret_cast<const __nv_bfloat16*>(rbuf->data_ptr()) : nullptr;
  auto* fl = flags.has_value() ? reinterpret_cast<const unsigned*>(flags->data_ptr()) : nullptr;
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* ord = order.has_value() ? order->data_ptr<uint8_t>() : nullptr;
  auto* to = timeout_flag.has_value() ? reinterpret_cast<unsigned*>(timeout_flag->data_ptr()) : nullptr;
  if (fuse_reduce) {
    TORCH_CHECK(rb && fl && ord && to, "fuse_reduce=true requires rbuf, flags, order, timeout_flag");
  }

  auto launch = [&]<int SH, bool PH, bool FR, bool P>() {
    dim3 g((unsigned)M, (unsigned)SH, 1);
    dim3 b((unsigned)((H / 8) / SH), 1, 1);
    if constexpr (P) {
      launch_pdl(g, b, st, topksum_p2p_v3_kernel<SH, PH, FR, true>,
                 ro, ids, op, M, (int)M_MAX, topk, (int)rank, peers, rb, fl, ct, ord, to, (int)use_xor);
    } else {
      topksum_p2p_v3_kernel<SH, PH, FR, false><<<g, b, 0, st>>>(
          ro, ids, op, M, (int)M_MAX, topk, (int)rank, peers, rb, fl, ct, ord, to, (int)use_xor);
    }
  };
  auto dispatch_sh = [&]<int SH>() {
    if (phased && fuse_reduce && pdl) launch.template operator()<SH, true, true, true>();
    else if (phased && fuse_reduce && !pdl) launch.template operator()<SH, true, true, false>();
    else if (!phased && fuse_reduce && pdl) launch.template operator()<SH, false, true, true>();
    else if (!phased && fuse_reduce && !pdl) launch.template operator()<SH, false, true, false>();
    else if (phased && !fuse_reduce && pdl) launch.template operator()<SH, true, false, true>();
    else if (phased && !fuse_reduce && !pdl) launch.template operator()<SH, true, false, false>();
    else if (!phased && !fuse_reduce && pdl) launch.template operator()<SH, false, false, true>();
    else launch.template operator()<SH, false, false, false>();
  };

#if (H % 384) == 0
  if (split_h == 6) { dispatch_sh.template operator()<6>(); return; }
  if (split_h == 3) { dispatch_sh.template operator()<3>(); return; }
#endif
  if (split_h == 2) { dispatch_sh.template operator()<2>(); return; }
  dispatch_sh.template operator()<1>();
}

void all_reduce_twoshot_v3(torch::Tensor x, torch::Tensor out, int64_t M_MAX, int64_t rank, torch::Tensor rbuf2,
                           torch::Tensor flags2, std::vector<int64_t> peers_data2, std::vector<int64_t> peers_flags2,
                           torch::Tensor ctrl2, torch::Tensor order, torch::Tensor timeout_flag,
                           int64_t max_ctas_per_dest, int64_t use_xor = 0, bool pdl = false) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.size(1) == H && x.size(0) <= M_MAX);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == x.sizes());
  Peers3 peers = make_peers(peers_data2, peers_flags2);
  const int M = (int)x.size(0);
  const int block = 256;
  const int max_chunks_ctas = (M * SLICE_CH + block - 1) / block;
  const int64_t slice_bytes = (int64_t)M * SLICE_CH * 16;
  const bool strict_bar = (M > 96) && (slice_bytes > 224 * 1024);
  const int eff_xor = (use_xor && slice_bytes <= 128 * 1024) ? 1 : 0;
  int auto_cap = (slice_bytes <= 112 * 1024) ? 16 : ((slice_bytes <= 224 * 1024) ? 4 : 2);
  int cap = (max_ctas_per_dest > 0) ? (int)max_ctas_per_dest : auto_cap;
  int ctas = std::max(1, std::min(max_chunks_ctas, cap));
  auto st = c10::cuda::getCurrentCUDAStream().stream();
  auto* ctrl = reinterpret_cast<unsigned*>(ctrl2.data_ptr());
  auto* fl = reinterpret_cast<const unsigned*>(flags2.data_ptr());
  auto* rb = reinterpret_cast<const __nv_bfloat16*>(rbuf2.data_ptr());
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* ord = order.data_ptr<uint8_t>();
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  dim3 pg((unsigned)ctas, NPEER, 1);

  if (pdl) {
    if (strict_bar) {
      launch_pdl(pg, dim3(block), st, push_twoshot_contig_v3_kernel<0, true, true>, reinterpret_cast<const uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, reduce_slice_contig_v3_kernel<true>, xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(pg, dim3(block), st, push_twoshot_contig_v3_kernel<1, true, true>, reinterpret_cast<const uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, assemble_contig_v3_kernel<true>, (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    } else {
      launch_pdl(pg, dim3(block), st, push_twoshot_contig_v3_kernel<0, true, false>, reinterpret_cast<const uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, reduce_slice_contig_v3_kernel<true>, xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(pg, dim3(block), st, push_twoshot_contig_v3_kernel<1, true, false>, reinterpret_cast<const uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, assemble_contig_v3_kernel<true>, (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    }
  } else {
    push_twoshot_contig_v3_kernel<0, false, false><<<pg, block, 0, st>>>(reinterpret_cast<const uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
    reduce_slice_contig_v3_kernel<false><<<M, SLICE_CH, 0, st>>>(xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
    push_twoshot_contig_v3_kernel<1, false, false><<<pg, block, 0, st>>>(reinterpret_cast<const uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
    assemble_contig_v3_kernel<false><<<M, SLICE_CH, 0, st>>>((int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_shared", &alloc_shared);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("push", &push, py::arg("x"), py::arg("M_MAX"), py::arg("rank"), py::arg("peers_data"),
        py::arg("peers_flags"), py::arg("ctrl"), py::arg("max_ctas_per_dest"), py::arg("use_xor") = 1,
        py::arg("pdl") = false);
  m.def("push_v3", &push_v3, py::arg("x"), py::arg("M_MAX"), py::arg("rank"), py::arg("peers_data"),
        py::arg("peers_flags"), py::arg("ctrl"), py::arg("max_ctas_per_dest"), py::arg("use_xor") = 1,
        py::arg("pdl") = false, py::arg("mode") = 1);
  m.def("wait_reduce_v3", &wait_reduce_v3, py::arg("x_local"), py::arg("rank"), py::arg("M_MAX"),
        py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"), py::arg("order"), py::arg("out"),
        py::arg("timeout_flag"), py::arg("pdl") = false);
  m.def("oneshot_ar_fused_v3", &oneshot_ar_fused_v3, py::arg("x_local"), py::arg("M_MAX"), py::arg("rank"),
        py::arg("peers_data"), py::arg("peers_flags"), py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"),
        py::arg("order"), py::arg("out"), py::arg("timeout_flag"), py::arg("use_xor") = 1,
        py::arg("phased") = true, py::arg("pdl") = false);
  m.def("topksum_p2p_v3", &topksum_p2p_v3, py::arg("route_out"), py::arg("topk_ids"), py::arg("out"),
        py::arg("M_MAX"), py::arg("rank"), py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf") = py::none(), py::arg("flags") = py::none(), py::arg("ctrl") = py::none(),
        py::arg("order") = py::none(), py::arg("timeout_flag") = py::none(),
        py::arg("split_h") = 3, py::arg("use_xor") = 1, py::arg("phased") = true,
        py::arg("fuse_reduce") = true, py::arg("pdl") = false);
  m.def("all_reduce_twoshot_v3", &all_reduce_twoshot_v3, py::arg("x"), py::arg("out"), py::arg("M_MAX"),
        py::arg("rank"), py::arg("rbuf2"), py::arg("flags2"), py::arg("peers_data2"), py::arg("peers_flags2"),
        py::arg("ctrl2"), py::arg("order"), py::arg("timeout_flag"), py::arg("max_ctas_per_dest"),
        py::arg("use_xor") = 0, py::arg("pdl") = false);
}
