// One-shot push all-reduce over PCIe P2P for decode-sized [M, 5120] bf16, TP4.
//
// Platform rule (measured, p2p_bw_all.py & RD12 Front FF): one GPU must write to ONE PCIe peer at a time —
// simultaneous multi-peer writes hit SM120's One-PCIe-Aperture-Egress cliff (25.2x collapse on 3-peer STG/TMA,
// -93.7% on cross-engine CE+SM+TMA; inbound 3-to-1 pulls remain 100% immune at 51.4/56.6 GB/s x16).
// push_phased therefore streams to peer 0, then peer 1, then peer 2, inside one launch:
// CTAs are partitioned by destination and a destination's CTAs wait (spin on a local counter) until the previous
// destination's CTAs have issued their stores. Per CTA a gpu-scope fence orders the stores before the counter; the last
// CTA of each phase does one system fence + st.release.sys of the peer's flag (one PCIe round trip per phase).
//
// Sequence numbers: a per-rank device counter of completed all-reduces (bumped by the consumer's last CTA). Every rank
// runs the same all-reduces in the same order, so counters agree; slot = seq % NSLOTS. No per-graph bookkeeping: works
// across target graphs, drafter graphs and eager calls alike.
//
// Layout per rank: data [NSLOTS][4 src][M_MAX][H] bf16, flags [NSLOTS][4 src][32] u32 (128 B per flag).
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

// hidden size of the message rows: 5120 (DeepSeek-V4.1-Flash) unless the build passes -DP2P_AR_H=<width> (4096 for
// GLM-5.3-Flash; p2p_allreduce_sm120.py: VLLM_MOET_P2P_AR_H). A plain -DH=... on the command line would clobber the
// template parameter `H` of torch's headers, hence the indirection; H itself is defined after the includes.
#ifdef P2P_AR_H
#define H P2P_AR_H
#else
#define H 5120
#endif
#define NSRC 4
#define NPEER 3
#define NSLOTS 4
#define FLAG_STRIDE 32
#define M_MAX_G 64

// Fail closed on peer spin-wait timeout: record the offending peer bit, make it visible across the system,
// and trap the kernel loudly instead of breaking out to sum stale receive-slot memory.
// Compile with -DP2P_AR_TRAP_ON_TIMEOUT=0 (VLLM_MOET_P2P_AR_TRAP_ON_TIMEOUT=0) only for diagnostic bring-up.
#ifndef P2P_AR_TRAP_ON_TIMEOUT
#define P2P_AR_TRAP_ON_TIMEOUT 1
#endif

__device__ __forceinline__ void p2p_wait_timeout(unsigned* timeout_flag, int peer_rank) {
  atomicOr(timeout_flag, 1u << peer_rank);
#if P2P_AR_TRAP_ON_TIMEOUT
  __threadfence_system();
  __trap();
#endif
}

struct Peers3 {
  __nv_bfloat16* data[NPEER];
  unsigned* flags[NPEER];
};

__device__ __forceinline__ __nv_bfloat16* peer_data_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.data[0] : ((pidx == 1) ? peers.data[1] : peers.data[2]);
}
__device__ __forceinline__ unsigned* peer_flag_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.flags[0] : ((pidx == 1) ? peers.flags[1] : peers.flags[2]);
}


__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_relaxed_sys_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}
__device__ __forceinline__ unsigned ld_relaxed_gpu_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
__device__ __forceinline__ unsigned ld_volatile_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// NCCL's summation order, measured at start-up (p2p_allreduce_sm120.py: nccl_order_tables): one byte per 8
// consecutive elements of the [M, H] message, r0 | r1 << 2 | r2 << 4 | r3 << 6 for ((x_r0 + x_r1) + x_r2) + x_r3 with
// one bf16 rounding per add, as NCCL's reduce kernels add (__hadd2). src(r) points at rank r's 8 elements.
template <typename Src>
__device__ __forceinline__ uint4 nccl_order_sum8(unsigned order, Src src) {
  uint4 v[NSRC];
#pragma unroll
  for (int p = 0; p < NSRC; ++p) v[p] = __ldcg(src((order >> (2 * p)) & 3u));
  uint4 acc;
  const __nv_bfloat162* a[NSRC];
#pragma unroll
  for (int p = 0; p < NSRC; ++p) a[p] = reinterpret_cast<const __nv_bfloat162*>(&v[p]);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&acc);
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] = __hadd2(__hadd2(__hadd2(a[0][k], a[1][k]), a[2][k]), a[3][k]);
  return acc;
}

__device__ __forceinline__ int peer_index(int rank, int dest) { return dest - (dest > rank ? 1 : 0); }

// ctrl: [0] seq counter (completed all-reduces), [1..3] phase counters, [4] consumer done counter
template <bool PDL>
__global__ void push_phased_kernel(__nv_bfloat16* x, int M, int M_MAX, int rank, Peers3 peers,
                                   unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % NSLOTS;
  unsigned* phase = ctrl + 1;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
    }
    __syncthreads();
  }
  if constexpr (PDL) {
    if (p == NPEER - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  const int chunks = M * (H / 8);
  uint4* src = reinterpret_cast<uint4*>(x);
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX * (H / 8);
  for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) dst[i] = src[i];
  __threadfence();  // gpu scope: this thread's P2P stores are ordered before the phase counter
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1) {  // last CTA of this destination
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if (p == NPEER - 1) {  // every CTA of every phase has passed its spin by now: reset for the next all-reduce
        phase[0] = 0u; phase[1] = 0u; phase[2] = 0u;
      }
    }
  }
}

// Fused MoE topk-sum + shared-expert add + phased P2P push (bit-exact with _moet_topksum_add_kernel + push_phased_kernel).
template <bool PDL>
__global__ void topksum_push_xor_kernel(
    __nv_bfloat16* route_output,
    int32_t* route_ids,
    __nv_bfloat16* shared,
    __nv_bfloat16* __restrict__ out,
    int M, int M_MAX, int num_topk, int shared_stride8,
    int rank, Peers3 peers, unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % NSLOTS;
  unsigned* phase = ctrl + 1;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
    }
    __syncthreads();
  }
  if constexpr (PDL) {
    if (p == NPEER - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  constexpr int H8 = H / 8;
  const int chunks = M * H8;
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX * H8;
  if (p == 0) {
    uint4* r_u4 = reinterpret_cast<uint4*>(route_output);
    uint4* s_u4 = reinterpret_cast<uint4*>(shared);
    uint4* o_u4 = reinterpret_cast<uint4*>(out);
    for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) {
      const int m = i / H8;
      const int c8 = i - m * H8;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      int32_t* ids_m = route_ids + (size_t)m * num_topk;
      for (int r = 0; r < num_topk; ++r) {
        if (ids_m[r] >= 0) {
          const uint4 rv = r_u4[((size_t)m * num_topk + r) * H8 + c8];
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(bp[k]);
            acc[2 * k]     = __fadd_rn(acc[2 * k],     f.x);
            acc[2 * k + 1] = __fadd_rn(acc[2 * k + 1], f.y);
          }
        }
      }
      const uint4 sv = s_u4[(size_t)m * shared_stride8 + c8];
      const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
      uint4 res;
      __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 sf = __bfloat1622float2(sp[k]);
        const float s0 = __bfloat162float(__float2bfloat16(acc[2 * k]));
        const float s1 = __bfloat162float(__float2bfloat16(acc[2 * k + 1]));
        op[k] = __halves2bfloat162(__float2bfloat16(__fadd_rn(s0, sf.x)),
                                   __float2bfloat16(__fadd_rn(s1, sf.y)));
      }
      o_u4[i] = res;
      dst[i] = res;
    }
  } else {
    const uint4* src = reinterpret_cast<const uint4*>(out);
    for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) {
      dst[i] = __ldcg(src + i);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1) {
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if (p == NPEER - 1) {
        phase[0] = 0u; phase[1] = 0u; phase[2] = 0u;
      }
    }
  }
}

// grid: M CTAs (one row each), block: H/16 = 320 threads, 16 elements per thread.
// Sums x_local (own contribution, read from the producer's output) and the 3 peers' slots in NCCL's order.
template <bool NORM, bool PDL = false>
__global__ void wait_reduce_kernel(__nv_bfloat16* x_local, int rank, int M_MAX,
                                   __nv_bfloat16* rbuf, unsigned* flags,
                                   unsigned* __restrict__ ctrl, const uint8_t* __restrict__ order,
                                   __nv_bfloat16* residual,
                                   const __nv_bfloat16* __restrict__ weight, float eps, __nv_bfloat16* __restrict__ out,
                                   __nv_bfloat16* __restrict__ residual_out, unsigned* __restrict__ timeout_flag) {
  __shared__ float red[32];
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % NSLOTS;
  const int m = blockIdx.x;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
  const int c = threadIdx.x * 16;
  const size_t e0 = (size_t)m * H + c;
  uint4 sum[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sum[h] = nccl_order_sum8(order[(e0 >> 3) + h], [&](unsigned s) {
      return reinterpret_cast<const uint4*>((s == (unsigned)rank)
                                                ? x_local + e0 + 8 * h
                                                : rbuf + ((size_t)(slot * NSRC + s) * M_MAX + m) * H + c + 8 * h);
    });
  }
  const __nv_bfloat16* acc = reinterpret_cast<const __nv_bfloat16*>(sum);
  if (!NORM) {
    reinterpret_cast<uint4*>(out + e0)[0] = sum[0];
    reinterpret_cast<uint4*>(out + e0)[1] = sum[1];
  } else {
    // all-reduce result (NCCL's bits), + residual in fp32, residual stored as bf16, RMSNorm over it
    float z[16]; float ss = 0.f;
    const __nv_bfloat16* r = residual + (size_t)m * H + c;
    const uint4 a = reinterpret_cast<const uint4*>(r)[0], bq = reinterpret_cast<const uint4*>(r)[1];
    const __nv_bfloat16* pa = reinterpret_cast<const __nv_bfloat16*>(&a);
    const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&bq);
    __nv_bfloat16 ro[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float v = __bfloat162float(acc[k]) + __bfloat162float(k < 8 ? pa[k] : pb[k - 8]);
      ro[k] = __float2bfloat16(v);
      z[k] = __bfloat162float(ro[k]);
      ss += z[k] * z[k];
    }
    reinterpret_cast<uint4*>(residual_out + (size_t)m * H + c)[0] = reinterpret_cast<uint4*>(ro)[0];
    reinterpret_cast<uint4*>(residual_out + (size_t)m * H + c)[1] = reinterpret_cast<uint4*>(ro)[1];
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 32) {
      float v = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
#pragma unroll
      for (int o2 = 16; o2 > 0; o2 >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o2);
      if (threadIdx.x == 0) red[0] = v;
    }
    __syncthreads();
    const float rstd = rsqrtf(red[0] / (float)H + eps);
    __nv_bfloat16 o[16];
    const __nv_bfloat16* w = weight + c;
#pragma unroll
    for (int k = 0; k < 16; ++k) o[k] = __float2bfloat16(z[k] * rstd * __bfloat162float(w[k]));
    reinterpret_cast<uint4*>(out + (size_t)m * H + c)[0] = reinterpret_cast<uint4*>(o)[0];
    reinterpret_cast<uint4*>(out + (size_t)m * H + c)[1] = reinterpret_cast<uint4*>(o)[1];
  }
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  // the last CTA to finish bumps the completed-all-reduce counter (every CTA has read it by then)
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned d = atomicAdd(ctrl + 4, 1u);
    if (d == gridDim.x - 1) { ctrl[4] = 0u; atomicAdd(ctrl, 1u); }
  }
}


// ---- all-gather (bit-exact): the same phased push, generic row width (16-B chunks), consumer concatenates the 4 sources ----
#define CH_MAX 4096  // 64 KB rows: the lm_head logits [rows, 32320] bf16 = 4040 chunks per rank

__global__ void push_phased_gather_kernel(const uint4* __restrict__ x, int M, int row_chunks, int rank, Peers3 peers,
                                          unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % NSLOTS;
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
  unsigned* phase = ctrl + 1;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
    }
    __syncthreads();
  }
  const int chunks = M * row_chunks;
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX_G * CH_MAX;
  for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) {
    const int m = i / row_chunks, c = i - m * row_chunks;
    dst[(size_t)m * CH_MAX + c] = x[i];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1) {
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

// out[m][s*row_chunks + c] = (s == rank) ? x[m][c] : slot[s][m][c];  grid = (M * ctas_per_row) CTAs x 256 threads
__global__ void wait_gather_kernel(const uint4* __restrict__ x_local, int rank, int M, int row_chunks,
                                   const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
                                   unsigned* __restrict__ ctrl, uint4* __restrict__ out,
                                   unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % NSLOTS;
  const int m = blockIdx.x / ctas_per_row;
  const int rc = blockIdx.x - m * ctas_per_row;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
#pragma unroll
  for (int s = 0; s < NSRC; ++s) {
    const uint4* src = (s == rank) ? x_local + (size_t)m * row_chunks
                                   : rbuf + ((size_t)(slot * NSRC + s) * M_MAX_G + m) * CH_MAX;
    uint4* o = out + (size_t)m * (NSRC * row_chunks) + (size_t)s * row_chunks;
    for (int c = rc * blockDim.x + threadIdx.x; c < row_chunks; c += ctas_per_row * blockDim.x)
      o[c] = (s == rank) ? src[c] : __ldcg(src + c);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned d = atomicAdd(ctrl + 4, 1u);
    if (d == gridDim.x - 1) { ctrl[4] = 0u; atomicAdd(ctrl, 1u); }
  }
}


// ---- two-shot all-reduce (reduce-scatter + all-gather) for the larger decode batches (C8: [48, 5120]) -----------------
// Phase p of a push goes to rank (rank + 1 + p) % 4 (or XOR rank ^ (p + 1) when use_xor=1), so every GPU writes to one
// peer at a time (platform rule) and every peer receives from one source at a time. Slice j = columns
// [j*(H/4), (j+1)*(H/4)) = SLICE_CH x 16 B per row. Buffers: a second set (rbuf2 / flags2 / ctrl2) so a one-shot
// all-reduce of another shape in the same step cannot alias a slot.
//   RS: rank r pushes x[:, slice d] to each peer d (flag seq_rs = 2n+1); rank j sums slice j over the 4 sources in fixed
//       order (own rows from x) and writes it into out[:, slice j].
//   AG: rank j pushes out[:, slice j] to every peer (flag seq_ag = 2n+2); each rank copies the 3 received slices into out.
// On rank p the RS data of source r lands in [src=r][slice p] and the AG data of source j in [src=j][slice j]: disjoint.
//
// Wave-2 SM120 opt-in path (pdl || use_xor):
//   - Contiguous per-slice rbuf2 layout [slot][src][slice][m][c] (identical byte footprint, zero strided PCIe gaps)
//   - Unroll-4 load-before-store PCIe coalescing + separate RS (ctrl+1..3) / AG (ctrl+5..7) phase counters
//   - Programmatic Dependent Launch (griddepcontrol.wait / launch_dependents) overlapping RS/AG phase-2 tails
//   - Pipelined per-peer AG assemble (copies peers p=0,1 immediately while waiting on peer p=2)
//   - Slice-byte adaptive dispatch: 3-kernel fused (RS push -> reduce+AG push -> assemble) for slice <= 112 KB,
//     4-kernel low-CTA (4 CTAs for <= 224 KB, 2 CTAs above; strict inter-phase fence for M > 96 to prevent PCIe
//     posted-write multi-peer collision on large transfers).
#define SLICE_CH (H / 8 / NSRC)  // 160 chunks of 16 B for H=5120, 224 for H=7168

// Legacy strided cyclic two-shot kernels (used verbatim when pdl=false and use_xor=0)
template <int MODE>
__global__ void push_twoshot_kernel(const uint4* __restrict__ src_rows, int M, int M_MAX, int rank, Peers3 peers,
                                    unsigned* __restrict__ ctrl, int ctas_per_dest) {
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + (MODE == 0 ? 1u : 2u);
  const int slot = n % NSLOTS;
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int d = (rank + 1 + p) & 3;
  const int pidx = peer_index(rank, d);
  unsigned* phase = ctrl + 1;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
    }
    __syncthreads();
  }
  const int slice = (MODE == 0) ? d : rank;
  const int chunks = M * SLICE_CH;
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * NSRC + rank) * M_MAX * (H / 8) + slice * SLICE_CH;
  for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) {
    const int m = i / SLICE_CH, c = i - m * SLICE_CH;
    dst[(size_t)m * (H / 8) + c] = src_rows[(size_t)m * (H / 8) + slice * SLICE_CH + c];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1) {
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

// grid: M CTAs, block: SLICE_CH threads (one 16-B chunk = 8 bf16 each). out[:, slice rank] = sum over sources in NCCL's
// order.
__global__ void reduce_slice_kernel(const __nv_bfloat16* __restrict__ x_local, int rank, int M_MAX,
                                    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
                                    const unsigned* __restrict__ ctrl, const uint8_t* __restrict__ order,
                                    __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + 1u;
  const int slot = n % NSLOTS;
  const int m = blockIdx.x;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
  const int c = (rank * SLICE_CH + threadIdx.x) * 8;  // element column
  const size_t e0 = (size_t)m * H + c;
  *reinterpret_cast<uint4*>(out + e0) = nccl_order_sum8(order[e0 >> 3], [&](unsigned s) {
    return reinterpret_cast<const uint4*>((s == (unsigned)rank) ? x_local + e0
                                                                : rbuf + ((size_t)(slot * NSRC + s) * M_MAX + m) * H + c);
  });
}

// grid: M CTAs, block: SLICE_CH threads. out[:, slice s] = received slice s for s != rank; the last CTA bumps ctrl[0].
__global__ void assemble_kernel(int rank, int M_MAX, const __nv_bfloat16* __restrict__ rbuf,
                                const unsigned* __restrict__ flags, unsigned* __restrict__ ctrl,
                                __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + 2u;
  const int slot = n % NSLOTS;
  const int m = blockIdx.x;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
#pragma unroll
  for (int s = 0; s < NSRC; ++s) {
    if (s == rank) continue;
    const int c = (s * SLICE_CH + threadIdx.x) * 8;
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(rbuf + ((size_t)(slot * NSRC + s) * M_MAX + m) * H + c));
    *reinterpret_cast<uint4*>(out + (size_t)m * H + c) = v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned d = atomicAdd(ctrl + 4, 1u);
    if (d == gridDim.x - 1) { ctrl[4] = 0u; atomicAdd(ctrl, 1u); }
  }
}

// Wave-2 contiguous-slice two-shot kernels (opt-in via pdl || use_xor)
template <int MODE, bool PDL, bool STRICT_BAR>
__global__ void push_twoshot_contig_kernel(uint4* src_rows, int M, int M_MAX, int rank, Peers3 peers,
                                           unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
  const int pidx = peer_index(rank, d);
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + (MODE == 0 ? 1u : 2u);
  const int slot = n % NSLOTS;
  unsigned* phase = (MODE == 0) ? (ctrl + 1) : (ctrl + 5);
  const unsigned wait_target = STRICT_BAR ? (unsigned)(ctas_per_dest + 1) : (unsigned)ctas_per_dest;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < wait_target) {}
    }
    __syncthreads();
  }
  if constexpr (PDL) {
    if (p == NPEER - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1u) {
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * NSRC + rank) * FLAG_STRIDE, seq);
      if constexpr (STRICT_BAR) {
        if (p < NPEER - 1) atomicAdd(phase + p, 1u);
      }
      if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

template <bool PDL>
__global__ void reduce_slice_contig_kernel(__nv_bfloat16* x_local, int rank, int M_MAX,
                                           __nv_bfloat16* rbuf, unsigned* flags,
                                           unsigned* ctrl, const uint8_t* __restrict__ order,
                                           __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + 1u;
  const int slot = n % NSLOTS;
  const int m = blockIdx.x;
  if (threadIdx.x < NSRC && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * NSRC + threadIdx.x) * FLAG_STRIDE;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  const int c = (rank * SLICE_CH + threadIdx.x) * 8;
  const size_t e0 = (size_t)m * H + c;
  const uint4* rbuf_u4 = reinterpret_cast<const uint4*>(rbuf);
  const size_t i = (size_t)m * SLICE_CH + threadIdx.x;
  *reinterpret_cast<uint4*>(out + e0) = nccl_order_sum8(order[e0 >> 3], [&](unsigned s) {
    return (s == (unsigned)rank)
               ? reinterpret_cast<const uint4*>(x_local + e0)
               : (rbuf_u4 + ((size_t)(slot * NSRC + s) * NSRC + rank) * M_MAX * SLICE_CH + i);
  });
  if constexpr (PDL) {
    // Ensure push<0> has retired before reduce_slice retires so AG push<1> never overlaps PCIe writes with RS push<0>.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}

// Fused RS-reduce + AG-push kernel for small/medium slices (<= 112 KB): saves one kernel launch + L2 roundtrip.
// Safe in-place (out == x): push<0> reads x[:, slice d] (d != rank); p=0 reads/writes slice rank only.
__global__ void reduce_push_ag_pdl_kernel(__nv_bfloat16* x_local, __nv_bfloat16* __restrict__ out,
                                          int M, int M_MAX, int rank, Peers3 peers,
                                          __nv_bfloat16* rbuf, unsigned* flags,
                                          unsigned* __restrict__ ctrl, const uint8_t* __restrict__ order,
                                          unsigned* __restrict__ timeout_flag, int ctas_per_dest, int use_xor) {
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
  const int pidx = peer_index(rank, d);
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq_rs = 2u * n + 1u;
  const unsigned seq_ag = 2u * n + 2u;
  const int slot = n % NSLOTS;
  unsigned* phase = ctrl + 5;
  const size_t slot_base = (size_t)slot * NSRC;
  constexpr int H8 = H / 8;
  const int chunks = M * SLICE_CH;
  const int stride = ctas_per_dest * blockDim.x;
  uint4* dst = reinterpret_cast<uint4*>(peer_data_ptr(peers, pidx)) +
               ((slot_base + rank) * NSRC + rank) * M_MAX * SLICE_CH;

  if (p == 0) {
    if (threadIdx.x < NSRC && threadIdx.x != rank) {
      const unsigned* f = flags + (slot_base + threadIdx.x) * FLAG_STRIDE;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq_rs) < 0) {
        if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, threadIdx.x); break; }
      }
      fence_acquire_sys();
    }
    __syncthreads();
    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_local);
    uint4* out_u4 = reinterpret_cast<uint4*>(out);
    const uint4* rbuf_u4 = reinterpret_cast<const uint4*>(rbuf);
    uint4 reg_v[4];
    int r = 0;
    for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += stride, ++r) {
      const int m = i / SLICE_CH, c = i - m * SLICE_CH;
      const size_t row_off = (size_t)m * H8 + rank * SLICE_CH + c;
      const uint4 sum = nccl_order_sum8(order[row_off], [&](unsigned s) {
        return (s == (unsigned)rank)
                   ? (src_u4 + row_off)
                   : (rbuf_u4 + ((slot_base + s) * NSRC + rank) * M_MAX * SLICE_CH + i);
      });
      out_u4[row_off] = sum;
      if (r < 4) reg_v[r] = sum;
    }
    // Wait for RS push<0> to completely retire before issuing AG p=0 PCIe writes (strict 1-peer-at-a-time).
    asm volatile("griddepcontrol.wait;" ::: "memory");
    r = 0;
    for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += stride, ++r) {
      if (r < 4) {
        dst[i] = reg_v[r];
      } else {
        const int m = i / SLICE_CH, c = i - m * SLICE_CH;
        dst[i] = out_u4[(size_t)m * H8 + rank * SLICE_CH + c];
      }
    }
  } else {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
      // Subsequent out_u4 reads are L1-cached (written by p == 0): emit one post-loop acquire fence.
      fence_acquire_gpu();
    }
    __syncthreads();
    if (p == NPEER - 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const uint4* out_u4 = reinterpret_cast<const uint4*>(out);
    int i = b * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < chunks; i += 4 * stride) {
      const int m0 = i / SLICE_CH, c0 = i - m0 * SLICE_CH;
      const int i1 = i + stride, m1 = i1 / SLICE_CH, c1 = i1 - m1 * SLICE_CH;
      const int i2 = i + 2 * stride, m2 = i2 / SLICE_CH, c2 = i2 - m2 * SLICE_CH;
      const int i3 = i + 3 * stride, m3 = i3 / SLICE_CH, c3 = i3 - m3 * SLICE_CH;
      const uint4 v0 = out_u4[(size_t)m0 * H8 + rank * SLICE_CH + c0];
      const uint4 v1 = out_u4[(size_t)m1 * H8 + rank * SLICE_CH + c1];
      const uint4 v2 = out_u4[(size_t)m2 * H8 + rank * SLICE_CH + c2];
      const uint4 v3 = out_u4[(size_t)m3 * H8 + rank * SLICE_CH + c3];
      dst[i] = v0; dst[i1] = v1; dst[i2] = v2; dst[i3] = v3;
    }
    for (; i < chunks; i += stride) {
      const int m = i / SLICE_CH, c = i - m * SLICE_CH;
      dst[i] = out_u4[(size_t)m * H8 + rank * SLICE_CH + c];
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1u) {
      __threadfence_system();
      st_release_sys_u32(peer_flag_ptr(peers, pidx) + (slot_base + rank) * FLAG_STRIDE, seq_ag);
      if (p == NPEER - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

template <bool PDL>
__global__ void assemble_contig_kernel(int rank, int M_MAX, __nv_bfloat16* rbuf,
                                       unsigned* flags, unsigned* __restrict__ ctrl,
                                       __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag,
                                       int use_xor) {
  const unsigned n = ld_volatile_u32(ctrl);
  const unsigned seq = 2u * n + 2u;
  const int slot = n % NSLOTS;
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
        if (++spins > (1u << 27)) { p2p_wait_timeout(timeout_flag, s); break; }
      }
      fence_acquire_sys();
    }
    __syncthreads();
    const int c = (s * SLICE_CH + threadIdx.x) * 8;
    const uint4 v = __ldcg(rbuf_u4 + ((size_t)(slot * NSRC + s) * NSRC + s) * M_MAX * SLICE_CH + i);
    *reinterpret_cast<uint4*>(out + (size_t)m * H + c) = v;
  }
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned d = atomicAdd(ctrl + 4, 1u);
    if (d == gridDim.x - 1) { ctrl[4] = 0u; atomicAdd(ctrl, 1u); }
  }
}

// ---- host ---------------------------------------------------------------------------------------------------------
static void check(cudaError_t e, const char* what) { TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e)); }

// Match hardware L1/SMEM carveout bin on 0 B-SMEM PDL kernels to prevent CTA-piling serialization
// against >0 B-SMEM neighbors (33% on sm_120 128 KB L1/SMEM; 16% on sm_100/103 256 KB L1/SMEM).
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

// peers_data / peers_flags: the 3 REMOTE ranks in increasing rank order (own rank skipped)
void push(torch::Tensor x, int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
          torch::Tensor ctrl, int64_t max_ctas_per_dest, int64_t use_xor, bool pdl = false) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.size(1) == H && x.size(0) <= M_MAX);
  TORCH_CHECK(peers_data.size() == NPEER && peers_flags.size() == NPEER);
  Peers3 peers;
  for (int p = 0; p < NPEER; ++p) {
    peers.data[p] = reinterpret_cast<__nv_bfloat16*>(peers_data[p]);
    peers.flags[p] = reinterpret_cast<unsigned*>(peers_flags[p]);
  }
  const int M = x.size(0);
  const int chunks = M * (H / 8);
  const int block = 256;
  int ctas = (chunks + block - 1) / block;
  if (ctas > max_ctas_per_dest) ctas = max_ctas_per_dest;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (pdl) {
    launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), stream.stream(), push_phased_kernel<true>,
               reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), M, (int)M_MAX, (int)rank, peers,
               reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas, (int)use_xor);
  } else {
    push_phased_kernel<false><<<ctas * NPEER, block, 0, stream>>>(reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), M, M_MAX,
                                                                  (int)rank, peers, reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas,
                                                                  (int)use_xor);
  }
}

void topksum_push(torch::Tensor route_output, torch::Tensor route_ids, torch::Tensor shared, torch::Tensor out,
                  int64_t num_topk, int64_t M_MAX, int64_t rank, std::vector<int64_t> peers_data,
                  std::vector<int64_t> peers_flags, torch::Tensor ctrl, int64_t max_ctas_per_dest, int64_t use_xor,
                  bool pdl = false) {
  TORCH_CHECK(out.is_contiguous() && out.dtype() == torch::kBFloat16 && out.dim() == 2 && out.size(1) == H && out.size(0) <= M_MAX);
  TORCH_CHECK(route_output.is_contiguous() && route_output.dtype() == torch::kBFloat16);
  TORCH_CHECK(route_ids.is_contiguous() && route_ids.dtype() == torch::kInt32);
  TORCH_CHECK(shared.dtype() == torch::kBFloat16 && shared.dim() == 2 && shared.size(0) == out.size(0) && shared.size(1) == H);
  TORCH_CHECK(shared.stride(1) == 1 && (shared.stride(0) % 8) == 0);
  TORCH_CHECK(num_topk >= 1 && num_topk <= 8);
  TORCH_CHECK(route_output.numel() >= out.size(0) * num_topk * H && route_ids.numel() >= out.size(0) * num_topk);
  TORCH_CHECK(peers_data.size() == NPEER && peers_flags.size() == NPEER);
  Peers3 peers;
  for (int p = 0; p < NPEER; ++p) {
    peers.data[p] = reinterpret_cast<__nv_bfloat16*>(peers_data[p]);
    peers.flags[p] = reinterpret_cast<unsigned*>(peers_flags[p]);
  }
  const int M = (int)out.size(0);
  const int chunks = M * (H / 8);
  const int block = 256;
  int ctas = (chunks + block - 1) / block;
  if (ctas > max_ctas_per_dest) ctas = max_ctas_per_dest;
  auto stream = c10::cuda::getCurrentCUDAStream();
  if (pdl) {
    launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), stream.stream(), topksum_push_xor_kernel<true>,
               reinterpret_cast<__nv_bfloat16*>(route_output.data_ptr()),
               route_ids.data_ptr<int32_t>(),
               reinterpret_cast<__nv_bfloat16*>(shared.data_ptr()),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               M, (int)M_MAX, (int)num_topk, (int)(shared.stride(0) / 8),
               (int)rank, peers, reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas, (int)use_xor);
  } else {
    topksum_push_xor_kernel<false><<<ctas * NPEER, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(route_output.data_ptr()),
        route_ids.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(shared.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, (int)M_MAX, (int)num_topk, (int)(shared.stride(0) / 8),
        (int)rank, peers, reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas, (int)use_xor);
  }
}

// order: NCCL's summation order for this M (uint8, M * H / 8 bytes; see nccl_order_sum8)
static const uint8_t* order_ptr(const torch::Tensor& order, int64_t M) {
  TORCH_CHECK(order.is_cuda() && order.scalar_type() == torch::kUInt8 && order.is_contiguous() &&
                  order.numel() >= M * H / 8,
              "order: uint8 [M * H / 8] on the GPU");
  return order.data_ptr<uint8_t>();
}

void wait_reduce(torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
                 torch::Tensor ctrl, torch::Tensor order, torch::Tensor out, c10::optional<torch::Tensor> residual,
                 c10::optional<torch::Tensor> weight, c10::optional<torch::Tensor> residual_out, double eps,
                 torch::Tensor timeout_flag, bool pdl = false) {
  const int M = x_local.size(0);
  const uint8_t* ord = order_ptr(order, M);
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto xp = reinterpret_cast<__nv_bfloat16*>(x_local.data_ptr());
  auto rb = reinterpret_cast<__nv_bfloat16*>(rbuf.data_ptr());
  auto fl = reinterpret_cast<unsigned*>(flags.data_ptr());
  auto ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  if (residual.has_value()) {
    auto rp = reinterpret_cast<__nv_bfloat16*>(residual->data_ptr());
    auto wp = reinterpret_cast<const __nv_bfloat16*>(weight->data_ptr());
    auto ro = reinterpret_cast<__nv_bfloat16*>(residual_out->data_ptr());
    if (pdl) {
      launch_pdl(dim3((unsigned)M), dim3(H / 16), stream.stream(), wait_reduce_kernel<true, true>,
                 xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, rp, wp, (float)eps, op, ro, to);
    } else {
      wait_reduce_kernel<true, false><<<M, H / 16, 0, stream>>>(
          xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, rp, wp, (float)eps, op, ro, to);
    }
  } else {
    if (pdl) {
      launch_pdl(dim3((unsigned)M), dim3(H / 16), stream.stream(), wait_reduce_kernel<false, true>,
                 xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, nullptr, nullptr, 0.f, op, nullptr, to);
    } else {
      wait_reduce_kernel<false, false><<<M, H / 16, 0, stream>>>(
          xp, (int)rank, (int)M_MAX, rb, fl, ct, ord, nullptr, nullptr, 0.f, op, nullptr, to);
    }
  }
}

// all-gather along the last dim: x [M, W] contiguous (W*itemsize % 16 == 0), out [M, 4*W]; peers in increasing rank order
void gather_push(torch::Tensor x, int64_t rank, std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                 torch::Tensor ctrl, int64_t max_ctas_per_dest, int64_t use_xor) {
  TORCH_CHECK(x.is_contiguous() && x.dim() == 2);
  const int64_t row_bytes = x.size(1) * x.element_size();
  TORCH_CHECK(row_bytes % 16 == 0 && row_bytes / 16 <= CH_MAX && x.size(0) <= M_MAX_G);
  Peers3 peers;
  for (int p = 0; p < NPEER; ++p) {
    peers.data[p] = reinterpret_cast<__nv_bfloat16*>(peers_data[p]);
    peers.flags[p] = reinterpret_cast<unsigned*>(peers_flags[p]);
  }
  const int M = x.size(0), row_chunks = row_bytes / 16;
  const int block = 256;
  int ctas = (M * row_chunks + block - 1) / block;
  if (ctas > max_ctas_per_dest) ctas = max_ctas_per_dest;
  auto stream = c10::cuda::getCurrentCUDAStream();
  push_phased_gather_kernel<<<ctas * NPEER, block, 0, stream>>>(reinterpret_cast<const uint4*>(x.data_ptr()), M, row_chunks,
                                                                (int)rank, peers, reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas,
                                                                (int)use_xor);
}

void wait_gather(torch::Tensor x_local, int64_t rank, torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
                 torch::Tensor out, torch::Tensor timeout_flag, int64_t ctas_per_row) {
  const int M = x_local.size(0), row_chunks = x_local.size(1) * x_local.element_size() / 16;
  const int cpr = ctas_per_row > 0 ? (int)ctas_per_row : 1;
  auto stream = c10::cuda::getCurrentCUDAStream();
  wait_gather_kernel<<<M * cpr, 256, 0, stream>>>(reinterpret_cast<const uint4*>(x_local.data_ptr()), (int)rank, M, row_chunks,
                                                  reinterpret_cast<const uint4*>(rbuf.data_ptr()),
                                                  reinterpret_cast<const unsigned*>(flags.data_ptr()),
                                                  reinterpret_cast<unsigned*>(ctrl.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()),
                                                  reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
}

// two-shot all-reduce:
//   - Legacy path (pdl=false && use_xor==0): exact original 4-launch cyclic strided kernels.
//   - Wave-2 SM120 opt-in path (pdl || use_xor): contiguous slice layout + unroll-4 + pipelined assemble +
//     adaptive CTA/fusion selection (max_ctas_per_dest <= 0 -> auto-tuned 16/4/2 by slice bytes; > 0 -> explicit cap).
void all_reduce_twoshot(torch::Tensor x, torch::Tensor out, int64_t M_MAX, int64_t rank, torch::Tensor rbuf2,
                        torch::Tensor flags2, std::vector<int64_t> peers_data2, std::vector<int64_t> peers_flags2,
                        torch::Tensor ctrl2, torch::Tensor order, torch::Tensor timeout_flag, int64_t max_ctas_per_dest,
                        int64_t use_xor = 0, bool pdl = false) {
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.size(1) == H && x.size(0) <= M_MAX);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == x.sizes());
  const uint8_t* ord = order_ptr(order, x.size(0));
  Peers3 peers;
  for (int p = 0; p < NPEER; ++p) {
    peers.data[p] = reinterpret_cast<__nv_bfloat16*>(peers_data2[p]);
    peers.flags[p] = reinterpret_cast<unsigned*>(peers_flags2[p]);
  }
  const int M = (int)x.size(0);
  const int block = 256;
  const int max_chunks_ctas = (M * SLICE_CH + block - 1) / block;
  auto stream = c10::cuda::getCurrentCUDAStream();
  unsigned* ctrl = reinterpret_cast<unsigned*>(ctrl2.data_ptr());
  unsigned* fl = reinterpret_cast<unsigned*>(flags2.data_ptr());
  __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(rbuf2.data_ptr());
  __nv_bfloat16* xp = reinterpret_cast<__nv_bfloat16*>(x.data_ptr());
  __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  unsigned* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  if (!pdl && !use_xor) {
    int cap = max_ctas_per_dest > 0 ? (int)max_ctas_per_dest : 64;
    int ctas = max_chunks_ctas > cap ? cap : max_chunks_ctas;
    push_twoshot_kernel<0><<<ctas * NPEER, block, 0, stream>>>(reinterpret_cast<const uint4*>(xp), M, (int)M_MAX,
                                                               (int)rank, peers, ctrl, ctas);
    reduce_slice_kernel<<<M, SLICE_CH, 0, stream>>>(xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
    push_twoshot_kernel<1><<<ctas * NPEER, block, 0, stream>>>(reinterpret_cast<const uint4*>(o), M, (int)M_MAX,
                                                               (int)rank, peers, ctrl, ctas);
    assemble_kernel<<<M, SLICE_CH, 0, stream>>>((int)rank, (int)M_MAX, rb, fl, ctrl, o, to);
    return;
  }

  const int64_t slice_bytes = (int64_t)M * SLICE_CH * 16;  // M * H / 2 bytes per slice per peer
  const bool use_3k = pdl && (slice_bytes <= 112 * 1024);
  const bool strict_bar = (M > 96) && (slice_bytes > 224 * 1024);
  // For large slices (> 128 KB), cyclic directed-ring rotation ((rank + 1 + p) & 3) avoids symmetric full-duplex
  // peer-pair contention on phases 0 and 2, beating XOR by 2-7% across M = 64..256 on 4x SM120 PCIe Gen5 PHB.
  const int eff_xor = (use_xor && slice_bytes <= 128 * 1024) ? 1 : 0;
  int auto_cap = (slice_bytes <= 112 * 1024) ? 16 : ((slice_bytes <= 224 * 1024) ? 4 : 2);
  int cap = (max_ctas_per_dest > 0) ? (int)max_ctas_per_dest : auto_cap;
  int ctas = max_chunks_ctas > cap ? cap : max_chunks_ctas;
  if (ctas < 1) ctas = 1;
  cudaStream_t st = stream.stream();

  if (use_3k) {
    launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, push_twoshot_contig_kernel<0, true, false>,
               reinterpret_cast<uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
    launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, reduce_push_ag_pdl_kernel,
               xp, o, M, (int)M_MAX, (int)rank, peers, rb, fl, ctrl, ord, to, ctas, eff_xor);
    launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, assemble_contig_kernel<true>,
               (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
  } else if (pdl) {
    if (strict_bar) {
      launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, push_twoshot_contig_kernel<0, true, true>,
                 reinterpret_cast<uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, reduce_slice_contig_kernel<true>,
                 xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, push_twoshot_contig_kernel<1, true, true>,
                 reinterpret_cast<uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, assemble_contig_kernel<true>,
                 (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    } else {
      launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, push_twoshot_contig_kernel<0, true, false>,
                 reinterpret_cast<uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, reduce_slice_contig_kernel<true>,
                 xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      launch_pdl(dim3((unsigned)(ctas * NPEER)), dim3(block), st, push_twoshot_contig_kernel<1, true, false>,
                 reinterpret_cast<uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      launch_pdl(dim3((unsigned)M), dim3(SLICE_CH), st, assemble_contig_kernel<true>,
                 (int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    }
  } else {
    if (strict_bar) {
      push_twoshot_contig_kernel<0, false, true><<<ctas * NPEER, block, 0, st>>>(
          reinterpret_cast<uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      reduce_slice_contig_kernel<false><<<M, SLICE_CH, 0, st>>>(xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      push_twoshot_contig_kernel<1, false, true><<<ctas * NPEER, block, 0, st>>>(
          reinterpret_cast<uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      assemble_contig_kernel<false><<<M, SLICE_CH, 0, st>>>((int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    } else {
      push_twoshot_contig_kernel<0, false, false><<<ctas * NPEER, block, 0, st>>>(
          reinterpret_cast<uint4*>(xp), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      reduce_slice_contig_kernel<false><<<M, SLICE_CH, 0, st>>>(xp, (int)rank, (int)M_MAX, rb, fl, ctrl, ord, o, to);
      push_twoshot_contig_kernel<1, false, false><<<ctas * NPEER, block, 0, st>>>(
          reinterpret_cast<uint4*>(o), M, (int)M_MAX, (int)rank, peers, ctrl, ctas, eff_xor);
      assemble_contig_kernel<false><<<M, SLICE_CH, 0, st>>>((int)rank, (int)M_MAX, rb, fl, ctrl, o, to, eff_xor);
    }
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("alloc_shared", &alloc_shared);
  m.def("ipc_handle", &ipc_handle);
  m.def("ipc_open", &ipc_open);
  m.def("push", &push, py::arg("x"), py::arg("M_MAX"), py::arg("rank"), py::arg("peers_data"),
        py::arg("peers_flags"), py::arg("ctrl"), py::arg("max_ctas_per_dest"), py::arg("use_xor") = 0,
        py::arg("pdl") = false);
  m.def("topksum_push", &topksum_push, py::arg("route_output"), py::arg("route_ids"), py::arg("shared"),
        py::arg("out"), py::arg("num_topk"), py::arg("M_MAX"), py::arg("rank"), py::arg("peers_data"),
        py::arg("peers_flags"), py::arg("ctrl"), py::arg("max_ctas_per_dest"), py::arg("use_xor") = 1,
        py::arg("pdl") = false);
  m.def("wait_reduce", &wait_reduce, py::arg("x_local"), py::arg("rank"), py::arg("M_MAX"), py::arg("rbuf"),
        py::arg("flags"), py::arg("ctrl"), py::arg("order"), py::arg("out"), py::arg("residual"),
        py::arg("weight"), py::arg("residual_out"), py::arg("eps"), py::arg("timeout_flag"),
        py::arg("pdl") = false);
  m.def("all_reduce_twoshot", &all_reduce_twoshot, py::arg("x"), py::arg("out"), py::arg("M_MAX"),
        py::arg("rank"), py::arg("rbuf2"), py::arg("flags2"), py::arg("peers_data2"), py::arg("peers_flags2"),
        py::arg("ctrl2"), py::arg("order"), py::arg("timeout_flag"), py::arg("max_ctas_per_dest"),
        py::arg("use_xor") = 0, py::arg("pdl") = false);
  m.def("gather_push", &gather_push, py::arg("x"), py::arg("rank"), py::arg("peers_data"),
        py::arg("peers_flags"), py::arg("ctrl"), py::arg("max_ctas_per_dest"), py::arg("use_xor") = 0);
  m.def("wait_gather", &wait_gather, py::arg("x_local"), py::arg("rank"), py::arg("rbuf"),
        py::arg("flags"), py::arg("ctrl"), py::arg("out"), py::arg("timeout_flag"), py::arg("ctas_per_row") = 1);
}
