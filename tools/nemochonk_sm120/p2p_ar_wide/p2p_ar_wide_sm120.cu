// SPDX-License-Identifier: Apache-2.0
// Fused SM120 One-Shot P2P All-Reduce Consumer + ML5 3-Stream Wide-Residual Write + 1-or-2 Read + RMSNorm.
//
// Pairs directly with `p2p_allreduce_sm120`'s `push` kernel on the shared IPC pool (`H = 5632`, `M <= 8`):
//   - Grid: M CTAs (1 CTA per token row), Block: 352 threads (11 warps, 16 BF16 elements = 2 uint4s per thread!)
//   - Waits on peer arrival flags via ld.relaxed.sys + fence.acquire.sys (RD7 #025: 0 CCTL.IVALL)
//   - Sums 4 peer partials in exact NCCL order (`nccl_order_sum8`) right in registers
//   - Optionally adds `extra_update`, updates all 3 wide-residual streams, accumulates 1 or 2 read mixtures,
//     computes exact FP32 RMSNorm(s), writes `new_streams`, `out1` (and `out2` if `read2`), and advances `ctrl[0]`!
//   - Eliminates 96 Triton `_fused_wide_read_rms_norm_kernel` launches and 96 [M, 5632] DRAM round-trips per step!

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace nemochonk_p2p_wide {

constexpr int kH = 5632;
constexpr int kThreads = kH / 16;  // 352 threads = 11 warps!
constexpr int kWarps = kThreads / 32;  // 11
constexpr int kNSrc = 4;
constexpr int kNSlots = 4;
constexpr int kFlagStride = 32;

__device__ __forceinline__ unsigned ld_relaxed_gpu_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ unsigned ld_relaxed_sys_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned ld_volatile_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bf16_round_f32(float x) {
  return bf16_to_f32(f32_to_bf16_u16(x));
}
__device__ __forceinline__ float sigmoid_f32(float x) {
  return 1.0f / (1.0f + expf(-x));
}

template <typename Src>
__device__ __forceinline__ uint4 nccl_order_sum8(unsigned order, Src src) {
  uint4 v[kNSrc];
#pragma unroll
  for (int p = 0; p < kNSrc; ++p) v[p] = __ldcg(src((order >> (2 * p)) & 3u));
  uint4 acc;
  const __nv_bfloat162* a[kNSrc];
#pragma unroll
  for (int p = 0; p < kNSrc; ++p) a[p] = reinterpret_cast<const __nv_bfloat162*>(&v[p]);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&acc);
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] = __hadd2(__hadd2(__hadd2(a[0][k], a[1][k]), a[2][k]), a[3][k]);
  return acc;
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float (&out)[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float((w[i] & 0xFFFFu) << 16);
    out[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

__device__ __forceinline__ uint4 pack_u4_bf16(const float (&in)[8]) {
  uint4 v;
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint16_t lo = f32_to_bf16_u16(in[2 * i]);
    uint16_t hi = f32_to_bf16_u16(in[2 * i + 1]);
    w[i] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
  return v;
}

template <bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kThreads)
    p2p_wait_reduce_wide_bf16_kernel(const __nv_bfloat16* __restrict__ x_local, int rank, int M_MAX,
                                     const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
                                     unsigned* __restrict__ ctrl, const uint8_t* __restrict__ order,
                                     const __nv_bfloat16* __restrict__ extra_update,
                                     const __nv_bfloat16* __restrict__ streams, __nv_bfloat16* __restrict__ new_streams,
                                     const float* __restrict__ write_logit, const float* __restrict__ retention_logit,
                                     float max_forget, const float* __restrict__ read_logit1,
                                     const __nv_bfloat16* __restrict__ weight1, float eps1,
                                     __nv_bfloat16* __restrict__ out1, const float* __restrict__ read_logit2,
                                     const __nv_bfloat16* __restrict__ weight2, float eps2,
                                     __nv_bfloat16* __restrict__ out2, unsigned* __restrict__ timeout_flag) {
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;

  // Precompute the 3 stream scalars in parallel while threads 32..35 spin on peer flags!
  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(__ldg(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-__ldg(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(__ldg(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(__ldg(read_logit2 + tid)));
    }
  }

  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  if (tid >= 32 && tid < 32 + kNSrc) {
    const int src_r = tid - 32;
    if (src_r != rank) {
      const unsigned* f = flags + (size_t)(slot * kNSrc + src_r) * kFlagStride;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
        if (++spins > (1u << 27)) {
          atomicOr(timeout_flag, 1u << src_r);
          break;
        }
      }
      fence_acquire_sys();
    }
  }
  __syncthreads();
  __threadfence();

  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;

  // 1. Exact NCCL-order sum of 4 ranks for 16 elements (2 x uint4)
  float upd[16];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 s8 = nccl_order_sum8(order[(e0 >> 3) + h], [&](unsigned s) {
      return reinterpret_cast<const uint4*>(
          (s == (unsigned)rank)
              ? x_local + e0 + 8 * h
              : rbuf + ((size_t)(slot * kNSrc + s) * M_MAX + m) * kH + c + 8 * h);
    });
    float tmp[8];
    unpack_u4_bf16(s8, tmp);
#pragma unroll
    for (int i = 0; i < 8; ++i) upd[h * 8 + i] = tmp[i];
  }

  if constexpr (HAS_EXTRA) {
    const uint4 ex0 = *reinterpret_cast<const uint4*>(extra_update + e0);
    const uint4 ex1 = *reinterpret_cast<const uint4*>(extra_update + e0 + 8);
    float t0[8], t1[8];
    unpack_u4_bf16(ex0, t0);
    unpack_u4_bf16(ex1, t1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      upd[i] += t0[i];
      upd[8 + i] += t1[i];
    }
  }

  // 2. Wide-residual 3-stream write + accumulate mix1 (and mix2)
  float mix1[16];
  float mix2[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    mix1[i] = 0.0f;
    if constexpr (READ2) mix2[i] = 0.0f;
  }

#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float wr = s_wr[s];
    const float rt = s_ret[s];
    const float f1 = s_f1[s];
    const float f2 = READ2 ? s_f2[s] : 0.0f;
    const size_t soff = (size_t)m * (3 * kH) + (size_t)s * kH + c;
    const uint4 sv0 = *reinterpret_cast<const uint4*>(streams + soff);
    const uint4 sv1 = *reinterpret_cast<const uint4*>(streams + soff + 8);
    float x0[8], x1[8];
    unpack_u4_bf16(sv0, x0);
    unpack_u4_bf16(sv1, x1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float xn0 = bf16_round_f32(fmaf(upd[i], wr, x0[i] * rt));
      float xn1 = bf16_round_f32(fmaf(upd[8 + i], wr, x1[i] * rt));
      x0[i] = xn0;
      x1[i] = xn1;
      mix1[i] = fmaf(f1, xn0, mix1[i]);
      mix1[8 + i] = fmaf(f1, xn1, mix1[8 + i]);
      if constexpr (READ2) {
        mix2[i] = fmaf(f2, xn0, mix2[i]);
        mix2[8 + i] = fmaf(f2, xn1, mix2[8 + i]);
      }
    }
    *reinterpret_cast<uint4*>(new_streams + soff) = pack_u4_bf16(x0);
    *reinterpret_cast<uint4*>(new_streams + soff + 8) = pack_u4_bf16(x1);
  }

  // 3. Round mix to bf16 (exact Triton match!) & reduce sum of squares across CTA
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    mix1[i] = bf16_round_f32(mix1[i]);
    sq1 = fmaf(mix1[i], mix1[i], sq1);
    if constexpr (READ2) {
      mix2[i] = bf16_round_f32(mix2[i]);
      sq2 = fmaf(mix2[i], mix2[i], sq2);
    }
  }
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    sq1 += __shfl_xor_sync(0xffffffffu, sq1, sh);
    if constexpr (READ2) sq2 += __shfl_xor_sync(0xffffffffu, sq2, sh);
  }
  if (lane == 0) {
    s_red1[warp] = sq1;
    if constexpr (READ2) s_red2[warp] = sq2;
  }
  __syncthreads();

  float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
  for (int wp = 0; wp < kWarps; ++wp) {
    tot1 += s_red1[wp];
    if constexpr (READ2) tot2 += s_red2[wp];
  }
  const float rstd1 = rsqrtf(tot1 * (1.0f / (float)kH) + eps1);
  const float rstd2 = READ2 ? rsqrtf(tot2 * (1.0f / (float)kH) + eps2) : 0.0f;

  // 4. Scale by rstd * gamma and write out1 (and out2)
  {
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(weight1 + c));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(weight1 + c + 8));
    float w0[8], w1[8], o0[8], o1[8];
    unpack_u4_bf16(wv0, w0);
    unpack_u4_bf16(wv1, w1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0[i] = mix1[i] * rstd1 * w0[i];
      o1[i] = mix1[8 + i] * rstd1 * w1[i];
    }
    *reinterpret_cast<uint4*>(out1 + e0) = pack_u4_bf16(o0);
    *reinterpret_cast<uint4*>(out1 + e0 + 8) = pack_u4_bf16(o1);
  }
  if constexpr (READ2) {
    const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(weight2 + c));
    const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(weight2 + c + 8));
    float w0[8], w1[8], o0[8], o1[8];
    unpack_u4_bf16(wv0, w0);
    unpack_u4_bf16(wv1, w1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o0[i] = mix2[i] * rstd2 * w0[i];
      o1[i] = mix2[8 + i] * rstd2 * w1[i];
    }
    *reinterpret_cast<uint4*>(out2 + e0) = pack_u4_bf16(o0);
    *reinterpret_cast<uint4*>(out2 + e0 + 8) = pack_u4_bf16(o1);
  }

  // 5. Exact wait_reduce_kernel PDL + seq counter epilogue
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(ctrl + 4, 1u) == (unsigned)gridDim.x - 1u) {
      ctrl[4] = 0u;
      atomicAdd(ctrl, 1u);
    }
  }
}

// Single-CTA (32 threads) bit-exact P2P all-gather for small [M<=8, D<=8] FP32 tensors
// (e.g. vocab-parallel MTP local argmax pairs [M, 2] = 8..64 bytes, replacing 29 us NCCL AllGather with ~3.5 us!).
__global__ void p2p_allgather_small_f32_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX,
    const uint64_t p0_d, const uint64_t p1_d, const uint64_t p2_d,
    const uint64_t p0_f, const uint64_t p1_f, const uint64_t p2_f,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  const int n = M * D;
  const size_t row_off_bf16 = (size_t)(slot * kNSrc + rank) * (size_t)M_MAX * kH;
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride;

  // Push local [M, D] floats to all 3 peers and copy into own slice of out [M, 4*D].
  if (tid < n) {
    const float val = x_local[tid];
    const int m = tid / D;
    const int d = tid - m * D;
    out[m * (4 * D) + rank * D + d] = val;
    float* pd0 = reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p0_d) + row_off_bf16);
    float* pd1 = reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p1_d) + row_off_bf16);
    float* pd2 = reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p2_d) + row_off_bf16);
    pd0[tid] = val;
    pd1[tid] = val;
    pd2[tid] = val;
  }
  __threadfence_system();
  __syncwarp();
  if (tid == 0) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned*>(p0_f) + flag_off), "r"(seq) : "memory");
  } else if (tid == 1) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned*>(p1_f) + flag_off), "r"(seq) : "memory");
  } else if (tid == 2) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(reinterpret_cast<unsigned*>(p2_f) + flag_off), "r"(seq) : "memory");
  }

  // Wait for all 3 peers' flags.
  if (tid < kNSrc && tid != rank) {
    const unsigned* f = flags + (size_t)(slot * kNSrc + tid) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        atomicOr(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncwarp();
  __threadfence();

  if (tid < n) {
    const int m = tid / D;
    const int d = tid - m * D;
#pragma unroll
    for (int src_r = 0; src_r < kNSrc; ++src_r) {
      if (src_r != rank) {
        const float* pr = reinterpret_cast<const float*>(rbuf + (size_t)(slot * kNSrc + src_r) * (size_t)M_MAX * kH);
        out[m * (4 * D) + src_r * D + d] = pr[tid];
      }
    }
  }
  __syncwarp();
  if (tid == 0) {
    __threadfence();
    atomicAdd(ctrl, 1u);
  }
}

// Fast phased 1-shot P2P All-Gather for BF16 target-verify logits [M<=8, N] (e.g. [4, 65536] = 512 KB/rank).
// Uses a dedicated 4-slot raw cudaMalloc IPC pool (1 MiB/rank/slot -> 16 MiB total/GPU), 100% bit-exact & CUDA-graph safe.
constexpr int kAgSlots = 4;
constexpr size_t kAgSlotU4 = 65536;  // 1 MiB = 65536 uint4s per (slot, src_rank)

__device__ __forceinline__ int ag_peer_idx(int rank, int peer) { return peer < rank ? peer : peer - 1; }

__global__ void p2p_allgather_bf16_push_kernel(
    const uint4* __restrict__ x, int chunks, int rank,
    uint64_t p0_d, uint64_t p1_d, uint64_t p2_d,
    uint64_t p0_f, uint64_t p1_f, uint64_t p2_f,
    unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kAgSlots;
  const int p = blockIdx.x / ctas_per_dest;
  const int b = blockIdx.x - p * ctas_per_dest;
  const int pidx = use_xor ? ag_peer_idx(rank, rank ^ (p + 1)) : p;
  unsigned* phase = ctrl + 1;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < (unsigned)ctas_per_dest) {}
    }
    __syncthreads();
  }
  const uint64_t pd = (pidx == 0) ? p0_d : (pidx == 1 ? p1_d : p2_d);
  const uint64_t pf = (pidx == 0) ? p0_f : (pidx == 1 ? p1_f : p2_f);
  uint4* dst = reinterpret_cast<uint4*>(pd) + (size_t)(slot * kNSrc + rank) * kAgSlotU4;
  for (int i = b * blockDim.x + threadIdx.x; i < chunks; i += ctas_per_dest * blockDim.x) {
    dst[i] = x[i];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atomicAdd(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1u) {
      __threadfence_system();
      asm volatile("st.release.sys.global.u32 [%0], %1;"
                   :: "l"(reinterpret_cast<unsigned*>(pf) + (size_t)(slot * kNSrc + rank) * kFlagStride),
                      "r"(seq) : "memory");
      if (p == 2) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

__global__ void p2p_allgather_bf16_wait_kernel(
    const uint4* __restrict__ x_local, int rank, int M, int row_u4,
    const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, uint4* __restrict__ out,
    unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kAgSlots;
  const int m = blockIdx.x / ctas_per_row;
  const int rc = blockIdx.x - m * ctas_per_row;
  if (threadIdx.x < kNSrc && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * kNSrc + threadIdx.x) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { atomicOr(timeout_flag, 1u << threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
#pragma unroll
  for (int s = 0; s < kNSrc; ++s) {
    const uint4* src = (s == rank)
        ? (x_local + (size_t)m * row_u4)
        : (rbuf + (size_t)(slot * kNSrc + s) * kAgSlotU4 + (size_t)m * row_u4);
    uint4* o = out + (size_t)m * (kNSrc * row_u4) + (size_t)s * row_u4;
    for (int c = rc * blockDim.x + threadIdx.x; c < row_u4; c += ctas_per_row * blockDim.x) {
      o[c] = (s == rank) ? src[c] : __ldcg(src + c);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(ctrl + 4, 1u) == (unsigned)gridDim.x - 1u) {
      ctrl[4] = 0u;
      atomicAdd(ctrl, 1u);
    }
  }
}

}  // namespace nemochonk_p2p_wide

void wait_reduce_wide_bf16(torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
                           torch::Tensor ctrl, torch::Tensor order, c10::optional<torch::Tensor> extra_update,
                           torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
                           torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
                           torch::Tensor weight1, double eps1, torch::Tensor out1,
                           c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
                           c10::optional<torch::Tensor> out2, torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  TORCH_CHECK(x_local.size(1) == kH && streams.scalar_type() == torch::kBFloat16);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();

  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto launch = [&]<bool EX, bool R2, bool PDL>() {
    p2p_wait_reduce_wide_bf16_kernel<EX, R2, PDL><<<M, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr()), (int)rank, (int)M_MAX,
        reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
        reinterpret_cast<const unsigned*>(flags.data_ptr()),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()), order.data_ptr<uint8_t>(),
        has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr()) : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(new_streams.data_ptr()),
        write_logit.data_ptr<float>(), retention_logit.data_ptr<float>(), (float)max_forget,
        read_logit1.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr()), (float)eps1,
        reinterpret_cast<__nv_bfloat16*>(out1.data_ptr()),
        read2 ? read_logit2->data_ptr<float>() : nullptr,
        read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr, (float)eps2,
        read2 ? reinterpret_cast<__nv_bfloat16*>(out2->data_ptr()) : nullptr,
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  };
  if (use_pdl) {
    if (has_extra && read2) launch.template operator()<true, true, true>();
    else if (has_extra && !read2) launch.template operator()<true, false, true>();
    else if (!has_extra && read2) launch.template operator()<false, true, true>();
    else launch.template operator()<false, false, true>();
  } else {
    if (has_extra && read2) launch.template operator()<true, true, false>();
    else if (has_extra && !read2) launch.template operator()<true, false, false>();
    else if (!has_extra && read2) launch.template operator()<false, true, false>();
    else launch.template operator()<false, false, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void allgather_small_f32(torch::Tensor x_local, int64_t rank, int64_t M_MAX,
                         std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                         torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
                         torch::Tensor out, torch::Tensor timeout_flag) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const int D = (int)x_local.size(1);
  TORCH_CHECK(M >= 1 && M <= 8 && D >= 1 && D <= 4 && M * D <= 32);
  TORCH_CHECK(peers_data.size() == 3 && peers_flags.size() == 3);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  p2p_allgather_small_f32_kernel<<<1, 32, 0, stream>>>(
      x_local.data_ptr<float>(), M, D, (int)rank, (int)M_MAX,
      (uint64_t)peers_data[0], (uint64_t)peers_data[1], (uint64_t)peers_data[2],
      (uint64_t)peers_flags[0], (uint64_t)peers_flags[1], (uint64_t)peers_flags[2],
      reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
      reinterpret_cast<const unsigned*>(flags.data_ptr()),
      reinterpret_cast<unsigned*>(ctrl.data_ptr()),
      out.data_ptr<float>(),
      reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void allgather_bf16(torch::Tensor x_local, int64_t rank,
                    std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                    int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                    torch::Tensor out, torch::Tensor timeout_flag, int64_t ctas_per_dest, int64_t use_xor) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 8 == 0);
  const int row_u4 = N / 8;
  const int chunks = M * row_u4;
  TORCH_CHECK(chunks > 0 && (size_t)chunks <= kAgSlotU4);
  TORCH_CHECK(peers_data.size() == 3 && peers_flags.size() == 3);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int cpd = std::max(1, (int)ctas_per_dest);
  p2p_allgather_bf16_push_kernel<<<3 * cpd, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_local.data_ptr()), chunks, (int)rank,
      (uint64_t)peers_data[0], (uint64_t)peers_data[1], (uint64_t)peers_data[2],
      (uint64_t)peers_flags[0], (uint64_t)peers_flags[1], (uint64_t)peers_flags[2],
      reinterpret_cast<unsigned*>(ctrl.data_ptr()), cpd, (int)use_xor);
  const int cpr = std::max(1, std::min(32, (row_u4 + 255) / 256));
  p2p_allgather_bf16_wait_kernel<<<M * cpr, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_local.data_ptr()), (int)rank, M, row_u4,
      reinterpret_cast<const uint4*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr),
      reinterpret_cast<unsigned*>(ctrl.data_ptr()),
      reinterpret_cast<uint4*>(out.data_ptr()),
      reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

int64_t raw_malloc(int64_t nbytes) {
  void* p = nullptr;
  TORCH_CHECK(cudaMalloc(&p, (size_t)nbytes) == cudaSuccess);
  TORCH_CHECK(cudaMemset(p, 0, (size_t)nbytes) == cudaSuccess);
  return (int64_t)p;
}

std::vector<uint8_t> raw_ipc_handle(int64_t ptr) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, (void*)ptr) == cudaSuccess);
  return std::vector<uint8_t>(reinterpret_cast<uint8_t*>(&h), reinterpret_cast<uint8_t*>(&h) + sizeof(h));
}

int64_t raw_open_ipc(std::vector<uint8_t> bytes) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(bytes.size() == sizeof(h));
  memcpy(&h, bytes.data(), sizeof(h));
  void* p = nullptr;
  TORCH_CHECK(cudaIpcOpenMemHandle(&p, h, cudaIpcMemLazyEnablePeerAccess) == cudaSuccess);
  return (int64_t)p;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wait_reduce_wide_bf16", &wait_reduce_wide_bf16);
  m.def("allgather_small_f32", &allgather_small_f32);
  m.def("allgather_bf16", &allgather_bf16);
  m.def("raw_malloc", &raw_malloc);
  m.def("raw_ipc_handle", &raw_ipc_handle);
  m.def("raw_open_ipc", &raw_open_ipc);
}
