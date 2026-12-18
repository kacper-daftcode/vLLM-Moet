// SPDX-License-Identifier: Apache-2.0
// Fused SM120 One-Shot P2P All-Reduce Consumer + ML5 3-Stream Wide-Residual Write + 1-or-2 Read + RMSNorm
// + Optional In-Register MXFP8 (E4M3 + swizzled UE8M0) Quantization, for BOTH TP=4 and TP=2,
// plus native TP=2 PDL P2P All-Reduce & TP=4/TP=2 P2P All-Gather.
//
// Supports:
//   - TP=4: H=5632 (NemoChonk-Flash, 352 threads / 11 warps) and H=3072 (NemoChonk-Nano, 192 threads / 6 warps)
//   - TP=2: single-peer full-duplex PCIe Gen5 P2P push + wait_reduce (generic H%16==0, M=1..64) and
//     fused P2P AR + 3-stream Wide-Residual + RMSNorm + MXFP8 quant (H=3072 and H=5632)
//   - Hardware PDL (`cudaLaunchAttributeProgrammaticStreamSerialization` + SM120 33% carveout).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <mutex>
#include <unordered_map>

namespace nemochonk_p2p_wide {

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

__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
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

__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
  return r;
}

// Exact Mistral/Triton wide_residual.py MXFP8 UE8M0 scale formula
__device__ __forceinline__ uint32_t amax_to_ue8m0(float amax, float& inv_scale) {
  const float sc = __fmul_rn(amax, 1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(sc);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x7FFFFFu;
  const uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
  uint32_t e8m0 = exp + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  return e8m0;
}

template <typename Src>
__device__ __forceinline__ uint4 nccl_order_sum8(unsigned order, Src src) {
  uint4 v[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) v[p] = __ldcg(src((order >> (2 * p)) & 3u));
  uint4 acc;
  const __nv_bfloat162* a[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) a[p] = reinterpret_cast<const __nv_bfloat162*>(&v[p]);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&acc);
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] = __hadd2(__hadd2(__hadd2(a[0][k], a[1][k]), a[2][k]), a[3][k]);
  return acc;
}

__device__ __forceinline__ uint4 sum8_pair(const uint4* p0, const uint4* p1) {
  const uint4 v0 = *p0;
  const uint4 v1 = __ldcg(p1);
  uint4 acc;
  const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&acc);
#pragma unroll
  for (int k = 0; k < 4; ++k) o[k] = __hadd2(a0[k], a1[k]);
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

// Emit BF16 normed output and/or MXFP8 quantized output + swizzled UE8M0 scales.
// Adjacent lanes (tid, tid^1) form one exact 32-element MXFP8 group g = tid >> 1!
template <int kH>
__device__ __forceinline__ void emit_rmsnorm_read(
    const float (&mix)[16], float rstd, const __nv_bfloat16* __restrict__ weight,
    bool store_normed, bool quantize,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_out,
    int m, int M, int tid, int c, size_t e0) {
  constexpr int kThreads = kH / 16;
  const uint4 wv0 = __ldg(reinterpret_cast<const uint4*>(weight + c));
  const uint4 wv1 = __ldg(reinterpret_cast<const uint4*>(weight + c + 8));
  float w0[8], w1[8], o0[8], o1[8];
  unpack_u4_bf16(wv0, w0);
  unpack_u4_bf16(wv1, w1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = mix[i] * rstd * w0[i];
    o1[i] = mix[8 + i] * rstd * w1[i];
  }
  const uint4 p0 = pack_u4_bf16(o0);
  const uint4 p1 = pack_u4_bf16(o1);
  if (store_normed) {
    *reinterpret_cast<uint4*>(out_bf16 + e0) = p0;
    *reinterpret_cast<uint4*>(out_bf16 + e0 + 8) = p1;
  }
  if (quantize) {
    // Unpack BF16-rounded values to match Triton's `out.to(w.dtype).to(tl.float32)` bit-for-bit!
    float y0[8], y1[8];
    unpack_u4_bf16(p0, y0);
    unpack_u4_bf16(p1, y1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(y0[i]));
      amax = fmaxf(amax, fabsf(y1[i]));
    }
    // Pair across (tid, tid^1) -> full 32-element MXFP8 group amax in 1 warp shuffle!
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    uint4 qv;
    uint32_t* qw = reinterpret_cast<uint32_t*>(&qv);
    // Pack cleanly: 4 x uint32 = 16 e4m3 bytes (y0[0..7] -> qw[0..1], y1[0..7] -> qw[2..3])
    auto clamp448 = [](float x) { return fminf(fmaxf(x, -448.0f), 448.0f); };
    qw[0] = (uint32_t)pack_e4m3x2(clamp448(y0[0] * inv), clamp448(y0[1] * inv)) |
            ((uint32_t)pack_e4m3x2(clamp448(y0[2] * inv), clamp448(y0[3] * inv)) << 16);
    qw[1] = (uint32_t)pack_e4m3x2(clamp448(y0[4] * inv), clamp448(y0[5] * inv)) |
            ((uint32_t)pack_e4m3x2(clamp448(y0[6] * inv), clamp448(y0[7] * inv)) << 16);
    qw[2] = (uint32_t)pack_e4m3x2(clamp448(y1[0] * inv), clamp448(y1[1] * inv)) |
            ((uint32_t)pack_e4m3x2(clamp448(y1[2] * inv), clamp448(y1[3] * inv)) << 16);
    qw[3] = (uint32_t)pack_e4m3x2(clamp448(y1[4] * inv), clamp448(y1[5] * inv)) |
            ((uint32_t)pack_e4m3x2(clamp448(y1[6] * inv), clamp448(y1[7] * inv)) << 16);
    *reinterpret_cast<uint4*>(q_out + e0) = qv;

    if ((tid & 1) == 0) {
      const int g = tid >> 1;  // 0 .. kH/32 - 1
      const int sf_offs = (g & 3) + (g >> 2) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (m >> 7) * 128 * (kH / 32);
      sf_out[sf_offs] = static_cast<uint8_t>(e8m0);
    }

    // Zero tail padding scale rows [M .. M_pad128 - 1] from CTA m==0 (disjoint from rows 0..M-1!)
    if (m == 0) {
      const int m_pad = ((M + 127) / 128) * 128;
      const int tail_rows = m_pad - M;
      constexpr int g4_cnt = kH / 128;  // 4-group 32-bit aligned chunks per row
      const int total_u32 = tail_rows * g4_cnt;
      for (int idx = tid; idx < total_u32; idx += kThreads) {
        const int r = M + idx / g4_cnt;
        const int g4 = idx % g4_cnt;
        const int sf_off4 = g4 * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (r >> 7) * 128 * (kH / 32);
        *reinterpret_cast<uint32_t*>(sf_out + sf_off4) = 0u;
      }
    }
  }
}

// =============================================================================
// PDL matched-carveout launch helper (SM120 33% carveout for 0B-SMEM PDL kernels)
// =============================================================================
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

// =============================================================================
// 1. TP=4 Fused P2P AR + 3-Stream Wide-Residual + RMSNorm + MXFP8 Quant (H=5632 & H=3072)
// =============================================================================
template <int kH, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kH / 16)
    p2p_wait_reduce_wide_bf16_kernel(
        const __nv_bfloat16* __restrict__ x_local, int rank, int M, int M_MAX,
        const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
        unsigned* __restrict__ ctrl, const uint8_t* __restrict__ order,
        const __nv_bfloat16* __restrict__ extra_update,
        const __nv_bfloat16* __restrict__ streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kWarps = (kH / 16) / 32;
  constexpr int kNSrc = 4;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;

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

  emit_rmsnorm_read<kH>(mix1, rstd1, weight1, (flags_mask & 1) != 0, (flags_mask & 2) != 0,
                        out1, q1, sf1, m, M, tid, c, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read<kH>(mix2, rstd2, weight2, (flags_mask & 4) != 0, (flags_mask & 8) != 0,
                          out2, q2, sf2, m, M, tid, c, e0);
  }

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

// =============================================================================
// 2. TP=2 Native Single-Peer Full-Duplex PCIe Gen5 P2P All-Reduce + Fused Wide
// =============================================================================
template <bool PDL>
__global__ void push_tp2_kernel(const uint4* __restrict__ x, int chunks, int M_MAX, int pool_H8, int rank,
                                uint64_t peer_data, uint64_t peer_flag, unsigned* __restrict__ ctrl, int n_ctas) {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  uint4* dst = reinterpret_cast<uint4*>(peer_data) + (size_t)(slot * 2 + rank) * (size_t)M_MAX * (size_t)pool_H8;
  const int stride = n_ctas * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += stride) {
    dst[i] = x[i];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(ctrl + 1, 1u) == (unsigned)n_ctas - 1u) {
      ctrl[1] = 0u;
      __threadfence_system();
      st_release_sys_u32(reinterpret_cast<unsigned*>(peer_flag) + (size_t)(slot * 2 + rank) * kFlagStride, seq);
    }
  }
}

template <bool PDL>
__global__ void wait_reduce_tp2_kernel(const __nv_bfloat16* __restrict__ x_local, int H, int M_MAX, int pool_H,
                                       int rank, const __nv_bfloat16* __restrict__ rbuf,
                                       const unsigned* __restrict__ flags, unsigned* __restrict__ ctrl,
                                       __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  const int peer = rank ^ 1;
  const int m = blockIdx.x;
  if (threadIdx.x == 0) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        atomicOr(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();

  const int c = threadIdx.x * 16;
  const size_t e0 = (size_t)m * (size_t)H + (size_t)c;
  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;
  reinterpret_cast<uint4*>(out + e0)[0] =
      sum8_pair(reinterpret_cast<const uint4*>(x_local + e0), reinterpret_cast<const uint4*>(p_base + e0));
  reinterpret_cast<uint4*>(out + e0)[1] =
      sum8_pair(reinterpret_cast<const uint4*>(x_local + e0 + 8), reinterpret_cast<const uint4*>(p_base + e0 + 8));

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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

template <int kH, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kH / 16)
    p2p_wait_reduce_wide_bf16_tp2_kernel(
        const __nv_bfloat16* __restrict__ x_local, int rank, int M, int M_MAX, int pool_H,
        const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
        unsigned* __restrict__ ctrl, const __nv_bfloat16* __restrict__ extra_update,
        const __nv_bfloat16* __restrict__ streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kWarps = (kH / 16) / 32;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int peer = rank ^ 1;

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
  if (tid == 32) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        atomicOr(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();

  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;

  float upd[16];
  {
    uint4 s0 = sum8_pair(reinterpret_cast<const uint4*>(x_local + e0), reinterpret_cast<const uint4*>(p_base + e0));
    uint4 s1 =
        sum8_pair(reinterpret_cast<const uint4*>(x_local + e0 + 8), reinterpret_cast<const uint4*>(p_base + e0 + 8));
    float t0[8], t1[8];
    unpack_u4_bf16(s0, t0);
    unpack_u4_bf16(s1, t1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      upd[i] = t0[i];
      upd[8 + i] = t1[i];
    }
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

  emit_rmsnorm_read<kH>(mix1, rstd1, weight1, (flags_mask & 1) != 0, (flags_mask & 2) != 0,
                        out1, q1, sf1, m, M, tid, c, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read<kH>(mix2, rstd2, weight2, (flags_mask & 4) != 0, (flags_mask & 8) != 0,
                          out2, q2, sf2, m, M, tid, c, e0);
  }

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

// =============================================================================
// 3. Single-CTA P2P All-Gather for small [M<=8, D<=4] FP32 tensors (TP=4 & TP=2)
// =============================================================================
__global__ void p2p_allgather_small_f32_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    const uint64_t p0_d, const uint64_t p1_d, const uint64_t p2_d,
    const uint64_t p0_f, const uint64_t p1_f, const uint64_t p2_f,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  constexpr int kNSrc = 4;
  const int tid = threadIdx.x;
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  const int n = M * D;
  const size_t row_off_bf16 = (size_t)(slot * kNSrc + rank) * (size_t)M_MAX * (size_t)pool_H;
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride;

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
    st_release_sys_u32(reinterpret_cast<unsigned*>(p0_f) + flag_off, seq);
  } else if (tid == 1) {
    st_release_sys_u32(reinterpret_cast<unsigned*>(p1_f) + flag_off, seq);
  } else if (tid == 2) {
    st_release_sys_u32(reinterpret_cast<unsigned*>(p2_f) + flag_off, seq);
  }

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
        const float* pr =
            reinterpret_cast<const float*>(rbuf + (size_t)(slot * kNSrc + src_r) * (size_t)M_MAX * (size_t)pool_H);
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

__global__ void p2p_allgather_small_f32_tp2_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    const uint64_t p0_d, const uint64_t p0_f,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kNSlots;
  const int peer = rank ^ 1;
  const int n = M * D;
  const size_t row_off_bf16 = (size_t)(slot * 2 + rank) * (size_t)M_MAX * (size_t)pool_H;
  const size_t flag_off = (size_t)(slot * 2 + rank) * kFlagStride;

  if (tid < n) {
    const float val = x_local[tid];
    const int m = tid / D;
    const int d = tid - m * D;
    out[m * (2 * D) + rank * D + d] = val;
    float* pd0 = reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p0_d) + row_off_bf16);
    pd0[tid] = val;
  }
  __threadfence_system();
  __syncwarp();
  if (tid == 0) {
    st_release_sys_u32(reinterpret_cast<unsigned*>(p0_f) + flag_off, seq);
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        atomicOr(timeout_flag, 1u << peer);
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
    const float* pr =
        reinterpret_cast<const float*>(rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H);
    out[m * (2 * D) + peer * D + d] = pr[tid];
  }
  __syncwarp();
  if (tid == 0) {
    __threadfence();
    atomicAdd(ctrl, 1u);
  }
}

// =============================================================================
// 4. Fast P2P All-Gather for BF16 target-verify logits [M<=8, N] (TP=4 & TP=2)
// =============================================================================
constexpr int kAgSlots = 4;
constexpr size_t kAgSlotU4 = 65536;       // TP=4: 1 MiB/rank/slot
constexpr size_t kAgSlotU4Tp2 = 131072;   // TP=2: 2 MiB/rank/slot

__device__ __forceinline__ int ag_peer_idx(int rank, int peer) { return peer < rank ? peer : peer - 1; }

__global__ void p2p_allgather_bf16_push_kernel(
    const uint4* __restrict__ x, int chunks, int rank,
    uint64_t p0_d, uint64_t p1_d, uint64_t p2_d,
    uint64_t p0_f, uint64_t p1_f, uint64_t p2_f,
    unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  constexpr int kNSrc = 4;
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
      st_release_sys_u32(reinterpret_cast<unsigned*>(pf) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
      if (p == 2) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

__global__ void p2p_allgather_bf16_wait_kernel(
    const uint4* __restrict__ x_local, int rank, int M, int row_u4,
    const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, uint4* __restrict__ out,
    unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  constexpr int kNSrc = 4;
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

__global__ void p2p_allgather_bf16_tp2_push_kernel(
    const uint4* __restrict__ x, int chunks, int rank,
    uint64_t p0_d, uint64_t p0_f, unsigned* __restrict__ ctrl, int n_ctas) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kAgSlots;
  uint4* dst = reinterpret_cast<uint4*>(p0_d) + (size_t)(slot * 2 + rank) * kAgSlotU4Tp2;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += n_ctas * blockDim.x) {
    dst[i] = x[i];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atomicAdd(ctrl + 1, 1u) == (unsigned)n_ctas - 1u) {
      ctrl[1] = 0u;
      __threadfence_system();
      st_release_sys_u32(reinterpret_cast<unsigned*>(p0_f) + (size_t)(slot * 2 + rank) * kFlagStride, seq);
    }
  }
}

__global__ void p2p_allgather_bf16_tp2_wait_kernel(
    const uint4* __restrict__ x_local, int rank, int M, int row_u4,
    const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, uint4* __restrict__ out,
    unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  const unsigned seq = ld_volatile_u32(ctrl) + 1u;
  const int slot = seq % kAgSlots;
  const int peer = rank ^ 1;
  const int m = blockIdx.x / ctas_per_row;
  const int rc = blockIdx.x - m * ctas_per_row;
  if (threadIdx.x == 0) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { atomicOr(timeout_flag, 1u << peer); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  __threadfence();
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const uint4* src = (s == rank)
        ? (x_local + (size_t)m * row_u4)
        : (rbuf + (size_t)(slot * 2 + s) * kAgSlotU4Tp2 + (size_t)m * row_u4);
    uint4* o = out + (size_t)m * (2 * row_u4) + (size_t)s * row_u4;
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

// =============================================================================
// PyBind11 C++ entry points
// =============================================================================
template <int kH>
static void dispatch_wait_reduce_wide_tp4(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
    torch::Tensor ctrl, torch::Tensor order, c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto* p_x = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* p_rb = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  auto* p_fl = reinterpret_cast<const unsigned*>(flags.data_ptr());
  auto* p_ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* p_ord = order.data_ptr<uint8_t>();
  auto* p_ex = has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr()) : nullptr;
  auto* p_st = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr());
  auto* p_ns = reinterpret_cast<__nv_bfloat16*>(new_streams.data_ptr());
  auto* p_wl = write_logit.data_ptr<float>();
  auto* p_rl = retention_logit.data_ptr<float>();
  auto* p_r1 = read_logit1.data_ptr<float>();
  auto* p_w1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
  auto* p_o1 = out1.has_value() ? reinterpret_cast<__nv_bfloat16*>(out1->data_ptr()) : nullptr;
  auto* p_q1 = q1.has_value() ? reinterpret_cast<uint8_t*>(q1->data_ptr()) : nullptr;
  auto* p_s1 = sf1.has_value() ? reinterpret_cast<uint8_t*>(sf1->data_ptr()) : nullptr;
  auto* p_r2 = read2 ? read_logit2->data_ptr<float>() : nullptr;
  auto* p_w2 = read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr;
  auto* p_o2 = out2.has_value() ? reinterpret_cast<__nv_bfloat16*>(out2->data_ptr()) : nullptr;
  auto* p_q2 = q2.has_value() ? reinterpret_cast<uint8_t*>(q2->data_ptr()) : nullptr;
  auto* p_s2 = sf2.has_value() ? reinterpret_cast<uint8_t*>(sf2->data_ptr()) : nullptr;
  auto* p_to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  auto launch = [&]<bool EX, bool R2, bool PDL>() {
    if constexpr (PDL) {
      launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                 p2p_wait_reduce_wide_bf16_kernel<kH, EX, R2, true>,
                 p_x, (int)rank, M, (int)M_MAX, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                 p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                 p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    } else {
      p2p_wait_reduce_wide_bf16_kernel<kH, EX, R2, false><<<M, kH / 16, 0, stream>>>(
          p_x, (int)rank, M, (int)M_MAX, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
          p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
          p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    }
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
}

void wait_reduce_wide_bf16(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
    torch::Tensor ctrl, torch::Tensor order, c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK((H == 5632 || H == 3072) && streams.scalar_type() == torch::kBFloat16);
  if (H == 5632) {
    dispatch_wait_reduce_wide_tp4<5632>(
        x_local, rank, M_MAX, rbuf, flags, ctrl, order, extra_update, streams, new_streams,
        write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  } else {
    dispatch_wait_reduce_wide_tp4<3072>(
        x_local, rank, M_MAX, rbuf, flags, ctrl, order, extra_update, streams, new_streams,
        write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void push_tp2(torch::Tensor x, int64_t M_MAX, int64_t pool_H, int64_t rank, int64_t peer_data, int64_t peer_flag,
              torch::Tensor ctrl, int64_t max_ctas, bool pdl) {
  using namespace nemochonk_p2p_wide;
  TORCH_CHECK(x.is_contiguous() && x.dtype() == torch::kBFloat16 && x.dim() == 2);
  const int M = (int)x.size(0);
  const int H = (int)x.size(1);
  TORCH_CHECK(M > 0 && M <= M_MAX && H > 0 && H <= pool_H && (H % 16) == 0 && (pool_H % 16) == 0);
  const int chunks = M * (H / 8);
  const int block = 256;
  int ctas = (chunks + block - 1) / block;
  if (max_ctas > 0 && ctas > (int)max_ctas) ctas = (int)max_ctas;
  if (ctas < 1) ctas = 1;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (pdl) {
    launch_pdl(dim3((unsigned)ctas), dim3(block), stream, push_tp2_kernel<true>,
               reinterpret_cast<const uint4*>(x.data_ptr()), chunks, (int)M_MAX, (int)(pool_H / 8),
               (int)rank, (uint64_t)peer_data, (uint64_t)peer_flag,
               reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas);
  } else {
    push_tp2_kernel<false><<<ctas, block, 0, stream>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), chunks, (int)M_MAX, (int)(pool_H / 8),
        (int)rank, (uint64_t)peer_data, (uint64_t)peer_flag,
        reinterpret_cast<unsigned*>(ctrl.data_ptr()), ctas);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_reduce_tp2(torch::Tensor x_local, int64_t M_MAX, int64_t pool_H, int64_t rank, torch::Tensor rbuf,
                     torch::Tensor flags, torch::Tensor ctrl, torch::Tensor out, torch::Tensor timeout_flag, bool pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const int H = (int)x_local.size(1);
  if (M == 0) return;
  TORCH_CHECK((H % 16) == 0 && (H / 16) <= 1024 && H <= pool_H);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (pdl) {
    launch_pdl(dim3((unsigned)M), dim3((unsigned)(H / 16)), stream, wait_reduce_tp2_kernel<true>,
               reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr()), H, (int)M_MAX, (int)pool_H, (int)rank,
               reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
               reinterpret_cast<const unsigned*>(flags.data_ptr()),
               reinterpret_cast<unsigned*>(ctrl.data_ptr()),
               reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
               reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  } else {
    wait_reduce_tp2_kernel<false><<<M, H / 16, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr()), H, (int)M_MAX, (int)pool_H, (int)rank,
        reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
        reinterpret_cast<const unsigned*>(flags.data_ptr()),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

template <int kH>
static void dispatch_wait_reduce_wide_tp2(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H, torch::Tensor rbuf, torch::Tensor flags,
    torch::Tensor ctrl, c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  auto* p_x = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* p_rb = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  auto* p_fl = reinterpret_cast<const unsigned*>(flags.data_ptr());
  auto* p_ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* p_ex = has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr()) : nullptr;
  auto* p_st = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr());
  auto* p_ns = reinterpret_cast<__nv_bfloat16*>(new_streams.data_ptr());
  auto* p_wl = write_logit.data_ptr<float>();
  auto* p_rl = retention_logit.data_ptr<float>();
  auto* p_r1 = read_logit1.data_ptr<float>();
  auto* p_w1 = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
  auto* p_o1 = out1.has_value() ? reinterpret_cast<__nv_bfloat16*>(out1->data_ptr()) : nullptr;
  auto* p_q1 = q1.has_value() ? reinterpret_cast<uint8_t*>(q1->data_ptr()) : nullptr;
  auto* p_s1 = sf1.has_value() ? reinterpret_cast<uint8_t*>(sf1->data_ptr()) : nullptr;
  auto* p_r2 = read2 ? read_logit2->data_ptr<float>() : nullptr;
  auto* p_w2 = read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr;
  auto* p_o2 = out2.has_value() ? reinterpret_cast<__nv_bfloat16*>(out2->data_ptr()) : nullptr;
  auto* p_q2 = q2.has_value() ? reinterpret_cast<uint8_t*>(q2->data_ptr()) : nullptr;
  auto* p_s2 = sf2.has_value() ? reinterpret_cast<uint8_t*>(sf2->data_ptr()) : nullptr;
  auto* p_to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  auto launch = [&]<bool EX, bool R2, bool PDL>() {
    if constexpr (PDL) {
      launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                 p2p_wait_reduce_wide_bf16_tp2_kernel<kH, EX, R2, true>,
                 p_x, (int)rank, M, (int)M_MAX, (int)pool_H, p_rb, p_fl, p_ct, p_ex, p_st, p_ns,
                 p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                 p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    } else {
      p2p_wait_reduce_wide_bf16_tp2_kernel<kH, EX, R2, false><<<M, kH / 16, 0, stream>>>(
          p_x, (int)rank, M, (int)M_MAX, (int)pool_H, p_rb, p_fl, p_ct, p_ex, p_st, p_ns,
          p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
          p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    }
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
}

void wait_reduce_wide_bf16_tp2(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H, torch::Tensor rbuf,
    torch::Tensor flags, torch::Tensor ctrl, c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK((H == 5632 || H == 3072) && streams.scalar_type() == torch::kBFloat16);
  if (H == 5632) {
    dispatch_wait_reduce_wide_tp2<5632>(
        x_local, rank, M_MAX, pool_H, rbuf, flags, ctrl, extra_update, streams, new_streams,
        write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  } else {
    dispatch_wait_reduce_wide_tp2<3072>(
        x_local, rank, M_MAX, pool_H, rbuf, flags, ctrl, extra_update, streams, new_streams,
        write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void allgather_small_f32(torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H,
                         std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                         torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
                         torch::Tensor out, torch::Tensor timeout_flag) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const int D = (int)x_local.size(1);
  TORCH_CHECK(M >= 1 && M <= 8 && D >= 1 && D <= 4 && M * D <= 32);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  if (peers_data.size() == 3) {
    TORCH_CHECK(peers_flags.size() == 3);
    p2p_allgather_small_f32_kernel<<<1, 32, 0, stream>>>(
        x_local.data_ptr<float>(), M, D, (int)rank, (int)M_MAX, (int)pool_H,
        (uint64_t)peers_data[0], (uint64_t)peers_data[1], (uint64_t)peers_data[2],
        (uint64_t)peers_flags[0], (uint64_t)peers_flags[1], (uint64_t)peers_flags[2],
        reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
        reinterpret_cast<const unsigned*>(flags.data_ptr()),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()),
        out.data_ptr<float>(),
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  } else {
    TORCH_CHECK(peers_data.size() == 1 && peers_flags.size() == 1);
    p2p_allgather_small_f32_tp2_kernel<<<1, 32, 0, stream>>>(
        x_local.data_ptr<float>(), M, D, (int)rank, (int)M_MAX, (int)pool_H,
        (uint64_t)peers_data[0], (uint64_t)peers_flags[0],
        reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
        reinterpret_cast<const unsigned*>(flags.data_ptr()),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()),
        out.data_ptr<float>(),
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  }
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
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int cpd = std::max(1, (int)ctas_per_dest);
  const int cpr = std::max(1, std::min(32, (row_u4 + 255) / 256));
  if (peers_data.size() == 3) {
    TORCH_CHECK(chunks > 0 && (size_t)chunks <= kAgSlotU4);
    TORCH_CHECK(peers_flags.size() == 3);
    p2p_allgather_bf16_push_kernel<<<3 * cpd, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_local.data_ptr()), chunks, (int)rank,
        (uint64_t)peers_data[0], (uint64_t)peers_data[1], (uint64_t)peers_data[2],
        (uint64_t)peers_flags[0], (uint64_t)peers_flags[1], (uint64_t)peers_flags[2],
        reinterpret_cast<unsigned*>(ctrl.data_ptr()), cpd, (int)use_xor);
    p2p_allgather_bf16_wait_kernel<<<M * cpr, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_local.data_ptr()), (int)rank, M, row_u4,
        reinterpret_cast<const uint4*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
  } else {
    TORCH_CHECK(chunks > 0 && (size_t)chunks <= kAgSlotU4Tp2);
    TORCH_CHECK(peers_data.size() == 1 && peers_flags.size() == 1);
    const int n_ctas = std::max(1, std::min(cpd * 2, (chunks + 255) / 256));
    p2p_allgather_bf16_tp2_push_kernel<<<n_ctas, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_local.data_ptr()), chunks, (int)rank,
        (uint64_t)peers_data[0], (uint64_t)peers_flags[0],
        reinterpret_cast<unsigned*>(ctrl.data_ptr()), n_ctas);
    p2p_allgather_bf16_tp2_wait_kernel<<<M * cpr, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(x_local.data_ptr()), (int)rank, M, row_u4,
        reinterpret_cast<const uint4*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr),
        reinterpret_cast<unsigned*>(ctrl.data_ptr()),
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
  }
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

torch::Tensor alloc_shared_raw(int64_t nbytes) {
  void* p = nullptr;
  TORCH_CHECK(cudaMalloc(&p, (size_t)nbytes) == cudaSuccess);
  TORCH_CHECK(cudaMemset(p, 0, (size_t)nbytes) == cudaSuccess);
  auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
  return torch::from_blob(p, {nbytes}, [](void* q) { cudaFree(q); }, opts);
}

std::vector<uint8_t> tensor_ipc_handle(torch::Tensor t) {
  cudaIpcMemHandle_t h;
  TORCH_CHECK(cudaIpcGetMemHandle(&h, t.data_ptr()) == cudaSuccess);
  return std::vector<uint8_t>(reinterpret_cast<uint8_t*>(&h), reinterpret_cast<uint8_t*>(&h) + sizeof(h));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wait_reduce_wide_bf16", &wait_reduce_wide_bf16);
  m.def("push_tp2", &push_tp2);
  m.def("wait_reduce_tp2", &wait_reduce_tp2);
  m.def("wait_reduce_wide_bf16_tp2", &wait_reduce_wide_bf16_tp2);
  m.def("allgather_small_f32", &allgather_small_f32);
  m.def("allgather_bf16", &allgather_bf16);
  m.def("raw_malloc", &raw_malloc);
  m.def("raw_ipc_handle", &raw_ipc_handle);
  m.def("raw_open_ipc", &raw_open_ipc);
  m.def("alloc_shared_raw", &alloc_shared_raw);
  m.def("tensor_ipc_handle", &tensor_ipc_handle);
}
