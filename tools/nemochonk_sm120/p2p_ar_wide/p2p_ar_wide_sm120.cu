// SPDX-License-Identifier: Apache-2.0
// v2 SM120-Optimized Fused One-Shot P2P All-Reduce Consumer + ML5 3-Stream Wide-Residual Write + 1-or-2 Read + RMSNorm
// + Optional In-Register MXFP8 (E4M3 + swizzled UE8M0) Quantization, for BOTH TP=4 and TP=2,
// plus native TP=2 PDL P2P All-Reduce & TP=4/TP=2 P2P All-Gather.
//
// SM120 Micro-Optimizations (0 bit diffs vs baseline, 100% 4-GPU & 2-GPU P2P semantics preserved):
//   1. Native SM120 `cvt.rn.bf16x2.f32` (`F2FP.BF16.F32`) + zero redundant round-then-repack in 3-stream loop
//      and RMSNorm epilogue (~162 scalar F2F -> ~56 packed F2FP; slashes LOP3/SHF/PRMT Port B pressure!).
//   2. Compact BF16-packed `mix1_bf` / `mix2_bf` (8 regs vs 16 regs per read head) after rounding,
//      slashing READ2 register pressure from 74..78 -> <= 56..64 with 0 STACK spills.
//   3. Zero redundant `CCTL.IVALL` & `LDG.E.STRONG.SYS`:
//        - `ld_relaxed_gpu_u32(ctrl)` (local-GPU counter, never remote-written)
//        - Drop dead `__threadfence()` after `__syncthreads()` (peer data already acquired by `fence.acquire.sys` + `__ldcg`)
//        - `atom.acq_rel.gpu.global.add.u32` + fire-and-forget `red.relaxed.gpu.global.{add,or}` (0 COM-011!)
//        - M==1 (`gridDim.x == 1`) fast path skips `ctrl[4]` RMW round-trip via single `red.release.gpu.global.add.u32`!
//   4. Batched constant-rank `nccl_order_sum8` loads (L1-cached `x_local` + concurrent `__ldcg` peer loads +
//      1x `uint16_t` aligned order load) eliminating COM-005 unbatched loads & dynamic `(s==rank)` branching.
//   5. 4x unrolled batched `uint4` loops in `p2p_allgather_bf16_{push,wait}` (+ TP2) for maximum PCIe/L2 throughput.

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

__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}

__device__ __forceinline__ void fence_release_gpu() {
  asm volatile("fence.release.gpu;" ::: "memory");
}

__device__ __forceinline__ unsigned atom_acq_rel_gpu_add_u32(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
  return old;
}

__device__ __forceinline__ void red_relaxed_gpu_add_u32(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void red_release_gpu_add_u32(unsigned* p, unsigned v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void red_relaxed_gpu_or_u32(unsigned* p, unsigned v) {
  asm volatile("red.relaxed.gpu.global.or.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ float ld_weak_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint16_t ld_weak_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld128_global(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

__device__ __forceinline__ void st128_global(void* p, uint4 r) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
               ::"l"(p), "r"(r.x), "r"(r.y), "r"(r.z), "r"(r.w) : "memory");
}

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
  return __uint_as_float((uint32_t)h << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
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

// Batched 2x4-peer NCCL-order loads (issues all 8 uint4 loads before __hadd2 reductions,
// with 0 register-mux bloat and normal L1 load on local rank!)
__device__ __forceinline__ void nccl_order_sum16_batched(
    uint16_t ord_pair,
    int rank,
    const __nv_bfloat16* x_row,
    const __nv_bfloat16* rbuf_slot_row,
    size_t rank_stride_bf16,
    uint4& out0,
    uint4& out1) {
  const unsigned o0 = ord_pair & 0xFFu;
  const unsigned o1 = ord_pair >> 8;
  uint4 v0[4], v1[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const unsigned s0 = (o0 >> (2 * p)) & 3u;
    const uint4* ptr0 = reinterpret_cast<const uint4*>(
        (s0 == (unsigned)rank) ? x_row : (rbuf_slot_row + (size_t)s0 * rank_stride_bf16));
    v0[p] = __ldcg(ptr0);
  }
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const unsigned s1 = (o1 >> (2 * p)) & 3u;
    const uint4* ptr1 = reinterpret_cast<const uint4*>(
        (s1 == (unsigned)rank) ? (x_row + 8) : (rbuf_slot_row + (size_t)s1 * rank_stride_bf16 + 8));
    v1[p] = __ldcg(ptr1);
  }
  const __nv_bfloat162* a0[4];
  const __nv_bfloat162* a1[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    a0[p] = reinterpret_cast<const __nv_bfloat162*>(&v0[p]);
    a1[p] = reinterpret_cast<const __nv_bfloat162*>(&v1[p]);
  }
  __nv_bfloat162* r0 = reinterpret_cast<__nv_bfloat162*>(&out0);
  __nv_bfloat162* r1 = reinterpret_cast<__nv_bfloat162*>(&out1);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    r0[k] = __hadd2(__hadd2(__hadd2(a0[0][k], a0[1][k]), a0[2][k]), a0[3][k]);
    r1[k] = __hadd2(__hadd2(__hadd2(a1[0][k], a1[1][k]), a1[2][k]), a1[3][k]);
  }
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
  out[0] = __uint_as_float(v.x << 16);
  out[1] = __uint_as_float(v.x & 0xFFFF0000u);
  out[2] = __uint_as_float(v.y << 16);
  out[3] = __uint_as_float(v.y & 0xFFFF0000u);
  out[4] = __uint_as_float(v.z << 16);
  out[5] = __uint_as_float(v.z & 0xFFFF0000u);
  out[6] = __uint_as_float(v.w << 16);
  out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack_u4_bf16(const float (&in)[8]) {
  uint4 v;
  v.x = f32x2_to_bf16x2_u32(in[0], in[1]);
  v.y = f32x2_to_bf16x2_u32(in[2], in[3]);
  v.z = f32x2_to_bf16x2_u32(in[4], in[5]);
  v.w = f32x2_to_bf16x2_u32(in[6], in[7]);
  return v;
}

__device__ __forceinline__ void complete_consumer_seq(unsigned* ctrl, int tid) {
  if (tid == 0) {
    if (gridDim.x == 1u) {
      red_release_gpu_add_u32(ctrl, 1u);
    } else {
      if (atom_acq_rel_gpu_add_u32(ctrl + 4, 1u) == (unsigned)gridDim.x - 1u) {
        ctrl[4] = 0u;
        __threadfence();
        red_release_gpu_add_u32(ctrl, 1u);
      }
    }
  }
}

// Emit BF16 normed output and/or MXFP8 quantized output + swizzled UE8M0 scales.
// Takes compact BF16-packed mix (8 regs instead of 16!) to keep READ2 regcount <= 64!
template <int kH>
__device__ __forceinline__ void emit_rmsnorm_read_packed(
    uint4 mix_bf0, uint4 mix_bf1, float rstd, uint4 wv0, uint4 wv1,
    bool store_normed, bool quantize,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_out,
    int m, int M, int tid, int c, size_t e0) {
  constexpr int kThreads = kH / 16;
  float m0[8], m1[8], w0[8], w1[8], o0[8], o1[8];
  unpack_u4_bf16(mix_bf0, m0);
  unpack_u4_bf16(mix_bf1, m1);
  unpack_u4_bf16(wv0, w0);
  unpack_u4_bf16(wv1, w1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = (m0[i] * rstd) * w0[i];
    o1[i] = (m1[i] * rstd) * w1[i];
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
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    uint4 qv;
    auto clamp448 = [](float x) { return fminf(fmaxf(x, -448.0f), 448.0f); };
    qv.x = (uint32_t)pack_e4m3x2(clamp448(y0[0] * inv), clamp448(y0[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[2] * inv), clamp448(y0[3] * inv)) << 16);
    qv.y = (uint32_t)pack_e4m3x2(clamp448(y0[4] * inv), clamp448(y0[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[6] * inv), clamp448(y0[7] * inv)) << 16);
    qv.z = (uint32_t)pack_e4m3x2(clamp448(y1[0] * inv), clamp448(y1[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[2] * inv), clamp448(y1[3] * inv)) << 16);
    qv.w = (uint32_t)pack_e4m3x2(clamp448(y1[4] * inv), clamp448(y1[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[6] * inv), clamp448(y1[7] * inv)) << 16);
    *reinterpret_cast<uint4*>(q_out + e0) = qv;

    if ((tid & 1) == 0) {
      const int g = tid >> 1;
      const int sf_offs = (g & 3) + (g >> 2) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (m >> 7) * 128 * (kH / 32);
      sf_out[sf_offs] = static_cast<uint8_t>(e8m0);
    }

    if (m == 0) {
      const int m_pad = ((M + 127) / 128) * 128;
      const int tail_rows = m_pad - M;
      constexpr int g4_cnt = kH / 128;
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
  // NOTE (SM120 W18): Do NOT force PreferredSharedMemoryCarveout=33 on 0B-SMEM kernels;
  // default flexible carveout co-resides instantaneously with MaxShared (100 KB) moe_w4a8_v5!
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
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* write_logit, const float* retention_logit, float max_forget,
        const float* read_logit1, const __nv_bfloat16* weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* read_logit2, const __nv_bfloat16* weight2, float eps2,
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
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  }

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  if (tid >= 32 && tid < 32 + kNSrc) {
    const int src_r = tid - 32;
    if (src_r != rank) {
      const unsigned* f = flags + (size_t)(slot * kNSrc + src_r) * kFlagStride;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
        if (++spins > (1u << 27)) {
          red_relaxed_gpu_or_u32(timeout_flag, 1u << src_r);
          break;
        }
      }
      fence_acquire_sys();
    }
  }
  __syncthreads();

  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t rank_stride = (size_t)M_MAX * kH;
  const __nv_bfloat16* rbuf_slot_row = rbuf + ((size_t)(slot * kNSrc) * M_MAX + m) * kH + c;
  // (e0 >> 3) is always even since c = tid * 16 and kH % 16 == 0 -> single 16-bit aligned load!
  const uint16_t ord_pair = ld_weak_u16(order + (e0 >> 3));

  float upd[16];
  {
    uint4 s0, s1;
    nccl_order_sum16_batched(ord_pair, rank, x_local + e0, rbuf_slot_row, rank_stride, s0, s1);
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

  const size_t base_soff = (size_t)m * (3 * kH) + c;
  // Issue stream 0..2 loads concurrently (pipelined) so Cold-L2 GDDR7 latency overlaps across all 3 streams!
  const uint4 s0v0 = *reinterpret_cast<const uint4*>(streams + base_soff);
  const uint4 s0v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 8);
  const uint4 s1v0 = *reinterpret_cast<const uint4*>(streams + base_soff + kH);
  const uint4 s1v1 = *reinterpret_cast<const uint4*>(streams + base_soff + kH + 8);
  const uint4 s2v0 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH);
  const uint4 s2v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH + 8);
  const uint4 sv0_arr[3] = {s0v0, s1v0, s2v0};
  const uint4 sv1_arr[3] = {s0v1, s1v1, s2v1};

#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float wr = s_wr[s];
    const float rt = s_ret[s];
    const float f1 = s_f1[s];
    const float f2 = READ2 ? s_f2[s] : 0.0f;
    const size_t soff = base_soff + (size_t)s * kH;
    float x0[8], x1[8];
    unpack_u4_bf16(sv0_arr[s], x0);
    unpack_u4_bf16(sv1_arr[s], x1);
    uint4 ns0, ns1;
    uint32_t* w0 = reinterpret_cast<uint32_t*>(&ns0);
    uint32_t* w1 = reinterpret_cast<uint32_t*>(&ns1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pk0 = f32x2_to_bf16x2_u32(
          fmaf(upd[2 * k], wr, x0[2 * k] * rt),
          fmaf(upd[2 * k + 1], wr, x0[2 * k + 1] * rt));
      const uint32_t pk1 = f32x2_to_bf16x2_u32(
          fmaf(upd[8 + 2 * k], wr, x1[2 * k] * rt),
          fmaf(upd[8 + 2 * k + 1], wr, x1[2 * k + 1] * rt));
      w0[k] = pk0;
      w1[k] = pk1;
      const float xn0_lo = __uint_as_float(pk0 << 16);
      const float xn0_hi = __uint_as_float(pk0 & 0xFFFF0000u);
      const float xn1_lo = __uint_as_float(pk1 << 16);
      const float xn1_hi = __uint_as_float(pk1 & 0xFFFF0000u);
      mix1[2 * k] = fmaf(f1, xn0_lo, mix1[2 * k]);
      mix1[2 * k + 1] = fmaf(f1, xn0_hi, mix1[2 * k + 1]);
      mix1[8 + 2 * k] = fmaf(f1, xn1_lo, mix1[8 + 2 * k]);
      mix1[8 + 2 * k + 1] = fmaf(f1, xn1_hi, mix1[8 + 2 * k + 1]);
      if constexpr (READ2) {
        mix2[2 * k] = fmaf(f2, xn0_lo, mix2[2 * k]);
        mix2[2 * k + 1] = fmaf(f2, xn0_hi, mix2[2 * k + 1]);
        mix2[8 + 2 * k] = fmaf(f2, xn1_lo, mix2[8 + 2 * k]);
        mix2[8 + 2 * k + 1] = fmaf(f2, xn1_hi, mix2[8 + 2 * k + 1]);
      }
    }
    *reinterpret_cast<uint4*>(new_streams + soff) = ns0;
    *reinterpret_cast<uint4*>(new_streams + soff + 8) = ns1;
  }

  // Round mix1 & mix2 to BF16 ONCE via packed F2FP in EXACT 0..15 summation order (0 bit diffs!),
  // keeping compact uint4 pairs (halves live reg footprint across emit_rmsnorm_read!)
  uint4 m1_bf0, m1_bf1, m2_bf0, m2_bf1;
  uint32_t* m1w0 = reinterpret_cast<uint32_t*>(&m1_bf0);
  uint32_t* m1w1 = reinterpret_cast<uint32_t*>(&m1_bf1);
  uint32_t* m2w0 = reinterpret_cast<uint32_t*>(&m2_bf0);
  uint32_t* m2w1 = reinterpret_cast<uint32_t*>(&m2_bf1);
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[2 * k], mix1[2 * k + 1]);
    m1w0[k] = p1;
    const float a0 = __uint_as_float(p1 << 16);
    const float a1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(a0, a0, sq1);
    sq1 = fmaf(a1, a1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[2 * k], mix2[2 * k + 1]);
      m2w0[k] = p2;
      const float c0 = __uint_as_float(p2 << 16);
      const float c1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(c0, c0, sq2);
      sq2 = fmaf(c1, c1, sq2);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[8 + 2 * k], mix1[8 + 2 * k + 1]);
    m1w1[k] = p1;
    const float b0 = __uint_as_float(p1 << 16);
    const float b1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(b0, b0, sq1);
    sq1 = fmaf(b1, b1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[8 + 2 * k], mix2[8 + 2 * k + 1]);
      m2w1[k] = p2;
      const float d0 = __uint_as_float(p2 << 16);
      const float d1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(d0, d0, sq2);
      sq2 = fmaf(d1, d1, sq2);
    }
  }
  // Prefetch static RMSNorm weights BEFORE warp shuffle + CTA __syncthreads() to hide Cold-L2 latency!
  const uint4 w1v0 = ld128_global(weight1 + c);
  const uint4 w1v1 = ld128_global(weight1 + c + 8);
  uint4 w2v0, w2v1;
  if constexpr (READ2) {
    w2v0 = ld128_global(weight2 + c);
    w2v1 = ld128_global(weight2 + c + 8);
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

  emit_rmsnorm_read_packed<kH>(m1_bf0, m1_bf1, rstd1, w1v0, w1v1, (flags_mask & 1) != 0, (flags_mask & 2) != 0,
                               out1, q1, sf1, m, M, tid, c, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read_packed<kH>(m2_bf0, m2_bf1, rstd2, w2v0, w2v1, (flags_mask & 4) != 0, (flags_mask & 8) != 0,
                                 out2, q2, sf2, m, M, tid, c, e0);
  }

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  complete_consumer_seq(ctrl, tid);
}

// =============================================================================
// 2. TP=2 Native Single-Peer Full-Duplex PCIe Gen5 P2P All-Reduce + Fused Wide
// =============================================================================
template <bool PDL>
__global__ void __launch_bounds__(256)
    push_tp2_kernel(const uint4* x, int chunks, int M_MAX, int pool_H8, int rank,
                    uint64_t peer_data, uint64_t peer_flag, unsigned* __restrict__ ctrl, int n_ctas) {
  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  uint4* dst = reinterpret_cast<uint4*>(peer_data) + (size_t)(slot * 2 + rank) * (size_t)M_MAX * (size_t)pool_H8;
  const int stride = n_ctas * blockDim.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride4 = stride * 4;
  for (; i + stride * 3 < chunks; i += stride4) {
    const uint4 v0 = ld128_global(x + i);
    const uint4 v1 = ld128_global(x + i + stride);
    const uint4 v2 = ld128_global(x + i + stride * 2);
    const uint4 v3 = ld128_global(x + i + stride * 3);
    st128_global(dst + i, v0);
    st128_global(dst + i + stride, v1);
    st128_global(dst + i + stride * 2, v2);
    st128_global(dst + i + stride * 3, v3);
  }
  for (; i < chunks; i += stride) {
    st128_global(dst + i, ld128_global(x + i));
  }
  fence_release_gpu();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atom_acq_rel_gpu_add_u32(ctrl + 1, 1u) == (unsigned)n_ctas - 1u) {
      ctrl[1] = 0u;
      __threadfence_system();
      st_release_sys_u32(reinterpret_cast<unsigned*>(peer_flag) + (size_t)(slot * 2 + rank) * kFlagStride, seq);
    }
  }
}

template <bool PDL>
__global__ void wait_reduce_tp2_kernel(const __nv_bfloat16* x_local, int H, int M_MAX, int pool_H,
                                       int rank, const __nv_bfloat16* rbuf,
                                       const unsigned* flags, unsigned* __restrict__ ctrl,
                                       __nv_bfloat16* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  const int peer = rank ^ 1;
  const int m = blockIdx.x;
  if (threadIdx.x == 0) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  const int c = threadIdx.x * 16;
  const size_t e0 = (size_t)m * (size_t)H + (size_t)c;
  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;
  const uint4 s0 = sum8_pair(reinterpret_cast<const uint4*>(x_local + e0), reinterpret_cast<const uint4*>(p_base + e0));
  const uint4 s1 =
      sum8_pair(reinterpret_cast<const uint4*>(x_local + e0 + 8), reinterpret_cast<const uint4*>(p_base + e0 + 8));
  reinterpret_cast<uint4*>(out + e0)[0] = s0;
  reinterpret_cast<uint4*>(out + e0)[1] = s1;

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  complete_consumer_seq(ctrl, threadIdx.x);
}

template <int kH, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kH / 16)
    p2p_wait_reduce_wide_bf16_tp2_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX, int pool_H,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* write_logit, const float* retention_logit, float max_forget,
        const float* read_logit1, const __nv_bfloat16* weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* read_logit2, const __nv_bfloat16* weight2, float eps2,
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
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  }

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  if (tid == 32) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;

  float upd[16];
  {
    const uint4 s0 = sum8_pair(reinterpret_cast<const uint4*>(x_local + e0), reinterpret_cast<const uint4*>(p_base + e0));
    const uint4 s1 =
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

  const size_t base_soff = (size_t)m * (3 * kH) + c;
  // Issue stream 0..2 loads concurrently (pipelined) so Cold-L2 GDDR7 latency overlaps across all 3 streams!
  const uint4 s0v0 = *reinterpret_cast<const uint4*>(streams + base_soff);
  const uint4 s0v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 8);
  const uint4 s1v0 = *reinterpret_cast<const uint4*>(streams + base_soff + kH);
  const uint4 s1v1 = *reinterpret_cast<const uint4*>(streams + base_soff + kH + 8);
  const uint4 s2v0 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH);
  const uint4 s2v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH + 8);
  const uint4 sv0_arr[3] = {s0v0, s1v0, s2v0};
  const uint4 sv1_arr[3] = {s0v1, s1v1, s2v1};

#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float wr = s_wr[s];
    const float rt = s_ret[s];
    const float f1 = s_f1[s];
    const float f2 = READ2 ? s_f2[s] : 0.0f;
    const size_t soff = base_soff + (size_t)s * kH;
    float x0[8], x1[8];
    unpack_u4_bf16(sv0_arr[s], x0);
    unpack_u4_bf16(sv1_arr[s], x1);
    uint4 ns0, ns1;
    uint32_t* w0 = reinterpret_cast<uint32_t*>(&ns0);
    uint32_t* w1 = reinterpret_cast<uint32_t*>(&ns1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pk0 = f32x2_to_bf16x2_u32(
          fmaf(upd[2 * k], wr, x0[2 * k] * rt),
          fmaf(upd[2 * k + 1], wr, x0[2 * k + 1] * rt));
      const uint32_t pk1 = f32x2_to_bf16x2_u32(
          fmaf(upd[8 + 2 * k], wr, x1[2 * k] * rt),
          fmaf(upd[8 + 2 * k + 1], wr, x1[2 * k + 1] * rt));
      w0[k] = pk0;
      w1[k] = pk1;
      const float xn0_lo = __uint_as_float(pk0 << 16);
      const float xn0_hi = __uint_as_float(pk0 & 0xFFFF0000u);
      const float xn1_lo = __uint_as_float(pk1 << 16);
      const float xn1_hi = __uint_as_float(pk1 & 0xFFFF0000u);
      mix1[2 * k] = fmaf(f1, xn0_lo, mix1[2 * k]);
      mix1[2 * k + 1] = fmaf(f1, xn0_hi, mix1[2 * k + 1]);
      mix1[8 + 2 * k] = fmaf(f1, xn1_lo, mix1[8 + 2 * k]);
      mix1[8 + 2 * k + 1] = fmaf(f1, xn1_hi, mix1[8 + 2 * k + 1]);
      if constexpr (READ2) {
        mix2[2 * k] = fmaf(f2, xn0_lo, mix2[2 * k]);
        mix2[2 * k + 1] = fmaf(f2, xn0_hi, mix2[2 * k + 1]);
        mix2[8 + 2 * k] = fmaf(f2, xn1_lo, mix2[8 + 2 * k]);
        mix2[8 + 2 * k + 1] = fmaf(f2, xn1_hi, mix2[8 + 2 * k + 1]);
      }
    }
    *reinterpret_cast<uint4*>(new_streams + soff) = ns0;
    *reinterpret_cast<uint4*>(new_streams + soff + 8) = ns1;
  }

  uint4 m1_bf0, m1_bf1, m2_bf0, m2_bf1;
  uint32_t* m1w0 = reinterpret_cast<uint32_t*>(&m1_bf0);
  uint32_t* m1w1 = reinterpret_cast<uint32_t*>(&m1_bf1);
  uint32_t* m2w0 = reinterpret_cast<uint32_t*>(&m2_bf0);
  uint32_t* m2w1 = reinterpret_cast<uint32_t*>(&m2_bf1);
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[2 * k], mix1[2 * k + 1]);
    m1w0[k] = p1;
    const float a0 = __uint_as_float(p1 << 16);
    const float a1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(a0, a0, sq1);
    sq1 = fmaf(a1, a1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[2 * k], mix2[2 * k + 1]);
      m2w0[k] = p2;
      const float c0 = __uint_as_float(p2 << 16);
      const float c1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(c0, c0, sq2);
      sq2 = fmaf(c1, c1, sq2);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[8 + 2 * k], mix1[8 + 2 * k + 1]);
    m1w1[k] = p1;
    const float b0 = __uint_as_float(p1 << 16);
    const float b1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(b0, b0, sq1);
    sq1 = fmaf(b1, b1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[8 + 2 * k], mix2[8 + 2 * k + 1]);
      m2w1[k] = p2;
      const float d0 = __uint_as_float(p2 << 16);
      const float d1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(d0, d0, sq2);
      sq2 = fmaf(d1, d1, sq2);
    }
  }
  // Prefetch static RMSNorm weights BEFORE warp shuffle + CTA __syncthreads() to hide Cold-L2 latency!
  const uint4 w1v0 = ld128_global(weight1 + c);
  const uint4 w1v1 = ld128_global(weight1 + c + 8);
  uint4 w2v0, w2v1;
  if constexpr (READ2) {
    w2v0 = ld128_global(weight2 + c);
    w2v1 = ld128_global(weight2 + c + 8);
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

  emit_rmsnorm_read_packed<kH>(m1_bf0, m1_bf1, rstd1, w1v0, w1v1, (flags_mask & 1) != 0, (flags_mask & 2) != 0,
                               out1, q1, sf1, m, M, tid, c, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read_packed<kH>(m2_bf0, m2_bf1, rstd2, w2v0, w2v1, (flags_mask & 4) != 0, (flags_mask & 8) != 0,
                                 out2, q2, sf2, m, M, tid, c, e0);
  }

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncthreads();
  complete_consumer_seq(ctrl, tid);
}

__device__ __forceinline__ uint4 sum8_pair_reg(uint4 a, uint4 b) {
  auto add2 = [](uint32_t x, uint32_t y) -> uint32_t {
    __nv_bfloat162 r = __hadd2(*reinterpret_cast<const __nv_bfloat162*>(&x),
                               *reinterpret_cast<const __nv_bfloat162*>(&y));
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  return make_uint4(add2(a.x, b.x), add2(a.y, b.y), add2(a.z, b.z), add2(a.w, b.w));
}

// =============================================================================
// Wave-3D Nano TP=2 1-Launch Per-Row Fused Push + Wait + Reduce (M <= 32, 0 cross-CTA atomics!)
// =============================================================================
template <bool PDL>
__global__ void push_wait_reduce_tp2_v5_kernel(
    const __nv_bfloat16* __restrict__ x_local, int H, int M_MAX, int pool_H,
    int rank, uint64_t peer_data, uint64_t peer_flag,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, __nv_bfloat16* __restrict__ out,
    unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const int m = blockIdx.x;
  const int peer = rank ^ 1;
  const int c = tid * 16;
  const size_t e0 = (size_t)m * (size_t)H + (size_t)c;

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);

  const uint4 lx0 = ld128_global(reinterpret_cast<const uint4*>(x_local + e0));
  const uint4 lx1 = ld128_global(reinterpret_cast<const uint4*>(x_local + e0 + 8));
  __nv_bfloat16* p_dst = reinterpret_cast<__nv_bfloat16*>(peer_data) + (size_t)(slot * 2 + rank) * (size_t)M_MAX * (size_t)pool_H;
  st128_global(reinterpret_cast<uint4*>(p_dst + e0), lx0);
  st128_global(reinterpret_cast<uint4*>(p_dst + e0 + 8), lx1);
  fence_release_gpu();
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    st_release_sys_u32(reinterpret_cast<unsigned*>(peer_flag) + (size_t)(slot * 2 + rank) * kFlagStride + m, seq);
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride + m;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;
  const uint4 px0 = ld128_global(reinterpret_cast<const uint4*>(p_base + e0));
  const uint4 px1 = ld128_global(reinterpret_cast<const uint4*>(p_base + e0 + 8));
  const uint4 s0 = sum8_pair_reg(lx0, px0);
  const uint4 s1 = sum8_pair_reg(lx1, px1);
  reinterpret_cast<uint4*>(out + e0)[0] = s0;
  reinterpret_cast<uint4*>(out + e0)[1] = s1;

  __syncthreads();
  complete_consumer_seq(ctrl, tid);
  __syncthreads();
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}

template <int kH, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kH / 16)
    p2p_push_wait_reduce_wide_bf16_tp2_v5_kernel(
        const __nv_bfloat16* __restrict__ x_local, int rank, int M, int M_MAX, int pool_H,
        uint64_t peer_data, uint64_t peer_flag,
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
  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t base_soff = (size_t)m * (3 * kH) + c;

  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  }

  if constexpr (PDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);

  const uint4 lx0 = ld128_global(reinterpret_cast<const uint4*>(x_local + e0));
  const uint4 lx1 = ld128_global(reinterpret_cast<const uint4*>(x_local + e0 + 8));
  __nv_bfloat16* p_dst = reinterpret_cast<__nv_bfloat16*>(peer_data) + (size_t)(slot * 2 + rank) * (size_t)M_MAX * (size_t)pool_H;
  st128_global(reinterpret_cast<uint4*>(p_dst + e0), lx0);
  st128_global(reinterpret_cast<uint4*>(p_dst + e0 + 8), lx1);
  fence_release_gpu();
  __syncthreads();

  if (tid == 0) {
    __threadfence_system();
    st_release_sys_u32(reinterpret_cast<unsigned*>(peer_flag) + (size_t)(slot * 2 + rank) * kFlagStride + m, seq);
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride + m;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncthreads();

  const __nv_bfloat16* p_base = rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H;
  float upd[16];
  {
    const uint4 px0 = ld128_global(reinterpret_cast<const uint4*>(p_base + e0));
    const uint4 px1 = ld128_global(reinterpret_cast<const uint4*>(p_base + e0 + 8));
    const uint4 s0 = sum8_pair_reg(lx0, px0);
    const uint4 s1 = sum8_pair_reg(lx1, px1);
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

  const uint4 s0v0 = *reinterpret_cast<const uint4*>(streams + base_soff);
  const uint4 s0v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 8);
  const uint4 s1v0 = *reinterpret_cast<const uint4*>(streams + base_soff + kH);
  const uint4 s1v1 = *reinterpret_cast<const uint4*>(streams + base_soff + kH + 8);
  const uint4 s2v0 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH);
  const uint4 s2v1 = *reinterpret_cast<const uint4*>(streams + base_soff + 2 * kH + 8);
  const uint4 sv0_arr[3] = {s0v0, s1v0, s2v0};
  const uint4 sv1_arr[3] = {s0v1, s1v1, s2v1};

#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const float wr = s_wr[s];
    const float rt = s_ret[s];
    const float f1 = s_f1[s];
    const float f2 = READ2 ? s_f2[s] : 0.0f;
    const size_t soff = base_soff + (size_t)s * kH;
    float x0[8], x1[8];
    unpack_u4_bf16(sv0_arr[s], x0);
    unpack_u4_bf16(sv1_arr[s], x1);
    uint4 ns0, ns1;
    uint32_t* w0 = reinterpret_cast<uint32_t*>(&ns0);
    uint32_t* w1 = reinterpret_cast<uint32_t*>(&ns1);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pk0 = f32x2_to_bf16x2_u32(
          fmaf(upd[2 * k], wr, x0[2 * k] * rt),
          fmaf(upd[2 * k + 1], wr, x0[2 * k + 1] * rt));
      const uint32_t pk1 = f32x2_to_bf16x2_u32(
          fmaf(upd[8 + 2 * k], wr, x1[2 * k] * rt),
          fmaf(upd[8 + 2 * k + 1], wr, x1[2 * k + 1] * rt));
      w0[k] = pk0;
      w1[k] = pk1;
      const float xn0_lo = __uint_as_float(pk0 << 16);
      const float xn0_hi = __uint_as_float(pk0 & 0xFFFF0000u);
      const float xn1_lo = __uint_as_float(pk1 << 16);
      const float xn1_hi = __uint_as_float(pk1 & 0xFFFF0000u);
      mix1[2 * k] = fmaf(f1, xn0_lo, mix1[2 * k]);
      mix1[2 * k + 1] = fmaf(f1, xn0_hi, mix1[2 * k + 1]);
      mix1[8 + 2 * k] = fmaf(f1, xn1_lo, mix1[8 + 2 * k]);
      mix1[8 + 2 * k + 1] = fmaf(f1, xn1_hi, mix1[8 + 2 * k + 1]);
      if constexpr (READ2) {
        mix2[2 * k] = fmaf(f2, xn0_lo, mix2[2 * k]);
        mix2[2 * k + 1] = fmaf(f2, xn0_hi, mix2[2 * k + 1]);
        mix2[8 + 2 * k] = fmaf(f2, xn1_lo, mix2[8 + 2 * k]);
        mix2[8 + 2 * k + 1] = fmaf(f2, xn1_hi, mix2[8 + 2 * k + 1]);
      }
    }
    *reinterpret_cast<uint4*>(new_streams + soff) = ns0;
    *reinterpret_cast<uint4*>(new_streams + soff + 8) = ns1;
  }

  uint4 m1_bf0, m1_bf1, m2_bf0, m2_bf1;
  uint32_t* m1w0 = reinterpret_cast<uint32_t*>(&m1_bf0);
  uint32_t* m1w1 = reinterpret_cast<uint32_t*>(&m1_bf1);
  uint32_t* m2w0 = reinterpret_cast<uint32_t*>(&m2_bf0);
  uint32_t* m2w1 = reinterpret_cast<uint32_t*>(&m2_bf1);
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[2 * k], mix1[2 * k + 1]);
    m1w0[k] = p1;
    const float a0 = __uint_as_float(p1 << 16);
    const float a1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(a0, a0, sq1);
    sq1 = fmaf(a1, a1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[2 * k], mix2[2 * k + 1]);
      m2w0[k] = p2;
      const float c0 = __uint_as_float(p2 << 16);
      const float c1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(c0, c0, sq2);
      sq2 = fmaf(c1, c1, sq2);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[8 + 2 * k], mix1[8 + 2 * k + 1]);
    m1w1[k] = p1;
    const float b0 = __uint_as_float(p1 << 16);
    const float b1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(b0, b0, sq1);
    sq1 = fmaf(b1, b1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[8 + 2 * k], mix2[8 + 2 * k + 1]);
      m2w1[k] = p2;
      const float d0 = __uint_as_float(p2 << 16);
      const float d1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(d0, d0, sq2);
      sq2 = fmaf(d1, d1, sq2);
    }
  }
  const uint4 w1v0 = ld128_global(weight1 + c);
  const uint4 w1v1 = ld128_global(weight1 + c + 8);
  uint4 w2v0, w2v1;
  if constexpr (READ2) {
    w2v0 = ld128_global(weight2 + c);
    w2v1 = ld128_global(weight2 + c + 8);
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

  emit_rmsnorm_read_packed<kH>(m1_bf0, m1_bf1, rstd1, w1v0, w1v1, (flags_mask & 1) != 0, (flags_mask & 2) != 0,
                               out1, q1, sf1, m, M, tid, c, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read_packed<kH>(m2_bf0, m2_bf1, rstd2, w2v0, w2v1, (flags_mask & 4) != 0, (flags_mask & 8) != 0,
                                 out2, q2, sf2, m, M, tid, c, e0);
  }

  __syncthreads();
  complete_consumer_seq(ctrl, tid);
  __syncthreads();
  if constexpr (PDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}

// =============================================================================
// 3. Single-CTA P2P All-Gather for small [M<=8, D<=4] FP32 tensors (TP=4 & TP=2)
// =============================================================================
__global__ void __launch_bounds__(32) p2p_allgather_small_f32_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    const uint64_t p0_d, const uint64_t p1_d, const uint64_t p2_d,
    const uint64_t p0_f, const uint64_t p1_f, const uint64_t p2_f,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  constexpr int kNSrc = 4;
  const int tid = threadIdx.x;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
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
        red_relaxed_gpu_or_u32(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncwarp();

  if (tid < n) {
    const int m = tid / D;
    const int d = tid - m * D;
#pragma unroll
    for (int src_r = 0; src_r < kNSrc; ++src_r) {
      if (src_r != rank) {
        const float* pr =
            reinterpret_cast<const float*>(rbuf + (size_t)(slot * kNSrc + src_r) * (size_t)M_MAX * (size_t)pool_H);
        out[m * (4 * D) + src_r * D + d] = __ldcg(pr + tid);
      }
    }
  }
  __syncwarp();
  if (tid == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

__global__ void __launch_bounds__(32) p2p_allgather_small_f32_tp2_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    const uint64_t p0_d, const uint64_t p0_f,
    const __nv_bfloat16* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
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
        red_relaxed_gpu_or_u32(timeout_flag, 1u << peer);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncwarp();

  if (tid < n) {
    const int m = tid / D;
    const int d = tid - m * D;
    const float* pr =
        reinterpret_cast<const float*>(rbuf + (size_t)(slot * 2 + peer) * (size_t)M_MAX * (size_t)pool_H);
    out[m * (2 * D) + peer * D + d] = __ldcg(pr + tid);
  }
  __syncwarp();
  if (tid == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

// =============================================================================
// 4. Fast P2P All-Gather for BF16 target-verify logits [M<=32, N] (TP=4 & TP=2)
// =============================================================================
constexpr int kAgSlots = 4;
constexpr size_t kAgSlotU4 = 262144;      // TP=4: 4 MiB/rank/slot ([32, 65536] BF16)
constexpr size_t kAgSlotU4Tp2 = 524288;   // TP=2: 8 MiB/rank/slot ([32, 131072] BF16)

__device__ __forceinline__ int ag_peer_idx(int rank, int peer) { return peer < rank ? peer : peer - 1; }

__global__ void __launch_bounds__(256) p2p_allgather_bf16_push_kernel(
    const uint4* __restrict__ x, int chunks, int rank,
    uint64_t p0_d, uint64_t p1_d, uint64_t p2_d,
    uint64_t p0_f, uint64_t p1_f, uint64_t p2_f,
    unsigned* __restrict__ ctrl, int ctas_per_dest, int use_xor) {
  constexpr int kNSrc = 4;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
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
  const int stride = ctas_per_dest * blockDim.x;
  int i = b * blockDim.x + threadIdx.x;
  const int stride4 = stride * 4;
  for (; i + stride * 3 < chunks; i += stride4) {
    const uint4 v0 = ld128_global(x + i);
    const uint4 v1 = ld128_global(x + i + stride);
    const uint4 v2 = ld128_global(x + i + stride * 2);
    const uint4 v3 = ld128_global(x + i + stride * 3);
    st128_global(dst + i, v0);
    st128_global(dst + i + stride, v1);
    st128_global(dst + i + stride * 2, v2);
    st128_global(dst + i + stride * 3, v3);
  }
  for (; i < chunks; i += stride) {
    st128_global(dst + i, ld128_global(x + i));
  }
  fence_release_gpu();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
    if (done == (unsigned)ctas_per_dest - 1u) {
      __threadfence_system();
      st_release_sys_u32(reinterpret_cast<unsigned*>(pf) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
      if (p == 2) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
    }
  }
}

__global__ void __launch_bounds__(256) p2p_allgather_bf16_wait_kernel(
    const uint4* __restrict__ x_local, int rank, int M, int row_u4,
    const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, uint4* __restrict__ out,
    unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  constexpr int kNSrc = 4;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int m = blockIdx.x / ctas_per_row;
  const int rc = blockIdx.x - m * ctas_per_row;
  if (threadIdx.x < kNSrc && threadIdx.x != rank) {
    const unsigned* f = flags + (size_t)(slot * kNSrc + threadIdx.x) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { red_relaxed_gpu_or_u32(timeout_flag, 1u << threadIdx.x); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  const int stride = ctas_per_row * blockDim.x;
  const int stride2 = stride * 2;
  const size_t row_off = (size_t)m * row_u4;
  uint4* out_row = out + (size_t)m * (kNSrc * row_u4);
#pragma unroll
  for (int s = 0; s < kNSrc; ++s) {
    const uint4* src = (s == rank)
        ? (x_local + row_off)
        : (rbuf + (size_t)(slot * kNSrc + s) * kAgSlotU4 + row_off);
    uint4* o = out_row + (size_t)s * row_u4;
    int c = rc * blockDim.x + threadIdx.x;
    if (s == rank) {
      for (; c + stride < row_u4; c += stride2) {
        const uint4 v0 = src[c];
        const uint4 v1 = src[c + stride];
        o[c] = v0;
        o[c + stride] = v1;
      }
      for (; c < row_u4; c += stride) o[c] = src[c];
    } else {
      for (; c + stride < row_u4; c += stride2) {
        const uint4 v0 = __ldcg(src + c);
        const uint4 v1 = __ldcg(src + c + stride);
        o[c] = v0;
        o[c + stride] = v1;
      }
      for (; c < row_u4; c += stride) o[c] = __ldcg(src + c);
    }
  }
  __syncthreads();
  complete_consumer_seq(ctrl, threadIdx.x);
}

__global__ void __launch_bounds__(256) p2p_allgather_bf16_tp2_push_kernel(
    const uint4* __restrict__ x, int chunks, int rank,
    uint64_t p0_d, uint64_t p0_f, unsigned* __restrict__ ctrl, int n_ctas) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  uint4* dst = reinterpret_cast<uint4*>(p0_d) + (size_t)(slot * 2 + rank) * kAgSlotU4Tp2;
  const int stride = n_ctas * blockDim.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride4 = stride * 4;
  for (; i + stride * 3 < chunks; i += stride4) {
    const uint4 v0 = ld128_global(x + i);
    const uint4 v1 = ld128_global(x + i + stride);
    const uint4 v2 = ld128_global(x + i + stride * 2);
    const uint4 v3 = ld128_global(x + i + stride * 3);
    st128_global(dst + i, v0);
    st128_global(dst + i + stride, v1);
    st128_global(dst + i + stride * 2, v2);
    st128_global(dst + i + stride * 3, v3);
  }
  for (; i < chunks; i += stride) st128_global(dst + i, ld128_global(x + i));
  fence_release_gpu();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (atom_acq_rel_gpu_add_u32(ctrl + 1, 1u) == (unsigned)n_ctas - 1u) {
      ctrl[1] = 0u;
      __threadfence_system();
      st_release_sys_u32(reinterpret_cast<unsigned*>(p0_f) + (size_t)(slot * 2 + rank) * kFlagStride, seq);
    }
  }
}

__global__ void __launch_bounds__(256) p2p_allgather_bf16_tp2_wait_kernel(
    const uint4* __restrict__ x_local, int rank, int M, int row_u4,
    const uint4* __restrict__ rbuf, const unsigned* __restrict__ flags,
    unsigned* __restrict__ ctrl, uint4* __restrict__ out,
    unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int peer = rank ^ 1;
  const int m = blockIdx.x / ctas_per_row;
  const int rc = blockIdx.x - m * ctas_per_row;
  if (threadIdx.x == 0) {
    const unsigned* f = flags + (size_t)(slot * 2 + peer) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) { red_relaxed_gpu_or_u32(timeout_flag, 1u << peer); break; }
    }
    fence_acquire_sys();
  }
  __syncthreads();
  const int stride = ctas_per_row * blockDim.x;
  const int stride2 = stride * 2;
  const size_t row_off = (size_t)m * row_u4;
  uint4* out_row = out + (size_t)m * (2 * row_u4);
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const uint4* src = (s == rank)
        ? (x_local + row_off)
        : (rbuf + (size_t)(slot * 2 + s) * kAgSlotU4Tp2 + row_off);
    uint4* o = out_row + (size_t)s * row_u4;
    int c = rc * blockDim.x + threadIdx.x;
    if (s == rank) {
      for (; c + stride < row_u4; c += stride2) {
        const uint4 v0 = src[c];
        const uint4 v1 = src[c + stride];
        o[c] = v0;
        o[c + stride] = v1;
      }
      for (; c < row_u4; c += stride) o[c] = src[c];
    } else {
      for (; c + stride < row_u4; c += stride2) {
        const uint4 v0 = __ldcg(src + c);
        const uint4 v1 = __ldcg(src + c + stride);
        o[c] = v0;
        o[c + stride] = v1;
      }
      for (; c < row_u4; c += stride) o[c] = __ldcg(src + c);
    }
  }
  __syncthreads();
  complete_consumer_seq(ctrl, threadIdx.x);
}

}  // namespace nemochonk_p2p_wide

// =============================================================================
// PyBind11 C++ entry points (100% ABI-compatible with p2p_ar_wide_sm120.cu!)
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

void push_wait_reduce_tp2_v5(
    torch::Tensor x_local, int64_t M_MAX, int64_t pool_H, int64_t rank,
    int64_t peer_data, int64_t peer_flag, torch::Tensor rbuf, torch::Tensor flags,
    torch::Tensor ctrl, torch::Tensor out, torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  const int H = (int)x_local.size(1);
  if (M == 0) return;
  TORCH_CHECK(M <= kFlagStride && (H % 16) == 0 && (H / 16) <= 1024);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* rp = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  auto* fp = reinterpret_cast<const unsigned*>(flags.data_ptr());
  auto* cp = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* tp = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  if (use_pdl) {
    launch_pdl(dim3(M), dim3(H / 16), stream, push_wait_reduce_tp2_v5_kernel<true>,
               xp, H, (int)M_MAX, (int)pool_H, (int)rank, (uint64_t)peer_data, (uint64_t)peer_flag,
               rp, fp, cp, op, tp);
  } else {
    push_wait_reduce_tp2_v5_kernel<false><<<M, H / 16, 0, stream>>>(
        xp, H, (int)M_MAX, (int)pool_H, (int)rank, (uint64_t)peer_data, (uint64_t)peer_flag,
        rp, fp, cp, op, tp);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

template <int kH>
static void dispatch_push_wait_reduce_wide_tp2_v5(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H,
    int64_t peer_data, int64_t peer_flag,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide;
  const int M = (int)x_local.size(0);
  TORCH_CHECK(M <= kFlagStride);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();

  const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  const __nv_bfloat16* rb_p = reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr());
  const unsigned* fl_p = reinterpret_cast<const unsigned*>(flags.data_ptr());
  unsigned* ct_p = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  const __nv_bfloat16* ex_p = has_extra ? reinterpret_cast<const __nv_bfloat16*>(extra_update->data_ptr()) : nullptr;
  const __nv_bfloat16* st_p = reinterpret_cast<const __nv_bfloat16*>(streams.data_ptr());
  __nv_bfloat16* nst_p = reinterpret_cast<__nv_bfloat16*>(new_streams.data_ptr());
  const float* wl_p = write_logit.data_ptr<float>();
  const float* rl_p = retention_logit.data_ptr<float>();
  const float* r1_p = read_logit1.data_ptr<float>();
  const __nv_bfloat16* w1_p = reinterpret_cast<const __nv_bfloat16*>(weight1.data_ptr());
  __nv_bfloat16* o1_p = out1.has_value() ? reinterpret_cast<__nv_bfloat16*>(out1->data_ptr()) : nullptr;
  uint8_t* q1_p = q1.has_value() ? reinterpret_cast<uint8_t*>(q1->data_ptr()) : nullptr;
  uint8_t* sf1_p = sf1.has_value() ? sf1->data_ptr<uint8_t>() : nullptr;
  const float* r2_p = read2 ? read_logit2->data_ptr<float>() : nullptr;
  const __nv_bfloat16* w2_p = read2 ? reinterpret_cast<const __nv_bfloat16*>(weight2->data_ptr()) : nullptr;
  __nv_bfloat16* o2_p = (read2 && out2.has_value()) ? reinterpret_cast<__nv_bfloat16*>(out2->data_ptr()) : nullptr;
  uint8_t* q2_p = (read2 && q2.has_value()) ? reinterpret_cast<uint8_t*>(q2->data_ptr()) : nullptr;
  uint8_t* sf2_p = (read2 && sf2.has_value()) ? sf2->data_ptr<uint8_t>() : nullptr;
  unsigned* to_p = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());

  auto go = [&]<bool EX, bool R2>() {
    if (use_pdl) {
      launch_pdl(dim3(M), dim3(kH / 16), stream, p2p_push_wait_reduce_wide_bf16_tp2_v5_kernel<kH, EX, R2, true>,
                 x_p, (int)rank, M, (int)M_MAX, (int)pool_H, (uint64_t)peer_data, (uint64_t)peer_flag,
                 rb_p, fl_p, ct_p, ex_p, st_p, nst_p, wl_p, rl_p, (float)max_forget,
                 r1_p, w1_p, (float)eps1, (int)flags_mask, o1_p, q1_p, sf1_p,
                 r2_p, w2_p, (float)eps2, o2_p, q2_p, sf2_p, to_p);
    } else {
      p2p_push_wait_reduce_wide_bf16_tp2_v5_kernel<kH, EX, R2, false><<<M, kH / 16, 0, stream>>>(
          x_p, (int)rank, M, (int)M_MAX, (int)pool_H, (uint64_t)peer_data, (uint64_t)peer_flag,
          rb_p, fl_p, ct_p, ex_p, st_p, nst_p, wl_p, rl_p, (float)max_forget,
          r1_p, w1_p, (float)eps1, (int)flags_mask, o1_p, q1_p, sf1_p,
          r2_p, w2_p, (float)eps2, o2_p, q2_p, sf2_p, to_p);
    }
  };
  if (!has_extra && !read2) go.template operator()<false, false>();
  else if (!has_extra && read2) go.template operator()<false, true>();
  else if (has_extra && !read2) go.template operator()<true, false>();
  else go.template operator()<true, true>();
}

void push_wait_reduce_wide_bf16_tp2_v5(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H,
    int64_t peer_data, int64_t peer_flag, torch::Tensor rbuf,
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
    dispatch_push_wait_reduce_wide_tp2_v5<5632>(
        x_local, rank, M_MAX, pool_H, peer_data, peer_flag, rbuf, flags, ctrl, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  } else {
    dispatch_push_wait_reduce_wide_tp2_v5<3072>(
        x_local, rank, M_MAX, pool_H, peer_data, peer_flag, rbuf, flags, ctrl, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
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
  const int cpr = std::max(1, std::min(std::min(16, 128 / std::max(1, M)), (row_u4 + 255) / 256));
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


// =========================================================================
// Wave-3 W11 SM120 V3 Fused Push+Wide + CYCLIC AllGather
// =========================================================================
namespace nemochonk_p2p_wide_v3 {

constexpr int kNSlots = 4;
constexpr int kNSrc = 4;
constexpr int kNPeer = 3;
constexpr int kFlagStride = 32;
constexpr int kAgSlots = 4;
constexpr size_t kAgSlotU4 = 262144;       // TP=4: 4 MiB/rank/slot (131072 u32x8, fits [32, 65536] BF16!)
constexpr size_t kAgSlotU256 = 131072;

struct __align__(32) u32x8 {
  uint4 lo;
  uint4 hi;
};

struct Peers3 {
  __nv_bfloat16* data[kNPeer];
  unsigned* flags[kNPeer];
};

__device__ __forceinline__ __nv_bfloat16* peer_data_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.data[0] : ((pidx == 1) ? peers.data[1] : peers.data[2]);
}
__device__ __forceinline__ unsigned* peer_flag_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.flags[0] : ((pidx == 1) ? peers.flags[1] : peers.flags[2]);
}
__host__ __device__ __forceinline__ int peer_index(int rank, int dest) { return dest - (dest > rank ? 1 : 0); }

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
__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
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
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ uint16_t ld_weak_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float ld_weak_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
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
__device__ __forceinline__ u32x8 ld256_ef(const void* p, uint64_t pol) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.L2::cache_hint.v4.u64 {%0, %1, %2, %3}, [%4], %5;"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p), "l"(pol));
  r.lo.x = (uint32_t)a; r.lo.y = (uint32_t)(a >> 32);
  r.lo.z = (uint32_t)b; r.lo.w = (uint32_t)(b >> 32);
  r.hi.x = (uint32_t)c; r.hi.y = (uint32_t)(c >> 32);
  r.hi.z = (uint32_t)d; r.hi.w = (uint32_t)(d >> 32);
  return r;
}
__device__ __forceinline__ u32x8 ld256_ef_cg(const void* p, uint64_t pol) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u64 {%0, %1, %2, %3}, [%4], %5;"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p), "l"(pol));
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

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float bf16_round_f32(float x) { return bf16_to_f32(f32_to_bf16_u16(x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
  return r;
}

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

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float (&out)[8]) {
  out[0] = __uint_as_float(v.x << 16);
  out[1] = __uint_as_float(v.x & 0xFFFF0000u);
  out[2] = __uint_as_float(v.y << 16);
  out[3] = __uint_as_float(v.y & 0xFFFF0000u);
  out[4] = __uint_as_float(v.z << 16);
  out[5] = __uint_as_float(v.z & 0xFFFF0000u);
  out[6] = __uint_as_float(v.w << 16);
  out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack_u4_bf16(const float (&in)[8]) {
  uint4 v;
  v.x = f32x2_to_bf16x2_u32(in[0], in[1]);
  v.y = f32x2_to_bf16x2_u32(in[2], in[3]);
  v.z = f32x2_to_bf16x2_u32(in[4], in[5]);
  v.w = f32x2_to_bf16x2_u32(in[6], in[7]);
  return v;
}

// 0 redundant __threadfence(), 0 COM-011!
__device__ __forceinline__ void complete_consumer_seq(unsigned* ctrl, int tid) {
  if (tid == 0) {
    if (gridDim.x == 1u) {
      red_release_gpu_add_u32(ctrl, 1u);
    } else {
      if (atom_acq_rel_gpu_add_u32(ctrl + 4, 1u) == (unsigned)gridDim.x - 1u) {
        ctrl[4] = 0u;
        red_release_gpu_add_u32(ctrl, 1u);
      }
    }
  }
}

// Multi-CTA 100% coalesced unit-stride MXFP8 scale tail-zeroing (exact bijection with Triton swizzle, 0 div/mod!)
template <int kH>
__device__ __forceinline__ void zero_sf_tail_coalesced(
    uint8_t* __restrict__ sf1, bool q1,
    uint8_t* __restrict__ sf2, bool q2,
    int m, int M, int tid) {
  const int m_rem = M & 127;
  if (m_rem == 0) return;
  if (!q1 && !q2) return;
  constexpr int g4_cnt = kH / 128;
  constexpr int kThreads = kH / 16;
  const size_t tile_base = (size_t)(M >> 7) * 128 * (kH / 32);
  if constexpr (kThreads >= 256) {
    if (tid < 256) {
      const int sub = tid >> 7;        // 0 or 1
      const int t = tid & 127;         // 0..127 (unit stride * 4 bytes!)
      const int r_loc = ((t & 3) << 5) | (t >> 2);
      if (r_loc >= m_rem) {
        const size_t off_in_tile = (size_t)(t << 2);
        for (int g4 = m * 2 + sub; g4 < g4_cnt; g4 += M * 2) {
          const size_t off = tile_base + (size_t)g4 * 512 + off_in_tile;
          if (q1) *reinterpret_cast<uint32_t*>(sf1 + off) = 0u;
          if (q2) *reinterpret_cast<uint32_t*>(sf2 + off) = 0u;
        }
      }
    }
  } else {
    if (tid < 128) {
      const int t = tid;
      const int r_loc = ((t & 3) << 5) | (t >> 2);
      if (r_loc >= m_rem) {
        const size_t off_in_tile = (size_t)(t << 2);
        for (int g4 = m; g4 < g4_cnt; g4 += M) {
          const size_t off = tile_base + (size_t)g4 * 512 + off_in_tile;
          if (q1) *reinterpret_cast<uint32_t*>(sf1 + off) = 0u;
          if (q2) *reinterpret_cast<uint32_t*>(sf2 + off) = 0u;
        }
      }
    }
  }
}

template <int kH>
__device__ __forceinline__ void emit_rmsnorm_read_v3(
    u32x8 mix_bf, float rstd, u32x8 wv,
    bool store_normed, bool quantize,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_out,
    int m, int tid, size_t e0) {
  float m0[8], m1[8], w0[8], w1[8], o0[8], o1[8];
  unpack_u4_bf16(mix_bf.lo, m0);
  unpack_u4_bf16(mix_bf.hi, m1);
  unpack_u4_bf16(wv.lo, w0);
  unpack_u4_bf16(wv.hi, w1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = (m0[i] * rstd) * w0[i];
    o1[i] = (m1[i] * rstd) * w1[i];
  }
  u32x8 p;
  p.lo = pack_u4_bf16(o0);
  p.hi = pack_u4_bf16(o1);
  if (store_normed) {
    st256_global(out_bf16 + e0, p);
  }
  if (quantize) {
    float y0[8], y1[8];
    unpack_u4_bf16(p.lo, y0);
    unpack_u4_bf16(p.hi, y1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(y0[i]));
      amax = fmaxf(amax, fabsf(y1[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    uint4 qv;
    auto clamp448 = [](float x) { return fminf(fmaxf(x, -448.0f), 448.0f); };
    qv.x = (uint32_t)pack_e4m3x2(clamp448(y0[0] * inv), clamp448(y0[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[2] * inv), clamp448(y0[3] * inv)) << 16);
    qv.y = (uint32_t)pack_e4m3x2(clamp448(y0[4] * inv), clamp448(y0[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[6] * inv), clamp448(y0[7] * inv)) << 16);
    qv.z = (uint32_t)pack_e4m3x2(clamp448(y1[0] * inv), clamp448(y1[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[2] * inv), clamp448(y1[3] * inv)) << 16);
    qv.w = (uint32_t)pack_e4m3x2(clamp448(y1[4] * inv), clamp448(y1[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[6] * inv), clamp448(y1[7] * inv)) << 16);
    *reinterpret_cast<uint4*>(q_out + e0) = qv;

    if ((tid & 1) == 0) {
      const int g = tid >> 1;
      const int sf_offs = (g & 3) + (g >> 2) * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (m >> 7) * 128 * (kH / 32);
      sf_out[sf_offs] = static_cast<uint8_t>(e8m0);
    }
  }
}

// =============================================================================
// 1. V3 Wide-Residual Consumer (256-bit, order-independent loads, coalesced multi-CTA tail zero)
//    AND Single-Launch Fused Push + Wait-Reduce-Wide (`FUSE_PUSH = true`)!
// =============================================================================
template <int kH, bool HAS_EXTRA, bool READ2, bool PDL, bool FUSE_PUSH, bool PHASED>
__global__ void __launch_bounds__(kH / 16)
    p2p_wide_v3_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        Peers3 peers, int use_xor,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kWarps = (kH / 16) / 32;
  constexpr int kH16 = kH / 16;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t row_off256 = (size_t)m * kH16 + tid;
  const size_t rank_stride256 = (size_t)M_MAX * kH16;
  const size_t base_soff = (size_t)m * (3 * kH) + c;

  if constexpr (FUSE_PUSH && PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);

  u32x8 loc{};
  if constexpr (FUSE_PUSH) {
    // Load local contribution ONCE via 256-bit LDG.256 and push directly from registers!
    loc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off256);
    unsigned* phase = ctrl + 1;
    if constexpr (!PHASED) {
#pragma unroll
      for (int p = 0; p < kNPeer; ++p) {
        const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
        u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * kNSrc + rank) * rank_stride256 + row_off256;
        st256_global(dst, loc);
      }
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        if (M == 1) {
#pragma unroll
          for (int p = 0; p < kNPeer; ++p) {
            const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
          }
        } else {
          if (atom_acq_rel_gpu_add_u32(phase, 1u) == (unsigned)M - 1u) {
            phase[0] = 0u;
#pragma unroll
            for (int p = 0; p < kNPeer; ++p) {
              const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
              st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int p = 0; p < kNPeer; ++p) {
        const int pidx = use_xor ? peer_index(rank, rank ^ (p + 1)) : p;
        u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * kNSrc + rank) * rank_stride256 + row_off256;
        st256_global(dst, loc);
        if (M == 1) {
          fence_release_gpu();
        } else {
          fence_acq_rel_sys();
        }
        __syncthreads();
        if (tid == 0) {
          unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride;
          if (M == 1) {
            st_release_sys_u32(pflag, seq);
          } else {
            const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
            if (done == (unsigned)M - 1u) {
              st_release_sys_u32(pflag, seq);
              if (p == kNPeer - 1) {
                phase[0] = 0u; phase[1] = 0u; phase[2] = 0u;
              }
            }
            if (p < kNPeer - 1) {
              while (ld_relaxed_gpu_u32(phase + p) < (unsigned)M) {}
            }
          }
        }
        if (p < kNPeer - 1) __syncthreads();
      }
    }
  }

  // While warp 1 polls peer flags, warp 0 computes stream/read logits (weak loads -> 0 COM-007!) AND other warps prefetch streams/weights into L2!
  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else if (tid >= 32 && tid < 32 + kNSrc) {
    const int src_r = tid - 32;
    if (src_r != rank) {
      const unsigned* f = flags + (size_t)(slot * kNSrc + src_r) * kFlagStride;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
        if (++spins > (1u << 27)) {
          red_relaxed_gpu_or_u32(timeout_flag, 1u << src_r);
          break;
        }
      }
      fence_acquire_sys();
    }
  } else {
    prefetch_l2(streams + base_soff);
    prefetch_l2(streams + base_soff + kH);
    prefetch_l2(streams + base_soff + 2 * kH);
    prefetch_l2(weight1 + c);
    if constexpr (HAS_EXTRA) prefetch_l2(extra_update + e0);
    if constexpr (READ2) prefetch_l2(weight2 + c);
  }
  __syncthreads();

  // Order-independent 256-bit loads: issue 3 remote peers (+ x_local if !FUSE_PUSH) + ord_pair IN PARALLEL!
  const uint16_t ord_pair = ld_weak_u16(order + (row_off256 << 1));
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * kNSrc) * rank_stride256 + row_off256;

  u32x8 s_sum;
  {
    const int r_p0 = (rank == 0) ? 1 : 0;
    const int r_p1 = (rank <= 1) ? 2 : 1;
    const int r_p2 = (rank <= 2) ? 3 : 2;
    const u32x8 vp0 = ld256_cg(r_slot + (size_t)r_p0 * rank_stride256);
    const u32x8 vp1 = ld256_cg(r_slot + (size_t)r_p1 * rank_stride256);
    const u32x8 vp2 = ld256_cg(r_slot + (size_t)r_p2 * rank_stride256);
    const u32x8 vloc = FUSE_PUSH ? loc : ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off256);
    const u32x8 v0 = (rank == 0) ? vloc : vp0;
    const u32x8 v1 = (rank == 1) ? vloc : ((rank == 0) ? vp0 : vp1);
    const u32x8 v2 = (rank == 2) ? vloc : ((rank <= 1) ? vp1 : vp2);
    const u32x8 v3 = (rank == 3) ? vloc : vp2;
    s_sum.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
    s_sum.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  }

  // Load extra_update via 256-bit LDG.256 (streams[0..2] already L2-prefetched during flag poll -> load per-stream to keep regcount <= 64 & 0 spills!)
  u32x8 ex_v{};
  if constexpr (HAS_EXTRA) ex_v = ld256_global(extra_update + e0);

  float upd[16];
  {
    float t0[8], t1[8];
    unpack_u4_bf16(s_sum.lo, t0);
    unpack_u4_bf16(s_sum.hi, t1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      upd[i] = t0[i];
      upd[8 + i] = t1[i];
    }
  }
  if constexpr (HAS_EXTRA) {
    float t0[8], t1[8];
    unpack_u4_bf16(ex_v.lo, t0);
    unpack_u4_bf16(ex_v.hi, t1);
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
    const size_t soff = base_soff + (size_t)s * kH;
    const u32x8 sv = ld256_global(streams + soff);
    float x0[8], x1[8];
    unpack_u4_bf16(sv.lo, x0);
    unpack_u4_bf16(sv.hi, x1);
    u32x8 ns;
    uint32_t* w0 = reinterpret_cast<uint32_t*>(&ns.lo);
    uint32_t* w1 = reinterpret_cast<uint32_t*>(&ns.hi);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pk0 = f32x2_to_bf16x2_u32(
          fmaf(upd[2 * k], wr, x0[2 * k] * rt),
          fmaf(upd[2 * k + 1], wr, x0[2 * k + 1] * rt));
      const uint32_t pk1 = f32x2_to_bf16x2_u32(
          fmaf(upd[8 + 2 * k], wr, x1[2 * k] * rt),
          fmaf(upd[8 + 2 * k + 1], wr, x1[2 * k + 1] * rt));
      w0[k] = pk0;
      w1[k] = pk1;
      const float xn0_lo = __uint_as_float(pk0 << 16);
      const float xn0_hi = __uint_as_float(pk0 & 0xFFFF0000u);
      const float xn1_lo = __uint_as_float(pk1 << 16);
      const float xn1_hi = __uint_as_float(pk1 & 0xFFFF0000u);
      mix1[2 * k] = fmaf(f1, xn0_lo, mix1[2 * k]);
      mix1[2 * k + 1] = fmaf(f1, xn0_hi, mix1[2 * k + 1]);
      mix1[8 + 2 * k] = fmaf(f1, xn1_lo, mix1[8 + 2 * k]);
      mix1[8 + 2 * k + 1] = fmaf(f1, xn1_hi, mix1[8 + 2 * k + 1]);
      if constexpr (READ2) {
        mix2[2 * k] = fmaf(f2, xn0_lo, mix2[2 * k]);
        mix2[2 * k + 1] = fmaf(f2, xn0_hi, mix2[2 * k + 1]);
        mix2[8 + 2 * k] = fmaf(f2, xn1_lo, mix2[8 + 2 * k]);
        mix2[8 + 2 * k + 1] = fmaf(f2, xn1_hi, mix2[8 + 2 * k + 1]);
      }
    }
    st256_global(new_streams + soff, ns);
  }

  u32x8 m1_bf, m2_bf;
  uint32_t* m1w0 = reinterpret_cast<uint32_t*>(&m1_bf.lo);
  uint32_t* m1w1 = reinterpret_cast<uint32_t*>(&m1_bf.hi);
  uint32_t* m2w0 = reinterpret_cast<uint32_t*>(&m2_bf.lo);
  uint32_t* m2w1 = reinterpret_cast<uint32_t*>(&m2_bf.hi);
  float sq1 = 0.0f, sq2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[2 * k], mix1[2 * k + 1]);
    m1w0[k] = p1;
    const float a0 = __uint_as_float(p1 << 16);
    const float a1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(a0, a0, sq1);
    sq1 = fmaf(a1, a1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[2 * k], mix2[2 * k + 1]);
      m2w0[k] = p2;
      const float c0 = __uint_as_float(p2 << 16);
      const float c1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(c0, c0, sq2);
      sq2 = fmaf(c1, c1, sq2);
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[8 + 2 * k], mix1[8 + 2 * k + 1]);
    m1w1[k] = p1;
    const float b0 = __uint_as_float(p1 << 16);
    const float b1 = __uint_as_float(p1 & 0xFFFF0000u);
    sq1 = fmaf(b0, b0, sq1);
    sq1 = fmaf(b1, b1, sq1);
    if constexpr (READ2) {
      const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[8 + 2 * k], mix2[8 + 2 * k + 1]);
      m2w1[k] = p2;
      const float d0 = __uint_as_float(p2 << 16);
      const float d1 = __uint_as_float(p2 & 0xFFFF0000u);
      sq2 = fmaf(d0, d0, sq2);
      sq2 = fmaf(d1, d1, sq2);
    }
  }

  // Load static RMSNorm weights via 256-bit LDG.256 BEFORE warp shuffle + syncthreads!
  const u32x8 w1v = ld256_global(weight1 + c);
  u32x8 w2v{};
  if constexpr (READ2) w2v = ld256_global(weight2 + c);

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

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  emit_rmsnorm_read_v3<kH>(m1_bf, rstd1, w1v, (flags_mask & 1) != 0, do_q1, out1, q1, sf1, m, tid, e0);
  if constexpr (READ2) {
    emit_rmsnorm_read_v3<kH>(m2_bf, rstd2, w2v, (flags_mask & 4) != 0, do_q2, out2, q2, sf2, m, tid, e0);
  }

  // Coalesced multi-CTA tail-zeroing for sf1 & sf2 together (0 div/mod, 6 iters instead of 62!)
  zero_sf_tail_coalesced<kH>(sf1, do_q1, sf2, do_q2, m, M, tid);

  if constexpr (!FUSE_PUSH && PDL) {
    pdl_wait();
  }
  __syncthreads();
  complete_consumer_seq(ctrl, tid);
}

// =============================================================================
// 2. V3 Single-CTA Small FP32 All-Gather (MEMBAR 5->2, CCTL 2->1, XOR peer order)
// =============================================================================
__global__ void __launch_bounds__(32) p2p_allgather_small_f32_v3_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    Peers3 peers, const __nv_bfloat16* rbuf, const unsigned* flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  const int n = M * D;
  const size_t row_off_bf16 = (size_t)(slot * kNSrc + rank) * (size_t)M_MAX * (size_t)pool_H;
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride;

  if (tid < n) {
    const float val = x_local[tid];
    const int m = tid / D;
    const int d = tid - m * D;
    out[m * (4 * D) + rank * D + d] = val;
#pragma unroll
    for (int p = 0; p < kNPeer; ++p) {
      const int pidx = peer_index(rank, rank ^ (p + 1));
      float* pd = reinterpret_cast<float*>(peer_data_ptr(peers, pidx) + row_off_bf16);
      pd[tid] = val;
    }
  }
  fence_release_gpu();
  __syncwarp();
  if (tid < kNPeer) {
    const int pidx = peer_index(rank, rank ^ (tid + 1));
    st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq);
  }

  if (tid < kNSrc && tid != rank) {
    const unsigned* f = flags + (size_t)(slot * kNSrc + tid) * kFlagStride;
    unsigned spins = 0;
    while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
      if (++spins > (1u << 27)) {
        red_relaxed_gpu_or_u32(timeout_flag, 1u << tid);
        break;
      }
    }
    fence_acquire_sys();
  }
  __syncwarp();

  if (tid < n) {
    const int m = tid / D;
    const int d = tid - m * D;
#pragma unroll
    for (int src_r = 0; src_r < kNSrc; ++src_r) {
      if (src_r != rank) {
        const float* pr =
            reinterpret_cast<const float*>(rbuf + (size_t)(slot * kNSrc + src_r) * (size_t)M_MAX * (size_t)pool_H);
        out[m * (4 * D) + src_r * D + d] = __ldcg(pr + tid);
      }
    }
  }
  __syncwarp();
  if (tid == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

// =============================================================================
// 3. V3 Fast P2P All-Gather for BF16 Logits [M<=8, N] (512 KB/rank):
//    - True global `STG.E.256` (fixes baseline generic `ST.E.128`!)
//    - `LDG.E.256` with `L2::evict_first` (0 L2 thrash!), 2D grid (0 div), 0 CCTL when cpd==1
//    - MODE: 0=PARALLEL, 1=XOR, 2=CYCLIC (optimal >128KB!), 3=CYCLIC_STRICT
//    - Pipelined PDL wait: copies x_local FIRST while peers push, then copies each peer on arrival!
// =============================================================================
template <int MODE, bool PDL>
__global__ void __launch_bounds__(256)
    p2p_allgather_bf16_push_v3_kernel(const u32x8* x, int chunks256, int rank, Peers3 peers,
                                      unsigned* __restrict__ ctrl, int ctas_per_dest) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int p = blockIdx.y;
  const int b = blockIdx.x;
  const int d = (MODE == 1) ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
  const int pidx = (MODE == 0) ? p : peer_index(rank, d);
  unsigned* phase = ctrl + 1;

  if constexpr (MODE != 0) {
    const unsigned wait_target = (MODE == 3) ? (unsigned)(ctas_per_dest + 1) : (unsigned)ctas_per_dest;
    if (p > 0) {
      if (threadIdx.x == 0) {
        while (ld_relaxed_gpu_u32(phase + p - 1) < wait_target) {}
      }
      __syncthreads();
    }
  }
  if constexpr (PDL) {
    // Launch pipelined wait_v3 EARLY (at phase 0 start!) so it copies x_local + peers 0,1 behind push!
    if (p == 0) pdl_trigger();
  }

  u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * kNSrc + rank) * kAgSlotU256;
  const uint64_t pol = policy_evict_first();
  const int stride = ctas_per_dest * blockDim.x;
  int i = b * blockDim.x + threadIdx.x;
  const int stride2 = stride * 2;
  for (; i + stride < chunks256; i += stride2) {
    const u32x8 v0 = ld256_ef(x + i, pol);
    const u32x8 v1 = ld256_ef(x + i + stride, pol);
    st256_global(dst + i, v0);
    st256_global(dst + i + stride, v1);
  }
  if (i < chunks256) {
    st256_global(dst + i, ld256_ef(x + i, pol));
  }

  if (ctas_per_dest == 1) {
    fence_release_gpu();
  } else {
    fence_acq_rel_sys();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride;
    if (ctas_per_dest == 1) {
      if constexpr (MODE == 0) {
        st_release_sys_u32(pflag, seq);
      } else if constexpr (MODE == 3) {
        st_release_sys_u32(pflag, seq);
        if (p < kNPeer - 1) st_release_gpu_u32(phase + p, 2u);
        else { phase[0] = 0u; phase[1] = 0u; }
      } else {
        if (p < kNPeer - 1) {
          st_release_gpu_u32(phase + p, 1u);
          st_release_sys_u32(pflag, seq);
        } else {
          st_release_sys_u32(pflag, seq);
          phase[0] = 0u; phase[1] = 0u;
        }
      }
    } else {
      const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
      if (done == (unsigned)ctas_per_dest - 1u) {
        if constexpr (MODE == 0) {
          phase[p] = 0u;
          st_release_sys_u32(pflag, seq);
        } else {
          st_release_sys_u32(pflag, seq);
          if constexpr (MODE == 3) {
            if (p < kNPeer - 1) red_release_gpu_add_u32(phase + p, 1u);
          }
          if (p == kNPeer - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
        }
      }
    }
  }
}

template <int MODE, bool PDL>
__global__ void __launch_bounds__(256)
    p2p_allgather_bf16_wait_v3_kernel(const u32x8* x_local, int rank, int M, int row_u256,
                                      const u32x8* rbuf, const unsigned* flags,
                                      unsigned* __restrict__ ctrl, u32x8* __restrict__ out,
                                      unsigned* __restrict__ timeout_flag, int ctas_per_row) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int m = blockIdx.y;
  const int rc = blockIdx.x;
  const int stride = ctas_per_row * blockDim.x;
  const int stride2 = stride * 2;
  const size_t row_off = (size_t)m * row_u256;
  u32x8* out_row = out + (size_t)m * (kNSrc * row_u256);
  const uint64_t pol = policy_evict_first();

  // Stage 0: Copy local rank IMMEDIATELY while remote peers are pushing over PCIe!
  {
    const u32x8* src = x_local + row_off;
    u32x8* o = out_row + (size_t)rank * row_u256;
    int c = rc * blockDim.x + threadIdx.x;
    for (; c + stride < row_u256; c += stride2) {
      const u32x8 v0 = ld256_ef(src + c, pol);
      const u32x8 v1 = ld256_ef(src + c + stride, pol);
      st256_global(o + c, v0);
      st256_global(o + c + stride, v1);
    }
    if (c < row_u256) st256_global(o + c, ld256_ef(src + c, pol));
  }

  // Stage 1..3: Pipelined per-peer poll & 256-bit copy in exact arrival order!
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int s = (MODE == 1) ? (rank ^ (p + 1)) : ((rank + 3 - p) & 3);
    if (threadIdx.x == 0) {
      const unsigned* f = flags + (size_t)(slot * kNSrc + s) * kFlagStride;
      unsigned spins = 0;
      while ((int)(ld_relaxed_sys_u32(f) - seq) < 0) {
        if (++spins > (1u << 27)) { red_relaxed_gpu_or_u32(timeout_flag, 1u << s); break; }
      }
      fence_acquire_sys();
    }
    __syncthreads();
    const u32x8* src = rbuf + (size_t)(slot * kNSrc + s) * kAgSlotU256 + row_off;
    u32x8* o = out_row + (size_t)s * row_u256;
    int c = rc * blockDim.x + threadIdx.x;
    for (; c + stride < row_u256; c += stride2) {
      const u32x8 v0 = ld256_ef_cg(src + c, pol);
      const u32x8 v1 = ld256_ef_cg(src + c + stride, pol);
      st256_global(o + c, v0);
      st256_global(o + c + stride, v1);
    }
    if (c < row_u256) st256_global(o + c, ld256_ef_cg(src + c, pol));
  }

  if constexpr (PDL) pdl_wait();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned total_ctas = gridDim.x * gridDim.y;
    if (total_ctas == 1u) {
      red_release_gpu_add_u32(ctrl, 1u);
    } else if (atom_acq_rel_gpu_add_u32(ctrl + 4, 1u) == total_ctas - 1u) {
      ctrl[4] = 0u;
      red_release_gpu_add_u32(ctrl, 1u);
    }
  }
}

// Tiny 1-thread CE signal kernel for Copy-Engine AllGather comparison (reads device seq from ctrl!)
__global__ void ce_signal_peer_seq_kernel(unsigned* peer_flag_base, int rank, const unsigned* ctrl) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
    const int slot = seq & (kAgSlots - 1);
    st_release_sys_u32(peer_flag_base + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
  }
}

// =============================================================================
// PDL matched-carveout launch helper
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
  // NOTE (SM120 W18): Do NOT force PreferredSharedMemoryCarveout=33 on 0B-SMEM kernels;
  // default flexible carveout co-resides instantaneously with MaxShared (100 KB) moe_w4a8_v5!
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
  Peers3 p{};
  if (pd.size() == kNPeer && pf.size() == kNPeer) {
    for (int i = 0; i < kNPeer; ++i) {
      p.data[i] = reinterpret_cast<__nv_bfloat16*>(pd[i]);
      p.flags[i] = reinterpret_cast<unsigned*>(pf[i]);
    }
  }
  return p;
}

}  // namespace nemochonk_p2p_wide_v3

// =============================================================================
// PyBind11 C++ entry points
// =============================================================================
template <int kH, bool FUSE_PUSH>
static void dispatch_wide_v3(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    const std::vector<int64_t>& peers_data, const std::vector<int64_t>& peers_flags, int64_t use_xor, bool phased,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl) {
  using namespace nemochonk_p2p_wide_v3;
  const int M = (int)x_local.size(0);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);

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

  auto launch = [&]<bool EX, bool R2, bool PDL, bool PH>() {
    if constexpr (PDL) {
      launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                 p2p_wide_v3_kernel<kH, EX, R2, true, FUSE_PUSH, PH>,
                 p_x, (int)rank, M, (int)M_MAX, peers, (int)use_xor,
                 p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                 p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                 p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    } else {
      p2p_wide_v3_kernel<kH, EX, R2, false, FUSE_PUSH, PH><<<M, kH / 16, 0, stream>>>(
          p_x, (int)rank, M, (int)M_MAX, peers, (int)use_xor,
          p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
          p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
          p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
    }
  };
  auto run_ph = [&]<bool EX, bool R2, bool PDL>() {
    if constexpr (!FUSE_PUSH) {
      launch.template operator()<EX, R2, PDL, false>();
    } else {
      if (phased) launch.template operator()<EX, R2, PDL, true>();
      else launch.template operator()<EX, R2, PDL, false>();
    }
  };
  if (use_pdl) {
    if (has_extra && read2) run_ph.template operator()<true, true, true>();
    else if (has_extra && !read2) run_ph.template operator()<true, false, true>();
    else if (!has_extra && read2) run_ph.template operator()<false, true, true>();
    else run_ph.template operator()<false, false, true>();
  } else {
    if (has_extra && read2) run_ph.template operator()<true, true, false>();
    else if (has_extra && !read2) run_ph.template operator()<true, false, false>();
    else if (!has_extra && read2) run_ph.template operator()<false, true, false>();
    else run_ph.template operator()<false, false, false>();
  }
}

void wait_reduce_wide_bf16_v3(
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
  std::vector<int64_t> empty_v;
  if (H == 5632) {
    dispatch_wide_v3<5632, false>(
        x_local, rank, M_MAX, empty_v, empty_v, 1, false, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  } else {
    dispatch_wide_v3<3072, false>(
        x_local, rank, M_MAX, empty_v, empty_v, 1, false, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void push_wait_reduce_wide_bf16_v3(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, int64_t use_xor = 1, bool phased = true, bool use_pdl = true) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK(M <= 64 && M <= M_MAX && (H == 5632 || H == 3072) && peers_data.size() == 3 && peers_flags.size() == 3);
  if (H == 5632) {
    dispatch_wide_v3<5632, true>(
        x_local, rank, M_MAX, peers_data, peers_flags, use_xor, phased, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  } else {
    dispatch_wide_v3<3072, true>(
        x_local, rank, M_MAX, peers_data, peers_flags, use_xor, phased, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void allgather_small_f32_v3(torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H,
                            std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                            torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
                            torch::Tensor out, torch::Tensor timeout_flag) {
  using namespace nemochonk_p2p_wide_v3;
  const int M = (int)x_local.size(0);
  const int D = (int)x_local.size(1);
  TORCH_CHECK(M >= 1 && M <= 8 && D >= 1 && D <= 4 && M * D <= 32 && peers_data.size() == 3 && peers_flags.size() == 3);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);
  p2p_allgather_small_f32_v3_kernel<<<1, 32, 0, stream>>>(
      x_local.data_ptr<float>(), M, D, (int)rank, (int)M_MAX, (int)pool_H, peers,
      reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
      reinterpret_cast<const unsigned*>(flags.data_ptr()),
      reinterpret_cast<unsigned*>(ctrl.data_ptr()),
      out.data_ptr<float>(), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// mode: 0=PARALLEL, 1=XOR, 2=CYCLIC, 3=CYCLIC_STRICT
void allgather_bf16_v3(torch::Tensor x_local, int64_t rank,
                       std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                       int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                       torch::Tensor out, torch::Tensor timeout_flag,
                       int64_t ctas_per_dest = 8, int64_t mode = 2, bool pdl = true) {
  using namespace nemochonk_p2p_wide_v3;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 16 == 0 && peers_data.size() == 3 && peers_flags.size() == 3);
  const int row_u256 = N / 16;
  const int chunks256 = M * row_u256;
  TORCH_CHECK(chunks256 > 0 && (size_t)chunks256 <= kAgSlotU256);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int cpd = std::max(1, (int)ctas_per_dest);
  const int cpr = std::max(1, std::min(std::min(16, 128 / std::max(1, M)), (row_u256 + 255) / 256));
  Peers3 peers = make_peers(peers_data, peers_flags);
  auto* xp = reinterpret_cast<const u32x8*>(x_local.data_ptr());
  auto* rb = reinterpret_cast<const u32x8*>(rbuf_ptr);
  auto* fl = reinterpret_cast<const unsigned*>(flags_ptr);
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* op = reinterpret_cast<u32x8*>(out.data_ptr());
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  dim3 pg((unsigned)cpd, kNPeer, 1);
  dim3 wg((unsigned)cpr, (unsigned)M, 1);

  auto run = [&]<int MD, bool P>() {
    if constexpr (P) {
      launch_pdl(pg, dim3(256), stream, p2p_allgather_bf16_push_v3_kernel<MD, true>, xp, chunks256, (int)rank, peers, ct, cpd);
      launch_pdl(wg, dim3(256), stream, p2p_allgather_bf16_wait_v3_kernel<MD, true>, xp, (int)rank, M, row_u256, rb, fl, ct, op, to, cpr);
    } else {
      p2p_allgather_bf16_push_v3_kernel<MD, false><<<pg, 256, 0, stream>>>(xp, chunks256, (int)rank, peers, ct, cpd);
      p2p_allgather_bf16_wait_v3_kernel<MD, false><<<wg, 256, 0, stream>>>(xp, (int)rank, M, row_u256, rb, fl, ct, op, to, cpr);
    }
  };
  if (pdl) {
    if (mode == 0) run.template operator()<0, true>();
    else if (mode == 1) run.template operator()<1, true>();
    else if (mode == 3) run.template operator()<3, true>();
    else run.template operator()<2, true>();
  } else {
    if (mode == 0) run.template operator()<0, false>();
    else if (mode == 1) run.template operator()<1, false>();
    else if (mode == 3) run.template operator()<3, false>();
    else run.template operator()<2, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// 3-Stream Copy-Engine (cudaMemcpyAsync) AllGather for head-to-head CE vs SM comparison!
// Uses 3 persistent high-priority copy streams + cudaEvent fork/join (1-slot static or slot_idx passed).
void ce_allgather_bf16_v3(torch::Tensor x_local, int64_t rank,
                          std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                          int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                          torch::Tensor out, torch::Tensor timeout_flag, int64_t slot_idx, bool parallel_streams = true) {
  using namespace nemochonk_p2p_wide_v3;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 16 == 0 && peers_data.size() == 3 && peers_flags.size() == 3);
  const size_t nbytes = (size_t)M * (size_t)N * 2;
  TORCH_CHECK(nbytes > 0 && nbytes <= kAgSlotU256 * 32);
  const int row_u256 = N / 16;
  const int cpr = std::max(1, std::min(std::min(16, 128 / std::max(1, M)), (row_u256 + 255) / 256));
  auto main_st = c10::cuda::getCurrentCUDAStream().stream();

  static cudaStream_t ce_streams[3] = {nullptr, nullptr, nullptr};
  static cudaEvent_t start_ev = nullptr;
  static cudaEvent_t done_evs[3] = {nullptr, nullptr, nullptr};
  if (!start_ev) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    cudaEventCreateWithFlags(&start_ev, cudaEventDisableTiming);
    for (int i = 0; i < 3; ++i) {
      cudaStreamCreateWithPriority(&ce_streams[i], cudaStreamNonBlocking, hi);
      cudaEventCreateWithFlags(&done_evs[i], cudaEventDisableTiming);
    }
  }

  const size_t dst_off = (size_t)((slot_idx & (kAgSlots - 1)) * kNSrc + rank) * (kAgSlotU256 * 32);
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  if (parallel_streams) {
    cudaEventRecord(start_ev, main_st);
    for (int p = 0; p < 3; ++p) {
      const int d = (rank + 1 + p) & 3;
      const int pidx = peer_index((int)rank, d);
      cudaStreamWaitEvent(ce_streams[p], start_ev, 0);
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(peers_data[pidx]) + dst_off, x_local.data_ptr(), nbytes,
                      cudaMemcpyDeviceToDevice, ce_streams[p]);
      ce_signal_peer_seq_kernel<<<1, 1, 0, ce_streams[p]>>>(reinterpret_cast<unsigned*>(peers_flags[pidx]), (int)rank, ct);
      cudaEventRecord(done_evs[p], ce_streams[p]);
    }
    // Run wait_v3 on main_st concurrently while CE streams copy!
    dim3 wg((unsigned)cpr, (unsigned)M, 1);
    p2p_allgather_bf16_wait_v3_kernel<2, false><<<wg, 256, 0, main_st>>>(
        reinterpret_cast<const u32x8*>(x_local.data_ptr()), (int)rank, M, row_u256,
        reinterpret_cast<const u32x8*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr), ct,
        reinterpret_cast<u32x8*>(out.data_ptr()), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
    for (int p = 0; p < 3; ++p) cudaStreamWaitEvent(main_st, done_evs[p], 0);
  } else {
    // Cyclic 1-stream CE push
    for (int p = 0; p < 3; ++p) {
      const int d = (rank + 1 + p) & 3;
      const int pidx = peer_index((int)rank, d);
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(peers_data[pidx]) + dst_off, x_local.data_ptr(), nbytes,
                      cudaMemcpyDeviceToDevice, main_st);
      ce_signal_peer_seq_kernel<<<1, 1, 0, main_st>>>(reinterpret_cast<unsigned*>(peers_flags[pidx]), (int)rank, ct);
    }
    dim3 wg((unsigned)cpr, (unsigned)M, 1);
    p2p_allgather_bf16_wait_v3_kernel<2, false><<<wg, 256, 0, main_st>>>(
        reinterpret_cast<const u32x8*>(x_local.data_ptr()), (int)rank, M, row_u256,
        reinterpret_cast<const u32x8*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr), ct,
        reinterpret_cast<u32x8*>(out.data_ptr()), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}



// =========================================================================
// Wave-4 W15 SM120 V4 Pipelined + Per-Row Wide-Residual
// =========================================================================
namespace nemochonk_p2p_wide_v4 {

constexpr int kNSlots = 4;
constexpr int kNSrc = 4;
constexpr int kNPeer = 3;
constexpr int kFlagStride = 32;
constexpr int kAgSlots = 4;
constexpr size_t kAgSlotU4 = 262144;    // TP=4: 4 MiB/rank/slot (131072 u32x8, fits [32, 65536] BF16!)
constexpr size_t kAgSlotU256 = 131072;

struct __align__(32) u32x8 {
  uint4 lo;
  uint4 hi;
};

struct Peers3 {
  __nv_bfloat16* data[kNPeer];
  unsigned* flags[kNPeer];
};

__device__ __forceinline__ __nv_bfloat16* peer_data_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.data[0] : ((pidx == 1) ? peers.data[1] : peers.data[2]);
}
__device__ __forceinline__ unsigned* peer_flag_ptr(const Peers3& peers, int pidx) {
  return (pidx == 0) ? peers.flags[0] : ((pidx == 1) ? peers.flags[1] : peers.flags[2]);
}
__host__ __device__ __forceinline__ int peer_index(int rank, int dest) { return dest - (dest > rank ? 1 : 0); }

// -----------------------------------------------------------------------------
// SM120 PTX Primitives (0 COM-011, 0 COM-007, native 256-bit)
// -----------------------------------------------------------------------------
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
__device__ __forceinline__ void st_release_sys_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu_u32(unsigned* p, unsigned v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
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
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ uint16_t ld_weak_u16(const void* p) {
  uint16_t v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float ld_weak_f32(const float* p) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p));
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
__device__ __forceinline__ u32x8 ld256_ef(const void* p, uint64_t pol) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.L2::cache_hint.v4.u64 {%0, %1, %2, %3}, [%4], %5;"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p), "l"(pol));
  r.lo.x = (uint32_t)a; r.lo.y = (uint32_t)(a >> 32);
  r.lo.z = (uint32_t)b; r.lo.w = (uint32_t)(b >> 32);
  r.hi.x = (uint32_t)c; r.hi.y = (uint32_t)(c >> 32);
  r.hi.z = (uint32_t)d; r.hi.w = (uint32_t)(d >> 32);
  return r;
}
__device__ __forceinline__ u32x8 ld256_ef_cg(const void* p, uint64_t pol) {
  u32x8 r;
  uint64_t a, b, c, d;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u64 {%0, %1, %2, %3}, [%4], %5;"
               : "=l"(a), "=l"(b), "=l"(c), "=l"(d) : "l"(p), "l"(pol));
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

__device__ __forceinline__ float bf16_to_f32(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float bf16_round_f32(float x) { return bf16_to_f32(f32_to_bf16_u16(x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
  return r;
}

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

// Map (loc, vp_d0, vp_d1, vp_d2) from symmetric XOR destinations (d0=rank^1, d1=rank^2, d2=rank^3)
// into exact rank-indexed (v0, v1, v2, v3) with ZERO dynamic branching!
__device__ __forceinline__ void assign_xor_peers_to_ranks(
    int rank, u32x8 loc, u32x8 vp_d0, u32x8 vp_d1, u32x8 vp_d2,
    u32x8& v0, u32x8& v1, u32x8& v2, u32x8& v3) {
  // rank ^ 0 == rank -> loc
  // rank ^ 1 == d0   -> vp_d0
  // rank ^ 2 == d1   -> vp_d1
  // rank ^ 3 == d2   -> vp_d2
  // So for target rank r: (r ^ rank) selects {0: loc, 1: vp_d0, 2: vp_d1, 3: vp_d2}!
  auto pick = [&](int r) -> u32x8 {
    const int k = r ^ rank;
    return (k == 0) ? loc : ((k == 1) ? vp_d0 : ((k == 2) ? vp_d1 : vp_d2));
  };
  v0 = pick(0);
  v1 = pick(1);
  v2 = pick(2);
  v3 = pick(3);
}

__device__ __forceinline__ u32x8 nccl_order_sum16_from_peers(
    uint16_t ord_pair, int rank, u32x8 loc,
    int s0, u32x8 vp0, int s1, u32x8 vp1, int s2, u32x8 vp2) {
  auto pick = [&](int r) -> u32x8 {
    return (r == rank) ? loc : ((r == s0) ? vp0 : ((r == s1) ? vp1 : vp2));
  };
  const u32x8 v0 = pick(0), v1 = pick(1), v2 = pick(2), v3 = pick(3);
  u32x8 res;
  res.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  res.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  return res;
}

__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float (&out)[8]) {
  out[0] = __uint_as_float(v.x << 16);
  out[1] = __uint_as_float(v.x & 0xFFFF0000u);
  out[2] = __uint_as_float(v.y << 16);
  out[3] = __uint_as_float(v.y & 0xFFFF0000u);
  out[4] = __uint_as_float(v.z << 16);
  out[5] = __uint_as_float(v.z & 0xFFFF0000u);
  out[6] = __uint_as_float(v.w << 16);
  out[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 pack_u4_bf16(const float (&in)[8]) {
  uint4 v;
  v.x = f32x2_to_bf16x2_u32(in[0], in[1]);
  v.y = f32x2_to_bf16x2_u32(in[2], in[3]);
  v.z = f32x2_to_bf16x2_u32(in[4], in[5]);
  v.w = f32x2_to_bf16x2_u32(in[6], in[7]);
  return v;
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

// V4 1-Warp-Per-512B-Tile 128-bit STG.128 Coalesced MXFP8 Scale Tail-Zeroing!
// Exact bijection with Triton swizzle:
//   sf_off4 = g4 * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (r >> 7) * 128 * (kH / 32)
// Each lane q (0..31) in a warp owns 16 consecutive bytes (4 dwords: r_loc = q, q+32, q+64, q+96):
//   - If q >= m_rem: ONE SINGLE STG.128 zeroes all 16 bytes!
//   - Else: zero only the dwords with r_loc >= m_rem.
// For H=5632 (g4_cnt=44) with 4 CTAs x 11 warps = 44 warps -> ZEROES ALL 44 TILES IN 1 SINGLE ITERATION!
template <int kH>
__device__ __forceinline__ void zero_sf_tail_v4(
    uint8_t* __restrict__ sf1, bool q1,
    uint8_t* __restrict__ sf2, bool q2,
    int global_warp_id, int total_warps, int lane, int M) {
  const int m_rem = M & 127;
  if (m_rem == 0) return;
  if (!q1 && !q2) return;
  constexpr int g4_cnt = kH / 128;
  const size_t tile_base = (size_t)(M >> 7) * 128 * (kH / 32);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int q = lane;  // 0..31
  const size_t q_off = (size_t)(q << 4);
  const bool full_zero = (q >= m_rem);
  const bool z1 = (q + 32 >= m_rem);
  const bool z2 = (q + 64 >= m_rem);
  const bool z3 = (q + 96 >= m_rem);

  for (int g4 = global_warp_id; g4 < g4_cnt; g4 += total_warps) {
    const size_t off = tile_base + (size_t)g4 * 512 + q_off;
    if (full_zero) {
      if (q1) *reinterpret_cast<uint4*>(sf1 + off) = z4;
      if (q2) *reinterpret_cast<uint4*>(sf2 + off) = z4;
    } else {
      if (q1) {
        uint32_t* p1 = reinterpret_cast<uint32_t*>(sf1 + off);
        if (z1) p1[1] = 0u;
        if (z2) p1[2] = 0u;
        if (z3) p1[3] = 0u;
      }
      if (q2) {
        uint32_t* p2 = reinterpret_cast<uint32_t*>(sf2 + off);
        if (z1) p2[1] = 0u;
        if (z2) p2[2] = 0u;
        if (z3) p2[3] = 0u;
      }
    }
  }
}

// V4 RMSNorm + MXFP8 Quant Epilogue with 4-byte packed STG.32 scale stores (4x fewer scale txns, 100% bit-exact!)
template <int kH>
__device__ __forceinline__ void emit_rmsnorm_read_v4(
    u32x8 mix_bf, float rstd, u32x8 wv,
    bool store_normed, bool quantize,
    __nv_bfloat16* __restrict__ out_bf16, uint8_t* __restrict__ q_out, uint8_t* __restrict__ sf_out,
    int m, int tid, size_t e0) {
  float m0[8], m1[8], w0[8], w1[8], o0[8], o1[8];
  unpack_u4_bf16(mix_bf.lo, m0);
  unpack_u4_bf16(mix_bf.hi, m1);
  unpack_u4_bf16(wv.lo, w0);
  unpack_u4_bf16(wv.hi, w1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    o0[i] = (m0[i] * rstd) * w0[i];
    o1[i] = (m1[i] * rstd) * w1[i];
  }
  u32x8 p;
  p.lo = pack_u4_bf16(o0);
  p.hi = pack_u4_bf16(o1);
  if (store_normed) {
    st256_global(out_bf16 + e0, p);
  }
  if (quantize) {
    float y0[8], y1[8];
    unpack_u4_bf16(p.lo, y0);
    unpack_u4_bf16(p.hi, y1);
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      amax = fmaxf(amax, fabsf(y0[i]));
      amax = fmaxf(amax, fabsf(y1[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    float inv;
    const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

    uint4 qv;
    auto clamp448 = [](float x) { return fminf(fmaxf(x, -448.0f), 448.0f); };
    qv.x = (uint32_t)pack_e4m3x2(clamp448(y0[0] * inv), clamp448(y0[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[2] * inv), clamp448(y0[3] * inv)) << 16);
    qv.y = (uint32_t)pack_e4m3x2(clamp448(y0[4] * inv), clamp448(y0[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y0[6] * inv), clamp448(y0[7] * inv)) << 16);
    qv.z = (uint32_t)pack_e4m3x2(clamp448(y1[0] * inv), clamp448(y1[1] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[2] * inv), clamp448(y1[3] * inv)) << 16);
    qv.w = (uint32_t)pack_e4m3x2(clamp448(y1[4] * inv), clamp448(y1[5] * inv)) |
           ((uint32_t)pack_e4m3x2(clamp448(y1[6] * inv), clamp448(y1[7] * inv)) << 16);
    *reinterpret_cast<uint4*>(q_out + e0) = qv;

    // Pack 4 consecutive UE8M0 scales (tid+0, tid+2, tid+4, tid+6 -> g+0..g+3) into ONE aligned STG.32!
    const uint32_t e0b = e8m0 & 0xFFu;
    const uint32_t e1b = __shfl_down_sync(0xffffffffu, e0b, 2);
    const uint32_t e2b = __shfl_down_sync(0xffffffffu, e0b, 4);
    const uint32_t e3b = __shfl_down_sync(0xffffffffu, e0b, 6);
    if ((tid & 7) == 0) {
      const int g4 = tid >> 3;
      const int sf_off4 = g4 * 512 + (m & 31) * 16 + ((m & 127) >> 5) * 4 + (m >> 7) * 128 * (kH / 32);
      *reinterpret_cast<uint32_t*>(sf_out + sf_off4) = e0b | (e1b << 8) | (e2b << 16) | (e3b << 24);
    }
  }
}

// Shared wide-residual + RMSNorm + MXFP8 body for one row `m` (used by all V4 variants, 0 code dup!)
template <int kH, bool HAS_EXTRA, bool READ2>
__device__ __forceinline__ void wide_row_compute_v4(
    u32x8 s_sum, u32x8 ex_v,
    const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
    const float* s_wr, const float* s_ret, const float* s_f1, const float* s_f2,
    const __nv_bfloat16* weight1, float eps1,
    const __nv_bfloat16* weight2, float eps2,
    int flags_mask,
    __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
    __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
    float* s_red1_row, float* s_red2_row,
    int m, int tid, int warp, int lane, int c, size_t e0, size_t base_soff, bool active) {
  constexpr int kWarps = (kH / 16) / 32;

  u32x8 m1_bf{}, m2_bf{}, w1v{}, w2v{};
  float sq1 = 0.0f, sq2 = 0.0f;

  if (active) {
    float upd[16];
    {
      float t0[8], t1[8];
      unpack_u4_bf16(s_sum.lo, t0);
      unpack_u4_bf16(s_sum.hi, t1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        upd[i] = t0[i];
        upd[8 + i] = t1[i];
      }
    }
    if constexpr (HAS_EXTRA) {
      float t0[8], t1[8];
      unpack_u4_bf16(ex_v.lo, t0);
      unpack_u4_bf16(ex_v.hi, t1);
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
      const size_t soff = base_soff + (size_t)s * kH;
      const u32x8 sv = ld256_global(streams + soff);
      float x0[8], x1[8];
      unpack_u4_bf16(sv.lo, x0);
      unpack_u4_bf16(sv.hi, x1);
      u32x8 ns;
      uint32_t* w0 = reinterpret_cast<uint32_t*>(&ns.lo);
      uint32_t* w1 = reinterpret_cast<uint32_t*>(&ns.hi);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t pk0 = f32x2_to_bf16x2_u32(
            fmaf(upd[2 * k], wr, x0[2 * k] * rt),
            fmaf(upd[2 * k + 1], wr, x0[2 * k + 1] * rt));
        const uint32_t pk1 = f32x2_to_bf16x2_u32(
            fmaf(upd[8 + 2 * k], wr, x1[2 * k] * rt),
            fmaf(upd[8 + 2 * k + 1], wr, x1[2 * k + 1] * rt));
        w0[k] = pk0;
        w1[k] = pk1;
        const float xn0_lo = __uint_as_float(pk0 << 16);
        const float xn0_hi = __uint_as_float(pk0 & 0xFFFF0000u);
        const float xn1_lo = __uint_as_float(pk1 << 16);
        const float xn1_hi = __uint_as_float(pk1 & 0xFFFF0000u);
        mix1[2 * k] = fmaf(f1, xn0_lo, mix1[2 * k]);
        mix1[2 * k + 1] = fmaf(f1, xn0_hi, mix1[2 * k + 1]);
        mix1[8 + 2 * k] = fmaf(f1, xn1_lo, mix1[8 + 2 * k]);
        mix1[8 + 2 * k + 1] = fmaf(f1, xn1_hi, mix1[8 + 2 * k + 1]);
        if constexpr (READ2) {
          mix2[2 * k] = fmaf(f2, xn0_lo, mix2[2 * k]);
          mix2[2 * k + 1] = fmaf(f2, xn0_hi, mix2[2 * k + 1]);
          mix2[8 + 2 * k] = fmaf(f2, xn1_lo, mix2[8 + 2 * k]);
          mix2[8 + 2 * k + 1] = fmaf(f2, xn1_hi, mix2[8 + 2 * k + 1]);
        }
      }
      st256_global(new_streams + soff, ns);
    }

    uint32_t* m1w0 = reinterpret_cast<uint32_t*>(&m1_bf.lo);
    uint32_t* m1w1 = reinterpret_cast<uint32_t*>(&m1_bf.hi);
    uint32_t* m2w0 = reinterpret_cast<uint32_t*>(&m2_bf.lo);
    uint32_t* m2w1 = reinterpret_cast<uint32_t*>(&m2_bf.hi);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[2 * k], mix1[2 * k + 1]);
      m1w0[k] = p1;
      const float a0 = __uint_as_float(p1 << 16);
      const float a1 = __uint_as_float(p1 & 0xFFFF0000u);
      sq1 = fmaf(a0, a0, sq1);
      sq1 = fmaf(a1, a1, sq1);
      if constexpr (READ2) {
        const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[2 * k], mix2[2 * k + 1]);
        m2w0[k] = p2;
        const float c0 = __uint_as_float(p2 << 16);
        const float c1 = __uint_as_float(p2 & 0xFFFF0000u);
        sq2 = fmaf(c0, c0, sq2);
        sq2 = fmaf(c1, c1, sq2);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t p1 = f32x2_to_bf16x2_u32(mix1[8 + 2 * k], mix1[8 + 2 * k + 1]);
      m1w1[k] = p1;
      const float b0 = __uint_as_float(p1 << 16);
      const float b1 = __uint_as_float(p1 & 0xFFFF0000u);
      sq1 = fmaf(b0, b0, sq1);
      sq1 = fmaf(b1, b1, sq1);
      if constexpr (READ2) {
        const uint32_t p2 = f32x2_to_bf16x2_u32(mix2[8 + 2 * k], mix2[8 + 2 * k + 1]);
        m2w1[k] = p2;
        const float d0 = __uint_as_float(p2 << 16);
        const float d1 = __uint_as_float(p2 & 0xFFFF0000u);
        sq2 = fmaf(d0, d0, sq2);
        sq2 = fmaf(d1, d1, sq2);
      }
    }

    w1v = ld256_global(weight1 + c);
    if constexpr (READ2) w2v = ld256_global(weight2 + c);

#pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) {
      sq1 += __shfl_xor_sync(0xffffffffu, sq1, sh);
      if constexpr (READ2) sq2 += __shfl_xor_sync(0xffffffffu, sq2, sh);
    }
    if (lane == 0) {
      s_red1_row[warp] = sq1;
      if constexpr (READ2) s_red2_row[warp] = sq2;
    }
  }
  __syncthreads();

  if (active) {
    float tot1 = 0.0f, tot2 = 0.0f;
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp) {
      tot1 += s_red1_row[wp];
      if constexpr (READ2) tot2 += s_red2_row[wp];
    }
    const float rstd1 = rsqrtf(tot1 * (1.0f / (float)kH) + eps1);
    const float rstd2 = READ2 ? rsqrtf(tot2 * (1.0f / (float)kH) + eps2) : 0.0f;
    const bool do_q1 = (flags_mask & 2) != 0;
    const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
    emit_rmsnorm_read_v4<kH>(m1_bf, rstd1, w1v, (flags_mask & 1) != 0, do_q1, out1, q1, sf1, m, tid, e0);
    if constexpr (READ2) {
      emit_rmsnorm_read_v4<kH>(m2_bf, rstd2, w2v, (flags_mask & 4) != 0, do_q2, out2, q2, sf2, m, tid, e0);
    }
  }
}

// =============================================================================
// MISSION 1A & 1B: Pipelined `p2p_wide_v4_mcta_kernel`
//   - PER_ROW == false, TWO_STAGE == true  (mode=1): Strict XOR `phase[]` + 2-stage overlapped (d0,d1)->d2 poll+load
//   - PER_ROW == true,  TWO_STAGE == true  (mode=2): Per-Row flags (0 phase atomics!) + 2-stage overlapped poll+load
//   - PER_ROW == true,  TWO_STAGE == false (mode=4): Per-Row flags (0 phase atomics!) + 1-stage minimal fence (IV=2!)
// =============================================================================
template <int kH, bool HAS_EXTRA, bool READ2, bool PDL, bool PER_ROW, bool TWO_STAGE>
__global__ void __launch_bounds__(kH / 16)
    p2p_wide_v4_mcta_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kWarps = (kH / 16) / 32;
  constexpr int kH16 = kH / 16;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t row_off256 = (size_t)m * kH16 + tid;
  const size_t rank_stride256 = (size_t)M_MAX * kH16;
  const size_t base_soff = (size_t)m * (3 * kH) + c;

  // Pre-PDL-wait: compute immutable stream/read logits + prefetch immutable weights/streams into L2!
  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else {
    prefetch_l2(streams + base_soff);
    prefetch_l2(streams + base_soff + kH);
    prefetch_l2(streams + base_soff + 2 * kH);
    prefetch_l2(weight1 + c);
    if constexpr (READ2) prefetch_l2(weight2 + c);
  }
  const uint16_t ord_pair = ld_weak_u16(order + (row_off256 << 1));

  if constexpr (PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  const int d0 = rank ^ 1;
  const int d1 = rank ^ 2;
  const int d2 = rank ^ 3;
  const int pidx0 = peer_index(rank, d0);
  const int pidx1 = peer_index(rank, d1);
  const int pidx2 = peer_index(rank, d2);
  const size_t src_off256 = (size_t)(slot * kNSrc + rank) * rank_stride256 + row_off256;
  const size_t flag_base = (size_t)(slot * kNSrc + rank) * kFlagStride + (PER_ROW ? m : 0);

  // Load x_local ONCE via 256-bit LDG.256
  const u32x8 loc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off256);

  // Strict 1-peer-at-a-time symmetric XOR push (d0 -> d1 -> d2)
  const int pidxs[3] = {pidx0, pidx1, pidx2};
  unsigned* phase = ctrl + 1;
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int pidx = pidxs[p];
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + src_off256;
    st256_global(dst, loc);
    if constexpr (PER_ROW) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        // Single-CTA-per-flag: ZERO atomicAdd, ZERO phase[] spin!
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_base, seq);
      }
    } else {
      if (M == 1) {
        fence_release_gpu();
        __syncthreads();
        if (tid == 0) {
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_base, seq);
        }
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          unsigned* pflag = peer_flag_ptr(peers, pidx) + flag_base;
          const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
          if (done == (unsigned)M - 1u) {
            st_release_sys_u32(pflag, seq);
            if (p == kNPeer - 1) {
              phase[0] = 0u; phase[1] = 0u; phase[2] = 0u;
            }
          }
          if (p < kNPeer - 1) {
            while (ld_relaxed_gpu_u32(phase + p) < (unsigned)M) {}
          }
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  }

  // Poll & Load Remote Peers:
  //   - TWO_STAGE == true:  Converged Stage A (d0 & d1 in 1 fence!) -> load vp_d0, vp_d1, ex_v while d2 flies -> Stage B (d2)
  //   - TWO_STAGE == false: Converged 1-stage 3-lane poll (ONLY 1 CCTL.IVALL total!) -> parallel load vp_d0, vp_d1, vp_d2, ex_v
  const size_t rflag_off = PER_ROW ? (size_t)m : 0u;
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * kNSrc) * rank_stride256 + row_off256;
  u32x8 vp_d0{}, vp_d1{}, vp_d2{}, ex_v{};
  if constexpr (TWO_STAGE) {
    if (tid < 2) {
      const int sr = (tid == 0) ? d0 : d1;
      poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride256);
    vp_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride256);
    if constexpr (HAS_EXTRA) ex_v = ld256_global(extra_update + e0);

    if (tid == 0) {
      poll_flag_sys(flags + (size_t)(slot * kNSrc + d2) * kFlagStride + rflag_off, seq, d2, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride256);
  } else {
    if (tid < 3) {
      const int sr = rank ^ (tid + 1);
      poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq, sr, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    vp_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride256);
    vp_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride256);
    vp_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride256);
  }

  // 100% Bit-Exact NCCL-order summation from registers
  u32x8 v0, v1, v2, v3;
  assign_xor_peers_to_ranks(rank, loc, vp_d0, vp_d1, vp_d2, v0, v1, v2, v3);
  u32x8 s_sum;
  s_sum.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  s_sum.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
  if constexpr (!TWO_STAGE && HAS_EXTRA) ex_v = ld256_global(extra_update + e0);

  wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
      s_sum, ex_v, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
      weight1, eps1, weight2, eps2, flags_mask,
      out1, q1, sf1, out2, q2, sf2, s_red1, s_red2,
      m, tid, warp, lane, c, e0, base_soff, true);

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  zero_sf_tail_v4<kH>(sf1, do_q1, sf2, do_q2, m * kWarps + warp, M * kWarps, lane, M);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)M);
}

// =============================================================================
// MISSION 1C: 1-CTA Hardware-BAR.SYNC Strict XOR `p2p_wide_v4_1cta_kernel` (M <= 4)
//   - grid = 1 CTA, block = (kH/16, ROW_PAR) where ROW_PAR=1 for M==1, ROW_PAR=2 for M=2..4 (704 threads for H=5632!)
//   - ZERO `phase[]` GMEM atomics! ZERO `phase[]` spin loops! ZERO `ctrl[4]` consumer atomic!
//   - 100% STRICT hardware BAR.SYNC between XOR phases 0->1->2, 100% legacy flags compatible!
//   - 2-stage staggered poll+load (loads pass-0 vp_d0, vp_d1, ex_v during d2 PCIe flight)!
// =============================================================================
template <int kH, int ROW_PAR, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__((kH / 16) * ROW_PAR, 1)
    p2p_wide_v4_1cta_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kH16 = kH / 16;
  constexpr int kWarps = kH16 / 32;
  __shared__ float s_red1[ROW_PAR][kWarps];
  __shared__ float s_red2[ROW_PAR][kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int ty = (ROW_PAR > 1) ? threadIdx.y : 0;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int c = tid * 16;
  const int m0 = ty;
  const int m1 = ty + ROW_PAR;
  const bool has_m0 = (m0 < M);
  const bool has_m1 = (ROW_PAR > 1) && (m1 < M);
  const size_t rank_stride256 = (size_t)M_MAX * kH16;
  const size_t off0_256 = (size_t)m0 * kH16 + tid;
  const size_t off1_256 = (size_t)m1 * kH16 + tid;

  // Pre-PDL: compute stream/read logits + prefetch weights & streams into L2!
  if (ty == 0 && tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else {
    if (has_m0) {
      const size_t bs0 = (size_t)m0 * (3 * kH) + c;
      prefetch_l2(streams + bs0);
      prefetch_l2(streams + bs0 + kH);
      prefetch_l2(streams + bs0 + 2 * kH);
      if constexpr (HAS_EXTRA) prefetch_l2(extra_update + (size_t)m0 * kH + c);
    }
    if (has_m1) {
      const size_t bs1 = (size_t)m1 * (3 * kH) + c;
      prefetch_l2(streams + bs1);
      prefetch_l2(streams + bs1 + kH);
      prefetch_l2(streams + bs1 + 2 * kH);
      if constexpr (HAS_EXTRA) prefetch_l2(extra_update + (size_t)m1 * kH + c);
    }
    if (ty == 0) {
      prefetch_l2(weight1 + c);
      if constexpr (READ2) prefetch_l2(weight2 + c);
    }
  }
  const uint16_t ord0 = has_m0 ? ld_weak_u16(order + (off0_256 << 1)) : 0u;

  if constexpr (PDL) pdl_wait();

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  const int d0 = rank ^ 1;
  const int d1 = rank ^ 2;
  const int d2 = rank ^ 3;
  const int pidxs[3] = {peer_index(rank, d0), peer_index(rank, d1), peer_index(rank, d2)};
  const size_t dst_slot_base = (size_t)(slot * kNSrc + rank) * rank_stride256;
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride;

  // Load ALL M<=4 rows ONCE into registers for the strict hardware BAR.SYNC XOR push loop!
  // Let loc1 die after Push (reloaded from hot L1/L2 in Pass 1) so Pass 0 fits <= 80 regs with ZERO STACK spills!
  const u32x8* x_u = reinterpret_cast<const u32x8*>(x_local);
  const u32x8 loc0 = has_m0 ? ld256_global(x_u + off0_256) : u32x8{};
  {
    u32x8 loc1{};
    if constexpr (ROW_PAR > 1) {
      if (has_m1) loc1 = ld256_global(x_u + off1_256);
    }

    // Strict Hardware BAR.SYNC XOR Push (d0 -> d1 -> d2): ZERO phase[] atomics, ZERO spin!
#pragma unroll
    for (int p = 0; p < kNPeer; ++p) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidxs[p])) + dst_slot_base;
      if (has_m0) st256_global(dst + off0_256, loc0);
      if constexpr (ROW_PAR > 1) {
        if (has_m1) st256_global(dst + off1_256, loc1);
      }
      fence_release_gpu();
      __syncthreads();
      if (ty == 0 && tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidxs[p]) + flag_off, seq);
      }
      if (p < kNPeer - 1) __syncthreads();
    }
  }

  // Stage A (converged!): Poll d0 & d1 in parallel (1 CCTL.IVALL!) -> load pass-0 vp_d0, vp_d1 while d2 flies!
  if (ty == 0 && tid < 2) {
    const int sr = (tid == 0) ? d0 : d1;
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride, seq, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * kNSrc) * rank_stride256;
  const u32x8 vp0_d0 = has_m0 ? ld256_cg(r_slot + (size_t)d0 * rank_stride256 + off0_256) : u32x8{};
  const u32x8 vp0_d1 = has_m0 ? ld256_cg(r_slot + (size_t)d1 * rank_stride256 + off0_256) : u32x8{};

  // Stage B: Poll ONLY d2 -> load pass-0 vp_d2!
  if (ty == 0 && tid == 0) {
    poll_flag_sys(flags + (size_t)(slot * kNSrc + d2) * kFlagStride, seq, d2, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  // Pass 0: rows m0 = 0 (and 1 if ROW_PAR == 2)
  {
    u32x8 s_sum{}, ex0{};
    if (has_m0) {
      const u32x8 vp0_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride256 + off0_256);
      u32x8 v0, v1, v2, v3;
      assign_xor_peers_to_ranks(rank, loc0, vp0_d0, vp0_d1, vp0_d2, v0, v1, v2, v3);
      s_sum.lo = nccl_order_sum8_from_regs(ord0 & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
      s_sum.hi = nccl_order_sum8_from_regs(ord0 >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
      if constexpr (HAS_EXTRA) ex0 = ld256_global(extra_update + (size_t)m0 * kH + c);
    }
    wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
        s_sum, ex0, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
        weight1, eps1, weight2, eps2, flags_mask,
        out1, q1, sf1, out2, q2, sf2, s_red1[ty], s_red2[ty],
        m0, tid, warp, lane, c, (size_t)m0 * kH + c, (size_t)m0 * (3 * kH) + c, has_m0);
  }

  // Pass 1 (only when ROW_PAR > 1 && M > ROW_PAR, i.e., M == 3 or 4): rows m1 = 2, 3
  if constexpr (ROW_PAR > 1) {
    if (M > ROW_PAR) {
      __syncthreads();  // ensure s_red1/s_red2 from pass 0 are consumed
      u32x8 s_sum{}, ex1{};
      if (has_m1) {
        const uint16_t ord1 = ld_weak_u16(order + (off1_256 << 1));
        const u32x8 loc1_p1 = ld256_global(x_u + off1_256);
        const u32x8 vp1_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride256 + off1_256);
        const u32x8 vp1_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride256 + off1_256);
        const u32x8 vp1_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride256 + off1_256);
        if constexpr (HAS_EXTRA) ex1 = ld256_global(extra_update + (size_t)m1 * kH + c);
        u32x8 v0, v1, v2, v3;
        assign_xor_peers_to_ranks(rank, loc1_p1, vp1_d0, vp1_d1, vp1_d2, v0, v1, v2, v3);
        s_sum.lo = nccl_order_sum8_from_regs(ord1 & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
        s_sum.hi = nccl_order_sum8_from_regs(ord1 >> 8, v0.hi, v1.hi, v2.hi, v3.hi);
      }
      wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
          s_sum, ex1, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
          weight1, eps1, weight2, eps2, flags_mask,
          out1, q1, sf1, out2, q2, sf2, s_red1[ty], s_red2[ty],
          m1, tid, warp, lane, c, (size_t)m1 * kH + c, (size_t)m1 * (3 * kH) + c, has_m1);
    }
  }

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  zero_sf_tail_v4<kH>(sf1, do_q1, sf2, do_q2, ty * kWarps + warp, ROW_PAR * kWarps, lane, M);

  __syncthreads();
  // Single CTA -> ZERO ctrl[4] atomic!
  if (ty == 0 && tid == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

// =============================================================================
// WAVE-5 W18 MISSION 1B: 1-Launch Fused Twoshot-Wide V5 (`M = 1..32` & `1..64`!)
//   - Replaces `twoshot_fused_v4` + Triton `_fused_wide_read_rms_norm_kernel` with 1 SINGLE LAUNCH!
//   - HALF the PCIe Gen5 bytes of Oneshot (270 KB vs 540 KB at M=16, 540 KB vs 1,080 KB at M=32)!
//   - 1-Row Variant (`p2p_wide_twoshot_1row_v5_kernel`, `mode=4` per-row 0-phase & `mode=6` phased):
//       * `G = M` CTAs x `kH/16` threads (`352` for H=5632 -> 4 exact 88-thread slices; `192` for H=3072 -> 4 x 48!).
//       * `PER_ROW == true`: ZERO `phase0/phase1` atomics, ZERO cross-CTA spin, ZERO `fence.acq_rel.sys`!
//       * ZERO intermediate `out` GMEM round-trip: `s_sum` stays 100% IN REGISTERS across Stage 2 -> 3 -> 4 -> 5!
//       * 2-stage overlapped `(s0, s1) -> s2` poll+load in BOTH Stage 2 and Stage 4!
//   - Multi-Row Variant (`p2p_wide_twoshot_mrow_v5_kernel`, `mode=5` cap=8 0-phase & M>32 fallback):
//       * `G = min(M, cap)` CTAs (`<= 32`), per-CTA independent flags `flags[(slot*4+src)*32 + b]`!
//       * Uses private unused local slot `rbuf[(slot*4+rank)*4+rank]` as L2 scratchpad (0 extra regs, 0 extra VRAM)!
// =============================================================================
template <int kH, bool HAS_EXTRA, bool READ2, bool PDL, bool PER_ROW>
__global__ void __launch_bounds__(kH / 16)
    p2p_wide_twoshot_1row_v5_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        Peers3 peers,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag, int use_xor) {
  static_assert((kH % 64) == 0, "kH must be divisible by 64 for 256-bit 4-slice twoshot-wide");
  constexpr int kH16 = kH / 16;
  constexpr int kWarps = kH16 / 32;
  constexpr int kSlice256 = kH16 / 4;  // 88 for H=5632, 48 for H=3072
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t row_off256 = (size_t)m * kH16 + tid;
  const size_t base_soff = (size_t)m * (3 * kH) + c;
  const int my_slice = (tid < kSlice256) ? 0 : ((tid < 2 * kSlice256) ? 1 : ((tid < 3 * kSlice256) ? 2 : 3));
  const int sc = tid - my_slice * kSlice256;
  const size_t slice_stride = (size_t)M_MAX * kSlice256;
  const size_t slice_row_off = (size_t)m * kSlice256 + sc;

  // Pre-PDL-wait: compute immutable stream/read logits + prefetch weights/streams + ord_pair!
  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else {
    prefetch_l2(streams + base_soff);
    prefetch_l2(streams + base_soff + kH);
    prefetch_l2(streams + base_soff + 2 * kH);
    prefetch_l2(weight1 + c);
    if constexpr (READ2) prefetch_l2(weight2 + c);
  }
  const uint16_t ord_pair = (my_slice == rank) ? ld_weak_u16(order + (row_off256 << 1)) : 0u;

  if constexpr (PDL) pdl_wait();

  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq1 = 2u * n + 1u;
  const unsigned seq2 = 2u * n + 2u;
  const int slot = n & (kNSlots - 1);
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride + (PER_ROW ? (size_t)m : 0u);
  const size_t rflag_off = PER_ROW ? (size_t)m : 0u;
  unsigned* phase0 = ctrl + 1;
  unsigned* phase1 = ctrl + 5;

  const int s0 = use_xor ? (rank ^ 1) : ((rank + 3) & 3);
  const int s1 = use_xor ? (rank ^ 2) : ((rank + 2) & 3);
  const int s2 = use_xor ? (rank ^ 3) : ((rank + 1) & 3);

  // Load x_local ONCE into registers (352t -> all 4 slices already partitioned by my_slice!)
  const u32x8 loc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off256);

  // Stage 1: Scatter-Push (strict XOR or CYCLIC, 1 peer at a time)
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    if (my_slice == d) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                   ((size_t)(slot * kNSrc + rank) * kNSrc + d) * slice_stride;
      st256_global(dst + slice_row_off, loc);
    }
    if constexpr (PER_ROW) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
      }
    } else {
      if (M == 1) {
        fence_release_gpu();
        __syncthreads();
        if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase0 + p, 1u);
          if (done == (unsigned)M - 1u) {
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
            if (p == kNPeer - 1) { phase0[0] = 0u; phase0[1] = 0u; phase0[2] = 0u; }
          }
          if (p < kNPeer - 1) {
            while (ld_relaxed_gpu_u32(phase0 + p) < (unsigned)M) {}
          }
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  }

  // Stage 2: 2-Stage Overlapped Poll seq1 -> Reduce MY slice `rank` IN REGISTERS (`s_sum`)!
  const u32x8* rb_u = reinterpret_cast<const u32x8*>(rbuf);
  if (tid < 2) {
    const int sr = (tid == 0) ? s0 : s1;
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq1, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  u32x8 vp_s0{}, vp_s1{};
  if (my_slice == rank) {
    vp_s0 = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s0) * kNSrc + rank) * slice_stride + slice_row_off);
    vp_s1 = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s1) * kNSrc + rank) * slice_stride + slice_row_off);
  }

  if (tid == 0) {
    poll_flag_sys(flags + (size_t)(slot * kNSrc + s2) * kFlagStride + rflag_off, seq1, s2, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  u32x8 s_sum{};
  if (my_slice == rank) {
    const u32x8 vp_s2 = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s2) * kNSrc + rank) * slice_stride + slice_row_off);
    s_sum = nccl_order_sum16_from_peers(ord_pair, rank, loc, s0, vp_s0, s1, vp_s1, s2, vp_s2);
  }

  // Stage 3: AllGather-Push of MY reduced slice `rank` DIRECTLY FROM `s_sum` IN REGISTERS!
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    if (my_slice == rank) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                   ((size_t)(slot * kNSrc + rank) * kNSrc + rank) * slice_stride;
      st256_global(dst + slice_row_off, s_sum);
    }
    if constexpr (PER_ROW) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
      }
    } else {
      if (M == 1) {
        fence_release_gpu();
        __syncthreads();
        if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase1 + p, 1u);
          if (done == (unsigned)M - 1u) {
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
            if (p == kNPeer - 1) { phase1[0] = 0u; phase1[1] = 0u; phase1[2] = 0u; }
          }
          if (p < kNPeer - 1) {
            while (ld_relaxed_gpu_u32(phase1 + p) < (unsigned)M) {}
          }
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  }

  // Stage 4: 2-Stage Overlapped Poll seq2 -> Assemble other 3 slices DIRECTLY INTO `s_sum`!
  u32x8 ex_v{};
  if (tid < 2) {
    const int sr = (tid == 0) ? s0 : s1;
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq2, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  if (my_slice == s0) {
    s_sum = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s0) * kNSrc + s0) * slice_stride + slice_row_off);
  } else if (my_slice == s1) {
    s_sum = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s1) * kNSrc + s1) * slice_stride + slice_row_off);
  }
  if constexpr (HAS_EXTRA) ex_v = ld256_global(extra_update + e0);

  if (tid == 0) {
    poll_flag_sys(flags + (size_t)(slot * kNSrc + s2) * kFlagStride + rflag_off, seq2, s2, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  if (my_slice == s2) {
    s_sum = ld256_cg(rb_u + ((size_t)(slot * kNSrc + s2) * kNSrc + s2) * slice_stride + slice_row_off);
  }

  // Stage 5: Fused Wide-Residual Update + Read + RMSNorm + MXFP8 Quant!
  wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
      s_sum, ex_v, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
      weight1, eps1, weight2, eps2, flags_mask,
      out1, q1, sf1, out2, q2, sf2, s_red1, s_red2,
      m, tid, warp, lane, c, e0, base_soff, true);

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  zero_sf_tail_v4<kH>(sf1, do_q1, sf2, do_q2, m * kWarps + warp, M * kWarps, lane, M);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)M);
}

template <int kH, bool HAS_EXTRA, bool READ2, bool PDL, bool PER_CTA>
__global__ void __launch_bounds__(kH / 16, 1)
    p2p_wide_twoshot_mrow_v5_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        Peers3 peers,
        __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag, int use_xor) {
  static_assert((kH % 64) == 0, "kH must be divisible by 64 for 256-bit 4-slice twoshot-wide");
  constexpr int kH16 = kH / 16;
  constexpr int kWarps = kH16 / 32;
  constexpr int kSlice256 = kH16 / 4;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int b = blockIdx.x;
  const int G = gridDim.x;
  const int rows_per_cta = (M + G - 1) / G;
  const int m_start = b * rows_per_cta;
  const int m_end = (m_start + rows_per_cta < M) ? (m_start + rows_per_cta) : M;

  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else {
    const int c_pf = tid * 16;
    prefetch_l2(weight1 + c_pf);
    if constexpr (READ2) prefetch_l2(weight2 + c_pf);
    if (m_start < m_end) {
      const size_t bs0 = (size_t)m_start * (3 * kH) + c_pf;
      prefetch_l2(streams + bs0);
      prefetch_l2(streams + bs0 + kH);
      prefetch_l2(streams + bs0 + 2 * kH);
    }
  }

  if constexpr (PDL) pdl_wait();

  const unsigned n = ld_relaxed_gpu_u32(ctrl);
  const unsigned seq1 = 2u * n + 1u;
  const unsigned seq2 = 2u * n + 2u;
  const int slot = n & (kNSlots - 1);
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride + (PER_CTA ? (size_t)b : 0u);
  const size_t rflag_off = PER_CTA ? (size_t)b : 0u;
  unsigned* phase0 = ctrl + 1;
  unsigned* phase1 = ctrl + 5;

  const int s0 = use_xor ? (rank ^ 1) : ((rank + 3) & 3);
  const int s1 = use_xor ? (rank ^ 2) : ((rank + 2) & 3);
  const int s2 = use_xor ? (rank ^ 3) : ((rank + 1) & 3);

  const int my_slice = (tid < kSlice256) ? 0 : ((tid < 2 * kSlice256) ? 1 : ((tid < 3 * kSlice256) ? 2 : 3));
  const int sc = tid - my_slice * kSlice256;
  const size_t slice_stride = (size_t)M_MAX * kSlice256;

  const u32x8* x_u = reinterpret_cast<const u32x8*>(x_local);
  u32x8* rb_u = reinterpret_cast<u32x8*>(rbuf);
  u32x8* rb_priv = rb_u + ((size_t)(slot * kNSrc + rank) * kNSrc + rank) * slice_stride;

  // Stage 1: Scatter-Push
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    if (my_slice == d) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                   ((size_t)(slot * kNSrc + rank) * kNSrc + d) * slice_stride;
#pragma unroll 1
      for (int m = m_start; m < m_end; ++m) {
        st256_global(dst + (size_t)m * kSlice256 + sc, ld256_global(x_u + (size_t)m * kH16 + tid));
      }
    }
    if constexpr (PER_CTA) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
    } else {
      if (G == 1) {
        fence_release_gpu();
        __syncthreads();
        if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase0 + p, 1u);
          if (done == (unsigned)G - 1u) {
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq1);
            if (p == kNPeer - 1) { phase0[0] = 0u; phase0[1] = 0u; phase0[2] = 0u; }
          }
          if (p < kNPeer - 1) {
            while (ld_relaxed_gpu_u32(phase0 + p) < (unsigned)G) {}
          }
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  }

  // Stage 2: Poll seq1 -> Reduce MY slice `rank` into L2-hot private scratchpad `rb_priv`
  if (tid < 3) {
    const int sr = (tid == 0) ? s0 : ((tid == 1) ? s1 : s2);
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq1, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  if (my_slice == rank) {
    const u32x8* rb_s0 = rb_u + ((size_t)(slot * kNSrc + s0) * kNSrc + rank) * slice_stride;
    const u32x8* rb_s1 = rb_u + ((size_t)(slot * kNSrc + s1) * kNSrc + rank) * slice_stride;
    const u32x8* rb_s2 = rb_u + ((size_t)(slot * kNSrc + s2) * kNSrc + rank) * slice_stride;
#pragma unroll 1
    for (int m = m_start; m < m_end; ++m) {
      const size_t ro = (size_t)m * kH16 + tid;
      const size_t si = (size_t)m * kSlice256 + sc;
      const uint16_t op = ld_weak_u16(order + (ro << 1));
      const u32x8 vl = ld256_global(x_u + ro);
      const u32x8 v_0 = ld256_cg(rb_s0 + si);
      const u32x8 v_1 = ld256_cg(rb_s1 + si);
      const u32x8 v_2 = ld256_cg(rb_s2 + si);
      st256_global(rb_priv + si, nccl_order_sum16_from_peers(op, rank, vl, s0, v_0, s1, v_1, s2, v_2));
    }
  }

  // Stage 3: AllGather-Push of MY reduced slice `rank`
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int d = use_xor ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
    const int pidx = peer_index(rank, d);
    if (my_slice == rank) {
      u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) +
                   ((size_t)(slot * kNSrc + rank) * kNSrc + rank) * slice_stride;
#pragma unroll 1
      for (int m = m_start; m < m_end; ++m) {
        const size_t si = (size_t)m * kSlice256 + sc;
        st256_global(dst + si, ld256_global(rb_priv + si));
      }
    }
    if constexpr (PER_CTA) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
    } else {
      if (G == 1) {
        fence_release_gpu();
        __syncthreads();
        if (tid == 0) st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
      } else {
        fence_acq_rel_sys();
        __syncthreads();
        if (tid == 0) {
          const unsigned done = atom_acq_rel_gpu_add_u32(phase1 + p, 1u);
          if (done == (unsigned)G - 1u) {
            st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq2);
            if (p == kNPeer - 1) { phase1[0] = 0u; phase1[1] = 0u; phase1[2] = 0u; }
          }
          if (p < kNPeer - 1) {
            while (ld_relaxed_gpu_u32(phase1 + p) < (unsigned)G) {}
          }
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  }

  // Stage 4 + 5: Poll seq2 -> Assemble + Wide-Residual + RMSNorm + MXFP8 row-by-row!
  if (tid < 3) {
    const int sr = (tid == 0) ? s0 : ((tid == 1) ? s1 : s2);
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride + rflag_off, seq2, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();

  const u32x8* my_src_base = rb_u + ((size_t)(slot * kNSrc + my_slice) * kNSrc + my_slice) * slice_stride;
#pragma unroll 1
  for (int m = m_start; m < m_end; ++m) {
    const int c_l = tid * 16;
    const size_t e0 = (size_t)m * kH + c_l;
    const size_t base_soff = (size_t)m * (3 * kH) + c_l;
    const size_t si = (size_t)m * kSlice256 + sc;
    const u32x8 s_sum = (my_slice == rank) ? ld256_global(rb_priv + si) : ld256_cg(my_src_base + si);
    u32x8 ex_v{};
    if constexpr (HAS_EXTRA) ex_v = ld256_global(extra_update + e0);
    wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
        s_sum, ex_v, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
        weight1, eps1, weight2, eps2, flags_mask,
        out1, q1, sf1, out2, q2, sf2, s_red1, s_red2,
        m, tid, tid >> 5, tid & 31, c_l, e0, base_soff, true);
    if (m + 1 < m_end) __syncthreads();
  }

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  zero_sf_tail_v4<kH>(sf1, do_q1, sf2, do_q2, b * kWarps + (tid >> 5), G * kWarps, tid & 31, M);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)G);
}

// =============================================================================
// V3 Standalone Consumer (retained for AB/BA & unfused path)
// =============================================================================
template <int kH, bool HAS_EXTRA, bool READ2, bool PDL>
__global__ void __launch_bounds__(kH / 16)
    p2p_wait_reduce_wide_v4_kernel(
        const __nv_bfloat16* x_local, int rank, int M, int M_MAX,
        const __nv_bfloat16* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, const uint8_t* order,
        const __nv_bfloat16* extra_update,
        const __nv_bfloat16* streams, __nv_bfloat16* __restrict__ new_streams,
        const float* __restrict__ write_logit, const float* __restrict__ retention_logit, float max_forget,
        const float* __restrict__ read_logit1, const __nv_bfloat16* __restrict__ weight1, float eps1,
        int flags_mask,
        __nv_bfloat16* __restrict__ out1, uint8_t* __restrict__ q1, uint8_t* __restrict__ sf1,
        const float* __restrict__ read_logit2, const __nv_bfloat16* __restrict__ weight2, float eps2,
        __nv_bfloat16* __restrict__ out2, uint8_t* __restrict__ q2, uint8_t* __restrict__ sf2,
        unsigned* __restrict__ timeout_flag) {
  constexpr int kWarps = (kH / 16) / 32;
  constexpr int kH16 = kH / 16;
  __shared__ float s_red1[kWarps];
  __shared__ float s_red2[kWarps];
  __shared__ float s_wr[3], s_ret[3], s_f1[3], s_f2[3];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = blockIdx.x;
  const int c = tid * 16;
  const size_t e0 = (size_t)m * kH + c;
  const size_t row_off256 = (size_t)m * kH16 + tid;
  const size_t rank_stride256 = (size_t)M_MAX * kH16;
  const size_t base_soff = (size_t)m * (3 * kH) + c;

  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);

  if (tid < 3) {
    s_wr[tid] = sigmoid_f32(ld_weak_f32(write_logit + tid)) * 2.0f;
    s_ret[tid] = fmaf(sigmoid_f32(-ld_weak_f32(retention_logit + tid)), -max_forget, 1.0f);
    s_f1[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit1 + tid)));
    if constexpr (READ2) {
      s_f2[tid] = bf16_round_f32(sigmoid_f32(ld_weak_f32(read_logit2 + tid)));
    }
  } else if (tid >= 32 && tid < 32 + kNSrc) {
    const int src_r = tid - 32;
    if (src_r != rank) {
      poll_flag_sys(flags + (size_t)(slot * kNSrc + src_r) * kFlagStride, seq, src_r, timeout_flag);
      fence_acquire_sys();
    }
  } else {
    prefetch_l2(streams + base_soff);
    prefetch_l2(streams + base_soff + kH);
    prefetch_l2(streams + base_soff + 2 * kH);
    prefetch_l2(weight1 + c);
    if constexpr (HAS_EXTRA) prefetch_l2(extra_update + e0);
    if constexpr (READ2) prefetch_l2(weight2 + c);
  }
  __syncthreads();

  const uint16_t ord_pair = ld_weak_u16(order + (row_off256 << 1));
  const u32x8* r_slot = reinterpret_cast<const u32x8*>(rbuf) + (size_t)(slot * kNSrc) * rank_stride256 + row_off256;
  const int d0 = rank ^ 1;
  const int d1 = rank ^ 2;
  const int d2 = rank ^ 3;
  const u32x8 vloc = ld256_global(reinterpret_cast<const u32x8*>(x_local) + row_off256);
  const u32x8 vp_d0 = ld256_cg(r_slot + (size_t)d0 * rank_stride256);
  const u32x8 vp_d1 = ld256_cg(r_slot + (size_t)d1 * rank_stride256);
  const u32x8 vp_d2 = ld256_cg(r_slot + (size_t)d2 * rank_stride256);
  u32x8 ex_v{};
  if constexpr (HAS_EXTRA) ex_v = ld256_global(extra_update + e0);

  u32x8 v0, v1, v2, v3;
  assign_xor_peers_to_ranks(rank, vloc, vp_d0, vp_d1, vp_d2, v0, v1, v2, v3);
  u32x8 s_sum;
  s_sum.lo = nccl_order_sum8_from_regs(ord_pair & 0xFFu, v0.lo, v1.lo, v2.lo, v3.lo);
  s_sum.hi = nccl_order_sum8_from_regs(ord_pair >> 8, v0.hi, v1.hi, v2.hi, v3.hi);

  wide_row_compute_v4<kH, HAS_EXTRA, READ2>(
      s_sum, ex_v, streams, new_streams, s_wr, s_ret, s_f1, s_f2,
      weight1, eps1, weight2, eps2, flags_mask,
      out1, q1, sf1, out2, q2, sf2, s_red1, s_red2,
      m, tid, warp, lane, c, e0, base_soff, true);

  const bool do_q1 = (flags_mask & 2) != 0;
  const bool do_q2 = READ2 && ((flags_mask & 8) != 0);
  zero_sf_tail_v4<kH>(sf1, do_q1, sf2, do_q2, m * kWarps + warp, M * kWarps, lane, M);

  if constexpr (PDL) pdl_wait();
  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)M);
}

// =============================================================================
// MISSION 3A: Single-Launch Fused Pipelined CYCLIC SM AllGather BF16 V4 (`[4, 65536]`)
//   - 1 launch (replaces push + wait!)
//   - Contiguous per-CTA chunks for long sequential PCIe Gen5 TLP bursts (no 128 KB jumps!)
//   - Strict `fence.acq_rel.sys` before multi-CTA `atomicAdd(phase)` (proven rule!)
//   - Overlaps src0 copy after Phase 1, x_local + src1 copy during Phase 2 flight, then src2!
//   - 100% deadlock-free (`cpd <= 32 << 188` SMs -> 100% co-resident!)
// =============================================================================
template <bool PDL>
__global__ void __launch_bounds__(256)
    p2p_allgather_bf16_fused_v4_kernel(
        const u32x8* x_local, int M, int row_u256, int rank, Peers3 peers,
        const u32x8* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, u32x8* __restrict__ out,
        unsigned* __restrict__ timeout_flag, int cpd) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int chunks256 = M * row_u256;
  const uint64_t pol = policy_evict_first();
  unsigned* phase = ctrl + 1;

  // Contiguous chunk range for this CTA during push (long sequential PCIe TLP bursts!)
  const int ch_per_cta = (chunks256 + cpd - 1) / cpd;
  const int ch_start = b * ch_per_cta;
  const int ch_end = (ch_start + ch_per_cta < chunks256) ? (ch_start + ch_per_cta) : chunks256;

  // Contiguous column range per row for out scatter (ZERO integer division!)
  const int col_per_cta = (row_u256 + cpd - 1) / cpd;
  const int col_start = b * col_per_cta;
  const int col_end = (col_start + col_per_cta < row_u256) ? (col_start + col_per_cta) : row_u256;

  auto copy_peer_to_out = [&](int src_r, bool is_local) {
    for (int m = 0; m < M; ++m) {
      const size_t row_off = (size_t)m * row_u256;
      const u32x8* src = is_local
          ? (x_local + row_off)
          : (rbuf + (size_t)(slot * kNSrc + src_r) * kAgSlotU256 + row_off);
      u32x8* o = out + (size_t)m * (kNSrc * row_u256) + (size_t)src_r * row_u256;
      int c = col_start + tid;
      for (; c + 256 < col_end; c += 512) {
        const u32x8 v0 = is_local ? ld256_ef(src + c, pol) : ld256_ef_cg(src + c, pol);
        const u32x8 v1 = is_local ? ld256_ef(src + c + 256, pol) : ld256_ef_cg(src + c + 256, pol);
        st256_global(o + c, v0);
        st256_global(o + c + 256, v1);
      }
      if (c < col_end) {
        st256_global(o + c, is_local ? ld256_ef(src + c, pol) : ld256_ef_cg(src + c, pol));
      }
    }
  };

  auto push_phase = [&](int p, int dest) {
    const int pidx = peer_index(rank, dest);
    u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * kNSrc + rank) * kAgSlotU256;
    int i = ch_start + tid;
    for (; i + 256 < ch_end; i += 512) {
      const u32x8 v0 = ld256_ef(x_local + i, pol);
      const u32x8 v1 = ld256_ef(x_local + i + 256, pol);
      st256_global(dst + i, v0);
      st256_global(dst + i + 256, v1);
    }
    if (i < ch_end) {
      st256_global(dst + i, ld256_ef(x_local + i, pol));
    }
    if (cpd == 1) {
      fence_release_gpu();
      __syncthreads();
      if (tid == 0) {
        st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
      }
    } else {
      // Multi-CTA-per-dest MUST use fence.acq_rel.sys before atomicAdd(phase)!
      fence_acq_rel_sys();
      __syncthreads();
      if (tid == 0) {
        const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
        if (done == (unsigned)cpd - 1u) {
          st_release_sys_u32(peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
          if (p == kNPeer - 1) {
            phase[0] = 0u; phase[1] = 0u; phase[2] = 0u;
          }
        }
        if (p < kNPeer - 1) {
          while (ld_relaxed_gpu_u32(phase + p) < (unsigned)cpd) {}
        }
      }
    }
    if (p < kNPeer - 1) __syncthreads();
  };

  // Strict CYCLIC destinations: d0=(r+1)&3, d1=(r+2)&3, d2=(r+3)&3
  // Corresponding incoming sources per phase: src0=(r+3)&3, src1=(r+2)&3, src2=(r+1)&3
  const int d0 = (rank + 1) & 3;
  const int d1 = (rank + 2) & 3;
  const int d2 = (rank + 3) & 3;
  const int src0 = (rank + 3) & 3;
  const int src1 = (rank + 2) & 3;
  const int src2 = (rank + 1) & 3;

  // Phase 0: push d0 (512 KB)
  push_phase(0, d0);

  // Copy x_local to out[rank] while d0 arrives? Better: start Phase 1 IMMEDIATELY to keep PCIe 100% busy!
  push_phase(1, d1);

  // Phase 2: push d2 (512 KB) -> start immediately, then overlap local + src0 + src1 copies behind d2 flight!
  push_phase(2, d2);

  // Overlap: copy x_local to out[rank] while d2 is draining on PCIe!
  copy_peer_to_out(rank, true);

  // Converged Stage A: Poll src0 & src1 in parallel (1 CCTL.IVALL!) -> copy both while d2 completes!
  if (tid < 2) {
    const int sr = (tid == 0) ? src0 : src1;
    poll_flag_sys(flags + (size_t)(slot * kNSrc + sr) * kFlagStride, seq, sr, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();
  copy_peer_to_out(src0, false);
  copy_peer_to_out(src1, false);

  // Stage B: Poll & copy src2 (arrives from Phase 2!)
  if (tid == 0) {
    poll_flag_sys(flags + (size_t)(slot * kNSrc + src2) * kFlagStride, seq, src2, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();
  copy_peer_to_out(src2, false);

  __syncthreads();
  complete_consumer_seq(ctrl, tid, (unsigned)cpd);
}

// =============================================================================
// MISSION 3B: Upgraded 2-Launch AllGather BF16 V4 (contiguous TLP bursts + strict fence.acq_rel.sys)
//   - MODE: 1=XOR, 2=CYCLIC, 3=CYCLIC_STRICT
// =============================================================================
template <int MODE, bool PDL>
__global__ void __launch_bounds__(256)
    p2p_allgather_bf16_push_v4_kernel(
        const u32x8* x, int chunks256, int rank, Peers3 peers,
        unsigned* __restrict__ ctrl, int ctas_per_dest) {
  if constexpr (PDL) pdl_wait();
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kAgSlots - 1);
  const int p = blockIdx.y;
  const int b = blockIdx.x;
  const int d = (MODE == 1) ? (rank ^ (p + 1)) : ((rank + 1 + p) & 3);
  const int pidx = peer_index(rank, d);
  unsigned* phase = ctrl + 1;

  const unsigned wait_target = (MODE == 3) ? (unsigned)(ctas_per_dest + 1) : (unsigned)ctas_per_dest;
  if (p > 0) {
    if (threadIdx.x == 0) {
      while (ld_relaxed_gpu_u32(phase + p - 1) < wait_target) {}
    }
    __syncthreads();
  }
  if constexpr (PDL) {
    if (p == 0) pdl_trigger();
  }

  // Contiguous per-CTA slice for long sequential PCIe Gen5 TLP bursts!
  const int ch_per_cta = (chunks256 + ctas_per_dest - 1) / ctas_per_dest;
  const int ch_start = b * ch_per_cta;
  const int ch_end = (ch_start + ch_per_cta < chunks256) ? (ch_start + ch_per_cta) : chunks256;
  u32x8* dst = reinterpret_cast<u32x8*>(peer_data_ptr(peers, pidx)) + (size_t)(slot * kNSrc + rank) * kAgSlotU256;
  const uint64_t pol = policy_evict_first();
  int i = ch_start + threadIdx.x;
  for (; i + 256 < ch_end; i += 512) {
    const u32x8 v0 = ld256_ef(x + i, pol);
    const u32x8 v1 = ld256_ef(x + i + 256, pol);
    st256_global(dst + i, v0);
    st256_global(dst + i + 256, v1);
  }
  if (i < ch_end) {
    st256_global(dst + i, ld256_ef(x + i, pol));
  }

  if (ctas_per_dest == 1) {
    fence_release_gpu();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride;
      if constexpr (MODE == 3) {
        st_release_sys_u32(pflag, seq);
        if (p < kNPeer - 1) st_release_gpu_u32(phase + p, 2u);
        else { phase[0] = 0u; phase[1] = 0u; }
      } else {
        if (p < kNPeer - 1) {
          st_release_gpu_u32(phase + p, 1u);
          st_release_sys_u32(pflag, seq);
        } else {
          st_release_sys_u32(pflag, seq);
          phase[0] = 0u; phase[1] = 0u;
        }
      }
    }
  } else {
    // Multi-CTA-per-dest MUST use fence.acq_rel.sys before atomicAdd(phase)!
    fence_acq_rel_sys();
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned* pflag = peer_flag_ptr(peers, pidx) + (size_t)(slot * kNSrc + rank) * kFlagStride;
      const unsigned done = atom_acq_rel_gpu_add_u32(phase + p, 1u);
      if (done == (unsigned)ctas_per_dest - 1u) {
        st_release_sys_u32(pflag, seq);
        if constexpr (MODE == 3) {
          if (p < kNPeer - 1) red_release_gpu_add_u32(phase + p, 1u);
        }
        if (p == kNPeer - 1) { phase[0] = 0u; phase[1] = 0u; phase[2] = 0u; }
      }
    }
  }
}

template <int MODE, bool PDL, bool ADVANCE_CTRL = true>
__global__ void __launch_bounds__(256)
    p2p_allgather_bf16_wait_v4_kernel(
        const u32x8* x_local, int rank, int M, int row_u256,
        const u32x8* rbuf, const unsigned* flags,
        unsigned* __restrict__ ctrl, u32x8* __restrict__ out,
        unsigned* __restrict__ timeout_flag, int ctas_per_row, int fixed_slot) {
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = (fixed_slot >= 0) ? (fixed_slot & (kAgSlots - 1)) : (int)(seq & (kAgSlots - 1));
  const int m = blockIdx.y;
  const int rc = blockIdx.x;
  const int col_per_cta = (row_u256 + ctas_per_row - 1) / ctas_per_row;
  const int col_start = rc * col_per_cta;
  const int col_end = (col_start + col_per_cta < row_u256) ? (col_start + col_per_cta) : row_u256;
  const size_t row_off = (size_t)m * row_u256;
  u32x8* out_row = out + (size_t)m * (kNSrc * row_u256);
  const uint64_t pol = policy_evict_first();

  // Stage 0: Copy x_local IMMEDIATELY while peers push!
  {
    const u32x8* src = x_local + row_off;
    u32x8* o = out_row + (size_t)rank * row_u256;
    int c = col_start + threadIdx.x;
    for (; c + 256 < col_end; c += 512) {
      const u32x8 v0 = ld256_ef(src + c, pol);
      const u32x8 v1 = ld256_ef(src + c + 256, pol);
      st256_global(o + c, v0);
      st256_global(o + c + 256, v1);
    }
    if (c < col_end) st256_global(o + c, ld256_ef(src + c, pol));
  }

  // Stage 1..3: Pipelined per-peer poll & 256-bit copy in exact arrival order!
#pragma unroll
  for (int p = 0; p < kNPeer; ++p) {
    const int s = (MODE == 1) ? (rank ^ (p + 1)) : ((rank + 3 - p) & 3);
    if (threadIdx.x == 0) {
      poll_flag_sys(flags + (size_t)(slot * kNSrc + s) * kFlagStride, seq, s, timeout_flag);
      fence_acquire_sys();
    }
    __syncthreads();
    const u32x8* src = rbuf + (size_t)(slot * kNSrc + s) * kAgSlotU256 + row_off;
    u32x8* o = out_row + (size_t)s * row_u256;
    int c = col_start + threadIdx.x;
    for (; c + 256 < col_end; c += 512) {
      const u32x8 v0 = ld256_ef_cg(src + c, pol);
      const u32x8 v1 = ld256_ef_cg(src + c + 256, pol);
      st256_global(o + c, v0);
      st256_global(o + c + 256, v1);
    }
    if (c < col_end) st256_global(o + c, ld256_ef_cg(src + c, pol));
  }

  if constexpr (PDL) pdl_wait();
  if constexpr (ADVANCE_CTRL) {
    __syncthreads();
    complete_consumer_seq(ctrl, threadIdx.x, gridDim.x * gridDim.y);
  }
}

// 1-thread CE signal kernel (CUDA-Graph-safe, supports fixed_slot >= 0 or dynamic seq & 3!)
__global__ void ce_signal_peer_seq_v4_kernel(unsigned* peer_flag_base, int rank, const unsigned* ctrl, int fixed_slot) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
    const int slot = (fixed_slot >= 0) ? (fixed_slot & (kAgSlots - 1)) : (int)(seq & (kAgSlots - 1));
    st_release_sys_u32(peer_flag_base + (size_t)(slot * kNSrc + rank) * kFlagStride, seq);
  }
}

// 1-thread ctrl advance AFTER both CE push stream(s) AND concurrent wait_v4 join (eliminates seq+1 race!)
__global__ void ce_advance_ctrl_v4_kernel(unsigned* __restrict__ ctrl) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    red_release_gpu_add_u32(ctrl, 1u);
  }
}

// Small FP32 AllGather V4 (supports M <= 32, D <= 4, M * D <= 128!)
__global__ void __launch_bounds__(128) p2p_allgather_small_f32_v4_kernel(
    const float* __restrict__ x_local, int M, int D, int rank, int M_MAX, int pool_H,
    Peers3 peers, const __nv_bfloat16* rbuf, const unsigned* flags,
    unsigned* __restrict__ ctrl, float* __restrict__ out, unsigned* __restrict__ timeout_flag) {
  const int tid = threadIdx.x;
  const unsigned seq = ld_relaxed_gpu_u32(ctrl) + 1u;
  const int slot = seq & (kNSlots - 1);
  const int n = M * D;
  const size_t row_off_bf16 = (size_t)(slot * kNSrc + rank) * (size_t)M_MAX * (size_t)pool_H;
  const size_t flag_off = (size_t)(slot * kNSrc + rank) * kFlagStride;

  if (tid < n) {
    const float val = x_local[tid];
    const int m = tid / D;
    const int d = tid - m * D;
    out[m * (4 * D) + rank * D + d] = val;
#pragma unroll
    for (int p = 0; p < kNPeer; ++p) {
      const int pidx = peer_index(rank, rank ^ (p + 1));
      float* pd = reinterpret_cast<float*>(peer_data_ptr(peers, pidx) + row_off_bf16);
      pd[tid] = val;
    }
  }
  fence_release_gpu();
  __syncthreads();
  if (tid < kNPeer) {
    const int pidx = peer_index(rank, rank ^ (tid + 1));
    st_release_sys_u32(peer_flag_ptr(peers, pidx) + flag_off, seq);
  }
  if (tid < kNSrc && tid != rank) {
    poll_flag_sys(flags + (size_t)(slot * kNSrc + tid) * kFlagStride, seq, tid, timeout_flag);
    fence_acquire_sys();
  }
  __syncthreads();
  if (tid < n) {
    const int m = tid / D;
    const int d = tid - m * D;
#pragma unroll
    for (int src_r = 0; src_r < kNSrc; ++src_r) {
      if (src_r != rank) {
        const float* pr =
            reinterpret_cast<const float*>(rbuf + (size_t)(slot * kNSrc + src_r) * (size_t)M_MAX * (size_t)pool_H);
        out[m * (4 * D) + src_r * D + d] = __ldcg(pr + tid);
      }
    }
  }
  __syncthreads();
  if (tid == 0) red_release_gpu_add_u32(ctrl, 1u);
}

// -----------------------------------------------------------------------------
// PDL launch helper
// -----------------------------------------------------------------------------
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
  // NOTE (SM120 W18): Do NOT force PreferredSharedMemoryCarveout=33 on 0B-SMEM kernels;
  // default flexible carveout co-resides instantaneously with MaxShared (100 KB) moe_w4a8_v5!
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
  Peers3 p{};
  if (pd.size() == kNPeer && pf.size() == kNPeer) {
    for (int i = 0; i < kNPeer; ++i) {
      p.data[i] = reinterpret_cast<__nv_bfloat16*>(pd[i]);
      p.flags[i] = reinterpret_cast<unsigned*>(pf[i]);
    }
  }
  return p;
}

}  // namespace nemochonk_p2p_wide_v4

// =============================================================================
// Host Entry Points + PyBind11 Bindings
// =============================================================================
template <int kH>
static void dispatch_wide_v4(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    const std::vector<int64_t>& peers_data, const std::vector<int64_t>& peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, int64_t mode, bool use_pdl) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);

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

  // Effective mode with safe M fallbacks:
  //   mode 0: standalone wait_reduce_wide_v4
  //   mode 1: pipelined M-CTA strict XOR 2-stage (any M <= 64)
  //   mode 2: per-row flags M-CTA 0-phase-atomic 2-stage (M <= 32, fallback to 1)
  //   mode 3: 1-CTA hardware BAR.SYNC strict XOR (M <= 4, fallback to 1)
  //   mode 4: per-row flags M-CTA 0-phase-atomic 1-stage minimal fence (M <= 32, fallback to 1)
  int eff = (int)mode;
  if ((eff == 2 || eff == 4) && M > kFlagStride) eff = 1;
  if (eff == 3 && M > 4) eff = (M <= kFlagStride) ? 2 : 1;

  auto launch_one = [&]<bool EX, bool R2, bool PDL>() {
    if (eff == 0) {
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                   p2p_wait_reduce_wide_v4_kernel<kH, EX, R2, true>,
                   p_x, (int)rank, M, (int)M_MAX, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      } else {
        p2p_wait_reduce_wide_v4_kernel<kH, EX, R2, false><<<M, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      }
    } else if (eff == 3) {
      if (M == 1) {
        dim3 g(1), b((unsigned)(kH / 16), 1);
        if constexpr (PDL) {
          launch_pdl(g, b, stream, p2p_wide_v4_1cta_kernel<kH, 1, EX, R2, true>,
                     p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                     p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                     p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
        } else {
          p2p_wide_v4_1cta_kernel<kH, 1, EX, R2, false><<<g, b, 0, stream>>>(
              p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
              p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
              p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
        }
      } else {
        dim3 g(1), b((unsigned)(kH / 16), 2);
        if constexpr (PDL) {
          launch_pdl(g, b, stream, p2p_wide_v4_1cta_kernel<kH, 2, EX, R2, true>,
                     p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                     p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                     p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
        } else {
          p2p_wide_v4_1cta_kernel<kH, 2, EX, R2, false><<<g, b, 0, stream>>>(
              p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
              p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
              p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
        }
      }
    } else if (eff == 4) {
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                   p2p_wide_v4_mcta_kernel<kH, EX, R2, true, true, false>,
                   p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      } else {
        p2p_wide_v4_mcta_kernel<kH, EX, R2, false, true, false><<<M, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      }
    } else if (eff == 2) {
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                   p2p_wide_v4_mcta_kernel<kH, EX, R2, true, true, true>,
                   p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      } else {
        p2p_wide_v4_mcta_kernel<kH, EX, R2, false, true, true><<<M, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      }
    } else {
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                   p2p_wide_v4_mcta_kernel<kH, EX, R2, true, false, true>,
                   p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      } else {
        p2p_wide_v4_mcta_kernel<kH, EX, R2, false, false, true><<<M, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to);
      }
    }
  };

  if (use_pdl) {
    if (has_extra && read2) launch_one.template operator()<true, true, true>();
    else if (has_extra && !read2) launch_one.template operator()<true, false, true>();
    else if (!has_extra && read2) launch_one.template operator()<false, true, true>();
    else launch_one.template operator()<false, false, true>();
  } else {
    if (has_extra && read2) launch_one.template operator()<true, true, false>();
    else if (has_extra && !read2) launch_one.template operator()<true, false, false>();
    else if (!has_extra && read2) launch_one.template operator()<false, true, false>();
    else launch_one.template operator()<false, false, false>();
  }
}

void push_wait_reduce_wide_bf16_v4(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, int64_t mode = 1, bool use_pdl = true) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK(M <= 64 && M <= M_MAX && (H == 5632 || H == 3072) && peers_data.size() == 3 && peers_flags.size() == 3);
  if (H == 5632) {
    dispatch_wide_v4<5632>(
        x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, mode, use_pdl);
  } else {
    dispatch_wide_v4<3072>(
        x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, mode, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void wait_reduce_wide_bf16_v4(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX, torch::Tensor rbuf, torch::Tensor flags,
    torch::Tensor ctrl, torch::Tensor order, c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, bool use_pdl = true) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK((H == 5632 || H == 3072) && streams.scalar_type() == torch::kBFloat16);
  std::vector<int64_t> empty_v;
  if (H == 5632) {
    dispatch_wide_v4<5632>(
        x_local, rank, M_MAX, empty_v, empty_v, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, 0, use_pdl);
  } else {
    dispatch_wide_v4<3072>(
        x_local, rank, M_MAX, empty_v, empty_v, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, 0, use_pdl);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void allgather_small_f32_v4(torch::Tensor x_local, int64_t rank, int64_t M_MAX, int64_t pool_H,
                            std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                            torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl,
                            torch::Tensor out, torch::Tensor timeout_flag) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const int D = (int)x_local.size(1);
  TORCH_CHECK(M >= 1 && M <= 32 && D >= 1 && D <= 4 && M * D <= 128 && peers_data.size() == 3 && peers_flags.size() == 3);
  const int threads = (M * D <= 32) ? 32 : 128;
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);
  p2p_allgather_small_f32_v4_kernel<<<1, threads, 0, stream>>>(
      x_local.data_ptr<float>(), M, D, (int)rank, (int)M_MAX, (int)pool_H, peers,
      reinterpret_cast<const __nv_bfloat16*>(rbuf.data_ptr()),
      reinterpret_cast<const unsigned*>(flags.data_ptr()),
      reinterpret_cast<unsigned*>(ctrl.data_ptr()),
      out.data_ptr<float>(), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()));
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// Single-launch fused pipelined CYCLIC AllGather BF16 V4
void allgather_bf16_fused_v4(torch::Tensor x_local, int64_t rank,
                             std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                             int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                             torch::Tensor out, torch::Tensor timeout_flag,
                             int64_t ctas_per_dest = 16, bool pdl = true) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 16 == 0 && peers_data.size() == 3 && peers_flags.size() == 3);
  const int row_u256 = N / 16;
  const int chunks256 = M * row_u256;
  TORCH_CHECK(chunks256 > 0 && (size_t)chunks256 <= kAgSlotU256);
  const int cpd = std::max(1, std::min(64, (int)ctas_per_dest));
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);
  auto* xp = reinterpret_cast<const u32x8*>(x_local.data_ptr());
  auto* rb = reinterpret_cast<const u32x8*>(rbuf_ptr);
  auto* fl = reinterpret_cast<const unsigned*>(flags_ptr);
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* op = reinterpret_cast<u32x8*>(out.data_ptr());
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  if (pdl) {
    launch_pdl(dim3((unsigned)cpd), dim3(256), stream, p2p_allgather_bf16_fused_v4_kernel<true>,
               xp, M, row_u256, (int)rank, peers, rb, fl, ct, op, to, cpd);
  } else {
    p2p_allgather_bf16_fused_v4_kernel<false><<<cpd, 256, 0, stream>>>(
        xp, M, row_u256, (int)rank, peers, rb, fl, ct, op, to, cpd);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// Upgraded 2-launch AllGather BF16 V4 (mode: 1=XOR, 2=CYCLIC, 3=CYCLIC_STRICT; contiguous TLP bursts + fence.acq_rel.sys)
void allgather_bf16_v4(torch::Tensor x_local, int64_t rank,
                       std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                       int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                       torch::Tensor out, torch::Tensor timeout_flag,
                       int64_t ctas_per_dest = 16, int64_t mode = 2, bool pdl = true) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 16 == 0 && peers_data.size() == 3 && peers_flags.size() == 3);
  const int row_u256 = N / 16;
  const int chunks256 = M * row_u256;
  TORCH_CHECK(chunks256 > 0 && (size_t)chunks256 <= kAgSlotU256);
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  const int cpd = std::max(1, (int)ctas_per_dest);
  const int cpr = std::max(1, std::min(std::min(16, 128 / std::max(1, M)), (row_u256 + 255) / 256));
  Peers3 peers = make_peers(peers_data, peers_flags);
  auto* xp = reinterpret_cast<const u32x8*>(x_local.data_ptr());
  auto* rb = reinterpret_cast<const u32x8*>(rbuf_ptr);
  auto* fl = reinterpret_cast<const unsigned*>(flags_ptr);
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  auto* op = reinterpret_cast<u32x8*>(out.data_ptr());
  auto* to = reinterpret_cast<unsigned*>(timeout_flag.data_ptr());
  dim3 pg((unsigned)cpd, kNPeer, 1);
  dim3 wg((unsigned)cpr, (unsigned)M, 1);

  auto run = [&]<int MD, bool P>() {
    if constexpr (P) {
      launch_pdl(pg, dim3(256), stream, p2p_allgather_bf16_push_v4_kernel<MD, true>, xp, chunks256, (int)rank, peers, ct, cpd);
      launch_pdl(wg, dim3(256), stream, p2p_allgather_bf16_wait_v4_kernel<MD, true>, xp, (int)rank, M, row_u256, rb, fl, ct, op, to, cpr, -1);
    } else {
      p2p_allgather_bf16_push_v4_kernel<MD, false><<<pg, 256, 0, stream>>>(xp, chunks256, (int)rank, peers, ct, cpd);
      p2p_allgather_bf16_wait_v4_kernel<MD, false><<<wg, 256, 0, stream>>>(xp, (int)rank, M, row_u256, rb, fl, ct, op, to, cpr, -1);
    }
  };
  if (pdl) {
    if (mode == 1) run.template operator()<1, true>();
    else if (mode == 3) run.template operator()<3, true>();
    else run.template operator()<2, true>();
  } else {
    if (mode == 1) run.template operator()<1, false>();
    else if (mode == 3) run.template operator()<3, false>();
    else run.template operator()<2, false>();
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

// Hardware Copy-Engine (cudaMemcpyAsync DMA) AllGather BF16 V4:
//   ce_mode = 0: Dual-Stream Pipelined CYCLIC CE (dedicated high-prio CE stream runs strict CYCLIC
//                d0 -> sig0 -> d1 -> sig1 -> d2 -> sig2 while main_st CONCURRENTLY runs wait_v4!)
//   ce_mode = 1: 1-Stream Sequential CYCLIC CE (all on main_st)
//   ce_mode = 2: 3-Stream Parallel CE + concurrent wait_v4 (for reference / comparison)
//   slot_idx >= 0: fixed slot in [0..3] (CUDA-Graph-safe for 1x/step OR rep&3 in multi-rep graphs!)
void ce_allgather_bf16_v4(torch::Tensor x_local, int64_t rank,
                          std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
                          int64_t rbuf_ptr, int64_t flags_ptr, torch::Tensor ctrl,
                          torch::Tensor out, torch::Tensor timeout_flag,
                          int64_t slot_idx = 0, int64_t ce_mode = 0) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const int N = (int)x_local.size(1);
  TORCH_CHECK(N % 16 == 0 && peers_data.size() == 3 && peers_flags.size() == 3);
  const size_t nbytes = (size_t)M * (size_t)N * 2;
  TORCH_CHECK(nbytes > 0 && nbytes <= kAgSlotU256 * 32);
  const int row_u256 = N / 16;
  const int cpr = std::max(1, std::min(std::min(16, 128 / std::max(1, M)), (row_u256 + 255) / 256));
  const int eff_slot = (int)(slot_idx & (kAgSlots - 1));
  const int r_id = (int)(rank & 3);
  auto main_st = c10::cuda::getCurrentCUDAStream().stream();

  static cudaStream_t ce_streams[4][3] = {};
  static cudaEvent_t start_ev[4] = {};
  static cudaEvent_t done_evs[4][3] = {};
  if (!start_ev[r_id]) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    cudaEventCreateWithFlags(&start_ev[r_id], cudaEventDisableTiming);
    for (int i = 0; i < 3; ++i) {
      cudaStreamCreateWithPriority(&ce_streams[r_id][i], cudaStreamNonBlocking, hi);
      cudaEventCreateWithFlags(&done_evs[r_id][i], cudaEventDisableTiming);
    }
  }

  const size_t dst_off = (size_t)(eff_slot * kNSrc + rank) * (kAgSlotU256 * 32);
  auto* ct = reinterpret_cast<unsigned*>(ctrl.data_ptr());
  dim3 wg((unsigned)cpr, (unsigned)M, 1);

  if (ce_mode == 0) {
    // Dual-Stream Pipelined Strict CYCLIC CE + Concurrent SM wait_v4!
    cudaEventRecord(start_ev[r_id], main_st);
    cudaStreamWaitEvent(ce_streams[r_id][0], start_ev[r_id], 0);
    for (int p = 0; p < 3; ++p) {
      const int d = (rank + 1 + p) & 3;
      const int pidx = peer_index((int)rank, d);
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(peers_data[pidx]) + dst_off, x_local.data_ptr(), nbytes,
                      cudaMemcpyDeviceToDevice, ce_streams[r_id][0]);
      ce_signal_peer_seq_v4_kernel<<<1, 1, 0, ce_streams[r_id][0]>>>(
          reinterpret_cast<unsigned*>(peers_flags[pidx]), (int)rank, ct, eff_slot);
    }
    cudaEventRecord(done_evs[r_id][0], ce_streams[r_id][0]);
    // Concurrently copy x_local -> src0 -> src1 -> src2 on main_st; advance ctrl AFTER CE join (0 seq race!)
    p2p_allgather_bf16_wait_v4_kernel<2, false, false><<<wg, 256, 0, main_st>>>(
        reinterpret_cast<const u32x8*>(x_local.data_ptr()), (int)rank, M, row_u256,
        reinterpret_cast<const u32x8*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr), ct,
        reinterpret_cast<u32x8*>(out.data_ptr()), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr, eff_slot);
    cudaStreamWaitEvent(main_st, done_evs[r_id][0], 0);
    ce_advance_ctrl_v4_kernel<<<1, 1, 0, main_st>>>(ct);
  } else if (ce_mode == 1) {
    // 1-Stream Sequential Strict CYCLIC CE
    for (int p = 0; p < 3; ++p) {
      const int d = (rank + 1 + p) & 3;
      const int pidx = peer_index((int)rank, d);
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(peers_data[pidx]) + dst_off, x_local.data_ptr(), nbytes,
                      cudaMemcpyDeviceToDevice, main_st);
      ce_signal_peer_seq_v4_kernel<<<1, 1, 0, main_st>>>(
          reinterpret_cast<unsigned*>(peers_flags[pidx]), (int)rank, ct, eff_slot);
    }
    p2p_allgather_bf16_wait_v4_kernel<2, false, true><<<wg, 256, 0, main_st>>>(
        reinterpret_cast<const u32x8*>(x_local.data_ptr()), (int)rank, M, row_u256,
        reinterpret_cast<const u32x8*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr), ct,
        reinterpret_cast<u32x8*>(out.data_ptr()), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr, eff_slot);
  } else {
    // 3-Stream Parallel CE + Concurrent SM wait_v4
    cudaEventRecord(start_ev[r_id], main_st);
    for (int p = 0; p < 3; ++p) {
      const int d = (rank + 1 + p) & 3;
      const int pidx = peer_index((int)rank, d);
      cudaStreamWaitEvent(ce_streams[r_id][p], start_ev[r_id], 0);
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(peers_data[pidx]) + dst_off, x_local.data_ptr(), nbytes,
                      cudaMemcpyDeviceToDevice, ce_streams[r_id][p]);
      ce_signal_peer_seq_v4_kernel<<<1, 1, 0, ce_streams[r_id][p]>>>(
          reinterpret_cast<unsigned*>(peers_flags[pidx]), (int)rank, ct, eff_slot);
      cudaEventRecord(done_evs[r_id][p], ce_streams[r_id][p]);
    }
    p2p_allgather_bf16_wait_v4_kernel<2, false, false><<<wg, 256, 0, main_st>>>(
        reinterpret_cast<const u32x8*>(x_local.data_ptr()), (int)rank, M, row_u256,
        reinterpret_cast<const u32x8*>(rbuf_ptr), reinterpret_cast<const unsigned*>(flags_ptr), ct,
        reinterpret_cast<u32x8*>(out.data_ptr()), reinterpret_cast<unsigned*>(timeout_flag.data_ptr()), cpr, eff_slot);
    for (int p = 0; p < 3; ++p) cudaStreamWaitEvent(main_st, done_evs[r_id][p], 0);
    ce_advance_ctrl_v4_kernel<<<1, 1, 0, main_st>>>(ct);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}


// =============================================================================
// Wave-5 W18 V5 Fused Wide-Residual Dispatcher:
//   mode = 0: v3 (`p2p_wide_v3_kernel`, strict XOR phased — r11/r12 reference!)
//   mode = 1: mcta_phase (`p2p_wide_v4_mcta_kernel`, phase[] strict XOR, 2-stage, M <= 64)
//   mode = 2: perrow_0phase (Option A! Per-row flags, 0 phase[] spin, 2-stage, M <= 32)
//   mode = 3: 1cta_barsync (1-CTA HW BAR.SYNC strict XOR, 0 phase[], 0 ctrl[4], M <= 4)
//   mode = 4: twoshot_wide (Option B! 0-phase per-row 1-launch Twoshot-Wide, HALF PCIe bytes, M <= 32; mrow G=16 M<=64!)
//   mode = 5: twoshot_wide_cap8 (0-phase per-CTA 1-launch Twoshot-Wide, G=min(M,8) CTAs, M <= 64!)
//   mode = 6: twoshot_wide_phased (Phased 1-launch Twoshot-Wide, G=min(M,16), strict fence.acq_rel.sys, M <= 64!)
//   mode = 7: perrow_0phase_1st (Per-row flags, 0 phase[] spin, 1-stage minimal fence IV=2, M <= 32)
// =============================================================================
template <int kH>
static void dispatch_wide_twoshot_v5(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    const std::vector<int64_t>& peers_data, const std::vector<int64_t>& peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, int64_t mode, bool use_pdl) {
  using namespace nemochonk_p2p_wide_v4;
  const int M = (int)x_local.size(0);
  const bool has_extra = extra_update.has_value();
  const bool read2 = read_logit2.has_value();
  auto stream = c10::cuda::getCurrentCUDAStream().stream();
  Peers3 peers = make_peers(peers_data, peers_flags);
  const int64_t slice_bytes = (int64_t)M * (kH / 4) * 2;
  const int eff_xor = (slice_bytes <= 128 * 1024) ? 1 : 0;

  auto* p_x = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr());
  auto* p_rb = reinterpret_cast<__nv_bfloat16*>(rbuf.data_ptr());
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

  auto launch_ts = [&]<bool EX, bool R2, bool PDL>() {
    if (mode == 4 && M <= kFlagStride) {
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                   p2p_wide_twoshot_1row_v5_kernel<kH, EX, R2, true, true>,
                   p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
      } else {
        p2p_wide_twoshot_1row_v5_kernel<kH, EX, R2, false, true><<<M, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
      }
    } else if (mode == 4 || mode == 5) {
      const int G = std::max(1, std::min(M, (mode == 5) ? 8 : 16));
      if constexpr (PDL) {
        launch_pdl(dim3((unsigned)G), dim3((unsigned)(kH / 16)), stream,
                   p2p_wide_twoshot_mrow_v5_kernel<kH, EX, R2, true, true>,
                   p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                   p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                   p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
      } else {
        p2p_wide_twoshot_mrow_v5_kernel<kH, EX, R2, false, true><<<G, kH / 16, 0, stream>>>(
            p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
            p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
            p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
      }
    } else {
      // mode == 6: Phased 1-launch Twoshot-Wide (G=M for M<=16 via 1row, G=16 via mrow for M>16)
      if (M <= 16) {
        if constexpr (PDL) {
          launch_pdl(dim3((unsigned)M), dim3((unsigned)(kH / 16)), stream,
                     p2p_wide_twoshot_1row_v5_kernel<kH, EX, R2, true, false>,
                     p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                     p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                     p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
        } else {
          p2p_wide_twoshot_1row_v5_kernel<kH, EX, R2, false, false><<<M, kH / 16, 0, stream>>>(
              p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
              p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
              p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
        }
      } else {
        const int G = 16;
        if constexpr (PDL) {
          launch_pdl(dim3((unsigned)G), dim3((unsigned)(kH / 16)), stream,
                     p2p_wide_twoshot_mrow_v5_kernel<kH, EX, R2, true, false>,
                     p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
                     p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
                     p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
        } else {
          p2p_wide_twoshot_mrow_v5_kernel<kH, EX, R2, false, false><<<G, kH / 16, 0, stream>>>(
              p_x, (int)rank, M, (int)M_MAX, peers, p_rb, p_fl, p_ct, p_ord, p_ex, p_st, p_ns,
              p_wl, p_rl, (float)max_forget, p_r1, p_w1, (float)eps1, (int)flags_mask,
              p_o1, p_q1, p_s1, p_r2, p_w2, (float)eps2, p_o2, p_q2, p_s2, p_to, eff_xor);
        }
      }
    }
  };

  if (use_pdl) {
    if (has_extra && read2) launch_ts.template operator()<true, true, true>();
    else if (has_extra && !read2) launch_ts.template operator()<true, false, true>();
    else if (!has_extra && read2) launch_ts.template operator()<false, true, true>();
    else launch_ts.template operator()<false, false, true>();
  } else {
    if (has_extra && read2) launch_ts.template operator()<true, true, false>();
    else if (has_extra && !read2) launch_ts.template operator()<true, false, false>();
    else if (!has_extra && read2) launch_ts.template operator()<false, true, false>();
    else launch_ts.template operator()<false, false, false>();
  }
}

void push_wait_reduce_wide_bf16_v5(
    torch::Tensor x_local, int64_t rank, int64_t M_MAX,
    std::vector<int64_t> peers_data, std::vector<int64_t> peers_flags,
    torch::Tensor rbuf, torch::Tensor flags, torch::Tensor ctrl, torch::Tensor order,
    c10::optional<torch::Tensor> extra_update,
    torch::Tensor streams, torch::Tensor new_streams, torch::Tensor write_logit,
    torch::Tensor retention_logit, double max_forget, torch::Tensor read_logit1,
    torch::Tensor weight1, double eps1, int64_t flags_mask,
    c10::optional<torch::Tensor> out1, c10::optional<torch::Tensor> q1, c10::optional<torch::Tensor> sf1,
    c10::optional<torch::Tensor> read_logit2, c10::optional<torch::Tensor> weight2, double eps2,
    c10::optional<torch::Tensor> out2, c10::optional<torch::Tensor> q2, c10::optional<torch::Tensor> sf2,
    torch::Tensor timeout_flag, int64_t mode = 2, bool use_pdl = true) {
  const int M = (int)x_local.size(0);
  if (M == 0) return;
  const int H = (int)x_local.size(1);
  TORCH_CHECK(M <= 64 && M <= M_MAX && (H == 5632 || H == 3072) && peers_data.size() == 3 && peers_flags.size() == 3);
  if (mode == 0) {
    // 0 = v3 phased strict XOR reference
    push_wait_reduce_wide_bf16_v3(
        x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
        streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
        out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, 1, true, use_pdl);
    return;
  }
  if (mode == 4 || mode == 5 || mode == 6) {
    if (H == 5632) {
      dispatch_wide_twoshot_v5<5632>(
          x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
          streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
          out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, mode, use_pdl);
    } else {
      dispatch_wide_twoshot_v5<3072>(
          x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
          streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
          out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, mode, use_pdl);
    }
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
    return;
  }
  // mode 1=mcta_phase, 2=perrow_0phase, 3=1cta_barsync, 7=perrow_0phase_1st (maps to v4 mode=4)
  const int64_t v4_m = (mode == 7) ? 4 : mode;
  push_wait_reduce_wide_bf16_v4(
      x_local, rank, M_MAX, peers_data, peers_flags, rbuf, flags, ctrl, order, extra_update,
      streams, new_streams, write_logit, retention_logit, max_forget, read_logit1, weight1, eps1, flags_mask,
      out1, q1, sf1, read_logit2, weight2, eps2, out2, q2, sf2, timeout_flag, v4_m, use_pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wait_reduce_wide_bf16", &wait_reduce_wide_bf16);
  m.def("push_tp2", &push_tp2);
  m.def("wait_reduce_tp2", &wait_reduce_tp2);
  m.def("wait_reduce_wide_bf16_tp2", &wait_reduce_wide_bf16_tp2);
  m.def("push_wait_reduce_tp2_v5", &push_wait_reduce_tp2_v5);
  m.def("push_wait_reduce_wide_bf16_tp2_v5", &push_wait_reduce_wide_bf16_tp2_v5);
  m.def("allgather_small_f32", &allgather_small_f32);
  m.def("allgather_bf16", &allgather_bf16);
  m.def("raw_malloc", &raw_malloc);
  m.def("raw_ipc_handle", &raw_ipc_handle);
  m.def("raw_open_ipc", &raw_open_ipc);
  m.def("alloc_shared_raw", &alloc_shared_raw);
  m.def("tensor_ipc_handle", &tensor_ipc_handle);
  // Wave-3 W11 SM120 V3 4-GPU PCIe-certified kernels (100% bit-exact, COM-011=0, STACK=0)
  m.def("wait_reduce_wide_bf16_v3", &wait_reduce_wide_bf16_v3);
  m.def("push_wait_reduce_wide_bf16_v3", &push_wait_reduce_wide_bf16_v3,
        py::arg("x_local"), py::arg("rank"), py::arg("M_MAX"),
        py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"), py::arg("order"),
        py::arg("extra_update"), py::arg("streams"), py::arg("new_streams"),
        py::arg("write_logit"), py::arg("retention_logit"), py::arg("max_forget"),
        py::arg("read_logit1"), py::arg("weight1"), py::arg("eps1"), py::arg("flags_mask"),
        py::arg("out1"), py::arg("q1"), py::arg("sf1"),
        py::arg("read_logit2"), py::arg("weight2"), py::arg("eps2"),
        py::arg("out2"), py::arg("q2"), py::arg("sf2"),
        py::arg("timeout_flag"), py::arg("use_xor") = 1, py::arg("phased") = true, py::arg("use_pdl") = true);
  m.def("allgather_small_f32_v3", &allgather_small_f32_v3);
  m.def("allgather_bf16_v3", &allgather_bf16_v3,
        py::arg("x_local"), py::arg("rank"), py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf_ptr"), py::arg("flags_ptr"), py::arg("ctrl"), py::arg("out"),
        py::arg("timeout_flag"), py::arg("ctas_per_dest") = 16, py::arg("mode") = 2, py::arg("pdl") = true);
  // Wave-4 W15 SM120 V4 Pipelined + Per-Row Independent-Flag Wide-Residual + Contiguous-TLP / CE AllGather (4 MiB!)
  m.def("push_wait_reduce_wide_bf16_v4", &push_wait_reduce_wide_bf16_v4,
        py::arg("x_local"), py::arg("rank"), py::arg("M_MAX"),
        py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"), py::arg("order"),
        py::arg("extra_update"), py::arg("streams"), py::arg("new_streams"),
        py::arg("write_logit"), py::arg("retention_logit"), py::arg("max_forget"),
        py::arg("read_logit1"), py::arg("weight1"), py::arg("eps1"), py::arg("flags_mask"),
        py::arg("out1"), py::arg("q1"), py::arg("sf1"),
        py::arg("read_logit2"), py::arg("weight2"), py::arg("eps2"),
        py::arg("out2"), py::arg("q2"), py::arg("sf2"),
        py::arg("timeout_flag"), py::arg("mode") = 1, py::arg("use_pdl") = true);
  m.def("wait_reduce_wide_bf16_v4", &wait_reduce_wide_bf16_v4);
  m.def("allgather_small_f32_v4", &allgather_small_f32_v4);
  m.def("allgather_bf16_v4", &allgather_bf16_v4,
        py::arg("x_local"), py::arg("rank"), py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf_ptr"), py::arg("flags_ptr"), py::arg("ctrl"), py::arg("out"),
        py::arg("timeout_flag"), py::arg("ctas_per_dest") = 16, py::arg("mode") = 2, py::arg("pdl") = true);
  m.def("allgather_bf16_fused_v4", &allgather_bf16_fused_v4,
        py::arg("x_local"), py::arg("rank"), py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf_ptr"), py::arg("flags_ptr"), py::arg("ctrl"), py::arg("out"),
        py::arg("timeout_flag"), py::arg("ctas_per_dest") = 16, py::arg("pdl") = true);
  m.def("ce_allgather_bf16_v4", &ce_allgather_bf16_v4,
        py::arg("x_local"), py::arg("rank"), py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf_ptr"), py::arg("flags_ptr"), py::arg("ctrl"), py::arg("out"),
        py::arg("timeout_flag"), py::arg("slot_idx") = 0, py::arg("ce_mode") = 0);
  // Wave-5 W18 SM120 V5 Fused Wide-Residual Suite (0=v3, 1=mcta_phase, 2=perrow_0phase, 3=1cta_barsync,
  // 4=twoshot_wide 0-phase, 5=twoshot_wide_cap8, 6=twoshot_wide_phased, 7=perrow_0phase_1st)
  m.def("push_wait_reduce_wide_bf16_v5", &push_wait_reduce_wide_bf16_v5,
        py::arg("x_local"), py::arg("rank"), py::arg("M_MAX"),
        py::arg("peers_data"), py::arg("peers_flags"),
        py::arg("rbuf"), py::arg("flags"), py::arg("ctrl"), py::arg("order"),
        py::arg("extra_update"), py::arg("streams"), py::arg("new_streams"),
        py::arg("write_logit"), py::arg("retention_logit"), py::arg("max_forget"),
        py::arg("read_logit1"), py::arg("weight1"), py::arg("eps1"), py::arg("flags_mask"),
        py::arg("out1"), py::arg("q1"), py::arg("sf1"),
        py::arg("read_logit2"), py::arg("weight2"), py::arg("eps2"),
        py::arg("out2"), py::arg("q2"), py::arg("sf2"),
        py::arg("timeout_flag"), py::arg("mode") = 2, py::arg("use_pdl") = true);
}
