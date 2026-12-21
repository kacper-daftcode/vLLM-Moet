// SPDX-License-Identifier: Apache-2.0
// Quick-win SM120 256-bit v8 BF16 RMSNorm (H=1536, H=5632) & LayerNorm (H=5632, cvt.rn.bf16x2)!
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace sm120_norms_v2 {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
  return v;
}

__device__ __forceinline__ void ld_v8_ca(const void* ptr, uint32_t r[8]) {
  asm volatile(
      "ld.global.ca.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]),
        "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7])
      : "l"(ptr));
}

__device__ __forceinline__ void st_v8_wb(void* ptr, const uint32_t r[8]) {
  asm volatile(
      "st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
      :: "l"(ptr),
         "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]),
         "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]));
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

// 1. 256-bit v8 RMSNorm (`THREADS=96, H=1536` -> 3 warps, 1 LDG.256!; `THREADS=32, H=1536` -> 1 warp, 0 SMEM, 0 sync!;
//                        `THREADS=352, H=5632` -> 11 warps, 1 LDG.256 vs r12's 704t!)
template <int THREADS, int UNROLL_V8, int H>
__global__ void __launch_bounds__(THREADS, (THREADS <= 96) ? 8 : 4)
rms_norm_v8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    float eps) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const char* x_row = reinterpret_cast<const char*>(inp + (int64_t)row * H);
  const char* w_row = reinterpret_cast<const char*>(weight);
  char* o_row = reinterpret_cast<char*>(out + (int64_t)row * H);

  uint32_t xv[UNROLL_V8][8];
  uint32_t wv[UNROLL_V8][8];
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

#pragma unroll
  for (int u = 0; u < UNROLL_V8; ++u) {
    const int off = (tid + u * THREADS) << 5;
    ld_v8_ca(x_row + off, xv[u]);
    ld_v8_ca(w_row + off, wv[u]);
  }
#pragma unroll
  for (int u = 0; u < UNROLL_V8; ++u) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      float a0 = __uint_as_float((xv[u][i + 0] & 0xFFFFu) << 16);
      float a1 = __uint_as_float(xv[u][i + 0] & 0xFFFF0000u);
      float a2 = __uint_as_float((xv[u][i + 1] & 0xFFFFu) << 16);
      float a3 = __uint_as_float(xv[u][i + 1] & 0xFFFF0000u);
      s0 = fmaf(a0, a0, s0); s1 = fmaf(a1, a1, s1);
      s2 = fmaf(a2, a2, s2); s3 = fmaf(a3, a3, s3);
    }
  }
  float wsum = warp_sum((s0 + s1) + (s2 + s3));
  constexpr float kInvH = 1.0f / (float)H;
  float inv_rms;
  if constexpr (THREADS == 32) {
    inv_rms = rsqrtf(fmaf(wsum, kInvH, eps));
  } else {
    constexpr int kWarps = THREADS / 32;
    __shared__ float s_w[kWarps];
    __shared__ float s_inv;
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_w[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
      float s = (lane < kWarps) ? s_w[lane] : 0.0f;
      s = warp_sum(s);
      if (lane == 0) s_inv = rsqrtf(fmaf(s, kInvH, eps));
    }
    __syncthreads();
    inv_rms = s_inv;
  }

#pragma unroll
  for (int u = 0; u < UNROLL_V8; ++u) {
    uint32_t ov[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float x0 = __uint_as_float((xv[u][i] & 0xFFFFu) << 16);
      float x1 = __uint_as_float(xv[u][i] & 0xFFFF0000u);
      float w0 = __uint_as_float((wv[u][i] & 0xFFFFu) << 16);
      float w1 = __uint_as_float(wv[u][i] & 0xFFFF0000u);
      ov[i] = pack_f2_bf16x2(x0 * inv_rms * w0, x1 * inv_rms * w1);
    }
    st_v8_wb(o_row + ((tid + u * THREADS) << 5), ov);
  }
}

// 1b. 1-warp zero-SMEM zero-sync 128-bit RMSNorm for Nano H_latent=768 (32 lanes x 3 uint4 = 768 BF16)
__global__ void __launch_bounds__(32, 16)
rms_norm_h768_1w_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    float eps) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const uint4* x4 = reinterpret_cast<const uint4*>(inp + (int64_t)row * 768);
  const uint4* w4 = reinterpret_cast<const uint4*>(weight);
  uint4* o4 = reinterpret_cast<uint4*>(out + (int64_t)row * 768);
  uint4 xv[3], wv[3];
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    xv[u] = x4[lane + u * 32];
    wv[u] = w4[lane + u * 32];
  }
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const uint32_t r[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      float a0 = __uint_as_float((r[i] & 0xFFFFu) << 16);
      float a1 = __uint_as_float(r[i] & 0xFFFF0000u);
      float a2 = __uint_as_float((r[i + 1] & 0xFFFFu) << 16);
      float a3 = __uint_as_float(r[i + 1] & 0xFFFF0000u);
      s0 = fmaf(a0, a0, s0); s1 = fmaf(a1, a1, s1);
      s2 = fmaf(a2, a2, s2); s3 = fmaf(a3, a3, s3);
    }
  }
  float inv_rms = rsqrtf(fmaf(warp_sum((s0 + s1) + (s2 + s3)), 1.0f / 768.0f, eps));
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const uint32_t rx[4] = {xv[u].x, xv[u].y, xv[u].z, xv[u].w};
    const uint32_t rw[4] = {wv[u].x, wv[u].y, wv[u].z, wv[u].w};
    uint32_t ro[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float x0 = __uint_as_float((rx[i] & 0xFFFFu) << 16);
      float x1 = __uint_as_float(rx[i] & 0xFFFF0000u);
      float w0 = __uint_as_float((rw[i] & 0xFFFFu) << 16);
      float w1 = __uint_as_float(rw[i] & 0xFFFF0000u);
      ro[i] = pack_f2_bf16x2(x0 * inv_rms * w0, x1 * inv_rms * w1);
    }
    o4[lane + u * 32] = make_uint4(ro[0], ro[1], ro[2], ro[3]);
  }
}

// 2. Upgraded BF16 LayerNorm (H=5632 352t & H=3072 192t, `cvt.rn.bf16x2.f32`, 0 spills, `st.global.wb.v8`!)
template <int kH, int kThreads>
__global__ void __launch_bounds__(kThreads, 4)
ln_v8_v3_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  constexpr float kInvH = 1.0f / (float)kH;
  constexpr int kWarps = kThreads / 32;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int off = tid << 5;

  uint32_t rx[8], rw[8], rb[8];
  ld_v8_ca(reinterpret_cast<const char*>(x + (int64_t)row * kH) + off, rx);
  ld_v8_ca(reinterpret_cast<const char*>(weight) + off, rw);
  ld_v8_ca(reinterpret_cast<const char*>(bias) + off, rb);

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    float a0 = __uint_as_float((rx[i + 0] & 0xFFFFu) << 16);
    float a1 = __uint_as_float(rx[i + 0] & 0xFFFF0000u);
    float a2 = __uint_as_float((rx[i + 1] & 0xFFFFu) << 16);
    float a3 = __uint_as_float(rx[i + 1] & 0xFFFF0000u);
    s0 += a0; s1 += a1; s2 += a2; s3 += a3;
    q0 = fmaf(a0, a0, q0); q1 = fmaf(a1, a1, q1);
    q2 = fmaf(a2, a2, q2); q3 = fmaf(a3, a3, q3);
  }
  float wsum = warp_sum((s0 + s1) + (s2 + s3));
  float wsq  = warp_sum((q0 + q1) + (q2 + q3));
  __shared__ float s_sum[16], s_sq[16];
  if (lane == 0) { s_sum[warp] = wsum; s_sq[warp] = wsq; }
  __syncthreads();
  if (warp == 0) {
    float vs = (lane < kWarps) ? s_sum[lane] : 0.0f;
    float vq = (lane < kWarps) ? s_sq[lane] : 0.0f;
    vs = warp_sum(vs); vq = warp_sum(vq);
    if (lane == 0) {
      float mean = vs * kInvH;
      float var = fmaxf(vq * kInvH - mean * mean, 0.0f);
      s_sum[12] = mean;
      s_sq[12] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[12];
  const float rstd = s_sq[12];
  uint32_t ro[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float x0 = __uint_as_float((rx[i] & 0xFFFFu) << 16);
    float x1 = __uint_as_float(rx[i] & 0xFFFF0000u);
    float w0 = __uint_as_float((rw[i] & 0xFFFFu) << 16);
    float w1 = __uint_as_float(rw[i] & 0xFFFF0000u);
    float b0 = __uint_as_float((rb[i] & 0xFFFFu) << 16);
    float b1 = __uint_as_float(rb[i] & 0xFFFF0000u);
    ro[i] = pack_f2_bf16x2(fmaf((x0 - mean) * rstd, w0, b0), fmaf((x1 - mean) * rstd, w1, b1));
  }
  st_v8_wb(reinterpret_cast<char*>(out + (int64_t)row * kH) + off, ro);
}

}  // namespace sm120_norms_v2

void rms_norm_v8(torch::Tensor out, torch::Tensor inp, torch::Tensor w, double eps, int mode) {
  const int M = (int)inp.size(0), H = (int)inp.size(1);
  auto s = c10::cuda::getCurrentCUDAStream().stream();
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* x = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  if (H == 1536) {
    if (mode == 32) sm120_norms_v2::rms_norm_v8_kernel<32, 3, 1536><<<M, 32, 0, s>>>(o, x, wp, (float)eps);
    else            sm120_norms_v2::rms_norm_v8_kernel<96, 1, 1536><<<M, 96, 0, s>>>(o, x, wp, (float)eps);
  } else if (H == 3072) {
    sm120_norms_v2::rms_norm_v8_kernel<192, 1, 3072><<<M, 192, 0, s>>>(o, x, wp, (float)eps);
  } else if (H == 768) {
    sm120_norms_v2::rms_norm_h768_1w_kernel<<<M, 32, 0, s>>>(o, x, wp, (float)eps);
  } else {
    sm120_norms_v2::rms_norm_v8_kernel<352, 1, 5632><<<M, 352, 0, s>>>(o, x, wp, (float)eps);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void layernorm_v3(torch::Tensor out, torch::Tensor inp, torch::Tensor w, torch::Tensor b, double eps) {
  const int M = (int)inp.size(0), H = (int)inp.size(1);
  auto s = c10::cuda::getCurrentCUDAStream().stream();
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
  auto* bp = reinterpret_cast<const __nv_bfloat16*>(b.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if (H == 3072) {
    sm120_norms_v2::ln_v8_v3_kernel<3072, 192><<<M, 192, 0, s>>>(xp, wp, bp, op, (float)eps);
  } else {
    sm120_norms_v2::ln_v8_v3_kernel<5632, 352><<<M, 352, 0, s>>>(xp, wp, bp, op, (float)eps);
  }
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm_v8", &rms_norm_v8);
  m.def("layernorm_v3", &layernorm_v3);
}
