// SPDX-License-Identifier: Apache-2.0
// Target 2: SM120 High-Speed Kernels for NemoChonk-Flash-422B (4x / 2x / 1x PRO 6000)
//   1. sm120_bf16_argmax_1launch : 1-launch multi-CTA vectorized uint4 ordered-key atomicMax+atomicExch
//                                  (100% bit-exact vs torch.max(logits, dim=-1), zero memset, CUDA-graph safe!)
//   2. sm120_bf16_argmax_pdl     : 2-stage PDL variant for direct AB/BA comparison
//   3. sm120_rms_norm_bf16       : SM120 register-cached vectorized uint4 warp-shuffle RMSNorm (H=1536, 5632)
//   4. sm120_embed_uva_bf16      : Unrolled multi-CTA/in-flight-PCIe UVA BF16 embedding gather

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

namespace sm120_t2 {

constexpr int kMaxRows = 256;

// Map raw BF16 bits to strictly order-preserving uint16 key:
//   -NaN / +NaN -> 0xFFFF (matches PyTorch NaN propagation in max)
//   -0.0 (0x8000) -> canonicalized to +0.0 (0x0000 -> 0x8000)
//   neg finite/-inf -> ~u & 0xFFFF (0x007F .. 0x7FFF)
//   pos finite/+inf -> u ^ 0x8000  (0x8000 .. 0xFF80)
__device__ __forceinline__ uint32_t bf16_to_ordered_key(uint16_t u) {
  if ((u & 0x7FFFu) > 0x7F80u) return 0xFFFFu;  // NaN wins
  if (u == 0x8000u) u = 0u;                     // -0.0 == +0.0
  return (u & 0x8000u) ? ((~static_cast<uint32_t>(u)) & 0xFFFFu) : (static_cast<uint32_t>(u) ^ 0x8000u);
}

// Pack (ordered_key, ~idx) into uint64 so higher key wins, and on tie LOWER idx wins!
__device__ __forceinline__ uint64_t pack_key_idx(uint16_t bf16_bits, uint32_t idx) {
  const uint64_t k = static_cast<uint64_t>(bf16_to_ordered_key(bf16_bits));
  return (k << 32) | static_cast<uint64_t>(~idx);
}

__device__ __forceinline__ uint64_t u64_max(uint64_t a, uint64_t b) {
  return (a > b) ? a : b;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t v) {
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(0xffffffffu, lo, sh);
    hi = __shfl_xor_sync(0xffffffffu, hi, sh);
    uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
    v = u64_max(v, other);
  }
  return v;
}

// ============================================================================
// 1A. 1-Launch Multi-CTA BF16 Argmax (atomicMax + atomicExch last-CTA-wins)
//     Grid: (G, M, 1), Block: (256, 1, 1)
//     Zero cudaMemset needed; 100% CUDA-Graph safe across unlimited replays!
// ============================================================================
template <bool WRITE_PAIR>
__global__ void __launch_bounds__(256, 4)
bf16_argmax_1launch_kernel(
    const __nv_bfloat16* __restrict__ logits,  // [M, V] contiguous
    int64_t V,
    int64_t vocab_start,
    float* __restrict__ out_val,               // [M] f32 (optional if WRITE_PAIR)
    int64_t* __restrict__ out_idx,             // [M] i64 (optional if WRITE_PAIR)
    float* __restrict__ out_pair,              // [M, 2] f32 (used if WRITE_PAIR)
    unsigned long long* __restrict__ g_best,   // [M] zero-initialized once
    uint32_t* __restrict__ g_cnt) {            // [M] zero-initialized once
  const int row = blockIdx.y;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int gid = blockIdx.x * blockDim.x + tid;
  const int stride_u4 = G * blockDim.x;

  const __nv_bfloat16* row_ptr = logits + (int64_t)row * V;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0);
  uint64_t best = 0ull;
  if (aligned16) {
    const uint4* row_u4 = reinterpret_cast<const uint4*>(row_ptr);
    const int64_t n_u4 = V >> 3;  // V / 8
    for (int64_t c = gid; c < n_u4; c += stride_u4) {
      const uint4 v = row_u4[c];
      const uint32_t base = static_cast<uint32_t>(c << 3);
      const uint32_t w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w0 & 0xFFFFu), base + 0));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w0 >> 16),     base + 1));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w1 & 0xFFFFu), base + 2));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w1 >> 16),     base + 3));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w2 & 0xFFFFu), base + 4));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w2 >> 16),     base + 5));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w3 & 0xFFFFu), base + 6));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w3 >> 16),     base + 7));
    }
    if (blockIdx.x == 0) {
      const int64_t i = (n_u4 << 3) + tid;
      if (i < V) {
        best = u64_max(best, pack_key_idx(*reinterpret_cast<const uint16_t*>(row_ptr + i), static_cast<uint32_t>(i)));
      }
    }
  } else {
    for (int64_t i = gid; i < V; i += stride_u4) {
      best = u64_max(best, pack_key_idx(*reinterpret_cast<const uint16_t*>(row_ptr + i), static_cast<uint32_t>(i)));
    }
  }

  best = warp_reduce_max_u64(best);
  __shared__ uint64_t s_warp[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_warp[warp] = best;
  __syncthreads();

  if (warp == 0) {
    uint64_t v = (lane < 8) ? s_warp[lane] : 0ull;
    v = warp_reduce_max_u64(v);
    if (lane == 0) {
      if (G == 1) {
        const uint32_t idx = ~static_cast<uint32_t>(v);
        const float val = __bfloat162float(row_ptr[idx]);
        if constexpr (WRITE_PAIR) {
          out_pair[row * 2 + 0] = val;
          out_pair[row * 2 + 1] = static_cast<float>(static_cast<int64_t>(idx) + vocab_start);
        } else {
          out_val[row] = val;
          out_idx[row] = static_cast<int64_t>(idx) + vocab_start;
        }
      } else {
        atomicMax(&g_best[row], static_cast<unsigned long long>(v));
        __threadfence();
        const uint32_t done = atomicAdd(&g_cnt[row], 1u) + 1u;
        if (done == static_cast<uint32_t>(G)) {
          const uint64_t final_p = static_cast<uint64_t>(atomicExch(&g_best[row], 0ull));
          atomicExch(&g_cnt[row], 0u);
          const uint32_t idx = ~static_cast<uint32_t>(final_p);
          const float val = __bfloat162float(row_ptr[idx]);
          if constexpr (WRITE_PAIR) {
            out_pair[row * 2 + 0] = val;
            out_pair[row * 2 + 1] = static_cast<float>(static_cast<int64_t>(idx) + vocab_start);
          } else {
            out_val[row] = val;
            out_idx[row] = static_cast<int64_t>(idx) + vocab_start;
          }
        }
      }
    }
  }
}

// ============================================================================
// 1B. 2-Stage PDL BF16 Argmax (for direct comparison vs 1-launch)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
bf16_argmax_stage1_pdl_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t V,
    uint64_t* __restrict__ partials) {  // [M, G]
  const int row = blockIdx.y;
  const int G = gridDim.x;
  const int tid = threadIdx.x;
  const int gid = blockIdx.x * blockDim.x + tid;
  const int stride_u4 = G * blockDim.x;

  const __nv_bfloat16* row_ptr = logits + (int64_t)row * V;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0);
  uint64_t best = 0ull;
  if (aligned16) {
    const uint4* row_u4 = reinterpret_cast<const uint4*>(row_ptr);
    const int64_t n_u4 = V >> 3;
    for (int64_t c = gid; c < n_u4; c += stride_u4) {
      const uint4 v = row_u4[c];
      const uint32_t base = static_cast<uint32_t>(c << 3);
      const uint32_t w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w0 & 0xFFFFu), base + 0));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w0 >> 16),     base + 1));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w1 & 0xFFFFu), base + 2));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w1 >> 16),     base + 3));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w2 & 0xFFFFu), base + 4));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w2 >> 16),     base + 5));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w3 & 0xFFFFu), base + 6));
      best = u64_max(best, pack_key_idx(static_cast<uint16_t>(w3 >> 16),     base + 7));
    }
    if (blockIdx.x == 0) {
      const int64_t i = (n_u4 << 3) + tid;
      if (i < V) {
        best = u64_max(best, pack_key_idx(*reinterpret_cast<const uint16_t*>(row_ptr + i), static_cast<uint32_t>(i)));
      }
    }
  } else {
    for (int64_t i = gid; i < V; i += stride_u4) {
      best = u64_max(best, pack_key_idx(*reinterpret_cast<const uint16_t*>(row_ptr + i), static_cast<uint32_t>(i)));
    }
  }
  best = warp_reduce_max_u64(best);
  __shared__ uint64_t s_warp[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) s_warp[warp] = best;
  __syncthreads();

  if (warp == 0) {
    uint64_t v = (lane < 8) ? s_warp[lane] : 0ull;
    v = warp_reduce_max_u64(v);
    if (lane == 0) {
      asm volatile("griddepcontrol.launch_dependents;");
      partials[(int64_t)row * G + blockIdx.x] = v;
    }
  }
}

__global__ void __launch_bounds__(128, 8)
bf16_argmax_stage2_pdl_kernel(
    uint64_t* partials,  // NON-const NON-restrict for COM-007!
    const __nv_bfloat16* __restrict__ logits,
    int64_t V,
    int G,
    int64_t vocab_start,
    float* __restrict__ out_val,
    int64_t* __restrict__ out_idx) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint64_t v = (tid < G) ? partials[(int64_t)row * G + tid] : 0ull;
  v = warp_reduce_max_u64(v);
  __shared__ uint64_t s_w[4];
  if ((tid & 31) == 0) s_w[tid >> 5] = v;
  __syncthreads();
  if (tid < 32) {
    uint64_t r = (tid < 4) ? s_w[tid] : 0ull;
    r = warp_reduce_max_u64(r);
    if (tid == 0) {
      const uint32_t idx = ~static_cast<uint32_t>(r);
      out_val[row] = __bfloat162float(logits[(int64_t)row * V + idx]);
      out_idx[row] = static_cast<int64_t>(idx) + vocab_start;
    }
  }
}

// ============================================================================
// 2. SM120 Fast Register-Cached Warp-Shuffle RMSNorm (H=1536, H=5632, general)
//    - Loads x AND weight ONCE in uint4 (8 BF16), keeps in registers!
//    - Zero CUB BlockReduce overhead: 1 warp-shuffle + single 1-barrier reduce
//    - For H=1536 with 32 threads (1 warp): ZERO __syncthreads(), ZERO SMEM!
// ============================================================================
template <int THREADS, int UNROLL_U4>
__global__ void __launch_bounds__(THREADS, 4)
rms_norm_bf16_reg_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    float eps,
    int H) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_u4 = H >> 3;

  const uint4* x_row = reinterpret_cast<const uint4*>(inp + (int64_t)row * H);
  const uint4* w_row = reinterpret_cast<const uint4*>(weight);
  uint4* o_row = reinterpret_cast<uint4*>(out + (int64_t)row * H);

  uint4 xv[UNROLL_U4];
  uint4 wv[UNROLL_U4];
  float sum_sq = 0.0f;

#pragma unroll
  for (int u = 0; u < UNROLL_U4; ++u) {
    const int c = tid + u * THREADS;
    if (c < n_u4) {
      xv[u] = x_row[c];
      wv[u] = __ldg(w_row + c);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[u].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[u].y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[u].z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv[u].w));
      sum_sq = fmaf(f0.x, f0.x, sum_sq);
      sum_sq = fmaf(f0.y, f0.y, sum_sq);
      sum_sq = fmaf(f1.x, f1.x, sum_sq);
      sum_sq = fmaf(f1.y, f1.y, sum_sq);
      sum_sq = fmaf(f2.x, f2.x, sum_sq);
      sum_sq = fmaf(f2.y, f2.y, sum_sq);
      sum_sq = fmaf(f3.x, f3.x, sum_sq);
      sum_sq = fmaf(f3.y, f3.y, sum_sq);
    }
  }

  // Warp reduction
#pragma unroll
  for (int sh = 16; sh >= 1; sh >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, sh);
  }

  float inv_rms;
  if constexpr (THREADS == 32) {
    inv_rms = rsqrtf(sum_sq / static_cast<float>(H) + eps);
  } else {
    constexpr int kWarps = THREADS / 32;
    __shared__ float s_w[kWarps];
    __shared__ float s_inv;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
      float s = (lane < kWarps) ? s_w[lane] : 0.0f;
#pragma unroll
      for (int sh = 16; sh >= 1; sh >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, sh);
      }
      if (lane == 0) s_inv = rsqrtf(s / static_cast<float>(H) + eps);
    }
    __syncthreads();
    inv_rms = s_inv;
  }

#pragma unroll
  for (int u = 0; u < UNROLL_U4; ++u) {
    const int c = tid + u * THREADS;
    if (c < n_u4) {
      auto norm_pair = [&](uint32_t xb, uint32_t wb) -> uint32_t {
        const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb));
        const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wb));
        const __nv_bfloat162 res = __floats2bfloat162_rn(fx.x * inv_rms * fw.x, fx.y * inv_rms * fw.y);
        return *reinterpret_cast<const uint32_t*>(&res);
      };
      uint4 ov;
      ov.x = norm_pair(xv[u].x, wv[u].x);
      ov.y = norm_pair(xv[u].y, wv[u].y);
      ov.z = norm_pair(xv[u].z, wv[u].z);
      ov.w = norm_pair(xv[u].w, wv[u].w);
      o_row[c] = ov;
    }
  }
}

// ============================================================================
// 3. SM120 Optimized UVA BF16 Embedding Lookup (flash_uva_embed_opt)
//    - Variants:
//      (a) Full-row single-wave CTA (blk=704 for H=5632 -> 1 PCIe RTT instead of 3!)
//      (b) Multi-CTA split per token (grid=(M*splits), blk=192 -> 4 SMs fire PCIe reads!)
//      (c) Unrolled 3x in-flight loads before stores (blk=256)
// ============================================================================
__global__ void __launch_bounds__(704, 1)
embed_uva_bf16_1wave_kernel(
    const int64_t* __restrict__ ids,
    const uint4* __restrict__ table_uva,
    uint4* __restrict__ out,
    int64_t vocab_size,
    int64_t row_u4) {
  const int64_t tok = blockIdx.x;
  const int64_t c = threadIdx.x;
  if (c >= row_u4) return;
  const int64_t idx = ids[tok];
  uint4 val = make_uint4(0, 0, 0, 0);
  if (idx >= 0 && idx < vocab_size) {
    val = table_uva[idx * row_u4 + c];
  }
  out[tok * row_u4 + c] = val;
}

__global__ void __launch_bounds__(512, 2)
embed_uva_bf16_split_kernel(
    const int64_t* __restrict__ ids,
    const uint4* __restrict__ table_uva,
    uint4* __restrict__ out,
    int64_t vocab_size,
    int64_t row_u4,
    int splits) {
  const int64_t tok = blockIdx.x / splits;
  const int sp = blockIdx.x % splits;
  const int64_t chunk = (row_u4 + splits - 1) / splits;
  const int64_t c0 = sp * chunk;
  const int64_t c = c0 + threadIdx.x;
  if (c >= row_u4 || c >= c0 + chunk) return;
  const int64_t idx = ids[tok];
  uint4 val = make_uint4(0, 0, 0, 0);
  if (idx >= 0 && idx < vocab_size) {
    val = table_uva[idx * row_u4 + c];
  }
  out[tok * row_u4 + c] = val;
}

__global__ void __launch_bounds__(256, 4)
embed_uva_bf16_unroll3_kernel(
    const int64_t* __restrict__ ids,
    const uint4* __restrict__ table_uva,
    uint4* __restrict__ out,
    int64_t vocab_size,
    int64_t row_u4) {
  const int64_t tok = blockIdx.x;
  const int64_t idx = ids[tok];
  const int tid = threadIdx.x;
  uint4* dst = out + tok * row_u4;
  if (idx < 0 || idx >= vocab_size) {
    uint4 z = make_uint4(0, 0, 0, 0);
    if (tid < row_u4) dst[tid] = z;
    if (tid + 256 < row_u4) dst[tid + 256] = z;
    if (tid + 512 < row_u4) dst[tid + 512] = z;
    return;
  }
  const uint4* src = table_uva + idx * row_u4;
  // Issue all 3 PCIe loads before storing so they overlap in flight!
  uint4 v0 = (tid < row_u4) ? src[tid] : make_uint4(0, 0, 0, 0);
  uint4 v1 = (tid + 256 < row_u4) ? src[tid + 256] : make_uint4(0, 0, 0, 0);
  uint4 v2 = (tid + 512 < row_u4) ? src[tid + 512] : make_uint4(0, 0, 0, 0);
  if (tid < row_u4) dst[tid] = v0;
  if (tid + 256 < row_u4) dst[tid + 256] = v1;
  if (tid + 512 < row_u4) dst[tid + 512] = v2;
}

// Persistent static zero-init workspace for argmax
struct ArgmaxState {
  torch::Tensor g_best;    // [kMaxRows] int64 (u64)
  torch::Tensor g_cnt;     // [kMaxRows] int32 (u32)
  torch::Tensor partials;  // [kMaxRows, 128] int64 (u64)
};

static ArgmaxState& get_argmax_state(const torch::Device& dev) {
  static ArgmaxState st;
  if (!st.g_best.defined() || st.g_best.device() != dev) {
    st.g_best = torch::zeros({kMaxRows}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    st.g_cnt = torch::zeros({kMaxRows}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    st.partials = torch::empty({kMaxRows, 128}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  }
  return st;
}

}  // namespace sm120_t2

std::tuple<torch::Tensor, torch::Tensor> sm120_bf16_argmax_1launch(
    torch::Tensor logits,
    int64_t vocab_start,
    int grid_x_opt,
    c10::optional<torch::Tensor> out_val_opt,
    c10::optional<torch::Tensor> out_idx_opt) {
  using namespace sm120_t2;
  TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kBFloat16 && logits.is_contiguous());
  const int M = (int)logits.size(0);
  const int64_t V = logits.size(1);
  TORCH_CHECK(M <= kMaxRows);

  auto out_val = out_val_opt.has_value() ? *out_val_opt : torch::empty({M}, logits.options().dtype(torch::kFloat32));
  auto out_idx = out_idx_opt.has_value() ? *out_idx_opt : torch::empty({M}, logits.options().dtype(torch::kInt64));
  if (M == 0) return {out_val, out_idx};

  const c10::cuda::OptionalCUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  auto& st = get_argmax_state(logits.device());

  int G = grid_x_opt;
  if (G <= 0) {
    // 1 uint4 load/thread = 2048 elems/CTA -> 32 CTAs for 65536, 64 for 131072, 128 for 262144
    G = static_cast<int>((V + 2047) / 2048);
    if (G < 1) G = 1;
    if (G > 128) G = 128;
    // Cap total CTAs to ~192
    while (G * M > 192 && G > 8) G >>= 1;
  }

  dim3 grid(G, M, 1);
  bf16_argmax_1launch_kernel<false><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
      V, vocab_start,
      out_val.data_ptr<float>(), out_idx.data_ptr<int64_t>(), nullptr,
      reinterpret_cast<unsigned long long*>(st.g_best.data_ptr<int64_t>()),
      reinterpret_cast<uint32_t*>(st.g_cnt.data_ptr<int32_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out_val, out_idx};
}

torch::Tensor sm120_bf16_argmax_pair(
    torch::Tensor logits,
    int64_t vocab_start,
    int grid_x_opt,
    c10::optional<torch::Tensor> out_pair_opt) {
  using namespace sm120_t2;
  TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kBFloat16 && logits.is_contiguous());
  const int M = (int)logits.size(0);
  const int64_t V = logits.size(1);
  TORCH_CHECK(M <= kMaxRows);
  auto out_pair = out_pair_opt.has_value() ? *out_pair_opt : torch::empty({M, 2}, logits.options().dtype(torch::kFloat32));
  if (M == 0) return out_pair;

  const c10::cuda::OptionalCUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  auto& st = get_argmax_state(logits.device());
  int G = grid_x_opt > 0 ? grid_x_opt : std::min<int>(128, std::max<int>(1, (int)((V + 2047) / 2048)));
  while (G * M > 192 && G > 8) G >>= 1;

  bf16_argmax_1launch_kernel<true><<<dim3(G, M, 1), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
      V, vocab_start, nullptr, nullptr, out_pair.data_ptr<float>(),
      reinterpret_cast<unsigned long long*>(st.g_best.data_ptr<int64_t>()),
      reinterpret_cast<uint32_t*>(st.g_cnt.data_ptr<int32_t>()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_pair;
}

std::tuple<torch::Tensor, torch::Tensor> sm120_bf16_argmax_pdl(
    torch::Tensor logits,
    int64_t vocab_start,
    int grid_x_opt,
    c10::optional<torch::Tensor> out_val_opt,
    c10::optional<torch::Tensor> out_idx_opt) {
  using namespace sm120_t2;
  TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kBFloat16 && logits.is_contiguous());
  const int M = (int)logits.size(0);
  const int64_t V = logits.size(1);
  auto out_val = out_val_opt.has_value() ? *out_val_opt : torch::empty({M}, logits.options().dtype(torch::kFloat32));
  auto out_idx = out_idx_opt.has_value() ? *out_idx_opt : torch::empty({M}, logits.options().dtype(torch::kInt64));
  const c10::cuda::OptionalCUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  auto& st = get_argmax_state(logits.device());

  int G = grid_x_opt > 0 ? std::min(grid_x_opt, 128) : std::min<int>(128, std::max<int>(1, (int)((V + 2047) / 2048)));
  uint64_t* part_p = reinterpret_cast<uint64_t*>(st.partials.data_ptr<int64_t>());
  const __nv_bfloat16* log_p = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr());

  bf16_argmax_stage1_pdl_kernel<<<dim3(G, M, 1), 256, 0, stream>>>(log_p, V, part_p);

  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(M, 1, 1);
  cfg.blockDim = dim3(128, 1, 1);
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  float* ov_p = out_val.data_ptr<float>();
  int64_t* oi_p = out_idx.data_ptr<int64_t>();
  void* args[] = {&part_p, (void*)&log_p, (void*)&V, &G, &vocab_start, &ov_p, &oi_p};
  TORCH_CHECK(cudaLaunchKernelExC(&cfg, (const void*)bf16_argmax_stage2_pdl_kernel, args) == cudaSuccess);
  return {out_val, out_idx};
}

void sm120_rms_norm_bf16(torch::Tensor out, torch::Tensor inp, torch::Tensor weight, double eps, int mode) {
  using namespace sm120_t2;
  const int M = (int)inp.size(0);
  const int H = (int)inp.size(1);
  const c10::cuda::OptionalCUDAGuard guard(inp.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto* x = reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr());
  auto* w = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
  const float feps = static_cast<float>(eps);

  if (H == 1536) {
    if (mode == 32)       rms_norm_bf16_reg_kernel<32, 6><<<M, 32, 0, stream>>>(o, x, w, feps, H);
    else if (mode == 64)  rms_norm_bf16_reg_kernel<64, 3><<<M, 64, 0, stream>>>(o, x, w, feps, H);
    else if (mode == 96)  rms_norm_bf16_reg_kernel<96, 2><<<M, 96, 0, stream>>>(o, x, w, feps, H);
    else                  rms_norm_bf16_reg_kernel<192, 1><<<M, 192, 0, stream>>>(o, x, w, feps, H);
  } else if (H == 5632) {
    if (mode == 128)      rms_norm_bf16_reg_kernel<128, 6><<<M, 128, 0, stream>>>(o, x, w, feps, H);
    else if (mode == 256) rms_norm_bf16_reg_kernel<256, 3><<<M, 256, 0, stream>>>(o, x, w, feps, H);
    else if (mode == 352) rms_norm_bf16_reg_kernel<352, 2><<<M, 352, 0, stream>>>(o, x, w, feps, H);
    else                  rms_norm_bf16_reg_kernel<704, 1><<<M, 704, 0, stream>>>(o, x, w, feps, H);
  } else {
    TORCH_CHECK(false, "Unsupported H=", H);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void sm120_embed_uva_bf16(torch::Tensor ids, int64_t table_uva_ptr, int64_t vocab_size, int64_t hidden_size,
                          torch::Tensor out, int mode, int splits) {
  using namespace sm120_t2;
  const int64_t M = ids.numel();
  const int64_t row_u4 = hidden_size / 8;
  const c10::cuda::OptionalCUDAGuard guard(ids.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const uint4* tbl = reinterpret_cast<const uint4*>(table_uva_ptr);
  uint4* dst = reinterpret_cast<uint4*>(out.data_ptr());
  const int64_t* idp = ids.data_ptr<int64_t>();

  if (mode == 1) {
    embed_uva_bf16_1wave_kernel<<<(unsigned)M, (unsigned)row_u4, 0, stream>>>(idp, tbl, dst, vocab_size, row_u4);
  } else if (mode == 2) {
    const int chunk = (int)((row_u4 + splits - 1) / splits);
    const int blk = ((chunk + 31) / 32) * 32;
    embed_uva_bf16_split_kernel<<<(unsigned)(M * splits), blk, 0, stream>>>(idp, tbl, dst, vocab_size, row_u4, splits);
  } else {
    embed_uva_bf16_unroll3_kernel<<<(unsigned)M, 256, 0, stream>>>(idp, tbl, dst, vocab_size, row_u4);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void warmup_argmax_state() {
  sm120_t2::get_argmax_state(torch::Device(torch::kCUDA, c10::cuda::current_device()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm120_bf16_argmax_1launch", &sm120_bf16_argmax_1launch,
        py::arg("logits"), py::arg("vocab_start") = 0, py::arg("grid_x") = 0,
        py::arg("out_val") = py::none(), py::arg("out_idx") = py::none());
  m.def("sm120_bf16_argmax_pair", &sm120_bf16_argmax_pair,
        py::arg("logits"), py::arg("vocab_start") = 0, py::arg("grid_x") = 0,
        py::arg("out_pair") = py::none());
  m.def("sm120_bf16_argmax_pdl", &sm120_bf16_argmax_pdl,
        py::arg("logits"), py::arg("vocab_start") = 0, py::arg("grid_x") = 0,
        py::arg("out_val") = py::none(), py::arg("out_idx") = py::none());
  m.def("sm120_rms_norm_bf16", &sm120_rms_norm_bf16,
        py::arg("out"), py::arg("inp"), py::arg("weight"), py::arg("eps"), py::arg("mode") = 0);
  m.def("sm120_embed_uva_bf16", &sm120_embed_uva_bf16,
        py::arg("ids"), py::arg("table_uva_ptr"), py::arg("vocab_size"), py::arg("hidden_size"),
        py::arg("out"), py::arg("mode") = 1, py::arg("splits") = 4);
  m.def("warmup_argmax_state", &warmup_argmax_state);
}
