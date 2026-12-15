// Small-M BF16 GEMM for sm_120 that reproduces cuBLAS's tensor-core results bit for bit (DeepSeek-V4.1 decode).
//
//   out[M, N] = x[M, K] (bf16, unit inner stride) @ w[N, K]^T (bf16, contiguous), fp32 accumulate, bf16 or fp32 out
//
// cuBLAS's small-M kernels at decode token counts (cutlass_80 wmma 16x16 / 32x32, tensorop s16816) compute every
// output element as a chain of mma.m16n8k16 over K inside each split-K slice (gridDim.z slices of one width, the
// last one shorter), and splitKreduce adds the slice partials in ascending slice order in fp32 (for a bf16 output
// the partials are rounded to bf16 first). The mma does not depend on the order of k inside its 16-wide step
// (checked on wide-range data), so each lane loads four consecutive k (8 bytes) per operand row. Given the slice
// width cuBLAS picked for a shape and token count - calibrated against cuBLAS on this GPU at load time, see
// bf16_replica_gemm_sm120.py - three kernels produce the same bits in one launch:
//   chain   one slice (S == 1): one warp per 8 output columns streams the 8 weight rows through shared memory in
//           commit groups and runs the single chain while the later groups are still in flight. chain_ring is the
//           same chain with the activation rows in the shared-memory ring as well (56 instead of 104-188 registers).
//   split   S >= 2: one CTA per 8 output columns, one warp per slice holding the slice's operand fragments in
//           registers; the partials meet in shared memory and the CTA sums them in ascending slice order.
//   spread  S >= 2 over all SMs: CTAs of up to 4 slice warps, partials to an fp32 workspace in L2; the CTA that
//           arrives last at the tile's counter sums them in ascending order, writes the columns and resets it.
// M <= 16 (one m16 row tile). Built without fast-math: the reduction adds must not flush denormals.
//
// Every kernel also exists launched with programmatic stream serialization (PDL, `pdl=`): it may then start while
// the kernel before it on the stream still runs. Before griddepcontrol.wait it touches only the weights (split and
// spread load their fragments into registers, chain issues its cp.async groups; chain_ring nothing); the
// activations, the spread workspace and counters and the output only after it (two spread launches may overlap: the
// second one's wait covers the first one's counter reset). Right after the wait it releases its own PDL dependents.
// The arithmetic is the same in both launches.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace {

__device__ __forceinline__ void mma_16816(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// weights are streamed once: no L1 allocation (default) or streaming evict-first (VLLM_MOET_BF16_GEMM_WEIGHT_CS=1)
__device__ __forceinline__ uint2 ldg64_stream(const __nv_bfloat16* p) {
  uint2 v;
#ifdef VLLM_MOET_BF16_WEIGHT_CS
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
#else
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
#endif
  return v;
}
// activations are read by every CTA (L2-resident)
__device__ __forceinline__ uint2 ldg64(const __nv_bfloat16* p) {
  uint2 v;
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ float ldcg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned ldcg_u32(const unsigned* p) {
  unsigned v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// PDL: wait for the kernels this grid depends on (complete, memory visible), then let this grid's dependents start
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_launch_dependents() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// wait until at most n groups are pending (n is a compile-time constant after unrolling)
__device__ __forceinline__ void cp_async_wait_n(int n) {
  switch (n) {
    case 0: cp_async_wait<0>(); break;
    case 1: cp_async_wait<1>(); break;
    case 2: cp_async_wait<2>(); break;
    case 3: cp_async_wait<3>(); break;
    case 4: cp_async_wait<4>(); break;
    case 5: cp_async_wait<5>(); break;
    case 6: cp_async_wait<6>(); break;
    case 7: cp_async_wait<7>(); break;
    case 8: cp_async_wait<8>(); break;
    case 9: cp_async_wait<9>(); break;
    case 10: cp_async_wait<10>(); break;
    case 11: cp_async_wait<11>(); break;
    case 12: cp_async_wait<12>(); break;
    case 13: cp_async_wait<13>(); break;
    case 14: cp_async_wait<14>(); break;
    default: cp_async_wait<15>(); break;
  }
}

template <bool OUT_F32>
__device__ __forceinline__ void store_out(void* out, size_t idx, float v) {
  if constexpr (OUT_F32)
    reinterpret_cast<float*>(out)[idx] = v;
  else
    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(v);
}

template <bool PBF16>
__device__ __forceinline__ float partial_value(float v) {
  if constexpr (PBF16) return __bfloat162float(__float2bfloat16_rn(v));
  return v;
}

// One slice of rows g (and g + 8) x columns n0..n0+7: lane (g, t) holds k {4t..4t+3} of every 16-wide step.
template <int STEPS, bool HI>
__device__ __forceinline__ void slice_chain(float (&c)[4], __nv_bfloat16* x, int ldx,
                                            const __nv_bfloat16* __restrict__ w, int M, int K, int n0, int kb,
                                            int nsteps, int g, int t) {
  const bool v0 = g < M, v1 = g + 8 < M;
  const __nv_bfloat16* wp = w + (size_t)(n0 + g) * K + kb + t * 4;
  const __nv_bfloat16* x0 = x + (size_t)g * ldx + kb + t * 4;
  const __nv_bfloat16* x1 = x + (size_t)(g + 8) * ldx + kb + t * 4;
  uint2 b[STEPS], a0[STEPS], a1[HI ? STEPS : 1];
#pragma unroll
  for (int j = 0; j < STEPS; ++j) {
    const int jj = j < nsteps ? j : nsteps - 1;  // a shorter last slice re-reads its last step instead of branching
    b[j] = ldg64_stream(wp + jj * 16);
    a0[j] = v0 ? ldg64(x0 + jj * 16) : make_uint2(0u, 0u);
    if constexpr (HI) a1[j] = v1 ? ldg64(x1 + jj * 16) : make_uint2(0u, 0u);
  }
  c[0] = c[1] = c[2] = c[3] = 0.f;
#pragma unroll
  for (int j = 0; j < STEPS; ++j) {
    if (j < nsteps) {
      const uint32_t hx = HI ? a1[j].x : 0u, hy = HI ? a1[j].y : 0u;
      mma_16816(c, a0[j].x, hx, a0[j].y, hy, b[j].x, b[j].y);
    }
  }
}

// slice_chain in two halves for the PDL launch: the weight fragments (before griddepcontrol.wait), then the
// activation fragments and the same chain of mma's.
template <int STEPS>
__device__ __forceinline__ void slice_weights(uint2 (&b)[STEPS], const __nv_bfloat16* __restrict__ w, int K, int n0,
                                              int kb, int nsteps, int g, int t) {
  const __nv_bfloat16* wp = w + (size_t)(n0 + g) * K + kb + t * 4;
#pragma unroll
  for (int j = 0; j < STEPS; ++j) b[j] = ldg64_stream(wp + (j < nsteps ? j : nsteps - 1) * 16);
}

template <int STEPS, bool HI>
__device__ __forceinline__ void slice_mma(float (&c)[4], const uint2 (&b)[STEPS], __nv_bfloat16* x,
                                          int ldx, int M, int kb, int nsteps, int g, int t) {
  const bool v0 = g < M, v1 = g + 8 < M;
  const __nv_bfloat16* x0 = x + (size_t)g * ldx + kb + t * 4;
  const __nv_bfloat16* x1 = x + (size_t)(g + 8) * ldx + kb + t * 4;
  uint2 a0[STEPS], a1[HI ? STEPS : 1];
#pragma unroll
  for (int j = 0; j < STEPS; ++j) {
    const int jj = j < nsteps ? j : nsteps - 1;
    a0[j] = v0 ? ldg64(x0 + jj * 16) : make_uint2(0u, 0u);
    if constexpr (HI) a1[j] = v1 ? ldg64(x1 + jj * 16) : make_uint2(0u, 0u);
  }
  c[0] = c[1] = c[2] = c[3] = 0.f;
#pragma unroll
  for (int j = 0; j < STEPS; ++j) {
    if (j < nsteps) {
      const uint32_t hx = HI ? a1[j].x : 0u, hy = HI ? a1[j].y : 0u;
      mma_16816(c, a0[j].x, hx, a0[j].y, hy, b[j].x, b[j].y);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// split_kernel: grid N/8, block 32*S. Warp s computes slice s (k in [s*step, min(K, s*step+step))).
// ---------------------------------------------------------------------------------------------------------------
template <int STEPS, bool HI, bool OUT_F32, bool PBF16, int MAXT, bool PDL>
__global__ void __launch_bounds__(MAXT, 1)
split_kernel(__nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w, void* __restrict__ out,
             int M, int N, int K, int step) {
  __shared__ float part[32 * 128];  // [S][16][8]
  const int S = blockDim.x >> 5;
  const int lane = threadIdx.x & 31, s = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 8;
  const int kb = s * step;
  float c[4];
  if constexpr (PDL) {
    uint2 b[STEPS];
    slice_weights<STEPS>(b, w, K, n0, kb, min(K - kb, step) >> 4, g, t);
    pdl_wait();
    pdl_launch_dependents();
    slice_mma<STEPS, HI>(c, b, x, ldx, M, kb, min(K - kb, step) >> 4, g, t);
  } else {
    slice_chain<STEPS, HI>(c, x, ldx, w, M, K, n0, kb, min(K - kb, step) >> 4, g, t);
  }
  float* p = part + s * 128;
  *reinterpret_cast<float2*>(p + g * 8 + t * 2) = make_float2(c[0], c[1]);
  *reinterpret_cast<float2*>(p + (g + 8) * 8 + t * 2) = make_float2(c[2], c[3]);
  __syncthreads();
  for (int e = threadIdx.x; e < M * 8; e += blockDim.x) {
    float acc = 0.f;
    for (int q = 0; q < S; ++q) {
      const float v = partial_value<PBF16>(part[q * 128 + e]);
      acc = (q == 0) ? v : acc + v;
    }
    store_out<OUT_F32>(out, (size_t)(e >> 3) * N + n0 + (e & 7), acc);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// spread_kernel: grid (ceil(S / W), N/8), block 32*W. Warp w of CTA (gy, tile) computes slice gy*W + w; partials go
// to ws[tile][s][16][8]; the CTA that increments cnt[tile] last sums them and resets the counter.
// ---------------------------------------------------------------------------------------------------------------
template <int STEPS, bool HI, bool OUT_F32, bool PBF16, bool PDL>
__global__ void __launch_bounds__(128, 1)
spread_kernel(__nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w, void* __restrict__ out,
              float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K, int step, int S) {
  __shared__ int last;
  const int W = blockDim.x >> 5;
  const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
  const int s = blockIdx.x * W + wl;
  const int tile = blockIdx.y;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = tile * 8;
  if constexpr (PDL) {
    // every thread passes the wait before the workspace, the counter or the output is touched
    const int kb = s * step;
    uint2 b[STEPS];
    if (s < S) slice_weights<STEPS>(b, w, K, n0, kb, min(K - kb, step) >> 4, g, t);
    pdl_wait();
    pdl_launch_dependents();
    if (s < S) {
      float c[4];
      slice_mma<STEPS, HI>(c, b, x, ldx, M, kb, min(K - kb, step) >> 4, g, t);
      float* p = ws + ((size_t)tile * S + s) * 128;
      *reinterpret_cast<float2*>(p + g * 8 + t * 2) = make_float2(c[0], c[1]);
      *reinterpret_cast<float2*>(p + (g + 8) * 8 + t * 2) = make_float2(c[2], c[3]);
    }
  } else {
    if (s < S) {
      const int kb = s * step;
      float c[4];
      slice_chain<STEPS, HI>(c, x, ldx, w, M, K, n0, kb, min(K - kb, step) >> 4, g, t);
      float* p = ws + ((size_t)tile * S + s) * 128;
      *reinterpret_cast<float2*>(p + g * 8 + t * 2) = make_float2(c[0], c[1]);
      *reinterpret_cast<float2*>(p + (g + 8) * 8 + t * 2) = make_float2(c[2], c[3]);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + tile, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const float* p = ws + (size_t)tile * S * 128;
  for (int e = threadIdx.x; e < M * 8; e += blockDim.x) {
    float v[32];
#pragma unroll
    for (int q = 0; q < 32; ++q)
      if (q < S) v[q] = ldcg(p + q * 128 + e);
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 32; ++q) {
      if (q < S) {
        const float u = partial_value<PBF16>(v[q]);
        acc = (q == 0) ? u : acc + u;
      }
    }
    store_out<OUT_F32>(out, (size_t)(e >> 3) * N + n0 + (e & 7), acc);
  }
  if (threadIdx.x == 0) cnt[tile] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// spread_topk_kernel (step 35): spread_kernel<STEPS, HI=false, OUT_F32=true, PBF16=false> (the MoE router's gate GEMM,
// M <= 8, fp32 logits) with DeepSeek-V4's routing top-6 run by the CTA that finishes the last tile - the arithmetic
// of dsv4_topk/dsv4_topk_sm120.cu (bit-identical to vLLM's Triton _dsv4_topk_kernel) instruction for instruction:
// e = ex2.approx(x * log2e), l = logf(1 + e) (libdevice), w = sqrt.approx.ftz(x > 20 ? x : l), score = w + bias
// (NaN -> -1e30), six (redux.max key, redux.min index) selections, Triton's butterfly sum, weight = div.full(scale,
// sum > 0 ? sum : 1) * w. The tile counters live in cnt[0..N/8), the tile-completion counter in cnt[N/8]; both are
// zero again when the kernel ends. The logits are read back through L2 (ld.global.cg) after the counter handshake.
// ---------------------------------------------------------------------------------------------------------------
struct TopkArgs {
  const float* bias;        // [E]
  const bool* is_padding;   // [M] or nullptr
  float* out_w;             // [M, 6]
  int32_t* out_i32;         // [M, 6] or nullptr
  int64_t* out_i64;         // [M, 6] or nullptr
  const int32_t* ids32;     // input ids (image-token test) or nullptr
  const int64_t* ids64;
  const float* bias_vl;     // [E] or nullptr
  long long image_lo;
  float scale;
};

__device__ __forceinline__ float tk_ex2_approx(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float tk_sqrt_approx_ftz(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float tk_div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float tk_mul_rn(float a, float b) {
  float y;
  asm("mul.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float tk_add_rn(float a, float b) {
  float y;
  asm("add.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
// order-preserving key of a non-NaN float; +0 and -0 map to the same key
__device__ __forceinline__ unsigned tk_key_of(float f) {
  if (f == 0.0f) f = 0.0f;
  const unsigned b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// the per-expert score of one logit: w = sqrt-softplus(x), key = order key of w + bias (NaN -> -1e30)
__device__ __forceinline__ void tk_score(float x, float bias, float& w, unsigned& key) {
  const float e = tk_ex2_approx(tk_mul_rn(x, 1.44269502162933349609375f));  // 0x3FB8AA3B
  const float l = logf(tk_add_rn(e, 1.0f));
  w = tk_sqrt_approx_ftz(x > 20.0f ? x : l);
  float sc = tk_add_rn(w, bias);
  if (!(sc == sc)) sc = -1e30f;
  key = tk_key_of(sc);
}

// the bias row of a token: bias_vl for the five image-sentinel tokens, bias otherwise
__device__ __forceinline__ const float* tk_bias_row(const TopkArgs& ta, int row) {
  if (ta.bias_vl != nullptr && ta.image_lo > 0) {
    const long long tok = ta.ids32 != nullptr ? (long long)ta.ids32[row] : (long long)ta.ids64[row];
    if (tok >= ta.image_lo && tok < ta.image_lo + 5) return ta.bias_vl;
  }
  return ta.bias;
}

// the selection over precomputed scores (wk_w / wk_k [M][E], written by the tile reducers): two rows per warp,
// their instruction streams interleaved; rowB < 0 = none. The same six (redux.max key, redux.min index) selections,
// butterfly sum, div.full and mul as dsv4_topk_sm120.cu.
template <int E>
__device__ __forceinline__ void topk_rows2(const float* __restrict__ wk_w, const unsigned* __restrict__ wk_k, int rowA,
                                           int rowB, int lane, const TopkArgs& ta) {
  constexpr int PER = E / 32;
  const bool two = rowB >= 0;
  const int rowBB = two ? rowB : rowA;
  float wA[PER], wB[PER];
  unsigned kA[PER], kB[PER];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    wA[j] = ldcg(wk_w + (size_t)rowA * E + lane + 32 * j);
    wB[j] = ldcg(wk_w + (size_t)rowBB * E + lane + 32 * j);
    kA[j] = ldcg_u32(wk_k + (size_t)rowA * E + lane + 32 * j);
    kB[j] = ldcg_u32(wk_k + (size_t)rowBB * E + lane + 32 * j);
  }
  float selA = 0.0f, selB = 0.0f;
  int idA = 0, idB = 0;
#pragma unroll
  for (int s = 0; s < 6; ++s) {
    unsigned mA = 0, mB = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      mA = kA[j] > mA ? kA[j] : mA;
      mB = kB[j] > mB ? kB[j] : mB;
    }
    mA = __reduce_max_sync(0xffffffffu, mA);
    mB = __reduce_max_sync(0xffffffffu, mB);
    unsigned cA = E, cB = E;
#pragma unroll
    for (int j = PER - 1; j >= 0; --j) {
      if (kA[j] == mA) cA = lane + 32 * j;
      if (kB[j] == mB) cB = lane + 32 * j;
    }
    const unsigned iA = __reduce_min_sync(0xffffffffu, cA);
    const unsigned iB = __reduce_min_sync(0xffffffffu, cB);
    const int oA = iA & 31, jA = iA >> 5, oB = iB & 31, jB = iB >> 5;
    float mineA = 0.0f, mineB = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      if (j == jA) mineA = wA[j];
      if (j == jB) mineB = wB[j];
    }
    const float wsA = __shfl_sync(0xffffffffu, mineA, oA);
    const float wsB = __shfl_sync(0xffffffffu, mineB, oB);
    if (lane == oA) {
#pragma unroll
      for (int j = 0; j < PER; ++j)
        if (j == jA) kA[j] = 0;
    }
    if (lane == oB) {
#pragma unroll
      for (int j = 0; j < PER; ++j)
        if (j == jB) kB[j] = 0;
    }
    if (lane == s) {
      selA = wsA;
      idA = (int)iA;
      selB = wsB;
      idB = (int)iB;
    }
  }
  const float a0 = __shfl_sync(0xffffffffu, selA, 0), a1 = __shfl_sync(0xffffffffu, selA, 1);
  const float a2 = __shfl_sync(0xffffffffu, selA, 2), a3 = __shfl_sync(0xffffffffu, selA, 3);
  const float a4 = __shfl_sync(0xffffffffu, selA, 4), a5 = __shfl_sync(0xffffffffu, selA, 5);
  const float b0 = __shfl_sync(0xffffffffu, selB, 0), b1 = __shfl_sync(0xffffffffu, selB, 1);
  const float b2 = __shfl_sync(0xffffffffu, selB, 2), b3 = __shfl_sync(0xffffffffu, selB, 3);
  const float b4 = __shfl_sync(0xffffffffu, selB, 4), b5 = __shfl_sync(0xffffffffu, selB, 5);
  const float sumA = tk_add_rn(tk_add_rn(tk_add_rn(a0, a4), a2), tk_add_rn(tk_add_rn(a1, a5), a3));
  const float sumB = tk_add_rn(tk_add_rn(tk_add_rn(b0, b4), b2), tk_add_rn(tk_add_rn(b1, b5), b3));
  const float fA = tk_div_full(ta.scale, sumA > 0.0f ? sumA : 1.0f);
  const float fB = tk_div_full(ta.scale, sumB > 0.0f ? sumB : 1.0f);
  float outA = tk_mul_rn(fA, selA), outB = tk_mul_rn(fB, selB);
  int oidA = idA, oidB = idB;
  if (ta.is_padding != nullptr) {
    if (ta.is_padding[rowA]) { outA = 0.0f; oidA = -1; }
    if (two && ta.is_padding[rowB]) { outB = 0.0f; oidB = -1; }
  }
  if (lane < 6) {
    ta.out_w[(size_t)rowA * 6 + lane] = outA;
    if (ta.out_i32 != nullptr) ta.out_i32[(size_t)rowA * 6 + lane] = oidA;
    else ta.out_i64[(size_t)rowA * 6 + lane] = (int64_t)oidA;
    if (two) {
      ta.out_w[(size_t)rowB * 6 + lane] = outB;
      if (ta.out_i32 != nullptr) ta.out_i32[(size_t)rowB * 6 + lane] = oidB;
      else ta.out_i64[(size_t)rowB * 6 + lane] = (int64_t)oidB;
    }
  }
}

template <int STEPS, int E, bool PDL>
__global__ void __launch_bounds__(128, 1)
spread_topk_kernel(__nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w,
                   float* __restrict__ out, float* __restrict__ ws, int* __restrict__ cnt, int M, int N, int K, int step,
                   int S, TopkArgs ta) {
  __shared__ int last;
  const int W = blockDim.x >> 5;
  const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
  const int s = blockIdx.x * W + wl;
  const int tile = blockIdx.y;
  const int g = lane >> 2, t = lane & 3;
  const int n0 = tile * 8;
  if constexpr (PDL) {
    const int kb = s * step;
    uint2 b[STEPS];
    if (s < S) slice_weights<STEPS>(b, w, K, n0, kb, min(K - kb, step) >> 4, g, t);
    pdl_wait();
    pdl_launch_dependents();
    if (s < S) {
      float c[4];
      slice_mma<STEPS, false>(c, b, x, ldx, M, kb, min(K - kb, step) >> 4, g, t);
      float* p = ws + ((size_t)tile * S + s) * 128;
      *reinterpret_cast<float2*>(p + g * 8 + t * 2) = make_float2(c[0], c[1]);
      *reinterpret_cast<float2*>(p + (g + 8) * 8 + t * 2) = make_float2(c[2], c[3]);
    }
  } else {
    if (s < S) {
      const int kb = s * step;
      float c[4];
      slice_chain<STEPS, false>(c, x, ldx, w, M, K, n0, kb, min(K - kb, step) >> 4, g, t);
      float* p = ws + ((size_t)tile * S + s) * 128;
      *reinterpret_cast<float2*>(p + g * 8 + t * 2) = make_float2(c[0], c[1]);
      *reinterpret_cast<float2*>(p + (g + 8) * 8 + t * 2) = make_float2(c[2], c[3]);
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + tile, 1) == (int)gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const float* p = ws + (size_t)tile * S * 128;
  float* wk_w = ws + (size_t)(N >> 3) * S * 128;      // [M][E] scores w, after the partials
  unsigned* wk_k = reinterpret_cast<unsigned*>(wk_w + (size_t)16 * E);  // [M][E] order keys
  for (int e = threadIdx.x; e < M * 8; e += blockDim.x) {
    float v[32];
#pragma unroll
    for (int q = 0; q < 32; ++q)
      if (q < S) v[q] = ldcg(p + q * 128 + e);
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < 32; ++q) {
      if (q < S) {
        const float u = partial_value<false>(v[q]);
        acc = (q == 0) ? u : acc + u;
      }
    }
    const int row = e >> 3, col = n0 + (e & 7);
    store_out<true>(out, (size_t)row * N + col, acc);
    // the routing score of this logit (elementwise: the same value whichever CTA computes it)
    float sw;
    unsigned sk;
    tk_score(acc, tk_bias_row(ta, row)[col], sw, sk);
    wk_w[(size_t)row * E + col] = sw;
    wk_k[(size_t)row * E + col] = sk;
  }
  if (threadIdx.x == 0) cnt[tile] = 0;
  // the tile's logits and scores are out; the CTA that completes the last tile selects the top-6 of every row
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + (N >> 3), 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int row = wl; row < M; row += 2 * W) topk_rows2<E>(wk_w, wk_k, row, (row + W < M) ? row + W : -1, lane, ta);
  if (threadIdx.x == 0) cnt[N >> 3] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// chain_kernel: grid N/8, block 32. G commit groups of KG k each (G * KG == K) bring the 8 weight rows into shared
// memory; the activation fragments of the next group are loaded into registers while the current group computes.
// ---------------------------------------------------------------------------------------------------------------
template <int G, int KG, bool HI, bool OUT_F32, bool PDL>
__global__ void __launch_bounds__(32, 1)
chain_kernel(__nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w, void* __restrict__ out,
             int M, int N) {
  constexpr int K = G * KG;
  constexpr int PITCH = K + 16;  // row stride = 8 banks (mod 32): the 8-byte fragment reads are conflict-free
  constexpr int SEGS = KG / 8;   // 16-byte segments per row and group
  constexpr int GS = KG / 16;    // k-steps per group
  extern __shared__ __align__(16) __nv_bfloat16 sw[];  // [8][PITCH]
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 8;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    for (int i = lane; i < 8 * SEGS; i += 32) {
      const int r = i / SEGS, sg = i - r * SEGS;
      cp_async16(sw + r * PITCH + q * KG + sg * 8, w + (size_t)(n0 + r) * K + q * KG + sg * 8);
    }
    cp_async_commit();
  }
  if constexpr (PDL) {  // the weight rows stream in while the previous kernel finishes
    pdl_wait();
    pdl_launch_dependents();
  }
  const bool v0 = g < M, v1 = g + 8 < M;
  const __nv_bfloat16* x0 = x + (size_t)g * ldx + t * 4;
  const __nv_bfloat16* x1 = x + (size_t)(g + 8) * ldx + t * 4;
  uint2 a0[2][GS], a1[2][HI ? GS : 1];
#pragma unroll
  for (int j = 0; j < GS; ++j) {
    a0[0][j] = v0 ? ldg64(x0 + j * 16) : make_uint2(0u, 0u);
    if constexpr (HI) a1[0][j] = v1 ? ldg64(x1 + j * 16) : make_uint2(0u, 0u);
  }
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  const __nv_bfloat16* bw = sw + g * PITCH + t * 4;
#pragma unroll
  for (int q = 0; q < G; ++q) {
    if (q + 1 < G) {
#pragma unroll
      for (int j = 0; j < GS; ++j) {
        const int k = (q + 1) * KG + j * 16;
        a0[(q + 1) & 1][j] = v0 ? ldg64(x0 + k) : make_uint2(0u, 0u);
        if constexpr (HI) a1[(q + 1) & 1][j] = v1 ? ldg64(x1 + k) : make_uint2(0u, 0u);
      }
    }
    cp_async_wait_n(G - 1 - q);  // group q has landed once at most G-1-q younger groups are pending
    __syncwarp();
#pragma unroll
    for (int j = 0; j < GS; ++j) {
      const uint2 bb = *reinterpret_cast<const uint2*>(bw + q * KG + j * 16);
      const uint2 aa = a0[q & 1][j];
      const uint32_t hx = HI ? a1[q & 1][j].x : 0u, hy = HI ? a1[q & 1][j].y : 0u;
      mma_16816(c, aa.x, hx, aa.y, hy, bb.x, bb.y);
    }
  }
  const int col = n0 + t * 2;
  if (v0) { store_out<OUT_F32>(out, (size_t)g * N + col, c[0]); store_out<OUT_F32>(out, (size_t)g * N + col + 1, c[1]); }
  if (v1) { store_out<OUT_F32>(out, (size_t)(g + 8) * N + col, c[2]); store_out<OUT_F32>(out, (size_t)(g + 8) * N + col + 1, c[3]); }
}

// ---------------------------------------------------------------------------------------------------------------
// chain_ring_kernel: grid N/8, block 32. The 8 weight rows and the activation rows stream through an NST-deep ring
// of KC-wide chunks in shared memory (one cp.async group per chunk), so the chain's fragment reads wait on shared
// memory only, not on L2 (served next to the main stream's GEMVs, the register prefetch one group ahead of
// chain_kernel stretches its chain from 7.7 to 12.5-22.9 us). The same mma's in the same order as chain_kernel.
// With PDL the kernel waits before its first load and then runs the same ring: holding the first chunks' weights
// in shared memory before the wait makes chunk 0 wait for all of them, and an L2 prefetch of the rows costs ~0.4 us
// (RTX 5090), both whenever the kernel does not start early - the weights_proj chain sits on its own graph branch.
// ---------------------------------------------------------------------------------------------------------------
template <int K, int KC, int NST, bool HI, bool OUT_F32, bool PDL>
__global__ void __launch_bounds__(32, 1)
chain_ring_kernel(__nv_bfloat16* x, int ldx, const __nv_bfloat16* __restrict__ w,
                  void* __restrict__ out, int M, int N) {
  constexpr int XR = HI ? 16 : 8;  // activation rows kept per chunk
  constexpr int ROWS = 8 + XR;     // weight rows, then activation rows
  constexpr int PITCH = KC + 16;   // row stride = 8 banks (mod 32): the 8-byte fragment reads are conflict-free
  constexpr int SEG = KC / 8;      // 16-byte segments per row and chunk
  constexpr int NCH = K / KC;
  extern __shared__ __align__(16) __nv_bfloat16 ring[];  // [NST][ROWS][PITCH]
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 8;
  const int xrows = M < XR ? M : XR;  // rows >= M are never read (zero fragments)
  auto issue_w = [&](int ch) {
    __nv_bfloat16* st = ring + (ch % NST) * ROWS * PITCH;
    const int k0 = ch * KC;
    for (int i = lane; i < 8 * SEG; i += 32) {
      const int r = i / SEG, sg = i - r * SEG;
      cp_async16(st + r * PITCH + sg * 8, w + (size_t)(n0 + r) * K + k0 + sg * 8);
    }
  };
  auto issue_x = [&](int ch) {
    __nv_bfloat16* st = ring + (ch % NST) * ROWS * PITCH;
    const int k0 = ch * KC;
    for (int i = lane; i < xrows * SEG; i += 32) {
      const int r = i / SEG, sg = i - r * SEG;
      cp_async16(st + (8 + r) * PITCH + sg * 8, x + (size_t)r * ldx + k0 + sg * 8);
    }
  };
  if constexpr (PDL) {
    pdl_wait();
    pdl_launch_dependents();
  }
#pragma unroll
  for (int ch = 0; ch < NST - 1; ++ch) {
    if (ch < NCH) {
      issue_w(ch);
      issue_x(ch);
    }
    cp_async_commit();  // also when empty: one group per chunk index keeps the wait counts uniform
  }
  const bool v0 = g < M, v1 = g + 8 < M;
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  for (int ch = 0; ch < NCH; ++ch) {
    cp_async_wait<NST - 2>();  // chunk ch has landed
    __syncwarp();
    if (ch + NST - 1 < NCH) {  // into the stage read at ch - 1 (those reads fed mma's that have issued)
      issue_w(ch + NST - 1);
      issue_x(ch + NST - 1);
    }
    cp_async_commit();
    const __nv_bfloat16* st = ring + (ch % NST) * ROWS * PITCH;
    const __nv_bfloat16* bw = st + g * PITCH + t * 4;
    const __nv_bfloat16* bx0 = st + (8 + g) * PITCH + t * 4;
    const __nv_bfloat16* bx1 = st + (16 + g) * PITCH + t * 4;
    // the chunk's fragments first, then the mma's back to back: a shared-memory load in front of every dependent
    // mma would add its latency to each of the 320 steps
    constexpr int CS = KC / 16;
    uint2 bb[CS], a0[CS], a1[HI ? CS : 1];
#pragma unroll
    for (int j = 0; j < CS; ++j) {
      bb[j] = *reinterpret_cast<const uint2*>(bw + j * 16);
      a0[j] = v0 ? *reinterpret_cast<const uint2*>(bx0 + j * 16) : make_uint2(0u, 0u);
      if constexpr (HI) a1[j] = v1 ? *reinterpret_cast<const uint2*>(bx1 + j * 16) : make_uint2(0u, 0u);
    }
#pragma unroll
    for (int j = 0; j < CS; ++j) {
      const uint32_t hx = HI ? a1[j].x : 0u, hy = HI ? a1[j].y : 0u;
      mma_16816(c, a0[j].x, hx, a0[j].y, hy, bb[j].x, bb[j].y);
    }
  }
  const int col = n0 + t * 2;
  if (v0) { store_out<OUT_F32>(out, (size_t)g * N + col, c[0]); store_out<OUT_F32>(out, (size_t)g * N + col + 1, c[1]); }
  if (v1) { store_out<OUT_F32>(out, (size_t)(g + 8) * N + col, c[2]); store_out<OUT_F32>(out, (size_t)(g + 8) * N + col + 1, c[3]); }
}

// ---------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------
int num_slices(int64_t K, int64_t step) { return (int)((K + step - 1) / step); }

bool slices_ok(int64_t M, int64_t N, int64_t K, int64_t step) {
  if (M < 1 || M > 16 || N < 8 || N % 8 != 0 || K % 16 != 0 || step < 128 || step > 640 || step % 64 != 0) return false;
  const int64_t S = num_slices(K, step);
  return S >= 2 && S <= 32 && (K - (S - 1) * step) % 16 == 0;
}

// Register budgets: a slice warp keeps 4 (rows <= 8) or 6 32-bit registers per 16-wide step. The limits are the
// instantiations ptxas compiles without spills (-Xptxas -v, CUDA 13.0).
bool split_supported(int64_t M, int64_t N, int64_t K, int64_t step) {
  if (!slices_ok(M, N, K, step)) return false;
  const int64_t S = num_slices(K, step), steps = step / 16;
  if (S <= 16) return M <= 8 ? (steps >= 12 && steps <= 16) : steps == 12;  // 512-thread CTAs
  return steps <= 16;                                                       // 1024-thread CTAs
}

bool spread_supported(int64_t M, int64_t N, int64_t K, int64_t step) {
  if (!slices_ok(M, N, K, step)) return false;
  const int64_t steps = step / 16;
  return M <= 8 ? steps <= 40 : (steps >= 16 && steps <= 24);
}

bool chain_supported(int64_t M, int64_t N, int64_t K) {
  return M >= 1 && M <= 16 && N >= 8 && N % 8 == 0 && (K == 5120 || K == 512 || K == 256);
}

void check_operands(const at::Tensor& x, const at::Tensor& w, const at::Tensor& out) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda() && out.is_cuda(), "CUDA tensors");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16, "bf16 operands");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.stride(1) == 1 && w.is_contiguous() && w.size(1) == x.size(1),
              "x [M, K] unit inner stride, w [N, K] contiguous");
  TORCH_CHECK(x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "16-byte aligned rows");
  TORCH_CHECK(out.is_contiguous() && out.dim() == 2 && out.size(0) == x.size(0) && out.size(1) == w.size(0) &&
                  (out.scalar_type() == at::kFloat || out.scalar_type() == at::kBFloat16),
              "out [M, N] contiguous fp32 or bf16");
}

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

// The plain launch, or with programmatic stream serialization (graph-capture safe: becomes a programmatic edge).
template <bool PDL, typename... KArgs, typename... Args>
void launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
  if constexpr (PDL) {
    if (smem == 0) {
      set_pdl_matched_carveout(reinterpret_cast<const void*>(kern));
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
  } else {
    kern<<<grid, block, smem, st>>>(args...);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

template <int STEPS, bool HI, bool OF, bool PB, bool PDL>
void launch_split(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int step, int S, cudaStream_t st) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  auto kern = S <= 16 ? split_kernel<STEPS, HI, OF, PB, 512, PDL> : split_kernel<STEPS, HI, OF, PB, 1024, PDL>;
  launch<PDL>(kern, dim3(N / 8), dim3(S * 32), 0, st, reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
              (int)x.stride(0), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr(), M, N, K, step);
}

template <int STEPS, bool HI, bool OF, bool PB, bool PDL>
void launch_spread(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt, int step,
                   int S, int W, cudaStream_t st) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  launch<PDL>(spread_kernel<STEPS, HI, OF, PB, PDL>, dim3((S + W - 1) / W, N / 8), dim3(W * 32), 0, st,
              reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), (int)x.stride(0),
              reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr(), ws.data_ptr<float>(),
              cnt.data_ptr<int>(), M, N, K, step, S);
}

template <int G, int KG, bool HI, bool OF, bool PDL>
void launch_chain(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, cudaStream_t st) {
  const int M = x.size(0), N = w.size(0);
  const size_t smem = (size_t)8 * (G * KG + 16) * 2;
  auto kern = chain_kernel<G, KG, HI, OF, PDL>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  launch<PDL>(kern, dim3(N / 8), dim3(32), smem, st, reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
              (int)x.stride(0), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr(), M, N);
}

template <int K, int KC, int NST, bool HI, bool OF, bool PDL>
void launch_chain_ring(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, cudaStream_t st) {
  static_assert(NST >= 2 && K % KC == 0, "ring");
  const int M = x.size(0), N = w.size(0);
  const size_t smem = (size_t)NST * (8 + (HI ? 16 : 8)) * (KC + 16) * 2;
  auto kern = chain_ring_kernel<K, KC, NST, HI, OF, PDL>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  launch<PDL>(kern, dim3(N / 8), dim3(32), smem, st, reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
              (int)x.stride(0), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr(), M, N);
}

template <bool HI, bool OF, bool PB, bool PDL>
void dispatch_split(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int step, int S, cudaStream_t st) {
  switch (step / 16) {
    case 8: launch_split<8, HI, OF, PB, PDL>(x, w, out, step, S, st); break;
    case 12: launch_split<12, HI, OF, PB, PDL>(x, w, out, step, S, st); break;
    case 16: launch_split<16, HI, OF, PB, PDL>(x, w, out, step, S, st); break;
    default: TORCH_CHECK(false, "split: unsupported slice width ", step);
  }
}

template <bool HI, bool OF, bool PB, bool PDL>
void dispatch_spread(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt, int step,
                     int S, int W, cudaStream_t st) {
  if constexpr (!HI) {
    if (step / 16 == 8) return launch_spread<8, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st);
    if (step / 16 == 12) return launch_spread<12, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st);
  }
  switch (step / 16) {
    case 16: launch_spread<16, HI, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
    case 20: launch_spread<20, HI, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
    case 24: launch_spread<24, HI, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
    default: break;
  }
  if constexpr (!HI) {  // wider slices only for rows <= 8 (registers)
    switch (step / 16) {
      case 28: launch_spread<28, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
      case 32: launch_spread<32, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
      case 36: launch_spread<36, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
      case 40: launch_spread<40, false, OF, PB, PDL>(x, w, out, ws, cnt, step, S, W, st); return;
      default: break;
    }
  }
  TORCH_CHECK(false, "spread: unsupported slice width ", step, " for ", x.size(0), " rows");
}

template <bool HI, bool OF, bool PDL>
void dispatch_chain(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, cudaStream_t st) {
  switch (x.size(1)) {
    case 5120: launch_chain<16, 320, HI, OF, PDL>(x, w, out, st); break;
    case 512: launch_chain<2, 256, HI, OF, PDL>(x, w, out, st); break;
    case 256: launch_chain<1, 256, HI, OF, PDL>(x, w, out, st); break;
    default: TORCH_CHECK(false, "chain: unsupported K ", x.size(1));
  }
}

template <bool HI, bool OF, bool PDL>
void dispatch_chain_ring(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, cudaStream_t st) {
  // ring sizes: <= 99 KB of shared memory (rows <= 8: 5 x 16.9 KB; rows <= 16: 7 x 13 KB)
  switch (x.size(1)) {
    case 5120:
      if constexpr (HI) launch_chain_ring<5120, 256, 7, true, OF, PDL>(x, w, out, st);
      else launch_chain_ring<5120, 512, 5, false, OF, PDL>(x, w, out, st);
      break;
    case 512: launch_chain_ring<512, 256, 3, HI, OF, PDL>(x, w, out, st); break;
    case 256: launch_chain_ring<256, 256, 2, HI, OF, PDL>(x, w, out, st); break;
    default: TORCH_CHECK(false, "chain_ring: unsupported K ", x.size(1));
  }
}

template <bool PDL>
void chain_any(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, bool ring, cudaStream_t st) {
  const bool hi = x.size(0) > 8, of = out.scalar_type() == at::kFloat;
  if (ring) {
    if (hi) { if (of) dispatch_chain_ring<true, true, PDL>(x, w, out, st); else dispatch_chain_ring<true, false, PDL>(x, w, out, st); }
    else { if (of) dispatch_chain_ring<false, true, PDL>(x, w, out, st); else dispatch_chain_ring<false, false, PDL>(x, w, out, st); }
  } else {
    if (hi) { if (of) dispatch_chain<true, true, PDL>(x, w, out, st); else dispatch_chain<true, false, PDL>(x, w, out, st); }
    else { if (of) dispatch_chain<false, true, PDL>(x, w, out, st); else dispatch_chain<false, false, PDL>(x, w, out, st); }
  }
}

template <bool PDL>
void split_any(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, int step, int S, bool pbf16, cudaStream_t st) {
  const bool of = out.scalar_type() == at::kFloat;
  if (x.size(0) > 8) {
    if (of) dispatch_split<true, true, false, PDL>(x, w, out, step, S, st);
    else if (pbf16) dispatch_split<true, false, true, PDL>(x, w, out, step, S, st);
    else dispatch_split<true, false, false, PDL>(x, w, out, step, S, st);
  } else {
    if (of) dispatch_split<false, true, false, PDL>(x, w, out, step, S, st);
    else if (pbf16) dispatch_split<false, false, true, PDL>(x, w, out, step, S, st);
    else dispatch_split<false, false, false, PDL>(x, w, out, step, S, st);
  }
}

template <bool PDL>
void spread_any(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt, int step,
                int S, int W, bool pbf16, cudaStream_t st) {
  const bool of = out.scalar_type() == at::kFloat;
  if (x.size(0) > 8) {
    if (of) dispatch_spread<true, true, false, PDL>(x, w, out, ws, cnt, step, S, W, st);
    else if (pbf16) dispatch_spread<true, false, true, PDL>(x, w, out, ws, cnt, step, S, W, st);
    else dispatch_spread<true, false, false, PDL>(x, w, out, ws, cnt, step, S, W, st);
  } else {
    if (of) dispatch_spread<false, true, false, PDL>(x, w, out, ws, cnt, step, S, W, st);
    else if (pbf16) dispatch_spread<false, false, true, PDL>(x, w, out, ws, cnt, step, S, W, st);
    else dispatch_spread<false, false, false, PDL>(x, w, out, ws, cnt, step, S, W, st);
  }
}

template <int STEPS, bool PDL>
void launch_spread_topk(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
                        int step, int S, int W, const TopkArgs& ta, cudaStream_t st) {
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  launch<PDL>(spread_topk_kernel<STEPS, 384, PDL>, dim3((S + W - 1) / W, N / 8), dim3(W * 32), 0, st,
              reinterpret_cast<__nv_bfloat16*>(x.data_ptr()), (int)x.stride(0),
              reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), out.data_ptr<float>(), ws.data_ptr<float>(),
              cnt.data_ptr<int>(), M, N, K, step, S, ta);
}

template <bool PDL>
void dispatch_spread_topk(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, at::Tensor& ws, at::Tensor& cnt,
                          int step, int S, int W, const TopkArgs& ta, cudaStream_t st) {
  switch (step / 16) {
    case 8: launch_spread_topk<8, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 12: launch_spread_topk<12, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 16: launch_spread_topk<16, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 20: launch_spread_topk<20, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 24: launch_spread_topk<24, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 28: launch_spread_topk<28, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 32: launch_spread_topk<32, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 36: launch_spread_topk<36, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    case 40: launch_spread_topk<40, PDL>(x, w, out, ws, cnt, step, S, W, ta, st); return;
    default: break;
  }
  TORCH_CHECK(false, "spread_topk: unsupported slice width ", step);
}

}  // namespace

// Step 35: spread (fp32 out, M <= 8, N == 384) + DeepSeek-V4 routing top-6 in one launch. cnt int32 >= N/8 + 1 (the
// last one is the tile-completion counter; zero before the first call, zero again after). out_w [M, 6] fp32, out_ids
// [M, 6] int32 / int64; is_padding / input_ids / bias_vl optional (None).
void spread_topk_out(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t step, torch::Tensor ws,
                     torch::Tensor cnt, int64_t W, bool pdl, torch::Tensor bias, c10::optional<torch::Tensor> is_padding,
                     torch::Tensor out_w, torch::Tensor out_ids, double scale, c10::optional<torch::Tensor> input_ids,
                     c10::optional<torch::Tensor> bias_vl, int64_t image_lo) {
  check_operands(x, w, out);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(M <= 8 && N == 384 && out.scalar_type() == at::kFloat, "spread_topk: M <= 8, N == 384, fp32 logits");
  TORCH_CHECK(spread_supported(M, N, K, step), "spread_topk: unsupported M=", M, " N=", N, " K=", K, " step=", step);
  const int S = num_slices(K, step);
  TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == at::kFloat && ws.is_contiguous() &&
                  ws.numel() >= (int64_t)(N / 8) * S * 128 + 2 * 16 * N,
              "ws: fp32 [N/8 * S * 128 + 2 * 16 * N] (partials, then the scores and keys)");
  TORCH_CHECK(cnt.is_cuda() && cnt.scalar_type() == at::kInt && cnt.is_contiguous() && cnt.numel() >= N / 8 + 1,
              "cnt: int32 [N/8 + 1]");
  TORCH_CHECK(W >= 1 && W <= 4, "W in 1..4");
  TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == at::kFloat && bias.is_contiguous() && bias.numel() == N, "bias fp32 [N]");
  TORCH_CHECK(out_w.is_cuda() && out_w.scalar_type() == at::kFloat && out_w.is_contiguous() && out_w.numel() >= M * 6, "out_w fp32 [M, 6]");
  TORCH_CHECK(out_ids.is_cuda() && out_ids.is_contiguous() && out_ids.numel() >= M * 6 &&
                  (out_ids.scalar_type() == at::kInt || out_ids.scalar_type() == at::kLong),
              "out_ids int32/int64 [M, 6]");
  TopkArgs ta{};
  ta.bias = bias.data_ptr<float>();
  ta.is_padding = is_padding.has_value() ? is_padding->data_ptr<bool>() : nullptr;
  ta.out_w = out_w.data_ptr<float>();
  ta.out_i32 = out_ids.scalar_type() == at::kInt ? out_ids.data_ptr<int32_t>() : nullptr;
  ta.out_i64 = out_ids.scalar_type() == at::kLong ? out_ids.data_ptr<int64_t>() : nullptr;
  ta.scale = (float)scale;
  ta.image_lo = 0;
  ta.bias_vl = nullptr;
  ta.ids32 = nullptr;
  ta.ids64 = nullptr;
  if (bias_vl.has_value() && image_lo > 0) {
    TORCH_CHECK(input_ids.has_value(), "bias_vl routing requires input_ids");
    TORCH_CHECK(bias_vl->scalar_type() == at::kFloat && bias_vl->is_contiguous() && bias_vl->numel() == N, "bias_vl fp32 [N]");
    ta.bias_vl = bias_vl->data_ptr<float>();
    ta.image_lo = image_lo;
    if (input_ids->scalar_type() == at::kInt) ta.ids32 = input_ids->data_ptr<int32_t>();
    else ta.ids64 = input_ids->data_ptr<int64_t>();
  }
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (pdl) dispatch_spread_topk<true>(x, w, out, ws, cnt, step, S, (int)W, ta, st);
  else dispatch_spread_topk<false>(x, w, out, ws, cnt, step, S, (int)W, ta, st);
}

// One slice (cuBLAS without split-K); ring: chain_ring_kernel instead of chain_kernel.
void chain_out(torch::Tensor x, torch::Tensor w, torch::Tensor out, bool ring, bool pdl) {
  check_operands(x, w, out);
  TORCH_CHECK(chain_supported(x.size(0), w.size(0), x.size(1)), "chain: unsupported M=", x.size(0), " N=", w.size(0), " K=", x.size(1));
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (pdl) chain_any<true>(x, w, out, ring, st);
  else chain_any<false>(x, w, out, ring, st);
}

// S = ceil(K / step) slices, one CTA per 8 columns; pbf16: round the partials to bf16 before the reduction.
void split_out(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t step, bool pbf16, bool pdl) {
  check_operands(x, w, out);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(split_supported(M, N, K, step), "split: unsupported M=", M, " N=", N, " K=", K, " step=", step);
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  const int S = num_slices(K, step);
  if (pdl) split_any<true>(x, w, out, step, S, pbf16, st);
  else split_any<false>(x, w, out, step, S, pbf16, st);
}

// The same over all SMs: ws fp32 >= N/8 * S * 128 (any contents), cnt int32 >= N/8 (zero before the first call; the
// kernel leaves it zero again); W slice warps per CTA (1..4).
void spread_out(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t step, bool pbf16, torch::Tensor ws,
                torch::Tensor cnt, int64_t W, bool pdl) {
  check_operands(x, w, out);
  const int M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(spread_supported(M, N, K, step), "spread: unsupported M=", M, " N=", N, " K=", K, " step=", step);
  const int S = num_slices(K, step);
  TORCH_CHECK(ws.is_cuda() && ws.scalar_type() == at::kFloat && ws.is_contiguous() && ws.numel() >= (int64_t)(N / 8) * S * 128,
              "ws: fp32 [N/8 * S * 128]");
  TORCH_CHECK(cnt.is_cuda() && cnt.scalar_type() == at::kInt && cnt.is_contiguous() && cnt.numel() >= N / 8, "cnt: int32 [N/8]");
  TORCH_CHECK(W >= 1 && W <= 4, "W in 1..4");
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t st = c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
  if (pdl) spread_any<true>(x, w, out, ws, cnt, step, S, (int)W, pbf16, st);
  else spread_any<false>(x, w, out, ws, cnt, step, S, (int)W, pbf16, st);
}

// The CUDA-graph capture sequence the current stream is part of (0 when it is not capturing).
int64_t capture_id() {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  unsigned long long id = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(c10::cuda::getCurrentCUDAStream().stream(), &status, &id));
  return status == cudaStreamCaptureStatusActive ? (int64_t)id : 0;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("capture_id", &capture_id);
  m.def("chain_out", &chain_out, "one-slice chain", py::arg("x"), py::arg("w"), py::arg("out"), py::arg("ring") = false,
        py::arg("pdl") = false);
  m.def("split_out", &split_out, "split-K slices, one CTA per 8 columns", py::arg("x"), py::arg("w"), py::arg("out"),
        py::arg("step"), py::arg("pbf16"), py::arg("pdl") = false);
  m.def("spread_out", &spread_out, "split-K slices over all SMs, last CTA reduces", py::arg("x"), py::arg("w"),
        py::arg("out"), py::arg("step"), py::arg("pbf16"), py::arg("ws"), py::arg("cnt"), py::arg("W"),
        py::arg("pdl") = false);
  m.def("spread_topk_out", &spread_topk_out, "spread + DeepSeek-V4 routing top-6 in one launch (step 35)", py::arg("x"),
        py::arg("w"), py::arg("out"), py::arg("step"), py::arg("ws"), py::arg("cnt"), py::arg("W"), py::arg("pdl"),
        py::arg("bias"), py::arg("is_padding"), py::arg("out_w"), py::arg("out_ids"), py::arg("scale"),
        py::arg("input_ids"), py::arg("bias_vl"), py::arg("image_lo"));
  m.def("chain_supported", &chain_supported);
  m.def("split_supported", &split_supported);
  m.def("spread_supported", &spread_supported);
}
