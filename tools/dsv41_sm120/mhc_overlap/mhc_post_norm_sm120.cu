// DeepSeek-V4.1 shifted mHC on sm_120: the critical path of one sublayer boundary in one launch.
//
// Between two sublayers vLLM's decode step runs two TileLang kernels: `mhc_fused_tilelang` (the
// post-mapping of the four residual streams fused with the fn projection GEMM, grid
// [tokens, 12, 8] x 128) and `mhc_pre_big_fuse_with_norm` (split sums, sigmoids, Sinkhorn, the
// collapse of the streams with the carried pre-mix, RMSNorm; grid [tokens] x 96). Only part of
// that is on the critical path: the next sublayer needs the collapsed, normalized input, and
// that depends on the post-mapped streams and the pre-mix the previous sublayer produced - not
// on this sublayer's projection, whose coefficients (post mix, residual mix, next pre-mix) are
// first read after the next sublayer. This kernel computes exactly the critical part - post-mix,
// the bf16 streams, the collapse, the RMSNorm, the draft aux - with one cluster of H/1024 CTAs x
// 128 threads per token (one CTA per TileLang hidden block of 1024 columns), so the projection and
// the Sinkhorn can run on a side stream behind the sublayer (upstream's `mhc_pre_delayed_overlap`
// design, which is gated to SM100 + DeepGEMM).
//
// Why a cluster: the one-CTA version (H/8 = 640 threads per token) was issue-bound on its single
// SM - 552 instructions per warp, 20 warps, 2.9 us at H = 5120 and 0.33 us less per 1024 columns
// removed (ncu, RTX PRO 6000). Five CTAs on five SMs do the same post-mix in 1.5 us; the sum of
// squares needs all H collapsed values, so every CTA writes its 1024 bf16 to a [T, H] workspace in
// L2, the cluster synchronizes once (barrier.cluster: its MEMBAR.ALL.GPU publishes the stores, the
// wait acquires the peers'), and each CTA's 64 TileLang threads read the five blocks back with ten
// 16-byte loads issued together and reproduce TileLang's chains redundantly, so no rsqrt has to be
// broadcast: 2.9 -> 2.2 us per PDL launch at the served shape. Distributed shared memory was
// measured and rejected: on sm_120 ld.shared::cluster is emulated with generic loads into the peer
// SM's shared window (S2UR SR_SWINHI + LD.E), ten of them cost 1.4 us, and a CTA may not exit
// while a peer still reads its shared memory (a second barrier).
//
// Per token i:
//   new_r[j, h]     = post_layer_mix[j] * x[h] + sum_k comb_res_mix[k, j] * residual[k, h]   (fp32, TileLang's order)
//   residual_out    = bf16(new_r)
//   collapsed[h]    = bf16( sum_c pre_mix_in[c] * float(residual_out[c, h]) )               (fma chain from 0)
//   layer_input[h]  = bf16( (float(collapsed[h]) * rsqrt(sum_h collapsed[h]^2 / H + eps)) * w[h] )
//   aux[h]          = bf16( (sum_c float(residual_out[c, h])) / hc )                        (optional)
//
// Bit-identical to the TileLang pair: the post-mix reproduces the contraction nvcc chose for
// mhc_fused_tilelang's / mhc_post_tilelang's `pm * x + cm[0] * r0 + ...` (the first product
// rounded, pm * x fused into it, then one fma per remaining stream - mode 1 below; the test shows
// the other two candidates differ in the last bit), the collapse and the sum of squares reproduce
// mhc_pre_big_fuse_with_norm (16 positions per thread over 64 threads, 0,8,1,9,... summation, the
// 64-wide butterfly), see mhc_pre_norm/mhc_pre_norm_sm120.cu.
//
// Launched with programmatic stream serialization (PDL, `pdl=`, default on): the CTAs come up
// while the kernel that produces x drains. Before griddepcontrol.wait the kernel reads only the
// norm weight; x, the streams and the coefficients (all written by earlier kernels - which, if the
// predecessor releases its dependents early, may still be running) and every store come after it.
// In the served graph the kernel is the only child of the sublayer's NCCL all-reduce (the side
// stream joins onto the all-reduce node, see the patcher) and starts 0.2 us after it, like the
// TileLang kernel it replaced; with a second parent, 2.2 us.
//
// Optional (`q_data`, `q_scale`; template kQuant - the kernel without them is unchanged): the MXFP8
// copy of layer_input the sublayer's first linear consumes (fused_wqa_wkv, the shared experts' w13,
// the dense MLPs' w13: the vLLM-Moet GEMV / FlashInfer's mm_mxfp8 take a pre-quantized activation
// through QuantizedActivation). The same bytes as the standalone MXFP8 quantization kernel that
// otherwise runs between this kernel and the GEMV (two per layer, 3.0-3.5 us each in the served graph
// with PDL; the GEMV waits for it), produced here by the lanes that already hold the eight rounded
// bf16 values: two xor-shuffles and one 8-byte store per lane. The bf16 layer_input is still written
// - the router, the indexer's weights_proj, wk and the routed experts read it.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cstdint>
#include <unordered_map>

namespace cg = cooperative_groups;

namespace {

// [vllm-moet] P2P all-reduce consumer fused into the boundary kernel (step 24): x is this rank's partial sum; the other
// three ranks' partials sit in the slots of the one-shot push buffer (p2p_ar/p2p_allreduce_sm120.cu: data
// [NSLOTS][4 src][M_MAX][H] bf16, flags [NSLOTS][4 src][32] u32, ctrl[0] = completed all-reduces). The kernel waits
// for the three remote flags and adds the four contributions in NCCL's order with a bf16 rounding per add (order: a
// byte per 8 elements, r0 | r1 << 2 | r2 << 4 | r3 << 6 for ((x_r0 + x_r1) + x_r2) + x_r3, measured at start-up by
// p2p_allreduce_sm120.nccl_order_tables - NCCL's bits, as the separate one-shot consumer), then proceeds as the plain
// kernel; its last CTA bumps ctrl[0].
constexpr int kARSlots = 4;
constexpr int kARSrc = 4;
constexpr int kARFlagStride = 32;

__device__ __forceinline__ unsigned ar_ld_relaxed_sys(const unsigned* p) {
  unsigned v;
  asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void ar_fence_acquire_sys() {
  asm volatile("fence.acquire.sys;" ::: "memory");
}
__device__ __forceinline__ unsigned ar_ld_volatile(const unsigned* p) {
  unsigned v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

constexpr int kHC = 4;
constexpr int kVec = 8;         // bf16 per thread
constexpr int kTLBlock = 1024;  // TileLang's hidden_block for H % 1024 == 0
constexpr int kTLThreads = 64;  // TileLang's collapse threads (96 minus warp 0)
constexpr int kMaxH = 5120;
constexpr int kMaxThreads = kMaxH / kVec;

template <int kMode>
__device__ __forceinline__ float post_mix_value(const float pm, const float xf, const float (&cm)[kHC * kHC], const int j,
                                                const float (&rf)[kHC]) {
  // cm[k * kHC + j] multiplies stream k into stream j (TileLang: cm[k, j] * residual_in[k])
  float v;
  if (kMode == 0) {
    v = pm * xf;
#pragma unroll
    for (int k = 0; k < kHC; ++k) v = fmaf(cm[k * kHC + j], rf[k], v);
  } else if (kMode == 1) {
    v = fmaf(pm, xf, cm[j] * rf[0]);
#pragma unroll
    for (int k = 1; k < kHC; ++k) v = fmaf(cm[k * kHC + j], rf[k], v);
  } else {
    v = __fmul_rn(pm, xf);
#pragma unroll
    for (int k = 0; k < kHC; ++k) v = __fadd_rn(v, __fmul_rn(cm[k * kHC + j], rf[k]));
  }
  return v;
}

// The 24 per-token coefficients as six 16-byte loads instead of 24 scalar ones (the same values in the same registers;
// the host checks the 16-byte alignment): 18 fewer LDG per warp and less LSU queue pressure in the prologue (ncu at the
// served shape: 30 LDG per warp, lg_throttle 7.5 % of the stall samples). Uses plain coherent vector loads (not __ldg /
// const __restrict__) so ptxas never emits LDG.E.CONSTANT that could hoist above griddepcontrol.wait (ACQBULK).
__device__ __forceinline__ void load_coefficients(float* pm_p, float* pre_p, float* cm_p,
                                                  float (&pm)[kHC], float (&pre)[kHC],
                                                  float (&cm)[kHC * kHC]) {
  const float4 a = *reinterpret_cast<float4*>(pm_p);
  const float4 b = *reinterpret_cast<float4*>(pre_p);
  pm[0] = a.x; pm[1] = a.y; pm[2] = a.z; pm[3] = a.w;
  pre[0] = b.x; pre[1] = b.y; pre[2] = b.z; pre[3] = b.w;
#pragma unroll
  for (int q = 0; q < kHC; ++q) {
    const float4 c = *(reinterpret_cast<float4*>(cm_p) + q);
    cm[4 * q + 0] = c.x; cm[4 * q + 1] = c.y; cm[4 * q + 2] = c.z; cm[4 * q + 3] = c.w;
  }
}

// The MXFP8 copy of layer_input (kQuant): FlashInfer's quantization recipe, the one the standalone
// MXFP8QuantizeSwizzledKernel in front of the sublayer's first GEMV applies to this very tensor (vLLM's
// query_quant.py reproduces it bit for bit, tools/dsv41_sm120/sm120_gemv/ carries the same helpers): the amax of the
// 32-block, normalized = amax * fp32(1/448), the ue8m0 scale is its exponent rounded up unless the mantissa is zero or
// the value is a small subnormal, capped at 254, 0 for an all-zero block; the values are multiplied by 2^(127 - sf)
// and rounded to e4m3 with saturation. The scale bytes go to FlashInfer's F8_128x4 swizzled layout (rows padded to 128,
// 32-blocks to 4; only the real (token, block) bytes are written, as the consumers read only those).
__device__ __forceinline__ uint32_t mxfp8_block_sf(float amax) {
  const float normalized = amax * __uint_as_float(0x3b124925u);  // fp32(1.0 / 448.0)
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t exponent = (bits >> 23) & 255u, mantissa = bits & 0x7FFFFFu;
  const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
  const uint32_t sf = min(exponent + (bump ? 1u : 0u), 254u);
  return normalized <= 0.0f ? 0u : sf;
}
__device__ __forceinline__ float mxfp8_inv_scale(uint32_t sf) {
  return sf == 0u ? 0.0f : __uint_as_float((254u - sf) << 23);
}
// two floats -> two e4m3 (round to nearest, saturate to +-448); lo lands in the low byte
__device__ __forceinline__ uint32_t cvt_e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// F8_128x4: byte offset of (row, 32-block kc) with num_k_tiles = ceil(K / 128)
__device__ __forceinline__ int mxfp8_sf_offset(int row, int kc, int num_k_tiles) {
  const int mt = row >> 7, r = row & 127, a = r >> 5, b = r & 31;
  const int kt = kc >> 2, c = kc & 3;
  return (((mt * num_k_tiles + kt) * 32 + b) * 4 + a) * 4 + c;
}

// One token per cluster of H/1024 CTAs x 128 threads (one TileLang block each); the blocks exchange their collapsed
// values through the [T, H] workspace in L2 and one cluster barrier - see the header.
constexpr int kBlockThreads = kTLBlock / kVec;  // 128

template <int kMode, bool kPDL, bool kAR, bool kQuant>
__global__ void __launch_bounds__(kBlockThreads) mhc_post_norm_kernel(
    __nv_bfloat16* x,                               // [T, H] (kAR: this rank's partial; dynamic PDL input)
    __nv_bfloat16* residual_in,                     // [T, kHC, H] (dynamic PDL input)
    float* post_layer_mix,                          // [T, kHC] (dynamic PDL input)
    float* comb_res_mix,                            // [T, kHC, kHC] (dynamic PDL input)
    float* pre_mix_in,                              // [T, kHC] (dynamic PDL input)
    const __nv_bfloat16* __restrict__ norm_w,       // [H] (static read-only weight)
    __nv_bfloat16* __restrict__ residual_out,       // [T, kHC, H]
    __nv_bfloat16* __restrict__ layer_input,        // [T, H]
    __nv_bfloat16* __restrict__ aux,                // [T, H] or nullptr
    const int H, const float norm_eps,
    __nv_bfloat16* ar_buf,                          // kAR: [kARSlots][kARSrc][ar_mmax][H] (dynamic)
    unsigned* ar_flags,                             // kAR: [kARSlots][kARSrc][kARFlagStride] (dynamic)
    unsigned* __restrict__ ar_ctrl,                 // kAR: [0] seq, [4] CTA counter
    const int ar_rank, const int ar_mmax,
    const uint8_t* __restrict__ ar_order,           // kAR: [T * H / 8] NCCL's summation order (static lookup)
    __nv_bfloat16* __restrict__ ar_x_out,           // kAR: [T, H] the reduced x (the side stream's projection reads it)
    __nv_bfloat16* __restrict__ scratch,            // [T, H] bf16 workspace: every block's collapsed values
    uint8_t* __restrict__ q_data,                   // kQuant: [T, H] e4m3 of layer_input
    uint8_t* __restrict__ q_scale,                  // kQuant: F8_128x4 ue8m0 scales (ceil(T/128)*128 x H/32 bytes)
    const int q_ktiles,                             // kQuant: H / 128
    uint8_t* __restrict__ q_scale_rm) {             // optional row-major [T, H/32] ue8m0 scales for b12x_moe_fused
  __shared__ float s_red[kTLThreads + 4];
  const int nb = H / kTLBlock;                            // CTAs per token = cluster size (1 => non-cluster launch)
  const int b = (nb > 1) ? static_cast<int>(cg::this_cluster().block_rank()) : 0;  // this CTA's TileLang block
  const int i = blockIdx.x / nb;                          // token
  const int ct = threadIdx.x;
  const int h0 = b * kTLBlock + ct * kVec;
  const unsigned full = 0xffffffffu;

  // All loads in flight first.
  __nv_bfloat16* rrow = residual_in + static_cast<int64_t>(i) * kHC * H;
  uint4 rv[kHC], wv, xv;
  float pm[kHC], pre[kHC], cm[kHC * kHC];
  if constexpr (kPDL) {
    // the kernel may start while the one producing x still runs: only the weight before the wait
    wv = *reinterpret_cast<const uint4*>(norm_w + h0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    // a PDL-launched successor may start its own prologue now; its wait covers this grid's completion
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int c = 0; c < kHC; ++c) rv[c] = *reinterpret_cast<uint4*>(rrow + c * H + h0);
    load_coefficients(post_layer_mix + i * kHC, pre_mix_in + i * kHC, comb_res_mix + i * kHC * kHC, pm, pre, cm);
    if constexpr (!kAR) xv = *reinterpret_cast<uint4*>(x + static_cast<int64_t>(i) * H + h0);
  } else {
#pragma unroll
    for (int c = 0; c < kHC; ++c) rv[c] = *reinterpret_cast<uint4*>(rrow + c * H + h0);
    wv = *reinterpret_cast<const uint4*>(norm_w + h0);
    load_coefficients(post_layer_mix + i * kHC, pre_mix_in + i * kHC, comb_res_mix + i * kHC * kHC, pm, pre, cm);
    if constexpr (!kAR) xv = *reinterpret_cast<uint4*>(x + static_cast<int64_t>(i) * H + h0);
  }
  unsigned ar_seq = 0u;
  int ar_slot = 0;
  if constexpr (kAR) {
    // the all-reduce: wait for the three peers' partials of this sequence number, add them in NCCL's order
    ar_seq = ar_ld_volatile(ar_ctrl) + 1u;
    ar_slot = static_cast<int>(ar_seq % kARSlots);
    if (ct < kARSrc && ct != ar_rank) {
      const unsigned* f = ar_flags + static_cast<int64_t>(ar_slot * kARSrc + ct) * kARFlagStride;
      while (static_cast<int>(ar_ld_relaxed_sys(f) - ar_seq) < 0) {}
      ar_fence_acquire_sys();
    }
    __syncthreads();
    __threadfence();
    const unsigned ord = ar_order[(static_cast<int64_t>(i) * H + h0) >> 3];
    uint4 v[kARSrc];
#pragma unroll
    for (int p = 0; p < kARSrc; ++p) {
      const int sidx = static_cast<int>((ord >> (2 * p)) & 3u);
      v[p] = sidx == ar_rank ? *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(i) * H + h0)
                             : __ldcg(reinterpret_cast<const uint4*>(
                                   ar_buf + (static_cast<int64_t>(ar_slot * kARSrc + sidx) * ar_mmax + i) * H + h0));
    }
    __nv_bfloat162* xo = reinterpret_cast<__nv_bfloat162*>(&xv);
#pragma unroll
    for (int k = 0; k < kVec / 2; ++k) {
      xo[k] = __hadd2(__hadd2(__hadd2(reinterpret_cast<const __nv_bfloat162*>(&v[0])[k],
                                      reinterpret_cast<const __nv_bfloat162*>(&v[1])[k]),
                              reinterpret_cast<const __nv_bfloat162*>(&v[2])[k]),
                      reinterpret_cast<const __nv_bfloat162*>(&v[3])[k]);
    }
    *reinterpret_cast<uint4*>(ar_x_out + static_cast<int64_t>(i) * H + h0) = xv;
  }

  // post-mix -> bf16 streams; collapse + aux from the rounded streams
  uint4 ov[kHC];
  uint4 cv;  // the eight bf16-rounded collapsed values
  float auxv[kVec];
  {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* r2[kHC];
#pragma unroll
    for (int c = 0; c < kHC; ++c) r2[c] = reinterpret_cast<const __nv_bfloat162*>(&rv[c]);
    __nv_bfloat162* o2[kHC];
#pragma unroll
    for (int c = 0; c < kHC; ++c) o2[c] = reinterpret_cast<__nv_bfloat162*>(&ov[c]);
    __nv_bfloat162* c2 = reinterpret_cast<__nv_bfloat162*>(&cv);
#pragma unroll
    for (int p = 0; p < kVec / 2; ++p) {
      const float2 xf = __bfloat1622float2(x2[p]);
      float rfx[kHC], rfy[kHC];
#pragma unroll
      for (int c = 0; c < kHC; ++c) {
        const float2 f = __bfloat1622float2(r2[c][p]);
        rfx[c] = f.x;
        rfy[c] = f.y;
      }
      float col_x = 0.f, col_y = 0.f, aux_x = 0.f, aux_y = 0.f;
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        const float nx = post_mix_value<kMode>(pm[j], xf.x, cm, j, rfx);
        const float ny = post_mix_value<kMode>(pm[j], xf.y, cm, j, rfy);
        const __nv_bfloat162 nb2 = __floats2bfloat162_rn(nx, ny);
        o2[j][p] = nb2;
        const float2 nf = __bfloat1622float2(nb2);
        col_x = fmaf(pre[j], nf.x, col_x);
        col_y = fmaf(pre[j], nf.y, col_y);
        aux_x = aux_x + nf.x;
        aux_y = aux_y + nf.y;
      }
      c2[p] = __floats2bfloat162_rn(col_x, col_y);
      auxv[2 * p] = aux_x;
      auxv[2 * p + 1] = aux_y;
    }
  }
  __nv_bfloat16* orow = residual_out + static_cast<int64_t>(i) * kHC * H;
#pragma unroll
  for (int c = 0; c < kHC; ++c) *reinterpret_cast<uint4*>(orow + c * H + h0) = ov[c];
  *reinterpret_cast<uint4*>(scratch + static_cast<int64_t>(i) * H + h0) = cv;  // this block's collapsed values, for every block
  if (aux != nullptr) {
    uint4 av;
    __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&av);
#pragma unroll
    for (int p = 0; p < kVec / 2; ++p) {
      a2[p] = __floats2bfloat162_rn(auxv[2 * p] / static_cast<float>(kHC), auxv[2 * p + 1] / static_cast<float>(kHC));
    }
    *reinterpret_cast<uint4*>(aux + static_cast<int64_t>(i) * H + h0) = av;
  }
  // every block's collapsed values are in L2: the arrive's MEMBAR.ALL.GPU publishes this block's stores, the wait
  // acquires the peers'. When nb == 1 the launch omits cudaLaunchAttributeClusterDimension (avoiding SM120's
  // 12x residency collapse from 24 -> 2 CTAs/SM under clusterDim=(1,1,1), RD10 Front X).
  if (nb > 1) {
    cg::this_cluster().sync();
  } else {
    __threadfence_block();
    __syncthreads();
  }

  // TileLang's sum of squares, in its order, by 64 threads - in every CTA of the cluster (the five blocks' values
  // come over distributed shared memory; position b * 1024 + half * 512 + ct * 8 + e for j = half * 8 + e)
  if (ct < kTLThreads) {
    float part[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) part[j] = 0.f;
    // all ten 16-byte reads (five blocks x two halves) issued together from L2, then TileLang's chains in block order
    constexpr int kMaxBlocks = kMaxH / kTLBlock;  // 5
    const __nv_bfloat16* row = scratch + static_cast<int64_t>(i) * H;
    uint4 v0[kMaxBlocks], v1[kMaxBlocks];
#pragma unroll
    for (int bb = 0; bb < kMaxBlocks; ++bb) {
      if (bb < nb) {
        v0[bb] = __ldcg(reinterpret_cast<const uint4*>(row + bb * kTLBlock + ct * kVec));
        v1[bb] = __ldcg(reinterpret_cast<const uint4*>(row + bb * kTLBlock + 512 + ct * kVec));
      }
    }
#pragma unroll
    for (int bb = 0; bb < kMaxBlocks; ++bb) {
      if (bb < nb) {
        const __nv_bfloat16* e0 = reinterpret_cast<const __nv_bfloat16*>(&v0[bb]);
        const __nv_bfloat16* e1 = reinterpret_cast<const __nv_bfloat16*>(&v1[bb]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const float v = __bfloat162float(j < 8 ? e0[j] : e1[j - 8]);
          part[j] = fmaf(v, v, part[j]);
        }
      }
    }
    float sumsq = 0.f;
#pragma unroll
    for (int r = 0; r < 16; ++r) sumsq = sumsq + part[((r & 1) * 8) + (r >> 1)];
    s_red[ct] = sumsq;
  }
  __syncthreads();
  if (ct < kTLThreads) {
    // AllReduce<SumOp, 64>: the xor-32 step through shared memory, then xor 16..1 in the warp
    float sumsq = s_red[ct] + s_red[ct ^ 32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sumsq = sumsq + __shfl_xor_sync(full, sumsq, off);
    if (ct == 0) s_red[kTLThreads] = rsqrtf(sumsq / static_cast<float>(H) + norm_eps);
  }
  __syncthreads();
  const float rsqrt_norm = s_red[kTLThreads];

  // (collapsed * rsqrt) * weight
  {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* c2 = reinterpret_cast<const __nv_bfloat162*>(&cv);
    uint4 lv;
    __nv_bfloat162* l2 = reinterpret_cast<__nv_bfloat162*>(&lv);
#pragma unroll
    for (int p = 0; p < kVec / 2; ++p) {
      const float2 wf = __bfloat1622float2(w2[p]);
      const float2 cf = __bfloat1622float2(c2[p]);
      l2[p] = __floats2bfloat162_rn((cf.x * rsqrt_norm) * wf.x, (cf.y * rsqrt_norm) * wf.y);
    }
    *reinterpret_cast<uint4*>(layer_input + static_cast<int64_t>(i) * H + h0) = lv;
    if constexpr (kQuant) {
      // the MXFP8 copy from the rounded bf16 values: a 32-block is this lane's eight and its three neighbours' (h0 = b *
      // 1024 + ct * 8, so lanes 4m..4m+3 share a block) - two xor-shuffles for the amax, one 8-byte store, one scale byte
      float f[kVec];
      float amax = 0.f;
#pragma unroll
      for (int p = 0; p < kVec / 2; ++p) {
        const float2 v = __bfloat1622float2(l2[p]);
        f[2 * p] = v.x;
        f[2 * p + 1] = v.y;
        amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(full, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(full, amax, 2));
      const uint32_t sf = mxfp8_block_sf(amax);
      const float inv = mxfp8_inv_scale(sf);
      uint2 q;
      q.x = cvt_e4m3x2(f[0] * inv, f[1] * inv) | (cvt_e4m3x2(f[2] * inv, f[3] * inv) << 16);
      q.y = cvt_e4m3x2(f[4] * inv, f[5] * inv) | (cvt_e4m3x2(f[6] * inv, f[7] * inv) << 16);
      *reinterpret_cast<uint2*>(q_data + static_cast<int64_t>(i) * H + h0) = q;
      if ((ct & 3) == 0) {
        q_scale[mxfp8_sf_offset(i, h0 >> 5, q_ktiles)] = static_cast<uint8_t>(sf);
        if (q_scale_rm != nullptr) {
          q_scale_rm[static_cast<int64_t>(i) * (H >> 5) + (h0 >> 5)] = static_cast<uint8_t>(sf);
        }
      }
    }
  }
  if constexpr (kAR) {
    // every CTA has read ar_ctrl[0] and its slot: the last one to finish advances the sequence
    __syncthreads();
    if (ct == 0) {
      __threadfence();
      const unsigned d = atomicAdd(ar_ctrl + 4, 1u);
      if (d == gridDim.x - 1) {
        ar_ctrl[4] = 0u;
        atomicAdd(ar_ctrl, 1u);
      }
    }
  }
  // (no distributed-shared-memory reads: blocks exit independently)
}

// ---------------------------------------------------------------------------------------------
// The projection for the side stream: mixes[s, i, n] = sum over split s of fn[n, j, h] * new_r[j, h]
// and sqrsum[s, i] = sum of new_r^2, with new_r the fp32 post-mix recomputed from the same inputs
// as the kernel above - exactly what mhc_fused_tilelang computes ([T, 12, 8] x 128 CTAs: two
// outputs per CTA, the post-mix recomputed twelve times per token, the fn slice read once per
// token) but with one CTA per (split, block of kTok tokens) holding all 24 outputs (two groups of
// 128 threads, 12 outputs each) and reading each fn value once per token block: 8 x ceil(T / 4)
// CTAs instead of 96 T. It runs behind the sublayer, so what matters is how few SM slots it holds
// for how long, not how fast it is alone (6 us at 1-16 tokens against the TileLang kernel's 3-7).
// Bit-identical to the TileLang kernel: the same position-to-thread mapping (thread t of a split
// takes positions split_start + it * 128 + t), the same fma chains per token and output (post-mix
// mode 1, acc = fma(w, new_r, acc) over (it, j), sqr = fma(new_r, new_r, sqr)), TileLang's warp
// butterfly 16..1 and the cross-warp sum 0..3 in order.

constexpr int kMix = kHC * (kHC + 2);   // 24
constexpr int kSplitThreads = 128;      // TileLang's n_thr
constexpr int kProjGroups = 2;          // 128-thread groups per CTA
constexpr int kProjPer = kMix / kProjGroups;  // outputs per group
constexpr int kProjThreads = kSplitThreads * kProjGroups;

__device__ __forceinline__ uint64_t mhc_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ float ld_fn_ef(const float* p, uint64_t pol) {
  float v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
  return v;
}

template <int kTok, bool kEF>
__global__ void __launch_bounds__(kProjThreads, 1) mhc_proj_kernel(
    const __nv_bfloat16* __restrict__ x,            // [T, H]
    const __nv_bfloat16* __restrict__ residual_in,  // [T, kHC, H]
    const float* __restrict__ post_layer_mix,       // [T, kHC]
    const float* __restrict__ comb_res_mix,         // [T, kHC, kHC]
    const float* __restrict__ fn,                   // [kMix, kHC, H]
    float* __restrict__ mixes,                      // [S, T, kMix]
    float* __restrict__ sqrsum,                     // [S, T]
    const int H, const int S, const int T) {
  __shared__ float s_part[kProjGroups][4][kTok][kProjPer + 1];
  const int s = blockIdx.x, i0 = blockIdx.y * kTok;
  const int tid = threadIdx.x;
  const int g = tid / kSplitThreads, t = tid % kSplitThreads;
  const int warp_in_group = t >> 5, lane = t & 31;
  const int h_per_split = H / S;
  const int h_iters = h_per_split / kSplitThreads;
  const int n0 = g * kProjPer;
  const int n_tok = min(kTok, T - i0);
  const unsigned full = 0xffffffffu;

  float acc[kTok][kProjPer];
#pragma unroll
  for (int tok = 0; tok < kTok; ++tok) {
#pragma unroll
    for (int n = 0; n < kProjPer; ++n) acc[tok][n] = 0.f;
  }
  float sqr[kTok];
#pragma unroll
  for (int tok = 0; tok < kTok; ++tok) sqr[tok] = 0.f;

  float pm_h[kTok][kHC];
  float cm_h[kTok][kHC * kHC];
  uint64_t pol = 0;
  if constexpr (kEF) {
    pol = mhc_evict_first_policy();
#pragma unroll
    for (int tok = 0; tok < kTok; ++tok) {
      const int ic = (tok < n_tok) ? (i0 + tok) : i0;
      const float4 a = __ldg(reinterpret_cast<const float4*>(post_layer_mix + ic * kHC));
      pm_h[tok][0] = a.x; pm_h[tok][1] = a.y; pm_h[tok][2] = a.z; pm_h[tok][3] = a.w;
#pragma unroll
      for (int q = 0; q < kHC; ++q) {
        const float4 c = __ldg(reinterpret_cast<const float4*>(comb_res_mix + ic * kHC * kHC) + q);
        cm_h[tok][4 * q + 0] = c.x; cm_h[tok][4 * q + 1] = c.y; cm_h[tok][4 * q + 2] = c.z; cm_h[tok][4 * q + 3] = c.w;
      }
    }
  }

  for (int it = 0; it < h_iters; ++it) {
    const int pos = s * h_per_split + it * kSplitThreads + t;
    // the post-mix of every token of the block at this position (mode 1, as the kernel above)
    float new_r[kTok][kHC];
#pragma unroll
    for (int tok = 0; tok < kTok; ++tok) {
      const int i = i0 + tok;
      const bool valid = tok < n_tok;
      const int ic = valid ? i : i0;  // clamp the tail to a valid row; its results are discarded
      const float xf = __bfloat162float(x[static_cast<int64_t>(ic) * H + pos]);
      float rf[kHC];
#pragma unroll
      for (int k = 0; k < kHC; ++k) rf[k] = __bfloat162float(residual_in[(static_cast<int64_t>(ic) * kHC + k) * H + pos]);
      if constexpr (kEF) {
#pragma unroll
        for (int j = 0; j < kHC; ++j) new_r[tok][j] = post_mix_value<1>(pm_h[tok][j], xf, cm_h[tok], j, rf);
      } else {
        float pm[kHC], cm[kHC * kHC];
#pragma unroll
        for (int c = 0; c < kHC; ++c) pm[c] = __ldg(post_layer_mix + ic * kHC + c);
#pragma unroll
        for (int e = 0; e < kHC * kHC; ++e) cm[e] = __ldg(comb_res_mix + ic * kHC * kHC + e);
#pragma unroll
        for (int j = 0; j < kHC; ++j) new_r[tok][j] = post_mix_value<1>(pm[j], xf, cm, j, rf);
      }
      if (g == 0) {
#pragma unroll
        for (int j = 0; j < kHC; ++j) sqr[tok] = fmaf(new_r[tok][j], new_r[tok][j], sqr[tok]);
      }
    }
    // each fn value once for the whole token block
    const float* wcol = fn + static_cast<int64_t>(n0) * kHC * H + pos;
#pragma unroll
    for (int n = 0; n < kProjPer; ++n) {
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        const float* wp = wcol + (static_cast<int64_t>(n) * kHC + j) * H;
        const float w = kEF ? ld_fn_ef(wp, pol) : __ldg(wp);
#pragma unroll
        for (int tok = 0; tok < kTok; ++tok) acc[tok][n] = fmaf(w, new_r[tok][j], acc[tok][n]);
      }
    }
  }
  // tl::warp_reduce_sum: butterfly 16, 8, 4, 2, 1
#pragma unroll
  for (int tok = 0; tok < kTok; ++tok) {
#pragma unroll
    for (int n = 0; n < kProjPer; ++n) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[tok][n] = acc[tok][n] + __shfl_xor_sync(full, acc[tok][n], off);
    }
    if (g == 0) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sqr[tok] = sqr[tok] + __shfl_xor_sync(full, sqr[tok], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int tok = 0; tok < kTok; ++tok) {
#pragma unroll
      for (int n = 0; n < kProjPer; ++n) s_part[g][warp_in_group][tok][n] = acc[tok][n];
      if (g == 0) s_part[0][warp_in_group][tok][kProjPer] = sqr[tok];
    }
  }
  __syncthreads();
  // cross-warp sum in warp order, one output per lane; lanes 12..15 of group 0 take the sqrsum
  if (warp_in_group == 0) {
    for (int tok = 0; tok < n_tok; ++tok) {
      const int i = i0 + tok;
      if (lane < kProjPer) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) v = v + s_part[g][w][tok][lane];
        mixes[(static_cast<int64_t>(s) * T + i) * kMix + n0 + lane] = v;
      } else if (g == 0 && lane == kProjPer) {
        float v2 = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) v2 = v2 + s_part[0][w][tok][kProjPer];
        sqrsum[static_cast<int64_t>(s) * T + i] = v2;
      }
    }
  }
}

}  // namespace

void mhc_proj(const at::Tensor& x, const at::Tensor& residual_in, const at::Tensor& post_layer_mix,
              const at::Tensor& comb_res_mix, const at::Tensor& fn, at::Tensor mixes, at::Tensor sqrsum, int64_t tok_block,
              bool fn_ef = false) {
  TORCH_CHECK(residual_in.is_cuda() && residual_in.dim() == 3 && residual_in.scalar_type() == at::kBFloat16 &&
                  residual_in.is_contiguous(),
              "residual: bf16 [T, hc, H] contiguous");
  const int64_t T = residual_in.size(0), hc = residual_in.size(1), H = residual_in.size(2);
  TORCH_CHECK(hc == kHC, "hc_mult must be ", kHC);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(0) == T &&
                  x.size(1) == H,
              "x: bf16 [T, H]");
  TORCH_CHECK(post_layer_mix.is_cuda() && post_layer_mix.scalar_type() == at::kFloat && post_layer_mix.is_contiguous() &&
                  post_layer_mix.numel() == T * kHC,
              "post_layer_mix: fp32 [T, hc]");
  TORCH_CHECK(comb_res_mix.is_cuda() && comb_res_mix.scalar_type() == at::kFloat && comb_res_mix.is_contiguous() &&
                  comb_res_mix.numel() == T * kHC * kHC,
              "comb_res_mix: fp32 [T, hc, hc]");
  TORCH_CHECK(fn.is_cuda() && fn.scalar_type() == at::kFloat && fn.is_contiguous() && fn.numel() == kMix * kHC * H,
              "fn: fp32 [24, hc * H]");
  TORCH_CHECK(mixes.is_contiguous() && mixes.dim() == 3 && mixes.size(1) == T && mixes.size(2) == kMix &&
                  mixes.scalar_type() == at::kFloat,
              "mixes: fp32 [S, T, 24]");
  const int64_t S = mixes.size(0);
  TORCH_CHECK(sqrsum.is_contiguous() && sqrsum.numel() == S * T && sqrsum.scalar_type() == at::kFloat, "sqrsum: fp32 [S, T]");
  TORCH_CHECK(S >= 1 && H % (S * kSplitThreads) == 0, "H must split into S x 128-thread slices");
  TORCH_CHECK(tok_block == 1 || tok_block == 2 || tok_block == 4, "tok_block must be 1, 2 or 4");
  if (T == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(residual_in.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual_in.get_device()).stream();
  auto launch = [&](auto kernel, int tok) {
    kernel<<<dim3(S, (T + tok - 1) / tok), dim3(kProjThreads), 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
        post_layer_mix.data_ptr<float>(), comb_res_mix.data_ptr<float>(), fn.data_ptr<float>(), mixes.data_ptr<float>(),
        sqrsum.data_ptr<float>(), static_cast<int>(H), static_cast<int>(S), static_cast<int>(T));
  };
  const bool use_ef = fn_ef && (reinterpret_cast<uintptr_t>(post_layer_mix.data_ptr()) % 16 == 0) &&
                      (reinterpret_cast<uintptr_t>(comb_res_mix.data_ptr()) % 16 == 0);
  if (use_ef) {
    if (tok_block == 1) launch(mhc_proj_kernel<1, true>, 1);
    else if (tok_block == 2) launch(mhc_proj_kernel<2, true>, 2);
    else launch(mhc_proj_kernel<4, true>, 4);
  } else {
    if (tok_block == 1) launch(mhc_proj_kernel<1, false>, 1);
    else if (tok_block == 2) launch(mhc_proj_kernel<2, false>, 2);
    else launch(mhc_proj_kernel<4, false>, 4);
  }
  C10_CUDA_CHECK(cudaGetLastError());
}

void mhc_post_norm(const at::Tensor& x, const at::Tensor& residual_in, const at::Tensor& post_layer_mix,
                   const at::Tensor& comb_res_mix, const at::Tensor& pre_mix_in, const at::Tensor& norm_w,
                   at::Tensor residual_out, at::Tensor layer_input, const c10::optional<at::Tensor>& aux, double norm_eps,
                   int64_t mode, bool pdl, const c10::optional<at::Tensor>& ar_buf, const c10::optional<at::Tensor>& ar_flags,
                   const c10::optional<at::Tensor>& ar_ctrl, int64_t ar_rank, int64_t ar_mmax,
                   const c10::optional<at::Tensor>& ar_x_out, const c10::optional<at::Tensor>& ar_order,
                   const c10::optional<at::Tensor>& q_data, const c10::optional<at::Tensor>& q_scale,
                   const c10::optional<at::Tensor>& q_scale_rm = c10::nullopt) {
  const bool ar = ar_buf.has_value();
  const bool quant = q_data.has_value();
  if (ar) {
    TORCH_CHECK(ar_flags.has_value() && ar_ctrl.has_value() && ar_x_out.has_value() && 0 <= ar_rank && ar_rank < kARSrc &&
                    residual_in.size(0) <= ar_mmax && ar_x_out->is_contiguous() && ar_x_out->sizes() == x.sizes(),
                "all-reduce: buf, flags, ctrl, x_out [T, H], rank in [0, 4), T <= M_MAX");
    TORCH_CHECK(ar_order.has_value() && ar_order->is_cuda() && ar_order->scalar_type() == at::kByte &&
                    ar_order->is_contiguous() && ar_order->numel() >= x.numel() / 8,
                "all-reduce: order uint8 [T * H / 8] (p2p_allreduce_sm120.push_for_fused)");
  }
  TORCH_CHECK(residual_in.is_cuda() && residual_in.dim() == 3 && residual_in.scalar_type() == at::kBFloat16 &&
                  residual_in.is_contiguous(),
              "residual: bf16 [T, hc, H] contiguous");
  const int64_t T = residual_in.size(0), hc = residual_in.size(1), H = residual_in.size(2);
  TORCH_CHECK(hc == kHC, "hc_mult must be ", kHC);
  TORCH_CHECK(H % kTLBlock == 0 && H <= kMaxH, "H must be a multiple of 1024 up to ", kMaxH);
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(0) == T &&
                  x.size(1) == H,
              "x: bf16 [T, H]");
  TORCH_CHECK(post_layer_mix.is_cuda() && post_layer_mix.scalar_type() == at::kFloat && post_layer_mix.is_contiguous() &&
                  post_layer_mix.numel() == T * kHC,
              "post_layer_mix: fp32 [T, hc]");
  TORCH_CHECK(comb_res_mix.is_cuda() && comb_res_mix.scalar_type() == at::kFloat && comb_res_mix.is_contiguous() &&
                  comb_res_mix.numel() == T * kHC * kHC,
              "comb_res_mix: fp32 [T, hc, hc]");
  TORCH_CHECK(pre_mix_in.is_cuda() && pre_mix_in.scalar_type() == at::kFloat && pre_mix_in.is_contiguous() &&
                  pre_mix_in.numel() == T * kHC,
              "pre_mix_in: fp32 [T, hc]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(post_layer_mix.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(comb_res_mix.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(pre_mix_in.data_ptr()) % 16 == 0,
              "coefficient tensors must be 16-byte aligned (vector loads)");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.scalar_type() == at::kBFloat16 && norm_w.is_contiguous() && norm_w.numel() == H,
              "norm_weight: bf16 [H]");
  TORCH_CHECK(residual_out.is_contiguous() && residual_out.sizes() == residual_in.sizes() &&
                  residual_out.scalar_type() == at::kBFloat16,
              "residual_out: bf16 [T, hc, H]");
  TORCH_CHECK(layer_input.is_contiguous() && layer_input.numel() == T * H && layer_input.scalar_type() == at::kBFloat16,
              "layer_input: bf16 [T, H]");
  if (aux.has_value()) {
    TORCH_CHECK(aux->is_contiguous() && aux->numel() == T * H && aux->scalar_type() == at::kBFloat16, "aux: bf16 [T, H]");
  }
  const int64_t q_ktiles = H / 128;  // H % 1024 == 0
  if (quant) {
    TORCH_CHECK(q_scale.has_value() && q_data->is_cuda() && q_data->is_contiguous() && q_data->numel() == T * H &&
                    q_data->scalar_type() == at::kFloat8_e4m3fn,
                "q_data: float8_e4m3fn [T, H]");
    TORCH_CHECK(q_scale->is_cuda() && q_scale->is_contiguous() && q_scale->scalar_type() == at::kByte &&
                    q_scale->numel() >= ((T + 127) / 128) * 128 * (H / 32),
                "q_scale: uint8 [ceil(T/128)*128 * H/32] (FlashInfer's F8_128x4 swizzled layout)");
  }
  if (T == 0) return;
  const c10::cuda::OptionalCUDAGuard guard(residual_in.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(residual_in.get_device()).stream();
  const int nb = static_cast<int>(H) / kTLBlock;  // CTAs per token (one TileLang block each), launched as a cluster
  // [T, H] bf16 workspace for the blocks' collapsed values; one per device, grown on demand (the eager warm-up before a
  // graph capture sizes it, so a capture sees a fixed address)
  static std::unordered_map<int, at::Tensor> workspaces;
  at::Tensor& scratch = workspaces[residual_in.get_device()];
  if (!scratch.defined() || scratch.numel() < T * H) {
    scratch = at::empty({std::max<int64_t>(T, 64) * H}, residual_in.options().dtype(at::kBFloat16));
  }
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(T * nb);
  config.blockDim = dim3(kBlockThreads);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr[2];
  int num_attrs = 0;
  // RD10 Front X P1 fix: on SM120 (10x16 + 2x14 domains), even clusterDim=(1,1,1) triggers the
  // hard 2 CTAs/SM cluster residency cap (12x drop from 24 -> 2 CTAs/SM!). Only attach
  // cudaLaunchAttributeClusterDimension when nb > 1 (and note SM120 Wave-1 cluster caps at B=2:
  // C=4 <= 92 cl, C=8 <= 44 cl, C=16 <= 20 cl; Domains 0&1 have 14 SMs and blacklist C=15/16).
  if (nb > 1) {
    attr[num_attrs].id = cudaLaunchAttributeClusterDimension;
    attr[num_attrs].val.clusterDim.x = nb;
    attr[num_attrs].val.clusterDim.y = 1;
    attr[num_attrs].val.clusterDim.z = 1;
    num_attrs++;
  }
  if (pdl) {
    attr[num_attrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[num_attrs].val.programmaticStreamSerializationAllowed = 1;
    num_attrs++;
  }
  config.attrs = num_attrs > 0 ? attr : nullptr;
  config.numAttrs = num_attrs;
  auto launch = [&](auto kernel) {
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &config, kernel, reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual_in.data_ptr()), post_layer_mix.data_ptr<float>(),
        comb_res_mix.data_ptr<float>(), pre_mix_in.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr()), reinterpret_cast<__nv_bfloat16*>(layer_input.data_ptr()),
        aux.has_value() ? reinterpret_cast<__nv_bfloat16*>(aux->data_ptr()) : nullptr, static_cast<int>(H),
        static_cast<float>(norm_eps),
        ar ? reinterpret_cast<__nv_bfloat16*>(ar_buf->data_ptr()) : nullptr,
        ar ? reinterpret_cast<unsigned*>(ar_flags->data_ptr()) : nullptr,
        ar ? reinterpret_cast<unsigned*>(ar_ctrl->data_ptr()) : nullptr, static_cast<int>(ar_rank), static_cast<int>(ar_mmax),
        ar ? ar_order->data_ptr<uint8_t>() : nullptr,
        ar ? reinterpret_cast<__nv_bfloat16*>(ar_x_out->data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(scratch.data_ptr()),
        quant ? reinterpret_cast<uint8_t*>(q_data->data_ptr()) : nullptr,
        quant ? reinterpret_cast<uint8_t*>(q_scale->data_ptr()) : nullptr, static_cast<int>(q_ktiles),
        (quant && q_scale_rm.has_value()) ? reinterpret_cast<uint8_t*>(q_scale_rm->data_ptr()) : nullptr));
  };
  auto by_mode = [&](auto pdl_c, auto ar_c, auto quant_c) {
    constexpr bool P = decltype(pdl_c)::value, A = decltype(ar_c)::value, Q = decltype(quant_c)::value;
    if (mode == 0) launch(mhc_post_norm_kernel<0, P, A, Q>);
    else if (mode == 1) launch(mhc_post_norm_kernel<1, P, A, Q>);
    else launch(mhc_post_norm_kernel<2, P, A, Q>);
  };
  using Y = std::true_type;
  using N = std::false_type;
  if (ar) {
    if (pdl) quant ? by_mode(Y{}, Y{}, Y{}) : by_mode(Y{}, Y{}, N{});
    else quant ? by_mode(N{}, Y{}, Y{}) : by_mode(N{}, Y{}, N{});
  } else {
    if (pdl) quant ? by_mode(Y{}, N{}, Y{}) : by_mode(Y{}, N{}, N{});
    else quant ? by_mode(N{}, N{}, Y{}) : by_mode(N{}, N{}, N{});
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mhc_post_norm", &mhc_post_norm,
        "DeepSeek-V4.1 shifted mHC critical path: post-mix, bf16 streams, collapse with the carried pre-mix, RMSNorm, aux",
        py::arg("x"), py::arg("residual_in"), py::arg("post_layer_mix"), py::arg("comb_res_mix"), py::arg("pre_mix_in"),
        py::arg("norm_w"), py::arg("residual_out"), py::arg("layer_input"), py::arg("aux"), py::arg("norm_eps"),
        py::arg("mode") = 1, py::arg("pdl") = true, py::arg("ar_buf") = py::none(), py::arg("ar_flags") = py::none(),
        py::arg("ar_ctrl") = py::none(), py::arg("ar_rank") = 0, py::arg("ar_mmax") = 64, py::arg("ar_x_out") = py::none(),
        py::arg("ar_order") = py::none(), py::arg("q_data") = py::none(), py::arg("q_scale") = py::none(),
        py::arg("q_scale_rm") = py::none());
  m.def("mhc_proj", &mhc_proj,
        "DeepSeek-V4.1 mHC fn projection of the fp32 post-mix, split partials (mhc_fused_tilelang's outputs, one CTA per token x split)",
        py::arg("x"), py::arg("residual_in"), py::arg("post_layer_mix"), py::arg("comb_res_mix"), py::arg("fn"), py::arg("mixes"),
        py::arg("sqrsum"), py::arg("tok_block") = 4, py::arg("fn_ef") = false);
}
