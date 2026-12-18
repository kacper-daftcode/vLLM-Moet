// SPDX-License-Identifier: Apache-2.0
// Native SM120 (RTX PRO 6000 / RTX 5090, GB202) W4A8 (MXFP4 x MXFP8) Routed MoE engine
// for Mistral 5 / NemoChonk-Flash-422B-A24B-Preview (non-gated Clamped ReLU^2, E=512, topk=10,
// H_latent=1536, N_tp4=1792 — and generic H%128==0, N%128==0).
//
// Key SM120 architectural features:
//   1. Uses native Blackwell SM120 block-scaled Tensor Core instruction:
//        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0
//   2. Non-gated W1 -> in-register fused Clamped ReLU^2 (scale * tanh(x/scale) -> bf16 -> relu^2 -> bf16)
//      + warp-local 32-col MXFP8 (e4m3 + ue8m0) quantization directly inside the FC1 epilogue:
//      ZERO intermediate BF16 projections DRAM round-trip and ZERO cross-CTA gate/up sync!
//   3. Single prepared step-major weight layout shared by BOTH decode and prefill:
//        W  : [E][N/128][K/32][4 n32-chunks][32 lanes][16 B (4 x u32)]
//             where word nt (0..3) packs lo16 = k[4c..4c+3], hi16 = k[16+4c..16+4c+3] of col w*32+nt*8+q.
//        SF : [E][N/128][K/128][128 cols] uint32 (4 consecutive UE8M0 bytes per K128 slice).
//             Compatible with VMM CU_MEM_ALLOCATION_COMP_GENERIC=1 (1.75x GDDR7 scale read BW).
//   4. Strictly disjoint cp.async multi-stage SMEM ring (RD8 Note #028 WAW-safe) + relaxed GPU polls
//      with 0 CCTL.IVALL (RD7 Note #025) + 100% deterministic FP32 top-k sum (zero FP atomics).
//   5. Two regimes:
//        - Decode (M <= 64): persistent fused FC1(+act+quant) -> FC2 kernel (2 CTAs/SM) + deterministic topk_sum.
//        - Prefill (M > 64): fast GPU routing frontend + tiled 64x128 (8-warp) FC1(+act+quant) + FC2 + topk_sum.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <vector>

namespace nemochonk_moe_w4a8 {

constexpr int kTileN = 128;
constexpr int kMaxExperts = 1024;

// -----------------------------------------------------------------------------
// Low-level PTX helpers (SM120 / Blackwell)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}
__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}
__device__ __forceinline__ void st_shared_u32(uint32_t addr, uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(v));
}
__device__ __forceinline__ void st_shared_zero16(uint32_t addr) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(addr), "r"(0u));
}
__device__ __forceinline__ uint32_t ld_sh32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr));
  return v;
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void fence_acquire_gpu() {
  asm volatile("fence.acquire.gpu;" ::: "memory");
}
__device__ __forceinline__ void st_release_gpu(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Spread 8 packed FP4 E2M1 nibbles (uint32) into two E2M1 byte-container words (nibble in bits 5:2).
// Input word packs lo16 = k[4c..4c+3], hi16 = k[16+4c..16+4c+3] -> lo = b0, hi = b1.
__device__ __forceinline__ void spread_e2m1x8(uint32_t packed, uint32_t& lo, uint32_t& hi) {
  asm("{\n"
      ".reg .b32 s, t;\n"
      "shl.b32 s, %2, 2;\n"
      "shr.u32 t, %2, 2;\n"
      "prmt.b32 %0, s, t, 0x5140;\n"
      "prmt.b32 %1, s, t, 0x7362;\n"
      "and.b32 %0, %0, 0x3C3C3C3C;\n"
      "and.b32 %1, %1, 0x3C3C3C3C;\n"
      "}\n"
      : "=r"(lo), "=r"(hi)
      : "r"(packed));
}

template <int KB>
__device__ __forceinline__ void qmma_w4a8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %13};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(KB), "n"(0));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ float bf16_round_f32(float x) {
  uint16_t h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return __uint_as_float((uint32_t)h << 16);
}

// ML5 Clamped ReLU^2:
//   clamped = bf16(scale * tanh(x / scale))
//   out     = bf16(relu(clamped)^2)
// For x <= 0, tanh(x/scale) <= 0 -> relu == 0 -> out == 0 (skip MUFU.TANH completely!).
__device__ __forceinline__ float eval_clamped_relu2(float x, float clamp_scale, float inv_clamp_scale) {
  if (!(x > 0.0f)) {
    return (x != x) ? x : 0.0f;  // propagate NaN, zero out <= 0
  }
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp_scale));
  float c = bf16_round_f32(clamp_scale * t);
  return bf16_round_f32(c * c);
}

// Compute upward power-of-two UE8M0 scale byte and reciprocal from a non-negative 32-element amax.
// Matches vLLM/Mistral MXFP8 exact UE8M0 formula (wide_residual.py / FlashInfer).
__device__ __forceinline__ uint32_t amax_to_ue8m0(float amax, float& inv_scale) {
  float sc = __fmul_rn(amax, 1.0f / 448.0f);
  uint32_t bits = __float_as_uint(sc);
  uint32_t exp = (bits >> 23) & 0xFFu;
  uint32_t mant = bits & 0x7FFFFFu;
  uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
  uint32_t e8m0 = exp + round_up;
  if (e8m0 > 254u) e8m0 = 254u;
  inv_scale = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
  return e8m0;
}

__device__ __forceinline__ uint16_t pack_e4m3x2(float v0, float v1) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v0), "f"(v1));
  return r;
}

// -----------------------------------------------------------------------------
// Weight & Scale Preparation Kernel (run once at load time, zero extra VRAM)
// Raw W  : [E, N, K/2] uint8   (N % 128 == 0, K % 128 == 0)
// Raw SF : [E, N, K/32] uint8  (linear UE8M0)
// Out W  : [E, N/128, K/32, 4, 32, 4] uint32  (16 B per lane)
// Out SF : [E, N/128, K/128, 128] uint32      (4 UE8M0 bytes per col per K128 slice)
// -----------------------------------------------------------------------------
__global__ void prepare_weights_kernel(const uint8_t* __restrict__ w_raw, const uint8_t* __restrict__ sf_raw,
                                       uint32_t* __restrict__ w_out, uint32_t* __restrict__ sf_out, int E, int N,
                                       int K) {
  const int n_tiles = N / 128;
  const int k32_cnt = K / 32;
  const int k128_cnt = K / 128;
  const int64_t total_lanes = (int64_t)E * n_tiles * k32_cnt * 128;
  const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;

  for (int64_t idx = tid; idx < total_lanes; idx += stride) {
    const int l = (int)(idx & 31);
    const int w = (int)((idx >> 5) & 3);
    int64_t tmp = idx >> 7;
    const int kb = (int)(tmp % k32_cnt);
    tmp /= k32_cnt;
    const int nt128 = (int)(tmp % n_tiles);
    const int e = (int)(tmp / n_tiles);

    const int q = l >> 2;
    const int c = l & 3;
    uint4 pack;
    uint32_t* pw = reinterpret_cast<uint32_t*>(&pack);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int row = nt128 * 128 + w * 32 + nt * 8 + q;
      const uint8_t* src = w_raw + ((int64_t)e * N + row) * (K / 2) + kb * 16;
      const uint16_t lo16 = *reinterpret_cast<const uint16_t*>(src + 2 * c);
      const uint16_t hi16 = *reinterpret_cast<const uint16_t*>(src + 8 + 2 * c);
      pw[nt] = (uint32_t)lo16 | ((uint32_t)hi16 << 16);
    }
    *reinterpret_cast<uint4*>(w_out + idx * 4) = pack;
  }

  const int64_t total_sf = (int64_t)E * n_tiles * k128_cnt * 128;
  for (int64_t idx = tid; idx < total_sf; idx += stride) {
    const int col = (int)(idx & 127);
    int64_t tmp = idx >> 7;
    const int s = (int)(tmp % k128_cnt);
    tmp /= k128_cnt;
    const int nt128 = (int)(tmp % n_tiles);
    const int e = (int)(tmp / n_tiles);

    const int row = nt128 * 128 + col;
    const uint8_t* src = sf_raw + ((int64_t)e * N + row) * k32_cnt + s * 4;
    sf_out[idx] = *reinterpret_cast<const uint32_t*>(src);
  }
}

// -----------------------------------------------------------------------------
// Fast MXFP8 Row Quantizer: BF16 [M, K] -> e4m3 [M, K] + packed uint32 [M, K/128]
// One warp per 128 elements (or 1 block of 128 threads = 4 warps per row).
// Each thread processes 4 contiguous BF16 values -> 8 lanes = 1 K32 group!
// -----------------------------------------------------------------------------
__global__ void quant_bf16_to_mxfp8_kernel(const __nv_bfloat16* __restrict__ x, uint32_t* __restrict__ q_out,
                                           uint32_t* __restrict__ sf_out, int M, int K) {
  // Grid: (M * (K / 128)), Block: 32 threads (1 warp = 128 elements = 4 K32 groups!)
  // Lane l handles 4 elements: group g = l >> 3 (0..3), pos in group = (l & 7) * 4.
  const int k128 = K >> 7;
  const int bid = blockIdx.x;
  const int row = bid / k128;
  const int s = bid - row * k128;
  const int lane = threadIdx.x;
  const int g = lane >> 3;
  const int pos = (lane & 7) * 4;

  const uint2 raw = *reinterpret_cast<const uint2*>(x + (int64_t)row * K + s * 128 + g * 32 + pos);
  float v[4];
  v[0] = __uint_as_float((raw.x & 0xFFFFu) << 16);
  v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
  v[2] = __uint_as_float((raw.y & 0xFFFFu) << 16);
  v[3] = __uint_as_float(raw.y & 0xFFFF0000u);

  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int sh = 1; sh <= 4; sh <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, sh));
  }
  float inv;
  const uint32_t e8m0 = amax_to_ue8m0(amax, inv);

  const uint16_t lo = pack_e4m3x2(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv));
  const uint16_t hi = pack_e4m3x2(__fmul_rn(v[2], inv), __fmul_rn(v[3], inv));
  q_out[(int64_t)row * (K >> 2) + s * 32 + lane] = (uint32_t)lo | ((uint32_t)hi << 16);

  // Pack the 4 groups' e8m0 bytes (from lanes 0, 8, 16, 24) into 1 uint32 per K128 slice
  const uint32_t s0 = __shfl_sync(0xffffffffu, e8m0, 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, e8m0, 8);
  const uint32_t s2 = __shfl_sync(0xffffffffu, e8m0, 16);
  const uint32_t s3 = __shfl_sync(0xffffffffu, e8m0, 24);
  if (lane == 0) {
    sf_out[(int64_t)row * k128 + s] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
}

// -----------------------------------------------------------------------------
// In-register FC1 epilogue helper:
// Warp holds 4 consecutive n8 tiles (32 contiguous cols = 1 MXFP8 scale group!).
// Lane (q, c) has acc[0..3][0..1] for row_a and acc[0..3][2..3] for row_b.
// Computes Clamped ReLU^2 -> 32-col MXFP8 quant -> stores 32 e4m3 bytes + 1 ue8m0 byte.
// Uses 128 B of warp SMEM scratch (`w_smem`) to transpose lane-strided pairs into contiguous uint4 stores.
// -----------------------------------------------------------------------------
__device__ __forceinline__ void fc1_epilogue_row_mxfp8(const float (&v8)[8], float clamp_scale, float inv_clamp_scale,
                                                       uint32_t* __restrict__ inter_q_row,
                                                       uint8_t* __restrict__ inter_sf_row, int col32_group,
                                                       uint32_t* w_smem, int q, int c, bool valid) {
  float a[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = valid ? eval_clamped_relu2(v8[i], clamp_scale, inv_clamp_scale) : 0.0f;
    amax = fmaxf(amax, fabsf(a[i]));
  }
  // Reduce amax across the 4 lanes c=0..3 sharing the same q (32 contiguous columns!)
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

  float inv;
  const uint32_t e8m0 = amax_to_ue8m0(amax, inv);
  uint16_t p[4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    p[nt] = pack_e4m3x2(__fmul_rn(a[2 * nt], inv), __fmul_rn(a[2 * nt + 1], inv));
  }
  // Write 4 x u16 into warp SMEM [q][nt * 4 + c] -> contiguous 32 bytes for row q!
  uint16_t* row_s = reinterpret_cast<uint16_t*>(w_smem + q * 8);
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    row_s[nt * 4 + c] = p[nt];
  }
  __syncwarp();
  if (valid) {
    // Each of the 4 lanes c=0..3 writes 8 contiguous bytes (uint2) to global `inter_q_row`
    const uint2* src2 = reinterpret_cast<const uint2*>(w_smem + q * 8);
    reinterpret_cast<uint2*>(inter_q_row + col32_group * 8)[c] = src2[c];
    if (c == 0) {
      inter_sf_row[col32_group] = static_cast<uint8_t>(e8m0);
    }
  }
  __syncwarp();
}

// =============================================================================
// REGIME 1: PERSISTENT FUSED DECODE KERNEL (M <= 64, num_pairs <= 640)
//   FC1 (with in-register fused Clamped ReLU^2 + MXFP8 quant) -> FC2
//   Supports arbitrary E <= 512, topk <= 16, H % 128 == 0, N % 128 == 0!
//   Chunks each unique expert into <= 8-row (or <= 16-row) chunks automatically.
// =============================================================================
constexpr int kDecThreads = 128;
constexpr int kDecMaxPairs = 640;
constexpr int kDecMaxChunks = 640;  // worst case: every pair is its own expert/chunk
constexpr int kDecMaxRows = 8;      // R8 decode chunk size (optimal for M <= 64, E=512, topk=10: avg <= 1.25 rows/expert!)

// Decode FC1 V2: 64-col items (28 items/expert -> 280 items at M=1, saturating ALL 188 SMs!)
// Streaming K64 stages (2 x K32), 6 stages -> ONLY 17.4 KB SMEM -> 3+ CTAs/SM!
constexpr int kDecF1Cols = 64;
constexpr int kDecF1Stages = 6;
constexpr int kDecF1A = kDecMaxRows * 64;             // 512 B
constexpr int kDecF1B = 2 * 2 * 32 * 16;              // 2048 B (2 K32 x 2 n32-chunks x 32 lanes x 16 B)
constexpr int kDecF1Sfb = 64 * 4;                     // 256 B (64 cols x 4B K128 scale words)
constexpr int kDecF1Stage = kDecF1A + kDecF1B + kDecF1Sfb;  // 2816 B
constexpr int kDecF1RowScales = 64;                   // >= K/32 bytes (H=1536 -> 48 B), 16B aligned
constexpr int kDecF1Smem = kDecF1Stages * kDecF1Stage + kDecMaxRows * kDecF1RowScales;  // 17,408 B

// Decode FC2: 64-col items (24 items/expert for H=1536), 6 stages = 17,408 B SMEM!
constexpr int kDecF2Cols = 64;
constexpr int kDecF2Stages = 6;
constexpr int kDecF2A = kDecMaxRows * 64;             // 512 B
constexpr int kDecF2B = 2 * 2 * 32 * 16;              // 2048 B
constexpr int kDecF2Sfb = 64 * 4;                     // 256 B
constexpr int kDecF2Stage = kDecF2A + kDecF2B + kDecF2Sfb;  // 2816 B
constexpr int kDecF2RowScales = 128;                  // >= N/32 bytes (TP1 N=4096 -> 128 B)
constexpr int kDecF2Smem = kDecF2Stages * kDecF2Stage + kDecMaxRows * kDecF2RowScales;  // 17,408 B

constexpr int kDecSmem = (kDecF1Smem > kDecF2Smem ? kDecF1Smem : kDecF2Smem) + 4 * 64 * 4;  // ~18.4 KB -> 3-4 CTAs/SM!

// Control block layout (int32)
constexpr int kDecCtrlNext = 0;
constexpr int kDecCtrlFinished = 1;
constexpr int kDecCtrlNReady = 2;
constexpr int kDecCtrlFc1Done = 4;                                    // [chunk] FC1 tiles completed (target = N/128)
constexpr int kDecCtrlReadyList = kDecCtrlFc1Done + kDecMaxChunks;    // [k] k-th ready chunk id (-1 initially)
constexpr int kDecCtrlInts = kDecCtrlReadyList + kDecMaxChunks;

struct DecodeArgs {
  const uint32_t* a_q;         // [M][H/4] e4m3
  const uint32_t* a_sf;        // [M][H/128] packed ue8m0x4
  const uint32_t* w1;          // prepared [E][N/128][H/32][4][32][4] u32
  const uint32_t* w1_sf;       // prepared [E][N/128][H/128][128] u32
  uint32_t* inter_q;           // scratch [num_pairs][N/4] e4m3
  uint32_t* inter_sf;          // scratch [num_pairs][N/128] packed ue8m0x4
  const uint32_t* w2;          // prepared [E][H/128][N/32][4][32][4] u32
  const uint32_t* w2_sf;       // prepared [E][H/128][N/128][128] u32
  const int32_t* ids;          // [num_pairs] int32 (-1 for padding)
  const float* weights;        // [num_pairs] float32
  __nv_bfloat16* route_out;    // [num_pairs][H] bf16
  int* ctrl;                   // [kDecCtrlInts] int32
  float clamp_scale;
  float inv_clamp_scale;
  int num_pairs;
  int topk;
  int H;                       // latent dim (1536)
  int N;                       // intermediate dim per rank (1792)
  int num_experts;             // 512
  int pf_depth;                // L2 prefetch depth in K64 steps
  int use_ef;                  // 1 = L2::evict_first on weights
};

// Shared-memory chunk table built identically on every CTA (deterministic!)
struct DecodeTables {
  int16_t chunk_expert[kDecMaxChunks];
  uint16_t chunk_start[kDecMaxChunks];
  uint8_t chunk_nrows[kDecMaxChunks];
  uint16_t sorted_pairs[kDecMaxPairs];
  int16_t first_pair[512];
  uint16_t expert_cnt[512];
  uint16_t expert_off[512];
  uint16_t pair_rank[kDecMaxPairs];
  int16_t pair_id[kDecMaxPairs];
  uint16_t pad_pairs[kDecMaxPairs];
  int n_chunks;
  int n_pad;
  int item;
  int next;
  int flag;
};

// 64-col Decode FC1 tile (item64 in 0..N/64-1):
// Warps (0,1) compute 32-col group (item64*2 + 0), warps (2,3) compute 32-col group (item64*2 + 1).
// Identical bit-for-bit arithmetic to 128-col prefill FC1, but 2x more work items (280 at M=1!) and half SMEM!
__device__ __forceinline__ void decode_fc1_tile(const DecodeArgs& a, const DecodeTables& T, uint8_t* smem, int ch,
                                                int item64) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int nrows = T.chunk_nrows[ch];
  const int e = T.chunk_expert[ch];
  const int H = a.H, N = a.N;
  const int k64_tiles = H >> 6;
  const int k128_tiles = H >> 7;
  const int n_tiles = N >> 7;
  const int tile128 = item64 >> 1;
  const int half = item64 & 1;  // 0: n32-chunks 0,1; 1: n32-chunks 2,3

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_rowsc = sbase + kDecF1Stages * kDecF1Stage;
  float* s_amax = reinterpret_cast<float*>(smem + kDecF1Smem);  // [4 warps][8 rows] = 128 B
  uint32_t* w_epilogue = reinterpret_cast<uint32_t*>(smem + kDecF1Smem + 128) + warp * 32;  // [8 rows][4 u32] = 128 B/warp

  const uint32_t* wtile = a.w1 + ((size_t)e * n_tiles + tile128) * (size_t)(H >> 5) * 512 + half * 256;
  const uint32_t* stile = a.w1_sf + ((size_t)e * n_tiles + tile128) * (size_t)k128_tiles * 128 + half * 64;
  const int cstart = T.chunk_start[ch];

  for (int idx = tid; idx < kDecMaxRows * k128_tiles; idx += kDecThreads) {
    const int r = idx / k128_tiles, s = idx - r * k128_tiles;
    const uint32_t v = (r < nrows) ? __ldg(a.a_sf + (size_t)(T.sorted_pairs[cstart + r] / a.topk) * k128_tiles + s) : 0u;
    st_shared_u32(s_rowsc + r * kDecF1RowScales + s * 4, v);
  }

  auto issue = [&](int j) {
    const uint32_t st = sbase + (j % kDecF1Stages) * kDecF1Stage;
    if (tid < nrows * 4) {
      const int r = tid >> 2, v = tid & 3;
      const int tok = T.sorted_pairs[cstart + r] / a.topk;
      cp_async16(st + r * 64 + v * 16, a.a_q + (size_t)tok * (H >> 2) + j * 16 + v * 4);
    }
    // B: 2 K32 x 2 n32-chunks x 32 lanes x 16 B = 128 x 16 B (1 per thread!)
    {
      const int l = tid & 31, w = (tid >> 5) & 1, kb = tid >> 6;
      const uint32_t dst = st + kDecF1A + ((kb * 2 + w) * 32 + l) * 16;
      cp_async16(dst, wtile + (size_t)(j * 2 + kb) * 512 + w * 128 + l * 4);
    }
    if ((j & 1) == 0 && tid < 16) {
      const uint32_t dst = st + kDecF1A + kDecF1B + tid * 16;
      cp_async16(dst, stile + (size_t)(j >> 1) * 128 + tid * 4);
    }
    const int pj = j + a.pf_depth;
    if (a.pf_depth > 0 && pj < k64_tiles) {
      if (tid < 16) {
        const int kb = tid >> 3, off = (tid & 7) * 128;
        prefetch_l2(reinterpret_cast<const uint8_t*>(wtile + (size_t)(pj * 2 + kb) * 512) + off);
      }
    }
  };

#pragma unroll 1
  for (int j = 0; j < kDecF1Stages - 1 && j < k64_tiles; ++j) {
    issue(j);
    cp_async_commit();
  }

  float acc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

  uint32_t sfb_cached[2] = {0, 0};

  for (int j = 0; j < k64_tiles; ++j) {
    if (j + kDecF1Stages - 1 < k64_tiles) cp_async_wait<kDecF1Stages - 2>();
    else cp_async_wait<0>();
    __syncthreads();
    if (j + kDecF1Stages - 1 < k64_tiles) {
      issue(j + kDecF1Stages - 1);
      cp_async_commit();
    }
    const uint32_t st = sbase + (j % kDecF1Stages) * kDecF1Stage;
    const uint32_t asc = ld_sh32(s_rowsc + q * kDecF1RowScales + (j >> 1) * 4);
    if ((j & 1) == 0) {
      sfb_cached[0] = ld_sh32(st + kDecF1A + kDecF1B + (warp * 16 + q) * 4);
      sfb_cached[1] = ld_sh32(st + kDecF1A + kDecF1B + (warp * 16 + 8 + q) * 4);
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint32_t a0 = ld_sh32(st + q * 64 + kb * 32 + c * 4);
      const uint32_t a2 = ld_sh32(st + q * 64 + kb * 32 + 16 + c * 4);
      uint32_t w0, w1;
      const uint32_t baddr = st + kDecF1A + ((kb * 2 + (warp >> 1)) * 32 + lane) * 16 + (warp & 1) * 8;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(baddr));
      const int kbyte = ((j & 1) << 1) + kb;
      uint32_t b0, b1;
      spread_e2m1x8(w0, b0, b1);
      if (kbyte == 0) qmma_w4a8<0>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else if (kbyte == 1) qmma_w4a8<1>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else if (kbyte == 2) qmma_w4a8<2>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else qmma_w4a8<3>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);

      spread_e2m1x8(w1, b0, b1);
      if (kbyte == 0) qmma_w4a8<0>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else if (kbyte == 1) qmma_w4a8<1>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else if (kbyte == 2) qmma_w4a8<2>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else qmma_w4a8<3>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
    }
  }
  cp_async_wait<0>();

  // In-register fused Clamped ReLU^2 + 32-col MXFP8 quant across warp pair (warp, warp^1)!
  const bool valid = (q < nrows);
  float act4[4];
  act4[0] = valid ? eval_clamped_relu2(acc[0][0], a.clamp_scale, a.inv_clamp_scale) : 0.0f;
  act4[1] = valid ? eval_clamped_relu2(acc[0][1], a.clamp_scale, a.inv_clamp_scale) : 0.0f;
  act4[2] = valid ? eval_clamped_relu2(acc[1][0], a.clamp_scale, a.inv_clamp_scale) : 0.0f;
  act4[3] = valid ? eval_clamped_relu2(acc[1][1], a.clamp_scale, a.inv_clamp_scale) : 0.0f;
  float amax16 = fmaxf(fmaxf(fabsf(act4[0]), fabsf(act4[1])), fmaxf(fabsf(act4[2]), fabsf(act4[3])));
  amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 1));
  amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, 2));
  if (c == 0) s_amax[warp * 8 + q] = amax16;
  __syncthreads();
  const float amax32 = fmaxf(amax16, s_amax[(warp ^ 1) * 8 + q]);
  float inv;
  const uint32_t e8m0 = amax_to_ue8m0(amax32, inv);
  uint16_t p0 = pack_e4m3x2(__fmul_rn(act4[0], inv), __fmul_rn(act4[1], inv));
  uint16_t p1 = pack_e4m3x2(__fmul_rn(act4[2], inv), __fmul_rn(act4[3], inv));
  uint16_t* row_s = reinterpret_cast<uint16_t*>(w_epilogue + q * 4);
  row_s[c] = p0;
  row_s[4 + c] = p1;
  __syncwarp();
  if (valid) {
    const int pair = T.sorted_pairs[cstart + q];
    const int col32_group = item64 * 2 + (warp >> 1);
    const int half16 = warp & 1;  // 0: bytes 0..15, 1: bytes 16..31 of the 32-col group
    a.inter_q[(size_t)pair * (N >> 2) + col32_group * 8 + half16 * 4 + c] = w_epilogue[q * 4 + c];
    if (half16 == 0 && c == 0) {
      reinterpret_cast<uint8_t*>(a.inter_sf + (size_t)pair * (N >> 7))[col32_group] = static_cast<uint8_t>(e8m0);
    }
  }
}

__device__ __forceinline__ void decode_fc2_tile(const DecodeArgs& a, const DecodeTables& T, uint8_t* smem, int ch,
                                                int item64) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int nrows = T.chunk_nrows[ch];
  const int e = T.chunk_expert[ch];
  const int H = a.H, N = a.N;
  const int k64_tiles = N >> 6;
  const int k128_tiles = N >> 7;
  const int out_tiles = H >> 7;
  const int tile128 = item64 >> 1;
  const int half = item64 & 1;  // 0: n32-chunks 0,1; 1: n32-chunks 2,3
  const int cstart = T.chunk_start[ch];

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_rowsc = sbase + kDecF2Stages * kDecF2Stage;

  const uint32_t* wtile = a.w2 + ((size_t)e * out_tiles + tile128) * (size_t)(N >> 5) * 512 + half * 256;
  const uint32_t* stile = a.w2_sf + ((size_t)e * out_tiles + tile128) * (size_t)k128_tiles * 128 + half * 64;

  // Stage A scales (from inter_sf via __ldcg for L2 coherence!)
  for (int idx = tid; idx < kDecMaxRows * k128_tiles; idx += kDecThreads) {
    const int r = idx / k128_tiles, s = idx - r * k128_tiles;
    const uint32_t v = (r < nrows) ? __ldcg(a.inter_sf + (size_t)T.sorted_pairs[cstart + r] * k128_tiles + s) : 0u;
    st_shared_u32(s_rowsc + r * kDecF2RowScales + s * 4, v);
  }

  auto issue = [&](int j) {
    const uint32_t st = sbase + (j % kDecF2Stages) * kDecF2Stage;
    // A: nrows x 64 B (from inter_q via cp.async.cg -> bypasses L1, reads L2!)
    if (tid < nrows * 4) {
      const int r = tid >> 2, v = tid & 3;
      const int pair = T.sorted_pairs[cstart + r];
      cp_async16(st + r * 64 + v * 16, a.inter_q + (size_t)pair * (N >> 2) + j * 16 + v * 4);
    }
    // B: 2 K32 x 2 n32-chunks x 32 lanes x 16 B = 128 x 16 B (1 per thread!)
    {
      const int l = tid & 31, w = (tid >> 5) & 1, kb = tid >> 6;
      const uint32_t dst = st + kDecF2A + ((kb * 2 + w) * 32 + l) * 16;
      const void* src = wtile + (size_t)(j * 2 + kb) * 512 + w * 128 + l * 4;
      cp_async16(dst, src);
    }
    // SF_B: on even j, load 64 u32 scale words = 16 x 16 B
    if ((j & 1) == 0 && tid < 16) {
      const uint32_t dst = st + kDecF2A + kDecF2B + tid * 16;
      const void* src = stile + (size_t)(j >> 1) * 128 + tid * 4;
      cp_async16(dst, src);
    }
    const int pj = j + a.pf_depth;
    if (a.pf_depth > 0 && pj < k64_tiles) {
      if (tid < 16) {
        const int kb = tid >> 3, off = (tid & 7) * 128;
        prefetch_l2(reinterpret_cast<const uint8_t*>(wtile + (size_t)(pj * 2 + kb) * 512) + off);
      }
    }
  };

#pragma unroll 1
  for (int j = 0; j < kDecF2Stages - 1 && j < k64_tiles; ++j) {
    issue(j);
    cp_async_commit();
  }

  // 4 warps cover 64 cols -> each warp computes 16 cols (2 n8 tiles):
  // n32 chunk = warp >> 1 (0 or 1), subhalf = warp & 1 (nt 0,1 or nt 2,3 of the n32 chunk's uint4!)
  float acc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;

  uint32_t sfb_cached[2] = {0, 0};

  for (int j = 0; j < k64_tiles; ++j) {
    if (j + kDecF2Stages - 1 < k64_tiles) {
      cp_async_wait<kDecF2Stages - 2>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (j + kDecF2Stages - 1 < k64_tiles) {
      issue(j + kDecF2Stages - 1);
      cp_async_commit();
    }
    const uint32_t st = sbase + (j % kDecF2Stages) * kDecF2Stage;
    const uint32_t asc = ld_sh32(s_rowsc + q * kDecF2RowScales + (j >> 1) * 4);
    if ((j & 1) == 0) {
      sfb_cached[0] = ld_sh32(st + kDecF2A + kDecF2B + (warp * 16 + q) * 4);
      sfb_cached[1] = ld_sh32(st + kDecF2A + kDecF2B + (warp * 16 + 8 + q) * 4);
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      const uint32_t a0 = ld_sh32(st + q * 64 + kb * 32 + c * 4);
      const uint32_t a2 = ld_sh32(st + q * 64 + kb * 32 + 16 + c * 4);
      uint32_t w0, w1;
      const uint32_t baddr = st + kDecF2A + ((kb * 2 + (warp >> 1)) * 32 + lane) * 16 + (warp & 1) * 8;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(baddr));
      const int kbyte = ((j & 1) << 1) + kb;
      uint32_t b0, b1;
      spread_e2m1x8(w0, b0, b1);
      if (kbyte == 0) qmma_w4a8<0>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else if (kbyte == 1) qmma_w4a8<1>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else if (kbyte == 2) qmma_w4a8<2>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);
      else qmma_w4a8<3>(acc[0], a0, a0, a2, a2, b0, b1, asc, sfb_cached[0]);

      spread_e2m1x8(w1, b0, b1);
      if (kbyte == 0) qmma_w4a8<0>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else if (kbyte == 1) qmma_w4a8<1>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else if (kbyte == 2) qmma_w4a8<2>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
      else qmma_w4a8<3>(acc[1], a0, a0, a2, a2, b0, b1, asc, sfb_cached[1]);
    }
  }
  cp_async_wait<0>();

  if (q < nrows) {
    const int pair = T.sorted_pairs[cstart + q];
    const float rw = __ldg(a.weights + pair);
    uint32_t* dst = reinterpret_cast<uint32_t*>(a.route_out + (size_t)pair * H);
    const int col_base = item64 * kDecF2Cols + warp * 16 + (c << 1);
    dst[col_base >> 1] = pack_bf16x2(__fmul_rn(rw, acc[0][0]), __fmul_rn(rw, acc[0][1]));
    dst[(col_base + 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc[1][0]), __fmul_rn(rw, acc[1][1]));
  }
}

__global__ void __launch_bounds__(kDecThreads, 3) moe_w4a8_fused_decode_kernel(DecodeArgs a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ DecodeTables T;
  const int tid = threadIdx.x;

  // Build deterministic expert-chunk table in SMEM (same across all CTAs!)
  for (int e = tid; e < 512; e += kDecThreads) {
    T.first_pair[e] = 0x7fff;
    T.expert_cnt[e] = 0;
  }
  for (int p = tid; p < a.num_pairs; p += kDecThreads) {
    T.pair_id[p] = (int16_t)__ldg(a.ids + p);
  }
  __syncthreads();

  if (tid == 0) {
    // Serial deterministic scan over num_pairs (<= 640 -> ~1.5 us in SMEM, 100% deterministic order!)
    int n_pad = 0;
    int unique_list[kDecMaxPairs];
    int n_unique = 0;
    for (int p = 0; p < a.num_pairs; ++p) {
      const int e = T.pair_id[p];
      if (e >= 0 && e < a.num_experts) {
        if (T.first_pair[e] == 0x7fff) {
          T.first_pair[e] = (int16_t)p;
          unique_list[n_unique++] = e;
        }
        T.pair_rank[p] = T.expert_cnt[e]++;
      } else {
        T.pad_pairs[n_pad++] = (uint16_t)p;
      }
    }
    int ch = 0;
    int running_off = 0;
    for (int u = 0; u < n_unique; ++u) {
      const int e = unique_list[u];
      const int cnt = T.expert_cnt[e];
      T.expert_off[e] = (uint16_t)running_off;
      for (int off = 0; off < cnt; off += kDecMaxRows) {
        T.chunk_expert[ch] = (int16_t)e;
        T.chunk_start[ch] = (uint16_t)(running_off + off);
        T.chunk_nrows[ch] = (uint8_t)min(kDecMaxRows, cnt - off);
        ++ch;
      }
      running_off += cnt;
    }
    T.n_chunks = ch;
    T.n_pad = n_pad;
    T.next = blockIdx.x;
  }
  __syncthreads();

  // Populate sorted_pairs in parallel
  for (int p = tid; p < a.num_pairs; p += kDecThreads) {
    const int e = T.pair_id[p];
    if (e >= 0 && e < a.num_experts) {
      T.sorted_pairs[T.expert_off[e] + T.pair_rank[p]] = (uint16_t)p;
    }
  }
  __syncthreads();

  const int C = T.n_chunks;
  const int fc1_per_ch = a.N >> 6;     // 28 for N=1792 (64-col items!)
  const int fc2_per_ch = a.H >> 6;     // 24 for H=1536 (64-col items!)
  const int n_fc1 = C * fc1_per_ch;
  const int n_items = n_fc1 + C * fc2_per_ch;

  int* fc1_done = a.ctrl + kDecCtrlFc1Done;
  int* ready_list = a.ctrl + kDecCtrlReadyList;

  // Zero padding rows once (block 0 if C==0, or spread across FC2 chunk 0 items)
  if (C == 0 && blockIdx.x == 0) {
    for (int p = 0; p < T.n_pad; ++p) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(a.route_out + (size_t)T.pad_pairs[p] * a.H);
      for (int i = tid; i < (a.H >> 1); i += kDecThreads) dst[i] = 0u;
    }
  }

  for (;;) {
    if (tid == 0) {
      T.item = T.next;
      if (T.next < n_items) T.next = (int)gridDim.x + atomicAdd(a.ctrl + kDecCtrlNext, 1);
    }
    __syncthreads();
    const int item = T.item;
    if (item >= n_items) break;

    if (item < n_fc1) {
      const int ch = item / fc1_per_ch;
      const int item64 = item - ch * fc1_per_ch;
      decode_fc1_tile(a, T, smem, ch, item64);
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        if (atomicAdd(fc1_done + ch, 1) == fc1_per_ch - 1) {
          const int k = atomicAdd(a.ctrl + kDecCtrlNReady, 1);
          st_release_gpu(ready_list + k, ch);
        }
      }
      __syncthreads();
    } else {
      const int j = item - n_fc1;
      const int k = j / fc2_per_ch;
      const int li = j - k * fc2_per_ch;
      if (tid == 0) {
        int v;
        unsigned ns = 128;
        while ((v = ld_relaxed_gpu(ready_list + k)) < 0) {
          __nanosleep(ns);
          ns = min(ns * 2, 2048u);
        }
        fence_acquire_gpu();
        T.flag = v;
      }
      __syncthreads();
      const int ch = T.flag;
      decode_fc2_tile(a, T, smem, ch, li);
      if (ch == 0 && T.n_pad > 0) {
        for (int p = 0; p < T.n_pad; ++p) {
          if (tid < kDecF2Cols / 2) {
            reinterpret_cast<uint32_t*>(a.route_out + (size_t)T.pad_pairs[p] * a.H + li * kDecF2Cols)[tid] = 0u;
          }
        }
      }
      __syncthreads();
    }
  }

  // Last CTA out resets control block for CUDA-graph replay
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    T.flag = (atomicAdd(a.ctrl + kDecCtrlFinished, 1) == (int)gridDim.x - 1);
  }
  __syncthreads();
  if (T.flag) {
    for (int i = tid; i < kDecCtrlInts; i += kDecThreads) {
      a.ctrl[i] = (i >= kDecCtrlReadyList) ? -1 : 0;
    }
    __threadfence();
  }
}

__global__ void dec_ctrl_init_kernel(int* ctrl) {
  for (int i = threadIdx.x; i < kDecCtrlInts; i += blockDim.x) {
    ctrl[i] = (i >= kDecCtrlReadyList) ? -1 : 0;
  }
}

// =============================================================================
// REGIME 2: HIGH-THROUGHPUT TILED PREFILL KERNELS (M > 64, arbitrary M!)
//   1. Routing frontend: count per expert -> scan offsets & chunk counts -> scatter pairs
//   2. Tiled 64x128 (8 warps = 256 threads) W4A8 FC1 + in-register Clamped ReLU^2 + MXFP8 quant
//   3. Tiled 64x128 (8 warps = 256 threads) W4A8 FC2 (* topk_weight)
// =============================================================================
constexpr int kPfThreads = 256;
constexpr int kPfM = 64;   // 4 m16 tiles per CTA (2 m16 tiles per warp-half -> 4 warps on cols, 2 warps on rows!)
constexpr int kPfN = 128;  // 4 warps x 32 cols each (EXACTLY 1 MXFP8 scale group per warp!)
constexpr int kPfStages = 4;
constexpr int kPfA = kPfM * 64;    // 4096 B
constexpr int kPfB = 2 * 4 * 32 * 16;  // 4096 B
constexpr int kPfSfb = 128 * 4;    // 512 B
constexpr int kPfStage = kPfA + kPfB + kPfSfb;  // 8704 B
constexpr int kPfRowScales = 128;  // >= max(H,N)/32 bytes (TP1 N=4096 -> 128 B)
constexpr int kPfSmem = kPfStages * kPfStage + kPfM * kPfRowScales + 8 * 64 * 4;  // 34816 + 4096 + 2048 = 40,960 B (2 CTAs/SM!)

// Routing step 1: count valid pairs per expert
__global__ void pf_count_kernel(const int32_t* __restrict__ ids, int* __restrict__ counts, int num_pairs,
                                int num_experts) {
  __shared__ int s_cnt[kMaxExperts];
  for (int i = threadIdx.x; i < num_experts; i += blockDim.x) s_cnt[i] = 0;
  __syncthreads();
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int p = tid; p < num_pairs; p += stride) {
    const int e = ids[p];
    if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < num_experts; i += blockDim.x) {
    if (s_cnt[i] > 0) atomicAdd(&counts[i], s_cnt[i]);
  }
}

// Routing step 2: single-CTA scan of expert counts -> offsets, chunk_meta (expert, start_off, nrows), total_chunks
__global__ void pf_scan_kernel(const int* __restrict__ counts, int* __restrict__ offsets, int* __restrict__ cursors,
                               int* __restrict__ chunk_expert, int* __restrict__ chunk_start,
                               int* __restrict__ chunk_nrows, int* __restrict__ total_chunks, int num_experts) {
  if (threadIdx.x != 0) return;
  int off = 0;
  int ch = 0;
  for (int e = 0; e < num_experts; ++e) {
    const int c = counts[e];
    offsets[e] = off;
    cursors[e] = off;
    for (int r = 0; r < c; r += kPfM) {
      chunk_expert[ch] = e;
      chunk_start[ch] = off + r;
      chunk_nrows[ch] = min(kPfM, c - r);
      ++ch;
    }
    off += c;
  }
  offsets[num_experts] = off;
  *total_chunks = ch;
}

// Routing step 3: scatter pair indices into expert-sorted order (route_out zeroed for pad pairs)
__global__ void pf_scatter_kernel(const int32_t* __restrict__ ids, int* __restrict__ cursors,
                                  int32_t* __restrict__ sorted_pairs, __nv_bfloat16* __restrict__ route_out,
                                  int num_pairs, int num_experts, int H) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int p = tid; p < num_pairs; p += stride) {
    const int e = ids[p];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_pairs[pos] = p;
    } else {
      // Zero padding pair output
      uint4* dst = reinterpret_cast<uint4*>(route_out + (size_t)p * H);
      for (int i = 0; i < (H >> 3); ++i) dst[i] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
}

// Prefill FC1: 8 warps = 2 row-groups (rg = warp >> 2, 0..1: each owns 2 m16 tiles = 32 rows)
//              x 4 col-groups (cg = warp & 3, 0..3: each owns 32 cols = 4 n8 tiles = 1 MXFP8 scale group!)
__global__ void __launch_bounds__(kPfThreads, 2)
    pf_fc1_kernel(const uint32_t* __restrict__ a_q, const uint32_t* __restrict__ a_sf,
                  const uint32_t* __restrict__ w1, const uint32_t* __restrict__ w1_sf,
                  uint32_t* __restrict__ inter_q, uint32_t* __restrict__ inter_sf,
                  const int32_t* __restrict__ sorted_pairs, const int* __restrict__ chunk_expert,
                  const int* __restrict__ chunk_start, const int* __restrict__ chunk_nrows,
                  const int* __restrict__ total_chunks, float clamp_scale, float inv_clamp_scale, int topk, int H,
                  int N, int use_ef) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int rg = warp >> 2;  // 0 or 1 (rows [0..31] or [32..63])
  const int cg = warp & 3;   // 0..3 (cols [cg*32 .. cg*32+31])

  const int n_tiles = N >> 7;
  const int k64_tiles = H >> 6;
  const int k128_tiles = H >> 7;
  const int n_ch = *total_chunks;
  const int total_items = n_ch * n_tiles;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_rowsc = sbase + kPfStages * kPfStage;
  uint32_t* w_epilogue = reinterpret_cast<uint32_t*>(smem + kPfStages * kPfStage + kPfM * kPfRowScales) + warp * 64;
  const uint64_t pol = policy_evict_first();

  __shared__ int s_pairs[kPfM];
  __shared__ int s_toks[kPfM];

  for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
    // Tile-major across expert-sorted chunks so consecutive chunks of the same expert hit W hot in L2!
    const int otile = item / n_ch;
    const int ch = item - otile * n_ch;
    const int e = chunk_expert[ch];
    const int start = chunk_start[ch];
    const int nrows = chunk_nrows[ch];
    const bool active_rg = (rg == 0) || (nrows > 32);
    const bool active_mt1 = (nrows > rg * 32 + 16);

    if (tid < kPfM) {
      const int p = (tid < nrows) ? sorted_pairs[start + tid] : -1;
      s_pairs[tid] = p;
      s_toks[tid] = (p >= 0) ? (p / topk) : 0;
    }
    __syncthreads();

    // Stage A scales
    for (int idx = tid; idx < kPfM * k128_tiles; idx += kPfThreads) {
      const int r = idx / k128_tiles, s = idx - r * k128_tiles;
      const uint32_t v = (r < nrows) ? __ldg(a_sf + (size_t)s_toks[r] * k128_tiles + s) : 0u;
      st_shared_u32(s_rowsc + r * kPfRowScales + s * 4, v);
    }

    const uint32_t* wtile = w1 + ((size_t)e * n_tiles + otile) * (size_t)(H >> 5) * 512;
    const uint32_t* stile = w1_sf + ((size_t)e * n_tiles + otile) * (size_t)k128_tiles * 128;

    auto issue = [&](int j) {
      const uint32_t st = sbase + (j % kPfStages) * kPfStage;
      // A: 64 rows x 4 x 16B = 256 x 16B (1 per thread!)
      {
        const int r = tid >> 2, v = tid & 3;
        const uint32_t dst = st + r * 64 + v * 16;
        if (r < nrows) cp_async16(dst, a_q + (size_t)s_toks[r] * (H >> 2) + j * 16 + v * 4);
        else st_shared_zero16(dst);
      }
      // B: 256 x 16B (1 per thread!)
      {
        const int l = tid & 31, w = (tid >> 5) & 3, kb = tid >> 7;
        const uint32_t dst = st + kPfA + ((kb * 4 + w) * 32 + l) * 16;
        const void* src = wtile + (size_t)(j * 2 + kb) * 512 + w * 128 + l * 4;
        cp_async16(dst, src);
      }
      // SF_B on even j: 32 x 16B
      if ((j & 1) == 0 && tid < 32) {
        const uint32_t dst = st + kPfA + kPfB + tid * 16;
        const void* src = stile + (size_t)(j >> 1) * 128 + tid * 4;
        cp_async16(dst, src);
      }
    };

#pragma unroll 1
    for (int j = 0; j < kPfStages - 1 && j < k64_tiles; ++j) {
      issue(j);
      cp_async_commit();
    }

    float acc[2][4][4];  // [mt 0..1][nt 0..3][4]
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    uint32_t sfb_cached[4] = {0, 0, 0, 0};

    for (int j = 0; j < k64_tiles; ++j) {
      if (j + kPfStages - 1 < k64_tiles) cp_async_wait<kPfStages - 2>();
      else cp_async_wait<0>();
      __syncthreads();
      if (j + kPfStages - 1 < k64_tiles) {
        issue(j + kPfStages - 1);
        cp_async_commit();
      }
      const uint32_t st = sbase + (j % kPfStages) * kPfStage;
      if ((j & 1) == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          sfb_cached[nt] = ld_sh32(st + kPfA + kPfB + (cg * 32 + nt * 8 + q) * 4);
        }
      }
      // A scales for mt=0,1: even c supplies ra, odd c supplies rb!
      uint32_t sfa[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r_sc = rg * 32 + mt * 16 + q + ((c & 1) ? 8 : 0);
        sfa[mt] = ld_sh32(s_rowsc + r_sc * kPfRowScales + (j >> 1) * 4);
      }
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        if (active_rg) {
          uint32_t w[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                       : "r"(st + kPfA + ((kb * 4 + cg) * 32 + lane) * 16));
          const int kbyte = ((j & 1) << 1) + kb;
          uint32_t b0[4], b1[4];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) spread_e2m1x8(w[nt], b0[nt], b1[nt]);

#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            if (mt == 1 && !active_mt1) continue;
            const int ra = rg * 32 + mt * 16 + q;
            const int rb = ra + 8;
            const uint32_t a0 = ld_sh32(st + ra * 64 + kb * 32 + c * 4);
            const uint32_t a1 = ld_sh32(st + rb * 64 + kb * 32 + c * 4);
            const uint32_t a2 = ld_sh32(st + ra * 64 + kb * 32 + 16 + c * 4);
            const uint32_t a3 = ld_sh32(st + rb * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              if (kbyte == 0) qmma_w4a8<0>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else if (kbyte == 1) qmma_w4a8<1>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else if (kbyte == 2) qmma_w4a8<2>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else qmma_w4a8<3>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
            }
          }
        }
      }
    }
    cp_async_wait<0>();

    // In-register fused Clamped ReLU^2 + MXFP8 quantization!
    const int col32_group = otile * 4 + cg;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int ra = rg * 32 + mt * 16 + q;
      const int rb = ra + 8;
      {
        const bool va = (ra < nrows);
        const int pair = va ? s_pairs[ra] : 0;
        float v8[8] = {acc[mt][0][0], acc[mt][0][1], acc[mt][1][0], acc[mt][1][1],
                       acc[mt][2][0], acc[mt][2][1], acc[mt][3][0], acc[mt][3][1]};
        fc1_epilogue_row_mxfp8(v8, clamp_scale, inv_clamp_scale,
                               inter_q + (size_t)pair * (N >> 2),
                               reinterpret_cast<uint8_t*>(inter_sf + (size_t)pair * (N >> 7)),
                               col32_group, w_epilogue, q, c, va);
      }
      {
        const bool vb = (rb < nrows);
        const int pair = vb ? s_pairs[rb] : 0;
        float v8[8] = {acc[mt][0][2], acc[mt][0][3], acc[mt][1][2], acc[mt][1][3],
                       acc[mt][2][2], acc[mt][2][3], acc[mt][3][2], acc[mt][3][3]};
        fc1_epilogue_row_mxfp8(v8, clamp_scale, inv_clamp_scale,
                               inter_q + (size_t)pair * (N >> 2),
                               reinterpret_cast<uint8_t*>(inter_sf + (size_t)pair * (N >> 7)),
                               col32_group, w_epilogue, q, c, vb);
      }
    }
    __syncthreads();
  }
}

// Prefill FC2: same 64x128 8-warp tile, outputs weighted BF16 into `route_out[pair][H]`
__global__ void __launch_bounds__(kPfThreads, 2)
    pf_fc2_kernel(const uint32_t* __restrict__ inter_q, const uint32_t* __restrict__ inter_sf,
                  const uint32_t* __restrict__ w2, const uint32_t* __restrict__ w2_sf,
                  const float* __restrict__ weights, __nv_bfloat16* __restrict__ route_out,
                  const int32_t* __restrict__ sorted_pairs, const int* __restrict__ chunk_expert,
                  const int* __restrict__ chunk_start, const int* __restrict__ chunk_nrows,
                  const int* __restrict__ total_chunks, int H, int N, int use_ef) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int q = lane >> 2, c = lane & 3;
  const int rg = warp >> 2;
  const int cg = warp & 3;

  const int out_tiles = H >> 7;
  const int k64_tiles = N >> 6;
  const int k128_tiles = N >> 7;
  const int n_ch = *total_chunks;
  const int total_items = n_ch * out_tiles;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_rowsc = sbase + kPfStages * kPfStage;
  const uint64_t pol = policy_evict_first();

  __shared__ int s_pairs[kPfM];

  for (int item = blockIdx.x; item < total_items; item += gridDim.x) {
    const int otile = item / n_ch;
    const int ch = item - otile * n_ch;
    const int e = chunk_expert[ch];
    const int start = chunk_start[ch];
    const int nrows = chunk_nrows[ch];
    const bool active_rg = (rg == 0) || (nrows > 32);
    const bool active_mt1 = (nrows > rg * 32 + 16);

    if (tid < kPfM) {
      s_pairs[tid] = (tid < nrows) ? sorted_pairs[start + tid] : 0;
    }
    __syncthreads();

    for (int idx = tid; idx < kPfM * k128_tiles; idx += kPfThreads) {
      const int r = idx / k128_tiles, s = idx - r * k128_tiles;
      const uint32_t v = (r < nrows) ? __ldg(inter_sf + (size_t)s_pairs[r] * k128_tiles + s) : 0u;
      st_shared_u32(s_rowsc + r * kPfRowScales + s * 4, v);
    }

    const uint32_t* wtile = w2 + ((size_t)e * out_tiles + otile) * (size_t)(N >> 5) * 512;
    const uint32_t* stile = w2_sf + ((size_t)e * out_tiles + otile) * (size_t)k128_tiles * 128;

    auto issue = [&](int j) {
      const uint32_t st = sbase + (j % kPfStages) * kPfStage;
      {
        const int r = tid >> 2, v = tid & 3;
        const uint32_t dst = st + r * 64 + v * 16;
        if (r < nrows) cp_async16(dst, inter_q + (size_t)s_pairs[r] * (N >> 2) + j * 16 + v * 4);
        else st_shared_zero16(dst);
      }
      {
        const int l = tid & 31, w = (tid >> 5) & 3, kb = tid >> 7;
        const uint32_t dst = st + kPfA + ((kb * 4 + w) * 32 + l) * 16;
        const void* src = wtile + (size_t)(j * 2 + kb) * 512 + w * 128 + l * 4;
        cp_async16(dst, src);
      }
      if ((j & 1) == 0 && tid < 32) {
        const uint32_t dst = st + kPfA + kPfB + tid * 16;
        const void* src = stile + (size_t)(j >> 1) * 128 + tid * 4;
        cp_async16(dst, src);
      }
    };

#pragma unroll 1
    for (int j = 0; j < kPfStages - 1 && j < k64_tiles; ++j) {
      issue(j);
      cp_async_commit();
    }

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    uint32_t sfb_cached[4] = {0, 0, 0, 0};

    for (int j = 0; j < k64_tiles; ++j) {
      if (j + kPfStages - 1 < k64_tiles) cp_async_wait<kPfStages - 2>();
      else cp_async_wait<0>();
      __syncthreads();
      if (j + kPfStages - 1 < k64_tiles) {
        issue(j + kPfStages - 1);
        cp_async_commit();
      }
      const uint32_t st = sbase + (j % kPfStages) * kPfStage;
      if ((j & 1) == 0) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          sfb_cached[nt] = ld_sh32(st + kPfA + kPfB + (cg * 32 + nt * 8 + q) * 4);
        }
      }
      uint32_t sfa[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r_sc = rg * 32 + mt * 16 + q + ((c & 1) ? 8 : 0);
        sfa[mt] = ld_sh32(s_rowsc + r_sc * kPfRowScales + (j >> 1) * 4);
      }
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        if (active_rg) {
          uint32_t w[4];
          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                       : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                       : "r"(st + kPfA + ((kb * 4 + cg) * 32 + lane) * 16));
          const int kbyte = ((j & 1) << 1) + kb;
          uint32_t b0[4], b1[4];
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) spread_e2m1x8(w[nt], b0[nt], b1[nt]);

#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            if (mt == 1 && !active_mt1) continue;
            const int ra = rg * 32 + mt * 16 + q;
            const int rb = ra + 8;
            const uint32_t a0 = ld_sh32(st + ra * 64 + kb * 32 + c * 4);
            const uint32_t a1 = ld_sh32(st + rb * 64 + kb * 32 + c * 4);
            const uint32_t a2 = ld_sh32(st + ra * 64 + kb * 32 + 16 + c * 4);
            const uint32_t a3 = ld_sh32(st + rb * 64 + kb * 32 + 16 + c * 4);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              if (kbyte == 0) qmma_w4a8<0>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else if (kbyte == 1) qmma_w4a8<1>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else if (kbyte == 2) qmma_w4a8<2>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
              else qmma_w4a8<3>(acc[mt][nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa[mt], sfb_cached[nt]);
            }
          }
        }
      }
    }
    cp_async_wait<0>();

    const int col_base = otile * 128 + cg * 32 + (c << 1);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int ra = rg * 32 + mt * 16 + q;
      const int rb = ra + 8;
      if (ra < nrows) {
        const int pair = s_pairs[ra];
        const float rw = __ldg(weights + pair);
        uint32_t* dst = reinterpret_cast<uint32_t*>(route_out + (size_t)pair * H);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          dst[(col_base + nt * 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc[mt][nt][0]), __fmul_rn(rw, acc[mt][nt][1]));
        }
      }
      if (rb < nrows) {
        const int pair = s_pairs[rb];
        const float rw = __ldg(weights + pair);
        uint32_t* dst = reinterpret_cast<uint32_t*>(route_out + (size_t)pair * H);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          dst[(col_base + nt * 8) >> 1] = pack_bf16x2(__fmul_rn(rw, acc[mt][nt][2]), __fmul_rn(rw, acc[mt][nt][3]));
        }
      }
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Deterministic FP32 Top-K Sum Kernel (8 bf16 cols per thread, slot order 0..topk-1)
// Grid: (M * (H / 1024) or M * ceil(H / (128 * 8))), Block: 128 threads -> 1024 cols/CTA!
// For H=1536: 192 threads per token = 1 block per token!
// -----------------------------------------------------------------------------
__global__ void topk_sum_kernel(const __nv_bfloat16* __restrict__ route_out, const int32_t* __restrict__ ids,
                                __nv_bfloat16* __restrict__ out, int M, int topk, int H) {
  const int tok = blockIdx.x;
  const int col8 = threadIdx.x;  // 8 bf16 elements = 1 uint4 per thread
  if (tok >= M || col8 * 8 >= H) return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int base_pair = tok * topk;
  for (int s = 0; s < topk; ++s) {
    if (__ldg(ids + base_pair + s) < 0) continue;
    const uint4 v = __ldcg(reinterpret_cast<const uint4*>(route_out + (size_t)(base_pair + s) * H + col8 * 8));
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[2 * i] += __uint_as_float((w[i] & 0xFFFFu) << 16);
      acc[2 * i + 1] += __uint_as_float(w[i] & 0xFFFF0000u);
    }
  }
  uint4 o;
  o.x = pack_bf16x2(acc[0], acc[1]);
  o.y = pack_bf16x2(acc[2], acc[3]);
  o.z = pack_bf16x2(acc[4], acc[5]);
  o.w = pack_bf16x2(acc[6], acc[7]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * H + col8 * 8) = o;
}

}  // namespace nemochonk_moe_w4a8

// =============================================================================
// PyBind11 C++ entry points
// =============================================================================
std::tuple<torch::Tensor, torch::Tensor> prepare_weights(torch::Tensor w_raw, torch::Tensor sf_raw) {
  using namespace nemochonk_moe_w4a8;
  TORCH_CHECK(w_raw.is_cuda() && sf_raw.is_cuda() && w_raw.is_contiguous() && sf_raw.is_contiguous());
  TORCH_CHECK(w_raw.dtype() == torch::kUInt8 && sf_raw.dtype() == torch::kUInt8);
  TORCH_CHECK(w_raw.dim() == 3 && sf_raw.dim() == 3);
  const int E = (int)w_raw.size(0);
  const int N = (int)w_raw.size(1);
  const int K = (int)w_raw.size(2) * 2;
  TORCH_CHECK(N % 128 == 0 && K % 128 == 0, "N and K must be multiples of 128");
  TORCH_CHECK(sf_raw.size(0) == E && sf_raw.size(1) == N && sf_raw.size(2) == K / 32);

  auto opts = torch::TensorOptions().dtype(torch::kUInt32).device(w_raw.device());
  auto w_out = torch::empty({E, N / 128, K / 32, 4, 32, 4}, opts);
  auto sf_out = torch::empty({E, N / 128, K / 128, 128}, opts);

  const int64_t total_lanes = (int64_t)E * (N / 128) * (K / 32) * 128;
  const int grid = (int)std::min<int64_t>((total_lanes + 255) / 256, 65535);
  prepare_weights_kernel<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      w_raw.data_ptr<uint8_t>(), sf_raw.data_ptr<uint8_t>(),
      reinterpret_cast<uint32_t*>(w_out.data_ptr()), reinterpret_cast<uint32_t*>(sf_out.data_ptr()),
      E, N, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
  return {w_out, sf_out};
}

void quant_bf16_mxfp8(torch::Tensor x, torch::Tensor q_out, torch::Tensor sf_out) {
  using namespace nemochonk_moe_w4a8;
  const int M = (int)x.size(0), K = (int)x.size(1);
  if (M == 0) return;
  TORCH_CHECK(K % 128 == 0 && x.dtype() == torch::kBFloat16 && x.is_contiguous());
  quant_bf16_to_mxfp8_kernel<<<M * (K / 128), 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<uint32_t*>(q_out.data_ptr()),
      reinterpret_cast<uint32_t*>(sf_out.data_ptr()), M, K);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void moe_fused_decode(torch::Tensor a_q, torch::Tensor a_sf, torch::Tensor w1, torch::Tensor w1_sf,
                      torch::Tensor inter_q, torch::Tensor inter_sf, torch::Tensor w2, torch::Tensor w2_sf,
                      torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor route_out,
                      torch::Tensor out, torch::Tensor ctrl, double clamp_scale, int64_t H, int64_t N,
                      int64_t num_experts, int64_t pf_depth, int64_t use_ef) {
  using namespace nemochonk_moe_w4a8;
  const int M = (int)topk_ids.size(0);
  const int topk = (int)topk_ids.size(1);
  const int num_pairs = M * topk;
  if (num_pairs == 0) return;
  TORCH_CHECK(num_pairs <= kDecMaxPairs, "decode num_pairs exceeds ", kDecMaxPairs);
  TORCH_CHECK(num_experts <= 512, "decode supports <= 512 experts");
  TORCH_CHECK(H % 128 == 0 && N % 128 == 0);
  TORCH_CHECK(H / 32 <= kDecF1RowScales && N / 32 <= kDecF2RowScales);
  TORCH_CHECK(ctrl.numel() >= kDecCtrlInts);

  DecodeArgs a;
  a.a_q = reinterpret_cast<const uint32_t*>(a_q.data_ptr());
  a.a_sf = reinterpret_cast<const uint32_t*>(a_sf.data_ptr());
  a.w1 = reinterpret_cast<const uint32_t*>(w1.data_ptr());
  a.w1_sf = reinterpret_cast<const uint32_t*>(w1_sf.data_ptr());
  a.inter_q = reinterpret_cast<uint32_t*>(inter_q.data_ptr());
  a.inter_sf = reinterpret_cast<uint32_t*>(inter_sf.data_ptr());
  a.w2 = reinterpret_cast<const uint32_t*>(w2.data_ptr());
  a.w2_sf = reinterpret_cast<const uint32_t*>(w2_sf.data_ptr());
  a.ids = topk_ids.data_ptr<int32_t>();
  a.weights = topk_weights.data_ptr<float>();
  a.route_out = reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr());
  a.ctrl = ctrl.data_ptr<int32_t>();
  a.clamp_scale = (float)clamp_scale;
  a.inv_clamp_scale = 1.0f / (float)clamp_scale;
  a.num_pairs = num_pairs;
  a.topk = topk;
  a.H = (int)H;
  a.N = (int)N;
  a.num_experts = (int)num_experts;
  a.pf_depth = (int)pf_depth;
  a.use_ef = (int)use_ef;

  static int sms = 0, max_res = 0;
  if (!sms) {
    TORCH_CHECK(cudaFuncSetAttribute(moe_w4a8_fused_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kDecSmem) == cudaSuccess);
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_res, moe_w4a8_fused_decode_kernel, kDecThreads,
                                                              kDecSmem) == cudaSuccess);
    TORCH_CHECK(max_res >= 1);
  }
  auto stream = c10::cuda::getCurrentCUDAStream();
  const int grid = sms * std::min(3, max_res);
  moe_w4a8_fused_decode_kernel<<<grid, kDecThreads, kDecSmem, stream>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);

  const int sum_threads = (int)(H / 8);
  TORCH_CHECK(sum_threads <= 1024);
  topk_sum_kernel<<<M, sum_threads, 0, stream>>>(
      a.route_out, a.ids, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, (int)H);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void moe_prefill(torch::Tensor a_q, torch::Tensor a_sf, torch::Tensor w1, torch::Tensor w1_sf,
                 torch::Tensor inter_q, torch::Tensor inter_sf, torch::Tensor w2, torch::Tensor w2_sf,
                 torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor route_out,
                 torch::Tensor out, torch::Tensor counts, torch::Tensor offsets, torch::Tensor cursors,
                 torch::Tensor sorted_pairs, torch::Tensor chunk_expert, torch::Tensor chunk_start,
                 torch::Tensor chunk_nrows, torch::Tensor total_chunks, double clamp_scale, int64_t H, int64_t N,
                 int64_t num_experts, int64_t use_ef) {
  using namespace nemochonk_moe_w4a8;
  const int M = (int)topk_ids.size(0);
  const int topk = (int)topk_ids.size(1);
  const int num_pairs = M * topk;
  if (num_pairs == 0) return;
  TORCH_CHECK(num_experts <= kMaxExperts && H % 128 == 0 && N % 128 == 0);
  TORCH_CHECK(H / 32 <= kPfRowScales && N / 32 <= kPfRowScales);

  auto stream = c10::cuda::getCurrentCUDAStream();
  static int sms = 0, res1 = 0, res2 = 0;
  if (!sms) {
    TORCH_CHECK(cudaFuncSetAttribute(pf_fc1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem) ==
                cudaSuccess);
    TORCH_CHECK(cudaFuncSetAttribute(pf_fc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem) ==
                cudaSuccess);
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res1, pf_fc1_kernel, kPfThreads, kPfSmem) ==
                cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&res2, pf_fc2_kernel, kPfThreads, kPfSmem) ==
                cudaSuccess);
  }

  TORCH_CHECK(cudaMemsetAsync(counts.data_ptr(), 0, (size_t)num_experts * sizeof(int), stream) == cudaSuccess);
  const int cnt_grid = std::min((num_pairs + 255) / 256, sms * 2);
  pf_count_kernel<<<cnt_grid, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), counts.data_ptr<int>(), num_pairs,
                                                (int)num_experts);
  pf_scan_kernel<<<1, 32, 0, stream>>>(counts.data_ptr<int>(), offsets.data_ptr<int>(), cursors.data_ptr<int>(),
                                       chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(),
                                       chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (int)num_experts);
  pf_scatter_kernel<<<cnt_grid, 256, 0, stream>>>(
      topk_ids.data_ptr<int32_t>(), cursors.data_ptr<int>(), sorted_pairs.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr()), num_pairs, (int)num_experts, (int)H);

  const int g1 = sms * std::min(2, res1);
  const int g2 = sms * std::min(2, res2);
  pf_fc1_kernel<<<g1, kPfThreads, kPfSmem, stream>>>(
      reinterpret_cast<const uint32_t*>(a_q.data_ptr()), reinterpret_cast<const uint32_t*>(a_sf.data_ptr()),
      reinterpret_cast<const uint32_t*>(w1.data_ptr()), reinterpret_cast<const uint32_t*>(w1_sf.data_ptr()),
      reinterpret_cast<uint32_t*>(inter_q.data_ptr()), reinterpret_cast<uint32_t*>(inter_sf.data_ptr()),
      sorted_pairs.data_ptr<int32_t>(), chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(),
      chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (float)clamp_scale, 1.0f / (float)clamp_scale, topk,
      (int)H, (int)N, (int)use_ef);
  pf_fc2_kernel<<<g2, kPfThreads, kPfSmem, stream>>>(
      reinterpret_cast<const uint32_t*>(inter_q.data_ptr()), reinterpret_cast<const uint32_t*>(inter_sf.data_ptr()),
      reinterpret_cast<const uint32_t*>(w2.data_ptr()), reinterpret_cast<const uint32_t*>(w2_sf.data_ptr()),
      topk_weights.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(route_out.data_ptr()),
      sorted_pairs.data_ptr<int32_t>(), chunk_expert.data_ptr<int>(), chunk_start.data_ptr<int>(),
      chunk_nrows.data_ptr<int>(), total_chunks.data_ptr<int>(), (int)H, (int)N, (int)use_ef);

  const int sum_threads = (int)(H / 8);
  topk_sum_kernel<<<M, sum_threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(route_out.data_ptr()), topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, (int)H);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void dec_ctrl_init(torch::Tensor ctrl) {
  nemochonk_moe_w4a8::dec_ctrl_init_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      ctrl.data_ptr<int32_t>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

int64_t dec_ctrl_ints() { return nemochonk_moe_w4a8::kDecCtrlInts; }

std::vector<int64_t> kernel_info() {
  using namespace nemochonk_moe_w4a8;
  int r_dec = 0, r_pf1 = 0, r_pf2 = 0;
  cudaFuncSetAttribute(moe_w4a8_fused_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDecSmem);
  cudaFuncSetAttribute(pf_fc1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem);
  cudaFuncSetAttribute(pf_fc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPfSmem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r_dec, moe_w4a8_fused_decode_kernel, kDecThreads, kDecSmem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r_pf1, pf_fc1_kernel, kPfThreads, kPfSmem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r_pf2, pf_fc2_kernel, kPfThreads, kPfSmem);
  cudaFuncAttributes a_dec{}, a_pf1{}, a_pf2{};
  cudaFuncGetAttributes(&a_dec, moe_w4a8_fused_decode_kernel);
  cudaFuncGetAttributes(&a_pf1, pf_fc1_kernel);
  cudaFuncGetAttributes(&a_pf2, pf_fc2_kernel);
  return {kDecSmem, r_dec, a_dec.numRegs, kPfSmem, r_pf1, a_pf1.numRegs, r_pf2, a_pf2.numRegs};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prepare_weights", &prepare_weights);
  m.def("quant_bf16_mxfp8", &quant_bf16_mxfp8);
  m.def("moe_fused_decode", &moe_fused_decode);
  m.def("moe_prefill", &moe_prefill);
  m.def("dec_ctrl_init", &dec_ctrl_init);
  m.def("dec_ctrl_ints", &dec_ctrl_ints);
  m.def("kernel_info", &kernel_info);
}
