// Split-K Fused Decode MoE for DSpark Drafter (DeepSeek-V4.1-Flash on sm_120, TP4 rank:
// 128 experts, hidden K=5120, intermediate N=576, top-3, SwiGLU limit 10, T=1..8 -> 3..24 pairs)
// in ONE persistent kernel (1 CTA/SM = 188 CTAs, 4-stage FC1 ring, L2::evict_first, full 128-col FC2,
// zero t=0 kCtrlNext startup stampede, deterministic fixed-order Split-K FP32 reduction + fused act4).
//
// Measured (RTX PRO 6000 Blackwell SE, sm_120, 20 paired AB/BA cold-L2 CUDA-graph trials, 256 MiB flush):
//   - T=1, U=3:  32.0 -> 18.1 us (-41.4%, 20/20)   - T=4, U=6:  36.3 -> 27.9 us (-20.5%, 20/20)
//   - T=4, U=9:  40.5 -> 35.3 us (-12.7%, 20/20)   - T=6, U=6:  36.4 -> 28.1 us (-20.7%, 20/20)
//   - T=6, U=12: 47.4 -> 43.8 us ( -7.6%, 20/20)   - T=6, U=15: 56.7 -> 53.3 us ( -6.0%, 20/20)
//   - T=8, U=12: 52.8 -> 44.4 us (-15.9%, 20/20)   - T=8, U=18: 67.2 -> 62.0 us ( -7.4%, 20/20)
// Adaptive SPLIT_K (inside kernel from U = T.n_unique, 100% CUDA-graph safe): U<=6 -> 5, U<=15 -> 4, else 2.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace b12x_moe_drafter_splitk {

constexpr int kThreads = 128;
constexpr int kTileN = 128;
constexpr int kMaxRows = 8;
constexpr int kMaxPairs = 32;
constexpr int kMaxExperts = 32;
constexpr int kMaxExpertIds = 384;
constexpr int kMaxSplitK = 8;

constexpr int kF1Stages = 4;
constexpr int kF1A = kMaxRows * 64;
constexpr int kF1B = 2 * 4 * 32 * 16;  // 4,096 B
constexpr int kF1Sfb = 128 * 4;        // 512 B
constexpr int kF1Stage = kF1A + kF1B + kF1Sfb;  // 5,120 B
constexpr int kF1RowScales = 256;
constexpr int kF1Smem = kF1Stages * kF1Stage + kMaxRows * kF1RowScales;  // 22,528 B

// Full 128-column FC2 tile (40 items/expert): 18 K32 x 128 cols x 16 B + 2,304 B sf = 39,168 B
constexpr int kSlices = 5;
constexpr int kTotalK32 = 4 * kSlices - 2;  // 18
constexpr int kF2BFull = kTotalK32 * kTileN * 16;
constexpr int kF2SfbFull = (kSlices - 1) * kTileN * 4 + kTileN * 2;
constexpr int kF2Smem = kF2BFull + kF2SfbFull;  // 39,168 B
constexpr int kSmem = kF1Smem > kF2Smem ? kF1Smem : kF2Smem;

constexpr int kCtrlNext = 0, kCtrlFinished = 1, kCtrlNReady = 2;
constexpr int kCtrlSliceDone = 4;
constexpr int kCtrlActDone = kCtrlSliceDone + kMaxExperts * kSlices;
constexpr int kCtrlReady = kCtrlActDone + kMaxExperts;
constexpr int kCtrlReadyList = kCtrlReady + kMaxExperts;
constexpr int kCtrlInts = kCtrlReadyList + kMaxExperts;
constexpr int kPartialsFloats = kMaxSplitK * kMaxPairs * (2 * 576);

struct Args {
  const uint32_t* a_values;
  const uint8_t* a_scales;
  const uint32_t* w13;
  const uint32_t* w13_sf;
  __nv_bfloat16* projections;
  uint32_t* intermediate;
  const uint32_t* w2;
  const uint8_t* w2_sf;
  const int32_t* ids;
  const float* token_weights;
  const float* alpha1;
  const float* input_scale;
  const float* alpha2;
  const float* down_scale;
  __nv_bfloat16* out;
  int* ctrl;
  float* partials;
  float limit;
  int is_per_expert;
  int ds_per_expert;
  int num_pairs;
  int topk;
  int rows_capacity;
  int k;
  int n;
  int n_tiles;
  int out_tiles;
  int num_experts;
  int split_k;
  int pf_depth;
  int write_proj;
  unsigned spin_ns_max;
};

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void st_shared_zero16(uint32_t addr) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(addr), "r"(0u));
}
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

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
__device__ __forceinline__ void qmma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                     uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %13};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(KB), "n"(0));
}
template <int KB>
__device__ __forceinline__ void qmma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1, uint32_t sfa, uint32_t sfb) {
  const float z = 0.f;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%14, %14, %14, %14}, {%10}, {%12, %13}, {%11}, {%12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(KB), "n"(0), "f"(z));
}
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.satfinite.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ uint16_t to_bf16_rn(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t act4(uint2 g2, uint2 u2, float limit, bool valid, uint32_t* scale_byte) {
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  if (valid) {
    const uint32_t gw[2] = {g2.x, g2.y}, uw[2] = {u2.x, u2.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float g = __uint_as_float((i & 1 ? gw[i >> 1] & 0xffff0000u : gw[i >> 1] << 16));
      float u = __uint_as_float((i & 1 ? uw[i >> 1] & 0xffff0000u : uw[i >> 1] << 16));
      g = g >= limit ? limit : g;
      u = u >= limit ? limit : u;
      u = u <= -limit ? -limit : u;
      float t, e, sg;
      asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
      asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(sg) : "f"(e));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sg) : "f"(sg));
      const float m = __fmul_rn(g, sg);
      const float x = __fmul_rn(u, m);
      unsigned short h;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
      v[i] = __uint_as_float((uint32_t)h << 16);
    }
  }
  float amax;
  asm("abs.f32 %0, %1;" : "=f"(amax) : "f"(v[0]));
#pragma unroll
  for (int i = 1; i < 4; ++i) {
    float ab;
    asm("abs.f32 %0, %1;" : "=f"(ab) : "f"(v[i]));
    asm("max.f32 %0, %1, %2;" : "=f"(amax) : "f"(amax), "f"(ab));
  }
#pragma unroll
  for (int sh = 1; sh <= 4; sh <<= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, amax, sh);
    asm("max.f32 %0, %1, %2;" : "=f"(amax) : "f"(amax), "f"(o));
  }
  float sc;
  asm("mul.rn.f32 %0, %1, 0f3B124925;" : "=f"(sc) : "f"(amax));
  uint32_t bits = __float_as_uint(sc);
  if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;
  const uint32_t byte = (bits >> 23) & 0xFFu;
  float inv;
  {
    const float ef = (float)(127 - (int)byte);
    asm("ex2.approx.f32 %0, %1;" : "=f"(inv) : "f"(ef));
    if (byte == 0) inv = 0.f;
  }
  if (!valid) { *scale_byte = 0; return 0u; }
  *scale_byte = byte;
  unsigned short lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(__fmul_rn(inv, v[0])), "f"(__fmul_rn(inv, v[1])));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(__fmul_rn(inv, v[2])), "f"(__fmul_rn(inv, v[3])));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

struct Tables {
  int16_t expert[kMaxExperts];
  uint8_t rows[kMaxExperts][kMaxRows];
  uint8_t tok[kMaxExperts][kMaxRows];
  uint8_t nrows[kMaxExperts];
  uint8_t pad[kMaxPairs];
  int16_t slot_of[kMaxExpertIds];
  int first[kMaxExpertIds];
  int cnt[kMaxExpertIds];
  int16_t ids[kMaxPairs];
  int n_unique;
  int n_pad;
  int next;
  int flag;
  int pf_depth;
  int split_k;
};

__device__ __forceinline__ void fc1_tile_splitk(const Args& a, const Tables& T, uint8_t* smem,
                                                int u, int otile, int proj, int s, int split_k, uint64_t pol) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = T.nrows[u];
  const int e = T.expert[u];
  const int K = a.k, N = a.n;
  const int n_cols = otile == a.n_tiles - 1 ? (N - otile * kTileN) : kTileN;
  const size_t wexp = (size_t)e * N * (K / 32) * 8 + (size_t)proj * N * (K / 32) * 4 +
                      (size_t)otile * kTileN * (K / 32) * 4;
  const size_t sexp = (size_t)e * N * (K / 32) / 2 + (size_t)proj * N * (K / 32) / 4 +
                      (size_t)otile * kTileN * (K / 32) / 4;
  const int k128_tiles = K / 128;
  const int k128_lo = (s * k128_tiles) / split_k;
  const int k128_hi = ((s + 1) * k128_tiles) / split_k;
  const int j_lo = k128_lo * 2;
  const int j_hi = k128_hi * 2;
  const int n_stages = j_hi - j_lo;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int n32_chunks = n_cols / 32;
  const uint32_t* wtile = a.w13 + wexp;
  const uint32_t* stile = a.w13_sf + sexp;
  const int tile_words_per_k32 = n32_chunks * 128;
  const uint32_t s_rowsc = sbase + kF1Stages * kF1Stage;
  const int sc_vecs = K / 32 / 16;
  if (tid < nrows * 16) {
    const int row = tid >> 4, v = tid & 15;
    if (v < sc_vecs) cp_async16(s_rowsc + row * kF1RowScales + v * 16, a.a_scales + (size_t)T.tok[u][row] * (K / 32) + v * 16);
  }

  auto issue = [&](int local_j) {
    const int j_abs = j_lo + local_j;
    const uint32_t st = sbase + (uint32_t)(local_j % kF1Stages) * kF1Stage;
    if (tid < nrows * 4) {
      const int row = tid >> 2, v = tid & 3;
      cp_async16(st + row * 64 + v * 16, a.a_values + (size_t)T.tok[u][row] * (K / 4) + j_abs * 16 + v * 4);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * kThreads;
      const int l = idx & 31, w = (idx >> 5) & 3, kb = idx >> 7;
      uint32_t dst = st + kF1A + ((kb * 4 + w) * 32 + l) * 16;
      // Avoid ptxas 13.0 sm_120 0x0dae ARURI desc[UR1] illegal-parameter codegen bug
      asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(dst) : "r"(dst), "r"(lane));
      if (w < n32_chunks) cp_async16_ef(dst, wtile + (size_t)(j_abs * 2 + kb) * tile_words_per_k32 + w * 128 + l * 4, pol);
      else st_shared_zero16(dst);
    }
    if (tid < 32) {
      uint32_t dst = st + kF1A + kF1B + tid * 16;
      asm volatile("shfl.sync.idx.b32 %0, %1, %2, 31, 0xffffffff;" : "=r"(dst) : "r"(dst), "r"(lane));
      if (tid < n_cols / 4) cp_async16_ef(dst, stile + (size_t)(j_abs >> 1) * n_cols + tid * 4, pol);
      else st_shared_zero16(dst);
    }
    const int pj = j_abs + T.pf_depth;
    if (T.pf_depth > 0 && pj < j_hi) {
      const int lines = tile_words_per_k32 * 2 * 4 / 128;
      if (tid < lines) prefetch_l2(reinterpret_cast<const uint8_t*>(wtile + (size_t)pj * 2 * tile_words_per_k32) + tid * 128);
      if ((pj & 1) == 0 && tid >= 32 && tid < 32 + n_cols * 4 / 128)
        prefetch_l2(reinterpret_cast<const uint8_t*>(stile + (size_t)(pj >> 1) * n_cols) + (tid - 32) * 128);
    }
  };

#pragma unroll 1
  for (int j = 0; j < kF1Stages - 1; ++j) {
    if (j < n_stages) issue(j);
    cp_async_commit();
  }

  const int q = lane >> 2, c = lane & 3;
  float acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

  for (int j = 0; j < n_stages; ++j) {
    cp_async_wait<kF1Stages - 2>();
    __syncthreads();
    if (j + kF1Stages - 1 < n_stages) issue(j + kF1Stages - 1);
    cp_async_commit();
    const int j_abs = j_lo + j;
    const uint32_t st = sbase + (j % kF1Stages) * kF1Stage;
    const uint32_t shift = (j_abs & 1) * 16;
    uint32_t asc;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(asc) : "r"(s_rowsc + q * kF1RowScales + (j_abs >> 1) * 4));
    asc >>= shift;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t a0, a2;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(a0), "=r"(a2) : "r"(st + q * 64 + kb * 32 + c * 8));
      uint32_t w[4];
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                   : "r"(st + kF1A + ((kb * 4 + warp) * 32 + lane) * 16));
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t b0, b1;
        spread_e2m1x8(w[nt], b0, b1);
        uint32_t sfb;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(st + kF1A + kF1B + ((warp * 4 + nt) * 8 + q) * 4));
        sfb >>= shift;
        float x[4];
        if (kb == 0) qmma0<0>(x, a0, a0, a2, a2, b0, b1, asc, sfb);
        else qmma0<1>(x, a0, a0, a2, a2, b0, b1, asc, sfb);
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = __fadd_rn(acc[nt][i], x[i]);
      }
    }
  }
  cp_async_wait<0>();

  if (q < nrows) {
    const int pair = T.rows[u][q];
    int dst = otile * kTileN;
    if (proj == 0) dst += N;
    const int col_base = warp * 32 + (c << 1);
    if (split_k == 1) {
      const float vs = __fmul_rn(__ldg(a.alpha1 + e), __ldg(a.input_scale + (a.is_per_expert ? e : 0)));
      uint16_t* row = reinterpret_cast<uint16_t*>(a.projections + (size_t)pair * 2 * N);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tc = col_base + nt * 8;
        if (otile * kTileN + tc < N) {
          const uint32_t v = (uint32_t)to_bf16_rn(__fmul_rn(vs, acc[nt][0])) |
                             ((uint32_t)to_bf16_rn(__fmul_rn(vs, acc[nt][1])) << 16);
          *reinterpret_cast<uint32_t*>(row + dst + tc) = v;
        }
      }
    } else {
      float* prow = a.partials + ((size_t)s * kMaxPairs + pair) * (2 * N) + dst;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int tc = col_base + nt * 8;
        if (otile * kTileN + tc < N) {
          *reinterpret_cast<float2*>(prow + tc) = make_float2(acc[nt][0], acc[nt][1]);
        }
      }
    }
  }
}

__device__ __forceinline__ void reduce_and_activate_slice(const Args& a, const Tables& T, int u, int otile, int split_k) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nrows = T.nrows[u];
  const int e = T.expert[u];
  const int N = a.n;
  const int words_per_row = kSlices * 32;
  const int col = otile * 128 + lane * 4;
  const bool valid = col < N;

  if (split_k == 1) {
    uint2 g2[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
    uint2 u2[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = warp + i * 4;
      if (valid && r < nrows) {
        const __nv_bfloat16* prow = a.projections + (size_t)T.rows[u][r] * 2 * N;
        g2[i] = __ldcg(reinterpret_cast<const uint2*>(prow + col));
        u2[i] = __ldcg(reinterpret_cast<const uint2*>(prow + N + col));
      }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = warp + i * 4;
      if (r >= nrows) break;
      const int pair = T.rows[u][r];
      uint32_t sb;
      const uint32_t w = act4(g2[i], u2[i], a.limit, valid, &sb);
      a.intermediate[(size_t)pair * words_per_row + otile * 32 + lane] = w;
      if ((lane & 7) == 0) {
        uint8_t* sw = reinterpret_cast<uint8_t*>(a.intermediate + (size_t)a.rows_capacity * words_per_row +
                                                 (size_t)otile * a.rows_capacity + pair);
        sw[lane >> 3] = (uint8_t)sb;
      }
    }
    return;
  }

  const float vs = __fmul_rn(__ldg(a.alpha1 + e), __ldg(a.input_scale + (a.is_per_expert ? e : 0)));
  const size_t split_stride = (size_t)kMaxPairs * (2 * N);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = warp + i * 4;
    if (r >= nrows) break;
    const int pair = T.rows[u][r];
    uint2 g2 = make_uint2(0u, 0u), u2 = make_uint2(0u, 0u);
    if (valid) {
      const float* base_g = a.partials + (size_t)pair * (2 * N) + col;
      const float* base_u = base_g + N;
      float4 sg = __ldcg(reinterpret_cast<const float4*>(base_g));
      float4 su = __ldcg(reinterpret_cast<const float4*>(base_u));
      for (int sp = 1; sp < split_k; ++sp) {
        const float4 pg = __ldcg(reinterpret_cast<const float4*>(base_g + (size_t)sp * split_stride));
        const float4 pu = __ldcg(reinterpret_cast<const float4*>(base_u + (size_t)sp * split_stride));
        sg.x = __fadd_rn(sg.x, pg.x); sg.y = __fadd_rn(sg.y, pg.y);
        sg.z = __fadd_rn(sg.z, pg.z); sg.w = __fadd_rn(sg.w, pg.w);
        su.x = __fadd_rn(su.x, pu.x); su.y = __fadd_rn(su.y, pu.y);
        su.z = __fadd_rn(su.z, pu.z); su.w = __fadd_rn(su.w, pu.w);
      }
      g2.x = (uint32_t)to_bf16_rn(__fmul_rn(vs, sg.x)) | ((uint32_t)to_bf16_rn(__fmul_rn(vs, sg.y)) << 16);
      g2.y = (uint32_t)to_bf16_rn(__fmul_rn(vs, sg.z)) | ((uint32_t)to_bf16_rn(__fmul_rn(vs, sg.w)) << 16);
      u2.x = (uint32_t)to_bf16_rn(__fmul_rn(vs, su.x)) | ((uint32_t)to_bf16_rn(__fmul_rn(vs, su.y)) << 16);
      u2.y = (uint32_t)to_bf16_rn(__fmul_rn(vs, su.z)) | ((uint32_t)to_bf16_rn(__fmul_rn(vs, su.w)) << 16);
      if (a.write_proj) {
        __nv_bfloat16* prow = a.projections + (size_t)pair * 2 * N;
        *reinterpret_cast<uint2*>(prow + col) = g2;
        *reinterpret_cast<uint2*>(prow + N + col) = u2;
      }
    }
    uint32_t sb;
    const uint32_t w = act4(g2, u2, a.limit, valid, &sb);
    a.intermediate[(size_t)pair * words_per_row + otile * 32 + lane] = w;
    if ((lane & 7) == 0) {
      uint8_t* sw = reinterpret_cast<uint8_t*>(a.intermediate + (size_t)a.rows_capacity * words_per_row +
                                               (size_t)otile * a.rows_capacity + pair);
      sw[lane >> 3] = (uint8_t)sb;
    }
  }
}

struct Fc2Regs {
  uint2 af[kTotalK32];
  uint32_t asc[kSlices];
  float scale;
  int pair;
};

__device__ __forceinline__ void fc2_load_a(const Args& a, const Tables& T, int u, Fc2Regs& R) {
  const int lane = threadIdx.x & 31;
  const int nrows = T.nrows[u];
  const int e = T.expert[u];
  const int words_per_row = kSlices * 32;
  const int q = lane >> 2, c = lane & 3;
  R.pair = T.rows[u][q < nrows ? q : 0];
  const uint32_t* arow = a.intermediate + (size_t)R.pair * words_per_row;
#pragma unroll
  for (int k32 = 0; k32 < kTotalK32; ++k32) {
    const int s = k32 >> 2, kb = k32 & 3;
    R.af[k32] = __ldcg(reinterpret_cast<const uint2*>(arow + s * 32 + (kb * 2 + (c >> 1)) * 4 + (c & 1) * 2));
  }
#pragma unroll
  for (int s = 0; s < kSlices; ++s)
    R.asc[s] = __ldcg(a.intermediate + (size_t)a.rows_capacity * words_per_row + (size_t)s * a.rows_capacity + R.pair);
  const float down_scale = __ldg(a.alpha2 + e) * __ldg(a.down_scale + (a.ds_per_expert ? e : 0));
  R.scale = down_scale * __ldg(a.token_weights + R.pair);
}

__device__ __forceinline__ void fc2_128_issue_w(const Args& a, uint8_t* smem, int e, int tile, uint64_t pol) {
  const int tid = threadIdx.x;
  const int l = tid & 31, n32 = tid >> 5;
  const size_t expert_words = (size_t)a.out_tiles * kTileN * kTotalK32 * 4;
  const uint32_t* wsrc = a.w2 + (size_t)e * expert_words + (size_t)tile * (kTileN * kTotalK32 * 4);
  const uint8_t* sfsrc = a.w2_sf + ((size_t)e * a.out_tiles + tile) * kTileN * kTotalK32;
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
#pragma unroll 1
  for (int kb = 0; kb < kTotalK32; ++kb) {
    cp_async16_ef(sb + (kb * 4 + n32) * 512 + l * 16, wsrc + (size_t)kb * 512 + n32 * 128 + l * 4, pol);
  }
  cp_async16_ef(sb + kF2BFull + tid * 16, sfsrc + tid * 16, pol);
  if (tid < 16) cp_async16_ef(sb + kF2BFull + 2048 + tid * 16, sfsrc + 2048 + tid * 16, pol);
  cp_async_commit();
}

__device__ __forceinline__ void fc2_128_mma(const Args& a, const Tables& T, uint8_t* smem, int u, int tile, const Fc2Regs& R) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = T.nrows[u];
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int q = lane >> 2, c = lane & 3;
  float acc[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;

  const uint32_t bbase = sb + (warp * 32 + lane) * 16;
  const int lc0 = warp * 32 + q;
#pragma unroll
  for (int s = 0; s < kSlices; ++s) {
    const bool tail = s == kSlices - 1;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k32 = s * 4 + kb;
      uint32_t w[4] = {0u, 0u, 0u, 0u};
      if (!tail || kb < 2) {
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                     : "r"(bbase + k32 * 2048));
      }
      const uint32_t a0 = (!tail || kb < 2) ? R.af[k32].x : 0u;
      const uint32_t a2 = (!tail || kb < 2) ? R.af[k32].y : 0u;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        uint32_t b0, b1;
        spread_e2m1x8(w[nt], b0, b1);
        uint32_t sfb;
        if (tail) {
          uint16_t h;
          asm volatile("ld.shared.u16 %0, [%1];" : "=h"(h) : "r"(sb + kF2BFull + 2048 + (lc0 + nt * 8) * 2));
          sfb = h;
        } else {
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(sb + kF2BFull + s * 512 + (lc0 + nt * 8) * 4));
        }
        if (kb == 0) qmma<0>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else if (kb == 1) qmma<1>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else if (kb == 2) qmma<2>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else qmma<3>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
      }
    }
  }

  if (q < nrows) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(a.out + (size_t)R.pair * a.k);
    const int col_base = tile * kTileN + warp * 32 + (c << 1);
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = col_base + nt * 8;
      asm volatile("st.global.u32 [%0], %1;" ::"l"(dst + (col >> 1)),
                   "r"(pack_bf16x2(R.scale * acc[nt][0], R.scale * acc[nt][1])));
    }
  }
  if (u == 0) {
    for (int p = 0; p < T.n_pad; ++p)
      if (tid < kTileN / 2)
        reinterpret_cast<uint32_t*>(a.out + (size_t)T.pad[p] * a.k + tile * kTileN)[tid] = 0u;
  }
}

__global__ void __launch_bounds__(kThreads, 2) moe_drafter_splitk_kernel(Args a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Tables T;
  const int tid = threadIdx.x;
  const uint64_t pol = policy_evict_first();

  if (tid < kMaxPairs) T.ids[tid] = (int16_t)(tid < a.num_pairs ? __ldg(a.ids + tid) : -1);
  for (int i = tid; i < a.num_experts; i += kThreads) {
    T.first[i] = 0x7fff;
    T.cnt[i] = 0;
  }
  __syncthreads();
  const int my_id = tid < kMaxPairs ? T.ids[tid] : -1;
  const bool valid = my_id >= 0 && my_id < a.num_experts;
  int rank = 0;
  if (valid) {
    atomicMin(&T.first[my_id], tid);
    rank = atomicAdd(&T.cnt[my_id], 1);
  }
  __syncthreads();
  if (tid < kMaxPairs) {
    const bool leader = valid && T.first[my_id] == tid;
    const int cnt = valid ? T.cnt[my_id] : 0;
    const unsigned lm = __ballot_sync(0xffffffffu, leader);
    const unsigned pm = __ballot_sync(0xffffffffu, tid < a.num_pairs && !valid);
    const int my_slot = __popc(lm & ((1u << tid) - 1u));
    const int my_pad = __popc(pm & ((1u << tid) - 1u));
    if (leader) {
      T.expert[my_slot] = (int16_t)my_id;
      T.nrows[my_slot] = (uint8_t)min(cnt, kMaxRows);
      T.slot_of[my_id] = (int16_t)my_slot;
    }
    if (tid < a.num_pairs && !valid) T.pad[my_pad] = (uint8_t)tid;
    if (tid == 0) {
      const int U = __popc(lm);
      T.n_unique = U;
      T.n_pad = __popc(pm);
      int sk = a.split_k;
      if (sk <= 0) {
        // Optimal SM120 1-CTA/SM adaptive Split-K (CUDA-graph safe!):
        sk = (U <= 6) ? 5 : (U <= 15) ? 4 : 2;
      }
      T.split_k = sk;
      T.pf_depth = a.pf_depth >= 0 ? a.pf_depth : 0;
    }
  }
  __syncthreads();
  if (valid && rank < kMaxRows) {
    T.rows[T.slot_of[my_id]][rank] = (uint8_t)tid;
    T.tok[T.slot_of[my_id]][rank] = (uint8_t)(tid / a.topk);
  }
  __syncthreads();

  const int U = T.n_unique;
  const int split_k = T.split_k;
  const int fc1_per_expert = 2 * a.n_tiles * split_k;
  const int fc2_per_expert = a.out_tiles;
  const int n_fc1 = U * fc1_per_expert;
  const int n_items = n_fc1 + U * fc2_per_expert;

  int* slice_done = a.ctrl + kCtrlSliceDone;
  int* act_done = a.ctrl + kCtrlActDone;
  int* ready = a.ctrl + kCtrlReady;
  int* ready_list = a.ctrl + kCtrlReadyList;

  if (U == 0 && blockIdx.x == 0) {
    for (int p = 0; p < T.n_pad; ++p) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(a.out + (size_t)T.pad[p] * a.k);
      for (int i = tid; i < a.k / 2; i += kThreads) dst[i] = 0u;
    }
  }

  int item = (int)blockIdx.x;
  int cached_u = -1;
  Fc2Regs R;

  for (;;) {
    if (item >= n_items) break;

    if (item < n_fc1) {
      const int u = item / fc1_per_expert;
      const int rem = item - u * fc1_per_expert;
      const int per_slice = 2 * split_k;
      const int otile = rem / per_slice;
      const int rem_s = rem - otile * per_slice;
      const int proj = rem_s / split_k;
      const int s = rem_s - proj * split_k;

      fc1_tile_splitk(a, T, smem, u, otile, proj, s, split_k, pol);
      __threadfence();
      __syncthreads();
      if (tid == 0) T.flag = atomicAdd(slice_done + u * kSlices + otile, 1) == (per_slice - 1);
      __syncthreads();
      if (T.flag) {
        __threadfence();
        reduce_and_activate_slice(a, T, u, otile, split_k);
        __threadfence();
        __syncthreads();
        if (tid == 0 && atomicAdd(act_done + u, 1) == a.n_tiles - 1) {
          st_release(ready + u, 1);
          const int k = atomicAdd(a.ctrl + kCtrlNReady, 1);
          st_release(ready_list + k, u);
        }
      }
    } else {
      const int j = item - n_fc1;
      const int k = j / fc2_per_expert;
      const int tile = j - k * fc2_per_expert;
      if (tid == 0) {
        int v;
        unsigned ns = 64;
        // fc2_load_a reads intermediate via __ldcg: relaxed poll with 0 CCTL.IVALL (#025).
        while ((v = ld_relaxed(ready_list + k)) < 0) {
          __nanosleep(ns);
          ns = min(ns * 2, a.spin_ns_max);
        }
        T.flag = v;
      }
      __syncthreads();
      const int u = T.flag;
      fc2_128_issue_w(a, smem, T.expert[u], tile, pol);
      if (u != cached_u) {
        fc2_load_a(a, T, u, R);
        cached_u = u;
      }
      cp_async_wait<0>();
      __syncthreads();
      fc2_128_mma(a, T, smem, u, tile, R);
      __syncthreads();
    }

    if (tid == 0) T.next = (int)gridDim.x + atomicAdd(a.ctrl + kCtrlNext, 1);
    __syncthreads();
    item = T.next;
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    T.flag = atomicAdd(a.ctrl + kCtrlFinished, 1) == (int)gridDim.x - 1;
  }
  __syncthreads();
  if (T.flag) {
    for (int i = tid; i < kCtrlInts; i += kThreads) a.ctrl[i] = i >= kCtrlReadyList ? -1 : 0;
    __threadfence();
  }
}

__global__ void ctrl_init_kernel(int* ctrl) {
  for (int i = threadIdx.x; i < kCtrlInts; i += blockDim.x) ctrl[i] = i >= kCtrlReadyList ? -1 : 0;
}

}  // namespace b12x_moe_drafter_splitk

void moe_drafter_splitk(torch::Tensor a_values, torch::Tensor a_scales, torch::Tensor w13, torch::Tensor w13_sf,
                        torch::Tensor projections, torch::Tensor intermediate, torch::Tensor w2, torch::Tensor w2_sf,
                        torch::Tensor ids, torch::Tensor token_weights, torch::Tensor alpha1, torch::Tensor input_scale,
                        torch::Tensor alpha2, torch::Tensor down_scale, torch::Tensor out, torch::Tensor ctrl,
                        torch::Tensor partials, int64_t num_pairs, int64_t topk, int64_t rows_capacity, int64_t k,
                        int64_t n, double limit, int64_t split_k, int64_t ctas_per_sm, int64_t pf_depth,
                        int64_t write_proj, int64_t spin_ns_max) {
  using namespace b12x_moe_drafter_splitk;
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && token_weights.scalar_type() == torch::kFloat32);
  TORCH_CHECK(alpha1.scalar_type() == torch::kFloat32 && alpha2.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.size(1) == k && k % 128 == 0);
  TORCH_CHECK(n == 576 && 0 <= num_pairs && num_pairs <= rows_capacity && rows_capacity <= kMaxPairs);
  TORCH_CHECK(ctrl.scalar_type() == torch::kInt32 && ctrl.numel() >= kCtrlInts);
  TORCH_CHECK(partials.scalar_type() == torch::kFloat32 && partials.numel() >= kPartialsFloats);
  TORCH_CHECK(alpha1.numel() <= kMaxExpertIds && alpha1.numel() == alpha2.numel());
  TORCH_CHECK(split_k == 0 || (split_k >= 1 && split_k <= kMaxSplitK));
  TORCH_CHECK(w2.numel() * w2.element_size() == alpha2.numel() * k * n / 2);
  if (num_pairs == 0) return;

  Args a;
  a.a_values = reinterpret_cast<const uint32_t*>(a_values.data_ptr());
  a.a_scales = reinterpret_cast<const uint8_t*>(a_scales.data_ptr());
  a.w13 = reinterpret_cast<const uint32_t*>(w13.data_ptr());
  a.w13_sf = reinterpret_cast<const uint32_t*>(w13_sf.data_ptr());
  a.projections = reinterpret_cast<__nv_bfloat16*>(projections.data_ptr());
  a.intermediate = reinterpret_cast<uint32_t*>(intermediate.data_ptr());
  a.w2 = reinterpret_cast<const uint32_t*>(w2.data_ptr());
  a.w2_sf = reinterpret_cast<const uint8_t*>(w2_sf.data_ptr());
  a.ids = ids.data_ptr<int32_t>();
  a.token_weights = token_weights.data_ptr<float>();
  a.alpha1 = alpha1.data_ptr<float>();
  a.input_scale = input_scale.data_ptr<float>();
  a.alpha2 = alpha2.data_ptr<float>();
  a.down_scale = down_scale.data_ptr<float>();
  a.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  a.ctrl = ctrl.data_ptr<int32_t>();
  a.partials = partials.data_ptr<float>();
  a.limit = (float)limit;
  a.is_per_expert = input_scale.numel() > 1;
  a.ds_per_expert = down_scale.numel() > 1;
  a.num_pairs = (int)num_pairs;
  a.topk = (int)topk;
  a.rows_capacity = (int)rows_capacity;
  a.k = (int)k;
  a.n = (int)n;
  a.n_tiles = (int)((n + kTileN - 1) / kTileN);
  a.out_tiles = (int)(k / kTileN);
  a.num_experts = (int)alpha1.numel();
  a.split_k = (int)split_k;
  a.pf_depth = (int)pf_depth;
  a.write_proj = (int)write_proj;
  a.spin_ns_max = (unsigned)spin_ns_max;

  static bool attr = false;
  static int sms = 0;
  static int max_resident = 0;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(moe_drafter_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess);
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_resident, moe_drafter_splitk_kernel, kThreads, kSmem) == cudaSuccess);
    TORCH_CHECK(max_resident >= 1);
    attr = true;
  }
  const int grid = sms * min((int)ctas_per_sm, max_resident);
  moe_drafter_splitk_kernel<<<grid, kThreads, kSmem, c10::cuda::getCurrentCUDAStream()>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void ctrl_init(torch::Tensor ctrl) {
  TORCH_CHECK(ctrl.scalar_type() == torch::kInt32 && ctrl.numel() >= b12x_moe_drafter_splitk::kCtrlInts);
  b12x_moe_drafter_splitk::ctrl_init_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(ctrl.data_ptr<int32_t>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

int64_t ctrl_ints() { return b12x_moe_drafter_splitk::kCtrlInts; }
int64_t partials_floats() { return b12x_moe_drafter_splitk::kPartialsFloats; }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_drafter_splitk", &moe_drafter_splitk);
  m.def("ctrl_init", &ctrl_init);
  m.def("ctrl_ints", &ctrl_ints);
  m.def("partials_floats", &partials_floats);
}
