// Persistent fused W4A8 MXFP4 decode MoE kernel for Kimi-K3.1-Pro on SM120 (RTX PRO 6000 Blackwell):
//   FC1 (64-col tiles, 12/expert, K=3584 -> 2x N=384) -> SiTU(4,25) + MXFP8 quant -> FC2 (64-col tiles, 56/expert)
// in ONE single persistent kernel launch, reading b12x's ordinary repacked W4A8 layout in-place (zero repacking,
// 100% bit-exact against FlashInfer b12x compact SiTU, 100% compatible with CPU-tier dynamic slot promotions).
//
// v2 Upgrade: 64-column FC1 tiles (half of 128-col slice) -> 12 FC1 CTAs/expert instead of 6:
//   - At M=1 (11 experts): 132 FC1 CTAs (vs 66) -> 2x GDDR7 memory-level parallelism!
//   - At M=3 (28 experts): 336 FC1 CTAs -> saturates all 188 SMs!
//   - Dynamic smem drops from 41,984 B -> 26,112 B -> fits 3 resident CTAs/SM within SM120 99 KB limit!
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

namespace b12x_moe_fused_k31 {

constexpr int kThreads = 128;
constexpr int kMaxRows = 8;        // max tokens per expert (decode T <= 8)
constexpr int kMaxPairs = 128;     // 8 tokens x top-16
constexpr int kMaxExperts = 128;   // unique experts of a launch (<= pairs)
// [vllm-moet] k31 r9 core (Patch A): alias Phase-0 init scratch into dynamic smem[] so kMaxExpertIds=1024 preserves 3 CTAs/SM
constexpr int kMaxExpertIds = 1024; // resident + spare slots per layer (<= 1024; covers 512/560 buckets & full E=896)

// K3.1 TP8 exact geometry
constexpr int kHidden = 3584;
constexpr int kInter = 384;
constexpr int kSlices = 3;         // 384 / 128 = 3 full K128 slices (zero tail!)
constexpr int kF1TilesPerProj = 6; // 384 / 64  = 6 64-col tiles per projection (12 per expert!)
constexpr int kTotalK32 = 12;      // 3 * 4 = 12 K32 blocks

// FC1 ring (64-col tile = 2 n32 chunks): K64 stages
constexpr int kF1Stages = 8;
constexpr int kF1A = kMaxRows * 64;             // 512 B
constexpr int kF1B = 2 * 2 * 32 * 16;           // kb(2) x n32(2) x lane(32) x 16B = 2,048 B
constexpr int kF1Sfb = 64 * 4;                  // 64 cols x 4 K32-bytes = 256 B
constexpr int kF1Stage = kF1A + kF1B + kF1Sfb;  // 2,816 B
constexpr int kF1RowScales = 128;               // >= 112 B, 16 B aligned
constexpr int kF1Smem = kF1Stages * kF1Stage + kMaxRows * kF1RowScales;  // 23,552 B

// FC2: 64-column items (quarter of a 256-row RP tile), double-buffered
constexpr int kF2Cols = 64;
constexpr int kF2BItem = kTotalK32 * kF2Cols * 16;    // 12 * 64 * 16 = 12,288 B
constexpr int kF2SfbItem = kSlices * kF2Cols * 4;     // 3 * 256 = 768 B
constexpr int kF2Buf = kF2BItem + kF2SfbItem;         // 13,056 B
constexpr int kF2Smem = 2 * kF2Buf;                   // 26,112 B

constexpr int kSmem = kF1Smem > kF2Smem ? kF1Smem : kF2Smem;  // 26,112 B -> 3 CTAs/SM!
static_assert(kMaxExpertIds * (sizeof(int) + sizeof(int) + sizeof(int16_t)) <= kSmem,
              "Phase-0 init scratch (first + cnt + slot_of) must fit inside dynamic smem");

// Control block (int32)
constexpr int kCtrlNext = 0, kCtrlFinished = 1, kCtrlNReady = 2;
constexpr int kCtrlSliceDone = 4;                                     // [u * 3 + s] (4 tiles/slice!)
constexpr int kCtrlActDone = kCtrlSliceDone + kMaxExperts * kSlices;  // [u]
constexpr int kCtrlReady = kCtrlActDone + kMaxExperts;                // [u]
constexpr int kCtrlReadyList = kCtrlReady + kMaxExperts;              // [k]
constexpr int kCtrlInts = kCtrlReadyList + kMaxExperts;

struct Args {
  const uint32_t* a_values;    // [cap][K] e4m3
  const uint8_t* a_scales;     // [cap][K/32] ue8m0
  const uint32_t* w13;         // ordinary RP [experts][3 tile_n][28 tile_k][4096 words]
  const uint32_t* w13_sf;      // ordinary SFB [experts][3 tile_n][28 tile_k][256 words]
  __nv_bfloat16* projections;  // scratch [cap*topk][2N] bf16: gate | up
  uint32_t* intermediate;      // scratch: rows of 384 B (96 words), then scale words
  const uint32_t* w2;          // ordinary RP [experts][14 tile_n][3 tile_k][4096 words]
  const uint8_t* w2_sf;        // ordinary SFB [experts][14 tile_n][3 tile_k][1024 B]
  const int32_t* ids;          // [pairs] int32 (slot id or -1)
  const float* token_weights;  // [pairs]
  const float* alpha1;
  const float* input_scale;
  const float* alpha2;
  const float* down_scale;
  __nv_bfloat16* out;          // route_output [rows_capacity][K]
  int* ctrl;
  int is_per_expert;
  int ds_per_expert;
  int num_pairs;
  int topk;
  int rows_capacity;
  int num_experts;
  int pf_depth;
  int fast_math;
  unsigned spin_ns_max;
};

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));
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

__device__ __forceinline__ uint32_t act4_situ(uint2 g2, uint2 u2, bool fast_math, uint32_t* scale_byte) {
  float v[4];
  const uint32_t gw[2] = {g2.x, g2.y}, uw[2] = {u2.x, u2.y};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float g = __uint_as_float((i & 1) ? (gw[i >> 1] & 0xffff0000u) : (gw[i >> 1] << 16));
    const float u = __uint_as_float((i & 1) ? (uw[i >> 1] & 0xffff0000u) : (uw[i >> 1] << 16));
    float sg, tg, tu;
    if (fast_math) {
      float t, e;
      asm("mul.rn.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(g));
      asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
      asm("add.rn.f32 %0, %1, 0f3F800000;" : "=f"(sg) : "f"(e));
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(sg) : "f"(sg));
      const float g4 = __fmul_rn(g, 0.25f);
      const float u25 = __fmul_rn(u, 0.04f);
      asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g4));
      asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u25));
    } else {
      sg = 1.0f / (1.0f + expf(-g));
      tg = tanhf(g * 0.25f);
      tu = tanhf(u * 0.04f);
    }
    const float situ_gate = __fmul_rn(__fmul_rn(4.0f, tg), sg);
    const float situ_up = __fmul_rn(25.0f, tu);
    const float x = __fmul_rn(situ_gate, situ_up);
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
    v[i] = __uint_as_float((uint32_t)h << 16);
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
  int16_t ids[kMaxPairs];
  int w_leaders[4];
  int w_pads[4];
  int n_unique;
  int n_pad;
  int item;
  int next;
  int flag;
  int pf_depth;
};

// ---------------------------------------------------------------- FC1: one 64-col tile of up (0..5) or gate (6..11)
// 128 threads = 4 warps -> warp w owns 16 cols (n32_loc = w>>1, n8 = (w&1)*2 + nt for nt=0..1)
__device__ __forceinline__ void fc1_tile64(const Args& a, Tables& T, uint8_t* smem, int u, int ptile) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = T.nrows[u];
  const int e = T.expert[u];
  constexpr int kTileKs = kHidden / 128;  // 28
  constexpr int k64Tiles = kHidden / 64;  // 56
  const int tile_n = ptile >> 2;          // 0 (pt 0..3), 1 (pt 4..7), 2 (pt 8..11)
  const int quarter = ptile & 3;          // 0..3 (64-row quarter inside 256-row RP tile)
  const int n32_off = quarter * 2;        // 0, 2, 4, 6
  const int proj_tile = ptile < kF1TilesPerProj ? ptile : (ptile - kF1TilesPerProj);  // 0..5

  const uint32_t* w_base = a.w13 + (size_t)e * (3 * kTileKs * 4096) + (size_t)tile_n * (kTileKs * 4096);
  const uint32_t* s_base = a.w13_sf + (size_t)e * (3 * kTileKs * 256) + (size_t)tile_n * (kTileKs * 256) + quarter * 64;

  const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t s_rowsc = sbase + kF1Stages * kF1Stage;
  const uint64_t pol = policy_evict_first();

  if (tid < nrows * 8) {
    const int row = tid >> 3, v = tid & 7;
    if (v < 7) cp_async16(s_rowsc + row * kF1RowScales + v * 16, a.a_scales + (size_t)T.tok[u][row] * (kHidden / 32) + v * 16);
  }

  auto issue = [&](int j) {
    const uint32_t st = sbase + (j % kF1Stages) * kF1Stage;
    const int tk = j >> 1;
    const int k32_base = (j & 1) * 2;
    if (tid < nrows * 4) {
      const int row = tid >> 2, v = tid & 3;
      cp_async16(st + row * 64 + v * 16, a.a_values + (size_t)T.tok[u][row] * (kHidden / 4) + j * 16 + v * 4);
    }
    // 128 threads = kb(2) x n32(2) x lane(32) -> ONE single cp_async16_ef per thread!
    const int l = tid & 31, n32 = (tid >> 5) & 1, kb = tid >> 6;
    const uint32_t dst = st + kF1A + ((kb * 2 + n32) * 32 + l) * 16;
    const uint32_t* src = w_base + (size_t)tk * 4096 + (size_t)(k32_base + kb) * 1024 + (size_t)(n32_off + n32) * 128 + l * 4;
    cp_async16_ef(dst, src, pol);
    // 256 B of scales = 16 x 16B
    if (tid < 16) {
      cp_async16_ef(st + kF1A + kF1B + tid * 16, s_base + (size_t)tk * 256 + tid * 4, pol);
    }
    const int pj = j + T.pf_depth;
    if (T.pf_depth > 0 && pj < k64Tiles) {
      const int ptk = pj >> 1, pk32 = (pj & 1) * 2;
      if (tid < 16) {
        const int pkb = tid >> 3, line = tid & 7;  // 8 x 128B = 1 KB per k32 for 2 n32 chunks
        prefetch_l2(reinterpret_cast<const uint8_t*>(
                        w_base + (size_t)ptk * 4096 + (size_t)(pk32 + pkb) * 1024 + (size_t)n32_off * 128) +
                    line * 128);
      }
      if ((pj & 1) == 0 && tid >= 16 && tid < 18) {
        prefetch_l2(reinterpret_cast<const uint8_t*>(s_base + (size_t)ptk * 256) + (tid - 16) * 128);
      }
    }
  };

#pragma unroll 1
  for (int j = 0; j < kF1Stages - 1; ++j) {
    issue(j);
    cp_async_commit();
  }
  const int q = lane >> 2, c = lane & 3;
  const float vs = __fmul_rn(__ldg(a.alpha1 + e), __ldg(a.input_scale + (a.is_per_expert ? e : 0)));
  float acc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

  const int wn32 = warp >> 1;      // 0 or 1
  const int whalf = warp & 1;      // 0 or 1 -> n8 = whalf*2 + nt
  const int lc0 = warp * 16 + q;   // scale index (g8_loc*8 + q)

  for (int j = 0; j < k64Tiles; ++j) {
    cp_async_wait<kF1Stages - 2>();
    __syncthreads();
    if (j + kF1Stages - 1 < k64Tiles) issue(j + kF1Stages - 1);
    cp_async_commit();
    const uint32_t st = sbase + (j % kF1Stages) * kF1Stage;
    const uint32_t shift = (j & 1) * 16;
    uint32_t asc;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(asc) : "r"(s_rowsc + q * kF1RowScales + (j >> 1) * 4));
    asc >>= shift;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t a0, a2;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(a0), "=r"(a2) : "r"(st + q * 64 + kb * 32 + c * 8));
      uint32_t w0, w1;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                   : "=r"(w0), "=r"(w1)
                   : "r"(st + kF1A + ((kb * 2 + wn32) * 32 + lane) * 16 + whalf * 8));
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t b0, b1;
        spread_e2m1x8(nt ? w1 : w0, b0, b1);
        uint32_t sfb;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(st + kF1A + kF1B + (lc0 + nt * 8) * 4));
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
    // Prepared w13 is up-first (ptile 0..5 = up, ptile 6..11 = gate); projections hold [gate (0..N-1) | up (N..2N-1)]
    const int dst = proj_tile * 64 + (ptile < kF1TilesPerProj ? kInter : 0);
    uint16_t* row = reinterpret_cast<uint16_t*>(a.projections + (size_t)pair * 2 * kInter);
    const int col_base = warp * 16 + (c << 1);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int tc = col_base + nt * 8;
      const uint32_t v = (uint32_t)to_bf16_rn(__fmul_rn(vs, acc[nt][0])) |
                         ((uint32_t)to_bf16_rn(__fmul_rn(vs, acc[nt][1])) << 16);
      *reinterpret_cast<uint32_t*>(row + dst + tc) = v;
    }
  }
}

// ---------------------------------------------- SiTU activation of one K128 slice of an expert's rows
__device__ __forceinline__ void activation_slice(const Args& a, Tables& T, int u, int s) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nrows = T.nrows[u];
  constexpr int words_per_row = kSlices * 32;  // 96
  const int col = s * 128 + lane * 4;
  uint2 g2[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)}, u2[2] = {make_uint2(0u, 0u), make_uint2(0u, 0u)};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = warp + i * 4;
    if (r < nrows) {
      const __nv_bfloat16* prow = a.projections + (size_t)T.rows[u][r] * 2 * kInter;
      g2[i] = __ldcg(reinterpret_cast<const uint2*>(prow + col));
      u2[i] = __ldcg(reinterpret_cast<const uint2*>(prow + kInter + col));
    }
  }
  const bool fm = a.fast_math != 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = warp + i * 4;
    if (r >= nrows) break;
    const int pair = T.rows[u][r];
    uint32_t sb;
    const uint32_t w = act4_situ(g2[i], u2[i], fm, &sb);
    a.intermediate[(size_t)pair * words_per_row + s * 32 + lane] = w;
    if ((lane & 7) == 0) {
      uint8_t* sw = reinterpret_cast<uint8_t*>(a.intermediate + (size_t)a.rows_capacity * words_per_row +
                                               (size_t)s * a.rows_capacity + pair);
      sw[lane >> 3] = (uint8_t)sb;
    }
  }
}

// ----------------------------------------------------------------- FC2: one 64-column output block (item 0..55)
__device__ __forceinline__ void fc2_issue_w(const Args& a, uint8_t* smem, int e, int item, int buf) {
  const int tid = threadIdx.x;
  const int tile_n = item >> 2;
  const int quarter = item & 3;
  const int n32_off = quarter * 2;
  const uint32_t* wbase = a.w2 + (size_t)e * (14 * kSlices * 4096) + (size_t)tile_n * (kSlices * 4096);
  const uint8_t* sfbase = a.w2_sf + (size_t)e * (14 * kSlices * 1024) + (size_t)tile_n * (kSlices * 1024) + quarter * 256;
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + buf * kF2Buf;
  const uint64_t pol = policy_evict_first();

  const int l = tid & 31, n32 = (tid >> 5) & 1, kbo = tid >> 6;
#pragma unroll
  for (int k32g = kbo; k32g < kTotalK32; k32g += 2) {
    const int tk = k32g >> 2, k32 = k32g & 3;
    cp_async16_ef(sb + (k32g * 2 + n32) * 512 + l * 16,
                  wbase + (size_t)tk * 4096 + (size_t)k32 * 1024 + (size_t)(n32_off + n32) * 128 + l * 4, pol);
  }
  if (tid < kSlices * 16) {
    const int s = tid >> 4, v = tid & 15;
    cp_async16_ef(sb + kF2BItem + s * 256 + v * 16, sfbase + (size_t)s * 1024 + v * 16, pol);
  }
  cp_async_commit();
}

struct Fc2Regs {
  uint2 af[kTotalK32];
  uint32_t asc[kSlices];
  float scale;
  int pair;
};

__device__ __forceinline__ void fc2_load_a(const Args& a, Tables& T, int u, Fc2Regs& R) {
  const int lane = threadIdx.x & 31;
  const int nrows = T.nrows[u];
  const int e = T.expert[u];
  constexpr int words_per_row = kSlices * 32;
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

__device__ __forceinline__ void fc2_mma(const Args& a, Tables& T, uint8_t* smem, int u, int item, int buf, const Fc2Regs& R) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nrows = T.nrows[u];
  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + buf * kF2Buf;
  const int q = lane >> 2, c = lane & 3;
  float acc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0.f;
  const uint32_t bbase = sb + ((warp >> 1) * 32 + lane) * 16 + (warp & 1) * 8;
  const int lc0 = warp * 16 + q;

#pragma unroll
  for (int s = 0; s < kSlices; ++s) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      const int k32 = s * 4 + kb;
      uint32_t w0, w1;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(w0), "=r"(w1) : "r"(bbase + k32 * 1024));
      const uint32_t a0 = R.af[k32].x;
      const uint32_t a2 = R.af[k32].y;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint32_t b0, b1;
        spread_e2m1x8(nt ? w1 : w0, b0, b1);
        uint32_t sfb;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sfb) : "r"(sb + kF2BItem + s * 256 + (lc0 + nt * 8) * 4));
        if (kb == 0) qmma<0>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else if (kb == 1) qmma<1>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else if (kb == 2) qmma<2>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
        else qmma<3>(acc[nt], a0, a0, a2, a2, b0, b1, R.asc[s], sfb);
      }
    }
  }

  if (q < nrows) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(a.out + (size_t)R.pair * kHidden);
    const int col_base = item * kF2Cols + warp * 16 + (c << 1);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int col = col_base + nt * 8;
      asm volatile("st.global.u32 [%0], %1;" ::"l"(dst + (col >> 1)),
                   "r"(pack_bf16x2(R.scale * acc[nt][0], R.scale * acc[nt][1])));
    }
  }
}

__global__ void __launch_bounds__(kThreads, 3) moe_fused_k31_kernel(Args a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ Tables T;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  // Phase 0 init scratch aliased into dynamic smem[] (strictly dead after the __syncthreads() before FC1/FC2).
  int* first = reinterpret_cast<int*>(smem);
  int* cnt = first + kMaxExpertIds;
  int16_t* slot_of = reinterpret_cast<int16_t*>(cnt + kMaxExpertIds);

  T.ids[tid] = (int16_t)(tid < a.num_pairs ? __ldg(a.ids + tid) : -1);
  for (int i = tid; i < a.num_experts; i += kThreads) {
    first[i] = 0x7fff;
    cnt[i] = 0;
  }
  __syncthreads();
  const int my_id = T.ids[tid];
  const bool valid = my_id >= 0 && my_id < a.num_experts;
  int rank = 0;
  if (valid) {
    atomicMin(&first[my_id], tid);
    rank = atomicAdd(&cnt[my_id], 1);
  }
  __syncthreads();
  const bool leader = valid && first[my_id] == tid;
  const int my_cnt = valid ? cnt[my_id] : 0;
  const unsigned lm = __ballot_sync(0xffffffffu, leader);
  const unsigned pm = __ballot_sync(0xffffffffu, tid < a.num_pairs && !valid);
  if (lane == 0) {
    T.w_leaders[warp] = __popc(lm);
    T.w_pads[warp] = __popc(pm);
  }
  __syncthreads();
  int base_l = 0, base_p = 0;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    if (w < warp) { base_l += T.w_leaders[w]; base_p += T.w_pads[w]; }
  }
  const int my_slot = base_l + __popc(lm & ((1u << lane) - 1u));
  const int my_pad = base_p + __popc(pm & ((1u << lane) - 1u));
  if (leader) {
    T.expert[my_slot] = (int16_t)my_id;
    T.nrows[my_slot] = (uint8_t)min(my_cnt, kMaxRows);
    slot_of[my_id] = (int16_t)my_slot;
  }
  if (tid < a.num_pairs && !valid) T.pad[my_pad] = (uint8_t)tid;
  if (tid == 0) {
    T.n_unique = T.w_leaders[0] + T.w_leaders[1] + T.w_leaders[2] + T.w_leaders[3];
    T.n_pad = T.w_pads[0] + T.w_pads[1] + T.w_pads[2] + T.w_pads[3];
    T.next = blockIdx.x;
    T.pf_depth = a.pf_depth >= 0 ? a.pf_depth : 0;
  }
  __syncthreads();
  if (valid && rank < kMaxRows) {
    T.rows[slot_of[my_id]][rank] = (uint8_t)tid;
    T.tok[slot_of[my_id]][rank] = (uint8_t)(tid / a.topk);
  }
  __syncthreads();

  const int U = T.n_unique;
  constexpr int per_expert = 2 * kF1TilesPerProj;      // 12 FC1 tiles (64-col)
  constexpr int fc2_per_expert = kHidden / kF2Cols;    // 56 FC2 items
  const int n_fc1 = U * per_expert;
  const int n_items = n_fc1 + U * fc2_per_expert;
  int* slice_done = a.ctrl + kCtrlSliceDone;
  int* act_done = a.ctrl + kCtrlActDone;
  int* ready = a.ctrl + kCtrlReady;
  int* ready_list = a.ctrl + kCtrlReadyList;

  if (U == 0 && blockIdx.x == 0) {
    for (int p = 0; p < T.n_pad; ++p) {
      uint32_t* dst = reinterpret_cast<uint32_t*>(a.out + (size_t)T.pad[p] * kHidden);
      for (int i = tid; i < kHidden / 2; i += kThreads) dst[i] = 0u;
    }
  }

  int pend_item = -1, pend_u = 0, pend_buf = 1;

  auto fc2_finish_pending = [&](int wait_groups) {
    if (pend_item < 0) return;
    Fc2Regs R;
    fc2_load_a(a, T, pend_u, R);
    if (wait_groups == 0) cp_async_wait<0>();
    else cp_async_wait<1>();
    __syncthreads();
    fc2_mma(a, T, smem, pend_u, pend_item, pend_buf, R);
    if (pend_u == 0) {
      for (int p = 0; p < T.n_pad; ++p)
        if (tid < kF2Cols / 2)
          reinterpret_cast<uint32_t*>(a.out + (size_t)T.pad[p] * kHidden + pend_item * kF2Cols)[tid] = 0u;
    }
    pend_item = -1;
  };

  for (;;) {
    if (tid == 0) {
      T.item = T.next;
      if (T.next < n_items) T.next = (int)gridDim.x + atomicAdd(a.ctrl + kCtrlNext, 1);
    }
    __syncthreads();
    const int item = T.item;
    if (item >= n_items) break;
    if (item < n_fc1) {
      const int u = item / per_expert, t = item - u * per_expert;
      const int proj_t = t < kF1TilesPerProj ? t : (t - kF1TilesPerProj);
      const int otile = proj_t >> 1;  // 0..2 (4 tiles per K128 slice!)
      fc1_tile64(a, T, smem, u, t);
      __threadfence();
      __syncthreads();
      if (tid == 0) T.flag = atomicAdd(slice_done + u * kSlices + otile, 1) == 3;
      __syncthreads();
      if (T.flag) {
        __threadfence();
        activation_slice(a, T, u, otile);
        __threadfence();
        __syncthreads();
        if (tid == 0 && atomicAdd(act_done + u, 1) == kSlices - 1) {
          st_release(ready + u, 1);
          const int k = atomicAdd(a.ctrl + kCtrlNReady, 1);
          st_release(ready_list + k, u);
        }
      }
    } else {
      const int j = item - n_fc1;
      const int k = j / fc2_per_expert;
      const int li = j - k * fc2_per_expert;
      if (tid == 0) {
        int v = -1;
        unsigned ns = 128;
        // fc2_load_a reads intermediate via __ldcg: relaxed poll with 0 CCTL.IVALL (#025).
        while ((v = ld_relaxed(ready_list + k)) < 0) {
          __nanosleep(ns);
          ns = min(ns * 2, a.spin_ns_max);
        }
        T.flag = v;
      }
      __syncthreads();
      const int u = T.flag;
      const int buf = pend_buf ^ 1;
      fc2_issue_w(a, smem, T.expert[u], li, buf);
      fc2_finish_pending(1);
      pend_item = li;
      pend_u = u;
      pend_buf = buf;
    }
  }
  fc2_finish_pending(0);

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

}  // namespace b12x_moe_fused_k31

void moe_fused_k31(torch::Tensor a_values, torch::Tensor a_scales, torch::Tensor w13, torch::Tensor w13_sf,
                   torch::Tensor projections, torch::Tensor intermediate, torch::Tensor w2, torch::Tensor w2_sf,
                   torch::Tensor ids, torch::Tensor token_weights, torch::Tensor alpha1, torch::Tensor input_scale,
                   torch::Tensor alpha2, torch::Tensor down_scale, torch::Tensor out, torch::Tensor ctrl,
                   int64_t num_pairs, int64_t topk, int64_t rows_capacity, int64_t ctas_per_sm,
                   int64_t pf_depth, bool fast_math, int64_t spin_ns_max) {
  using namespace b12x_moe_fused_k31;
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && token_weights.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.dim() == 2 && out.size(1) == kHidden);
  TORCH_CHECK(0 <= num_pairs && num_pairs <= rows_capacity && rows_capacity <= kMaxPairs);
  TORCH_CHECK(ctrl.scalar_type() == torch::kInt32 && ctrl.numel() >= kCtrlInts);
  TORCH_CHECK(alpha1.numel() <= kMaxExpertIds && alpha1.numel() == alpha2.numel());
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
  a.is_per_expert = input_scale.numel() > 1;
  a.ds_per_expert = down_scale.numel() > 1;
  a.num_pairs = (int)num_pairs;
  a.topk = (int)topk;
  a.rows_capacity = (int)rows_capacity;
  a.num_experts = (int)alpha1.numel();
  a.pf_depth = (int)pf_depth;
  a.fast_math = fast_math ? 1 : 0;
  a.spin_ns_max = (unsigned)spin_ns_max;

  static bool attr = false;
  static int sms = 0, max_resident = 0;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(moe_fused_k31_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess);
    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);
    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_resident, moe_fused_k31_kernel, kThreads, kSmem) == cudaSuccess);
    TORCH_CHECK(max_resident >= 1, "moe_fused_k31_kernel does not fit");
    attr = true;
  }
  if (num_pairs == 0) return;
  const int grid = sms * min((int)ctas_per_sm, max_resident);
  moe_fused_k31_kernel<<<grid, kThreads, kSmem, c10::cuda::getCurrentCUDAStream()>>>(a);
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

void ctrl_init(torch::Tensor ctrl) {
  TORCH_CHECK(ctrl.scalar_type() == torch::kInt32 && ctrl.numel() >= b12x_moe_fused_k31::kCtrlInts);
  b12x_moe_fused_k31::ctrl_init_kernel<<<1, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(ctrl.data_ptr<int32_t>());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}

int64_t ctrl_ints() { return b12x_moe_fused_k31::kCtrlInts; }
int64_t max_expert_ids() { return b12x_moe_fused_k31::kMaxExpertIds; }
int64_t max_ctas_per_sm() {
  int n = 0;
  cudaFuncSetAttribute(b12x_moe_fused_k31::moe_fused_k31_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, b12x_moe_fused_k31::kSmem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, b12x_moe_fused_k31::moe_fused_k31_kernel,
                                                b12x_moe_fused_k31::kThreads, b12x_moe_fused_k31::kSmem);
  return n;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_fused_k31", &moe_fused_k31);
  m.def("ctrl_init", &ctrl_init);
  m.def("ctrl_ints", &ctrl_ints);
  m.def("max_expert_ids", &max_expert_ids);
  m.def("max_ctas_per_sm", &max_ctas_per_sm);
}
