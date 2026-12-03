// SPDX-License-Identifier: Apache-2.0
// Experiment T3 (SM120 / RTX PRO 6000 Blackwell):
// Quadrant-sharing & occupancy probe for register QMMA (Stream A) vs graded-issue-density
// integer consumers (Stream B), modelled on B300_UNIT_SHARING.md and IDEA_OCCUPANCY_AWARE_SCHEDULER.md.
//
// CTA geometry: 160 threads = 5 warps (logical warps 0..4).
// On a 4-sub-partition (quadrant) SM where warp n maps to quadrant (n % 4):
//   - warp 0 vs warp 1: different quadrants (0 % 4 != 1 % 4)
//   - warp 0 vs warp 4: same quadrant       (0 % 4 == 4 % 4)
//
// Modes (all executed from the same compiled kernel per (A_KIND, B_KIND) at identical register count):
//   0: SOLO_A            - warp 0 runs A
//   1: SOLO_B_W1         - warp 1 runs B
//   2: SOLO_B_W4         - warp 4 runs B
//   3: PAIR_DIFF_QUAD    - warp 0 runs A, warp 1 runs B
//   4: PAIR_SAME_QUAD    - warp 0 runs A, warp 4 runs B
//   5: SAME_WARP_SEQ     - warp 0 runs A then B sequentially (S/W ~ 1.0 baseline)
//   6: SAME_WARP_INT     - warp 0 interleaves A-steps and B-steps in one loop (intra-warp overlap test)
//   7: PAIR_AA_DIFF_QUAD - warp 0 runs A, warp 1 runs A (quadrant positive control)
//   8: PAIR_AA_SAME_QUAD - warp 0 runs A, warp 4 runs A (quadrant positive control / H3)
//
// A_KIND:
//   0: QMMA.16832.F32.E4M3.E4M3          (plain FP8 m16n8k32)
//   1: QMMA.SF.16832.F32.E4M3.E2M1.E8    (block-scaled MXFP8 x MXFP4 m16n8k32, exact fc1/fc2 opcode)
//
// B_KIND (graded issue density, all with O(log N) bit-exact host oracles):
//   0: CIOS256  - exact 256-bit BN254 Montgomery CIOS (issue-dense IMAD + IMAD.HI + IADD3.X, ~1.0 inst/cyc)
//   1: IMAD8    - 8-way independent 32-bit LCG (pure back-to-back IMAD at stall=1, ~1.0 inst/cyc, no carry)
//   2: WIDE2    - 2-way independent 64-bit MWC (16 x IMAD.WIDE.U32 per iter, medium density ~0.35 inst/cyc)
//   3: LIGHT1   - 1-way serial dependent 64-bit MWC (8 x IMAD.WIDE.U32 per iter, low density ~0.20 inst/cyc)

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int kT3Warps = 5;
static constexpr int kT3Threads = kT3Warps * 32;  // 160 threads

enum T3AKind : int {
  A_QMMA_E4M3 = 0,
  A_QMMA_SF_E4M3_E2M1 = 1,
};

enum T3BKind : int {
  B_CIOS256 = 0,
  B_IMAD8 = 1,
  B_WIDE2 = 2,
  B_LIGHT1 = 3,
};

enum T3Mode : int {
  MODE_SOLO_A = 0,
  MODE_SOLO_B_W1 = 1,
  MODE_SOLO_B_W4 = 2,
  MODE_PAIR_DIFF_QUAD = 3,
  MODE_PAIR_SAME_QUAD = 4,
  MODE_SAME_WARP_SEQ = 5,
  MODE_SAME_WARP_INT = 6,
  MODE_PAIR_AA_DIFF_QUAD = 7,
  MODE_PAIR_AA_SAME_QUAD = 8,
};

struct alignas(8) WarpTiming {
  uint64_t t0_clk;
  uint64_t t1_clk;
  uint64_t t0_ns;
  uint64_t t1_ns;
  uint32_t smid;
  uint32_t hw_warpid;
  uint32_t logical_warp;
  uint32_t role_mask;  // bit 0 = A, bit 1 = B
  uint32_t block_idx;
  uint32_t pad;
};

struct T3Params {
  const uint32_t* in_a;  // [32][32]: per lane: a_pos[4], a_neg[4], b[4][2], acc_init[4][4]
  const uint32_t* in_b;  // [32][16]: per lane: st_init[8], mul[8]
  uint32_t* out_a;       // [grid][5][32][16]
  uint32_t* out_b;       // [grid][5][32][8]
  WarpTiming* timings;   // [grid][5]
  uint64_t iters_a;      // number of A-steps (each A-step = 8 QMMAs: 4 pos + 4 neg)
  uint64_t iters_b;      // number of B-steps
  uint32_t p_limbs[8];   // BN254 prime limbs for CIOS256
  uint32_t n0_prime;     // -p[0]^{-1} mod 2^32
  uint32_t mwc_a;        // MWC64 multiplier A
  uint32_t sfa;          // UE8M0 scale factor A (0x7f7f7f7f = 1.0)
  uint32_t sfb;          // UE8M0 scale factor B (0x7f7f7f7f = 1.0)
  int mode;
};

__device__ __forceinline__ uint64_t read_clock64() {
  uint64_t v;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(v) :: "memory");
  return v;
}

__device__ __forceinline__ uint64_t read_globaltimer() {
  uint64_t v;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory");
  return v;
}

__device__ __forceinline__ uint32_t read_smid() {
  uint32_t v;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(v));
  return v;
}

__device__ __forceinline__ uint32_t read_hw_warpid() {
  uint32_t v;
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(v));
  return v;
}

// ---------------------------------------------------------------------------
// Stream A: QMMA primitives (4 independent 16x8 accumulators = 8 QMMAs / step)
// ---------------------------------------------------------------------------
template <int A_KIND>
__device__ __forceinline__ void qmma_op(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  if constexpr (A_KIND == A_QMMA_E4M3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  } else {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%12, %13}, {%11}, {%12, %13};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb), "n"(0), "n"(0));
  }
}

struct StreamAState {
  uint32_t ap[4];
  uint32_t an[4];
  uint32_t b[4][2];
  float acc[4][4];
  uint32_t sfa;
  uint32_t sfb;

  __device__ __forceinline__ void load(const uint32_t* in_a, int lane, uint32_t sfa_v, uint32_t sfb_v) {
    const uint32_t* p = in_a + lane * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i) ap[i] = p[i];
#pragma unroll
    for (int i = 0; i < 4; ++i) an[i] = p[4 + i];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      b[q][0] = p[8 + 2 * q];
      b[q][1] = p[8 + 2 * q + 1];
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[q][r] = __uint_as_float(p[16 + 4 * q + r]);
    }
    sfa = sfa_v;
    sfb = sfb_v;
  }

  template <int A_KIND>
  __device__ __forceinline__ void step_once() {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      qmma_op<A_KIND>(acc[q], ap[0], ap[1], ap[2], ap[3], b[q][0], b[q][1], sfa, sfb);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      qmma_op<A_KIND>(acc[q], an[0], an[1], an[2], an[3], b[q][0], b[q][1], sfa, sfb);
    }
  }

  template <int A_KIND>
  __device__ __forceinline__ void run(uint64_t iters) {
    const uint64_t blocks = iters >> 2;
    const uint64_t rem = iters & 3ull;
#pragma unroll 1
    for (uint64_t i = 0; i < blocks; ++i) {
      step_once<A_KIND>();
      step_once<A_KIND>();
      step_once<A_KIND>();
      step_once<A_KIND>();
    }
#pragma unroll 1
    for (uint64_t i = 0; i < rem; ++i) {
      step_once<A_KIND>();
    }
  }

  __device__ __forceinline__ void store(uint32_t* out_a, uint32_t block_idx, int warp_id, int lane) const {
    uint32_t* dst = out_a + ((((size_t)block_idx * kT3Warps + warp_id) * 32 + lane) * 16);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
      for (int r = 0; r < 4; ++r) dst[4 * q + r] = __float_as_uint(acc[q][r]);
    }
  }
};

// ---------------------------------------------------------------------------
// Stream B: Graded issue-density integer consumers
// ---------------------------------------------------------------------------

// Single-block PTX 2-pass CIOS inner step so CC.CF carry chains are strictly preserved.
__device__ __forceinline__ void cios256_mul(uint32_t (&a)[8], const uint32_t (&b)[8],
                                            const uint32_t (&p)[8], uint32_t n0_prime) {
  uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t bi = b[i];
    uint32_t t8 = 0;

    // Pass 1: t[0..7] += lo(a[0..7] * bi), carry -> t8
    asm("mad.lo.cc.u32  %0, %9,  %17, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, %17, %1;\n\t"
        "madc.lo.cc.u32 %2, %11, %17, %2;\n\t"
        "madc.lo.cc.u32 %3, %12, %17, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %17, %4;\n\t"
        "madc.lo.cc.u32 %5, %14, %17, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
        "madc.lo.cc.u32 %7, %16, %17, %7;\n\t"
        "addc.u32       %8, 0, 0;"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(t8)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(bi));

    // Pass 2: t[1..8] += hi(a[0..7] * bi)
    asm("mad.hi.cc.u32  %0, %8,  %16, %0;\n\t"
        "madc.hi.cc.u32 %1, %9,  %16, %1;\n\t"
        "madc.hi.cc.u32 %2, %10, %16, %2;\n\t"
        "madc.hi.cc.u32 %3, %11, %16, %3;\n\t"
        "madc.hi.cc.u32 %4, %12, %16, %4;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %5;\n\t"
        "madc.hi.cc.u32 %6, %14, %16, %6;\n\t"
        "madc.hi.u32    %7, %15, %16, %7;"
        : "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(a[4]), "r"(a[5]), "r"(a[6]), "r"(a[7]), "r"(bi));

    // Montgomery reduction factor m = t0 * n0_prime mod 2^32
    const uint32_t m = t0 * n0_prime;

    // Reduce Pass 1: t[0..8] += lo(m * p[0..7])  (low word becomes 0, carry propagates into t1..t8)
    asm("mad.lo.cc.u32  %0, %9,  %17, %0;\n\t"
        "madc.lo.cc.u32 %1, %10, %17, %1;\n\t"
        "madc.lo.cc.u32 %2, %11, %17, %2;\n\t"
        "madc.lo.cc.u32 %3, %12, %17, %3;\n\t"
        "madc.lo.cc.u32 %4, %13, %17, %4;\n\t"
        "madc.lo.cc.u32 %5, %14, %17, %5;\n\t"
        "madc.lo.cc.u32 %6, %15, %17, %6;\n\t"
        "madc.lo.cc.u32 %7, %16, %17, %7;\n\t"
        "addc.u32       %8, %8, 0;"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8)
        : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "r"(m));

    // Reduce Pass 2: shift right by 1 limb and add hi(m * p[0..7])
    uint32_t n0, n1, n2, n3, n4, n5, n6, n7;
    asm("mad.hi.cc.u32  %0, %8,  %16, %17;\n\t"
        "madc.hi.cc.u32 %1, %9,  %16, %18;\n\t"
        "madc.hi.cc.u32 %2, %10, %16, %19;\n\t"
        "madc.hi.cc.u32 %3, %11, %16, %20;\n\t"
        "madc.hi.cc.u32 %4, %12, %16, %21;\n\t"
        "madc.hi.cc.u32 %5, %13, %16, %22;\n\t"
        "madc.hi.cc.u32 %6, %14, %16, %23;\n\t"
        "madc.hi.u32    %7, %15, %16, %24;"
        : "=r"(n0), "=r"(n1), "=r"(n2), "=r"(n3), "=r"(n4), "=r"(n5), "=r"(n6), "=r"(n7)
        : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]),
          "r"(m), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7), "r"(t8));

    t0 = n0; t1 = n1; t2 = n2; t3 = n3;
    t4 = n4; t5 = n5; t6 = n6; t7 = n7;
  }

  // Branchless conditional subtraction: if (t >= p) t -= p
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7, borrow;
  asm("sub.cc.u32  %0, %9,  %17;\n\t"
      "subc.cc.u32 %1, %10, %18;\n\t"
      "subc.cc.u32 %2, %11, %19;\n\t"
      "subc.cc.u32 %3, %12, %20;\n\t"
      "subc.cc.u32 %4, %13, %21;\n\t"
      "subc.cc.u32 %5, %14, %22;\n\t"
      "subc.cc.u32 %6, %15, %23;\n\t"
      "subc.cc.u32 %7, %16, %24;\n\t"
      "subc.u32    %8, 0, 0;"
      : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3), "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7), "=r"(borrow)
      : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
        "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]));

  // borrow is 0xFFFFFFFF if t < p (keep t), 0 if t >= p (take u)
  a[0] = borrow ? t0 : u0;
  a[1] = borrow ? t1 : u1;
  a[2] = borrow ? t2 : u2;
  a[3] = borrow ? t3 : u3;
  a[4] = borrow ? t4 : u4;
  a[5] = borrow ? t5 : u5;
  a[6] = borrow ? t6 : u6;
  a[7] = borrow ? t7 : u7;
}

// Single MWC64 step via explicit mad.wide.u32 -> IMAD.WIDE.U32:
//   x_{k+1} = (uint64_t)(uint32_t)x * A + (uint64_t)(uint32_t)(x >> 32)
__device__ __forceinline__ void mwc64_step(uint32_t& lo, uint32_t& hi, uint32_t mult_a) {
  uint64_t next;
  uint64_t hi64 = (uint64_t)hi;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(next) : "r"(lo), "r"(mult_a), "l"(hi64));
  lo = (uint32_t)next;
  hi = (uint32_t)(next >> 32);
}

struct StreamBState {
  uint32_t st[8];
  uint32_t mul[8];
  uint32_t p[8];
  uint32_t n0_prime;
  uint32_t mwc_a;

  __device__ __forceinline__ void load(const T3Params& params, int lane) {
    const uint32_t* src = params.in_b + lane * 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = src[i];
#pragma unroll
    for (int i = 0; i < 8; ++i) mul[i] = src[8 + i];
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = params.p_limbs[i];
    n0_prime = params.n0_prime;
    mwc_a = params.mwc_a;
  }

  template <int B_KIND>
  __device__ __forceinline__ void step_once() {
    if constexpr (B_KIND == B_CIOS256) {
      cios256_mul(st, mul, p, n0_prime);
    } else if constexpr (B_KIND == B_IMAD8) {
      // 8-way independent 32-bit LCG: st[j] = st[j] * mul[j] + p[j] (mod 2^32), 4x unrolled = 32 back-to-back IMADs/iter.
      // Using mul[0..7] (loaded from in_b) and p[0..7] (from params) prevents constant folding and emits pure stall=1 IMAD.
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        asm("mad.lo.u32 %0, %0, %8,  %16;\n\t"
            "mad.lo.u32 %1, %1, %9,  %17;\n\t"
            "mad.lo.u32 %2, %2, %10, %18;\n\t"
            "mad.lo.u32 %3, %3, %11, %19;\n\t"
            "mad.lo.u32 %4, %4, %12, %20;\n\t"
            "mad.lo.u32 %5, %5, %13, %21;\n\t"
            "mad.lo.u32 %6, %6, %14, %22;\n\t"
            "mad.lo.u32 %7, %7, %15, %23;"
            : "+r"(st[0]), "+r"(st[1]), "+r"(st[2]), "+r"(st[3]),
              "+r"(st[4]), "+r"(st[5]), "+r"(st[6]), "+r"(st[7])
            : "r"(mul[0]), "r"(mul[1]), "r"(mul[2]), "r"(mul[3]),
              "r"(mul[4]), "r"(mul[5]), "r"(mul[6]), "r"(mul[7]),
              "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]),
              "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]));
      }
    } else if constexpr (B_KIND == B_WIDE2) {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        asm("{\n\t"
            ".reg .u64 t0, t1;\n\t"
            "mov.b64 t0, {%1, 0};\n\t"
            "mov.b64 t1, {%3, 0};\n\t"
            "mad.wide.u32 t0, %0, %4, t0;\n\t"
            "mad.wide.u32 t1, %2, %4, t1;\n\t"
            "mov.b64 {%0, %1}, t0;\n\t"
            "mov.b64 {%2, %3}, t1;\n\t"
            "}"
            : "+r"(st[0]), "+r"(st[1]), "+r"(st[2]), "+r"(st[3])
            : "r"(mwc_a));
      }
    } else {
      // B_LIGHT1: strictly serial 1-stream dependent IMAD.WIDE.U32 chain
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        mwc64_step(st[0], st[1], mwc_a);
      }
    }
  }

  template <int B_KIND>
  __device__ __forceinline__ void run(uint64_t iters) {
#pragma unroll 1
    for (uint64_t i = 0; i < iters; ++i) {
      step_once<B_KIND>();
    }
  }

  __device__ __forceinline__ void store(uint32_t* out_b, uint32_t block_idx, int warp_id, int lane) const {
    uint32_t* dst = out_b + ((((size_t)block_idx * kT3Warps + warp_id) * 32 + lane) * 8);
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = st[i];
  }
};

template <int A_KIND, int B_KIND>
__global__ void __launch_bounds__(kT3Threads, 1) t3_qmma_quadrant_kernel(T3Params params) {
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int mode = params.mode;

  bool run_a = false;
  bool run_b = false;
  bool interleave = false;

  switch (mode) {
    case MODE_SOLO_A:
      run_a = (warp_id == 0);
      break;
    case MODE_SOLO_B_W1:
      run_b = (warp_id == 1);
      break;
    case MODE_SOLO_B_W4:
      run_b = (warp_id == 4);
      break;
    case MODE_PAIR_DIFF_QUAD:
      run_a = (warp_id == 0);
      run_b = (warp_id == 1);
      break;
    case MODE_PAIR_SAME_QUAD:
      run_a = (warp_id == 0);
      run_b = (warp_id == 4);
      break;
    case MODE_SAME_WARP_SEQ:
      run_a = (warp_id == 0);
      run_b = (warp_id == 0);
      break;
    case MODE_SAME_WARP_INT:
      run_a = (warp_id == 0);
      run_b = (warp_id == 0);
      interleave = true;
      break;
    case MODE_PAIR_AA_DIFF_QUAD:
      run_a = (warp_id == 0 || warp_id == 1);
      break;
    case MODE_PAIR_AA_SAME_QUAD:
      run_a = (warp_id == 0 || warp_id == 4);
      break;
    default:
      break;
  }

  StreamAState sa;
  StreamBState sb;
  if (run_a) sa.load(params.in_a, lane, params.sfa, params.sfb);
  if (run_b) sb.load(params, lane);

  const uint32_t smid = read_smid();
  const uint32_t hw_warpid = read_hw_warpid();

  // Synchronize all 5 warps before starting per-warp clocks so active warps launch in lockstep.
  __syncthreads();
  __syncwarp();
  const uint64_t t0_clk = read_clock64();
  const uint64_t t0_ns = read_globaltimer();
  __syncwarp();

  if (run_a && !run_b) {
    sa.run<A_KIND>(params.iters_a);
  } else if (run_b && !run_a) {
    sb.run<B_KIND>(params.iters_b);
  } else if (run_a && run_b) {
    if (!interleave) {
      sa.run<A_KIND>(params.iters_a);
      sb.run<B_KIND>(params.iters_b);
    } else {
      const uint64_t common = params.iters_a < params.iters_b ? params.iters_a : params.iters_b;
#pragma unroll 1
      for (uint64_t i = 0; i < common; ++i) {
        sa.step_once<A_KIND>();
        sb.step_once<B_KIND>();
      }
      if (params.iters_a > common) sa.run<A_KIND>(params.iters_a - common);
      if (params.iters_b > common) sb.run<B_KIND>(params.iters_b - common);
    }
  }

  __syncwarp();
  const uint64_t t1_clk = read_clock64();
  const uint64_t t1_ns = read_globaltimer();
  __syncthreads();

  if (lane == 0) {
    WarpTiming& wt = params.timings[(size_t)blockIdx.x * kT3Warps + warp_id];
    wt.t0_clk = t0_clk;
    wt.t1_clk = t1_clk;
    wt.t0_ns = t0_ns;
    wt.t1_ns = t1_ns;
    wt.smid = smid;
    wt.hw_warpid = hw_warpid;
    wt.logical_warp = (uint32_t)warp_id;
    wt.role_mask = (run_a ? 1u : 0u) | (run_b ? 2u : 0u);
    wt.block_idx = blockIdx.x;
    wt.pad = 0u;
  }

  if (run_a) sa.store(params.out_a, blockIdx.x, warp_id, lane);
  if (run_b) sb.store(params.out_b, blockIdx.x, warp_id, lane);
}

// ---------------------------------------------------------------------------
// Host C ABI for run_t3.py (compiled CPU-only; never called without a GPU)
// ---------------------------------------------------------------------------
namespace {

thread_local char g_last_err[512] = "";

int fail_cuda(const char* where, cudaError_t err) {
  std::snprintf(g_last_err, sizeof(g_last_err), "%s: %s (%d)", where, cudaGetErrorString(err), (int)err);
  return (int)err;
}

int fail_msg(const char* msg) {
  std::snprintf(g_last_err, sizeof(g_last_err), "%s", msg);
  return -1;
}

using KernelFn = void (*)(T3Params);

KernelFn select_kernel(int a_kind, int b_kind) {
  if (a_kind == A_QMMA_E4M3) {
    switch (b_kind) {
      case B_CIOS256: return t3_qmma_quadrant_kernel<A_QMMA_E4M3, B_CIOS256>;
      case B_IMAD8:   return t3_qmma_quadrant_kernel<A_QMMA_E4M3, B_IMAD8>;
      case B_WIDE2:   return t3_qmma_quadrant_kernel<A_QMMA_E4M3, B_WIDE2>;
      case B_LIGHT1:  return t3_qmma_quadrant_kernel<A_QMMA_E4M3, B_LIGHT1>;
      default:        return nullptr;
    }
  } else if (a_kind == A_QMMA_SF_E4M3_E2M1) {
    switch (b_kind) {
      case B_CIOS256: return t3_qmma_quadrant_kernel<A_QMMA_SF_E4M3_E2M1, B_CIOS256>;
      case B_IMAD8:   return t3_qmma_quadrant_kernel<A_QMMA_SF_E4M3_E2M1, B_IMAD8>;
      case B_WIDE2:   return t3_qmma_quadrant_kernel<A_QMMA_SF_E4M3_E2M1, B_WIDE2>;
      case B_LIGHT1:  return t3_qmma_quadrant_kernel<A_QMMA_SF_E4M3_E2M1, B_LIGHT1>;
      default:        return nullptr;
    }
  }
  return nullptr;
}

struct T3Context {
  int max_grid = 0;
  int max_smem_optin = 0;
  uint32_t* d_in_a = nullptr;
  uint32_t* d_in_b = nullptr;
  uint32_t* d_out_a = nullptr;
  uint32_t* d_out_b = nullptr;
  WarpTiming* d_timings = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
};

}  // namespace

extern "C" {

const char* t3_last_error() { return g_last_err; }

int t3_get_device_info(int device, int* out_num_sms, int* out_cc_major, int* out_cc_minor,
                       int* out_clock_khz, int* out_max_smem_optin, char* out_name, int name_cap) {
  cudaError_t err = cudaSetDevice(device);
  if (err != cudaSuccess) return fail_cuda("cudaSetDevice", err);
  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, device);
  if (err != cudaSuccess) return fail_cuda("cudaGetDeviceProperties", err);
  int clock_khz = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device);
  int max_optin = 0;
  cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (out_num_sms) *out_num_sms = prop.multiProcessorCount;
  if (out_cc_major) *out_cc_major = prop.major;
  if (out_cc_minor) *out_cc_minor = prop.minor;
  if (out_clock_khz) *out_clock_khz = clock_khz;
  if (out_max_smem_optin) *out_max_smem_optin = max_optin;
  if (out_name && name_cap > 0) {
    std::snprintf(out_name, (size_t)name_cap, "%s", prop.name);
  }
  return 0;
}

int t3_get_kernel_attrs(int a_kind, int b_kind, int* out_num_regs, int* out_local_bytes, int* out_shared_bytes) {
  KernelFn fn = select_kernel(a_kind, b_kind);
  if (!fn) return fail_msg("invalid (a_kind, b_kind)");
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn));
  if (err != cudaSuccess) return fail_cuda("cudaFuncGetAttributes", err);
  if (out_num_regs) *out_num_regs = attr.numRegs;
  if (out_local_bytes) *out_local_bytes = (int)attr.localSizeBytes;
  if (out_shared_bytes) *out_shared_bytes = (int)attr.sharedSizeBytes;
  return 0;
}

void* t3_ctx_create(int device, int max_grid) {
  if (max_grid <= 0) {
    fail_msg("max_grid must be > 0");
    return nullptr;
  }
  cudaError_t err = cudaSetDevice(device);
  if (err != cudaSuccess) {
    fail_cuda("cudaSetDevice", err);
    return nullptr;
  }
  auto* ctx = new T3Context();
  ctx->max_grid = max_grid;
  cudaDeviceGetAttribute(&ctx->max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);

  const size_t sz_in_a = 32ull * 32ull * sizeof(uint32_t);
  const size_t sz_in_b = 32ull * 16ull * sizeof(uint32_t);
  const size_t sz_out_a = (size_t)max_grid * kT3Warps * 32ull * 16ull * sizeof(uint32_t);
  const size_t sz_out_b = (size_t)max_grid * kT3Warps * 32ull * 8ull * sizeof(uint32_t);
  const size_t sz_timings = (size_t)max_grid * kT3Warps * sizeof(WarpTiming);

  if ((err = cudaMalloc(&ctx->d_in_a, sz_in_a)) != cudaSuccess ||
      (err = cudaMalloc(&ctx->d_in_b, sz_in_b)) != cudaSuccess ||
      (err = cudaMalloc(&ctx->d_out_a, sz_out_a)) != cudaSuccess ||
      (err = cudaMalloc(&ctx->d_out_b, sz_out_b)) != cudaSuccess ||
      (err = cudaMalloc(&ctx->d_timings, sz_timings)) != cudaSuccess ||
      (err = cudaEventCreate(&ctx->ev_start)) != cudaSuccess ||
      (err = cudaEventCreate(&ctx->ev_stop)) != cudaSuccess) {
    fail_cuda("t3_ctx_create alloc", err);
    if (ctx->d_in_a) cudaFree(ctx->d_in_a);
    if (ctx->d_in_b) cudaFree(ctx->d_in_b);
    if (ctx->d_out_a) cudaFree(ctx->d_out_a);
    if (ctx->d_out_b) cudaFree(ctx->d_out_b);
    if (ctx->d_timings) cudaFree(ctx->d_timings);
    if (ctx->ev_start) cudaEventDestroy(ctx->ev_start);
    if (ctx->ev_stop) cudaEventDestroy(ctx->ev_stop);
    delete ctx;
    return nullptr;
  }
  return ctx;
}

void t3_ctx_destroy(void* vctx) {
  auto* ctx = static_cast<T3Context*>(vctx);
  if (!ctx) return;
  if (ctx->d_in_a) cudaFree(ctx->d_in_a);
  if (ctx->d_in_b) cudaFree(ctx->d_in_b);
  if (ctx->d_out_a) cudaFree(ctx->d_out_a);
  if (ctx->d_out_b) cudaFree(ctx->d_out_b);
  if (ctx->d_timings) cudaFree(ctx->d_timings);
  if (ctx->ev_start) cudaEventDestroy(ctx->ev_start);
  if (ctx->ev_stop) cudaEventDestroy(ctx->ev_stop);
  delete ctx;
}

int t3_ctx_upload_inputs(void* vctx, const uint32_t* h_in_a, const uint32_t* h_in_b) {
  auto* ctx = static_cast<T3Context*>(vctx);
  if (!ctx) return fail_msg("null ctx");
  cudaError_t err;
  if ((err = cudaMemcpy(ctx->d_in_a, h_in_a, 32ull * 32ull * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess)
    return fail_cuda("cudaMemcpy in_a", err);
  if ((err = cudaMemcpy(ctx->d_in_b, h_in_b, 32ull * 16ull * sizeof(uint32_t), cudaMemcpyHostToDevice)) != cudaSuccess)
    return fail_cuda("cudaMemcpy in_b", err);
  return 0;
}

int t3_ctx_run(void* vctx, int a_kind, int b_kind, int mode, int grid_dim,
               uint64_t iters_a, uint64_t iters_b,
               const uint32_t* h_p_limbs, uint32_t n0_prime, uint32_t mwc_a,
               uint32_t sfa, uint32_t sfb, int force_one_cta_per_sm,
               uint32_t* h_out_a, uint32_t* h_out_b, WarpTiming* h_timings,
               float* out_cuda_event_ms) {
  auto* ctx = static_cast<T3Context*>(vctx);
  if (!ctx) return fail_msg("null ctx");
  if (grid_dim <= 0 || grid_dim > ctx->max_grid) return fail_msg("grid_dim out of range");

  KernelFn fn = select_kernel(a_kind, b_kind);
  if (!fn) return fail_msg("invalid (a_kind, b_kind)");

  const size_t sz_out_a = (size_t)grid_dim * kT3Warps * 32ull * 16ull * sizeof(uint32_t);
  const size_t sz_out_b = (size_t)grid_dim * kT3Warps * 32ull * 8ull * sizeof(uint32_t);
  const size_t sz_timings = (size_t)grid_dim * kT3Warps * sizeof(WarpTiming);

  cudaError_t err;
  if ((err = cudaMemset(ctx->d_out_a, 0xAA, sz_out_a)) != cudaSuccess) return fail_cuda("cudaMemset out_a", err);
  if ((err = cudaMemset(ctx->d_out_b, 0x55, sz_out_b)) != cudaSuccess) return fail_cuda("cudaMemset out_b", err);
  if ((err = cudaMemset(ctx->d_timings, 0, sz_timings)) != cudaSuccess) return fail_cuda("cudaMemset timings", err);

  size_t dyn_smem = 0;
  if (force_one_cta_per_sm && grid_dim > 1 && ctx->max_smem_optin >= 65536) {
    // Request >50% of SM120's 100 KB SMEM so at most 1 CTA can reside per SM.
    dyn_smem = 65536;
    err = cudaFuncSetAttribute(reinterpret_cast<const void*>(fn),
                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_smem);
    if (err != cudaSuccess) return fail_cuda("cudaFuncSetAttribute MaxDynamicSharedMemorySize", err);
  }

  T3Params params{};
  params.in_a = ctx->d_in_a;
  params.in_b = ctx->d_in_b;
  params.out_a = ctx->d_out_a;
  params.out_b = ctx->d_out_b;
  params.timings = ctx->d_timings;
  params.iters_a = iters_a;
  params.iters_b = iters_b;
  for (int i = 0; i < 8; ++i) params.p_limbs[i] = h_p_limbs[i];
  params.n0_prime = n0_prime;
  params.mwc_a = mwc_a;
  params.sfa = sfa;
  params.sfb = sfb;
  params.mode = mode;

  void* kargs[] = {&params};
  if ((err = cudaEventRecord(ctx->ev_start, 0)) != cudaSuccess) return fail_cuda("cudaEventRecord start", err);
  err = cudaLaunchKernel(reinterpret_cast<const void*>(fn), dim3((unsigned)grid_dim), dim3((unsigned)kT3Threads),
                         kargs, dyn_smem, 0);
  if (err != cudaSuccess) return fail_cuda("cudaLaunchKernel", err);
  if ((err = cudaEventRecord(ctx->ev_stop, 0)) != cudaSuccess) return fail_cuda("cudaEventRecord stop", err);
  if ((err = cudaEventSynchronize(ctx->ev_stop)) != cudaSuccess) return fail_cuda("cudaEventSynchronize", err);

  float ms = 0.f;
  if ((err = cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop)) != cudaSuccess)
    return fail_cuda("cudaEventElapsedTime", err);
  if (out_cuda_event_ms) *out_cuda_event_ms = ms;

  if ((err = cudaMemcpy(h_out_a, ctx->d_out_a, sz_out_a, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return fail_cuda("cudaMemcpy out_a", err);
  if ((err = cudaMemcpy(h_out_b, ctx->d_out_b, sz_out_b, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return fail_cuda("cudaMemcpy out_b", err);
  if ((err = cudaMemcpy(h_timings, ctx->d_timings, sz_timings, cudaMemcpyDeviceToHost)) != cudaSuccess)
    return fail_cuda("cudaMemcpy timings", err);
  return 0;
}

}  // extern "C"
