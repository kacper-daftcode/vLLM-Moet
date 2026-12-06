// cpu_moe_k31.cpp — the CPU expert kernel of tools/dsv41_5090/cpu_moe/cpu_moe_b12x.cpp in the geometry of
// Kimi-K3.1-Pro's routed experts: latent size 3584, intermediate 3072 split over the TP ranks (MOE_INTER_R = 384 at
// TP8, the default; 768 at TP4), MXFP4 weights (e2m1 + ue8m0 per 32) x MXFP8 activations (e4m3 + ue8m0 per 32), the
// SiTU activation (beta * tanh(gate / beta) * sigmoid(gate) times linear_beta * tanh(up / linear_beta)) from two
// tables over the bf16 patterns of gate and up. The block arithmetic (FC1's zero-C block sums, FC2's
// accumulate-in-C chain, the MXFP8 requantization of the intermediate) is the DeepSeek-V4.1 kernel's, unchanged:
// the sm_120 block-scaled MMA's rules as b12x's W4A8 kernels use them. What is NOT established here: that b12x's
// SiTU path computes the activation as `bf16(up_table[u] * gate_table[g])` - the two tables and that product are
// this file's model until they are probed on the GPU (the role of qmma_probe --tables for DeepSeek-V4.1).
// Differences from cpu_moe_b12x.cpp: the geometry constants (macros), the activation (act_group, ref_act, the second
// table of moe_b12x_init_tables). The C API keeps its names.
//
// What the GPU computes (b12x's kernels; verified for DeepSeek-V4.1 by tools/dsv41_sm120/b12x_moe_fused and by
// qmma_probe.cu):
//   FC1   per K32 block: the block-scaled QMMA with a zero C = the exact 32-product sum TRUNCATED to fp32 (RZ);
//         the blocks are added to an fp32 accumulator with fadd.rn in K order; gate | up = bf16_rn(vs * acc),
//         vs = alpha1[e] * input_scale (1 * 1 for the MXFP4 checkpoint).
//   act   (this file's model of SiTU, see above) y = bf16_rn(up_table[u] * gate_table[g]) with an IEEE multiply, a
//         bf16 boundary, amax over 32 columns, sc = amax * fl(1/448) rounded UP to a power of two (ue8m0 byte),
//         inv = ex2.approx(127 - byte) from a 256-entry table, e4m3 = cvt.rn.satfinite(inv * y).
//   FC2   accumulate-in-C QMMA over the K32 blocks of a row: the addends (C and the 32 products) are aligned to
//         e_ref = max(exp(C), max_k(field exponent of product k)) [field exponents: e4m3 max(E,1)-7, e2m1 max(E,1)-1,
//         plus the two ue8m0 scales], each truncated toward zero to 26 bits below e_ref, summed exactly, and the sum
//         truncated to fp32; route_output = bf16_rn((alpha2 * down_scale * w_pair) * acc).
// Products are exact integers here: e4m3 codes in units of 2^-9 (|.| <= 245,760), e2m1 codes in units of 2^-1
// (|.| <= 12); a block's 32 products sum to < 2^27, so the block sum is an exact int32 and the per-block truncation
// rules are applied to integers. The 16-bit VNNI dot (vpdpwssd) takes the activation units split into 9-bit
// halves (x = hi * 512 + lo), the weights as int16 units.
//
// Expert slice record = the checkpoint's own layout for one TP rank (2,193,408 B at TP8, 4,386,816 B at TP4; see
// k31_mxfp4.py), with I = MOE_INTER_R:
//   w1 nibbles [I][1792] (low nibble = even k), w1 scales [I][112], w3 nibbles, w3 scales,
//   w2 nibbles [3584][I / 2], w2 scales [3584][I / 32].
// Threading as in cpu_moe_mxfp4.cpp: a pool pinned to one CCD, every expert computed cooperatively (rows striped over
// the workers, barriers between FC1, the activation and FC2).

#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <cerrno>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

#ifndef MOE_K1
#define MOE_K1 3584           // the routed experts' input / output size (K3.1's latent MoE dimension)
#endif
#ifndef MOE_INTER_R
#define MOE_INTER_R 384       // intermediate rows per TP rank: 3072 / 8 (TP4: 768)
#endif
constexpr int K1 = MOE_K1;
constexpr int INTER_R = MOE_INTER_R;
constexpr int N13 = 2 * INTER_R;
constexpr int K2 = INTER_R;
constexpr int N2 = K1;
constexpr int B1 = K1 / 32;   // blocks per FC1 row (112)
constexpr int B2 = K2 / 32;   // blocks per FC2 row (12 at TP8, 24 at TP4)
static_assert(K1 % 512 == 0, "FC1 walks a row in groups of 16 K32 blocks");
static_assert(INTER_R % 32 == 0, "the intermediate is requantized in groups of 32");
constexpr int64_t OFF_W1N = 0;
constexpr int64_t OFF_W1S = OFF_W1N + (int64_t)INTER_R * (K1 / 2);
constexpr int64_t OFF_W3N = OFF_W1S + (int64_t)INTER_R * B1;
constexpr int64_t OFF_W3S = OFF_W3N + (int64_t)INTER_R * (K1 / 2);
constexpr int64_t OFF_W2N = OFF_W3S + (int64_t)INTER_R * B1;
constexpr int64_t OFF_W2S = OFF_W2N + (int64_t)N2 * (K2 / 2);
constexpr int64_t RECORD_BYTES = OFF_W2S + (int64_t)N2 * B2;  // 2,193,408 at TP8, 4,386,816 at TP4
constexpr float FP8_MAX = 448.0f;
constexpr int MAX_M = 64;
constexpr int MAX_THREADS = 64;
constexpr int WINDOW = 26;  // bits kept below e_ref by the accumulate-in-C MMA

// ------------------------------------------------------------------------------------------------------------
// scalar numerics
// ------------------------------------------------------------------------------------------------------------
static inline uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline float bf16_to_f32(uint16_t b) { return bits_f32((uint32_t)b << 16); }

static inline uint16_t bf16_rne(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7F800000u) == 0x7F800000u) return (uint16_t)((u >> 16) | (((u & 0x7FFFFFu) != 0) ? 0x40u : 0u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

// cvt.rn.satfinite.e4m3x2.f32 for finite x
static inline uint8_t f32_to_e4m3_rne(float x) {
    uint32_t u = f32_bits(x);
    uint8_t sign = (u >> 31) ? 0x80 : 0;
    float a = fabsf(x);
    if (a == 0.0f) return sign;
    if (a >= FP8_MAX) {
        // values in [448, 464) round to 448; everything above saturates to 448 (satfinite)
        return sign | 0x7E;
    }
    if (a < 0.015625f) {  // below 2^-6: subnormal, value = m * 2^-9
        float m = nearbyintf(ldexpf(a, 9));
        if (m >= 8.0f) return sign | 0x08;
        return sign | (uint8_t)m;
    }
    int E;
    (void)frexpf(a, &E);
    int e = E - 1;
    float mant = nearbyintf((ldexpf(a, -e) - 1.0f) * 8.0f);
    if (mant >= 8.0f) { mant = 0.0f; e += 1; }
    if (e > 8 || (e == 8 && mant > 6.0f)) return sign | 0x7E;
    return sign | (uint8_t)((e + 7) << 3) | (uint8_t)mant;
}

// b12x's pow2_ceil_ue8m0 on sc = amax * fl(1/448): the ue8m0 byte
static inline uint32_t pow2_ceil_byte(float sc) {
    uint32_t bits = f32_bits(sc);
    if (bits & 0x007FFFFFu) bits = (bits + 0x00800000u) & 0x7F800000u;
    return (bits >> 23) & 0xFFu;
}

static inline int f32_exp(float a) {  // floor(log2 |a|) for normal a; INT_MIN for zero (denormals: as normal-ish)
    uint32_t u = f32_bits(a) & 0x7FFFFFFFu;
    if (u == 0) return INT_MIN;
    int e = (int)(u >> 23);
    if (e == 0) {  // denormal: position of the leading mantissa bit
        int lz = __builtin_clz(u) - 9;
        return -127 - lz;
    }
    return e - 127;
}

// drop the bits of a (toward zero) with weight < 2^e_cut
static inline float trunc_below(float a, int e_cut) {
    if (a == 0.0f) return a;
    int ea = f32_exp(a);
    int s = e_cut - (ea - 23);  // number of low mantissa bits to clear
    if (s <= 0) return a;
    if (s >= 24) return 0.0f;
    uint32_t u = f32_bits(a);
    u = (u >> s) << s;
    return bits_f32(u);
}

// RZ of an integer to fp32
static inline float rz_i64_to_f32(int64_t v) {
    bool neg = v < 0;
    uint64_t u = neg ? (uint64_t)(-v) : (uint64_t)v;
    if (u == 0) return 0.0f;
    int top = 63 - __builtin_clzll(u);
    int shift = top - 23;
    float f;
    if (shift <= 0) f = (float)u;
    else f = ldexpf((float)(u >> shift), shift);
    return neg ? -f : f;
}

static inline float ldexp_exact(float f, int e) {  // f * 2^e for normal results
    if (f == 0.0f) return f;
    uint32_t u = f32_bits(f);
    return bits_f32(u + ((uint32_t)e << 23));
}

static const float INV_FP8_MAX = bits_f32(0x3B124925u);  // fl(1/448), the constant b12x's kernels multiply by

// ------------------------------------------------------------------------------------------------------------
// tables
// ------------------------------------------------------------------------------------------------------------
alignas(64) static int32_t g_e4m3_units[256];     // value / 2^-9 (0x80 -> 0)
alignas(64) static int32_t g_e4m3_fexp[256];      // field exponent max(E,1)-7; zero codes -> -1000
alignas(64) static uint16_t g_e4m3_bf16[256];     // bf16 bits of the value (-0 -> +0)
alignas(64) static int16_t g_e2m1_units16[32];    // vpermw table: code -> value / 2^-1 (codes 8.. negative)
alignas(64) static int32_t g_e2m1_fexp[16];       // field exponent max(E,1)-1; zero codes -> -1000
alignas(64) static float g_act_m[65536];          // SiTU's gate factor for every bf16 g: beta * tanh(g / beta) * sigmoid(g)
alignas(64) static float g_act_u[65536];          // SiTU's up factor for every bf16 u: linear_beta * tanh(u / linear_beta)
alignas(64) static float g_inv[256];              // ex2.approx(127 - byte), 0 for byte 0
alignas(64) static float g_pow2[256];             // 2^(byte - 127) for fast bf16 path (0 for byte 255)
alignas(64) static uint8_t g_e2m1_bf16_lo[32];    // vpshufb low byte of bf16 e2m1 value (replicated in both 128b lanes)
alignas(64) static uint8_t g_e2m1_bf16_hi[32];    // vpshufb high byte of bf16 e2m1 value (replicated in both 128b lanes)
static std::atomic<int> g_tables_state{0};        // 0 none, 1 static, 2 static + gpu tables

static void init_static_tables() {
    for (int c = 0; c < 256; ++c) {
        int s = c >> 7, E = (c >> 3) & 15, M = c & 7;
        int64_t units = E == 0 ? M : (int64_t)(8 + M) << (E - 1);
        g_e4m3_units[c] = (int32_t)(s ? -units : units);
        g_e4m3_fexp[c] = (E == 0 && M == 0) ? -1000 : ((E == 0 ? 1 : E) - 7);
        float v = ldexpf((float)units, -9);
        if (s) v = -v;
        uint16_t b = bf16_rne(v);
        if (E == 0 && M == 0) b = 0;
        g_e4m3_bf16[c] = b;
        g_pow2[c] = (c == 255) ? 0.0f : ldexpf(1.0f, c - 127);
    }
    for (int c = 0; c < 16; ++c) {
        int s = c >> 3, E = (c >> 1) & 3, M = c & 1;
        int units = E == 0 ? M : (2 + M) << (E - 1);
        g_e2m1_units16[c] = (int16_t)(s ? -units : units);
        g_e2m1_units16[16 + c] = g_e2m1_units16[c];
        g_e2m1_fexp[c] = (E == 0 && M == 0) ? -1000 : ((E == 0 ? 1 : E) - 1);
        float v = (float)units * 0.5f;
        if (s) v = -v;
        uint16_t b = (E == 0 && M == 0) ? 0 : bf16_rne(v);
        g_e2m1_bf16_lo[c] = g_e2m1_bf16_lo[16 + c] = (uint8_t)(b & 0xFFu);
        g_e2m1_bf16_hi[c] = g_e2m1_bf16_hi[16 + c] = (uint8_t)(b >> 8);
    }
}

// ------------------------------------------------------------------------------------------------------------
// per-token prepared activations
// ------------------------------------------------------------------------------------------------------------
// FC1 operand: x units split into 9-bit halves as int16 lanes in natural k order, plus the per-block scale byte;
// plus bf16[] in vpshufb-matched permuted order with sa folded in (used when MOE_B12X_FAST_BF16=1).
struct XPrep {
    int16_t hi[K1];
    int16_t lo[K1];
    alignas(64) uint16_t bf16[K1];
    uint8_t sa[B1];
};
// FC2 operand (after the activation): the INTER_R intermediate codes as int32 units (FC2 needs the individual products
// for the truncation), their field exponents (for the exact alignment max when acc is small), per block the scale
// byte and the max field exponent of the nonzero codes (the alignment bound)
struct YPrep {
    int32_t x32[K2];
    int16_t hi[K2];     // the units split as FC1's operand (9-bit halves): the VNNI dot when no product is truncated
    int16_t lo[K2];
    int16_t fexp[K2];   // field exponent per k (-1000 for zero codes)
    alignas(64) uint16_t bf16[K2];
    uint8_t sa[B2];
    int8_t ea_max[B2];
};

static inline void split_units(int32_t u, int16_t& hi, int16_t& lo) {
    // u in [-245760, 245760]: u = hi * 512 + lo with lo in [0, 511] (hi carries the sign)
    int32_t h = u >> 9;  // arithmetic: floor
    int32_t l = u - (h << 9);
    hi = (int16_t)h;
    lo = (int16_t)l;
}

static int g_fast_bf16 = 0;
static int g_scale_bcast = 1;     // 1 = 4x masked vbroadcastss from g_pow2 (default: faster, 0 FP1/2 shuffle pressure), 0 = ALU
static int g_fc1_2row = 0;        // 0 = auto optimal NR (4 for m<=2, 2 for m=3..6, 1 for m>=7), 1 = force 2-row
static int g_local_act_max = 1;   // <= this m uses thread-local L1d act when unfused; 0 = always barrier
static int g_pf_mode = 1;         // 0 = rec_next only, 1 = e==0 intra T0 + rec_next T1, 2 = FC1(e)->FC2(e) & FC2(e)->FC1(e+1)
static int g_fuse_w13 = 1;        // 1 = fuse w1+w3 rows + inline SiTU activation (eliminates proj round-trip + barrier 2!)
static int g_use_vpermw = 0;      // reserved

static void prepare_x(const uint8_t* aq, const uint8_t* as, XPrep& X) {
    for (int k = 0; k < K1; ++k) split_units(g_e4m3_units[aq[k]], X.hi[k], X.lo[k]);
    memcpy(X.sa, as, B1);
}

// ------------------------------------------------------------------------------------------------------------
// the block kernels
// ------------------------------------------------------------------------------------------------------------
struct Consts {
    __m512i dup_idx;      // word i of the 16 decoded bytes -> lanes 2i, 2i+1
    __m512i lut_units;    // vpermw: nibble -> int16 units
    __m512i lut_fexp;     // vpermw: nibble -> int16 field exponent (-1000 for the zero codes)
    __m512i nib_mask;     // 0x000F per word
    __m128i mask0f_128;   // 0x0F per byte (fast bf16 vpshufb decode)
    __m256i mask0f_256;   // 0x0F per byte (512-bit dual-block decode)
    __m512i mask0f_512;   // 0x0F per byte (512-bit 4-block decode)
    __m256i lut_bf16_lo;  // 16-byte E2M1 BF16 low bytes (x2 lanes)
    __m256i lut_bf16_hi;  // 16-byte E2M1 BF16 high bytes (x2 lanes)
    __m512i lut_bf16_lo512; // 16-byte E2M1 BF16 low bytes (x4 lanes)
    __m512i lut_bf16_hi512; // 16-byte E2M1 BF16 high bytes (x4 lanes)
    __m512i lut_bf16_u16; // 16-entry E2M1 BF16 uint16 table (x2) for vpermw A/B
    __m512i rep4_idx;     // {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3} for 4-block scale broadcast
    __m512i c255_i32;     // 255 per int32 lane
    __m512i c0_f32bits;   // 0x00400000 (2^-127) per int32 lane
    // AVX-512 prepare_x E4M3->BF16 constants
    __m512i e4m3_sub_bf16;// 16-entry BF16 subnormal table indexed by (sign<<3)|M
    __m512i prep_eo_idx;  // permute 32 words -> [e0..e7, e8..e15, o0..o7, o8..o15]
    __m512i c80_i16, c7f_i16, c78_i16, c07_i16, c3c00_i16;
};

static Consts make_consts() {
    Consts C;
    alignas(64) int16_t idx[32], fx[32], eo[32], sub_bf[32], lut16[32];
    for (int i = 0; i < 32; ++i) {
        idx[i] = (int16_t)(i >> 1);
        fx[i] = (int16_t)g_e2m1_fexp[i & 15];
        const int c = i & 15;
        lut16[i] = (int16_t)((uint16_t)g_e2m1_bf16_lo[c] | ((uint16_t)g_e2m1_bf16_hi[c] << 8));
    }
    for (int i = 0; i < 8; ++i) {
        eo[0 + i]  = (int16_t)(2 * i);
        eo[8 + i]  = (int16_t)(16 + 2 * i);
        eo[16 + i] = (int16_t)(2 * i + 1);
        eo[24 + i] = (int16_t)(16 + 2 * i + 1);
    }
    for (int i = 0; i < 16; ++i) {
        const int s = (i >> 3) & 1;
        const int m = i & 7;
        const int code = (s << 7) | m;
        sub_bf[i] = sub_bf[16 + i] = (int16_t)g_e4m3_bf16[code];
    }
    alignas(64) int32_t rep4[16];
    for (int i = 0; i < 16; ++i) rep4[i] = i >> 2;
    C.dup_idx = _mm512_load_si512(idx);
    C.lut_units = _mm512_load_si512(g_e2m1_units16);
    C.lut_fexp = _mm512_load_si512(fx);
    C.nib_mask = _mm512_set1_epi16(0x000F);
    C.mask0f_128 = _mm_set1_epi8(0x0F);
    C.mask0f_256 = _mm256_set1_epi8(0x0F);
    C.mask0f_512 = _mm512_set1_epi8(0x0F);
    C.lut_bf16_lo = _mm256_load_si256((const __m256i*)g_e2m1_bf16_lo);
    C.lut_bf16_hi = _mm256_load_si256((const __m256i*)g_e2m1_bf16_hi);
    C.lut_bf16_lo512 = _mm512_broadcast_i64x4(C.lut_bf16_lo);
    C.lut_bf16_hi512 = _mm512_broadcast_i64x4(C.lut_bf16_hi);
    C.lut_bf16_u16 = _mm512_load_si512(lut16);
    C.rep4_idx = _mm512_load_si512(rep4);
    C.c255_i32 = _mm512_set1_epi32(255);
    C.c0_f32bits = _mm512_set1_epi32(0x00400000);
    C.e4m3_sub_bf16 = _mm512_load_si512(sub_bf);
    C.prep_eo_idx = _mm512_load_si512(eo);
    C.c80_i16 = _mm512_set1_epi16(0x0080);
    C.c7f_i16 = _mm512_set1_epi16(0x007F);
    C.c78_i16 = _mm512_set1_epi16(0x0078);
    C.c07_i16 = _mm512_set1_epi16(0x0007);
    C.c3c00_i16 = _mm512_set1_epi16(0x3C00);
    return C;
}

// Pure AVX-512 bit-exact E4M3 -> BF16*sa for 4 K32 blocks (128 elements) packed into 4-block layout:
//   dst[0..31]  = even 0..14  across blocks 0..3 (8 bf16 per 128b lane q=0..3)
//   dst[32..63] = even 16..30 across blocks 0..3
//   dst[64..95] = odd  1..15  across blocks 0..3
//   dst[96..127]= odd  17..31 across blocks 0..3
static inline void prepare_x_4blk_bf16(const uint8_t* aq4, const uint8_t* as4, uint16_t* dst, const Consts& C) {
    for (int q = 0; q < 4; ++q) {
        const __m512i w = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(aq4 + q * 32)));
        const __m512i sgn = _mm512_slli_epi16(_mm512_and_si512(w, C.c80_i16), 8);
        const __m512i mag = _mm512_and_si512(w, C.c7f_i16);
        const __m512i norm = _mm512_or_si512(sgn, _mm512_add_epi16(_mm512_slli_epi16(mag, 4), C.c3c00_i16));
        const __mmask32 is_sub = _mm512_testn_epi16_mask(w, C.c78_i16);
        const __m512i sub_idx = _mm512_or_si512(_mm512_srli_epi16(_mm512_and_si512(w, C.c80_i16), 4),
                                                _mm512_and_si512(w, C.c07_i16));
        const __m512i sub_val = _mm512_permutexvar_epi16(sub_idx, C.e4m3_sub_bf16);
        const __m512i bf = _mm512_mask_mov_epi16(norm, is_sub, sub_val);
        const __m512 sa_v = _mm512_set1_ps(g_pow2[as4[q]]);
        const __m512 f_lo = _mm512_mul_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(bf)), 16)), sa_v);
        const __m512 f_hi = _mm512_mul_ps(
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(bf, 1)), 16)), sa_v);
        const __m512i scaled = (__m512i)_mm512_cvtne2ps_pbh(f_hi, f_lo);
        const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, scaled);
        _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));
        _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));
        _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));
        _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));
    }
}

// 4-block ue8m0 scale vector: lanes [0..3]=s0, [4..7]=s1, [8..11]=s2, [12..15]=s3
static inline __m512 load_scale4_alu(const uint8_t* p, const Consts& C) {
    uint32_t raw;
    memcpy(&raw, p, 4);
    const __m128i b4 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128((int)raw));
    const __m512i s = _mm512_permutexvar_epi32(C.rep4_idx, _mm512_castsi128_si512(b4));
    const __mmask16 nz255 = _mm512_cmpneq_epi32_mask(s, C.c255_i32);
    __m512i bits = _mm512_maskz_slli_epi32(nz255, s, 23);
    const __mmask16 is0 = _mm512_cmpeq_epi32_mask(s, _mm512_setzero_si512());
    bits = _mm512_mask_mov_epi32(bits, is0, C.c0_f32bits);
    return _mm512_castsi512_ps(bits);
}

static inline __m512 load_scale4_bcast(const uint8_t* p) {
    __m512 v = _mm512_set1_ps(g_pow2[p[0]]);
    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0x00F0u, _mm_load_ss(&g_pow2[p[1]]));
    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0x0F00u, _mm_load_ss(&g_pow2[p[2]]));
    v = _mm512_mask_broadcastss_ps(v, (__mmask16)0xF000u, _mm_load_ss(&g_pow2[p[3]]));
    return v;
}

// Decode half (32 B = 64 nibbles of either even or odd positions across 4 blocks) -> (w_lo, w_hi) with ZERO vshufi32x4
static inline void decode_half_4blk_bf16(__m512i nib512, const Consts& C, __m512bh& w_lo, __m512bh& w_hi) {
    const __m512i blo = _mm512_shuffle_epi8(C.lut_bf16_lo512, nib512);
    const __m512i bhi = _mm512_shuffle_epi8(C.lut_bf16_hi512, nib512);
    w_lo = (__m512bh)_mm512_unpacklo_epi8(blo, bhi);
    w_hi = (__m512bh)_mm512_unpackhi_epi8(blo, bhi);
}

// Fast Zen4 512-bit dual-block E2M1->BF16 decode (kept for reference / vpermw fallback)
static inline void decode_2blocks_bf16(const uint8_t* p, const Consts& C, __m512bh& w0, __m512bh& w1) {
    const __m256i raw = _mm256_loadu_si256((const __m256i*)p);
    const __m256i lo = _mm256_and_si256(raw, C.mask0f_256);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), C.mask0f_256);
    const __m512i idx = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i blo = _mm512_shuffle_epi8(C.lut_bf16_lo512, idx);
    const __m512i bhi = _mm512_shuffle_epi8(C.lut_bf16_hi512, idx);
    const __m512i unp_lo = _mm512_unpacklo_epi8(blo, bhi);
    const __m512i unp_hi = _mm512_unpackhi_epi8(blo, bhi);
    w0 = (__m512bh)_mm512_shuffle_i32x4(unp_lo, unp_hi, 0x88);
    w1 = (__m512bh)_mm512_shuffle_i32x4(unp_lo, unp_hi, 0xDD);
}

static inline float hsum512_ps(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

// Horizontal sum of 4 __m512 vectors -> 4 floats in __m128 (compact 4-row epilogue)
static inline __m128 reduce4_ps(__m512 v0, __m512 v1, __m512 v2, __m512 v3) {
    const __m512 t01 = _mm512_add_ps(_mm512_unpacklo_ps(v0, v1), _mm512_unpackhi_ps(v0, v1));
    const __m512 t23 = _mm512_add_ps(_mm512_unpacklo_ps(v2, v3), _mm512_unpackhi_ps(v2, v3));
    const __m512 u = _mm512_add_ps(_mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(t01), _mm512_castps_pd(t23))),
                                   _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(t01), _mm512_castps_pd(t23))));
    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(u), _mm512_extractf32x8_ps(u, 1));
    return _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
}

// 16 B of nibbles (one K32 block, low nibble = even k) -> 32 int16 lanes of e2m1 units in k order
static inline __m512i decode_block_units(const uint8_t* p, const Consts& C) {
    __m256i w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));           // byte i -> word i
    __m512i d = _mm512_permutexvar_epi16(C.dup_idx, _mm512_castsi256_si512(w16));      // word i -> lanes 2i, 2i+1
    d = _mm512_mask_srli_epi16(d, 0xAAAAAAAAu, d, 4);                                  // odd lanes: high nibble
    d = _mm512_and_si512(d, C.nib_mask);
    return _mm512_permutexvar_epi16(d, C.lut_units);
}

// the same block's codes (0..15) as int16 lanes (for the field exponents)
static inline __m512i decode_block_codes(const uint8_t* p, const Consts& C) {
    __m256i w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
    __m512i d = _mm512_permutexvar_epi16(C.dup_idx, _mm512_castsi256_si512(w16));
    d = _mm512_mask_srli_epi16(d, 0xAAAAAAAAu, d, 4);
    return _mm512_and_si512(d, C.nib_mask);
}

// exact block dot, 16 int32 lanes of pair sums (units of 2^-10): sum of lanes = sum_k w_k * x_k
static inline __m512i dot_lanes(__m512i w16, const int16_t* xhi, const int16_t* xlo) {
    __m512i h = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, _mm512_loadu_si512((const void*)xhi));
    __m512i l = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, _mm512_loadu_si512((const void*)xlo));
    return _mm512_add_epi32(_mm512_slli_epi32(h, 9), l);
}

// 16 lane-sum vectors -> one vector whose lane b is the total of v[b] (a transpose-add network, 45 uops)
static inline __m512i transpose_sum16(const __m512i* v) {
    __m512i t[8], u[4];
    for (int i = 0; i < 8; ++i)
        t[i] = _mm512_add_epi32(_mm512_unpacklo_epi32(v[2 * i], v[2 * i + 1]), _mm512_unpackhi_epi32(v[2 * i], v[2 * i + 1]));
    for (int i = 0; i < 4; ++i)
        u[i] = _mm512_add_epi32(_mm512_unpacklo_epi64(t[2 * i], t[2 * i + 1]), _mm512_unpackhi_epi64(t[2 * i], t[2 * i + 1]));
    __m512i s01 = _mm512_add_epi32(_mm512_shuffle_i32x4(u[0], u[1], 0x44), _mm512_shuffle_i32x4(u[0], u[1], 0xEE));
    __m512i s23 = _mm512_add_epi32(_mm512_shuffle_i32x4(u[2], u[3], 0x44), _mm512_shuffle_i32x4(u[2], u[3], 0xEE));
    return _mm512_add_epi32(_mm512_shuffle_i32x4(s01, s23, 0x88), _mm512_shuffle_i32x4(s01, s23, 0xDD));
}

// zero-C QMMA for 16 blocks at once: RZ of the exact block sums, scaled by 2^(sa + sb - 254 - 10) (exact exponent
// adds; the products of this model never leave the fp32 normal range)
static inline __m512 block_values_rz16(__m512i dots, const uint8_t* sa, const uint8_t* sb) {
    __m512 f = _mm512_cvt_roundepi32_ps(dots, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    __m512i e = _mm512_add_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sa)),
                                 _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)sb)));
    e = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(264)), 23);
    __m512i fb = _mm512_castps_si512(f);
    __mmask16 nz = _mm512_test_epi32_mask(fb, fb);
    return _mm512_castsi512_ps(_mm512_mask_add_epi32(fb, nz, fb, e));
}

static inline double pow2_d(int e) {  // 2^e as a double (normal range)
    uint64_t u = (uint64_t)(1023 + e) << 52;
    double d;
    memcpy(&d, &u, 8);
    return d;
}

// ------------------------------------------------------------------------------------------------------------
// the pool
// ------------------------------------------------------------------------------------------------------------
struct Job {
    int kind = 0;                       // 0 = the experts' forward; 1 = prefetch: each worker streams its own row shares of
                                        //     n_experts records into its L2 (the next layer's predicted misses, 11-02)
    int n_experts = 0;
    const uint8_t* const* records = nullptr;
    const int* m_per_expert = nullptr;
    const int* tok_off = nullptr;       // prefix sums (n_experts + 1)
    const int* token_idx = nullptr;     // concatenated token lists (pair order)
    const float* pair_weight = nullptr; // router weight per pair
    const int* out_row = nullptr;       // output row per pair
    int n_tokens = 0;
    const uint8_t* aq = nullptr;        // [n_tokens][K1] e4m3
    const uint8_t* as = nullptr;        // [n_tokens][B1] ue8m0
    uint16_t* out = nullptr;            // bf16 rows
    int64_t out_stride = 0;
    float vs1 = 1.0f;                   // alpha1 * input_scale
    float vs2 = 1.0f;                   // alpha2 * down_scale
    uint16_t* proj_out = nullptr;       // optional [pairs][N13] bf16 projections (tests)
    uint8_t* inter_q_out = nullptr;     // optional [pairs][K2] e4m3 intermediate codes (tests)
    uint8_t* inter_s_out = nullptr;     // optional [pairs][B2] scale bytes (tests)
};

struct Pool {
    int nthreads = 0;
    std::vector<int> cpus;
    std::vector<std::thread> threads;
    // Isolate hot synchronization atomics onto separate 64B cache lines (zero cross-CCD false sharing!)
    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};
    // idle policy: default 15 ms spin covers inter-layer AND DSpark draft gaps without kernel futex wake storms;
    // still sleeps cleanly when server is idle > 15 ms. Overridable via MOE_B12X_POOL_SPIN_US.
    int64_t spin_ns = 15000000;
    bool spin_hot = false;
    int spin_hot_mode = 0;
    alignas(64) std::atomic<uint32_t> wake_seq{0};
    alignas(64) std::atomic<int> n_sleeping{0};
    alignas(64) std::atomic<int> bar_count{0};
    alignas(64) std::atomic<int> bar_gen{0};
    alignas(64) std::atomic<int> prefetch_abort{0};
    bool prefetch_inflight = false;
    std::atomic<int> error{0};
    alignas(64) Job job;
    int tok_off_buf[256];
    std::vector<int> tok_off_storage;
    XPrep* X = nullptr;                 // [x_cap]
    int x_cap = 0;
    uint16_t* proj[2] = {nullptr, nullptr};   // [MAX_M][N13] bf16, double-buffered per expert
    YPrep* Y[2] = {nullptr, nullptr};         // [MAX_M]
    Consts C;
    // statistics (per worker, merged on request): FC2 blocks, FC2 blocks through the general path; tid 0's cycle
    // counts per phase (prepare, FC1, activation, FC2; barrier waits included)
    struct alignas(64) Stats { int64_t fc2_blocks = 0, fc2_general = 0, cyc[4] = {0, 0, 0, 0}, fc2_q0 = 0; } stats[MAX_THREADS];
};

static inline int64_t rdtsc_now() { return (int64_t)__rdtsc(); }

static void* big_alloc(int64_t nbytes) {
    void* p = mmap(nullptr, (size_t)nbytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    madvise(p, (size_t)nbytes, MADV_HUGEPAGE);
    memset(p, 0, (size_t)nbytes);
    return p;
}
static void big_free(void* p, int64_t nbytes) { if (p) munmap(p, (size_t)nbytes); }

static inline void barrier(Pool& P) {
    int g = P.bar_gen.load(std::memory_order_acquire);
    if (P.bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == P.nthreads) {
        P.bar_count.store(0, std::memory_order_relaxed);
        P.bar_gen.store(g + 1, std::memory_order_release);
    } else {
        while (P.bar_gen.load(std::memory_order_acquire) == g) _mm_pause();
    }
}

static inline void split_rows(int total, int nthreads, int tid, int& r0, int& r1) {
    int per = (total + nthreads - 1) / nthreads;
    r0 = std::min(total, tid * per);
    r1 = std::min(total, r0 + per);
}

// Balanced 4-row-aligned split (zero wasted duplicate tail rows on N13=768 and N2=3584!)
static inline void split_rows_aligned4(int total, int nthreads, int tid, int& r0, int& r1) {
    const int ng = total >> 2;
    const int base = ng / nthreads;
    const int rem = ng % nthreads;
    const int g0 = tid * base + std::min(tid, rem);
    const int g1 = g0 + base + (tid < rem ? 1 : 0);
    r0 = g0 << 2;
    r1 = g1 << 2;
}

// Balanced 2-row-aligned split (for fused w1+w3 gate/up pairs across INTER_R=384/768)
static inline void split_rows_aligned2(int total, int nthreads, int tid, int& r0, int& r1) {
    const int ng = total >> 1;
    const int base = ng / nthreads;
    const int rem = ng % nthreads;
    const int g0 = tid * base + std::min(tid, rem);
    const int g1 = g0 + base + (tid < rem ? 1 : 0);
    r0 = g0 << 1;
    r1 = g1 << 1;
}

static int g_prefetch = 0;        // rows / row-groups ahead (0 = off)
static int g_prefetch_hint = 1;   // default T1 (L2) avoids 32 KiB L1d thrashing between SMT siblings!
static int g_prefetch_next = 0;

static inline void prefetch_line(const uint8_t* p) {
    switch (g_prefetch_hint) {
        case 1: _mm_prefetch((const char*)p, _MM_HINT_T1); break;
        case 2: _mm_prefetch((const char*)p, _MM_HINT_NTA); break;
        default: _mm_prefetch((const char*)p, _MM_HINT_T0); break;
    }
}
static inline void prefetch_lines(const uint8_t* p, int bytes) {
    for (int o = 0; o < bytes; o += 64) prefetch_line(p + o);
    if (bytes > 0) prefetch_line(p + bytes - 1);   // covers unaligned trailing cache line (e.g. 112B scales!)
}

static void fc1_rows(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj, float vs1,
                     const Consts& C, const uint8_t* rec_next) {
    for (int r = r0; r < r1; ++r) {
        const bool up = r >= INTER_R;
        const int n = up ? r - INTER_R : r;
        const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);
        const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;
        // the prefetch target: row r + D's nibbles (or the next expert's row r), issued 256 B per group below (4 lines
        // per ~150 cycles of compute, never a burst that overflows the L1 miss buffers), its scales (3 lines) with
        // the first group
        const uint8_t* pf_nib = nullptr;
        const uint8_t* pf_sc = nullptr;
        if (rec_next) {
            pf_nib = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);
            pf_sc = rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;
        } else if (g_prefetch > 0) {
            const int rp = r + g_prefetch;
            if (rp < N13) {   // the next rows of this thread's range (or of the next thread's: harmless)
                const bool upp = rp >= INTER_R;
                const int np = upp ? rp - INTER_R : rp;
                pf_nib = rec + (upp ? OFF_W3N : OFF_W1N) + (int64_t)np * (K1 / 2);
                pf_sc = rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1;
            }
        }
        float acc[MAX_M];
        for (int t = 0; t < m; ++t) acc[t] = 0.0f;
        for (int g = 0; g < B1 / 16; ++g) {  // 16 blocks = 512 k per group
            if (pf_nib) {
                prefetch_lines(pf_nib + g * 256, 256);
                if (g == 0) prefetch_lines(pf_sc, B1);
            }
            __m512i w16[16];
            for (int i = 0; i < 16; ++i) w16[i] = decode_block_units(nib + (g * 16 + i) * 16, C);
            for (int t = 0; t < m; ++t) {
                __m512i s[16];
                const int16_t* xh = X[t]->hi + g * 512;
                const int16_t* xl = X[t]->lo + g * 512;
                for (int i = 0; i < 16; ++i) s[i] = dot_lanes(w16[i], xh + i * 32, xl + i * 32);
                const __m512 v = block_values_rz16(transpose_sum16(s), X[t]->sa + g * 16, sc + g * 16);
                alignas(64) float fb[16];
                _mm512_store_ps(fb, v);
                float a = acc[t];
                for (int i = 0; i < 16; ++i) a = a + fb[i];  // fadd.rn, K order
                acc[t] = a;
            }
        }
        for (int t = 0; t < m; ++t) proj[(int64_t)t * N13 + r] = bf16_rne(vs1 * acc[t]);
    }
}

// ---- activation: one 32-group of one token's projections -> codes, scale, prepared FC2 operand ----------------
static void act_group(const uint16_t* prow, int grp, YPrep& Y, uint8_t* q_out) {
    const int j0 = grp * 32;
    float y[32];
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const uint16_t gb = prow[j0 + i];
        const float u = g_act_u[prow[INTER_R + j0 + i]];
        const float m = g_act_m[gb];
        const float x = u * m;             // mul.rn
        const float v = bf16_to_f32(bf16_rne(x));
        y[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float sc = amax * INV_FP8_MAX;    // mul.rn
    const uint32_t byte = pow2_ceil_byte(sc);
    const float inv = g_inv[byte];
    Y.sa[grp] = (uint8_t)byte;
    int ea_max = -1000;
    for (int i = 0; i < 32; ++i) {
        const uint8_t code = f32_to_e4m3_rne(inv * y[i]);
        if (q_out) q_out[j0 + i] = code;
        Y.x32[j0 + i] = g_e4m3_units[code];
        split_units(Y.x32[j0 + i], Y.hi[j0 + i], Y.lo[j0 + i]);
        const int fe = g_e4m3_fexp[code];
        Y.fexp[j0 + i] = (int16_t)fe;
        ea_max = std::max(ea_max, fe);
    }
    Y.ea_max[grp] = (int8_t)std::max(ea_max, -100);
}

// ---- FC2: the accumulate-in-C QMMA chain on the CPU ------------------------------------------------------------
// Per block the alignment exponent is e_ref = max(exp(acc), M) with M the max field exponent of the block's nonzero
// products (M <= sc + 10). Products are integers in units of 2^(sc - 10); the window keeps bits >= 2^(e_ref - 25),
// i.e. the products are truncated toward zero to multiples of 2^q units with q = e_ref - sc - 15 (q <= 0: nothing),
// and acc to the same bound (only possible when M > exp(acc) + 2, i.e. acc below a quarter of the largest product:
// rare, so that branch recomputes M exactly; the products' truncation is unconditional and branch-free, q = 0 being
// the identity). The truncated addends are summed exactly in fp64 and truncated to fp32.
struct Fc2Block {
    __m512i w16;       // the block's 32 e2m1 units as int16 lanes (the VNNI dot; the truncating path widens them)
};

static inline Fc2Block fc2_decode(const uint8_t* nib16, const Consts& C) {
    Fc2Block B;
    B.w16 = decode_block_units(nib16, C);
    return B;
}

// the exact alignment max M of one block (the rarer path: acc below a quarter of the largest possible product):
// field exponent of weight + activation per k (zero codes carry -1000 and drop out of the max), max over the 32
static inline int fc2_block_max_fexp(const uint8_t* nib16, const YPrep& Y, int b, int sc, const Consts& C) {
    const __m512i codes = decode_block_codes(nib16, C);
    __m512i v = _mm512_add_epi16(_mm512_permutexvar_epi16(codes, C.lut_fexp),
                                 _mm512_loadu_si512((const void*)(Y.fexp + b * 32)));
    v = _mm512_max_epi16(v, _mm512_shuffle_i64x2(v, v, 0x4E));
    v = _mm512_max_epi16(v, _mm512_shuffle_i64x2(v, v, 0xB1));
    v = _mm512_max_epi16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0x4E));
    v = _mm512_max_epi16(v, _mm512_shuffle_epi32(v, (_MM_PERM_ENUM)0xB1));
    v = _mm512_max_epi16(v, _mm512_srli_epi32(v, 16));
    const int M = (int)(int16_t)(_mm_cvtsi128_si32(_mm512_castsi512_si128(v)) & 0xFFFF);
    return M < -500 ? INT_MIN : M + sc;
}

// four rows' lane vectors -> their four totals in one xmm (13 uops)
static inline __m128i reduce4_epi32(__m512i v0, __m512i v1, __m512i v2, __m512i v3) {
    const __m512i t01 = _mm512_add_epi32(_mm512_unpacklo_epi32(v0, v1), _mm512_unpackhi_epi32(v0, v1));
    const __m512i t23 = _mm512_add_epi32(_mm512_unpacklo_epi32(v2, v3), _mm512_unpackhi_epi32(v2, v3));
    const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t01, t23), _mm512_unpackhi_epi64(t01, t23));
    const __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(u), _mm512_extracti64x4_epi64(u, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

// one block of the chains of four rows (acc4 = their accumulators) for one token.
// The alignment prologue runs on the four lanes at once (the exponent from the bits, so MXCSR does not matter):
// q = max(e_acc - sc - 15, 0) where e_acc >= bound = ea_max + 2 + sc, else 0; the rare lanes (acc below a quarter of
// the largest possible product: bound > e_acc + 2) and denormal accumulators take the scalar path below, which is
// the original code for all four lanes - the fast path is that code without its data-dependent branches (real
// weights mispredict them in ~7 % of the row-blocks; the bench's uniform nibbles in 3.6 %).
static inline __m128 fc2_step4(__m128 acc4, const Fc2Block* W, const uint8_t* const* nib16, const YPrep& Y, int b,
                               const int32_t* sb4, const Consts& C, Pool::Stats& st) {
    int64_t& n_rare = st.fc2_general;
    const int sa = Y.sa[b];
    const int ea = Y.ea_max[b];
    const __m128i sc4 = _mm_add_epi32(_mm_load_si128((const __m128i*)sb4), _mm_set1_epi32(sa - 254));
    const __m128i bits = _mm_and_si128(_mm_castps_si128(acc4), _mm_set1_epi32(0x7FFFFFFF));
    const __mmask8 nz = _mm_cmpneq_epi32_mask(bits, _mm_setzero_si128());
    const __m128i efield = _mm_srli_epi32(bits, 23);
    const __mmask8 denorm = _mm_mask_cmpeq_epi32_mask(nz, efield, _mm_setzero_si128());
    const __m128i e_acc = _mm_sub_epi32(efield, _mm_set1_epi32(127));
    const __m128i bound = _mm_add_epi32(sc4, _mm_set1_epi32(ea + 2));
    const __mmask8 fast = _mm_mask_cmpge_epi32_mask(nz, e_acc, bound);
    __m128i q4 = _mm_maskz_max_epi32(fast, _mm_sub_epi32(_mm_sub_epi32(e_acc, sc4), _mm_set1_epi32(15)), _mm_setzero_si128());
    const __mmask8 rare = _mm_mask_cmpgt_epi32_mask((__mmask8)(nz & (__mmask8)~fast), bound, _mm_add_epi32(e_acc, _mm_set1_epi32(2)));
    __m128 acc_t4 = acc4;
    unsigned slow = (unsigned)(rare | denorm) & 0xFu;
    if (__builtin_expect(slow != 0, 0)) {
        // the original per-row logic, for the flagged lanes only (the vector results of the other lanes stand; those
        // lanes' q is 0 already: a rare or denormal lane is never "fast"). Results go back by masked broadcasts -
        // no scalar stores reloaded as a vector (a store-forwarding stall per slow step).
        alignas(16) float accs[4];
        alignas(16) int32_t sc_s[4];
        _mm_store_ps(accs, acc4);
        _mm_store_si128((__m128i*)sc_s, sc4);
        do {
            const int r = __builtin_ctz(slow);
            slow &= slow - 1;
            const int sc = sc_s[r];
            const float a = accs[r];
            if (a != 0.0f) {
                const int e_acc_s = f32_exp(a);
                const int bound_s = ea + 2 + sc;
                if (e_acc_s >= bound_s) {
                    const int q = std::max(e_acc_s - sc - 15, 0);
                    if (q) q4 = _mm_mask_mov_epi32(q4, (__mmask8)(1u << r), _mm_set1_epi32(q));
                } else if (bound_s > e_acc_s + 2) {
                    ++n_rare;
                    const int M = fc2_block_max_fexp(nib16[r], Y, b, sc, C);
                    if (M > e_acc_s + 2)
                        acc_t4 = _mm_mask_mov_ps(acc_t4, (__mmask8)(1u << r), _mm_set1_ps(trunc_below(a, M - (WINDOW - 1))));
                }
            }
        } while (slow);
    }
    __m512i t[4];
    if (__builtin_expect(_mm_test_all_zeros(q4, q4), 1)) {
        // no lane truncates a product (real weights: ~100 % of the steps; the bench's uniform nibbles: 23 %): the
        // block dot is the plain integer sum of the products = FC1's exact VNNI dot on the 9-bit halves
        // (sum_k w_k * (hi_k * 512 + lo_k), every partial inside int32), the same integer as the truncating path's
        ++st.fc2_q0;
        for (int r = 0; r < 4; ++r) t[r] = dot_lanes(W[r].w16, Y.hi + b * 32, Y.lo + b * 32);
    } else {
        alignas(16) int32_t cnt_s[4];
        _mm_store_si128((__m128i*)cnt_s, _mm_min_epi32(q4, _mm_set1_epi32(31)));
        const __m512i xlo = _mm512_loadu_si512((const void*)(Y.x32 + b * 32));
        const __m512i xhi = _mm512_loadu_si512((const void*)(Y.x32 + b * 32 + 16));
        for (int r = 0; r < 4; ++r) {
            const __m512i wlo = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(W[r].w16));
            const __m512i whi = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(W[r].w16, 1));
            const __m512i pa = _mm512_mullo_epi32(wlo, xlo);
            const __m512i pb = _mm512_mullo_epi32(whi, xhi);
            const __m512i cnt = _mm512_set1_epi32(cnt_s[r]);
            const __mmask16 na = _mm512_cmplt_epi32_mask(pa, _mm512_setzero_si512());
            const __mmask16 nb = _mm512_cmplt_epi32_mask(pb, _mm512_setzero_si512());
            __m512i ta = _mm512_sllv_epi32(_mm512_srlv_epi32(_mm512_abs_epi32(pa), cnt), cnt);
            __m512i tb = _mm512_sllv_epi32(_mm512_srlv_epi32(_mm512_abs_epi32(pb), cnt), cnt);
            ta = _mm512_mask_sub_epi32(ta, na, _mm512_setzero_si512(), ta);
            tb = _mm512_mask_sub_epi32(tb, nb, _mm512_setzero_si512(), tb);
            t[r] = _mm512_add_epi32(ta, tb);
        }
    }
    const __m128i dots = reduce4_epi32(t[0], t[1], t[2], t[3]);
    // 2^(sc - 10) per row as doubles: exponent field 1023 + sc - 10
    const __m256i eb = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(sc4), _mm256_set1_epi64x(1013)), 52);
    const __m256d total = _mm256_fmadd_pd(_mm256_cvtepi32_pd(dots), _mm256_castsi256_pd(eb), _mm256_cvtps_pd(acc_t4));
    return _mm256_castps256_ps128(_mm512_cvt_roundpd_ps(_mm512_castpd256_pd512(total), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
}

// rows in groups of eight: two independent four-row chains per token, the blocks of all eight rows decoded once
static void fc2_rows(const uint8_t* rec, int r0, int r1, const YPrep* const* Y, int m, const float* scales,
                     uint16_t* const* out_rows, const Consts& C, Pool::Stats& st, const uint8_t* rec_next) {
    constexpr int RG = 8;
    st.fc2_blocks += (int64_t)(r1 - r0) * m * B2;
    for (int n0 = r0; n0 < r1; n0 += RG) {
        const int R = std::min(RG, r1 - n0);
        // the prefetch target: the row-group D groups ahead (or the next expert's row-group n0): 8 rows x K2 / 2 bytes
        // of nibbles = 2 lines per K32 block, 8 x B2 bytes of scales, issued 2 lines per block b below + the scales
        // up front
        const uint8_t* pf_nib = nullptr;
        if (rec_next) {
            pf_nib = rec_next + OFF_W2N + (int64_t)n0 * (K2 / 2);
            prefetch_lines(rec_next + OFF_W2S + (int64_t)n0 * B2, RG * B2);
        } else if (g_prefetch > 0) {
            const int np = n0 + RG * g_prefetch;
            if (np + RG <= N2) {
                pf_nib = rec + OFF_W2N + (int64_t)np * (K2 / 2);
                prefetch_lines(rec + OFF_W2S + (int64_t)np * B2, RG * B2);
            }
        }
        const uint8_t* nib[RG];
        alignas(16) int32_t sb[B2][RG];
        for (int r = 0; r < RG; ++r) {
            const int n = n0 + std::min(r, R - 1);  // tail rows duplicate the last row (their results are dropped)
            nib[r] = rec + OFF_W2N + (int64_t)n * (K2 / 2);
            const uint8_t* s = rec + OFF_W2S + (int64_t)n * B2;
            for (int b = 0; b < B2; ++b) sb[b][r] = s[b];
        }
        Fc2Block W[B2][RG];
        for (int b = 0; b < B2; ++b)
            for (int r = 0; r < RG; ++r) W[b][r] = fc2_decode(nib[r] + b * 16, C);
        for (int t = 0; t < m; ++t) {
            const YPrep& Yt = *Y[t];
            __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
            for (int b = 0; b < B2; ++b) {
                if (pf_nib && t == 0) {   // 2 of the next group's 36 lines per block
                    prefetch_line(pf_nib + b * 128);
                    prefetch_line(pf_nib + b * 128 + 64);
                }
                const uint8_t* nb0[4] = {nib[0] + b * 16, nib[1] + b * 16, nib[2] + b * 16, nib[3] + b * 16};
                const uint8_t* nb1[4] = {nib[4] + b * 16, nib[5] + b * 16, nib[6] + b * 16, nib[7] + b * 16};
                a0 = fc2_step4(a0, W[b], nb0, Yt, b, sb[b], C, st);
                a1 = fc2_step4(a1, W[b] + 4, nb1, Yt, b, sb[b] + 4, C, st);
            }
            alignas(32) float accs[RG];
            _mm_store_ps(accs, a0);
            _mm_store_ps(accs + 4, a1);
            for (int r = 0; r < R; ++r) out_rows[t][n0 + r] = bf16_rne(scales[t] * accs[r]);
        }
    }
}

static void run_job(Pool& P, int tid);

// ---- Fast Zen4 AVX-512-BF16 64-byte full-cache-line 4-block path (MOE_B12X_FAST_BF16=1) ----------------------
// Key Zen 4 roofline optimizations over baseline 2-block decode:
//   1. 64-B full-cache-line load (4 K32 blocks = 128 weights): eliminates ALL vinserti64x4 & vshufi32x4 (-43% shuffles).
//   2. 4-way fused scale FMA (s0123 = [s0 x4, s1 x4, s2 x4, s3 x4]): 1x vfmadd231ps per 4 blocks (-75% FMAs!).
//   3. Zero-spill specializations for m=1..4 (4-row) and m=5..8 (2-row, single pass over weights!).
//   4. Balanced 4-row-aligned split_rows_aligned4 (zero wasted tail rows).
//   5. T1 (L2) next-expert prefetch + e==0 intra-expert T0 prefetch + full scale cache-line prefetch.
//   6. Thread-local L1d act_4blk_group_bf16 for m<=2 (eliminates barrier 2 + cross-CCD Y cache misses).

template <int NR, int M_CONST, int SCALE_BCAST>
static void fc1_rows_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn, uint16_t* proj,
                               float vs1, const Consts& C, const uint8_t* rec_next, bool is_first,
                               const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {
    const int m = M_CONST > 0 ? M_CONST : m_dyn;
    const __m512 zero = _mm512_setzero_ps();
    const int n_rg = (r1 - r0) / NR;
    int64_t fc2_off = 0;
    const int64_t fc2_step = (fc2_pf_base && n_rg > 0) ? (((fc2_pf_bytes / n_rg) + 63) & ~63LL) : 0;

    for (int r = r0; r < r1; r += NR) {
        const uint8_t* nib[NR];
        const uint8_t* sc[NR];
        const uint8_t* pf_nib[NR];
        const uint8_t* pf_intra[NR];
        for (int j = 0; j < NR; ++j) {
            const int rr = r + j;
            const bool up = rr >= INTER_R;
            const int n = up ? rr - INTER_R : rr;
            nib[j] = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);
            sc[j]  = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1;
            pf_nib[j] = nullptr;
            pf_intra[j] = nullptr;
            if (rec_next && g_pf_mode != 2) {
                pf_nib[j] = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)n * (K1 / 2);
                prefetch_lines(rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)n * B1, B1);
            }
            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {
                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;
                const int rp = rr + NR * d;
                if (rp < r1) {
                    const bool upp = rp >= INTER_R;
                    const int np = upp ? rp - INTER_R : rp;
                    pf_intra[j] = rec + (upp ? OFF_W3N : OFF_W1N) + (int64_t)np * (K1 / 2);
                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1 + 64), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rec + (upp ? OFF_W3S : OFF_W1S) + (int64_t)np * B1 + B1 - 1), _MM_HINT_T0);
                }
            }
        }
        // In pf_mode==2, stream FC2(e) into L2 smoothly during FC1(e)
        if (fc2_pf_base && fc2_off < fc2_pf_bytes) {
            const int64_t end = std::min(fc2_pf_bytes, fc2_off + fc2_step);
            for (int64_t o = fc2_off; o < end; o += 64) _mm_prefetch((const char*)(fc2_pf_base + o), _MM_HINT_T1);
            fc2_off = end;
        }
        constexpr int MT = M_CONST > 0 ? M_CONST : 4;
        for (int t0 = 0; t0 < m; t0 += MT) {
            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);
            __m512 acc[NR][MT];
            for (int j = 0; j < NR; ++j)
                for (int t = 0; t < tm; ++t) acc[j][t] = zero;
            for (int b = 0; b < B1; b += 4) {
                const int boff = b * 16;   // 64 bytes per 4-block cache line
                const int xoff = b * 32;   // 128 bf16 per 4-block group
                if (t0 == 0) {
                    if (pf_nib[0]) {
                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);
                    }
                    if (pf_intra[0]) {
                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);
                    }
                }
                for (int j = 0; j < NR; ++j) {
                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));
                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);
                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);
                    __m512bh w0, w1;
                    decode_half_4blk_bf16(lo512, C, w0, w1);
                    __m512 d[MT];
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));
                    }
                    decode_half_4blk_bf16(hi512, C, w0, w1);
                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));
                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);
                    }
                }
            }
            for (int t = 0; t < tm; ++t) {
                uint16_t* dst = proj + (int64_t)(t0 + t) * N13 + r;
                if constexpr (NR == 4) {
                    alignas(16) float vals[4];
                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
                    for (int j = 0; j < 4; ++j) dst[j] = bf16_rne(vs1 * vals[j]);
                } else {
                    for (int j = 0; j < NR; ++j) dst[j] = bf16_rne(vs1 * hsum512_ps(acc[j][t]));
                }
            }
        }
    }
}

template <int SCALE_BCAST>
static void fc1_rows_bf16_dispatch(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj,
                                   float vs1, const Consts& C, const uint8_t* rec_next, bool is_first,
                                   const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {
    if (g_fc1_2row) {
        switch (m) {
            case 1: fc1_rows_bf16_4blk<2, 1, SCALE_BCAST>(rec, r0, r1, X, 1, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 2: fc1_rows_bf16_4blk<2, 2, SCALE_BCAST>(rec, r0, r1, X, 2, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 3: fc1_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, X, 3, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 4: fc1_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, X, 4, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 5: fc1_rows_bf16_4blk<2, 5, SCALE_BCAST>(rec, r0, r1, X, 5, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 6: fc1_rows_bf16_4blk<2, 6, SCALE_BCAST>(rec, r0, r1, X, 6, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 7: fc1_rows_bf16_4blk<2, 7, SCALE_BCAST>(rec, r0, r1, X, 7, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            case 8: fc1_rows_bf16_4blk<2, 8, SCALE_BCAST>(rec, r0, r1, X, 8, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
            default: fc1_rows_bf16_4blk<2, 0, SCALE_BCAST>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        }
        return;
    }
    switch (m) {
        case 1: fc1_rows_bf16_4blk<4, 1, SCALE_BCAST>(rec, r0, r1, X, 1, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 2: fc1_rows_bf16_4blk<4, 2, SCALE_BCAST>(rec, r0, r1, X, 2, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 3: fc1_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, X, 3, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 4: fc1_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, X, 4, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 5: fc1_rows_bf16_4blk<1, 5, SCALE_BCAST>(rec, r0, r1, X, 5, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 6: fc1_rows_bf16_4blk<1, 6, SCALE_BCAST>(rec, r0, r1, X, 6, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 7: fc1_rows_bf16_4blk<1, 7, SCALE_BCAST>(rec, r0, r1, X, 7, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        case 8: fc1_rows_bf16_4blk<1, 8, SCALE_BCAST>(rec, r0, r1, X, 8, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
        default: fc1_rows_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes); break;
    }
}

static void fc1_rows_bf16(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* proj, float vs1,
                          const Consts& C, const uint8_t* rec_next, bool is_first,
                          const uint8_t* fc2_pf_base, int64_t fc2_pf_bytes) {
    if (g_scale_bcast) fc1_rows_bf16_dispatch<1>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes);
    else fc1_rows_bf16_dispatch<0>(rec, r0, r1, X, m, proj, vs1, C, rec_next, is_first, fc2_pf_base, fc2_pf_bytes);
}

// ---- Fused W1+W3 interleaved FC1 + inline SiTU activation (eliminates proj round-trip + Barrier 2!) ---------
// Processes gate (w1) and up (w3) rows of the same intermediate indices [r0, r1) on the SAME thread, immediately
// computing bf16(g_act_u[bf16(vs1*up)] * g_act_m[bf16(vs1*gate)]) in registers and writing contiguous y_linear!
template <int PAIR_NR, int M_CONST, int SCALE_BCAST>
static void fc1_fused_w13_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn,
                                    uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,
                                    bool is_first) {
    const int m = M_CONST > 0 ? M_CONST : m_dyn;
    const __m512 zero = _mm512_setzero_ps();
    constexpr int NR = PAIR_NR * 2;  // 0..PAIR_NR-1 = w1 (gate), PAIR_NR..NR-1 = w3 (up)

    for (int r = r0; r < r1; r += PAIR_NR) {
        const uint8_t* nib[NR];
        const uint8_t* sc[NR];
        const uint8_t* pf_nib[NR];
        const uint8_t* pf_intra[NR];
        for (int p = 0; p < PAIR_NR; ++p) {
            const int n = r + p;
            nib[p]           = rec + OFF_W1N + (int64_t)n * (K1 / 2);
            sc[p]            = rec + OFF_W1S + (int64_t)n * B1;
            nib[PAIR_NR + p] = rec + OFF_W3N + (int64_t)n * (K1 / 2);
            sc[PAIR_NR + p]  = rec + OFF_W3S + (int64_t)n * B1;
            pf_nib[p] = pf_nib[PAIR_NR + p] = nullptr;
            pf_intra[p] = pf_intra[PAIR_NR + p] = nullptr;
            if (rec_next) {
                pf_nib[p]           = rec_next + OFF_W1N + (int64_t)n * (K1 / 2);
                pf_nib[PAIR_NR + p] = rec_next + OFF_W3N + (int64_t)n * (K1 / 2);
                prefetch_lines(rec_next + OFF_W1S + (int64_t)n * B1, B1);
                prefetch_lines(rec_next + OFF_W3S + (int64_t)n * B1, B1);
            }
            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {
                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;
                const int np = n + PAIR_NR * d;
                if (np < r1) {
                    pf_intra[p]           = rec + OFF_W1N + (int64_t)np * (K1 / 2);
                    pf_intra[PAIR_NR + p] = rec + OFF_W3N + (int64_t)np * (K1 / 2);
                    _mm_prefetch((const char*)(rec + OFF_W1S + (int64_t)np * B1), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rec + OFF_W1S + (int64_t)np * B1 + 64), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rec + OFF_W3S + (int64_t)np * B1), _MM_HINT_T0);
                    _mm_prefetch((const char*)(rec + OFF_W3S + (int64_t)np * B1 + 64), _MM_HINT_T0);
                }
            }
        }
        constexpr int MT = M_CONST > 0 ? M_CONST : 4;
        for (int t0 = 0; t0 < m; t0 += MT) {
            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);
            __m512 acc[NR][MT];
            for (int j = 0; j < NR; ++j)
                for (int t = 0; t < tm; ++t) acc[j][t] = zero;
            for (int b = 0; b < B1; b += 4) {
                const int boff = b * 16;
                const int xoff = b * 32;
                if (t0 == 0) {
                    if (pf_nib[0]) {
                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);
                    }
                    if (pf_intra[0]) {
                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);
                    }
                }
                for (int j = 0; j < NR; ++j) {
                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));
                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);
                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);
                    __m512bh w0, w1;
                    decode_half_4blk_bf16(lo512, C, w0, w1);
                    __m512 d[MT];
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));
                    }
                    decode_half_4blk_bf16(hi512, C, w0, w1);
                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));
                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);
                    }
                }
            }
            for (int t = 0; t < tm; ++t) {
                uint16_t* dst = y_linear + (int64_t)(t0 + t) * INTER_R + r;
                if constexpr (PAIR_NR == 2) {
                    alignas(16) float vals[4];
                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
                    const uint16_t g0 = bf16_rne(vs1 * vals[0]);
                    const uint16_t g1 = bf16_rne(vs1 * vals[1]);
                    const uint16_t u0 = bf16_rne(vs1 * vals[2]);
                    const uint16_t u1 = bf16_rne(vs1 * vals[3]);
                    dst[0] = bf16_rne(g_act_u[u0] * g_act_m[g0]);
                    dst[1] = bf16_rne(g_act_u[u1] * g_act_m[g1]);
                } else {
                    const uint16_t g0 = bf16_rne(vs1 * hsum512_ps(acc[0][t]));
                    const uint16_t u0 = bf16_rne(vs1 * hsum512_ps(acc[1][t]));
                    dst[0] = bf16_rne(g_act_u[u0] * g_act_m[g0]);
                }
            }
        }
    }
}

// High-m (m=7..8) zero-spill fused gate+up: computes w1[r] then w3[r] sequentially so 8 accumulators fit in 24 ZMMs!
template <int M_CONST, int SCALE_BCAST>
static void fc1_fused_w13_seq_bf16_4blk(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m_dyn,
                                        uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,
                                        bool is_first) {
    const int m = M_CONST > 0 ? M_CONST : m_dyn;
    const __m512 zero = _mm512_setzero_ps();
    constexpr int MT = M_CONST > 0 ? M_CONST : 4;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* nib_g = rec + OFF_W1N + (int64_t)r * (K1 / 2);
        const uint8_t* sc_g  = rec + OFF_W1S + (int64_t)r * B1;
        const uint8_t* nib_u = rec + OFF_W3N + (int64_t)r * (K1 / 2);
        const uint8_t* sc_u  = rec + OFF_W3S + (int64_t)r * B1;
        const uint8_t* pf_g = rec_next ? (rec_next + OFF_W1N + (int64_t)r * (K1 / 2)) : nullptr;
        const uint8_t* pf_u = rec_next ? (rec_next + OFF_W3N + (int64_t)r * (K1 / 2)) : nullptr;
        if (rec_next) {
            prefetch_lines(rec_next + OFF_W1S + (int64_t)r * B1, B1);
            prefetch_lines(rec_next + OFF_W3S + (int64_t)r * B1, B1);
        }
        (void)is_first;
        for (int t0 = 0; t0 < m; t0 += MT) {
            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);
            uint16_t g_bf[MT];
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* nib = pass == 0 ? nib_g : nib_u;
                const uint8_t* sc  = pass == 0 ? sc_g  : sc_u;
                const uint8_t* pf  = pass == 0 ? pf_g  : pf_u;
                __m512 acc[MT];
                for (int t = 0; t < tm; ++t) acc[t] = zero;
                for (int b = 0; b < B1; b += 4) {
                    const int boff = b * 16;
                    const int xoff = b * 32;
                    if (t0 == 0 && pf) prefetch_line(pf + boff);
                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib + boff));
                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);
                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);
                    __m512bh w0, w1;
                    decode_half_4blk_bf16(lo512, C, w0, w1);
                    __m512 d[MT];
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(xp + 0)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 32)));
                    }
                    decode_half_4blk_bf16(hi512, C, w0, w1);
                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc + b) : load_scale4_alu(sc + b, C);
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* xp = X[t0 + t]->bf16 + xoff;
                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(xp + 64)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(xp + 96)));
                        acc[t] = _mm512_fmadd_ps(d[t], s0123, acc[t]);
                    }
                }
                if (pass == 0) {
                    for (int t = 0; t < tm; ++t) g_bf[t] = bf16_rne(vs1 * hsum512_ps(acc[t]));
                } else {
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t u_bf = bf16_rne(vs1 * hsum512_ps(acc[t]));
                        y_linear[(int64_t)(t0 + t) * INTER_R + r] = bf16_rne(g_act_u[u_bf] * g_act_m[g_bf[t]]);
                    }
                }
            }
        }
    }
}

template <int SCALE_BCAST>
static void fc1_fused_w13_dispatch(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m,
                                   uint16_t* y_linear, float vs1, const Consts& C, const uint8_t* rec_next,
                                   bool is_first) {
    switch (m) {
        case 1: fc1_fused_w13_bf16_4blk<2, 1, SCALE_BCAST>(rec, r0, r1, X, 1, y_linear, vs1, C, rec_next, is_first); break;
        case 2: fc1_fused_w13_bf16_4blk<2, 2, SCALE_BCAST>(rec, r0, r1, X, 2, y_linear, vs1, C, rec_next, is_first); break;
        case 3: fc1_fused_w13_bf16_4blk<1, 3, SCALE_BCAST>(rec, r0, r1, X, 3, y_linear, vs1, C, rec_next, is_first); break;
        case 4: fc1_fused_w13_bf16_4blk<1, 4, SCALE_BCAST>(rec, r0, r1, X, 4, y_linear, vs1, C, rec_next, is_first); break;
        case 5: fc1_fused_w13_bf16_4blk<1, 5, SCALE_BCAST>(rec, r0, r1, X, 5, y_linear, vs1, C, rec_next, is_first); break;
        case 6: fc1_fused_w13_bf16_4blk<1, 6, SCALE_BCAST>(rec, r0, r1, X, 6, y_linear, vs1, C, rec_next, is_first); break;
        case 7: fc1_fused_w13_seq_bf16_4blk<7, SCALE_BCAST>(rec, r0, r1, X, 7, y_linear, vs1, C, rec_next, is_first); break;
        case 8: fc1_fused_w13_seq_bf16_4blk<8, SCALE_BCAST>(rec, r0, r1, X, 8, y_linear, vs1, C, rec_next, is_first); break;
        default: fc1_fused_w13_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first); break;
    }
}

static void fc1_fused_w13_bf16(const uint8_t* rec, int r0, int r1, const XPrep* const* X, int m, uint16_t* y_linear,
                               float vs1, const Consts& C, const uint8_t* rec_next, bool is_first) {
    if (g_scale_bcast) fc1_fused_w13_dispatch<1>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first);
    else fc1_fused_w13_dispatch<0>(rec, r0, r1, X, m, y_linear, vs1, C, rec_next, is_first);
}

// Fast 12-instruction AVX-512 linear[K2] -> 4-block[K2] permute directly into worker's L1d cache (~25 ns/token!)
static inline void permute_y_linear_to_4blk(const uint16_t* y_lin, uint16_t* y_4blk, const Consts& C) {
    constexpr int G2 = B2 / 4;
    for (int g = 0; g < G2; ++g) {
        uint16_t* dst = y_4blk + g * 128;
        for (int q = 0; q < 4; ++q) {
            const __m512i b = _mm512_loadu_si512((const void*)(y_lin + (g * 4 + q) * 32));
            const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, b);
            _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));
            _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));
            _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));
            _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));
        }
    }
}

// Activation for 4 K32 blocks (128 elements) -> 4-block layout in dst[g*128 .. +127] (AVX-512 cvtne2ps_pbh)
static inline void act_4blk_group_bf16(const uint16_t* prow, int g, uint16_t* y_bf16, const Consts& C) {
    uint16_t* dst = y_bf16 + g * 128;
    for (int q = 0; q < 4; ++q) {
        const int j0 = (g * 4 + q) * 32;
        const uint16_t* gp = prow + j0;
        const uint16_t* up = prow + INTER_R + j0;
        alignas(64) float xf[32];
        for (int i = 0; i < 32; ++i) xf[i] = g_act_u[up[i]] * g_act_m[gp[i]];
        const __m512i b = (__m512i)_mm512_cvtne2ps_pbh(_mm512_load_ps(xf + 16), _mm512_load_ps(xf));
        const __m512i perm = _mm512_permutexvar_epi16(C.prep_eo_idx, b);
        _mm_storeu_si128((__m128i*)(dst + 0  + q * 8), _mm512_extracti32x4_epi32(perm, 0));
        _mm_storeu_si128((__m128i*)(dst + 32 + q * 8), _mm512_extracti32x4_epi32(perm, 1));
        _mm_storeu_si128((__m128i*)(dst + 64 + q * 8), _mm512_extracti32x4_epi32(perm, 2));
        _mm_storeu_si128((__m128i*)(dst + 96 + q * 8), _mm512_extracti32x4_epi32(perm, 3));
    }
}

template <int NR, int M_CONST, int SCALE_BCAST>
static void fc2_rows_bf16_4blk(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m_dyn,
                               const float* scales, uint16_t* const* out_rows, const Consts& C,
                               const uint8_t* rec_next, bool is_first, int fc1_r0, int fc1_r1) {
    const int m = M_CONST > 0 ? M_CONST : m_dyn;
    const __m512 zero = _mm512_setzero_ps();
    // Optional pf_mode==2: during FC2(e), prefetch FC1(e+1)'s rows smoothly into L2
    int fc1_pf_r = fc1_r0;
    const int n_rg = (r1 - r0) / NR;
    const int fc1_n = fc1_r1 - fc1_r0;
    int fc1_acc = 0;

    for (int n0 = r0; n0 < r1; n0 += NR) {
        const uint8_t* nib[NR];
        const uint8_t* sc[NR];
        const uint8_t* pf_nib[NR];
        const uint8_t* pf_intra[NR];
        for (int j = 0; j < NR; ++j) {
            const int n = n0 + j;
            nib[j] = rec + OFF_W2N + (int64_t)n * (K2 / 2);
            sc[j]  = rec + OFF_W2S + (int64_t)n * B2;
            pf_nib[j] = nullptr;
            pf_intra[j] = nullptr;
            if (rec_next && g_pf_mode != 2) {
                pf_nib[j] = rec_next + OFF_W2N + (int64_t)n * (K2 / 2);
                if (j == 0) prefetch_lines(rec_next + OFF_W2S + (int64_t)n0 * B2, NR * B2);
            }
            if ((g_pf_mode >= 1 && is_first) || (!rec_next && g_prefetch > 0)) {
                const int d = (!rec_next && g_prefetch > 0) ? g_prefetch : 2;
                const int np = n0 + NR * d;
                if (np + NR <= r1) {
                    pf_intra[j] = rec + OFF_W2N + (int64_t)(np + j) * (K2 / 2);
                    if (j == 0) {
                        _mm_prefetch((const char*)(rec + OFF_W2S + (int64_t)np * B2), _MM_HINT_T0);
                        _mm_prefetch((const char*)(rec + OFF_W2S + (int64_t)np * B2 + NR * B2 - 1), _MM_HINT_T0);
                    }
                }
            }
        }
        if (g_pf_mode == 2 && rec_next && n_rg > 0) {
            fc1_acc += fc1_n;
            while (fc1_acc >= n_rg && fc1_pf_r < fc1_r1) {
                fc1_acc -= n_rg;
                const bool up = fc1_pf_r >= INTER_R;
                const int nr = up ? fc1_pf_r - INTER_R : fc1_pf_r;
                const uint8_t* pn = rec_next + (up ? OFF_W3N : OFF_W1N) + (int64_t)nr * (K1 / 2);
                for (int o = 0; o < K1 / 2; o += 64) _mm_prefetch((const char*)(pn + o), _MM_HINT_T1);
                prefetch_lines(rec_next + (up ? OFF_W3S : OFF_W1S) + (int64_t)nr * B1, B1);
                ++fc1_pf_r;
            }
        }
        constexpr int MT = M_CONST > 0 ? M_CONST : 4;
        for (int t0 = 0; t0 < m; t0 += MT) {
            const int tm = M_CONST > 0 ? M_CONST : std::min(MT, m - t0);
            __m512 acc[NR][MT];
            for (int j = 0; j < NR; ++j)
                for (int t = 0; t < tm; ++t) acc[j][t] = zero;
            for (int b = 0; b < B2; b += 4) {
                const int boff = b * 16;
                const int yoff = b * 32;
                if (t0 == 0) {
                    if (pf_nib[0]) {
                        for (int j = 0; j < NR; ++j) prefetch_line(pf_nib[j] + boff);
                    }
                    if (pf_intra[0]) {
                        for (int j = 0; j < NR; ++j) _mm_prefetch((const char*)(pf_intra[j] + boff), _MM_HINT_T0);
                    }
                }
                for (int j = 0; j < NR; ++j) {
                    const __m512i raw64 = _mm512_loadu_si512((const void*)(nib[j] + boff));
                    const __m512i lo512 = _mm512_and_si512(raw64, C.mask0f_512);
                    const __m512i hi512 = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), C.mask0f_512);
                    __m512bh w0, w1;
                    decode_half_4blk_bf16(lo512, C, w0, w1);
                    __m512 d[MT];
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* yp = Y_bf16[t0 + t] + yoff;
                        d[t] = _mm512_dpbf16_ps(zero, w0, (__m512bh)_mm512_load_si512((const void*)(yp + 0)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(yp + 32)));
                    }
                    decode_half_4blk_bf16(hi512, C, w0, w1);
                    const __m512 s0123 = SCALE_BCAST ? load_scale4_bcast(sc[j] + b) : load_scale4_alu(sc[j] + b, C);
                    for (int t = 0; t < tm; ++t) {
                        const uint16_t* yp = Y_bf16[t0 + t] + yoff;
                        d[t] = _mm512_dpbf16_ps(d[t], w0, (__m512bh)_mm512_load_si512((const void*)(yp + 64)));
                        d[t] = _mm512_dpbf16_ps(d[t], w1, (__m512bh)_mm512_load_si512((const void*)(yp + 96)));
                        acc[j][t] = _mm512_fmadd_ps(d[t], s0123, acc[j][t]);
                    }
                }
            }
            for (int t = 0; t < tm; ++t) {
                const float sc_t = scales[t0 + t];
                uint16_t* dst = out_rows[t0 + t] + n0;
                if constexpr (NR == 4) {
                    alignas(16) float vals[4];
                    _mm_store_ps(vals, reduce4_ps(acc[0][t], acc[1][t], acc[2][t], acc[3][t]));
                    for (int j = 0; j < 4; ++j) dst[j] = bf16_rne(sc_t * vals[j]);
                } else {
                    for (int j = 0; j < NR; ++j) dst[j] = bf16_rne(sc_t * hsum512_ps(acc[j][t]));
                }
            }
        }
    }
}

template <int SCALE_BCAST>
static void fc2_rows_bf16_dispatch(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m,
                                   const float* scales, uint16_t* const* out_rows, const Consts& C,
                                   const uint8_t* rec_next, bool is_first, int fc1_r0, int fc1_r1) {
    switch (m) {
        case 1: fc2_rows_bf16_4blk<4, 1, SCALE_BCAST>(rec, r0, r1, Y_bf16, 1, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 2: fc2_rows_bf16_4blk<4, 2, SCALE_BCAST>(rec, r0, r1, Y_bf16, 2, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 3: fc2_rows_bf16_4blk<2, 3, SCALE_BCAST>(rec, r0, r1, Y_bf16, 3, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 4: fc2_rows_bf16_4blk<2, 4, SCALE_BCAST>(rec, r0, r1, Y_bf16, 4, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 5: fc2_rows_bf16_4blk<2, 5, SCALE_BCAST>(rec, r0, r1, Y_bf16, 5, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 6: fc2_rows_bf16_4blk<2, 6, SCALE_BCAST>(rec, r0, r1, Y_bf16, 6, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 7: fc2_rows_bf16_4blk<1, 7, SCALE_BCAST>(rec, r0, r1, Y_bf16, 7, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        case 8: fc2_rows_bf16_4blk<1, 8, SCALE_BCAST>(rec, r0, r1, Y_bf16, 8, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
        default: fc2_rows_bf16_4blk<1, 0, SCALE_BCAST>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1); break;
    }
}

static void fc2_rows_bf16(const uint8_t* rec, int r0, int r1, const uint16_t* const* Y_bf16, int m, const float* scales,
                          uint16_t* const* out_rows, const Consts& C, const uint8_t* rec_next, bool is_first,
                          int fc1_r0, int fc1_r1) {
    if (g_scale_bcast) fc2_rows_bf16_dispatch<1>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1);
    else fc2_rows_bf16_dispatch<0>(rec, r0, r1, Y_bf16, m, scales, out_rows, C, rec_next, is_first, fc1_r0, fc1_r1);
}

static void run_job(Pool& P, int tid) {
    const Job& J = P.job;
    const int n = P.nthreads;
    Pool::Stats& st = P.stats[tid];
    int64_t t0 = rdtsc_now();
    // phase 0: prepared activations
    if (g_fast_bf16) {
        // Only prepare tokens referenced by at least one missing expert, striped in 4-block groups across ALL threads!
        int active_toks[MAX_M];
        int n_active = 0;
        if (J.n_tokens <= 64) {
            uint64_t mask = 0;
            const int total_pairs = J.tok_off[J.n_experts];
            for (int p = 0; p < total_pairs; ++p) {
                const int tk = J.token_idx[p];
                if ((unsigned)tk < 64u) mask |= (1ull << tk);
            }
            while (mask) {
                const int tk = __builtin_ctzll(mask);
                active_toks[n_active++] = tk;
                mask &= mask - 1;
            }
            constexpr int G1 = B1 / 4;   // 28 4-block groups per token
            const int total_items = n_active * G1;
            for (int item = tid; item < total_items; item += n) {
                const int tk = active_toks[item / G1];
                const int g = item % G1;
                prepare_x_4blk_bf16(J.aq + (int64_t)tk * K1 + g * 128,
                                    J.as + (int64_t)tk * B1 + g * 4,
                                    P.X[tk].bf16 + g * 128, P.C);
            }
        } else {
            constexpr int G1 = B1 / 4;
            const int total_items = J.n_tokens * G1;
            for (int item = tid; item < total_items; item += n) {
                const int tk = item / G1;
                const int g = item % G1;
                prepare_x_4blk_bf16(J.aq + (int64_t)tk * K1 + g * 128,
                                    J.as + (int64_t)tk * B1 + g * 4,
                                    P.X[tk].bf16 + g * 128, P.C);
            }
        }
    } else {
        for (int t = tid; t < J.n_tokens; t += n) prepare_x(J.aq + (int64_t)t * K1, J.as + (int64_t)t * B1, P.X[t]);
    }
    barrier(P);
    int64_t t1 = rdtsc_now();
    st.cyc[0] += t1 - t0;
    const XPrep* xptr[MAX_M];
    const YPrep* yptr[MAX_M];
    const uint16_t* ybf_ptr[MAX_M];
    alignas(64) uint16_t y_local[8][K2];   // stack-local L1d activation buffer (zero cross-CCD Y cache misses!)
    float scales[MAX_M];
    uint16_t* orow[MAX_M];
    int fc1_r0, fc1_r1, fc2_r0, fc2_r1, w13_r0, w13_r1;
    const bool use_fused = g_fast_bf16 && g_fuse_w13 && !J.proj_out && !J.inter_q_out;
    if (g_fast_bf16) {
        split_rows_aligned4(N13, n, tid, fc1_r0, fc1_r1);
        split_rows_aligned4(N2, n, tid, fc2_r0, fc2_r1);
        split_rows_aligned2(INTER_R, n, tid, w13_r0, w13_r1);
    } else {
        split_rows(N13, n, tid, fc1_r0, fc1_r1);
        split_rows(N2, n, tid, fc2_r0, fc2_r1);
        w13_r0 = w13_r1 = 0;
    }
    for (int e = 0; e < J.n_experts; ++e) {
        const uint8_t* rec = J.records[e];
        const uint8_t* rec_next = g_prefetch_next && e + 1 < J.n_experts ? J.records[e + 1] : nullptr;
        const int m = J.m_per_expert[e];
        const int p0 = J.tok_off[e];
        for (int i = 0; i < m; ++i) xptr[i] = &P.X[J.token_idx[p0 + i]];
        uint16_t* proj = P.proj[e & 1];
        YPrep* Yb = P.Y[e & 1];
        t0 = rdtsc_now();
        if (use_fused) {
            fc1_fused_w13_bf16(rec, w13_r0, w13_r1, xptr, m, proj, J.vs1, P.C, rec_next, e == 0);
            barrier(P);
            t1 = rdtsc_now();
            st.cyc[1] += t1 - t0;
            if (m <= 8) {
                for (int i = 0; i < m; ++i) {
                    permute_y_linear_to_4blk(proj + (int64_t)i * INTER_R, y_local[i], P.C);
                    ybf_ptr[i] = y_local[i];
                }
                t0 = rdtsc_now();
                st.cyc[2] += t0 - t1;
            } else {
                for (int i = tid; i < m; i += n) permute_y_linear_to_4blk(proj + (int64_t)i * INTER_R, Yb[i].bf16, P.C);
                barrier(P);
                t0 = rdtsc_now();
                st.cyc[2] += t0 - t1;
                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;
            }
        } else {
            if (g_fast_bf16) {
                const uint8_t* fc2_pf = (g_pf_mode == 2) ? (rec + OFF_W2N + (int64_t)fc2_r0 * (K2 / 2)) : nullptr;
                const int64_t fc2_bytes = (int64_t)(fc2_r1 - fc2_r0) * (K2 / 2);
                fc1_rows_bf16(rec, fc1_r0, fc1_r1, xptr, m, proj, J.vs1, P.C, rec_next, e == 0, fc2_pf, fc2_bytes);
            } else {
                fc1_rows(rec, fc1_r0, fc1_r1, xptr, m, proj, J.vs1, P.C, rec_next);
            }
            barrier(P);
            t1 = rdtsc_now();
            st.cyc[1] += t1 - t0;
            const bool do_local_act = g_fast_bf16 && !J.inter_q_out && m <= g_local_act_max && m <= 8;
            if (do_local_act) {
                constexpr int G2 = B2 / 4;
                for (int i = 0; i < m; ++i) {
                    for (int g = 0; g < G2; ++g) act_4blk_group_bf16(proj + (int64_t)i * N13, g, y_local[i], P.C);
                    ybf_ptr[i] = y_local[i];
                }
                t0 = rdtsc_now();
                st.cyc[2] += t0 - t1;
            } else if (g_fast_bf16 && !J.inter_q_out) {
                constexpr int G2 = B2 / 4;
                for (int item = tid; item < m * G2; item += n) {
                    const int i = item / G2, g = item % G2;
                    act_4blk_group_bf16(proj + (int64_t)i * N13, g, Yb[i].bf16, P.C);
                }
                barrier(P);
                t0 = rdtsc_now();
                st.cyc[2] += t0 - t1;
                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;
            } else {
                for (int item = tid; item < m * (K2 / 32); item += n) {
                    const int i = item / (K2 / 32), grp = item % (K2 / 32);
                    act_group(proj + (int64_t)i * N13, grp, Yb[i],
                              J.inter_q_out ? J.inter_q_out + (int64_t)(p0 + i) * K2 : nullptr);
                }
                barrier(P);
                t0 = rdtsc_now();
                st.cyc[2] += t0 - t1;
                for (int i = 0; i < m; ++i) ybf_ptr[i] = Yb[i].bf16;
            }
        }
        if (J.proj_out && tid == 0)
            memcpy(J.proj_out + (int64_t)p0 * N13, proj, (size_t)m * N13 * sizeof(uint16_t));
        if (J.inter_s_out && tid == 0)
            for (int i = 0; i < m; ++i) memcpy(J.inter_s_out + (int64_t)(p0 + i) * B2, Yb[i].sa, B2);
        for (int i = 0; i < m; ++i) {
            yptr[i] = &Yb[i];
            scales[i] = J.vs2 * J.pair_weight[p0 + i];  // mul.rn, as the GPU's down_scale * token_weight
            orow[i] = J.out + (int64_t)J.out_row[p0 + i] * J.out_stride;
        }
        if (g_fast_bf16) fc2_rows_bf16(rec, fc2_r0, fc2_r1, ybf_ptr, m, scales, orow, P.C, rec_next, e == 0, fc1_r0, fc1_r1);
        else fc2_rows(rec, fc2_r0, fc2_r1, yptr, m, scales, orow, P.C, st, rec_next);
        st.cyc[3] += rdtsc_now() - t0;
    }
}

// The prefetch job (kind 1): worker tid streams, for every record, exactly the row ranges it would compute in run_job
// (split_rows over N13 for FC1, over N2 for FC2) with 64-byte loads, so the lines land in ITS OWN L2 (783 KB per record
// per worker; a line in another core's L2 or in the victim L3 is not worth much to FC2 - note §20.8). It checks the
// abort flag every few rows: a real job pre-empts it within ~100 ns. Reads only: the bits cannot move.
static std::atomic<int64_t> g_prefetch_done{0};   // worker prefetch passes that reached the end (debug counter)
static void run_prefetch(Pool& P, int tid) {
    const Job& J = P.job;
    const int n = P.nthreads;
    __m512i acc = _mm512_setzero_si512();
    static const int part = getenv("MOE_B12X_PREFETCH_PART") ? atoi(getenv("MOE_B12X_PREFETCH_PART")) : 3;   // 1 = FC1 rows, 2 = FC2 rows, 3 = both (a bisection knob)
    for (int e = 0; e < J.n_experts && !P.prefetch_abort.load(std::memory_order_relaxed); ++e) {
        const uint8_t* rec = J.records[e];
        int r0, r1;
        split_rows(N13, n, tid, r0, r1);
        if (!(part & 1)) r1 = r0;
        for (int r = r0; r < r1; ++r) {
            if ((r & 3) == 0 && P.prefetch_abort.load(std::memory_order_relaxed)) return;
            const bool up = r >= INTER_R;
            const int row = up ? r - INTER_R : r;
            const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)row * (K1 / 2);
            for (int o = 0; o < K1 / 2; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(nib + o)));
            const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)row * B1;
            for (int o = 0; o < B1; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(sc + o)));
        }
        split_rows(N2, n, tid, r0, r1);
        if (!(part & 2)) r1 = r0;
        const uint8_t* nib0 = rec + OFF_W2N + (int64_t)r0 * (K2 / 2);
        const int64_t nbytes = (int64_t)(r1 - r0) * (K2 / 2);
        for (int64_t o = 0; o < nbytes; o += 64) {
            if ((o & 0x3fff) == 0 && P.prefetch_abort.load(std::memory_order_relaxed)) return;
            acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(nib0 + o)));
        }
        const uint8_t* sc0 = rec + OFF_W2S + (int64_t)r0 * B2;
        const int64_t sbytes = (int64_t)(r1 - r0) * B2;
        for (int64_t o = 0; o < sbytes; o += 64) acc = _mm512_add_epi64(acc, _mm512_loadu_si512((const void*)(sc0 + o)));
    }
    volatile int64_t sink = _mm512_reduce_add_epi64(acc);
    (void)sink;
    g_prefetch_done.fetch_add(1, std::memory_order_relaxed);
}

static void pin_to_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// [vllm-moet] k31 r9 core (Patch C): best-effort nice priority on every cpu_tier worker thread (Linux PRIO_PROCESS,0 = calling TID)
static int parse_worker_target_nice() {
    const char* s = getenv("VLLM_MOET_K31_CPU_TIER_NICE");
    if (!s || !s[0]) return -15;
    char* end = nullptr;
    long v = strtol(s, &end, 10);
    if (end == s) return -15;
    if (v == 0) return 0;
    if (v < -20) v = -20;
    if (v > 19) v = 19;
    return (int)v;
}

static void apply_worker_nice(int worker_idx, int cpu, int nthreads) {
    const int target = parse_worker_target_nice();
    if (target == 0) return;
    const long tid = (long)syscall(SYS_gettid);
    errno = 0;
    if (setpriority(PRIO_PROCESS, 0, target) == 0) {
        if (worker_idx == 0) {
            fprintf(stderr, "[cpu_tier] worker pool (%d threads): setpriority nice=%d OK (tid0=%ld cpu=%d)\n",
                    nthreads, target, tid, cpu);
        }
    } else {
        const int err = errno;
        static std::atomic<bool> logged_fail{false};
        if (!logged_fail.exchange(true, std::memory_order_relaxed)) {
            fprintf(stderr, "[cpu_tier] worker[%d] tid=%ld (cpu %d): setpriority nice=%d fell back (%s; need CAP_SYS_NICE)\n",
                    worker_idx, tid, cpu, target, strerror(err));
        }
    }
}

static inline int64_t mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static inline void futex_wait_u32(std::atomic<uint32_t>* word, uint32_t expected) {
    syscall(SYS_futex, (uint32_t*)word, FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}
static inline void futex_wake_all(std::atomic<uint32_t>* word) {
    syscall(SYS_futex, (uint32_t*)word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// bump the job generation and wake the sleepers (fast path skips wake_seq atomic when no worker sleeps)
static inline void pool_kick(Pool& P) {
    P.gen.store(P.gen.load(std::memory_order_relaxed) + 1, std::memory_order_seq_cst);
    if (__builtin_expect(P.n_sleeping.load(std::memory_order_seq_cst) > 0, 0)) {
        P.wake_seq.fetch_add(1, std::memory_order_seq_cst);
        futex_wake_all(&P.wake_seq);
    }
}

static void worker_main(Pool* P, int tid) {
    pin_to_cpu(P->cpus[tid]);
    apply_worker_nice(tid, P->cpus[tid], P->nthreads);
    uint64_t seen = 0;
    volatile uint64_t sink = 0;
    // mode 2's traffic shape (10-29 bisection on CCD 1, real records, 250 us gaps, bench_l3_vs_dram): the after-a-gap
    // penalty is per CORE and sits entirely in FC1 (54 -> 75 us; FC2 and an L3-resident expert unchanged; a 55 GB/s stream
    // on another CCD does not help), it appears after 20 us of idleness and needs every worker to keep issuing
    // DRAM-missing loads on EVERY poll to stay away: MOE_B12X_POOL_SPIN_TOUCH_STRIDE=64 (a sequential stream per worker,
    // ~3 GB/s each) removes it completely (FC1 57, the back-to-back figure), the default page stride 4096 + 64 only
    // partly (67); one line every 2nd poll, 1-3 touching workers, an AVX-512 spin, or a buffer that fits L2 / L3
    // (MOE_B12X_POOL_SPIN_TOUCH_KB < 32768) do nothing. Mode 2 with the page stride lost in situ (note §19.1); with the
    // sequential stride it won on every rank (k0-pf-touch 10-29: in-kernel 115-126 us per expert against 127-135 with
    // prefetch alone and 148-154 before, note §20.6) - the sequential stride is the default since then.
    static const int64_t touch_stride = getenv("MOE_B12X_POOL_SPIN_TOUCH_STRIDE") ? atoll(getenv("MOE_B12X_POOL_SPIN_TOUCH_STRIDE")) : 64;
    static const int64_t touch_bytes = getenv("MOE_B12X_POOL_SPIN_TOUCH_KB") ? (int64_t)atoll(getenv("MOE_B12X_POOL_SPIN_TOUCH_KB")) << 10 : 32ll << 20;   // a power of two
    uint8_t* touch = P->spin_hot_mode >= 2 ? (uint8_t*)big_alloc(touch_bytes) : nullptr;   // zeroed = faulted in
    int64_t touch_off = 0;
    while (!P->stop.load(std::memory_order_acquire)) {
        uint64_t g;
        int64_t t_idle = -1;
        uint32_t polls = 0;
        while ((g = P->gen.load(std::memory_order_acquire)) == seen) {
            if (P->stop.load(std::memory_order_acquire)) { if (touch) big_free(touch, touch_bytes); return; }
            if (P->spin_ns >= 0 && ((++polls & 63u) == 0u || t_idle < 0)) {
                const int64_t now = mono_ns();
                if (t_idle < 0) t_idle = now;
                else if (now - t_idle > P->spin_ns) {
                    const uint32_t w = P->wake_seq.load(std::memory_order_seq_cst);
                    P->n_sleeping.fetch_add(1, std::memory_order_seq_cst);
                    if (P->gen.load(std::memory_order_seq_cst) == seen && !P->stop.load(std::memory_order_acquire))
                        futex_wait_u32(&P->wake_seq, w);
                    P->n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                    t_idle = -1;
                    polls = 0;
                    continue;
                }
            }
            if (P->spin_hot) {
                uint64_t h = sink + 0x9E3779B97F4A7C15ull;   // ~100 cycles of dependent integer work per poll
                if (touch) {                                  // mode 2: plus one DRAM line per poll (~2.5-3 GB/s per thread)
                    h += *(volatile uint64_t*)(touch + touch_off);
                    touch_off = (touch_off + touch_stride) & (touch_bytes - 1);
                }
                for (int i = 0; i < 24; ++i) h = (h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ull;
                sink = h;
            } else {
                _mm_pause();
            }
        }
        seen = g;
        if (P->job.kind == 1) run_prefetch(*P, tid);
        else run_job(*P, tid);
        P->done.fetch_add(1, std::memory_order_acq_rel);
    }
    if (touch) big_free(touch, touch_bytes);
}

// ------------------------------------------------------------------------------------------------------------
// scalar reference (independent code path: exact integers, the probe's model literally)
// ------------------------------------------------------------------------------------------------------------
static inline int nib_code(const uint8_t* nib, int k) { return (nib[k >> 1] >> ((k & 1) * 4)) & 15; }
static inline int e2m1_units(int c) { int s = c >> 3, E = (c >> 1) & 3, M = c & 1; int u = E == 0 ? M : (2 + M) << (E - 1); return s ? -u : u; }

static void ref_fc1(const uint8_t* rec, const uint8_t* aq, const uint8_t* as, float vs1, uint16_t* proj) {
    for (int r = 0; r < N13; ++r) {
        const bool up = r >= INTER_R;
        const int nrow = up ? r - INTER_R : r;
        const uint8_t* nib = rec + (up ? OFF_W3N : OFF_W1N) + (int64_t)nrow * (K1 / 2);
        const uint8_t* sc = rec + (up ? OFF_W3S : OFF_W1S) + (int64_t)nrow * B1;
        float acc = 0.0f;
        for (int b = 0; b < B1; ++b) {
            int64_t dot = 0;
            for (int k = b * 32; k < b * 32 + 32; ++k) dot += (int64_t)g_e4m3_units[aq[k]] * e2m1_units(nib_code(nib, k));
            const int e = (int)as[b] + (int)sc[b] - 254 - 10;
            const float v = ldexpf(rz_i64_to_f32(dot), e);
            acc = acc + v;
        }
        proj[r] = bf16_rne(vs1 * acc);
    }
}

static void ref_act(const uint16_t* proj, uint8_t* q, uint8_t* sbytes) {
    for (int grp = 0; grp < B2; ++grp) {
        float y[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const int j = grp * 32 + i;
            y[i] = bf16_to_f32(bf16_rne(g_act_u[proj[INTER_R + j]] * g_act_m[proj[j]]));
            amax = fmaxf(amax, fabsf(y[i]));
        }
        const uint32_t byte = pow2_ceil_byte(amax * INV_FP8_MAX);
        sbytes[grp] = (uint8_t)byte;
        for (int i = 0; i < 32; ++i) q[grp * 32 + i] = f32_to_e4m3_rne(g_inv[byte] * y[i]);
    }
}

// one accumulate-in-C block with the probe's model (e_ref=4, w=26, every addend truncated, RZ)
static float ref_fc2_block(float acc, const uint8_t* nib, int b, const uint8_t* q, int sa, int sb) {
    const int sc = sa + sb - 254;
    int64_t prods[32];
    int top_ref = f32_exp(acc);
    for (int i = 0; i < 32; ++i) {
        const int k = b * 32 + i;
        const int cw = nib_code(nib, k);
        prods[i] = (int64_t)g_e4m3_units[q[k]] * e2m1_units(cw);
        if (prods[i] != 0) top_ref = std::max(top_ref, g_e4m3_fexp[q[k]] + g_e2m1_fexp[cw] + sc);
    }
    if (top_ref == INT_MIN) return acc;  // everything zero
    const int e_cut = top_ref - (WINDOW - 1);  // keep bits with weight >= 2^e_cut
    // products: integers in units of 2^(sc - 10); truncate each toward zero to multiples of 2^e_cut
    const int q_shift = e_cut - (sc - 10);
    __int128 total = 0;  // in units of 2^e_unit
    const int e_unit = std::min(e_cut, sc - 10);
    for (int i = 0; i < 32; ++i) {
        int64_t p = prods[i];
        if (q_shift >= 1) {
            if (q_shift >= 62) p = 0;
            else {
                int64_t a = p < 0 ? -p : p;
                a = (a >> q_shift) << q_shift;
                p = p < 0 ? -a : a;
            }
        }
        total += (__int128)p << ((sc - 10) - e_unit);
    }
    // acc truncated to the window, then in units of 2^e_unit (exact: acc is a multiple of 2^(e_acc - 23) >= 2^e_cut after truncation)
    const float acc_t = trunc_below(acc, e_cut);
    if (acc_t != 0.0f) {
        const int ea = f32_exp(acc_t);
        uint32_t u = f32_bits(acc_t);
        int64_t mant = (ea >= -126) ? (int64_t)((u & 0x7FFFFFu) | 0x800000u) : (int64_t)(u & 0x7FFFFFu);
        const int e_lsb = (ea >= -126) ? ea - 23 : -149;
        // the bits below e_cut are zero after the truncation, so a right shift down to e_unit is exact
        __int128 av = e_lsb >= e_unit ? ((__int128)mant << (e_lsb - e_unit)) : ((__int128)mant >> (e_unit - e_lsb));
        total += (u >> 31) ? -av : av;
    }
    // RZ to fp32: |total| < 2^60 in practice; convert through the exact integer path
    bool neg = total < 0;
    unsigned __int128 mag = neg ? (unsigned __int128)(-total) : (unsigned __int128)total;
    if (mag == 0) return 0.0f;
    int top = 127;
    while (!((mag >> top) & 1)) --top;
    int shift = top - 23;
    uint64_t m24 = shift > 0 ? (uint64_t)(mag >> shift) : (uint64_t)(mag << (-shift));
    float f = ldexpf((float)m24, shift + e_unit);
    return neg ? -f : f;
}

static void ref_fc2(const uint8_t* rec, const uint8_t* q, const uint8_t* sbytes, float scale, uint16_t* out) {
    for (int nrow = 0; nrow < N2; ++nrow) {
        const uint8_t* nib = rec + OFF_W2N + (int64_t)nrow * (K2 / 2);
        const uint8_t* sc = rec + OFF_W2S + (int64_t)nrow * B2;
        float acc = 0.0f;
        for (int b = 0; b < B2; ++b) acc = ref_fc2_block(acc, nib, b, q, sbytes[b], sc[b]);
        out[nrow] = bf16_rne(scale * acc);
    }
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------
// C API
// ------------------------------------------------------------------------------------------------------------
extern "C" {
int moe_b12x_pool_prefetch_finish(void* pool);

int64_t moe_b12x_record_bytes(void) { return RECORD_BYTES; }
int moe_b12x_k1(void) { return K1; }
int moe_b12x_inter_r(void) { return INTER_R; }
void* moe_b12x_alloc(int64_t nbytes) { return big_alloc(nbytes); }
void moe_b12x_free(void* p, int64_t nbytes) { big_free(p, nbytes); }

// act_m, act_u: 65536 fp32 each (SiTU's gate and up factors per bf16 pattern), inv: 256 fp32
int moe_b12x_init_tables(const float* act_m, const float* act_u, const float* inv) {
    init_static_tables();
    memcpy(g_act_m, act_m, sizeof(g_act_m));
    memcpy(g_act_u, act_u, sizeof(g_act_u));
    memcpy(g_inv, inv, sizeof(g_inv));
    g_tables_state.store(2, std::memory_order_release);
    return 0;
}

void* moe_b12x_pool_create(int nthreads, const int* cpu_ids) {
    if (g_tables_state.load(std::memory_order_acquire) < 2) return nullptr;
    if (nthreads < 1 || nthreads > MAX_THREADS) return nullptr;
    Pool* P = new Pool();
    P->nthreads = nthreads;
    P->cpus.assign(cpu_ids, cpu_ids + nthreads);
    P->C = make_consts();
    if (const char* s = getenv("MOE_B12X_POOL_SPIN_US")) P->spin_ns = (int64_t)atoll(s) * 1000;
    if (const char* s = getenv("MOE_B12X_POOL_SPIN_HOT")) { P->spin_hot_mode = atoi(s); P->spin_hot = P->spin_hot_mode != 0; }
    if (const char* s = getenv("MOE_B12X_PREFETCH")) g_prefetch = std::max(0, std::min(8, atoi(s)));
    if (const char* s = getenv("MOE_B12X_PREFETCH_HINT")) g_prefetch_hint = std::max(0, std::min(2, atoi(s)));
    if (const char* s = getenv("MOE_B12X_PREFETCH_NEXT")) g_prefetch_next = atoi(s) != 0;
    if (const char* s = getenv("MOE_B12X_FAST_BF16")) g_fast_bf16 = atoi(s) != 0;
    if (const char* s = getenv("MOE_B12X_OPT_SCALE_BCAST")) g_scale_bcast = atoi(s) != 0;
    if (const char* s = getenv("MOE_B12X_OPT_FC1_2ROW")) g_fc1_2row = atoi(s) != 0;
    if (const char* s = getenv("MOE_B12X_OPT_LOCAL_ACT_MAX")) g_local_act_max = std::max(0, std::min(8, atoi(s)));
    if (const char* s = getenv("MOE_B12X_OPT_PF_MODE")) g_pf_mode = std::max(0, std::min(2, atoi(s)));
    if (const char* s = getenv("MOE_B12X_OPT_FUSE_W13")) g_fuse_w13 = atoi(s) != 0;
    // Keep unused decode_2blocks_bf16 & g_use_vpermw warning-free
    (void)&decode_2blocks_bf16;
    (void)g_use_vpermw;
    P->x_cap = 256;
    P->X = (XPrep*)big_alloc((int64_t)P->x_cap * sizeof(XPrep));
    for (int b = 0; b < 2; ++b) {
        P->proj[b] = (uint16_t*)big_alloc((int64_t)MAX_M * N13 * sizeof(uint16_t));
        P->Y[b] = (YPrep*)big_alloc((int64_t)MAX_M * sizeof(YPrep));
    }
    for (int t = 0; t < nthreads; ++t) P->threads.emplace_back(worker_main, P, t);
    return P;
}

void moe_b12x_pool_destroy(void* pool) {
    Pool* P = (Pool*)pool;
    if (!P) return;
    P->stop.store(true, std::memory_order_seq_cst);
    P->wake_seq.fetch_add(1, std::memory_order_seq_cst);
    futex_wake_all(&P->wake_seq);
    for (auto& th : P->threads) th.join();
    big_free(P->X, (int64_t)P->x_cap * sizeof(XPrep));
    for (int b = 0; b < 2; ++b) {
        big_free(P->proj[b], (int64_t)MAX_M * N13 * sizeof(uint16_t));
        big_free(P->Y[b], (int64_t)MAX_M * sizeof(YPrep));
    }
    delete P;
}

// n_experts experts (records[e] = the slice record), m_per_expert[e] tokens each; token_idx / pair_weight / out_row
// concatenated in pair order; n_tokens prepared activations aq [n_tokens][K1] e4m3, as [n_tokens][K1 / 32] ue8m0
// (b12x's rows quant); out: bf16 rows (out_row[p] * out_stride) = route_output rows. Optional test outputs:
// proj_out [pairs][N13] bf16, inter_q_out [pairs][INTER_R] e4m3, inter_s_out [pairs][INTER_R / 32] bytes. Blocking; 0 on success.
int moe_b12x_experts_forward(void* pool, int n_experts, const uint8_t* const* records, const int* m_per_expert,
                             const int* token_idx, const float* pair_weight, const int* out_row, int n_tokens,
                             const uint8_t* aq, const uint8_t* as, uint16_t* out, int64_t out_stride, float vs1,
                             float vs2, uint16_t* proj_out, uint8_t* inter_q_out, uint8_t* inter_s_out) {
    Pool* P = (Pool*)pool;
    if (!P || n_experts < 0) return -1;
    for (int e = 0; e < n_experts; ++e)
        if (m_per_expert[e] < 1 || m_per_expert[e] > MAX_M) return -2;
    if (P->prefetch_inflight) moe_b12x_pool_prefetch_finish(pool);
    if (n_tokens > P->x_cap) {
        big_free(P->X, (int64_t)P->x_cap * sizeof(XPrep));
        P->x_cap = n_tokens;
        P->X = (XPrep*)big_alloc((int64_t)P->x_cap * sizeof(XPrep));
        if (!P->X) return -3;
    }
    const int* tok_off_ptr = nullptr;
    if (n_experts < 255) {
        P->tok_off_buf[0] = 0;
        for (int e = 0; e < n_experts; ++e) P->tok_off_buf[e + 1] = P->tok_off_buf[e] + m_per_expert[e];
        tok_off_ptr = P->tok_off_buf;
    } else {
        P->tok_off_storage.assign(n_experts + 1, 0);
        for (int e = 0; e < n_experts; ++e) P->tok_off_storage[e + 1] = P->tok_off_storage[e] + m_per_expert[e];
        tok_off_ptr = P->tok_off_storage.data();
    }
    Job& J = P->job;
    J = Job();
    J.n_experts = n_experts;
    J.records = records;
    J.m_per_expert = m_per_expert;
    J.tok_off = tok_off_ptr;
    J.token_idx = token_idx;
    J.pair_weight = pair_weight;
    J.out_row = out_row;
    J.n_tokens = n_tokens;
    J.aq = aq;
    J.as = as;
    J.out = out;
    J.out_stride = out_stride;
    J.vs1 = vs1;
    J.vs2 = vs2;
    J.proj_out = proj_out;
    J.inter_q_out = inter_q_out;
    J.inter_s_out = inter_s_out;
    P->done.store(0, std::memory_order_release);
    pool_kick(*P);
    while (P->done.load(std::memory_order_acquire) < P->nthreads) _mm_pause();
    return 0;
}

// The prefetch job (11-02): the workers stream their own row shares of n records (the next layer's predicted misses)
// into their L2 while the pool would otherwise idle. _start returns at once (the main thread keeps polling its
// mailboxes); _finish ends it early if it still runs and collects it - experts_forward calls _finish itself when a
// prefetch is in flight. Records = pointers into the pinned store. 0 on success.
int moe_b12x_pool_prefetch_start(void* pool, int n_records, const uint8_t* const* records) {
    Pool* P = (Pool*)pool;
    if (!P || n_records < 1) return -1;
    if (P->prefetch_inflight) moe_b12x_pool_prefetch_finish(pool);
    Job& J = P->job;
    J = Job();
    J.kind = 1;
    J.n_experts = n_records;
    J.records = records;
    P->prefetch_abort.store(0, std::memory_order_release);
    P->done.store(0, std::memory_order_release);
    P->prefetch_inflight = true;
    pool_kick(*P);
    return 0;
}

int moe_b12x_pool_prefetch_finish(void* pool) {
    Pool* P = (Pool*)pool;
    if (!P) return -1;
    if (!P->prefetch_inflight) return 0;
    P->prefetch_abort.store(1, std::memory_order_release);
    while (P->done.load(std::memory_order_acquire) < P->nthreads) _mm_pause();
    P->prefetch_inflight = false;
    P->prefetch_abort.store(0, std::memory_order_release);
    return 0;
}

// statistics since the last reset: out[0] FC2 blocks, out[1] FC2 blocks through the general path, out[2..5] worker
// 0's TSC cycles in prepare / FC1 / activation / FC2 (barrier waits included); reset != 0 clears them
void moe_b12x_pool_stats(void* pool, int64_t* out, int reset) {
    Pool* P = (Pool*)pool;
    if (!P) return;
    int64_t blocks = 0, general = 0, q0 = 0;
    for (int t = 0; t < P->nthreads; ++t) { blocks += P->stats[t].fc2_blocks; general += P->stats[t].fc2_general; q0 += P->stats[t].fc2_q0; }
    out[0] = blocks;
    out[1] = general;
    for (int i = 0; i < 4; ++i) out[2 + i] = P->stats[0].cyc[i];
    out[6] = q0 * 4;   // in row-blocks, like out[0] / out[1]
    out[7] = g_prefetch_done.load(std::memory_order_relaxed);   // worker prefetch passes completed (not aborted)
    if (reset) {
        for (int t = 0; t < P->nthreads; ++t) P->stats[t] = Pool::Stats();
        g_prefetch_done.store(0, std::memory_order_relaxed);
    }
}

// the scalar reference for one (token, expert) pair: proj [N13] bf16, q [INTER_R], sbytes [INTER_R / 32], out [K1] bf16
int moe_b12x_reference_pair(const uint8_t* record, const uint8_t* aq, const uint8_t* as, float weight, float vs1,
                            float vs2, uint16_t* proj, uint8_t* q, uint8_t* sbytes, uint16_t* out) {
    if (g_tables_state.load(std::memory_order_acquire) < 2) return -1;
    ref_fc1(record, aq, as, vs1, proj);
    ref_act(proj, q, sbytes);
    ref_fc2(record, q, sbytes, vs2 * weight, out);
    return 0;
}

// b12x's MXFP8 rows quant (quantize_mxfp8_rows_cute, linear order): bf16 [n][K1] -> codes + scale bytes.
// zero_byte: the scale byte written for an all-zero group (0 on the <= 8-row specialization, 127 above it)
void moe_b12x_rows_quant(const uint16_t* x, int n, uint8_t* q, uint8_t* s, int zero_byte) {
    init_static_tables();
    for (int t = 0; t < n; ++t) {
        for (int b = 0; b < B1; ++b) {
            float amax = 0.0f;
            float v[32];
            for (int i = 0; i < 32; ++i) {
                v[i] = bf16_to_f32(x[(int64_t)t * K1 + b * 32 + i]);
                amax = fmaxf(amax, fabsf(v[i]));
            }
            uint32_t byte = pow2_ceil_byte(amax * INV_FP8_MAX);
            if (amax == 0.0f) byte = (uint32_t)zero_byte;
            const float inv = g_inv[byte];
            s[(int64_t)t * B1 + b] = (uint8_t)byte;
            for (int i = 0; i < 32; ++i) q[(int64_t)t * K1 + b * 32 + i] = f32_to_e4m3_rne(v[i] * inv);
        }
    }
}

}  // extern "C"
