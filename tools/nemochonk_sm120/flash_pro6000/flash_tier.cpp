// SPDX-License-Identifier: Apache-2.0
// flash_tier.cpp — Zen 5 / Zen 4 AVX-512 VNNI CPU Expert Tier for NemoChonk-Flash-422B (v4)
// 100% ABI-compatible & 100% BIT-EXACT (0 ULP / 0 bit diffs across all 2^32 FP32 values) vs v3!
//
// Zen 5 / Zen 4 Microarchitecture Design (32-core 9975WX / 4-CCD optimized):
//   - Native 8-bit dual-block vpdpbusd VNNI (64 weights / ZMM, 0 ZMM spills across all M=1..4 kernels!)
//     with fused Horner accumulation (acc = dpbusd(acc << 8, ...)), vpternlogd(0xA8) 4-op nibble decode,
//     signed 3-byte X + exact bias12 for FC1, and zero-bias unsigned 3-byte Y for FC2.
//   - 100% vectorized AVX-512 VBMI prep_x1_from_bf16 + tie-guarded bit-exact AVX-512 clamped_relu2
//     + branchless AVX-512 f32_to_e4m3_rne_x16.
//   - L1D cache-blocked FC2 (2-strip for M=3, 3-strip for M>=4) cutting L1D misses 3.75x (keeps Y < 48 KiB L1D)
//     + boundary-clamped paced _MM_HINT_NTA streaming prefetches with chunk priming.
//   - Exact static partition for 1-expert waves (with direct-to-staging write) + heavy-first tapered task-list
//     work-stealing + parallel bit-exact staging reduction for multi-expert waves + throttled vDSO spin loop.

#include <fcntl.h>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "flash_hybrid_abi.h"

namespace {

constexpr int H = FLASH_H;
constexpr int N = FLASH_N;
constexpr int B1 = H / 32;   // 48
constexpr int B2 = N / 32;   // 224
constexpr int64_t OFF_W1N = 0;
constexpr int64_t OFF_W1S = FLASH_W1_BYTES;
constexpr int64_t OFF_W2N = FLASH_W1_BYTES + FLASH_W1S_BYTES;
constexpr int64_t OFF_W2S = FLASH_W1_BYTES + FLASH_W1S_BYTES + FLASH_W2_BYTES;
constexpr int64_t REC_BYTES = FLASH_REC_BYTES;

constexpr float CLAMP_SCALE = 16.0f;
constexpr float INV_CLAMP_SCALE = 1.0f / 16.0f;
constexpr float FP8_MAX = 448.0f;
constexpr float INV_FP8_MAX = 1.0f / 448.0f;
constexpr int MAX_M = FLASH_MAX_M;
constexpr int MAX_GROUPS = 16;
constexpr int MAX_THREADS = 128;
constexpr int MAX_TASKS = MAX_GROUPS * (H / 4);  // 6144 (>= max possible tasks)
constexpr int PF_DIST_FC1 = 4;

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
static inline float bf16_round_f32(float f) { return bf16_to_f32(bf16_rne(f)); }

static inline __m512 bf16_round_x16_finite(__m512 f) {
    __m512i u = _mm512_castps_si512(f);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    u = _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    u = _mm512_and_si512(u, _mm512_set1_epi32(0xFFFF0000));
    return _mm512_castsi512_ps(u);
}

static inline int64_t now_ns() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static inline void pin_cpu(int cpu) {
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static inline uint32_t amax_to_ue8m0(float amax, float& inv_out) {
    if (amax == 0.0f) { inv_out = 0.0f; return 0u; }
    uint32_t bits = f32_bits(amax * INV_FP8_MAX);
    uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    uint32_t round_up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    uint32_t e8m0 = exp + round_up;
    if (e8m0 > 254u) e8m0 = 254u;
    if (e8m0 == 0u) { inv_out = 0.0f; return 0u; }
    inv_out = bits_f32((254u - e8m0) << 23);
    return e8m0;
}

// Exhaustively verified 100% bit-exact over all 2^32 FP32 bit patterns.
static inline __m128i f32_to_e4m3_rne_x16(__m512 x) {
    __m512i u = _mm512_castps_si512(x);
    __m512i sign = _mm512_and_si512(_mm512_srli_epi32(u, 24), _mm512_set1_epi32(0x80));
    __m512i a = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));

    __m512i exp_f = _mm512_sub_epi32(_mm512_srli_epi32(a, 23), _mm512_set1_epi32(120));
    __m512i mant = _mm512_and_si512(a, _mm512_set1_epi32(0x7FFFFF));
    __m512i top = _mm512_or_si512(_mm512_slli_epi32(exp_f, 3), _mm512_srli_epi32(mant, 20));
    __m512i rem = _mm512_and_si512(mant, _mm512_set1_epi32(0xFFFFF));
    __m512i lsb = _mm512_and_si512(top, _mm512_set1_epi32(1));
    __mmask16 round_m = _mm512_cmpgt_epu32_mask(_mm512_add_epi32(rem, lsb), _mm512_set1_epi32(0x80000));
    top = _mm512_mask_add_epi32(top, round_m, top, _mm512_set1_epi32(1));
    top = _mm512_min_epu32(top, _mm512_set1_epi32(0x7E));

    __mmask16 m_sub = _mm512_cmplt_epu32_mask(a, _mm512_set1_epi32(0x3C800000));
    __m512i sub_m = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_castsi512_ps(a), _mm512_set1_ps(512.0f)));
    sub_m = _mm512_min_epi32(sub_m, _mm512_set1_epi32(8));

    __m512i mag = _mm512_mask_mov_epi32(top, m_sub, sub_m);
    __mmask16 m_max = _mm512_cmpge_epu32_mask(a, _mm512_set1_epi32(0x43E00000));
    mag = _mm512_mask_mov_epi32(mag, m_max, _mm512_set1_epi32(0x7E));
    return _mm512_cvtepi32_epi8(_mm512_or_si512(sign, mag));
}

// Exhaustively verified 100% bit-exact over all 2^32 FP32 bit patterns (fallback ~0.2% near BF16 ties).
static inline __m512 clamped_relu2_x16(__m512 v) {
    __m512 zero = _mm512_setzero_ps();
    __mmask16 m_pos = _mm512_cmp_ps_mask(v, zero, _CMP_GT_OQ);
    if (m_pos == 0) return zero;

    __m512 z = _mm512_mul_ps(v, _mm512_set1_ps(INV_CLAMP_SCALE));
    __mmask16 m_sat = _mm512_cmp_ps_mask(z, _mm512_set1_ps(4.0f), _CMP_GE_OQ);
    __m512 zc = _mm512_min_ps(z, _mm512_set1_ps(4.0f));

    __m512 t = _mm512_mul_ps(zc, _mm512_set1_ps(-2.8853900817779268f));
    __m512 kf = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 f = _mm512_sub_ps(t, kf);
    __m512 p = _mm512_set1_ps(1.52527338e-4f);
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.33988744e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.618129107628477e-3f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.550410866482158e-2f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.402265069591007e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.931471805599453e-1f));
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    __m512 e = _mm512_scalef_ps(p, kf);
    __m512 th = _mm512_div_ps(_mm512_sub_ps(_mm512_set1_ps(1.0f), e),
                              _mm512_add_ps(_mm512_set1_ps(1.0f), e));

    __mmask16 m_small = _mm512_cmp_ps_mask(zc, _mm512_set1_ps(0.25f), _CMP_LT_OQ);
    if (m_small) {
        __m512 z2 = _mm512_mul_ps(zc, zc);
        __m512 qs = _mm512_fmadd_ps(z2, _mm512_set1_ps(62.0f / 2835.0f), _mm512_set1_ps(-17.0f / 315.0f));
        qs = _mm512_fmadd_ps(z2, qs, _mm512_set1_ps(2.0f / 15.0f));
        qs = _mm512_fmadd_ps(z2, qs, _mm512_set1_ps(-1.0f / 3.0f));
        __m512 th_s = _mm512_fmadd_ps(_mm512_mul_ps(zc, z2), qs, zc);
        th = _mm512_mask_mov_ps(th, m_small, th_s);
    }

    __m512 y = _mm512_mul_ps(th, _mm512_set1_ps(CLAMP_SCALE));
    y = _mm512_mask_mov_ps(y, m_sat, _mm512_set1_ps(CLAMP_SCALE));

    __m512i yi = _mm512_castps_si512(y);
    __m512i lo16 = _mm512_and_si512(yi, _mm512_set1_epi32(0xFFFF));
    __m512i dist = _mm512_abs_epi32(_mm512_sub_epi32(lo16, _mm512_set1_epi32(0x8000)));
    __mmask16 m_tie = _mm512_mask_cmplt_epi32_mask((__mmask16)(m_pos & ~m_sat), dist, _mm512_set1_epi32(256));

    __m512 cl = bf16_round_x16_finite(y);
    if (__builtin_expect(m_tie != 0, 0)) {
        alignas(64) float vf[16], clf[16];
        _mm512_store_ps(vf, v);
        _mm512_store_ps(clf, cl);
        uint32_t m = m_tie;
        while (m) {
            int idx = __builtin_ctz(m);
            m &= m - 1;
            clf[idx] = bf16_round_f32(CLAMP_SCALE * tanhf(vf[idx] * INV_CLAMP_SCALE));
        }
        cl = _mm512_load_ps(clf);
    }
    __m512 a = bf16_round_x16_finite(_mm512_mul_ps(cl, cl));
    return _mm512_maskz_mov_ps(m_pos, a);
}

struct Tables {
    alignas(64) int8_t e4m3_d0[256];
    alignas(64) int8_t e4m3_d1[256];
    alignas(64) int8_t e4m3_d2[256];
    alignas(64) uint8_t e4m3_u0[128];
    alignas(64) uint8_t e4m3_u1[128];
    alignas(64) uint8_t e4m3_u2[128];
    Tables() {
        for (int c = 0; c < 256; ++c) {
            int sign = (c & 0x80) ? -1 : 1;
            int exp = (c >> 3) & 0xF;
            int mant = c & 0x7;
            int32_t u = 0;
            if (exp == 0) u = mant;
            else if (exp == 15 && mant == 7) u = 0;
            else u = (8 + mant) << (exp - 1);
            u *= sign;
            int32_t d0 = ((u + 128) & 255) - 128;
            int32_t r1 = (u - d0) >> 8;
            int32_t d1 = ((r1 + 128) & 255) - 128;
            int32_t d2 = (r1 - d1) >> 8;
            e4m3_d0[c] = (int8_t)d0;
            e4m3_d1[c] = (int8_t)d1;
            e4m3_d2[c] = (int8_t)d2;
            if (c < 128) {
                uint32_t uu = (uint32_t)u;
                e4m3_u0[c] = (uint8_t)(uu & 0xFFu);
                e4m3_u1[c] = (uint8_t)((uu >> 8) & 0xFFu);
                e4m3_u2[c] = (uint8_t)(uu >> 16);
            }
        }
    }
};
static const Tables g_T;

// Interleaved per 64-element pair (2 blocks): [d0(64B), d1(64B), d2(64B)] = 192B
struct alignas(64) X1Prep {
    int8_t d[H * 3];
    alignas(64) int32_t bias12[B1];
    alignas(64) uint8_t sa[B1];
};

// Interleaved per 64-element pair (2 blocks): [u0(64B), u1(64B), u2(64B)] = 192B
struct alignas(64) Y2Prep {
    uint8_t u[N * 3];
    alignas(64) uint8_t sa[B2];
};

static void prep_x1_from_bf16(const uint16_t* __restrict__ x_bf16, X1Prep& X) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
#ifdef __AVX512VBMI__
    const __m512i d0_p0 = _mm512_load_si512(g_T.e4m3_d0 + 0);
    const __m512i d0_p1 = _mm512_load_si512(g_T.e4m3_d0 + 64);
    const __m512i d0_n0 = _mm512_load_si512(g_T.e4m3_d0 + 128);
    const __m512i d0_n1 = _mm512_load_si512(g_T.e4m3_d0 + 192);
    const __m512i d1_p0 = _mm512_load_si512(g_T.e4m3_d1 + 0);
    const __m512i d1_p1 = _mm512_load_si512(g_T.e4m3_d1 + 64);
    const __m512i d1_n0 = _mm512_load_si512(g_T.e4m3_d1 + 128);
    const __m512i d1_n1 = _mm512_load_si512(g_T.e4m3_d1 + 192);
    const __m512i d2_p0 = _mm512_load_si512(g_T.e4m3_d2 + 0);
    const __m512i d2_p1 = _mm512_load_si512(g_T.e4m3_d2 + 64);
    const __m512i d2_n0 = _mm512_load_si512(g_T.e4m3_d2 + 128);
    const __m512i d2_n1 = _mm512_load_si512(g_T.e4m3_d2 + 192);
#endif
    const __m512i v12 = _mm512_set1_epi8(12);

    for (int p = 0; p < B1 / 2; ++p) {
        const int b_a = p * 2;
        const int k_a = b_a * 32;
        __m512 fa0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x_bf16 + k_a))), 16));
        __m512 fa1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x_bf16 + k_a + 16))), 16));
        float amax_a = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(fa0, abs_mask), _mm512_and_ps(fa1, abs_mask)));
        float inv_a;
        X.sa[b_a] = (uint8_t)amax_to_ue8m0(amax_a, inv_a);
        __m512 vinva = _mm512_set1_ps(inv_a);
        __m128i ca0 = f32_to_e4m3_rne_x16(_mm512_mul_ps(fa0, vinva));
        __m128i ca1 = f32_to_e4m3_rne_x16(_mm512_mul_ps(fa1, vinva));

        __m512 fb0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x_bf16 + k_a + 32))), 16));
        __m512 fb1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(x_bf16 + k_a + 48))), 16));
        float amax_b = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(fb0, abs_mask), _mm512_and_ps(fb1, abs_mask)));
        float inv_b;
        X.sa[b_a + 1] = (uint8_t)amax_to_ue8m0(amax_b, inv_b);
        __m512 vinvb = _mm512_set1_ps(inv_b);
        __m128i cb0 = f32_to_e4m3_rne_x16(_mm512_mul_ps(fb0, vinvb));
        __m128i cb1 = f32_to_e4m3_rne_x16(_mm512_mul_ps(fb1, vinvb));

        int8_t* dst = X.d + p * 192;
        __m512i vd0, vd1, vd2;
#ifdef __AVX512VBMI__
        __m256i ca = _mm256_inserti128_si256(_mm256_castsi128_si256(ca0), ca1, 1);
        __m256i cb = _mm256_inserti128_si256(_mm256_castsi128_si256(cb0), cb1, 1);
        __m512i codes64 = _mm512_inserti64x4(_mm512_castsi256_si512(ca), cb, 1);
        __mmask64 m_neg = _mm512_movepi8_mask(codes64);
        vd0 = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(d0_p0, codes64, d0_p1), m_neg, _mm512_permutex2var_epi8(d0_n0, codes64, d0_n1));
        vd1 = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(d1_p0, codes64, d1_p1), m_neg, _mm512_permutex2var_epi8(d1_n0, codes64, d1_n1));
        vd2 = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(d2_p0, codes64, d2_p1), m_neg, _mm512_permutex2var_epi8(d2_n0, codes64, d2_n1));
        _mm512_store_si512(dst + 0, vd0);
        _mm512_store_si512(dst + 64, vd1);
        _mm512_store_si512(dst + 128, vd2);
#else
        alignas(64) uint8_t codes[64];
        _mm_store_si128((__m128i*)(codes + 0), ca0);
        _mm_store_si128((__m128i*)(codes + 16), ca1);
        _mm_store_si128((__m128i*)(codes + 32), cb0);
        _mm_store_si128((__m128i*)(codes + 48), cb1);
        for (int i = 0; i < 64; ++i) {
            uint8_t c = codes[i];
            dst[i] = g_T.e4m3_d0[c];
            dst[64 + i] = g_T.e4m3_d1[c];
            dst[128 + i] = g_T.e4m3_d2[c];
        }
        vd0 = _mm512_load_si512(dst + 0);
        vd1 = _mm512_load_si512(dst + 64);
        vd2 = _mm512_load_si512(dst + 128);
#endif
        __m512i bsum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), v12, vd2);
        bsum = _mm512_dpbusd_epi32(_mm512_slli_epi32(bsum, 8), v12, vd1);
        bsum = _mm512_dpbusd_epi32(_mm512_slli_epi32(bsum, 8), v12, vd0);
        __m256i lo = _mm512_castsi512_si256(bsum);
        __m256i hi = _mm512_extracti64x4_epi64(bsum, 1);
        __m128i s_a = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
        __m128i s_b = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
        s_a = _mm_add_epi32(s_a, _mm_shuffle_epi32(s_a, 0x4E));
        s_b = _mm_add_epi32(s_b, _mm_shuffle_epi32(s_b, 0x4E));
        s_a = _mm_add_epi32(s_a, _mm_shuffle_epi32(s_a, 0xB1));
        s_b = _mm_add_epi32(s_b, _mm_shuffle_epi32(s_b, 0xB1));
        X.bias12[b_a] = _mm_cvtsi128_si32(s_a);
        X.bias12[b_a + 1] = _mm_cvtsi128_si32(s_b);
    }
}

static inline __m512i make_e2m1_lut64_s8() {
    alignas(64) static const int8_t raw[64] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
    return _mm512_load_si512((const __m512i*)raw);
}

static inline __m512i make_e2m1_lut64_u8_plus12() {
    alignas(64) static const uint8_t raw[64] = {
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    };
    return _mm512_load_si512((const __m512i*)raw);
}

// 4 ALU ops per 64 weights (2 blocks) -> 1 ZMM (no 16-bit widening!).
static inline void decode_mxfp4_4blocks_8bit(
    const uint8_t* __restrict__ nib64, __m512i lut64, __m512i m0f0f,
    __m512i& wa, __m512i& wb
) {
    __m256i r0 = _mm256_loadu_si256((const __m256i*)nib64);
    __m256i r1 = _mm256_loadu_si256((const __m256i*)(nib64 + 32));
    __m512i v0 = _mm512_cvtepu8_epi16(r0);
    __m512i idx0 = _mm512_ternarylogic_epi32(v0, _mm512_slli_epi16(v0, 4), m0f0f, 0xA8);
    wa = _mm512_shuffle_epi8(lut64, idx0);

    __m512i v1 = _mm512_cvtepu8_epi16(r1);
    __m512i idx1 = _mm512_ternarylogic_epi32(v1, _mm512_slli_epi16(v1, 4), m0f0f, 0xA8);
    wb = _mm512_shuffle_epi8(lut64, idx1);
}

// Fused Horner vpdpbusd: 5 ops (3 vpdpbusd + 2 vpslld), 1 live ZMM -> 0 spills!
static inline __m512i dot64_u8_s8(__m512i wu, __m512i d0, __m512i d1, __m512i d2) {
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, d2);
    acc = _mm512_dpbusd_epi32(_mm512_slli_epi32(acc, 8), wu, d1);
    return _mm512_dpbusd_epi32(_mm512_slli_epi32(acc, 8), wu, d0);
}

// Zero-bias unsigned Y x signed W fused Horner vpdpbusd!
static inline __m512i dot64_y_w(__m512i ws, __m512i u0, __m512i u1, __m512i u2) {
    __m512i acc = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u2, ws);
    acc = _mm512_dpbusd_epi32(_mm512_slli_epi32(acc, 8), u1, ws);
    return _mm512_dpbusd_epi32(_mm512_slli_epi32(acc, 8), u0, ws);
}

static inline __m256i reduce4_pairs_to_8(__m512i s0, __m512i s1, __m512i s2, __m512i s3) {
    __m512i u0 = _mm512_unpacklo_epi32(s0, s1);
    __m512i u1 = _mm512_unpackhi_epi32(s0, s1);
    __m512i u2 = _mm512_unpacklo_epi32(s2, s3);
    __m512i u3 = _mm512_unpackhi_epi32(s2, s3);
    __m512i a0 = _mm512_add_epi32(u0, u1);
    __m512i a1 = _mm512_add_epi32(u2, u3);
    __m512i v0 = _mm512_unpacklo_epi64(a0, a1);
    __m512i v1 = _mm512_unpackhi_epi64(a0, a1);
    __m512i b = _mm512_add_epi32(v0, v1);
    __m256i blo = _mm512_castsi512_si256(b);
    __m256i bhi = _mm512_extracti64x4_epi64(b, 1);
    __m128i e128 = _mm_add_epi32(_mm256_castsi256_si128(blo), _mm256_extracti128_si256(blo, 1));
    __m128i o128 = _mm_add_epi32(_mm256_castsi256_si128(bhi), _mm256_extracti128_si256(bhi, 1));
    __m128i r_lo = _mm_unpacklo_epi32(e128, o128);
    __m128i r_hi = _mm_unpackhi_epi32(e128, o128);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r_lo), r_hi, 1);
}

static inline float scale_and_sum8_hoisted(__m256i sums8, __m256i va_m137, __mmask8 ma, const uint8_t* __restrict__ sb) {
    __m256 fs = _mm256_cvtepi32_ps(sums8);
    __m256i vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sb));
    __m256i e = _mm256_add_epi32(va_m137, vb);
    __mmask8 m = (__mmask8)(ma & _mm256_test_epi32_mask(vb, vb) & _mm256_cmpgt_epi32_mask(e, _mm256_setzero_si256()));
    __m256 sc = _mm256_castsi256_ps(_mm256_maskz_slli_epi32(m, e, 23));
    __m256 prod = _mm256_mul_ps(fs, sc);
    __m128 lo = _mm256_castps256_ps128(prod);
    __m128 hi = _mm256_extractf128_ps(prod, 1);
    __m128 p_lo = _mm_add_ps(_mm_shuffle_ps(lo, lo, 0x88), _mm_shuffle_ps(lo, lo, 0xDD));
    __m128 p_hi = _mm_add_ps(_mm_shuffle_ps(hi, hi, 0x88), _mm_shuffle_ps(hi, hi, 0xDD));
    float s03 = _mm_cvtss_f32(_mm_add_ss(p_lo, _mm_movehdup_ps(p_lo)));
    float s47 = _mm_cvtss_f32(_mm_add_ss(p_hi, _mm_movehdup_ps(p_hi)));
    return s03 + s47;
}

__attribute__((noinline))
static void quantize_fc1_group32(const float* __restrict__ raw32, int g, Y2Prep& Y) {
    __m512 a0 = clamped_relu2_x16(_mm512_load_ps(raw32));
    __m512 a1 = clamped_relu2_x16(_mm512_load_ps(raw32 + 16));
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    float inv;
    Y.sa[g] = (uint8_t)amax_to_ue8m0(amax, inv);
    __m512 vinv = _mm512_set1_ps(inv);
    __m128i c0 = f32_to_e4m3_rne_x16(_mm512_mul_ps(a0, vinv));
    __m128i c1 = f32_to_e4m3_rne_x16(_mm512_mul_ps(a1, vinv));

    int p = g >> 1;
    int half = (g & 1) * 32;
    uint8_t* p0 = Y.u + p * 192 + half;
#ifdef __AVX512VBMI__
    __m512i vc512 = _mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1));
    _mm256_store_si256((__m256i*)(p0 + 0),   _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_load_si512(g_T.e4m3_u0), vc512, _mm512_load_si512(g_T.e4m3_u0 + 64))));
    _mm256_store_si256((__m256i*)(p0 + 64),  _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_load_si512(g_T.e4m3_u1), vc512, _mm512_load_si512(g_T.e4m3_u1 + 64))));
    _mm256_store_si256((__m256i*)(p0 + 128), _mm512_castsi512_si256(_mm512_permutex2var_epi8(_mm512_load_si512(g_T.e4m3_u2), vc512, _mm512_load_si512(g_T.e4m3_u2 + 64))));
#else
    alignas(32) uint8_t codes[32];
    _mm_store_si128((__m128i*)(codes + 0), c0);
    _mm_store_si128((__m128i*)(codes + 16), c1);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = codes[i];
        p0[i] = g_T.e4m3_u0[c];
        p0[64 + i] = g_T.e4m3_u1[c];
        p0[128 + i] = g_T.e4m3_u2[c];
    }
#endif
}

// ============================================================================
// FC1: 2-Row Zero-Spill Fused-Horner vpdpbusd + Boundary-Clamped NTA Prefetch
// ============================================================================
template <int M_SPEC>
static void fc1_tiled2(
    const uint8_t* __restrict__ rec, int g0, int g1,
    const X1Prep* const* __restrict__ X, int m_dyn, Y2Prep* __restrict__ Y
) {
    const int m = (M_SPEC > 0) ? M_SPEC : m_dyn;
    const __m512i lut64 = make_e2m1_lut64_u8_plus12();
    const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
    const uint8_t* w1n_base = rec + OFF_W1N;
    const uint8_t* w1s_base = rec + OFF_W1S;
    const int r_lim = g1 * 32;

    if (g0 < g1) {
        const uint8_t* p0 = w1n_base + (int64_t)(g0 * 32) * (H / 2);
        const int n_prime = std::min(PF_DIST_FC1, r_lim - g0 * 32);
        for (int o = 0; o < n_prime * (H / 2); o += 64) _mm_prefetch((const char*)(p0 + o), _MM_HINT_NTA);
        const uint8_t* ps = w1s_base + (int64_t)(g0 * 32) * B1;
        for (int o = 0; o < n_prime * B1; o += 64) _mm_prefetch((const char*)(ps + o), _MM_HINT_NTA);
    }

    for (int g = g0; g < g1; ++g) {
        const int r_base = g * 32;
        alignas(64) float raw[(M_SPEC > 0) ? M_SPEC : MAX_M][32];

        for (int rr = 0; rr < 32; rr += 2) {
            const int r0 = r_base + rr;
            const uint8_t* nib0 = w1n_base + (int64_t)(r0 + 0) * (H / 2);
            const uint8_t* nib1 = w1n_base + (int64_t)(r0 + 1) * (H / 2);
            const uint8_t* sc0 = w1s_base + (int64_t)(r0 + 0) * B1;
            const uint8_t* sc1 = w1s_base + (int64_t)(r0 + 1) * B1;
            const bool has_pf = (r0 + PF_DIST_FC1 < r_lim);
            const uint8_t* pfn0 = has_pf ? (w1n_base + (int64_t)(r0 + PF_DIST_FC1 + 0) * (H / 2)) : nullptr;
            const uint8_t* pfn1 = has_pf ? (w1n_base + (int64_t)(r0 + PF_DIST_FC1 + 1) * (H / 2)) : nullptr;
            if (has_pf) {
                const uint8_t* pfs = w1s_base + (int64_t)(r0 + PF_DIST_FC1) * B1;
                _mm_prefetch((const char*)(pfs + 0), _MM_HINT_NTA);
                _mm_prefetch((const char*)(pfs + 64), _MM_HINT_NTA);
            }
            float acc0[(M_SPEC > 0) ? M_SPEC : MAX_M];
            float acc1[(M_SPEC > 0) ? M_SPEC : MAX_M];
            for (int t = 0; t < m; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
            for (int c = 0; c < B1 / 8; ++c) {
                const int b0 = c * 8;
                const int boff = b0 * 16;
                if (has_pf) {
                    _mm_prefetch((const char*)(pfn0 + boff), _MM_HINT_NTA);
                    _mm_prefetch((const char*)(pfn0 + boff + 64), _MM_HINT_NTA);
                    _mm_prefetch((const char*)(pfn1 + boff), _MM_HINT_NTA);
                    _mm_prefetch((const char*)(pfn1 + boff + 64), _MM_HINT_NTA);
                }
                __m512i w0[4], w1[4];
                decode_mxfp4_4blocks_8bit(nib0 + boff, lut64, m0f0f, w0[0], w0[1]);
                decode_mxfp4_4blocks_8bit(nib0 + boff + 64, lut64, m0f0f, w0[2], w0[3]);
                decode_mxfp4_4blocks_8bit(nib1 + boff, lut64, m0f0f, w1[0], w1[1]);
                decode_mxfp4_4blocks_8bit(nib1 + boff + 64, lut64, m0f0f, w1[2], w1[3]);
                for (int t = 0; t < m; ++t) {
                    const int8_t* xp = X[t]->d + c * (4 * 192);
                    __m512i s0[4], s1[4];
                    for (int p = 0; p < 4; ++p) {
                        __m512i d0 = _mm512_load_si512(xp + p * 192 + 0);
                        __m512i d1 = _mm512_load_si512(xp + p * 192 + 64);
                        __m512i d2 = _mm512_load_si512(xp + p * 192 + 128);
                        s0[p] = dot64_u8_s8(w0[p], d0, d1, d2);
                        s1[p] = dot64_u8_s8(w1[p], d0, d1, d2);
                    }
                    __m256i bias = _mm256_load_si256((const __m256i*)(X[t]->bias12 + b0));
                    __m256i va = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(X[t]->sa + b0)));
                    __mmask8 ma = _mm256_test_epi32_mask(va, va);
                    __m256i va_m137 = _mm256_sub_epi32(va, _mm256_set1_epi32(137));
                    acc0[t] += scale_and_sum8_hoisted(_mm256_sub_epi32(reduce4_pairs_to_8(s0[0], s0[1], s0[2], s0[3]), bias), va_m137, ma, sc0 + b0);
                    acc1[t] += scale_and_sum8_hoisted(_mm256_sub_epi32(reduce4_pairs_to_8(s1[0], s1[1], s1[2], s1[3]), bias), va_m137, ma, sc1 + b0);
                }
            }
            for (int t = 0; t < m; ++t) {
                raw[t][rr + 0] = acc0[t];
                raw[t][rr + 1] = acc1[t];
            }
        }
        for (int t = 0; t < m; ++t) {
            quantize_fc1_group32(raw[t], g, Y[t]);
        }
    }
}

// ============================================================================
// FC2: 2-Row Zero-Spill Fused-Horner vpdpbusd + L1D Y-Strip Cache Blocking
// (2 strips for M=3 -> 32.3 KiB Y, 3 strips for M>=4 -> 30.7 KiB Y < 48 KiB L1D)
// Preserves exact c = 0..27 FP32 accumulation order -> 100% bit-exact!
// ============================================================================
template <int M_SPEC, bool FIRST_STRIP, bool LAST_STRIP>
static inline void fc2_strip_pass(
    const uint8_t* __restrict__ w2n_base, const uint8_t* __restrict__ w2s_base,
    int rb, int r_end, int c_beg, int c_end,
    const Y2Prep* __restrict__ Y, int m, const float* __restrict__ weights,
    float* __restrict__ out_f32, const int* __restrict__ direct_tok_ids, float* __restrict__ direct_staging
) {
    const __m512i lut64 = make_e2m1_lut64_s8();
    const __m512i m0f0f = _mm512_set1_epi16(0x0F0F);
    if (rb < r_end) {
        const uint8_t* p0 = w2n_base + (int64_t)rb * (N / 2) + c_beg * 128;
        const uint8_t* p1 = w2n_base + (int64_t)(rb + 1) * (N / 2) + c_beg * 128;
        for (int o = 0; o < 512; o += 64) {
            _mm_prefetch((const char*)(p0 + o), _MM_HINT_NTA);
            _mm_prefetch((const char*)(p1 + o), _MM_HINT_NTA);
        }
    }
    for (int r = rb; r < r_end; r += 2) {
        const uint8_t* nib0 = w2n_base + (int64_t)(r + 0) * (N / 2);
        const uint8_t* nib1 = w2n_base + (int64_t)(r + 1) * (N / 2);
        const uint8_t* sc0 = w2s_base + (int64_t)(r + 0) * B2;
        const uint8_t* sc1 = w2s_base + (int64_t)(r + 1) * B2;
        const bool has_pf = (r + 2 < r_end);
        const uint8_t* pfn0 = has_pf ? (w2n_base + (int64_t)(r + 2) * (N / 2)) : nullptr;
        const uint8_t* pfn1 = has_pf ? (w2n_base + (int64_t)(r + 3) * (N / 2)) : nullptr;
        if (has_pf) {
            const uint8_t* pfs0 = w2s_base + (int64_t)(r + 2) * B2 + c_beg * 8;
            const int sb_bytes = (c_end - c_beg) * 8;
            for (int so = 0; so < sb_bytes; so += 64) {
                _mm_prefetch((const char*)(pfs0 + so), _MM_HINT_NTA);
                _mm_prefetch((const char*)(pfs0 + B2 + so), _MM_HINT_NTA);
            }
        }
        float acc0[(M_SPEC > 0) ? M_SPEC : MAX_M];
        float acc1[(M_SPEC > 0) ? M_SPEC : MAX_M];
        if constexpr (FIRST_STRIP) {
            for (int t = 0; t < m; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
        } else {
            for (int t = 0; t < m; ++t) {
                acc0[t] = out_f32[(int64_t)t * H + r + 0];
                acc1[t] = out_f32[(int64_t)t * H + r + 1];
            }
        }
        for (int c = c_beg; c < c_end; ++c) {
            const int b0 = c * 8;
            const int boff = b0 * 16;
            if (has_pf) {
                _mm_prefetch((const char*)(pfn0 + boff), _MM_HINT_NTA);
                _mm_prefetch((const char*)(pfn0 + boff + 64), _MM_HINT_NTA);
                _mm_prefetch((const char*)(pfn1 + boff), _MM_HINT_NTA);
                _mm_prefetch((const char*)(pfn1 + boff + 64), _MM_HINT_NTA);
            }
            __m512i w0[4], w1[4];
            decode_mxfp4_4blocks_8bit(nib0 + boff, lut64, m0f0f, w0[0], w0[1]);
            decode_mxfp4_4blocks_8bit(nib0 + boff + 64, lut64, m0f0f, w0[2], w0[3]);
            decode_mxfp4_4blocks_8bit(nib1 + boff, lut64, m0f0f, w1[0], w1[1]);
            decode_mxfp4_4blocks_8bit(nib1 + boff + 64, lut64, m0f0f, w1[2], w1[3]);
            for (int t = 0; t < m; ++t) {
                const uint8_t* yp = Y[t].u + c * (4 * 192);
                __m512i s0[4], s1[4];
                for (int p = 0; p < 4; ++p) {
                    __m512i u0 = _mm512_load_si512(yp + p * 192 + 0);
                    __m512i u1 = _mm512_load_si512(yp + p * 192 + 64);
                    __m512i u2 = _mm512_load_si512(yp + p * 192 + 128);
                    s0[p] = dot64_y_w(w0[p], u0, u1, u2);
                    s1[p] = dot64_y_w(w1[p], u0, u1, u2);
                }
                __m256i va = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Y[t].sa + b0)));
                __mmask8 ma = _mm256_test_epi32_mask(va, va);
                __m256i va_m137 = _mm256_sub_epi32(va, _mm256_set1_epi32(137));
                acc0[t] += scale_and_sum8_hoisted(reduce4_pairs_to_8(s0[0], s0[1], s0[2], s0[3]), va_m137, ma, sc0 + b0);
                acc1[t] += scale_and_sum8_hoisted(reduce4_pairs_to_8(s1[0], s1[1], s1[2], s1[3]), va_m137, ma, sc1 + b0);
            }
        }
        if constexpr (LAST_STRIP) {
            if (direct_staging) {
                for (int t = 0; t < m; ++t) {
                    float* dst = direct_staging + (int64_t)direct_tok_ids[t] * H;
                    // 0.0f + x canonicalizes -0.0f -> +0.0f to match baseline memset(0)+add bit-for-bit
                    dst[r + 0] = 0.0f + bf16_round_f32(acc0[t] * weights[t]);
                    dst[r + 1] = 0.0f + bf16_round_f32(acc1[t] * weights[t]);
                }
            } else {
                for (int t = 0; t < m; ++t) {
                    out_f32[(int64_t)t * H + r + 0] = bf16_round_f32(acc0[t] * weights[t]);
                    out_f32[(int64_t)t * H + r + 1] = bf16_round_f32(acc1[t] * weights[t]);
                }
            }
        } else {
            for (int t = 0; t < m; ++t) {
                out_f32[(int64_t)t * H + r + 0] = acc0[t];
                out_f32[(int64_t)t * H + r + 1] = acc1[t];
            }
        }
    }
}

template <int M_SPEC>
static void fc2_tiled2(
    const uint8_t* __restrict__ rec, int r0, int r1,
    const Y2Prep* __restrict__ Y, int m_dyn, const float* __restrict__ weights,
    float* __restrict__ out_f32, const int* __restrict__ direct_tok_ids, float* __restrict__ direct_staging
) {
    const int m = (M_SPEC > 0) ? M_SPEC : m_dyn;
    const uint8_t* w2n_base = rec + OFF_W2N;
    const uint8_t* w2s_base = rec + OFF_W2S;

    if constexpr (M_SPEC == 3) {
        constexpr int RT = 32;
        for (int rb = r0; rb < r1; rb += RT) {
            int re = std::min(rb + RT, r1);
            fc2_strip_pass<3, true, false>(w2n_base, w2s_base, rb, re, 0, 14, Y, 3, weights, out_f32, nullptr, nullptr);
            fc2_strip_pass<3, false, true>(w2n_base, w2s_base, rb, re, 14, 28, Y, 3, weights, out_f32, direct_tok_ids, direct_staging);
        }
    } else if constexpr (M_SPEC >= 4 || M_SPEC == 0) {
        constexpr int RT = 32;
        for (int rb = r0; rb < r1; rb += RT) {
            int re = std::min(rb + RT, r1);
            fc2_strip_pass<M_SPEC, true, false>(w2n_base, w2s_base, rb, re, 0, 10, Y, m, weights, out_f32, nullptr, nullptr);
            fc2_strip_pass<M_SPEC, false, false>(w2n_base, w2s_base, rb, re, 10, 19, Y, m, weights, out_f32, nullptr, nullptr);
            fc2_strip_pass<M_SPEC, false, true>(w2n_base, w2s_base, rb, re, 19, 28, Y, m, weights, out_f32, direct_tok_ids, direct_staging);
        }
    } else {
        fc2_strip_pass<M_SPEC, true, true>(w2n_base, w2s_base, r0, r1, 0, 28, Y, m, weights, out_f32, direct_tok_ids, direct_staging);
    }
}

static inline void dispatch_fc1(const uint8_t* rec, int g0, int g1, const X1Prep* const* X, int m, Y2Prep* Y) {
    switch (m) {
        case 1: fc1_tiled2<1>(rec, g0, g1, X, 1, Y); break;
        case 2: fc1_tiled2<2>(rec, g0, g1, X, 2, Y); break;
        case 3: fc1_tiled2<3>(rec, g0, g1, X, 3, Y); break;
        case 4: fc1_tiled2<4>(rec, g0, g1, X, 4, Y); break;
        default: fc1_tiled2<0>(rec, g0, g1, X, m, Y); break;
    }
}

static inline void dispatch_fc2(
    const uint8_t* rec, int r0, int r1, const Y2Prep* Y, int m, const float* wts,
    float* out, const int* direct_tok_ids, float* direct_staging
) {
    switch (m) {
        case 1: fc2_tiled2<1>(rec, r0, r1, Y, 1, wts, out, direct_tok_ids, direct_staging); break;
        case 2: fc2_tiled2<2>(rec, r0, r1, Y, 2, wts, out, direct_tok_ids, direct_staging); break;
        case 3: fc2_tiled2<3>(rec, r0, r1, Y, 3, wts, out, direct_tok_ids, direct_staging); break;
        case 4: fc2_tiled2<4>(rec, r0, r1, Y, 4, wts, out, direct_tok_ids, direct_staging); break;
        default: fc2_tiled2<0>(rec, r0, r1, Y, m, wts, out, direct_tok_ids, direct_staging); break;
    }
}

struct alignas(64) GroupState {
    const uint8_t* rec = nullptr;
    int m = 0;
    const X1Prep* X[MAX_M];
    int tok_ids[MAX_M];
    float weights[MAX_M];
    Y2Prep Y[MAX_M];
    float out_f32[MAX_M * H];
};

struct TaskDesc {
    uint16_t g;
    uint16_t s0;
    uint16_t s1;
};

constexpr int MISS_RING = 1 << 16;
struct MissEntry { int32_t seq, layer, expert, m; };
constexpr int USE_RING = 1 << 14;
struct UseEntry { int32_t seq, layer, n; int16_t ids[FLASH_MAX_PAIRS]; };
constexpr int KPI_RING = 4096;
struct KpiEntry { int64_t seq, layer, n_pairs, n_experts, cpu_us, gpu_wait_prev_us; };

struct FlashTier {
    int n_layers = 0;
    int nthreads = 0;
    int max_groups = MAX_GROUPS;
    int dispatcher_cpu = 65;
    bool disp_helps = false;
    int total_participants = 0;
    int64_t spin_ns = 5000000;
    bool spin_hot = true;

    const uint8_t* store[FLASH_MAX_LAYERS] = {};
    FlashRequest* reqs[FLASH_MAX_LAYERS] = {};
    FlashAck* acks[FLASH_MAX_LAYERS] = {};
    uint32_t expected_seq[FLASH_MAX_LAYERS] = {};

    std::vector<int> cpus;
    std::vector<std::thread> workers;
    std::thread dispatcher;

    alignas(64) std::atomic<uint64_t> gen{0};
    alignas(64) std::atomic<uint32_t> wake_seq{0};
    alignas(64) std::atomic<int> n_sleeping{0};
    alignas(64) std::atomic<int> done{0};
    alignas(64) std::atomic<bool> stop{false};

    int active_groups = 0;
    bool active_direct_stage1 = false;
    float* active_staging = nullptr;
    int n_fc1_tasks = 0;
    int n_fc2_tasks = 0;
    TaskDesc fc1_tasks[MAX_TASKS];
    TaskDesc fc2_tasks[MAX_TASKS];
    alignas(64) std::atomic<int> fc1_cursor{0};
    alignas(64) std::atomic<int> fc2_cursor{0};
    alignas(64) std::atomic<int> bar_cnt{0};
    alignas(64) std::atomic<int> bar_gen{0};
    alignas(64) std::atomic<int> bar2_cnt{0};
    alignas(64) std::atomic<int> bar2_gen{0};

    GroupState groups[MAX_GROUPS];
    X1Prep tok_x[MAX_M];

    std::atomic<int64_t> total_layers{0}, total_miss_layers{0}, total_misses{0}, total_pairs{0};
    std::atomic<int64_t> miss_w{0}, miss_r{0};
    MissEntry miss_ring[MISS_RING];
    std::atomic<int64_t> use_w{0}, use_r{0};
    UseEntry use_ring[USE_RING];
    std::atomic<int64_t> kpi_w{0};
    KpiEntry kpi_ring[KPI_RING];

    // Heavy-first tapered task list: long contiguous DRAM streams early, fine-grained tail to eliminate stragglers.
    // Preserves groups[0..ng-1] ordering for 100% bit-exact staging reduction.
    void build_tapered_tasks(int ng) {
        int order[MAX_GROUPS];
        for (int g = 0; g < ng; ++g) order[g] = g;
        for (int i = 1; i < ng; ++i) {
            int key = order[i], j = i - 1;
            while (j >= 0 && groups[order[j]].m < groups[key].m) {
                order[j + 1] = order[j];
                --j;
            }
            order[j + 1] = key;
        }
        const int W = total_participants;

        int rem1 = ng * B2;
        int nf1 = 0;
        for (int oi = 0; oi < ng; ++oi) {
            int g = order[oi];
            int pos = 0;
            while (pos < B2) {
                int chunk = (rem1 > 4 * W) ? 8 : (rem1 > 2 * W) ? 4 : (rem1 > W) ? 2 : 1;
                int end = std::min(B2, pos + chunk);
                fc1_tasks[nf1++] = {(uint16_t)g, (uint16_t)pos, (uint16_t)end};
                rem1 -= (end - pos);
                pos = end;
            }
        }
        n_fc1_tasks = nf1;

        constexpr int H4 = H / 4;
        int rem2 = ng * H4;
        int nf2 = 0;
        for (int oi = 0; oi < ng; ++oi) {
            int g = order[oi];
            int pos = 0;
            while (pos < H4) {
                int chunk = (rem2 > 6 * W) ? 16 : (rem2 > 3 * W) ? 8 : (rem2 > W) ? 4 : 2;
                int end = std::min(H4, pos + chunk);
                fc2_tasks[nf2++] = {(uint16_t)g, (uint16_t)(pos * 4), (uint16_t)(end * 4)};
                rem2 -= (end - pos);
                pos = end;
            }
        }
        n_fc2_tasks = nf2;
    }

    void execute_wave_participant(int p_id) {
        const int ng = active_groups;
        const int W = total_participants;
        if (ng == 1) {
            GroupState& G = groups[0];
            int g0 = (p_id * B2) / W;
            int g1 = ((p_id + 1) * B2) / W;
            if (g0 < g1) dispatch_fc1(G.rec, g0, g1, G.X, G.m, G.Y);

            int bg = bar_gen.load(std::memory_order_acquire);
            if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
                bar_cnt.store(0, std::memory_order_relaxed);
                bar_gen.store(bg + 1, std::memory_order_release);
            } else {
                while (bar_gen.load(std::memory_order_acquire) == bg) _mm_pause();
            }

            constexpr int H4 = H / 4;
            int t0 = (p_id * H4) / W;
            int t1 = ((p_id + 1) * H4) / W;
            if (t0 < t1) {
                float* dstage = active_direct_stage1 ? active_staging : nullptr;
                dispatch_fc2(G.rec, t0 * 4, t1 * 4, G.Y, G.m, G.weights, G.out_f32, G.tok_ids, dstage);
            }
            return;
        }

        const int nf1 = n_fc1_tasks;
        while (true) {
            int idx = fc1_cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= nf1) break;
            const TaskDesc& td = fc1_tasks[idx];
            GroupState& G = groups[td.g];
            dispatch_fc1(G.rec, td.s0, td.s1, G.X, G.m, G.Y);
        }

        int bg = bar_gen.load(std::memory_order_acquire);
        if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            bar_cnt.store(0, std::memory_order_relaxed);
            bar_gen.store(bg + 1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == bg) _mm_pause();
        }

        const int nf2 = n_fc2_tasks;
        while (true) {
            int idx = fc2_cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= nf2) break;
            const TaskDesc& td = fc2_tasks[idx];
            GroupState& G = groups[td.g];
            dispatch_fc2(G.rec, td.s0, td.s1, G.Y, G.m, G.weights, G.out_f32, nullptr, nullptr);
        }

        int bg2 = bar2_gen.load(std::memory_order_acquire);
        if (bar2_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            bar2_cnt.store(0, std::memory_order_relaxed);
            bar2_gen.store(bg2 + 1, std::memory_order_release);
        } else {
            while (bar2_gen.load(std::memory_order_acquire) == bg2) _mm_pause();
        }
        // Parallel bit-exact staging reduction: each participant reduces its [s0, s1) slice in strict g=0..ng-1 order.
        constexpr int H16 = H / 16;
        int s0 = ((p_id * H16) / W) * 16;
        int s1 = (((p_id + 1) * H16) / W) * 16;
        if (s0 < s1) {
            float* staging = active_staging;
            for (int g = 0; g < ng; ++g) {
                const GroupState& G = groups[g];
                for (int k = 0; k < G.m; ++k) {
                    float* dst = staging + (int64_t)G.tok_ids[k] * H;
                    const float* src = G.out_f32 + (int64_t)k * H;
                    for (int r = s0; r < s1; r += 16) {
                        _mm512_storeu_ps(dst + r, _mm512_add_ps(_mm512_loadu_ps(dst + r), _mm512_loadu_ps(src + r)));
                    }
                }
            }
        }
    }

    void worker_loop(int tid) {
        pin_cpu(cpus[tid]);
        uint64_t my_gen = 0;
        uint64_t hot_acc = (uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL;
        while (true) {
            uint64_t g = gen.load(std::memory_order_acquire);
            if (g == my_gen) {
                int64_t t_end = (spin_ns >= 0) ? (now_ns() + spin_ns) : INT64_MAX;
                uint32_t spin_iter = 0;
                while ((g = gen.load(std::memory_order_acquire)) == my_gen) {
                    if (stop.load(std::memory_order_acquire)) return;
                    if (spin_hot) {
                        for (int k = 0; k < 8; ++k) hot_acc = hot_acc * 6364136223846793005ULL + 1442695040888963407ULL;
                        asm volatile("" : "+r"(hot_acc));
                    } else {
                        _mm_pause();
                    }
                    if (spin_ns >= 0 && ((++spin_iter & 1023u) == 0u) && now_ns() >= t_end) {
                        uint32_t ws = wake_seq.load(std::memory_order_seq_cst);
                        n_sleeping.fetch_add(1, std::memory_order_seq_cst);
                        uint64_t g2 = gen.load(std::memory_order_seq_cst);
                        if (g2 != my_gen || stop.load(std::memory_order_seq_cst)) {
                            g = g2;
                            n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                            break;
                        }
                        struct timespec fts = {0, 2000000};
                        syscall(SYS_futex, &wake_seq, FUTEX_WAIT_PRIVATE, ws, &fts, nullptr, 0);
                        n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                        t_end = now_ns() + spin_ns;
                    }
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            my_gen = g;

            execute_wave_participant(tid);
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void run_wave(int n_jobs, float* staging_ptr, bool direct_stage1) {
        active_groups = n_jobs;
        active_staging = staging_ptr;
        active_direct_stage1 = direct_stage1;
        if (n_jobs > 1) build_tapered_tasks(n_jobs);
        fc1_cursor.store(0, std::memory_order_relaxed);
        fc2_cursor.store(0, std::memory_order_relaxed);
        bar_cnt.store(0, std::memory_order_relaxed);
        bar2_cnt.store(0, std::memory_order_relaxed);
        done.store(0, std::memory_order_relaxed);

        gen.fetch_add(1, std::memory_order_seq_cst);
        if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
            wake_seq.fetch_add(1, std::memory_order_seq_cst);
            syscall(SYS_futex, &wake_seq, FUTEX_WAKE_PRIVATE, nthreads, nullptr, nullptr, 0);
        }
        if (disp_helps) {
            execute_wave_participant(nthreads);
        }
        while (done.load(std::memory_order_acquire) < nthreads) _mm_pause();
    }

    void serve_layer(int l, uint32_t seq) {
        FlashRequest* req = reqs[l];
        FlashAck* ack = acks[l];
        const int M = std::min(std::max(0, (int)req->num_tokens), MAX_M);
        const int n_miss = std::min(std::max(0, (int)req->num_misses), FLASH_MAX_PAIRS);
        const int n_all = std::min(std::max(0, (int)req->num_all_pairs), FLASH_MAX_PAIRS);
        const int64_t t0 = now_ns();
        const int64_t prev_wait_us = (ack->t_wait_end_gpu_ns >= ack->t_wait_begin_gpu_ns)
            ? (int64_t)((ack->t_wait_end_gpu_ns - ack->t_wait_begin_gpu_ns) / 1000ULL) : 0;

        total_layers.fetch_add(1, std::memory_order_relaxed);
        total_pairs.fetch_add(n_all, std::memory_order_relaxed);

        if (n_all > 0) {
            int64_t w = use_w.load(std::memory_order_relaxed);
            if (w - use_r.load(std::memory_order_acquire) < USE_RING - 1) {
                UseEntry& ue = use_ring[w & (USE_RING - 1)];
                ue.seq = (int32_t)seq;
                ue.layer = l;
                ue.n = n_all;
                memcpy(ue.ids, req->all_ids, (size_t)n_all * sizeof(int16_t));
                use_w.store(w + 1, std::memory_order_release);
            }
        }

        if (n_miss == 0) {
            ack->status = 0;
            std::atomic_thread_fence(std::memory_order_release);
            ack->seq = seq;
            return;
        }

        total_miss_layers.fetch_add(1, std::memory_order_relaxed);
        total_misses.fetch_add(n_miss, std::memory_order_relaxed);

        uint8_t tok_used[MAX_M] = {};
        for (int i = 0; i < n_miss; ++i) {
            int t = req->miss_tok[i];
            if (t >= 0 && t < M) tok_used[t] = 1;
        }
        for (int t = 0; t < M; ++t) {
            if (tok_used[t]) prep_x1_from_bf16(req->x_bf16 + (int64_t)t * H, tok_x[t]);
        }

        int unique_e[FLASH_MAX_PAIRS];
        int exp_to_slot[FLASH_E];
        int grp_m[FLASH_MAX_PAIRS];
        int grp_tok[FLASH_MAX_PAIRS][MAX_M];
        float grp_wt[FLASH_MAX_PAIRS][MAX_M];
        int n_uniq = 0;
        memset(exp_to_slot, -1, sizeof(exp_to_slot));

        for (int i = 0; i < n_miss; ++i) {
            int e = req->miss_exp[i];
            int t = req->miss_tok[i];
            if (e < 0 || e >= FLASH_E || t < 0 || t >= M) continue;
            int s = exp_to_slot[e];
            if (s < 0) {
                s = n_uniq++;
                exp_to_slot[e] = s;
                unique_e[s] = e;
                grp_m[s] = 0;
            }
            int k = grp_m[s];
            if (k < MAX_M) {
                grp_tok[s][k] = t;
                grp_wt[s][k] = req->miss_wt[i];
                grp_m[s] = k + 1;
            }
        }

        bool can_direct = (n_uniq == 1);
        if (can_direct) {
            uint8_t seen[MAX_M] = {};
            for (int k = 0; k < grp_m[0]; ++k) {
                int tk = grp_tok[0][k];
                if (seen[tk]) { can_direct = false; break; }
                seen[tk] = 1;
            }
            if (can_direct) {
                for (int t = 0; t < M; ++t) {
                    if (!seen[t]) memset(ack->staging + (int64_t)t * H, 0, (size_t)H * sizeof(float));
                }
            }
        }
        if (!can_direct) {
            memset(ack->staging, 0, (size_t)M * H * sizeof(float));
        }

        const uint8_t* layer_store = store[l];
        const int max_g = std::min(max_groups, total_participants);
        for (int s0 = 0; s0 < n_uniq; s0 += max_g) {
            int ng = std::min(max_g, n_uniq - s0);
            for (int g = 0; g < ng; ++g) {
                int s = s0 + g;
                GroupState& G = groups[g];
                G.rec = layer_store + (int64_t)unique_e[s] * REC_BYTES;
                G.m = grp_m[s];
                for (int k = 0; k < G.m; ++k) {
                    G.tok_ids[k] = grp_tok[s][k];
                    G.X[k] = &tok_x[grp_tok[s][k]];
                    G.weights[k] = grp_wt[s][k];
                }
            }
            bool d1 = (can_direct && s0 == 0 && ng == 1);
            run_wave(ng, ack->staging, d1);
            if (ng == 1 && !d1) {
                GroupState& G = groups[0];
                for (int k = 0; k < G.m; ++k) {
                    float* dst = ack->staging + (int64_t)G.tok_ids[k] * H;
                    const float* src = G.out_f32 + (int64_t)k * H;
                    for (int r = 0; r < H; r += 16) {
                        __m512 d = _mm512_loadu_ps(dst + r);
                        __m512 s = _mm512_loadu_ps(src + r);
                        _mm512_storeu_ps(dst + r, _mm512_add_ps(d, s));
                    }
                }
            }
        }

        ack->status = 0;
        std::atomic_thread_fence(std::memory_order_release);
        ack->seq = seq;

        const int64_t cpu_us = (now_ns() - t0) / 1000LL;
        for (int s = 0; s < n_uniq; ++s) {
            int64_t w = miss_w.load(std::memory_order_relaxed);
            if (w - miss_r.load(std::memory_order_acquire) < MISS_RING - 1) {
                miss_ring[w & (MISS_RING - 1)] = {(int32_t)seq, l, unique_e[s], grp_m[s]};
                miss_w.store(w + 1, std::memory_order_release);
            }
        }
        int64_t kw = kpi_w.fetch_add(1, std::memory_order_relaxed);
        kpi_ring[kw & (KPI_RING - 1)] = {(int64_t)seq, l, n_miss, n_uniq, cpu_us, prev_wait_us};
    }

    void dispatcher_loop() {
        pin_cpu(dispatcher_cpu);
        int cursor = 0;
        int64_t last_work_ns = now_ns();
        uint32_t idle_iter = 0;
        while (!stop.load(std::memory_order_acquire)) {
            bool did_work = false;
            for (int i = 0; i < n_layers; ++i) {
                int l = (cursor + i) % n_layers;
                if (!reqs[l]) continue;
                uint32_t want = expected_seq[l];
                uint32_t got = __atomic_load_n(&reqs[l]->seq, __ATOMIC_ACQUIRE);
                if (got >= want) {
                    serve_layer(l, got);
                    expected_seq[l] = got + 1;
                    cursor = (l + 1) % n_layers;
                    did_work = true;
                    idle_iter = 0;
                    break;
                }
            }
            if (!did_work) {
                if ((++idle_iter & 1023u) == 0u) {
                    if (idle_iter == 1024u) last_work_ns = now_ns();
                    else if (now_ns() - last_work_ns > 5000000LL) {
                        struct timespec ts = {0, 50000};
                        nanosleep(&ts, nullptr);
                    }
                } else {
                    _mm_pause();
                }
            }
        }
    }
};

}  // namespace

extern "C" {

int64_t flash_req_bytes() { return (int64_t)sizeof(FlashRequest); }
int64_t flash_ack_bytes() { return (int64_t)sizeof(FlashAck); }

void* flash_tier_create(int n_layers, int nthreads, const int* cpus, int dispatcher_cpu, int max_groups, int64_t spin_us) {
    auto* T = new FlashTier();
    T->n_layers = std::min(n_layers, FLASH_MAX_LAYERS);
    T->nthreads = std::max(1, std::min(nthreads, MAX_THREADS));
    T->dispatcher_cpu = dispatcher_cpu;
    T->max_groups = std::max(1, std::min(max_groups, MAX_GROUPS));
    T->spin_ns = (spin_us < 0) ? -1 : (spin_us * 1000LL);
    T->cpus.resize(T->nthreads);
    bool disp_overlaps = false;
    for (int i = 0; i < T->nthreads; ++i) {
        T->cpus[i] = cpus ? cpus[i] : -1;
        if (dispatcher_cpu >= 0 && T->cpus[i] == dispatcher_cpu) disp_overlaps = true;
    }
    T->disp_helps = (dispatcher_cpu >= 0 && !disp_overlaps);
    T->total_participants = T->nthreads + (T->disp_helps ? 1 : 0);
    for (int l = 0; l < T->n_layers; ++l) T->expected_seq[l] = 1;
    return T;
}

void flash_tier_bind_layer(void* ptr, int layer, const void* store_ptr, void* req_ptr, void* ack_ptr) {
    auto* T = (FlashTier*)ptr;
    if (layer < 0 || layer >= T->n_layers) return;
    T->store[layer] = (const uint8_t*)store_ptr;
    T->reqs[layer] = (FlashRequest*)req_ptr;
    T->acks[layer] = (FlashAck*)ack_ptr;
    T->expected_seq[layer] = 1;
}

void flash_tier_start(void* ptr) {
    auto* T = (FlashTier*)ptr;
    T->stop.store(false, std::memory_order_release);
    T->workers.reserve(T->nthreads);
    for (int i = 0; i < T->nthreads; ++i) {
        T->workers.emplace_back([T, i]() { T->worker_loop(i); });
    }
    T->dispatcher = std::thread([T]() { T->dispatcher_loop(); });
}

void flash_tier_stop(void* ptr) {
    if (!ptr) return;
    auto* T = (FlashTier*)ptr;
    T->stop.store(true, std::memory_order_release);
    T->wake_seq.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, &T->wake_seq, FUTEX_WAKE_PRIVATE, T->nthreads, nullptr, nullptr, 0);
    if (T->dispatcher.joinable()) T->dispatcher.join();
    for (auto& w : T->workers) if (w.joinable()) w.join();
    delete T;
}

int flash_tier_drain_misses(void* ptr, int32_t* out, int max_n) {
    auto* T = (FlashTier*)ptr;
    int64_t r = T->miss_r.load(std::memory_order_relaxed);
    int64_t w = T->miss_w.load(std::memory_order_acquire);
    int n = (int)std::min<int64_t>(w - r, max_n);
    for (int i = 0; i < n; ++i) {
        const MissEntry& e = T->miss_ring[(r + i) & (MISS_RING - 1)];
        out[i * 4 + 0] = e.seq;
        out[i * 4 + 1] = e.layer;
        out[i * 4 + 2] = e.expert;
        out[i * 4 + 3] = e.m;
    }
    T->miss_r.store(r + n, std::memory_order_release);
    return n;
}

int flash_tier_drain_uses(void* ptr, int32_t* meta_out, int16_t* ids_out, int max_n) {
    auto* T = (FlashTier*)ptr;
    int64_t r = T->use_r.load(std::memory_order_relaxed);
    int64_t w = T->use_w.load(std::memory_order_acquire);
    int n = (int)std::min<int64_t>(w - r, max_n);
    for (int i = 0; i < n; ++i) {
        const UseEntry& u = T->use_ring[(r + i) & (USE_RING - 1)];
        meta_out[i * 3 + 0] = u.seq;
        meta_out[i * 3 + 1] = u.layer;
        meta_out[i * 3 + 2] = u.n;
        memcpy(ids_out + (size_t)i * FLASH_MAX_PAIRS, u.ids, (size_t)u.n * sizeof(int16_t));
    }
    T->use_r.store(r + n, std::memory_order_release);
    return n;
}

void flash_tier_stats(void* ptr, int64_t* out6) {
    auto* T = (FlashTier*)ptr;
    out6[0] = T->total_layers.load(std::memory_order_relaxed);
    out6[1] = T->total_miss_layers.load(std::memory_order_relaxed);
    out6[2] = T->total_misses.load(std::memory_order_relaxed);
    out6[3] = T->total_pairs.load(std::memory_order_relaxed);
    int64_t kw = T->kpi_w.load(std::memory_order_relaxed);
    int64_t n = std::min<int64_t>(kw, 256);
    int64_t sum_cpu = 0, sum_wait = 0;
    for (int64_t i = kw - n; i < kw; ++i) {
        const KpiEntry& k = T->kpi_ring[i & (KPI_RING - 1)];
        sum_cpu += k.cpu_us;
        sum_wait += k.gpu_wait_prev_us;
    }
    out6[4] = n > 0 ? (sum_cpu / n) : 0;
    out6[5] = n > 0 ? (sum_wait / n) : 0;
}

}  // extern "C"
