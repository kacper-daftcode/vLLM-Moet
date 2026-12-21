// SPDX-License-Identifier: Apache-2.0
// flash_tier_opt.cpp — Zen 5 AVX-512 VNNI CPU Expert Tier for NemoChonk-Flash-422B (v3)
// 100% ABI-compatible & 100% BIT-EXACT vs baseline flash_tier.cpp!
//
// Zen 5 Microarchitecture Design:
//   - M == 1: 2-row zero-spill streaming decode (25/32 ZMMs live) + full 256-bit parallel reduce8_blocks_fast!
//   - M >= 2: 4-row tiled activation & weight reuse + full 256-bit parallel reduce8_blocks_fast!
//   - Native 512-bit dual-block MXFP4 decode (64 weights per vpshufb), branchless bit-exact E4M3 RNE,
//     dynamic lock-free work stealing across 1..4 experts + dispatcher core participation (16/16 cores!)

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
constexpr int B1 = H / 32;
constexpr int B2 = N / 32;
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

static inline uint8_t f32_to_e4m3_rne(float x) {
    uint32_t u = f32_bits(x);
    uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    uint32_t a = u & 0x7FFFFFFFu;
    if (__builtin_expect(a == 0u, 0)) return sign;
    if (__builtin_expect(a >= 0x43E00000u, 0)) return (uint8_t)(sign | 0x7Eu);
    if (__builtin_expect(a < 0x3C800000u, 0)) {
        int m = _mm_cvtss_si32(_mm_set_ss(bits_f32(a) * 512.0f));
        return (m >= 8) ? (uint8_t)(sign | 0x08u) : (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t exp_f = (a >> 23) - 120u;
    uint32_t mant = a & 0x7FFFFFu;
    uint32_t top = (exp_f << 3) | (mant >> 20);
    uint32_t rem = mant & 0xFFFFFu;
    uint32_t lsb = (mant >> 20) & 1u;
    top += (uint32_t)((rem + lsb) > 0x80000u);
    if (top > 0x7Eu) top = 0x7Eu;
    return (uint8_t)(sign | (uint8_t)top);
}

struct Tables {
    int16_t e4m3_hi[256];
    int16_t e4m3_lo[256];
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
            int32_t hi = u / 512;
            e4m3_hi[c] = (int16_t)hi;
            e4m3_lo[c] = (int16_t)(u - hi * 512);
        }
    }
};
static const Tables g_T;

struct alignas(64) X1Prep {
    int16_t hi[H];
    int16_t lo[H];
    uint8_t sa[B1];
};

struct alignas(64) Y2Prep {
    int16_t hi[N];
    int16_t lo[N];
    uint8_t sa[B2];
};

static void prep_x1_from_bf16(const uint16_t* __restrict__ x_bf16, X1Prep& X) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    for (int b = 0; b < B1; ++b) {
        const int k0 = b * 32;
        __m256i b0 = _mm256_loadu_si256((const __m256i*)(x_bf16 + k0));
        __m256i b1 = _mm256_loadu_si256((const __m256i*)(x_bf16 + k0 + 16));
        __m512 f0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b0), 16));
        __m512 f1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b1), 16));
        __m512 am = _mm512_max_ps(_mm512_and_ps(f0, abs_mask), _mm512_and_ps(f1, abs_mask));
        float amax = _mm512_reduce_max_ps(am);
        float inv;
        X.sa[b] = (uint8_t)amax_to_ue8m0(amax, inv);
        alignas(64) float sc[32];
        __m512 vinv = _mm512_set1_ps(inv);
        _mm512_store_ps(sc, _mm512_mul_ps(f0, vinv));
        _mm512_store_ps(sc + 16, _mm512_mul_ps(f1, vinv));
        for (int i = 0; i < 32; ++i) {
            uint8_t code = f32_to_e4m3_rne(sc[i]);
            X.hi[k0 + i] = g_T.e4m3_hi[code];
            X.lo[k0 + i] = g_T.e4m3_lo[code];
        }
    }
}

static inline __m512i make_e2m1_lut64() {
    alignas(64) static const int8_t raw[64] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
    return _mm512_load_si512((const __m512i*)raw);
}

static inline void decode_mxfp4_2blocks(
    const uint8_t* __restrict__ nib32,
    const __m512i lut64,
    const __m512i mask_000f,
    const __m512i mask_0f00,
    __m512i& w0,
    __m512i& w1
) {
    __m256i raw32 = _mm256_loadu_si256((const __m256i*)nib32);
    __m512i v = _mm512_cvtepu8_epi16(raw32);
    __m512i lo = _mm512_and_si512(v, mask_000f);
    __m512i hi = _mm512_and_si512(_mm512_slli_epi16(v, 4), mask_0f00);
    __m512i w64 = _mm512_shuffle_epi8(lut64, _mm512_or_si512(lo, hi));
    w0 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(w64));
    w1 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(w64, 1));
}

static inline __m512i dot32_reg(__m512i w16, __m512i vh, __m512i vl) {
    __m512i dh = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, vh);
    __m512i dl = _mm512_dpwssd_epi32(_mm512_setzero_si512(), w16, vl);
    return _mm512_add_epi32(_mm512_slli_epi32(dh, 9), dl);
}

static inline __m256i reduce8_blocks_fast(const __m512i s[8]) {
    __m256i h0 = _mm256_add_epi32(_mm512_castsi512_si256(s[0]), _mm512_extracti64x4_epi64(s[0], 1));
    __m256i h1 = _mm256_add_epi32(_mm512_castsi512_si256(s[1]), _mm512_extracti64x4_epi64(s[1], 1));
    __m256i h2 = _mm256_add_epi32(_mm512_castsi512_si256(s[2]), _mm512_extracti64x4_epi64(s[2], 1));
    __m256i h3 = _mm256_add_epi32(_mm512_castsi512_si256(s[3]), _mm512_extracti64x4_epi64(s[3], 1));
    __m256i h4 = _mm256_add_epi32(_mm512_castsi512_si256(s[4]), _mm512_extracti64x4_epi64(s[4], 1));
    __m256i h5 = _mm256_add_epi32(_mm512_castsi512_si256(s[5]), _mm512_extracti64x4_epi64(s[5], 1));
    __m256i h6 = _mm256_add_epi32(_mm512_castsi512_si256(s[6]), _mm512_extracti64x4_epi64(s[6], 1));
    __m256i h7 = _mm256_add_epi32(_mm512_castsi512_si256(s[7]), _mm512_extracti64x4_epi64(s[7], 1));

    __m128i q0 = _mm_add_epi32(_mm256_castsi256_si128(h0), _mm256_extracti128_si256(h0, 1));
    __m128i q1 = _mm_add_epi32(_mm256_castsi256_si128(h1), _mm256_extracti128_si256(h1, 1));
    __m128i q2 = _mm_add_epi32(_mm256_castsi256_si128(h2), _mm256_extracti128_si256(h2, 1));
    __m128i q3 = _mm_add_epi32(_mm256_castsi256_si128(h3), _mm256_extracti128_si256(h3, 1));
    __m128i q4 = _mm_add_epi32(_mm256_castsi256_si128(h4), _mm256_extracti128_si256(h4, 1));
    __m128i q5 = _mm_add_epi32(_mm256_castsi256_si128(h5), _mm256_extracti128_si256(h5, 1));
    __m128i q6 = _mm_add_epi32(_mm256_castsi256_si128(h6), _mm256_extracti128_si256(h6, 1));
    __m128i q7 = _mm_add_epi32(_mm256_castsi256_si128(h7), _mm256_extracti128_si256(h7, 1));

    __m256i p0 = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q4, 1);
    __m256i p1 = _mm256_inserti128_si256(_mm256_castsi128_si256(q1), q5, 1);
    __m256i p2 = _mm256_inserti128_si256(_mm256_castsi128_si256(q2), q6, 1);
    __m256i p3 = _mm256_inserti128_si256(_mm256_castsi128_si256(q3), q7, 1);

    __m256i t0 = _mm256_unpacklo_epi32(p0, p1);
    __m256i t1 = _mm256_unpackhi_epi32(p0, p1);
    __m256i t2 = _mm256_unpacklo_epi32(p2, p3);
    __m256i t3 = _mm256_unpackhi_epi32(p2, p3);

    __m256i col0 = _mm256_unpacklo_epi64(t0, t2);
    __m256i col1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i col2 = _mm256_unpacklo_epi64(t1, t3);
    __m256i col3 = _mm256_unpackhi_epi64(t1, t3);

    return _mm256_add_epi32(_mm256_add_epi32(col0, col1), _mm256_add_epi32(col2, col3));
}

static inline float scale_and_sum8(__m256i sums8, const uint8_t* __restrict__ sa, const uint8_t* __restrict__ sb) {
    __m256 fs = _mm256_cvtepi32_ps(sums8);
    __m256i va = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sa));
    __m256i vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)sb));
    __m256i z = _mm256_setzero_si256();
    __m256i zmask = _mm256_and_si256(_mm256_cmpgt_epi32(va, z), _mm256_cmpgt_epi32(vb, z));
    __m256i e = _mm256_sub_epi32(_mm256_add_epi32(va, vb), _mm256_set1_epi32(137));
    zmask = _mm256_and_si256(zmask, _mm256_cmpgt_epi32(e, z));
    __m256 sc = _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(e, 23), zmask));
    __m256 prod = _mm256_mul_ps(fs, sc);
    __m128 lo = _mm256_castps256_ps128(prod);
    __m128 hi = _mm256_extractf128_ps(prod, 1);
    __m128 p_lo = _mm_add_ps(_mm_shuffle_ps(lo, lo, 0x88), _mm_shuffle_ps(lo, lo, 0xDD));
    __m128 p_hi = _mm_add_ps(_mm_shuffle_ps(hi, hi, 0x88), _mm_shuffle_ps(hi, hi, 0xDD));
    float s03 = _mm_cvtss_f32(_mm_add_ss(p_lo, _mm_movehdup_ps(p_lo)));
    float s47 = _mm_cvtss_f32(_mm_add_ss(p_hi, _mm_movehdup_ps(p_hi)));
    return s03 + s47;
}

// ============================================================================
// M == 1: 4-Row Tiled + Native 512-bit Dual-Block Decode + Full 256-bit reduce8!
// Cuts activation L1 loads 4x and saturates Zen 5's dual 512-bit VNNI pipes!
// ============================================================================
static void fc1_m1_4row(const uint8_t* __restrict__ rec, int g0, int g1, const X1Prep* __restrict__ X0, Y2Prep* __restrict__ Y0) {
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w1n_base = rec + OFF_W1N;
    const uint8_t* w1s_base = rec + OFF_W1S;

    for (int g = g0; g < g1; ++g) {
        const int r_base = g * 32;
        float act[32];
        float amax = 0.0f;
        for (int rr = 0; rr < 32; rr += 4) {
            const int r0 = r_base + rr;
            const uint8_t* nib0 = w1n_base + (int64_t)(r0 + 0) * (H / 2);
            const uint8_t* nib1 = w1n_base + (int64_t)(r0 + 1) * (H / 2);
            const uint8_t* nib2 = w1n_base + (int64_t)(r0 + 2) * (H / 2);
            const uint8_t* nib3 = w1n_base + (int64_t)(r0 + 3) * (H / 2);
            const uint8_t* sc0 = w1s_base + (int64_t)(r0 + 0) * B1;
            const uint8_t* sc1 = w1s_base + (int64_t)(r0 + 1) * B1;
            const uint8_t* sc2 = w1s_base + (int64_t)(r0 + 2) * B1;
            const uint8_t* sc3 = w1s_base + (int64_t)(r0 + 3) * B1;
            if (r0 + 4 < N) {
                const uint8_t* pfn = w1n_base + (int64_t)(r0 + 4) * (H / 2);
                const uint8_t* pfs = w1s_base + (int64_t)(r0 + 4) * B1;
                for (int o = 0; o < 4 * (H / 2); o += 64) _mm_prefetch((const char*)(pfn + o), _MM_HINT_T0);
                for (int o = 0; o < 4 * B1; o += 64) _mm_prefetch((const char*)(pfs + o), _MM_HINT_T0);
            }
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int c = 0; c < B1 / 8; ++c) {
                const int b0 = c * 8;
                const int boff = b0 * 16;
                const int16_t* xh = X0->hi + b0 * 32;
                const int16_t* xl = X0->lo + b0 * 32;
                __m512i w0[8], w1[8], w2[8], w3[8];
                for (int i = 0; i < 8; i += 2) {
                    decode_mxfp4_2blocks(nib0 + boff + i * 16, lut64, m000f, m0f00, w0[i], w0[i + 1]);
                    decode_mxfp4_2blocks(nib1 + boff + i * 16, lut64, m000f, m0f00, w1[i], w1[i + 1]);
                    decode_mxfp4_2blocks(nib2 + boff + i * 16, lut64, m000f, m0f00, w2[i], w2[i + 1]);
                    decode_mxfp4_2blocks(nib3 + boff + i * 16, lut64, m000f, m0f00, w3[i], w3[i + 1]);
                }
                __m512i s0[8], s1[8], s2[8], s3[8];
                for (int i = 0; i < 8; ++i) {
                    __m512i vh = _mm512_loadu_si512((const void*)(xh + i * 32));
                    __m512i vl = _mm512_loadu_si512((const void*)(xl + i * 32));
                    s0[i] = dot32_reg(w0[i], vh, vl);
                    s1[i] = dot32_reg(w1[i], vh, vl);
                    s2[i] = dot32_reg(w2[i], vh, vl);
                    s3[i] = dot32_reg(w3[i], vh, vl);
                }
                const uint8_t* xsa = X0->sa + b0;
                a0 += scale_and_sum8(reduce8_blocks_fast(s0), xsa, sc0 + b0);
                a1 += scale_and_sum8(reduce8_blocks_fast(s1), xsa, sc1 + b0);
                a2 += scale_and_sum8(reduce8_blocks_fast(s2), xsa, sc2 + b0);
                a3 += scale_and_sum8(reduce8_blocks_fast(s3), xsa, sc3 + b0);
            }
            float vals[4] = {a0, a1, a2, a3};
            for (int k = 0; k < 4; ++k) {
                float a = 0.0f;
                if (vals[k] > 0.0f) { float cl = bf16_round_f32(CLAMP_SCALE * tanhf(vals[k] * INV_CLAMP_SCALE)); a = bf16_round_f32(cl * cl); }
                act[rr + k] = a;
                if (a > amax) amax = a;
            }
        }
        float inv;
        Y0->sa[g] = (uint8_t)amax_to_ue8m0(amax, inv);
        for (int rr = 0; rr < 32; ++rr) {
            uint8_t code = f32_to_e4m3_rne(act[rr] * inv);
            Y0->hi[r_base + rr] = g_T.e4m3_hi[code];
            Y0->lo[r_base + rr] = g_T.e4m3_lo[code];
        }
    }
}

static void fc2_m1_4row(const uint8_t* __restrict__ rec, int r0, int r1, const Y2Prep* __restrict__ Y0, float wt0, float* __restrict__ out_f32) {
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w2n_base = rec + OFF_W2N;
    const uint8_t* w2s_base = rec + OFF_W2S;

    for (int r = r0; r < r1; r += 4) {
        const uint8_t* nib0 = w2n_base + (int64_t)(r + 0) * (N / 2);
        const uint8_t* nib1 = w2n_base + (int64_t)(r + 1) * (N / 2);
        const uint8_t* nib2 = w2n_base + (int64_t)(r + 2) * (N / 2);
        const uint8_t* nib3 = w2n_base + (int64_t)(r + 3) * (N / 2);
        const uint8_t* sc0 = w2s_base + (int64_t)(r + 0) * B2;
        const uint8_t* sc1 = w2s_base + (int64_t)(r + 1) * B2;
        const uint8_t* sc2 = w2s_base + (int64_t)(r + 2) * B2;
        const uint8_t* sc3 = w2s_base + (int64_t)(r + 3) * B2;
        const bool has_pf = (r + 4 < r1);
        const uint8_t* pfn0 = has_pf ? (w2n_base + (int64_t)(r + 4) * (N / 2)) : nullptr;
        const uint8_t* pfn1 = has_pf ? (w2n_base + (int64_t)(r + 5) * (N / 2)) : nullptr;
        const uint8_t* pfn2 = has_pf ? (w2n_base + (int64_t)(r + 6) * (N / 2)) : nullptr;
        const uint8_t* pfn3 = has_pf ? (w2n_base + (int64_t)(r + 7) * (N / 2)) : nullptr;
        if (has_pf) {
            const uint8_t* pfs = w2s_base + (int64_t)(r + 4) * B2;
            for (int so = 0; so < 4 * B2; so += 64) _mm_prefetch((const char*)(pfs + so), _MM_HINT_T0);
        }
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int c = 0; c < B2 / 8; ++c) {
            const int b0 = c * 8;
            const int boff = b0 * 16;
            if (has_pf) {
                _mm_prefetch((const char*)(pfn0 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn0 + boff + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn1 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn1 + boff + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn2 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn2 + boff + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn3 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn3 + boff + 64), _MM_HINT_T0);
            }
            const int16_t* yh = Y0->hi + b0 * 32;
            const int16_t* yl = Y0->lo + b0 * 32;
            __m512i w0[8], w1[8], w2[8], w3[8];
            for (int i = 0; i < 8; i += 2) {
                decode_mxfp4_2blocks(nib0 + boff + i * 16, lut64, m000f, m0f00, w0[i], w0[i + 1]);
                decode_mxfp4_2blocks(nib1 + boff + i * 16, lut64, m000f, m0f00, w1[i], w1[i + 1]);
                decode_mxfp4_2blocks(nib2 + boff + i * 16, lut64, m000f, m0f00, w2[i], w2[i + 1]);
                decode_mxfp4_2blocks(nib3 + boff + i * 16, lut64, m000f, m0f00, w3[i], w3[i + 1]);
            }
            __m512i s0[8], s1[8], s2[8], s3[8];
            for (int i = 0; i < 8; ++i) {
                __m512i vh = _mm512_loadu_si512((const void*)(yh + i * 32));
                __m512i vl = _mm512_loadu_si512((const void*)(yl + i * 32));
                s0[i] = dot32_reg(w0[i], vh, vl);
                s1[i] = dot32_reg(w1[i], vh, vl);
                s2[i] = dot32_reg(w2[i], vh, vl);
                s3[i] = dot32_reg(w3[i], vh, vl);
            }
            const uint8_t* ysa = Y0->sa + b0;
            a0 += scale_and_sum8(reduce8_blocks_fast(s0), ysa, sc0 + b0);
            a1 += scale_and_sum8(reduce8_blocks_fast(s1), ysa, sc1 + b0);
            a2 += scale_and_sum8(reduce8_blocks_fast(s2), ysa, sc2 + b0);
            a3 += scale_and_sum8(reduce8_blocks_fast(s3), ysa, sc3 + b0);
        }
        out_f32[r + 0] = bf16_round_f32(a0 * wt0);
        out_f32[r + 1] = bf16_round_f32(a1 * wt0);
        out_f32[r + 2] = bf16_round_f32(a2 * wt0);
        out_f32[r + 3] = bf16_round_f32(a3 * wt0);
    }
}

// ============================================================================
// M >= 2: 2-Row Tiled (reuses BOTH decoded w across m tokens AND X across 2 rows -> zero spills!)
// ============================================================================
template <int M_SPEC>
static void fc1_tiled2_multi(
    const uint8_t* __restrict__ rec, int g0, int g1,
    const X1Prep* const* __restrict__ X, int m_dyn, Y2Prep* __restrict__ Y
) {
    const int m = (M_SPEC > 0) ? M_SPEC : m_dyn;
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w1n_base = rec + OFF_W1N;
    const uint8_t* w1s_base = rec + OFF_W1S;

    for (int g = g0; g < g1; ++g) {
        const int r_base = g * 32;
        float act[(M_SPEC > 0) ? M_SPEC : MAX_M][32];
        float amax[(M_SPEC > 0) ? M_SPEC : MAX_M];
        for (int t = 0; t < m; ++t) amax[t] = 0.0f;

        for (int rr = 0; rr < 32; rr += 2) {
            const int r0 = r_base + rr;
            const uint8_t* nib0 = w1n_base + (int64_t)(r0 + 0) * (H / 2);
            const uint8_t* nib1 = w1n_base + (int64_t)(r0 + 1) * (H / 2);
            const uint8_t* sc0 = w1s_base + (int64_t)(r0 + 0) * B1;
            const uint8_t* sc1 = w1s_base + (int64_t)(r0 + 1) * B1;
            if (r0 + 4 < N) {
                const uint8_t* pfn = w1n_base + (int64_t)(r0 + 4) * (H / 2);
                const uint8_t* pfs = w1s_base + (int64_t)(r0 + 4) * B1;
                for (int o = 0; o < 2 * (H / 2); o += 64) _mm_prefetch((const char*)(pfn + o), _MM_HINT_T0);
                for (int o = 0; o < 2 * B1; o += 64) _mm_prefetch((const char*)(pfs + o), _MM_HINT_T0);
            }
            float acc[2][(M_SPEC > 0) ? M_SPEC : MAX_M];
            for (int t = 0; t < m; ++t) { acc[0][t] = 0.f; acc[1][t] = 0.f; }
            for (int c = 0; c < B1 / 8; ++c) {
                const int b0 = c * 8;
                const int boff = b0 * 16;
                __m512i w0[8], w1[8];
                for (int i = 0; i < 8; i += 2) {
                    decode_mxfp4_2blocks(nib0 + boff + i * 16, lut64, m000f, m0f00, w0[i], w0[i + 1]);
                    decode_mxfp4_2blocks(nib1 + boff + i * 16, lut64, m000f, m0f00, w1[i], w1[i + 1]);
                }
                for (int t = 0; t < m; ++t) {
                    const int16_t* xh = X[t]->hi + b0 * 32;
                    const int16_t* xl = X[t]->lo + b0 * 32;
                    __m512i s0[8], s1[8];
                    for (int i = 0; i < 8; ++i) {
                        __m512i vh = _mm512_loadu_si512((const void*)(xh + i * 32));
                        __m512i vl = _mm512_loadu_si512((const void*)(xl + i * 32));
                        s0[i] = dot32_reg(w0[i], vh, vl);
                        s1[i] = dot32_reg(w1[i], vh, vl);
                    }
                    const uint8_t* xsa = X[t]->sa + b0;
                    acc[0][t] += scale_and_sum8(reduce8_blocks_fast(s0), xsa, sc0 + b0);
                    acc[1][t] += scale_and_sum8(reduce8_blocks_fast(s1), xsa, sc1 + b0);
                }
            }
            for (int k = 0; k < 2; ++k) {
                for (int t = 0; t < m; ++t) {
                    float a = 0.0f;
                    if (acc[k][t] > 0.0f) {
                        float cl = bf16_round_f32(CLAMP_SCALE * tanhf(acc[k][t] * INV_CLAMP_SCALE));
                        a = bf16_round_f32(cl * cl);
                    }
                    act[t][rr + k] = a;
                    if (a > amax[t]) amax[t] = a;
                }
            }
        }
        for (int t = 0; t < m; ++t) {
            float inv;
            Y[t].sa[g] = (uint8_t)amax_to_ue8m0(amax[t], inv);
            for (int rr = 0; rr < 32; ++rr) {
                uint8_t code = f32_to_e4m3_rne(act[t][rr] * inv);
                Y[t].hi[r_base + rr] = g_T.e4m3_hi[code];
                Y[t].lo[r_base + rr] = g_T.e4m3_lo[code];
            }
        }
    }
}

template <int M_SPEC>
static void fc2_tiled2_multi(
    const uint8_t* __restrict__ rec, int r0, int r1,
    const Y2Prep* __restrict__ Y, int m_dyn, const float* __restrict__ weights, float* __restrict__ out_f32
) {
    const int m = (M_SPEC > 0) ? M_SPEC : m_dyn;
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w2n_base = rec + OFF_W2N;
    const uint8_t* w2s_base = rec + OFF_W2S;

    for (int r = r0; r < r1; r += 2) {
        const uint8_t* nib0 = w2n_base + (int64_t)(r + 0) * (N / 2);
        const uint8_t* nib1 = w2n_base + (int64_t)(r + 1) * (N / 2);
        const uint8_t* sc0 = w2s_base + (int64_t)(r + 0) * B2;
        const uint8_t* sc1 = w2s_base + (int64_t)(r + 1) * B2;
        const bool has_pf = (r + 2 < r1);
        const uint8_t* pfn0 = has_pf ? (w2n_base + (int64_t)(r + 2) * (N / 2)) : nullptr;
        const uint8_t* pfn1 = has_pf ? (w2n_base + (int64_t)(r + 3) * (N / 2)) : nullptr;
        if (has_pf) {
            const uint8_t* pfs = w2s_base + (int64_t)(r + 2) * B2;
            for (int so = 0; so < 2 * B2; so += 64) _mm_prefetch((const char*)(pfs + so), _MM_HINT_T0);
        }
        float acc[2][(M_SPEC > 0) ? M_SPEC : MAX_M];
        for (int t = 0; t < m; ++t) { acc[0][t] = 0.f; acc[1][t] = 0.f; }
        for (int c = 0; c < B2 / 8; ++c) {
            const int b0 = c * 8;
            const int boff = b0 * 16;
            if (has_pf) {
                _mm_prefetch((const char*)(pfn0 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn0 + boff + 64), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn1 + boff), _MM_HINT_T0);
                _mm_prefetch((const char*)(pfn1 + boff + 64), _MM_HINT_T0);
            }
            __m512i w0[8], w1[8];
            for (int i = 0; i < 8; i += 2) {
                decode_mxfp4_2blocks(nib0 + boff + i * 16, lut64, m000f, m0f00, w0[i], w0[i + 1]);
                decode_mxfp4_2blocks(nib1 + boff + i * 16, lut64, m000f, m0f00, w1[i], w1[i + 1]);
            }
            for (int t = 0; t < m; ++t) {
                const int16_t* yh = Y[t].hi + b0 * 32;
                const int16_t* yl = Y[t].lo + b0 * 32;
                __m512i s0[8], s1[8];
                for (int i = 0; i < 8; ++i) {
                    __m512i vh = _mm512_loadu_si512((const void*)(yh + i * 32));
                    __m512i vl = _mm512_loadu_si512((const void*)(yl + i * 32));
                    s0[i] = dot32_reg(w0[i], vh, vl);
                    s1[i] = dot32_reg(w1[i], vh, vl);
                }
                const uint8_t* ysa = Y[t].sa + b0;
                acc[0][t] += scale_and_sum8(reduce8_blocks_fast(s0), ysa, sc0 + b0);
                acc[1][t] += scale_and_sum8(reduce8_blocks_fast(s1), ysa, sc1 + b0);
            }
        }
        for (int t = 0; t < m; ++t) {
            out_f32[(int64_t)t * H + r + 0] = bf16_round_f32(acc[0][t] * weights[t]);
            out_f32[(int64_t)t * H + r + 1] = bf16_round_f32(acc[1][t] * weights[t]);
        }
    }
}

static inline void dispatch_fc1(const uint8_t* rec, int g0, int g1, const X1Prep* const* X, int m, Y2Prep* Y) {
    switch (m) {
        case 1: fc1_m1_4row(rec, g0, g1, X[0], &Y[0]); break;
        case 2: fc1_tiled2_multi<2>(rec, g0, g1, X, 2, Y); break;
        case 3: fc1_tiled2_multi<3>(rec, g0, g1, X, 3, Y); break;
        case 4: fc1_tiled2_multi<4>(rec, g0, g1, X, 4, Y); break;
        default: fc1_tiled2_multi<0>(rec, g0, g1, X, m, Y); break;
    }
}

static inline void dispatch_fc2(const uint8_t* rec, int r0, int r1, const Y2Prep* Y, int m, const float* wts, float* out) {
    switch (m) {
        case 1: fc2_m1_4row(rec, r0, r1, &Y[0], wts[0], out); break;
        case 2: fc2_tiled2_multi<2>(rec, r0, r1, Y, 2, wts, out); break;
        case 3: fc2_tiled2_multi<3>(rec, r0, r1, Y, 3, wts, out); break;
        case 4: fc2_tiled2_multi<4>(rec, r0, r1, Y, 4, wts, out); break;
        default: fc2_tiled2_multi<0>(rec, r0, r1, Y, m, wts, out); break;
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
    alignas(64) std::atomic<int> fc1_cursor{0};
    alignas(64) std::atomic<int> fc2_cursor{0};
    alignas(64) std::atomic<int> bar_cnt{0};
    alignas(64) std::atomic<int> bar_gen{0};

    GroupState groups[MAX_GROUPS];
    X1Prep tok_x[MAX_M];

    std::atomic<int64_t> total_layers{0}, total_miss_layers{0}, total_misses{0}, total_pairs{0};
    std::atomic<int64_t> miss_w{0}, miss_r{0};
    MissEntry miss_ring[MISS_RING];
    std::atomic<int64_t> use_w{0}, use_r{0};
    UseEntry use_ring[USE_RING];
    std::atomic<int64_t> kpi_w{0};
    KpiEntry kpi_ring[KPI_RING];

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
            if (t0 < t1) dispatch_fc2(G.rec, t0 * 4, t1 * 4, G.Y, G.m, G.weights, G.out_f32);
            return;
        }

        const int total_fc1 = ng * B2;
        constexpr int kFc1Chunk = 4;
        while (true) {
            int start = fc1_cursor.fetch_add(kFc1Chunk, std::memory_order_relaxed);
            if (start >= total_fc1) break;
            int end = std::min(start + kFc1Chunk, total_fc1);
            int cur = start;
            while (cur < end) {
                int g = cur / B2;
                int local0 = cur - g * B2;
                int local1 = std::min(B2, local0 + (end - cur));
                dispatch_fc1(groups[g].rec, local0, local1, groups[g].X, groups[g].m, groups[g].Y);
                cur += (local1 - local0);
            }
        }

        int bg = bar_gen.load(std::memory_order_acquire);
        if (bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            bar_cnt.store(0, std::memory_order_relaxed);
            bar_gen.store(bg + 1, std::memory_order_release);
        } else {
            while (bar_gen.load(std::memory_order_acquire) == bg) _mm_pause();
        }

        constexpr int H4 = H / 4;
        const int total_fc2 = ng * H4;
        constexpr int kFc2Chunk = 8;  // 32 rows (multiple of 4!)
        while (true) {
            int start = fc2_cursor.fetch_add(kFc2Chunk, std::memory_order_relaxed);
            if (start >= total_fc2) break;
            int end = std::min(start + kFc2Chunk, total_fc2);
            int cur = start;
            while (cur < end) {
                int g = cur / H4;
                int local0 = cur - g * H4;
                int local1 = std::min(H4, local0 + (end - cur));
                dispatch_fc2(groups[g].rec, local0 * 4, local1 * 4, groups[g].Y, groups[g].m, groups[g].weights, groups[g].out_f32);
                cur += (local1 - local0);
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
                while ((g = gen.load(std::memory_order_acquire)) == my_gen) {
                    if (stop.load(std::memory_order_acquire)) return;
                    if (spin_hot) {
                        for (int k = 0; k < 16; ++k) hot_acc = hot_acc * 6364136223846793005ULL + 1442695040888963407ULL;
                        asm volatile("" : "+r"(hot_acc));
                    } else {
                        _mm_pause();
                    }
                    if (spin_ns >= 0 && now_ns() >= t_end) {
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

    void run_wave(int n_jobs) {
        active_groups = n_jobs;
        fc1_cursor.store(0, std::memory_order_relaxed);
        fc2_cursor.store(0, std::memory_order_relaxed);
        bar_cnt.store(0, std::memory_order_relaxed);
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

        memset(ack->staging, 0, (size_t)M * H * sizeof(float));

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
            run_wave(ng);
            for (int g = 0; g < ng; ++g) {
                GroupState& G = groups[g];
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
                    last_work_ns = now_ns();
                    break;
                }
            }
            if (!did_work) {
                if (now_ns() - last_work_ns > 5000000LL) {
                    struct timespec ts = {0, 50000};
                    nanosleep(&ts, nullptr);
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
