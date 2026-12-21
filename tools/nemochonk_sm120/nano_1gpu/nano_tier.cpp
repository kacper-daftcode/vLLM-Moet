// SPDX-License-Identifier: Apache-2.0
// nano_tier.cpp — Host-side CPU expert tier for NemoChonk-Nano 1x RTX 5090 MoET Hybrid:
//   - Polls per-layer NanoRequest mailboxes written inside CUDA graphs (publish_nano_hybrid)
//   - Runs load-balanced multi-wave AVX-512 VNNI MXFP4 kernel on missing experts in parallel
//     WHILE GPU executes GDP/DSA mixer + shared_experts + resident GPU MoE (~95-115 us hide window!)
//   - Accumulates weighted fp32 outputs into NanoAck::staging and releases ack->seq
//   - Logs lock-free miss_ring, use_ring, and KPI ring for async zero-sync LRU promotions
//
// Build: g++ -O3 -march=znver4 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -std=c++20 -shared -fPIC \
//            nano_tier.cpp -o libnano_tier.so -lpthread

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

#include "nano_hybrid_abi.h"

namespace {

constexpr int H = NANO_H;
constexpr int N = NANO_N;
constexpr int B1 = H / 32;
constexpr int B2 = N / 32;
constexpr int64_t OFF_W1N = 0;
constexpr int64_t OFF_W1S = NANO_W1_BYTES;
constexpr int64_t OFF_W2N = NANO_W1_BYTES + NANO_W1S_BYTES;
constexpr int64_t OFF_W2S = NANO_W1_BYTES + NANO_W1S_BYTES + NANO_W2_BYTES;
constexpr int64_t REC_BYTES = NANO_REC_BYTES;

constexpr float CLAMP_SCALE = 16.0f;
constexpr float INV_CLAMP_SCALE = 1.0f / 16.0f;
constexpr float FP8_MAX = 448.0f;
constexpr float INV_FP8_MAX = 1.0f / 448.0f;
constexpr int MAX_M = NANO_MAX_M;
constexpr int MAX_GROUPS = 8;
constexpr int MAX_THREADS = 64;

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
    uint8_t sign = (u >> 31) ? 0x80 : 0;
    float a = fabsf(x);
    if (a == 0.0f) return sign;
    if (a >= FP8_MAX) return sign | 0x7E;
    if (a < 0.015625f) {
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

static void prep_x1_from_bf16(const uint16_t* x_bf16, X1Prep& X) {
    for (int b = 0; b < B1; ++b) {
        const int k0 = b * 32;
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            v[i] = bf16_to_f32(x_bf16[k0 + i]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        float inv;
        uint32_t e8m0 = amax_to_ue8m0(amax, inv);
        X.sa[b] = (uint8_t)e8m0;
        for (int i = 0; i < 32; ++i) {
            uint8_t code = f32_to_e4m3_rne(v[i] * inv);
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

static void fc1_m1_4row(
    const uint8_t* __restrict__ rec, int g0, int g1,
    const X1Prep* __restrict__ X0, Y2Prep* __restrict__ Y0
) {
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
                if (vals[k] > 0.0f) {
                    float cl = bf16_round_f32(CLAMP_SCALE * tanhf(vals[k] * INV_CLAMP_SCALE));
                    a = bf16_round_f32(cl * cl);
                }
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

static void fc1_act_quant_groups(
    const uint8_t* rec, int g0, int g1,
    const X1Prep* const* X, int m, Y2Prep* Y
) {
    switch (m) {
        case 1: fc1_m1_4row(rec, g0, g1, X[0], &Y[0]); break;
        case 2: fc1_tiled2_multi<2>(rec, g0, g1, X, 2, Y); break;
        case 3: fc1_tiled2_multi<3>(rec, g0, g1, X, 3, Y); break;
        case 4: fc1_tiled2_multi<4>(rec, g0, g1, X, 4, Y); break;
        default: fc1_tiled2_multi<0>(rec, g0, g1, X, m, Y); break;
    }
}

static void fc2_m1_4row(
    const uint8_t* __restrict__ rec, int r0, int r1,
    const Y2Prep* __restrict__ Y0, float w0_s, float* __restrict__ out_f32
) {
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w2n_base = rec + OFF_W2N;
    const uint8_t* w2s_base = rec + OFF_W2S;

    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t* nib0 = w2n_base + (int64_t)(r + 0) * (N / 2);
        const uint8_t* nib1 = w2n_base + (int64_t)(r + 1) * (N / 2);
        const uint8_t* nib2 = w2n_base + (int64_t)(r + 2) * (N / 2);
        const uint8_t* nib3 = w2n_base + (int64_t)(r + 3) * (N / 2);
        const uint8_t* sc0 = w2s_base + (int64_t)(r + 0) * B2;
        const uint8_t* sc1 = w2s_base + (int64_t)(r + 1) * B2;
        const uint8_t* sc2 = w2s_base + (int64_t)(r + 2) * B2;
        const uint8_t* sc3 = w2s_base + (int64_t)(r + 3) * B2;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int c = 0; c < B2 / 8; ++c) {
            const int b0 = c * 8;
            const int boff = b0 * 16;
            if (r + 4 < H) {
                const uint8_t* pf = w2n_base + (int64_t)(r + 4) * (N / 2) + boff;
                _mm_prefetch((const char*)pf, _MM_HINT_T0);
                _mm_prefetch((const char*)(pf + 64), _MM_HINT_T0);
            }
            const int16_t* yh = Y0->hi + b0 * 32;
            const int16_t* yl = Y0->lo + b0 * 32;
            __m512i s0[8], s1[8], s2[8], s3[8];
            for (int i = 0; i < 8; i += 2) {
                __m512i vh0 = _mm512_loadu_si512((const void*)(yh + i * 32));
                __m512i vl0 = _mm512_loadu_si512((const void*)(yl + i * 32));
                __m512i vh1 = _mm512_loadu_si512((const void*)(yh + (i + 1) * 32));
                __m512i vl1 = _mm512_loadu_si512((const void*)(yl + (i + 1) * 32));
                __m512i wa, wb;
                decode_mxfp4_2blocks(nib0 + boff + i * 16, lut64, m000f, m0f00, wa, wb);
                s0[i] = dot32_reg(wa, vh0, vl0); s0[i + 1] = dot32_reg(wb, vh1, vl1);
                decode_mxfp4_2blocks(nib1 + boff + i * 16, lut64, m000f, m0f00, wa, wb);
                s1[i] = dot32_reg(wa, vh0, vl0); s1[i + 1] = dot32_reg(wb, vh1, vl1);
                decode_mxfp4_2blocks(nib2 + boff + i * 16, lut64, m000f, m0f00, wa, wb);
                s2[i] = dot32_reg(wa, vh0, vl0); s2[i + 1] = dot32_reg(wb, vh1, vl1);
                decode_mxfp4_2blocks(nib3 + boff + i * 16, lut64, m000f, m0f00, wa, wb);
                s3[i] = dot32_reg(wa, vh0, vl0); s3[i + 1] = dot32_reg(wb, vh1, vl1);
            }
            const uint8_t* ysa = Y0->sa + b0;
            a0 += scale_and_sum8(reduce8_blocks_fast(s0), ysa, sc0 + b0);
            a1 += scale_and_sum8(reduce8_blocks_fast(s1), ysa, sc1 + b0);
            a2 += scale_and_sum8(reduce8_blocks_fast(s2), ysa, sc2 + b0);
            a3 += scale_and_sum8(reduce8_blocks_fast(s3), ysa, sc3 + b0);
        }
        out_f32[r + 0] = bf16_round_f32(a0 * w0_s);
        out_f32[r + 1] = bf16_round_f32(a1 * w0_s);
        out_f32[r + 2] = bf16_round_f32(a2 * w0_s);
        out_f32[r + 3] = bf16_round_f32(a3 * w0_s);
    }
    for (; r < r1; ++r) {
        const uint8_t* nib = w2n_base + (int64_t)r * (N / 2);
        const uint8_t* sc = w2s_base + (int64_t)r * B2;
        float acc = 0.f;
        for (int c = 0; c < B2 / 8; ++c) {
            const int b0 = c * 8;
            const int16_t* yh = Y0->hi + b0 * 32;
            const int16_t* yl = Y0->lo + b0 * 32;
            __m512i s[8];
            for (int i = 0; i < 8; i += 2) {
                __m512i wa, wb;
                decode_mxfp4_2blocks(nib + (b0 + i) * 16, lut64, m000f, m0f00, wa, wb);
                s[i] = dot32_reg(wa, _mm512_loadu_si512((const void*)(yh + i * 32)), _mm512_loadu_si512((const void*)(yl + i * 32)));
                s[i + 1] = dot32_reg(wb, _mm512_loadu_si512((const void*)(yh + (i + 1) * 32)), _mm512_loadu_si512((const void*)(yl + (i + 1) * 32)));
            }
            acc += scale_and_sum8(reduce8_blocks_fast(s), Y0->sa + b0, sc + b0);
        }
        out_f32[r] = bf16_round_f32(acc * w0_s);
    }
}

static void fc2_rows(
    const uint8_t* rec, int r0, int r1,
    const Y2Prep* Y, int m, const float* weights, float* out_f32
) {
    if (m == 1) {
        fc2_m1_4row(rec, r0, r1, &Y[0], weights[0], out_f32);
        return;
    }
    const __m512i lut64 = make_e2m1_lut64();
    const __m512i m000f = _mm512_set1_epi16(0x000F);
    const __m512i m0f00 = _mm512_set1_epi16(0x0F00);
    const uint8_t* w2n_base = rec + OFF_W2N;
    const uint8_t* w2s_base = rec + OFF_W2S;

    for (int r = r0; r < r1; ++r) {
        const uint8_t* nib = w2n_base + (int64_t)r * (N / 2);
        const uint8_t* sc = w2s_base + (int64_t)r * B2;
        const uint8_t* pf_nib = (r + 2 < H) ? (w2n_base + (int64_t)(r + 2) * (N / 2)) : nullptr;
        const uint8_t* pf_sc = (r + 2 < H) ? (w2s_base + (int64_t)(r + 2) * B2) : nullptr;
        float acc[MAX_M];
        for (int t = 0; t < m; ++t) acc[t] = 0.0f;
        for (int c = 0; c < B2 / 8; ++c) {
            const int b0 = c * 8;
            if (pf_nib) {
                _mm_prefetch((const char*)(pf_nib + c * 128), _MM_HINT_T0);
                _mm_prefetch((const char*)(pf_nib + c * 128 + 64), _MM_HINT_T0);
                if (c == 0) {
                    _mm_prefetch((const char*)pf_sc, _MM_HINT_T0);
                    _mm_prefetch((const char*)(pf_sc + 64), _MM_HINT_T0);
                }
            }
            __m512i w16[8];
            for (int i = 0; i < 8; i += 2) {
                decode_mxfp4_2blocks(nib + (b0 + i) * 16, lut64, m000f, m0f00, w16[i], w16[i + 1]);
            }
            for (int t = 0; t < m; ++t) {
                __m512i s[8];
                const int16_t* yh = Y[t].hi + b0 * 32;
                const int16_t* yl = Y[t].lo + b0 * 32;
                for (int i = 0; i < 8; ++i) {
                    __m512i vh = _mm512_loadu_si512((const void*)(yh + i * 32));
                    __m512i vl = _mm512_loadu_si512((const void*)(yl + i * 32));
                    s[i] = dot32_reg(w16[i], vh, vl);
                }
                acc[t] += scale_and_sum8(reduce8_blocks_fast(s), Y[t].sa + b0, sc + b0);
            }
        }
        for (int t = 0; t < m; ++t) {
            out_f32[(int64_t)t * H + r] = bf16_round_f32(acc[t] * weights[t]);
        }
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
    int n_workers = 0;
    std::atomic<int> bar_cnt{0};
    std::atomic<int> bar_gen{0};
};

// Lock-free rings read by Python LRU placement manager after each step
constexpr int MISS_RING = 1 << 16;
struct MissEntry { int32_t seq, layer, expert, m; };

constexpr int USE_RING = 1 << 14;
struct UseEntry { int32_t seq, layer, n; int16_t ids[NANO_MAX_PAIRS]; };

constexpr int KPI_RING = 4096;
struct KpiEntry {
    int64_t seq, layer, n_pairs, n_experts, cpu_us, gpu_wait_prev_us;
};

struct NanoTier {
    int n_layers = 0;
    int nthreads = 0;
    int max_groups = MAX_GROUPS;
    int dispatcher_cpu = 1;
    int64_t spin_ns = 5000000;
    bool spin_hot = true;

    const uint8_t* store[NANO_MAX_LAYERS] = {};
    NanoRequest* reqs[NANO_MAX_LAYERS] = {};
    NanoAck* acks[NANO_MAX_LAYERS] = {};
    uint32_t expected_seq[NANO_MAX_LAYERS] = {};

    std::vector<int> cpus;
    std::vector<std::thread> workers;
    std::thread dispatcher;

    std::atomic<uint64_t> gen{0};
    std::atomic<uint32_t> wake_seq{0};
    std::atomic<int> n_sleeping{0};
    std::atomic<int> done{0};
    std::atomic<bool> stop{false};

    int active_groups = 0;
    int tid_to_group[MAX_THREADS];
    int tid_to_local[MAX_THREADS];
    GroupState groups[MAX_GROUPS];
    X1Prep tok_x[MAX_M];

    // Telemetry + LRU rings
    std::atomic<int64_t> total_layers{0}, total_miss_layers{0}, total_misses{0}, total_pairs{0};
    std::atomic<int64_t> miss_w{0}, miss_r{0};
    MissEntry miss_ring[MISS_RING];
    std::atomic<int64_t> use_w{0}, use_r{0};
    UseEntry use_ring[USE_RING];
    std::atomic<int64_t> kpi_w{0};
    KpiEntry kpi_ring[KPI_RING];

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
                        struct timespec fts = {0, 2000000};  // 2 ms safety timeout
                        syscall(SYS_futex, &wake_seq, FUTEX_WAIT_PRIVATE, ws, &fts, nullptr, 0);
                        n_sleeping.fetch_sub(1, std::memory_order_seq_cst);
                        t_end = now_ns() + spin_ns;
                    }
                }
            }
            if (stop.load(std::memory_order_acquire)) return;
            my_gen = g;

            int grp = tid_to_group[tid];
            if (grp >= 0 && grp < active_groups) {
                GroupState& G = groups[grp];
                int ltid = tid_to_local[tid];
                int nw = G.n_workers;
                // Exact balanced stripe across all nw threads!
                int g0 = (ltid * B2) / nw;
                int g1 = ((ltid + 1) * B2) / nw;
                if (g0 < g1) fc1_act_quant_groups(G.rec, g0, g1, G.X, G.m, G.Y);

                int bg = G.bar_gen.load(std::memory_order_acquire);
                if (G.bar_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == nw) {
                    G.bar_cnt.store(0, std::memory_order_relaxed);
                    G.bar_gen.store(bg + 1, std::memory_order_release);
                } else {
                    while (G.bar_gen.load(std::memory_order_acquire) == bg) _mm_pause();
                }

                int r0 = (ltid * H) / nw;
                int r1 = ((ltid + 1) * H) / nw;
                if (r0 < r1) fc2_rows(G.rec, r0, r1, G.Y, G.m, G.weights, G.out_f32);
            }
            done.fetch_add(1, std::memory_order_release);
        }
    }

    void run_wave(int n_jobs) {
        active_groups = n_jobs;
        int base = nthreads / n_jobs;
        int rem = nthreads % n_jobs;
        int cursor = 0;
        for (int g = 0; g < n_jobs; ++g) {
            int nw = base + (g < rem ? 1 : 0);
            groups[g].n_workers = nw;
            groups[g].bar_cnt.store(0, std::memory_order_relaxed);
            for (int k = 0; k < nw; ++k) {
                tid_to_group[cursor] = g;
                tid_to_local[cursor] = k;
                cursor++;
            }
        }
        for (; cursor < nthreads; ++cursor) { tid_to_group[cursor] = -1; tid_to_local[cursor] = 0; }
        done.store(0, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_seq_cst);
        if (n_sleeping.load(std::memory_order_seq_cst) > 0) {
            wake_seq.fetch_add(1, std::memory_order_seq_cst);
            syscall(SYS_futex, &wake_seq, FUTEX_WAKE_PRIVATE, nthreads, nullptr, nullptr, 0);
        }
        while (done.load(std::memory_order_acquire) < nthreads) _mm_pause();
    }

    void serve_layer(int l, uint32_t seq) {
        NanoRequest* req = reqs[l];
        NanoAck* ack = acks[l];
        const int M = std::min(std::max(0, (int)req->num_tokens), MAX_M);
        const int n_miss = std::min(std::max(0, (int)req->num_misses), NANO_MAX_PAIRS);
        const int n_all = std::min(std::max(0, (int)req->num_all_pairs), NANO_MAX_PAIRS);
        const int64_t t0 = now_ns();
        const int64_t prev_wait_us = (ack->t_wait_end_gpu_ns >= ack->t_wait_begin_gpu_ns)
            ? (int64_t)((ack->t_wait_end_gpu_ns - ack->t_wait_begin_gpu_ns) / 1000ULL) : 0;

        total_layers.fetch_add(1, std::memory_order_relaxed);
        total_pairs.fetch_add(n_all, std::memory_order_relaxed);

        // Log all routed ids for host LRU (only when buffer isn't overrun)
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

        // Zero output staging for M tokens
        memset(ack->staging, 0, (size_t)M * H * sizeof(float));

        // Prepare MXFP8 inputs only for tokens that actually have >=1 miss
        uint8_t tok_used[MAX_M] = {};
        for (int i = 0; i < n_miss; ++i) {
            int t = req->miss_tok[i];
            if (t >= 0 && t < M) tok_used[t] = 1;
        }
        for (int t = 0; t < M; ++t) {
            if (tok_used[t]) prep_x1_from_bf16(req->x_bf16 + (int64_t)t * H, tok_x[t]);
        }

        // Group missing pairs by distinct expert id
        int unique_e[NANO_MAX_PAIRS];
        int exp_to_slot[NANO_E];
        int grp_m[NANO_MAX_PAIRS];
        int grp_tok[NANO_MAX_PAIRS][MAX_M];
        float grp_wt[NANO_MAX_PAIRS][MAX_M];
        int n_uniq = 0;
        memset(exp_to_slot, -1, sizeof(exp_to_slot));

        for (int i = 0; i < n_miss; ++i) {
            int e = req->miss_exp[i];
            int t = req->miss_tok[i];
            if (e < 0 || e >= NANO_E || t < 0 || t >= M) continue;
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

        // Execute distinct experts in waves of <= max_groups
        const uint8_t* layer_store = store[l];
        const int max_g = std::min(max_groups, nthreads);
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
            // Accumulate weighted outputs into ack->staging
            for (int g = 0; g < ng; ++g) {
                GroupState& G = groups[g];
                for (int k = 0; k < G.m; ++k) {
                    float* dst = ack->staging + (int64_t)G.tok_ids[k] * H;
                    const float* src = G.out_f32 + (int64_t)k * H;
                    for (int r = 0; r < H; ++r) dst[r] += src[r];
                }
            }
        }

        ack->status = 0;
        std::atomic_thread_fence(std::memory_order_release);
        ack->seq = seq;

        const int64_t cpu_us = (now_ns() - t0) / 1000LL;
        // Log distinct misses to miss_ring + KPI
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
                    struct timespec ts = {0, 50000};  // 50 us idle sleep when server has no active requests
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

int64_t nano_req_bytes() { return (int64_t)sizeof(NanoRequest); }
int64_t nano_ack_bytes() { return (int64_t)sizeof(NanoAck); }

void* nano_tier_create(int n_layers, int nthreads, const int* cpus, int dispatcher_cpu, int max_groups, int64_t spin_us) {
    auto* T = new NanoTier();
    T->n_layers = std::min(n_layers, NANO_MAX_LAYERS);
    T->nthreads = std::max(1, std::min(nthreads, MAX_THREADS));
    T->dispatcher_cpu = dispatcher_cpu;
    T->max_groups = std::max(1, std::min(max_groups, MAX_GROUPS));
    T->spin_ns = (spin_us < 0) ? -1 : (spin_us * 1000LL);
    T->cpus.resize(T->nthreads);
    for (int i = 0; i < T->nthreads; ++i) T->cpus[i] = cpus ? cpus[i] : -1;
    for (int l = 0; l < T->n_layers; ++l) T->expected_seq[l] = 1;
    return T;
}

void nano_tier_bind_layer(void* ptr, int layer, const void* store_ptr, void* req_ptr, void* ack_ptr) {
    auto* T = (NanoTier*)ptr;
    if (layer < 0 || layer >= T->n_layers) return;
    T->store[layer] = (const uint8_t*)store_ptr;
    T->reqs[layer] = (NanoRequest*)req_ptr;
    T->acks[layer] = (NanoAck*)ack_ptr;
    T->expected_seq[layer] = 1;
}

void nano_tier_start(void* ptr) {
    auto* T = (NanoTier*)ptr;
    T->stop.store(false, std::memory_order_release);
    T->workers.reserve(T->nthreads);
    for (int i = 0; i < T->nthreads; ++i) {
        T->workers.emplace_back([T, i]() { T->worker_loop(i); });
    }
    T->dispatcher = std::thread([T]() { T->dispatcher_loop(); });
}

void nano_tier_stop(void* ptr) {
    if (!ptr) return;
    auto* T = (NanoTier*)ptr;
    T->stop.store(true, std::memory_order_release);
    T->wake_seq.fetch_add(1, std::memory_order_release);
    syscall(SYS_futex, &T->wake_seq, FUTEX_WAKE_PRIVATE, T->nthreads, nullptr, nullptr, 0);
    if (T->dispatcher.joinable()) T->dispatcher.join();
    for (auto& w : T->workers) if (w.joinable()) w.join();
    delete T;
}

// Drain miss_ring into caller buffer [max_n, 4] int32 (seq, layer, expert, m)
int nano_tier_drain_misses(void* ptr, int32_t* out, int max_n) {
    auto* T = (NanoTier*)ptr;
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

// Drain use_ring into caller buffers: meta [max_n, 3] (seq, layer, n), ids [max_n, NANO_MAX_PAIRS] int16
int nano_tier_drain_uses(void* ptr, int32_t* meta_out, int16_t* ids_out, int max_n) {
    auto* T = (NanoTier*)ptr;
    int64_t r = T->use_r.load(std::memory_order_relaxed);
    int64_t w = T->use_w.load(std::memory_order_acquire);
    int n = (int)std::min<int64_t>(w - r, max_n);
    for (int i = 0; i < n; ++i) {
        const UseEntry& u = T->use_ring[(r + i) & (USE_RING - 1)];
        meta_out[i * 3 + 0] = u.seq;
        meta_out[i * 3 + 1] = u.layer;
        meta_out[i * 3 + 2] = u.n;
        memcpy(ids_out + (size_t)i * NANO_MAX_PAIRS, u.ids, (size_t)u.n * sizeof(int16_t));
    }
    T->use_r.store(r + n, std::memory_order_release);
    return n;
}

void nano_tier_stats(void* ptr, int64_t* out6) {
    auto* T = (NanoTier*)ptr;
    out6[0] = T->total_layers.load(std::memory_order_relaxed);
    out6[1] = T->total_miss_layers.load(std::memory_order_relaxed);
    out6[2] = T->total_misses.load(std::memory_order_relaxed);
    out6[3] = T->total_pairs.load(std::memory_order_relaxed);
    // Compute recent avg cpu_us and gpu_wait_us over last <= 256 KPI entries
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
