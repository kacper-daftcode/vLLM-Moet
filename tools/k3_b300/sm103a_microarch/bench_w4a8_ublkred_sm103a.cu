// SPDX-License-Identifier: Apache-2.0
// Standalone B300 (`sm_103a`) Verification & Cold-L2 AB/BA Benchmark Harness for
// `w4a8_2cta_ublkred_sm103a.cuh` (2-CTA Cluster=2 W4A8 TMA 16U4 + UTCQMMA + UBLKRED.ADD.BF16).
//
// Build (on B300 / CUDA 13.3):
//   nvcc -gencode arch=compute_103a,code=sm_103a -O3 -std=c++17 \
//        tools/k3_b300/sm103a_microarch/bench_w4a8_ublkred_sm103a.cu \
//        -lcuda -lcublasLt -o bench_w4a8_ublkred_sm103a
//
// Usage:
//   ./bench_w4a8_ublkred_sm103a --verify-only
//   ./bench_w4a8_ublkred_sm103a --N 18944 --K 16384 --M 32 --persist-clusters 296 --pairs 40

#include <cublasLt.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "w4a8_2cta_ublkred_sm103a.cuh"

#define CHECK_CUDA(expr)                                                          \
    do {                                                                          \
        cudaError_t _e = (expr);                                                  \
        if (_e != cudaSuccess) {                                                  \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",                  \
                    int(_e), cudaGetErrorString(_e), __FILE__, __LINE__, #expr);  \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

#define CHECK_CU(expr)                                                            \
    do {                                                                          \
        CUresult _r = (expr);                                                     \
        if (_r != CUDA_SUCCESS) {                                                 \
            const char* _s = nullptr;                                             \
            cuGetErrorString(_r, &_s);                                            \
            fprintf(stderr, "CU error %d (%s) at %s:%d: %s\n",                    \
                    int(_r), _s ? _s : "?", __FILE__, __LINE__, #expr);           \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

#define CHECK_LT(expr)                                                            \
    do {                                                                          \
        cublasStatus_t _s = (expr);                                               \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                        \
            fprintf(stderr, "cuBLASLt error %d at %s:%d: %s\n",                   \
                    int(_s), __FILE__, __LINE__, #expr);                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

__global__ void w4a8_l2_flush_kernel(uint4* buf, size_t n_vec, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 0x9e3779b9u, seed + 17u, seed ^ 0x85ebca6bu);
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = v;
    }
}

static inline float rand_f(uint64_t& st) {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    uint32_t u = static_cast<uint32_t>((st * 2685821657736338717ULL) >> 32);
    return (static_cast<float>(u & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f;
}

static inline float bf16_to_f32(__nv_bfloat16 b) {
    uint16_t bits;
    memcpy(&bits, &b, 2);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static bool verify_policy_gates() {
    using namespace moet_b300;
    const auto d_large = evaluate_w4a8_ublkred_admission(18944, 16384, 32, 103);
    const auto d_wide = evaluate_w4a8_ublkred_admission(18944, 8192, 16, 103);
    const auto d_small = evaluate_w4a8_ublkred_admission(8192, 8192, 32, 103);
    const auto d_arch = evaluate_w4a8_ublkred_admission(18944, 16384, 32, 120);
    const auto d_batch = evaluate_w4a8_ublkred_admission(18944, 16384, 64, 103);
    const auto d_align = evaluate_w4a8_ublkred_admission(18944 + 64, 16384, 32, 103);

    bool ok = true;
    ok &= d_large.admitted && (d_large.status == W4A8AdmissionStatus::kAdmitted);
    ok &= d_wide.admitted && (d_wide.status == W4A8AdmissionStatus::kAdmitted);
    ok &= (!d_small.admitted) && (d_small.status == W4A8AdmissionStatus::kRejectSmallWeightMatrix);
    ok &= (!d_arch.admitted) && (d_arch.status == W4A8AdmissionStatus::kRejectArchNotSm103a);
    ok &= (!d_batch.admitted) && (d_batch.status == W4A8AdmissionStatus::kRejectBatchOutOfRange);
    ok &= (!d_align.admitted) && (d_align.status == W4A8AdmissionStatus::kRejectShapeUnaligned);
    printf("[POLICY] large_18944x16384=%d wide_18944x8192=%d small_8192x8192_rejected=%d arch120_rejected=%d ok=%d\n",
           int(d_large.admitted), int(d_wide.admitted), int(!d_small.admitted), int(!d_arch.admitted), int(ok));
    return ok;
}

static bool verify_all() {
    using namespace moet_b300;
    if (!verify_policy_gates()) {
        return false;
    }

    int occ_m1 = 0, occ_m16 = 0, occ_m32 = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ_m1, w4a8_2cta_ublkred_4cta_kernel<W4A8UblkredMode::kW4A8_E4M3, 1>, 192, 0));
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ_m16, w4a8_2cta_ublkred_4cta_kernel<W4A8UblkredMode::kW4A8_E4M3, 16>, 192, 0));
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &occ_m32, w4a8_2cta_ublkred_4cta_kernel<W4A8UblkredMode::kW4A8_E4M3, 32>, 192, 0));
    printf("[OCCUPANCY] ublkred_4cta M1=%d M16=%d M32=%d CTAs/SM\n", occ_m1, occ_m16, occ_m32);

    const int N = 1024;
    const int K = 2048;
    const int K_sf = K / 32;
    const int K_sf_u32 = K / 128;

    uint64_t rng = 0x123456789ABCDEF0ULL;
    std::vector<uint8_t> hW_fp4(N * (K / 2)), hW_fp8(N * K);
    std::vector<uint8_t> hX_e4(32 * K), hX_e3(32 * K);
    std::vector<uint8_t> hSFA(N * K_sf), hSFB(32 * K_sf);

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K_sf; ++b) {
            hSFA[r * K_sf + b] = static_cast<uint8_t>(125 + ((r * 7 + b * 13) % 5));
            float blk[32];
            for (int i = 0; i < 32; ++i) blk[i] = rand_f(rng);
            for (int i = 0; i < 16; ++i) {
                uint8_t n0 = encode_e2m1_rn(blk[2 * i]) & 0xFu;
                uint8_t n1 = encode_e2m1_rn(blk[2 * i + 1]) & 0xFu;
                hW_fp4[r * (K / 2) + b * 16 + i] = static_cast<uint8_t>(n0 | (n1 << 4));
            }
            for (int i = 0; i < 32; ++i) {
                hW_fp8[r * K + b * 32 + i] = encode_e4m3_rn(blk[i]);
            }
        }
    }
    for (int r = 0; r < 32; ++r) {
        for (int b = 0; b < K_sf; ++b) {
            hSFB[r * K_sf + b] = static_cast<uint8_t>(126 + ((r * 5 + b * 11) % 4));
            float blk[32];
            for (int i = 0; i < 32; ++i) blk[i] = rand_f(rng);
            for (int i = 0; i < 32; ++i) {
                hX_e4[r * K + b * 32 + i] = encode_e4m3_rn(blk[i]);
                hX_e3[r * K + b * 32 + i] = encode_e3m4_rn(blk[i]);
            }
        }
    }

    uint8_t *dW4, *dW8, *dXe4, *dXe3;
    uint32_t *dSFA, *dSFB;
    __nv_bfloat16* dC_bf16;
    CHECK_CUDA(cudaMalloc(&dW4, hW_fp4.size()));
    CHECK_CUDA(cudaMalloc(&dW8, hW_fp8.size()));
    CHECK_CUDA(cudaMalloc(&dXe4, hX_e4.size()));
    CHECK_CUDA(cudaMalloc(&dXe3, hX_e3.size()));
    CHECK_CUDA(cudaMalloc(&dSFA, N * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dSFB, 32 * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dC_bf16, N * 32 * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMemcpy(dW4, hW_fp4.data(), hW_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dW8, hW_fp8.data(), hW_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dXe4, hX_e4.data(), hX_e4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dXe3, hX_e3.data(), hX_e3.size(), cudaMemcpyHostToDevice));

    std::vector<uint32_t> hSFA_t(K_sf_u32 * N), hSFB_t(K_sf_u32 * 32);
    for (int kt = 0; kt < K_sf_u32; ++kt) {
        for (int r = 0; r < N; ++r) {
            const uint8_t* p = &hSFA[r * K_sf + kt * 4];
            hSFA_t[kt * N + r] = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                               | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        }
        for (int r = 0; r < 32; ++r) {
            const uint8_t* p = &hSFB[r * K_sf + kt * 4];
            hSFB_t[kt * 32 + r] = uint32_t(p[0]) | (uint32_t(p[1]) << 8)
                                | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
        }
    }
    CHECK_CUDA(cudaMemcpy(dSFA, hSFA_t.data(), hSFA_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSFB, hSFB_t.data(), hSFB_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    CUtensorMap tm_w4{}, tm_w8{}, tm_xe4{}, tm_xe3{};
    CHECK_CU(make_w4a8_tmap_16u4_sw128b(&tm_w4, dW4, K, N, 128u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_w8, dW8, K, N, 128u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_xe4, dXe4, K, 32, 16u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_xe3, dXe3, K, 32, 16u));

    // Confirm fail-closed launcher rejects small (1024x2048 < 128 MiB) when bypass=false
    cudaError_t small_err = launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E4M3>(
        32, 4, tm_w4, tm_xe4, dSFA, dSFB, dC_bf16, N, K, nullptr, false, false);
    if (small_err != cudaErrorNotSupported) {
        fprintf(stderr, "Expected cudaErrorNotSupported on small shape, got %d\n", int(small_err));
        return false;
    }

    auto compute_ref = [&](W4A8UblkredMode mode) {
        std::vector<double> ref(N * 32, 0.0);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < 32; ++c) {
                double acc = 0.0;
                for (int b = 0; b < K_sf; ++b) {
                    double sa = decode_ue8m0(hSFA[r * K_sf + b]);
                    double sb = decode_ue8m0(hSFB[c * K_sf + b]);
                    double dot = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        int k = b * 32 + i;
                        double wa = 0.0, xb = 0.0;
                        if (mode == W4A8UblkredMode::kMXFP8) {
                            wa = decode_e4m3(hW_fp8[r * K + k]);
                            xb = decode_e4m3(hX_e4[c * K + k]);
                        } else if (mode == W4A8UblkredMode::kW4A8_E4M3) {
                            uint8_t pk = hW_fp4[r * (K / 2) + (k >> 1)];
                            wa = decode_e2m1((k & 1) ? (pk >> 4) : (pk & 0xF));
                            xb = decode_e4m3(hX_e4[c * K + k]);
                        } else {
                            uint8_t pk = hW_fp4[r * (K / 2) + (k >> 1)];
                            wa = decode_e2m1((k & 1) ? (pk >> 4) : (pk & 0xF));
                            xb = decode_e3m4(hX_e3[c * K + k]);
                        }
                        dot += wa * xb;
                    }
                    acc += dot * sa * sb;
                }
                ref[r * 32 + c] = acc;
            }
        }
        return ref;
    };

    auto ref_w4_e4 = compute_ref(W4A8UblkredMode::kW4A8_E4M3);
    auto ref_w4_e3 = compute_ref(W4A8UblkredMode::kW4A8_E3M4);
    auto ref_mxfp8 = compute_ref(W4A8UblkredMode::kMXFP8);

    auto check_case = [&](const char* name, W4A8UblkredMode mode, const CUtensorMap& tw, const CUtensorMap& tx,
                          int M_act, int num_clusters, const std::vector<double>& ref) -> bool {
        CHECK_CUDA(cudaMemset(dC_bf16, 0, N * M_act * sizeof(__nv_bfloat16)));
        cudaError_t err = cudaSuccess;
        if (mode == W4A8UblkredMode::kW4A8_E4M3) {
            err = launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E4M3>(
                M_act, num_clusters, tw, tx, dSFA, dSFB, dC_bf16, N, K, nullptr, false, true);
        } else if (mode == W4A8UblkredMode::kW4A8_E3M4) {
            err = launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E3M4>(
                M_act, num_clusters, tw, tx, dSFA, dSFB, dC_bf16, N, K, nullptr, false, true);
        } else {
            err = launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kMXFP8>(
                M_act, num_clusters, tw, tx, dSFA, dSFB, dC_bf16, N, K, nullptr, false, true);
        }
        CHECK_CUDA(err);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hC(N * M_act);
        CHECK_CUDA(cudaMemcpy(hC.data(), dC_bf16, hC.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        int nans = 0, bad = 0;
        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0, dot_gr = 0.0, sum_sq_got = 0.0;
        double rms_ref = 0.0;
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < M_act; ++c) rms_ref += ref[r * 32 + c] * ref[r * 32 + c];
        }
        rms_ref = std::sqrt(rms_ref / double(N * M_act));

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < M_act; ++c) {
                float got = bf16_to_f32(hC[r * M_act + c]);
                double rf = ref[r * 32 + c];
                if (!std::isfinite(got)) {
                    ++nans;
                    ++bad;
                    continue;
                }
                double err_v = std::fabs(double(got) - rf);
                if (err_v > max_abs) max_abs = err_v;
                sum_sq_err += err_v * err_v;
                sum_sq_ref += rf * rf;
                sum_sq_got += double(got) * double(got);
                dot_gr += double(got) * rf;
                double tol = 0.03 * std::fabs(rf) + 0.03 * rms_ref + 1e-2;
                if (err_v > tol) ++bad;
            }
        }
        double rel_l2 = std::sqrt(sum_sq_err / (sum_sq_ref + 1e-18));
        double cos_sim = dot_gr / (std::sqrt(sum_sq_got * sum_sq_ref) + 1e-18);
        printf("[VERIFY] %-28s M=%2d P=%2d nans=%d bad=%d/%d max_abs=%.4f rel_l2=%.5f cos=%.6f\n",
               name, M_act, num_clusters, nans, bad, N * M_act, max_abs, rel_l2, cos_sim);
        return (nans == 0) && (bad == 0) && (cos_sim > 0.9998);
    };

    bool ok = true;
    ok &= check_case("W4A8_4CTA_UBLKCP_FULLK",  W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4, 32,  4, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_PERSIST_4ITEM", W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4, 32,  1, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_UBLKRED_SK8",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4,  1, 32, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_UBLKRED_SK8",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4,  4, 32, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_UBLKRED_SK8",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4,  8, 32, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_UBLKRED_SK8",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4, 16, 32, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_UBLKRED_SK8",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4, 32, 32, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_STREAMK_P13",   W4A8UblkredMode::kW4A8_E4M3, tm_w4, tm_xe4, 32, 13, ref_w4_e4);
    ok &= check_case("W4A8_4CTA_E3M4_SK8",      W4A8UblkredMode::kW4A8_E3M4, tm_w4, tm_xe3, 32, 32, ref_w4_e3);
    ok &= check_case("MXFP8_4CTA_UBLKRED_SK8",  W4A8UblkredMode::kMXFP8,     tm_w8, tm_xe4, 32, 32, ref_mxfp8);

    cudaFree(dW4);
    cudaFree(dW8);
    cudaFree(dXe4);
    cudaFree(dXe3);
    cudaFree(dSFA);
    cudaFree(dSFB);
    cudaFree(dC_bf16);
    return ok;
}

struct PairStats {
    double med_a_us;
    double med_b_us;
    double speedup_a_over_b;
    int b_wins;
    int pairs;
};

template <typename FnA, typename FnB>
static PairStats run_cold_l2_abba(FnA&& fnA, FnB&& fnB, uint4* d_flush, size_t flush_vecs, int n_pairs) {
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    for (int i = 0; i < 4; ++i) {
        w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(i));
        fnA();
        w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(i + 100));
        fnB();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> ta(n_pairs), tb(n_pairs);
    int b_wins = 0;
    for (int p = 0; p < n_pairs; ++p) {
        float msA = 0.0f, msB = 0.0f;
        if ((p & 1) == 0) {
            w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 1));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnA();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msA, ev0, ev1));

            w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 2));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnB();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msB, ev0, ev1));
        } else {
            w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 1));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnB();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msB, ev0, ev1));

            w4a8_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 2));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnA();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msA, ev0, ev1));
        }
        ta[p] = static_cast<double>(msA) * 1000.0;
        tb[p] = static_cast<double>(msB) * 1000.0;
        if (tb[p] < ta[p]) ++b_wins;
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));

    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    };
    double ma = med(ta), mb = med(tb);
    return PairStats{ma, mb, ma / mb, b_wins, n_pairs};
}

struct CublasLtFp8 {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    void* ws = nullptr;
    size_t ws_bytes = 32 * 1024 * 1024;
    bool ready = false;
    float alpha = 1.0f, beta = 0.0f;

    void init(int M_decode, int N_out, int K) {
        CHECK_LT(cublasLtCreate(&handle));
        CHECK_CUDA(cudaMalloc(&ws, ws_bytes));
        CHECK_LT(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        CHECK_LT(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
        CHECK_LT(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N_out, K));
        CHECK_LT(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M_decode, K));
        CHECK_LT(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N_out, M_decode, N_out));

        cublasLtMatmulPreference_t pref;
        CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
        CHECK_LT(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t res[8];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 8, res, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            algo = res[0].algo;
            ready = true;
        }
    }

    void run(const void* dW, const void* dX, void* dC_bf16) {
        if (!ready) return;
        CHECK_LT(cublasLtMatmul(
            handle, opDesc, &alpha, dW, aDesc, dX, bDesc, &beta,
            dC_bf16, cDesc, dC_bf16, cDesc, &algo, ws, ws_bytes, nullptr));
    }

    void destroy() {
        if (aDesc) cublasLtMatrixLayoutDestroy(aDesc);
        if (bDesc) cublasLtMatrixLayoutDestroy(bDesc);
        if (cDesc) cublasLtMatrixLayoutDestroy(cDesc);
        if (opDesc) cublasLtMatmulDescDestroy(opDesc);
        if (handle) cublasLtDestroy(handle);
        if (ws) cudaFree(ws);
    }
};

static int run_bench(int N_out, int K, int M_filter, int persist_clusters, int n_pairs) {
    using namespace moet_b300;
    const int test_m = (M_filter > 0) ? M_filter : 32;
    const auto dec = evaluate_w4a8_ublkred_admission(N_out, K, test_m, 103);
    if (!dec.admitted) {
        fprintf(stderr, "REFUSED by W4A8 shape admission policy (N=%d K=%d M=%d status=%d fp8_mib=%.2f < 128 MiB)\n",
                N_out, K, test_m, int(dec.status), double(dec.fp8_weight_bytes) / (1024.0 * 1024.0));
        return 3;
    }

    const int K_sf_u32 = K / 128;
    const size_t flush_bytes = 256ULL * 1024 * 1024;
    const size_t flush_vecs = flush_bytes / sizeof(uint4);

    uint8_t *dW4, *dW8, *dXe4, *dXe3;
    uint32_t *dSFA, *dSFB;
    __nv_bfloat16* dC_bf16;
    uint4* d_flush;

    CHECK_CUDA(cudaMalloc(&dW4, static_cast<size_t>(N_out) * (K / 2)));
    CHECK_CUDA(cudaMalloc(&dW8, static_cast<size_t>(N_out) * K));
    CHECK_CUDA(cudaMalloc(&dXe4, static_cast<size_t>(32) * K));
    CHECK_CUDA(cudaMalloc(&dXe3, static_cast<size_t>(32) * K));
    CHECK_CUDA(cudaMalloc(&dSFA, static_cast<size_t>(N_out) * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dSFB, static_cast<size_t>(32) * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dC_bf16, static_cast<size_t>(N_out) * 32 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

    CHECK_CUDA(cudaMemset(dW4, 0x22, static_cast<size_t>(N_out) * (K / 2)));
    CHECK_CUDA(cudaMemset(dW8, 0x38, static_cast<size_t>(N_out) * K));
    CHECK_CUDA(cudaMemset(dXe4, 0x38, static_cast<size_t>(32) * K));
    CHECK_CUDA(cudaMemset(dXe3, 0x30, static_cast<size_t>(32) * K));
    CHECK_CUDA(cudaMemset(dSFA, 0x7F, static_cast<size_t>(N_out) * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(dSFB, 0x7F, static_cast<size_t>(32) * K_sf_u32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(dC_bf16, 0, static_cast<size_t>(N_out) * 32 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemset(d_flush, 0x5A, flush_bytes));

    CUtensorMap tm_w4{}, tm_w8{}, tm_xe4{}, tm_xe3{};
    CHECK_CU(make_w4a8_tmap_16u4_sw128b(&tm_w4, dW4, K, N_out, 128u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_w8, dW8, K, N_out, 128u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_xe4, dXe4, K, 32, 16u));
    CHECK_CU(make_w4a8_tmap_u8_sw128b(&tm_xe3, dXe3, K, 32, 16u));

    std::vector<int> ms;
    if (M_filter > 0) {
        ms.push_back(M_filter);
    } else {
        ms = {1, 4, 8, 16, 32};
    }

    const double w4_bytes = static_cast<double>(dec.w4a8_total_bytes);
    const double fp8_bytes = static_cast<double>(dec.fp8_total_bytes);
    const double vram_savings_pct = -100.0 * (1.0 - w4_bytes / fp8_bytes);

    printf("{\n  \"shape\": {\"N\": %d, \"K\": %d, \"persist_clusters\": %d, \"persist_ctas\": %d, \"pairs\": %d},\n",
           N_out, K, persist_clusters, persist_clusters * 2, n_pairs);
    printf("  \"weights_mib\": {\"w4a8_with_scales\": %.2f, \"mxfp8_with_scales\": %.2f, \"vram_delta_pct\": %.2f},\n",
           w4_bytes / (1024.0 * 1024.0), fp8_bytes / (1024.0 * 1024.0), vram_savings_pct);
    printf("  \"results\": [\n");

    for (size_t mi = 0; mi < ms.size(); ++mi) {
        const int M = ms[mi];
        auto launch_w4_kern = [&]() {
            CHECK_CUDA(launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E4M3>(
                M, persist_clusters, tm_w4, tm_xe4, dSFA, dSFB, dC_bf16, N_out, K, nullptr, false, false));
        };
        auto launch_w4_e2e = [&]() {
            CHECK_CUDA(launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E4M3>(
                M, persist_clusters, tm_w4, tm_xe4, dSFA, dSFB, dC_bf16, N_out, K, nullptr, true, false));
        };
        auto launch_w4_e3m4 = [&]() {
            CHECK_CUDA(launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kW4A8_E3M4>(
                M, persist_clusters, tm_w4, tm_xe3, dSFA, dSFB, dC_bf16, N_out, K, nullptr, false, false));
        };
        auto launch_mxfp8 = [&]() {
            CHECK_CUDA(launch_w4a8_2cta_ublkred_sm103a<W4A8UblkredMode::kMXFP8>(
                M, persist_clusters, tm_w8, tm_xe4, dSFA, dSFB, dC_bf16, N_out, K, nullptr, false, false));
        };

        CublasLtFp8 lt;
        lt.init(M, N_out, K);
        auto launch_lt = [&]() { lt.run(dW8, dXe4, dC_bf16); };

        PairStats s_fp8_vs_w4 = run_cold_l2_abba(launch_mxfp8, launch_w4_kern, d_flush, flush_vecs, n_pairs);
        PairStats s_lt_vs_w4_kern = lt.ready
            ? run_cold_l2_abba(launch_lt, launch_w4_kern, d_flush, flush_vecs, n_pairs)
            : PairStats{0, 0, 0, 0, 0};
        PairStats s_lt_vs_w4_e2e = lt.ready
            ? run_cold_l2_abba(launch_lt, launch_w4_e2e, d_flush, flush_vecs, n_pairs)
            : PairStats{0, 0, 0, 0, 0};
        PairStats s_e4_vs_e3 = run_cold_l2_abba(launch_w4_kern, launch_w4_e3m4, d_flush, flush_vecs, n_pairs);
        lt.destroy();

        const double w4_eff_fp8_gbs = (fp8_bytes / (s_lt_vs_w4_kern.med_b_us * 1e-6)) / 1e9;
        printf("    {\"M\": %d, "
               "\"w4a8_ublkred_kern_us\": %.3f, \"cublaslt_fp8_us\": %.3f, "
               "\"w4a8_kern_vs_cublaslt_speedup\": %.4f, \"w4a8_kern_vs_cublaslt_wins\": %d, "
               "\"w4a8_e2e_us\": %.3f, \"w4a8_e2e_vs_cublaslt_speedup\": %.4f, \"w4a8_e2e_vs_cublaslt_wins\": %d, "
               "\"mxfp8_ublkred_us\": %.3f, \"w4a8_vs_mxfp8_speedup\": %.4f, \"w4a8_vs_mxfp8_wins\": %d, "
               "\"w4a8_e3m4_us\": %.3f, \"w4a8_eff_fp8_gbs\": %.1f}%s\n",
               M,
               s_lt_vs_w4_kern.med_b_us, s_lt_vs_w4_kern.med_a_us,
               s_lt_vs_w4_kern.speedup_a_over_b, s_lt_vs_w4_kern.b_wins,
               s_lt_vs_w4_e2e.med_b_us, s_lt_vs_w4_e2e.speedup_a_over_b, s_lt_vs_w4_e2e.b_wins,
               s_fp8_vs_w4.med_a_us, s_fp8_vs_w4.speedup_a_over_b, s_fp8_vs_w4.b_wins,
               s_e4_vs_e3.med_b_us, w4_eff_fp8_gbs,
               (mi + 1 < ms.size()) ? "," : "");
        fflush(stdout);
    }
    printf("  ]\n}\n");

    cudaFree(dW4);
    cudaFree(dW8);
    cudaFree(dXe4);
    cudaFree(dXe3);
    cudaFree(dSFA);
    cudaFree(dSFB);
    cudaFree(dC_bf16);
    cudaFree(d_flush);
    return 0;
}

int main(int argc, char** argv) {
    bool verify_only = false;
    int N_out = 18944, K = 16384, M_filter = 32, persist_clusters = 296, n_pairs = 40;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (strcmp(argv[i], "--N") == 0 && i + 1 < argc) N_out = atoi(argv[++i]);
        else if (strcmp(argv[i], "--K") == 0 && i + 1 < argc) K = atoi(argv[++i]);
        else if (strcmp(argv[i], "--M") == 0 && i + 1 < argc) M_filter = atoi(argv[++i]);
        else if (strcmp(argv[i], "--persist-clusters") == 0 && i + 1 < argc) persist_clusters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--pairs") == 0 && i + 1 < argc) n_pairs = atoi(argv[++i]);
    }

    CHECK_CU(cuInit(0));
    if (verify_only) {
        bool ok = verify_all();
        printf("VERIFY_W4A8_UBLKRED=%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 2;
    }
    return run_bench(N_out, K, M_filter, persist_clusters, n_pairs);
}
