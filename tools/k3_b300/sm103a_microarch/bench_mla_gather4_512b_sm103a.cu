// SPDX-License-Identifier: Apache-2.0
// Standalone B300 (`sm_103a`) Verification & Cold-L2 AB/BA Benchmark Harness for
// `mla_tma_gather4_512b_sm103a.cuh` (4-stage L2_256B `512 B` Sparse MLA `TMA GATHER4`).
//
// Build (on B300 / CUDA 13.3):
//   nvcc -gencode arch=compute_103a,code=sm_103a -O3 -std=c++17 \
//        tools/k3_b300/sm103a_microarch/bench_mla_gather4_512b_sm103a.cu \
//        -lcuda -o bench_mla_gather4_512b_sm103a
//
// Usage:
//   ./bench_mla_gather4_512b_sm103a --verify-only
//   ./bench_mla_gather4_512b_sm103a --pairs 40

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "mla_tma_gather4_512b_sm103a.cuh"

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

__global__ void mla_g4_l2_flush_kernel(uint4* buf, size_t n_vec, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(seed, seed ^ 0x9e3779b9u, seed + 17u, seed ^ 0x85ebca6bu);
    for (size_t i = idx; i < n_vec; i += stride) {
        buf[i] = v;
    }
}

struct PairStats {
    double med_a_us;
    double med_b_us;
    double speedup_a_over_b;
    int b_wins;
};

template <typename FnA, typename FnB>
static PairStats run_abba(FnA&& fnA, FnB&& fnB, uint4* d_flush, size_t flush_vecs, int n_pairs) {
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    for (int i = 0; i < 4; ++i) {
        mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(i));
        fnA();
        mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(i + 50));
        fnB();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> ta(n_pairs), tb(n_pairs);
    int b_wins = 0;
    for (int p = 0; p < n_pairs; ++p) {
        float msA = 0.0f, msB = 0.0f;
        if ((p & 1) == 0) {
            mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 1));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnA();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msA, ev0, ev1));

            mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 2));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnB();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msB, ev0, ev1));
        } else {
            mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 1));
            CHECK_CUDA(cudaEventRecord(ev0));
            fnB();
            CHECK_CUDA(cudaEventRecord(ev1));
            CHECK_CUDA(cudaEventSynchronize(ev1));
            CHECK_CUDA(cudaEventElapsedTime(&msB, ev0, ev1));

            mla_g4_l2_flush_kernel<<<296, 256>>>(d_flush, flush_vecs, static_cast<uint32_t>(p * 2 + 2));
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
        return (v.size() & 1) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    double ma = med(ta), mb = med(tb);
    return PairStats{ma, mb, ma / mb, b_wins};
}

static bool verify_policy_gates() {
    using namespace moet_b300;
    const auto d16 = evaluate_mla_tma_gather4_policy(16, 103);
    const auto d32 = evaluate_mla_tma_gather4_policy(32, 103);
    const auto d64 = evaluate_mla_tma_gather4_policy(64, 103);
    const auto d128 = evaluate_mla_tma_gather4_policy(128, 103, /*prefer_l2_256b=*/true);
    const auto d256 = evaluate_mla_tma_gather4_policy(256, 103);
    const auto d512 = evaluate_mla_tma_gather4_policy(512, 103);
    const auto d512_l256 = evaluate_mla_tma_gather4_policy(512, 103, /*prefer_l2_256b=*/true);
    const auto d512_sm100 = evaluate_mla_tma_gather4_policy(512, 100);
    const auto d32_sm120 = evaluate_mla_tma_gather4_policy(32, 120);
    const auto dbad = evaluate_mla_tma_gather4_policy(20, 103);

    bool ok = true;
    ok &= (!d16.use_tma_gather4) && (d16.backend == MlaGather4Backend::kFallbackLdgSts);
    ok &= d32.use_tma_gather4 && (d32.backend == MlaGather4Backend::kTmaGather4L2_64B);
    ok &= d64.use_tma_gather4 && (d64.backend == MlaGather4Backend::kTmaGather4L2_64B);
    ok &= d128.use_tma_gather4 && (d128.backend == MlaGather4Backend::kTmaGather4L2_None);
    ok &= d256.use_tma_gather4 && (d256.backend == MlaGather4Backend::kTmaGather4L2_None);
    ok &= d512.use_tma_gather4 && (d512.backend == MlaGather4Backend::kTmaGather4L2_None);
    ok &= d512_l256.use_tma_gather4 && (d512_l256.backend == MlaGather4Backend::kTmaGather4L2_256B);
    ok &= (!d512_sm100.use_tma_gather4) && (d512_sm100.backend == MlaGather4Backend::kFallbackLdgSts);
    ok &= (!d32_sm120.use_tma_gather4) && (d32_sm120.backend == MlaGather4Backend::kFallbackLdgSts);
    ok &= (!dbad.use_tma_gather4) && (dbad.backend == MlaGather4Backend::kRejectedInvalid);
    ok &= is_valid_mbar_expect_tx((1u << 20) - 1u) && !is_valid_mbar_expect_tx(1u << 20);
    printf("[POLICY] row32_l64=%d row64_l64=%d row128_none=%d row512_none=%d sm100_fb=%d sm120_fb=%d ok=%d\n",
           int(d32.backend == MlaGather4Backend::kTmaGather4L2_64B),
           int(d64.backend == MlaGather4Backend::kTmaGather4L2_64B),
           int(d128.backend == MlaGather4Backend::kTmaGather4L2_None),
           int(d512.backend == MlaGather4Backend::kTmaGather4L2_None),
           int(!d512_sm100.use_tma_gather4), int(!d32_sm120.use_tma_gather4), int(ok));
    return ok;
}

int main(int argc, char** argv) {
    using namespace moet_b300;
    bool verify_only = false;
    int n_pairs = 40;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
        else if (strcmp(argv[i], "--pairs") == 0 && i + 1 < argc) n_pairs = atoi(argv[++i]);
    }
    CHECK_CU(cuInit(0));

    if (!verify_policy_gates()) {
        return 2;
    }

    const int n_ctas = verify_only ? 16 : 296;
    const int n_rows_pool = verify_only ? 8192 : 524288;  // 256 MiB KV pool in bench mode
    const int rows_per_cta = verify_only ? 128 : 1024;    // 148 MiB gathered/call in bench mode

    std::vector<uint32_t> hPool(static_cast<size_t>(n_rows_pool) * kB300MlaGather4RowU32);
    for (size_t i = 0; i < hPool.size(); ++i) {
        hPool[i] = static_cast<uint32_t>((i * 2654435761ULL) ^ (i >> 7));
    }
    std::vector<int32_t> hIdx(static_cast<size_t>(n_ctas) * rows_per_cta);
    uint64_t rng = 0xCAFEBABE12345678ULL;
    for (size_t i = 0; i < hIdx.size(); ++i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        hIdx[i] = static_cast<int32_t>((rng * 2685821657736338717ULL) % static_cast<uint64_t>(n_rows_pool));
    }

    uint4* dPool;
    int32_t* dIdx;
    uint32_t *dOutA, *dOutB;
    CHECK_CUDA(cudaMalloc(&dPool, hPool.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dIdx, hIdx.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&dOutA, static_cast<size_t>(n_ctas) * 128 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dOutB, static_cast<size_t>(n_ctas) * 128 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(dPool, hPool.data(), hPool.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    CUtensorMap tm{};
    CHECK_CU(make_mla_gather4_512b_tmap(&tm, dPool, static_cast<uint64_t>(n_rows_pool)));

    // Verify LDG+STS fallback path when tmap is omitted at 256 B
    CHECK_CUDA(launch_mla_gather4_sm103a<0>(256, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Bit-exact verification at 512 B (ALU_ITERS = 0 and ALU_ITERS = 32)
    CHECK_CUDA(launch_mla_gather4_sm103a<0>(512, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta));
    CHECK_CUDA(launch_mla_gather4_sm103a<0>(512, n_ctas, dPool, &tm, dIdx, dOutB, rows_per_cta));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint32_t> hA(n_ctas * 128), hB(n_ctas * 128);
    CHECK_CUDA(cudaMemcpy(hA.data(), dOutA, hA.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hB.data(), dOutB, hB.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int bad0 = 0;
    for (size_t i = 0; i < hA.size(); ++i) {
        if (hA[i] != hB[i]) ++bad0;
    }

    CHECK_CUDA(launch_mla_gather4_sm103a<32>(512, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta));
    CHECK_CUDA(launch_mla_gather4_sm103a<32>(512, n_ctas, dPool, &tm, dIdx, dOutB, rows_per_cta));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hA.data(), dOutA, hA.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hB.data(), dOutB, hB.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    int bad32 = 0;
    for (size_t i = 0; i < hA.size(); ++i) {
        if (hA[i] != hB[i]) ++bad32;
    }

    if (verify_only) {
        printf("[VERIFY] MLA_512B_GATHER4 pure_bad=%d/%zu overlap_alu32_bad=%d/%zu\n",
               bad0, hA.size(), bad32, hA.size());
        printf("VERIFY_MLA_GATHER4=%s\n", (bad0 == 0 && bad32 == 0) ? "PASS" : "FAIL");
        cudaFree(dPool);
        cudaFree(dIdx);
        cudaFree(dOutA);
        cudaFree(dOutB);
        return (bad0 == 0 && bad32 == 0) ? 0 : 2;
    }

    const size_t flush_bytes = 256ULL * 1024 * 1024;
    const size_t flush_vecs = flush_bytes / sizeof(uint4);
    uint4* d_flush;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_flush, 0x3C, flush_bytes));

    const double total_bytes = static_cast<double>(n_ctas) * rows_per_cta * kB300MlaGather4RowBytes;
    auto s0 = run_abba(
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<0>(512, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta)); },
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<0>(512, n_ctas, dPool, &tm, dIdx, dOutB, rows_per_cta)); },
        d_flush, flush_vecs, n_pairs);
    auto s32 = run_abba(
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<32>(512, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta)); },
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<32>(512, n_ctas, dPool, &tm, dIdx, dOutB, rows_per_cta)); },
        d_flush, flush_vecs, n_pairs);
    auto s64 = run_abba(
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<64>(512, n_ctas, dPool, nullptr, dIdx, dOutA, rows_per_cta)); },
        [&]() { CHECK_CUDA(launch_mla_gather4_sm103a<64>(512, n_ctas, dPool, &tm, dIdx, dOutB, rows_per_cta)); },
        d_flush, flush_vecs, n_pairs);

    printf("{\n"
           "  \"config\": {\"row_bytes\": %d, \"pool_rows\": %d, \"pool_mib\": %.1f, \"ctas\": %d, \"rows_per_cta\": %d, \"gathered_mib\": %.2f, \"stages\": %d, \"pairs\": %d},\n"
           "  \"bit_exact_bad\": {\"pure\": %d, \"alu32\": %d},\n"
           "  \"pure_gather\": {\"ldg128_sts_us\": %.3f, \"tma_gather4_us\": %.3f, \"tma_speedup\": %.4f, \"tma_wins\": %d, \"ldg_gbs\": %.1f, \"tma_gbs\": %.1f},\n"
           "  \"overlap_alu32\": {\"ldg128_sts_us\": %.3f, \"tma_gather4_us\": %.3f, \"tma_speedup\": %.4f, \"tma_wins\": %d, \"ldg_gbs\": %.1f, \"tma_gbs\": %.1f},\n"
           "  \"overlap_alu64\": {\"ldg128_sts_us\": %.3f, \"tma_gather4_us\": %.3f, \"tma_speedup\": %.4f, \"tma_wins\": %d, \"ldg_gbs\": %.1f, \"tma_gbs\": %.1f}\n"
           "}\n",
           kB300MlaGather4RowBytes, n_rows_pool,
           (static_cast<double>(n_rows_pool) * kB300MlaGather4RowBytes) / (1024.0 * 1024.0),
           n_ctas, rows_per_cta, total_bytes / (1024.0 * 1024.0), kB300MlaGather4Stages, n_pairs,
           bad0, bad32,
           s0.med_a_us, s0.med_b_us, s0.speedup_a_over_b, s0.b_wins,
           (total_bytes / (s0.med_a_us * 1e-6)) / 1e9, (total_bytes / (s0.med_b_us * 1e-6)) / 1e9,
           s32.med_a_us, s32.med_b_us, s32.speedup_a_over_b, s32.b_wins,
           (total_bytes / (s32.med_a_us * 1e-6)) / 1e9, (total_bytes / (s32.med_b_us * 1e-6)) / 1e9,
           s64.med_a_us, s64.med_b_us, s64.speedup_a_over_b, s64.b_wins,
           (total_bytes / (s64.med_a_us * 1e-6)) / 1e9, (total_bytes / (s64.med_b_us * 1e-6)) / 1e9);

    cudaFree(d_flush);
    cudaFree(dPool);
    cudaFree(dIdx);
    cudaFree(dOutA);
    cudaFree(dOutB);
    return (bad0 == 0 && bad32 == 0) ? 0 : 2;
}
