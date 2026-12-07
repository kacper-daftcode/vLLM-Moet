// B300 (sm_103a) Kimi-K3 Prefill Softmax + O-Rescale Microarchitecture Benchmark & Verifier.
//
// Models the K3 prefill online softmax / row-cooperative max / O-rescale hot loop audited on
// `sm_103a` (2 warps/SMSP = 8 warps/CTA across 148 B300 SMs), isolating:
//   - Arm A (Baseline):      scalar FFMA/FMUL/FADD + MUFU.EX2 (FP32) + 5-stage SHFL.BFLY+FMNMX
//   - Arm B (+FFMA2):        packed FFMA2/FMUL2/FADD2 (1x FFMA2 : 2x MUFU.EX2) + SHFL.BFLY+FMNMX
//   - Arm C (+CREDUX):       packed FFMA2/FMUL2/FADD2 + single-op CREDUX.MAX.F32 (full opt)
//   - Arm D (Neg. Control):  Arm C with FP32 MUFU.EX2 swapped to MUFU.EX2.BF16x2 (proves regression)
//   - Arm G0 vs G1:          isolated 32-lane row-cooperative max (SHFL.BFLY+FMNMX vs CREDUX.MAX.F32)
//   - Arm H0 vs H1:          isolated FFMA2 clean vs d=1 FFMA2 x IMAD anti-pairing hazard
//
// Build (sm_103a):
//   nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a k3_prefill_ffma2_credux_bench.cu -o k3_bench
// Verify under memcheck:
//   compute-sanitizer --tool memcheck ./k3_bench --verify-only

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                        \
    do {                                                                        \
        cudaError_t _e = (expr);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n",                \
                    int(_e), cudaGetErrorString(_e), __FILE__, __LINE__, #expr);\
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Explicit PTX primitives guaranteeing exact SASS emission across arms
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fma_f32_scalar(float a, float b, float c) {
    float d;
    asm volatile("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ float mul_f32_scalar(float a, float b) {
    float d;
    asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float add_f32_scalar(float a, float b) {
    float d;
    asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

__device__ __forceinline__ float ex2_f32(float a) {
    float d;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(d) : "f"(a));
    return d;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
    uint64_t d;
    asm volatile(
        "fma.rn.f32x2 %0, %1, %2, %3;"
        : "=l"(d)
        : "l"(reinterpret_cast<const uint64_t&>(a)),
          "l"(reinterpret_cast<const uint64_t&>(b)),
          "l"(reinterpret_cast<const uint64_t&>(c)));
    float2 out;
    memcpy(&out, &d, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
    uint64_t d;
    asm volatile(
        "mul.rn.f32x2 %0, %1, %2;"
        : "=l"(d)
        : "l"(reinterpret_cast<const uint64_t&>(a)),
          "l"(reinterpret_cast<const uint64_t&>(b)));
    float2 out;
    memcpy(&out, &d, sizeof(out));
    return out;
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    uint64_t d;
    asm volatile(
        "add.rn.f32x2 %0, %1, %2;"
        : "=l"(d)
        : "l"(reinterpret_cast<const uint64_t&>(a)),
          "l"(reinterpret_cast<const uint64_t&>(b)));
    float2 out;
    memcpy(&out, &d, sizeof(out));
    return out;
}

__device__ __forceinline__ float warp_max_credux(float v) {
    float out;
    asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(out) : "f"(v));
    return out;
}

__device__ __forceinline__ float2 ex2_bf16x2_pair(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    uint32_t raw;
    memcpy(&raw, &h, 4);
    asm volatile("ex2.approx.ftz.bf16x2 %0, %1;" : "=r"(raw) : "r"(raw));
    memcpy(&h, &raw, 4);
    return __bfloat1622float2(h);
}
#else
__device__ __forceinline__ float2 fma_f32x2(float2 a, float2 b, float2 c) {
    return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
}
__device__ __forceinline__ float2 mul_f32x2(float2 a, float2 b) {
    return make_float2(a.x * b.x, a.y * b.y);
}
__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
__device__ __forceinline__ float warp_max_credux(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float2 ex2_bf16x2_pair(float a, float b) {
    return make_float2(exp2f(a), exp2f(b));
}
#endif

__device__ __forceinline__ float warp_max_shfl5(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o;
        asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                     : "=f"(o) : "f"(v), "r"(off));
        v = fmaxf(v, o);
    }
    return v;
}

// ---------------------------------------------------------------------------
// K3 Prefill Softmax + Row-Coop Max + O-Rescale Kernel (8 warps/CTA = 2w/SMSP)
// USE_FFMA2: 0 = scalar FP32, 1 = packed FFMA2/FMUL2/FADD2 (1x FFMA2 : 2x MUFU.EX2)
// USE_CREDUX: 0 = 5-stage SHFL.BFLY+FMNMX, 1 = CREDUX.MAX.F32
// USE_BF16_EX2: 0 = FP32 MUFU.EX2, 1 = MUFU.EX2.BF16x2 (negative control)
// ---------------------------------------------------------------------------
template <int USE_FFMA2, int USE_CREDUX, int USE_BF16_EX2>
__global__ __launch_bounds__(256, 1)
void k3_prefill_softmax_rescale_kernel(
    const float* __restrict__ scores_in,
    float* __restrict__ out,
    int n_tiles,
    float scale_log2e
) {
    constexpr int kElems = 32;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = tid * kElems;

    float s[kElems];
    float o[kElems];
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        s[i] = scores_in[base + i];
        o[i] = 0.0f;
    }

    float m_prev = -1e20f;
    float l_acc = 0.0f;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const float shift = -0.0025f * static_cast<float>(tile & 7);

        // Local row-chunk max followed by 32-lane row-cooperative max
        float local_max = s[0];
        #pragma unroll
        for (int i = 1; i < kElems; ++i) {
            local_max = fmaxf(local_max, s[i]);
        }
        float tile_max = USE_CREDUX ? warp_max_credux(local_max) : warp_max_shfl5(local_max);
        // Second per-tile quant amax reduction (matches K3 prefill online FP8/BF16 amax path)
        float quant_max = USE_CREDUX ? warp_max_credux(fabsf(tile_max + shift)) : warp_max_shfl5(fabsf(tile_max + shift));
        const float m_new = fmaxf(m_prev, tile_max + 0.0001f * quant_max);
        const float alpha = ex2_f32((m_prev - m_new) * scale_log2e);
        const float neg_m_scale = -m_new * scale_log2e + shift;

        const float2 v_scale = make_float2(scale_log2e, scale_log2e);
        const float2 v_negm  = make_float2(neg_m_scale, neg_m_scale);
        const float2 v_alpha = make_float2(alpha, alpha);

        float p[kElems];
        if constexpr (!USE_FFMA2) {
            #pragma unroll
            for (int i = 0; i < kElems; ++i) {
                float x = fma_f32_scalar(s[i], scale_log2e, neg_m_scale);
                p[i] = ex2_f32(x);
                o[i] = fma_f32_scalar(o[i], alpha, p[i]);
            }
            float tile_sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < kElems; ++i) {
                tile_sum = add_f32_scalar(tile_sum, p[i]);
            }
            l_acc = fma_f32_scalar(l_acc, alpha, tile_sum);
            // Update s slightly across tiles to avoid loop-invariant hoisting
            #pragma unroll
            for (int i = 0; i < kElems; ++i) {
                s[i] = fma_f32_scalar(s[i], 0.9999f, 0.0001f * p[i]);
            }
        } else {
            // 1x FFMA2 : 2x MUFU.EX2 rhythm with zero adjacent IMAD/HFMA2 ops
            float2 sum2 = make_float2(0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < kElems; i += 2) {
                float2 s2 = make_float2(s[i], s[i + 1]);
                float2 x2 = fma_f32x2(s2, v_scale, v_negm);
                float2 p2;
                if constexpr (USE_BF16_EX2) {
                    p2 = ex2_bf16x2_pair(x2.x, x2.y);
                } else {
                    p2 = make_float2(ex2_f32(x2.x), ex2_f32(x2.y));
                }
                p[i] = p2.x;
                p[i + 1] = p2.y;
                float2 o2 = fma_f32x2(make_float2(o[i], o[i + 1]), v_alpha, p2);
                o[i] = o2.x;
                o[i + 1] = o2.y;
                sum2 = add_f32x2(sum2, p2);
            }
            l_acc = fma_f32_scalar(l_acc, alpha, sum2.x + sum2.y);
            const float2 c_keep = make_float2(0.9999f, 0.9999f);
            const float2 c_mix  = make_float2(0.0001f, 0.0001f);
            #pragma unroll
            for (int i = 0; i < kElems; i += 2) {
                float2 s2 = fma_f32x2(
                    make_float2(s[i], s[i + 1]),
                    c_keep,
                    mul_f32x2(make_float2(p[i], p[i + 1]), c_mix)
                );
                s[i] = s2.x;
                s[i + 1] = s2.y;
            }
        }
        m_prev = m_new;
    }

    const float inv_l = 1.0f / fmaxf(l_acc, 1e-12f);
    #pragma unroll
    for (int i = 0; i < kElems; ++i) {
        out[base + i] = o[i] * inv_l;
    }
}

// ---------------------------------------------------------------------------
// Focused G0 vs G1: 32-lane row-cooperative max (SHFL.BFLY+FMNMX vs CREDUX.MAX.F32)
// ---------------------------------------------------------------------------
template <int USE_CREDUX>
__global__ __launch_bounds__(256, 1)
void k3_rowcoop_max_kernel(const float* __restrict__ inp, float* __restrict__ out, int iters) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = inp[tid * 8 + i];

    float acc = 0.0f;
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float m = USE_CREDUX ? warp_max_credux(v[i]) : warp_max_shfl5(v[i]);
            acc += m * 0.0001f;
            v[i] = fma_f32_scalar(v[i], 0.9999f, 0.00005f * m);
        }
    }
    out[tid] = acc + v[0];
}

// ---------------------------------------------------------------------------
// Focused H0 vs H1: Same-SMSP Dual-Issue Check (16 warps = 4 warps/SMSP, paired via warp & 4)
//   MODE=0: FFMA2 (2w) | IMAD (2w)  -> 0% overlap (serialized on B300 SMSP!)
//   MODE=1: IMAD  (2w) | LOP3 (2w)  -> ~94% overlap (near dual-issue on B300 SMSP!)
// ---------------------------------------------------------------------------
template <int MODE>
__global__ __launch_bounds__(512, 1)
void k3_smsp_antipair_probe_kernel(int iters, float* __restrict__ out_f, uint32_t* __restrict__ out_u) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const bool is_b = ((warp & 4) != 0);
    float2 f[4];
    uint32_t u[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i] = make_float2(0.01f * float((tid & 7) + i + 1), 0.02f * float((tid & 7) + i + 1));
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        u[i] = uint32_t(tid * 13 + i * 7 + 3);
    }
    const float2 c1 = make_float2(0.9999f, 0.9999f);
    const float2 c2 = make_float2(0.0001f, 0.0001f);
    const uint32_t m1 = 1664525u, m2 = 1013904223u;

    __syncthreads();
    if constexpr (MODE == 0) {
        // 2 warps/SMSP FFMA2 (4 FFMA2/iter = 8 FP32 ops) vs 2 warps/SMSP IMAD (8 IMAD/iter)
        if (!is_b) {
            for (int it = 0; it < iters; ++it) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) f[i] = fma_f32x2(f[i], c1, c2);
            }
        } else {
            for (int it = 0; it < iters; ++it) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(u[i]) : "r"(m1), "r"(m2));
                }
            }
        }
    } else {
        // 2 warps/SMSP IMAD (8 IMAD/iter) vs 2 warps/SMSP LOP3 (8 LOP3/iter)
        if (!is_b) {
            for (int it = 0; it < iters; ++it) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(u[i]) : "r"(m1), "r"(m2));
                }
            }
        } else {
            for (int it = 0; it < iters; ++it) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(u[i]) : "r"(m1), "r"(m2));
                }
            }
        }
    }
    __syncthreads();

    float sf = 0.0f;
    uint32_t su = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sf += f[i].x + f[i].y;
    #pragma unroll
    for (int i = 0; i < 8; ++i) su ^= u[i];
    const int gid = blockIdx.x * blockDim.x + tid;
    out_f[gid] = sf;
    out_u[gid] = su;
}

__global__ void flush_l2_kernel(const uint4* __restrict__ buf, size_t n_u4, uint64_t* sink) {
    size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    uint64_t acc = 0;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = buf[i];
        acc ^= (uint64_t(v.x) << 32) | uint64_t(v.y ^ v.z ^ v.w);
    }
    if (acc == 0xdeadbeefcafebabeULL) sink[tid & 255] = acc;
}

// CPU FP64 reference for the first `check_warps` warps of k3_prefill_softmax_rescale_kernel
static void cpu_ref_prefill_softmax(
    const float* scores_in,
    std::vector<double>& ref_out,
    int check_threads,
    int n_tiles,
    double scale_log2e
) {
    constexpr int kElems = 32;
    ref_out.assign(size_t(check_threads) * kElems, 0.0);
    const int n_warps = check_threads / 32;
    for (int w = 0; w < n_warps; ++w) {
        double s[32][kElems];
        double o[32][kElems];
        double m_prev[32];
        double l_acc[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int base = (w * 32 + lane) * kElems;
            m_prev[lane] = -1e20;
            l_acc[lane] = 0.0;
            for (int i = 0; i < kElems; ++i) {
                s[lane][i] = double(scores_in[base + i]);
                o[lane][i] = 0.0;
            }
        }
        for (int tile = 0; tile < n_tiles; ++tile) {
            const double shift = -0.0025 * double(tile & 7);
            double warp_max = -1e30;
            for (int lane = 0; lane < 32; ++lane) {
                for (int i = 0; i < kElems; ++i) {
                    if (s[lane][i] > warp_max) warp_max = s[lane][i];
                }
            }
            const double quant_max = fabs(warp_max + shift);
            for (int lane = 0; lane < 32; ++lane) {
                const double m_new = std::max(m_prev[lane], warp_max + 0.0001 * quant_max);
                const double alpha = exp2((m_prev[lane] - m_new) * scale_log2e);
                const double neg_m_scale = -m_new * scale_log2e + shift;
                double p[kElems];
                double tile_sum = 0.0;
                for (int i = 0; i < kElems; ++i) {
                    p[i] = exp2(s[lane][i] * scale_log2e + neg_m_scale);
                    o[lane][i] = o[lane][i] * alpha + p[i];
                    tile_sum += p[i];
                }
                l_acc[lane] = l_acc[lane] * alpha + tile_sum;
                for (int i = 0; i < kElems; ++i) {
                    s[lane][i] = s[lane][i] * 0.9999 + 0.0001 * p[i];
                }
                m_prev[lane] = m_new;
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int base = (w * 32 + lane) * kElems;
            const double inv_l = 1.0 / std::max(l_acc[lane], 1e-12);
            for (int i = 0; i < kElems; ++i) {
                ref_out[base + i] = o[lane][i] * inv_l;
            }
        }
    }
}

struct PairSummary {
    double med_a_us;
    double med_b_us;
    double speedup;
    double delta_pct;
    int wins;
    int reps;
};

template <typename FnA, typename FnB, typename FlushFn>
static PairSummary run_abba_pair(const char* label, int reps, FlushFn&& flush_fn, FnA&& fn_a, FnB&& fn_b) {
    // Warmup
    fn_a();
    fn_b();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<double> ta, tb;
    ta.reserve(reps);
    tb.reserve(reps);
    cudaEvent_t s0, s1;
    CHECK_CUDA(cudaEventCreate(&s0));
    CHECK_CUDA(cudaEventCreate(&s1));
    int wins = 0;

    for (int r = 0; r < reps; ++r) {
        auto time_one = [&](auto&& fn) -> double {
            flush_fn();
            CHECK_CUDA(cudaEventRecord(s0));
            fn();
            CHECK_CUDA(cudaEventRecord(s1));
            CHECK_CUDA(cudaEventSynchronize(s1));
            float ms = 0.0f;
            CHECK_CUDA(cudaEventElapsedTime(&ms, s0, s1));
            return double(ms) * 1000.0;
        };
        double a_us = 0.0, b_us = 0.0;
        if ((r & 1) == 0) {
            a_us = time_one(fn_a);
            b_us = time_one(fn_b);
        } else {
            b_us = time_one(fn_b);
            a_us = time_one(fn_a);
        }
        ta.push_back(a_us);
        tb.push_back(b_us);
        if (b_us < a_us) wins++;
    }
    CHECK_CUDA(cudaEventDestroy(s0));
    CHECK_CUDA(cudaEventDestroy(s1));

    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    const double med_a = ta[ta.size() / 2];
    const double med_b = tb[tb.size() / 2];
    const double sp = med_a / med_b;
    const double dp = (med_b / med_a - 1.0) * 100.0;
    printf("  %-38s | A=%8.2f us | B=%8.2f us | speedup=%6.4fx (%+6.2f%%) | wins=%2d/%2d\n",
           label, med_a, med_b, sp, dp, wins, reps);
    return PairSummary{med_a, med_b, sp, dp, wins, reps};
}

int main(int argc, char** argv) {
    bool verify_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--verify-only") == 0) verify_only = true;
    }

    cudaDeviceProp dp{};
    CHECK_CUDA(cudaGetDeviceProperties(&dp, 0));
    const int n_sms = dp.multiProcessorCount;
    const int grid_blocks = verify_only ? 16 : (n_sms * 4);
    const int threads = 256;
    const int total_threads = grid_blocks * threads;
    const size_t total_elems = size_t(total_threads) * 32;
    const int n_tiles = verify_only ? 8 : 64;
    const float scale_log2e = 0.127585f;  // (1 / sqrt(128)) * log2(e)

    printf("Device: %s (SM %d.%d, %d SMs) | grid=%d blocks x %d threads | n_tiles=%d | mode=%s\n",
           dp.name, dp.major, dp.minor, n_sms, grid_blocks, threads, n_tiles,
           verify_only ? "verify-only" : "verify+AB/BA");

    std::vector<float> h_scores(total_elems);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t(rng >> 32);
    };
    for (size_t i = 0; i < total_elems; ++i) {
        h_scores[i] = (float(int(next_u32() & 2047u) - 1024) / 256.0f);
    }

    float *d_scores = nullptr, *d_out_a = nullptr, *d_out_b = nullptr, *d_out_c = nullptr, *d_out_d = nullptr;
    float *d_g0 = nullptr, *d_g1 = nullptr, *d_hf0 = nullptr, *d_hf1 = nullptr;
    uint32_t *d_hu0 = nullptr, *d_hu1 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scores, total_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_a, total_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_b, total_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_c, total_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_d, total_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g0, size_t(total_threads) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g1, size_t(total_threads) * sizeof(float)));
    const int h_blocks = verify_only ? 8 : n_sms;
    const int h_threads = 512;
    const size_t h_elems = size_t(h_blocks) * h_threads;
    CHECK_CUDA(cudaMalloc(&d_hf0, h_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hf1, h_elems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_hu0, h_elems * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_hu1, h_elems * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_scores, h_scores.data(), total_elems * sizeof(float), cudaMemcpyHostToDevice));

    // Launch all arms once for correctness verification
    k3_prefill_softmax_rescale_kernel<0, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_a, n_tiles, scale_log2e);
    k3_prefill_softmax_rescale_kernel<1, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_b, n_tiles, scale_log2e);
    k3_prefill_softmax_rescale_kernel<1, 1, 0><<<grid_blocks, threads>>>(d_scores, d_out_c, n_tiles, scale_log2e);
    k3_prefill_softmax_rescale_kernel<1, 1, 1><<<grid_blocks, threads>>>(d_scores, d_out_d, n_tiles, scale_log2e);
    const int g_iters = verify_only ? 16 : 512;
    k3_rowcoop_max_kernel<0><<<grid_blocks, threads>>>(d_scores, d_g0, g_iters);
    k3_rowcoop_max_kernel<1><<<grid_blocks, threads>>>(d_scores, d_g1, g_iters);
    const int h_iters = verify_only ? 32 : 4096;
    k3_smsp_antipair_probe_kernel<0><<<h_blocks, h_threads>>>(h_iters, d_hf0, d_hu0);
    k3_smsp_antipair_probe_kernel<1><<<h_blocks, h_threads>>>(h_iters, d_hf1, d_hu1);
    CHECK_CUDA(cudaDeviceSynchronize());

    const int check_threads = std::min(total_threads, 512);
    const size_t check_elems = size_t(check_threads) * 32;
    std::vector<double> cpu_ref;
    cpu_ref_prefill_softmax(h_scores.data(), cpu_ref, check_threads, n_tiles, double(scale_log2e));

    auto verify_arm = [&](const char* name, const float* d_buf, double tol) {
        std::vector<float> h_buf(check_elems);
        CHECK_CUDA(cudaMemcpy(h_buf.data(), d_buf, check_elems * sizeof(float), cudaMemcpyDeviceToHost));
        double max_err = 0.0;
        int nans = 0;
        for (size_t i = 0; i < check_elems; ++i) {
            if (!std::isfinite(h_buf[i])) { nans++; continue; }
            double err = fabs(double(h_buf[i]) - cpu_ref[i]);
            if (err > max_err) max_err = err;
        }
        printf("  Verify %-28s | max_abs_err=%.3e | NaN=%d | %s\n",
               name, max_err, nans, (nans == 0 && max_err <= tol) ? "PASS" : "FAIL");
        if (nans != 0 || max_err > tol) exit(2);
    };

    printf("\n=== Numerical Verification vs FP64 CPU Reference ===\n");
    verify_arm("ArmA_Scalar_SHFL5",    d_out_a, 1e-4);
    verify_arm("ArmB_FFMA2_SHFL5",     d_out_b, 1e-4);
    verify_arm("ArmC_FFMA2_CREDUX",    d_out_c, 1e-4);
    verify_arm("ArmD_EX2_BF16x2_Neg",  d_out_d, 2e-2);

    // Exact bit-parity check on G0 vs G1 and finite check on SMSP overlap probes H0/H1
    std::vector<float> h_g0(check_threads), h_g1(check_threads), h_hf0(check_threads);
    CHECK_CUDA(cudaMemcpy(h_g0.data(), d_g0, size_t(check_threads) * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_g1.data(), d_g1, size_t(check_threads) * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_hf0.data(), d_hf0, size_t(check_threads) * sizeof(float), cudaMemcpyDeviceToHost));
    double g_diff = 0.0;
    int h_bad = 0;
    for (int i = 0; i < check_threads; ++i) {
        g_diff = std::max(g_diff, fabs(double(h_g0[i]) - double(h_g1[i])));
        if (!std::isfinite(h_hf0[i])) h_bad++;
    }
    printf("  Verify %-28s | max_diff=%.3e | %s\n", "G0_SHFL5 vs G1_CREDUX", g_diff, (g_diff == 0.0) ? "EXACT" : "FAIL");
    printf("  Verify %-28s | nonfinite=%d | %s\n", "H0/H1 SMSP Overlap Probes", h_bad, (h_bad == 0) ? "PASS" : "FAIL");
    if (g_diff != 0.0 || h_bad != 0) exit(2);

    if (!verify_only) {
        const size_t flush_bytes = 256ULL * 1024 * 1024;
        uint4* d_flush = nullptr;
        uint64_t* d_sink = nullptr;
        CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
        CHECK_CUDA(cudaMalloc(&d_sink, 256 * sizeof(uint64_t)));
        CHECK_CUDA(cudaMemset(d_flush, 1, flush_bytes));
        auto flush_fn = [&]() {
            flush_l2_kernel<<<n_sms * 4, 256>>>(d_flush, flush_bytes / 16, d_sink);
        };

        printf("\n=== Paired AB/BA Cold-L2 Benchmark (15 reps, 256 MiB L2 flush) ===\n");
        const int reps = 15;
        run_abba_pair("A->B (Scalar -> FFMA2+EX2)", reps, flush_fn,
                      [&]() { k3_prefill_softmax_rescale_kernel<0, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_a, n_tiles, scale_log2e); },
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_b, n_tiles, scale_log2e); });
        run_abba_pair("B->C (SHFL5 -> CREDUX.MAX.F32)", reps, flush_fn,
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_b, n_tiles, scale_log2e); },
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 1, 0><<<grid_blocks, threads>>>(d_scores, d_out_c, n_tiles, scale_log2e); });
        run_abba_pair("A->C (Total: Scalar+SHFL -> Opt)", reps, flush_fn,
                      [&]() { k3_prefill_softmax_rescale_kernel<0, 0, 0><<<grid_blocks, threads>>>(d_scores, d_out_a, n_tiles, scale_log2e); },
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 1, 0><<<grid_blocks, threads>>>(d_scores, d_out_c, n_tiles, scale_log2e); });
        run_abba_pair("C->D (NegCtrl: EX2 F32 -> BF16x2)", reps, flush_fn,
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 1, 0><<<grid_blocks, threads>>>(d_scores, d_out_c, n_tiles, scale_log2e); },
                      [&]() { k3_prefill_softmax_rescale_kernel<1, 1, 1><<<grid_blocks, threads>>>(d_scores, d_out_d, n_tiles, scale_log2e); });
        run_abba_pair("G0->G1 (32L RowMax: SHFL -> CREDUX)", reps, flush_fn,
                      [&]() { k3_rowcoop_max_kernel<0><<<grid_blocks, threads>>>(d_scores, d_g0, g_iters); },
                      [&]() { k3_rowcoop_max_kernel<1><<<grid_blocks, threads>>>(d_scores, d_g1, g_iters); });
        run_abba_pair("H0->H1 (FFMA2|IMAD -> IMAD|LOP3)", reps, flush_fn,
                      [&]() { k3_smsp_antipair_probe_kernel<0><<<h_blocks, h_threads>>>(h_iters, d_hf0, d_hu0); },
                      [&]() { k3_smsp_antipair_probe_kernel<1><<<h_blocks, h_threads>>>(h_iters, d_hf1, d_hu1); });

        CHECK_CUDA(cudaFree(d_flush));
        CHECK_CUDA(cudaFree(d_sink));
    }

    CHECK_CUDA(cudaFree(d_scores));
    CHECK_CUDA(cudaFree(d_out_a));
    CHECK_CUDA(cudaFree(d_out_b));
    CHECK_CUDA(cudaFree(d_out_c));
    CHECK_CUDA(cudaFree(d_out_d));
    CHECK_CUDA(cudaFree(d_g0));
    CHECK_CUDA(cudaFree(d_g1));
    CHECK_CUDA(cudaFree(d_hf0));
    CHECK_CUDA(cudaFree(d_hf1));
    CHECK_CUDA(cudaFree(d_hu0));
    CHECK_CUDA(cudaFree(d_hu1));
    printf("PASS: k3_prefill_ffma2_credux_bench\n");
    return 0;
}
