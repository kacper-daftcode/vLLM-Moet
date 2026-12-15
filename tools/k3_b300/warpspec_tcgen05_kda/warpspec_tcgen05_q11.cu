// B300 (sm_103a) OPT Q11 Multi-Split Warp-Specialized tcgen05 (UTCHMMA f16/bf16) +
// Realistic B1 (KDA/MUFU) & B2 (FP4/INT4 Dequant) Fused Kernels.
//
// Materializes all four winning OPT Q11 regimes on NVIDIA B300 SXM6 AC (148 SMs, sm_103a):
//   - K=7168, B1 (KDA/MUFU):     4+4 CTA256 / 256 TMEM cols / 65616 B SMEM /  95 regs (R2 normal)
//   - K=7168, B2 (FP4/INT4 deq): 4+4 CTA256 / 256 TMEM cols / 65616 B SMEM / 107 regs (R2 normal)
//   - K=3584, B1 (KDA/MUFU):     4+4 CTA256 / 256 TMEM cols / 65616 B SMEM /  95 regs (R2 normal)
//   - K=3584, B2 (FP4/INT4 deq): 4+8 CTA384 / 256 TMEM cols / 65616 B SMEM / 107 regs (R2 normal)
// Plus 2+2 (CTA128 / 128 TMEM cols / 49200 B SMEM) and opt-in R3 (LDG.E.EF streaming + 64 MiB L2).
//
// SASS guarantees (verified via cuobjdump + nvdisasm on sm_103a):
//   - Producer: UTCHMMA (tcgen05.mma.cta_group::1.kind::f16, FP16 & BF16 -> FP32 TMEM) + LDTM
//   - B1:       real MUFU.EX2 + MUFU.RCP sigmoid gate + 64 MiB resident FP32 RMW
//   - B2:       64 MiB resident FP32 RMW + PRMT + LOP3 + F2F.F16.F32 (FP4/E2M1 & signed INT4)
//   - Zero CCTL.E.PF2 (proven negative on B300 HBM3e), zero register spills, zero HMMA/IMMA fallback.

#include "warpspec_tcgen05_q11.cuh"

#include <cuda_runtime.h>

namespace {

constexpr uint32_t kFnvPrime = 16777619u;
constexpr uint32_t kFnvBasis = 2166136261u;
constexpr int kReadThreads = 256;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ __forceinline__ void key_value(uint32_t index, int& key, int& value) {
    const uint32_t h = mix32(index);
    key = int(h & 7u) - 3;
    value = int((h >> 3) & 7u) - 3;
}

__device__ __forceinline__ int base_state_q(int state_q, int key, int value) {
    int q = 2 * state_q + 4 * key * value;
    if (key < 0) {
        q /= 2;
    }
    return q;
}

__device__ __forceinline__ int rne_shift16(int64_t value) {
    const bool negative = value < 0;
    const uint64_t magnitude = negative ? uint64_t(-value) : uint64_t(value);
    uint64_t q = magnitude >> 16;
    const uint64_t r = magnitude & 65535ull;
    if (r > 32768ull || (r == 32768ull && (q & 1ull))) {
        ++q;
    }
    return int(negative ? -int64_t(q) : int64_t(q));
}

__device__ __forceinline__ unsigned sp32(const void* p) {
    return unsigned(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void timer_start(WsQ11TimingRecord& t, int warp, int block) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(t.smid));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t.cycles));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t.start));
    t.warp = uint32_t(warp);
    t.block = uint32_t(block);
    t.reserved = 0u;
}

__device__ __forceinline__ void timer_end(WsQ11TimingRecord& t) {
    uint64_t end_cycles;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t.end));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(end_cycles));
    t.cycles = end_cycles - t.cycles;
}

__device__ __forceinline__ uint4 load_normal(const uint4* p) {
    uint4 v;
    asm volatile(
        "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_ef(const uint4* p) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

template <int POLICY>
__device__ __forceinline__ uint4 load_policy(const uint4* p) {
    return POLICY ? load_ef(p) : load_normal(p);
}

template <int POLICY>
__device__ __forceinline__ uint32_t load_word_policy(const uint32_t* p) {
    uint32_t value;
    if constexpr (POLICY) {
        asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(value) : "l"(p));
    } else {
        asm volatile("ld.global.b32 %0, [%1];" : "=r"(value) : "l"(p));
    }
    return value;
}

// Explicit hardware MUFU sigmoid in Q8.8: round_to_even(256 / (1 + 2^(-log2(e) * abs_gate_q / 256))).
// Uses .ftz variants so ptxas emits single-instruction MUFU.EX2 + MUFU.RCP instead of the 4-insn
// non-FTZ ex2 subnormal wrapper + 6-insn non-FTZ rcp range-scale wrapper (bit-identical for all
// abs_gate_q >= 0 because x <= 0 -> e in [0, 1] and 1.0f + subnormal == 1.0f -> d in [1, 2], r in [0.5, 1]).
__device__ __forceinline__ int mufu_sigmoid_q(int abs_gate_q) {
    int q;
    const float g = float(abs_gate_q) * (1.0f / 256.0f);
    asm volatile(
        "{.reg .f32 x,e,d,r,a;\n\t"
        "neg.f32 x, %1;\n\t"
        "mul.f32 x, x, 0f3FB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, x;\n\t"
        "add.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.f32 a, r, 0f43800000;\n\t"
        "cvt.rni.s32.f32 %0, a;}"
        : "=r"(q)
        : "f"(g));
    return q;
}

__global__ void ws_q11_mufu_probe_kernel(uint32_t* output) {
    const int i = int(threadIdx.x);
    if (i < 256) {
        output[i] = uint32_t(mufu_sigmoid_q(i + 1));
    }
}

__device__ __forceinline__ uint32_t b1_state_word(
    uint32_t old_bits,
    uint32_t gate_bits,
    uint32_t index) {
    int key, value;
    key_value(index, key, value);
    const int state_q = __float2int_rn(__uint_as_float(old_bits) * 4.0f);
    const int base_q = base_state_q(state_q, key, value);
    const int gate_q = __float2int_rn(__uint_as_float(gate_bits) * 256.0f);
    const int abs_gate_q = (gate_q < 0) ? -gate_q : gate_q;
    const int sigmoid_q = mufu_sigmoid_q(abs_gate_q);
    const int result_q = rne_shift16(int64_t(base_q) * int64_t(gate_q) * int64_t(sigmoid_q));
    return __float_as_uint(float(result_q) * 0.25f);
}

__device__ __forceinline__ uint32_t b2_state_word(uint32_t old_bits, uint32_t index) {
    int key, value;
    key_value(index, key, value);
    float candidate;
    asm volatile(
        "fma.rn.f32 %0, %1, 0f40000000, %2;"
        : "=f"(candidate)
        : "f"(__uint_as_float(old_bits)), "f"(float(key * value)));
    if (key < 0) {
        candidate *= 0.5f;
    }
    return __float_as_uint(candidate);
}

template <int J>
__device__ __forceinline__ uint32_t extract_nibble(uint32_t word) {
    uint32_t selected;
    const uint32_t selector = 0x4440u + uint32_t(J / 2);
    asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(selected) : "r"(word), "r"(selector));
    if constexpr ((J & 1) != 0) {
        selected >>= 4;
    }
    uint32_t nibble;
    asm volatile("lop3.b32 %0, %1, 0xf, 0, 0xc0;" : "=r"(nibble) : "r"(selected));
    return nibble;
}

__device__ __forceinline__ uint32_t unpack_scale(uint32_t packed, int which) {
    uint32_t selected, byte;
    const uint32_t selector = 0x4440u + uint32_t(which);
    asm volatile("prmt.b32 %0, %1, 0, %2;" : "=r"(selected) : "r"(packed), "r"(selector));
    asm volatile("lop3.b32 %0, %1, 0xff, 0, 0xc0;" : "=r"(byte) : "r"(selected));
    return byte - 16u;
}

__device__ __forceinline__ float fp4_e2m1_value(uint32_t nibble) {
    const uint32_t mag = nibble & 7u;
    if (!mag) {
        return (nibble & 8u) ? -0.0f : 0.0f;
    }
    float base;
    if (mag == 1u) {
        base = 0.5f;
    } else {
        const uint32_t exponent = uint32_t(127 + (int(mag >> 1) - 1));
        base = __uint_as_float((exponent << 23) | ((mag & 1u) ? 0x400000u : 0u));
    }
    return (nibble & 8u) ? -base : base;
}

__device__ __forceinline__ uint16_t fp32_to_half(float value) {
    uint16_t bits;
    // Emits F2F.F16.F32 on sm_103a.
    asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

template <bool INT4>
__device__ __forceinline__ uint4 dequant_eight(uint32_t word, uint32_t scale) {
    const float scale_f = __uint_as_float((127u + scale) << 23);
    uint16_t h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t nib =
            (j == 0 ? extract_nibble<0>(word)
            : j == 1 ? extract_nibble<1>(word)
            : j == 2 ? extract_nibble<2>(word)
            : j == 3 ? extract_nibble<3>(word)
            : j == 4 ? extract_nibble<4>(word)
            : j == 5 ? extract_nibble<5>(word)
            : j == 6 ? extract_nibble<6>(word)
                     : extract_nibble<7>(word));
        if constexpr (INT4) {
            h[j] = fp32_to_half(float(int(nib ^ 8u) - 8) * scale_f);
        } else {
            h[j] = fp32_to_half(fp4_e2m1_value(nib) * scale_f);
        }
    }
    return {
        uint32_t(h[0]) | (uint32_t(h[1]) << 16),
        uint32_t(h[2]) | (uint32_t(h[3]) << 16),
        uint32_t(h[4]) | (uint32_t(h[5]) << 16),
        uint32_t(h[6]) | (uint32_t(h[7]) << 16),
    };
}

struct Q11ConsumerArgs {
    float* state;
    const float* gate;
    const uint32_t* fp4;
    const uint32_t* int4;
    const uint32_t* scales;
    uint16_t* dequant;
    int32_t state_vectors;
    int32_t packed_words;
    uint32_t kda_seed;
};

template <int AW, int BW, int POLICY, int KIND>
__device__ void run_q11_consumer(
    Q11ConsumerArgs work,
    WsQ11TimingRecord* __restrict__ block_timings) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int block = int(blockIdx.x);
    const int bwarp = warp - AW;
    const int global_warp = block * BW + bwarp;
    const int global_lane = 32 * global_warp + lane;
    const int stride = int(gridDim.x) * BW * 32;
    constexpr int kBOffset = AW * WS_Q11_MAX_TIMING_TASKS;

    if (block_timings != nullptr && lane == 0) {
        timer_start(block_timings[kBOffset + bwarp], warp, block);
    }

    if constexpr (KIND == WS_Q11_KIND_B1_KDA_MUFU) {
        uint4* states = reinterpret_cast<uint4*>(work.state);
        const uint4* gates = reinterpret_cast<const uint4*>(work.gate);
        for (int i = global_lane; i < work.state_vectors; i += stride) {
            // Resident KDA state always uses normal LDG.E.128 to remain eligible for L2 persist.
            uint4 v = load_normal(states + i);
            const uint4 g = load_policy<POLICY>(gates + i);
            const uint32_t base = (4u * uint32_t(i)) ^ work.kda_seed;
            v.x = b1_state_word(v.x, g.x, base);
            v.y = b1_state_word(v.y, g.y, base + 1u);
            v.z = b1_state_word(v.z, g.z, base + 2u);
            v.w = b1_state_word(v.w, g.w, base + 3u);
            states[i] = v;
        }
    } else {
        uint4* states = reinterpret_cast<uint4*>(work.state);
        for (int i = global_lane; i < work.state_vectors; i += stride) {
            uint4 v = load_normal(states + i);
            const uint32_t base = (4u * uint32_t(i)) ^ work.kda_seed;
            v.x = b2_state_word(v.x, base);
            v.y = b2_state_word(v.y, base + 1u);
            v.z = b2_state_word(v.z, base + 2u);
            v.w = b2_state_word(v.w, base + 3u);
            states[i] = v;
        }
        if (work.packed_words > 0) {
            uint4* fp4_out = reinterpret_cast<uint4*>(work.dequant);
            uint4* int4_out =
                reinterpret_cast<uint4*>(work.dequant + size_t(work.packed_words) * 8u);
            for (int i = global_lane; i < work.packed_words; i += stride) {
                const uint32_t fw = load_word_policy<POLICY>(work.fp4 + i);
                const uint32_t iw = load_word_policy<POLICY>(work.int4 + i);
                const uint32_t sw = load_word_policy<POLICY>(work.scales + (i >> 2));
                const uint32_t scale = unpack_scale(sw, i & 3);
                fp4_out[i] = dequant_eight<false>(fw, scale);
                int4_out[i] = dequant_eight<true>(iw, scale);
            }
        }
    }

    if (block_timings != nullptr && lane == 0) {
        timer_end(block_timings[kBOffset + bwarp]);
    }
}

template <int AW, int BW, int KIND>
__global__ void __launch_bounds__((AW + BW) * 32, 1) ws_q11_consumer_standalone(
    Q11ConsumerArgs work,
    WsQ11TimingRecord* __restrict__ timings) {
    if ((int(threadIdx.x) >> 5) < AW) {
        return;
    }
    WsQ11TimingRecord* block_timings =
        (timings != nullptr)
            ? (timings + int(blockIdx.x) * (AW * WS_Q11_MAX_TIMING_TASKS + BW))
            : nullptr;
    run_q11_consumer<AW, BW, 0, KIND>(work, block_timings);
}

__device__ __forceinline__ void fold_word(uint32_t& acc, uint32_t word) {
    acc = (acc ^ word) * kFnvPrime;
}

__device__ __forceinline__ void fold_vec(uint32_t& acc, const uint4& v) {
    fold_word(acc, v.x);
    fold_word(acc, v.y);
    fold_word(acc, v.z);
    fold_word(acc, v.w);
}

__global__ void __launch_bounds__(kReadThreads) ws_q11_state_read_kernel(
    const uint4* __restrict__ data,
    int state_vectors,
    uint32_t* __restrict__ out) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(blockIdx.x) * (kReadThreads / 32) + (int(threadIdx.x) >> 5);
    const int total_warps = int(gridDim.x) * (kReadThreads / 32);
    uint32_t acc = kFnvBasis ^ uint32_t(warp);
    for (int i = warp * 32 + lane; i < state_vectors; i += total_warps * 32) {
        fold_vec(acc, load_normal(data + i));
    }
    for (int delta = 16; delta > 0; delta >>= 1) {
        acc ^= __shfl_down_sync(0xffffffffu, acc, delta);
    }
    if (lane == 0) {
        out[warp] = acc;
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

#define WS_Q11_UTC_MMA(EN)                                                    \
    asm volatile(                                                             \
        "{.reg .pred p; setp.eq.u32 p, 1, %4;\n\t"                            \
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}"            \
        ::"r"(daddr), "l"(adesc), "l"(bdesc), "r"(kIdesc), "r"(int(EN)) : "memory")

#define WS_Q11_UTC_COMMIT()                                                   \
    asm volatile(                                                             \
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" \
        ::"r"(mbar) : "memory")

#define WS_Q11_UTC_WAIT(PH)                                                   \
    asm volatile(                                                             \
        "{.reg .pred p; LAB%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t" \
        "@!p bra LAB%=;}"                                                     \
        ::"r"(mbar), "r"(PH) : "memory")

__device__ __forceinline__ void ld_tmem32(float* r, unsigned address) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
        : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
          "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
          "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
          "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
          "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
          "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
          "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
          "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
        : "r"(address)
        : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

#endif  // __CUDA_ARCH__ >= 1000

struct Q11GemmShape {
    int32_t num_tiles;
    int32_t num_k_panels;
    int32_t num_weight_panels;
    int32_t a_panel_stride_v4;
};

template <int AW, int BW, int POLICY, bool FUSED, int KIND, int DTYPE>
__global__ void __launch_bounds__((AW + BW) * 32, 1) ws_q11_gemm_kernel(
    const uint16_t* __restrict__ a_input,
    const uint16_t* __restrict__ weights,
    Q11GemmShape shape,
    Q11ConsumerArgs work,
    uint32_t* __restrict__ a_out,
    WsQ11TimingRecord* __restrict__ timings) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr unsigned kIdesc =
        (1u << 4) | (unsigned(DTYPE) << 7) | (unsigned(DTYPE) << 10)
        | (8u << 17) | (8u << 24);
    constexpr unsigned kTmemCols = unsigned(AW) * 64u;
    constexpr int kTimerStride = AW * WS_Q11_MAX_TIMING_TASKS + BW;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int block = int(blockIdx.x);
    const int slot = warp;

    __shared__ __align__(1024) uint16_t sA[2 * AW * 2048];
    __shared__ __align__(1024) uint16_t sB[2 * 8192];
    __shared__ __align__(16) uint64_t mbarriers[2 * AW];
    __shared__ __align__(16) uint32_t allocation[4];

    if (warp == 0) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
            ::"r"(sp32(allocation)), "r"(kTmemCols) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid < 2 * AW) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                     :: "r"(sp32(&mbarriers[tid])) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned taddr = allocation[0];

    WsQ11TimingRecord* block_timings =
        (timings != nullptr) ? (timings + block * kTimerStride) : nullptr;

    const int stride_tiles = int(gridDim.x) * AW;
    const int num_waves = (shape.num_tiles + stride_tiles - 1) / stride_tiles;

    unsigned phase0 = 0u;
    unsigned phase1 = 0u;
    auto run_gemm_wave = [&](int task) {
        auto wait_buffer = [&](int buffer) {
            const unsigned mbar = sp32(&mbarriers[2 * slot + buffer]);
            if (buffer == 0) {
                if (lane == 0) {
                    WS_Q11_UTC_WAIT(phase0);
                }
                phase0 ^= 1u;
            } else {
                if (lane == 0) {
                    WS_Q11_UTC_WAIT(phase1);
                }
                phase1 ^= 1u;
            }
            __syncwarp();
        };

        const int global_slot = AW * block + slot;
        const int tile = global_slot + task * stride_tiles;
        if (tile < shape.num_tiles && shape.num_k_panels > 0) {
            if (block_timings != nullptr && task < WS_Q11_MAX_TIMING_TASKS && lane == 0) {
                timer_start(block_timings[slot * WS_Q11_MAX_TIMING_TASKS + task], warp, block);
            }

            const int local_tile = (shape.num_weight_panels == 2) ? (tile >> 1) : tile;
            const int physical_tile =
                (shape.num_weight_panels == 2)
                    ? ((tile & 1) * shape.num_tiles + local_tile)
                    : tile;

            for (int kp = 0; kp < shape.num_k_panels; ++kp) {
                const int buffer = kp & 1;
                if (kp >= 2) {
                    wait_buffer(buffer);
                }

                const size_t a_half = (size_t(buffer) * AW + size_t(slot)) * 2048u;
                uint4* a_dst = reinterpret_cast<uint4*>(sA + a_half);
                const uint4* a_src =
                    reinterpret_cast<const uint4*>(a_input)
                    + size_t(kp) * size_t(shape.a_panel_stride_v4);
#pragma unroll
                for (int chunk = 0; chunk < 8; ++chunk) {
                    const int i = chunk * 32 + lane;
                    a_dst[i] = load_policy<POLICY>(a_src + i);
                }

                const size_t weight_half =
                    (size_t(physical_tile) * size_t(shape.num_k_panels) + size_t(kp)) * 1024u;
                const uint4* b_src = reinterpret_cast<const uint4*>(weights + weight_half);
#pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    const int i = chunk * 32 + lane;
                    const int kg = i >> 6;
                    const int rem = i & 63;
                    const size_t b_half =
                        size_t(buffer) * 8192u + size_t(kg) * 4096u
                        + size_t(slot) * 512u + size_t(rem) * 8u;
                    *reinterpret_cast<uint4*>(sB + b_half) = load_policy<POLICY>(b_src + i);
                }

                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();

                if (lane == 0) {
                    const unsigned daddr = taddr + 64u * unsigned(slot);
                    const unsigned long long adesc =
                        ((unsigned long long)(sp32(sA + a_half) >> 4) & 0x3fffULL)
                        | ((128ULL & 0x3fffULL) << 16)
                        | ((8ULL & 0x3fffULL) << 32)
                        | (1ULL << 46);
                    const unsigned baddr =
                        sp32(sB + size_t(buffer) * 8192u + size_t(slot) * 512u);
                    const unsigned long long bdesc =
                        ((unsigned long long)(baddr >> 4) & 0x3fffULL)
                        | ((512ULL & 0x3fffULL) << 16)
                        | ((8ULL & 0x3fffULL) << 32)
                        | (1ULL << 46);
                    const unsigned mbar = sp32(&mbarriers[2 * slot + buffer]);
                    WS_Q11_UTC_MMA(kp != 0);
                    WS_Q11_UTC_COMMIT();
                }
                __syncwarp();
            }

            if (shape.num_k_panels == 1) {
                wait_buffer(0);
            } else {
                wait_buffer((shape.num_k_panels - 2) & 1);
                wait_buffer((shape.num_k_panels - 1) & 1);
            }

            if (block_timings != nullptr && task < WS_Q11_MAX_TIMING_TASKS && lane == 0) {
                timer_end(block_timings[slot * WS_Q11_MAX_TIMING_TASKS + task]);
            }
        }
    };

    auto readback_tmem_wave = [&](int task) {
        const unsigned lane_base = unsigned(warp * 32) << 16;
        for (int read_slot = 0; read_slot < AW; ++read_slot) {
            const int read_tile = AW * block + read_slot + task * stride_tiles;
            if (read_tile >= shape.num_tiles) {
                continue;
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float values[32];
                ld_tmem32(
                    values,
                    taddr + 64u * unsigned(read_slot) + 32u * unsigned(half) + lane_base);
                const int row = 32 * warp + lane;
                uint32_t* dst =
                    a_out + (size_t(read_tile) * WS_Q11_TILE_M + size_t(row)) * WS_Q11_TILE_N
                    + 32u * size_t(half);
#pragma unroll
                for (int col = 0; col < 32; ++col) {
                    dst[col] = __float_as_uint(values[col]);
                }
            }
        }
    };

    if constexpr (AW == 4) {
        // 4+4 and 4+8: warps 0..3 cover all 4 architectural TMEM quadrants (128 threads),
        // so consumer warps 4..4+BW-1 run completely unblocked across every wave + readback.
        if (warp < 4) {
            for (int task = 0; task < num_waves; ++task) {
                run_gemm_wave(task);
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 1, 128;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                readback_tmem_wave(task);
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                asm volatile("bar.sync 1, 128;" ::: "memory");
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
        } else if constexpr (FUSED) {
            run_q11_consumer<AW, BW, POLICY, KIND>(work, block_timings);
        }
    } else {
        // 2+2: TMEM lane reads require all 4 warp quadrants 0..3 (128 threads = full CTA).
        constexpr int kThreads = (AW + BW) * 32;
        for (int task = 0; task < num_waves; ++task) {
            if (warp < AW) {
                run_gemm_wave(task);
            } else if constexpr (FUSED) {
                if (task == 0) {
                    run_q11_consumer<AW, BW, POLICY, KIND>(work, block_timings);
                }
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            asm volatile("bar.sync 1, %0;" :: "n"(kThreads) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (warp < 4) {
                readback_tmem_wave(task);
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            asm volatile("bar.sync 1, %0;" :: "n"(kThreads) : "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
    }

    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (warp == 0) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            ::"r"(taddr), "r"(kTmemCols) : "memory");
    }
#endif
}

Q11ConsumerArgs make_consumer_args(const WsQ11Params* p) {
    return Q11ConsumerArgs{
        p->state,
        p->gate,
        p->packed_fp4,
        p->packed_int4,
        p->packed_scales,
        p->dequant_out,
        p->state_vectors,
        p->packed_words,
        p->kda_seed,
    };
}

template <int AW, int BW, int POLICY, bool FUSED, int KIND, int DTYPE>
int launch_gemm_impl(const WsQ11Params* p, cudaStream_t stream) {
    constexpr int kThreads = (AW + BW) * 32;
    Q11GemmShape shape{
        p->num_tiles,
        p->num_k_panels,
        p->num_weight_panels,
        p->a_panel_stride_v4,
    };
    ws_q11_gemm_kernel<AW, BW, POLICY, FUSED, KIND, DTYPE><<<p->grid_blocks, kThreads, 0, stream>>>(
        p->a_input,
        p->weights,
        shape,
        make_consumer_args(p),
        reinterpret_cast<uint32_t*>(p->a_out),
        p->timings);
    return int(cudaGetLastError());
}

template <int AW, int BW, int DTYPE>
int dispatch_gemm_split_dtype(const WsQ11Params* p, cudaStream_t stream) {
    if (p->regime == WS_Q11_REGIME_R0_SEP_NORMAL) {
        // R0 does not invoke consumer warps, so B1/B2 share one clean GEMM specialization.
        return launch_gemm_impl<AW, BW, 0, false, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>(p, stream);
    }
    if (p->regime == WS_Q11_REGIME_R2_FUSED_NORMAL) {
        if (p->consumer_kind == WS_Q11_KIND_B1_KDA_MUFU) {
            return launch_gemm_impl<AW, BW, 0, true, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>(p, stream);
        }
        if (p->consumer_kind == WS_Q11_KIND_B2_DEQUANT) {
            return launch_gemm_impl<AW, BW, 0, true, WS_Q11_KIND_B2_DEQUANT, DTYPE>(p, stream);
        }
        return int(cudaErrorInvalidValue);
    }
    if (p->regime == WS_Q11_REGIME_R3_FUSED_EF) {
        if (p->consumer_kind == WS_Q11_KIND_B1_KDA_MUFU) {
            return launch_gemm_impl<AW, BW, 1, true, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>(p, stream);
        }
        if (p->consumer_kind == WS_Q11_KIND_B2_DEQUANT) {
            return launch_gemm_impl<AW, BW, 1, true, WS_Q11_KIND_B2_DEQUANT, DTYPE>(p, stream);
        }
        return int(cudaErrorInvalidValue);
    }
    return int(cudaErrorInvalidValue);
}

template <int AW, int BW, int KIND>
int launch_consumer_impl(const WsQ11Params* p, cudaStream_t stream) {
    constexpr int kThreads = (AW + BW) * 32;
    ws_q11_consumer_standalone<AW, BW, KIND><<<p->grid_blocks, kThreads, 0, stream>>>(
        make_consumer_args(p), p->timings);
    return int(cudaGetLastError());
}

template <class KernelFn>
int fill_stats(KernelFn fn, int aw, int bw, int tmem_cols, WsQ11KernelStats* out) {
    const int threads = (aw + bw) * 32;
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(fn));
    if (err != cudaSuccess) {
        return int(err);
    }
    int active_blocks = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn, threads, 0);
    if (err != cudaSuccess) {
        return int(err);
    }
    out->registers = int32_t(attr.numRegs);
    out->local_bytes = int32_t(attr.localSizeBytes);
    out->shared_bytes = int32_t(attr.sharedSizeBytes);
    out->active_blocks_per_sm = int32_t(active_blocks);
    out->tmem_columns = int32_t(tmem_cols);
    out->cta_threads = int32_t(threads);
    out->tensor_warps = int32_t(aw);
    out->consumer_warps = int32_t(bw);
    return int(cudaSuccess);
}

template <int AW, int BW, int DTYPE>
int query_gemm_stats_split_dtype(int32_t kind, int32_t regime, WsQ11KernelStats* out) {
    constexpr int kTmemCols = AW * 64;
    if (regime == WS_Q11_REGIME_R0_SEP_NORMAL) {
        return fill_stats(
            ws_q11_gemm_kernel<AW, BW, 0, false, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>,
            AW, BW, kTmemCols, out);
    }
    if (regime == WS_Q11_REGIME_R2_FUSED_NORMAL) {
        if (kind == WS_Q11_KIND_B1_KDA_MUFU) {
            return fill_stats(
                ws_q11_gemm_kernel<AW, BW, 0, true, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>,
                AW, BW, kTmemCols, out);
        }
        if (kind == WS_Q11_KIND_B2_DEQUANT) {
            return fill_stats(
                ws_q11_gemm_kernel<AW, BW, 0, true, WS_Q11_KIND_B2_DEQUANT, DTYPE>,
                AW, BW, kTmemCols, out);
        }
        return int(cudaErrorInvalidValue);
    }
    if (regime == WS_Q11_REGIME_R3_FUSED_EF) {
        if (kind == WS_Q11_KIND_B1_KDA_MUFU) {
            return fill_stats(
                ws_q11_gemm_kernel<AW, BW, 1, true, WS_Q11_KIND_B1_KDA_MUFU, DTYPE>,
                AW, BW, kTmemCols, out);
        }
        if (kind == WS_Q11_KIND_B2_DEQUANT) {
            return fill_stats(
                ws_q11_gemm_kernel<AW, BW, 1, true, WS_Q11_KIND_B2_DEQUANT, DTYPE>,
                AW, BW, kTmemCols, out);
        }
        return int(cudaErrorInvalidValue);
    }
    return int(cudaErrorInvalidValue);
}

bool validate_consumer_ptrs(const WsQ11Params* p) {
    if (p->state == nullptr || p->state_vectors < 0) {
        return false;
    }
    if (p->consumer_kind == WS_Q11_KIND_B1_KDA_MUFU) {
        return p->gate != nullptr;
    }
    if (p->consumer_kind == WS_Q11_KIND_B2_DEQUANT) {
        if (p->packed_words < 0 || (p->packed_words & 3) != 0) {
            return false;
        }
        if (p->packed_words > 0) {
            return p->packed_fp4 != nullptr
                && p->packed_int4 != nullptr
                && p->packed_scales != nullptr
                && p->dequant_out != nullptr;
        }
        return true;
    }
    return false;
}

}  // namespace

extern "C" {

int ws_q11_launch_gemm(const WsQ11Params* p, cudaStream_t stream) {
    if (p == nullptr || p->a_input == nullptr || p->weights == nullptr || p->a_out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    if (p->num_tiles <= 0 || p->num_k_panels <= 0 || p->grid_blocks <= 0) {
        return int(cudaErrorInvalidValue);
    }
    if (p->num_weight_panels != 1 && p->num_weight_panels != 2) {
        return int(cudaErrorInvalidValue);
    }
    if ((p->regime == WS_Q11_REGIME_R2_FUSED_NORMAL || p->regime == WS_Q11_REGIME_R3_FUSED_EF)
        && !validate_consumer_ptrs(p)) {
        return int(cudaErrorInvalidValue);
    }

    if (p->dtype == WS_Q11_DTYPE_FP16) {
        switch (p->split) {
            case WS_Q11_SPLIT_2_2:
                return dispatch_gemm_split_dtype<2, 2, WS_Q11_DTYPE_FP16>(p, stream);
            case WS_Q11_SPLIT_4_4:
                return dispatch_gemm_split_dtype<4, 4, WS_Q11_DTYPE_FP16>(p, stream);
            case WS_Q11_SPLIT_4_8:
                return dispatch_gemm_split_dtype<4, 8, WS_Q11_DTYPE_FP16>(p, stream);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    if (p->dtype == WS_Q11_DTYPE_BF16) {
        switch (p->split) {
            case WS_Q11_SPLIT_2_2:
                return dispatch_gemm_split_dtype<2, 2, WS_Q11_DTYPE_BF16>(p, stream);
            case WS_Q11_SPLIT_4_4:
                return dispatch_gemm_split_dtype<4, 4, WS_Q11_DTYPE_BF16>(p, stream);
            case WS_Q11_SPLIT_4_8:
                return dispatch_gemm_split_dtype<4, 8, WS_Q11_DTYPE_BF16>(p, stream);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    return int(cudaErrorInvalidValue);
}

int ws_q11_launch_consumer_only(const WsQ11Params* p, cudaStream_t stream) {
    if (p == nullptr || p->grid_blocks <= 0 || !validate_consumer_ptrs(p)) {
        return int(cudaErrorInvalidValue);
    }
    if (p->consumer_kind == WS_Q11_KIND_B1_KDA_MUFU) {
        switch (p->split) {
            case WS_Q11_SPLIT_2_2:
                return launch_consumer_impl<2, 2, WS_Q11_KIND_B1_KDA_MUFU>(p, stream);
            case WS_Q11_SPLIT_4_4:
                return launch_consumer_impl<4, 4, WS_Q11_KIND_B1_KDA_MUFU>(p, stream);
            case WS_Q11_SPLIT_4_8:
                return launch_consumer_impl<4, 8, WS_Q11_KIND_B1_KDA_MUFU>(p, stream);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    if (p->consumer_kind == WS_Q11_KIND_B2_DEQUANT) {
        switch (p->split) {
            case WS_Q11_SPLIT_2_2:
                return launch_consumer_impl<2, 2, WS_Q11_KIND_B2_DEQUANT>(p, stream);
            case WS_Q11_SPLIT_4_4:
                return launch_consumer_impl<4, 4, WS_Q11_KIND_B2_DEQUANT>(p, stream);
            case WS_Q11_SPLIT_4_8:
                return launch_consumer_impl<4, 8, WS_Q11_KIND_B2_DEQUANT>(p, stream);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    return int(cudaErrorInvalidValue);
}

int ws_q11_mufu_probe(uint32_t* out_256, cudaStream_t stream) {
    if (out_256 == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    ws_q11_mufu_probe_kernel<<<1, 256, 0, stream>>>(out_256);
    return int(cudaGetLastError());
}

int ws_q11_launch_state_read(
    const void* state,
    int32_t state_vectors,
    uint32_t* warp_hashes,
    int32_t read_blocks,
    cudaStream_t stream) {
    if (state == nullptr || warp_hashes == nullptr || state_vectors < 0 || read_blocks <= 0) {
        return int(cudaErrorInvalidValue);
    }
    ws_q11_state_read_kernel<<<read_blocks, kReadThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(state), state_vectors, warp_hashes);
    return int(cudaGetLastError());
}

int ws_q11_query_kernel_stats(
    int32_t split,
    int32_t consumer_kind,
    int32_t regime,
    int32_t dtype,
    WsQ11KernelStats* out) {
    if (out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    if (dtype == WS_Q11_DTYPE_FP16) {
        switch (split) {
            case WS_Q11_SPLIT_2_2:
                return query_gemm_stats_split_dtype<2, 2, WS_Q11_DTYPE_FP16>(consumer_kind, regime, out);
            case WS_Q11_SPLIT_4_4:
                return query_gemm_stats_split_dtype<4, 4, WS_Q11_DTYPE_FP16>(consumer_kind, regime, out);
            case WS_Q11_SPLIT_4_8:
                return query_gemm_stats_split_dtype<4, 8, WS_Q11_DTYPE_FP16>(consumer_kind, regime, out);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    if (dtype == WS_Q11_DTYPE_BF16) {
        switch (split) {
            case WS_Q11_SPLIT_2_2:
                return query_gemm_stats_split_dtype<2, 2, WS_Q11_DTYPE_BF16>(consumer_kind, regime, out);
            case WS_Q11_SPLIT_4_4:
                return query_gemm_stats_split_dtype<4, 4, WS_Q11_DTYPE_BF16>(consumer_kind, regime, out);
            case WS_Q11_SPLIT_4_8:
                return query_gemm_stats_split_dtype<4, 8, WS_Q11_DTYPE_BF16>(consumer_kind, regime, out);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    return int(cudaErrorInvalidValue);
}

int ws_q11_query_consumer_stats(
    int32_t split,
    int32_t consumer_kind,
    WsQ11KernelStats* out) {
    if (out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    if (consumer_kind == WS_Q11_KIND_B1_KDA_MUFU) {
        switch (split) {
            case WS_Q11_SPLIT_2_2:
                return fill_stats(ws_q11_consumer_standalone<2, 2, WS_Q11_KIND_B1_KDA_MUFU>, 2, 2, 0, out);
            case WS_Q11_SPLIT_4_4:
                return fill_stats(ws_q11_consumer_standalone<4, 4, WS_Q11_KIND_B1_KDA_MUFU>, 4, 4, 0, out);
            case WS_Q11_SPLIT_4_8:
                return fill_stats(ws_q11_consumer_standalone<4, 8, WS_Q11_KIND_B1_KDA_MUFU>, 4, 8, 0, out);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    if (consumer_kind == WS_Q11_KIND_B2_DEQUANT) {
        switch (split) {
            case WS_Q11_SPLIT_2_2:
                return fill_stats(ws_q11_consumer_standalone<2, 2, WS_Q11_KIND_B2_DEQUANT>, 2, 2, 0, out);
            case WS_Q11_SPLIT_4_4:
                return fill_stats(ws_q11_consumer_standalone<4, 4, WS_Q11_KIND_B2_DEQUANT>, 4, 4, 0, out);
            case WS_Q11_SPLIT_4_8:
                return fill_stats(ws_q11_consumer_standalone<4, 8, WS_Q11_KIND_B2_DEQUANT>, 4, 8, 0, out);
            default:
                return int(cudaErrorInvalidValue);
        }
    }
    return int(cudaErrorInvalidValue);
}

int ws_q11_event_record_external(cudaEvent_t event, cudaStream_t stream) {
    return int(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
}

}  // extern "C"
