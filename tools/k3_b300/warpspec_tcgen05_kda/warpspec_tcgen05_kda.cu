// B300 (sm_103a) 4+4 CTA256 Warp-Specialized tcgen05 (UTCHMMA f16/bf16) + KDA Fused Kernel.
//
// Materialized from OPT Q5 + Q7 + Q8B + Q9 silicon verification on NVIDIA B300 SXM6 AC (148 SMs):
//   - Warps 0..3 (128 threads): tcgen05.mma.cta_group::1.kind::f16 (FP16 / BF16 -> FP32 TMEM)
//     across 256 allocated TMEM columns (64 columns/warp) with double-buffered SMEM + mbarrier.
//     Only warps 0..3 participate in `bar.sync 1, 128` for cooperative LDTM readback, leaving
//     warps 4..7 completely unblocked!
//   - Warps 4..7 (128 threads): resident KDA state FP32 RMW recurrence + gated linear epilog,
//     running concurrently on the same SM in R2/R3 and hiding 100% of KDA latency behind tcgen05.
//   - Cache policy:
//       * POLICY=0 (R0/R2): normal LDG.E.128 (`ld.global.v4.u32`)
//       * POLICY=1 (R1/R3): evict-first LDG.E.EF.128 (`ld.global.cs.v4.u32`) for weight/A streams,
//                           normal LDG.E.128 retained for resident KDA state accesses.
//       * CCTL.E.PF2 is strictly omitted (proven negative on B300 HBM3e in OPT Q5).

#include "warpspec_tcgen05_kda.cuh"

#include <cuda_runtime.h>

namespace {

constexpr uint32_t kFnvPrime = 16777619u;
constexpr uint32_t kFnvBasis = 2166136261u;

__device__ __forceinline__ uint32_t mix32(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

__device__ __forceinline__ int state_key(uint32_t index) {
    return int(mix32(index) & 7u) - 3;
}

__device__ __forceinline__ int state_value(uint32_t index) {
    return int((mix32(index) >> 3) & 7u) - 3;
}

__device__ __forceinline__ unsigned sp32(const void* p) {
    return unsigned(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void timer_start(WsTimingRecord& t, int warp, int block) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(t.smid));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t.cycles));
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t.start));
    t.warp = uint32_t(warp);
    t.block = uint32_t(block);
    t.reserved = 0u;
}

__device__ __forceinline__ void timer_end(WsTimingRecord& t) {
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)

#define WS_UTC_MMA(EN)                                                        \
    asm volatile(                                                             \
        "{.reg .pred p; setp.eq.u32 p, 1, %4;\n\t"                            \
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;}"            \
        ::"r"(daddr), "l"(adesc), "l"(bdesc), "r"(kIdesc), "r"(int(EN)) : "memory")

#define WS_UTC_COMMIT()                                                       \
    asm volatile(                                                             \
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" \
        ::"r"(mbar) : "memory")

#define WS_UTC_WAIT(PH)                                                       \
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

__device__ __forceinline__ float update_kda_state_word(
    float state,
    uint32_t index,
    float decay,
    float neg_gate_scale) {
    const int key = state_key(index);
    const int value = state_value(index);
    float candidate;
    asm volatile(
        "fma.rn.f32 %0, %1, %2, %3;"
        : "=f"(candidate)
        : "f"(state), "f"(decay), "f"(float(key * value)));
    if (key >= 0) {
        return candidate;
    }
    float result;
    asm volatile(
        "mul.rn.f32 %0, %1, %2;"
        : "=f"(result)
        : "f"(candidate), "f"(neg_gate_scale));
    return result;
}

__device__ void run_kda_warps(
    float* __restrict__ state,
    int state_vectors,
    float decay,
    float neg_gate_scale,
    uint32_t seed,
    WsTimingRecord* __restrict__ block_timings) {
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int block = int(blockIdx.x);
    const int kda_warp_idx = warp - WS_TENSOR_WARPS;
    const int global_warp = block * WS_KDA_WARPS + kda_warp_idx;
    const int global_lane = 32 * global_warp + lane;
    const int stride = int(gridDim.x) * WS_KDA_WARPS * 32;

    if (block_timings != nullptr && lane == 0) {
        timer_start(block_timings[8 + kda_warp_idx], warp, block);
    }

    uint4* vectors = reinterpret_cast<uint4*>(state);
    for (int i = global_lane; i < state_vectors; i += stride) {
        // KDA resident state always uses normal LDG.E.128 so it remains eligible for L2 persistence.
        uint4 v = load_normal(vectors + i);
        const uint32_t base = (4u * uint32_t(i)) ^ seed;
        v.x = __float_as_uint(update_kda_state_word(__uint_as_float(v.x), base, decay, neg_gate_scale));
        v.y = __float_as_uint(update_kda_state_word(__uint_as_float(v.y), base + 1u, decay, neg_gate_scale));
        v.z = __float_as_uint(update_kda_state_word(__uint_as_float(v.z), base + 2u, decay, neg_gate_scale));
        v.w = __float_as_uint(update_kda_state_word(__uint_as_float(v.w), base + 3u, decay, neg_gate_scale));
        vectors[i] = v;
    }

    if (block_timings != nullptr && lane == 0) {
        timer_end(block_timings[8 + kda_warp_idx]);
    }
}

__global__ void __launch_bounds__(WS_CTA_THREADS) ws_kda_standalone(
    float* __restrict__ state,
    int state_vectors,
    float decay,
    float neg_gate_scale,
    uint32_t seed,
    WsTimingRecord* __restrict__ timings) {
    if ((int(threadIdx.x) >> 5) < WS_TENSOR_WARPS) {
        return;
    }
    WsTimingRecord* block_timings =
        (timings != nullptr) ? (timings + int(blockIdx.x) * WS_TIMERS_PER_BLOCK) : nullptr;
    run_kda_warps(state, state_vectors, decay, neg_gate_scale, seed, block_timings);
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

__global__ void __launch_bounds__(WS_CTA_THREADS) ws_state_read(
    const uint4* __restrict__ data,
    int state_vectors,
    uint32_t* __restrict__ out) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(blockIdx.x) * WS_TOTAL_WARPS + (int(threadIdx.x) >> 5);
    const int total_warps = int(gridDim.x) * WS_TOTAL_WARPS;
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

// 4+4 CTA256 warp-specialized tcgen05 (UTCHMMA f16/bf16) + KDA kernel.
// DTYPE: 0 = FP16, 1 = BF16 (both use tcgen05.mma.cta_group::1.kind::f16 with FP32 TMEM).
// POLICY: 0 = LDG.E.128 normal, 1 = LDG.E.EF.128 streaming evict-first on weights/A.
// FUSED: false = R0/R1 (tensor warps 0..3 only), true = R2/R3 (tensor 0..3 + KDA 4..7).
template <int POLICY, bool FUSED, int DTYPE>
__global__ void __launch_bounds__(WS_CTA_THREADS) ws_gemm_kda_kernel(
    const uint16_t* __restrict__ a_input,
    const uint16_t* __restrict__ weights,
    float* __restrict__ state,
    uint32_t* __restrict__ a_out,
    WsTimingRecord* __restrict__ timings,
    int num_tiles,
    int num_k_panels,
    int a_panel_stride_v4,
    int state_vectors,
    float kda_decay,
    float kda_neg_gate_scale,
    uint32_t kda_seed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    constexpr unsigned kIdesc =
        (1u << 4) | (unsigned(DTYPE) << 7) | (unsigned(DTYPE) << 10)
        | (8u << 17) | (8u << 24);

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int block = int(blockIdx.x);
    const int slot = warp;

    __shared__ __align__(1024) uint16_t sA[2 * WS_TENSOR_WARPS * 2048];
    __shared__ __align__(1024) uint16_t sB[2 * 8192];
    __shared__ __align__(16) uint64_t mbarriers[8];
    __shared__ __align__(16) uint32_t allocation[4];

    if (warp == 0) {
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
            ::"r"(sp32(allocation)), "r"(WS_TMEM_COLUMNS) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid < 8) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                     :: "r"(sp32(&mbarriers[tid])) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned taddr = allocation[0];

    WsTimingRecord* block_timings =
        (timings != nullptr) ? (timings + block * WS_TIMERS_PER_BLOCK) : nullptr;

    if (warp < WS_TENSOR_WARPS) {
        unsigned phase0 = 0u;
        unsigned phase1 = 0u;
        auto wait_buffer = [&](int buffer) {
            const unsigned mbar = sp32(&mbarriers[2 * slot + buffer]);
            if (buffer == 0) {
                if (lane == 0) {
                    WS_UTC_WAIT(phase0);
                }
                phase0 ^= 1u;
            } else {
                if (lane == 0) {
                    WS_UTC_WAIT(phase1);
                }
                phase1 ^= 1u;
            }
            __syncwarp();
        };

        const int stride_tiles = int(gridDim.x) * WS_TENSOR_WARPS;
        const int num_waves = (num_tiles + stride_tiles - 1) / stride_tiles;
        const int global_slot = WS_TENSOR_WARPS * block + slot;
        const unsigned lane_base = unsigned(warp * 32) << 16;

        for (int task = 0; task < num_waves; ++task) {
            const int tile = global_slot + task * stride_tiles;
            if (tile < num_tiles && num_k_panels > 0) {
                if (block_timings != nullptr && task < 2 && lane == 0) {
                    timer_start(block_timings[2 * slot + task], warp, block);
                }

                for (int kp = 0; kp < num_k_panels; ++kp) {
                    const int buffer = kp & 1;
                    if (kp >= 2) {
                        wait_buffer(buffer);
                    }

                    const size_t a_half = (size_t(buffer) * WS_TENSOR_WARPS + size_t(slot)) * 2048u;
                    uint4* a_dst = reinterpret_cast<uint4*>(sA + a_half);
                    const uint4* a_src =
                        reinterpret_cast<const uint4*>(a_input)
                        + size_t(kp) * size_t(a_panel_stride_v4);
#pragma unroll
                    for (int chunk = 0; chunk < 8; ++chunk) {
                        const int i = chunk * 32 + lane;
                        a_dst[i] = load_policy<POLICY>(a_src + i);
                    }

                    const size_t weight_half = (size_t(tile) * size_t(num_k_panels) + size_t(kp)) * 1024u;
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
                        WS_UTC_MMA(kp != 0);
                        WS_UTC_COMMIT();
                    }
                    __syncwarp();
                }

                if (num_k_panels == 1) {
                    wait_buffer(0);
                } else {
                    wait_buffer((num_k_panels - 2) & 1);
                    wait_buffer((num_k_panels - 1) & 1);
                }

                if (block_timings != nullptr && task < 2 && lane == 0) {
                    timer_end(block_timings[2 * slot + task]);
                }
            }

            // Tensor-warp-only barrier (128 threads): warps 4..7 KDA run completely unblocked.
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            asm volatile("bar.sync 1, 128;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

            for (int read_slot = 0; read_slot < WS_TENSOR_WARPS; ++read_slot) {
                const int read_tile =
                    WS_TENSOR_WARPS * block + read_slot + task * stride_tiles;
                if (read_tile >= num_tiles) {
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
                        a_out + (size_t(read_tile) * WS_TILE_M + size_t(row)) * WS_TILE_N
                        + 32u * size_t(half);
#pragma unroll
                    for (int col = 0; col < 32; ++col) {
                        dst[col] = __float_as_uint(values[col]);
                    }
                }
            }

            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            asm volatile("bar.sync 1, 128;" ::: "memory");
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        }
    } else if constexpr (FUSED) {
        run_kda_warps(
            state,
            state_vectors,
            kda_decay,
            kda_neg_gate_scale,
            kda_seed,
            block_timings);
    }

    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (warp == 0) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
            ::"r"(taddr), "r"(WS_TMEM_COLUMNS) : "memory");
    }
#endif
}

template <int POLICY, bool FUSED, int DTYPE>
int launch_impl(const WsGemmKdaParams* p, cudaStream_t stream) {
    ws_gemm_kda_kernel<POLICY, FUSED, DTYPE><<<p->grid_blocks, WS_CTA_THREADS, 0, stream>>>(
        p->a_input,
        p->weights,
        p->state,
        reinterpret_cast<uint32_t*>(p->a_out),
        p->timings,
        p->num_tiles,
        p->num_k_panels,
        p->a_panel_stride_v4,
        p->state_vectors,
        p->kda_decay,
        p->kda_neg_gate_scale,
        p->kda_seed);
    return int(cudaGetLastError());
}

template <int POLICY, bool FUSED, int DTYPE>
int stats_impl(WsKernelStats* out) {
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(
        &attr, reinterpret_cast<const void*>(ws_gemm_kda_kernel<POLICY, FUSED, DTYPE>));
    if (err != cudaSuccess) {
        return int(err);
    }
    int active_blocks = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks,
        ws_gemm_kda_kernel<POLICY, FUSED, DTYPE>,
        WS_CTA_THREADS,
        0);
    if (err != cudaSuccess) {
        return int(err);
    }
    out->registers = int32_t(attr.numRegs);
    out->local_bytes = int32_t(attr.localSizeBytes);
    out->shared_bytes = int32_t(attr.sharedSizeBytes);
    out->active_blocks_per_sm = int32_t(active_blocks);
    out->tmem_columns = WS_TMEM_COLUMNS;
    return int(cudaSuccess);
}

}  // namespace

extern "C" {

int ws_launch_gemm_kda(const WsGemmKdaParams* p, cudaStream_t stream) {
    if (p == nullptr || p->a_input == nullptr || p->weights == nullptr || p->a_out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    if (p->num_tiles <= 0 || p->num_k_panels <= 0 || p->grid_blocks <= 0) {
        return int(cudaErrorInvalidValue);
    }
    if ((p->regime == WS_REGIME_R2_FUSED_NORMAL || p->regime == WS_REGIME_R3_FUSED_EF)
        && (p->state == nullptr || p->state_vectors < 0)) {
        return int(cudaErrorInvalidValue);
    }
    const int key = (p->dtype << 2) | (p->regime & 3);
    switch (key) {
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R0_SEP_NORMAL:
            return launch_impl<0, false, WS_DTYPE_FP16>(p, stream);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R1_SEP_EF:
            return launch_impl<1, false, WS_DTYPE_FP16>(p, stream);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R2_FUSED_NORMAL:
            return launch_impl<0, true, WS_DTYPE_FP16>(p, stream);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R3_FUSED_EF:
            return launch_impl<1, true, WS_DTYPE_FP16>(p, stream);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R0_SEP_NORMAL:
            return launch_impl<0, false, WS_DTYPE_BF16>(p, stream);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R1_SEP_EF:
            return launch_impl<1, false, WS_DTYPE_BF16>(p, stream);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R2_FUSED_NORMAL:
            return launch_impl<0, true, WS_DTYPE_BF16>(p, stream);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R3_FUSED_EF:
            return launch_impl<1, true, WS_DTYPE_BF16>(p, stream);
        default:
            return int(cudaErrorInvalidValue);
    }
}

int ws_launch_kda_only(
    float* state,
    int32_t state_vectors,
    float kda_decay,
    float kda_neg_gate_scale,
    uint32_t kda_seed,
    int32_t grid_blocks,
    WsTimingRecord* timings,
    cudaStream_t stream) {
    if (state == nullptr || state_vectors < 0 || grid_blocks <= 0) {
        return int(cudaErrorInvalidValue);
    }
    ws_kda_standalone<<<grid_blocks, WS_CTA_THREADS, 0, stream>>>(
        state, state_vectors, kda_decay, kda_neg_gate_scale, kda_seed, timings);
    return int(cudaGetLastError());
}

int ws_launch_state_read(
    const void* state,
    int32_t state_vectors,
    uint32_t* warp_hashes,
    int32_t read_blocks,
    cudaStream_t stream) {
    if (state == nullptr || warp_hashes == nullptr || state_vectors < 0 || read_blocks <= 0) {
        return int(cudaErrorInvalidValue);
    }
    ws_state_read<<<read_blocks, WS_CTA_THREADS, 0, stream>>>(
        reinterpret_cast<const uint4*>(state), state_vectors, warp_hashes);
    return int(cudaGetLastError());
}

int ws_query_kernel_stats(int32_t regime, int32_t dtype, WsKernelStats* out) {
    if (out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    const int key = (dtype << 2) | (regime & 3);
    switch (key) {
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R0_SEP_NORMAL:
            return stats_impl<0, false, WS_DTYPE_FP16>(out);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R1_SEP_EF:
            return stats_impl<1, false, WS_DTYPE_FP16>(out);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R2_FUSED_NORMAL:
            return stats_impl<0, true, WS_DTYPE_FP16>(out);
        case (WS_DTYPE_FP16 << 2) | WS_REGIME_R3_FUSED_EF:
            return stats_impl<1, true, WS_DTYPE_FP16>(out);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R0_SEP_NORMAL:
            return stats_impl<0, false, WS_DTYPE_BF16>(out);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R1_SEP_EF:
            return stats_impl<1, false, WS_DTYPE_BF16>(out);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R2_FUSED_NORMAL:
            return stats_impl<0, true, WS_DTYPE_BF16>(out);
        case (WS_DTYPE_BF16 << 2) | WS_REGIME_R3_FUSED_EF:
            return stats_impl<1, true, WS_DTYPE_BF16>(out);
        default:
            return int(cudaErrorInvalidValue);
    }
}

int ws_query_device_caps(int32_t device, WsDeviceCaps* out) {
    if (out == nullptr) {
        return int(cudaErrorInvalidValue);
    }
    cudaError_t err;
    err = cudaDeviceGetAttribute(&out->sm_count, cudaDevAttrMultiProcessorCount, device);
    if (err != cudaSuccess) return int(err);
    err = cudaDeviceGetAttribute(&out->cc_major, cudaDevAttrComputeCapabilityMajor, device);
    if (err != cudaSuccess) return int(err);
    err = cudaDeviceGetAttribute(&out->cc_minor, cudaDevAttrComputeCapabilityMinor, device);
    if (err != cudaSuccess) return int(err);
    err = cudaDeviceGetAttribute(&out->l2_cache_bytes, cudaDevAttrL2CacheSize, device);
    if (err != cudaSuccess) return int(err);
    err = cudaDeviceGetAttribute(
        &out->max_persisting_l2_bytes, cudaDevAttrMaxPersistingL2CacheSize, device);
    if (err != cudaSuccess) return int(err);
    err = cudaDeviceGetAttribute(
        &out->max_window_bytes, cudaDevAttrMaxAccessPolicyWindowSize, device);
    if (err != cudaSuccess) return int(err);
    return int(cudaSuccess);
}

int ws_event_record_external(cudaEvent_t event, cudaStream_t stream) {
    return int(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
}

}  // extern "C"
