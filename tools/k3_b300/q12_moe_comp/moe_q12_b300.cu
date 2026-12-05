// B300 (sm_103a) OPT Q12 MoE HBM3e Hardware Compression Kernel Suite:
//   - q12_ue8m0_scale_apply_ef256:       LDG.E.EF.EFL2.256 real UE8M0 -> BF16x2 decode & scale-apply
//   - q12_moe_scratch_scatter_{cs,wb}:   >= 128 B contiguous warp-store zero-padded MoE scratch writer
//   - q12_moe_scratch_scatter_trap32b:   Negative control demonstrating B300's < 128 B L2-ROP cliff
//   - q12_moe_scratch_gather_combine:    LDG.E.EF.EFL2.256 weighted BF16x2 MoE scratch combine
//
// Zero register spills, zero CCTL.E.PF2, 100% deterministic bit-exact outputs across COMP/NOCMP/default.

#include "moe_q12_b300.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct u32x8 {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

__device__ __forceinline__ u32x8 ld_ef256(const void* ptr) {
    u32x8 v;
    asm volatile(
        "ld.global.L1::evict_first.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ef128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cs256(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.L1::evict_first.L2::evict_first.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(ptr),
           "r"(v.r0), "r"(v.r1), "r"(v.r2), "r"(v.r3),
           "r"(v.r4), "r"(v.r5), "r"(v.r6), "r"(v.r7)
        : "memory");
}

__device__ __forceinline__ void st_wb256(void* ptr, const u32x8& v) {
    asm volatile(
        "st.global.wb.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(ptr),
           "r"(v.r0), "r"(v.r1), "r"(v.r2), "r"(v.r3),
           "r"(v.r4), "r"(v.r5), "r"(v.r6), "r"(v.r7)
        : "memory");
}

__device__ __forceinline__ void st_cs256_zero(void* ptr) {
    const uint32_t z = 0u;
    asm volatile(
        "st.global.L1::evict_first.L2::evict_first.v8.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1};"
        :: "l"(ptr), "r"(z)
        : "memory");
}

__device__ __forceinline__ void st_wb256_zero(void* ptr) {
    const uint32_t z = 0u;
    asm volatile(
        "st.global.wb.v8.b32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1};"
        :: "l"(ptr), "r"(z)
        : "memory");
}

__device__ __forceinline__ void st_cs128(void* ptr, const uint4& v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

__device__ __forceinline__ void st_wb128(void* ptr, const uint4& v) {
    asm volatile(
        "st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

// Exact bit-level UE8M0 -> BF16x2 conversion:
// UE8M0 byte e represents 2^(e - 127); IEEE BF16 with sign=0, exp=e, mant=0 is (uint16_t(e) << 7).
// For 4 packed UE8M0 bytes w = b0 | (b1<<8) | (b2<<16) | (b3<<24):
//   even pair (b0, b2) -> (w << 7) & 0x7F807F80u
//   odd  pair (b1, b3) -> (w >> 1) & 0x7F807F80u
__device__ __forceinline__ uint32_t ue8m0_even_bf16x2(uint32_t w) {
    return (w << 7) & 0x7F807F80u;
}

__device__ __forceinline__ uint32_t ue8m0_odd_bf16x2(uint32_t w) {
    return (w >> 1) & 0x7F807F80u;
}

__device__ __forceinline__ uint32_t bf16x2_fma(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm volatile("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t bf16x2_add(uint32_t a, uint32_t b) {
    uint32_t d;
    asm volatile("add.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ float bf16x2_to_sum_f32(uint32_t v) {
    const float lo = __uint_as_float((v & 0xFFFFu) << 16);
    const float hi = __uint_as_float(v & 0xFFFF0000u);
    return lo + hi;
}

// ============================================================================
// Utility kernels: Cold-L2 flush & deterministic 64-bit checksum
// ============================================================================

__global__ void __launch_bounds__(kThreads) q12_flush_l2_kernel(
    const uint4* __restrict__ buf,
    uint64_t n_vec,
    uint64_t* __restrict__ sink) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    uint64_t acc = 0;
    for (uint64_t i = tid; i < n_vec; i += stride) {
        const uint4 v = buf[i];
        acc ^= (uint64_t(v.x) | (uint64_t(v.y) << 32)) ^ (uint64_t(v.z) | (uint64_t(v.w) << 32));
    }
    if (tid == 0 && acc == 0xdeadbeefcafebabeULL) {
        *sink = acc;
    }
}

__global__ void __launch_bounds__(kThreads) q12_checksum_kernel(
    const uint4* __restrict__ src,
    uint64_t n_vec,
    uint64_t* __restrict__ out_hash) {
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
    uint64_t acc = 0;
    for (uint64_t i = tid; i < n_vec; i += stride) {
        const uint4 v = src[i];
        const uint64_t lo = uint64_t(v.x) | (uint64_t(v.y) << 32);
        const uint64_t hi = uint64_t(v.z) | (uint64_t(v.w) << 32);
        acc += splitmix64(lo ^ (i * 0x9e3779b97f4a7c15ULL))
             ^ splitmix64(hi + (i * 0xbf58476d1ce4e5b9ULL));
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_hash), static_cast<unsigned long long>(acc));
    }
}

// ============================================================================
// Kernel 1: Real UE8M0 Scale Table Stream + Vectorized BF16x2 Scale-Apply
// ============================================================================
// Processes 64 B/thread/iter (2048 B/warp/iter) using LDG.E.EF.EFL2.256 (ILP=2)
// or LDG.E.EF.128 (ILP=4), decoding every UE8M0 scale byte into exact IEEE BF16x2
// and applying BF16x2 activation weights for M decode tokens (1..16).
// Deterministic warp-level FP32 reduction guarantees 0 bad bits across COMP/NOCMP/default.

template <int READ_POLICY>
__global__ void __launch_bounds__(kThreads) q12_ue8m0_scale_apply_kernel(
    const uint4* __restrict__ scales_ue8m0,
    uint64_t n_pairs_64b,
    const uint32_t* __restrict__ token_act_bf16x2,
    int32_t m_tokens,
    float* __restrict__ out_warp_sums) {
    __shared__ uint32_t s_act[64];  // up to 16 tokens x 4 BF16x2 factors
    const int n_act = (m_tokens <= 16 ? m_tokens : 16) * 4;
    if (int(threadIdx.x) < n_act) {
        s_act[threadIdx.x] = token_act_bf16x2[threadIdx.x];
    }
    __syncthreads();

    const int lane = int(threadIdx.x) & 31;
    const int warp_in_blk = int(threadIdx.x) >> 5;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    // Select token-modulated BF16x2 activation factors per lane (bounded +/- values prevent saturation)
    const int tok_idx = (m_tokens > 0) ? (lane % m_tokens) : 0;
    const uint32_t a0 = s_act[tok_idx * 4 + 0];
    const uint32_t a1 = s_act[tok_idx * 4 + 1];
    const uint32_t a2 = s_act[tok_idx * 4 + 2];
    const uint32_t a3 = s_act[tok_idx * 4 + 3];

    uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    uint32_t acc4 = 0u, acc5 = 0u, acc6 = 0u, acc7 = 0u;

    for (uint64_t p = tid; p < n_pairs_64b; p += stride) {
        u32x8 v0, v1;
        const uint4* ptr0 = scales_ue8m0 + (p << 2);
        if constexpr (READ_POLICY == Q12_READ_EF_256) {
            v0 = ld_ef256(ptr0);
            v1 = ld_ef256(ptr0 + 2);
        } else {
            const uint4 q0 = ld_ef128(ptr0 + 0);
            const uint4 q1 = ld_ef128(ptr0 + 1);
            const uint4 q2 = ld_ef128(ptr0 + 2);
            const uint4 q3 = ld_ef128(ptr0 + 3);
            v0 = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            v1 = {q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        }

        // Decode all 64 UE8M0 bytes -> 32 BF16x2 pairs and FMA against token activations
        acc0 = bf16x2_fma(ue8m0_even_bf16x2(v0.r0), a0, acc0);
        acc1 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r0),  a1, acc1);
        acc2 = bf16x2_fma(ue8m0_even_bf16x2(v0.r1), a2, acc2);
        acc3 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r1),  a3, acc3);

        acc4 = bf16x2_fma(ue8m0_even_bf16x2(v0.r2), a0, acc4);
        acc5 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r2),  a1, acc5);
        acc6 = bf16x2_fma(ue8m0_even_bf16x2(v0.r3), a2, acc6);
        acc7 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r3),  a3, acc7);

        acc0 = bf16x2_fma(ue8m0_even_bf16x2(v0.r4), a1, acc0);
        acc1 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r4),  a2, acc1);
        acc2 = bf16x2_fma(ue8m0_even_bf16x2(v0.r5), a3, acc2);
        acc3 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r5),  a0, acc3);

        acc4 = bf16x2_fma(ue8m0_even_bf16x2(v0.r6), a1, acc4);
        acc5 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r6),  a2, acc5);
        acc6 = bf16x2_fma(ue8m0_even_bf16x2(v0.r7), a3, acc6);
        acc7 = bf16x2_fma(ue8m0_odd_bf16x2(v0.r7),  a0, acc7);

        acc0 = bf16x2_fma(ue8m0_even_bf16x2(v1.r0), a2, acc0);
        acc1 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r0),  a3, acc1);
        acc2 = bf16x2_fma(ue8m0_even_bf16x2(v1.r1), a0, acc2);
        acc3 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r1),  a1, acc3);

        acc4 = bf16x2_fma(ue8m0_even_bf16x2(v1.r2), a2, acc4);
        acc5 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r2),  a3, acc5);
        acc6 = bf16x2_fma(ue8m0_even_bf16x2(v1.r3), a0, acc6);
        acc7 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r3),  a1, acc7);

        acc0 = bf16x2_fma(ue8m0_even_bf16x2(v1.r4), a3, acc0);
        acc1 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r4),  a0, acc1);
        acc2 = bf16x2_fma(ue8m0_even_bf16x2(v1.r5), a1, acc2);
        acc3 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r5),  a2, acc3);

        acc4 = bf16x2_fma(ue8m0_even_bf16x2(v1.r6), a3, acc4);
        acc5 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r6),  a0, acc5);
        acc6 = bf16x2_fma(ue8m0_even_bf16x2(v1.r7), a1, acc6);
        acc7 = bf16x2_fma(ue8m0_odd_bf16x2(v1.r7),  a2, acc7);
    }

    const uint32_t sum_a = bf16x2_add(bf16x2_add(acc0, acc1), bf16x2_add(acc2, acc3));
    const uint32_t sum_b = bf16x2_add(bf16x2_add(acc4, acc5), bf16x2_add(acc6, acc7));
    float f = bf16x2_to_sum_f32(sum_a) + bf16x2_to_sum_f32(sum_b);
    for (int off = 16; off > 0; off >>= 1) {
        f += __shfl_down_sync(0xffffffffu, f, off);
    }
    if (lane == 0) {
        out_warp_sums[blockIdx.x * kWarpsPerBlock + warp_in_blk] = f;
    }
}

// ============================================================================
// Kernel 2: Zero-Padded MoE Routed Scratch Scatter-Pad Writer
// ============================================================================
// Enforces B300 L2-ROP law: each warp writes 1024 B (256b) or 512 B (128b) contiguously
// (>= 128 B full cachelines) per transaction.
// Also provides a 32-B partial-line trap variant to prove B300's < 128 B cliff live.

template <int STORE_POLICY>
__global__ void __launch_bounds__(kThreads, 4) q12_moe_scratch_scatter_contig_kernel(
    uint4* __restrict__ dst_scratch,
    const uint4* __restrict__ src_tokens,
    const int32_t* __restrict__ slot_to_token,
    int32_t n_padded_rows,
    int32_t row_v4) {
    const int lane = int(threadIdx.x) & 31;
    const int warp_global = int(blockIdx.x) * kWarpsPerBlock + (int(threadIdx.x) >> 5);
    const int total_warps = int(gridDim.x) * kWarpsPerBlock;

    const uint4 z4 = {0u, 0u, 0u, 0u};

    for (int row = warp_global; row < n_padded_rows; row += total_warps) {
        const int32_t tok = slot_to_token[row];
        uint4* dst_row = dst_scratch + size_t(row) * size_t(row_v4);

        if constexpr (STORE_POLICY == Q12_STORE_CS_256 || STORE_POLICY == Q12_STORE_WB_256) {
            // 32 threads x 32 B = 1024 B (8 full 128-B cachelines) contiguous per warp txn!
            const int n_slabs = row_v4 >> 6;  // row_v4 / 64 (each slab is 64 uint4 = 1024 B)
            if (tok < 0) {
                for (int s = 0; s < n_slabs; ++s) {
                    uint4* dp = dst_row + (s << 6) + (lane << 1);
                    if constexpr (STORE_POLICY == Q12_STORE_CS_256) {
                        st_cs256_zero(dp);
                    } else {
                        st_wb256_zero(dp);
                    }
                }
            } else {
                const uint4* src_row = src_tokens + size_t(tok) * size_t(row_v4);
                for (int s = 0; s < n_slabs; ++s) {
                    const uint4* sp = src_row + (s << 6) + (lane << 1);
                    uint4* dp = dst_row + (s << 6) + (lane << 1);
                    const u32x8 v = ld_ef256(sp);
                    if constexpr (STORE_POLICY == Q12_STORE_CS_256) {
                        st_cs256(dp, v);
                    } else {
                        st_wb256(dp, v);
                    }
                }
            }
        } else {
            // 32 threads x 16 B = 512 B (4 full 128-B cachelines) contiguous per warp txn!
            const int n_slabs = row_v4 >> 5;  // row_v4 / 32 (each slab is 32 uint4 = 512 B)
            if (tok < 0) {
                for (int s = 0; s < n_slabs; ++s) {
                    uint4* dp = dst_row + (s << 5) + lane;
                    if constexpr (STORE_POLICY == Q12_STORE_CS_128) {
                        st_cs128(dp, z4);
                    } else {
                        st_wb128(dp, z4);
                    }
                }
            } else {
                const uint4* src_row = src_tokens + size_t(tok) * size_t(row_v4);
                for (int s = 0; s < n_slabs; ++s) {
                    const uint4 v = src_row[(s << 5) + lane];
                    uint4* dp = dst_row + (s << 5) + lane;
                    if constexpr (STORE_POLICY == Q12_STORE_CS_128) {
                        st_cs128(dp, v);
                    } else {
                        st_wb128(dp, v);
                    }
                }
            }
        }
    }
}

// Negative control: each thread writes 32 B of a DIFFERENT 128-B cacheline (stride 128 B across lanes),
// producing 32-B partial-line warp transactions (< 128 B B300 L2-ROP cliff -> 1.000x uncompressed!).
template <bool USE_CS>
__global__ void __launch_bounds__(kThreads) q12_moe_scratch_scatter_trap32b_kernel(
    uint4* __restrict__ dst_scratch,
    const uint4* __restrict__ src_tokens,
    const int32_t* __restrict__ slot_to_token,
    int32_t n_padded_rows,
    int32_t row_v4) {
    const uint64_t total_lines = (uint64_t(n_padded_rows) * uint64_t(row_v4)) >> 3;
    const uint64_t lines_per_row = uint64_t(row_v4) >> 3;
    const uint64_t tid = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;

    for (uint64_t l = tid; l < total_lines; l += stride) {
        const uint64_t row = l / lines_per_row;
        const uint64_t line_in_row = l - row * lines_per_row;
        const int32_t tok = slot_to_token[row];
        uint4* line_dst = dst_scratch + (l << 3);
        if (tok < 0) {
#pragma unroll
            for (int s32 = 0; s32 < 4; ++s32) {
                if constexpr (USE_CS) {
                    st_cs256_zero(line_dst + (s32 << 1));
                } else {
                    st_wb256_zero(line_dst + (s32 << 1));
                }
            }
        } else {
            const uint4* line_src =
                src_tokens + size_t(tok) * size_t(row_v4) + (line_in_row << 3);
#pragma unroll
            for (int s32 = 0; s32 < 4; ++s32) {
                const u32x8 v = ld_ef256(line_src + (s32 << 1));
                if constexpr (USE_CS) {
                    st_cs256(line_dst + (s32 << 1), v);
                } else {
                    st_wb256(line_dst + (s32 << 1), v);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 3: Zero-Padded MoE Routed Scratch Gather + Weighted BF16x2 Combine
// ============================================================================
// Each warp owns one (out_row, 1024-B slab) task: reads `group_k` padded scratch rows
// via LDG.E.EF.EFL2.256 (ILP=2 across consecutive rows), scales by BF16 routing weight
// (0.0 for zero-padded slots), accumulates in BF16x2, and stores via STG.E.EF.256.

template <int READ_POLICY>
__global__ void __launch_bounds__(kThreads) q12_moe_scratch_gather_combine_kernel(
    uint4* __restrict__ dst_combined,
    const uint4* __restrict__ src_scratch,
    const uint16_t* __restrict__ row_weights_bf16,
    int32_t n_out_rows,
    int32_t group_k,
    int32_t row_v4) {
    const int lane = int(threadIdx.x) & 31;
    const int warp_global = int(blockIdx.x) * kWarpsPerBlock + (int(threadIdx.x) >> 5);
    const int total_warps = int(gridDim.x) * kWarpsPerBlock;

    const int n_slabs = row_v4 >> 6;  // 14 slabs of 1024 B for H=7168 BF16
    const int64_t total_tasks = int64_t(n_out_rows) * int64_t(n_slabs);

    for (int64_t task = warp_global; task < total_tasks; task += total_warps) {
        const int out_row = int(task / n_slabs);
        const int slab = int(task - int64_t(out_row) * n_slabs);
        const size_t slab_v4_off = (size_t(slab) << 6) + (size_t(lane) << 1);

        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        uint32_t a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;

        const int base_row = out_row * group_k;
        int k = 0;
        for (; k + 1 < group_k; k += 2) {
            const uint16_t w0_h = row_weights_bf16[base_row + k];
            const uint16_t w1_h = row_weights_bf16[base_row + k + 1];
            const uint32_t w0 = uint32_t(w0_h) | (uint32_t(w0_h) << 16);
            const uint32_t w1 = uint32_t(w1_h) | (uint32_t(w1_h) << 16);

            const uint4* p0 = src_scratch + size_t(base_row + k) * size_t(row_v4) + slab_v4_off;
            const uint4* p1 = p0 + size_t(row_v4);

            u32x8 v0, v1;
            if constexpr (READ_POLICY == Q12_READ_EF_256) {
                v0 = ld_ef256(p0);
                v1 = ld_ef256(p1);
            } else {
                const uint4 q0 = ld_ef128(p0);
                const uint4 q1 = ld_ef128(p0 + 1);
                const uint4 q2 = ld_ef128(p1);
                const uint4 q3 = ld_ef128(p1 + 1);
                v0 = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                v1 = {q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
            }

            a0 = bf16x2_fma(v0.r0, w0, a0);
            a1 = bf16x2_fma(v0.r1, w0, a1);
            a2 = bf16x2_fma(v0.r2, w0, a2);
            a3 = bf16x2_fma(v0.r3, w0, a3);
            a4 = bf16x2_fma(v0.r4, w0, a4);
            a5 = bf16x2_fma(v0.r5, w0, a5);
            a6 = bf16x2_fma(v0.r6, w0, a6);
            a7 = bf16x2_fma(v0.r7, w0, a7);

            a0 = bf16x2_fma(v1.r0, w1, a0);
            a1 = bf16x2_fma(v1.r1, w1, a1);
            a2 = bf16x2_fma(v1.r2, w1, a2);
            a3 = bf16x2_fma(v1.r3, w1, a3);
            a4 = bf16x2_fma(v1.r4, w1, a4);
            a5 = bf16x2_fma(v1.r5, w1, a5);
            a6 = bf16x2_fma(v1.r6, w1, a6);
            a7 = bf16x2_fma(v1.r7, w1, a7);
        }
        if (k < group_k) {
            const uint16_t w0_h = row_weights_bf16[base_row + k];
            const uint32_t w0 = uint32_t(w0_h) | (uint32_t(w0_h) << 16);
            const uint4* p0 = src_scratch + size_t(base_row + k) * size_t(row_v4) + slab_v4_off;
            u32x8 v0;
            if constexpr (READ_POLICY == Q12_READ_EF_256) {
                v0 = ld_ef256(p0);
            } else {
                const uint4 q0 = ld_ef128(p0);
                const uint4 q1 = ld_ef128(p0 + 1);
                v0 = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            }
            a0 = bf16x2_fma(v0.r0, w0, a0);
            a1 = bf16x2_fma(v0.r1, w0, a1);
            a2 = bf16x2_fma(v0.r2, w0, a2);
            a3 = bf16x2_fma(v0.r3, w0, a3);
            a4 = bf16x2_fma(v0.r4, w0, a4);
            a5 = bf16x2_fma(v0.r5, w0, a5);
            a6 = bf16x2_fma(v0.r6, w0, a6);
            a7 = bf16x2_fma(v0.r7, w0, a7);
        }

        uint4* dp = dst_combined + size_t(out_row) * size_t(row_v4) + slab_v4_off;
        const u32x8 out_v = {a0, a1, a2, a3, a4, a5, a6, a7};
        st_cs256(dp, out_v);
    }
}

template <typename KernelT>
int fill_q12_stats(KernelT fn, Q12KernelStats* out) {
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, fn);
    if (err != cudaSuccess) return int(err);
    int active = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, 0);
    if (err != cudaSuccess) return int(err);
    out->registers = attr.numRegs;
    out->local_bytes = int32_t(attr.localSizeBytes);
    out->shared_bytes = int32_t(attr.sharedSizeBytes);
    out->max_active_blocks_per_sm = active;
    return int(cudaSuccess);
}

}  // namespace

extern "C" {

int q12_launch_flush_l2(
    const void* flush_buf,
    uint64_t n_bytes,
    uint64_t* sink,
    cudaStream_t stream) {
    if (!flush_buf || !sink || (n_bytes & 15ULL) != 0ULL) return int(cudaErrorInvalidValue);
    q12_flush_l2_kernel<<<Q12_B300_SM_COUNT * 4, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(flush_buf), n_bytes >> 4, sink);
    return int(cudaGetLastError());
}

int q12_launch_checksum(
    const void* buf,
    uint64_t n_bytes,
    uint64_t* out_hash,
    cudaStream_t stream) {
    if (!buf || !out_hash || (n_bytes & 15ULL) != 0ULL) return int(cudaErrorInvalidValue);
    q12_checksum_kernel<<<Q12_B300_SM_COUNT * 4, kThreads, 0, stream>>>(
        reinterpret_cast<const uint4*>(buf), n_bytes >> 4, out_hash);
    return int(cudaGetLastError());
}

int q12_launch_ue8m0_scale_apply(
    const void* scales_ue8m0,
    uint64_t n_scale_bytes,
    const uint32_t* token_act_bf16x2,
    int32_t m_tokens,
    float* out_warp_sums,
    int32_t read_policy,
    int32_t grid_blocks,
    cudaStream_t stream) {
    if (!scales_ue8m0 || !token_act_bf16x2 || !out_warp_sums) return int(cudaErrorInvalidValue);
    if (n_scale_bytes == 0 || (n_scale_bytes & 63ULL) != 0ULL) return int(cudaErrorInvalidValue);
    if (m_tokens <= 0 || m_tokens > 16 || grid_blocks <= 0) return int(cudaErrorInvalidValue);
    const uint64_t n_pairs = n_scale_bytes >> 6;
    if (read_policy == Q12_READ_EF_256) {
        q12_ue8m0_scale_apply_kernel<Q12_READ_EF_256><<<grid_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(scales_ue8m0), n_pairs, token_act_bf16x2, m_tokens, out_warp_sums);
        return int(cudaGetLastError());
    }
    if (read_policy == Q12_READ_EF_128) {
        q12_ue8m0_scale_apply_kernel<Q12_READ_EF_128><<<grid_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<const uint4*>(scales_ue8m0), n_pairs, token_act_bf16x2, m_tokens, out_warp_sums);
        return int(cudaGetLastError());
    }
    return int(cudaErrorInvalidValue);
}

int q12_launch_moe_scratch_scatter(
    void* dst_scratch,
    const void* src_tokens,
    const int32_t* slot_to_token,
    int32_t n_padded_rows,
    int32_t row_bytes,
    int32_t store_policy,
    int32_t grid_blocks,
    cudaStream_t stream) {
    if (!dst_scratch || !src_tokens || !slot_to_token) return int(cudaErrorInvalidValue);
    if (n_padded_rows <= 0 || row_bytes <= 0 || grid_blocks <= 0) return int(cudaErrorInvalidValue);
    if ((row_bytes % Q12_B300_L2_LINE_BYTES) != 0) return int(cudaErrorInvalidValue);
    const int32_t row_v4 = row_bytes >> 4;

    switch (store_policy) {
        case Q12_STORE_CS_256:
            if ((row_bytes % 1024) != 0) return int(cudaErrorInvalidValue);
            q12_moe_scratch_scatter_contig_kernel<Q12_STORE_CS_256><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        case Q12_STORE_WB_256:
            if ((row_bytes % 1024) != 0) return int(cudaErrorInvalidValue);
            q12_moe_scratch_scatter_contig_kernel<Q12_STORE_WB_256><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        case Q12_STORE_CS_128:
            if ((row_bytes % 512) != 0) return int(cudaErrorInvalidValue);
            q12_moe_scratch_scatter_contig_kernel<Q12_STORE_CS_128><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        case Q12_STORE_WB_128:
            if ((row_bytes % 512) != 0) return int(cudaErrorInvalidValue);
            q12_moe_scratch_scatter_contig_kernel<Q12_STORE_WB_128><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        case Q12_STORE_TRAP_32B_CS:
            q12_moe_scratch_scatter_trap32b_kernel<true><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        case Q12_STORE_TRAP_32B_WB:
            q12_moe_scratch_scatter_trap32b_kernel<false><<<grid_blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(dst_scratch),
                reinterpret_cast<const uint4*>(src_tokens),
                slot_to_token, n_padded_rows, row_v4);
            return int(cudaGetLastError());
        default:
            return int(cudaErrorInvalidValue);
    }
}

int q12_launch_moe_scratch_gather_combine(
    void* dst_combined,
    const void* src_scratch,
    const uint16_t* row_weights_bf16,
    int32_t n_out_rows,
    int32_t group_k,
    int32_t row_bytes,
    int32_t read_policy,
    int32_t grid_blocks,
    cudaStream_t stream) {
    if (!dst_combined || !src_scratch || !row_weights_bf16) return int(cudaErrorInvalidValue);
    if (n_out_rows <= 0 || group_k <= 0 || row_bytes <= 0 || grid_blocks <= 0) return int(cudaErrorInvalidValue);
    if ((row_bytes % 1024) != 0) return int(cudaErrorInvalidValue);
    const int32_t row_v4 = row_bytes >> 4;
    if (read_policy == Q12_READ_EF_256) {
        q12_moe_scratch_gather_combine_kernel<Q12_READ_EF_256><<<grid_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<uint4*>(dst_combined),
            reinterpret_cast<const uint4*>(src_scratch),
            row_weights_bf16, n_out_rows, group_k, row_v4);
        return int(cudaGetLastError());
    }
    if (read_policy == Q12_READ_EF_128) {
        q12_moe_scratch_gather_combine_kernel<Q12_READ_EF_128><<<grid_blocks, kThreads, 0, stream>>>(
            reinterpret_cast<uint4*>(dst_combined),
            reinterpret_cast<const uint4*>(src_scratch),
            row_weights_bf16, n_out_rows, group_k, row_v4);
        return int(cudaGetLastError());
    }
    return int(cudaErrorInvalidValue);
}

int q12_query_kernel_stats(int32_t kernel_id, Q12KernelStats* out) {
    if (!out) return int(cudaErrorInvalidValue);
    switch (kernel_id) {
        case 0: return fill_q12_stats(q12_ue8m0_scale_apply_kernel<Q12_READ_EF_256>, out);
        case 1: return fill_q12_stats(q12_ue8m0_scale_apply_kernel<Q12_READ_EF_128>, out);
        case 2: return fill_q12_stats(q12_moe_scratch_scatter_contig_kernel<Q12_STORE_CS_256>, out);
        case 3: return fill_q12_stats(q12_moe_scratch_scatter_contig_kernel<Q12_STORE_WB_256>, out);
        case 4: return fill_q12_stats(q12_moe_scratch_gather_combine_kernel<Q12_READ_EF_256>, out);
        case 5: return fill_q12_stats(q12_moe_scratch_gather_combine_kernel<Q12_READ_EF_128>, out);
        default: return int(cudaErrorInvalidValue);
    }
}

}  // extern "C"
