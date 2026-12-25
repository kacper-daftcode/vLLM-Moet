#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <algorithm>
#include <atomic>

namespace {

struct __align__(8) half4 {
    half2 x;
    half2 y;
};

// Exact unsigned division by runtime d >= 1 for all 0 <= n < 2^31 (0 MUFU.RCP, UDP-friendly #027).
struct FastDiv {
    uint32_t d;
    uint32_t mul;
    uint32_t shift;
};

static inline FastDiv make_fast_div(uint32_t d) {
    if (d <= 1u) return FastDiv{1u, 0u, 0u};
    if ((d & (d - 1u)) == 0u) {
        return FastDiv{d, 0u, (uint32_t)__builtin_ctz(d)};
    }
    const uint32_t l = 32u - (uint32_t)__builtin_clz(d - 1u);
    const uint32_t shift = l - 1u;
    const uint32_t mul = (uint32_t)(((1ull << (32u + shift)) + (uint64_t)(d - 1u)) / (uint64_t)d);
    return FastDiv{d, mul, shift};
}

__device__ __forceinline__ uint32_t fast_div(uint32_t n, const FastDiv& fd) {
    return (fd.mul == 0u) ? (n >> fd.shift) : (__umulhi(n, fd.mul) >> fd.shift);
}

__device__ __forceinline__ void fast_div_rem(uint32_t n, const FastDiv& fd, uint32_t& q, uint32_t& r) {
    q = fast_div(n, fd);
    r = n - q * fd.d;
}

__device__ __forceinline__ void shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        float ph0 = __shfl_xor_sync(0xffffffffu, h0, i);
        float ph1 = __shfl_xor_sync(0xffffffffu, h1, i);
        float ph2 = __shfl_xor_sync(0xffffffffu, h2, i);
        float ph3 = __shfl_xor_sync(0xffffffffu, h3, i);
        uint32_t sfm = (lane_id & i) ? 0x80000000u : 0u;
        h0 = __uint_as_float(__float_as_uint(h0) ^ sfm) + ph0;
        h1 = __uint_as_float(__float_as_uint(h1) ^ sfm) + ph1;
        h2 = __uint_as_float(__float_as_uint(h2) ^ sfm) + ph2;
        h3 = __uint_as_float(__float_as_uint(h3) ^ sfm) + ph3;
    }
}

__device__ __forceinline__ half4 had128_h4(half4 v, int t, float r_scale) {
    float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    half4 o;
    o.x = __floats2half2_rn(h0 * r_scale, h1 * r_scale);
    o.y = __floats2half2_rn(h2 * r_scale, h3 * r_scale);
    return o;
}

__device__ __forceinline__ half2 silu_h2(const half2& x) {
    half2 one = __float2half2_rn(1.0f);
    half2 e = h2exp(__hneg2(x));
    half2 r = h2rcp(__hadd2(one, e));
    return __hmul2(x, r);
}

__device__ __forceinline__ void st_cs_v4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void x4c_store_pairs_cs(half* dst, int c128, int r8, const half* s0, const half* s1) {
    const int lane = threadIdx.x & 31;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    const uint32_t* q0 = (const uint32_t*)s0;
    const uint32_t* q1 = (const uint32_t*)s1;
    uint4 v{q0[sl * 8 + cq], q1[sl * 8 + cq], q0[sl * 8 + cq + 4], q1[sl * 8 + cq + 4]};
    st_cs_v4((uint4*)(dst + ((size_t)S * 32 + (r8 * 4 + cq)) * 8), v);
}

__device__ __forceinline__ void x4c_store_pairs_wb(half* dst, int c128, int r8, const half* s0, const half* s1) {
    const int lane = threadIdx.x & 31;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    const uint32_t* q0 = (const uint32_t*)s0;
    const uint32_t* q1 = (const uint32_t*)s1;
    uint4 v{q0[sl * 8 + cq], q1[sl * 8 + cq], q0[sl * 8 + cq + 4], q1[sl * 8 + cq + 4]};
    ((uint4*)(dst + ((size_t)S * 32 + (r8 * 4 + cq)) * 8))[0] = v;
}

// ============================================================================
// x4c prefill kernels (64-row slots, deterministic token-major gather)
// ============================================================================

// Launch 1: stage_in (default .cs streaming stores; .wb write-back when sm_120 VMM
// COMP_GENERIC=1 is active so strided 16-B zero sectors coalesce into full 128-B zero cachelines
// for the L2-ROP compressor: full-layer 4L CUDA Graph -8.3%..-9.7% at T=512, -5.2%..-5.8% at
// T=1024, -2.4%..-2.7% at T=2048, -1.5%..-1.6% at T=4096, 100% bit-exact).
template <bool USE_WB>
__global__ __launch_bounds__(128)
void x4c_stage_in_kernel_impl(
    const half* __restrict__ xs,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ suh_ptrs,
    half* __restrict__ a16x4,
    const int n_slots, const int size_k,
    const FastDiv fd_chunks
) {
    __shared__ half sm[4 * 2 * 128];
    const uint32_t chunks = (uint32_t)size_k >> 7;
    const uint32_t slices = (uint32_t)size_k >> 4;
    const uint32_t total = (uint32_t)n_slots * 32u * chunks;
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const uint32_t wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    half* s0 = sm + wid * 256u;
    half* s1 = s0 + 128;
    for (uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + wid; task < total; task += warps_grid) {
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t r8 = q & 7u;
        const uint32_t slab = (q >> 3) & 3u;
        const uint32_t slot = q >> 5;
        const uint32_t off = c128 << 7;
        const uint32_t e = slot >> 1;
        const int tok_lo = row_map[e * 64u + slab * 16u + r8];
        const int tok_hi = row_map[e * 64u + slab * 16u + r8 + 8u];
        const half* suh = (const half*)suh_ptrs[slot];
        half4 sc = ((const half4*)(suh + off))[lane];
        if (tok_lo >= 0) {
            half4 v = ((const half4*)(xs + (size_t)tok_lo * (size_t)size_k + off))[lane];
            v.x = __hmul2(v.x, sc.x);
            v.y = __hmul2(v.y, sc.y);
            ((half4*)s0)[lane] = had128_h4(v, lane, 0.088388347648f);
        } else {
            ((uint32_t*)s0)[lane] = 0u;
            ((uint32_t*)s0)[lane + 32] = 0u;
        }
        if (tok_hi >= 0) {
            half4 v = ((const half4*)(xs + (size_t)tok_hi * (size_t)size_k + off))[lane];
            v.x = __hmul2(v.x, sc.x);
            v.y = __hmul2(v.y, sc.y);
            ((half4*)s1)[lane] = had128_h4(v, lane, 0.088388347648f);
        } else {
            ((uint32_t*)s1)[lane] = 0u;
            ((uint32_t*)s1)[lane + 32] = 0u;
        }
        __syncwarp();
        half* dst = a16x4 + ((size_t)slot * 4 + slab) * slices * 256;
        if constexpr (USE_WB) {
            x4c_store_pairs_wb(dst, (int)c128, (int)r8, s0, s1);
        } else {
            x4c_store_pairs_cs(dst, (int)c128, (int)r8, s0, s1);
        }
    }
}

// -1 = unset (fall back to env VLLM_MOET_VMM_COMPRESS / VLLM_MOET_GDDR7_COMPRESS),
//  0 = force .cs (fail-closed when VMM compression was not granted), 1 = force .wb (GRANTED_COMP=1).
static std::atomic<int> g_vmm_wb_override{-1};

static inline bool parse_env_truthy(const char* v) {
    return v && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

static inline bool vmm_compress_wb_enabled() {
    int ov = g_vmm_wb_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* v = std::getenv("VLLM_MOET_VMM_COMPRESS");
        if (v && *v) return parse_env_truthy(v);
        const char* legacy = std::getenv("VLLM_MOET_GDDR7_COMPRESS");
        if (legacy && *legacy) return parse_env_truthy(legacy);
        return false;
    }();
    return env_on;
}

// Launch 3: exact x4c_act_kernel
__global__ __launch_bounds__(128)
void x4c_act_fast_kernel(
    const half* __restrict__ c_up,
    half* __restrict__ di16x4,
    const uintptr_t* __restrict__ up_svh,
    const uintptr_t* __restrict__ dn_suh,
    const int n, const int size_i, const float act_limit,
    const FastDiv fd_chunks
) {
    __shared__ half sm[4 * 2 * 128];
    const uint32_t chunks = (uint32_t)size_i >> 7;
    const uint32_t slices = (uint32_t)size_i >> 4;
    const uint32_t total = (uint32_t)n * 32u * chunks;
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const uint32_t wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    half* s0 = sm + wid * 256u;
    half* s1 = s0 + 128;
    const size_t rw = (size_t)size_i;
    for (uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + wid; task < total; task += warps_grid) {
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t r8 = q & 7u;
        const uint32_t slab = (q >> 3) & 3u;
        const uint32_t e = q >> 5;
        const uint32_t off = c128 << 7;
        const half4 sc_g = ((const half4*)(((const half*)up_svh[2u * e]) + off))[t];
        const half4 sc_u = ((const half4*)(((const half*)up_svh[2u * e + 1u]) + off))[t];
        const half4 sc_d = ((const half4*)(((const half*)dn_suh[e]) + off))[t];
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const uint32_t m = slab * 16u + r8 + 8u * (uint32_t)hh;
            half4 vu = ((const half4*)(c_up + ((size_t)(2u * e + 1u) * 64 + m) * rw + off))[t];
            vu = had128_h4(vu, t, 0.088388347648f);
            vu.x = __hmul2(vu.x, sc_u.x);
            vu.y = __hmul2(vu.y, sc_u.y);

            half4 vg = ((const half4*)(c_up + ((size_t)(2u * e) * 64 + m) * rw + off))[t];
            vg = had128_h4(vg, t, 0.088388347648f);
            vg.x = __hmul2(vg.x, sc_g.x);
            vg.y = __hmul2(vg.y, sc_g.y);

            vg.x = silu_h2(vg.x);
            vg.y = silu_h2(vg.y);

            if (act_limit != 0.0f) {
                half2 lim = __float2half2_rn(act_limit);
                half2 nlim = __float2half2_rn(-act_limit);
                vu.x = __hmin2(__hmax2(vu.x, nlim), lim);
                vu.y = __hmin2(__hmax2(vu.y, nlim), lim);
                vg.x = __hmin2(vg.x, lim);
                vg.y = __hmin2(vg.y, lim);
            }

            vg.x = __hmul2(vg.x, vu.x);
            vg.y = __hmul2(vg.y, vu.y);
            vg.x = __hmul2(vg.x, sc_d.x);
            vg.y = __hmul2(vg.y, sc_d.y);
            vg = had128_h4(vg, t, 0.088388347648f);
            ((half4*)(hh ? s1 : s0))[t] = vg;
        }
        __syncwarp();
        x4c_store_pairs_wb(di16x4 + ((size_t)e * 4 + slab) * slices * 256, (int)c128, (int)r8, s0, s1);
    }
}

// Launch 5a: deterministic token-major gather (ZERO atomicAdd, sorted bitwise deterministic!)
constexpr int MAX_K = 16;

__global__ void x4c_build_inv_map_kernel(
    const int* __restrict__ row_map,
    const int cnt,
    int* __restrict__ tok_cnt,
    int* __restrict__ tok_src
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cnt * 64) return;
    int tok = row_map[idx];
    if (tok < 0) return;
    int pos = atomicAdd(tok_cnt + tok, 1);
    if (pos < MAX_K) {
        tok_src[tok * MAX_K + pos] = idx;
    }
}

__global__ __launch_bounds__(256)
void x4c_out_det_gather_kernel(
    const half* __restrict__ c_down,
    float* __restrict__ out,
    const half* __restrict__ row_w,
    const uintptr_t* __restrict__ dn_svh,
    const int* __restrict__ tok_cnt,
    const int* __restrict__ tok_src,
    const int T, const int size_h,
    const bool overwrite_zeroed,
    const FastDiv fd_chunks
) {
    const uint32_t chunks = (uint32_t)size_h >> 7;
    const uint32_t wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const uint32_t task = (uint32_t)blockIdx.x * 8u + wid;
    if (task >= (uint32_t)T * chunks) return;
    uint32_t tok, c128;
    fast_div_rem(task, fd_chunks, tok, c128);
    const uint32_t off = c128 << 7;
    const int cnt = tok_cnt[tok];

    float4* op = (float4*)(out + (size_t)tok * (size_t)size_h + off) + t;
    if (cnt == 0) {
        if (overwrite_zeroed) *op = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    // Coalesced warp load + 16-lane register-only bitonic sort (0 stack frame, 0 LDL/STL).
    const int n_use = cnt < MAX_K ? cnt : MAX_K;
    int my_idx = (t < n_use) ? tok_src[(size_t)tok * MAX_K + t] : 0x7fffffff;
    #pragma unroll
    for (int sz = 2; sz <= MAX_K; sz <<= 1) {
        const bool dir = ((t & sz) == 0);
        #pragma unroll
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            const int other = __shfl_xor_sync(0xffffffffu, my_idx, stride);
            const bool is_lo = ((t & stride) == 0);
            const bool keep_min = (dir == is_lo);
            my_idx = keep_min ? (my_idx < other ? my_idx : other)
                              : (my_idx > other ? my_idx : other);
        }
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < n_use; ++k) {
        const int idx = __shfl_sync(0xffffffffu, my_idx, k);
        const int e = idx >> 6;
        const half* in_p = c_down + (size_t)idx * (size_t)size_h + off;
        const half* svh = ((const half*)dn_svh[e]) + off;
        const float r_scale = 0.088388347648f * __half2float(row_w[idx]);
        half4 v = ((const half4*)in_p)[t];
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        half4 sc = ((const half4*)svh)[t];
        a0 += h0 * r_scale * __low2float(sc.x);
        a1 += h1 * r_scale * __high2float(sc.x);
        a2 += h2 * r_scale * __low2float(sc.y);
        a3 += h3 * r_scale * __high2float(sc.y);
    }
    if (overwrite_zeroed) {
        *op = make_float4(a0, a1, a2, a3);
    } else {
        float4 cur = *op;
        cur.x += a0; cur.y += a1; cur.z += a2; cur.w += a3;
        *op = cur;
    }
}

__global__ __launch_bounds__(128)
void x4c_out_atomic_kernel(
    const half* __restrict__ c_down,
    float* __restrict__ out,
    const int* __restrict__ row_map,
    const half* __restrict__ row_w,
    const uintptr_t* __restrict__ dn_svh,
    const int n, const int size_h,
    const FastDiv fd_chunks
) {
    extern __shared__ float temp_shared[];
    const uint32_t chunks = (uint32_t)size_h >> 7;
    const uint32_t total = (uint32_t)n * 64u * chunks;
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const uint32_t wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    float* sh = temp_shared + wid * 128u;
    for (uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + wid; task < total; task += warps_grid) {
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t row = q & 63u;
        const uint32_t e = q >> 6;
        const uint32_t off = c128 << 7;
        const int tok = row_map[e * 64u + row];
        if (tok < 0) continue;
        const half* in_p = c_down + ((size_t)e * 64 + row) * (size_t)size_h + off;
        const half* svh = ((const half*)dn_svh[e]) + off;
        const float r_scale = 0.088388347648f * __half2float(row_w[e * 64u + row]);
        half4 v = ((const half4*)in_p)[t];
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        half4 sc = ((const half4*)svh)[t];
        sh[t * 4 + 0] = h0 * r_scale * __low2float(sc.x);
        sh[t * 4 + 1] = h1 * r_scale * __high2float(sc.x);
        sh[t * 4 + 2] = h2 * r_scale * __low2float(sc.y);
        sh[t * 4 + 3] = h3 * r_scale * __high2float(sc.y);
        __syncwarp();
        float* op = out + (size_t)tok * (size_t)size_h + off;
        atomicAdd(op + 0 + t, sh[0 + t]);
        atomicAdd(op + 32 + t, sh[32 + t]);
        atomicAdd(op + 64 + t, sh[64 + t]);
        atomicAdd(op + 96 + t, sh[96 + t]);
    }
}

// ============================================================================
// WIDE decode kernels for per-expert mixed K3/K4 (8-row slots, CUDA-Graph safe)
// ============================================================================

// Launch 0: partition routing into two contiguous regions:
//   Region A (bits_a, e.g. K=3): slots [0, n_cap_a)
//   Region B (bits_b, e.g. K=4): slots [n_cap_a, n_cap_a + n_cap_b)
// Always launched as <<<1, 256>>> (single CTA): minBlocksPerMultiprocessor=1 eliminates all LDL/STL spills.
__global__ __launch_bounds__(256, 1)
void wide_build_slots_mixed_kernel(
    const void* __restrict__ ids_v,
    const void* __restrict__ wts_v,
    const int64_t* __restrict__ ptab,
    const uint8_t* __restrict__ expert_bits,
    int* __restrict__ row_map,
    float* __restrict__ row_w,
    int64_t* __restrict__ stab,
    int* __restrict__ n_live_out,
    const int T, const int k, const int E,
    const int n_cap_a, const int n_cap_b,
    const int bits_b,
    const int ids32, const int wts16,
    const int anchor_a, const int anchor_b,
    const FastDiv fd_k
) {
    extern __shared__ uint32_t wide_sm[];
    __shared__ int scan_a[8];
    __shared__ int scan_b[8];
    const int W = (T + 31) >> 5;
    uint32_t* mask = wide_sm;
    int* nsl = (int*)(mask + (size_t)E * W);
    int* base_a = nsl + E;
    int* base_b = base_a + (E + 1);
    uint8_t* eb_sm = (uint8_t*)(base_b + (E + 1));

    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int N = T * k;
    const size_t nc = (size_t)(n_cap_a + n_cap_b);

    auto id_of = [&](int i) -> int64_t {
        return ids32 ? (int64_t)((const int*)ids_v)[i] : ((const int64_t*)ids_v)[i];
    };
    auto w_of = [&](int i) -> float {
        return wts16 ? __half2float(((const half*)wts_v)[i]) : ((const float*)wts_v)[i];
    };
    auto store_stab = [&](int s, int src_e) {
        const size_t su = (size_t)s;
        const size_t Eu = (size_t)E;
        stab[2u * su]              = __ldg(ptab + 0u * Eu + src_e);
        stab[2u * su + 1u]         = __ldg(ptab + 1u * Eu + src_e);
        stab[2u * nc + 2u * su]    = __ldg(ptab + 2u * Eu + src_e);
        stab[2u * nc + 2u * su + 1u] = __ldg(ptab + 3u * Eu + src_e);
        stab[4u * nc + 2u * su]    = __ldg(ptab + 4u * Eu + src_e);
        stab[4u * nc + 2u * su + 1u] = __ldg(ptab + 5u * Eu + src_e);
        stab[6u * nc + su]         = __ldg(ptab + 6u * Eu + src_e);
        stab[7u * nc + su]         = __ldg(ptab + 7u * Eu + src_e);
        stab[8u * nc + su]         = __ldg(ptab + 8u * Eu + src_e);
    };

    if (n_cap_b > 0 && expert_bits != nullptr) {
        for (int e = tid; e < E; e += nt) eb_sm[e] = expert_bits[e];
    }
    for (int i = tid; i < E * W; i += nt) mask[i] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += nt) {
        const int64_t e = id_of(i);
        if (e < 0 || e >= E || w_of(i) == 0.0f) continue;
        const int t = (int)fast_div((uint32_t)i, fd_k);
        atomicOr(&mask[(int)e * W + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        int c = 0;
        for (int w = 0; w < W; ++w) c += __popc(mask[e * W + w]);
        nsl[e] = (c + 7) >> 3;
    }
    __syncthreads();

    // Two-level warp+block exclusive scan for base_a / base_b (O(E/256 + log 32) vs O(E^2)).
    int run_a = 0, run_b = 0;
    for (int base = 0; base < E; base += 256) {
        const int e = base + tid;
        int va = 0, vb = 0;
        if (e < E) {
            const int ns = nsl[e];
            if (n_cap_b > 0 && (int)eb_sm[e] == bits_b) vb = ns;
            else va = ns;
        }
        int sa = va, sb = vb;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int pa = __shfl_up_sync(0xffffffffu, sa, off);
            const int pb = __shfl_up_sync(0xffffffffu, sb, off);
            if (lane >= off) { sa += pa; sb += pb; }
        }
        if (lane == 31) {
            scan_a[wid] = sa;
            scan_b[wid] = sb;
        }
        __syncthreads();
        if (tid < 8) {
            int wa = scan_a[tid], wb = scan_b[tid];
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int pa = __shfl_up_sync(0xffu, wa, off);
                const int pb = __shfl_up_sync(0xffu, wb, off);
                if (tid >= off) { wa += pa; wb += pb; }
            }
            scan_a[tid] = wa;
            scan_b[tid] = wb;
        }
        __syncthreads();
        const int warp_off_a = (wid > 0) ? scan_a[wid - 1] : 0;
        const int warp_off_b = (wid > 0) ? scan_b[wid - 1] : 0;
        if (e < E) {
            base_a[e] = run_a + warp_off_a + (sa - va);
            base_b[e] = run_b + warp_off_b + (sb - vb);
        }
        run_a += scan_a[7];
        run_b += scan_b[7];
        __syncthreads();
    }
    if (tid == 0) {
        base_a[E] = run_a;
        base_b[E] = run_b;
    }
    __syncthreads();

    const int n_live_a = base_a[E];
    const int n_live_b = base_b[E];
    if (tid == 0) {
        n_live_out[0] = n_live_a;
        n_live_out[1] = n_live_b;
        n_live_out[2] = (n_live_a > n_cap_a || n_live_b > n_cap_b) ? 1 : 0;
        n_live_out[3] = n_live_a + n_live_b;
    }

    // Live slots in their respective region (stream ptab directly, 0 register spills)
    for (int e = tid; e < E; e += nt) {
        const int ns = nsl[e];
        if (ns == 0) continue;
        const bool is_b = (n_cap_b > 0 && (int)eb_sm[e] == bits_b);
        const int s0 = is_b ? (n_cap_a + base_b[e]) : base_a[e];
        const int s_lim = is_b ? (n_cap_a + n_cap_b) : n_cap_a;
        for (int j = 0; j < ns; ++j) {
            const int s = s0 + j;
            if (s >= s_lim) break;
            store_stab(s, e);
        }
        int r = 0;
        for (int w = 0; w < W; ++w) {
            uint32_t m = mask[e * W + w];
            while (m) {
                const int t = w * 32 + (__ffs((int)m) - 1);
                m &= m - 1u;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j)
                    if (id_of(t * k + j) == (int64_t)e) acc += w_of(t * k + j);
                const int s = s0 + (r >> 3);
                if (s < s_lim) {
                    row_map[s * 8 + (r & 7)] = t;
                    row_w[s * 8 + (r & 7)] = acc;
                }
                ++r;
            }
        }
        for (; r < ns * 8; ++r) {
            const int s = s0 + (r >> 3);
            if (s < s_lim) {
                row_map[s * 8 + (r & 7)] = -1;
                row_w[s * 8 + (r & 7)] = 0.0f;
            }
        }
    }

    // Empty slots in Region A: K=bits_a anchor pointers, rows -1
    for (int s = n_live_a + tid; s < n_cap_a; s += nt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            row_map[s * 8 + r] = -1;
            row_w[s * 8 + r] = 0.0f;
        }
        store_stab(s, anchor_a);
    }

    // Empty slots in Region B: K=bits_b anchor pointers, rows -1
    for (int s = n_cap_a + n_live_b + tid; s < n_cap_a + n_cap_b; s += nt) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            row_map[s * 8 + r] = -1;
            row_w[s * 8 + r] = 0.0f;
        }
        store_stab(s, anchor_b);
    }
}

// Launch 1: WIDE input hadamard * suh + optional output zeroing (guarded)
__global__ __launch_bounds__(128)
void wide_stage_in_mixed_kernel(
    const half* __restrict__ xs,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ suh_ptrs,
    half* __restrict__ a_had,
    float* __restrict__ out_zero,
    const int n_up_slots, const int size_k, const int n_tok,
    const FastDiv fd_chunks
) {
    const uint32_t chunks = (uint32_t)size_k >> 7;
    const uint32_t total_in = (uint32_t)n_up_slots * 8u * chunks;
    const uint32_t total = total_in + (out_zero ? (uint32_t)n_tok * chunks : 0u);
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const int lane = threadIdx.x & 31;
    uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    for (; task < total; task += warps_grid) {
        if (task >= total_in) {
            float4* dst = (float4*)(out_zero + (size_t)(task - total_in) * 128);
            dst[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t row = q & 7u;
        const uint32_t slot = q >> 3;
        const uint32_t e = slot >> 1;
        if (row_map[e * 8u] < 0) continue;
        const uint32_t off = c128 << 7;
        const int tok = row_map[e * 8u + row];
        half* dst = a_had + ((size_t)slot * 8 + row) * (size_t)size_k + off;
        if (tok < 0) {
            ((uint64_t*)dst)[lane] = 0ull;
            continue;
        }
        half4 v = ((const half4*)(xs + (size_t)tok * (size_t)size_k + off))[lane];
        half4 sc = ((const half4*)(((const half*)suh_ptrs[slot]) + off))[lane];
        v.x = __hmul2(v.x, sc.x);
        v.y = __hmul2(v.y, sc.y);
        ((half4*)dst)[lane] = had128_h4(v, lane, 0.088388347648f);
    }
}

// Launch 3: WIDE act (d_in = had(silu(had(c_g)*svh_g) * (had(c_u)*svh_u) * suh_d))
__global__ __launch_bounds__(128)
void wide_act_mixed_kernel(
    const half* __restrict__ c_up,
    half* __restrict__ d_in,
    const int* __restrict__ row_map,
    const uintptr_t* __restrict__ up_svh,
    const uintptr_t* __restrict__ dn_suh,
    const int n, const int size_i, const float act_limit,
    const FastDiv fd_chunks
) {
    const uint32_t chunks = (uint32_t)size_i >> 7;
    const uint32_t total = (uint32_t)n * 8u * chunks;
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const int t = threadIdx.x & 31;
    const size_t rw = (size_t)size_i;
    uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    for (; task < total; task += warps_grid) {
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t row = q & 7u;
        const uint32_t e = q >> 3;
        if (row_map[e * 8u] < 0) continue;
        const uint32_t off = c128 << 7;
        half4 vu = ((const half4*)(c_up + ((size_t)(2u * e + 1u) * 8 + row) * rw + off))[t];
        vu = had128_h4(vu, t, 0.088388347648f);
        half4 sc_u = ((const half4*)(((const half*)up_svh[2u * e + 1u]) + off))[t];
        vu.x = __hmul2(vu.x, sc_u.x);
        vu.y = __hmul2(vu.y, sc_u.y);

        half4 vg = ((const half4*)(c_up + ((size_t)(2u * e) * 8 + row) * rw + off))[t];
        vg = had128_h4(vg, t, 0.088388347648f);
        half4 sc_g = ((const half4*)(((const half*)up_svh[2u * e]) + off))[t];
        vg.x = __hmul2(vg.x, sc_g.x);
        vg.y = __hmul2(vg.y, sc_g.y);

        vg.x = silu_h2(vg.x);
        vg.y = silu_h2(vg.y);

        if (act_limit != 0.0f) {
            half2 lim = __float2half2_rn(act_limit);
            half2 nlim = __float2half2_rn(-act_limit);
            vu.x = __hmin2(__hmax2(vu.x, nlim), lim);
            vu.y = __hmin2(__hmax2(vu.y, nlim), lim);
            vg.x = __hmin2(vg.x, lim);
            vg.y = __hmin2(vg.y, lim);
        }

        vg.x = __hmul2(vg.x, vu.x);
        vg.y = __hmul2(vg.y, vu.y);
        half4 sc_d = ((const half4*)(((const half*)dn_suh[e]) + off))[t];
        vg.x = __hmul2(vg.x, sc_d.x);
        vg.y = __hmul2(vg.y, sc_d.y);
        vg = had128_h4(vg, t, 0.088388347648f);
        ((half4*)(d_in + ((size_t)e * 8 + row) * rw + off))[t] = vg;
    }
}

// Launch 5: WIDE out (out[tok] += had(c_down) * svh_d * weight, atomic)
__global__ __launch_bounds__(128)
void wide_out_mixed_kernel(
    const half* __restrict__ c_down,
    float* __restrict__ out,
    const int* __restrict__ row_map,
    const float* __restrict__ row_w,
    const uintptr_t* __restrict__ dn_svh,
    const int n, const int size_h,
    const FastDiv fd_chunks
) {
    extern __shared__ float temp_shared[];
    const uint32_t chunks = (uint32_t)size_h >> 7;
    const uint32_t total = (uint32_t)n * 8u * chunks;
    const uint32_t warps_grid = (uint32_t)(gridDim.x * (blockDim.x >> 5));
    const uint32_t wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    float* sh = temp_shared + wid * 128u;
    uint32_t task = (uint32_t)blockIdx.x * (blockDim.x >> 5) + wid;
    for (; task < total; task += warps_grid) {
        uint32_t q, c128;
        fast_div_rem(task, fd_chunks, q, c128);
        const uint32_t row = q & 7u;
        const uint32_t e = q >> 3;
        if (row_map[e * 8u] < 0) continue;
        const int tok = row_map[e * 8u + row];
        if (tok < 0) continue;
        const uint32_t off = c128 << 7;
        const half* in_p = c_down + ((size_t)e * 8 + row) * (size_t)size_h + off;
        const half* svh = ((const half*)dn_svh[e]) + off;
        const float r_scale = 0.088388347648f * row_w[e * 8u + row];
        half4 v = ((const half4*)in_p)[t];
        float v0 = __half2float(__low2half(v.x)), v1 = __half2float(__high2half(v.x));
        float v2 = __half2float(__low2half(v.y)), v3 = __half2float(__high2half(v.y));
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        h0 *= r_scale; h1 *= r_scale; h2 *= r_scale; h3 *= r_scale;
        half4 sc = ((const half4*)svh)[t];
        sh[t * 4 + 0] = h0 * __low2float(sc.x);
        sh[t * 4 + 1] = h1 * __high2float(sc.x);
        sh[t * 4 + 2] = h2 * __low2float(sc.y);
        sh[t * 4 + 3] = h3 * __high2float(sc.y);
        __syncwarp();
        float* op = out + (size_t)tok * (size_t)size_h + off;
        atomicAdd(op + 0 + t, sh[0 + t]);
        atomicAdd(op + 32 + t, sh[32 + t]);
        atomicAdd(op + 64 + t, sh[64 + t]);
        atomicAdd(op + 96 + t, sh[96 + t]);
    }
}

// ============================================================================
// CUDA Driver API bindings & per-device caches (x4c + wide)
// ============================================================================

using fn_cuModuleLoad = CUresult (*)(CUmodule*, const char*);
using fn_cuModuleGetFunction = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel = CUresult (*)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream, void**, void**);

struct DrvApi {
    fn_cuModuleLoad load = nullptr;
    fn_cuModuleGetFunction getfn = nullptr;
    fn_cuLaunchKernel launch = nullptr;
    bool ok = false;
    DrvApi() {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        load = (fn_cuModuleLoad)dlsym(h, "cuModuleLoad");
        getfn = (fn_cuModuleGetFunction)dlsym(h, "cuModuleGetFunction");
        launch = (fn_cuLaunchKernel)dlsym(h, "cuLaunchKernel");
        ok = (load && getfn && launch);
    }
};

DrvApi& drv() { static DrvApi api; return api; }

struct CubinPair {
    CUmodule m_up = nullptr, m_dn = nullptr;
    CUfunction up = nullptr, dn = nullptr;
    unsigned up_threads = 512u, dn_threads = 512u;
    bool ok = false;
};

struct DevScratch {
    int* tok_cnt = nullptr;
    int* tok_src = nullptr;
    int cap_T = 0;
};

struct WideSync {
    cudaStream_t aux = nullptr;
    cudaEvent_t ev_fork_up = nullptr;
    cudaEvent_t ev_join_up = nullptr;
    cudaEvent_t ev_fork_dn = nullptr;
    cudaEvent_t ev_join_dn = nullptr;
    bool ok = false;
};

// Minimal zero-dependency JSON parser for manifest.json in VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR.
struct JsonVal {
    enum Type { kNull, kBool, kInt, kDouble, kStr, kArr, kObj } type = kNull;
    int64_t iv = 0;
    double dv = 0.0;
    bool bv = false;
    std::string sv;
    std::vector<JsonVal> av;
    std::unordered_map<std::string, JsonVal> ov;
};

struct JsonParser {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos >= s.size()) return false;
                char e = s[pos++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 > s.size()) return false;
                        pos += 4;
                        out.push_back('?');
                        break;
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.sv);
        }
        if (c == '{') {
            out.type = JsonVal::kObj;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
            while (pos < s.size()) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (pos >= s.size() || s[pos] != ':') return false;
                ++pos;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.ov[std::move(k)] = std::move(v);
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == '}') { ++pos; return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == '[') {
            out.type = JsonVal::kArr;
            ++pos;
            skip_ws();
            if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
            while (pos < s.size()) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.av.push_back(std::move(v));
                skip_ws();
                if (pos >= s.size()) return false;
                if (s[pos] == ']') { ++pos; return true; }
                if (s[pos] != ',') return false;
                ++pos;
            }
            return false;
        }
        if (c == 't' && s.compare(pos, 4, "true") == 0) {
            out.type = JsonVal::kBool; out.bv = true; pos += 4; return true;
        }
        if (c == 'f' && s.compare(pos, 5, "false") == 0) {
            out.type = JsonVal::kBool; out.bv = false; pos += 5; return true;
        }
        if (c == 'n' && s.compare(pos, 4, "null") == 0) {
            out.type = JsonVal::kNull; pos += 4; return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = pos;
            if (s[pos] == '-') ++pos;
            if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
            while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            bool is_float = false;
            if (pos < s.size() && s[pos] == '.') {
                is_float = true; ++pos;
                if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
                is_float = true; ++pos;
                if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
                if (pos >= s.size() || !std::isdigit(static_cast<unsigned char>(s[pos]))) return false;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
            }
            std::string num = s.substr(start, pos - start);
            if (is_float) {
                out.type = JsonVal::kDouble;
                out.dv = std::strtod(num.c_str(), nullptr);
                out.iv = static_cast<int64_t>(out.dv);
            } else {
                out.type = JsonVal::kInt;
                out.iv = std::strtoll(num.c_str(), nullptr, 10);
                out.dv = static_cast<double>(out.iv);
            }
            return true;
        }
        return false;
    }
};

struct ManifestCanon {
    std::string cubin;
    std::string entry;
    unsigned block_threads = 512u;
    unsigned smem_bytes = 0u;
    int bits = 0;
    int k = 0;
    int n = 0;
    std::string mode;
    std::string dir;
    std::string l2_policy;
};

struct DirManifest {
    bool present = false;
    bool valid = false;
    time_t mtime = 0;
    off_t size = 0;
    std::unordered_map<std::string, ManifestCanon> by_key;
};

struct PairSpec {
    std::string up_fn;
    std::string up_sym;
    unsigned up_threads = 512u;
    std::string dn_fn;
    std::string dn_sym;
    unsigned dn_threads = 512u;
};

static inline bool file_readable_nonempty(const std::string& path) {
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) return false;
    if (!S_ISREG(st.st_mode) || st.st_size <= 0) return false;
    return access(path.c_str(), R_OK) == 0;
}

static inline std::string get_cubin_dir() {
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !*dir) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    return (dir && *dir) ? std::string(dir) : std::string();
}

static inline std::string get_l2_policy() {
    const char* pol = std::getenv("VLLM_MOE_W2_EXL3_L2_POLICY");
    return (pol && *pol) ? std::string(pol) : std::string("evict_first");
}

static inline std::string make_manifest_key(
    const std::string& mode, const std::string& dir, int bits, int k, int n, const std::string& l2_policy
) {
    return mode + "|" + dir + "|" + std::to_string(bits) + "|" + std::to_string(k)
         + "|" + std::to_string(n) + "|" + l2_policy;
}

std::mutex g_mu;
std::unordered_map<std::string, DirManifest> g_manifests;
std::unordered_map<std::string, CubinPair> g_pairs;
std::unordered_map<std::string, CubinPair> g_wide_pairs;
std::unordered_map<int, DevScratch> g_scratch;
std::unordered_map<int, WideSync> g_wide_sync;

static const DirManifest& load_dir_manifest_locked(const std::string& cubin_dir) {
    const std::string mpath = cubin_dir + "/manifest.json";
    struct stat st{};
    const bool exists = (stat(mpath.c_str(), &st) == 0 && S_ISREG(st.st_mode));
    auto it = g_manifests.find(cubin_dir);
    if (it != g_manifests.end()) {
        if (!exists && !it->second.present) return it->second;
        if (exists && it->second.present && it->second.mtime == st.st_mtime && it->second.size == st.st_size) {
            return it->second;
        }
    }

    DirManifest dm;
    dm.present = exists;
    if (!exists) {
        g_manifests[cubin_dir] = std::move(dm);
        return g_manifests[cubin_dir];
    }
    dm.mtime = st.st_mtime;
    dm.size = st.st_size;

    std::ifstream ifs(mpath);
    if (!ifs) {
        g_manifests[cubin_dir] = std::move(dm);
        return g_manifests[cubin_dir];
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string raw = oss.str();

    JsonParser parser{raw, 0};
    JsonVal root;
    if (!parser.parse_val(root) || root.type != JsonVal::kObj) {
        g_manifests[cubin_dir] = std::move(dm);
        return g_manifests[cubin_dir];
    }
    auto cit = root.ov.find("canons");
    if (cit == root.ov.end() || cit->second.type != JsonVal::kArr) {
        g_manifests[cubin_dir] = std::move(dm);
        return g_manifests[cubin_dir];
    }

    auto get_str = [](const JsonVal& obj, const char* key, std::string& dst) -> bool {
        auto f = obj.ov.find(key);
        if (f == obj.ov.end() || f->second.type != JsonVal::kStr) return false;
        dst = f->second.sv;
        return true;
    };
    auto get_int = [](const JsonVal& obj, const char* key, int& dst) -> bool {
        auto f = obj.ov.find(key);
        if (f == obj.ov.end() || f->second.type != JsonVal::kInt) return false;
        dst = static_cast<int>(f->second.iv);
        return true;
    };

    for (const auto& elem : cit->second.av) {
        if (elem.type != JsonVal::kObj) continue;
        ManifestCanon c;
        int bt = 0, sm = 0;
        if (!get_str(elem, "cubin", c.cubin)) continue;
        if (!get_str(elem, "entry", c.entry)) continue;
        if (!get_str(elem, "mode", c.mode)) continue;
        if (!get_int(elem, "bits", c.bits)) continue;
        if (!get_int(elem, "k", c.k)) continue;
        if (!get_int(elem, "n", c.n)) continue;
        get_str(elem, "dir", c.dir);
        if (!get_str(elem, "l2_policy", c.l2_policy) || c.l2_policy.empty()) {
            c.l2_policy = "evict_first";
        }
        if (get_int(elem, "block_threads", bt) && bt > 0) c.block_threads = static_cast<unsigned>(bt);
        if (get_int(elem, "smem_bytes", sm) && sm >= 0) c.smem_bytes = static_cast<unsigned>(sm);
        std::string key = make_manifest_key(c.mode, c.dir, c.bits, c.k, c.n, c.l2_policy);
        dm.by_key[std::move(key)] = std::move(c);
    }
    dm.valid = true;
    g_manifests[cubin_dir] = std::move(dm);
    return g_manifests[cubin_dir];
}

static bool resolve_pair_spec_locked(bool is_wide, int bits, int H, int I, PairSpec& out) {
    if (bits < 3 || bits > 6) return false;
    if (H <= 0 || I <= 0 || (H % 128) != 0 || (I % 128) != 0) return false;
    const std::string cubin_dir = get_cubin_dir();
    if (cubin_dir.empty()) return false;

    const std::string l2_policy = get_l2_policy();
    const DirManifest& dm = load_dir_manifest_locked(cubin_dir);
    if (dm.present) {
        if (!dm.valid) return false;
        const std::string mode = is_wide ? "moe-m8" : "moe-x4c";
        const std::string uk = make_manifest_key(mode, "up", bits, H, I, l2_policy);
        const std::string dk = make_manifest_key(mode, "dn", bits, I, H, l2_policy);
        auto uit = dm.by_key.find(uk);
        auto dit = dm.by_key.find(dk);
        if (uit != dm.by_key.end() && dit != dm.by_key.end()) {
            out.up_fn = cubin_dir + "/" + uit->second.cubin;
            out.up_sym = uit->second.entry;
            out.up_threads = uit->second.block_threads ? uit->second.block_threads : 512u;
            out.dn_fn = cubin_dir + "/" + dit->second.cubin;
            out.dn_sym = dit->second.entry;
            out.dn_threads = dit->second.block_threads
                ? dit->second.block_threads
                : (is_wide ? ((I <= 512) ? 256u : 512u) : 512u);
            return file_readable_nonempty(out.up_fn) && file_readable_nonempty(out.dn_fn);
        }
    }

    // Legacy GLM-5.3 filename fallback when manifest.json is absent or shape is legacy (e.g. I=2048).
    if (H != 6144 || (I != 256 && I != 512 && I != 2048)) return false;
    if (is_wide) {
        if (I == 256) {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_m8w_k6144_n256.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_m8g_k256_n6144.cubin";
        } else if (I == 512) {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_m8w_k6144_n512.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_m8g_k512_n6144.cubin";
        } else {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_m8w_k6144.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_m8g_n6144.cubin";
        }
        out.up_threads = 512u;
        out.dn_threads = (I <= 512) ? 256u : 512u;
    } else {
        const char* st = std::getenv("VLLM_MOE_W2_EXL3_X4C_STRUCT");
        const std::string tag = (st && std::string(st) == "x4cf") ? "m16x4cf" : "m16x4c";
        if (I == 256) {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_" + tag + "_k6144_n256.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_" + tag + "_k256_n6144.cubin";
        } else if (I == 512) {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_" + tag + "_k6144_n512.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_" + tag + "_k512_n6144.cubin";
        } else {
            out.up_fn = cubin_dir + "/uk" + std::to_string(bits) + "_" + tag + "_k6144.cubin";
            out.dn_fn = cubin_dir + "/dk" + std::to_string(bits) + "_" + tag + "_n6144.cubin";
        }
        out.up_threads = 512u;
        out.dn_threads = 512u;
    }
    out.up_sym = "exl3_wave_uk" + std::to_string(bits) + "cb2";
    out.dn_sym = "exl3_wave_dk" + std::to_string(bits) + "cb2";
    return file_readable_nonempty(out.up_fn) && file_readable_nonempty(out.dn_fn);
}

static CubinPair* load_pair_impl(
    std::unordered_map<std::string, CubinPair>& cache, bool is_wide, int dev, int bits, int H, int I
) {
    std::lock_guard<std::mutex> lk(g_mu);
    PairSpec spec;
    if (!resolve_pair_spec_locked(is_wide, bits, H, I, spec)) return nullptr;

    const std::string key = std::to_string(dev) + "|" + std::to_string(bits) + "|"
                          + std::to_string(H) + "|" + std::to_string(I) + "|"
                          + spec.up_fn + "|" + spec.up_sym + "|"
                          + spec.dn_fn + "|" + spec.dn_sym;
    auto it = cache.find(key);
    if (it != cache.end()) return it->second.ok ? &it->second : nullptr;

    CubinPair& p = cache[key];
    if (!drv().ok) return nullptr;
    if (drv().load(&p.m_up, spec.up_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.up, p.m_up, spec.up_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().load(&p.m_dn, spec.dn_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.dn, p.m_dn, spec.dn_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    p.up_threads = spec.up_threads;
    p.dn_threads = spec.dn_threads;
    p.ok = true;
    return &p;
}

CubinPair* get_pair(int dev, int bits, int H, int I) {
    return load_pair_impl(g_pairs, false, dev, bits, H, I);
}

CubinPair* get_wide_pair(int dev, int bits, int H, int I) {
    return load_pair_impl(g_wide_pairs, true, dev, bits, H, I);
}

WideSync* get_wide_sync(int dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_wide_sync.find(dev);
    if (it != g_wide_sync.end()) return it->second.ok ? &it->second : nullptr;

    WideSync& ws = g_wide_sync[dev];
    if (cudaStreamCreateWithFlags(&ws.aux, cudaStreamNonBlocking) != cudaSuccess) return nullptr;
    if (cudaEventCreateWithFlags(&ws.ev_fork_up, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    if (cudaEventCreateWithFlags(&ws.ev_join_up, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    if (cudaEventCreateWithFlags(&ws.ev_fork_dn, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    if (cudaEventCreateWithFlags(&ws.ev_join_dn, cudaEventDisableTiming) != cudaSuccess) return nullptr;
    ws.ok = true;
    return &ws;
}

DevScratch* get_scratch(int dev, int T) {
    std::lock_guard<std::mutex> lk(g_mu);
    DevScratch& sc = g_scratch[dev];
    if (sc.cap_T < T) {
        if (sc.tok_cnt) cudaFree(sc.tok_cnt);
        if (sc.tok_src) cudaFree(sc.tok_src);
        int cap = std::max(T, 4096);
        if (cudaMalloc(&sc.tok_cnt, (size_t)cap * sizeof(int)) != cudaSuccess) return nullptr;
        if (cudaMalloc(&sc.tok_src, (size_t)cap * MAX_K * sizeof(int)) != cudaSuccess) return nullptr;
        sc.cap_T = cap;
    }
    return &sc;
}

}  // namespace

extern "C" int exl3_x4c_layer_mixed_fast_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr, uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t up_tr_ptr, uintptr_t up_suh_ptr, uintptr_t up_svh_ptr,
    uintptr_t dn_tr_ptr, uintptr_t dn_suh_ptr, uintptr_t dn_svh_ptr,
    uintptr_t a_ptr, uintptr_t cu_ptr, uintptr_t di_ptr, uintptr_t cd_ptr,
    int T, int H, int I, int n_a, int n_b, int bits_a, int bits_b,
    int chunk, float act_limit, int y_is_zeroed, int max_k_per_tok
) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaStream_t stream = (cudaStream_t)stream_u64;
    const int n = n_a + n_b;
    if (n <= 0) {
        if (y_is_zeroed) cudaMemsetAsync((void*)out_ptr, 0, (size_t)T * H * sizeof(float), stream);
        return 0;
    }
    CubinPair* pair_a = (n_a > 0) ? get_pair(dev, bits_a, H, I) : nullptr;
    CubinPair* pair_b = (n_b > 0) ? get_pair(dev, bits_b, H, I) : nullptr;
    if ((n_a > 0 && !pair_a) || (n_b > 0 && !pair_b)) return -2;

    const int c = chunk > 0 ? chunk : n;
    const unsigned up_groups = (unsigned)(I / 128);
    const unsigned dn_groups = (unsigned)(H / 128);
    const size_t a_up_stride = (size_t)4 * (size_t)(H / 16) * 256;
    const size_t cu_up_stride = (size_t)64 * (size_t)I;
    const size_t di_dn_stride = (size_t)4 * (size_t)(I / 16) * 256;
    const size_t cd_dn_stride = (size_t)64 * (size_t)H;

    const half* x = (const half*)x_ptr;
    float* out = (float*)out_ptr;
    const int* rmap0 = (const int*)rmap_ptr;
    const half* rw0 = (const half*)rw_ptr;
    const uintptr_t* up_tr0 = (const uintptr_t*)up_tr_ptr;
    const uintptr_t* up_suh0 = (const uintptr_t*)up_suh_ptr;
    const uintptr_t* up_svh0 = (const uintptr_t*)up_svh_ptr;
    const uintptr_t* dn_tr0 = (const uintptr_t*)dn_tr_ptr;
    const uintptr_t* dn_suh0 = (const uintptr_t*)dn_suh_ptr;
    const uintptr_t* dn_svh0 = (const uintptr_t*)dn_svh_ptr;
    half* a_p = (half*)a_ptr;
    half* cu_p = (half*)cu_ptr;
    half* di_p = (half*)di_ptr;
    half* cd_p = (half*)cd_ptr;

    const bool use_det = (max_k_per_tok > 0 && max_k_per_tok <= MAX_K);
    DevScratch* sc = use_det ? get_scratch(dev, T) : nullptr;
    if (use_det && !sc) return -3;
    if (!use_det && y_is_zeroed) {
        cudaMemsetAsync(out, 0, (size_t)T * H * sizeof(float), stream);
    }

    const FastDiv fd_h_chunks = make_fast_div((uint32_t)(H / 128));
    const FastDiv fd_i_chunks = make_fast_div((uint32_t)(I / 128));

    for (int s0 = 0; s0 < n; s0 += c) {
        const int cnt = (n - s0) < c ? (n - s0) : c;
        const int c_a = (s0 < n_a) ? std::min(n_a - s0, cnt) : 0;
        const int c_b = cnt - c_a;
        const uintptr_t* u_tr = up_tr0 + 2 * (size_t)s0;
        const uintptr_t* d_tr = dn_tr0 + (size_t)s0;
        const int* rmap = rmap0 + (size_t)s0 * 64;
        const half* rw = rw0 + (size_t)s0 * 64;

        {
            const int64_t tasks = (int64_t)2 * cnt * 4 * 8 * (H / 128);
            if (vmm_compress_wb_enabled()) {
                x4c_stage_in_kernel_impl<true><<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                    x, rmap, up_suh0 + 2 * (size_t)s0, a_p, 2 * cnt, H, fd_h_chunks);
            } else {
                x4c_stage_in_kernel_impl<false><<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                    x, rmap, up_suh0 + 2 * (size_t)s0, a_p, 2 * cnt, H, fd_h_chunks);
            }
        }
        if (c_a > 0) {
            const uintptr_t* u_tr_a = u_tr;
            half* a_a = a_p;
            half* cu_a = cu_p;
            const int* rm_a = rmap;
            void* args[] = { (void*)&u_tr_a, (void*)&a_a, (void*)&cu_a, (void*)&rm_a };
            if (drv().launch(pair_a->up, (unsigned)(2 * c_a) * up_groups, 1, 1, pair_a->up_threads, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -4;
        }
        if (c_b > 0) {
            const uintptr_t* u_tr_b = u_tr + 2 * (size_t)c_a;
            half* a_b = a_p + 2 * (size_t)c_a * a_up_stride;
            half* cu_b = cu_p + 2 * (size_t)c_a * cu_up_stride;
            const int* rm_b = rmap + (size_t)c_a * 64;
            void* args[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
            if (drv().launch(pair_b->up, (unsigned)(2 * c_b) * up_groups, 1, 1, pair_b->up_threads, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -4;
        }
        {
            const int64_t tasks = (int64_t)cnt * 4 * 8 * (I / 128);
            x4c_act_fast_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                cu_p, di_p, up_svh0 + 2 * (size_t)s0, dn_suh0 + (size_t)s0, cnt, I, act_limit, fd_i_chunks);
        }
        if (c_a > 0) {
            const uintptr_t* d_tr_a = d_tr;
            half* di_a = di_p;
            half* cd_a = cd_p;
            const int* rm_a = rmap;
            void* args[] = { (void*)&d_tr_a, (void*)&di_a, (void*)&cd_a, (void*)&rm_a };
            if (drv().launch(pair_a->dn, (unsigned)c_a * dn_groups, 1, 1, pair_a->dn_threads, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -5;
        }
        if (c_b > 0) {
            const uintptr_t* d_tr_b = d_tr + (size_t)c_a;
            half* di_b = di_p + (size_t)c_a * di_dn_stride;
            half* cd_b = cd_p + (size_t)c_a * cd_dn_stride;
            const int* rm_b = rmap + (size_t)c_a * 64;
            void* args[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
            if (drv().launch(pair_b->dn, (unsigned)c_b * dn_groups, 1, 1, pair_b->dn_threads, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -5;
        }
        if (use_det) {
            cudaMemsetAsync(sc->tok_cnt, 0, (size_t)T * sizeof(int), stream);
            x4c_build_inv_map_kernel<<<(cnt * 64 + 255) / 256, 256, 0, stream>>>(
                rmap, cnt, sc->tok_cnt, sc->tok_src);
            const int64_t tasks = (int64_t)T * (H / 128);
            const bool overwrite = (y_is_zeroed != 0 && s0 == 0);
            x4c_out_det_gather_kernel<<<(int)((tasks + 7) / 8), 256, 0, stream>>>(
                cd_p, out, rw, dn_svh0 + (size_t)s0, sc->tok_cnt, sc->tok_src, T, H, overwrite, fd_h_chunks);
        } else {
            const int64_t tasks = (int64_t)cnt * 64 * (H / 128);
            x4c_out_atomic_kernel<<<(int)((tasks + 3) / 4), 128, 4 * 128 * sizeof(float), stream>>>(
                cd_p, out, rmap, rw, dn_svh0 + (size_t)s0, cnt, H, fd_h_chunks);
        }
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}

extern "C" void exl3_x4c_set_vmm_wb_c(int enabled) {
    g_vmm_wb_override.store(enabled > 0 ? 1 : (enabled == 0 ? 0 : -1), std::memory_order_relaxed);
}

extern "C" int exl3_x4c_layer_fast_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr, uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t up_tr_ptr, uintptr_t up_suh_ptr, uintptr_t up_svh_ptr,
    uintptr_t dn_tr_ptr, uintptr_t dn_suh_ptr, uintptr_t dn_svh_ptr,
    uintptr_t a_ptr, uintptr_t cu_ptr, uintptr_t di_ptr, uintptr_t cd_ptr,
    int T, int H, int I, int n, int bits, int chunk, float act_limit,
    int y_is_zeroed, int max_k_per_tok
) {
    return exl3_x4c_layer_mixed_fast_c(
        dev, stream_u64,
        x_ptr, out_ptr, rmap_ptr, rw_ptr,
        up_tr_ptr, up_suh_ptr, up_svh_ptr,
        dn_tr_ptr, dn_suh_ptr, dn_svh_ptr,
        a_ptr, cu_ptr, di_ptr, cd_ptr,
        T, H, I, n, 0, bits, bits, chunk, act_limit, y_is_zeroed, max_k_per_tok
    );
}

// Pure host availability queries (manifest.json + legacy fallback, zero GPU side effects).
extern "C" int exl3_wide_available_c(int dev, int bits, int H, int I) {
    (void)dev;
    std::lock_guard<std::mutex> lk(g_mu);
    PairSpec spec;
    return resolve_pair_spec_locked(true, bits, H, I, spec) ? 1 : 0;
}

extern "C" int exl3_x4c_available_c(int dev, int bits, int H, int I) {
    (void)dev;
    std::lock_guard<std::mutex> lk(g_mu);
    PairSpec spec;
    return resolve_pair_spec_locked(false, bits, H, I, spec) ? 1 : 0;
}

// Preload cubins & create per-device aux stream/events BEFORE CUDA Graph capture.
extern "C" int exl3_wide_mixed_init_c(int dev, int bits, int H, int I) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaFree(nullptr);
    if (!get_wide_pair(dev, bits, H, I)) return -2;
    if (!get_wide_sync(dev)) return -3;
    return 0;
}

// CUDA-Graph capture-safe WIDE decode for per-expert mixed K (e.g. K=3 + K=4).
extern "C" int exl3_wide_layer_mixed_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr,
    uintptr_t ids_ptr, uintptr_t wts_ptr,
    uintptr_t ptab_ptr, uintptr_t ebits_ptr,
    uintptr_t rmap_ptr, uintptr_t rw_ptr, uintptr_t stab_ptr, uintptr_t nlive_ptr,
    uintptr_t a_had_ptr, uintptr_t c_up_ptr, uintptr_t d_in_ptr, uintptr_t c_down_ptr,
    int T, int k, int E, int H, int I,
    int bits_a, int bits_b, int n_cap_a, int n_cap_b,
    int anchor_a, int anchor_b,
    int ids32, int wts16, int zero_output, int parallel_streams,
    float act_limit
) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaStream_t stream = (cudaStream_t)stream_u64;
    const int n_tot = n_cap_a + n_cap_b;
    if (n_tot <= 0) return -7;

    CubinPair* pair_a = (n_cap_a > 0) ? get_wide_pair(dev, bits_a, H, I) : nullptr;
    CubinPair* pair_b = (n_cap_b > 0) ? get_wide_pair(dev, bits_b, H, I) : nullptr;
    if ((n_cap_a > 0 && !pair_a) || (n_cap_b > 0 && !pair_b)) return -2;

    const bool use_par = (parallel_streams != 0 && n_cap_a > 0 && n_cap_b > 0);
    WideSync* ws = use_par ? get_wide_sync(dev) : nullptr;
    if (use_par && !ws) return -3;

    const half* x = (const half*)x_ptr;
    float* out = (float*)out_ptr;
    int* rmap = (int*)rmap_ptr;
    float* rw = (float*)rw_ptr;
    int64_t* stab = (int64_t*)stab_ptr;
    int* nlive = (int*)nlive_ptr;
    half* a_had = (half*)a_had_ptr;
    half* c_up = (half*)c_up_ptr;
    half* d_in = (half*)d_in_ptr;
    half* c_down = (half*)c_down_ptr;

    const size_t nc = (size_t)n_tot;
    const uintptr_t* up_tr = (const uintptr_t*)stab;
    const uintptr_t* up_suh = (const uintptr_t*)(stab + 2 * nc);
    const uintptr_t* up_svh = (const uintptr_t*)(stab + 4 * nc);
    const uintptr_t* dn_tr = (const uintptr_t*)(stab + 6 * nc);
    const uintptr_t* dn_suh = (const uintptr_t*)(stab + 7 * nc);
    const uintptr_t* dn_svh = (const uintptr_t*)(stab + 8 * nc);

    const FastDiv fd_k = make_fast_div((uint32_t)k);
    const FastDiv fd_h_chunks = make_fast_div((uint32_t)(H / 128));
    const FastDiv fd_i_chunks = make_fast_div((uint32_t)(I / 128));

    // Launch 0: build partitioned slot tables
    {
        const int W = (T + 31) >> 5;
        const size_t smem = ((size_t)E * W + 3 * (size_t)E + 2) * sizeof(uint32_t)
                          + (((size_t)E + 3) & ~size_t(3));
        wide_build_slots_mixed_kernel<<<1, 256, smem, stream>>>(
            (const void*)ids_ptr, (const void*)wts_ptr,
            (const int64_t*)ptab_ptr, (const uint8_t*)ebits_ptr,
            rmap, rw, stab, nlive,
            T, k, E, n_cap_a, n_cap_b, bits_b, ids32, wts16, anchor_a, anchor_b,
            fd_k
        );
    }

    // Launch 1: stage_in (+ zero out) over all n_tot slots
    {
        const int64_t tasks = (int64_t)2 * n_tot * 8 * (H / 128)
                            + (zero_output ? (int64_t)T * (H / 128) : 0);
        wide_stage_in_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
            x, rmap, up_suh, a_had, zero_output ? out : nullptr, 2 * n_tot, H, T,
            fd_h_chunks
        );
    }

    // Launch 2a / 2b: up canons (Region A = bits_a, Region B = bits_b)
    {
        const unsigned up_groups = (unsigned)(I / 32);
        const uintptr_t* u_tr_a = up_tr;
        const half* a_a = a_had;
        half* cu_a = c_up;
        const int* rm_a = rmap;

        const uintptr_t* u_tr_b = up_tr + 2 * (size_t)n_cap_a;
        const half* a_b = a_had + (size_t)(2 * n_cap_a) * 8 * H;
        half* cu_b = c_up + (size_t)(2 * n_cap_a) * 8 * I;
        const int* rm_b = rmap + (size_t)n_cap_a * 8;

        if (use_par) {
            cudaEventRecord(ws->ev_fork_up, stream);
            cudaStreamWaitEvent(ws->aux, ws->ev_fork_up, 0);
            void* args_a[] = { (void*)&u_tr_a, (void*)&a_a, (void*)&cu_a, (void*)&rm_a };
            if (drv().launch(pair_a->up, (unsigned)(2 * n_cap_a) * up_groups, 1, 1, pair_a->up_threads, 1, 1, 0,
                             (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -4;
            void* args_b[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
            if (drv().launch(pair_b->up, (unsigned)(2 * n_cap_b) * up_groups, 1, 1, pair_b->up_threads, 1, 1, 0,
                             (CUstream)ws->aux, args_b, nullptr) != CUDA_SUCCESS) return -4;
            cudaEventRecord(ws->ev_join_up, ws->aux);
            cudaStreamWaitEvent(stream, ws->ev_join_up, 0);
        } else {
            if (n_cap_a > 0) {
                void* args_a[] = { (void*)&u_tr_a, (void*)&a_a, (void*)&cu_a, (void*)&rm_a };
                if (drv().launch(pair_a->up, (unsigned)(2 * n_cap_a) * up_groups, 1, 1, pair_a->up_threads, 1, 1, 0,
                                 (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -4;
            }
            if (n_cap_b > 0) {
                void* args_b[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
                if (drv().launch(pair_b->up, (unsigned)(2 * n_cap_b) * up_groups, 1, 1, pair_b->up_threads, 1, 1, 0,
                                 (CUstream)stream, args_b, nullptr) != CUDA_SUCCESS) return -4;
            }
        }
    }

    // Launch 3: act over all n_tot slots
    {
        const int64_t tasks = (int64_t)n_tot * 8 * (I / 128);
        wide_act_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
            c_up, d_in, rmap, up_svh, dn_suh, n_tot, I, act_limit,
            fd_i_chunks
        );
    }

    // Launch 4a / 4b: down canons (Region A = bits_a, Region B = bits_b)
    {
        const unsigned dn_groups = (unsigned)(H / 32);
        const unsigned dn_fallback = (I <= 512) ? 256u : 512u;
        const unsigned dn_block_a = (pair_a && pair_a->dn_threads) ? pair_a->dn_threads : dn_fallback;
        const unsigned dn_block_b = (pair_b && pair_b->dn_threads) ? pair_b->dn_threads : dn_fallback;

        const uintptr_t* d_tr_a = dn_tr;
        const half* di_a = d_in;
        half* cd_a = c_down;
        const int* rm_a = rmap;

        const uintptr_t* d_tr_b = dn_tr + (size_t)n_cap_a;
        const half* di_b = d_in + (size_t)n_cap_a * 8 * I;
        half* cd_b = c_down + (size_t)n_cap_a * 8 * H;
        const int* rm_b = rmap + (size_t)n_cap_a * 8;

        if (use_par) {
            cudaEventRecord(ws->ev_fork_dn, stream);
            cudaStreamWaitEvent(ws->aux, ws->ev_fork_dn, 0);
            void* args_a[] = { (void*)&d_tr_a, (void*)&di_a, (void*)&cd_a, (void*)&rm_a };
            if (drv().launch(pair_a->dn, (unsigned)n_cap_a * dn_groups, 1, 1, dn_block_a, 1, 1, 0,
                             (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -5;
            void* args_b[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
            if (drv().launch(pair_b->dn, (unsigned)n_cap_b * dn_groups, 1, 1, dn_block_b, 1, 1, 0,
                             (CUstream)ws->aux, args_b, nullptr) != CUDA_SUCCESS) return -5;
            cudaEventRecord(ws->ev_join_dn, ws->aux);
            cudaStreamWaitEvent(stream, ws->ev_join_dn, 0);
        } else {
            if (n_cap_a > 0) {
                void* args_a[] = { (void*)&d_tr_a, (void*)&di_a, (void*)&cd_a, (void*)&rm_a };
                if (drv().launch(pair_a->dn, (unsigned)n_cap_a * dn_groups, 1, 1, dn_block_a, 1, 1, 0,
                                 (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -5;
            }
            if (n_cap_b > 0) {
                void* args_b[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
                if (drv().launch(pair_b->dn, (unsigned)n_cap_b * dn_groups, 1, 1, dn_block_b, 1, 1, 0,
                                 (CUstream)stream, args_b, nullptr) != CUDA_SUCCESS) return -5;
            }
        }
    }

    // Launch 5: out scatter over all n_tot slots
    {
        const int64_t tasks = (int64_t)n_tot * 8 * (H / 128);
        wide_out_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 4 * 128 * sizeof(float), stream>>>(
            c_down, out, rmap, rw, dn_svh, n_tot, H,
            fd_h_chunks
        );
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}
