#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>
#include <string>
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

__device__ __forceinline__ void shuffle_had_f4x32(float& h0, float& h1, float& h2, float& h3, const int lane_id) {
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        uint32_t i0 = __float_as_uint(h0), i1 = __float_as_uint(h1);
        uint32_t i2 = __float_as_uint(h2), i3 = __float_as_uint(h3);
        uint64_t h01 = (uint64_t)i0 | (((uint64_t)i1) << 32);
        uint64_t h23 = (uint64_t)i2 | (((uint64_t)i3) << 32);
        uint64_t ph01 = __shfl_xor_sync(0xffffffff, h01, i);
        uint64_t ph23 = __shfl_xor_sync(0xffffffff, h23, i);
        float ph0 = __uint_as_float((uint32_t)(ph01 & 0xffffffff));
        float ph1 = __uint_as_float((uint32_t)(ph01 >> 32));
        float ph2 = __uint_as_float((uint32_t)(ph23 & 0xffffffff));
        float ph3 = __uint_as_float((uint32_t)(ph23 >> 32));
        int32_t sfm = -static_cast<int32_t>(lane_id & i) >> 31;
        i0 ^= sfm & 0x80000000; i1 ^= sfm & 0x80000000;
        i2 ^= sfm & 0x80000000; i3 ^= sfm & 0x80000000;
        h0 = __uint_as_float(i0) + ph0; h1 = __uint_as_float(i1) + ph1;
        h2 = __uint_as_float(i2) + ph2; h3 = __uint_as_float(i3) + ph3;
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
    const int n_slots, const int size_k
) {
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_k / 128;
    const int slices = size_k / 16;
    const int total = n_slots * 4 * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;
    for (int task = blockIdx.x * (blockDim.x / 32) + wid; task < total; task += warps_grid) {
        const int slot = task / (4 * 8 * chunks);
        int rem = task % (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem %= 8 * chunks;
        const int r8 = rem / chunks;
        const int c128 = rem % chunks;
        const int off = c128 * 128;
        const int e = slot >> 1;
        const int tok_lo = row_map[e * 64 + slab * 16 + r8];
        const int tok_hi = row_map[e * 64 + slab * 16 + r8 + 8];
        const half* suh = (const half*)suh_ptrs[slot];
        half4 sc = ((const half4*)(suh + off))[lane];
        if (tok_lo >= 0) {
            half4 v = ((const half4*)(xs + (size_t)tok_lo * size_k + off))[lane];
            v.x = __hmul2(v.x, sc.x);
            v.y = __hmul2(v.y, sc.y);
            ((half4*)s0)[lane] = had128_h4(v, lane, 0.088388347648f);
        } else {
            ((uint32_t*)s0)[lane] = 0u;
            ((uint32_t*)s0)[lane + 32] = 0u;
        }
        if (tok_hi >= 0) {
            half4 v = ((const half4*)(xs + (size_t)tok_hi * size_k + off))[lane];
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
            x4c_store_pairs_wb(dst, c128, r8, s0, s1);
        } else {
            x4c_store_pairs_cs(dst, c128, r8, s0, s1);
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
    const int n, const int size_i, const float act_limit
) {
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_i / 128;
    const int slices = size_i / 16;
    const int total = n * 4 * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int t = threadIdx.x & 31;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;
    for (int task = blockIdx.x * (blockDim.x / 32) + wid; task < total; task += warps_grid) {
        const int e = task / (4 * 8 * chunks);
        int rem = task % (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem %= 8 * chunks;
        const int r8 = rem / chunks;
        const int c128 = rem % chunks;
        const int off = c128 * 128;
        const size_t rw = (size_t)size_i;
        const half4 sc_g = ((const half4*)(((const half*)up_svh[2 * e]) + off))[t];
        const half4 sc_u = ((const half4*)(((const half*)up_svh[2 * e + 1]) + off))[t];
        const half4 sc_d = ((const half4*)(((const half*)dn_suh[e]) + off))[t];
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int m = slab * 16 + r8 + 8 * hh;
            half4 vu = ((const half4*)(c_up + ((size_t)(2 * e + 1) * 64 + m) * rw + off))[t];
            vu = had128_h4(vu, t, 0.088388347648f);
            vu.x = __hmul2(vu.x, sc_u.x);
            vu.y = __hmul2(vu.y, sc_u.y);

            half4 vg = ((const half4*)(c_up + ((size_t)(2 * e) * 64 + m) * rw + off))[t];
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
        x4c_store_pairs_wb(di16x4 + ((size_t)e * 4 + slab) * slices * 256, c128, r8, s0, s1);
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
    const bool overwrite_zeroed
) {
    const int chunks = size_h / 128;
    const int wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    const int task = blockIdx.x * 8 + wid;
    if (task >= T * chunks) return;
    const int tok = task / chunks;
    const int off = (task % chunks) * 128;
    const int cnt = tok_cnt[tok];

    float4* op = (float4*)(out + (size_t)tok * size_h + off) + t;
    if (cnt == 0) {
        if (overwrite_zeroed) *op = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    int idxs[MAX_K];
    const int n_use = cnt < MAX_K ? cnt : MAX_K;
    for (int k = 0; k < n_use; ++k) idxs[k] = tok_src[tok * MAX_K + k];
    for (int i = 1; i < n_use; ++i) {
        int key = idxs[i], j = i - 1;
        while (j >= 0 && idxs[j] > key) { idxs[j + 1] = idxs[j]; --j; }
        idxs[j + 1] = key;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < n_use; ++k) {
        const int idx = idxs[k];
        const int e = idx >> 6;
        const half* in_p = c_down + (size_t)idx * size_h + off;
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
    const int n, const int size_h
) {
    extern __shared__ float temp_shared[];
    const int chunks = size_h / 128;
    const int total = n * 64 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int t = threadIdx.x & 31;
    float* sh = temp_shared + wid * 128;
    for (int task = blockIdx.x * (blockDim.x / 32) + wid; task < total; task += warps_grid) {
        const int e = task / (64 * chunks);
        const int rem = task % (64 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int tok = row_map[e * 64 + row];
        if (tok < 0) continue;
        const half* in_p = c_down + ((size_t)e * 64 + row) * size_h + off;
        const half* svh = ((const half*)dn_svh[e]) + off;
        const float r_scale = 0.088388347648f * __half2float(row_w[e * 64 + row]);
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
        float* op = out + (size_t)tok * size_h + off;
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
__global__ __launch_bounds__(256)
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
    const int anchor_a, const int anchor_b
) {
    extern __shared__ uint32_t wide_sm[];
    const int W = (T + 31) >> 5;
    uint32_t* mask = wide_sm;
    int* nsl = (int*)(mask + (size_t)E * W);
    int* base_a = nsl + E;
    int* base_b = base_a + (E + 1);
    uint8_t* eb_sm = (uint8_t*)(base_b + (E + 1));

    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int N = T * k;
    const size_t nc = (size_t)(n_cap_a + n_cap_b);

    auto id_of = [&](int i) -> int64_t {
        return ids32 ? (int64_t)((const int*)ids_v)[i] : ((const int64_t*)ids_v)[i];
    };
    auto w_of = [&](int i) -> float {
        return wts16 ? __half2float(((const half*)wts_v)[i]) : ((const float*)wts_v)[i];
    };

    for (int e = tid; e < E; e += nt) eb_sm[e] = expert_bits[e];
    for (int i = tid; i < E * W; i += nt) mask[i] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += nt) {
        const int64_t e = id_of(i);
        if (e < 0 || e >= E || w_of(i) == 0.0f) continue;
        const int t = i / k;
        atomicOr(&mask[(int)e * W + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        int c = 0;
        for (int w = 0; w < W; ++w) c += __popc(mask[e * W + w]);
        nsl[e] = (c + 7) >> 3;
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt) {
        int ba = 0, bb = 0;
        for (int j = 0; j < e; ++j) {
            if ((int)eb_sm[j] == bits_b) bb += nsl[j];
            else ba += nsl[j];
        }
        base_a[e] = ba;
        base_b[e] = bb;
        if (e == E - 1) {
            const bool is_b = ((int)eb_sm[e] == bits_b);
            base_a[E] = ba + (is_b ? 0 : nsl[e]);
            base_b[E] = bb + (is_b ? nsl[e] : 0);
        }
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

    // Live slots in their respective region
    for (int e = tid; e < E; e += nt) {
        const int ns = nsl[e];
        if (ns == 0) continue;
        const bool is_b = ((int)eb_sm[e] == bits_b);
        const int s0 = is_b ? (n_cap_a + base_b[e]) : base_a[e];
        const int s_lim = is_b ? (n_cap_a + n_cap_b) : n_cap_a;
        int64_t p[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[(size_t)r * E + e];
        for (int j = 0; j < ns; ++j) {
            const int s = s0 + j;
            if (s >= s_lim) break;
            stab[2 * (size_t)s] = p[0];
            stab[2 * (size_t)s + 1] = p[1];
            stab[2 * nc + 2 * (size_t)s] = p[2];
            stab[2 * nc + 2 * (size_t)s + 1] = p[3];
            stab[4 * nc + 2 * (size_t)s] = p[4];
            stab[4 * nc + 2 * (size_t)s + 1] = p[5];
            stab[6 * nc + s] = p[6];
            stab[7 * nc + s] = p[7];
            stab[8 * nc + s] = p[8];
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
    {
        int64_t p[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[(size_t)r * E + anchor_a];
        for (int s = n_live_a + tid; s < n_cap_a; s += nt) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                row_map[s * 8 + r] = -1;
                row_w[s * 8 + r] = 0.0f;
            }
            stab[2 * (size_t)s] = p[0];
            stab[2 * (size_t)s + 1] = p[1];
            stab[2 * nc + 2 * (size_t)s] = p[2];
            stab[2 * nc + 2 * (size_t)s + 1] = p[3];
            stab[4 * nc + 2 * (size_t)s] = p[4];
            stab[4 * nc + 2 * (size_t)s + 1] = p[5];
            stab[6 * nc + s] = p[6];
            stab[7 * nc + s] = p[7];
            stab[8 * nc + s] = p[8];
        }
    }

    // Empty slots in Region B: K=bits_b anchor pointers, rows -1
    {
        int64_t p[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[(size_t)r * E + anchor_b];
        for (int s = n_cap_a + n_live_b + tid; s < n_cap_a + n_cap_b; s += nt) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                row_map[s * 8 + r] = -1;
                row_w[s * 8 + r] = 0.0f;
            }
            stab[2 * (size_t)s] = p[0];
            stab[2 * (size_t)s + 1] = p[1];
            stab[2 * nc + 2 * (size_t)s] = p[2];
            stab[2 * nc + 2 * (size_t)s + 1] = p[3];
            stab[4 * nc + 2 * (size_t)s] = p[4];
            stab[4 * nc + 2 * (size_t)s + 1] = p[5];
            stab[6 * nc + s] = p[6];
            stab[7 * nc + s] = p[7];
            stab[8 * nc + s] = p[8];
        }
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
    const int n_up_slots, const int size_k, const int n_tok
) {
    const int chunks = size_k / 128;
    const int total_in = n_up_slots * 8 * chunks;
    const int total = total_in + (out_zero ? n_tok * chunks : 0);
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int lane = threadIdx.x & 31;
    int task = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    for (; task < total; task += warps_grid) {
        if (task >= total_in) {
            float4* dst = (float4*)(out_zero + (size_t)(task - total_in) * 128);
            dst[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        const int slot = task / (8 * chunks);
        const int e = slot >> 1;
        if (row_map[e * 8] < 0) continue;
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int tok = row_map[e * 8 + row];
        half* dst = a_had + ((size_t)slot * 8 + row) * size_k + off;
        if (tok < 0) {
            ((uint64_t*)dst)[lane] = 0ull;
            continue;
        }
        half4 v = ((const half4*)(xs + (size_t)tok * size_k + off))[lane];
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
    const int n, const int size_i, const float act_limit
) {
    const int chunks = size_i / 128;
    const int total = n * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int t = threadIdx.x & 31;
    int task = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    for (; task < total; task += warps_grid) {
        const int e = task / (8 * chunks);
        if (row_map[e * 8] < 0) continue;
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const size_t rw = (size_t)size_i;
        half4 vu = ((const half4*)(c_up + ((size_t)(2 * e + 1) * 8 + row) * rw + off))[t];
        vu = had128_h4(vu, t, 0.088388347648f);
        half4 sc_u = ((const half4*)(((const half*)up_svh[2 * e + 1]) + off))[t];
        vu.x = __hmul2(vu.x, sc_u.x);
        vu.y = __hmul2(vu.y, sc_u.y);

        half4 vg = ((const half4*)(c_up + ((size_t)(2 * e) * 8 + row) * rw + off))[t];
        vg = had128_h4(vg, t, 0.088388347648f);
        half4 sc_g = ((const half4*)(((const half*)up_svh[2 * e]) + off))[t];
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
    const int n, const int size_h
) {
    extern __shared__ float temp_shared[];
    const int chunks = size_h / 128;
    const int total = n * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x >> 5;
    const int t = threadIdx.x & 31;
    float* sh = temp_shared + wid * 128;
    int task = blockIdx.x * (blockDim.x / 32) + wid;
    for (; task < total; task += warps_grid) {
        const int e = task / (8 * chunks);
        if (row_map[e * 8] < 0) continue;
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int tok = row_map[e * 8 + row];
        if (tok < 0) continue;
        const int off = (rem % chunks) * 128;
        const half* in_p = c_down + ((size_t)e * 8 + row) * size_h + off;
        const half* svh = ((const half*)dn_svh[e]) + off;
        const float r_scale = 0.088388347648f * row_w[e * 8 + row];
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
        float* op = out + (size_t)tok * size_h + off;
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

std::mutex g_mu;
std::unordered_map<uint64_t, CubinPair> g_pairs;
std::unordered_map<uint64_t, CubinPair> g_wide_pairs;
std::unordered_map<int, DevScratch> g_scratch;
std::unordered_map<int, WideSync> g_wide_sync;

CubinPair* get_pair(int dev, int bits, int H, int I) {
    uint64_t key = ((uint64_t)dev << 48) | ((uint64_t)bits << 32) | ((uint64_t)H << 16) | (uint64_t)I;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_pairs.find(key);
    if (it != g_pairs.end()) return it->second.ok ? &it->second : nullptr;

    CubinPair& p = g_pairs[key];
    if (!drv().ok) return nullptr;
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !*dir) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !*dir) return nullptr;
    const char* st = std::getenv("VLLM_MOE_W2_EXL3_X4C_STRUCT");
    std::string tag = (st && std::string(st) == "x4cf") ? "m16x4cf" : "m16x4c";
    std::string up_fn, dn_fn;
    if (H == 6144 && I == 512) {
        up_fn = std::string(dir) + "/uk" + std::to_string(bits) + "_" + tag + "_k6144_n512.cubin";
        dn_fn = std::string(dir) + "/dk" + std::to_string(bits) + "_" + tag + "_k512_n6144.cubin";
    } else if (H == 6144 && I == 2048) {
        up_fn = std::string(dir) + "/uk" + std::to_string(bits) + "_" + tag + "_k6144.cubin";
        dn_fn = std::string(dir) + "/dk" + std::to_string(bits) + "_" + tag + "_n6144.cubin";
    } else {
        return nullptr;
    }
    std::string up_sym = "exl3_wave_uk" + std::to_string(bits) + "cb2";
    std::string dn_sym = "exl3_wave_dk" + std::to_string(bits) + "cb2";
    if (drv().load(&p.m_up, up_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.up, p.m_up, up_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().load(&p.m_dn, dn_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.dn, p.m_dn, dn_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    p.ok = true;
    return &p;
}

CubinPair* get_wide_pair(int dev, int bits, int H, int I) {
    uint64_t key = ((uint64_t)dev << 48) | ((uint64_t)bits << 32) | ((uint64_t)H << 16) | (uint64_t)I;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_wide_pairs.find(key);
    if (it != g_wide_pairs.end()) return it->second.ok ? &it->second : nullptr;

    CubinPair& p = g_wide_pairs[key];
    if (!drv().ok) return nullptr;
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !*dir) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !*dir) return nullptr;
    std::string up_fn, dn_fn;
    if (H == 6144 && I == 512) {
        up_fn = std::string(dir) + "/uk" + std::to_string(bits) + "_m8w_k6144_n512.cubin";
        dn_fn = std::string(dir) + "/dk" + std::to_string(bits) + "_m8g_k512_n6144.cubin";
    } else if (H == 6144 && I == 2048) {
        up_fn = std::string(dir) + "/uk" + std::to_string(bits) + "_m8w_k6144.cubin";
        dn_fn = std::string(dir) + "/dk" + std::to_string(bits) + "_m8g_n6144.cubin";
    } else {
        return nullptr;
    }
    std::string up_sym = "exl3_wave_uk" + std::to_string(bits) + "cb2";
    std::string dn_sym = "exl3_wave_dk" + std::to_string(bits) + "cb2";
    if (drv().load(&p.m_up, up_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.up, p.m_up, up_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().load(&p.m_dn, dn_fn.c_str()) != CUDA_SUCCESS) return nullptr;
    if (drv().getfn(&p.dn, p.m_dn, dn_sym.c_str()) != CUDA_SUCCESS) return nullptr;
    p.ok = true;
    return &p;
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
                    x, rmap, up_suh0 + 2 * (size_t)s0, a_p, 2 * cnt, H);
            } else {
                x4c_stage_in_kernel_impl<false><<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                    x, rmap, up_suh0 + 2 * (size_t)s0, a_p, 2 * cnt, H);
            }
        }
        if (c_a > 0) {
            const uintptr_t* u_tr_a = u_tr;
            half* a_a = a_p;
            half* cu_a = cu_p;
            const int* rm_a = rmap;
            void* args[] = { (void*)&u_tr_a, (void*)&a_a, (void*)&cu_a, (void*)&rm_a };
            if (drv().launch(pair_a->up, (unsigned)(2 * c_a) * up_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -4;
        }
        if (c_b > 0) {
            const uintptr_t* u_tr_b = u_tr + 2 * (size_t)c_a;
            half* a_b = a_p + 2 * (size_t)c_a * a_up_stride;
            half* cu_b = cu_p + 2 * (size_t)c_a * cu_up_stride;
            const int* rm_b = rmap + (size_t)c_a * 64;
            void* args[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
            if (drv().launch(pair_b->up, (unsigned)(2 * c_b) * up_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -4;
        }
        {
            const int64_t tasks = (int64_t)cnt * 4 * 8 * (I / 128);
            x4c_act_fast_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                cu_p, di_p, up_svh0 + 2 * (size_t)s0, dn_suh0 + (size_t)s0, cnt, I, act_limit);
        }
        if (c_a > 0) {
            const uintptr_t* d_tr_a = d_tr;
            half* di_a = di_p;
            half* cd_a = cd_p;
            const int* rm_a = rmap;
            void* args[] = { (void*)&d_tr_a, (void*)&di_a, (void*)&cd_a, (void*)&rm_a };
            if (drv().launch(pair_a->dn, (unsigned)c_a * dn_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -5;
        }
        if (c_b > 0) {
            const uintptr_t* d_tr_b = d_tr + (size_t)c_a;
            half* di_b = di_p + (size_t)c_a * di_dn_stride;
            half* cd_b = cd_p + (size_t)c_a * cd_dn_stride;
            const int* rm_b = rmap + (size_t)c_a * 64;
            void* args[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
            if (drv().launch(pair_b->dn, (unsigned)c_b * dn_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -5;
        }
        if (use_det) {
            cudaMemsetAsync(sc->tok_cnt, 0, (size_t)T * sizeof(int), stream);
            x4c_build_inv_map_kernel<<<(cnt * 64 + 255) / 256, 256, 0, stream>>>(
                rmap, cnt, sc->tok_cnt, sc->tok_src);
            const int64_t tasks = (int64_t)T * (H / 128);
            const bool overwrite = (y_is_zeroed != 0 && s0 == 0);
            x4c_out_det_gather_kernel<<<(int)((tasks + 7) / 8), 256, 0, stream>>>(
                cd_p, out, rw, dn_svh0 + (size_t)s0, sc->tok_cnt, sc->tok_src, T, H, overwrite);
        } else {
            const int64_t tasks = (int64_t)cnt * 64 * (H / 128);
            x4c_out_atomic_kernel<<<(int)((tasks + 3) / 4), 128, 4 * 128 * sizeof(float), stream>>>(
                cd_p, out, rmap, rw, dn_svh0 + (size_t)s0, cnt, H);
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

    // Launch 0: build partitioned slot tables
    {
        const int W = (T + 31) >> 5;
        const size_t smem = ((size_t)E * W + 3 * (size_t)E + 2) * sizeof(uint32_t)
                          + (((size_t)E + 3) & ~size_t(3));
        wide_build_slots_mixed_kernel<<<1, 256, smem, stream>>>(
            (const void*)ids_ptr, (const void*)wts_ptr,
            (const int64_t*)ptab_ptr, (const uint8_t*)ebits_ptr,
            rmap, rw, stab, nlive,
            T, k, E, n_cap_a, n_cap_b, bits_b, ids32, wts16, anchor_a, anchor_b
        );
    }

    // Launch 1: stage_in (+ zero out) over all n_tot slots
    {
        const int64_t tasks = (int64_t)2 * n_tot * 8 * (H / 128)
                            + (zero_output ? (int64_t)T * (H / 128) : 0);
        wide_stage_in_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
            x, rmap, up_suh, a_had, zero_output ? out : nullptr, 2 * n_tot, H, T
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
            if (drv().launch(pair_a->up, (unsigned)(2 * n_cap_a) * up_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -4;
            void* args_b[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
            if (drv().launch(pair_b->up, (unsigned)(2 * n_cap_b) * up_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)ws->aux, args_b, nullptr) != CUDA_SUCCESS) return -4;
            cudaEventRecord(ws->ev_join_up, ws->aux);
            cudaStreamWaitEvent(stream, ws->ev_join_up, 0);
        } else {
            if (n_cap_a > 0) {
                void* args_a[] = { (void*)&u_tr_a, (void*)&a_a, (void*)&cu_a, (void*)&rm_a };
                if (drv().launch(pair_a->up, (unsigned)(2 * n_cap_a) * up_groups, 1, 1, 512, 1, 1, 0,
                                 (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -4;
            }
            if (n_cap_b > 0) {
                void* args_b[] = { (void*)&u_tr_b, (void*)&a_b, (void*)&cu_b, (void*)&rm_b };
                if (drv().launch(pair_b->up, (unsigned)(2 * n_cap_b) * up_groups, 1, 1, 512, 1, 1, 0,
                                 (CUstream)stream, args_b, nullptr) != CUDA_SUCCESS) return -4;
            }
        }
    }

    // Launch 3: act over all n_tot slots
    {
        const int64_t tasks = (int64_t)n_tot * 8 * (I / 128);
        wide_act_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
            c_up, d_in, rmap, up_svh, dn_suh, n_tot, I, act_limit
        );
    }

    // Launch 4a / 4b: down canons (Region A = bits_a, Region B = bits_b)
    {
        const unsigned dn_groups = (unsigned)(H / 32);
        const unsigned dn_block = (I == 512) ? 256u : 512u;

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
            if (drv().launch(pair_a->dn, (unsigned)n_cap_a * dn_groups, 1, 1, dn_block, 1, 1, 0,
                             (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -5;
            void* args_b[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
            if (drv().launch(pair_b->dn, (unsigned)n_cap_b * dn_groups, 1, 1, dn_block, 1, 1, 0,
                             (CUstream)ws->aux, args_b, nullptr) != CUDA_SUCCESS) return -5;
            cudaEventRecord(ws->ev_join_dn, ws->aux);
            cudaStreamWaitEvent(stream, ws->ev_join_dn, 0);
        } else {
            if (n_cap_a > 0) {
                void* args_a[] = { (void*)&d_tr_a, (void*)&di_a, (void*)&cd_a, (void*)&rm_a };
                if (drv().launch(pair_a->dn, (unsigned)n_cap_a * dn_groups, 1, 1, dn_block, 1, 1, 0,
                                 (CUstream)stream, args_a, nullptr) != CUDA_SUCCESS) return -5;
            }
            if (n_cap_b > 0) {
                void* args_b[] = { (void*)&d_tr_b, (void*)&di_b, (void*)&cd_b, (void*)&rm_b };
                if (drv().launch(pair_b->dn, (unsigned)n_cap_b * dn_groups, 1, 1, dn_block, 1, 1, 0,
                                 (CUstream)stream, args_b, nullptr) != CUDA_SUCCESS) return -5;
            }
        }
    }

    // Launch 5: out scatter over all n_tot slots
    {
        const int64_t tasks = (int64_t)n_tot * 8 * (H / 128);
        wide_out_mixed_kernel<<<(int)((tasks + 3) / 4), 128, 4 * 128 * sizeof(float), stream>>>(
            c_down, out, rmap, rw, dn_svh, n_tot, H
        );
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}
