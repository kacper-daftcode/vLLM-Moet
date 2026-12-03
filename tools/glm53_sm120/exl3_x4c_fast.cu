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

// Launch 1: stage_in with streaming stores (.cs)
__global__ __launch_bounds__(128)
void x4c_stage_in_cs_kernel(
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
        x4c_store_pairs_cs(a16x4 + ((size_t)slot * 4 + slab) * slices * 256, c128, r8, s0, s1);
    }
}

__device__ __forceinline__ half2 silu_h2(const half2& x) {
    half2 one = __float2half2_rn(1.0f);
    half2 e = h2exp(__hneg2(x));
    half2 r = h2rcp(__hadd2(one, e));
    return __hmul2(x, r);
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

// Launch 5a: deterministic token-major gather (T2.2: ZERO atomicAdd, sorted bitwise deterministic!)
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

struct X4cPair {
    CUmodule m_up = nullptr, m_dn = nullptr;
    CUfunction up = nullptr, dn = nullptr;
    bool ok = false;
};

struct DevScratch {
    int* tok_cnt = nullptr;
    int* tok_src = nullptr;
    int cap_T = 0;
};

std::mutex g_mu;
std::unordered_map<uint64_t, X4cPair> g_pairs;
std::unordered_map<int, DevScratch> g_scratch;

X4cPair* get_pair(int dev, int bits, int H, int I) {
    uint64_t key = ((uint64_t)dev << 48) | ((uint64_t)bits << 32) | ((uint64_t)H << 16) | (uint64_t)I;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_pairs.find(key);
    if (it != g_pairs.end()) return it->second.ok ? &it->second : nullptr;

    X4cPair& p = g_pairs[key];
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

extern "C" int exl3_x4c_layer_fast_c(
    int dev, uintptr_t stream_u64,
    uintptr_t x_ptr, uintptr_t out_ptr, uintptr_t rmap_ptr, uintptr_t rw_ptr,
    uintptr_t up_tr_ptr, uintptr_t up_suh_ptr, uintptr_t up_svh_ptr,
    uintptr_t dn_tr_ptr, uintptr_t dn_suh_ptr, uintptr_t dn_svh_ptr,
    uintptr_t a_ptr, uintptr_t cu_ptr, uintptr_t di_ptr, uintptr_t cd_ptr,
    int T, int H, int I, int n, int bits, int chunk, float act_limit,
    int y_is_zeroed, int max_k_per_tok
) {
    if (cudaSetDevice(dev) != cudaSuccess) return -1;
    cudaStream_t stream = (cudaStream_t)stream_u64;
    if (n <= 0) {
        if (y_is_zeroed) cudaMemsetAsync((void*)out_ptr, 0, (size_t)T * H * sizeof(float), stream);
        return 0;
    }
    X4cPair* pair = get_pair(dev, bits, H, I);
    if (!pair) return -2;

    const int c = chunk > 0 ? chunk : n;
    const unsigned up_groups = (unsigned)(I / 128);
    const unsigned dn_groups = (unsigned)(H / 128);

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
        const uintptr_t* u_tr = up_tr0 + 2 * (size_t)s0;
        const uintptr_t* d_tr = dn_tr0 + s0;
        const int* rmap = rmap0 + (size_t)s0 * 64;
        const half* rw = rw0 + (size_t)s0 * 64;
        {
            const int64_t tasks = (int64_t)2 * cnt * 4 * 8 * (H / 128);
            x4c_stage_in_cs_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                x, rmap, up_suh0 + 2 * (size_t)s0, a_p, 2 * cnt, H);
        }
        {
            void* args[] = { (void*)&u_tr, (void*)&a_p, (void*)&cu_p, (void*)&rmap };
            if (drv().launch(pair->up, (unsigned)(2 * cnt) * up_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -4;
        }
        {
            const int64_t tasks = (int64_t)cnt * 4 * 8 * (I / 128);
            x4c_act_fast_kernel<<<(int)((tasks + 3) / 4), 128, 0, stream>>>(
                cu_p, di_p, up_svh0 + 2 * (size_t)s0, dn_suh0 + s0, cnt, I, act_limit);
        }
        {
            void* args[] = { (void*)&d_tr, (void*)&di_p, (void*)&cd_p, (void*)&rmap };
            if (drv().launch(pair->dn, (unsigned)cnt * dn_groups, 1, 1, 512, 1, 1, 0,
                             (CUstream)stream, args, nullptr) != CUDA_SUCCESS) return -5;
        }
        if (use_det) {
            cudaMemsetAsync(sc->tok_cnt, 0, (size_t)T * sizeof(int), stream);
            x4c_build_inv_map_kernel<<<(cnt * 64 + 255) / 256, 256, 0, stream>>>(
                rmap, cnt, sc->tok_cnt, sc->tok_src);
            const int64_t tasks = (int64_t)T * (H / 128);
            const bool overwrite = (y_is_zeroed != 0 && s0 == 0);
            x4c_out_det_gather_kernel<<<(int)((tasks + 7) / 8), 256, 0, stream>>>(
                cd_p, out, rw, dn_svh0 + s0, sc->tok_cnt, sc->tok_src, T, H, overwrite);
        } else {
            const int64_t tasks = (int64_t)cnt * 64 * (H / 128);
            x4c_out_atomic_kernel<<<(int)((tasks + 3) / 4), 128, 4 * 128 * sizeof(float), stream>>>(
                cd_p, out, rmap, rw, dn_svh0 + s0, cnt, H);
        }
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}
