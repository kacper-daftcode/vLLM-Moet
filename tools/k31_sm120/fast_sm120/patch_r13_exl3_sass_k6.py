#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent R13 Patcher: Native C++ Driver-API Dispatch of 8 SM120 Direct-SASS EXL3 K=6 Cubins.

Layers cleanly on `vllm-moet-sm120:k31-hybrid-r12` while keeping ALL `r12` `--check` anchors intact:
  1. Installs the 8 CUBIT_VERIFY=1 SM120 cubins + `SHA256SUMS` to:
       `/opt/vllm-moet/k31_fast_sm120/cubins_k31_exl3_k6/`
  2. Patches `/opt/vllm-moet/k31_fast_sm120/k31_exl3_linear_sm120.cu`:
       - Dynamic `dlopen("libcuda.so.1")` loader (`cuModuleLoadData`, `cuModuleGetFunction`,
         `cuLaunchKernel`, `cuCtxGetCurrent`, `cuCtxGetDevice`, `cuDeviceGetAttribute`):
         ZERO link-time dependency on `libcuda.so`, compiles cleanly CPU-only (`sm_120`).
       - Env gate `VLLM_MOET_K31_EXL3_SASS_K6`:
           * `"0"` (default): 100% stock CUDA `k_exl3_gemv<6>`.
           * `"1"` / `"all"`: all 8 verified K3.1 `(M, K, k_splits)` cubins when
             `tile_u16 == 96 && 1 <= T <= 8`.
           * `"large"`: only shapes with `M*K >= 4096*7168` (`kda_in_proj_qkvgfab 6144x7168 s=8`).
       - Per-device / per-context lock-free cubin function cache populated eagerly OUTSIDE
         CUDA graph capture via `exl3_sass_k6_warmup(cubin_dir)`.
       - Inside `exl3_gemv_sm120`: replaces ONLY `k_exl3_gemv<6>` with `cuLaunchKernel` when
         `sass_fn` is already cached for `(device, ctx)` and `partials.numel() >= cubin_splits * 8 * M`,
         passing `partial_t_stride = 8` to `k_exl3_reduce_had128` so `exl3_linear`, `exl3_addmm`,
         and `exl3_scatter` ALL work identically for every `T in 1..8`!
  3. Patches `/opt/vllm-moet/k31_fast_sm120/k31_exl3_linear_sm120.py`:
       - Verifies `SHA256SUMS` of all 8 cubins prior to `exl3_sass_k6_warmup(cubin_dir)`.
       - Calls `warmup_exl3_sass_k6(device)` eagerly OUTSIDE CUDA graph capture
         (during `install_exl3_weights` and `_scratch(device)`).
       - Sizes `partials` for `16 * max(T, 8) * M` so `partials.numel() >= cubin_splits * 8 * M`.
  4. Recompiles `k31_exl3_linear_sm120.so` CPU-only (`TORCH_CUDA_ARCH_LIST=12.0`), verifies
     `cuobjdump --dump-resource-usage` (`STACK:0 LOCAL:0` across ALL kernels), and verifies
     ZERO link-time `libcuda.so` dependency via `readelf -d`.

Usage:
  python3 patch_r13_exl3_sass_k6.py --check
  python3 patch_r13_exl3_sass_k6.py [--fast-dir /opt/vllm-moet/k31_fast_sm120] [--max-jobs 4] [--no-build]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r13 exl3-sass-k6"

DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_CUBIN_CANDIDATES = (
    Path(__file__).resolve().parent / "cubins_k31_exl3_k6",
    Path("/opt/vllm-moet/r12_stage/exl3_k6_sass/cubins_k31_exl3_k6"),
    Path("/opt/moet/diagnostics/r12_levers/l2_dual_numa_and_gpu_fusions/cubins_k31_exl3_k6"),
)

EXPECTED_CUBINS = (
    "k31_exl3_k6_m8_m6144_k7168_s8.cubin",
    "k31_exl3_k6_m8_m7168_k1536_s4.cubin",
    "k31_exl3_k6_m8_m1536_k7168_s16.cubin",
    "k31_exl3_k6_m8_m7168_k768_s4.cubin",
    "k31_exl3_k6_m8_m512_k7168_s16.cubin",
    "k31_exl3_k6_m8_m896_k3584_s16.cubin",
    "k31_exl3_k6_m8_m2304_k1536_s8.cubin",
    "k31_exl3_k6_m8_m4096_k1536_s6.cubin",
)


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found "
                f"(and patched snippet not already present)."
            )
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def verify_cubin_dir_sha256(cubin_dir: Path) -> dict[str, str]:
    sums_path = cubin_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS in {cubin_dir}")
    expected: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        st = ln.strip()
        if not st:
            continue
        h, fname = st.split(None, 1)
        expected[fname.strip()] = h.strip().lower()
    if set(expected.keys()) != set(EXPECTED_CUBINS):
        raise ValueError(
            f"SHA256SUMS file set mismatch in {cubin_dir}: got {sorted(expected.keys())}"
        )
    for fname in EXPECTED_CUBINS:
        fp = cubin_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing cubin: {fp}")
        got = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
        if got != expected[fname]:
            raise ValueError(
                f"SHA256 mismatch for {fp}: got {got}, expected {expected[fname]}"
            )
    return expected


def sync_cubins(src_dir: Path, dst_dir: Path, check: bool) -> bool:
    verify_cubin_dir_sha256(src_dir)
    changed = False
    files_to_sync = [src_dir / "SHA256SUMS"] + [src_dir / fn for fn in EXPECTED_CUBINS]
    # Also copy matching .sass disassembly files if present (tiny, helpful for diagnostics)
    for fn in EXPECTED_CUBINS:
        sp = src_dir / fn.replace(".cubin", ".sass")
        if sp.is_file():
            files_to_sync.append(sp)

    for fp in files_to_sync:
        dst = dst_dir / fp.name
        same = dst.is_file() and dst.read_bytes() == fp.read_bytes()
        if not same:
            changed = True
            if not check:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, dst)
    if not check or not changed:
        verify_cubin_dir_sha256(dst_dir)
    tag = "OK-SYNCED" if not changed else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst_dir} (8 cubins + SHA256SUMS verified)", flush=True)
    return changed


# =============================================================================
# Edits for k31_exl3_linear_sm120.cu
# =============================================================================
def edits_k31_exl3_cu() -> list[tuple[str, str, str]]:
    # 1. Headers for dynamic libcuda.so.1 driver API loader
    old_inc = """#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>"""

    new_inc = f"""#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
// {MARKER}: dynamic dlopen("libcuda.so.1") driver-API loader (0 link-time libcuda dependency)
#include <cuda.h>
#include <dlfcn.h>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>"""

    # 2. Parameterize partial_t_stride in k_exl3_reduce_had128 (T for CUDA k_exl3_gemv, 8 for SASS cubins!)
    old_red_sig = """template <int MODE>
__global__ void __launch_bounds__(128)
k_exl3_reduce_had128(
    const float* __restrict__ partials,  // [k_splits, T, M]
    const uint16_t* __restrict__ svh,    // [M] fp16
    __nv_bfloat16* __restrict__ out,     // [T, out_cols]
    int T, int M, int orig_m, int k_splits,
    int64_t out_stride, int col_offset) {"""

    new_red_sig = f"""template <int MODE>
__global__ void __launch_bounds__(128)
k_exl3_reduce_had128(
    const float* __restrict__ partials,  // [k_splits, partial_t_stride, M]
    const uint16_t* __restrict__ svh,    // [M] fp16
    __nv_bfloat16* __restrict__ out,     // [T, out_cols]
    int T, int M, int orig_m, int k_splits,
    int64_t out_stride, int col_offset,
    int partial_t_stride) {{  // {MARKER}: T for CUDA gemv, 8 for SASS cubins"""

    old_red_stride = """    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    const size_t stride = (size_t)T * M;"""

    new_red_stride = f"""    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    const size_t stride = (size_t)partial_t_stride * M;  // {MARKER}"""

    # 3. Dynamic libcuda.so.1 loader + per-(device, context) SASS K=6 cache inside namespace k31_exl3
    old_ns_end = """}  // namespace k31_exl3

// ---- PyBind11 entry points -------------------------------------------------------------------------------------"""

    new_ns_end = f"""// ================================================================================================================
// {MARKER}: Native C++ Driver-API Dispatch for 8 Verified SM120 Direct-SASS EXL3 K=6 Cubins
//   - Zero link-time libcuda.so dependency (lazy dlopen("libcuda.so.1"))
//   - CUDA-graph capture-safe: cuModuleLoadData ONLY inside exl3_sass_k6_warmup (never on hot path!)
//   - Per-(device, CUcontext) lock-free lookup table + SM == 120 guard
//   - Env gate VLLM_MOET_K31_EXL3_SASS_K6: "0" (default, off) | "1"/"all" (8 shapes) | "large" (M*K >= 4096*7168)
// ================================================================================================================
struct SassK6ShapeDesc {{
    int M;
    int K;
    int k_splits;
    const char* name;
    const char* kernel_name;
    bool is_large;
}};

constexpr int kNumSassK6Shapes = 8;
constexpr SassK6ShapeDesc kSassK6Shapes[kNumSassK6Shapes] = {{
    {{6144, 7168,  8, "kda_in_proj_qkvgfab", "k31_exl3_k6_m8_m6144_k7168_s8",  true}},
    {{7168, 1536,  4, "o_proj",              "k31_exl3_k6_m8_m7168_k1536_s4",  false}},
    {{1536, 7168, 16, "shared_gate_up",      "k31_exl3_k6_m8_m1536_k7168_s16", false}},
    {{7168,  768,  4, "shared_down",         "k31_exl3_k6_m8_m7168_k768_s4",   false}},
    {{ 512, 7168, 16, "routed_down",         "k31_exl3_k6_m8_m512_k7168_s16",  false}},
    {{ 896, 3584, 16, "routed_up",           "k31_exl3_k6_m8_m896_k3584_s16",  false}},
    {{2304, 1536,  8, "mla_q_b_proj",        "k31_exl3_k6_m8_m2304_k1536_s8",  false}},
    {{4096, 1536,  6, "dsa_indexer_wq",      "k31_exl3_k6_m8_m4096_k1536_s6",  false}},
}};

using fn_cuModuleLoadData     = CUresult (*)(CUmodule*, const void*);
using fn_cuModuleGetFunction  = CUresult (*)(CUfunction*, CUmodule, const char*);
using fn_cuLaunchKernel       = CUresult (*)(CUfunction, unsigned, unsigned, unsigned,
                                             unsigned, unsigned, unsigned, unsigned,
                                             CUstream, void**, void**);
using fn_cuCtxGetCurrent      = CUresult (*)(CUcontext*);
using fn_cuCtxGetDevice       = CUresult (*)(CUdevice*);
using fn_cuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);

struct SassK6DrvApi {{
    fn_cuModuleLoadData     module_load_data     = nullptr;
    fn_cuModuleGetFunction  module_get_function  = nullptr;
    fn_cuLaunchKernel       launch_kernel        = nullptr;
    fn_cuCtxGetCurrent      ctx_get_current      = nullptr;
    fn_cuCtxGetDevice       ctx_get_device       = nullptr;
    fn_cuDeviceGetAttribute device_get_attribute = nullptr;
    bool ok = false;

    SassK6DrvApi() {{
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return;
        module_load_data     = reinterpret_cast<fn_cuModuleLoadData>(dlsym(h, "cuModuleLoadData"));
        module_get_function  = reinterpret_cast<fn_cuModuleGetFunction>(dlsym(h, "cuModuleGetFunction"));
        launch_kernel        = reinterpret_cast<fn_cuLaunchKernel>(dlsym(h, "cuLaunchKernel"));
        ctx_get_current      = reinterpret_cast<fn_cuCtxGetCurrent>(dlsym(h, "cuCtxGetCurrent"));
        ctx_get_device       = reinterpret_cast<fn_cuCtxGetDevice>(dlsym(h, "cuCtxGetDevice"));
        device_get_attribute = reinterpret_cast<fn_cuDeviceGetAttribute>(dlsym(h, "cuDeviceGetAttribute"));
        ok = (module_load_data && module_get_function && launch_kernel &&
              ctx_get_current && ctx_get_device && device_get_attribute);
    }}
}};

static const SassK6DrvApi& sass_drv() {{
    static const SassK6DrvApi api;
    return api;
}}

static int parse_sass_k6_mode_str(const char* raw) {{
    if (!raw || !*raw) return 0;
    std::string s;
    for (const char* p = raw; *p; ++p) {{
        if (!std::isspace(static_cast<unsigned char>(*p))) {{
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
        }}
    }}
    if (s == "1" || s == "all" || s == "on" || s == "true") return 1;
    if (s == "large") return 2;
    return 0;
}}

static const char* sass_k6_mode_name(int m) {{
    if (m == 1) return "all";
    if (m == 2) return "large";
    return "0";
}}

static std::atomic<int> g_sass_k6_mode{{-1}};
static std::atomic<uint64_t> g_sass_k6_launches{{0}};

static inline int sass_k6_get_mode() {{
    int m = g_sass_k6_mode.load(std::memory_order_relaxed);
    if (m < 0) {{
        m = parse_sass_k6_mode_str(std::getenv("VLLM_MOET_K31_EXL3_SASS_K6"));
        g_sass_k6_mode.store(m, std::memory_order_relaxed);
    }}
    return m;
}}

static inline int sass_k6_set_mode_impl(const std::string& mode_str) {{
    int m = parse_sass_k6_mode_str(mode_str.c_str());
    g_sass_k6_mode.store(m, std::memory_order_release);
    return m;
}}

static inline int find_sass_k6_shape(int M, int K, int mode) {{
    if (mode <= 0) return -1;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {{
        if (kSassK6Shapes[i].M == M && kSassK6Shapes[i].K == K) {{
            if (mode == 2 && !kSassK6Shapes[i].is_large) return -1;
            return i;
        }}
    }}
    return -1;
}}

constexpr int kMaxSassK6Ctxs = 32;

struct SassK6CtxSlot {{
    std::atomic<CUcontext> ctx{{nullptr}};
    std::atomic<int> device{{-1}};
    std::atomic<bool> is_sm120{{false}};
    CUmodule mods[kNumSassK6Shapes] = {{}};
    std::atomic<CUfunction> funcs[kNumSassK6Shapes];

    SassK6CtxSlot() {{
        for (int i = 0; i < kNumSassK6Shapes; ++i) {{
            funcs[i].store(nullptr, std::memory_order_relaxed);
        }}
    }}
}};

static std::mutex g_sass_k6_mu;
static SassK6CtxSlot g_sass_k6_ctxs[kMaxSassK6Ctxs];
static std::atomic<int> g_sass_k6_num_ctxs{{0}};

static inline CUfunction find_cached_sass_k6_fn(int dev, CUcontext ctx, int shape_idx) {{
    const int n = g_sass_k6_num_ctxs.load(std::memory_order_acquire);
    for (int c = 0; c < n; ++c) {{
        if (g_sass_k6_ctxs[c].ctx.load(std::memory_order_relaxed) == ctx &&
            g_sass_k6_ctxs[c].device.load(std::memory_order_relaxed) == dev) {{
            if (!g_sass_k6_ctxs[c].is_sm120.load(std::memory_order_relaxed)) return nullptr;
            return g_sass_k6_ctxs[c].funcs[shape_idx].load(std::memory_order_acquire);
        }}
    }}
    return nullptr;
}}

static bool read_cubin_file(const std::string& path, std::vector<char>& out) {{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    return static_cast<bool>(ifs.read(out.data(), sz));
}}

}}  // namespace k31_exl3

// ---- PyBind11 entry points -------------------------------------------------------------------------------------"""

    # 4. Warmup, mode setter, info query, and capture-safe dispatch inside exl3_gemv_sm120
    old_gemv_body = """    const int k_splits = pick_k_splits(M, K, T);
    const int per = (Kt16 + k_splits - 1) / k_splits;
    dim3 grid(MB, k_splits);

    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(bfrag.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* pp = partials.data_ptr<float>();

    if (l2_evict_first) {
        if (tile_u16 == 96)      launch_gemv_kb<6, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        else if (tile_u16 == 80) launch_gemv_kb<5, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        else                     launch_gemv_kb<4, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
    } else {
        if (tile_u16 == 96)      launch_gemv_kb<6, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        else if (tile_u16 == 80) launch_gemv_kb<5, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        else                     launch_gemv_kb<4, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
    }

    if (k_splits > 1) {
        const int r_warps = T * MB;
        if (mode == 0) {
            k_exl3_reduce_had128<0><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset);
        } else {
            k_exl3_reduce_had128<1><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset);
        }
    }"""

    new_gemv_body = f"""    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
    const uint32_t* bp = reinterpret_cast<const uint32_t*>(bfrag.data_ptr());
    const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    float* pp = partials.data_ptr<float>();

    int k_splits = 0;
    int partial_t_stride = T;
    bool used_sass = false;

    // {MARKER}: capture-safe SM120 direct-SASS K=6 dispatch (NEVER calls cuModuleLoadData here!)
    const int sass_mode = sass_k6_get_mode();
    if (sass_mode > 0 && tile_u16 == 96 && T <= 8 &&
        trellis.size(0) == (M >> 4) && trellis.size(1) == Kt16) {{
        const int s_idx = find_sass_k6_shape(M, K, sass_mode);
        if (s_idx >= 0) {{
            const int cubin_splits = kSassK6Shapes[s_idx].k_splits;
            const int64_t need_partials = (int64_t)cubin_splits * 8 * M;
            const int64_t need_bfrag = (int64_t)Kt16 * 128;
            if (partials.numel() >= need_partials &&
                bfrag.numel() >= need_bfrag &&
                ((reinterpret_cast<uintptr_t>(tp) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(bp) & 7u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(pp) & 15u) == 0u)) {{
                const auto& drv = sass_drv();
                CUcontext cur_ctx = nullptr;
                int dev_idx = x.device().index();
                if (dev_idx < 0) cudaGetDevice(&dev_idx);
                if (drv.ok && dev_idx >= 0 &&
                    drv.ctx_get_current(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr) {{
                    CUfunction sass_fn = find_cached_sass_k6_fn(dev_idx, cur_ctx, s_idx);
                    if (sass_fn != nullptr) {{
                        uint64_t arg_tr = reinterpret_cast<uint64_t>(tp);
                        uint64_t arg_bf = reinterpret_cast<uint64_t>(bp);
                        uint64_t arg_pp = reinterpret_cast<uint64_t>(pp);
                        void* params[3] = {{ &arg_tr, &arg_bf, &arg_pp }};
                        CUresult rc = drv.launch_kernel(
                            sass_fn,
                            static_cast<unsigned>(MB),
                            static_cast<unsigned>(cubin_splits),
                            1u,
                            256u, 1u, 1u,
                            0u,
                            reinterpret_cast<CUstream>(stream),
                            params,
                            nullptr);
                        if (rc == CUDA_SUCCESS) {{
                            k_splits = cubin_splits;
                            partial_t_stride = 8;
                            used_sass = true;
                            g_sass_k6_launches.fetch_add(1, std::memory_order_relaxed);
                        }}
                    }}
                }}
            }}
        }}
    }}

    if (!used_sass) {{
        k_splits = pick_k_splits(M, K, T);
        const int per = (Kt16 + k_splits - 1) / k_splits;
        dim3 grid(MB, k_splits);
        if (l2_evict_first) {{
            if (tile_u16 == 96)      launch_gemv_kb<6, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else if (tile_u16 == 80) launch_gemv_kb<5, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else                     launch_gemv_kb<4, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        }} else {{
            if (tile_u16 == 96)      launch_gemv_kb<6, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else if (tile_u16 == 80) launch_gemv_kb<5, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
            else                     launch_gemv_kb<4, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);
        }}
    }}

    if (k_splits > 1) {{
        const int r_warps = T * MB;
        if (mode == 0) {{
            k_exl3_reduce_had128<0><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset, partial_t_stride);
        }} else {{
            k_exl3_reduce_had128<1><<<(r_warps + 3) / 4, 128, 0, stream>>>(
                pp, svp, op, T, M, (int)orig_m, k_splits, out.stride(0), (int)col_offset, partial_t_stride);
        }}
    }}"""

    # 5. Pybind11 helper functions + bindings
    old_pybind = """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,"""

    new_pybind = f"""// {MARKER}: eager pre-capture warmup & diagnostics
int exl3_sass_k6_warmup(const std::string& cubin_dir) {{
    using namespace k31_exl3;
    const int mode = sass_k6_get_mode();
    if (mode <= 0 || cubin_dir.empty()) return 0;

    const auto& drv = sass_drv();
    if (!drv.ok) return 0;

    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;

    cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cur_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {{
        return 0;  // Strictly forbid cuModuleLoadData during CUDA graph capture!
    }}

    CUcontext ctx = nullptr;
    if (drv.ctx_get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) {{
        if (cudaFree(nullptr) != cudaSuccess) return 0;
        if (drv.ctx_get_current(&ctx) != CUDA_SUCCESS || ctx == nullptr) return 0;
    }}

    CUdevice cu_dev = 0;
    if (drv.ctx_get_device(&cu_dev) != CUDA_SUCCESS) return 0;
    int cc_major = 0, cc_minor = 0;
    if (drv.device_get_attribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev) != CUDA_SUCCESS ||
        drv.device_get_attribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev) != CUDA_SUCCESS) {{
        return 0;
    }}
    const bool is_sm120 = (cc_major == 12 && cc_minor == 0);

    std::lock_guard<std::mutex> lk(g_sass_k6_mu);
    int n = g_sass_k6_num_ctxs.load(std::memory_order_relaxed);
    int slot_idx = -1;
    for (int c = 0; c < n; ++c) {{
        if (g_sass_k6_ctxs[c].ctx.load(std::memory_order_relaxed) == ctx &&
            g_sass_k6_ctxs[c].device.load(std::memory_order_relaxed) == dev) {{
            slot_idx = c;
            break;
        }}
    }}
    if (slot_idx < 0) {{
        if (n >= kMaxSassK6Ctxs) return 0;
        slot_idx = n;
        g_sass_k6_ctxs[slot_idx].device.store(dev, std::memory_order_relaxed);
        g_sass_k6_ctxs[slot_idx].ctx.store(ctx, std::memory_order_relaxed);
        g_sass_k6_ctxs[slot_idx].is_sm120.store(is_sm120, std::memory_order_relaxed);
        g_sass_k6_num_ctxs.store(n + 1, std::memory_order_release);
    }} else {{
        g_sass_k6_ctxs[slot_idx].is_sm120.store(is_sm120, std::memory_order_relaxed);
    }}

    if (!is_sm120) return 0;

    SassK6CtxSlot& slot = g_sass_k6_ctxs[slot_idx];
    int loaded = 0;
    std::vector<char> buf;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {{
        if (mode == 2 && !kSassK6Shapes[i].is_large) continue;
        if (slot.funcs[i].load(std::memory_order_relaxed) != nullptr) {{
            ++loaded;
            continue;
        }}
        const std::string path = cubin_dir + "/" + kSassK6Shapes[i].kernel_name + ".cubin";
        if (!read_cubin_file(path, buf)) continue;
        CUmodule mod = nullptr;
        CUfunction fn = nullptr;
        if (drv.module_load_data(&mod, buf.data()) != CUDA_SUCCESS) continue;
        if (drv.module_get_function(&fn, mod, kSassK6Shapes[i].kernel_name) != CUDA_SUCCESS) continue;
        slot.mods[i] = mod;
        slot.funcs[i].store(fn, std::memory_order_release);
        ++loaded;
    }}
    return loaded;
}}

int exl3_sass_k6_set_mode(const std::string& mode_str) {{
    return k31_exl3::sass_k6_set_mode_impl(mode_str);
}}

py::dict exl3_sass_k6_info() {{
    using namespace k31_exl3;
    py::dict d;
    const int mode = sass_k6_get_mode();
    d["mode"] = mode;
    d["mode_str"] = std::string(sass_k6_mode_name(mode));
    d["launches"] = g_sass_k6_launches.load(std::memory_order_relaxed);
    const int n = g_sass_k6_num_ctxs.load(std::memory_order_acquire);
    d["tracked_contexts"] = n;
    py::list shapes;
    for (int i = 0; i < kNumSassK6Shapes; ++i) {{
        py::dict s;
        s["name"] = std::string(kSassK6Shapes[i].name);
        s["M"] = kSassK6Shapes[i].M;
        s["K"] = kSassK6Shapes[i].K;
        s["k_splits"] = kSassK6Shapes[i].k_splits;
        s["kernel_name"] = std::string(kSassK6Shapes[i].kernel_name);
        s["is_large"] = kSassK6Shapes[i].is_large;
        shapes.append(s);
    }}
    d["shapes"] = shapes;
    return d;
}}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{
    m.def("exl3_sass_k6_warmup", &exl3_sass_k6_warmup, py::arg("cubin_dir"));
    m.def("exl3_sass_k6_set_mode", &exl3_sass_k6_set_mode, py::arg("mode"));
    m.def("exl3_sass_k6_info", &exl3_sass_k6_info);
    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,"""

    return [
        ("add dynamic libcuda driver API headers", old_inc, new_inc),
        ("add partial_t_stride param to k_exl3_reduce_had128", old_red_sig, new_red_sig),
        ("use partial_t_stride in k_exl3_reduce_had128", old_red_stride, new_red_stride),
        ("add dynamic libcuda loader and per-ctx SASS K=6 cache", old_ns_end, new_ns_end),
        ("wire capture-safe SM120 SASS K=6 dispatch in exl3_gemv_sm120", old_gemv_body, new_gemv_body),
        ("expose exl3_sass_k6_warmup/set_mode/info in pybind11", old_pybind, new_pybind),
    ]


# =============================================================================
# Edits for k31_exl3_linear_sm120.py
# =============================================================================
def edits_k31_exl3_py() -> list[tuple[str, str, str]]:
    old_imports = """from collections import Counter
import functools
import importlib.util
import json
import os
from pathlib import Path"""

    new_imports = f"""from collections import Counter
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path"""

    old_env = """# [vllm-moet] k31 r10 L2+KDA
EXL3_L2_EVICT_FIRST = os.environ.get("VLLM_MOET_K31_EXL3_L2_EF", "1") == "1\""""

    new_env = f"""# [vllm-moet] k31 r10 L2+KDA
EXL3_L2_EVICT_FIRST = os.environ.get("VLLM_MOET_K31_EXL3_L2_EF", "1") == "1"
# {MARKER}: opt-in SM120 direct-SASS K=6 cubins ("0" default | "1"/"all" | "large")
EXL3_SASS_K6_MODE = os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6", "0").strip().lower()
EXL3_SASS_K6_CUBIN_DIR = Path(
    os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6_DIR", str(_HERE / "cubins_k31_exl3_k6"))
)
_SASS_K6_VERIFIED_DIRS: set[str] = set()
_SASS_K6_WARMED_DEVS: set[tuple[int, str, str]] = set()"""

    old_partials = """    def get_bfrag_partials(self, K: int, M: int, T: int):
        need_b = (K >> 4) * 128
        if self.bfrag.numel() < need_b:
            self.bfrag = torch.empty((need_b,), dtype=torch.int32, device=self.device)
        need_p = 16 * T * M
        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials"""

    new_partials = f"""    def get_bfrag_partials(self, K: int, M: int, T: int):
        need_b = (K >> 4) * 128
        if self.bfrag.numel() < need_b:
            self.bfrag = torch.empty((need_b,), dtype=torch.int32, device=self.device)
        # {MARKER}: ensure partials capacity >= cubin_splits * 8 * M for all T <= 8 SASS cubins
        need_p = 16 * max(T, 8) * M
        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials"""

    old_scratch_fn = """def _scratch(device: torch.device) -> _DevScratch:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SCRATCH.get(idx)
    if s is None:
        s = _SCRATCH[idx] = _DevScratch(torch.device(f"cuda:{idx}"))
    return s"""

    new_scratch_fn = f"""def verify_exl3_sass_k6_cubins(cubin_dir: Path | str | None = None) -> dict[str, str]:
    \"\"\"Verify SHA256SUMS of all 8 SM120 direct-SASS EXL3 K=6 cubins (100% CPU-safe).\"\"\"
    cdir = Path(cubin_dir) if cubin_dir is not None else EXL3_SASS_K6_CUBIN_DIR
    sums_path = cdir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing EXL3 SASS K=6 SHA256SUMS: {{sums_path}}")
    verified: dict[str, str] = {{}}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        st = ln.strip()
        if not st:
            continue
        expected_h, fname = st.split(None, 1)
        fname = fname.strip()
        fp = cdir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing EXL3 SASS K=6 cubin: {{fp}}")
        got_h = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
        if got_h != expected_h.strip().lower():
            raise ValueError(f"EXL3 SASS K=6 SHA256 mismatch for {{fp}}: {{got_h}} != {{expected_h}}")
        verified[fname] = got_h
    if len(verified) != 8:
        raise ValueError(f"Expected 8 EXL3 SASS K=6 cubins in {{cdir}}, found {{len(verified)}}")
    return verified


def warmup_exl3_sass_k6(
    device: torch.device | None = None,
    cubin_dir: Path | str | None = None,
    mode: str | None = None,
) -> int:
    \"\"\"Eagerly verify SHA256SUMS and preload enabled SM120 SASS K=6 cubins OUTSIDE CUDA graph capture.\"\"\"
    # {MARKER}
    mode_str = (
        mode if mode is not None else os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6", EXL3_SASS_K6_MODE)
    ).strip().lower()
    ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
    if not hasattr(ext, "exl3_sass_k6_warmup"):
        return 0
    if mode_str in ("", "0", "off", "false", "none"):
        ext.exl3_sass_k6_set_mode("0")
        return 0
    if not torch.cuda.is_available():
        return 0
    if torch.cuda.is_current_stream_capturing():
        return 0  # Strictly never call cuModuleLoadData during CUDA graph capture!

    cdir = Path(cubin_dir) if cubin_dir is not None else EXL3_SASS_K6_CUBIN_DIR
    cdir_key = str(cdir.resolve()) if cdir.exists() else str(cdir)
    if cdir_key not in _SASS_K6_VERIFIED_DIRS:
        verify_exl3_sass_k6_cubins(cdir)
        _SASS_K6_VERIFIED_DIRS.add(cdir_key)

    dev_idx = (
        device.index
        if (device is not None and device.index is not None)
        else torch.cuda.current_device()
    )
    ext.exl3_sass_k6_set_mode(mode_str)
    cache_key = (int(dev_idx), cdir_key, mode_str)
    with torch.cuda.device(dev_idx):
        loaded = int(ext.exl3_sass_k6_warmup(str(cdir)))
    if cache_key not in _SASS_K6_WARMED_DEVS:
        _SASS_K6_WARMED_DEVS.add(cache_key)
        if dev_idx == 0:
            print(
                f"[k31-exl3-r13] SM120 direct-SASS K=6 warmup on cuda:{{dev_idx}}: "
                f"mode={{mode_str}} loaded={{loaded}} cubins from {{cdir}}",
                flush=True,
            )
    return loaded


def _scratch(device: torch.device) -> _DevScratch:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SCRATCH.get(idx)
    if s is None:
        dev = torch.device(f"cuda:{{idx}}")
        s = _SCRATCH[idx] = _DevScratch(dev)
        # {MARKER}: preload SASS K=6 cubins eagerly outside CUDA graph capture
        if not torch.cuda.is_current_stream_capturing():
            warmup_exl3_sass_k6(dev)
    return s"""

    old_install = """    _scratch(device)
    exl3_ext()"""

    new_install = f"""    exl3_ext()
    _scratch(device)
    warmup_exl3_sass_k6(device)  # {MARKER}: verify SHA256SUMS & preload SM120 SASS cubins pre-capture"""

    return [
        ("import hashlib in k31_exl3_linear_sm120.py", old_imports, new_imports),
        ("add VLLM_MOET_K31_EXL3_SASS_K6 env config", old_env, new_env),
        ("ensure partials >= 16 * max(T, 8) * M", old_partials, new_partials),
        ("add SHA256 verifier and eager pre-capture warmup_exl3_sass_k6", old_scratch_fn, new_scratch_fn),
        ("call warmup_exl3_sass_k6 in install_exl3_weights", old_install, new_install),
    ]


# =============================================================================
# CPU-only nvcc build + cuobjdump zero-spill + zero-libcuda-link checks
# =============================================================================
def verify_zero_spills(so_path: Path) -> int:
    p = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    cur_fn = "<unknown>"
    spills = []
    n_funcs = 0
    for line in p.stdout.splitlines():
        s = line.strip()
        if s.startswith("Function "):
            cur_fn = s
            n_funcs += 1
        elif "STACK:" in s and "LOCAL:" in s:
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            if st > 0 or lo > 0:
                spills.append((cur_fn, st, lo))
    if spills:
        msg = "\n".join(f"  {fn}: STACK={st} LOCAL={lo}" for fn, st, lo in spills)
        raise RuntimeError(f"Register spills detected in {so_path}:\n{msg}")
    print(
        f"[ok   ] cuobjdump verified 0 spills (STACK=0, LOCAL=0) across {n_funcs} kernels in {so_path.name}",
        flush=True,
    )
    return n_funcs


def verify_no_libcuda_link(so_path: Path) -> None:
    p = subprocess.run(["readelf", "-d", str(so_path)], capture_output=True, text=True, check=True)
    needed = [ln for ln in p.stdout.splitlines() if "(NEEDED)" in ln]
    bad = [ln for ln in needed if "libcuda.so" in ln]
    if bad:
        raise RuntimeError(f"Unexpected link-time libcuda dependency in {so_path}: {bad}")
    print(f"[ok   ] readelf -d verified ZERO link-time libcuda.so dependency in {so_path.name}", flush=True)


def rebuild_exl3_extension(fast_dir: Path, max_jobs: int) -> Path:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max_jobs)

    build_dir = fast_dir / "ext" / "k31_exl3_linear_sm120"
    build_dir.mkdir(parents=True, exist_ok=True)
    print(f"[build] compiling k31_exl3_linear_sm120.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    build_py = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["MAX_JOBS"] = "{max_jobs}"
from torch.utils.cpp_extension import load
load(
    name="k31_exl3_linear_sm120",
    sources=[{str(fast_dir / "k31_exl3_linear_sm120.cu")!r}],
    extra_cuda_cflags=["-O3", "-std=c++20"],
    extra_cflags=["-O3", "-std=c++20"],
    build_directory={str(build_dir)!r},
    verbose=False,
    is_python_module=True,
)
print("[ok   ] built k31_exl3_linear_sm120.so")
"""
    subprocess.run([sys.executable, "-c", build_py], check=True, env=env)
    so_path = build_dir / "k31_exl3_linear_sm120.so"
    verify_zero_spills(so_path)
    verify_no_libcuda_link(so_path)
    return so_path


def _resolve_cubin_src(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for cand in DEFAULT_CUBIN_CANDIDATES:
        if (cand / "SHA256SUMS").is_file():
            return cand
    raise FileNotFoundError(
        f"Could not locate cubins_k31_exl3_k6/SHA256SUMS in any default path: {DEFAULT_CUBIN_CANDIDATES}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--cubin-src-dir", type=Path, default=None)
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="Dry-run anchor & cubin SHA256 verification")
    ap.add_argument("--no-build", action="store_true", help="Patch sources & sync cubins without nvcc rebuild")
    args = ap.parse_args(argv)

    fast_dir = args.fast_dir
    cubin_src = _resolve_cubin_src(args.cubin_src_dir)
    cubin_dst = fast_dir / "cubins_k31_exl3_k6"

    print(f"=== patch_r13_exl3_sass_k6 ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    changed = False
    if sync_cubins(cubin_src, cubin_dst, check=args.check):
        changed = True
    if _apply_edits(fast_dir / "k31_exl3_linear_sm120.cu", edits_k31_exl3_cu(), check=args.check):
        changed = True
    if _apply_edits(fast_dir / "k31_exl3_linear_sm120.py", edits_k31_exl3_py(), check=args.check):
        changed = True

    if args.check:
        if changed:
            print("[FAIL ] patch_r13_exl3_sass_k6 --check: updates required!", flush=True)
            return 1
        so_path = fast_dir / "ext" / "k31_exl3_linear_sm120" / "k31_exl3_linear_sm120.so"
        if so_path.is_file():
            nm = subprocess.check_output(["nm", "-D", str(so_path)], text=True)
            if "exl3_sass_k6_warmup" not in nm:
                print(f"[FAIL ] {so_path} missing exl3_sass_k6_warmup symbol (needs rebuild)!", flush=True)
                return 1
            verify_no_libcuda_link(so_path)
            print(f"[ok   ] {so_path.name} exports exl3_sass_k6_warmup", flush=True)
        print("[DONE ] patch_r13_exl3_sass_k6 --check PASSED (100% synced & patched).", flush=True)
        return 0

    py_compile.compile(str(fast_dir / "k31_exl3_linear_sm120.py"), doraise=True)
    print(f"[ok   ] py_compile passed on {fast_dir / 'k31_exl3_linear_sm120.py'}", flush=True)
    if not args.no_build:
        rebuild_exl3_extension(fast_dir, max_jobs=args.max_jobs)

    print(f"[DONE ] patch_r13_exl3_sass_k6 completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
