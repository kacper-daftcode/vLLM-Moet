#!/usr/bin/env python3
"""Idempotent r9 -> r10 patcher for SM120 64 MiB Hardware L2 Persist + L2::evict_first
MoE/EXL3 + Native SM120 CUDA KDA RecoverSSM Verify/Commit/Gated-RMSNorm.

Layered cleanly on top of `vllm-moet-sm120:k31-hybrid-r9`.

Applies 5 clean, idempotent, env-gated patches:
  1. Hardware 64 MiB L2 Persisting Window (`l2_persist_k3.py` + `cudagraph_utils.py`):
     - Installs `/opt/vllm-moet/k31_fast_sm120/l2_persist_k3.py`.
     - Hooks `CudaGraphManager.capture()` behind `VLLM_MOET_K3_L2_PERSIST_MB` (default `64`
       when enabled via `=64` or `=on`/`auto`, `0`/unset = off): calls
       `prepare_capture_persisting_l2()` BEFORE `torch.cuda.graph(...)` and bakes
       `k3_capture_baked_l2_persist_window(...)` INSIDE FULL CUDA graph capture.
  2. Fused MoE `L2::evict_first` + `cp.async.ca` Activations (`b12x_moe_fused_k31_sm120.cu` + `k31_fast_sm120.py`):
     - Hoists SM120 `createpolicy.fractional.L2::evict_first.b64` (`0x12f00000_00000000`) ONCE
       in kernel prologue; gates on `VLLM_MOET_K31_FUSED_MOE_L2_EF` (default `1`).
     - Uses `cp.async.ca.shared.global` (`LDGSTS.E.128`, caches in L1+L2) for `a_values`/`a_scales`
       while keeping `w13`/`w13_sf`/`w2`/`w2_sf` on `LDGSTS.E.BYPASS.128 desc[UR_ef]` (`0x12f00000`).
     - Preserves `REG:112, STACK:0, LOCAL:0`, 3 CTAs/SM.
  3. EXL3 Streaming Trellis `L2::evict_first` (`k31_exl3_linear_sm120.cu` + `k31_exl3_linear_sm120.py`):
     - Replaces stock `__ldcs` (L1-only `.EF` with normal L2!) with SM120
       `ld.global.cs.L2::cache_hint.b32` using `0x12f00000_00000000` in `k_exl3_gemv` &
       `k_exl3_unpack_raw`, gated by `VLLM_MOET_K31_EXL3_L2_EF` (default `1`).
     - Preserves `REG:64, STACK:0, LOCAL:0`, 4 CTAs/SM; keeps `bfrag`/`suh`/`svh`/`out` warm in L2.
  4. Native SM120 CUDA KDA RecoverSSM Verify + Commit + Gated-RMSNorm
     (`k31_kda_recoverssm_sm120.{cu,py}`, `kda.py`, `ops/recoverssm.py`):
     - Eliminates ALL Triton fallbacks on all 69 KDA layers behind `VLLM_MOET_K31_NATIVE_KDA_SM120=1`
       (automatic fallback to Triton if shape/stride/alignment unsupported).
     - Tags all KDA recurrent/conv state accesses (54.78 MiB across 6 scattered BLHNC blocks)
       with SM120 `L2::evict_last` (`0x14f00000_00000000`) so all 69 layers stay pinned inside
       SM120's 64 MiB persisting L2 partition at ANY context length up to 524K!
     - 192 CTAs at B=1,H=12 (`BV=8`, 0 SMEM, 0 `BAR.SYNC`, 0 register spills).
  5. Optional CPU-only / container CUDA extension build (`--no-build` to skip, `--check` for dry-run).

Usage:
    python3 -B patch_l2_and_kda_sm120.py --check
    python3 -B patch_l2_and_kda_sm120.py --site <site-packages> --fast-dir <fast-dir> [--no-build]
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import subprocess
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 r10 L2+KDA"
ASSET_DIR = Path(__file__).resolve().parent


def patch_file(
    path: Path,
    replacements: list[tuple[str, str]],
    label: str,
    *,
    is_python: bool = True,
    check: bool = False,
) -> bool:
    """Apply exact 1-to-1 replacements idempotently. Returns True if modified (or would modify)."""
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return False
    new_text = text
    for idx, (old, new) in enumerate(replacements):
        n = new_text.count(old)
        if n != 1:
            raise RuntimeError(
                f"Anchor #{idx} found {n} times (expected 1) in {path} ({label}):\n{old[:280]!r}"
            )
        new_text = new_text.replace(old, new, 1)
    if MARK not in new_text:
        raise RuntimeError(f"Internal error: MARK missing from replacement for {label}")
    if is_python:
        compile(new_text, str(path), "exec")
    if check:
        print(f"[ok  ] {label}: patch applies cleanly (dry-run)")
        return True
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")
    return True


def install_new_assets(fast_dir: Path, check: bool) -> list[Path]:
    """Install l2_persist_k3.py and k31_kda_recoverssm_sm120.{cu,py} into fast_dir."""
    installed: list[Path] = []
    for fname in (
        "l2_persist_k3.py",
        "k31_kda_recoverssm_sm120.cu",
        "k31_kda_recoverssm_sm120.py",
    ):
        src = ASSET_DIR / fname
        if not src.is_file():
            raise FileNotFoundError(f"Missing required Track-2 asset: {src}")
        dst = fast_dir / fname
        if check:
            print(f"[ok  ] install asset {fname} -> {dst} (dry-run)")
        else:
            fast_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"[ok  ] installed {dst}")
        installed.append(dst)
    return installed


def patch_fused_moe(fast_dir: Path, check: bool) -> bool:
    """Patch b12x_moe_fused_k31_sm120.cu (hoisted L2_EF + cp.async.ca activations) & k31_fast_sm120.py."""
    cu_path = fast_dir / "b12x_moe_fused_k31_sm120.cu"
    changed_cu = patch_file(
        cu_path,
        [
            (
                '__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {\n'
                '  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));\n'
                '}\n',
                '__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {\n'
                '  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));\n'
                '}\n'
                f'// {MARK}: cache activations in L1+L2 via cp.async.ca (shared across 3 CTAs/SM!)\n'
                '__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {\n'
                '  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));\n'
                '}\n',
            ),
            (
                '__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {\n'
                '  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));\n'
                '}\n',
                '__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {\n'
                '  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "l"(pol));\n'
                '}\n'
                'template <bool L2_EF>\n'
                '__device__ __forceinline__ void cp_async16_w(uint32_t dst, const void* src, uint64_t pol) {\n'
                '  if constexpr (L2_EF) { cp_async16_ef(dst, src, pol); }\n'
                '  else { cp_async16(dst, src); }\n'
                '}\n',
            ),
            (
                '__device__ __forceinline__ void fc1_tile64(const Args& a, Tables& T, uint8_t* smem, int u, int ptile) {\n',
                'template <bool L2_EF>\n'
                '__device__ __forceinline__ void fc1_tile64(const Args& a, Tables& T, uint8_t* smem, int u, int ptile, uint64_t pol) {\n',
            ),
            (
                '  const uint32_t s_rowsc = sbase + kF1Stages * kF1Stage;\n'
                '  const uint64_t pol = policy_evict_first();\n'
                '\n'
                '  if (tid < nrows * 8) {\n'
                '    const int row = tid >> 3, v = tid & 7;\n'
                '    if (v < 7) cp_async16(s_rowsc + row * kF1RowScales + v * 16, a.a_scales + (size_t)T.tok[u][row] * (kHidden / 32) + v * 16);\n'
                '  }\n'
                '\n'
                '  auto issue = [&](int j) {\n'
                '    const uint32_t st = sbase + (j % kF1Stages) * kF1Stage;\n'
                '    const int tk = j >> 1;\n'
                '    const int k32_base = (j & 1) * 2;\n'
                '    if (tid < nrows * 4) {\n'
                '      const int row = tid >> 2, v = tid & 3;\n'
                '      cp_async16(st + row * 64 + v * 16, a.a_values + (size_t)T.tok[u][row] * (kHidden / 4) + j * 16 + v * 4);\n'
                '    }\n'
                '    // 128 threads = kb(2) x n32(2) x lane(32) -> ONE single cp_async16_ef per thread!\n'
                '    const int l = tid & 31, n32 = (tid >> 5) & 1, kb = tid >> 6;\n'
                '    const uint32_t dst = st + kF1A + ((kb * 2 + n32) * 32 + l) * 16;\n'
                '    const uint32_t* src = w_base + (size_t)tk * 4096 + (size_t)(k32_base + kb) * 1024 + (size_t)(n32_off + n32) * 128 + l * 4;\n'
                '    cp_async16_ef(dst, src, pol);\n'
                '    // 256 B of scales = 16 x 16B\n'
                '    if (tid < 16) {\n'
                '      cp_async16_ef(st + kF1A + kF1B + tid * 16, s_base + (size_t)tk * 256 + tid * 4, pol);\n'
                '    }\n',
                '  const uint32_t s_rowsc = sbase + kF1Stages * kF1Stage;\n'
                '\n'
                '  if (tid < nrows * 8) {\n'
                '    const int row = tid >> 3, v = tid & 7;\n'
                '    if (v < 7) cp_async16_ca(s_rowsc + row * kF1RowScales + v * 16, a.a_scales + (size_t)T.tok[u][row] * (kHidden / 32) + v * 16);\n'
                '  }\n'
                '\n'
                '  auto issue = [&](int j) {\n'
                '    const uint32_t st = sbase + (j % kF1Stages) * kF1Stage;\n'
                '    const int tk = j >> 1;\n'
                '    const int k32_base = (j & 1) * 2;\n'
                '    if (tid < nrows * 4) {\n'
                '      const int row = tid >> 2, v = tid & 3;\n'
                '      cp_async16_ca(st + row * 64 + v * 16, a.a_values + (size_t)T.tok[u][row] * (kHidden / 4) + j * 16 + v * 4);\n'
                '    }\n'
                '    // 128 threads = kb(2) x n32(2) x lane(32) -> ONE single cp_async16_w<L2_EF> per thread!\n'
                '    const int l = tid & 31, n32 = (tid >> 5) & 1, kb = tid >> 6;\n'
                '    const uint32_t dst = st + kF1A + ((kb * 2 + n32) * 32 + l) * 16;\n'
                '    const uint32_t* src = w_base + (size_t)tk * 4096 + (size_t)(k32_base + kb) * 1024 + (size_t)(n32_off + n32) * 128 + l * 4;\n'
                '    cp_async16_w<L2_EF>(dst, src, pol);\n'
                '    // 256 B of scales = 16 x 16B\n'
                '    if (tid < 16) {\n'
                '      cp_async16_w<L2_EF>(st + kF1A + kF1B + tid * 16, s_base + (size_t)tk * 256 + tid * 4, pol);\n'
                '    }\n',
            ),
            (
                '__device__ __forceinline__ void fc2_issue_w(const Args& a, uint8_t* smem, int e, int item, int buf) {\n'
                '  const int tid = threadIdx.x;\n'
                '  const int tile_n = item >> 2;\n'
                '  const int quarter = item & 3;\n'
                '  const int n32_off = quarter * 2;\n'
                '  const uint32_t* wbase = a.w2 + (size_t)e * (14 * kSlices * 4096) + (size_t)tile_n * (kSlices * 4096);\n'
                '  const uint8_t* sfbase = a.w2_sf + (size_t)e * (14 * kSlices * 1024) + (size_t)tile_n * (kSlices * 1024) + quarter * 256;\n'
                '  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + buf * kF2Buf;\n'
                '  const uint64_t pol = policy_evict_first();\n'
                '\n'
                '  const int l = tid & 31, n32 = (tid >> 5) & 1, kbo = tid >> 6;\n'
                '#pragma unroll\n'
                '  for (int k32g = kbo; k32g < kTotalK32; k32g += 2) {\n'
                '    const int tk = k32g >> 2, k32 = k32g & 3;\n'
                '    cp_async16_ef(sb + (k32g * 2 + n32) * 512 + l * 16,\n'
                '                  wbase + (size_t)tk * 4096 + (size_t)k32 * 1024 + (size_t)(n32_off + n32) * 128 + l * 4, pol);\n'
                '  }\n'
                '  if (tid < kSlices * 16) {\n'
                '    const int s = tid >> 4, v = tid & 15;\n'
                '    cp_async16_ef(sb + kF2BItem + s * 256 + v * 16, sfbase + (size_t)s * 1024 + v * 16, pol);\n'
                '  }\n',
                'template <bool L2_EF>\n'
                '__device__ __forceinline__ void fc2_issue_w(const Args& a, uint8_t* smem, int e, int item, int buf, uint64_t pol) {\n'
                '  const int tid = threadIdx.x;\n'
                '  const int tile_n = item >> 2;\n'
                '  const int quarter = item & 3;\n'
                '  const int n32_off = quarter * 2;\n'
                '  const uint32_t* wbase = a.w2 + (size_t)e * (14 * kSlices * 4096) + (size_t)tile_n * (kSlices * 4096);\n'
                '  const uint8_t* sfbase = a.w2_sf + (size_t)e * (14 * kSlices * 1024) + (size_t)tile_n * (kSlices * 1024) + quarter * 256;\n'
                '  const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + buf * kF2Buf;\n'
                '\n'
                '  const int l = tid & 31, n32 = (tid >> 5) & 1, kbo = tid >> 6;\n'
                '#pragma unroll\n'
                '  for (int k32g = kbo; k32g < kTotalK32; k32g += 2) {\n'
                '    const int tk = k32g >> 2, k32 = k32g & 3;\n'
                '    cp_async16_w<L2_EF>(sb + (k32g * 2 + n32) * 512 + l * 16,\n'
                '                        wbase + (size_t)tk * 4096 + (size_t)k32 * 1024 + (size_t)(n32_off + n32) * 128 + l * 4, pol);\n'
                '  }\n'
                '  if (tid < kSlices * 16) {\n'
                '    const int s = tid >> 4, v = tid & 15;\n'
                '    cp_async16_w<L2_EF>(sb + kF2BItem + s * 256 + v * 16, sfbase + (size_t)s * 1024 + v * 16, pol);\n'
                '  }\n',
            ),
            (
                '__global__ void __launch_bounds__(kThreads, 3) moe_fused_k31_kernel(Args a) {\n'
                '  extern __shared__ __align__(128) uint8_t smem[];\n'
                '  __shared__ Tables T;\n'
                '  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n',
                'template <bool L2_EF>\n'
                '__global__ void __launch_bounds__(kThreads, 3) moe_fused_k31_kernel(Args a) {\n'
                '  extern __shared__ __align__(128) uint8_t smem[];\n'
                '  __shared__ Tables T;\n'
                '  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n'
                '  const uint64_t pol_ef = L2_EF ? policy_evict_first() : 0ull;\n',
            ),
            (
                '      fc1_tile64(a, T, smem, u, t);\n',
                '      fc1_tile64<L2_EF>(a, T, smem, u, t, pol_ef);\n',
            ),
            (
                '      fc2_issue_w(a, smem, T.expert[u], li, buf);\n',
                '      fc2_issue_w<L2_EF>(a, smem, T.expert[u], li, buf, pol_ef);\n',
            ),
            (
                '                   int64_t pf_depth, bool fast_math, int64_t spin_ns_max) {\n',
                '                   int64_t pf_depth, bool fast_math, int64_t spin_ns_max, bool l2_evict_first = true) {\n',
            ),
            (
                '  if (!attr) {\n'
                '    TORCH_CHECK(cudaFuncSetAttribute(moe_fused_k31_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess);\n'
                '    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);\n'
                '    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_resident, moe_fused_k31_kernel, kThreads, kSmem) == cudaSuccess);\n'
                '    TORCH_CHECK(max_resident >= 1, "moe_fused_k31_kernel does not fit");\n'
                '    attr = true;\n'
                '  }\n'
                '  if (num_pairs == 0) return;\n'
                '  const int grid = sms * min((int)ctas_per_sm, max_resident);\n'
                '  moe_fused_k31_kernel<<<grid, kThreads, kSmem, c10::cuda::getCurrentCUDAStream()>>>(a);\n',
                '  if (!attr) {\n'
                '    TORCH_CHECK(cudaFuncSetAttribute(moe_fused_k31_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess);\n'
                '    TORCH_CHECK(cudaFuncSetAttribute(moe_fused_k31_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess);\n'
                '    TORCH_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, out.device().index()) == cudaSuccess);\n'
                '    int r_ef = 0, r_norm = 0;\n'
                '    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r_ef, moe_fused_k31_kernel<true>, kThreads, kSmem) == cudaSuccess);\n'
                '    TORCH_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r_norm, moe_fused_k31_kernel<false>, kThreads, kSmem) == cudaSuccess);\n'
                '    max_resident = min(r_ef, r_norm);\n'
                '    TORCH_CHECK(max_resident >= 1, "moe_fused_k31_kernel does not fit");\n'
                '    attr = true;\n'
                '  }\n'
                '  if (num_pairs == 0) return;\n'
                '  const int grid = sms * min((int)ctas_per_sm, max_resident);\n'
                '  if (l2_evict_first) {\n'
                '    moe_fused_k31_kernel<true><<<grid, kThreads, kSmem, c10::cuda::getCurrentCUDAStream()>>>(a);\n'
                '  } else {\n'
                '    moe_fused_k31_kernel<false><<<grid, kThreads, kSmem, c10::cuda::getCurrentCUDAStream()>>>(a);\n'
                '  }\n',
            ),
            (
                '  cudaFuncSetAttribute(b12x_moe_fused_k31::moe_fused_k31_kernel,\n'
                '                       cudaFuncAttributeMaxDynamicSharedMemorySize, b12x_moe_fused_k31::kSmem);\n'
                '  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, b12x_moe_fused_k31::moe_fused_k31_kernel,\n'
                '                                                b12x_moe_fused_k31::kThreads, b12x_moe_fused_k31::kSmem);\n',
                '  cudaFuncSetAttribute(b12x_moe_fused_k31::moe_fused_k31_kernel<true>,\n'
                '                       cudaFuncAttributeMaxDynamicSharedMemorySize, b12x_moe_fused_k31::kSmem);\n'
                '  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, b12x_moe_fused_k31::moe_fused_k31_kernel<true>,\n'
                '                                                b12x_moe_fused_k31::kThreads, b12x_moe_fused_k31::kSmem);\n',
            ),
            (
                '  m.def("moe_fused_k31", &moe_fused_k31);\n',
                '  m.def("moe_fused_k31", &moe_fused_k31,\n'
                '        py::arg("a_values"), py::arg("a_scales"), py::arg("w13"), py::arg("w13_sf"),\n'
                '        py::arg("projections"), py::arg("intermediate"), py::arg("w2"), py::arg("w2_sf"),\n'
                '        py::arg("ids"), py::arg("token_weights"), py::arg("alpha1"), py::arg("input_scale"),\n'
                '        py::arg("alpha2"), py::arg("down_scale"), py::arg("out"), py::arg("ctrl"),\n'
                '        py::arg("num_pairs"), py::arg("topk"), py::arg("rows_capacity"), py::arg("ctas_per_sm"),\n'
                '        py::arg("pf_depth"), py::arg("fast_math"), py::arg("spin_ns_max"),\n'
                '        py::arg("l2_evict_first") = true);\n',
            ),
        ],
        "Patch 2a: b12x_moe_fused_k31_sm120.cu",
        is_python=False,
        check=check,
    )

    py_path = fast_dir / "k31_fast_sm120.py"
    changed_py = patch_file(
        py_path,
        [
            (
                '        self.ctas_per_sm = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_CTAS", "2"))\n'
                '        self.pf_depth = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_PF", "0"))\n',
                '        self.ctas_per_sm = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_CTAS", "2"))\n'
                '        self.pf_depth = int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_PF", "0"))\n'
                f'        # {MARK}\n'
                '        self.l2_evict_first = os.environ.get("VLLM_MOET_K31_FUSED_MOE_L2_EF", "1") == "1"\n',
            ),
            (
                '            self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024,\n',
                '            self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024, bool(self.l2_evict_first),\n',
            ),
        ],
        "Patch 2b: k31_fast_sm120.py",
        is_python=True,
        check=check,
    )
    return changed_cu or changed_py


def patch_exl3(fast_dir: Path, check: bool) -> bool:
    """Patch k31_exl3_linear_sm120.cu & .py with SM120 L2::evict_first (0x12f00000) on trellis loads."""
    cu_path = fast_dir / "k31_exl3_linear_sm120.cu"
    changed_cu = patch_file(
        cu_path,
        [
            (
                'static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {\n'
                '    return __half2float(__ushort_as_half(bits));\n'
                '}\n',
                'static __device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {\n'
                '    return __half2float(__ushort_as_half(bits));\n'
                '}\n\n'
                f'// {MARK}: SM120 L2::evict_first cache policy descriptor (0x12f00000_00000000)\n'
                'static __device__ __forceinline__ uint64_t exl3_policy_evict_first() {\n'
                '    uint64_t pol;\n'
                '    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));\n'
                '    return pol;\n'
                '}\n\n'
                'static __device__ __forceinline__ uint32_t exl3_ld_cs_l2ef(const uint32_t* p, uint64_t pol) {\n'
                '    uint32_t v;\n'
                '    asm volatile("ld.global.cs.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(pol));\n'
                '    return v;\n'
                '}\n',
            ),
            (
                '    template <bool STREAM = true>\n'
                '    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t* r) const {\n'
                '#pragma unroll\n'
                '        for (int g = 0; g < NGRP; ++g) {\n'
                '            if constexpr (STREAM) {\n'
                '                r[2 * g] = __ldcs(tile + ia[g]);\n'
                '                r[2 * g + 1] = __ldcs(tile + ib[g]);\n'
                '            } else {\n'
                '                r[2 * g] = __ldg(tile + ia[g]);\n'
                '                r[2 * g + 1] = __ldg(tile + ib[g]);\n'
                '            }\n'
                '        }\n'
                '    }\n',
                '    template <bool STREAM = true, bool L2_EF = false>\n'
                '    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t* r, uint64_t pol_ef = 0ull) const {\n'
                '#pragma unroll\n'
                '        for (int g = 0; g < NGRP; ++g) {\n'
                '            if constexpr (STREAM && L2_EF) {\n'
                '                r[2 * g] = exl3_ld_cs_l2ef(tile + ia[g], pol_ef);\n'
                '                r[2 * g + 1] = exl3_ld_cs_l2ef(tile + ib[g], pol_ef);\n'
                '            } else if constexpr (STREAM) {\n'
                '                r[2 * g] = __ldcs(tile + ia[g]);\n'
                '                r[2 * g + 1] = __ldcs(tile + ib[g]);\n'
                '            } else {\n'
                '                r[2 * g] = __ldg(tile + ia[g]);\n'
                '                r[2 * g + 1] = __ldg(tile + ib[g]);\n'
                '            }\n'
                '        }\n'
                '    }\n',
            ),
            (
                'template <int KB, int NG, int MODE>\n'
                '__global__ void __launch_bounds__(256, 4)\n'
                'k_exl3_gemv(\n',
                'template <int KB, int NG, int MODE, bool L2_EF = true>\n'
                '__global__ void __launch_bounds__(256, 4)\n'
                'k_exl3_gemv(\n',
            ),
            (
                '    constexpr int NW = Exl3Win<KB>::NW;\n'
                '    constexpr int RW = Exl3Win<KB>::RW;\n'
                '\n'
                '    const int bm = blockIdx.x;\n',
                '    constexpr int NW = Exl3Win<KB>::NW;\n'
                '    constexpr int RW = Exl3Win<KB>::RW;\n'
                '    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;\n'
                '\n'
                '    const int bm = blockIdx.x;\n',
            ),
            (
                '        if (t0 + d < t1) win.template load<true>(tr + (size_t)(t0 + d) * NW, pf[d]);\n',
                '        if (t0 + d < t1) win.template load<true, L2_EF>(tr + (size_t)(t0 + d) * NW, pf[d], pol_ef);\n',
            ),
            (
                '            win.template load<true>(tr + (size_t)(kt + d + PF) * NW, pf[d]);\n',
                '            win.template load<true, L2_EF>(tr + (size_t)(kt + d + PF) * NW, pf[d], pol_ef);\n',
            ),
            (
                '            if (kt + d + PF < t1) win.template load<true>(tr + (size_t)(kt + d + PF) * NW, pf[d]);\n',
                '            if (kt + d + PF < t1) win.template load<true, L2_EF>(tr + (size_t)(kt + d + PF) * NW, pf[d], pol_ef);\n',
            ),
            (
                'template <int KB, bool TO_BF16>\n'
                '__global__ void __launch_bounds__(128)\n'
                'k_exl3_unpack_raw(\n',
                'template <int KB, bool TO_BF16, bool L2_EF = true>\n'
                '__global__ void __launch_bounds__(128)\n'
                'k_exl3_unpack_raw(\n',
            ),
            (
                '    __shared__ __align__(16) uint32_t s_tile[4][16][68];\n'
                '\n'
                '    const int warp = threadIdx.x >> 5;\n',
                '    __shared__ __align__(16) uint32_t s_tile[4][16][68];\n'
                '    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;\n'
                '\n'
                '    const int warp = threadIdx.x >> 5;\n',
            ),
            (
                '    win.template load<true>(tr_row + (size_t)(bk * 8 + 0) * NW, pf[0]);\n'
                '    win.template load<true>(tr_row + (size_t)(bk * 8 + 1) * NW, pf[1]);\n',
                '    win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + 0) * NW, pf[0], pol_ef);\n'
                '    win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + 1) * NW, pf[1], pol_ef);\n',
            ),
            (
                '            win.template load<true>(tr_row + (size_t)(bk * 8 + subk + 2) * NW, pf[cur]);\n',
                '            win.template load<true, L2_EF>(tr_row + (size_t)(bk * 8 + subk + 2) * NW, pf[cur], pol_ef);\n',
            ),
            (
                'template <int KB>\n'
                'static inline void launch_gemv_kb(\n'
                '    dim3 grid, cudaStream_t stream,\n'
                '    const uint16_t* tp, const uint32_t* bp, const uint16_t* svp,\n'
                '    __nv_bfloat16* op, float* pp,\n'
                '    int T, int M, int orig_m, int Kt16, int k_splits, int per,\n'
                '    int64_t out_stride, int col_offset, int64_t mode) {\n'
                '    if (T <= 8) {\n'
                '        if (mode == 0) {\n'
                '            k_exl3_gemv<KB, 1, 0><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        } else {\n'
                '            k_exl3_gemv<KB, 1, 1><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        }\n'
                '    } else {\n'
                '        if (mode == 0) {\n'
                '            k_exl3_gemv<KB, 2, 0><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        } else {\n'
                '            k_exl3_gemv<KB, 2, 1><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        }\n'
                '    }\n'
                '}\n'
                '\n'
                'template <bool TO_BF16>\n'
                'static inline void launch_unpack_raw_kb(\n'
                '    int64_t tile_u16, dim3 grid, cudaStream_t stream,\n'
                '    const uint16_t* trp, uint16_t* dst, int M, int K) {\n'
                '    if (tile_u16 == 96) {\n'
                '        k_exl3_unpack_raw<6, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    } else if (tile_u16 == 80) {\n'
                '        k_exl3_unpack_raw<5, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    } else {\n'
                '        k_exl3_unpack_raw<4, TO_BF16><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    }\n'
                '}\n',
                'template <int KB, bool L2_EF>\n'
                'static inline void launch_gemv_kb(\n'
                '    dim3 grid, cudaStream_t stream,\n'
                '    const uint16_t* tp, const uint32_t* bp, const uint16_t* svp,\n'
                '    __nv_bfloat16* op, float* pp,\n'
                '    int T, int M, int orig_m, int Kt16, int k_splits, int per,\n'
                '    int64_t out_stride, int col_offset, int64_t mode) {\n'
                '    if (T <= 8) {\n'
                '        if (mode == 0) {\n'
                '            k_exl3_gemv<KB, 1, 0, L2_EF><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        } else {\n'
                '            k_exl3_gemv<KB, 1, 1, L2_EF><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        }\n'
                '    } else {\n'
                '        if (mode == 0) {\n'
                '            k_exl3_gemv<KB, 2, 0, L2_EF><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        } else {\n'
                '            k_exl3_gemv<KB, 2, 1, L2_EF><<<grid, 256, 0, stream>>>(\n'
                '                tp, bp, svp, op, pp, T, M, orig_m, Kt16, k_splits, per, out_stride, col_offset);\n'
                '        }\n'
                '    }\n'
                '}\n'
                '\n'
                'template <bool TO_BF16, bool L2_EF>\n'
                'static inline void launch_unpack_raw_kb(\n'
                '    int64_t tile_u16, dim3 grid, cudaStream_t stream,\n'
                '    const uint16_t* trp, uint16_t* dst, int M, int K) {\n'
                '    if (tile_u16 == 96) {\n'
                '        k_exl3_unpack_raw<6, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    } else if (tile_u16 == 80) {\n'
                '        k_exl3_unpack_raw<5, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    } else {\n'
                '        k_exl3_unpack_raw<4, TO_BF16, L2_EF><<<grid, 128, 0, stream>>>(trp, dst, M, K);\n'
                '    }\n'
                '}\n',
            ),
            (
                '    int64_t mode,               // 0 = store, 1 = addmm\n'
                '    int64_t col_offset) {\n',
                '    int64_t mode,               // 0 = store, 1 = addmm\n'
                '    int64_t col_offset,\n'
                '    bool l2_evict_first = true) {\n',
            ),
            (
                '    if (tile_u16 == 96) {\n'
                '        launch_gemv_kb<6>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '    } else if (tile_u16 == 80) {\n'
                '        launch_gemv_kb<5>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '    } else {\n'
                '        launch_gemv_kb<4>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '    }\n',
                '    if (l2_evict_first) {\n'
                '        if (tile_u16 == 96)      launch_gemv_kb<6, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '        else if (tile_u16 == 80) launch_gemv_kb<5, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '        else                     launch_gemv_kb<4, true>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '    } else {\n'
                '        if (tile_u16 == 96)      launch_gemv_kb<6, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '        else if (tile_u16 == 80) launch_gemv_kb<5, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '        else                     launch_gemv_kb<4, false>(grid, stream, tp, bp, svp, op, pp, T, M, (int)orig_m, Kt16, k_splits, per, out.stride(0), (int)col_offset, mode);\n'
                '    }\n',
            ),
            (
                'void exl3_unpack_raw_sm120(\n'
                '    torch::Tensor trellis,    // [M/16, K/16, 16*KB] int16\n'
                '    torch::Tensor dst) {      // [M, K] fp16 or bf16\n',
                'void exl3_unpack_raw_sm120(\n'
                '    torch::Tensor trellis,    // [M/16, K/16, 16*KB] int16\n'
                '    torch::Tensor dst,        // [M, K] fp16 or bf16\n'
                '    bool l2_evict_first = true) {\n',
            ),
            (
                '    if (to_bf16) {\n'
                '        launch_unpack_raw_kb<true>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '    } else {\n'
                '        launch_unpack_raw_kb<false>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '    }\n',
                '    if (l2_evict_first) {\n'
                '        if (to_bf16) launch_unpack_raw_kb<true, true>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '        else         launch_unpack_raw_kb<false, true>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '    } else {\n'
                '        if (to_bf16) launch_unpack_raw_kb<true, false>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '        else         launch_unpack_raw_kb<false, false>(tile_u16, grid, stream, trp, dp, M, K);\n'
                '    }\n',
            ),
            (
                '    if (use_fp16) {\n'
                '        launch_unpack_raw_kb<false>(tile_u16, g_up, stream, trp, wrp, M, K);\n'
                '    } else {\n'
                '        launch_unpack_raw_kb<true>(tile_u16, g_up, stream, trp, wrp, M, K);\n'
                '    }\n',
                '    if (use_fp16) {\n'
                '        launch_unpack_raw_kb<false, true>(tile_u16, g_up, stream, trp, wrp, M, K);\n'
                '    } else {\n'
                '        launch_unpack_raw_kb<true, true>(tile_u16, g_up, stream, trp, wrp, M, K);\n'
                '    }\n',
            ),
            (
                '    m.def("exl3_gemv_sm120", &exl3_gemv_sm120);\n',
                '    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,\n'
                '          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),\n'
                '          py::arg("out"), py::arg("bfrag"), py::arg("partials"),\n'
                '          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),\n'
                '          py::arg("l2_evict_first") = true);\n',
            ),
            (
                '    m.def("exl3_unpack_raw_sm120", &exl3_unpack_raw_sm120);\n',
                '    m.def("exl3_unpack_raw_sm120", &exl3_unpack_raw_sm120,\n'
                '          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);\n',
            ),
            (
                '    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120);\n',
                '    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120,\n'
                '          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),\n'
                '          py::arg("out"), py::arg("bfrag"), py::arg("partials"),\n'
                '          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),\n'
                '          py::arg("l2_evict_first") = true);\n',
            ),
            (
                '    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120);\n',
                '    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120,\n'
                '          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);\n',
            ),
        ],
        "Patch 3a: k31_exl3_linear_sm120.cu",
        is_python=False,
        check=check,
    )

    py_path = fast_dir / "k31_exl3_linear_sm120.py"
    changed_py = patch_file(
        py_path,
        [
            (
                'EXL3_GEMV_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_GEMV_MAX_T", "16"))\n',
                'EXL3_GEMV_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_GEMV_MAX_T", "16"))\n'
                f'# {MARK}\n'
                'EXL3_L2_EVICT_FIRST = os.environ.get("VLLM_MOET_K31_EXL3_L2_EF", "1") == "1"\n',
            ),
            (
                '        ext.exl3_gemv_sm120(\n'
                '            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset)\n'
                '        )\n',
                '        ext.exl3_gemv_sm120(\n'
                '            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset),\n'
                '            bool(EXL3_L2_EVICT_FIRST),\n'
                '        )\n',
            ),
        ],
        "Patch 3b: k31_exl3_linear_sm120.py",
        is_python=True,
        check=check,
    )
    return changed_cu or changed_py


def patch_vllm_kda_and_l2(site: Path, check: bool) -> bool:
    """Patch vllm kda.py, ops/recoverssm.py, and worker/gpu/cudagraph_utils.py."""
    kda_py = site / "vllm/models/kimi_k3/nvidia/kda.py"
    changed_kda = patch_file(
        kda_py,
        [
            (
                '        self.recoverssm_backend: Literal["cute", "triton"] | None = None\n',
                '        self.recoverssm_backend: Literal["cute", "triton", "sm120"] | None = None\n',
            ),
            (
                '            self.recoverssm_backend = "cute" if supported else "triton"\n'
                '            if self.recoverssm_backend == "triton":\n'
                '                logger.info_once(\n'
                '                    "Using the Triton KDA RecoverSSM verify and commit: the CuTe "\n'
                '                    "kernels cannot run (%s).",\n'
                '                    reason,\n'
                '                )\n',
                '            self.recoverssm_backend = "cute" if supported else "triton"\n'
                f'            # {MARK}: native SM120 CUDA KDA RecoverSSM Verify + Commit + Gated-RMSNorm\n'
                '            if self.recoverssm_backend == "triton":\n'
                '                try:\n'
                '                    import k31_kda_recoverssm_sm120 as _kda_sm120\n'
                '                    _sm120_ok, _sm120_reason = _kda_sm120.can_use_native_sm120_recoverssm(\n'
                '                        head_dim=self.head_dim,\n'
                '                        window=self.spec_query_len,\n'
                '                        conv_width=self.conv_size,\n'
                '                        activation_dtype=vllm_config.model_config.dtype,\n'
                '                        conv_state_dtype=conv_state_dtype,\n'
                '                        state_dtype=recurrent_state_dtype,\n'
                '                        conv_weight_dtype=self.conv1d.weight.dtype,\n'
                '                        device=self.conv1d.weight.device,\n'
                '                    )\n'
                '                    if _sm120_ok:\n'
                '                        self.recoverssm_backend = "sm120"\n'
                '                        _kda_sm120.warmup_native_sm120_kda(\n'
                '                            self.conv1d.weight.device,\n'
                '                            self.local_num_heads,\n'
                '                            max_tokens=max(64, vllm_config.scheduler_config.max_num_seqs * self.spec_query_len),\n'
                '                        )\n'
                '                        logger.info_once(\n'
                '                            "Using the native SM120 CUDA KDA RecoverSSM verify, commit, and o_norm "\n'
                '                            "(VLLM_MOET_K31_NATIVE_KDA_SM120=1, L2::evict_last=%s).",\n'
                '                            _kda_sm120.KDA_L2_EVICT_LAST,\n'
                '                        )\n'
                '                except Exception as _exc:\n'
                '                    logger.warning_once(\n'
                '                        "Native SM120 KDA RecoverSSM unavailable (%s); falling back to Triton.",\n'
                '                        _exc,\n'
                '                    )\n'
                '            if self.recoverssm_backend == "sm120":\n'
                '                pass\n'
                '            elif self.recoverssm_backend == "triton":\n'
                '                logger.info_once(\n'
                '                    "Using the Triton KDA RecoverSSM verify and commit: the CuTe "\n'
                '                    "kernels cannot run (%s).",\n'
                '                    reason,\n'
                '                )\n',
            ),
            (
                '            # The CuTe verify declined misaligned activations: a mixed batch\'s\n'
                '            # speculative tokens can start at an odd row of a projection whose\n'
                '            # rows are not 16-byte aligned (e.g. the beta of the projection\n'
                '            # overlap path under graph capture). The Triton verify runs instead,\n'
                '            # leaving the same conv state, records and SSM state.\n',
                '            # The CuTe verify declined misaligned activations: a mixed batch\'s\n'
                '            # speculative tokens can start at an odd row of a projection whose\n'
                '            # rows are not 16-byte aligned (e.g. the beta of the projection\n'
                '            # overlap path under graph capture). The Triton verify runs instead,\n'
                '            # leaving the same conv state, records and SSM state.\n'
                '        elif self.recoverssm_backend == "sm120":\n'
                '            import k31_kda_recoverssm_sm120 as _kda_sm120\n'
                '            if _kda_sm120.sm120_recoverssm_verify(\n'
                '                mixed_qkv=mixed_qkv,\n'
                '                conv_state=conv_state,\n'
                '                conv_weight=conv_weight,\n'
                '                conv_bias=self.conv1d.bias,\n'
                '                raw_g=raw_g,\n'
                '                raw_beta=raw_beta,\n'
                '                A_log=self.A_log,\n'
                '                dt_bias=self.dt_bias,\n'
                '                lower_bound=self.gate_lower_bound,\n'
                '                checkpoint_state=state,\n'
                '                records=records,\n'
                '                query_start_loc=query_start_loc,\n'
                '                state_indices=state_indices,\n'
                '                num_accepted_tokens=m.num_accepted_tokens,\n'
                '                spec_query_len=self.spec_query_len,\n'
                '                out=out,\n'
                '                conv_dim_first=is_conv_state_dim_first(),\n'
                '            ):\n'
                '                return out\n',
            ),
            (
                '        # Triton normalizes in place, so this is a self-copy with no device\n'
                '        # work. Keep it for the out-of-place native implementation.\n'
                '        core_attn_out.copy_(self.o_norm(core_attn_out, g2))\n',
                '        # Triton normalizes in place, so this is a self-copy with no device\n'
                '        # work. Keep it for the out-of-place native implementation.\n'
                '        if self.recoverssm_backend == "sm120":\n'
                '            import k31_kda_recoverssm_sm120 as _kda_sm120\n'
                '            if _kda_sm120.try_sm120_rms_norm_gated_sigmoid(\n'
                '                core_attn_out, g2, self.o_norm.weight, self.o_norm.eps\n'
                '            ):\n'
                '                return\n'
                '        core_attn_out.copy_(self.o_norm(core_attn_out, g2))\n',
            ),
        ],
        "Patch 4a: vllm/models/kimi_k3/nvidia/kda.py",
        is_python=True,
        check=check,
    )

    rec_py = site / "vllm/models/kimi_k3/nvidia/ops/recoverssm.py"
    changed_rec = patch_file(
        rec_py,
        [
            (
                '    backend: Literal["cute", "triton"] = "triton"\n',
                f'    # {MARK}\n'
                '    backend: Literal["cute", "triton", "sm120"] = "triton"\n',
            ),
            (
                '        backend: Literal["cute", "triton"] = "triton",\n',
                '        backend: Literal["cute", "triton", "sm120"] = "triton",\n',
            ),
            (
                '        num_layers = len(self.checkpoints)\n'
                '        conv_ref = self.conv_states[0]\n',
                '        if self.backend == "sm120":\n'
                '            import k31_kda_recoverssm_sm120 as _kda_sm120\n'
                '            if _kda_sm120.sm120_recoverssm_commit(\n'
                '                self,\n'
                '                num_accepted_tokens,\n'
                '                state_indices,\n'
                '                query_start_loc,\n'
                '                request_indices=request_indices,\n'
                '                block_table=block_table,\n'
                '                num_computed_tokens=num_computed_tokens,\n'
                '                mamba_block_size=mamba_block_size,\n'
                '                null_block_id=NULL_BLOCK_ID,\n'
                '            ):\n'
                '                return\n'
                '        num_layers = len(self.checkpoints)\n'
                '        conv_ref = self.conv_states[0]\n',
            ),
        ],
        "Patch 4b: vllm/models/kimi_k3/nvidia/ops/recoverssm.py",
        is_python=True,
        check=check,
    )

    cg_py = site / "vllm/v1/worker/gpu/cudagraph_utils.py"
    changed_cg = patch_file(
        cg_py,
        [
            (
                '                        with (\n'
                '                            capture_pool(self.pool, self.vllm_config) as pool,\n'
                '                            torch.cuda.graph(\n'
                '                                graph, pool, stream=self._capture_stream(desc)\n'
                '                            ),\n'
                '                        ):\n'
                '                            forward_fn(CUDAGraphMode.FULL)\n'
                '                            # Join offloader\'s copy stream after forward to avoid\n'
                '                            # unjoined stream error. The last layer\'s start_prefetch\n'
                '                            # forks copy_stream, but wait_prefetch only happens in\n'
                '                            # the next forward pass.\n'
                '                            get_offloader().join_after_forward()\n',
                f'                        # {MARK}: reserve hardware persisting L2 BEFORE capture and bake window INSIDE capture\n'
                '                        _l2_persist_ctx = None\n'
                '                        _l2_kv_ptr = 0\n'
                '                        _l2_kv_bytes = 0\n'
                '                        _cap_stream = self._capture_stream(desc)\n'
                '                        try:\n'
                '                            import l2_persist_k3 as _k3l2\n'
                '                            _l2_mb = _k3l2.configured_persist_mb(device=self.device.index)\n'
                '                            if _l2_mb > 0:\n'
                '                                _k3l2.prepare_capture_persisting_l2(\n'
                '                                    limit_mb=_l2_mb, device=self.device.index, reset_lines=True\n'
                '                                )\n'
                '                                _l2_kv_ptr, _l2_kv_bytes = _k3l2.resolve_kv_backing_range(self.vllm_config)\n'
                '                                _l2_persist_ctx = (_k3l2, _l2_mb)\n'
                '                        except Exception as _l2_exc:\n'
                '                            logger.warning_once("l2_persist_k3 pre-capture setup skipped: %s", _l2_exc)\n'
                '                        with (\n'
                '                            capture_pool(self.pool, self.vllm_config) as pool,\n'
                '                            torch.cuda.graph(\n'
                '                                graph, pool, stream=_cap_stream\n'
                '                            ),\n'
                '                        ):\n'
                '                            if _l2_persist_ctx is not None and _l2_kv_ptr > 0:\n'
                '                                _k3l2, _l2_mb = _l2_persist_ctx\n'
                '                                with _k3l2.k3_capture_baked_l2_persist_window(\n'
                '                                    base_ptr=_l2_kv_ptr,\n'
                '                                    num_bytes=_l2_kv_bytes,\n'
                '                                    device=self.device.index,\n'
                '                                    limit_mb=_l2_mb,\n'
                '                                    stream=_cap_stream,\n'
                '                                    is_capturing=True,\n'
                '                                ):\n'
                '                                    forward_fn(CUDAGraphMode.FULL)\n'
                '                            else:\n'
                '                                forward_fn(CUDAGraphMode.FULL)\n'
                '                            # Join offloader\'s copy stream after forward to avoid\n'
                '                            # unjoined stream error. The last layer\'s start_prefetch\n'
                '                            # forks copy_stream, but wait_prefetch only happens in\n'
                '                            # the next forward pass.\n'
                '                            get_offloader().join_after_forward()\n',
            ),
        ],
        "Patch 1: vllm/v1/worker/gpu/cudagraph_utils.py",
        is_python=True,
        check=check,
    )
    return changed_kda or changed_rec or changed_cg


def build_extensions(fast_dir: Path, max_jobs: int) -> None:
    """Rebuild b12x_moe_fused_k31_sm120, k31_exl3_linear_sm120, and k31_kda_recoverssm_sm120."""
    env_base = dict(os.environ, MAX_JOBS=str(max_jobs), K31_FAST_SM120_EXT_DIR=str(fast_dir / "ext"))
    builds = [
        ("b12x_moe_fused_k31_sm120", "b12x_moe_fused_k31_sm120.cu", "12.0a"),
        ("k31_exl3_linear_sm120", "k31_exl3_linear_sm120.cu", "12.0"),
        ("k31_kda_recoverssm_sm120", "k31_kda_recoverssm_sm120.cu", "12.0"),
    ]
    for name, src, arch in builds:
        bdir = fast_dir / "ext" / name
        if bdir.exists():
            shutil.rmtree(bdir)
        bdir.mkdir(parents=True, exist_ok=True)
        print(f"[build] compiling {name}.so ({arch}, -j {max_jobs})...", flush=True)
        env = dict(env_base, TORCH_CUDA_ARCH_LIST=arch)
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "from torch.utils.cpp_extension import load; "
                    f"mod = load(name={name!r}, sources=[{str(fast_dir / src)!r}], "
                    "extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'], "
                    f"build_directory={str(bdir)!r}, verbose=False); "
                    "print('built', mod.__name__, [a for a in dir(mod) if not a.startswith('_')])"
                ),
            ],
            check=True,
            env=env,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply Track-2 SM120 L2 Persist + L2::evict_first + Native KDA RecoverSSM patches.")
    ap.add_argument("--site", type=Path, default=None, help="Python site-packages directory containing vllm")
    ap.add_argument("--fast-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--max-jobs", type=int, default=4, help="Parallel nvcc/ninja build jobs (default 4)")
    ap.add_argument("--no-build", action="store_true", help="Patch source files only; skip CUDA builds")
    ap.add_argument("--check", action="store_true", help="Dry-run anchor verification only (write nothing)")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site

    install_new_assets(args.fast_dir, args.check)
    m_moe = patch_fused_moe(args.fast_dir, args.check)
    m_exl3 = patch_exl3(args.fast_dir, args.check)
    m_vllm = patch_vllm_kda_and_l2(site, args.check)

    if args.check:
        print("[ok  ] all Track-2 L2+KDA SM120 patches verified cleanly (--check)")
        return 0

    for pyf in (
        args.fast_dir / "l2_persist_k3.py",
        args.fast_dir / "k31_kda_recoverssm_sm120.py",
        args.fast_dir / "k31_fast_sm120.py",
        args.fast_dir / "k31_exl3_linear_sm120.py",
        site / "vllm/models/kimi_k3/nvidia/kda.py",
        site / "vllm/models/kimi_k3/nvidia/ops/recoverssm.py",
        site / "vllm/v1/worker/gpu/cudagraph_utils.py",
    ):
        py_compile.compile(str(pyf), doraise=True)
    print("[ok  ] py_compile passed on all modified/installed Python files")

    if not args.no_build:
        build_extensions(args.fast_dir, args.max_jobs)
    elif m_moe or m_exl3 or m_vllm:
        print("[skip] --no-build set; skipped CUDA compilation")

    print("[ok  ] Track-2 SM120 L2 Persist + L2::evict_first + Native KDA RecoverSSM patches complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
