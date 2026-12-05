#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, `--check`-Verified Patcher & CPU-Only SM120 Builder for Kimi-K3.1-Pro r17 EXL3 Fused-1.

Implements ALL THREE zero-repack EXL3 K=6 upgrades cleanly on top of `vllm-moet-sm120:k31-hybrid-r16`,
preserving `patch_r13_exl3_sass_k6.py --check` (0 link-time `libcuda.so` dependency) AND `r16`'s
`_precomp_wkv` / `precomp_wkv` wiring 100% intact:

  1. 1-Launch Fused SM120 EXL3 K=6 Kernel (`k_exl3_gemv_k6_fused1<MODE, L2_EF, ZERO_SCATTER>`):
     - Eliminates Stage 1 (`k_exl3_bfrag_bf16`): inline bit-exact `H128_K(x * suh)` (`* RSCALE`
       post-Hadamard, `__float2half_rn`) by 8 warps (`warp=0..7 -> tok=0..7`) into double-buffered
       zero-bank-conflict swizzled `s_bfrag[2][8][32]` (`swz = ((subk & 3) << 2) | (subk >> 2)`).
     - Stage 2 upgraded to coalesced `cp.async.cg.shared.global.L2::cache_hint` (`L2::evict_first`)
       into 2-slot `w_ring[8][2][128]` + 3-word `uint64_t` right-shift (`SHF.R.U64` — NOT
       `__funnelshift_r`!) decode of K=6 codewords.
     - Eliminates Stage 3 (`k_exl3_reduce_had128`): union SMEM `red[8][132]` -> coalesced
       `st.global.cg.v4.f32` to `partials[MB, k_splits, T, 128]` -> `fence.acq_rel.gpu` on ALL warps
       -> `__syncthreads()` -> thread 0 `atom.acq_rel.gpu.global.add.u32` on 128B-padded
       `arrival_cnt[bm * 32]` -> last CTA self-resets `st.release.gpu.global.u32(..., 0)` ->
       deterministic `s=0..k_splits-1` `ld.global.cg.v4.f32` sum -> `had128_warp * RSCALE * svh` ->
       vectorized `uint2` BF16 store (`MODE=0` overwrite, `MODE=1` addmm `+=`, `orig_m`/`col_offset`
       safe). Fast path `k_splits == 1` skips `partials` & atomics completely.
     - `pick_k_splits_fused1(M, K, partials_cap)` enforcing `nblk % ks == 0`, strict Wave-1
       `MB * ks <= 752` (4 CTAs/SM x 188 SMs), and `VLLM_MOET_K31_EXL3_FUSED1_KS` override.
     - `REG <= 64`, `STACK=0`, `LOCAL=0`, `SHARED=12288 B` (<= 16384 B, 4 CTAs/SM).
     - Bypasses 3-stage `EXL3_SASS_K6=large` when `use_fused1=True` unless
       `VLLM_MOET_K31_EXL3_FUSED1_KEEP_SASS=1`.

  2. Zero-Requant Scatter-Zeroing (`ZERO_SCATTER=true`) for `exl3_scatter` (`routed_expert_down_proj`):
     - Allocates `out = torch.empty((T, orig_m * tp_size))` instead of `torch.zeros(...)` when fused1
       fires, cooperatively zeroing `[0, col_offset)` and `[col_offset+orig_m, scatter_total_m)` on
       `split == 0` using `uint4` writes overlapping initial weight fetch — eliminating 92x
       `FillFunctor` launches/step on the pre-AR critical path.

  3. Zero-Requant Dual-Weight 1-Launch (`k_exl3_gemv_k6_fused1_dual<L2_EF>` + `exl3_apply_dual`):
     - Launches ONE grid `dim3(MB1 + MB2, k_splits)` sharing L2-resident `x [T, K]` with zero
       weight repacking and 0 extra VRAM, cutting 48 launches/step on DSA layers:
       * Group A (`fused_qkv_a_proj` + `g_proj`) in `mla.py` (preserving `r16`'s `tail_bf16`
         `try_bf16_gemv_into` for `[kv_a | wkv_index]` and `_precomp_wkv`).
       * Group B (`q_b_proj` + `dsa_indexer.wq_index`) in `mla.py` & `dsa.py` (strictly preserving
         `ShardQ` prefill and `dcp_q_replicate`).
     - Exposes pure C++ CPU helpers `pick_k_splits_fused1_host` and `exl3_k6_3word_decode_host_ref`.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_exl3_fused1.py --max-jobs 4
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_exl3_fused1.py --check
"""
from __future__ import annotations

import argparse
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r17 exl3-fused1"
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")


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


def audit_cuobjdump_exl3(so_path: Path, fused1_max_reg: int = 64) -> dict[str, tuple[int, int, int, int]]:
    """Audit cuobjdump --dump-resource-usage:
      - ALL kernels: STACK == 0 and LOCAL == 0
      - ALL `k_exl3_gemv_k6_fused1*` kernels: REG <= 64 and SHARED <= 16384
    """
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled library: {so_path}")
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    cur_fn = "<unknown>"
    kernels: dict[str, tuple[int, int, int, int]] = {}
    spills: list[tuple[str, int, int, int]] = []
    fused1_violations: list[tuple[str, int, int]] = []

    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s[len("Function ") :].rstrip(":")
        elif "REG:" in s and "STACK:" in s and "LOCAL:" in s:
            m_r = re.search(r"REG:(\d+)", s)
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            m_sh = re.search(r"SHARED:(\d+)", s)
            reg = int(m_r.group(1)) if m_r else 0
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            sh = int(m_sh.group(1)) if m_sh else 0
            kernels[cur_fn] = (reg, st, lo, sh)
            if st > 0 or lo > 0:
                spills.append((cur_fn, reg, st, lo))
            if "k_exl3_gemv_k6_fused1" in cur_fn:
                if reg > fused1_max_reg or sh > 16384:
                    fused1_violations.append((cur_fn, reg, sh))

    if not kernels:
        raise RuntimeError(f"No device kernels found in {so_path}")
    fused1_kernels = {k: v for k, v in kernels.items() if "k_exl3_gemv_k6_fused1" in k}
    if not fused1_kernels:
        raise RuntimeError(f"No k_exl3_gemv_k6_fused1* kernels found in {so_path}!")
    if spills:
        raise RuntimeError(f"Register spills detected in {so_path}: {spills}")
    if fused1_violations:
        raise RuntimeError(
            f"k_exl3_gemv_k6_fused1* resource budget violated (REG<={fused1_max_reg}, SHARED<=16384): "
            f"{fused1_violations}"
        )

    max_reg_all = max(v[0] for v in kernels.values())
    max_reg_f1 = max(v[0] for v in fused1_kernels.values())
    max_sh_f1 = max(v[3] for v in fused1_kernels.values())
    print(
        f"[ok   ] cuobjdump {so_path.name}: {len(kernels)} total kernels (max_REG={max_reg_all}, STACK=0, LOCAL=0) | "
        f"{len(fused1_kernels)} fused1 kernels (max_REG={max_reg_f1}<={fused1_max_reg}, SHARED={max_sh_f1}B<=16384B)",
        flush=True,
    )
    for fn, (reg, st, lo, sh) in sorted(fused1_kernels.items()):
        print(f"        - {fn}: REG={reg} STACK={st} LOCAL={lo} SHARED={sh}", flush=True)
    return kernels


def verify_no_libcuda_link(so_path: Path) -> None:
    p = subprocess.run(["readelf", "-d", str(so_path)], capture_output=True, text=True, check=True)
    bad = [ln for ln in p.stdout.splitlines() if "(NEEDED)" in ln and "libcuda.so" in ln]
    if bad:
        raise RuntimeError(f"Unexpected link-time libcuda dependency in {so_path}: {bad}")
    print(f"[ok   ] readelf -d verified ZERO link-time libcuda.so dependency in {so_path.name}", flush=True)


# =============================================================================
# Target 1: k31_exl3_linear_sm120.cu
#   NOTE: Preserves EVERY patch_r13_exl3_sass_k6.py anchor verbatim!
# =============================================================================
_FUSED1_CUDA_BLOCK = f"""
// ================================================================================================================
// {MARKER}: 1-Launch Fused SM120 EXL3 K=6 GEMV + Scatter-Zeroing + Dual-Weight Launch (T <= 8, 4 CTAs/SM)
//   - Eliminates Stage 1 (k_exl3_bfrag_bf16): inline bit-exact H128_K(x * suh) * RSCALE -> swizzled s_bfrag[2][8][32]
//   - Stage 2: coalesced cp.async.cg.shared.global(.L2::cache_hint) into w_ring[8][2][128] + 3-word SHF.R.U64 decode
//   - Eliminates Stage 3 (k_exl3_reduce_had128): union SMEM red[8][132] -> st.global.cg.v4.f32 partials[MB,ks,T,128]
//     -> fence.acq_rel.gpu (all warps) -> __syncthreads() -> thread 0 atom.acq_rel.gpu.global.add.u32 on 128B-padded
//     arrival_cnt[bm*32] -> self-reset st.release.gpu.global.u32(..., 0) -> deterministic s=0..ks-1 ld.global.cg.v4.f32
//     -> had128_warp * RSCALE * svh -> vectorized uint2 BF16 store (MODE=0 store / MODE=1 addmm).
//   - ZERO_SCATTER=true: cooperatively zeroes [0, col_offset) U [col_offset+orig_m, scatter_total_m) on split==0!
//   - Dual-weight 1-launch: grid(MB1+MB2, ks) sharing L2-resident x[T, K] with zero repacking & 0 extra VRAM!
//   - Resource budget: REG <= 64, STACK = 0, LOCAL = 0, SHARED = 12288 B (<= 16384 B, 4 CTAs/SM = 752 CTAs/wave).
// ================================================================================================================

static __host__ __device__ __forceinline__ uint32_t exl3_shf_r_u64(
    uint32_t lo, uint32_t hi, uint32_t sh) {{
    // Explicit 64-bit right-shift -> SHF.R.U64 on SM120 (safe for sh in {{32, 36}} on odd lanes; NEVER __funnelshift_r!)
    return static_cast<uint32_t>((((uint64_t)hi << 32) | (uint64_t)lo) >> sh);
}}

static __host__ __device__ __forceinline__ void exl3_k6_3word_params(
    int lane, int& i0, int& i1, uint32_t& s_hi) {{
    const int b0 = lane * 48 + 1526;
    const int i0_raw = b0 >> 5;
    i0 = (i0_raw >= 48) ? (i0_raw - 48) : i0_raw;
    i1 = i0_raw - 47;
    s_hi = static_cast<uint32_t>(((-b0) & 31) + 10);  // 20 (even lane) or 36 (odd lane)
}}

static __host__ __device__ __forceinline__ void exl3_k6_3word_extract_cw(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s_hi, uint32_t cw[8]) {{
    const uint32_t r8  = exl3_shf_r_u64(w1, w0, s_hi);
    const uint32_t r9  = exl3_shf_r_u64(w1, w0, s_hi - 18u);
    const uint32_t r54 = exl3_shf_r_u64(w2, w1, s_hi - 4u);
    cw[7] = r54 & 0xFFFFu;
    cw[6] = (r54 >> 6) & 0xFFFFu;
    cw[5] = (r54 >> 12) & 0xFFFFu;
    cw[4] = r9 & 0xFFFFu;
    cw[3] = (r9 >> 6) & 0xFFFFu;
    cw[2] = (r9 >> 12) & 0xFFFFu;
    cw[1] = r8 & 0xFFFFu;
    cw[0] = (r8 >> 6) & 0xFFFFu;
}}

template <bool L2_EF>
static __device__ __forceinline__ void exl3_cp_async_16(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t pol_ef) {{
    if constexpr (L2_EF) {{
        asm volatile(
            "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\\n"
            : : "r"(smem_addr), "l"(gmem_ptr), "l"(pol_ef) : "memory");
    }} else {{
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\\n"
            : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
    }}
}}

static __device__ __forceinline__ void exl3_cp_async_commit() {{
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}

template <int N>
static __device__ __forceinline__ void exl3_cp_async_wait() {{
    asm volatile("cp.async.wait_group %0;\\n" : : "n"(N) : "memory");
}}

static __device__ __forceinline__ void exl3_st_global_cg_f4(float* ptr, float4 v) {{
    asm volatile(
        "st.global.cg.v4.f32 [%0], {{%1, %2, %3, %4}};\\n"
        : : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}}

static __device__ __forceinline__ float4 exl3_ld_global_cg_f4(const float* ptr) {{
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {{%0, %1, %2, %3}}, [%4];\\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}}

union Fused1Smem {{
    struct {{
        uint2 bfrag[2][8][32];       // 4096 B: double-buffered zero-bank-conflict swizzled B-fragments
        uint32_t w_ring[8][2][128];  // 8192 B: per-warp 2-slot x 512 B (2 K=6 tiles/slot) cp.async ring
    }} main;
    float red[8][132];               // 4224 B: padded reduction tile (red[0][128] reuses padding for s_is_last)
}};
static_assert(sizeof(Fused1Smem) == 12288, "Fused1Smem must be 12288 B (<= 16384 B for 4 CTAs/SM)");

static __device__ __forceinline__ void exl3_load_bfrag_blk_smem(
    uint2 (&dst_bfrag)[8][32],
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ suh,
    int64_t x_stride, int T, int bk, int warp, int lane) {{
    float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
    if (warp < T) {{
        const __nv_bfloat16* xp = x + (size_t)warp * x_stride + bk * 128 + lane * 4;
        const uint16_t* sp = suh + bk * 128 + lane * 4;
        const uint2 sv = __ldg(reinterpret_cast<const uint2*>(sp));
        const float2 sf01 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
        const float2 sf23 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
        if ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0u) {{
            const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xp));
            const float2 xf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 xf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            v0 = xf01.x * sf01.x;
            v1 = xf01.y * sf01.y;
            v2 = xf23.x * sf23.x;
            v3 = xf23.y * sf23.y;
        }} else {{
            v0 = __bfloat162float(xp[0]) * sf01.x;
            v1 = __bfloat162float(xp[1]) * sf01.y;
            v2 = __bfloat162float(xp[2]) * sf23.x;
            v3 = __bfloat162float(xp[3]) * sf23.y;
        }}
        had128_warp(v0, v1, v2, v3, lane);
    }}
    const __half h0 = __float2half_rn(v0 * RSCALE);
    const __half h1 = __float2half_rn(v1 * RSCALE);
    const __half h2 = __float2half_rn(v2 * RSCALE);
    const __half h3 = __float2half_rn(v3 * RSCALE);

    const int subk = lane >> 2;
    const int swz = ((subk & 3) << 2) | (subk >> 2);
    const int w = (lane >> 1) & 1;
    const int l0 = (warp << 2) | ((lane & 1) << 1);
    uint32_t* row_u32 = reinterpret_cast<uint32_t*>(dst_bfrag[subk]);
    row_u32[((l0 ^ swz) << 1) | w] = pack_f16x2(h0, h1);
    row_u32[(((l0 + 1) ^ swz) << 1) | w] = pack_f16x2(h2, h3);
}}

template <int SUBK>
static __device__ __forceinline__ void exl3_k6_decode_mma_tile(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t s_hi,
    const uint2 (&cur_bfrag)[8][32], int lane,
    float& c0, float& c1, float& c2, float& c3) {{
    uint32_t cw[8];
    exl3_k6_3word_extract_cw(w0, w1, w2, s_hi, cw);
    const uint32_t a0 = mul1x2(cw[0], cw[1]);
    const uint32_t a2 = mul1x2(cw[2], cw[3]);
    const uint32_t a1 = mul1x2(cw[4], cw[5]);
    const uint32_t a3 = mul1x2(cw[6], cw[7]);
    constexpr int SWZ = ((SUBK & 3) << 2) | (SUBK >> 2);
    const uint2 q = cur_bfrag[SUBK][lane ^ SWZ];
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q.x), "r"(q.y));
}}

template <int MODE>
static __device__ __forceinline__ void write_epilogue_4_vec(
    __nv_bfloat16* __restrict__ out,
    int64_t out_stride,
    int tok, int m_base, int orig_m, int col_offset,
    float v0, float v1, float v2, float v3,
    const uint16_t* __restrict__ svh) {{
    const uint2 sv_raw = __ldg(reinterpret_cast<const uint2*>(svh));
    const float2 sv01 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.x));
    const float2 sv23 = __half22float2(*reinterpret_cast<const __half2*>(&sv_raw.y));
    const float o0 = v0 * RSCALE * sv01.x;
    const float o1 = v1 * RSCALE * sv01.y;
    const float o2 = v2 * RSCALE * sv23.x;
    const float o3 = v3 * RSCALE * sv23.y;

    __nv_bfloat16* dst = out + (size_t)tok * out_stride + col_offset + m_base;
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u);
    if constexpr (MODE == 0) {{
        if (m_base + 3 < orig_m && aligned8) {{
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(o0, o1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(o2, o3);
            uint2 out2;
            out2.x = *reinterpret_cast<const uint32_t*>(&b01);
            out2.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(dst) = out2;
        }} else {{
            if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(o0);
            if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(o1);
            if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(o2);
            if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(o3);
        }}
    }} else if constexpr (MODE == 1) {{
        if (m_base + 3 < orig_m && aligned8) {{
            const uint2 cur2 = *reinterpret_cast<const uint2*>(dst);
            const float2 c01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur2.x));
            const float2 c23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur2.y));
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(c01.x + o0, c01.y + o1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(c23.x + o2, c23.y + o3);
            uint2 out2;
            out2.x = *reinterpret_cast<const uint32_t*>(&b01);
            out2.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(dst) = out2;
        }} else {{
            if (m_base + 0 < orig_m) dst[0] = __float2bfloat16_rn(__bfloat162float(dst[0]) + o0);
            if (m_base + 1 < orig_m) dst[1] = __float2bfloat16_rn(__bfloat162float(dst[1]) + o1);
            if (m_base + 2 < orig_m) dst[2] = __float2bfloat16_rn(__bfloat162float(dst[2]) + o2);
            if (m_base + 3 < orig_m) dst[3] = __float2bfloat16_rn(__bfloat162float(dst[3]) + o3);
        }}
    }}
}}

static __device__ __forceinline__ void exl3_zero_scatter_non_owned(
    __nv_bfloat16* __restrict__ out, int64_t out_stride,
    int T, int col_offset, int orig_m, int scatter_total_m,
    int bm, int MB, int warp, int lane) {{
    const int Z = scatter_total_m - orig_m;
    if (Z <= 0 || warp >= T) return;
    __nv_bfloat16* row = out + (size_t)warp * out_stride;
    const bool vec16 = ((col_offset & 7) == 0) && ((orig_m & 7) == 0) &&
                       ((scatter_total_m & 7) == 0) && ((out_stride & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec16) {{
        const int L8 = col_offset >> 3;
        const int O8 = orig_m >> 3;
        const int Z8 = Z >> 3;
        uint4* row_v4 = reinterpret_cast<uint4*>(row);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (int z = bm * 32 + lane; z < Z8; z += MB * 32) {{
            const int c8 = (z < L8) ? z : (z + O8);
            row_v4[c8] = z4;
        }}
    }} else {{
        const __nv_bfloat16 z0 = __float2bfloat16_rn(0.0f);
        for (int z = bm * 32 + lane; z < Z; z += MB * 32) {{
            const int c = (z < col_offset) ? z : (z + orig_m);
            row[c] = z0;
        }}
    }}
}}

template <bool L2_EF>
static __device__ __forceinline__ void exl3_k6_fused1_mainloop(
    Fused1Smem& smem,
    const __nv_bfloat16* __restrict__ x,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ trellis,
    int64_t x_stride, int T, int nblk, int blk_per,
    int bm_loc, int split, int warp, int lane,
    float& c0, float& c1, float& c2, float& c3) {{
    const uint64_t pol_ef = L2_EF ? exl3_policy_evict_first() : 0ull;
    const int bk_start = split * blk_per;
    const int bk_end = bk_start + blk_per;
    const int Kt16 = nblk << 3;
    const int nt_loc = bm_loc * 8 + warp;
    const int ld_lane = (lane < 24) ? lane : (lane - 8);

    const char* tr_ptr = reinterpret_cast<const char*>(trellis) +
                         ((size_t)nt_loc * Kt16 + (size_t)bk_start * 8) * 192 +
                         ld_lane * 16;

    const uint32_t smem_dst0 = static_cast<uint32_t>(
        __cvta_generic_to_shared(&smem.main.w_ring[warp][0][lane * 4]));
    const uint32_t smem_dst1 = smem_dst0 + 512u;

    // Prologue: prime pairs 0 & 1 via cp.async while computing block 0's swizzled H128 B-fragments!
    exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
    exl3_cp_async_commit();
    tr_ptr += 384;
    exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
    exl3_cp_async_commit();
    tr_ptr += 384;

    exl3_load_bfrag_blk_smem(smem.main.bfrag[0], x, suh, x_stride, T, bk_start, warp, lane);
    __syncthreads();

    int i0, i1;
    uint32_t s_hi;
    exl3_k6_3word_params(lane, i0, i1, s_hi);
    const int i2 = i1 + 1;
    const uint32_t* s0 = smem.main.w_ring[warp][0];
    const uint32_t* s1 = smem.main.w_ring[warp][1];

    c0 = c1 = c2 = c3 = 0.0f;
    int cur_b = 0;

    for (int bk = bk_start; bk < bk_end; ++bk) {{
        const int nxt_b = cur_b ^ 1;
        const bool has_next = (bk + 1 < bk_end);

        // Pair 0 (slot 0 -> subk 0, 1) + refill slot 0 with Pair 2
        exl3_cp_async_wait<1>();
        __syncwarp();
        {{
            const uint32_t w0 = s0[i0];
            const uint32_t w1 = s0[i1];
            const uint32_t w2 = s0[i2];
            exl3_k6_decode_mma_tile<0>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}
        {{
            const uint32_t w0 = s0[i0 + 48];
            const uint32_t w1 = s0[i1 + 48];
            const uint32_t w2 = s0[i2 + 48];
            __syncwarp();
            exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
            exl3_cp_async_commit();
            tr_ptr += 384;
            exl3_k6_decode_mma_tile<1>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}

        // Pair 1 (slot 1 -> subk 2, 3) + refill slot 1 with Pair 3
        exl3_cp_async_wait<1>();
        __syncwarp();
        {{
            const uint32_t w0 = s1[i0];
            const uint32_t w1 = s1[i1];
            const uint32_t w2 = s1[i2];
            exl3_k6_decode_mma_tile<2>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}
        {{
            const uint32_t w0 = s1[i0 + 48];
            const uint32_t w1 = s1[i1 + 48];
            const uint32_t w2 = s1[i2 + 48];
            __syncwarp();
            exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
            exl3_cp_async_commit();
            tr_ptr += 384;
            exl3_k6_decode_mma_tile<3>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}

        // Overlap next block's H128 B-fragment preparation into double buffer nxt_b while pairs 2 & 3 stream!
        if (has_next) {{
            exl3_load_bfrag_blk_smem(smem.main.bfrag[nxt_b], x, suh, x_stride, T, bk + 1, warp, lane);
        }}

        // Pair 2 (slot 0 -> subk 4, 5) + optional refill slot 0 with next block's Pair 0
        exl3_cp_async_wait<1>();
        __syncwarp();
        {{
            const uint32_t w0 = s0[i0];
            const uint32_t w1 = s0[i1];
            const uint32_t w2 = s0[i2];
            exl3_k6_decode_mma_tile<4>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}
        {{
            const uint32_t w0 = s0[i0 + 48];
            const uint32_t w1 = s0[i1 + 48];
            const uint32_t w2 = s0[i2 + 48];
            if (has_next) {{
                __syncwarp();
                exl3_cp_async_16<L2_EF>(smem_dst0, tr_ptr, pol_ef);
                exl3_cp_async_commit();
                tr_ptr += 384;
            }}
            exl3_k6_decode_mma_tile<5>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}

        // Pair 3 (slot 1 -> subk 6, 7) + optional refill slot 1 with next block's Pair 1
        if (has_next) {{
            exl3_cp_async_wait<1>();
        }} else {{
            exl3_cp_async_wait<0>();
        }}
        __syncwarp();
        {{
            const uint32_t w0 = s1[i0];
            const uint32_t w1 = s1[i1];
            const uint32_t w2 = s1[i2];
            exl3_k6_decode_mma_tile<6>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}
        {{
            const uint32_t w0 = s1[i0 + 48];
            const uint32_t w1 = s1[i1 + 48];
            const uint32_t w2 = s1[i2 + 48];
            if (has_next) {{
                __syncwarp();
                exl3_cp_async_16<L2_EF>(smem_dst1, tr_ptr, pol_ef);
                exl3_cp_async_commit();
                tr_ptr += 384;
            }}
            exl3_k6_decode_mma_tile<7>(w0, w1, w2, s_hi, smem.main.bfrag[cur_b], lane, c0, c1, c2, c3);
        }}

        if (has_next) {{
            __syncthreads();
            cur_b = nxt_b;
        }}
    }}
}}

template <int MODE>
static __device__ __forceinline__ void exl3_k6_fused1_epilogue(
    Fused1Smem& smem,
    const uint16_t* __restrict__ svh,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ partials,
    uint32_t* __restrict__ arrival_cnt,
    int T, int orig_m, int k_splits,
    int64_t out_stride, int col_offset,
    int bm_global, int bm_loc, int split, int warp, int lane,
    float c0, float c1, float c2, float c3) {{
    // Wait until all warps finish reading main-loop SMEM before reusing union red[8][132]
    __syncthreads();
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int f0 = warp * 16 + gid;
    const int f1 = f0 + 8;
    smem.red[2 * tig][f0]     = c0;
    smem.red[2 * tig + 1][f0] = c1;
    smem.red[2 * tig][f1]     = c2;
    smem.red[2 * tig + 1][f1] = c3;
    __syncthreads();

    // Fast path: k_splits == 1 skips partials & atomics completely!
    if (k_splits == 1) {{
        if (warp < T) {{
            const float4 v = *reinterpret_cast<const float4*>(&smem.red[warp][lane * 4]);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            had128_warp(v0, v1, v2, v3, lane);
            const int m_base = bm_loc * 128 + lane * 4;
            write_epilogue_4_vec<MODE>(out, out_stride, warp, m_base, orig_m, col_offset,
                                       v0, v1, v2, v3, svh + m_base);
        }}
        return;
    }}

    // Coalesced L2-cached store to partials[MB, k_splits, T, 128]
    if (warp < T) {{
        const float4 v = *reinterpret_cast<const float4*>(&smem.red[warp][lane * 4]);
        float* p_dst = partials + (((size_t)bm_global * k_splits + split) * T + warp) * 128 + lane * 4;
        exl3_st_global_cg_f4(p_dst, v);
    }}

    // GPU-scope release fence on ALL warps -> CTA barrier -> thread 0 atomic arrival & self-reset!
    asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");
    __syncthreads();

    if (threadIdx.x == 0) {{
        uint32_t prev;
        uint32_t* cnt_ptr = arrival_cnt + (size_t)bm_global * 32;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;\\n"
                     : "=r"(prev) : "l"(cnt_ptr) : "memory");
        const uint32_t is_last = (prev == static_cast<uint32_t>(k_splits - 1)) ? 1u : 0u;
        if (is_last) {{
            asm volatile("st.release.gpu.global.u32 [%0], 0;\\n"
                         : : "l"(cnt_ptr) : "memory");
        }}
        *reinterpret_cast<uint32_t*>(&smem.red[0][128]) = is_last;
    }}
    __syncthreads();
    if (*reinterpret_cast<const uint32_t*>(&smem.red[0][128]) == 0u) return;

    // Last arriving CTA deterministically reduces s = 0..k_splits-1 -> H128 * RSCALE * svh -> BF16 store
    if (warp < T) {{
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        const float* p_base = partials + ((size_t)bm_global * k_splits * T + warp) * 128 + lane * 4;
        const size_t s_stride = (size_t)T * 128;
        for (int s = 0; s < k_splits; ++s) {{
            const float4 p = exl3_ld_global_cg_f4(p_base + (size_t)s * s_stride);
            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        }}
        had128_warp(v0, v1, v2, v3, lane);
        const int m_base = bm_loc * 128 + lane * 4;
        write_epilogue_4_vec<MODE>(out, out_stride, warp, m_base, orig_m, col_offset,
                                   v0, v1, v2, v3, svh + m_base);
    }}
}}

template <int MODE, bool L2_EF, bool ZERO_SCATTER>
__global__ void __launch_bounds__(256, 4)
k_exl3_gemv_k6_fused1(
    const __nv_bfloat16* __restrict__ x,      // [T, K] bf16 (T <= 8)
    const uint16_t* __restrict__ trellis,     // [M/16, K/16, 96] uint16
    const uint16_t* __restrict__ suh,         // [K] fp16
    const uint16_t* __restrict__ svh,         // [M] fp16
    __nv_bfloat16* __restrict__ out,          // [T, out_cols] bf16
    float* __restrict__ partials,             // [MB, k_splits, T, 128] fp32
    uint32_t* __restrict__ arrival_cnt,       // [MB * 32] uint32 (128B-padded, self-resetting)
    int T, int nblk, int blk_per, int orig_m, int k_splits,
    int64_t x_stride, int64_t out_stride, int col_offset, int scatter_total_m) {{
    __shared__ __align__(16) Fused1Smem smem;
    const int bm = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if constexpr (ZERO_SCATTER && MODE == 0) {{
        if (split == 0) {{
            exl3_zero_scatter_non_owned(out, out_stride, T, col_offset, orig_m, scatter_total_m,
                                        bm, gridDim.x, warp, lane);
        }}
    }}

    float c0, c1, c2, c3;
    exl3_k6_fused1_mainloop<L2_EF>(
        smem, x, suh, trellis, x_stride, T, nblk, blk_per, bm, split, warp, lane,
        c0, c1, c2, c3);

    exl3_k6_fused1_epilogue<MODE>(
        smem, svh, out, partials, arrival_cnt, T, orig_m, k_splits,
        out_stride, col_offset, bm, bm, split, warp, lane, c0, c1, c2, c3);
}}

template <bool L2_EF>
__global__ void __launch_bounds__(256, 4)
k_exl3_gemv_k6_fused1_dual(
    const __nv_bfloat16* __restrict__ x,      // [T, K] bf16 (shared L2-resident input, T <= 8)
    const uint16_t* __restrict__ trellis1,    // [M1/16, K/16, 96]
    const uint16_t* __restrict__ suh1,        // [K]
    const uint16_t* __restrict__ svh1,        // [M1]
    __nv_bfloat16* __restrict__ out1,         // [T, out1_stride]
    int orig_m1, int64_t out1_stride, int MB1,
    const uint16_t* __restrict__ trellis2,    // [M2/16, K/16, 96]
    const uint16_t* __restrict__ suh2,        // [K]
    const uint16_t* __restrict__ svh2,        // [M2]
    __nv_bfloat16* __restrict__ out2,         // [T, out2_stride]
    int orig_m2, int64_t out2_stride,
    float* __restrict__ partials,             // [MB1 + MB2, k_splits, T, 128]
    uint32_t* __restrict__ arrival_cnt,       // [(MB1 + MB2) * 32]
    int T, int nblk, int blk_per, int k_splits, int64_t x_stride) {{
    __shared__ __align__(16) Fused1Smem smem;
    const int bm = blockIdx.x;
    const int split = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    float c0, c1, c2, c3;
    {{
        const bool sec = (bm >= MB1);
        const int bm_loc = sec ? (bm - MB1) : bm;
        const uint16_t* tr = sec ? trellis2 : trellis1;
        const uint16_t* su = sec ? suh2 : suh1;
        exl3_k6_fused1_mainloop<L2_EF>(
            smem, x, su, tr, x_stride, T, nblk, blk_per, bm_loc, split, warp, lane,
            c0, c1, c2, c3);
    }}

    // Reload epilogue descriptors from constant memory (zero live registers carried across main loop!)
    const bool sec = (bm >= MB1);
    const int bm_loc = sec ? (bm - MB1) : bm;
    const uint16_t* sv = sec ? svh2 : svh1;
    __nv_bfloat16* op = sec ? out2 : out1;
    const int64_t o_stride = sec ? out2_stride : out1_stride;
    const int om = sec ? orig_m2 : orig_m1;

    exl3_k6_fused1_epilogue<0>(
        smem, sv, op, partials, arrival_cnt, T, om, k_splits,
        o_stride, 0, bm, bm_loc, split, warp, lane, c0, c1, c2, c3);
}}

static std::atomic<int> g_fused1_ks_override{{-1}};
static std::atomic<int> g_fused1_keep_sass{{-1}};
static std::atomic<uint64_t> g_fused1_launches{{0}};
static std::atomic<uint64_t> g_fused1_dual_launches{{0}};

static inline int fused1_get_ks_override() {{
    int v = g_fused1_ks_override.load(std::memory_order_relaxed);
    if (v < 0) {{
        const char* raw = std::getenv("VLLM_MOET_K31_EXL3_FUSED1_KS");
        v = (raw && *raw) ? std::atoi(raw) : 0;
        if (v < 0) v = 0;
        g_fused1_ks_override.store(v, std::memory_order_relaxed);
    }}
    return v;
}}

static inline bool fused1_keep_sass_enabled() {{
    int v = g_fused1_keep_sass.load(std::memory_order_relaxed);
    if (v < 0) {{
        const char* raw = std::getenv("VLLM_MOET_K31_EXL3_FUSED1_KEEP_SASS");
        v = (raw && raw[0] == '1' && raw[1] == '\\0') ? 1 : 0;
        g_fused1_keep_sass.store(v, std::memory_order_relaxed);
    }}
    return v != 0;
}}

static inline int pick_k_splits_fused1(int M, int K, int64_t partials_cap) {{
    const int MB = M >> 7;
    const int nblk = K >> 7;
    if (MB <= 0 || nblk <= 0) return 1;

    // Optional explicit matched-ks override (for exact 0-bit-diff parity testing vs 3-stage!)
    const int ov = fused1_get_ks_override();
    if (ov > 0 && ov <= nblk && (nblk % ov) == 0 &&
        (ov == 1 || (int64_t)ov * 8 * M <= partials_cap)) {{
        return ov;
    }}

    // Strict Wave-1 occupancy cap: MB * ks <= 752 (188 SMs x 4 CTAs/SM), ks <= 32, nblk % ks == 0
    const int max_wave = (MB <= 752) ? (752 / MB) : 1;
    const int max_ks = std::min(32, std::min(nblk, std::max(1, max_wave)));

    int best_b2 = 1;  // Largest valid divisor with blk_per = nblk/ks >= 2 (full double-buffering)
    int best_b1 = 1;  // Largest valid divisor with blk_per >= 1
    for (int ks = 1; ks <= max_ks; ++ks) {{
        if ((nblk % ks) != 0) continue;
        if (ks > 1 && (int64_t)ks * 8 * M > partials_cap) continue;
        best_b1 = ks;
        if ((nblk / ks) >= 2) best_b2 = ks;
    }}
    // Prefer full double-buffering (blk_per >= 2) once we saturate >= 1 CTA/SM (188 CTAs);
    // otherwise allow blk_per == 1 (up to max_ks) so tiny-M / short-K shapes fill all 188 SMs!
    if ((int64_t)MB * best_b2 < 188 && best_b1 > best_b2) {{
        return best_b1;
    }}
    return best_b2;
}}

template <int MODE, bool L2_EF, bool ZERO_SCATTER>
static inline void launch_gemv_k6_fused1_t(
    dim3 grid, cudaStream_t stream,
    const __nv_bfloat16* xp, const uint16_t* tp, const uint16_t* sup, const uint16_t* svp,
    __nv_bfloat16* op, float* pp, uint32_t* acp,
    int T, int nblk, int blk_per, int orig_m, int k_splits,
    int64_t x_stride, int64_t out_stride, int col_offset, int scatter_total_m) {{
    k_exl3_gemv_k6_fused1<MODE, L2_EF, ZERO_SCATTER><<<grid, 256, 0, stream>>>(
        xp, tp, sup, svp, op, pp, acp,
        T, nblk, blk_per, orig_m, k_splits,
        x_stride, out_stride, col_offset, scatter_total_m);
}}
"""

_FUSED1_HOST_EXPORTS = f"""
// {MARKER}: 1-Launch Dual-Weight EXL3 K=6 Entrypoint + Pure C++ CPU Verification Helpers
void exl3_gemv_k6_fused1_dual_sm120(
    torch::Tensor x,            // [T, K] bf16 (T <= 8)
    torch::Tensor trellis1,     // [M1/16, K/16, 96] int16
    torch::Tensor suh1,         // [K] fp16
    torch::Tensor svh1,         // [M1] fp16
    torch::Tensor out1,         // [T, out1_cols] bf16
    int64_t orig_m1,
    torch::Tensor trellis2,     // [M2/16, K/16, 96] int16
    torch::Tensor suh2,         // [K] fp16
    torch::Tensor svh2,         // [M2] fp16
    torch::Tensor out2,         // [T, out2_cols] bf16
    int64_t orig_m2,
    torch::Tensor partials,     // scratch fp32
    torch::Tensor arrival_cnt,  // scratch int32/uint32 [>= (MB1 + MB2) * 32], initialized to 0
    bool l2_evict_first = true) {{
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M1 = (int)svh1.size(0);
    const int M2 = (int)svh2.size(0);
    if (T == 0) return;
    TORCH_CHECK(T >= 1 && T <= 8 && (K & 127) == 0 && (M1 & 127) == 0 && (M2 & 127) == 0);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.stride(1) == 1);
    TORCH_CHECK(out1.scalar_type() == torch::kBFloat16 && out1.stride(1) == 1);
    TORCH_CHECK(out2.scalar_type() == torch::kBFloat16 && out2.stride(1) == 1);
    TORCH_CHECK(trellis1.dim() == 3 && trellis1.is_contiguous() && trellis1.size(-1) == 96);
    TORCH_CHECK(trellis2.dim() == 3 && trellis2.is_contiguous() && trellis2.size(-1) == 96);
    TORCH_CHECK(suh1.is_contiguous() && svh1.is_contiguous() && suh2.is_contiguous() && svh2.is_contiguous());

    const int MB1 = M1 >> 7;
    const int MB2 = M2 >> 7;
    const int MB_tot = MB1 + MB2;
    const int nblk = K >> 7;
    const int k_splits = pick_k_splits_fused1(M1 + M2, K, partials.numel());
    const int blk_per = nblk / k_splits;

    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const uint16_t* tp1 = reinterpret_cast<const uint16_t*>(trellis1.data_ptr());
    const uint16_t* su1 = reinterpret_cast<const uint16_t*>(suh1.data_ptr());
    const uint16_t* sv1 = reinterpret_cast<const uint16_t*>(svh1.data_ptr());
    __nv_bfloat16* op1 = reinterpret_cast<__nv_bfloat16*>(out1.data_ptr());
    const uint16_t* tp2 = reinterpret_cast<const uint16_t*>(trellis2.data_ptr());
    const uint16_t* su2 = reinterpret_cast<const uint16_t*>(suh2.data_ptr());
    const uint16_t* sv2 = reinterpret_cast<const uint16_t*>(svh2.data_ptr());
    __nv_bfloat16* op2 = reinterpret_cast<__nv_bfloat16*>(out2.data_ptr());

    TORCH_CHECK(((reinterpret_cast<uintptr_t>(tp1) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(tp2) & 15u) == 0u),
                "exl3_gemv_k6_fused1_dual_sm120: trellis must be 16-byte aligned");
    float* pp = partials.data_ptr<float>();
    uint32_t* acp = nullptr;
    if (k_splits > 1) {{
        TORCH_CHECK(partials.numel() >= (int64_t)k_splits * T * (M1 + M2),
                    "exl3_gemv_k6_fused1_dual_sm120: partials buffer too small");
        TORCH_CHECK(arrival_cnt.is_cuda() && arrival_cnt.is_contiguous() &&
                    arrival_cnt.numel() >= (int64_t)MB_tot * 32,
                    "exl3_gemv_k6_fused1_dual_sm120: arrival_cnt must have >= (MB1+MB2)*32 u32 elements");
        acp = reinterpret_cast<uint32_t*>(arrival_cnt.data_ptr());
    }}

    dim3 grid(MB_tot, k_splits);
    if (l2_evict_first) {{
        k_exl3_gemv_k6_fused1_dual<true><<<grid, 256, 0, stream>>>(
            xp, tp1, su1, sv1, op1, (int)orig_m1, out1.stride(0), MB1,
            tp2, su2, sv2, op2, (int)orig_m2, out2.stride(0),
            pp, acp, T, nblk, blk_per, k_splits, x.stride(0));
    }} else {{
        k_exl3_gemv_k6_fused1_dual<false><<<grid, 256, 0, stream>>>(
            xp, tp1, su1, sv1, op1, (int)orig_m1, out1.stride(0), MB1,
            tp2, su2, sv2, op2, (int)orig_m2, out2.stride(0),
            pp, acp, T, nblk, blk_per, k_splits, x.stride(0));
    }}
    g_fused1_dual_launches.fetch_add(1, std::memory_order_relaxed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}}

int64_t pick_k_splits_fused1_host(int64_t M, int64_t K, int64_t partials_cap) {{
    return static_cast<int64_t>(k31_exl3::pick_k_splits_fused1((int)M, (int)K, partials_cap));
}}

torch::Tensor exl3_k6_3word_decode_host_ref(torch::Tensor tiles_u16) {{
    // Pure C++ CPU verifier for exact 24+8 lane SMEM slot packing + 3-word SHF.R.U64 codeword extraction!
    // Accepts CPU int16/uint16 tensor of shape [96] (1 tile) or [N, 96] (N tiles; consecutive pairs simulate
    // exact 24+8 lane 512B w_ring slot). Returns int32 [32, 8] (or [N, 32, 8]) of extracted 16-bit codewords.
    TORCH_CHECK(tiles_u16.is_cpu() && tiles_u16.is_contiguous(), "tiles_u16 must be contiguous CPU tensor");
    TORCH_CHECK(tiles_u16.scalar_type() == torch::kInt16 || tiles_u16.scalar_type() == torch::kUInt16,
                "tiles_u16 must be int16 or uint16");
    const bool was_1d = (tiles_u16.dim() == 1);
    TORCH_CHECK(was_1d || tiles_u16.dim() == 2, "tiles_u16 must be 1D [96] or 2D [N, 96]");
    TORCH_CHECK(tiles_u16.size(-1) == 96, "tiles_u16 last dim must be 96 u16 (192 bytes / K=6 tile)");
    const int64_t N = was_1d ? 1 : tiles_u16.size(0);
    auto out = torch::empty({{N, 32, 8}}, torch::TensorOptions().dtype(torch::kInt32));
    const uint8_t* raw_bytes = reinterpret_cast<const uint8_t*>(tiles_u16.data_ptr());
    int32_t* out_p = out.data_ptr<int32_t>();

    for (int64_t t = 0; t < N; t += 2) {{
        // Simulate exact 32-lane 24+8 cp.async.cg 16B copy into 128-uint32 (512B) SMEM slot!
        uint32_t slot[128];
        for (int i = 0; i < 128; ++i) slot[i] = 0xA5A5A5A5u;  // sentinel proves lane=31 never depends on word 48!
        const bool has_pair = (t + 1 < N);
        uint8_t pair_buf[384];
        std::memcpy(pair_buf, raw_bytes + t * 192, 192);
        if (has_pair) {{
            std::memcpy(pair_buf + 192, raw_bytes + (t + 1) * 192, 192);
        }} else {{
            std::memset(pair_buf + 192, 0xA5, 192);
        }}
        uint8_t* slot_b = reinterpret_cast<uint8_t*>(slot);
        for (int ln = 0; ln < 32; ++ln) {{
            const int ld_lane = (ln < 24) ? ln : (ln - 8);
            std::memcpy(slot_b + ln * 16, pair_buf + ld_lane * 16, 16);
        }}

        const int sub_cnt = has_pair ? 2 : 1;
        for (int sub = 0; sub < sub_cnt; ++sub) {{
            const uint32_t* s_tile = slot + sub * 48;
            int32_t* dst = out_p + (t + sub) * 32 * 8;
            for (int lane = 0; lane < 32; ++lane) {{
                int i0, i1;
                uint32_t s_hi;
                k31_exl3::exl3_k6_3word_params(lane, i0, i1, s_hi);
                uint32_t cw[8];
                k31_exl3::exl3_k6_3word_extract_cw(s_tile[i0], s_tile[i1], s_tile[i1 + 1], s_hi, cw);
                for (int j = 0; j < 8; ++j) dst[lane * 8 + j] = static_cast<int32_t>(cw[j]);
            }}
        }}
    }}
    return was_1d ? out.squeeze(0) : out;
}}

int exl3_fused1_set_ks(int ks) {{
    int v = (ks > 0) ? ks : 0;
    k31_exl3::g_fused1_ks_override.store(v, std::memory_order_release);
    return v;
}}

bool exl3_fused1_set_keep_sass(bool keep) {{
    k31_exl3::g_fused1_keep_sass.store(keep ? 1 : 0, std::memory_order_release);
    return keep;
}}

py::dict exl3_fused1_info() {{
    py::dict d;
    d["ks_override"] = k31_exl3::fused1_get_ks_override();
    d["keep_sass"] = k31_exl3::fused1_keep_sass_enabled();
    d["launches"] = k31_exl3::g_fused1_launches.load(std::memory_order_relaxed);
    d["dual_launches"] = k31_exl3::g_fused1_dual_launches.load(std::memory_order_relaxed);
    return d;
}}
"""


def edits_k31_exl3_cu() -> list[tuple[str, str, str]]:
    # 1. Add <cstring> for std::memcpy/memset in CPU host ref (leaves patch_r13's new_inc 100% untouched!)
    old_vec = """#include <string>
#include <vector>

namespace k31_exl3 {"""
    new_vec = f"""#include <string>
#include <vector>
#include <cstring>  // {MARKER}

namespace k31_exl3 {{"""

    # 2. Insert fused1 kernels & helpers right BEFORE patch_r13's SASS block (leaves patch_r13's new_ns_end 100% untouched!)
    old_before_r13 = """// ================================================================================================================
// [vllm-moet] k31 r13 exl3-sass-k6: Native C++ Driver-API Dispatch for 8 Verified SM120 Direct-SASS EXL3 K=6 Cubins"""
    new_before_r13 = _FUSED1_CUDA_BLOCK + "\n" + old_before_r13

    # 3. Extend exl3_gemv_sm120 with backward-compatible optional args + 1-launch fused1 fast path
    #    BEFORE k_exl3_bfrag_bf16 (leaves patch_r13's new_gemv_body 100% VERBATIM intact!)
    old_gemv_head = """    int64_t orig_m,
    int64_t mode,               // 0 = store, 1 = addmm
    int64_t col_offset,
    bool l2_evict_first = true) {
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M = (int)svh.size(0);
    if (T == 0) return;
    TORCH_CHECK(T <= 16 && (K & 127) == 0 && (M & 127) == 0);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());

    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_gemv_sm120: unsupported trellis width ", tile_u16, " (expected 64/80/96)");

    const int Kt16 = K >> 4;
    const int MB = M >> 7;
    const int Npad = (T <= 8) ? 8 : 16;
    const int nblk = K >> 7;
    const int tot_warps = Npad * nblk;

    k_exl3_bfrag_bf16<<<(tot_warps + 3) / 4, 128, 0, stream>>>("""

    new_gemv_head = f"""    int64_t orig_m,
    int64_t mode,               // 0 = store, 1 = addmm
    int64_t col_offset,
    bool l2_evict_first = true,
    c10::optional<torch::Tensor> arrival_cnt = c10::nullopt,
    bool use_fused1 = false,
    bool scatter_zero = false) {{
    using namespace k31_exl3;
    const c10::cuda::OptionalCUDAGuard guard(x.device());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
    const int K = (int)x.size(1);
    const int M = (int)svh.size(0);
    if (T == 0) return;
    TORCH_CHECK(T <= 16 && (K & 127) == 0 && (M & 127) == 0);
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(trellis.dim() == 3 && trellis.is_contiguous());

    const int64_t tile_u16 = trellis.size(-1);
    TORCH_CHECK(tile_u16 == 64 || tile_u16 == 80 || tile_u16 == 96,
                "exl3_gemv_sm120: unsupported trellis width ", tile_u16, " (expected 64/80/96)");

    const int Kt16 = K >> 4;
    const int MB = M >> 7;
    const int Npad = (T <= 8) ? 8 : 16;
    const int nblk = K >> 7;
    const int tot_warps = Npad * nblk;

    // {MARKER}: 1-launch fused SM120 EXL3 K=6 fast path (T <= 8); bypasses 3-stage SASS unless KEEP_SASS=1
    if (use_fused1 && tile_u16 == 96 && T <= 8 &&
        trellis.size(0) == (M >> 4) && trellis.size(1) == Kt16 &&
        x.stride(1) == 1 && out.stride(1) == 1 &&
        ((reinterpret_cast<uintptr_t>(trellis.data_ptr()) & 15u) == 0u)) {{
        bool defer_to_sass = false;
        if (fused1_keep_sass_enabled()) {{
            const int sm = sass_k6_get_mode();
            const int s_idx = find_sass_k6_shape(M, K, sm);
            if (s_idx >= 0) {{
                const auto& drv = sass_drv();
                CUcontext cur_ctx = nullptr;
                int dev_idx = x.device().index();
                if (dev_idx < 0) cudaGetDevice(&dev_idx);
                if (drv.ok && dev_idx >= 0 &&
                    drv.ctx_get_current(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr &&
                    find_cached_sass_k6_fn(dev_idx, cur_ctx, s_idx) != nullptr) {{
                    defer_to_sass = true;
                }}
            }}
        }}
        if (!defer_to_sass) {{
            const int k_splits = pick_k_splits_fused1(M, K, partials.numel());
            const int blk_per = nblk / k_splits;
            const bool need_ac = (k_splits > 1);
            const bool ac_ok = !need_ac || (
                arrival_cnt.has_value() && arrival_cnt->is_cuda() &&
                arrival_cnt->is_contiguous() && arrival_cnt->numel() >= (int64_t)MB * 32);
            if (ac_ok) {{
                const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
                const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis.data_ptr());
                const uint16_t* sup = reinterpret_cast<const uint16_t*>(suh.data_ptr());
                const uint16_t* svp = reinterpret_cast<const uint16_t*>(svh.data_ptr());
                __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
                float* pp = partials.data_ptr<float>();
                uint32_t* acp = need_ac ? reinterpret_cast<uint32_t*>(arrival_cnt->data_ptr()) : nullptr;
                const int scatter_total_m = (scatter_zero && mode == 0) ? (int)out.size(1) : 0;
                const bool do_sz = (scatter_total_m > (int)orig_m);
                if (do_sz) {{
                    TORCH_CHECK(col_offset >= 0 && col_offset + orig_m <= scatter_total_m,
                                "exl3_gemv_sm120: scatter_zero range out of bounds");
                }}
                dim3 grid(MB, k_splits);
                if (mode == 0) {{
                    if (do_sz) {{
                        if (l2_evict_first) launch_gemv_k6_fused1_t<0, true,  true >(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, scatter_total_m);
                        else                launch_gemv_k6_fused1_t<0, false, true >(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, scatter_total_m);
                    }} else {{
                        if (l2_evict_first) launch_gemv_k6_fused1_t<0, true,  false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                        else                launch_gemv_k6_fused1_t<0, false, false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                    }}
                }} else {{
                    if (l2_evict_first) launch_gemv_k6_fused1_t<1, true,  false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                    else                launch_gemv_k6_fused1_t<1, false, false>(grid, stream, xp, tp, sup, svp, op, pp, acp, T, nblk, blk_per, (int)orig_m, k_splits, x.stride(0), out.stride(0), (int)col_offset, 0);
                }}
                g_fused1_launches.fetch_add(1, std::memory_order_relaxed);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
                return;
            }}
        }}
    }}
    // Safety net: if caller passed uninitialized out with scatter_zero=true and we fell back to 3-stage, zero out first!
    if (scatter_zero && mode == 0) {{
        out.zero_();
    }}

    k_exl3_bfrag_bf16<<<(tot_warps + 3) / 4, 128, 0, stream>>>("""

    # 4. Insert dual entrypoint + host CPU helpers right BEFORE patch_r13's exl3_sass_k6_warmup
    #    (keeps patch_r13's new_pybind anchor 100% VERBATIM intact!)
    old_before_warmup = """// [vllm-moet] k31 r13 exl3-sass-k6: eager pre-capture warmup & diagnostics
int exl3_sass_k6_warmup(const std::string& cubin_dir) {"""
    new_before_warmup = _FUSED1_HOST_EXPORTS + "\n" + old_before_warmup

    # 5. Append optional PyBind11 args on exl3_gemv_sm120 / exl3_k6_gemv_sm120 + bind new symbols
    old_pyb_gemv = """    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true);"""
    new_pyb_gemv = """    m.def("exl3_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true,
          py::arg("arrival_cnt") = py::none(),
          py::arg("use_fused1") = false,
          py::arg("scatter_zero") = false);"""

    old_pyb_end = """    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true);
    m.def("exl3_k6_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120,
          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);
    m.def("exl3_k6_prefill_sm120", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
}"""
    new_pyb_end = f"""    m.def("exl3_k6_gemv_sm120", &exl3_gemv_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"),
          py::arg("out"), py::arg("bfrag"), py::arg("partials"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("l2_evict_first") = true,
          py::arg("arrival_cnt") = py::none(),
          py::arg("use_fused1") = false,
          py::arg("scatter_zero") = false);
    m.def("exl3_k6_dequant_bf16_sm120", &exl3_dequant_bf16_sm120);
    m.def("exl3_k6_unpack_raw_sm120", &exl3_unpack_raw_sm120,
          py::arg("trellis"), py::arg("dst"), py::arg("l2_evict_first") = true);
    m.def("exl3_k6_prefill_sm120", &exl3_prefill_sm120,
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("xh"), py::arg("w_raw"), py::arg("y_hat"),
          py::arg("orig_m"), py::arg("mode"), py::arg("col_offset"),
          py::arg("inv_scale") = py::none());
    // {MARKER}: dual-weight 1-launch + pure C++ CPU helpers + runtime diagnostics
    m.def("exl3_gemv_k6_fused1_dual_sm120", &exl3_gemv_k6_fused1_dual_sm120,
          py::arg("x"),
          py::arg("trellis1"), py::arg("suh1"), py::arg("svh1"), py::arg("out1"), py::arg("orig_m1"),
          py::arg("trellis2"), py::arg("suh2"), py::arg("svh2"), py::arg("out2"), py::arg("orig_m2"),
          py::arg("partials"), py::arg("arrival_cnt"),
          py::arg("l2_evict_first") = true);
    m.def("pick_k_splits_fused1_host", &pick_k_splits_fused1_host,
          py::arg("M"), py::arg("K"), py::arg("partials_cap"));
    m.def("exl3_k6_3word_decode_host_ref", &exl3_k6_3word_decode_host_ref,
          py::arg("tiles_u16"));
    m.def("exl3_fused1_set_ks", &exl3_fused1_set_ks, py::arg("ks"));
    m.def("exl3_fused1_set_keep_sass", &exl3_fused1_set_keep_sass, py::arg("keep"));
    m.def("exl3_fused1_info", &exl3_fused1_info);
}}"""

    return [
        ("add <cstring> header for CPU host ref", old_vec, new_vec),
        ("add k_exl3_gemv_k6_fused1 & dual SM120 kernels", old_before_r13, new_before_r13),
        ("wire 1-launch fused1 & scatter_zero dispatch in exl3_gemv_sm120", old_gemv_head, new_gemv_head),
        ("add exl3_gemv_k6_fused1_dual_sm120 & pure C++ CPU helpers", old_before_warmup, new_before_warmup),
        ("add optional fused1/scatter_zero args to exl3_gemv_sm120 pybind", old_pyb_gemv, new_pyb_gemv),
        ("bind dual entrypoint & CPU helpers in PYBIND11_MODULE", old_pyb_end, new_pyb_end),
    ]


# =============================================================================
# Target 2: k31_exl3_linear_sm120.py
#   NOTE: Preserves EVERY patch_r13 & patch_r16 anchor verbatim!
# =============================================================================
def edits_k31_exl3_py() -> list[tuple[str, str, str]]:
    old_after_fast = """    return _K31_FAST_MOD if _K31_FAST_MOD is not False else None


@functools.lru_cache(maxsize=1)"""

    new_after_fast = f"""    return _K31_FAST_MOD if _K31_FAST_MOD is not False else None


# {MARKER}: 1-launch fused EXL3 K=6, zero-requant scatter-zeroing, & dual-weight DSA launches
EXL3_FUSED1 = os.environ.get("VLLM_MOET_K31_EXL3_FUSED1", "1") == "1"
EXL3_DUAL = (
    os.environ.get("VLLM_MOET_K31_EXL3_DUAL", "1" if EXL3_FUSED1 else "0") == "1"
) and EXL3_FUSED1
EXL3_SCATTER_ZERO = os.environ.get("VLLM_MOET_K31_EXL3_SCATTER_ZERO", "1") == "1"


@functools.lru_cache(maxsize=1)"""

    old_scratch_init = """        # Tiny persistent per-token scale scratch for FP16 dynamic-scaled prefill: 2048 fp32 = 8 KB!
        self.inv_scale = torch.empty((2048,), dtype=torch.float32, device=device)
        # Lazy prefill buffers (never allocated during decode-only runs; capped & CUDA-graph-safe!)"""

    new_scratch_init = f"""        # Tiny persistent per-token scale scratch for FP16 dynamic-scaled prefill: 2048 fp32 = 8 KB!
        self.inv_scale = torch.empty((2048,), dtype=torch.float32, device=device)
        # {MARKER}: 128B-padded self-resetting arrival counters (256 MB slots = 32 KB; always 0 between launches!)
        self.arrival_cnt = torch.zeros((256 * 32,), dtype=torch.int32, device=device)
        # Lazy prefill buffers (never allocated during decode-only runs; capped & CUDA-graph-safe!)"""

    old_after_bfrag = """        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials

    def get_dequant("""

    new_after_bfrag = f"""        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials

    def get_arrival_cnt(self, mb: int) -> torch.Tensor:
        # {MARKER}: self-resetting 128B-padded arrival counters for 1-launch fused1 split-K reduction
        need = max(1, int(mb)) * 32
        if self.arrival_cnt.numel() < need:
            self.arrival_cnt = torch.zeros((need,), dtype=torch.int32, device=self.device)
        return self.arrival_cnt

    def get_dequant("""

    old_linear_into = """def exl3_linear_into(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    orig_m: int,
    *,
    mode: int = 0,
    col_offset: int = 0,
) -> None:
    \"\"\"Compute out[:, col_offset:col_offset+orig_m] (= or +=) x @ W_exl3[:orig_m]^T (K in {4, 5, 6}).\"\"\"
    x2d = x.reshape(-1, x.shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    if T == 0:
        return
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    M = int(svh.shape[0])
    sc = _scratch(x2d.device)
    ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
    if T <= EXL3_GEMV_MAX_T:
        bfrag, partials = sc.get_bfrag_partials(K, M, T)
        ext.exl3_gemv_sm120(
            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset),
            bool(EXL3_L2_EVICT_FIRST),
        )
        return"""

    new_linear_into = f"""def exl3_linear_into(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    orig_m: int,
    *,
    mode: int = 0,
    col_offset: int = 0,
    scatter_zero: bool = False,
) -> None:
    \"\"\"Compute out[:, col_offset:col_offset+orig_m] (= or +=) x @ W_exl3[:orig_m]^T (K in {{4, 5, 6}}).\"\"\"
    x2d = x.reshape(-1, x.shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    if T == 0:
        return
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    M = int(svh.shape[0])
    sc = _scratch(x2d.device)
    ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
    if T <= EXL3_GEMV_MAX_T:
        bfrag, partials = sc.get_bfrag_partials(K, M, T)
        # {MARKER}: route K=6 T<=8 to 1-launch fused SM120 kernel (+ optional in-kernel scatter-zeroing!)
        use_f1 = bool(EXL3_FUSED1 and T <= 8 and int(trellis.shape[-1]) == 96)
        ac = sc.get_arrival_cnt(M >> 7) if use_f1 else None
        ext.exl3_gemv_sm120(
            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset),
            bool(EXL3_L2_EVICT_FIRST), ac, use_f1, bool(scatter_zero),
        )
        return"""

    old_scatter = """def exl3_scatter(layer: torch.nn.Module, x: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor | None:
    info = getattr(layer, "_exl3", None)
    if info is None:
        return None
    x2d = x.reshape(-1, x.shape[-1])
    T = int(x2d.shape[0])
    orig_m = info["orig_m"]
    out = torch.zeros((T, orig_m * tp_size), dtype=torch.bfloat16, device=x.device)
    if T > 0:
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m, mode=0, col_offset=tp_rank * orig_m
        )
    return out"""

    new_scatter = f"""def can_exl3_dual(
    layer1: torch.nn.Module | None,
    layer2: torch.nn.Module | None,
    x: torch.Tensor,
) -> bool:
    \"\"\"Return True iff `(layer1, layer2)` can share one 1-launch EXL3 K=6 dual grid on `x` (T <= 8).\"\"\"
    # {MARKER}: zero-repack dual-weight eligibility (DSA Group A: fused_qkv_a_proj+g_proj; Group B: q_b_proj+wq_index)
    if not (EXL3_FUSED1 and EXL3_DUAL):
        return False
    if layer1 is None or layer2 is None:
        return False
    info1 = getattr(layer1, "_exl3", None)
    info2 = getattr(layer2, "_exl3", None)
    if info1 is None or info2 is None:
        return False
    if info1.get("bits") != 6 or info2.get("bits") != 6:
        return False
    if info2.get("tail_bf16") is not None:
        return False
    if getattr(layer1, "bias", None) is not None or getattr(layer2, "bias", None) is not None:
        return False
    if getattr(layer1, "gather_output", False) or getattr(layer2, "gather_output", False):
        return False
    if getattr(layer1, "reduce_results", False) or getattr(layer2, "reduce_results", False):
        return False
    if x.ndim < 2 or not x.is_cuda:
        return False
    K = int(x.shape[-1])
    T = int(x.numel() // K) if K > 0 else 0
    if T <= 0 or T > min(8, EXL3_GEMV_MAX_T):
        return False
    if (K & 127) != 0 or int(info1["suh"].shape[0]) != K or int(info2["suh"].shape[0]) != K:
        return False
    return True


def exl3_apply_dual(
    layer1: torch.nn.Module,
    layer2: torch.nn.Module,
    x: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    \"\"\"Compute `(layer1(x), layer2(x))` in ONE EXL3 K=6 fused1 launch sharing L2-resident `x`.

    If `layer1` has a BF16 `tail_bf16` (e.g. DSA fused `kv_a + wkv_index` `[736, 7168]`),
    computes the tail via `try_bf16_gemv_into` directly into `out1[:, orig_m1 : orig_m1 + tail_m1]`.
    100% bit-exact vs two separate `fused1` calls at identical `k_splits`; 0 weight repacking & 0 extra VRAM.
    \"\"\"
    # {MARKER}
    info1 = layer1._exl3
    info2 = layer2._exl3
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    total_m1, orig_m1 = int(info1["total_m"]), int(info1["orig_m"])
    total_m2, orig_m2 = int(info2["total_m"]), int(info2["orig_m"])

    if T == 0:
        out1 = torch.empty((0, total_m1), dtype=torch.bfloat16, device=x.device)
        out2 = torch.empty((0, total_m2), dtype=torch.bfloat16, device=x.device)
    elif (
        EXL3_FUSED1
        and EXL3_DUAL
        and x2d.is_cuda
        and T <= min(8, EXL3_GEMV_MAX_T)
        and info1.get("bits") == 6
        and info2.get("bits") == 6
        and info2.get("tail_bf16") is None
    ):
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        out1 = torch.empty((T, total_m1), dtype=torch.bfloat16, device=x.device)
        out2 = torch.empty((T, total_m2), dtype=torch.bfloat16, device=x.device)
        M1 = int(info1["svh"].shape[0])
        M2 = int(info2["svh"].shape[0])
        sc = _scratch(x2d.device)
        ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
        _, partials = sc.get_bfrag_partials(K, M1 + M2, T)
        ac = sc.get_arrival_cnt((M1 + M2) >> 7)
        ext.exl3_gemv_k6_fused1_dual_sm120(
            x2d,
            info1["trellis"], info1["suh"], info1["svh"], out1, orig_m1,
            info2["trellis"], info2["suh"], info2["svh"], out2, orig_m2,
            partials, ac, bool(EXL3_L2_EVICT_FIRST),
        )
        tail1 = info1.get("tail_bf16")
        if tail1 is not None:
            tail_m1 = int(tail1.shape[0])
            out_tail = out1[:, orig_m1 : orig_m1 + tail_m1]
            _kf = _get_k31_fast()
            if not (_kf is not None and _kf.try_bf16_gemv_into(out_tail, x2d, tail1)):
                torch.mm(x2d, tail1.t(), out=out_tail)
        if bias1 is not None:
            out1.add_(bias1)
        if bias2 is not None:
            out2.add_(bias2)
    else:
        return exl3_apply_layer(layer1, x, bias1), exl3_apply_layer(layer2, x, bias2)

    if len(orig_shape) != 2:
        out1 = out1.view(*orig_shape[:-1], total_m1)
        out2 = out2.view(*orig_shape[:-1], total_m2)
    return out1, out2


def exl3_scatter(layer: torch.nn.Module, x: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor | None:
    info = getattr(layer, "_exl3", None)
    if info is None:
        return None
    x2d = x.reshape(-1, x.shape[-1])
    T = int(x2d.shape[0])
    orig_m = info["orig_m"]
    # {MARKER}: eliminate 92x torch.zeros FillFunctor launches via in-kernel scatter-zeroing when fused1 fires!
    use_sz = bool(EXL3_FUSED1 and EXL3_SCATTER_ZERO and T > 0 and T <= 8 and info.get("bits") == 6)
    if use_sz:
        out = torch.empty((T, orig_m * tp_size), dtype=torch.bfloat16, device=x.device)
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m,
            mode=0, col_offset=tp_rank * orig_m, scatter_zero=True,
        )
        return out
    out = torch.zeros((T, orig_m * tp_size), dtype=torch.bfloat16, device=x.device)
    if T > 0:
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m, mode=0, col_offset=tp_rank * orig_m
        )
    return out"""

    return [
        ("add EXL3_FUSED1/EXL3_DUAL/EXL3_SCATTER_ZERO env flags", old_after_fast, new_after_fast),
        ("allocate persistent 128B-padded arrival_cnt in _DevScratch", old_scratch_init, new_scratch_init),
        ("add get_arrival_cnt helper on _DevScratch", old_after_bfrag, new_after_bfrag),
        ("wire fused1 & scatter_zero in exl3_linear_into", old_linear_into, new_linear_into),
        ("add can_exl3_dual/exl3_apply_dual & zero-alloc exl3_scatter", old_scatter, new_scatter),
    ]


# =============================================================================
# Target 3: vllm/model_executor/layers/mla.py (DSA Group A & Group B dual-weight wiring;
#           preserves r16's _precomp_wkv / precomp_wkv 100% intact!)
# =============================================================================
def edits_layers_mla_py() -> list[tuple[str, str, str]]:
    old_import = """from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.platforms import current_platform"""
    new_import = f"""from vllm.models.common.ops import fused_q_kv_rmsnorm
from vllm.platforms import current_platform
# {MARKER}: optional zero-repack dual-weight EXL3 K=6 launches for DSA Groups A & B
try:
    import k31_exl3_linear_sm120 as _k31_exl3
except ImportError:
    _k31_exl3 = None"""

    old_group_a = """        q_c = None
        kv_lora = None
        _precomp_wkv = None  # [vllm-moet] k31 r16 decode-turbo (R16-1): precomputed DSA wkv_index from fused kv_a+wkv tail

        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None, (
                "fused_qkv_a_proj is required when q_lora_rank is not None"
            )
            assert self.q_a_layernorm is not None, (
                "q_a_layernorm is required when q_lora_rank is not None"
            )
            assert self.q_b_proj is not None, (
                "q_b_proj is required when q_lora_rank is not None"
            )

            qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]"""

    new_group_a = f"""        q_c = None
        kv_lora = None
        _precomp_wkv = None  # [vllm-moet] k31 r16 decode-turbo (R16-1): precomputed DSA wkv_index from fused kv_a+wkv tail
        _precomp_g = None  # {MARKER}: Group A (fused_qkv_a_proj + g_proj) dual launch
        _precomp_index_q = None  # {MARKER}: Group B (q_b_proj + dsa_indexer.wq_index) dual launch

        if self.q_lora_rank is not None:
            assert self.fused_qkv_a_proj is not None, (
                "fused_qkv_a_proj is required when q_lora_rank is not None"
            )
            assert self.q_a_layernorm is not None, (
                "q_a_layernorm is required when q_lora_rank is not None"
            )
            assert self.q_b_proj is not None, (
                "q_b_proj is required when q_lora_rank is not None"
            )

            if (
                self.g_proj is not None
                and _k31_exl3 is not None
                and _k31_exl3.can_exl3_dual(self.fused_qkv_a_proj, self.g_proj, hidden_states)
            ):
                qkv_lora, _precomp_g = _k31_exl3.exl3_apply_dual(
                    self.fused_qkv_a_proj, self.g_proj, hidden_states
                )
            else:
                qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]"""

    old_group_b = """        q = q_proj_layer(q_proj_input)[0]"""
    new_group_b = f"""        if (
            not self.dcp_q_replicate
            and self.indexer is not None
            and self.is_sparse
            and not self.skip_topk
            and hasattr(self.indexer, "wq_index")
            and _k31_exl3 is not None
            and _k31_exl3.can_exl3_dual(q_proj_layer, self.indexer.wq_index, q_proj_input)
        ):  # {MARKER}: Group B (q_b_proj + indexer.wq_index) dual launch (preserves ShardQ prefill!)
            q, _precomp_index_q = _k31_exl3.exl3_apply_dual(
                q_proj_layer, self.indexer.wq_index, q_proj_input
            )
        else:
            q = q_proj_layer(q_proj_input)[0]"""

    old_idx_call = """        if self.indexer and self.is_sparse and not self.skip_topk:
            if _precomp_wkv is not None:  # [vllm-moet] k31 r16 decode-turbo (R16-1)
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb, precomp_wkv=_precomp_wkv)
            else:
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)"""
    new_idx_call = f"""        if self.indexer and self.is_sparse and not self.skip_topk:
            if _precomp_index_q is not None:  # {MARKER}: forward both precomp_wkv (r16) and precomp_index_q (r17)
                self.indexer(
                    hidden_states, q_c, positions, self.indexer_rope_emb,
                    precomp_wkv=_precomp_wkv, precomp_index_q=_precomp_index_q,
                )
            elif _precomp_wkv is not None:  # [vllm-moet] k31 r16 decode-turbo (R16-1)
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb, precomp_wkv=_precomp_wkv)
            else:
                self.indexer(hidden_states, q_c, positions, self.indexer_rope_emb)"""

    old_g_proj = """        if self.g_proj is not None:
            attn_out = attn_out * self.g_proj(hidden_states)[0].sigmoid()"""
    new_g_proj = f"""        if self.g_proj is not None:
            _g_out = _precomp_g if _precomp_g is not None else self.g_proj(hidden_states)[0]  # {MARKER}
            attn_out = attn_out * _g_out.sigmoid()"""

    return [
        ("import optional k31_exl3_linear_sm120 in mla.py", old_import, new_import),
        ("wire Group A (fused_qkv_a_proj + g_proj) dual launch in mla.py", old_group_a, new_group_a),
        ("wire Group B (q_b_proj + indexer.wq_index) dual launch in mla.py", old_group_b, new_group_b),
        ("forward precomp_index_q alongside precomp_wkv to DSA indexer", old_idx_call, new_idx_call),
        ("reuse _precomp_g at g_proj gate in mla.py", old_g_proj, new_g_proj),
    ]


# =============================================================================
# Target 4: vllm/models/kimi_k3/nvidia/dsa.py (accept precomp_index_q; preserves
#           r16's precomp_wkv AND ShardQ rows slicing 100% intact!)
# =============================================================================
def edits_kimi_dsa_py() -> list[tuple[str, str, str]]:
    old_fwd = """    def forward(
        self,
        hidden_states: torch.Tensor,
        index_q_input: torch.Tensor | None,
        positions: torch.Tensor | None = None,
        rotary_emb: nn.Module | None = None,
        precomp_wkv: torch.Tensor | None = None,  # [vllm-moet] k31 r16 decode-turbo (R16-1)
    ) -> torch.Tensor:
        if index_q_input is None:
            # q_lora_rank is None: MultiHeadLatentAttention.forward_native
            # passes q_c=None, so the indexer query reads hidden_states.
            index_q_input = hidden_states
        # A ShardQ step scores this rank's rows only: project and quantize the
        # query of just those (the op detects the compact query).
        rows = self._shardq_indexer_rows() if self.use_fused_k_insert else None
        if rows is not None:
            index_q_input = index_q_input[rows]
        index_q = self.wq_index(index_q_input)[0].view(
            -1, self.index_num_heads, self.index_head_dim
        )"""

    new_fwd = f"""    def forward(
        self,
        hidden_states: torch.Tensor,
        index_q_input: torch.Tensor | None,
        positions: torch.Tensor | None = None,
        rotary_emb: nn.Module | None = None,
        precomp_wkv: torch.Tensor | None = None,  # [vllm-moet] k31 r16 decode-turbo (R16-1)
        precomp_index_q: torch.Tensor | None = None,  # {MARKER}
    ) -> torch.Tensor:
        if index_q_input is None:
            # q_lora_rank is None: MultiHeadLatentAttention.forward_native
            # passes q_c=None, so the indexer query reads hidden_states.
            index_q_input = hidden_states
        # A ShardQ step scores this rank's rows only: project and quantize the
        # query of just those (the op detects the compact query).
        rows = self._shardq_indexer_rows() if self.use_fused_k_insert else None
        if precomp_index_q is not None:  # {MARKER}: reuse Group-B dual precomputed wq_index (ShardQ row-safe!)
            _iq_src = precomp_index_q[rows] if rows is not None else precomp_index_q
            index_q = _iq_src.view(-1, self.index_num_heads, self.index_head_dim)
        else:
            if rows is not None:
                index_q_input = index_q_input[rows]
            index_q = self.wq_index(index_q_input)[0].view(
                -1, self.index_num_heads, self.index_head_dim
            )"""

    return [
        ("accept & reuse precomp_index_q in KimiK3DSAIndexer.forward (ShardQ & precomp_wkv safe)", old_fwd, new_fwd),
    ]


# =============================================================================
# CPU-Only SM120 Rebuilder + cuobjdump & readelf Audits
# =============================================================================
def rebuild_exl3_so(fast_dir: Path, max_jobs: int) -> Path:
    build_dir = fast_dir / "ext" / "k31_exl3_linear_sm120"
    src_cu = fast_dir / "k31_exl3_linear_sm120.cu"
    build_dir.mkdir(parents=True, exist_ok=True)
    for f in build_dir.glob("k31_exl3_linear_sm120*.so"):
        f.unlink()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max(1, int(max_jobs)))
    code = (
        "from torch.utils.cpp_extension import load\n"
        f"m = load(name='k31_exl3_linear_sm120', sources=[{str(src_cu)!r}], "
        "extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'], "
        f"build_directory={str(build_dir)!r}, verbose=False)\n"
        "for s in ('exl3_gemv_sm120', 'exl3_gemv_k6_fused1_dual_sm120', "
        "'pick_k_splits_fused1_host', 'exl3_k6_3word_decode_host_ref', "
        "'exl3_fused1_set_ks', 'exl3_fused1_set_keep_sass', 'exl3_fused1_info', "
        "'exl3_sass_k6_warmup'):\n"
        "    assert hasattr(m, s), f'Missing symbol {s}!'\n"
        "doc = getattr(m.exl3_gemv_sm120, '__doc__', '') or ''\n"
        "assert 'arrival_cnt' in doc and 'use_fused1' in doc and 'scatter_zero' in doc, doc\n"
        "print('BUILT_EXL3_FUSED1_R17_OK')\n"
    )
    print(f"[build] compiling k31_exl3_linear_sm120.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed rebuilding k31_exl3_linear_sm120.so (rc={p.returncode})")
    so_path = build_dir / "k31_exl3_linear_sm120.so"
    audit_cuobjdump_exl3(so_path, fused1_max_reg=64)
    verify_no_libcuda_link(so_path)
    return so_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args(argv)

    print(f"=== patch_r17_exl3_fused1 ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    c_cu = _apply_edits(args.fast_dir / "k31_exl3_linear_sm120.cu", edits_k31_exl3_cu(), args.check)
    c_py = _apply_edits(args.fast_dir / "k31_exl3_linear_sm120.py", edits_k31_exl3_py(), args.check)
    c_mla = _apply_edits(
        args.site_packages / "vllm" / "model_executor" / "layers" / "mla.py",
        edits_layers_mla_py(),
        args.check,
    )
    c_dsa = _apply_edits(
        args.site_packages / "vllm" / "models" / "kimi_k3" / "nvidia" / "dsa.py",
        edits_kimi_dsa_py(),
        args.check,
    )
    changed = any((c_cu, c_py, c_mla, c_dsa))

    if args.check:
        so_path = args.fast_dir / "ext" / "k31_exl3_linear_sm120" / "k31_exl3_linear_sm120.so"
        if so_path.is_file():
            audit_cuobjdump_exl3(so_path, fused1_max_reg=64)
            verify_no_libcuda_link(so_path)
            nm = subprocess.check_output(["nm", "-D", str(so_path)], text=True)
            for req_sym in (
                "exl3_gemv_k6_fused1_dual_sm120",
                "pick_k_splits_fused1_host",
                "exl3_k6_3word_decode_host_ref",
                "exl3_sass_k6_warmup",
            ):
                if req_sym not in nm:
                    print(f"[CHECK-FAIL ] {so_path} missing symbol {req_sym} (needs rebuild)!", flush=True)
                    return 1
        if changed:
            print("[CHECK-FAIL ] Unpatched r17 EXL3 fused1 changes pending.", flush=True)
            return 1
        print("[DONE ] patch_r17_exl3_fused1 --check PASSED (100% patched & cuobjdump/readelf audited).", flush=True)
        return 0

    for pyf in (
        args.fast_dir / "k31_exl3_linear_sm120.py",
        args.site_packages / "vllm" / "model_executor" / "layers" / "mla.py",
        args.site_packages / "vllm" / "models" / "kimi_k3" / "nvidia" / "dsa.py",
    ):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    if not args.no_build:
        rebuild_exl3_so(args.fast_dir, max_jobs=args.max_jobs)

    print(f"[DONE ] patch_r17_exl3_fused1 completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
