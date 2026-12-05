#!/usr/bin/env python3
"""Idempotent, `--check`-Verified Patcher & CPU-Only SM120 Builder for Kimi-K3.1-Pro r17
EXL3 MoE Decode 3-Fusion Suite (Fusion 1 + Fusion 2 + Fusion 3).

100% Opt-In Contract:
  - Controlled by `VLLM_MOET_K31_EXL3_MOE_FUSED3` (default `"0"` = 100% untouched r16 behavior!).
  - Optional fine-grained override:
      * `VLLM_MOET_K31_EXL3_MOE_FUSED_UP_ACT` (`"1"` / `"0"` / unset = auto from SM120 REG<=64 gate)

All 3 Fusions (`6 -> 3` launches/layer, `-276` launches/step; automatic `6 -> 4` safe fallback if
`up_act` ever exceeds `REG:64` or spills on SM120):
  1. Fusion 1 (`k31_wide_build_and_stage_in_k3k4_kernel` in `libk31_exl3_moe_sm120.so`, sm_120a):
     - Replicated L2-broadcast O(N log N) bitonic sort (1-warp shuffle sort for T<=2, 4-warp for T<=8),
       (e, t) dedup, coalesced metadata writes, pre-sorted ascending `tok_src`, and active-row-only
       in-CTA H128(x * up_suh) -> `up_bfrag` (-92 launches/step, 0 E=896 scans, 0 atomics).
  2. Fusion 2 (`k31_exl3_moe_up_act_k3k4_kernel` in `libk31_exl3_moe_sm120.so`, sm_120a):
     - Self-resetting partner-handoff epilogue (`act_done[e*3 + bm]`) fusing `up_k3k4 + act_situ_bfrag`
       (-92 launches/step), strictly gated on `REG <= 64, STACK == 0, LOCAL == 0`.
  3. Fusion 3 (`wait_inject_split_reduce_add_exl3_kernel<<<T, 256>>>` in `moet_cpu_tier_cuda_k31_tp8.so`, sm_120):
     - Concurrent split-warp kernel (Warp 0 spins on EPYC ack while Warps 1-7 = 224 threads sum EXL3
       `c_down` into zero-bank-conflict `s_acc[8][448]`, then all 256 threads add `W_dyn`/`pcie`/`cpu`
       and unconditionally write `output[t]`), folding `out_det_gather` (-92 launches/step) +
       `wait_inject_split_reduce_add_exl3_host_ref` pure C++ CPU reference.
     - Preserves 100% of `patch_r14_decode_fast.py --check` AND `patch_r16_decode_turbo.py --check`!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_exl3_moe_fusion.py --max-jobs 4
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_exl3_moe_fusion.py --check
"""
from __future__ import annotations

import argparse
import ctypes
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r17 exl3-moe-fusion"
DEFAULT_CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
_THIS_DIR = Path(__file__).resolve().parent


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
            raise RuntimeError(f"Anchor mismatch in {path} for '{desc}': expected snippet not found.")
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1).")
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def parse_cuobjdump_resource_usage(so_path: Path) -> list[dict[str, int | str]]:
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled library: {so_path}")
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    records: list[dict[str, int | str]] = []
    cur_fn = "<unknown>"
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s[len("Function "):].rstrip(":")
        elif "STACK:" in s and "LOCAL:" in s:
            m_r = re.search(r"REG:(\d+)", s)
            m_st = re.search(r"STACK:(\d+)", s)
            m_sh = re.search(r"SHARED:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            records.append(
                {
                    "name": cur_fn,
                    "reg": int(m_r.group(1)) if m_r else 0,
                    "stack": int(m_st.group(1)) if m_st else 0,
                    "shared": int(m_sh.group(1)) if m_sh else 0,
                    "local": int(m_lo.group(1)) if m_lo else 0,
                }
            )
    if not records:
        raise RuntimeError(f"No device kernels found in {so_path}")
    return records


def audit_cuobjdump(
    so_path: Path,
    per_kernel_reg_limits: dict[str, int] | None = None,
    required_substrings: tuple[str, ...] = (),
) -> list[dict[str, int | str]]:
    recs = parse_cuobjdump_resource_usage(so_path)
    spills = [r for r in recs if int(r["stack"]) > 0 or int(r["local"]) > 0]
    if spills:
        raise RuntimeError(f"Non-zero register spills in {so_path}: {spills}")
    for sub in required_substrings:
        if not any(sub in str(r["name"]) for r in recs):
            raise RuntimeError(f"Expected kernel matching {sub!r} missing in {so_path}")
    if per_kernel_reg_limits:
        for sub, lim in per_kernel_reg_limits.items():
            matched = [r for r in recs if sub in str(r["name"])]
            for r in matched:
                if int(r["reg"]) > lim:
                    raise RuntimeError(
                        f"Kernel {r['name']} in {so_path.name} exceeded REG limit: REG={r['reg']} > {lim}"
                    )
    max_reg = max(int(r["reg"]) for r in recs)
    print(
        f"[ok   ] cuobjdump {so_path.name}: {len(recs)} kernels, max_REG={max_reg}, STACK=0, LOCAL=0",
        flush=True,
    )
    return recs


# =============================================================================
# Target 1: cpu_tier_cuda.cu (Fusion 3: wait_inject_split_reduce_add_exl3 + host_ref)
#   Anchored cleanly AFTER staging_bytes() and INSIDE PYBIND11_MODULE after wait_inject_split
#   so 100% of patch_r14_decode_fast.py and patch_r16_decode_turbo.py anchors stay untouched!
# =============================================================================
_FUSED_EXL3_REDUCE_CU = f"""

// ---- {MARKER} (Fusion 3): Concurrent Split-Warp EXL3 c_down Gather + CPU-Tier Reduce ----
// Folds k31_wide_out_det_gather_kernel into wait_inject_split_reduce_add_exl3_kernel<<<T, 256>>> (-92 launches/step!):
//   - Prologue (tid < 16): loads n_exl3 = min(tok_cnt[t], 16) and pre-sorted ascending s_exl3_rows[0..15]
//   - Concurrent Split-Warp Phase:
//       * Warp 0 (tid == 0): spins on EPYC ack->step == step, checks ack->status, builds s_ptrs[0..n_src-1]
//       * Warps 1-7 (tid >= 32 -> 224 threads = 448/2 exact!): sums c_down[s_exl3_rows[0..n_exl3-1]] in FP32
//         into bank-conflict-free s_acc[8][448] (14,336 B) in parallel with Warp 0's EPYC spin!
//   - Epilogue (all 256 threads): loads s_acc, adds s_ptrs[0..n_src-1] in deterministic j=0..15 order,
//     converts to BF16, and ALWAYS writes output[t] (even when n_src == 0!).
namespace {{

__global__ void __launch_bounds__(256, 4)
wait_inject_split_reduce_add_exl3_kernel(
    const CpuTierAck* __restrict__ ack,
    const CpuTierRequest* __restrict__ req,
    const uint16_t* __restrict__ staging,
    const int* __restrict__ seq_dev,
    __nv_bfloat16* __restrict__ output, int out_stride,
    const uint16_t* __restrict__ route, int route_stride,
    const int32_t* __restrict__ remapped,
    const uint16_t* __restrict__ pcie_route, int pcie_stride,
    const int32_t* __restrict__ remapped_pcie,
    const DecodeSplitPlan* __restrict__ plan,
    const uint16_t* __restrict__ c_down, int c_down_stride,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ tok_src,
    int dyn_slots, int T, int topk, int has_pcie,
    volatile uint32_t* err, long long timeout_ns) {{

    constexpr int kVec8 = CPU_TIER_HID >> 3;  // 448 uint4s (8 bf16 each)
    __shared__ float s_acc[8][kVec8];         // 14,336 B (SoA: zero bank conflicts across 32 lanes!)
    __shared__ int s_n_exl3;
    __shared__ int s_exl3_rows[CPU_TIER_TOPK];
    __shared__ int s_n_src;
    __shared__ int s_cpu_idx[CPU_TIER_TOPK];
    __shared__ const uint16_t* s_ptrs[CPU_TIER_TOPK];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

    // Prologue: load EXL3 count and pre-sorted ascending slot_row indices for token t
    if (tid == 0) {{
        int ne = tok_cnt[t];
        if (ne < 0) ne = 0;
        if (ne > CPU_TIER_TOPK) ne = CPU_TIER_TOPK;
        s_n_exl3 = ne;
    }}
    if (tid < CPU_TIER_TOPK) {{
        s_exl3_rows[tid] = tok_src[(size_t)t * CPU_TIER_TOPK + tid];
    }}
    __syncthreads();

    // Concurrent Split-Warp Phase: Warp 0 spins on EPYC ack while Warps 1-7 (224 thr) sum EXL3 c_down!
    if (tid < 32) {{
        if (tid == 0) {{
            const uint32_t step = (uint32_t)seq_dev[0];
            int n_cpu = 0;
            if (ld_acquire_sys(err) == 0) {{
                const unsigned long long t0 = gtimer();
                bool ok = false;
                for (;;) {{
                    const uint32_t a = ld_acquire_sys(&ack->step);
                    if (a == step) {{ ok = true; break; }}
                    if ((long long)(gtimer() - t0) > timeout_ns) break;
                }}
                if (!ok) {{
                    st_release_sys(err, CPU_TIER_ERR_TIMEOUT);
                }} else if (ack->status != 0) {{
                    st_release_sys(err, 16u + ack->status);
                }} else {{
                    n_cpu = (int)req->n_pairs;
                }}
            }}
            __threadfence_system();

            for (int j = 0; j < CPU_TIER_TOPK; ++j) s_cpu_idx[j] = -1;
            const int row_lo = t * topk;
            const int row_hi = row_lo + topk;
            for (int i = 0; i < n_cpu; ++i) {{
                const int r = (int)req->pairs[i].row;
                if (r >= row_lo && r < row_hi) s_cpu_idx[r - row_lo] = i;
            }}
            int n_src = 0;
            const bool pcie_on = (has_pcie != 0) && (plan != nullptr) && (plan->n_pcie > 0);
            for (int j = 0; j < topk; ++j) {{
                const int p = row_lo + j;
                const int rem = remapped[p];
                if (rem >= 0) {{
                    if (rem < dyn_slots) {{
                        s_ptrs[n_src++] = route + (size_t)p * route_stride;
                    }}
                }} else if (pcie_on && remapped_pcie[p] >= 0) {{
                    s_ptrs[n_src++] = pcie_route + (size_t)p * pcie_stride;
                }} else if (s_cpu_idx[j] >= 0) {{
                    s_ptrs[n_src++] = staging + (size_t)s_cpu_idx[j] * CPU_TIER_HID;
                }}
            }}
            s_n_src = n_src;
        }}
    }} else {{
        const int n_exl3 = s_n_exl3;
        const int wtid = tid - 32;  // 0..223 (exact half of kVec8 = 448!)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {{
            const int v = wtid + pass * 224;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            for (int i = 0; i < n_exl3; ++i) {{
                const uint4 ev = reinterpret_cast<const uint4*>(
                    c_down + (size_t)s_exl3_rows[i] * c_down_stride)[v];
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ev.w));
                a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
                a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
            }}
            s_acc[0][v] = a0; s_acc[1][v] = a1; s_acc[2][v] = a2; s_acc[3][v] = a3;
            s_acc[4][v] = a4; s_acc[5][v] = a5; s_acc[6][v] = a6; s_acc[7][v] = a7;
        }}
    }}
    __syncthreads();
    __threadfence_system();

    // Epilogue (all 256 threads): add s_ptrs[0..n_src-1] onto s_acc and ALWAYS write output[t]
    const int n_src = s_n_src;
    uint4* dst = reinterpret_cast<uint4*>(output + (size_t)t * out_stride);
    for (int v = tid; v < kVec8; v += blockDim.x) {{
        float a0 = s_acc[0][v], a1 = s_acc[1][v], a2 = s_acc[2][v], a3 = s_acc[3][v];
        float a4 = s_acc[4][v], a5 = s_acc[5][v], a6 = s_acc[6][v], a7 = s_acc[7][v];

        for (int i = 0; i < n_src; ++i) {{
            const uint4 sv = reinterpret_cast<const uint4*>(s_ptrs[i])[v];
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
            a0 += f0.x; a1 += f0.y; a2 += f1.x; a3 += f1.y;
            a4 += f2.x; a5 += f2.y; a6 += f3.x; a7 += f3.y;
        }}

        const __nv_bfloat162 o0 = __floats2bfloat162_rn(a0, a1);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(a2, a3);
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(a4, a5);
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(a6, a7);
        uint4 res;
        res.x = *reinterpret_cast<const uint32_t*>(&o0);
        res.y = *reinterpret_cast<const uint32_t*>(&o1);
        res.z = *reinterpret_cast<const uint32_t*>(&o2);
        res.w = *reinterpret_cast<const uint32_t*>(&o3);
        dst[v] = res;
    }}
}}

}}  // namespace

void wait_inject_split_reduce_add_exl3(
    int64_t ack_dev_ptr, int64_t req_dev_ptr, int64_t staging_dev_ptr, torch::Tensor seq_dev,
    torch::Tensor output, torch::Tensor route_output, torch::Tensor remapped,
    torch::Tensor pcie_route, torch::Tensor remapped_pcie, torch::Tensor plan_buf,
    torch::Tensor c_down, torch::Tensor tok_cnt, torch::Tensor tok_src,
    int64_t dyn_slots, int64_t n_tokens, bool has_pcie,
    int64_t err_dev_ptr, int64_t timeout_ns) {{
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kBFloat16 && output.dim() == 2 &&
                output.size(1) == CPU_TIER_HID && output.stride(1) == 1 && (output.stride(0) & 7) == 0);
    TORCH_CHECK(route_output.is_cuda() && route_output.scalar_type() == torch::kBFloat16 && route_output.dim() == 2 &&
                route_output.size(1) == CPU_TIER_HID && route_output.stride(1) == 1 && (route_output.stride(0) & 7) == 0);
    TORCH_CHECK(remapped.is_cuda() && remapped.scalar_type() == torch::kInt32 && remapped.is_contiguous());
    TORCH_CHECK(c_down.is_cuda() && c_down.scalar_type() == torch::kBFloat16 && c_down.is_contiguous() &&
                (c_down.dim() == 2 || c_down.dim() == 3) && c_down.size(-1) == CPU_TIER_HID);
    TORCH_CHECK(tok_cnt.is_cuda() && tok_cnt.scalar_type() == torch::kInt32 && tok_cnt.is_contiguous() &&
                tok_cnt.numel() >= n_tokens);
    TORCH_CHECK(tok_src.is_cuda() && tok_src.scalar_type() == torch::kInt32 && tok_src.is_contiguous() &&
                tok_src.numel() >= n_tokens * CPU_TIER_TOPK);
    TORCH_CHECK(n_tokens >= 0 && n_tokens <= CPU_TIER_MAX_TOKENS && output.size(0) >= n_tokens);
    TORCH_CHECK(remapped.numel() >= n_tokens * CPU_TIER_TOPK);
    const uint16_t* pcie_ptr = nullptr;
    int pcie_stride = CPU_TIER_HID;
    const int32_t* pcie_rem_ptr = nullptr;
    const DecodeSplitPlan* plan_ptr = nullptr;
    if (has_pcie) {{
        TORCH_CHECK(pcie_route.is_cuda() && pcie_route.scalar_type() == torch::kBFloat16 && pcie_route.dim() == 2 &&
                    pcie_route.size(1) == CPU_TIER_HID && pcie_route.stride(1) == 1 && (pcie_route.stride(0) & 7) == 0);
        TORCH_CHECK(remapped_pcie.is_cuda() && remapped_pcie.scalar_type() == torch::kInt32 &&
                    remapped_pcie.is_contiguous() && remapped_pcie.numel() >= n_tokens * CPU_TIER_TOPK);
        TORCH_CHECK(plan_buf.is_cuda() && plan_buf.scalar_type() == torch::kUInt8 &&
                    plan_buf.numel() >= (int64_t)sizeof(DecodeSplitPlan));
        pcie_ptr = reinterpret_cast<const uint16_t*>(pcie_route.data_ptr());
        pcie_stride = (int)pcie_route.stride(0);
        pcie_rem_ptr = remapped_pcie.data_ptr<int32_t>();
        plan_ptr = reinterpret_cast<const DecodeSplitPlan*>(plan_buf.data_ptr<uint8_t>());
    }}
    if (n_tokens == 0) return;
    wait_inject_split_reduce_add_exl3_kernel<<<(int)n_tokens, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const CpuTierAck*)(uintptr_t)ack_dev_ptr, (const CpuTierRequest*)(uintptr_t)req_dev_ptr,
        (const uint16_t*)(uintptr_t)staging_dev_ptr, seq_dev.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), (int)output.stride(0),
        reinterpret_cast<const uint16_t*>(route_output.data_ptr()), (int)route_output.stride(0),
        remapped.data_ptr<int32_t>(),
        pcie_ptr, pcie_stride, pcie_rem_ptr, plan_ptr,
        reinterpret_cast<const uint16_t*>(c_down.data_ptr()), CPU_TIER_HID,
        tok_cnt.data_ptr<int32_t>(), tok_src.data_ptr<int32_t>(),
        (int)dyn_slots, (int)n_tokens, CPU_TIER_TOPK, has_pcie ? 1 : 0,
        (volatile uint32_t*)(uintptr_t)err_dev_ptr, timeout_ns);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}

// Pure C++ host reference mirroring wait_inject_split_reduce_add_exl3_kernel exact partition,
// empty n_exl3/n_src handling, and single-round FP32 accumulation on CPU tensors.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wait_inject_split_reduce_add_exl3_host_ref(
    torch::Tensor c_down, torch::Tensor tok_cnt, torch::Tensor tok_src,
    torch::Tensor route, torch::Tensor remapped,
    torch::Tensor pcie_route, torch::Tensor remapped_pcie,
    torch::Tensor cpu_rows, torch::Tensor cpu_staging,
    int64_t dyn_slots, int64_t n_tokens, int64_t n_pcie, bool has_pcie, bool cpu_ok) {{
    TORCH_CHECK(c_down.is_cpu() && c_down.scalar_type() == torch::kBFloat16 &&
                (c_down.dim() == 2 || c_down.dim() == 3) && c_down.is_contiguous());
    TORCH_CHECK(tok_cnt.is_cpu() && tok_cnt.scalar_type() == torch::kInt32 && tok_cnt.is_contiguous());
    TORCH_CHECK(tok_src.is_cpu() && tok_src.scalar_type() == torch::kInt32 && tok_src.is_contiguous());
    TORCH_CHECK(route.is_cpu() && route.scalar_type() == torch::kBFloat16 && route.dim() == 2);
    TORCH_CHECK(remapped.is_cpu() && remapped.scalar_type() == torch::kInt32 && remapped.is_contiguous());
    TORCH_CHECK(cpu_rows.is_cpu() && cpu_rows.scalar_type() == torch::kInt32 && cpu_rows.is_contiguous());
    TORCH_CHECK(cpu_staging.is_cpu() && cpu_staging.scalar_type() == torch::kBFloat16 && cpu_staging.dim() == 2);
    const int T = (int)n_tokens;
    const int H = (int)c_down.size(-1);
    const int topk = CPU_TIER_TOPK;
    TORCH_CHECK(T >= 0 && T <= CPU_TIER_MAX_TOKENS && route.size(1) == H);
    TORCH_CHECK(tok_cnt.numel() >= T && tok_src.numel() >= T * topk && remapped.numel() >= T * topk);
    auto cd_2d = c_down.reshape({{-1, H}}).to(torch::kFloat32);
    auto route_f = route.to(torch::kFloat32);
    auto pcie_f = pcie_route.to(torch::kFloat32);
    auto stg_f = cpu_staging.to(torch::kFloat32);
    auto out_f = torch::zeros({{T, H}}, torch::TensorOptions().dtype(torch::kFloat32));
    auto exl3_counts = torch::zeros({{T}}, torch::TensorOptions().dtype(torch::kInt32));
    auto src_counts = torch::zeros({{T}}, torch::TensorOptions().dtype(torch::kInt32));
    const int32_t* tc_p = tok_cnt.data_ptr<int32_t>();
    const int32_t* ts_p = tok_src.data_ptr<int32_t>();
    const int32_t* rem_p = remapped.data_ptr<int32_t>();
    const int32_t* pcie_rem_p = has_pcie ? remapped_pcie.data_ptr<int32_t>() : nullptr;
    const int32_t* crow_p = cpu_rows.data_ptr<int32_t>();
    const int n_cpu = cpu_ok ? (int)cpu_rows.numel() : 0;
    const bool pcie_on = has_pcie && (n_pcie > 0);
    auto out_acc = out_f.accessor<float, 2>();
    auto cd_acc = cd_2d.accessor<float, 2>();
    auto r_acc = route_f.accessor<float, 2>();
    auto p_acc = pcie_f.accessor<float, 2>();
    auto s_acc = stg_f.accessor<float, 2>();
    int32_t* ec_p = exl3_counts.data_ptr<int32_t>();
    int32_t* sc_p = src_counts.data_ptr<int32_t>();
    for (int t = 0; t < T; ++t) {{
        int n_exl3 = tc_p[t];
        if (n_exl3 < 0) n_exl3 = 0;
        if (n_exl3 > topk) n_exl3 = topk;
        ec_p[t] = n_exl3;
        // Phase 1 (Warps 1-7): EXL3 c_down FP32 sum in pre-sorted ascending slot_row order
        for (int i = 0; i < n_exl3; ++i) {{
            const int sr = ts_p[t * topk + i];
            for (int h = 0; h < H; ++h) out_acc[t][h] += cd_acc[sr][h];
        }}
        // Phase 2 (Warp 0 + Epilogue): deterministic j=0..15 non-EXL3 sum on top of EXL3 FP32 acc
        int cpu_idx[CPU_TIER_TOPK];
        for (int j = 0; j < topk; ++j) cpu_idx[j] = -1;
        const int row_lo = t * topk, row_hi = row_lo + topk;
        for (int i = 0; i < n_cpu; ++i) {{
            const int r = crow_p[i];
            if (r >= row_lo && r < row_hi) cpu_idx[r - row_lo] = i;
        }}
        int n_src = 0;
        for (int j = 0; j < topk; ++j) {{
            const int p = row_lo + j;
            const int rem = rem_p[p];
            if (rem >= 0) {{
                if (rem < (int)dyn_slots) {{
                    for (int h = 0; h < H; ++h) out_acc[t][h] += r_acc[p][h];
                    ++n_src;
                }}
            }} else if (pcie_on && pcie_rem_p[p] >= 0) {{
                for (int h = 0; h < H; ++h) out_acc[t][h] += p_acc[p][h];
                ++n_src;
            }} else if (cpu_idx[j] >= 0) {{
                const int ci = cpu_idx[j];
                for (int h = 0; h < H; ++h) out_acc[t][h] += s_acc[ci][h];
                ++n_src;
            }}
        }}
        sc_p[t] = n_src;
    }}
    return std::make_tuple(out_f.to(torch::kBFloat16), exl3_counts, src_counts);
}}
"""


def edits_cpu_tier_cuda_cu() -> list[tuple[str, str, str]]:
    old_staging = """int64_t staging_bytes() { return (int64_t)CPU_TIER_MAX_PAIRS * CPU_TIER_HID * 2; }"""
    new_staging = old_staging + _FUSED_EXL3_REDUCE_CU

    old_pyb = """    m.def("wait_inject_split", &wait_inject_split);
    m.def("decode_split_partition_host_ref", &decode_split_partition_host_ref);"""
    new_pyb = """    m.def("wait_inject_split", &wait_inject_split);
    m.def("wait_inject_split_reduce_add_exl3", &wait_inject_split_reduce_add_exl3);
    m.def("wait_inject_split_reduce_add_exl3_host_ref", &wait_inject_split_reduce_add_exl3_host_ref);
    m.def("decode_split_partition_host_ref", &decode_split_partition_host_ref);"""

    return [
        ("add wait_inject_split_reduce_add_exl3 kernel, wrapper & host_ref to cpu_tier_cuda.cu", old_staging, new_staging),
        ("bind wait_inject_split_reduce_add_exl3 & host_ref in PYBIND11_MODULE", old_pyb, new_pyb),
    ]


# =============================================================================
# Target 2: cpu_tier_gpu.py (CpuTier.wait_inject_split_reduce_add_exl3)
# =============================================================================
def edits_cpu_tier_gpu_py() -> list[tuple[str, str, str]]:
    old = """            int(dyn_slots), int(n_tokens), bool(has_pcie),
            self.err_d, self.timeout_ns,
        )

    # ---- host-side observation (no device syncs) -------------------------------------------------------------"""

    new = f"""            int(dyn_slots), int(n_tokens), bool(has_pcie),
            self.err_d, self.timeout_ns,
        )

    # {MARKER} (Fusion 3): concurrent split-warp EXL3 c_down gather + non-EXL3 deterministic reduce into output[T, HID]
    def wait_inject_split_reduce_add_exl3(
        self, layer: int, output: torch.Tensor, route_output: torch.Tensor, remapped: torch.Tensor,
        dyn_slots: int, n_tokens: int,
        c_down: torch.Tensor, tok_cnt: torch.Tensor, tok_src: torch.Tensor,
        pcie_route: torch.Tensor | None = None, remapped_pcie: torch.Tensor | None = None,
        plan_buf: torch.Tensor | None = None,
    ) -> None:
        has_pcie = (pcie_route is not None and remapped_pcie is not None and plan_buf is not None)
        self.ext.wait_inject_split_reduce_add_exl3(
            self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],
            output, route_output, remapped,
            pcie_route if has_pcie else route_output,
            remapped_pcie if has_pcie else remapped,
            plan_buf if has_pcie else remapped,
            c_down, tok_cnt, tok_src,
            int(dyn_slots), int(n_tokens), bool(has_pcie),
            self.err_d, self.timeout_ns,
        )

    # ---- host-side observation (no device syncs) -------------------------------------------------------------"""

    return [("add CpuTier.wait_inject_split_reduce_add_exl3 to cpu_tier_gpu.py", old, new)]


# =============================================================================
# Target 3: vllm_moet_k31_cpu_tier.py (opt-in VLLM_MOET_K31_EXL3_MOE_FUSED3 default "0")
# =============================================================================
def edits_vllm_moet_k31_cpu_tier_py() -> list[tuple[str, str, str]]:
    old_env = """EXL3_DECODE_FUSED_REDUCE = os.environ.get("VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE", _EXL3_DF_DEF) == "1\""""
    new_env = (
        old_env + "\n"
        f"# {MARKER}: 100% opt-in 3-fusion EXL3 MoE decode (default 0 = untouched r16!)\n"
        'EXL3_MOE_FUSED3 = os.environ.get("VLLM_MOET_K31_EXL3_MOE_FUSED3", "0") == "1"'
    )

    old_ready_log = """            f"decode_fast=(streams={EXL3_DECODE_STREAMS},unified={EXL3_DECODE_UNIFIED},fused_reduce={EXL3_DECODE_FUSED_REDUCE}) | \""""
    new_ready_log = """            f"decode_fast=(streams={EXL3_DECODE_STREAMS},unified={EXL3_DECODE_UNIFIED},fused_reduce={EXL3_DECODE_FUSED_REDUCE},fused3={EXL3_MOE_FUSED3}) | \""""

    old_apply_flags = """            use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None and not TAIL_SKIP_ACTIVE)
            use_streams = bool(EXL3_DECODE_STREAMS and S.exl3_stream is not None)
            use_unified = bool(EXL3_DECODE_UNIFIED)
            use_fused_reduce = bool(
                EXL3_DECODE_FUSED_REDUCE
                and hasattr(S.tier, "wait_inject_split_reduce_add")
                and (W_dyn is None or C._fused_moe is not None)
            )
            dyn_max_ctas = int(getattr(C._fused_moe, "dyn_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_max_ctas = int(getattr(C._fused_moe, "overlay_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_on_pcie = bool(
                use_streams and use_pcie_split and C._fused_moe is not None
                and S.pcie_overlay_proj is not None and S.pcie_overlay_inter is not None
                and getattr(C._fused_moe, "ctrl_overlay", None) is not None
            )
            if T not in S.seen_compact:
                S.seen_compact.add(T)
                _log(
                    f"EXL3 decode path with {T} tokens, layer {li} (CUDA-graph safe, "
                    f"dyn_mxfp4={EXL3_MOE_DYN_SLOTS}, pcie_split={use_pcie_split}, "
                    f"streams={use_streams}, unified={use_unified}, fused_reduce={use_fused_reduce}, "
                    f"ovl_on_pcie={ovl_on_pcie}, dyn_ctas={dyn_max_ctas}, ovl_ctas={ovl_max_ctas})"
                )"""

    new_apply_flags = f"""            use_pcie_split = bool(S.pcie_split_ready and S.scratch is not None and not TAIL_SKIP_ACTIVE)
            use_streams = bool(EXL3_DECODE_STREAMS and S.exl3_stream is not None)
            use_unified = bool(EXL3_DECODE_UNIFIED)
            use_fused3 = bool(EXL3_MOE_FUSED3)
            use_fused_reduce = bool(
                EXL3_DECODE_FUSED_REDUCE
                and hasattr(S.tier, "wait_inject_split_reduce_add")
                and (W_dyn is None or C._fused_moe is not None)
            )
            use_fused3_reduce = bool(
                use_fused3
                and hasattr(S.tier, "wait_inject_split_reduce_add_exl3")
                and (W_dyn is None or C._fused_moe is not None)
            )
            use_any_fused_reduce = bool(use_fused_reduce or use_fused3_reduce)
            dyn_max_ctas = int(getattr(C._fused_moe, "dyn_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_max_ctas = int(getattr(C._fused_moe, "overlay_max_ctas", 0)) if (use_streams and C._fused_moe is not None) else 0
            ovl_on_pcie = bool(
                use_streams and use_pcie_split and C._fused_moe is not None
                and S.pcie_overlay_proj is not None and S.pcie_overlay_inter is not None
                and getattr(C._fused_moe, "ctrl_overlay", None) is not None
            )
            if T not in S.seen_compact:
                S.seen_compact.add(T)
                _log(
                    f"EXL3 decode path with {{T}} tokens, layer {{li}} (CUDA-graph safe, "
                    f"dyn_mxfp4={{EXL3_MOE_DYN_SLOTS}}, pcie_split={{use_pcie_split}}, "
                    f"streams={{use_streams}}, unified={{use_unified}}, fused_reduce={{use_fused_reduce}}, "
                    f"fused3={{use_fused3}}, fused3_reduce={{use_fused3_reduce}}, "
                    f"ovl_on_pcie={{ovl_on_pcie}}, dyn_ctas={{dyn_max_ctas}}, ovl_ctas={{ovl_max_ctas}})"
                )"""

    old_apply_body = """                    if use_streams:
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.pcie_ready_ev[li])
                            _exl3_runtime().decode(
                                li, hidden_states, topk_ids, topk_weights, output,
                                add_to_out=False, use_unified=use_unified,
                            )
                            S.exl3_done_ev[li].record(S.exl3_stream)
            else:
                def _exl3_q_and_pub(a, values, scale_rows, scale_mma):
                    C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)
                    S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)
                    if W_dyn is not None and C._fused_moe is None:
                        remapped.masked_fill_(remapped >= EXL3_MOE_DYN_SLOTS, -1)
                    if use_streams:
                        S.exl3_ready_ev[li].record(cstream)
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.exl3_ready_ev[li])
                            _exl3_runtime().decode(
                                li, hidden_states, topk_ids, topk_weights, output,
                                add_to_out=False, use_unified=use_unified,
                            )
                            S.exl3_done_ev[li].record(S.exl3_stream)

            if W_dyn is not None:
                route = C.launch(
                    T, hidden_states, remapped, topk_weights, W_dyn, _exl3_q_and_pub,
                    max_ctas=dyn_max_ctas, zero_pad=(not use_fused_reduce),
                )
            else:
                _exl3_q_and_pub(hidden_states, a_val, a_sf, a_mma)
                route = S.exl3_cpu_route[: T * TOPK]
                if not use_fused_reduce:
                    route.zero_()

            if not use_streams:
                _exl3_runtime().decode(
                    li, hidden_states, topk_ids, topk_weights, output,
                    add_to_out=False, use_unified=use_unified,
                )
            if use_pcie_split:
                cstream.wait_event(S.pcie_done_ev[li])
                if pcie_route_ref[0] is None:
                    pcie_route_ref[0] = C.launch_overlay(
                        T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route,
                        max_ctas=ovl_max_ctas, zero_pad=(not (use_fused_reduce or EXL3_DECODE_STREAMS)),
                    )
            if use_streams:
                cstream.wait_event(S.exl3_done_ev[li])
            if prof is not None:
                prof.exit()
                prof.enter("k31: exl3 decode wait + inject + reduce")
            if use_fused_reduce:
                S.tier.wait_inject_split_reduce_add(
                    li, output, route, remapped, EXL3_MOE_DYN_SLOTS, T,
                    pcie_route_ref[0] if use_pcie_split else None,
                    pcie_remapped if use_pcie_split else None,
                    plan if use_pcie_split else None,
                )"""

    new_apply_body = f"""                    if use_streams:
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.pcie_ready_ev[li])
                            if use_fused3:  # {MARKER}
                                _exl3_runtime().decode(
                                    li, hidden_states, topk_ids, topk_weights, output,
                                    add_to_out=False, use_unified=True,
                                    use_fused3=True, skip_out_gather=use_fused3_reduce,
                                )
                            else:
                                _exl3_runtime().decode(
                                    li, hidden_states, topk_ids, topk_weights, output,
                                    add_to_out=False, use_unified=use_unified,
                                )
                            S.exl3_done_ev[li].record(S.exl3_stream)
            else:
                def _exl3_q_and_pub(a, values, scale_rows, scale_mma):
                    C.quantize_rows(a, values, scale_rows, scale_mma, expected_m=T)
                    S.tier.publish(li, topk_ids, topk_weights, P.slot_table, values, scale_rows, T, remapped)
                    if W_dyn is not None and C._fused_moe is None:
                        remapped.masked_fill_(remapped >= EXL3_MOE_DYN_SLOTS, -1)
                    if use_streams:
                        S.exl3_ready_ev[li].record(cstream)
                        with torch.cuda.stream(S.exl3_stream):
                            S.exl3_stream.wait_event(S.exl3_ready_ev[li])
                            if use_fused3:  # {MARKER}
                                _exl3_runtime().decode(
                                    li, hidden_states, topk_ids, topk_weights, output,
                                    add_to_out=False, use_unified=True,
                                    use_fused3=True, skip_out_gather=use_fused3_reduce,
                                )
                            else:
                                _exl3_runtime().decode(
                                    li, hidden_states, topk_ids, topk_weights, output,
                                    add_to_out=False, use_unified=use_unified,
                                )
                            S.exl3_done_ev[li].record(S.exl3_stream)

            if W_dyn is not None:
                route = C.launch(
                    T, hidden_states, remapped, topk_weights, W_dyn, _exl3_q_and_pub,
                    max_ctas=dyn_max_ctas, zero_pad=(not use_any_fused_reduce),
                )
            else:
                _exl3_q_and_pub(hidden_states, a_val, a_sf, a_mma)
                route = S.exl3_cpu_route[: T * TOPK]
                if not use_any_fused_reduce:
                    route.zero_()

            if not use_streams:
                if use_fused3:  # {MARKER}
                    _exl3_runtime().decode(
                        li, hidden_states, topk_ids, topk_weights, output,
                        add_to_out=False, use_unified=True,
                        use_fused3=True, skip_out_gather=use_fused3_reduce,
                    )
                else:
                    _exl3_runtime().decode(
                        li, hidden_states, topk_ids, topk_weights, output,
                        add_to_out=False, use_unified=use_unified,
                    )
            if use_pcie_split:
                cstream.wait_event(S.pcie_done_ev[li])
                if pcie_route_ref[0] is None:
                    pcie_route_ref[0] = C.launch_overlay(
                        T, hidden_states, pcie_remapped, topk_weights, sc.weights_bufs[0], S.pcie_route,
                        max_ctas=ovl_max_ctas, zero_pad=(not (use_any_fused_reduce or EXL3_DECODE_STREAMS)),
                    )
            if use_streams:
                cstream.wait_event(S.exl3_done_ev[li])
            if prof is not None:
                prof.exit()
                prof.enter("k31: exl3 decode wait + inject + reduce")
            if use_fused3_reduce:  # {MARKER} (Fusion 3)
                _exl3_cdown, _exl3_tcnt, _exl3_tsrc = _exl3_runtime().get_decode_exl3_buffers(hidden_states.device)
                S.tier.wait_inject_split_reduce_add_exl3(
                    li, output, route, remapped, EXL3_MOE_DYN_SLOTS, T,
                    _exl3_cdown, _exl3_tcnt, _exl3_tsrc,
                    pcie_route_ref[0] if use_pcie_split else None,
                    pcie_remapped if use_pcie_split else None,
                    plan if use_pcie_split else None,
                )
            elif use_fused_reduce:
                S.tier.wait_inject_split_reduce_add(
                    li, output, route, remapped, EXL3_MOE_DYN_SLOTS, T,
                    pcie_route_ref[0] if use_pcie_split else None,
                    pcie_remapped if use_pcie_split else None,
                    plan if use_pcie_split else None,
                )"""

    return [
        ("add opt-in EXL3_MOE_FUSED3 env knob (default 0)", old_env, new_env),
        ("log fused3 flag in EXL3 MoE runtime ready banner", old_ready_log, new_ready_log),
        ("compute use_fused3 & use_fused3_reduce in apply_compact", old_apply_flags, new_apply_flags),
        ("wire Fusion 1+2+3 EXL3 decode & wait_inject_split_reduce_add_exl3 in apply_compact", old_apply_body, new_apply_body),
    ]


# =============================================================================
# CPU-Only SM120 Builders + Strict cuobjdump Register/Spill Gates
# =============================================================================
def rebuild_exl3_moe_so(src_cu: Path, dst_so: Path) -> tuple[Path, bool, list[dict[str, int | str]]]:
    """Build `libk31_exl3_moe_sm120.so` for SM120a (CPU-only) with automatic `REG<=64` Fusion 2 gate."""
    if not src_cu.is_file():
        raise FileNotFoundError(f"Missing EXL3 MoE CUDA source: {src_cu}")
    dst_so.parent.mkdir(parents=True, exist_ok=True)
    tmp_so = dst_so.with_suffix(".so.tmp")

    def _compile(enable_up_act: int) -> list[dict[str, int | str]]:
        cmd = [
            "nvcc", "-O3", "-arch=sm_120a", "--shared", "-Xcompiler", "-fPIC", "-std=c++17",
            f"-DK31_EXL3_ENABLE_FUSED_UP_ACT={enable_up_act}",
            str(src_cu), "-o", str(tmp_so),
        ]
        print(
            f"[build] compiling {dst_so.name} (sm_120a, CPU-only, FUSED_UP_ACT={enable_up_act})...",
            flush=True,
        )
        p = subprocess.run(cmd, text=True, check=False)
        if p.returncode != 0:
            raise RuntimeError(f"nvcc failed compiling {src_cu} (rc={p.returncode})")
        return parse_cuobjdump_resource_usage(tmp_so)

    recs = _compile(1)
    up_act_recs = [r for r in recs if "k31_exl3_moe_up_act_k3k4_kernel" in str(r["name"])]
    up_act_ok = bool(up_act_recs) and all(
        int(r["reg"]) <= 64 and int(r["stack"]) == 0 and int(r["local"]) == 0 for r in up_act_recs
    )
    if up_act_ok:
        fused_up_act_locked = True
        print(
            f"[gate ] k31_exl3_moe_up_act_k3k4_kernel PASSED SM120 gate "
            f"({[(r['reg'], r['stack'], r['local']) for r in up_act_recs]}) -> LOCKED 6->3 launches/layer!",
            flush=True,
        )
    else:
        print(
            f"[gate ] k31_exl3_moe_up_act_k3k4_kernel exceeded REG:64 or spilled ({up_act_recs}) "
            f"-> recompiling with safe 6->4 fallback (K31_EXL3_ENABLE_FUSED_UP_ACT=0)!",
            flush=True,
        )
        recs = _compile(0)
        fused_up_act_locked = False

    os.replace(tmp_so, dst_so)
    required = ("k31_wide_build_and_stage_in_k3k4_kernel", "k31_exl3_moe_up_k3k4_kernel", "k31_exl3_moe_down_k3k4_kernel")
    reg_limits = {
        "k31_exl3_moe_up_k3k4_kernel": 64,
        "k31_exl3_moe_down_k3k4_kernel": 64,
        "k31_exl3_moe_up_act_k3k4_kernel": 64,
    }
    recs = audit_cuobjdump(dst_so, per_kernel_reg_limits=reg_limits, required_substrings=required)
    lib = ctypes.CDLL(str(dst_so))
    for sym in (
        "k31_exl3_wide_layer_mixed4_c",
        "k31_exl3_wide_layer_k3k4_c",
        "k31_exl3_wide_layer_k3k4_fused_c",
        "k31_exl3_fused_up_act_supported_c",
        "k31_wide_build_slots_host_ref_c",
    ):
        if not hasattr(lib, sym):
            raise RuntimeError(f"Missing required C ABI export {sym} in {dst_so}")
    lib.k31_exl3_fused_up_act_supported_c.restype = ctypes.c_int
    assert bool(lib.k31_exl3_fused_up_act_supported_c() == 1) == fused_up_act_locked
    return dst_so, fused_up_act_locked, recs


def rebuild_cpu_tier_cuda_so(ct_dir: Path, max_jobs: int, tp: int = 8) -> tuple[Path, list[dict[str, int | str]]]:
    build_dir = ct_dir / "torch_ext" / f"moet_cpu_tier_cuda_k31_tp{tp}"
    src_cu = ct_dir / "cpu_tier_cuda.cu"
    build_dir.mkdir(parents=True, exist_ok=True)
    for f in build_dir.glob(f"moet_cpu_tier_cuda_k31_tp{tp}*.so"):
        f.unlink()
    inter_r = {8: 384, 4: 768}[tp]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max(1, int(max_jobs)))
    code = (
        "from torch.utils.cpp_extension import load; "
        f"flags = ['-O3', '-std=c++20', '-DMOE_INTER_R={inter_r}']; "
        f"m = load(name='moet_cpu_tier_cuda_k31_tp{tp}', sources=[{str(src_cu)!r}], "
        f"extra_include_paths=[{str(ct_dir)!r}], extra_cuda_cflags=flags, extra_cflags=flags, "
        f"build_directory={str(build_dir)!r}, verbose=False); "
        "syms = ('wait_inject_split_reduce_add', 'wait_inject_split_reduce_add_host_ref', "
        "'repack_split_host_ref', 'wait_inject_split_reduce_add_exl3', "
        "'wait_inject_split_reduce_add_exl3_host_ref'); "
        "missing = [s for s in syms if not hasattr(m, s)]; "
        "assert not missing, f'Missing symbols: {missing}'; "
        "print('BUILT_CPU_TIER_CUDA_R17_OK')"
    )
    print(f"[build] compiling moet_cpu_tier_cuda_k31_tp{tp}.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed rebuilding moet_cpu_tier_cuda_k31_tp{tp}.so (rc={p.returncode})")
    so_path = build_dir / f"moet_cpu_tier_cuda_k31_tp{tp}.so"
    recs = audit_cuobjdump(
        so_path,
        per_kernel_reg_limits={"wait_inject_split_reduce_add_exl3_kernel": 48},
        required_substrings=(
            "wait_inject_split_reduce_add_kernel",
            "wait_inject_split_reduce_add_exl3_kernel",
            "repack_split_kernel_persistent",
        ),
    )
    return so_path, recs


def sync_runtime_py(src_py: Path, ct_dir: Path, check: bool) -> bool:
    if not src_py.is_file():
        raise FileNotFoundError(f"Missing runtime source: {src_py}")
    dst = ct_dir / "k31_exl3_moe_runtime.py"
    same = dst.is_file() and dst.read_bytes() == src_py.read_bytes()
    if not same and not check:
        shutil.copy2(src_py, dst)
        py_compile.compile(str(dst), doraise=True)
    tag = "OK-SYNCED" if same else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst}", flush=True)
    return not same


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-tier-dir", type=Path, default=DEFAULT_CPU_TIER_DIR)
    ap.add_argument("--src-dir", type=Path, default=_THIS_DIR)
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="Patch/sync sources only without compiling .so")
    args = ap.parse_args()

    print(f"=== patch_r17_exl3_moe_fusion ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    c_ctcu = _apply_edits(args.cpu_tier_dir / "cpu_tier_cuda.cu", edits_cpu_tier_cuda_cu(), args.check)
    c_ctpy = _apply_edits(args.cpu_tier_dir / "cpu_tier_gpu.py", edits_cpu_tier_gpu_py(), args.check)
    c_vllm = _apply_edits(args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py", edits_vllm_moet_k31_cpu_tier_py(), args.check)
    c_rtpy = sync_runtime_py(args.src_dir / "k31_exl3_moe_runtime.py", args.cpu_tier_dir, args.check)

    if args.check:
        exl3_so = args.cpu_tier_dir / "libk31_exl3_moe_sm120.so"
        ct_so = args.cpu_tier_dir / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so"
        audit_cuobjdump(
            exl3_so,
            per_kernel_reg_limits={
                "k31_exl3_moe_up_k3k4_kernel": 64,
                "k31_exl3_moe_down_k3k4_kernel": 64,
                "k31_exl3_moe_up_act_k3k4_kernel": 64,
            },
            required_substrings=("k31_wide_build_and_stage_in_k3k4_kernel",),
        )
        audit_cuobjdump(
            ct_so,
            per_kernel_reg_limits={"wait_inject_split_reduce_add_exl3_kernel": 48},
            required_substrings=(
                "wait_inject_split_reduce_add_kernel",
                "wait_inject_split_reduce_add_exl3_kernel",
                "repack_split_kernel_persistent",
            ),
        )
        lib = ctypes.CDLL(str(exl3_so))
        for sym in (
            "k31_exl3_wide_layer_mixed4_c",
            "k31_exl3_wide_layer_k3k4_c",
            "k31_exl3_wide_layer_k3k4_fused_c",
            "k31_exl3_fused_up_act_supported_c",
            "k31_wide_build_slots_host_ref_c",
        ):
            if not hasattr(lib, sym):
                raise RuntimeError(f"Missing symbol {sym} in {exl3_so}")
        if c_ctcu or c_ctpy or c_vllm or c_rtpy:
            print("[CHECK-FAIL ] Unpatched r17 EXL3 MoE fusion changes pending.", flush=True)
            return 1
        print("[DONE ] patch_r17_exl3_moe_fusion --check PASSED (100% patched, synced & cuobjdump audited).", flush=True)
        return 0

    for pyf in (
        args.cpu_tier_dir / "cpu_tier_gpu.py",
        args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py",
        args.cpu_tier_dir / "k31_exl3_moe_runtime.py",
    ):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    if not args.no_build:
        rebuild_exl3_moe_so(args.src_dir / "k31_exl3_moe_sm120.cu", args.cpu_tier_dir / "libk31_exl3_moe_sm120.so")
        rebuild_cpu_tier_cuda_so(args.cpu_tier_dir, args.max_jobs, tp=8)

    changed = c_ctcu or c_ctpy or c_vllm or c_rtpy
    print(f"[DONE ] patch_r17_exl3_moe_fusion completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
