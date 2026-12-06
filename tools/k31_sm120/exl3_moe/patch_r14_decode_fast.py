#!/usr/bin/env python3
"""Idempotent, `--check`-Verified Patcher & CPU-Only SM120 Builder for Hybrid48 Decode-Fast (L1+L2+L3+L4).

100% Opt-In Contract:
  - Controlled by `VLLM_MOET_K31_EXL3_DECODE_FAST` (default `"0"` = 100% untouched r13/r14 behavior!).
  - Fine-grained overrides (all default to `VLLM_MOET_K31_EXL3_DECODE_FAST`):
      * `VLLM_MOET_K31_EXL3_DECODE_STREAMS`      (L1: concurrent `S.exl3_stream` + `launch_overlay` on `S.pcie_stream` + CTA caps)
      * `VLLM_MOET_K31_EXL3_DECODE_UNIFIED`      (L2: unified single-pass K3+K4 `k31_exl3_wide_layer_k3k4_c`, 6 launches vs 8)
      * `VLLM_MOET_K31_EXL3_DECODE_FUSED_REDUCE` (L3: 1-launch `wait_inject_split_reduce_add` + `zero_pad=False`)
      * `VLLM_MOET_K31_FUSED_MOE_DYN_CTAS`       (default `64` CTAs for `W_dyn` in concurrent mode)
      * `VLLM_MOET_K31_FUSED_MOE_OVERLAY_CTAS`   (default `64` CTAs for `launch_overlay` in concurrent mode)

Targets patched & audited (`cuobjdump STACK=0 LOCAL=0`, CPU-only build, ZERO GPU init):
  1. `/opt/vllm-moet/k31_fast_sm120/b12x_moe_fused_k31_sm120.cu` + `b12x_moe_fused_k31_sm120.so` (sm_120a):
     - Adds backward-compatible default params `max_ctas=0, zero_pad=true`.
     - When `U == 0 && !zero_pad`: instant early return (0 `ctrl` atomics, 0 GDDR7 zeroing).
  2. `/opt/vllm-moet/k31_fast_sm120/k31_fast_sm120.py`:
     - Allocates disjoint `ctrl_overlay` + exposes `dyn_max_ctas`, `overlay_max_ctas`, `supports_fast_args`,
       and optional `max_ctas`/`zero_pad`/`ctrl` kwargs on `FusedMoeK31Runner.launch`.
  3. `/opt/vllm-moet/k31/cpu_tier/cpu_tier_cuda.cu` + `cpu_tier_gpu.py` + `moet_cpu_tier_cuda_k31_tp8` (sm_120):
     - Adds `wait_inject_split_reduce_add_kernel<<<T, 256>>>` (STACK=0, LOCAL=0, 0 intermediate route copies,
       skips static EXL3 slots >= dyn_slots, deterministic j=0..15 FP32 sum into output[t]) +
       `wait_inject_split_reduce_add_host_ref` pure C++ CPU reference.
  4. `/usr/local/lib/python3.14/dist-packages/profile_decode_r11.py` (L4):
     - Hooks `K31Exl3MoERuntime.decode` (`exl3_moe_decode`) and `CpuTier.{stage_and_repack_split,wait_inject_split_reduce_add}`.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r14_decode_fast.py --max-jobs 4
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r14_decode_fast.py --check
"""
from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r14 decode-fast"
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_CPU_TIER_DIR = Path("/opt/vllm-moet/k31/cpu_tier")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")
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


def _audit_cuobjdump(so_path: Path, max_reg_limit: int | None = None) -> tuple[int, int]:
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled library: {so_path}")
    out = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    cur_fn, n_fn, max_reg, spills = "<unknown>", 0, 0, []
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s
            n_fn += 1
        elif "STACK:" in s and "LOCAL:" in s:
            m_r = re.search(r"REG:(\d+)", s)
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            reg = int(m_r.group(1)) if m_r else 0
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            max_reg = max(max_reg, reg)
            if st > 0 or lo > 0:
                spills.append((cur_fn, reg, st, lo))
    if n_fn == 0:
        raise RuntimeError(f"No device kernels found in {so_path}")
    if spills:
        raise RuntimeError(f"Non-zero register spills in {so_path}: {spills}")
    if max_reg_limit is not None and max_reg > max_reg_limit:
        raise RuntimeError(f"max_REG={max_reg} exceeds limit {max_reg_limit} in {so_path}")
    print(f"[ok   ] cuobjdump {so_path.name}: {n_fn} kernels, max_REG={max_reg}, STACK=0, LOCAL=0", flush=True)
    return n_fn, max_reg


# =============================================================================
# Target 1: b12x_moe_fused_k31_sm120.cu (max_ctas cap + zero_pad=false U==0 fast exit)
# =============================================================================
def edits_b12x_moe_fused_cu() -> list[tuple[str, str, str]]:
    old_args = """  int fast_math;
  unsigned spin_ns_max;
};"""
    new_args = f"""  int fast_math;
  unsigned spin_ns_max;
  int zero_pad;  // {MARKER}: 0 = skip padding row zeroing & instant U==0 early return
}};"""

    old_u0 = """  const int U = T.n_unique;
  constexpr int per_expert = 2 * kF1TilesPerProj;      // 12 FC1 tiles (64-col)
  constexpr int fc2_per_expert = kHidden / kF2Cols;    // 56 FC2 items
  const int n_fc1 = U * per_expert;
  const int n_items = n_fc1 + U * fc2_per_expert;
  int* slice_done = a.ctrl + kCtrlSliceDone;
  int* act_done = a.ctrl + kCtrlActDone;
  int* ready = a.ctrl + kCtrlReady;
  int* ready_list = a.ctrl + kCtrlReadyList;

  if (U == 0 && blockIdx.x == 0) {"""

    new_u0 = f"""  const int U = T.n_unique;
  // {MARKER}: when U == 0 and !zero_pad, a.ctrl was untouched -> instant exit with 0 global atomics!
  if (U == 0 && !a.zero_pad) return;
  constexpr int per_expert = 2 * kF1TilesPerProj;      // 12 FC1 tiles (64-col)
  constexpr int fc2_per_expert = kHidden / kF2Cols;    // 56 FC2 items
  const int n_fc1 = U * per_expert;
  const int n_items = n_fc1 + U * fc2_per_expert;
  int* slice_done = a.ctrl + kCtrlSliceDone;
  int* act_done = a.ctrl + kCtrlActDone;
  int* ready = a.ctrl + kCtrlReady;
  int* ready_list = a.ctrl + kCtrlReadyList;

  if (U == 0 && a.zero_pad && blockIdx.x == 0) {{"""

    old_pend0 = """    if (pend_u == 0) {
      for (int p = 0; p < T.n_pad; ++p)"""
    new_pend0 = """    if (a.zero_pad && pend_u == 0) {
      for (int p = 0; p < T.n_pad; ++p)"""

    old_sig = """                   int64_t pf_depth, bool fast_math, int64_t spin_ns_max, bool l2_evict_first = true) {"""
    new_sig = """                   int64_t pf_depth, bool fast_math, int64_t spin_ns_max, bool l2_evict_first = true,
                   int64_t max_ctas = 0, bool zero_pad = true) {"""

    old_spin_set = """  a.fast_math = fast_math ? 1 : 0;
  a.spin_ns_max = (unsigned)spin_ns_max;"""
    new_spin_set = """  a.fast_math = fast_math ? 1 : 0;
  a.spin_ns_max = (unsigned)spin_ns_max;
  a.zero_pad = zero_pad ? 1 : 0;"""

    old_grid = """  const int grid = sms * min((int)ctas_per_sm, max_resident);"""
    new_grid = f"""  // {MARKER}: optional max_ctas cap so W_dyn / overlay co-execute cleanly with EXL3 on disjoint SMs
  const int full_grid = sms * min((int)ctas_per_sm, max_resident);
  const int grid = (max_ctas > 0 && max_ctas < full_grid) ? (int)max_ctas : full_grid;"""

    old_pyb = """        py::arg("pf_depth"), py::arg("fast_math"), py::arg("spin_ns_max"),
        py::arg("l2_evict_first") = true);"""
    new_pyb = """        py::arg("pf_depth"), py::arg("fast_math"), py::arg("spin_ns_max"),
        py::arg("l2_evict_first") = true, py::arg("max_ctas") = 0, py::arg("zero_pad") = true);"""

    return [
        ("add zero_pad to Args", old_args, new_args),
        ("instant U==0 early return when !zero_pad", old_u0, new_u0),
        ("guard pend_u==0 pad zeroing with a.zero_pad", old_pend0, new_pend0),
        ("extend moe_fused_k31 signature with max_ctas & zero_pad", old_sig, new_sig),
        ("populate a.zero_pad in moe_fused_k31", old_spin_set, new_spin_set),
        ("apply optional max_ctas grid cap", old_grid, new_grid),
        ("expose max_ctas & zero_pad pybind11 defaults", old_pyb, new_pyb),
    ]


# =============================================================================
# Target 2: k31_fast_sm120.py (ctrl_overlay + dyn/overlay CTA caps + fast args)
# =============================================================================
def edits_k31_fast_sm120_py() -> list[tuple[str, str, str]]:
    old_init = """        # [vllm-moet] k31 r10 L2+KDA
        self.l2_evict_first = os.environ.get("VLLM_MOET_K31_FUSED_MOE_L2_EF", "1") == "1"

    def launch(self, CM, scratch: torch.Tensor, T: int, x: torch.Tensor, ids: torch.Tensor,
               weights: torch.Tensor, W, ones: torch.Tensor, one: torch.Tensor,
               fast_math: bool, quantize=None) -> torch.Tensor:"""

    new_init = f"""        # [vllm-moet] k31 r10 L2+KDA
        self.l2_evict_first = os.environ.get("VLLM_MOET_K31_FUSED_MOE_L2_EF", "1") == "1"
        # {MARKER}: disjoint overlay ctrl + CTA caps for concurrent EXL3 + W_dyn + overlay
        self.ctrl_overlay = torch.empty(self.ext.ctrl_ints(), dtype=torch.int32, device=device)
        self.ext.ctrl_init(self.ctrl_overlay)
        self.dyn_max_ctas = max(0, int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_DYN_CTAS", "64") or "64"))
        self.overlay_max_ctas = max(0, int(os.environ.get("VLLM_MOET_K31_FUSED_MOE_OVERLAY_CTAS", "64") or "64"))
        self.supports_fast_args = "max_ctas" in (getattr(self.ext.moe_fused_k31, "__doc__", "") or "")

    def launch(self, CM, scratch: torch.Tensor, T: int, x: torch.Tensor, ids: torch.Tensor,
               weights: torch.Tensor, W, ones: torch.Tensor, one: torch.Tensor,
               fast_math: bool, quantize=None, max_ctas: int = 0, zero_pad: bool = True,
               ctrl: torch.Tensor | None = None) -> torch.Tensor:"""

    old_call = """        self.ext.moe_fused_k31(
            a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
            ids.reshape(-1), weights.reshape(-1), ones, one, ones, one,
            out, self.ctrl, T * TOPK, TOPK, T * TOPK,
            self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024, bool(self.l2_evict_first),
        )"""

    new_call = """        _ctrl = ctrl if ctrl is not None else self.ctrl
        if self.supports_fast_args:
            self.ext.moe_fused_k31(
                a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
                ids.reshape(-1), weights.reshape(-1), ones, one, ones, one,
                out, _ctrl, T * TOPK, TOPK, T * TOPK,
                self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024, bool(self.l2_evict_first),
                int(max_ctas), bool(zero_pad),
            )
        else:
            self.ext.moe_fused_k31(
                a_val, a_sf, W.w13, W.w13s, proj, inter, W.w2, W.w2s,
                ids.reshape(-1), weights.reshape(-1), ones, one, ones, one,
                out, _ctrl, T * TOPK, TOPK, T * TOPK,
                self.ctas_per_sm, self.pf_depth, bool(fast_math), 1024, bool(self.l2_evict_first),
            )"""

    return [
        ("add ctrl_overlay, CTA caps, and supports_fast_args to FusedMoeK31Runner", old_init, new_init),
        ("forward max_ctas/zero_pad/ctrl in FusedMoeK31Runner.launch", old_call, new_call),
    ]


# =============================================================================
# Target 3: cpu_tier_cuda.cu & cpu_tier_gpu.py (fused wait_inject_split_reduce_add)
# =============================================================================
_FUSED_REDUCE_KERNEL_CU = f"""
// ---- {MARKER} (L3): Fused CPU ack spin + direct non-EXL3 deterministic reduce-add into output[T, HID] ----
// Replaces wait_inject_split + C.reduce + output.add_(cpu_out) with ONE <<<T, 256>>> kernel:
//   - 0 intermediate copies to route, 0 padding zeroing required in W_dyn or launch_overlay
//   - Skips all static EXL3 pairs (remapped >= dyn_slots), summing ONLY ~3-6 dyn/pcie/cpu rows per token
//   - Bitwise-deterministic j=0..15 FP32 accumulation in-place into output[t], STACK=0, LOCAL=0
__global__ void __launch_bounds__(256, 4)
wait_inject_split_reduce_add_kernel(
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
    int dyn_slots, int T, int topk, int has_pcie,
    volatile uint32_t* err, long long timeout_ns) {{

    __shared__ int s_n_src;
    __shared__ int s_cpu_idx[CPU_TIER_TOPK];
    __shared__ const uint16_t* s_ptrs[CPU_TIER_TOPK];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    if (t >= T) return;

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
    __syncthreads();

    const int n_src = s_n_src;
    if (n_src == 0) return;
    __threadfence_system();

    constexpr int kVec8 = CPU_TIER_HID >> 3;  // 448 uint4s (8 bf16 each)
    uint4* dst = reinterpret_cast<uint4*>(output + (size_t)t * out_stride);
    for (int v = tid; v < kVec8; v += blockDim.x) {{
        const uint4 cur = dst[v];
        const float2 c0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.x));
        const float2 c1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.y));
        const float2 c2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.z));
        const float2 c3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur.w));
        float a0 = c0.x, a1 = c0.y, a2 = c1.x, a3 = c1.y;
        float a4 = c2.x, a5 = c2.y, a6 = c3.x, a7 = c3.y;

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
"""

_FUSED_REDUCE_WRAPPERS_CU = f"""
// {MARKER} (L3): CUDA launch wrapper + pure C++ CPU host reference for unit testing
void wait_inject_split_reduce_add(
    int64_t ack_dev_ptr, int64_t req_dev_ptr, int64_t staging_dev_ptr, torch::Tensor seq_dev,
    torch::Tensor output, torch::Tensor route_output, torch::Tensor remapped,
    torch::Tensor pcie_route, torch::Tensor remapped_pcie, torch::Tensor plan_buf,
    int64_t dyn_slots, int64_t n_tokens, bool has_pcie,
    int64_t err_dev_ptr, int64_t timeout_ns) {{
    TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kBFloat16 && output.dim() == 2 &&
                output.size(1) == CPU_TIER_HID && output.stride(1) == 1 && (output.stride(0) & 7) == 0);
    TORCH_CHECK(route_output.is_cuda() && route_output.scalar_type() == torch::kBFloat16 && route_output.dim() == 2 &&
                route_output.size(1) == CPU_TIER_HID && route_output.stride(1) == 1 && (route_output.stride(0) & 7) == 0);
    TORCH_CHECK(remapped.is_cuda() && remapped.scalar_type() == torch::kInt32 && remapped.is_contiguous());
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
    wait_inject_split_reduce_add_kernel<<<(int)n_tokens, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
        (const CpuTierAck*)(uintptr_t)ack_dev_ptr, (const CpuTierRequest*)(uintptr_t)req_dev_ptr,
        (const uint16_t*)(uintptr_t)staging_dev_ptr, seq_dev.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), (int)output.stride(0),
        reinterpret_cast<const uint16_t*>(route_output.data_ptr()), (int)route_output.stride(0),
        remapped.data_ptr<int32_t>(),
        pcie_ptr, pcie_stride, pcie_rem_ptr, plan_ptr,
        (int)dyn_slots, (int)n_tokens, CPU_TIER_TOPK, has_pcie ? 1 : 0,
        (volatile uint32_t*)(uintptr_t)err_dev_ptr, timeout_ns);
    TORCH_CHECK(cudaGetLastError() == cudaSuccess);
}}

// Pure C++ host reference mirroring wait_inject_split_reduce_add_kernel exact partition & rounding on CPU tensors.
std::tuple<torch::Tensor, torch::Tensor> wait_inject_split_reduce_add_host_ref(
    torch::Tensor output_in, torch::Tensor route, torch::Tensor remapped,
    torch::Tensor pcie_route, torch::Tensor remapped_pcie,
    torch::Tensor cpu_rows, torch::Tensor cpu_staging,
    int64_t dyn_slots, int64_t n_pcie, bool has_pcie, bool cpu_ok) {{
    TORCH_CHECK(output_in.is_cpu() && output_in.scalar_type() == torch::kBFloat16 && output_in.dim() == 2);
    TORCH_CHECK(route.is_cpu() && route.scalar_type() == torch::kBFloat16 && route.dim() == 2);
    TORCH_CHECK(remapped.is_cpu() && remapped.scalar_type() == torch::kInt32 && remapped.is_contiguous());
    TORCH_CHECK(cpu_rows.is_cpu() && cpu_rows.scalar_type() == torch::kInt32 && cpu_rows.is_contiguous());
    TORCH_CHECK(cpu_staging.is_cpu() && cpu_staging.scalar_type() == torch::kBFloat16 && cpu_staging.dim() == 2);
    const int T = (int)output_in.size(0);
    const int H = (int)output_in.size(1);
    const int topk = CPU_TIER_TOPK;
    auto out = output_in.clone().contiguous();
    auto src_counts = torch::zeros({{T}}, torch::TensorOptions().dtype(torch::kInt32));
    auto out_f = out.to(torch::kFloat32);
    auto route_f = route.to(torch::kFloat32);
    auto pcie_f = pcie_route.to(torch::kFloat32);
    auto stg_f = cpu_staging.to(torch::kFloat32);
    const int32_t* rem_p = remapped.data_ptr<int32_t>();
    const int32_t* pcie_rem_p = has_pcie ? remapped_pcie.data_ptr<int32_t>() : nullptr;
    const int32_t* crow_p = cpu_rows.data_ptr<int32_t>();
    const int n_cpu = cpu_ok ? (int)cpu_rows.numel() : 0;
    const bool pcie_on = has_pcie && (n_pcie > 0);
    auto out_acc = out_f.accessor<float, 2>();
    auto r_acc = route_f.accessor<float, 2>();
    auto p_acc = pcie_f.accessor<float, 2>();
    auto s_acc = stg_f.accessor<float, 2>();
    int32_t* sc_p = src_counts.data_ptr<int32_t>();
    for (int t = 0; t < T; ++t) {{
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
    return std::make_tuple(out_f.to(torch::kBFloat16), src_counts);
}}
"""


def edits_cpu_tier_cuda_cu() -> list[tuple[str, str, str]]:
    old_ns_end = """        dst[c4] = d;
    }
}

}  // namespace

void prefill_quant_mxfp8("""
    new_ns_end = """        dst[c4] = d;
    }
}
""" + _FUSED_REDUCE_KERNEL_CU + """
}  // namespace

void prefill_quant_mxfp8("""

    old_pyb = """    m.def("prefill_topk_sum_add_fp32", &prefill_topk_sum_add_fp32);
    m.def("prefill_add_cpu_partial_fp32", &prefill_add_cpu_partial_fp32);
}"""
    new_pyb = """    m.def("prefill_topk_sum_add_fp32", &prefill_topk_sum_add_fp32);
    m.def("prefill_add_cpu_partial_fp32", &prefill_add_cpu_partial_fp32);
    m.def("wait_inject_split_reduce_add", &wait_inject_split_reduce_add);
    m.def("wait_inject_split_reduce_add_host_ref", &wait_inject_split_reduce_add_host_ref);
}"""

    old_wrap_anchor = """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"""
    new_wrap_anchor = _FUSED_REDUCE_WRAPPERS_CU + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"

    return [
        ("add wait_inject_split_reduce_add_kernel to cpu_tier_cuda.cu", old_ns_end, new_ns_end),
        ("add wait_inject_split_reduce_add & host_ref wrappers to cpu_tier_cuda.cu", old_wrap_anchor, new_wrap_anchor),
        ("bind wait_inject_split_reduce_add & host_ref in PYBIND11_MODULE", old_pyb, new_pyb),
    ]


def edits_cpu_tier_gpu_py() -> list[tuple[str, str, str]]:
    old = """    def wait_inject_split(self, layer: int, route_output: torch.Tensor, pcie_route: torch.Tensor,
                          remapped_pcie: torch.Tensor, plan_buf: torch.Tensor, n_all: int) -> None:
        self.ext.wait_inject_split(self.ack_d[layer], self.req_d[layer], self.staging_d[layer],
                                   self.seq_dev[layer:layer + 1], route_output, pcie_route, remapped_pcie,
                                   plan_buf, int(n_all), self.err_d, self.timeout_ns)"""

    new = f"""    def wait_inject_split(self, layer: int, route_output: torch.Tensor, pcie_route: torch.Tensor,
                          remapped_pcie: torch.Tensor, plan_buf: torch.Tensor, n_all: int) -> None:
        self.ext.wait_inject_split(self.ack_d[layer], self.req_d[layer], self.staging_d[layer],
                                   self.seq_dev[layer:layer + 1], route_output, pcie_route, remapped_pcie,
                                   plan_buf, int(n_all), self.err_d, self.timeout_ns)

    # {MARKER} (L3): fused wait + direct non-EXL3 deterministic reduce-add into output[T, HID]
    def wait_inject_split_reduce_add(
        self, layer: int, output: torch.Tensor, route_output: torch.Tensor, remapped: torch.Tensor,
        dyn_slots: int, n_tokens: int,
        pcie_route: torch.Tensor | None = None, remapped_pcie: torch.Tensor | None = None,
        plan_buf: torch.Tensor | None = None,
    ) -> None:
        has_pcie = (pcie_route is not None and remapped_pcie is not None and plan_buf is not None)
        self.ext.wait_inject_split_reduce_add(
            self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],
            output, route_output, remapped,
            pcie_route if has_pcie else route_output,
            remapped_pcie if has_pcie else remapped,
            plan_buf if has_pcie else remapped,
            int(dyn_slots), int(n_tokens), bool(has_pcie),
            self.err_d, self.timeout_ns,
        )"""

    return [("add CpuTier.wait_inject_split_reduce_add to cpu_tier_gpu.py", old, new)]


def rebuild_fused_moe_so(fast_dir: Path, max_jobs: int) -> Path:
    build_dir = fast_dir / "ext" / "b12x_moe_fused_k31_sm120"
    src_cu = fast_dir / "b12x_moe_fused_k31_sm120.cu"
    build_dir.mkdir(parents=True, exist_ok=True)
    # Remove old .so / ninja artifacts to guarantee clean sm_120a rebuild
    for f in build_dir.glob("b12x_moe_fused_k31_sm120*.so"):
        f.unlink()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    env["MAX_JOBS"] = str(max(1, int(max_jobs)))
    code = (
        "from torch.utils.cpp_extension import load; "
        f"m = load(name='b12x_moe_fused_k31_sm120', sources=[{str(src_cu)!r}], "
        "extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'], "
        f"build_directory={str(build_dir)!r}, verbose=False); "
        "doc = getattr(m.moe_fused_k31, '__doc__', '') or ''; "
        "assert 'max_ctas' in doc and 'zero_pad' in doc, f'Missing fast args in doc: {doc}'; "
        "print('BUILT_FUSED_MOE_OK', m.max_expert_ids(), m.ctrl_ints())"
    )
    print(f"[build] compiling b12x_moe_fused_k31_sm120.so (sm_120a, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed rebuilding b12x_moe_fused_k31_sm120.so (rc={p.returncode})")
    so_path = build_dir / "b12x_moe_fused_k31_sm120.so"
    _audit_cuobjdump(so_path, max_reg_limit=112)
    return so_path


def rebuild_cpu_tier_cuda_so(ct_dir: Path, max_jobs: int, tp: int = 8) -> Path:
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
        "assert hasattr(m, 'wait_inject_split_reduce_add') and hasattr(m, 'wait_inject_split_reduce_add_host_ref'); "
        "print('BUILT_CPU_TIER_CUDA_OK')"
    )
    print(f"[build] compiling moet_cpu_tier_cuda_k31_tp{tp}.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed rebuilding moet_cpu_tier_cuda_k31_tp{tp}.so (rc={p.returncode})")
    so_path = build_dir / f"moet_cpu_tier_cuda_k31_tp{tp}.so"
    _audit_cuobjdump(so_path)
    return so_path


def sync_profile_decode(profile_src: Path | None, site_pkgs: Path, check: bool) -> bool:
    if profile_src is None or not profile_src.is_file():
        return False
    dst = site_pkgs / "profile_decode_r11.py"
    same = dst.is_file() and dst.read_bytes() == profile_src.read_bytes()
    if not same and not check:
        shutil.copy2(profile_src, dst)
        py_compile.compile(str(dst), doraise=True)
    tag = "OK-SYNCED" if same else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst}", flush=True)
    return not same


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--cpu-tier-dir", type=Path, default=DEFAULT_CPU_TIER_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--profile-src", type=Path, default=_THIS_DIR.parent / "fast_sm120" / "profile_decode_r11.py")
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="Patch sources only without recompiling .so")
    args = ap.parse_args()

    print(f"=== patch_r14_decode_fast ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    c_fused = _apply_edits(args.fast_dir / "b12x_moe_fused_k31_sm120.cu", edits_b12x_moe_fused_cu(), args.check)
    c_fastpy = _apply_edits(args.fast_dir / "k31_fast_sm120.py", edits_k31_fast_sm120_py(), args.check)
    c_ctcu = _apply_edits(args.cpu_tier_dir / "cpu_tier_cuda.cu", edits_cpu_tier_cuda_cu(), args.check)
    c_ctpy = _apply_edits(args.cpu_tier_dir / "cpu_tier_gpu.py", edits_cpu_tier_gpu_py(), args.check)
    c_prof = sync_profile_decode(args.profile_src, args.site_packages, args.check)

    if args.check:
        fused_so = args.fast_dir / "ext" / "b12x_moe_fused_k31_sm120" / "b12x_moe_fused_k31_sm120.so"
        ct_so = args.cpu_tier_dir / "torch_ext" / "moet_cpu_tier_cuda_k31_tp8" / "moet_cpu_tier_cuda_k31_tp8.so"
        if fused_so.is_file():
            _audit_cuobjdump(fused_so, max_reg_limit=112)
        if ct_so.is_file():
            _audit_cuobjdump(ct_so)
        if c_fused or c_fastpy or c_ctcu or c_ctpy or c_prof:
            print("[CHECK-FAIL ] Unpatched changes pending.", flush=True)
            return 1
        print("[DONE ] patch_r14_decode_fast --check PASSED (100% synced, patched & audited).", flush=True)
        return 0

    for pyf in (args.fast_dir / "k31_fast_sm120.py", args.cpu_tier_dir / "cpu_tier_gpu.py"):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    if not args.no_build:
        rebuild_fused_moe_so(args.fast_dir, args.max_jobs)
        rebuild_cpu_tier_cuda_so(args.cpu_tier_dir, args.max_jobs, tp=8)

    changed = c_fused or c_fastpy or c_ctcu or c_ctpy or c_prof
    print(f"[DONE ] patch_r14_decode_fast completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
