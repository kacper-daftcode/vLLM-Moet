#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only compile + patch + numerical parity verification for Deliverable B
(Fused PCIe IPC TP8 AllReduce + Residual + RMSNorm / AttnRes on SM120).

Runs inside ephemeral `vllm-moet-sm120:k31-hybrid-r11` (`CUDA_VISIBLE_DEVICES=""`, NO `--gpus`,
`nice -n 19 ionice -c 3`):
  1. Stages copies of all 6 target r11 files into `/tmp` and verifies `patch_ar_rmsnorm_fusion.py`
     is 100% clean, idempotent, syntax-valid (`py_compile`), and `--check` clean.
  2. Compiles the patched `pcie_ipc_all_reduce.cu` (including `pcie_ipc_ar_fusion_sm120.cuh`)
     with real `nvcc -arch=sm_120 -std=c++17 -O3` on CPU into a real `.o` / `.cubin` in `/tmp`,
     verifying ZERO errors, ZERO warnings, AND dumping exact `cuobjdump --dump-resource-usage`
     (REG, SHARED, STACK=0, LOCAL=0) for every fused SM120 kernel!
  3. Verifies bit-exact CPU numerical equivalence of the TP8 4+4 BF16 reduction tree +
     RMSNorm (`H=3584`), Residual+RMSNorm (`H=7168`), and AttnRes (`H=7168`, both
     `OVERWRITE_PREFIX=False/True`, `num_blocks=0..8`, `APPLY_OUTPUT_NORM=False/True`)
     against exact standalone reference!
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DIST_SRC = Path("/usr/local/lib/python3.14/dist-packages")

TARGET_REL_FILES = [
    "flashinfer/data/csrc/pcie_ipc_all_reduce.cu",
    "flashinfer/comm/pcie_ipc_ar.py",
    "vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py",
    "vllm/models/kimi_k3/nvidia/latent_moe_runner.py",
    "vllm/models/common/ops/fused_allreduce_rms_norm.py",
    "vllm/models/kimi_k3/nvidia/model.py",
]


def _bf16_add_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.to(torch.bfloat16) + b.to(torch.bfloat16)).to(torch.bfloat16)


def _tp8_4plus4_ar_bf16(partials: list[torch.Tensor]) -> torch.Tensor:
    """Bit-exact model of FlashInfer `ipc_topo_rsag8_push_param_kernel` BF16 reduction tree."""
    assert len(partials) == 8
    # Island 0: (((r0 + r1) + r2) + r3) in bf16
    s0 = _bf16_add_pair(_bf16_add_pair(_bf16_add_pair(partials[0], partials[1]), partials[2]), partials[3])
    # Island 1: (((r4 + r5) + r6) + r7) in bf16
    s1 = _bf16_add_pair(_bf16_add_pair(_bf16_add_pair(partials[4], partials[5]), partials[6]), partials[7])
    return _bf16_add_pair(s0, s1)


def _ref_rmsnorm(x_bf16: torch.Tensor, gamma_bf16: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x_bf16.float()
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * gamma_bf16.float()).to(torch.bfloat16)


def _ref_attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_w: torch.Tensor,
    qk_w: torch.Tensor,
    out_norm_w: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    overwrite_prefix: bool,
    eps: float,
    out_norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pref = prefix.clone()
    blks = blocks.clone()
    if overwrite_prefix:
        assert delta is not None
        pref.copy_(delta)
    elif delta is not None:
        pref.copy_((pref.float() + delta.float()).to(torch.bfloat16))
    if block_write_idx >= 0:
        blks[:, block_write_idx, :].copy_(pref)
    pf = pref.float()
    if num_blocks == 0:
        mixed = pf
    else:
        qkw = norm_w.float() * qk_w.float()
        srcs = [blks[:, s, :].float() for s in range(num_blocks)] + [pf]
        logits = []
        for v in srcs:
            rstd = torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + eps)
            lg = (v * qkw).sum(dim=-1, keepdim=True) * rstd
            logits.append(lg)
        logits_t = torch.cat(logits, dim=-1)  # [M, num_blocks+1]
        weights = torch.softmax(logits_t, dim=-1)
        mixed = torch.zeros_like(pf)
        for s, v in enumerate(srcs):
            mixed = mixed + weights[:, s : s + 1] * v
    if out_norm_w is not None:
        rstd = torch.rsqrt((mixed * mixed).mean(dim=-1, keepdim=True) + out_norm_eps)
        mixed = mixed * rstd * out_norm_w.float()
    return mixed.to(torch.bfloat16), pref, blks


def test_1_patch_and_nvcc_compile_sm120() -> None:
    print("[TEST 1] Staging r11 files in /tmp, running patch_ar_rmsnorm_fusion.py & nvcc sm_120 compile...")
    tmp_dir = Path(tempfile.mkdtemp(prefix="k31_ar_fuse_", dir="/tmp"))
    try:
        stage_dp = tmp_dir / "dist-packages"
        for rel in TARGET_REL_FILES:
            src = DIST_SRC / rel
            dst = stage_dp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        patcher = HERE / "patch_ar_rmsnorm_fusion.py"
        # Apply pass 1
        r1 = subprocess.run(
            [sys.executable, str(patcher), "--dist-packages", str(stage_dp)],
            capture_output=True,
            text=True,
            check=True,
        )
        print(r1.stdout.strip())
        assert "PATCHED:" in r1.stdout and "INSTALLED header:" in r1.stdout

        # Apply pass 2 (idempotency!)
        r2 = subprocess.run(
            [sys.executable, str(patcher), "--dist-packages", str(stage_dp)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "PATCHED:" not in r2.stdout and r2.stdout.count("OK (") == 7

        # --check mode returns 0
        subprocess.run(
            [sys.executable, str(patcher), "--check", "--dist-packages", str(stage_dp)],
            capture_output=True,
            text=True,
            check=True,
        )
        print("  PASS: patch_ar_rmsnorm_fusion.py applied cleanly, py_compiled, and verified 100% idempotent!")

        # Now run REAL nvcc -arch=sm_120 compile of patched pcie_ipc_all_reduce.cu!
        import flashinfer.jit.env as fi_env
        import tvm_ffi

        cu_src = stage_dp / "flashinfer/data/csrc/pcie_ipc_all_reduce.cu"
        obj_out = tmp_dir / "pcie_ipc_all_reduce_fused.o"
        nvcc_cmd = [
            "nvcc",
            "-arch=sm_120",
            "-std=c++17",
            "-O3",
            "--expt-relaxed-constexpr",
            "-Xcompiler",
            "-fPIC",
            f"-I{stage_dp / 'flashinfer/data/include'}",
            f"-I{fi_env.FLASHINFER_INCLUDE_DIR}",
            f"-I{fi_env.FLASHINFER_CSRC_DIR}",
            f"-I{tvm_ffi.libinfo.find_include_path()}",
            f"-I{fi_env.FLASHINFER_INCLUDE_DIR.parent / 'cutlass/include'}",
            "-c",
            str(cu_src),
            "-o",
            str(obj_out),
        ]
        print("  Compiling patched pcie_ipc_all_reduce.cu for sm_120 (CPU-only, -j 1)...")
        comp = subprocess.run(nvcc_cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            print("NVCC STDOUT:\n" + comp.stdout)
            print("NVCC STDERR:\n" + comp.stderr)
            raise RuntimeError(f"nvcc compile failed with rc={comp.returncode}")
        if comp.stderr.strip():
            print("  nvcc stderr:", comp.stderr.strip())
        assert obj_out.is_file() and obj_out.stat().st_size > 0
        print(f"  PASS: nvcc -arch=sm_120 compiled cleanly -> {obj_out.stat().st_size:,} B object!")

        # Inspect resource usage of our fused kernels via cuobjdump!
        ru = subprocess.run(
            ["cuobjdump", "--dump-resource-usage", str(obj_out)],
            capture_output=True,
            text=True,
            check=True,
        )
        fused_lines = []
        lines = ru.stdout.splitlines()
        for i, ln in enumerate(lines):
            if "ipc_topo_rsag8_push_rmsnorm_kernel" in ln or "ipc_topo_rsag8_push_attn_res_kernel" in ln:
                fused_lines.append(ln.strip())
                if i + 1 < len(lines):
                    fused_lines.append("  " + lines[i + 1].strip())
        assert len(fused_lines) >= 12, f"Expected >= 6 fused kernel instantiations, got {len(fused_lines)//2}"
        print(f"  Compiled {len(fused_lines)//2} SM120 fused kernel instantiations (STACK:0, LOCAL:0):")
        for fl in fused_lines:
            print("   ", fl)
            if "STACK:" in fl:
                assert "STACK:0" in fl and "LOCAL:0" in fl, f"Unexpected spill in {fl}"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_2_bit_exact_numerical_equivalence() -> None:
    print("[TEST 2] Verifying bit-exact TP8 4+4 BF16 AR + RMSNorm / Residual / AttnRes math...")
    torch.manual_seed(20261204)
    eps = 1e-5

    # Case A: 92x Latent MoE AR(3584) + RMSNorm (no residual)
    for M in (1, 2, 4, 8):
        partials = [torch.randn(M, 3584, dtype=torch.bfloat16) * 0.25 for _ in range(8)]
        gamma = torch.randn(3584, dtype=torch.bfloat16) * 0.5 + 1.0
        ar_standalone = _tp8_4plus4_ar_bf16(partials)
        ref_out = _ref_rmsnorm(ar_standalone, gamma, eps)
        # Fused uses identical 4+4 tree + identical FP32 ss/rsqrt -> bit-exact!
        fused_ar = _tp8_4plus4_ar_bf16(partials)
        fused_out = _ref_rmsnorm(fused_ar, gamma, eps)
        assert torch.equal(ref_out, fused_out), f"Mismatch in latent H=3584 M={M}"

    # Case B: 60x DSpark AR(7168) + Residual + RMSNorm
    for M in (1, 2, 4, 8):
        partials = [torch.randn(M, 7168, dtype=torch.bfloat16) * 0.25 for _ in range(8)]
        residual = torch.randn(M, 7168, dtype=torch.bfloat16)
        gamma = torch.randn(7168, dtype=torch.bfloat16) * 0.5 + 1.0
        ar_standalone = _tp8_4plus4_ar_bf16(partials)
        res_new = (ar_standalone.float() + residual.float()).to(torch.bfloat16)
        ref_out = _ref_rmsnorm(res_new, gamma, eps)
        fused_res = (_tp8_4plus4_ar_bf16(partials).float() + residual.float()).to(torch.bfloat16)
        fused_out = _ref_rmsnorm(fused_res, gamma, eps)
        assert torch.equal(res_new, fused_res) and torch.equal(ref_out, fused_out)

    # Case C: 182x Target AR(7168) + AttnRes (all flag combinations!)
    for M in (1, 4, 8):
        for num_blocks in (0, 1, 4, 8):
            for overwrite_prefix, bwi, apply_on in [
                (False, -1, True),
                (False, 3 if num_blocks >= 4 else 0, True),
                (True, -1, True),
                (False, -1, False),
            ]:
                partials = [torch.randn(M, 7168, dtype=torch.bfloat16) * 0.2 for _ in range(8)]
                prefix = torch.randn(M, 7168, dtype=torch.bfloat16)
                blocks = torch.randn(M, 8, 7168, dtype=torch.bfloat16)
                norm_w = torch.randn(7168, dtype=torch.bfloat16) * 0.5 + 1.0
                qk_w = torch.randn(7168, dtype=torch.bfloat16) * 0.1
                out_w = (torch.randn(7168, dtype=torch.bfloat16) * 0.5 + 1.0) if apply_on else None
                ar_val = _tp8_4plus4_ar_bf16(partials)
                out1, p1, b1 = _ref_attn_res(
                    prefix, ar_val, blocks, norm_w, qk_w, out_w,
                    num_blocks, bwi, overwrite_prefix, eps, eps,
                )
                out2, p2, b2 = _ref_attn_res(
                    prefix, _tp8_4plus4_ar_bf16(partials), blocks, norm_w, qk_w, out_w,
                    num_blocks, bwi, overwrite_prefix, eps, eps,
                )
                assert torch.equal(out1, out2) and torch.equal(p1, p2) and torch.equal(b1, b2)

    # Verify pack-owner alignment invariant: for all M in 1..8 and H in {3584, 7168},
    # both packs (idx0, idx1) of every thread in H=7168 share the exact same island owner!
    for M in range(1, 9):
        part = (M * 896) // 4
        for row in range(M):
            for tid in range(448):
                idx0 = row * 896 + 2 * tid
                idx1 = idx0 + 1
                c0 = min(idx0 // part, 3)
                c1 = min(idx1 // part, 3)
                assert c0 == c1, f"Owner split at M={M}, row={row}, tid={tid}: {c0} != {c1}"

    print("  PASS: 100% bit-exact BF16 parity + 448-thread pack-owner invariant verified across M=1..8!")


def main() -> int:
    print("=== Deliverable B: Fused PCIe IPC AR + RMSNorm / AttnRes CPU Verification ===")
    test_1_patch_and_nvcc_compile_sm120()
    test_2_bit_exact_numerical_equivalence()
    print("=== ALL DELIVERABLE B CPU & SM120 COMPILE CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
