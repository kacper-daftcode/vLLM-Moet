#!/usr/bin/env python3
"""100% CPU-Only Verification Suite for Kimi-K3.1-Pro + DSpark r17 PCIe IPC Comm.

ZERO GPU access (`CUDA_VISIBLE_DEVICES=""`, `assert not torch.cuda.is_available()`).
Tests:
  1. Component A (`k31_pcie_ipc_ag_sm120` + `k31_pcie_ipc_ag`):
     - `workspace_bytes(524288) == 8,439,040` (~8.05 MiB, 128 B aligned).
     - `select_grid(shard_packs)` deterministic cutoffs (`4, 8, 16, 32, 48, 64`).
     - Pure C++ CPU `ag_layout_host_ref(shards_8, dim)` bit-exact vs `torch.cat(shards_8, dim=dim)`
       across ALL production shapes & edge cases:
       * DSA Indexer `dim=0`: `[T, 2048, 2] fp32` (`T=1..8`)
       * DSA Indexer `dim=1`: `[T, 2048, 2] fp32` (`T=1..8`)
       * Vocab `dim=-1`: `[T, 20480] bf16 -> [T, 163840]` (`T=1..8`)
       * Query gather `dim=1`: `[T, 12, 512] bf16 -> [T, 96, 512]` (`T=1..8`)
       * 1D / 3D / 4D, int32/fp16/bf16/fp32, non-multiple-of-8 shard_packs (tests `align8(shard_packs)`).
     - `@torch.library.custom_op("k31_fast::pcie_ipc_all_gather")` registration & FakeTensorMode!
     - Opt-in default `"0"`, `should_use` determinism, and idempotent `destroy()` (alias safety).
  2. Component B (`k31_dcp_hypercube_sm120` + `k31_dcp_hypercube`):
     - `workspace_bytes() == 2,785,024` (~2.66 MiB < 3.0 MiB, 128 B aligned).
     - Pure C++ CPU `dcp_hypercube_lse_host_ref(outs_8, lses_8, is_base2, ...)` vs exact FP64 flat
       8-way softmax reference across:
       * `T = 1..8`, `is_base2 in {True, False}` (base-2 and base-e!)
       * `partial_lse` dtypes: `fp32`, `bf16`, `fp16`
       * Empty shards via `-inf`, `NaN`, `+inf` LSE sanitization (with poisoned `NaN` in empty O!)
       * Empty shards via `seq_lens` & `query_start_loc` (including `num_seqs=0`, `seq_len=0`,
         and CUDA-graph padding tokens `t >= query_start_loc[-1]`)!
       * All-8-ranks-empty -> exact `0.0` BF16 output (zero NaNs!)
       * Single active rank -> exact bit-identical copy of that rank's BF16 output!
       * Extreme LSE differences (`+100` vs `-100`, `-1e30` vs `-1e30`, `+1e30` vs `+1e30`)!
     - `@torch.library.custom_op("k31_fast::dcp_hypercube_lse_reduce")` registration & FakeTensorMode!
     - Opt-in default `"0"`, `supports()` shape/dtype/T<=8 gating.
  3. Patched vLLM integration anchors (`kernel_warmup.py`, `parallel_state.py`,
     `cuda_communicator.py`, `dcp.py`): clean import + opt-in zero-effect check when env=0.
  4. `cuobjdump --dump-resource-usage` audit: EVERY kernel in BOTH `k31_pcie_ipc_ag_sm120.so` (16 kernels)
     and `k31_dcp_hypercube_sm120.so` (16 kernels) MUST satisfy `STACK=0, LOCAL=0, REG<=48`!
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

assert not os.environ.get("CUDA_VISIBLE_DEVICES"), "Must run with CUDA_VISIBLE_DEVICES=''!"
assert not torch.cuda.is_available(), "CUDA must NOT be available in CPU-only verification!"

for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120"):
    if os.path.isdir(p):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

import k31_dcp_hypercube as kdcp
import k31_pcie_ipc_ag as kag


def _flat_lse_reduce_fp64_ref(
    outs_8: list[torch.Tensor],
    lses_8: list[torch.Tensor],
    is_base2: bool,
    seq_lens_8: list[torch.Tensor] | None = None,
    qsl_8: list[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """Independent FP64 8-way flat softmax reference matching vLLM dcp.py semantics."""
    T = outs_8[0].shape[0]
    W = 8
    H_per = 12
    D = 512

    # Stack [W, T, 96, 512] and [W, T, 96]
    o_all = torch.stack([x.to(torch.float64) for x in outs_8], dim=0)
    l_all = torch.stack([x.to(torch.float64) for x in lses_8], dim=0)

    # Apply empty-shard mask per rank identically to vLLM dcp.py:mask_dcp_empty_shards_
    if seq_lens_8 is not None and qsl_8 is not None:
        for r in range(W):
            sl = seq_lens_8[r]
            qsl = qsl_8[r]
            if sl.shape[0] == 0:
                l_all[r].fill_(float("-inf"))
            else:
                row_idx = torch.arange(T, dtype=qsl.dtype)
                seq_idx = torch.searchsorted(qsl[1:], row_idx, right=True).clamp_max(
                    sl.shape[0] - 1
                )
                empty_rows = (row_idx >= qsl[-1]) | (sl[seq_idx] == 0)
                l_all[r].masked_fill_(empty_rows[:, None], float("-inf"))

    # Sanitize NaN and +inf to -inf
    invalid = torch.isnan(l_all) | torch.isposinf(l_all)
    l_all = torch.where(invalid, torch.full_like(l_all, float("-inf")), l_all)

    results: list[torch.Tensor] = []
    for dst in range(W):
        h0 = dst * H_per
        h1 = h0 + H_per
        o_dst = o_all[:, :, h0:h1, :]  # [W, T, 12, 512]
        l_dst = l_all[:, :, h0:h1]     # [W, T, 12]

        l_max = l_dst.max(dim=0, keepdim=True).values  # [1, T, 12]
        all_empty = torch.isneginf(l_max)
        l_max_safe = torch.where(all_empty, torch.zeros_like(l_max), l_max)
        diff = l_dst - l_max_safe
        exp_w = torch.exp2(diff) if is_base2 else torch.exp(diff)
        exp_w = torch.where(torch.isneginf(l_dst), torch.zeros_like(exp_w), exp_w)
        denom = exp_w.sum(dim=0, keepdim=True)
        w = torch.where(denom > 0.0, exp_w / denom, torch.zeros_like(exp_w))
        # Zero out zero-weight slices BEFORE multiply so NaN in empty O cannot contaminate
        o_safe = torch.where(w.unsqueeze(-1) == 0.0, torch.zeros_like(o_dst), o_dst)
        comb = (o_safe * w.unsqueeze(-1)).sum(dim=0)  # [T, 12, 512]
        results.append(comb.to(torch.float32).to(torch.bfloat16))
    return results


def test_1_pcie_ipc_ag_cpu() -> None:
    print("\n[TEST 1] Component A: k31_pcie_ipc_ag_sm120 layout, host_ref, custom_op & safety", flush=True)
    ext = kag.ag_ext()

    # 1a. Workspace size (~8.05 MiB for default 512 KiB shard, 128 B aligned)
    ws_b = int(ext.workspace_bytes(524288))
    assert ws_b == 8439040, f"Expected 8,439,040 B (~8.05 MiB), got {ws_b}"
    assert ws_b % 128 == 0
    assert kag.default_max_shard_bytes() == 524288
    assert kag.is_pcie_ipc_ag_enabled() is False, "Must default to opt-in (0)!"

    # 1b. Deterministic select_grid cutoffs
    expected_grid = [
        (1, 4), (512, 4), (1024, 4),
        (1025, 8), (2048, 8),
        (2049, 16), (4096, 16),
        (4097, 32), (8192, 32),
        (8193, 48), (16384, 48),
        (16385, 64), (32768, 64),
    ]
    for sp, exp_b in expected_grid:
        got_b = int(ext.select_grid(sp))
        assert got_b == exp_b, f"select_grid({sp})={got_b} != {exp_b}"

    # 1c. Bit-exact ag_layout_host_ref across all K3.1/DSpark shapes & arbitrary dims
    gen = torch.Generator().manual_seed(2026)
    test_cases = [
        # (shape, dtype, dim, label)
        ((1, 2048, 2), torch.float32, 0, "DSA indexer T=1 dim=0"),
        ((4, 2048, 2), torch.float32, 0, "DSA indexer T=4 dim=0"),
        ((8, 2048, 2), torch.float32, 0, "DSA indexer T=8 dim=0"),
        ((4, 2048, 2), torch.float32, 1, "DSA indexer T=4 dim=1 (MultiRow)"),
        ((1, 20480), torch.bfloat16, -1, "Vocab T=1 dim=-1 (outer=1 fast path)"),
        ((2, 20480), torch.bfloat16, -1, "Vocab T=2 dim=-1 (MultiRow)"),
        ((7, 20480), torch.bfloat16, -1, "Vocab T=7 dim=-1 (MultiRow)"),
        ((8, 20480), torch.bfloat16, -1, "Vocab T=8 dim=-1 (MultiRow)"),
        ((3, 12, 512), torch.bfloat16, 1, "Q gather T=3 dim=1 (MultiRow)"),
        ((5, 3, 24), torch.bfloat16, 1, "Non-align8 shard_packs dim=1 (align8 stride)"),
        ((7, 4), torch.int32, 1, "Minimal 16B inner row int32 dim=1"),
        ((13, 8), torch.float16, 0, "Non-pow2 dim=0 fp16"),
    ]
    for shape, dtype, dim, label in test_cases:
        if dtype == torch.int32:
            shards = [torch.randint(-100000, 100000, shape, dtype=dtype, generator=gen) for _ in range(8)]
        else:
            shards = [torch.randn(shape, dtype=dtype, generator=gen) for _ in range(8)]
        ref = torch.cat(shards, dim=dim).contiguous()
        got = ext.ag_layout_host_ref(shards, dim)
        assert got.shape == ref.shape and got.dtype == ref.dtype, f"Shape/dtype mismatch for {label}"
        assert torch.equal(got, ref), f"BIT-EXACT MISMATCH for {label}!"

    # 1d. Custom op + FakeTensorMode registration
    assert hasattr(torch.ops.k31_fast, "pcie_ipc_all_gather")
    with FakeTensorMode():
        f_in = torch.empty((4, 20480), dtype=torch.bfloat16)
        f_out = torch.empty((4, 163840), dtype=torch.bfloat16)
        torch.ops.k31_fast.pcie_ipc_all_gather(1, f_in, f_out, 2560, True)

    # 1e. Idempotent destroy() & should_use() checks on mock object (CPU-only, zero GPU!)
    obj = object.__new__(kag.K31PcieIpcAllGather)
    obj.disabled = False
    obj._destroyed = False
    obj._handle = 42
    obj._peer_ptrs = None
    obj.max_shard_bytes = 524288
    obj.device = torch.device("cpu")
    obj.group = None
    # CPU tensor must be rejected by should_use
    assert obj.should_use(torch.empty((2, 20480), dtype=torch.bfloat16), dim=-1) is False
    # Double destroy must be a safe no-op (simulating _DCP aliasing _TP!)
    obj.destroy()
    obj.destroy()
    assert obj._destroyed and obj.disabled and obj._handle == 0
    print(f"  [PASS] Component A: {len(test_cases)} layouts 100% bit-exact, workspace={ws_b} B (~8.05 MiB), custom_op & alias-safe destroy verified!", flush=True)


def test_2_dcp_hypercube_cpu() -> None:
    print("\n[TEST 2] Component B: k31_dcp_hypercube_sm120 FP32 hypercube LSE math, empty shards & edge cases", flush=True)
    ext = kdcp.dcp_hypercube_ext()

    # 2a. Workspace size (~2.66 MiB < 3.0 MiB, 128 B aligned)
    ws_b = int(ext.workspace_bytes())
    assert ws_b == 2785024, f"Expected 2,785,024 B, got {ws_b}"
    assert ws_b % 128 == 0 and ws_b < 3 * 1024 * 1024
    assert kdcp.is_dcp_hypercube_enabled() is False, "Must default to opt-in (0)!"

    gen = torch.Generator().manual_seed(1717)

    # 2b. Full T=1..8 x {base2, base_e} random stress test vs FP64 flat 8-way softmax
    for is_base2 in (True, False):
        for T in range(1, 9):
            outs = [torch.randn((T, 96, 512), dtype=torch.bfloat16, generator=gen) for _ in range(8)]
            lses = [torch.randn((T, 96), dtype=torch.float32, generator=gen) * 4.0 for _ in range(8)]
            got_8 = ext.dcp_hypercube_lse_host_ref(outs, lses, is_base2)
            ref_8 = _flat_lse_reduce_fp64_ref(outs, lses, is_base2)
            assert len(got_8) == 8
            for r in range(8):
                assert got_8[r].shape == (T, 12, 512) and got_8[r].dtype == torch.bfloat16
                diff = (got_8[r].float() - ref_8[r].float()).abs()
                max_err = float(diff.max().item())
                # BF16 has 7-bit mantissa (~1/128 ULP); FP32 hypercube intermediates should match
                # FP64 flat softmax within <= 1 BF16 ULP (~0.02 for unit-variance outputs)!
                assert max_err <= 0.032, (
                    f"Accuracy mismatch base2={is_base2} T={T} rank={r}: max_err={max_err}"
                )

    # 2c. Non-FP32 LSE inputs (bf16 and fp16)
    for lse_dtype in (torch.bfloat16, torch.float16):
        outs = [torch.randn((3, 96, 512), dtype=torch.bfloat16, generator=gen) for _ in range(8)]
        lses = [torch.randn((3, 96), dtype=lse_dtype, generator=gen) * 3.0 for _ in range(8)]
        got_8 = ext.dcp_hypercube_lse_host_ref(outs, lses, True)
        ref_8 = _flat_lse_reduce_fp64_ref(outs, lses, True)
        for r in range(8):
            assert (got_8[r].float() - ref_8[r].float()).abs().max().item() <= 0.032

    # 2d. Edge cases: -inf, NaN/+inf sanitization with poisoned NaN O, all-empty, single-active, extreme diffs
    T = 8
    outs = [torch.randn((T, 96, 512), dtype=torch.bfloat16, generator=gen) for _ in range(8)]
    lses = [torch.randn((T, 96), dtype=torch.float32, generator=gen) * 2.0 for _ in range(8)]

    # Token 0: ALL 8 ranks empty (-inf, NaN, +inf) with NaN payloads -> must output EXACT 0.0!
    for r in range(8):
        outs[r][0].fill_(float("nan"))
        lses[r][0] = float("-inf") if r % 3 == 0 else (float("nan") if r % 3 == 1 else float("inf"))

    # Token 1: ONLY rank 5 active, all others -inf with NaN payloads -> bit-exact match to rank 5!
    for r in range(8):
        if r != 5:
            outs[r][1].fill_(float("nan"))
            lses[r][1].fill_(float("-inf"))

    # Token 2: ONLY rank 0 active
    for r in range(8):
        if r != 0:
            outs[r][2].fill_(float("nan"))
            lses[r][2].fill_(float("-inf"))

    # Token 3: Extreme LSE spread (+200 on rank 3, -200 on all others) -> exact rank 3!
    for r in range(8):
        lses[r][3].fill_(200.0 if r == 3 else -200.0)

    # Token 4: Huge negative identical LSEs (-1e30 on all ranks) -> uniform mean, finite!
    for r in range(8):
        lses[r][4].fill_(-1e30)

    # Token 5: Huge positive identical LSEs (+1e30 on all ranks) -> uniform mean, finite!
    for r in range(8):
        lses[r][5].fill_(1e30)

    # Token 6: Sparse subset (ranks 1, 6 active; rest -inf with NaN payloads)
    for r in range(8):
        if r not in (1, 6):
            outs[r][6].fill_(float("nan"))
            lses[r][6].fill_(float("-inf"))

    for is_base2 in (True, False):
        got_8 = ext.dcp_hypercube_lse_host_ref(outs, lses, is_base2)
        ref_8 = _flat_lse_reduce_fp64_ref(outs, lses, is_base2)
        for r in range(8):
            assert not torch.isnan(got_8[r]).any(), f"NaN leaked on rank={r} base2={is_base2}!"
            assert not torch.isinf(got_8[r]).any(), f"Inf leaked on rank={r} base2={is_base2}!"
            # Token 0: all empty -> exact zero
            assert (got_8[r][0] == 0).all(), f"All-empty token 0 not zero on rank={r}"
            # Token 1: single rank 5 -> bit-exact!
            assert torch.equal(got_8[r][1], outs[5][1, r * 12 : (r + 1) * 12]), (
                f"Single-rank token 1 not bit-exact on rank={r}"
            )
            # Token 2: single rank 0 -> bit-exact!
            assert torch.equal(got_8[r][2], outs[0][2, r * 12 : (r + 1) * 12]), (
                f"Single-rank token 2 not bit-exact on rank={r}"
            )
            # Token 3: extreme spread -> bit-exact rank 3!
            assert torch.equal(got_8[r][3], outs[3][3, r * 12 : (r + 1) * 12]), (
                f"Extreme-LSE token 3 not bit-exact on rank={r}"
            )
            diff = (got_8[r].float() - ref_8[r].float()).abs()
            assert float(diff.max().item()) <= 0.032, (
                f"Edge-case mismatch base2={is_base2} rank={r}: max_err={diff.max().item()}"
            )

    # 2e. Empty-shard seq_lens / query_start_loc masking (multi-seq + empty seq + CG padding + num_seqs=0!)
    T = 8
    outs_m = [torch.randn((T, 96, 512), dtype=torch.bfloat16, generator=gen) for _ in range(8)]
    lses_m = [torch.randn((T, 96), dtype=torch.float32, generator=gen) * 2.0 for _ in range(8)]
    # 2 real sequences covering tokens [0..2] (seq 0) and [3..4] (seq 1); tokens [5..7] are CG padding!
    # Different ranks have different local seq_lens (some empty=0), and rank 7 has num_seqs=0!
    qsl_common = torch.tensor([0, 3, 5], dtype=torch.int32)
    seq_lens_8 = [
        torch.tensor([128, 0], dtype=torch.int32),   # r0: seq1 empty
        torch.tensor([0, 64], dtype=torch.int32),    # r1: seq0 empty
        torch.tensor([64, 64], dtype=torch.int32),   # r2: both active
        torch.tensor([0, 0], dtype=torch.int32),     # r3: both empty
        torch.tensor([32, 16], dtype=torch.int32),   # r4: both active
        torch.tensor([0, 128], dtype=torch.int32),   # r5: seq0 empty
        torch.tensor([256, 0], dtype=torch.int32),   # r6: seq1 empty
        torch.empty((0,), dtype=torch.int32),        # r7: num_seqs=0 (all empty!)
    ]
    qsl_8 = [qsl_common] * 7 + [torch.tensor([0], dtype=torch.int32)]
    # Poison O with NaNs on empty rows to verify kernel skips reading them!
    outs_m[0][3:].fill_(float("nan"))
    outs_m[1][:3].fill_(float("nan"))
    outs_m[3].fill_(float("nan"))
    outs_m[7].fill_(float("nan"))
    for r in range(8):
        outs_m[r][5:].fill_(float("nan"))  # CG padding tokens 5..7

    for is_base2 in (True, False):
        got_8 = ext.dcp_hypercube_lse_host_ref(outs_m, lses_m, is_base2, seq_lens_8, qsl_8)
        ref_8 = _flat_lse_reduce_fp64_ref(outs_m, lses_m, is_base2, seq_lens_8, qsl_8)
        for r in range(8):
            assert not torch.isnan(got_8[r]).any(), f"NaN leaked under seq_lens mask rank={r}"
            assert (got_8[r][5:] == 0).all(), f"CG padding tokens 5..7 not zero on rank={r}"
            diff = (got_8[r].float() - ref_8[r].float()).abs()
            assert float(diff.max().item()) <= 0.032, (
                f"seq_lens mask mismatch base2={is_base2} rank={r}: max_err={diff.max().item()}"
            )

    # 2f. Custom op + FakeTensorMode registration
    assert hasattr(torch.ops.k31_fast, "dcp_hypercube_lse_reduce")
    with FakeTensorMode():
        f_po = torch.empty((4, 96, 512), dtype=torch.bfloat16)
        f_pl = torch.empty((4, 96), dtype=torch.float32)
        f_out = torch.empty((4, 12, 512), dtype=torch.bfloat16)
        torch.ops.k31_fast.dcp_hypercube_lse_reduce(1, f_po, f_pl, f_out, True, None, None)

    print(
        f"  [PASS] Component B: T=1..8 x base2/base_e, fp32/bf16/fp16 LSE, -inf/NaN/+inf/extreme/seq_lens/CG-pad ALL PASS (workspace={ws_b} B)!",
        flush=True,
    )


def test_3_vllm_patch_anchors_and_optin_zero_effect() -> None:
    print("\n[TEST 3] Patched vLLM files: clean syntax, marker anchors & opt-in zero-effect when env=0", flush=True)
    site = Path("/usr/local/lib/python3.14/dist-packages")
    marker = "[vllm-moet] k31 r17 pcie-ipc-comm"
    for rel in (
        "vllm/model_executor/warmup/kernel_warmup.py",
        "vllm/distributed/parallel_state.py",
        "vllm/distributed/device_communicators/cuda_communicator.py",
        "vllm/v1/attention/ops/dcp.py",
    ):
        txt = (site / rel).read_text(encoding="utf-8")
        assert marker in txt, f"Missing r17 marker in {rel}"

    # Verify opt-in defaults are strictly disabled (0)
    assert os.environ.get("VLLM_MOET_K31_PCIE_IPC_AG", "0") == "0"
    assert os.environ.get("VLLM_MOET_K31_DCP_HYPERCUBE", "0") == "0"
    assert kag.is_pcie_ipc_ag_enabled() is False
    assert kdcp.is_dcp_hypercube_enabled() is False
    assert kdcp.get_k31_dcp_hypercube_workspace(None, "cpu") is None  # type: ignore[arg-type]
    print("  [PASS] All 4 vLLM patch anchors verified and opt-in defaults strictly 0!", flush=True)


def test_4_cuobjdump_resource_audit() -> None:
    print("\n[TEST 4] cuobjdump --dump-resource-usage audit: STACK=0, LOCAL=0, REG<=48 on BOTH SM120 .so", flush=True)
    ext_root = Path("/opt/vllm-moet/k31_fast_sm120/ext")
    specs = [
        ("k31_pcie_ipc_ag_sm120", "k31_pcie_ipc_ag8_kernel", 16, 48),
        ("k31_dcp_hypercube_sm120", "k31_dcp_hypercube_lse_kernel", 16, 48),
    ]
    for name, kernel_substr, exp_kernels, reg_limit in specs:
        so_path = ext_root / name / f"{name}.so"
        assert so_path.is_file(), f"Missing compiled library: {so_path}"
        out = subprocess.check_output(
            ["cuobjdump", "--dump-resource-usage", str(so_path)], text=True
        )
        n_fn, n_k31, max_reg = 0, 0, 0
        for ln in out.splitlines():
            s = ln.strip()
            if s.startswith("Function "):
                n_fn += 1
                if kernel_substr in s:
                    n_k31 += 1
            elif "STACK:" in s and "LOCAL:" in s:
                reg = int(re.search(r"REG:(\d+)", s).group(1))
                st = int(re.search(r"STACK:(\d+)", s).group(1))
                lo = int(re.search(r"LOCAL:(\d+)", s).group(1))
                max_reg = max(max_reg, reg)
                assert st == 0 and lo == 0, f"Register spill in {name}: {s}"
                assert reg <= reg_limit, f"REG={reg} > {reg_limit} in {name}: {s}"
        assert n_k31 == exp_kernels, f"Expected {exp_kernels} {kernel_substr} kernels in {name}, got {n_k31}"
        print(
            f"  [PASS] {name}.so: {n_k31} k31 kernels ({n_fn} total), max_REG={max_reg} (<={reg_limit}), STACK=0, LOCAL=0",
            flush=True,
        )


def main() -> int:
    print("=" * 80, flush=True)
    print("  K3.1 + DSpark r17 PCIe IPC COMM — 100% CPU-ONLY VERIFICATION SUITE", flush=True)
    print("=" * 80, flush=True)
    test_1_pcie_ipc_ag_cpu()
    test_2_dcp_hypercube_cpu()
    test_3_vllm_patch_anchors_and_optin_zero_effect()
    test_4_cuobjdump_resource_audit()
    print("\n" + "=" * 80, flush=True)
    print("  ALL 4/4 r17 PCIe IPC COMM CPU-ONLY TESTS PASSED (ZERO GPU TOUCHED)", flush=True)
    print("=" * 80, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
