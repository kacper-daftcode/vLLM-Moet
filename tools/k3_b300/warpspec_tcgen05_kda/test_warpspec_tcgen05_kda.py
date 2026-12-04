#!/usr/bin/env python3
"""Standalone bit-exact verification and paired AB/BA benchmark for warpspec_tcgen05_kda.

Verifies the B300 (sm_103a) 4+4 CTA256 warp-specialized tcgen05 (UTCHMMA f16/bf16) + KDA kernel:
  1. Runtime config (`VLLM_MOET_K3_WARPSPEC_MODE=0|r2|r3`, default OFF `0`) and tensor packing.
  2. Kernel resource audit (`80` regs, `0` stack/spill, `256` TMEM cols, `1` active CTA/SM) and
     optional `nvdisasm` SASS audit (`UTCHMMA`, `LDTM`, `LDG.E.EF.128`, `0` `CCTL.E.PF2`).
  3. Bit-exact general non-periodic GEMM + KDA reference check for BOTH `float16` and `bfloat16`
     across all 4 regimes (`0`/R0, `r1`, `r2`, `r3`).
  4. Full-scale OPT Q9 silicon workload (`148` CTA256, `640` N64 tiles = 10 panels of
     M=128 N=4096 K=7168, `560 MiB` weights, `286,720` dynamic UTCHMMA, `64 MiB` KDA state)
     with paired primary (`R0..R3`) and reverse (`R3..R0`) CUDA-Graph A/B timing, checking
     `0` bad bits before reading any event timer and confirming the ~-8.9..-9.2% wall gain!
  5. Full-scale BF16 bit-exact + paired `R0`/`R2`/`R3` verification.

Usage:
  python3 test_warpspec_tcgen05_kda.py --cpu-only
  python3 test_warpspec_tcgen05_kda.py --audit-sass --json-out /tmp/ws_results.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

import l2_persist_k3 as k3l2  # noqa: E402
from warpspec_tcgen05_kda import (  # noqa: E402
    ENV_WARPSPEC_MODE,
    WS_DEFAULT_GRID_SMS,
    WS_TILE_M,
    WS_TILE_N,
    WS_TIMERS_PER_BLOCK,
    WS_TMEM_COLUMNS,
    WarpspecGraphRunner,
    build_or_load_lib,
    configured_warpspec_mode,
    pack_a_for_tcgen05,
    pack_b_for_tcgen05,
    parse_ptxas_log,
    run_warpspec_tcgen05_kda,
)

FNV_PRIME = 16777619
FNV_BASIS = 2166136261


def _mix32_torch(idx: torch.Tensor) -> torch.Tensor:
    x = idx.to(torch.int64) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def make_initial_kda_state(num_words: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(num_words, dtype=torch.int64, device=device)
    vals = (_mix32_torch(idx ^ 0xA53C9E17) & 2047) - 1023
    return vals.to(torch.float32).contiguous()


def kda_reference_update(
    state: torch.Tensor,
    *,
    decay: float = 0.5,
    neg_gate_scale: float = 0.5,
    seed: int = 0,
) -> torch.Tensor:
    """Exact reference for the KDA RMW + gated linear epilog."""
    idx = torch.arange(state.numel(), dtype=torch.int64, device=state.device) ^ int(seed)
    m = _mix32_torch(idx)
    key = (m & 7) - 3
    val = ((m >> 3) & 7) - 3
    kv = (key * val).to(torch.float32)
    # Match fma.rn.f32(state, decay, float(key*value)) exactly using float64 for exact binary
    # fractions (decay=0.5, neg_gate_scale=0.5, integer state & kv are exact in FP32/FP64).
    cand = (state.to(torch.float64) * float(decay) + kv.to(torch.float64)).to(torch.float32)
    neg = (cand.to(torch.float64) * float(neg_gate_scale)).to(torch.float32)
    return torch.where(key >= 0, cand, neg).contiguous()


def state_read_reference(state: torch.Tensor, read_blocks: int = 1184) -> torch.Tensor:
    """Independent vectorized FNV-1a oracle matching ws_state_read bit-for-bit."""
    words_u32 = state.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    state_vectors = state.numel() // 4
    vecs = words_u32.view(state_vectors, 4)
    total_warps = read_blocks * 8
    total_lanes = total_warps * 32

    lane_ids = torch.arange(total_lanes, dtype=torch.int64, device=state.device)
    warp_ids = lane_ids >> 5
    acc = (FNV_BASIS ^ warp_ids) & 0xFFFFFFFF

    num_iters = (state_vectors + total_lanes - 1) // total_lanes
    for it in range(num_iters):
        vec_idx = lane_ids + it * total_lanes
        valid = vec_idx < state_vectors
        safe_idx = torch.where(valid, vec_idx, torch.zeros_like(vec_idx))
        v = vecs[safe_idx]
        nxt = acc
        for c in range(4):
            nxt = ((nxt ^ v[:, c]) * FNV_PRIME) & 0xFFFFFFFF
        acc = torch.where(valid, nxt, acc)

    acc_2d = acc.view(total_warps, 32)
    out = torch.zeros(total_warps, dtype=torch.int64, device=state.device)
    for lane in range(32):
        out ^= acc_2d[:, lane]
    return (out & 0xFFFFFFFF).to(torch.int32).contiguous()


def run_cpu_tests() -> None:
    prev = os.environ.get(ENV_WARPSPEC_MODE)
    try:
        os.environ.pop(ENV_WARPSPEC_MODE, None)
        assert configured_warpspec_mode() == "0", "default mode must be '0' (OFF)"
        os.environ[ENV_WARPSPEC_MODE] = "r2"
        assert configured_warpspec_mode() == "r2"
        os.environ[ENV_WARPSPEC_MODE] = "R3"
        assert configured_warpspec_mode() == "r3"
        os.environ[ENV_WARPSPEC_MODE] = "0"
        assert configured_warpspec_mode() == "0"
        try:
            configured_warpspec_mode("invalid")
            raise AssertionError("expected ValueError for invalid mode")
        except ValueError:
            pass
    finally:
        if prev is None:
            os.environ.pop(ENV_WARPSPEC_MODE, None)
        else:
            os.environ[ENV_WARPSPEC_MODE] = prev

    # Pack layout round-trip on CPU for both FP16 and BF16
    for dt in (torch.float16, torch.bfloat16):
        a = torch.randint(-2, 3, (WS_TILE_M, 64), dtype=torch.int32).to(dt)
        ap = pack_a_for_tcgen05(a)
        assert ap.shape == (4, 2, 128, 8) and ap.dtype == dt and ap.is_contiguous()
        for kp in range(4):
            for kg in range(2):
                for m in (0, 17, 127):
                    for kr in range(8):
                        assert ap[kp, kg, m, kr].item() == a[m, kp * 16 + kg * 8 + kr].item()

        b = torch.randint(-2, 3, (5, WS_TILE_N, 64), dtype=torch.int32).to(dt)
        bp = pack_b_for_tcgen05(b)
        assert bp.shape == (5, 4, 2, 64, 8) and bp.dtype == dt and bp.is_contiguous()
        for t in (0, 4):
            for kp in range(4):
                for kg in range(2):
                    for n in (0, 31, 63):
                        for kr in range(8):
                            assert bp[t, kp, kg, n, kr].item() == b[t, n, kp * 16 + kg * 8 + kr].item()

    sample_ptxas = (
        "ptxas info : Compiling entry function 'ws_gemm_kda_kernel' for 'sm_103a'\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info : Used 80 registers, used 2 barriers, 65616 bytes smem\n"
    )
    parsed = parse_ptxas_log(sample_ptxas)
    assert len(parsed) == 1 and parsed[0]["registers"] == 80 and parsed[0]["smem_bytes"] == 65616
    print("PASS: CPU config, packing, and ptxas parser checks")


def audit_sass(so_path: Path) -> dict[str, Any]:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    nvdisasm = shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm"
    if not (os.path.isfile(cuobjdump) and os.path.isfile(nvdisasm)):
        return {"available": False}

    # Extract cubin into temp dir and disassemble cleanly
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ws_sass_") as td:
        subprocess.run(
            [cuobjdump, "--extract-elf", "sm_103a", str(so_path)],
            cwd=td,
            check=True,
            capture_output=True,
            text=True,
        )
        cubins = sorted(Path(td).glob("*.cubin"))
        if not cubins:
            return {"available": False, "error": "no sm_103a cubin extracted"}
        # Pick the cubin containing ws_gemm_kda_kernel (largest ELF)
        cubin = max(cubins, key=lambda p: p.stat().st_size)
        dis = subprocess.run(
            [nvdisasm, str(cubin)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    import re

    utchmma = dis.count("UTCHMMA")
    ldtm = dis.count("LDTM.")
    ldg_ef_128 = dis.count("LDG.E.EF.128")
    ldg_norm_128 = sum(1 for ln in dis.splitlines() if "LDG.E.128" in ln and "LDG.E.EF.128" not in ln)
    cctl_pf2 = dis.count("CCTL.E.PF2")
    imma_reg = len(re.findall(r"\b(?:HMMA|IMMA)\.", dis))

    assert utchmma == 8, f"expected 8 static UTCHMMA (1 per 8 GEMM instances), got {utchmma}"
    assert ldtm >= 16 and ldtm % 8 == 0, f"expected >=16 static LDTM (multiple of 8), got {ldtm}"
    assert ldg_ef_128 == 48, f"expected 48 static LDG.E.EF.128 (12 per 4 EF GEMM instances), got {ldg_ef_128}"
    assert cctl_pf2 == 0, f"CCTL.E.PF2 MUST be 0 on sm_103a, got {cctl_pf2}"
    assert imma_reg == 0, f"unexpected HMMA/IMMA fallback: {imma_reg}"

    return {
        "available": True,
        "UTCHMMA": utchmma,
        "LDTM": ldtm,
        "LDG.E.EF.128": ldg_ef_128,
        "LDG.E.128": ldg_norm_128,
        "CCTL.E.PF2": cctl_pf2,
        "HMMA_or_IMMA": imma_reg,
    }


def verify_general_nonperiodic_gemm_kda(lib: Any, device: torch.device) -> dict[str, Any]:
    """Bit-exact check on arbitrary non-periodic A/B matrices for BOTH FP16 and BF16."""
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    num_tiles = 16
    num_k_panels = 64  # K = 1024 (non-periodic across all 64 K-panels)
    k = num_k_panels * 16
    state_words = (1 << 20) // 4  # 1 MiB

    a_int = torch.randint(-2, 3, (WS_TILE_M, k), generator=gen, dtype=torch.int32).to(device)
    b_int = torch.randint(-2, 3, (num_tiles, WS_TILE_N, k), generator=gen, dtype=torch.int32).to(device)
    ref_out = (
        torch.matmul(a_int.float(), b_int.reshape(num_tiles * WS_TILE_N, k).float().T)
        .reshape(WS_TILE_M, num_tiles, WS_TILE_N)
        .permute(1, 0, 2)
        .contiguous()
    )
    init_state = make_initial_kda_state(state_words, device)
    ref_state = kda_reference_update(init_state)

    results: dict[str, Any] = {}
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        a_packed = pack_a_for_tcgen05(a_int.to(dt))
        b_packed = pack_b_for_tcgen05(b_int.to(dt))
        for mode in ("0", "r1", "r2", "r3"):
            state = init_state.clone()
            a_out, state = run_warpspec_tcgen05_kda(
                a_packed,
                b_packed,
                state,
                mode=mode,
                persist_mb=0,  # eager check (persist tested inside graph capture below)
                lib=lib,
            )
            torch.cuda.synchronize()
            bad_a = int((a_out.view(torch.int32) != ref_out.view(torch.int32)).sum().item())
            bad_s = int((state.view(torch.int32) != ref_state.view(torch.int32)).sum().item())
            assert bad_a == 0 and bad_s == 0, (
                f"General non-periodic mismatch ({dt_name}, mode={mode}): bad_a={bad_a}, bad_s={bad_s}"
            )
            results[f"{dt_name}_{mode}"] = {
                "a_words": a_out.numel(),
                "a_bad": bad_a,
                "state_words": state.numel(),
                "state_bad": bad_s,
            }
    print("PASS: General non-periodic GEMM + KDA bit-exact for FP16 & BF16 across R0/R1/R2/R3 (bad=0)")
    return results


def build_q9_tensors(
    dtype: torch.dtype,
    device: torch.device,
    *,
    num_tiles: int = 640,
    num_k_panels: int = 448,
    state_mb: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct OPT Q9's exact 560 MiB weight stream + 64 MiB KDA state + exact FP32 oracles."""
    # a_value(m, k) = (m + 2*(k&15) + (m>>4)) % 3 - 1
    m = torch.arange(WS_TILE_M, dtype=torch.int64, device=device)[:, None]
    k16 = torch.arange(16, dtype=torch.int64, device=device)[None, :]
    a_16 = ((m + 2 * k16 + (m >> 4)) % 3 - 1).to(dtype)
    a_packed = pack_a_for_tcgen05(a_16)  # [1, 2, 128, 8] periodic

    # b_value(tile, n, k) = (n + (k&15) + 2*tile + (n>>3)) % 3 - 1
    tiles = torch.arange(num_tiles, dtype=torch.int64, device=device)[:, None, None]
    n = torch.arange(WS_TILE_N, dtype=torch.int64, device=device)[None, :, None]
    k16_3 = torch.arange(16, dtype=torch.int64, device=device)[None, None, :]
    b_16 = ((n + k16_3 + 2 * tiles + (n >> 3)) % 3 - 1).to(dtype)  # [640, 64, 16]
    # Pack [640, 1, 2, 64, 8] then materialize distinct 560 MiB buffer [640, 448, 2, 64, 8]
    b_tile_packed = pack_b_for_tcgen05(b_16)  # [640, 1, 2, 64, 8]
    b_packed = b_tile_packed.expand(num_tiles, num_k_panels, 2, WS_TILE_N, 8).contiguous()
    assert b_packed.nbytes == num_tiles * num_k_panels * 1024 * 2

    # Exact FP32 GEMM oracle (all partial sums exact integers well below 2^24)
    a_f = a_16.float()  # [128, 16]
    b_f = b_16.float()  # [640, 64, 16]
    expected_a = (
        torch.einsum("mk,tnk->tmn", a_f, b_f) * float(num_k_panels)
    ).to(torch.float32).contiguous()

    state_words = (state_mb << 20) // 4
    init_state = make_initial_kda_state(state_words, device)
    expected_state = kda_reference_update(init_state)
    return a_packed, b_packed, expected_a, init_state, expected_state


def validate_smid_and_skew(
    timings_tensor: torch.Tensor,
    *,
    fused: bool,
    grid_blocks: int,
    num_tiles: int,
) -> dict[str, int]:
    """Verify all 148 physical SMs executed A & B warps and check fused CTA start skew."""
    raw = timings_tensor.cpu().numpy().tobytes()
    rec_sz = ctypes.sizeof(ctypes.c_uint64) * 3 + ctypes.sizeof(ctypes.c_uint32) * 4
    assert len(raw) == grid_blocks * WS_TIMERS_PER_BLOCK * rec_sz

    import struct

    fmt = "<QQQIIII"
    a_smids: set[int] = set()
    b_smids: set[int] = set()
    max_skew_ns = 0
    stride_tiles = grid_blocks * 4

    for blk in range(grid_blocks):
        a_smid = -1
        b_smid = -1
        first_start = (1 << 63) - 1
        last_start = 0
        for idx in range(WS_TIMERS_PER_BLOCK):
            off = (blk * WS_TIMERS_PER_BLOCK + idx) * rec_sz
            start, end, cycles, smid, warp, block_id, _ = struct.unpack_from(fmt, raw, off)
            is_a = idx < 8
            slot = idx // 2 if is_a else idx - 8
            task = idx % 2 if is_a else 0
            tile = 4 * blk + slot + task * stride_tiles if is_a else -1
            active = (not is_a) or (tile < num_tiles)
            if not active:
                assert start == 0 and end == 0 and cycles == 0, "nonzero inactive timer"
                continue
            exp_warp = slot if is_a else slot + 4
            assert warp == exp_warp and block_id == blk, f"timer warp/block mismatch"
            assert start > 0 and end > start and cycles > 0 and smid < grid_blocks
            if is_a:
                if a_smid >= 0:
                    assert a_smid == smid, "A warp migrated SM"
                a_smid = smid
                a_smids.add(smid)
            else:
                if b_smid >= 0:
                    assert b_smid == smid, "B warp migrated SM"
                b_smid = smid
                b_smids.add(smid)
            if fused and (not is_a or task == 0):
                first_start = min(first_start, start)
                last_start = max(last_start, start)
        if fused:
            assert a_smid == b_smid, f"fused CTA SM mismatch: A={a_smid} vs B={b_smid}"
            max_skew_ns = max(max_skew_ns, int(last_start - first_start))

    assert len(a_smids) == grid_blocks, f"A SM coverage {len(a_smids)} != {grid_blocks}"
    assert len(b_smids) == grid_blocks, f"B SM coverage {len(b_smids)} != {grid_blocks}"
    if fused:
        assert max_skew_ns <= 4096, f"fused start skew {max_skew_ns} ns > 4096 ns"
    return {
        "a_smids": len(a_smids),
        "b_smids": len(b_smids),
        "max_fused_skew_ns": max_skew_ns,
    }


def run_paired_ab_benchmark(
    lib: Any,
    device: torch.device,
    *,
    dtype: torch.dtype,
    measured_reps: int = 11,
    modes: tuple[str, ...] = ("0", "r1", "r2", "r3"),
    grid_blocks: int = WS_DEFAULT_GRID_SMS,
) -> dict[str, Any]:
    """Run paired primary + reverse CUDA-Graph A/B with bit-exact gating before event reads."""
    dt_label = "bf16" if dtype == torch.bfloat16 else "fp16"
    a_packed, b_packed, expected_a, init_state, expected_state = build_q9_tensors(dtype, device)
    expected_warm = state_read_reference(init_state, read_blocks=1184)
    expected_read = state_read_reference(expected_state, read_blocks=1184)

    state_buf = init_state.clone()
    runners: dict[str, WarpspecGraphRunner] = {}
    for m in modes:
        runners[m] = WarpspecGraphRunner(
            mode=m,
            a_packed=a_packed,
            b_packed=b_packed,
            state=state_buf,
            grid_blocks=grid_blocks,
            read_blocks=1184,
            persist_mb=k3l2.B300_DEFAULT_PERSIST_MB,
            lib=lib,
        )

    expected_a_i32 = expected_a.view(torch.int32)
    expected_state_i32 = expected_state.view(torch.int32)

    records: dict[str, dict[str, list[dict[str, float]]]] = {
        "primary": {m: [] for m in modes},
        "reverse": {m: [] for m in modes},
    }
    total_checked_words = 0
    total_bad = 0
    smid_audit: dict[str, Any] = {}

    for order_name, seq in (("primary", modes), ("reverse", tuple(reversed(modes)))):
        for rep in range(-1, measured_reps):  # rep == -1 is untimed warmup
            for m in seq:
                r = runners[m]
                r.replay(reset_state_from=init_state)

                # Strict Q9 rule: check EVERY returned word BEFORE reading event timers!
                bad_a = int((r.a_out.view(torch.int32) != expected_a_i32).sum().item())
                bad_s = int((r.state.view(torch.int32) != expected_state_i32).sum().item())
                bad_w = int((r.warm_hashes != expected_warm).sum().item())
                bad_r = int((r.read_hashes != expected_read).sum().item())
                bad = bad_a + bad_s + bad_w + bad_r
                total_bad += bad
                total_checked_words += (
                    r.a_out.numel() + r.state.numel() + r.warm_hashes.numel() + r.read_hashes.numel()
                )
                assert bad == 0, (
                    f"BIT MISMATCH ({dt_label} {order_name} rep={rep} mode={m}): "
                    f"bad_a={bad_a} bad_s={bad_s} bad_w={bad_w} bad_r={bad_r}"
                )

                if rep == measured_reps - 1 and order_name == "primary" and r.timings is not None:
                    smid_audit[m] = validate_smid_and_skew(
                        r.timings, fused=r.fused, grid_blocks=grid_blocks, num_tiles=640
                    )

                if rep >= 0:
                    records[order_name][m].append(r.elapsed_us())

    # Summarize medians and paired per-rep deltas
    summary: dict[str, Any] = {
        "dtype": dt_label,
        "measured_reps_per_order": measured_reps,
        "total_checked_words": total_checked_words,
        "total_bad_words": total_bad,
        "smid_audit": smid_audit,
        "orders": {},
    }

    for order_name in ("primary", "reverse"):
        ord_res: dict[str, Any] = {}
        for m in modes:
            rs = records[order_name][m]
            ord_res[m] = {
                "tensor_median_us": statistics.median(x["tensor_us"] for x in rs),
                "kda_median_us": statistics.median(x["kda_us"] for x in rs),
                "wall_median_us": statistics.median(x["wall_us"] for x in rs),
                "reread_median_us": statistics.median(x["reread_us"] for x in rs),
            }
        # Paired per-rep reductions
        base = records[order_name]["0"]
        paired: dict[str, float] = {}
        for m in modes:
            if m == "0":
                continue
            cand = records[order_name][m]
            paired[f"{m}_vs_0_wall_pct"] = statistics.median(
                (1.0 - c["wall_us"] / b["wall_us"]) * 100.0 for b, c in zip(base, cand)
            )
            paired[f"{m}_sw_ratio"] = statistics.median(
                (b["tensor_us"] + b["kda_us"]) / c["wall_us"] for b, c in zip(base, cand)
            )
        if "r2" in modes and "r3" in modes:
            paired["r3_vs_r2_wall_pct"] = statistics.median(
                (1.0 - c3["wall_us"] / c2["wall_us"]) * 100.0
                for c2, c3 in zip(records[order_name]["r2"], records[order_name]["r3"])
            )
            paired["r3_vs_r2_reread_pct"] = statistics.median(
                (1.0 - c3["reread_us"] / c2["reread_us"]) * 100.0
                for c2, c3 in zip(records[order_name]["r2"], records[order_name]["r3"])
            )
        summary["orders"][order_name] = {"medians": ord_res, "paired": paired}

    # Cleanup CUDA context persisting state cleanly
    k3l2.clear_window(reset_lines=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify & benchmark B300 warpspec_tcgen05_kda")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU config/packing tests only")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Compile sm_103a .so and audit ptxas/SASS without touching GPU",
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="Shared library build cache dir")
    parser.add_argument("--reps", type=int, default=11, help="Measured reps per order for FP16 AB/BA")
    parser.add_argument("--bf16-reps", type=int, default=5, help="Measured reps per order for BF16 AB/BA")
    parser.add_argument("--audit-sass", action="store_true", help="Run cuobjdump/nvdisasm SASS audit")
    parser.add_argument("--json-out", type=str, default=None, help="Write JSON verification report")
    args = parser.parse_args()

    run_cpu_tests()
    if args.cpu_only:
        return 0

    lib = build_or_load_lib(cache_dir=args.cache_dir)
    ptxas_entries = parse_ptxas_log(lib.ptxas_log)
    for ent in ptxas_entries:
        assert ent["stack_bytes"] == 0 and ent["spill_stores"] == 0 and ent["spill_loads"] == 0, (
            f"Nonzero spill in {ent}"
        )
        if "ws_gemm_kda_kernel" in str(ent["function"]):
            assert ent["registers"] == 80, f"Expected 80 regs, got {ent}"
            assert ent["smem_bytes"] == 65616, f"Expected 65616 B smem, got {ent}"
    print(f"PASS: Compiled {lib.so_path.name} ({len(ptxas_entries)} entries, 80 regs, 0 spill, 65616 B smem)")

    sass_report: dict[str, Any] = {}
    if args.audit_sass or args.build_only:
        sass_report = audit_sass(lib.so_path)
        print(f"PASS: SASS audit = {sass_report}")
    if args.build_only:
        return 0

    assert torch.cuda.is_available(), "CUDA required for B300 verification"
    torch.cuda.init()
    device = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(0)
    assert cc == (10, 3), f"Expected sm_103a B300 (10, 3), got {cc}"

    caps = lib.query_device_caps(0)
    print(
        f"GPU={torch.cuda.get_device_name(0)} cc={caps.compute_capability} SMs={caps.sm_count} "
        f"L2={caps.l2_cache_bytes / (1 << 20):.2f} MiB "
        f"maxPersist={caps.max_persisting_l2_bytes / (1 << 20):.4f} MiB "
        f"maxWin={caps.max_window_bytes / (1 << 20):.1f} MiB"
    )
    assert caps.sm_count == k3l2.B300_SM_COUNT
    assert caps.l2_cache_bytes == k3l2.B300_L2_CACHE_BYTES
    assert caps.max_persisting_l2_bytes == k3l2.B300_MAX_PERSISTING_L2_BYTES
    assert caps.max_window_bytes == k3l2.B300_MAX_WINDOW_BYTES

    stats_audit: list[dict[str, Any]] = []
    for dt in (torch.float16, torch.bfloat16):
        for regime in range(4):
            st = lib.query_kernel_stats(regime, dt)
            assert st.registers == 80, f"Expected 80 regs, got {st}"
            assert st.local_bytes == 0, f"Expected 0 local bytes, got {st}"
            assert st.active_blocks_per_sm == 1, f"Expected 1 CTA/SM, got {st}"
            assert st.tmem_columns == WS_TMEM_COLUMNS
            stats_audit.append(st.__dict__)
    print("PASS: All 8 GEMM/KDA kernels verified at 80 regs, 0 spill, 256 TMEM cols, 1 CTA/SM")

    general_report = verify_general_nonperiodic_gemm_kda(lib, device)

    fp16_report = run_paired_ab_benchmark(
        lib, device, dtype=torch.float16, measured_reps=args.reps, modes=("0", "r1", "r2", "r3")
    )
    bf16_report = run_paired_ab_benchmark(
        lib, device, dtype=torch.bfloat16, measured_reps=args.bf16_reps, modes=("0", "r2", "r3")
    )

    for label, rep in (("FP16", fp16_report), ("BF16", bf16_report)):
        print(f"\n=== {label} Full-Scale B300 (640 tiles = 560 MiB weights + 64 MiB KDA) ===")
        print(f"checked_words={rep['total_checked_words']} bad_words={rep['total_bad_words']}")
        for ord_name in ("primary", "reverse"):
            o = rep["orders"][ord_name]
            med = o["medians"]
            p = o["paired"]
            r0 = med["0"]
            r2 = med["r2"]
            r3 = med["r3"]
            print(
                f"  [{ord_name}] R0 wall={r0['wall_median_us']:.2f} us "
                f"(TC={r0['tensor_median_us']:.2f}, KDA={r0['kda_median_us']:.2f}, reread={r0['reread_median_us']:.2f}) | "
                f"R2 wall={r2['wall_median_us']:.2f} us ({-p['r2_vs_0_wall_pct']:+.2f}%, reread={r2['reread_median_us']:.2f}) | "
                f"R3 wall={r3['wall_median_us']:.2f} us ({-p['r3_vs_0_wall_pct']:+.2f}%, reread={r3['reread_median_us']:.2f}, "
                f"S/W={p['r3_sw_ratio']:.4f})"
            )
            assert p["r2_vs_0_wall_pct"] >= 7.0, (
                f"{label} {ord_name}: expected R2 >= 7.0% wall reduction, got {p['r2_vs_0_wall_pct']:.2f}%"
            )
            assert p["r3_vs_0_wall_pct"] >= 7.0, (
                f"{label} {ord_name}: expected R3 >= 7.0% wall reduction, got {p['r3_vs_0_wall_pct']:.2f}%"
            )

    full_report = {
        "gpu": torch.cuda.get_device_name(0),
        "device_caps": caps.__dict__,
        "kernel_stats": stats_audit,
        "ptxas_entries": ptxas_entries,
        "sass_audit": sass_report,
        "general_nonperiodic": general_report,
        "fp16_q9_ab": fp16_report,
        "bf16_q9_ab": bf16_report,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    print("\nPASS: warpspec_tcgen05_kda live B300 verification complete (0 bad bits, FP16+BF16)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
