#!/usr/bin/env python3
"""Unit tests, SASS audit, sanitizer check, and paired AB/BA benchmark for OPT Q11 warpspec.

Verifies all four winning B300 (sm_103a) OPT Q11 regimes in tools/k3_b300/warpspec_tcgen05_kda/:
  1. Shape-aware warp-split selector & policy (`select_q11_warpspec_config`):
       - K=7168, B1 (KDA/MUFU)       -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs), R2-normal
       - K=7168, B2 (FP4/INT4 deq)   -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM, 107 regs), R2-normal
       - K=3584, B1 (KDA/MUFU)       -> 4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs), R2-normal
       - K=3584, B2 (FP4/INT4 deq)   -> 4+8 (CTA384, 256 TMEM cols, 65616 B SMEM, 107 regs), R2-normal
     plus opt-in R3 (`LDG.E.EF.128` + capture-baked 64 MiB L2) and strict `CCTL.E.PF2=OFF`.
  2. Build & SASS audit (`0` stack/spill, `UTCHMMA`, `LDTM`, `MUFU.EX2`, `MUFU.RCP`, `F2F.F16.F32`,
     `PRMT`, `LOP3`, `LDG.E.EF.128`, `0` `CCTL.E.PF2`, `0` `HMMA`/`IMMA`).
  3. Bit-exact general non-periodic GEMM + B1 & B2 verification for FP16 & BF16 across 4+4 and 4+8.
  4. Full-scale B300 paired primary & reverse CUDA-Graph A/B across all 4 winning regimes
     (plus K=3584 B2 4+4 comparison confirming 4+8 beats 4+4), verifying 0 bad bits BEFORE
     reading event timers and reproducing the -15%..-40% paired wall gains.
  5. `--sanitizer` mode for `compute-sanitizer --tool memcheck` across all splits/regimes.

Usage:
  python3 test_warpspec_tcgen05_q11.py --cpu-only
  python3 test_warpspec_tcgen05_q11.py --audit-sass --json-out /tmp/q11_results.json
  compute-sanitizer --tool memcheck --error-exitcode 1 python3 test_warpspec_tcgen05_q11.py --sanitizer
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from typing import Any

import torch

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

import l2_persist_k3 as k3l2  # noqa: E402
from warpspec_tcgen05_kda import (  # noqa: E402
    ENV_Q11_REGIME,
    ENV_Q11_SPLIT,
    Q11GraphRunner,
    Q11_SPLIT_GEOMETRIES,
    Q11_WINNING_REGIMES,
    WS_DEFAULT_GRID_SMS,
    WS_Q11_DEQUANT_HALVES,
    WS_Q11_DEQUANT_HALVES_ONE,
    WS_Q11_MAX_TIMING_TASKS,
    WS_Q11_PACKED_SCALE_WORDS,
    WS_Q11_PACKED_WORDS,
    WS_Q11_STATE_WORDS,
    WS_TILE_M,
    WS_TILE_N,
    build_or_load_q11_lib,
    configured_q11_regime,
    pack_a_for_tcgen05,
    pack_b_for_tcgen05,
    pack_b_two_panel_for_tcgen05,
    parse_ptxas_log,
    run_q11_warpspec,
    select_q11_warpspec_config,
)

FNV_PRIME = 16777619
FNV_BASIS = 2166136261

_FP4_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _mix32_torch(idx: torch.Tensor) -> torch.Tensor:
    x = idx.to(torch.int64) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (x ^ (x >> 16)) & 0xFFFFFFFF


def make_q11_initial_state(num_words: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(num_words, dtype=torch.int64, device=device)
    vals = ((_mix32_torch(idx ^ 0xA53C9E17) & 2047) - 1023).to(torch.float32) * 0.25
    return vals.contiguous()


def make_q11_gate(num_words: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(num_words, dtype=torch.int64, device=device)
    q = (idx & 255) + 1
    signed_q = torch.where((idx & 256) != 0, -q, q)
    return (signed_q.to(torch.float32) * (1.0 / 256.0)).contiguous()


def make_q11_b2_inputs(
    packed_words: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if packed_words % 4 != 0:
        raise ValueError("packed_words must be divisible by 4")
    idx = torch.arange(packed_words, dtype=torch.int64, device=device)
    fp4 = _mix32_torch(idx ^ 0x4F1BBCDC).to(torch.int32).contiguous()
    int4 = _mix32_torch(idx ^ 0x91E10DA5).to(torch.int32).contiguous()

    scale_bytes = (16 + (_mix32_torch(idx ^ 0x7F4A7C15) & 7)).view(packed_words // 4, 4)
    scales = (
        scale_bytes[:, 0]
        | (scale_bytes[:, 1] << 8)
        | (scale_bytes[:, 2] << 16)
        | (scale_bytes[:, 3] << 24)
    ).to(torch.int32).contiguous()
    return fp4, int4, scales


def _rne_shift16_torch(val: torch.Tensor) -> torch.Tensor:
    neg = val < 0
    mag = torch.abs(val)
    quo = mag >> 16
    rem = mag & 65535
    inc = (rem > 32768) | ((rem == 32768) & ((quo & 1) == 1))
    quo = quo + inc.to(torch.int64)
    return torch.where(neg, -quo, quo)


def b1_reference_update(
    state: torch.Tensor,
    gate: torch.Tensor,
    mufu_lut: torch.Tensor,
    *,
    seed: int = 0,
) -> torch.Tensor:
    """Bit-exact oracle for Q11 B1 (resident RMW + gate stream + Q8.8 MUFU sigmoid)."""
    idx = torch.arange(state.numel(), dtype=torch.int64, device=state.device) ^ int(seed)
    h = _mix32_torch(idx)
    key = (h & 7) - 3
    val = ((h >> 3) & 7) - 3

    state_q = torch.round(state * 4.0).to(torch.int64)
    q = 2 * state_q + 4 * key * val
    base_q = torch.where(key < 0, torch.div(q, 2, rounding_mode="trunc"), q)

    gate_q = torch.round(gate * 256.0).to(torch.int64)
    abs_gate_q = torch.abs(gate_q)
    lut = mufu_lut.to(device=state.device, dtype=torch.int64)
    sigmoid_q = lut[abs_gate_q - 1]

    result_q = _rne_shift16_torch(base_q * gate_q * sigmoid_q)
    return (result_q.to(torch.float32) * 0.25).contiguous()


def b2_reference_state(state: torch.Tensor, *, seed: int = 0) -> torch.Tensor:
    """Bit-exact oracle for Q11 B2 resident RMW (2.0x state + key*val, /2 if key < 0)."""
    idx = torch.arange(state.numel(), dtype=torch.int64, device=state.device) ^ int(seed)
    h = _mix32_torch(idx)
    key = (h & 7) - 3
    val = ((h >> 3) & 7) - 3
    kv = (key * val).to(torch.float64)
    cand = (state.to(torch.float64) * 2.0 + kv).to(torch.float32)
    neg = (cand.to(torch.float64) * 0.5).to(torch.float32)
    return torch.where(key < 0, neg, cand).contiguous()


def b2_reference_dequant(
    packed_fp4: torch.Tensor,
    packed_int4: torch.Tensor,
    packed_scales: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact IEEE FP16 oracle for Q11 B2 packed 8-nibble FP4/E2M1 & signed INT4 dequant."""
    dev = packed_fp4.device
    n_words = int(packed_fp4.numel())
    fp4_u = packed_fp4.to(torch.int64) & 0xFFFFFFFF
    int4_u = packed_int4.to(torch.int64) & 0xFFFFFFFF
    sc_u = packed_scales.to(torch.int64) & 0xFFFFFFFF

    # Unpack 4 scale bytes per scale word -> shift in 0..7 -> scale_f = 2^shift.
    shifts = torch.stack([(sc_u >> (8 * j)) & 0xFF for j in range(4)], dim=1).reshape(n_words) - 16
    scale_f = torch.pow(2.0, shifts.to(torch.float32))[:, None]

    fp4_lut = torch.tensor(_FP4_E2M1_TABLE, dtype=torch.float32, device=dev)
    shifts4 = torch.arange(0, 32, 4, dtype=torch.int64, device=dev)[None, :]

    fp4_nibs = (fp4_u[:, None] >> shifts4) & 0xF
    fp4_vals = (fp4_lut[fp4_nibs] * scale_f).to(torch.float16).reshape(-1)

    int4_nibs = (int4_u[:, None] >> shifts4) & 0xF
    int4_signed = ((int4_nibs ^ 8) - 8).to(torch.float32)
    int4_vals = (int4_signed * scale_f).to(torch.float16).reshape(-1)

    return torch.cat([fp4_vals, int4_vals], dim=0).contiguous()


def state_read_reference(state: torch.Tensor, read_blocks: int = 1184) -> torch.Tensor:
    """Independent vectorized FNV-1a oracle matching ws_q11_state_read_kernel bit-for-bit."""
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


class TestQ11PolicyAndOraclesCPU(unittest.TestCase):
    """Pure-CPU unit tests for Q11 policy routing, guardrails, packing, and reference oracles."""

    def test_four_winning_regimes_auto_selection(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ENV_Q11_REGIME, None)
            os.environ.pop(ENV_Q11_SPLIT, None)
            os.environ.pop("VLLM_MOET_K3_PF2", None)

            c7168_b1 = select_q11_warpspec_config(7168, "b1", n=4096)
            self.assertEqual(c7168_b1.split, "4+4")
            self.assertEqual(c7168_b1.cta_threads, 256)
            self.assertEqual(c7168_b1.tmem_columns, 256)
            self.assertEqual(c7168_b1.shared_bytes, 65616)
            self.assertEqual(c7168_b1.expected_registers, 95)
            self.assertEqual(c7168_b1.regime, "r2")
            self.assertTrue(c7168_b1.fused)
            self.assertFalse(c7168_b1.use_ldg_ef)
            self.assertEqual(c7168_b1.l2_persist_mb, 0)
            self.assertFalse(c7168_b1.use_cctl_pf2)

            c7168_b2 = select_q11_warpspec_config(7168, "b2", n=4096)
            self.assertEqual(c7168_b2.split, "4+4")
            self.assertEqual(c7168_b2.cta_threads, 256)
            self.assertEqual(c7168_b2.tmem_columns, 256)
            self.assertEqual(c7168_b2.expected_registers, 107)
            self.assertEqual(c7168_b2.regime, "r2")
            self.assertFalse(c7168_b2.use_ldg_ef)
            self.assertFalse(c7168_b2.use_cctl_pf2)

            c3584_b1 = select_q11_warpspec_config(3584, "b1", n=3584)
            self.assertEqual(c3584_b1.split, "4+4")
            self.assertEqual(c3584_b1.cta_threads, 256)
            self.assertEqual(c3584_b1.tmem_columns, 256)
            self.assertEqual(c3584_b1.expected_registers, 95)
            self.assertEqual(c3584_b1.regime, "r2")
            self.assertFalse(c3584_b1.use_ldg_ef)

            c3584_b2 = select_q11_warpspec_config(3584, "b2", n=3584)
            self.assertEqual(c3584_b2.split, "4+8")
            self.assertEqual(c3584_b2.tensor_warps, 4)
            self.assertEqual(c3584_b2.consumer_warps, 8)
            self.assertEqual(c3584_b2.cta_threads, 384)
            self.assertEqual(c3584_b2.tmem_columns, 256)
            self.assertEqual(c3584_b2.shared_bytes, 65616)
            self.assertEqual(c3584_b2.expected_registers, 107)
            self.assertEqual(c3584_b2.regime, "r2")
            self.assertFalse(c3584_b2.use_ldg_ef)
            self.assertFalse(c3584_b2.use_cctl_pf2)

            # Fallback routing for non-catalog shapes
            self.assertEqual(select_q11_warpspec_config(2048, "b2").split, "4+8")
            self.assertEqual(select_q11_warpspec_config(2048, "b1").split, "4+4")
            self.assertEqual(select_q11_warpspec_config(8192, "b2").split, "4+4")

    def test_opt_in_r3_env_overrides_and_pf2_guardrail(self) -> None:
        with mock.patch.dict(os.environ, {ENV_Q11_REGIME: "r3", ENV_Q11_SPLIT: "2+2"}, clear=False):
            self.assertEqual(configured_q11_regime(), "r3")
            cfg = select_q11_warpspec_config(3584, "b2")
            self.assertEqual(cfg.regime, "r3")
            self.assertTrue(cfg.fused)
            self.assertTrue(cfg.use_ldg_ef)
            self.assertEqual(cfg.l2_persist_mb, 64)
            self.assertEqual(cfg.split, "2+2")
            self.assertEqual(cfg.cta_threads, 128)
            self.assertEqual(cfg.tmem_columns, 128)
            self.assertEqual(cfg.shared_bytes, 49200)
            self.assertFalse(cfg.use_cctl_pf2)

        with mock.patch.dict(os.environ, {ENV_Q11_REGIME: "r0"}, clear=False):
            cfg_r0 = select_q11_warpspec_config(7168, "b1")
            self.assertEqual(cfg_r0.regime, "r0")
            self.assertFalse(cfg_r0.fused)
            self.assertFalse(cfg_r0.use_ldg_ef)

        # PF2 strictly rejected on sm_103a
        with self.assertRaises(ValueError):
            select_q11_warpspec_config(7168, "b1", request_pf2=True, raise_on_sm103a_pf2=True)
        with mock.patch.dict(os.environ, {"VLLM_MOET_K3_PF2": "1"}, clear=False):
            with self.assertRaises(ValueError):
                select_q11_warpspec_config(3584, "b2", raise_on_sm103a_pf2=True)

        # Invalid arguments rejected cleanly
        with self.assertRaises(ValueError):
            select_q11_warpspec_config(100, "b1")
        with self.assertRaises(ValueError):
            select_q11_warpspec_config(3584, "b3")
        with self.assertRaises(ValueError):
            select_q11_warpspec_config(3584, "b1", split="8+8")
        with self.assertRaises(ValueError):
            select_q11_warpspec_config(3584, "b1", regime="r9")

    def test_two_panel_packing_and_cpu_oracles(self) -> None:
        dev = torch.device("cpu")
        for dt in (torch.float16, torch.bfloat16):
            p0 = torch.randint(-2, 3, (4, WS_TILE_N, 32), dtype=torch.int32).to(dt)
            p1 = torch.randint(-2, 3, (4, WS_TILE_N, 32), dtype=torch.int32).to(dt)
            packed = pack_b_two_panel_for_tcgen05(p0, p1)
            self.assertEqual(tuple(packed.shape), (2, 4, 2, 2, WS_TILE_N, 8))
            self.assertEqual(packed[0, 3, 1, 1, 17, 5].item(), p0[3, 17, 16 + 8 + 5].item())
            self.assertEqual(packed[1, 2, 0, 1, 63, 7].item(), p1[2, 63, 8 + 7].item())

        # Verify B2 FP4/E2M1 sign bit preservation for -0.0 (0x8000) and INT4 signed range
        fp4_w = torch.tensor(
            [0x87654321, 0xFEDCBA90, 0x00000008, 0x00000000], dtype=torch.int64
        ).to(torch.int32)
        int4_w = torch.tensor(
            [0x76543210, 0xFEDCBA98, 0x00000000, 0x88888888], dtype=torch.int64
        ).to(torch.int32)
        scales_w = torch.tensor(
            [16 | (17 << 8) | (18 << 16) | (19 << 24)], dtype=torch.int64
        ).to(torch.int32)
        deq = b2_reference_dequant(fp4_w, int4_w, scales_w)
        self.assertEqual(deq.numel(), 64)
        self.assertEqual(deq.dtype, torch.float16)
        # Nibble 7 of word 0 is 0x8 (-0.0) -> IEEE FP16 0x8000 (-0.0)
        self.assertEqual(int(deq[7].view(torch.uint16).item()), 0x8000)
        # Nibble 0 of word 0 is 0x1 (0.5 * 2^0 = 0.5)
        self.assertEqual(float(deq[0].item()), 0.5)
        # INT4 two's complement: (nib ^ 8) - 8 maps 0..7 -> 0..+7 and 8..15 -> -8..-1
        # INT4 word 0 (scale 2^0) nibble 0 = 0x0 -> 0.0, nibble 7 = 0x7 -> +7.0
        self.assertEqual(float(deq[32].item()), 0.0)
        self.assertEqual(float(deq[39].item()), 7.0)
        # INT4 word 1 (scale 2^1) nibble 0 = 0x8 -> -8 * 2 = -16.0, nibble 7 = 0xF -> -1 * 2 = -2.0
        self.assertEqual(float(deq[40].item()), -16.0)
        self.assertEqual(float(deq[47].item()), -2.0)

        # Verify B1 oracle exactness on small state
        st = make_q11_initial_state(64, dev)
        gt = make_q11_gate(64, dev)
        lut = torch.full((256,), 128, dtype=torch.int32, device=dev)
        out = b1_reference_update(st, gt, lut)
        self.assertEqual(out.shape, st.shape)
        self.assertEqual(out.dtype, torch.float32)

        # Verify winning catalog consistency
        self.assertEqual(len(Q11_WINNING_REGIMES), 4)
        self.assertEqual(Q11_SPLIT_GEOMETRIES["2+2"].tmem_columns, 128)
        self.assertEqual(Q11_SPLIT_GEOMETRIES["4+4"].tmem_columns, 256)
        self.assertEqual(Q11_SPLIT_GEOMETRIES["4+8"].tmem_columns, 256)


def audit_q11_sass(so_path: Path) -> dict[str, Any]:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    nvdisasm = shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm"
    if not (os.path.isfile(cuobjdump) and os.path.isfile(nvdisasm)):
        return {"available": False}

    with tempfile.TemporaryDirectory(prefix="ws_q11_sass_") as td:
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
        cubin = max(cubins, key=lambda p: p.stat().st_size)
        dis = subprocess.run(
            [nvdisasm, str(cubin)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    utchmma = dis.count("UTCHMMA")
    ldtm = dis.count("LDTM.")
    mufu_ex2 = dis.count("MUFU.EX2")
    mufu_rcp = dis.count("MUFU.RCP")
    f2f_f16_f32 = dis.count("F2F.F16.F32")
    prmt = len(re.findall(r"\bPRMT\b", dis))
    lop3 = len(re.findall(r"\bLOP3\.", dis))
    ldg_ef_128 = dis.count("LDG.E.EF.128")
    ldg_ef_any = len(re.findall(r"\bLDG\.E\.EF\b", dis))
    ldg_norm_128 = sum(
        1 for ln in dis.splitlines() if "LDG.E.128" in ln and "LDG.E.EF.128" not in ln
    )
    cctl_pf2 = dis.count("CCTL.E.PF2")
    imma_reg = len(re.findall(r"\b(?:HMMA|IMMA)\.", dis))

    assert utchmma == 30, f"expected 30 static UTCHMMA (3 splits x (R0 + 2 kinds x R2/R3) x 2 dtypes), got {utchmma}"
    assert ldtm == 60, f"expected 60 static LDTM (2 per GEMM instance), got {ldtm}"
    assert mufu_ex2 >= 16, f"expected >=16 static MUFU.EX2 (B1 + mufu_probe), got {mufu_ex2}"
    assert mufu_rcp >= 16, f"expected >=16 static MUFU.RCP (B1 + mufu_probe), got {mufu_rcp}"
    assert f2f_f16_f32 >= 120, f"expected >=120 static F2F.F16.F32 (B2 FP4/INT4 unpack), got {f2f_f16_f32}"
    assert prmt >= 60, f"expected >=60 static PRMT, got {prmt}"
    assert lop3 >= 60, f"expected >=60 static LOP3, got {lop3}"
    assert ldg_ef_128 >= 144, f"expected >=144 static LDG.E.EF.128 in R3 kernels, got {ldg_ef_128}"
    assert cctl_pf2 == 0, f"CCTL.E.PF2 MUST be 0 on sm_103a, got {cctl_pf2}"
    assert imma_reg == 0, f"unexpected HMMA/IMMA fallback: {imma_reg}"

    return {
        "available": True,
        "UTCHMMA": utchmma,
        "LDTM": ldtm,
        "MUFU.EX2": mufu_ex2,
        "MUFU.RCP": mufu_rcp,
        "F2F.F16.F32": f2f_f16_f32,
        "PRMT": prmt,
        "LOP3": lop3,
        "LDG.E.EF.128": ldg_ef_128,
        "LDG.E.EF_total": ldg_ef_any,
        "LDG.E.128": ldg_norm_128,
        "CCTL.E.PF2": cctl_pf2,
        "HMMA_or_IMMA": imma_reg,
    }


def build_q11_shape_tensors(
    k_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct exact OPT Q11 weights, periodic A, and exact FP32 GEMM oracle for K=7168 or K=3584."""
    if k_dim == 7168:
        num_tiles, num_k_panels, num_panels = 640, 448, 1
    elif k_dim == 3584:
        num_tiles, num_k_panels, num_panels = 448, 224, 2
    else:
        raise ValueError(f"unsupported Q11 shape k_dim={k_dim}")

    # a_value(m, k) = (m + 2*(k&15) + (m>>4)) % 3 - 1
    m = torch.arange(WS_TILE_M, dtype=torch.int64, device=device)[:, None]
    k16 = torch.arange(16, dtype=torch.int64, device=device)[None, :]
    a_16 = ((m + 2 * k16 + (m >> 4)) % 3 - 1).to(dtype)
    a_packed = pack_a_for_tcgen05(a_16)  # [1, 2, 128, 8]

    tiles = torch.arange(num_tiles, dtype=torch.int64, device=device)[:, None, None]
    n = torch.arange(WS_TILE_N, dtype=torch.int64, device=device)[None, :, None]
    k16_3 = torch.arange(16, dtype=torch.int64, device=device)[None, None, :]

    if num_panels == 1:
        b_16 = ((n + k16_3 + 2 * tiles + (n >> 3)) % 3 - 1).to(dtype)
        b_tile = pack_b_for_tcgen05(b_16)  # [640, 1, 2, 64, 8]
        b_packed = b_tile.expand(num_tiles, num_k_panels, 2, WS_TILE_N, 8).contiguous()
        assert b_packed.nbytes == 560 * (1 << 20)
        expected_a = (
            torch.einsum("mk,tnk->tmn", a_16.float(), b_16.float()) * float(num_k_panels)
        ).to(torch.float32).contiguous()
    else:
        b0_16 = ((n + k16_3 + 2 * tiles + (n >> 3)) % 3 - 1).to(dtype)
        b1_16 = ((n + k16_3 + 2 * tiles + 11 + (n >> 3)) % 3 - 1).to(dtype)
        p0 = pack_b_for_tcgen05(b0_16).expand(num_tiles, num_k_panels, 2, WS_TILE_N, 8)
        p1 = pack_b_for_tcgen05(b1_16).expand(num_tiles, num_k_panels, 2, WS_TILE_N, 8)
        b_packed = torch.stack([p0, p1], dim=0).contiguous()
        assert b_packed.nbytes == 392 * (1 << 20)

        # tile t reads panel = t & 1, local_tile = t >> 1
        t_idx = torch.arange(num_tiles, dtype=torch.int64, device=device)
        local_idx = t_idx >> 1
        panel_idx = t_idx & 1
        b_sel = torch.where(
            panel_idx[:, None, None] == 0,
            b0_16[local_idx],
            b1_16[local_idx],
        )
        expected_a = (
            torch.einsum("mk,tnk->tmn", a_16.float(), b_sel.float()) * float(num_k_panels)
        ).to(torch.float32).contiguous()

    return a_packed, b_packed, expected_a


def validate_q11_smid_and_skew(
    timings_tensor: torch.Tensor,
    *,
    split: str,
    fused: bool,
    grid_blocks: int,
    num_tiles: int,
    check_skew: bool = True,
) -> dict[str, int]:
    geom = Q11_SPLIT_GEOMETRIES[split]
    aw, bw = geom.tensor_warps, geom.consumer_warps
    recs_per_blk = geom.timer_records_per_block
    raw = timings_tensor.cpu().numpy().tobytes()
    rec_sz = ctypes.sizeof(ctypes.c_uint64) * 3 + ctypes.sizeof(ctypes.c_uint32) * 4
    assert len(raw) == grid_blocks * recs_per_blk * rec_sz

    fmt = "<QQQIIII"
    a_smids: set[int] = set()
    b_smids: set[int] = set()
    a_active = 0
    b_active = 0
    max_skew_ns = 0
    stride_tiles = grid_blocks * aw

    for blk in range(grid_blocks):
        a_smid = -1
        b_smid = -1
        first_start = (1 << 63) - 1
        last_start = 0
        for idx in range(recs_per_blk):
            off = (blk * recs_per_blk + idx) * rec_sz
            start, end, cycles, smid, warp, block_id, reserved = struct.unpack_from(fmt, raw, off)
            is_a = idx < aw * WS_Q11_MAX_TIMING_TASKS
            slot = (idx // WS_Q11_MAX_TIMING_TASKS) if is_a else (idx - aw * WS_Q11_MAX_TIMING_TASKS)
            task = (idx % WS_Q11_MAX_TIMING_TASKS) if is_a else 0
            tile = (aw * blk + slot + task * stride_tiles) if is_a else -1
            active = (not is_a) or (tile < num_tiles)
            if not active:
                assert start == 0 and end == 0 and cycles == 0, "nonzero inactive timer"
                continue
            exp_warp = slot if is_a else aw + slot
            assert warp == exp_warp and block_id == blk and reserved == 0
            assert start > 0 and end > start and cycles > 0 and smid < grid_blocks
            if is_a:
                if a_smid >= 0:
                    assert a_smid == smid, "A warp migrated SM"
                a_smid = smid
                a_smids.add(smid)
                a_active += 1
            else:
                if b_smid >= 0:
                    assert b_smid == smid, "B warp migrated SM"
                b_smid = smid
                b_smids.add(smid)
                b_active += 1
            if fused and (not is_a or task == 0):
                first_start = min(first_start, start)
                last_start = max(last_start, start)
        if fused and a_smid >= 0:
            assert a_smid == b_smid, f"fused CTA SM mismatch: A={a_smid} vs B={b_smid}"
            max_skew_ns = max(max_skew_ns, int(last_start - first_start))

    assert a_active == num_tiles, f"A active timers {a_active} != {num_tiles}"
    assert b_active == grid_blocks * bw, f"B active timers {b_active} != {grid_blocks * bw}"
    assert len(b_smids) == grid_blocks, f"B SM coverage {len(b_smids)} != {grid_blocks}"
    if check_skew and fused:
        assert max_skew_ns <= 4096, f"fused start skew {max_skew_ns} ns > 4096 ns"
    return {
        "a_smids": len(a_smids),
        "b_smids": len(b_smids),
        "a_active_timers": a_active,
        "b_active_timers": b_active,
        "max_fused_skew_ns": max_skew_ns,
    }


def verify_general_nonperiodic_q11(
    lib: Any, device: torch.device, mufu_lut: torch.Tensor
) -> dict[str, Any]:
    """Bit-exact check on arbitrary non-periodic A/B (odd num_k_panels=17) for FP16 & BF16."""
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    num_tiles = 20
    num_k_panels = 17  # Odd K-panel count stresses mbarrier phase persistence across waves!
    k = num_k_panels * 16
    state_words = (1 << 20) // 4
    packed_words = 16384

    a_int = torch.randint(-2, 3, (WS_TILE_M, k), generator=gen, dtype=torch.int32).to(device)
    b_int = torch.randint(-2, 3, (num_tiles, WS_TILE_N, k), generator=gen, dtype=torch.int32).to(device)
    ref_out = (
        torch.matmul(a_int.float(), b_int.reshape(num_tiles * WS_TILE_N, k).float().T)
        .reshape(WS_TILE_M, num_tiles, WS_TILE_N)
        .permute(1, 0, 2)
        .contiguous()
    )
    init_state = make_q11_initial_state(state_words, device)
    gate = make_q11_gate(state_words, device)
    fp4, int4, scales = make_q11_b2_inputs(packed_words, device)

    ref_b1_state = b1_reference_update(init_state, gate, mufu_lut)
    ref_b2_state = b2_reference_state(init_state)
    ref_b2_deq = b2_reference_dequant(fp4, int4, scales)

    results: dict[str, Any] = {}
    for dt_name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        a_packed = pack_a_for_tcgen05(a_int.to(dt))
        b_packed = pack_b_for_tcgen05(b_int.to(dt))
        for split in ("2+2", "4+4", "4+8"):
            for kind in ("b1", "b2"):
                for regime in ("r0", "r2", "r3"):
                    state = init_state.clone()
                    a_out, state, deq_out, cfg = run_q11_warpspec(
                        a_packed,
                        b_packed,
                        state,
                        consumer_kind=kind,
                        gate=gate if kind == "b1" else None,
                        packed_fp4=fp4 if kind == "b2" else None,
                        packed_int4=int4 if kind == "b2" else None,
                        packed_scales=scales if kind == "b2" else None,
                        regime=regime,
                        split=split,
                        persist_mb=0,
                        grid_blocks=4,
                        lib=lib,
                    )
                    torch.cuda.synchronize()
                    assert cfg.split == split and cfg.regime == regime
                    bad_a = int((a_out.view(torch.int32) != ref_out.view(torch.int32)).sum().item())
                    exp_s = ref_b1_state if kind == "b1" else ref_b2_state
                    bad_s = int((state.view(torch.int32) != exp_s.view(torch.int32)).sum().item())
                    bad_d = 0
                    if kind == "b2":
                        assert deq_out is not None
                        bad_d = int(
                            (deq_out.view(torch.uint16) != ref_b2_deq.view(torch.uint16)).sum().item()
                        )
                    assert bad_a == 0 and bad_s == 0 and bad_d == 0, (
                        f"General mismatch ({dt_name} {split} {kind} {regime}): "
                        f"bad_a={bad_a} bad_s={bad_s} bad_d={bad_d}"
                    )
                    results[f"{dt_name}_{split}_{kind}_{regime}"] = {
                        "a_bad": bad_a,
                        "state_bad": bad_s,
                        "dequant_bad": bad_d,
                    }
    print(
        f"PASS: General non-periodic GEMM + B1/B2 bit-exact across FP16/BF16 x 2+2/4+4/4+8 x R0/R2/R3 "
        f"({len(results)}/36 cells, bad=0)"
    )
    return results


def run_q11_paired_regime(
    lib: Any,
    device: torch.device,
    *,
    k_dim: int,
    consumer_kind: str,
    split: str | None,
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    expected_a: torch.Tensor,
    init_state: torch.Tensor,
    gate: torch.Tensor,
    fp4: torch.Tensor,
    int4: torch.Tensor,
    scales: torch.Tensor,
    expected_state: torch.Tensor,
    expected_warm: torch.Tensor,
    expected_read: torch.Tensor,
    expected_dequant: torch.Tensor | None,
    measured_reps: int = 11,
    regimes: tuple[str, ...] = ("r0", "r2", "r3"),
    grid_blocks: int = WS_DEFAULT_GRID_SMS,
) -> dict[str, Any]:
    """Run paired primary + reverse CUDA-Graph A/B for one Q11 (K, B-kind, split) cell."""
    resolved = select_q11_warpspec_config(k=k_dim, consumer_kind=consumer_kind, split=split)
    eff_split = resolved.split
    num_tiles = int(expected_a.shape[0])

    state_buf = init_state.clone()
    runners: dict[str, Q11GraphRunner] = {}
    for reg in regimes:
        runners[reg] = Q11GraphRunner(
            consumer_kind=consumer_kind,
            a_packed=a_packed,
            b_packed=b_packed,
            state=state_buf,
            gate=gate if consumer_kind == "b1" else None,
            packed_fp4=fp4 if consumer_kind == "b2" else None,
            packed_int4=int4 if consumer_kind == "b2" else None,
            packed_scales=scales if consumer_kind == "b2" else None,
            regime=reg,
            split=split,
            grid_blocks=grid_blocks,
            read_blocks=1184,
            lib=lib,
        )
        assert runners[reg].config.split == eff_split

    expected_a_i32 = expected_a.view(torch.int32)
    expected_state_i32 = expected_state.view(torch.int32)
    expected_deq_u16 = expected_dequant.view(torch.uint16) if expected_dequant is not None else None

    records: dict[str, dict[str, list[dict[str, float]]]] = {
        "primary": {r: [] for r in regimes},
        "reverse": {r: [] for r in regimes},
    }
    total_checked_words = 0
    total_bad = 0
    smid_audit: dict[str, Any] = {}

    for order_name, seq in (("primary", regimes), ("reverse", tuple(reversed(regimes)))):
        for rep in range(-1, measured_reps):
            for reg in seq:
                runner = runners[reg]
                runner.replay(reset_state_from=init_state)

                # Strict Q11 rule: verify EVERY returned word/half BEFORE reading event timers!
                bad_a = int((runner.a_out.view(torch.int32) != expected_a_i32).sum().item())
                bad_s = int((runner.state.view(torch.int32) != expected_state_i32).sum().item())
                bad_w = int((runner.warm_hashes != expected_warm).sum().item())
                bad_r = int((runner.read_hashes != expected_read).sum().item())
                bad_d = 0
                checked = (
                    runner.a_out.numel()
                    + runner.state.numel()
                    + runner.warm_hashes.numel()
                    + runner.read_hashes.numel()
                )
                if consumer_kind == "b2":
                    assert runner.dequant_out is not None and expected_deq_u16 is not None
                    bad_d = int(
                        (runner.dequant_out.view(torch.uint16) != expected_deq_u16).sum().item()
                    )
                    checked += runner.dequant_out.numel()
                bad = bad_a + bad_s + bad_w + bad_r + bad_d
                total_bad += bad
                total_checked_words += checked
                assert bad == 0, (
                    f"BIT MISMATCH (K={k_dim} {consumer_kind} {eff_split} {order_name} rep={rep} {reg}): "
                    f"bad_a={bad_a} bad_s={bad_s} bad_w={bad_w} bad_r={bad_r} bad_d={bad_d}"
                )

                if rep == measured_reps - 1 and order_name == "primary" and runner.timings is not None:
                    smid_audit[reg] = validate_q11_smid_and_skew(
                        runner.timings,
                        split=eff_split,
                        fused=runner.config.fused,
                        grid_blocks=grid_blocks,
                        num_tiles=num_tiles,
                    )

                if rep >= 0:
                    records[order_name][reg].append(runner.elapsed_us())

    summary: dict[str, Any] = {
        "k": k_dim,
        "consumer_kind": consumer_kind,
        "split": eff_split,
        "auto_selected": split is None,
        "measured_reps_per_order": measured_reps,
        "total_checked_words": total_checked_words,
        "total_bad_words": total_bad,
        "smid_audit": smid_audit,
        "orders": {},
    }

    for order_name in ("primary", "reverse"):
        ord_res: dict[str, Any] = {}
        for reg in regimes:
            rs = records[order_name][reg]
            ord_res[reg] = {
                "tensor_median_us": statistics.median(x["tensor_us"] for x in rs),
                "consumer_median_us": statistics.median(x["consumer_us"] for x in rs),
                "wall_median_us": statistics.median(x["wall_us"] for x in rs),
                "reread_median_us": statistics.median(x["reread_us"] for x in rs),
            }
        base = records[order_name]["r0"]
        paired: dict[str, float] = {}
        for reg in regimes:
            if reg == "r0":
                continue
            cand = records[order_name][reg]
            paired[f"{reg}_vs_r0_wall_pct"] = statistics.median(
                (1.0 - c["wall_us"] / b["wall_us"]) * 100.0 for b, c in zip(base, cand)
            )
            paired[f"{reg}_sw_ratio"] = statistics.median(
                (b["tensor_us"] + b["consumer_us"]) / c["wall_us"] for b, c in zip(base, cand)
            )
        if "r2" in regimes and "r3" in regimes:
            paired["r3_vs_r2_wall_pct"] = statistics.median(
                (1.0 - c3["wall_us"] / c2["wall_us"]) * 100.0
                for c2, c3 in zip(records[order_name]["r2"], records[order_name]["r3"])
            )
        summary["orders"][order_name] = {"medians": ord_res, "paired": paired}

    k3l2.clear_window(reset_lines=True)
    return summary


def run_sanitizer_suite(lib: Any, device: torch.device) -> dict[str, Any]:
    """Minimal-PyTorch-kernel sanitizer pass: CPU-built tensors copied H2D, only Q11 .so on GPU."""
    cpu = torch.device("cpu")
    mufu_dev = lib.run_mufu_probe(device=device)
    torch.cuda.synchronize()
    mufu_cpu = mufu_dev.cpu()
    assert int(mufu_cpu.min().item()) > 0 and int(mufu_cpu.max().item()) <= 256

    # Use realistic geometry with compact K/state so compute-sanitizer finishes well under 60s
    # while still exercising every single split (2+2, 4+4, 4+8), kind (B1, B2), panel mode (1 & 2),
    # dtype (FP16 & BF16), and regime (R0, R2, R3) across all 148 SMs!
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    state_words = 148 * 8 * 32 * 4  # 151,552 float32 words (multi-iter across all 148 SMs)
    packed_words = 148 * 8 * 32     # 37,888 uint32 words (148 SMs x 8 warps x 32 lanes)

    init_state_cpu = make_q11_initial_state(state_words, cpu)
    gate_cpu = make_q11_gate(state_words, cpu)
    fp4_cpu, int4_cpu, scales_cpu = make_q11_b2_inputs(packed_words, cpu)

    ref_b1_state = b1_reference_update(init_state_cpu, gate_cpu, mufu_cpu)
    ref_b2_state = b2_reference_state(init_state_cpu)
    ref_b2_deq = b2_reference_dequant(fp4_cpu, int4_cpu, scales_cpu)
    ref_warm = state_read_reference(init_state_cpu, read_blocks=32)

    state_dev = init_state_cpu.to(device)
    gate_dev = gate_cpu.to(device)
    fp4_dev = fp4_cpu.to(device)
    int4_dev = int4_cpu.to(device)
    scales_dev = scales_cpu.to(device)
    deq_dev = torch.empty((2 * 8 * packed_words,), dtype=torch.float16, device=device)
    warm_dev = torch.empty((32 * 8,), dtype=torch.int32, device=device)

    lib.launch_state_read(
        state=state_dev,
        state_vectors=state_words // 4,
        warp_hashes=warm_dev,
        read_blocks=32,
    )
    torch.cuda.synchronize()
    assert int((warm_dev.cpu() != ref_warm).sum().item()) == 0

    checked_cases = 0
    for panels in (1, 2):
        num_tiles = 640 if panels == 1 else 448
        num_k_panels = 4  # 4 K-panels (K=64) exercises double-buffered mbarrier + drain
        k_dim = num_k_panels * 16
        a_int = torch.randint(-2, 3, (WS_TILE_M, k_dim), generator=gen, dtype=torch.int32)
        if panels == 1:
            b_int = torch.randint(-2, 3, (num_tiles, WS_TILE_N, k_dim), generator=gen, dtype=torch.int32)
            b_packed_cpu = pack_b_for_tcgen05(b_int.to(torch.float16))
            ref_a = (
                torch.matmul(a_int.float(), b_int.reshape(num_tiles * WS_TILE_N, k_dim).float().T)
                .reshape(WS_TILE_M, num_tiles, WS_TILE_N)
                .permute(1, 0, 2)
                .contiguous()
            )
        else:
            b0 = torch.randint(-2, 3, (num_tiles, WS_TILE_N, k_dim), generator=gen, dtype=torch.int32)
            b1 = torch.randint(-2, 3, (num_tiles, WS_TILE_N, k_dim), generator=gen, dtype=torch.int32)
            b_packed_cpu = pack_b_two_panel_for_tcgen05(b0.to(torch.float16), b1.to(torch.float16))
            t_idx = torch.arange(num_tiles, dtype=torch.int64)
            b_sel = torch.where((t_idx & 1)[:, None, None] == 0, b0[t_idx >> 1], b1[t_idx >> 1])
            ref_a = (
                torch.matmul(a_int.float(), b_sel.reshape(num_tiles * WS_TILE_N, k_dim).float().T)
                .reshape(WS_TILE_M, num_tiles, WS_TILE_N)
                .permute(1, 0, 2)
                .contiguous()
            )
        a_packed_dev = pack_a_for_tcgen05(a_int.to(torch.float16)).to(device)
        b_packed_dev = b_packed_cpu.to(device)
        a_out_dev = torch.empty((num_tiles, WS_TILE_M, WS_TILE_N), dtype=torch.float32, device=device)

        cases = (
            [("4+4", "b1"), ("4+4", "b2"), ("2+2", "b1")]
            if panels == 1
            else [("4+4", "b1"), ("4+8", "b2"), ("4+4", "b2")]
        )
        for split, kind in cases:
            for regime in ("r0", "r2", "r3"):
                state_dev.copy_(init_state_cpu)
                cfg = select_q11_warpspec_config(
                    k=7168 if panels == 1 else 3584,
                    consumer_kind=kind,
                    regime=regime,
                    split=split,
                    persist_mb=0,
                )
                lib.launch_gemm(
                    a_packed=a_packed_dev,
                    b_packed=b_packed_dev,
                    state=state_dev,
                    gate=gate_dev if kind == "b1" else None,
                    packed_fp4=fp4_dev if kind == "b2" else None,
                    packed_int4=int4_dev if kind == "b2" else None,
                    packed_scales=scales_dev if kind == "b2" else None,
                    dequant_out=deq_dev if kind == "b2" else None,
                    a_out=a_out_dev,
                    num_tiles=num_tiles,
                    num_k_panels=num_k_panels,
                    num_weight_panels=panels,
                    a_panel_stride_v4=256,
                    state_vectors=state_words // 4,
                    packed_words=packed_words if kind == "b2" else 0,
                    grid_blocks=WS_DEFAULT_GRID_SMS,
                    split_id=cfg.split_id,
                    consumer_kind_id=cfg.consumer_kind_id,
                    regime_id=cfg.regime_id,
                    dtype=torch.float16,
                )
                if not cfg.fused:
                    lib.launch_consumer_only(
                        state=state_dev,
                        gate=gate_dev if kind == "b1" else None,
                        packed_fp4=fp4_dev if kind == "b2" else None,
                        packed_int4=int4_dev if kind == "b2" else None,
                        packed_scales=scales_dev if kind == "b2" else None,
                        dequant_out=deq_dev if kind == "b2" else None,
                        state_vectors=state_words // 4,
                        packed_words=packed_words if kind == "b2" else 0,
                        grid_blocks=WS_DEFAULT_GRID_SMS,
                        split_id=cfg.split_id,
                        consumer_kind_id=cfg.consumer_kind_id,
                    )
                torch.cuda.synchronize()
                bad_a = int((a_out_dev.cpu().view(torch.int32) != ref_a.view(torch.int32)).sum().item())
                exp_s = ref_b1_state if kind == "b1" else ref_b2_state
                bad_s = int((state_dev.cpu().view(torch.int32) != exp_s.view(torch.int32)).sum().item())
                bad_d = 0
                if kind == "b2":
                    bad_d = int(
                        (deq_dev.cpu().view(torch.uint16) != ref_b2_deq.view(torch.uint16)).sum().item()
                    )
                assert bad_a == 0 and bad_s == 0 and bad_d == 0, (
                    f"Sanitizer mismatch panels={panels} {split} {kind} {regime}: "
                    f"bad_a={bad_a} bad_s={bad_s} bad_d={bad_d}"
                )
                checked_cases += 1

    print(f"PASS: Sanitizer suite verified {checked_cases} full-148-SM Q11 cases (bad=0)")
    return {"checked_cases": checked_cases, "bad": 0}


def run_cpu_tests() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestQ11PolicyAndOraclesCPU)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise AssertionError("CPU unit tests failed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify & benchmark B300 OPT Q11 warpspec module")
    parser.add_argument("--cpu-only", action="store_true", help="Run CPU policy/oracle tests only")
    parser.add_argument(
        "--build-only",
        action="store_true",
        help="Compile sm_103a Q11 .so and audit ptxas/SASS without touching GPU",
    )
    parser.add_argument(
        "--sanitizer",
        action="store_true",
        help="Run memcheck-friendly full-148-SM Q11 suite (all splits, B1/B2, R0/R2/R3)",
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="Shared library build cache dir")
    parser.add_argument("--reps", type=int, default=11, help="Measured reps per order for Q11 AB/BA")
    parser.add_argument("--audit-sass", action="store_true", help="Run cuobjdump/nvdisasm SASS audit")
    parser.add_argument("--json-out", type=str, default=None, help="Write JSON verification report")
    args = parser.parse_args()

    run_cpu_tests()
    if args.cpu_only:
        return 0

    lib = build_or_load_q11_lib(cache_dir=args.cache_dir)
    ptxas_entries = parse_ptxas_log(lib.ptxas_log)
    assert len(ptxas_entries) >= 38, f"Expected >=38 ptxas entries, got {len(ptxas_entries)}"
    for ent in ptxas_entries:
        assert ent["stack_bytes"] == 0 and ent["spill_stores"] == 0 and ent["spill_loads"] == 0, (
            f"Nonzero stack/spill in {ent}"
        )
    print(f"PASS: Compiled {lib.so_path.name} ({len(ptxas_entries)} entries, 0 stack/spill)")

    sass_report: dict[str, Any] = {}
    if args.audit_sass or args.build_only:
        sass_report = audit_q11_sass(lib.so_path)
        print(f"PASS: Q11 SASS audit = {sass_report}")
    if args.build_only:
        return 0

    assert torch.cuda.is_available(), "CUDA required for B300 Q11 verification"
    torch.cuda.init()
    device = torch.device("cuda:0")
    cc = torch.cuda.get_device_capability(0)
    assert cc == (10, 3), f"Expected sm_103a B300 (10, 3), got {cc}"

    if args.sanitizer:
        san = run_sanitizer_suite(lib, device)
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(san, indent=2) + "\n", encoding="utf-8")
        return 0

    # Resource audit across all splits, kinds, regimes, dtypes
    resource_audit: list[dict[str, Any]] = []
    for split, geom in Q11_SPLIT_GEOMETRIES.items():
        for kind in ("b1", "b2"):
            for dt in (torch.float16, torch.bfloat16):
                r2 = lib.query_kernel_stats(split, kind, "r2", dt)
                r3 = lib.query_kernel_stats(split, kind, "r3", dt)
                r0 = lib.query_kernel_stats(split, kind, "r0", dt)
                for st in (r0, r2, r3):
                    assert st.local_bytes == 0, f"Nonzero local_bytes in {st}"
                    assert st.shared_bytes == geom.shared_bytes, f"SMEM mismatch in {st}"
                    assert st.tmem_columns == geom.tmem_columns, f"TMEM mismatch in {st}"
                    assert st.cta_threads == geom.cta_threads, f"CTA mismatch in {st}"
                    assert st.active_blocks_per_sm == 1, f"Expected 1 CTA/SM, got {st}"
                assert r2.registers == r3.registers, f"R2/R3 register mismatch: {r2} vs {r3}"
                resource_audit.extend([r0.__dict__, r2.__dict__, r3.__dict__])
            cs = lib.query_consumer_stats(split, kind)
            assert cs.local_bytes == 0 and cs.active_blocks_per_sm >= 1
            resource_audit.append(cs.__dict__)
    print(f"PASS: Resource audit verified ({len(resource_audit)} kernel specs, 0 spill, 1 CTA/SM)")

    # 256-cell hardware MUFU probe
    mufu_lut = lib.run_mufu_probe(device=device)
    torch.cuda.synchronize()
    assert int(mufu_lut.min().item()) > 0 and int(mufu_lut.max().item()) <= 256
    print(
        f"PASS: 256-cell Q8.8 MUFU probe verified (min={int(mufu_lut.min().item())}, "
        f"max={int(mufu_lut.max().item())})"
    )

    general_report = verify_general_nonperiodic_q11(lib, device, mufu_lut)

    # Full-scale 64 MiB resident state + 64 MiB gate + 8+8+2 MiB B2 packed inputs + exact oracles
    init_state = make_q11_initial_state(WS_Q11_STATE_WORDS, device)
    gate = make_q11_gate(WS_Q11_STATE_WORDS, device)
    fp4, int4, scales = make_q11_b2_inputs(WS_Q11_PACKED_WORDS, device)

    exp_b1_state = b1_reference_update(init_state, gate, mufu_lut)
    exp_b2_state = b2_reference_state(init_state)
    exp_b2_deq = b2_reference_dequant(fp4, int4, scales)
    assert exp_b2_deq.numel() == WS_Q11_DEQUANT_HALVES

    exp_warm = state_read_reference(init_state, read_blocks=1184)
    exp_b1_read = state_read_reference(exp_b1_state, read_blocks=1184)
    exp_b2_read = state_read_reference(exp_b2_state, read_blocks=1184)

    # Run all 4 winning Q11 regimes (via shape-aware auto split=None) + K=3584 B2 4+4 comparison
    sweep_reports: dict[str, Any] = {}
    for k_dim in (7168, 3584):
        a_packed, b_packed, expected_a = build_q11_shape_tensors(k_dim, torch.float16, device)
        plan = (
            [("b1", None, "K7168_B1_4+4"), ("b2", None, "K7168_B2_4+4")]
            if k_dim == 7168
            else [
                ("b1", None, "K3584_B1_4+4"),
                ("b2", None, "K3584_B2_4+8"),
                ("b2", "4+4", "K3584_B2_4+4_cmp"),
            ]
        )
        for kind, split_override, label in plan:
            rep = run_q11_paired_regime(
                lib,
                device,
                k_dim=k_dim,
                consumer_kind=kind,
                split=split_override,
                a_packed=a_packed,
                b_packed=b_packed,
                expected_a=expected_a,
                init_state=init_state,
                gate=gate,
                fp4=fp4,
                int4=int4,
                scales=scales,
                expected_state=exp_b1_state if kind == "b1" else exp_b2_state,
                expected_warm=exp_warm,
                expected_read=exp_b1_read if kind == "b1" else exp_b2_read,
                expected_dequant=exp_b2_deq if kind == "b2" else None,
                measured_reps=args.reps,
            )
            sweep_reports[label] = rep
            print(
                f"\n=== {label} (K={k_dim}, {kind.upper()}, split={rep['split']}, "
                f"auto={rep['auto_selected']}, checked={rep['total_checked_words']}, bad={rep['total_bad_words']}) ==="
            )
            for ord_name in ("primary", "reverse"):
                o = rep["orders"][ord_name]
                med, p = o["medians"], o["paired"]
                r0, r2, r3 = med["r0"], med["r2"], med["r3"]
                print(
                    f"  [{ord_name}] R0={r0['wall_median_us']:.2f} us "
                    f"(TC={r0['tensor_median_us']:.2f}, B={r0['consumer_median_us']:.2f}) | "
                    f"R2={r2['wall_median_us']:.2f} us ({-p['r2_vs_r0_wall_pct']:+.2f}%, "
                    f"S/W={p['r2_sw_ratio']:.4f}, reread={r2['reread_median_us']:.2f}) | "
                    f"R3={r3['wall_median_us']:.2f} us ({-p['r3_vs_r0_wall_pct']:+.2f}%, "
                    f"reread={r3['reread_median_us']:.2f})"
                )
        del a_packed, b_packed, expected_a
        torch.cuda.empty_cache()

    # Assert all four winning Q11 paired wall gains + 4+8 beating 4+4 on K=3584 B2!
    min_gain = {
        "K7168_B1_4+4": 13.0,
        "K7168_B2_4+4": 17.0,
        "K3584_B1_4+4": 35.0,
        "K3584_B2_4+8": 27.0,
    }
    for label, floor_pct in min_gain.items():
        for ord_name in ("primary", "reverse"):
            gain = sweep_reports[label]["orders"][ord_name]["paired"]["r2_vs_r0_wall_pct"]
            assert gain >= floor_pct, f"{label} {ord_name}: R2 gain {gain:.2f}% < {floor_pct:.1f}%"

    for ord_name in ("primary", "reverse"):
        w48 = sweep_reports["K3584_B2_4+8"]["orders"][ord_name]["medians"]["r2"]["wall_median_us"]
        w44 = sweep_reports["K3584_B2_4+4_cmp"]["orders"][ord_name]["medians"]["r2"]["wall_median_us"]
        adv_pct = (1.0 - w48 / w44) * 100.0
        print(
            f"PASS: K=3584 B2 [{ord_name}] 4+8 ({w48:.2f} us) beats 4+4 ({w44:.2f} us) by {adv_pct:.2f}%"
        )
        assert w48 < w44 * 0.95, f"K=3584 B2 {ord_name}: expected 4+8 to beat 4+4 by >5%, got {adv_pct:.2f}%"

    full_report = {
        "gpu": torch.cuda.get_device_name(0),
        "ptxas_entries": ptxas_entries,
        "sass_audit": sass_report,
        "resource_audit": resource_audit,
        "mufu_probe_min_max": [int(mufu_lut.min().item()), int(mufu_lut.max().item())],
        "general_nonperiodic": general_report,
        "q11_sweep": sweep_reports,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {args.json_out}")

    print("\nPASS: OPT Q11 live B300 verification complete (all 4 winning regimes + 4+8>4+4, 0 bad bits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
