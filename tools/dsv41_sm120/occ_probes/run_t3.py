#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Experiment T3 (SM120 / RTX PRO 6000 Blackwell): QMMA x graded-issue-density integer
quadrant-sharing probe harness.

Implements the exact pair protocol from cubit-internal docs/B300_UNIT_SHARING.md and
docs/IDEA_OCCUPANCY_AWARE_SCHEDULER.md (Experiment T3):
  - CTA geometry: 160 threads (5 warps: 0..4), 1 SM (--grid 1) or all SMs (--grid all)
  - Stream A: QMMA.16832.F32.E4M3.E4M3 (e4m3) and/or QMMA.SF.16832.F32.E4M3.E2M1.E8 (sf_e4m3_e2m1)
  - Stream B (graded issue density):
      cios256 : 256-bit BN254 Montgomery CIOS (issue-dense IMAD/IMAD.HI/IADD3.X)
      imad8   : 8-way independent 32-bit LCG (pure back-to-back stall=2 IMAD)
      wide2   : 2-way 64-bit MWC (IMAD.WIDE.U32, medium density)
      light1  : 1-way strictly serial 64-bit MWC (IMAD.WIDE.U32, low density)
  - Pair modes from the same binary & register count:
      solo A (warp 0), solo B (warp 1 & warp 4),
      diff_quad (warp 0 = A, warp 1 = B; 0%4 != 1%4),
      same_quad (warp 0 = A, warp 4 = B; 0%4 == 4%4),
      same_warp_seq (warp 0 = A then B),
      same_warp_int (warp 0 = A interleaved with B),
      plus positive control aa_diff_quad (0, 1) vs aa_same_quad (0, 4).
  - Two load orders per pair series from the same binary:
      Round 0: A -> B -> AB  (1 warm-up + --reps measured each)
      Round 1: B -> A -> AB  (1 warm-up + --reps measured each)
  - Per-warp %clock64 and %globaltimer timestamps + bit-exact host oracle verification
    of EVERY returned output word of every active warp on every CTA.

CPU-only oracle verification (no GPU required):
  python3 run_t3.py --self-test

GPU run (1 free SM120 GPU):
  python3 run_t3.py --a-kinds sf_e4m3_e2m1 e4m3 --b-kinds cios256 imad8 wide2 light1 --grid 1 --reps 11
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import statistics
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_LIB = HERE / "libt3_qmma_quadrant_sm120.so"

T3_WARPS = 5
T3_LANES = 32
MAX_EXACT_ITERS_A = 4_000_000  # |net| <= 3 -> |acc| <= 12M + 128 < 2^24 (exact IEEE-754 float32)

# BN254 base field prime p < 2^254 (all 8 limbs non-trivial, zero overflow past limb 7 in CIOS)
BN254_P = 0x30644E72E131A029B85045B68181585D97816A916871CA8D3C208C16D87CFD47
BN254_P_LIMBS = [(BN254_P >> (32 * i)) & 0xFFFFFFFF for i in range(8)]
BN254_R = 1 << 256
BN254_R_INV = pow(BN254_R, -1, BN254_P)
BN254_N0_PRIME = (-pow(BN254_P_LIMBS[0], -1, 1 << 32)) & 0xFFFFFFFF

# MWC64X safe prime multiplier: M = A * 2^32 - 1 is prime; step x' = lo*A + hi == x * (2^32)^-1 mod M
MWC_A = 0xFFFEB81B
MWC_M = (MWC_A << 32) - 1
MWC_INV_2_32 = pow(1 << 32, -1, MWC_M)

SFA_UNIT = 0x7F7F7F7F  # UE8M0 = 127 -> 2^(127-127) = 1.0
SFB_UNIT = 0x7F7F7F7F

A_KINDS = {
    "e4m3": 0,
    "sf_e4m3_e2m1": 1,
}
B_KINDS = {
    "cios256": 0,
    "imad8": 1,
    "wide2": 2,
    "light1": 3,
}
MODES = {
    "solo_a": 0,
    "solo_b_w1": 1,
    "solo_b_w4": 2,
    "diff_quad": 3,
    "same_quad": 4,
    "same_warp_seq": 5,
    "same_warp_int": 6,
    "aa_diff_quad": 7,
    "aa_same_quad": 8,
}

# Exact byte encodings for values in {-2, -1, 0, +1, +2}
E4M3_BYTE = {
    0: 0x00,
    1: 0x38,
    2: 0x40,
    -1: 0xB8,
    -2: 0xC0,
}
# FP4 E2M1 nibbles in SM120 QMMA.SF byte container (nibble in bits 5:2, bits 7:6 & 1:0 = 0)
E2M1_CONTAINER_BYTE = {
    0: 0x00,
    1: 0x02 << 2,   # 0x08 (+1.0)
    2: 0x04 << 2,   # 0x10 (+2.0)
    -1: 0x0A << 2,  # 0x28 (-1.0)
    -2: 0x0C << 2,  # 0x30 (-2.0)
}


class WarpTiming(ctypes.Structure):
    _fields_ = [
        ("t0_clk", ctypes.c_uint64),
        ("t1_clk", ctypes.c_uint64),
        ("t0_ns", ctypes.c_uint64),
        ("t1_ns", ctypes.c_uint64),
        ("smid", ctypes.c_uint32),
        ("hw_warpid", ctypes.c_uint32),
        ("logical_warp", ctypes.c_uint32),
        ("role_mask", ctypes.c_uint32),
        ("block_idx", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Deterministic inputs & O(log N) bit-exact host oracles
# ---------------------------------------------------------------------------
def build_stream_a_matrices():
    """Construct exact integer matrices A_pos[16][32], A_neg[16][32], B[4][32][8], init[4][16][8].

    Design invariant:
      - Every element is in {-2, -1, 0, +1, +2}, representable with 0 rounding error in both E4M3 and E2M1.
      - For every row r in 0..15:
          k = 2*r    : A_pos[r][k] = +2, A_neg[r][k] = -1  -> sum = +1
          k = 2*r + 1: A_pos[r][k] = +1, A_neg[r][k] =  0  -> sum = +1
          all other k: A_pos[r][k] in {-2, -1, +1, +2}, A_neg[r][k] = -A_pos[r][k] -> sum = 0
      - For every q in 0..3, r in 0..15, c in 0..7:
          B[q][2*r][c]     in {-2, +2}
          B[q][2*r + 1][c] in {-1, +1}
        so net_step[q][r][c] = sum_k (A_pos + A_neg)[r][k] * B[q][k][c] is in {-3, -1, +1, +3} (always != 0!),
        exercises ALL 32 K-indices, all 16 rows, all 8 cols, all 4 accumulators, and keeps every intermediate
        float32 sum strictly exact (< 2^24) for up to 4,000,000 iterations (32M QMMAs per warp).
    """
    vals4 = (-2, -1, 1, 2)
    a_pos = [[0] * 32 for _ in range(16)]
    a_neg = [[0] * 32 for _ in range(16)]
    for r in range(16):
        for k in range(32):
            if k == 2 * r:
                a_pos[r][k] = 2
                a_neg[r][k] = -1
            elif k == 2 * r + 1:
                a_pos[r][k] = 1
                a_neg[r][k] = 0
            else:
                v = vals4[(r * 7 + k * 13 + 3) & 3]
                a_pos[r][k] = v
                a_neg[r][k] = -v

    b_mats = [[[0] * 8 for _ in range(32)] for _ in range(4)]
    for q in range(4):
        for k in range(32):
            for c in range(8):
                sign = 1 if (((q * 5 + k * 3 + c * 7) ^ (k >> 1)) & 1) == 0 else -1
                b_mats[q][k][c] = (2 if (k & 1) == 0 else 1) * sign

    acc_init = [[[0] * 8 for _ in range(16)] for _ in range(4)]
    for q in range(4):
        for r in range(16):
            for c in range(8):
                # Small distinct integer seeds in [-64, +63]
                acc_init[q][r][c] = ((q * 31 + r * 11 + c * 5) % 127) - 63

    # Exact per-step increments
    d_pos = [[[0] * 8 for _ in range(16)] for _ in range(4)]
    d_neg = [[[0] * 8 for _ in range(16)] for _ in range(4)]
    net = [[[0] * 8 for _ in range(16)] for _ in range(4)]
    for q in range(4):
        for r in range(16):
            for c in range(8):
                sp = sum(a_pos[r][k] * b_mats[q][k][c] for k in range(32))
                sn = sum(a_neg[r][k] * b_mats[q][k][c] for k in range(32))
                d_pos[q][r][c] = sp
                d_neg[q][r][c] = sn
                net[q][r][c] = sp + sn
                assert net[q][r][c] in (-3, -1, 1, 3), f"bad net {net[q][r][c]}"
                assert abs(sp) <= 128 and abs(sn) <= 128
    return a_pos, a_neg, b_mats, acc_init, d_pos, d_neg, net


def _pack_u32_4bytes(b0: int, b1: int, b2: int, b3: int) -> int:
    return (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24)


def pack_stream_a_input(a_kind_id: int, a_pos, a_neg, b_mats, acc_init) -> list[int]:
    """Pack in_a[32][32] matching SM120 PTX m16n8k32 fragment layout."""
    b_enc = E4M3_BYTE if a_kind_id == 0 else E2M1_CONTAINER_BYTE
    out = [0] * (32 * 32)
    for lane in range(32):
        gid = lane >> 2
        tid = lane & 3
        base = lane * 32

        # A_pos (4 regs): a0=(gid, k0..3), a1=(gid+8, k0..3), a2=(gid, k16..19), a3=(gid+8, k16..19)
        for idx, mat in ((0, a_pos), (4, a_neg)):
            k0 = 4 * tid
            k1 = 16 + 4 * tid
            out[base + idx + 0] = _pack_u32_4bytes(*(E4M3_BYTE[mat[gid][k0 + i]] for i in range(4)))
            out[base + idx + 1] = _pack_u32_4bytes(*(E4M3_BYTE[mat[gid + 8][k0 + i]] for i in range(4)))
            out[base + idx + 2] = _pack_u32_4bytes(*(E4M3_BYTE[mat[gid][k1 + i]] for i in range(4)))
            out[base + idx + 3] = _pack_u32_4bytes(*(E4M3_BYTE[mat[gid + 8][k1 + i]] for i in range(4)))

        # B[0..3] (each 2 regs): b0=(col=gid, k0..3), b1=(col=gid, k16..19)
        for q in range(4):
            k0 = 4 * tid
            k1 = 16 + 4 * tid
            out[base + 8 + 2 * q + 0] = _pack_u32_4bytes(*(b_enc[b_mats[q][k0 + i][gid]] for i in range(4)))
            out[base + 8 + 2 * q + 1] = _pack_u32_4bytes(*(b_enc[b_mats[q][k1 + i][gid]] for i in range(4)))

        # acc_init[0..3][0..3]: d0=(gid, 2*tid), d1=(gid, 2*tid+1), d2=(gid+8, 2*tid), d3=(gid+8, 2*tid+1)
        coords = ((gid, 2 * tid), (gid, 2 * tid + 1), (gid + 8, 2 * tid), (gid + 8, 2 * tid + 1))
        for q in range(4):
            for r_idx, (row, col) in enumerate(coords):
                val_f = float(acc_init[q][row][col])
                out[base + 16 + 4 * q + r_idx] = struct.unpack("<I", struct.pack("<f", val_f))[0]
    return out


def oracle_stream_a(iters_a: int, acc_init, net) -> list[int]:
    """Return expected [32][16] uint32 float32 bit-patterns for an active Stream A warp."""
    if iters_a > MAX_EXACT_ITERS_A:
        raise ValueError(f"iters_a={iters_a} exceeds exact IEEE-754 float32 bound {MAX_EXACT_ITERS_A}")
    expected = [0] * (32 * 16)
    for lane in range(32):
        gid = lane >> 2
        tid = lane & 3
        coords = ((gid, 2 * tid), (gid, 2 * tid + 1), (gid + 8, 2 * tid), (gid + 8, 2 * tid + 1))
        for q in range(4):
            for r_idx, (row, col) in enumerate(coords):
                exact_int = acc_init[q][row][col] + iters_a * net[q][row][col]
                assert abs(exact_int) + 128 < (1 << 24)
                expected[lane * 16 + 4 * q + r_idx] = struct.unpack("<I", struct.pack("<f", float(exact_int)))[0]
    return expected


def build_stream_b_input(b_kind_id: int) -> list[int]:
    """Build deterministic lane-distinct in_b[32][16] (st_init[8], mul[8])."""
    out = [0] * (32 * 16)
    for lane in range(32):
        # Deterministic 64-bit SplitMix seed per (lane, idx)
        def mix32(tag: int) -> int:
            z = ((lane * 0x9E3779B97F4A7C15 + tag * 0xBF58476D1CE4E5B9 + 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF)
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            return (z ^ (z >> 31)) & 0xFFFFFFFF

        st = [mix32(i + 1) for i in range(8)]
        mul = [mix32(i + 17) for i in range(8)]

        if b_kind_id == B_KINDS["cios256"]:
            # Ensure a_0 < p and b < p (strictly canonical BN254 field elements)
            a_val = sum(st[i] << (32 * i) for i in range(8)) % BN254_P
            b_val = sum(mul[i] << (32 * i) for i in range(8)) % BN254_P
            if a_val == 0:
                a_val = lane + 1
            if b_val < 2:
                b_val = lane + 3
            st = [(a_val >> (32 * i)) & 0xFFFFFFFF for i in range(8)]
            mul = [(b_val >> (32 * i)) & 0xFFFFFFFF for i in range(8)]
        elif b_kind_id == B_KINDS["imad8"]:
            # Ensure full-period LCG multipliers (a % 4 == 1) so states never collapse
            mul = [(m & 0xFFFFFFFC) | 1 for m in mul]
        else:
            # MWC64: ensure each 64-bit stream x = lo + (hi << 32) satisfies 0 < x < MWC_M
            for s in range(4):
                x = st[2 * s] | (st[2 * s + 1] << 32)
                x = (x % (MWC_M - 1)) + 1
                st[2 * s] = x & 0xFFFFFFFF
                st[2 * s + 1] = (x >> 32) & 0xFFFFFFFF

        base = lane * 16
        out[base : base + 8] = st
        out[base + 8 : base + 16] = mul
    return out


def _lcg32_advance(x0: int, a: int, c: int, steps: int) -> int:
    """Exact O(log steps) advance of x_{k+1} = (a * x_k + c) mod 2^32."""
    mask = 0xFFFFFFFF
    cur_a, cur_c = a & mask, c & mask
    acc_a, acc_c = 1, 0
    n = steps
    while n > 0:
        if n & 1:
            acc_a = (acc_a * cur_a) & mask
            acc_c = (acc_c * cur_a + cur_c) & mask
        cur_c = (cur_c * cur_a + cur_c) & mask
        cur_a = (cur_a * cur_a) & mask
        n >>= 1
    return (acc_a * (x0 & mask) + acc_c) & mask


def oracle_stream_b(b_kind_id: int, iters_b: int, in_b: list[int]) -> list[int]:
    """Return expected [32][8] uint32 output words for an active Stream B warp in O(log iters_b)."""
    expected = [0] * (32 * 8)
    if b_kind_id == B_KINDS["cios256"]:
        for lane in range(32):
            base = lane * 16
            a0 = sum(in_b[base + i] << (32 * i) for i in range(8))
            b = sum(in_b[base + 8 + i] << (32 * i) for i in range(8))
            step_mult = (b * BN254_R_INV) % BN254_P
            af = (a0 * pow(step_mult, iters_b, BN254_P)) % BN254_P
            for i in range(8):
                expected[lane * 8 + i] = (af >> (32 * i)) & 0xFFFFFFFF
    elif b_kind_id == B_KINDS["imad8"]:
        steps = 4 * iters_b
        for lane in range(32):
            base = lane * 16
            for j in range(8):
                expected[lane * 8 + j] = _lcg32_advance(in_b[base + j], in_b[base + 8 + j], BN254_P_LIMBS[j], steps)
    else:
        # wide2 (streams 0,1 active) or light1 (stream 0 active)
        n_active = 2 if b_kind_id == B_KINDS["wide2"] else 1
        steps = 8 * iters_b
        factor = pow(MWC_INV_2_32, steps, MWC_M)
        for lane in range(32):
            base = lane * 16
            for s in range(4):
                lo, hi = in_b[base + 2 * s], in_b[base + 2 * s + 1]
                if s < n_active:
                    x0 = lo | (hi << 32)
                    xf = (x0 * factor) % MWC_M
                    expected[lane * 8 + 2 * s] = xf & 0xFFFFFFFF
                    expected[lane * 8 + 2 * s + 1] = (xf >> 32) & 0xFFFFFFFF
                else:
                    expected[lane * 8 + 2 * s] = lo
                    expected[lane * 8 + 2 * s + 1] = hi
    return expected


def cpu_self_test() -> int:
    """100% CPU-only validation of Stream A fragment packing and all 4 Stream B oracles."""
    print("=== T3 CPU Self-Test (no GPU) ===")
    a_pos, a_neg, b_mats, acc_init, d_pos, d_neg, net = build_stream_a_matrices()
    for a_name, a_id in A_KINDS.items():
        in_a = pack_stream_a_input(a_id, a_pos, a_neg, b_mats, acc_init)
        assert len(in_a) == 1024
        # Unpack and brute-force simulate 7 iterations of 8 QMMAs
        iters = 7
        dec_a = {v: k for k, v in E4M3_BYTE.items()}
        dec_b = {v: k for k, v in (E4M3_BYTE if a_id == 0 else E2M1_CONTAINER_BYTE).items()}
        # Reconstruct A_pos, A_neg, B from packed lane words to verify fragment mapping!
        ra_pos = [[None] * 32 for _ in range(16)]
        ra_neg = [[None] * 32 for _ in range(16)]
        rb = [[[None] * 8 for _ in range(32)] for _ in range(4)]
        for lane in range(32):
            gid, tid = lane >> 2, lane & 3
            base = lane * 32
            for idx, dst in ((0, ra_pos), (4, ra_neg)):
                w0, w1, w2, w3 = in_a[base + idx : base + idx + 4]
                for i in range(4):
                    dst[gid][4 * tid + i] = dec_a[(w0 >> (8 * i)) & 0xFF]
                    dst[gid + 8][4 * tid + i] = dec_a[(w1 >> (8 * i)) & 0xFF]
                    dst[gid][16 + 4 * tid + i] = dec_a[(w2 >> (8 * i)) & 0xFF]
                    dst[gid + 8][16 + 4 * tid + i] = dec_a[(w3 >> (8 * i)) & 0xFF]
            for q in range(4):
                w0, w1 = in_a[base + 8 + 2 * q], in_a[base + 8 + 2 * q + 1]
                for i in range(4):
                    rb[q][4 * tid + i][gid] = dec_b[(w0 >> (8 * i)) & 0xFF]
                    rb[q][16 + 4 * tid + i][gid] = dec_b[(w1 >> (8 * i)) & 0xFF]
        assert ra_pos == a_pos and ra_neg == a_neg and rb == b_mats
        exp_a = oracle_stream_a(iters, acc_init, net)
        for lane in range(32):
            gid, tid = lane >> 2, lane & 3
            coords = ((gid, 2 * tid), (gid, 2 * tid + 1), (gid + 8, 2 * tid), (gid + 8, 2 * tid + 1))
            for q in range(4):
                for r_idx, (row, col) in enumerate(coords):
                    acc = float(acc_init[q][row][col])
                    for _ in range(iters):
                        acc += float(sum(ra_pos[row][k] * rb[q][k][col] for k in range(32)))
                        acc += float(sum(ra_neg[row][k] * rb[q][k][col] for k in range(32)))
                    got = struct.unpack("<I", struct.pack("<f", acc))[0]
                    assert got == exp_a[lane * 16 + 4 * q + r_idx]
        print(f"  PASS Stream A ({a_name}): fragment round-trip & 512-word oracle verified")

    # Verify all 4 Stream B oracles against brute-force step-by-step execution
    iters_b = 19
    for b_name, b_id in B_KINDS.items():
        in_b = build_stream_b_input(b_id)
        exp_b = oracle_stream_b(b_id, iters_b, in_b)
        for lane in range(32):
            base = lane * 16
            st = list(in_b[base : base + 8])
            mul = list(in_b[base + 8 : base + 16])
            if b_id == B_KINDS["cios256"]:
                a_v = sum(st[i] << (32 * i) for i in range(8))
                b_v = sum(mul[i] << (32 * i) for i in range(8))
                for _ in range(iters_b):
                    a_v = (a_v * b_v * BN254_R_INV) % BN254_P
                st = [(a_v >> (32 * i)) & 0xFFFFFFFF for i in range(8)]
            elif b_id == B_KINDS["imad8"]:
                for _ in range(4 * iters_b):
                    for j in range(8):
                        st[j] = (st[j] * mul[j] + BN254_P_LIMBS[j]) & 0xFFFFFFFF
            else:
                n_act = 2 if b_id == B_KINDS["wide2"] else 1
                for _ in range(8 * iters_b):
                    for s in range(n_act):
                        nxt = st[2 * s] * MWC_A + st[2 * s + 1]
                        st[2 * s] = nxt & 0xFFFFFFFF
                        st[2 * s + 1] = (nxt >> 32) & 0xFFFFFFFF
            assert st == exp_b[lane * 8 : lane * 8 + 8], f"Stream B {b_name} lane {lane} mismatch"
        print(f"  PASS Stream B ({b_name}): 256-word O(log N) oracle matches brute-force")

    print("ALL CPU SELF-TESTS PASS")
    return 0


# ---------------------------------------------------------------------------
# ctypes wrapper for libt3_qmma_quadrant_sm120.so
# ---------------------------------------------------------------------------
class T3Runner:
    def __init__(self, lib_path: Path, device: int, max_grid: int):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.t3_last_error.restype = ctypes.c_char_p
        self.lib.t3_get_device_info.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        self.lib.t3_get_device_info.restype = ctypes.c_int
        self.lib.t3_get_kernel_attrs.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.lib.t3_get_kernel_attrs.restype = ctypes.c_int
        self.lib.t3_ctx_create.argtypes = [ctypes.c_int, ctypes.c_int]
        self.lib.t3_ctx_create.restype = ctypes.c_void_p
        self.lib.t3_ctx_destroy.argtypes = [ctypes.c_void_p]
        self.lib.t3_ctx_destroy.restype = None
        self.lib.t3_ctx_upload_inputs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.t3_ctx_upload_inputs.restype = ctypes.c_int
        self.lib.t3_ctx_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(WarpTiming),
            ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.t3_ctx_run.restype = ctypes.c_int

        self.device = device
        self.info = self._query_device(device)
        self.max_grid = max_grid if max_grid > 0 else self.info["num_sms"]
        self.ctx = self.lib.t3_ctx_create(device, self.max_grid)
        if not self.ctx:
            raise RuntimeError(f"t3_ctx_create failed: {self.last_error()}")
        self._p_arr = (ctypes.c_uint32 * 8)(*BN254_P_LIMBS)

    def last_error(self) -> str:
        raw = self.lib.t3_last_error()
        return raw.decode("utf-8", "replace") if raw else ""

    def _query_device(self, device: int) -> dict:
        sms, maj, mn, clk, smem = (ctypes.c_int() for _ in range(5))
        name = ctypes.create_string_buffer(256)
        rc = self.lib.t3_get_device_info(
            device, ctypes.byref(sms), ctypes.byref(maj), ctypes.byref(mn),
            ctypes.byref(clk), ctypes.byref(smem), name, 256
        )
        if rc != 0:
            raise RuntimeError(f"t3_get_device_info failed: {self.last_error()}")
        return {
            "device": device,
            "name": name.value.decode("utf-8", "replace"),
            "num_sms": sms.value,
            "cc": f"{maj.value}.{mn.value}",
            "clock_khz": clk.value,
            "max_smem_optin": smem.value,
        }

    def kernel_attrs(self, a_id: int, b_id: int) -> dict:
        regs, loc, sh = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        rc = self.lib.t3_get_kernel_attrs(a_id, b_id, ctypes.byref(regs), ctypes.byref(loc), ctypes.byref(sh))
        if rc != 0:
            raise RuntimeError(f"t3_get_kernel_attrs failed: {self.last_error()}")
        return {"regs": regs.value, "local_bytes": loc.value, "shared_bytes": sh.value}

    def upload_inputs(self, in_a: list[int], in_b: list[int]) -> None:
        arr_a = (ctypes.c_uint32 * len(in_a))(*in_a)
        arr_b = (ctypes.c_uint32 * len(in_b))(*in_b)
        rc = self.lib.t3_ctx_upload_inputs(self.ctx, arr_a, arr_b)
        if rc != 0:
            raise RuntimeError(f"t3_ctx_upload_inputs failed: {self.last_error()}")

    def run_once(
        self,
        a_id: int,
        b_id: int,
        mode_id: int,
        grid_dim: int,
        iters_a: int,
        iters_b: int,
        force_one_cta_per_sm: bool = True,
    ):
        n_out_a = grid_dim * T3_WARPS * T3_LANES * 16
        n_out_b = grid_dim * T3_WARPS * T3_LANES * 8
        h_out_a = (ctypes.c_uint32 * n_out_a)()
        h_out_b = (ctypes.c_uint32 * n_out_b)()
        h_timings = (WarpTiming * (grid_dim * T3_WARPS))()
        ev_ms = ctypes.c_float(0.0)
        rc = self.lib.t3_ctx_run(
            self.ctx,
            a_id,
            b_id,
            mode_id,
            grid_dim,
            iters_a,
            iters_b,
            self._p_arr,
            BN254_N0_PRIME,
            MWC_A,
            SFA_UNIT,
            SFB_UNIT,
            1 if force_one_cta_per_sm else 0,
            h_out_a,
            h_out_b,
            h_timings,
            ctypes.byref(ev_ms),
        )
        if rc != 0:
            raise RuntimeError(f"t3_ctx_run failed: {self.last_error()}")
        return h_out_a, h_out_b, h_timings, float(ev_ms.value)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.t3_ctx_destroy(self.ctx)
            self.ctx = None


def expected_role_masks(mode_id: int) -> list[int]:
    """Expected role_mask (bit0=A, bit1=B) per logical warp 0..4."""
    m = [0, 0, 0, 0, 0]
    if mode_id == MODES["solo_a"]:
        m[0] = 1
    elif mode_id == MODES["solo_b_w1"]:
        m[1] = 2
    elif mode_id == MODES["solo_b_w4"]:
        m[4] = 2
    elif mode_id == MODES["diff_quad"]:
        m[0], m[1] = 1, 2
    elif mode_id == MODES["same_quad"]:
        m[0], m[4] = 1, 2
    elif mode_id in (MODES["same_warp_seq"], MODES["same_warp_int"]):
        m[0] = 3
    elif mode_id == MODES["aa_diff_quad"]:
        m[0], m[1] = 1, 1
    elif mode_id == MODES["aa_same_quad"]:
        m[0], m[4] = 1, 1
    return m


def verify_and_summarize_launch(
    h_out_a,
    h_out_b,
    h_timings,
    ev_ms: float,
    mode_id: int,
    grid_dim: int,
    exp_a: list[int],
    exp_b: list[int],
    verify_bits: bool = True,
) -> dict:
    """Bit-exact check of every returned word + extract per-warp clock64/globaltimer metrics."""
    want_masks = expected_role_masks(mode_id)
    bad_a = 0
    bad_b = 0
    bad_idle = 0
    first_err = None

    # Fast slice comparison via memoryview / bytes
    exp_a_bytes = struct.pack(f"<{len(exp_a)}I", *exp_a)
    exp_b_bytes = struct.pack(f"<{len(exp_b)}I", *exp_b)
    idle_a_bytes = b"\xaa" * (512 * 4)
    idle_b_bytes = b"\x55" * (256 * 4)
    mv_a = memoryview(h_out_a).cast("B")
    mv_b = memoryview(h_out_b).cast("B")

    per_warp = []
    smids = set()
    active_t0_ns = []
    active_t1_ns = []
    active_t0_clk = []
    active_t1_clk = []
    a_durs_ns, b_durs_ns = [], []
    a_durs_clk, b_durs_clk = [], []
    warp_dur_ns = {}
    warp_dur_clk = {}

    for blk in range(grid_dim):
        for w in range(T3_WARPS):
            idx = blk * T3_WARPS + w
            wt = h_timings[idx]
            rm = int(wt.role_mask)
            if rm != want_masks[w]:
                raise RuntimeError(f"block {blk} warp {w}: role_mask {rm} != expected {want_masks[w]}")
            dur_ns = int(wt.t1_ns) - int(wt.t0_ns)
            dur_clk = int(wt.t1_clk) - int(wt.t0_clk)
            smids.add(int(wt.smid))
            per_warp.append(
                {
                    "block": blk,
                    "logical_warp": int(wt.logical_warp),
                    "hw_warpid": int(wt.hw_warpid),
                    "smid": int(wt.smid),
                    "role_mask": rm,
                    "t0_clk": int(wt.t0_clk),
                    "t1_clk": int(wt.t1_clk),
                    "dur_clk": dur_clk,
                    "t0_ns": int(wt.t0_ns),
                    "t1_ns": int(wt.t1_ns),
                    "dur_ns": dur_ns,
                }
            )
            if rm != 0:
                active_t0_ns.append(int(wt.t0_ns))
                active_t1_ns.append(int(wt.t1_ns))
                active_t0_clk.append(int(wt.t0_clk))
                active_t1_clk.append(int(wt.t1_clk))
                warp_dur_ns.setdefault(w, []).append(dur_ns)
                warp_dur_clk.setdefault(w, []).append(dur_clk)
                if rm & 1:
                    a_durs_ns.append(dur_ns)
                    a_durs_clk.append(dur_clk)
                if rm & 2:
                    b_durs_ns.append(dur_ns)
                    b_durs_clk.append(dur_clk)

            if verify_bits:
                off_a = idx * 512 * 4
                chunk_a = mv_a[off_a : off_a + 512 * 4].tobytes()
                if rm & 1:
                    if chunk_a != exp_a_bytes:
                        got_u32 = struct.unpack("<512I", chunk_a)
                        for j, (g, e) in enumerate(zip(got_u32, exp_a)):
                            if g != e:
                                bad_a += 1
                                if first_err is None:
                                    first_err = f"A blk={blk} w={w} word={j}: got 0x{g:08x} != exp 0x{e:08x}"
                elif chunk_a != idle_a_bytes:
                    bad_idle += 1

                off_b = idx * 256 * 4
                chunk_b = mv_b[off_b : off_b + 256 * 4].tobytes()
                if rm & 2:
                    if chunk_b != exp_b_bytes:
                        got_u32 = struct.unpack("<256I", chunk_b)
                        for j, (g, e) in enumerate(zip(got_u32, exp_b)):
                            if g != e:
                                bad_b += 1
                                if first_err is None:
                                    first_err = f"B blk={blk} w={w} word={j}: got 0x{g:08x} != exp 0x{e:08x}"
                elif chunk_b != idle_b_bytes:
                    bad_idle += 1

    wall_ns = max(active_t1_ns) - min(active_t0_ns)
    wall_clk = max(active_t1_clk) - min(active_t0_clk) if grid_dim == 1 else max(
        max(a_durs_clk or [0]), max(b_durs_clk or [0])
    )
    start_skew_ns = max(active_t0_ns) - min(active_t0_ns)
    eff_mhz = [
        (c / n * 1000.0) for c, n in zip(a_durs_clk + b_durs_clk, a_durs_ns + b_durs_ns) if n > 0
    ]

    rec = {
        "wall_ns": wall_ns,
        "wall_clk": wall_clk,
        "cuda_event_ms": ev_ms,
        "start_skew_ns": start_skew_ns,
        "active_warps": sum(1 for m in want_masks if m != 0) * grid_dim,
        "distinct_smids": len(smids),
        "eff_clock_mhz": statistics.median(eff_mhz) if eff_mhz else 0.0,
        "bad_words_a": bad_a,
        "bad_words_b": bad_b,
        "bad_idle": bad_idle,
        "first_err": first_err,
        "warp_med_ns": {str(w): int(statistics.median(v)) for w, v in sorted(warp_dur_ns.items())},
        "warp_med_clk": {str(w): int(statistics.median(v)) for w, v in sorted(warp_dur_clk.items())},
        "hw_warpids_blk0": [per_warp[w]["hw_warpid"] for w in range(T3_WARPS)],
    }
    if a_durs_ns:
        rec["a_min_duration_ns"] = min(a_durs_ns)
        rec["a_max_duration_ns"] = max(a_durs_ns)
        rec["a_med_duration_ns"] = int(statistics.median(a_durs_ns))
        rec["a_med_duration_clk"] = int(statistics.median(a_durs_clk))
    if b_durs_ns:
        rec["b_min_duration_ns"] = min(b_durs_ns)
        rec["b_max_duration_ns"] = max(b_durs_ns)
        rec["b_med_duration_ns"] = int(statistics.median(b_durs_ns))
        rec["b_med_duration_clk"] = int(statistics.median(b_durs_clk))
    return rec


def calibrate_iters(
    runner: T3Runner,
    a_id: int,
    b_id: int,
    grid_dim: int,
    target_ms: float,
    acc_init,
    net,
    in_b: list[int],
) -> tuple[int, int]:
    """Auto-calibrate (iters_a, iters_b) so solo A and solo B each take ~target_ms."""
    target_ns = target_ms * 1e6

    # Calibrate A
    probe_a = 100_000
    exp_a = oracle_stream_a(probe_a, acc_init, net)
    exp_b0 = oracle_stream_b(b_id, 1, in_b)
    # Warm-up + measure
    runner.run_once(a_id, b_id, MODES["solo_a"], grid_dim, probe_a, 1)
    oa, ob, tm, ev = runner.run_once(a_id, b_id, MODES["solo_a"], grid_dim, probe_a, 1)
    r_a = verify_and_summarize_launch(oa, ob, tm, ev, MODES["solo_a"], grid_dim, exp_a, exp_b0)
    if r_a["bad_words_a"] or r_a["bad_idle"]:
        raise RuntimeError(f"Calibration A oracle FAIL: {r_a['first_err']}")
    iters_a = int(round(probe_a * (target_ns / max(r_a["wall_ns"], 1))))
    # Round to multiple of 4 (cleanly hits the 4x unrolled QMMA loop) and clamp to exact f32 bound
    iters_a = max(4, min(MAX_EXACT_ITERS_A, (iters_a // 4) * 4))

    # Calibrate B
    probe_b = 20_000 if b_id == B_KINDS["cios256"] else 200_000
    exp_a0 = oracle_stream_a(4, acc_init, net)
    exp_b = oracle_stream_b(b_id, probe_b, in_b)
    runner.run_once(a_id, b_id, MODES["solo_b_w1"], grid_dim, 4, probe_b)
    oa, ob, tm, ev = runner.run_once(a_id, b_id, MODES["solo_b_w1"], grid_dim, 4, probe_b)
    r_b = verify_and_summarize_launch(oa, ob, tm, ev, MODES["solo_b_w1"], grid_dim, exp_a0, exp_b)
    if r_b["bad_words_b"] or r_b["bad_idle"]:
        raise RuntimeError(f"Calibration B oracle FAIL: {r_b['first_err']}")
    iters_b = max(1, int(round(probe_b * (target_ns / max(r_b["wall_ns"], 1)))))

    # Second pass refinement for tight A/B duration balance (< 3%)
    exp_a2 = oracle_stream_a(iters_a, acc_init, net)
    exp_b2 = oracle_stream_b(b_id, iters_b, in_b)
    oa, ob, tm, ev = runner.run_once(a_id, b_id, MODES["solo_a"], grid_dim, iters_a, iters_b)
    r_a2 = verify_and_summarize_launch(oa, ob, tm, ev, MODES["solo_a"], grid_dim, exp_a2, exp_b2)
    oa, ob, tm, ev = runner.run_once(a_id, b_id, MODES["solo_b_w1"], grid_dim, iters_a, iters_b)
    r_b2 = verify_and_summarize_launch(oa, ob, tm, ev, MODES["solo_b_w1"], grid_dim, exp_a2, exp_b2)
    if r_a2["wall_ns"] > 0 and r_b2["wall_ns"] > 0:
        iters_b = max(1, int(round(iters_b * (r_a2["wall_ns"] / r_b2["wall_ns"]))))
    return iters_a, iters_b


def iqr(xs: list[float]) -> float:
    s = sorted(xs)
    if len(s) < 4:
        return s[-1] - s[0] if s else 0.0
    q = statistics.quantiles(s, n=4, method="inclusive")
    return q[2] - q[0]


def pct(x: float, ref: float) -> float:
    return 100.0 * (x / ref - 1.0) if ref > 0 else float("nan")


def run_pair_series(
    runner: T3Runner,
    a_name: str,
    b_name: str,
    pair_name: str,
    solo_a_mode: str,
    solo_b_mode: str,
    pair_mode: str,
    grid_dim: int,
    iters_a: int,
    iters_b: int,
    reps: int,
    exp_a: list[int],
    exp_b: list[int],
    jsonl_fp,
) -> list[dict]:
    """Run B300-style 2-round pair protocol:
      Round 0 (A-then-B): [A, B, AB] x (1 warmup + reps measured)
      Round 1 (B-then-A): [B, A, AB] x (1 warmup + reps measured)
    """
    a_id, b_id = A_KINDS[a_name], B_KINDS[b_name]
    round_orders = [
        (0, "A_then_B", [("A", MODES[solo_a_mode]), ("B", MODES[solo_b_mode]), ("AB", MODES[pair_mode])]),
        (1, "B_then_A", [("B", MODES[solo_b_mode]), ("A", MODES[solo_a_mode]), ("AB", MODES[pair_mode])]),
    ]
    summaries = []
    for rnd, order_name, seq in round_orders:
        by_role: dict[str, list[dict]] = {"A": [], "B": [], "AB": []}
        for role, m_id in seq:
            for rep in range(-1, reps):  # rep == -1 is warm-up
                oa, ob, tm, ev = runner.run_once(a_id, b_id, m_id, grid_dim, iters_a, iters_b)
                rec = verify_and_summarize_launch(oa, ob, tm, ev, m_id, grid_dim, exp_a, exp_b, verify_bits=True)
                rec.update(
                    {
                        "a_kind": a_name,
                        "b_kind": b_name,
                        "pair": pair_name,
                        "round": rnd,
                        "load_order": order_name,
                        "role": role,
                        "mode": m_id,
                        "repetition": rep,
                        "grid_dim": grid_dim,
                        "iters_a": iters_a,
                        "iters_b": iters_b,
                    }
                )
                if jsonl_fp is not None:
                    jsonl_fp.write(json.dumps(rec) + "\n")
                    jsonl_fp.flush()
                if rec["bad_words_a"] or rec["bad_words_b"] or rec["bad_idle"]:
                    raise RuntimeError(
                        f"BIT-EXACT ORACLE FAILURE in {a_name}x{b_name} {pair_name} rnd={rnd} role={role} rep={rep}: "
                        f"bad_a={rec['bad_words_a']} bad_b={rec['bad_words_b']} bad_idle={rec['bad_idle']} ({rec['first_err']})"
                    )
                if rep >= 0:
                    by_role[role].append(rec)

        med_wall_ns = {r: statistics.median(x["wall_ns"] for x in by_role[r]) for r in ("A", "B", "AB")}
        med_wall_clk = {r: statistics.median(x["wall_clk"] for x in by_role[r]) for r in ("A", "B", "AB")}
        sw_ns = (med_wall_ns["A"] + med_wall_ns["B"]) / med_wall_ns["AB"]
        sw_clk = (med_wall_clk["A"] + med_wall_clk["B"]) / med_wall_clk["AB"]
        ab_max_ns = med_wall_ns["AB"] / max(med_wall_ns["A"], med_wall_ns["B"])
        iqr_ab_ns = iqr([x["wall_ns"] for x in by_role["AB"]])
        max_skew = max(x["start_skew_ns"] for r in ("A", "B", "AB") for x in by_role[r])
        eff_mhz = statistics.median(x["eff_clock_mhz"] for x in by_role["AB"])

        # Per-warp slowdown vs solo
        a_solo_ns = statistics.median(x["a_med_duration_ns"] for x in by_role["A"])
        a_ab_max_ns = statistics.median(x["a_max_duration_ns"] for x in by_role["AB"])
        a_ab_min_ns = statistics.median(x["a_min_duration_ns"] for x in by_role["AB"])
        a_solo_clk = statistics.median(x["a_med_duration_clk"] for x in by_role["A"])
        a_ab_clk = statistics.median(x["a_med_duration_clk"] for x in by_role["AB"])

        has_b = "b_med_duration_ns" in by_role["B"][0] and "b_med_duration_ns" in by_role["AB"][0]
        if has_b:
            b_solo_ns = statistics.median(x["b_med_duration_ns"] for x in by_role["B"])
            b_ab_max_ns = statistics.median(x["b_max_duration_ns"] for x in by_role["AB"])
            b_ab_min_ns = statistics.median(x["b_min_duration_ns"] for x in by_role["AB"])
            b_solo_clk = statistics.median(x["b_med_duration_clk"] for x in by_role["B"])
            b_ab_clk = statistics.median(x["b_med_duration_clk"] for x in by_role["AB"])
            b_delta_ns = pct(b_ab_max_ns, b_solo_ns)
            b_delta_clk = pct(b_ab_clk, b_solo_clk)
        else:
            b_delta_ns = float("nan")
            b_delta_clk = float("nan")

        a_delta_ns = pct(a_ab_max_ns, a_solo_ns)
        a_delta_clk = pct(a_ab_clk, a_solo_clk)
        summary = {
            "a_kind": a_name,
            "b_kind": b_name,
            "pair": pair_name,
            "round": rnd,
            "load_order": order_name,
            "A_ms": med_wall_ns["A"] / 1e6,
            "B_ms": med_wall_ns["B"] / 1e6,
            "AB_ms": med_wall_ns["AB"] / 1e6,
            "SW_ns": sw_ns,
            "SW_clk": sw_clk,
            "AB_over_max": ab_max_ns,
            "IQR_AB_us": iqr_ab_ns / 1e3,
            "A_delta_ns_pct": a_delta_ns,
            "B_delta_ns_pct": b_delta_ns,
            "A_delta_clk_pct": a_delta_clk,
            "B_delta_clk_pct": b_delta_clk,
            "max_skew_ns": max_skew,
            "eff_mhz": eff_mhz,
            "distinct_smids": by_role["AB"][0]["distinct_smids"],
            "hw_warpids_blk0": by_role["AB"][0]["hw_warpids_blk0"],
        }
        summaries.append(summary)
        b_str = f"B {b_delta_ns:+6.2f}% (clk {b_delta_clk:+6.2f}%)" if not math.isnan(b_delta_ns) else "B n/a (AA pair)"
        print(
            f"  [{pair_name:13s}] rnd {rnd} ({order_name:8s}): "
            f"A={summary['A_ms']:6.2f}ms B={summary['B_ms']:6.2f}ms AB={summary['AB_ms']:6.2f}ms | "
            f"S/W={sw_ns:.5f} (clk {sw_clk:.5f}) AB/max={ab_max_ns:.5f} | "
            f"A {a_delta_ns:+6.2f}% (clk {a_delta_clk:+6.2f}%)  {b_str} | "
            f"IQR={summary['IQR_AB_us']:5.1f}us skew<={max_skew}ns {eff_mhz:.0f}MHz SMs={summary['distinct_smids']} [BITS OK]",
            flush=True,
        )
    return summaries


def main() -> int:
    ap = argparse.ArgumentParser(description="Experiment T3: SM120 QMMA x integer quadrant-sharing probe")
    ap.add_argument("--self-test", action="store_true", help="CPU-only oracle and fragment packing self-test (no GPU)")
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB, help="Path to compiled libt3_qmma_quadrant_sm120.so")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--grid", default="1", help="Grid size: '1' (1 SM), 'all' (all SMs, 1 CTA/SM), or integer")
    ap.add_argument("--a-kinds", nargs="+", default=["sf_e4m3_e2m1", "e4m3"], choices=list(A_KINDS.keys()))
    ap.add_argument("--b-kinds", nargs="+", default=["cios256", "imad8", "wide2", "light1"], choices=list(B_KINDS.keys()))
    ap.add_argument("--target-ms", type=float, default=50.0, help="Target solo duration in ms for auto-calibration")
    ap.add_argument("--iters-a", type=int, default=0, help="Override iters_a (0 = auto-calibrate)")
    ap.add_argument("--iters-b", type=int, default=0, help="Override iters_b (0 = auto-calibrate)")
    ap.add_argument("--reps", type=int, default=11, help="Measured launches per role per round (default 11, B300 protocol)")
    ap.add_argument("--no-same-warp", action="store_true", help="Skip same-warp sequential/interleaved baselines")
    ap.add_argument("--no-aa-control", action="store_true", help="Skip QMMA x QMMA quadrant positive control")
    ap.add_argument("--out-jsonl", type=Path, default=None, help="Optional JSONL file for raw per-launch records")
    args = ap.parse_args()

    if args.self_test:
        return cpu_self_test()

    if not args.lib.exists():
        print(f"ERROR: compiled probe library not found at {args.lib}", file=sys.stderr)
        return 1

    max_grid = 0 if args.grid == "all" else int(args.grid)
    runner = T3Runner(args.lib, args.device, max_grid=max_grid)
    grid_dim = runner.info["num_sms"] if args.grid == "all" else int(args.grid)
    print(
        f"=== SM120 Experiment T3 Probe ===\n"
        f"Device {runner.info['device']}: {runner.info['name']} (cc {runner.info['cc']}, "
        f"{runner.info['num_sms']} SMs, max_smem_optin={runner.info['max_smem_optin']} B)\n"
        f"CTA=160 threads (5 warps: 0..4), grid={grid_dim}, target={args.target_ms:.1f} ms, reps={args.reps}/round x 2 load orders",
        flush=True,
    )

    a_pos, a_neg, b_mats, acc_init, _dp, _dn, net = build_stream_a_matrices()
    jsonl_fp = open(args.out_jsonl, "w", encoding="utf-8") if args.out_jsonl else None
    all_summaries = []

    try:
        for a_name in args.a_kinds:
            a_id = A_KINDS[a_name]
            in_a = pack_stream_a_input(a_id, a_pos, a_neg, b_mats, acc_init)

            # Positive control: QMMA x QMMA in diff_quad (0,1) vs same_quad (0,4)
            if not args.no_aa_control:
                b_ctrl = args.b_kinds[0]
                b_ctrl_id = B_KINDS[b_ctrl]
                in_b_ctrl = build_stream_b_input(b_ctrl_id)
                runner.upload_inputs(in_a, in_b_ctrl)
                ia, ib = (
                    (args.iters_a, args.iters_b)
                    if (args.iters_a > 0 and args.iters_b > 0)
                    else calibrate_iters(runner, a_id, b_ctrl_id, grid_dim, args.target_ms, acc_init, net, in_b_ctrl)
                )
                exp_a = oracle_stream_a(ia, acc_init, net)
                exp_b = oracle_stream_b(b_ctrl_id, ib, in_b_ctrl)
                print(f"\n--- Positive Control: {a_name} x {a_name} (quadrant mapping check, iters_a={ia}) ---", flush=True)
                all_summaries += run_pair_series(
                    runner, a_name, b_ctrl, "aa_diff_quad", "solo_a", "solo_a", "aa_diff_quad",
                    grid_dim, ia, ib, args.reps, exp_a, exp_b, jsonl_fp,
                )
                all_summaries += run_pair_series(
                    runner, a_name, b_ctrl, "aa_same_quad", "solo_a", "solo_a", "aa_same_quad",
                    grid_dim, ia, ib, args.reps, exp_a, exp_b, jsonl_fp,
                )

            for b_name in args.b_kinds:
                b_id = B_KINDS[b_name]
                attrs = runner.kernel_attrs(a_id, b_id)
                in_b = build_stream_b_input(b_id)
                runner.upload_inputs(in_a, in_b)
                ia, ib = (
                    (args.iters_a, args.iters_b)
                    if (args.iters_a > 0 and args.iters_b > 0)
                    else calibrate_iters(runner, a_id, b_id, grid_dim, args.target_ms, acc_init, net, in_b)
                )
                exp_a = oracle_stream_a(ia, acc_init, net)
                exp_b = oracle_stream_b(b_id, ib, in_b)
                print(
                    f"\n--- Pair: {a_name} x {b_name} | regs={attrs['regs']} local={attrs['local_bytes']}B | "
                    f"iters_a={ia} ({ia*8:,} QMMAs) iters_b={ib} ---",
                    flush=True,
                )
                pairs = [
                    ("diff_quad", "solo_a", "solo_b_w1", "diff_quad"),
                    ("same_quad", "solo_a", "solo_b_w4", "same_quad"),
                ]
                if not args.no_same_warp:
                    pairs += [
                        ("same_warp_seq", "solo_a", "solo_b_w1", "same_warp_seq"),
                        ("same_warp_int", "solo_a", "solo_b_w1", "same_warp_int"),
                    ]
                for pname, sa_m, sb_m, ab_m in pairs:
                    all_summaries += run_pair_series(
                        runner, a_name, b_name, pname, sa_m, sb_m, ab_m,
                        grid_dim, ia, ib, args.reps, exp_a, exp_b, jsonl_fp,
                    )
    finally:
        if jsonl_fp is not None:
            jsonl_fp.close()
        runner.close()

    # Final T3 quadrant-effect summary table
    print("\n================ T3 QUADRANT-EFFECT SUMMARY (mean of 2 load orders) ================")
    print(f"{'A_kind':14s} {'B_kind':9s} {'diff(0,1) S/W':>14s} {'same(0,4) S/W':>14s} {'diff-same':>10s} {'A_tax(0,4)':>11s} {'B_tax(0,4)':>11s} {'same_warp_int':>14s}")
    for a_name in args.a_kinds:
        for b_name in args.b_kinds:
            def avg(pair_key: str, field: str) -> float:
                vals = [s[field] for s in all_summaries if s["a_kind"] == a_name and s["b_kind"] == b_name and s["pair"] == pair_key]
                return sum(vals) / len(vals) if vals else float("nan")

            sw_diff = avg("diff_quad", "SW_ns")
            sw_same = avg("same_quad", "SW_ns")
            sw_int = avg("same_warp_int", "SW_ns")
            a_tax = avg("same_quad", "A_delta_ns_pct")
            b_tax = avg("same_quad", "B_delta_ns_pct")
            delta = sw_diff - sw_same
            print(
                f"{a_name:14s} {b_name:9s} {sw_diff:14.5f} {sw_same:14.5f} {delta:+10.5f} "
                f"{a_tax:+10.2f}% {b_tax:+10.2f}% {sw_int:14.5f}"
            )
    print("ALL LAUNCHES BIT-EXACT VERIFIED AGAINST HOST ORACLE.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
