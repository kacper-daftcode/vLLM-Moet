#!/usr/bin/env python3
"""gen_k31_x4c_cubins.py — Turnkey SM120 x4c-ws8-v3 SASS Generator & CUBIT Verifier
for Kimi-K3.1-Pro EXL3 MoE Prefill (Plan M3d / Plan M3a).

Generates, assembles (`CUBIT_VERIFY=1`), and `roundtrip-strict` verifies ALL 4 native SM120
Blackwell `x4c-ws8-v3` SASS cubins for Kimi-K3.1-Pro TP8 routed MoE (`H=3584, I_rank=384`):
  1. `uk3_m16x4c_k3584_n384.cubin`  (up/gate K=3, KDIM=3584, NDIM=384,  GROUPS=3,  GMAGIC3)
  2. `uk4_m16x4c_k3584_n384.cubin`  (up/gate K=4, KDIM=3584, NDIM=384,  GROUPS=3,  GMAGIC3)
  3. `dk3_m16x4c_k384_n3584.cubin`  (down    K=3, KDIM=384,  NDIM=3584, GROUPS=28, GMAGIC7=0x92492493)
  4. `dk4_m16x4c_k384_n3584.cubin`  (down    K=4, KDIM=384,  NDIM=3584, GROUPS=28, GMAGIC7=0x92492493)

Key upgrades over upstream `/opt/vLLM-Moet/kernels/gen/gen_exl3_wave_x4c_ws8_v3.py` (read-only):
  - Exact `GMAGIC7` (`GROUPS = 28 = 7 * 4`, `0x92492493` via native SM120 `IMAD.HI.U32` + `SHF.R.U32.HI 0x2`)
    verified exact for all unsigned 32-bit `CTAID.X < 2^32`.
  - Default `layout=mmajor` (`[NT, KSLICES, TWORDS]` = `[M/16, K/16, 16*K]` int16), 100% identical to
    `libk31_exl3_moe_sm120.so`'s decode kernel and `.exl3` zero-copy GPU arenas (zero transpose,
    zero weight duplication, contiguous 96B/128B k-slice GDDR7 streaming!).
  - Default `LDG.E.EF` (`L2::evict_first`) on streaming trellis weights so activations stay L2-warm.
  - 100% drop-in `x4c` ABI: `.param u64 d_tr`, `.param u64 d_a`, `.param u64 d_c`, 512 threads,
    `.regcount 64` (2 CTAs/SM), `24,576 B` shared memory, `VEC_EPI=1`, `SYM_ALOAD=1`, `KS=2`.

Usage (CPU-only, zero GPU needed):
  python3 gen_k31_x4c_cubins.py --out-dir ./cubins
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

COLS = 128
M_OUT = 64
A_SLICE_B = 512
MUL1 = 0x83DCD12D
FSH = 20
GMAGIC7_CONST = 0x92492493  # ceil(2^34 / 7) -> ((q * 0x92492493) >> 32) >> 2 == q // 7

B_K_STRIDE = 4096
A_K_STRIDE = 2048

K31_CUBIN_SPECS: list[dict[str, Any]] = [
    {"name": "uk3_m16x4c_k3584_n384", "entry": "exl3_wave_uk3cb2", "bits": 3, "dir": "up", "kdim": 3584, "ndim": 384},
    {"name": "uk4_m16x4c_k3584_n384", "entry": "exl3_wave_uk4cb2", "bits": 4, "dir": "up", "kdim": 3584, "ndim": 384},
    {"name": "dk3_m16x4c_k384_n3584", "entry": "exl3_wave_dk3cb2", "bits": 3, "dir": "dn", "kdim": 384, "ndim": 3584},
    {"name": "dk4_m16x4c_k384_n3584", "entry": "exl3_wave_dk4cb2", "bits": 4, "dir": "dn", "kdim": 384, "ndim": 3584},
]


def generate_x4c_sass(
    *,
    bits: int,
    direction: str,
    kdim: int,
    ndim: int,
    entry: str,
    layout: str = "mmajor",
    ks: int = 2,
    vec_epi: bool = True,
    sym_aload: bool = True,
    stg_ef: bool = False,
    ldg_mod: str = "EF",
    aload_ltc: bool = False,
    imad_early: bool = False,
    y_hmma: bool = True,
    hsi: int = 4,
    u64lat: int = 6,
) -> tuple[str, dict[str, Any]]:
    """Emit SM120 x4c-ws8-v3 SASS text and metadata for one K3.1 projection kernel."""
    assert bits in (3, 4), f"Unsupported bits={bits}"
    assert direction in ("up", "dn"), f"Unsupported dir={direction}"
    assert layout in ("mmajor", "kmajor"), f"Unsupported layout={layout}"
    assert ks in (2, 4), f"Unsupported ks={ks}"
    assert kdim % 128 == 0 and ndim % COLS == 0, f"Invalid shape K={kdim}, N={ndim}"

    groups = ndim // COLS
    kslices = kdim // 16
    rounds = kslices // ks
    assert rounds % 2 == 0 and rounds >= 2, f"ROUNDS={rounds} must be even >= 2"
    pairs = rounds // 2
    nt = ndim // 16
    twords = 8 * bits  # K=3: 24, K=4: 32

    if layout == "mmajor":
        # [NT, KSLICES, TWORDS] uint32 — identical to k31_exl3_moe_sm120.cu decode & .exl3 arenas
        nt_stride = kslices * twords
        slice_stride = twords
    else:
        # [KSLICES, NT, TWORDS] uint32 — stock exllamav3 K-major layout
        nt_stride = twords
        slice_stride = nt * twords

    slice_bytes = slice_stride * 4
    round_b_step = ks * slice_bytes
    a_slab_b = kslices * A_SLICE_B
    a_slot_b = 4 * a_slab_b

    b_slot_stride = ks * B_K_STRIDE
    a_off = 2 * b_slot_stride
    a_slot_stride = ks * A_K_STRIDE
    loop_smem = a_off + 2 * a_slot_stride
    epi_smem = 16384 if vec_epi else 32768
    smem = max(loop_smem, epi_smem)

    g_rem = groups
    gshift = 0
    while g_rem % 2 == 0:
        g_rem //= 2
        gshift += 1
    assert g_rem in (1, 3, 7), f"Unsupported odd factor {g_rem} for GROUPS={groups}"
    gmagic3 = g_rem == 3
    gmagic7 = g_rem == 7

    lines: list[str] = []

    def E(s: str = "") -> None:
        lines.append(s)

    def cc(wait: str = "", rb: str = "-", wb: str = "-", y: bool = False, st: int = 6) -> str:
        assert isinstance(st, int) and 1 <= st <= 15, f"stall {st}"
        m = "".join(str(b) if str(b) in wait else "-" for b in range(6))
        return f"[B{m}:R{rb}:W{wb}:{'Y' if y else '-'}:S{st:02d}]"

    def I(txt: str, wait: str = "", rb: str = "-", wb: str = "-", y: bool = False,
          st: int = 6, lbl: str | None = None, cmt: str = "") -> None:
        c = f"  // {cmt}" if cmt else ""
        pref = f"{lbl}:  " if lbl else "    "
        lines.append(f"{pref}{cc(wait, rb, wb, y, st)} {txt} ;{c}")

    def slot_group(item: int, slot: int, group: int, wait: str) -> None:
        if gmagic7:
            # Exact unsigned division by 7 * 2^gshift using IMAD.HI.U32 with ceil(2^34/7) = 0x92492493:
            #   q     = item >> gshift
            #   slot  = ((q * 0x92492493) >> 32) >> 2  (exact for all item < 2^32)
            #   group = item - slot * GROUPS
            I(f"SHF.R.U32.HI R{slot}, RZ, {gshift:#x}, R{item}", wait=wait, st=6)
            I(f"IMAD.HI.U32 R{slot}, R{slot}, {GMAGIC7_CONST:#x}, RZ", st=6)
            I(f"SHF.R.U32.HI R{slot}, RZ, 0x2, R{slot}", st=6)
            I(f"IMAD R{group}, R{slot}, {(-groups) & 0xffffffff:#x}, R{item}", st=6)
        elif gmagic3:
            I(f"SHF.R.U32.HI R{slot}, RZ, {gshift:#x}, R{item}", wait=wait, st=6)
            I(f"IMAD R{slot}, R{slot}, 0xaaab, RZ", st=6)
            I(f"SHF.R.U32.HI R{slot}, RZ, 0x11, R{slot}", st=6)
            I(f"IMAD R{group}, R{slot}, {(-groups) & 0xffffffff:#x}, R{item}", st=6)
        else:
            I(f"SHF.R.U32.HI R{slot}, RZ, {gshift:#x}, R{item}", wait=wait, st=6)
            I(f"LOP3.LUT R{group}, R{item}, {groups - 1:#x}, RZ, 0xc0, !PT", st=6)

    lat_to_alu = {"shf": 4, "int": 6, "int8": u64lat, "hadd": 6, "hmma": 16, "mem": 0}
    lat_to_hmma = {"shf": 7, "int": 7, "int8": u64lat, "hadd": 7, "hmma": 6, "mem": 0}

    def it(txt: str, dsts=(), srcs=(), kind="int", wait="", rb="-", wb="-", y=False, minst=1, cmt=""):
        return (txt, tuple(dsts), tuple(srcs), kind, wait, rb, wb, y, minst, cmt)

    def emit_block(items) -> int:
        items = [list(x) for x in items]
        for _ in range(64):
            cyc, w, hsrc, changed = 0, {}, {}, False
            for i, x in enumerate(items):
                lat = lat_to_hmma if x[3] == "hmma" else lat_to_alu
                need = 0
                for r in x[2]:
                    if r in w:
                        ww, kk = w[r]
                        need = max(need, ww + lat[kk])
                if x[3] not in ("mem", "hmma"):
                    for r in x[1]:
                        if r in hsrc:
                            need = max(need, hsrc[r] + 8)
                if need > cyc:
                    assert i > 0, f"need>cyc at first item: {x[0]}"
                    items[i - 1][8] += need - cyc
                    assert items[i - 1][8] <= 15, f"stall>15 before {x[0]} (st={items[i - 1][8]})"
                    cyc = need
                    changed = True
                for r in x[1]:
                    w[r] = (cyc, x[3])
                if x[3] == "hmma":
                    for r in x[2]:
                        hsrc[r] = cyc
                cyc += x[8]
            if not changed:
                for txt, dsts, srcs, kind, wait, rb, wb, y, st, cmt in items:
                    I(txt, wait=wait, rb=rb, wb=wb, y=y, st=st, cmt=cmt)
                return cyc
        raise AssertionError("auto-stalls did not converge")

    # ---- MMA role (warps 0..7): 32x32 tile ----
    MMA_A0, MMA_A1 = 12, 16
    MMA_B0, MMA_B1 = 20, 56
    MMA_ACC0 = 24

    def mma_acc(s_loc: int, t_loc: int, f: int) -> int:
        return MMA_ACC0 + (s_loc * 4 + t_loc * 2 + f) * 4

    def emit_mma_round_32x32(slot: int) -> None:
        seq = []
        a_slot = slot * a_slot_stride
        b_slot = slot * b_slot_stride
        seq.append(it(f"LDS.128 R{MMA_A0}, [R4+{a_slot:#x}]", kind="mem", wb="0", minst=2))
        seq.append(it(f"LDS.128 R{MMA_B0}, [R5+{b_slot:#x}]", kind="mem", wb="2", minst=2))
        seq.append(it(f"LDS.128 R{MMA_A1}, [R4+{a_slot + 512:#x}]", kind="mem", wb="1", minst=2))
        seq.append(it(f"LDS.128 R{MMA_B1}, [R5+{b_slot + 512:#x}]", kind="mem", wb="3", minst=2))
        for k in range(ks):
            c00_1, c00_0 = mma_acc(0, 0, 1), mma_acc(0, 0, 0)
            c10_1, c10_0 = mma_acc(1, 0, 1), mma_acc(1, 0, 0)
            c01_1, c01_0 = mma_acc(0, 1, 1), mma_acc(0, 1, 0)
            c11_1, c11_0 = mma_acc(1, 1, 1), mma_acc(1, 1, 0)
            seq.append(it(f"HMMA.16816.F32 R{c00_1}, R{MMA_A0}, R{MMA_B0 + 2}, R{c00_1}",
                          dsts=tuple(range(c00_1, c00_1 + 4)), srcs=tuple(range(c00_1, c00_1 + 4)),
                          kind="hmma", wait="02", y=y_hmma, minst=hsi))
            seq.append(it(f"HMMA.16816.F32 R{c00_0}, R{MMA_A0}, R{MMA_B0}, R{c00_0}",
                          dsts=tuple(range(c00_0, c00_0 + 4)), srcs=tuple(range(c00_0, c00_0 + 4)),
                          kind="hmma", y=y_hmma, minst=hsi))
            seq.append(it(f"HMMA.16816.F32 R{c10_1}, R{MMA_A1}, R{MMA_B0 + 2}, R{c10_1}",
                          dsts=tuple(range(c10_1, c10_1 + 4)), srcs=tuple(range(c10_1, c10_1 + 4)),
                          kind="hmma", wait="1", y=y_hmma, minst=hsi))
            seq.append(it(f"HMMA.16816.F32 R{c10_0}, R{MMA_A1}, R{MMA_B0}, R{c10_0}",
                          dsts=tuple(range(c10_0, c10_0 + 4)), srcs=tuple(range(c10_0, c10_0 + 4)),
                          kind="hmma", y=y_hmma, minst=hsi))
            if k < ks - 1:
                seq.append(it(f"LDS.128 R{MMA_B0}, [R5+{b_slot + (k + 1) * B_K_STRIDE:#x}]",
                              kind="mem", wb="2", minst=2))
            seq.append(it(f"HMMA.16816.F32 R{c01_1}, R{MMA_A0}, R{MMA_B1 + 2}, R{c01_1}",
                          dsts=tuple(range(c01_1, c01_1 + 4)), srcs=tuple(range(c01_1, c01_1 + 4)),
                          kind="hmma", wait="3", y=y_hmma, minst=hsi))
            seq.append(it(f"HMMA.16816.F32 R{c01_0}, R{MMA_A0}, R{MMA_B1}, R{c01_0}",
                          dsts=tuple(range(c01_0, c01_0 + 4)), srcs=tuple(range(c01_0, c01_0 + 4)),
                          kind="hmma", y=y_hmma, minst=hsi))
            if k < ks - 1:
                seq.append(it(f"LDS.128 R{MMA_A0}, [R4+{a_slot + (k + 1) * A_K_STRIDE:#x}]",
                              kind="mem", wb="0", minst=2))
            seq.append(it(f"HMMA.16816.F32 R{c11_1}, R{MMA_A1}, R{MMA_B1 + 2}, R{c11_1}",
                          dsts=tuple(range(c11_1, c11_1 + 4)), srcs=tuple(range(c11_1, c11_1 + 4)),
                          kind="hmma", y=y_hmma, minst=hsi))
            last_hmma = k == ks - 1
            seq.append(it(f"HMMA.16816.F32 R{c11_0}, R{MMA_A1}, R{MMA_B1}, R{c11_0}",
                          dsts=tuple(range(c11_0, c11_0 + 4)), srcs=tuple(range(c11_0, c11_0 + 4)),
                          kind="hmma", y=(y_hmma and not last_hmma), minst=(14 if last_hmma else hsi)))
            if k < ks - 1:
                seq.append(it(f"LDS.128 R{MMA_A1}, [R4+{a_slot + (k + 1) * A_K_STRIDE + 512:#x}]",
                              kind="mem", wb="1", minst=2))
                seq.append(it(f"LDS.128 R{MMA_B1}, [R5+{b_slot + (k + 1) * B_K_STRIDE + 512:#x}]",
                              kind="mem", wb="3", minst=2))
        emit_block(seq)

    # ---- DECODE + A-LOAD role (warps 8..15) ----
    DEC_BANKS = ((27, 1, 2, 3)[:ks], (44, 45, 46, 47)[:ks])
    DEC_BANK_BAR = ("2", "3")
    DEC_A = (11, 25)
    DEC_SHFL_BAR = ("4", "5")
    DEC_F1, DEC_F2 = 8, 9
    DEC_W = (16, 17, 18, 19)
    DEC_V = (5, 7, 30, 31)
    DEC_HD = (20, 36)
    DEC_GB = 12
    DEC_ABASE = 14
    DEC_ADVA = 26
    DEC_ADVB = 34
    DEC_ASM = 40
    DEC_SH = 24
    DEC_S2, DEC_S2P = 28, 29
    DEC_ONES, DEC_BIAS, DEC_KINV, DEC_KBIAS = 6, 33, 32, 35

    def emit_ldg_bank(bank_idx: int, advance_gb: bool = False, pred: str = ""):
        seq = []
        regs = DEC_BANKS[bank_idx]
        wb = DEC_BANK_BAR[bank_idx]
        p = f"{pred} " if pred else ""
        if advance_gb:
            seq.append(it(f"{p}IMAD.WIDE.U32 R{DEC_GB}, R{DEC_ADVB}, 0x1, R{DEC_GB}",
                          dsts=(DEC_GB, DEC_GB + 1), srcs=(DEC_GB, DEC_GB + 1, DEC_ADVB), minst=6))
        ldg_op = f"LDG.E.{ldg_mod}" if ldg_mod else "LDG.E"
        for k in range(ks):
            off = k * slice_bytes
            assert off < (1 << 23)
            seq.append(it(f"{p}{ldg_op} R{regs[k]}, desc[UR4][R{DEC_GB}.64+{off:#x}]",
                          kind="mem", wb=wb, minst=1))
        return seq

    def emit_decode_aload_round(slot: int, cur_bank: int, prefetch_next: bool, prefetch_pred: str = "") -> None:
        seq = []
        b_slot = slot * b_slot_stride
        a_slot = slot * a_slot_stride
        regs = DEC_BANKS[cur_bank]
        b_wait = DEC_BANK_BAR[cur_bank]
        ldgs_op = "LDGSTS.E.BYPASS.LTC128B.128" if aload_ltc else "LDGSTS.E.BYPASS.128"

        seq.append(it(f"SHFL.IDX PT, R{DEC_A[0]}, R{regs[0]}, R{DEC_SH}, 0x1f",
                      kind="mem", wait=b_wait, wb=DEC_SHFL_BAR[0], minst=2))

        if sym_aload:
            n_aload = ks // 2
            for j in range(n_aload):
                seq.append(it(f"{ldgs_op} [R{DEC_ASM}+{a_slot + j * A_K_STRIDE:#x}], "
                              f"desc[UR4][R{DEC_ABASE}.64+{j * 512:#x}]",
                              kind="mem", wb="0", minst=1))
        else:
            for k in range(ks):
                seq.append(it(f"@P1 {ldgs_op} [R{DEC_ASM}+{a_slot + k * A_K_STRIDE:#x}], "
                              f"desc[UR4][R{DEC_ABASE}.64+{k * 512:#x}]",
                              kind="mem", wb="0", minst=1))

        if prefetch_next:
            seq += emit_ldg_bank(1 - cur_bank, advance_gb=True, pred=prefetch_pred)

        for k in range(ks):
            b = regs[k]
            a_reg = DEC_A[k & 1]
            s_bar = DEC_SHFL_BAR[k & 1]
            hd = DEC_HD[k & 1]
            w0, w1, w2, w3 = DEC_W
            v0, v1, v2, v3 = DEC_V
            pr_wait = "1" if k >= 2 else ""

            if bits == 3:
                seq.append(it(f"SHF.R.U64 R{DEC_F1}, R{b}, R{DEC_S2}, R{a_reg}", dsts=(DEC_F1,),
                              srcs=(b, DEC_S2), kind="int8", wait=s_bar))
                seq.append(it(f"SHF.R.U64 R{DEC_F2}, R{b}, R{DEC_S2P}, R{a_reg}", dsts=(DEC_F2,),
                              srcs=(b, DEC_S2P), kind="int8"))
                if k + 1 < ks:
                    seq.append(it(f"SHFL.IDX PT, R{DEC_A[(k + 1) & 1]}, R{regs[k + 1]}, R{DEC_SH}, 0x1f",
                                  kind="mem", wb=DEC_SHFL_BAR[(k + 1) & 1], minst=2))
                ew0 = [
                    it(f"SGXT.U32 R{w0}, R{DEC_F1}, 0x10", dsts=(w0,), srcs=(DEC_F1,)),
                    it(f"SHF.R.U32.HI R{w1}, RZ, 0x3, R{DEC_F1}", dsts=(w1,), srcs=(DEC_F1,), kind="shf"),
                    it(f"SHF.R.U32.HI R{w2}, RZ, 0x6, R{DEC_F1}", dsts=(w2,), srcs=(DEC_F1,), kind="shf"),
                    it(f"SHF.R.U32.HI R{w3}, RZ, 0x9, R{DEC_F1}", dsts=(w3,), srcs=(DEC_F1,), kind="shf"),
                    it(f"SGXT.U32 R{w1}, R{w1}, 0x10", dsts=(w1,), srcs=(w1,)),
                    it(f"SGXT.U32 R{w2}, R{w2}, 0x10", dsts=(w2,), srcs=(w2,)),
                    it(f"SGXT.U32 R{w3}, R{w3}, 0x10", dsts=(w3,), srcs=(w3,)),
                ]
                ew1 = [
                    it(f"SGXT.U32 R{v0}, R{DEC_F2}, 0x10", dsts=(v0,), srcs=(DEC_F2,)),
                    it(f"SHF.R.U32.HI R{v1}, RZ, 0x3, R{DEC_F2}", dsts=(v1,), srcs=(DEC_F2,), kind="shf"),
                    it(f"SHF.R.U32.HI R{v2}, RZ, 0x6, R{DEC_F2}", dsts=(v2,), srcs=(DEC_F2,), kind="shf"),
                    it(f"SHF.R.U32.HI R{v3}, RZ, 0x9, R{DEC_F2}", dsts=(v3,), srcs=(DEC_F2,), kind="shf"),
                    it(f"SGXT.U32 R{v1}, R{v1}, 0x10", dsts=(v1,), srcs=(v1,)),
                    it(f"SGXT.U32 R{v2}, R{v2}, 0x10", dsts=(v2,), srcs=(v2,)),
                    it(f"SGXT.U32 R{v3}, R{v3}, 0x10", dsts=(v3,), srcs=(v3,)),
                ]
                im0 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_W]
                id0 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}",
                          dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_W]
                im1 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_V]
                id1 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}",
                          dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_V]
                pr0 = [it(f"PRMT R{hd+3}, R{w1}, 0x5410, R{w0}", dsts=(hd+3,), srcs=(w1, w0), wait=pr_wait),
                       it(f"PRMT R{hd+2}, R{w3}, 0x5410, R{w2}", dsts=(hd+2,), srcs=(w3, w2))]
                hf0 = [it(f"HFMA2 R{hd+3}, R{hd+3}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+3,), srcs=(hd+3, DEC_KINV, DEC_KBIAS), kind="hadd"),
                       it(f"HFMA2 R{hd+2}, R{hd+2}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+2,), srcs=(hd+2, DEC_KINV, DEC_KBIAS), kind="hadd")]
                pr1 = [it(f"PRMT R{hd+1}, R{v1}, 0x5410, R{v0}", dsts=(hd+1,), srcs=(v1, v0)),
                       it(f"PRMT R{hd}, R{v3}, 0x5410, R{v2}", dsts=(hd,), srcs=(v3, v2))]
                hf1 = [it(f"HFMA2 R{hd+1}, R{hd+1}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+1,), srcs=(hd+1, DEC_KINV, DEC_KBIAS), kind="hadd"),
                       it(f"HFMA2 R{hd}, R{hd}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd,), srcs=(hd, DEC_KINV, DEC_KBIAS), kind="hadd")]
                seq += [
                    ew0[0], ew0[1], ew0[2], ew0[3],
                    ew0[4], im0[0],
                    ew0[5], im0[1],
                    ew0[6], im0[2],
                    ew1[0], im0[3],
                    ew1[1], id0[0],
                    ew1[2], id0[1],
                    ew1[3], id0[2],
                    ew1[4], id0[3],
                    pr0[0], im1[0],
                    pr0[1], im1[1],
                    ew1[5], hf0[0],
                    ew1[6], hf0[1],
                    im1[2], im1[3],
                    id1[0], id1[1], id1[2], id1[3],
                    pr1[0], pr1[1],
                    hf1[0], hf1[1],
                ]
            else:
                V4 = (DEC_F1, v1, v2, v3)
                seq += [
                    it(f"SGXT.U32 R{w0}, R{b}, 0x10", dsts=(w0,), srcs=(b,)),
                    it(f"SHF.R.U32.HI R{w1}, RZ, 0x4, R{b}", dsts=(w1,), srcs=(b,), kind="shf"),
                    it(f"SHF.R.U32.HI R{w2}, RZ, 0x8, R{b}", dsts=(w2,), srcs=(b,), kind="shf"),
                    it(f"SHF.R.U32.HI R{w3}, RZ, 0xc, R{b}", dsts=(w3,), srcs=(b,), kind="shf"),
                    it(f"SHF.R.U32.HI R{DEC_F1}, RZ, 0x10, R{b}", dsts=(DEC_F1,), srcs=(b,), kind="shf"),
                    it(f"SHF.R.U64 R{DEC_F2}, R{b}, R{DEC_S2P}, R{a_reg}", dsts=(DEC_F2,),
                       srcs=(b, DEC_S2P), kind="int8", wait=s_bar),
                ]
                if k + 1 < ks:
                    seq.append(it(f"SHFL.IDX PT, R{DEC_A[(k + 1) & 1]}, R{regs[k + 1]}, R{DEC_SH}, 0x1f",
                                  kind="mem", wb=DEC_SHFL_BAR[(k + 1) & 1], minst=2))
                e0 = [it(f"SGXT.U32 R{w1}, R{w1}, 0x10", dsts=(w1,), srcs=(w1,)),
                      it(f"SGXT.U32 R{w2}, R{w2}, 0x10", dsts=(w2,), srcs=(w2,)),
                      it(f"SGXT.U32 R{w3}, R{w3}, 0x10", dsts=(w3,), srcs=(w3,))]
                e1 = [it(f"SGXT.U32 R{v1}, R{DEC_F2}, 0x10", dsts=(v1,), srcs=(DEC_F2,)),
                      it(f"SHF.R.U32.HI R{v2}, RZ, 0x4, R{DEC_F2}", dsts=(v2,), srcs=(DEC_F2,), kind="shf"),
                      it(f"SHF.R.U32.HI R{v3}, RZ, 0x8, R{DEC_F2}", dsts=(v3,), srcs=(DEC_F2,), kind="shf"),
                      it(f"SGXT.U32 R{v2}, R{v2}, 0x10", dsts=(v2,), srcs=(v2,)),
                      it(f"SGXT.U32 R{v3}, R{v3}, 0x10", dsts=(v3,), srcs=(v3,))]
                im0 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in DEC_W]
                id0 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}",
                          dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in DEC_W]
                im1 = [it(f"IMAD R{r}, R{r}, {MUL1:#x}, RZ", dsts=(r,), srcs=(r,)) for r in V4]
                id1 = [it(f"IDP.4A.U8.U8 R{r}, R{r}, R{DEC_ONES}, R{DEC_BIAS}",
                          dsts=(r,), srcs=(r, DEC_ONES, DEC_BIAS)) for r in V4]
                pr0 = [it(f"PRMT R{hd+3}, R{w1}, 0x5410, R{w0}", dsts=(hd+3,), srcs=(w1, w0), wait=pr_wait),
                       it(f"PRMT R{hd+2}, R{w3}, 0x5410, R{w2}", dsts=(hd+2,), srcs=(w3, w2))]
                hf0 = [it(f"HFMA2 R{hd+3}, R{hd+3}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+3,), srcs=(hd+3, DEC_KINV, DEC_KBIAS), kind="hadd"),
                       it(f"HFMA2 R{hd+2}, R{hd+2}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+2,), srcs=(hd+2, DEC_KINV, DEC_KBIAS), kind="hadd")]
                pr1 = [it(f"PRMT R{hd+1}, R{v1}, 0x5410, R{DEC_F1}", dsts=(hd+1,), srcs=(v1, DEC_F1)),
                       it(f"PRMT R{hd}, R{v3}, 0x5410, R{v2}", dsts=(hd,), srcs=(v3, v2))]
                hf1 = [it(f"HFMA2 R{hd+1}, R{hd+1}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd+1,), srcs=(hd+1, DEC_KINV, DEC_KBIAS), kind="hadd"),
                       it(f"HFMA2 R{hd}, R{hd}, R{DEC_KINV}, R{DEC_KBIAS}",
                          dsts=(hd,), srcs=(hd, DEC_KINV, DEC_KBIAS), kind="hadd")]
                seq += [
                    e0[0], im0[0],
                    e0[1], im1[0],
                    e0[2], im0[1],
                    e1[0], im0[2],
                    e1[1], im0[3],
                    e1[2], id0[0],
                    e1[3], id0[1],
                    e1[4], id0[2],
                    pr0[0], id0[3],
                    im1[1],
                    pr0[1], hf0[0],
                    im1[2], hf0[1],
                    im1[3],
                    id1[0], id1[1], id1[2], id1[3],
                    pr1[0], pr1[1],
                    hf1[0], hf1[1],
                ]

            seq.append(it(f"STS.128 [R4+{b_slot + k * B_K_STRIDE:#x}], R{hd}",
                          srcs=(hd, hd + 1, hd + 2, hd + 3), kind="mem", rb="1", minst=2))

        apred = "" if sym_aload else "@P1 "
        if imad_early:
            seq.append(it(f"{apred}IMAD.WIDE.U32 R{DEC_ABASE}, R{DEC_ADVA}, 0x1, R{DEC_ABASE}",
                          dsts=(DEC_ABASE, DEC_ABASE + 1), srcs=(DEC_ABASE, DEC_ABASE + 1, DEC_ADVA), minst=2))
            seq.append(it("MOV R0, RZ", dsts=(0,), wait="0", minst=2))
        else:
            seq.append(it("MOV R0, RZ", dsts=(0,), wait="01", minst=2))
            seq.append(it(f"{apred}IMAD.WIDE.U32 R{DEC_ABASE}, R{DEC_ADVA}, 0x1, R{DEC_ABASE}",
                          dsts=(DEC_ABASE, DEC_ABASE + 1), srcs=(DEC_ABASE, DEC_ABASE + 1, DEC_ADVA), minst=6))
        emit_block(seq)

    # ================= EMISSION =================
    E(f"// {entry} — x4c-ws8-v3-k31 (K={bits}, dir={direction}, K={kdim}, N={ndim}, GROUPS={groups}, "
      f"layout={layout}, ldg={ldg_mod or 'plain'}, KS={ks}, vec_epi={int(vec_epi)}, sym_aload={int(sym_aload)})")
    E(f".entry {entry}")
    E("    .reg R0-R59")
    E("    .regcount 64")
    E("    .bar B0-B0")
    E("    .param u64 d_tr")
    E("    .param u64 d_a")
    E("    .param u64 d_c")
    E(f"    .shared .align 16 smem[{smem}]")
    E()

    I("LDCU.64 UR4, c[0x0][0x358]", wb="4", st=2)
    I("S2R R7, SR_TID.X", wb="5", st=2)
    I("S2R R0, SR_CTAID.X", wb="0", st=2)
    I("SHF.R.U32.HI R5, RZ, 0x5, R7", wait="5", st=6)
    I("LOP3.LUT R7, R7, 0x1f, RZ, 0xc0, !PT", st=6)
    slot_group(0, 3, 9, wait="0")
    I("ISETP.LT.AND P0, PT, R5, 0x8, PT", st=6)
    if not sym_aload:
        I("ISETP.LT.AND P1, PT, R5, 0xc, PT", st=6)
    I(f"MOV R10, {pairs:#x}", st=6)
    I("LOP3.LUT R2, R5, 0x3, RZ, 0xc0, !PT", st=14)
    I("@P0 BRA L_INIT_MMA", st=6)

    # ---- Role DECODE (+ A-LOAD) init ----
    I("IADD3 R1, PT, PT, R5, -0x8, RZ", st=6)
    I("LDC.64 R12, c[0x0][0x380]", wb="1", st=8)
    I("LDC.64 R14, c[0x0][0x388]", wb="3", st=2)
    I("SHF.L.U32 R0, R3, 0x3, RZ", st=6)
    I("IMAD.WIDE.U32 R12, R0, 0x1, R12", wait="1", st=6)
    I("LDG.E.64 R12, desc[UR4][R12.64]", wait="4", wb="2", st=2)
    I(f"IMAD R0, R3, {a_slot_b:#x}, RZ", st=6)
    I(f"IMAD R0, R2, {a_slab_b:#x}, R0", st=6)
    I("IMAD R0, R7, 0x10, R0", st=6)
    if sym_aload:
        I("SHF.R.U32.HI R8, RZ, 0x2, R1", st=6)
        I(f"IMAD R0, R8, {(ks // 2) * 512:#x}, R0", st=6)
    I("IMAD.WIDE.U32 R14, R0, 0x1, R14", wait="3", st=6)
    I(f"IMAD R{DEC_ASM}, R2, 0x200, RZ", st=6)
    I(f"IMAD R{DEC_ASM}, R7, 0x10, R{DEC_ASM}", st=6)
    if sym_aload:
        I(f"IMAD R{DEC_ASM}, R8, {(ks // 2) * A_K_STRIDE:#x}, R{DEC_ASM}", st=6)
    I(f"IADD3 R{DEC_ASM}, PT, PT, R{DEC_ASM}, {a_off:#x}, RZ", st=6)
    I(f"MOV R{DEC_ADVA}, {ks * 512:#x}", st=2)
    if bits == 3:
        I("IMAD R0, R7, 0x18, RZ", st=6)
        I("IADD3 R0, PT, PT, R0, 0x318, RZ", st=6)
        I("IADD3 R11, PT, PT, R0, -0x1, RZ", st=6)
        I("SHF.R.U32.HI R11, RZ, 0x5, R11", st=6)
        I("IADD3 R8, PT, PT, R11, -0x18, RZ", st=6)
        I(f"IMAD R{DEC_S2}, R0, -0x1, RZ", st=6)
        I(f"LOP3.LUT R{DEC_S2}, R{DEC_S2}, 0x1f, RZ, 0xc0, !PT", st=6)
        I(f"IADD3 R{DEC_S2P}, PT, PT, R{DEC_S2}, 0xc, RZ", st=6)
        I("LOP3.LUT R0, R7, 0x3, RZ, 0xc0, !PT", st=6)
        I("IADD3 R0, PT, PT, R0, 0x1, RZ", st=6)
        I("SHF.R.U32.HI R0, RZ, 0x2, R0", st=6)
        I(f"IADD3 R{DEC_SH}, PT, PT, R7, 0x1f, RZ", st=6)
        I(f"IMAD R{DEC_SH}, R0, -0x1, R{DEC_SH}", st=6)
        I(f"LOP3.LUT R{DEC_SH}, R{DEC_SH}, 0x1f, RZ, 0xc0, !PT", st=6)
        I("IMAD R0, R9, 0x8, R1", st=6)
        I(f"IMAD R0, R0, {nt_stride:#x}, R8", st=6)
    else:
        I(f"IADD3 R{DEC_SH}, PT, PT, R7, 0x1f, RZ", st=6)
        I(f"LOP3.LUT R{DEC_SH}, R{DEC_SH}, 0x1f, RZ, 0xc0, !PT", st=6)
        I(f"MOV R{DEC_S2P}, {FSH:#x}", st=2)
        I("IMAD R0, R9, 0x8, R1", st=6)
        I(f"IMAD R0, R0, {nt_stride:#x}, R7", st=6)
    I("SHF.L.U32 R0, R0, 0x2, RZ", st=6)
    I(f"IMAD.WIDE.U32 R{DEC_GB}, R0, 0x1, R{DEC_GB}", wait="2", st=6)
    I("IMAD R4, R1, 0x200, RZ", st=6)
    I("IMAD R4, R7, 0x10, R4", st=6)
    I(f"MOV R{DEC_ADVB}, {round_b_step:#x}", st=2)
    I(f"MOV R{DEC_ONES}, 0x01010101", st=2)
    I(f"MOV R{DEC_BIAS}, 0x6400", st=2)
    I(f"MOV R{DEC_KINV}, 0x1eee1eee", st=2)
    I(f"MOV R{DEC_KBIAS}, 0xc931c931", st=2)
    emit_block(emit_ldg_bank(0, advance_gb=False))
    emit_decode_aload_round(slot=0, cur_bank=0, prefetch_next=True)
    I("BRA L_PRIME_BAR", st=6)

    # ---- Role MMA init (warps 0..7): 32x32 ----
    I("SHF.R.U32.HI R1, RZ, 0x2, R5", st=6, lbl="L_INIT_MMA")
    I("IMAD R4, R1, 0x400, RZ", st=6)
    I("IMAD R4, R7, 0x10, R4", st=6)
    I(f"IADD3 R4, PT, PT, R4, {a_off:#x}, RZ", st=6)
    I("IMAD R5, R2, 0x400, RZ", st=6)
    I("IMAD R5, R7, 0x10, R5", st=6)
    for r in range(MMA_ACC0, MMA_ACC0 + 32):
        I(f"MOV R{r}, RZ", st=1)
    I("MOV R0, RZ", wait="4", st=2)

    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_PRIME_BAR")

    I("ISETP.GT.AND P4, PT, R10, 0x1, PT", st=14, lbl="L_LOOP_TOP")
    I("@P0 BRA L_EVEN_MMA", st=6)
    emit_decode_aload_round(slot=1, cur_bank=1, prefetch_next=True, prefetch_pred="@P4")
    I("BRA L_BAR_EVEN", st=6)

    I("NOP", st=1, lbl="L_EVEN_MMA")
    emit_mma_round_32x32(slot=0)

    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_BAR_EVEN")
    I("IADD3 R10, PT, PT, R10, -0x1, RZ", st=6)
    I("ISETP.GT.AND P3, PT, R10, RZ, PT", st=14)
    I("@P0 BRA L_ODD_MMA", st=6)
    I("@!P3 BRA L_BAR_ODD", st=6)
    emit_decode_aload_round(slot=0, cur_bank=0, prefetch_next=True)
    I("BRA L_BAR_ODD", st=6)

    I("NOP", st=1, lbl="L_ODD_MMA")
    emit_mma_round_32x32(slot=1)

    I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_BAR_ODD")
    I("@P3 BRA L_LOOP_TOP", st=6)

    # ================= EPILOGUE =================
    I("@!P0 BRA L_FOLD_BAR", st=6)
    I("S2R R20, SR_TID.X", wb="1", st=2)
    I("SHF.R.U32.HI R22, RZ, 0x5, R20", wait="1", st=6)
    I("LOP3.LUT R23, R20, 0x1f, RZ, 0xc0, !PT", st=6)
    I("LOP3.LUT R0, R22, 0x3, RZ, 0xc0, !PT", st=6)
    I("SHF.R.U32.HI R1, RZ, 0x2, R22", st=6)
    I("SHF.R.U32.HI R2, RZ, 0x2, R23", st=6)
    I("LOP3.LUT R3, R23, 0x3, RZ, 0xc0, !PT", st=6)

    if vec_epi:
        I(f"IMAD R6, R1, {32 * COLS * 2:#x}, RZ", st=6)
        I(f"IMAD R6, R2, {COLS * 2:#x}, R6", st=6)
        I("IMAD R6, R0, 0x40, R6", st=6)
        I("IMAD R6, R3, 0x4, R6", st=6)
        f2_seq = []
        for s_loc in range(2):
            for t_loc in range(2):
                for f in range(2):
                    a = mma_acc(s_loc, t_loc, f)
                    f2_seq.append(it(f"F2FP.F16.F32.PACK_AB R{a}, R{a+1}, R{a}",
                                     dsts=(a,), srcs=(a+1, a), kind="int"))
                    f2_seq.append(it(f"F2FP.F16.F32.PACK_AB R{a+2}, R{a+3}, R{a+2}",
                                     dsts=(a+2,), srcs=(a+3, a+2), kind="int"))
        for s_loc in range(2):
            s_off = s_loc * 16 * COLS * 2
            for t_loc in range(2):
                for f in range(2):
                    a = mma_acc(s_loc, t_loc, f)
                    f2_seq.append(it(f"STS [R6+{s_off + (t_loc * 16 + f * 8) * 2:#x}], R{a}",
                                     srcs=(a,), kind="mem", rb="3", minst=2))
                    f2_seq.append(it(f"STS [R6+{s_off + 8 * COLS * 2 + (t_loc * 16 + f * 8) * 2:#x}], R{a+2}",
                                     srcs=(a+2,), kind="mem", rb="3", minst=2))
        emit_block(f2_seq)
        I("MOV R0, RZ", wait="3", st=2)

        I("BAR.SYNC.DEFER_BLOCKING 0x0", y=True, st=6, lbl="L_FOLD_BAR")

        I("S2R R20, SR_TID.X", wb="1", st=2)
        I("S2R R21, SR_CTAID.X", wb="2", st=2)
        I("LDC.64 R16, c[0x0][0x390]", wb="5", st=2)
        I("SHF.L.U32 R23, R20, 0x4, RZ", wait="1", st=6)
        I("SHF.R.U32.HI R22, RZ, 0x4, R20", st=6)
        I("LOP3.LUT R15, R20, 0xf, RZ, 0xc0, !PT", st=6)
        I("LDS.128 R24, [R23]", wb="0", st=2)
        I("LDS.128 R28, [R23+0x2000]", wb="1", st=2)
        slot_group(21, 18, 19, wait="2")
        I(f"IMAD R0, R18, {M_OUT * ndim * 2:#x}, RZ", st=6)
        I(f"IMAD R0, R22, {ndim * 2:#x}, R0", st=6)
        I(f"IMAD R0, R19, {COLS * 2:#x}, R0", st=6)
        I("IMAD R0, R15, 0x10, R0", st=6)
        I("IMAD.WIDE.U32 R16, R0, 0x1, R16", wait="5", st=6)
        stg_op = "STG.E.EF.128" if stg_ef else "STG.E.128"
        I(f"{stg_op} desc[UR4][R16.64], R24", wait="0", rb="3", st=4)
        I(f"{stg_op} desc[UR4][R16.64+{32 * ndim * 2:#x}], R28", wait="1", rb="3", st=4)
        I("MOV R0, RZ", wait="3", st=2)
    else:
        raise NotImplementedError("VEC_EPI=1 is required for K3.1 production cubins")

    I("EXIT", st=5)
    I("BRA 0x0", st=5)
    E(".endentry")

    instr = [s.strip() for s in lines if s.strip() and not s.strip().startswith(("//", "."))]
    for s in instr:
        m = re.match(r"(?:\w+:\s+)?\[[^]]*\]\s+(?:@!?P\d\s+)?(\w[\w.]*)\s+(?:PT,\s*)?R(\d+)", s)
        if m and m.group(1) not in (
            "EXIT", "BRA", "BAR.SYNC.DEFER_BLOCKING",
            "STS", "STS.64", "STS.128", "STG.E.U16", "STG.E.128", "STG.E.EF.128",
            "LDGSTS.E.BYPASS.128", "LDGSTS.E.BYPASS.LTC128B.128",
        ):
            assert int(m.group(2)) < 60, f"write to R>=60: {s}"

    meta = {
        "entry": entry,
        "bits": bits,
        "dir": direction,
        "kdim": kdim,
        "ndim": ndim,
        "groups": groups,
        "magic": "GMAGIC7(0x92492493)" if gmagic7 else ("GMAGIC3(0xaaab)" if gmagic3 else "pow2"),
        "layout": layout,
        "ldg_mod": ldg_mod or "plain",
        "nt_stride": nt_stride,
        "slice_bytes": slice_bytes,
        "rounds": rounds,
        "smem_bytes": smem,
        "regcount": 64,
        "instr_count": len(instr),
    }
    return "\n".join(lines) + "\n", meta


def assemble_and_verify(
    cubit_bin: Path,
    table_path: Path,
    sass_path: Path,
    cubin_path: Path,
) -> dict[str, Any]:
    """Assemble `.sass -> .cubin` with `CUBIT_VERIFY=1` and run `roundtrip-strict`."""
    env = dict(os.environ)
    env["CUBIT_VERIFY"] = "1"
    proc = subprocess.run(
        [str(cubit_bin), "asm", "--table", str(table_path), str(sass_path), "-o", str(cubin_path)],
        env=env, capture_output=True, text=True, check=False,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"cubit asm failed for {sass_path.name} (rc={proc.returncode}):\n{out}")

    m_ver = re.search(r"CUBIT_VERIFY:\s+(\d+)\s+unprotected RAW,\s+(\d+)\s+broken WAR,\s+(\d+)\s+recycle-stale", out)
    m_ten = re.search(
        r"CUBIT_VERIFY_TENSOR:\s+(\d+)\s+source register\(s\).*?,\s+(\d+)\s+branch\(es\)",
        out,
    )
    m_enc = re.search(r"Total:\s+(\d+)\s+encoded\s+\((\d+)\s+failed\)", out)
    assert m_ver and m_ten and m_enc, f"Unexpected cubit output for {sass_path.name}:\n{out}"

    raw_haz = int(m_ver.group(1))
    war_haz = int(m_ver.group(2))
    recycle_stale = int(m_ver.group(3))
    tensor_src_haz = int(m_ten.group(1))
    tensor_br_haz = int(m_ten.group(2))
    encoded = int(m_enc.group(1))
    failed = int(m_enc.group(2))

    if any((raw_haz, war_haz, tensor_src_haz, tensor_br_haz, failed)):
        raise RuntimeError(
            f"Hazard/encode failure on {sass_path.name}: "
            f"RAW={raw_haz}, WAR={war_haz}, TENSOR_SRC={tensor_src_haz}, TENSOR_BR={tensor_br_haz}, failed={failed}"
        )

    # Strict 128-bit semantic roundtrip verification
    rt = subprocess.run(
        [str(cubit_bin), "roundtrip-strict", "--table", str(table_path), str(cubin_path)],
        capture_output=True, text=True, check=False,
    )
    rt_out = (rt.stdout or "") + "\n" + (rt.stderr or "")
    if rt.returncode != 0 or "PASS" not in rt_out:
        raise RuntimeError(f"cubit roundtrip-strict failed for {cubin_path.name}:\n{rt_out}")

    sha256 = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
    return {
        "cubin_bytes": cubin_path.stat().st_size,
        "sha256": sha256,
        "encoded": encoded,
        "failed": failed,
        "hazards_raw_war_tsrc_tbr": [raw_haz, war_haz, tensor_src_haz, tensor_br_haz],
        "warp_spec_cross_role_recycle_notes": recycle_stale,
        "roundtrip_strict": "PASS",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "cubins")
    ap.add_argument("--cubit", type=Path, default=Path("/opt/cubit/target/release/cubit"))
    ap.add_argument("--table", type=Path, default=Path("/opt/cubit/tables/sm120.json.gz"))
    ap.add_argument("--layout", choices=["mmajor", "kmajor"], default="mmajor")
    ap.add_argument("--ldg-mod", default="EF", help="SM120 LDG cache hint (default: EF = L2::evict_first)")
    args = ap.parse_args()

    assert args.cubit.is_file(), f"Missing cubit binary: {args.cubit}"
    assert args.table.is_file(), f"Missing SM120 ISA table: {args.table}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"layout": args.layout, "ldg_mod": args.ldg_mod, "cubins": {}}
    sha_lines: list[str] = []

    print(f"=== Generating & CUBIT-Verifying 4 K3.1 SM120 x4c Cubins ({args.layout}, LDG={args.ldg_mod or 'plain'}) ===")
    for sp in K31_CUBIN_SPECS:
        sass_txt, meta = generate_x4c_sass(
            bits=sp["bits"],
            direction=sp["dir"],
            kdim=sp["kdim"],
            ndim=sp["ndim"],
            entry=sp["entry"],
            layout=args.layout,
            ldg_mod=args.ldg_mod,
        )
        sass_p = args.out_dir / f"{sp['name']}.sass"
        cubin_p = args.out_dir / f"{sp['name']}.cubin"
        sass_p.write_text(sass_txt)
        ver = assemble_and_verify(args.cubit, args.table, sass_p, cubin_p)
        rec = {**meta, **ver, "file": cubin_p.name}
        manifest["cubins"][sp["name"]] = rec
        sha_lines.append(f"{ver['sha256']}  {cubin_p.name}")
        h = ver["hazards_raw_war_tsrc_tbr"]
        print(
            f"  [PASS] {cubin_p.name:30s} | {ver['encoded']:3d}/{ver['encoded']:3d} | "
            f"{ver['cubin_bytes']:5d} B | reg=64 smem={meta['smem_bytes']} | "
            f"{meta['magic']:19s} | hazards={h[0]}/{h[1]}/{h[2]}/{h[3]} | roundtrip-strict=PASS"
        )

    (args.out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {args.out_dir / 'SHA256SUMS'} and {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
