#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave-5A High-Occupancy SM120 Direct SASS Cubins for NemoChonk-Nano-95B (RTX 5090 170-SM tuned):
  1. ol1_k6_m8_k3072_wk8_bb4_r3_pdl1        : TRUE 1-launch target lm_head (0 stage_in, 0 epilogue, 6x512!)
  2. fe2r48_k7_m8_k768_sk6_wk4_r2_pdl1      : 144 CTAs (0.85 single wave on 170 SMs!) for 32x TP2 GDP wo!
  3. fe2r48_k7_m8_k768_sk3_wk4_r2_pdl1      : 72 CTAs (CHUNK=4) for 32x TP2 GDP wo A/B!
  4. fe2r48_k7_m{8,16}_k3072_sk8_wk4_cr2    : 128/256 CTAs fused clamped_relu2 for 28x shared_experts.w1!
  5. fe2_k7_m{8,16}_k6144_sk8_wk4_r2_pdl1   : 192 CTAs for 4x TP2 Dense w2 (kills 10.76 us epilogue_reduce!)
  6. fe2_k7_m{8,16}_k12288_sk8_wk8_r2_pdl1  : 192 CTAs for 4x TP1 Dense w2 (kills 7.33 us epilogue_reduce!)
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cubit
cubit.select_table("sm120")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_nano_fe2_cubins as b4

FLASH_FUSED = b4.FLASH_FUSED
OUT_DIR = b4.OUT_DIR


def _retarget_sk_any(sass_text: str, m_pad: int, old_k: int, new_k: int, old_chunk: int, new_chunk: int, old_sk: int, new_sk: int) -> str:
    """Arbitrary (old_k, old_chunk, old_sk) -> (new_k, new_chunk, new_sk) on RING=2 fe2/fe2r48."""
    assert old_sk in (2, 4) and new_sk in (2, 3, 4, 6, 8)
    # 1) Truncate K-loop if chunk changed (supports new_chunk >= 2, even!)
    if new_chunk != old_chunk:
        assert old_chunk % 2 == 0 and new_chunk % 2 == 0 and 2 <= new_chunk < old_chunk
        sass_text = b4._patch_prologue_k_chunk(sass_text, m_pad, old_k, new_k, old_chunk, new_chunk)
        lines = sass_text.splitlines()
        hmma_idx = [i for i, l in enumerate(lines) if "HMMA." in l]
        h_per_chunk = len(hmma_idx) // old_chunk
        if new_chunk == 2:
            # Keep prologue up to BEFORE first chunk's HMMA? No: prologue already prefetched chunks 0 & 1!
            # And tail_start (after chunk old_chunk-3's last HMMA) contains chunks (old_chunk-2, old_chunk-1)!
            # Look at what happens right before chunk 0's first HMMA vs right after chunk (old_chunk-3)'s last HMMA:
            # In RING=2, chunk 0 consumes slot 0 (prefetched in prologue) and chunk 1 consumes slot 1 (prefetched in prologue).
            # In prologue, A-loads for chunk 0 are issued BEFORE chunk 0's first HMMA, and chunk 0 issues A-load for chunk 1!
            # So we keep prologue up to chunk 0's first LDS of W0 (or simpler: strip the weight prefetches of chunks 0 & 1)!
            # Check exact chunk 0 start = first line after prologue A-load of chunk 0:
            # Actually: chunk 0 and chunk 1 ONLY differ from chunks (old_chunk-2, old_chunk-1) by NOT issuing weight prefetches!
            # So keep lines[:hmma_idx[2*h_per_chunk - 1] + 1] AND remove any weight LDGSTS.E.BYPASS.128 inside chunks 0..1
            # (after prologue's 2 initial LDGSTS.E.BYPASS.128!) + append lines[bar0:]!
            bar0 = next(i for i, l in enumerate(lines) if "BAR.SYNC" in l)
            # Keep lines[:hmma_idx[2*h_per_chunk - 1] + 1] but strip any LDGSTS.E.BYPASS.128 AFTER line 60
            # AND strip any A-load for chunk 2 (offset >= 2*step)!
            step = 64 if m_pad == 16 else 32
            a_re = re.compile(r"LDGSTS\.E(?:\.64)? \[R14[^\]]*\], desc\[UR4\]\[R\d+\.64(?:\+0x([0-9a-fA-F]+))?\]")
            kept = []
            for idx in range(hmma_idx[2 * h_per_chunk - 1] + 1):
                ln = lines[idx]
                if idx > 60 and "LDGSTS.E.BYPASS.128" in ln:
                    continue
                m = a_re.search(ln)
                if m and m.group(1) and int(m.group(1), 16) >= 2 * step:
                    continue
                kept.append(ln)
            sass_text = "\n".join(kept + lines[bar0:]) + "\n"
        else:
            cut_keep_end = hmma_idx[(new_chunk - 2) * h_per_chunk - 1] + 1
            tail_start = hmma_idx[(old_chunk - 2) * h_per_chunk - 1] + 1
            step = 64 if m_pad == 16 else 32
            pair_step = 0x20 if m_pad == 16 else 0x10
            expected_base = ((new_chunk - 1) * step) % 0x800
            need_base_adv = (expected_base == 0)
            a_re = re.compile(r"(LDGSTS\.E(?:\.64)? \[R14[^\]]*\], desc\[UR4\]\[R(\d+)\.64)(?:\+0x([0-9a-fA-F]+))?\]")
            adv_re = re.compile(r"IADD3 R\d+, P\d+, PT, R\d+, 0x800, RZ")
            filtered_tail = []
            skip_hi = False
            for ln in lines[tail_start:]:
                if adv_re.search(ln) and not need_base_adv:
                    skip_hi = True; continue
                if skip_hi and "IADD3.X" in ln:
                    skip_hi = False; continue
                filtered_tail.append(ln)
            a_idx = 0
            for idx, ln in enumerate(filtered_tail):
                if a_re.search(ln):
                    off = expected_base + a_idx * pair_step
                    a_idx += 1
                    repl = r"\g<1>]" if off == 0 else rf"\g<1>+{hex(off)}]"
                    filtered_tail[idx] = a_re.sub(repl, ln, count=1)
            assert a_idx == 2, f"Expected 2 tail A-loads, got {a_idx}"
            sass_text = "\n".join(lines[:cut_keep_end] + filtered_tail) + "\n"
    else:
        sass_text = b4._patch_prologue_k_chunk(sass_text, m_pad, old_k, new_k, 1, 1)

    if new_sk == old_sk:
        return sass_text

    # 2) Retarget SK in epilogue (supports old_sk in {2, 4} -> new_sk in {2, 3, 6, 8})
    lines = sass_text.splitlines()
    per_sk_bytes = 0x2000 if m_pad == 16 else 0x1000
    old_group_stride = hex(old_sk * per_sk_bytes)
    new_group_stride = hex(new_sk * per_sk_bytes)
    old_cmp = hex(old_sk - 1)
    new_cmp = hex(new_sk - 1)

    out = []
    i = 0
    r_stride = r_cmp = r_ldg = 0
    while i < len(lines):
        ln = lines[i]
        # Replace g_id * (SK * per_sk_bytes)
        if f"IMAD R15, R0, {old_group_stride}, R2" in ln or f"IMAD.SHL R15, R0, {old_group_stride}, R2" in ln:
            out.append(ln.replace("IMAD.SHL", "IMAD").replace(old_group_stride, new_group_stride))
            r_stride += 1; i += 1; continue
        if f"ISETP.EQ.U32.AND P5, PT, R16, {old_cmp}, P6" in ln:
            out.append(ln.replace(old_cmp, new_cmp))
            r_cmp += 1; i += 1; continue
        # Detect old_sk LDG.E.128.STRONG.GPU + FADD reduction block
        if "LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64]" in ln:
            indent = ln[:len(ln) - len(ln.lstrip())]
            old_block_len = 16 if old_sk == 4 else 6
            assert old_sk == 4 and "FADD R11, R11, R43" in lines[i + 15] or old_sk == 2 and "FADD R11, R19, R27" in lines[i + 5], (old_sk, lines[i:i+old_block_len])
            s = [hex(k * per_sk_bytes) for k in range(new_sk)]
            if new_sk == 3:
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s[1]}] ;",
                    f"{indent}[B------:R-:W2:-:S01] LDG.E.128.STRONG.GPU R28, desc[UR4][R6.64+{s[2]}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R8, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R11, R19, R27 ;",
                    f"{indent}[B--2---:R-:W-:-:S01] FADD R8, R8, R28 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R9, R29 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R10, R30 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R11, R11, R31 ;",
                ])
            elif new_sk == 6:
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s[1]}] ;",
                    f"{indent}[B------:R-:W2:-:S01] LDG.E.128.STRONG.GPU R28, desc[UR4][R6.64+{s[2]}] ;",
                    f"{indent}[B------:R-:W3:-:S01] LDG.E.128.STRONG.GPU R32, desc[UR4][R6.64+{s[3]}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R8, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R11, R19, R27 ;",
                    f"{indent}[B--23--:R-:W-:-:S01] FADD R40, R28, R32 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R41, R29, R33 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R42, R30, R34 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R43, R31, R35 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R8, R8, R40 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R9, R41 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R10, R42 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R11, R11, R43 ;",
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64+{s[4]}] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s[5]}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R40, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R41, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R42, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R43, R19, R27 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R8, R8, R40 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R9, R41 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R10, R42 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R11, R11, R43 ;",
                ])
            elif new_sk == 8:
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s[1]}] ;",
                    f"{indent}[B------:R-:W2:-:S01] LDG.E.128.STRONG.GPU R28, desc[UR4][R6.64+{s[2]}] ;",
                    f"{indent}[B------:R-:W3:-:S01] LDG.E.128.STRONG.GPU R32, desc[UR4][R6.64+{s[3]}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R8, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R11, R19, R27 ;",
                    f"{indent}[B--23--:R-:W-:-:S01] FADD R40, R28, R32 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R41, R29, R33 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R42, R30, R34 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R43, R31, R35 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R8, R8, R40 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R9, R41 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R10, R42 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R11, R11, R43 ;",
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64+{s[4]}] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s[5]}] ;",
                    f"{indent}[B------:R-:W2:-:S01] LDG.E.128.STRONG.GPU R28, desc[UR4][R6.64+{s[6]}] ;",
                    f"{indent}[B------:R-:W3:-:S01] LDG.E.128.STRONG.GPU R32, desc[UR4][R6.64+{s[7]}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R16, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R17, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R18, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R19, R19, R27 ;",
                    f"{indent}[B--23--:R-:W-:-:S01] FADD R40, R28, R32 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R41, R29, R33 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R42, R30, R34 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R43, R31, R35 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R40, R16, R40 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R41, R17, R41 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R42, R18, R42 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R43, R19, R43 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R8, R8, R40 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R9, R41 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R10, R42 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R11, R11, R43 ;",
                ])
            r_ldg += 1; i += old_block_len; continue
        out.append(ln); i += 1
    assert r_stride == 1 and r_cmp == 1 and r_ldg == 1, (r_stride, r_cmp, r_ldg)
    return "\n".join(out) + "\n"


def _build_ol1_k6_k3072(sass_text: str) -> str:
    """Truncate 11-block (K=5632) ol1_k6_m8_k5632_wk8_bb4_r3_pdl1 -> 6-block (K=3072 = 6*512)!"""
    lines = sass_text.splitlines()
    bars = [i for i, l in enumerate(lines) if "BAR.SYNC" in l]
    assert len(bars) == 13
    # Prefix + blocks 0..4: lines[:bars[6]]
    prefix = [ln.replace("0x2c00", "0x1800") for ln in lines[:bars[6]]]
    # Block 5 (lines[bars[6]:bars[7]]): keep up to last HMMA, stripping the 3 LDGSTS for block 6!
    b5 = lines[bars[6]:bars[7]]
    b10 = lines[bars[11]:bars[12]]
    hmma_b5 = [i for i, l in enumerate(b5) if "HMMA." in l]
    hmma_b10 = [i for i, l in enumerate(b10) if "HMMA." in l]
    # Keep b5[:hmma_b5[-1]+1], drop the 3 next-block weight advances + LDGSTS after index 60!
    b5_body = []
    skip_next = False
    for idx in range(hmma_b5[-1] + 1):
        ln = b5[idx]
        if idx > 60 and "IMAD.WIDE.U32" in ln and idx + 1 < len(b5) and "LDGSTS.E.BYPASS.128" in b5[idx + 1]:
            # Preserve the 6-cycle stall that IMAD.WIDE carried before the next consumer (e.g. SHF.R.U64 R8 -> R9!)
            if b5_body:
                b5_body[-1] = re.sub(r":S\d\d\]", ":S06]", b5_body[-1], count=1)
            skip_next = True; continue
        if skip_next and "LDGSTS.E.BYPASS.128" in ln:
            skip_next = False; continue
        b5_body.append(ln)
    # Drain warp-reduce tail (18 lines after last HMMA in b10) + final epilogue (lines[bars[12]:])
    b5_tail = b10[hmma_b10[-1] + 1:]
    epilogue = lines[bars[12]:]
    return "\n".join(prefix + b5_body + b5_tail + epilogue) + "\n"


def main() -> int:
    ok = tot = 0
    # 1) ol1_k6_m8_k3072 (TRUE 1-launch target lm_head!)
    tot += 1
    ol_src = FLASH_FUSED / "ol1_k6_m8_k5632_wk8_bb4_r3_pdl1.cubin"
    ol_raw = ol_src.read_bytes()
    ol_smap = cubit.disassemble_frozen(ol_raw)
    ol_old = next(iter(ol_smap))
    ol_sass = _build_ol1_k6_k3072(ol_smap[ol_old])
    if b4._verify_and_save(ol_sass, ol_raw, ol_old, "ol1_k6_m8_k3072_wk8_bb4_r3_pdl1", OUT_DIR / "ol1_k6_m8_k3072_wk8_bb4_r3_pdl1.cubin"):
        ok += 1

    # 2) Wave-5A high-occupancy fe2r48/fe2 cubins
    JOBS = [
        # (src, m_pad, old_k, new_k, old_chunk, new_chunk, old_sk, new_sk, cr2, dst_sym)
        ("fe2r48_k7_m8_k1536_sk4_wk4_r2_pdl1.cubin",  8,  1536, 768,   6,  2, 4, 6, False, "fe2r48_k7_m8_k768_sk6_wk4_r2_pdl1"),
        ("fe2r48_k7_m8_k1536_sk4_wk4_r2_pdl1.cubin",  8,  1536, 768,   6,  4, 4, 3, False, "fe2r48_k7_m8_k768_sk3_wk4_r2_pdl1"),
        ("fe2r48_k7_m8_k1536_sk4_wk4_r2_pdl1.cubin",  8,  1536, 3072,  6,  6, 4, 8, True,  "fe2r48_k7_m8_k3072_sk8_wk4_r2_pdl1_cr2"),
        ("fe2_k7_m16_k1536_sk4_wk4_r2_pdl1.cubin",    16, 1536, 3072,  6,  6, 4, 8, True,  "fe2_k7_m16_k3072_sk8_wk4_r2_pdl1_cr2"),
        ("fe2_k7_m8_k5632_sk4_wk4_r2_pdl1.cubin",     8,  5632, 6144, 22, 12, 4, 8, False, "fe2_k7_m8_k6144_sk8_wk4_r2_pdl1"),
        ("fe2_k7_m16_k5632_sk4_wk4_r2_pdl1.cubin",    16, 5632, 6144, 22, 12, 4, 8, False, "fe2_k7_m16_k6144_sk8_wk4_r2_pdl1"),
        ("fe2_k7_m8_k5632_sk2_wk8_r2_pdl1.cubin",     8,  5632, 12288,22, 12, 2, 8, False, "fe2_k7_m8_k12288_sk8_wk8_r2_pdl1"),
        ("fe2_k7_m16_k5632_sk2_wk8_r2_pdl1.cubin",    16, 5632, 12288,22, 12, 2, 8, False, "fe2_k7_m16_k12288_sk8_wk8_r2_pdl1"),
    ]
    for src_fn, mp, ok_d, nk_d, oc, nc, osk, nsk, cr2, dst_sym in JOBS:
        tot += 1
        raw = (FLASH_FUSED / src_fn).read_bytes()
        smap = cubit.disassemble_frozen(raw)
        old_sym = next(iter(smap))
        s2 = _retarget_sk_any(smap[old_sym], mp, ok_d, nk_d, oc, nc, osk, nsk)
        if cr2:
            s2 = b4._add_clamped_relu2_epilogue(s2)
        if b4._verify_and_save(s2, raw, old_sym, dst_sym, OUT_DIR / f"{dst_sym}.cubin"):
            ok += 1

    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(OUT_DIR.glob("*.cubin"))]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"\nWAVE-5A SUMMARY: {ok}/{tot} CUBIT_VERIFY+FLOW PASSED!", flush=True)
    return 0 if ok == tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
