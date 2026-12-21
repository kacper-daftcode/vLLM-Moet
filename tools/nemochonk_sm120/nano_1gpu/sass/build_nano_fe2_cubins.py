#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and strictly CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 all Wave-4B Fused-Epilogue (`fe2`/`fe2r48`)
SM120 Direct SASS cubins for NemoChonk-Nano-95B (K=768, 3072, 4096, 6144; bits=3,4,6,7; M=8,16).

Two exact, fail-closed cubit transformations verified with `cubit.legality_report(flow=True)`:
  1. SK-retargeting of `.regcount 48` `fe2r48` & `fe2` Split-K templates (identical K-loop CHUNK!):
       - k1536_sk4_wk4 (CHUNK=6) -> k768_sk2_wk4 (32x GDP wo TP=2!), k3072_sk8_wk4 (DSA kv/wq!)
       - k2048_sk4_wk4 (CHUNK=8) -> k3072_sk6_wk4 (sh_w1/DSA wq/wqkv!), k4096_sk8_wk4 (1x5090 sh_w2/o_proj!)
       - k2048_sk4_wk8 (CHUNK=4) -> k3072_sk6_wk8, k4096_sk8_wk8
       - k7168_sk4_wk8 / k3584_sk4_wk4 (CHUNK=14)
  2. Exact even-ring K-loop truncation of `k5632` templates -> `k3072` (CHUNK 44->24 or 22->12 or 88->48):
       - fe2_k3_m{8,16}_k3072_sk1_wk{4,8,16}_r2_pdl1 (fused draft_lm_head_k3!)
       - fe2_k4_m{8,16}_k3072_sk1_wk{4,8,16}_r2_pdl1 (fused draft_lm_head_k4!)
       - fe2_k6_m{8,16}_k3072_sk1_wk{4,8}_r2_pdl1    (fused target lm_head + MTP!)
       - fe2_k7_m{8,16}_k3072_sk2_wk8_r2_pdl1       (fused GDP wqkv_gate / Dense w1!)
       - fe2_k7_m{8,16}_k3072_sk4_wk4_r2_pdl1       (fused sh_w1 / DSA wq / wqkv_gate!)
  3. Optional `clamped_relu2` (limit=16.0) epilogue fusion inside `fe2r48_k7_m{8,16}_k3072_sk6_wk4_cr2`!
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import cubit

cubit.select_table("sm120")

ROOT = Path(__file__).resolve().parents[4]
FLASH_FUSED = ROOT / "tools" / "nemochonk_sm120" / "flash_pro6000" / "sass_fused"
OUT_DIR = Path(__file__).resolve().parent / "fused"
OUT_DIR.mkdir(parents=True, exist_ok=True)


import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/mnt/nvme/cubit/target/release/cubit"))
CUBIT_CWD = Path(os.environ.get("CUBIT_CWD", "/mnt/nvme/cubit"))
MERC_STUB = Path(os.environ.get("EXL3_MERC_STUB", str(ROOT / "kernels" / "sass" / "qmma_e4m3.merc.stub")))


def _verify_and_save(sass_text: str, template_bytes: bytes, old_sym: str, new_sym: str, out_path: Path) -> bool:
    sass_renamed = sass_text.replace(f".entry {old_sym}", f".entry {new_sym}", 1)
    with tempfile.TemporaryDirectory(prefix="nano_fe2_") as td:
        sp = Path(td) / f"{new_sym}.sass"
        sp.write_text(sass_renamed, encoding="utf-8")
        env = os.environ.copy()
        env["CUBIT_VERIFY"] = "1"
        env["CUBIT_VERIFY_FLOW"] = "1"
        r = subprocess.run(
            [str(CUBIT_BIN), "asm", str(sp), "-o", str(out_path),
             "--kernel", new_sym, "--mercury-stub", str(MERC_STUB)],
            env=env, cwd=str(CUBIT_CWD), capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"  FAIL {out_path.name}: {(r.stderr or r.stdout).strip()[:400]}", flush=True)
            return False
    print(f"  OK {out_path.name} ({out_path.stat().st_size} B, CUBIT_VERIFY+FLOW PASS)", flush=True)
    return True


def _patch_prologue_k_chunk(
    sass_text: str, m_pad: int, old_k: int, new_k: int, old_chunk: int, new_chunk: int
) -> str:
    """Patch the 3 prologue constants: a_had row stride (K*row_scale), warp_k a_had stride, and warp_k trellis stride."""
    row_scale = 4 if m_pad == 16 else 2
    old_k_b = hex(old_k * row_scale)
    new_k_b = hex(new_k * row_scale)
    old_a_wk = hex(old_chunk * 16 * row_scale)
    new_a_wk = hex(new_chunk * 16 * row_scale)
    old_tr_wk = hex(old_chunk)
    new_tr_wk = hex(new_chunk)

    lines = sass_text.splitlines()
    hit_k = hit_awk = hit_trwk = 0
    for i in range(min(80, len(lines))):
        ln = lines[i]
        # 1) IMAD[.SHL] R17, R18, <old_k_b>, RZ ;
        m = re.search(rf"\bIMAD(?:\.SHL)?\s+(R17,\s*R18,\s*){re.escape(old_k_b)}(,\s*RZ\s*;)", ln)
        if m:
            lines[i] = ln[:m.start()] + f"IMAD {m.group(1)}{new_k_b}{m.group(2)}" + ln[m.end():]
            hit_k += 1
            continue
        if old_chunk != new_chunk:
            # 2) IMAD[.SHL] R17, R28, <old_a_wk>, R17 ;
            m2 = re.search(rf"\bIMAD(?:\.SHL)?\s+(R17,\s*R28,\s*){re.escape(old_a_wk)}(,\s*R17\s*;)", ln)
            if m2:
                lines[i] = ln[:m2.start()] + f"IMAD {m2.group(1)}{new_a_wk}{m2.group(2)}" + ln[m2.end():]
                hit_awk += 1
                continue
            # 3) IMAD[.SHL] R{30|58}, R28, <old_tr_wk>, RZ ;
            m3 = re.search(rf"\bIMAD(?:\.SHL)?\s+(R\d+,\s*R28,\s*){re.escape(old_tr_wk)}(,\s*RZ\s*;)", ln)
            if m3:
                lines[i] = ln[:m3.start()] + f"IMAD {m3.group(1)}{new_tr_wk}{m3.group(2)}" + ln[m3.end():]
                hit_trwk += 1
                continue
    assert hit_k == 1, f"Expected 1 K-stride hit ({old_k_b}->{new_k_b}), got {hit_k}"
    if old_chunk != new_chunk:
        assert hit_awk == 1 and hit_trwk == 1, f"Expected awk=1, trwk=1, got {hit_awk}, {hit_trwk}"
    return "\n".join(lines) + "\n"


def _retarget_sk(sass_text: str, m_pad: int, old_k: int, new_k: int, old_sk: int, new_sk: int) -> str:
    """Retarget an `fe2`/`fe2r48` Split-K SASS kernel from (old_k, old_sk) to (new_k, new_sk)."""
    sass_text = _patch_prologue_k_chunk(sass_text, m_pad, old_k, new_k, 1, 1)
    assert old_sk == 4 and new_sk in (2, 6, 8)
    lines = sass_text.splitlines()
    per_sk_bytes = 0x2000 if m_pad == 16 else 0x1000
    old_group_stride = hex(old_sk * per_sk_bytes)
    new_group_stride = hex(new_sk * per_sk_bytes)

    out: list[str] = []
    i = 0
    replaced_stride = 0
    replaced_cmp = 0
    replaced_ldg = 0

    while i < len(lines):
        ln = lines[i]
        # 1) Replace g_id * (SK * per_sk_bytes) stride
        if f"IMAD R15, R0, {old_group_stride}, R2" in ln:
            out.append(ln.replace(old_group_stride, new_group_stride))
            replaced_stride += 1
            i += 1
            continue
        # 2) Replace last-CTA check: ISETP.EQ.U32.AND P5, PT, R16, 0x3, P6
        if "ISETP.EQ.U32.AND P5, PT, R16, 0x3, P6" in ln:
            out.append(ln.replace("0x3", hex(new_sk - 1)))
            replaced_cmp += 1
            i += 1
            continue
        # 3) Replace the 4-way LDG.E.128.STRONG.GPU + FADD reduction block
        if (
            "LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64]" in ln
            and i + 15 < len(lines)
            and "LDG.E.128.STRONG.GPU R32, desc[UR4][R6.64+" in lines[i + 3]
            and "FADD R11, R11, R43" in lines[i + 15]
        ):
            indent = ln[: len(ln) - len(ln.lstrip())]
            s1 = hex(per_sk_bytes)
            s2 = hex(2 * per_sk_bytes)
            s3 = hex(3 * per_sk_bytes)
            if new_sk == 2:
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s1}] ;",
                    f"{indent}[B01----:R-:W-:-:S01] FADD R8, R16, R24 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R9, R17, R25 ;",
                    f"{indent}[B------:R-:W-:-:S01] FADD R10, R18, R26 ;",
                    f"{indent}[B------:R-:W-:-:S05] FADD R11, R19, R27 ;",
                ])
            elif new_sk == 6:
                s4 = hex(4 * per_sk_bytes)
                s5 = hex(5 * per_sk_bytes)
                out.extend(lines[i : i + 16])  # sum slices 0..3 into R8..R11
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64+{s4}] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s5}] ;",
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
                s4 = hex(4 * per_sk_bytes)
                s5 = hex(5 * per_sk_bytes)
                s6 = hex(6 * per_sk_bytes)
                s7 = hex(7 * per_sk_bytes)
                out.extend(lines[i : i + 16])  # sum slices 0..3 into R8..R11
                out.extend([
                    f"{indent}[B------:R-:W0:-:S01] LDG.E.128.STRONG.GPU R16, desc[UR4][R6.64+{s4}] ;",
                    f"{indent}[B------:R-:W1:-:S01] LDG.E.128.STRONG.GPU R24, desc[UR4][R6.64+{s5}] ;",
                    f"{indent}[B------:R-:W2:-:S01] LDG.E.128.STRONG.GPU R28, desc[UR4][R6.64+{s6}] ;",
                    f"{indent}[B------:R-:W3:-:S01] LDG.E.128.STRONG.GPU R32, desc[UR4][R6.64+{s7}] ;",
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
            replaced_ldg += 1
            i += 16
            continue
        out.append(ln)
        i += 1

    assert replaced_stride == 1 and replaced_cmp == 1 and replaced_ldg == 1, (
        f"Pattern mismatch: stride={replaced_stride}, cmp={replaced_cmp}, ldg={replaced_ldg}"
    )
    return "\n".join(out) + "\n"


def _truncate_k5632_to_k3072(sass_text: str, m_pad: int, old_chunks: int, new_chunks: int) -> str:
    """Truncate a flat unrolled RING=2 `fe2` K-loop from old_chunks -> new_chunks (both even!)."""
    assert old_chunks % 2 == 0 and new_chunks % 2 == 0 and 4 <= new_chunks < old_chunks
    sass_text = _patch_prologue_k_chunk(sass_text, m_pad, 5632, 3072, old_chunks, new_chunks)
    lines = sass_text.splitlines()
    hmma_idx = [i for i, l in enumerate(lines) if "HMMA." in l]
    n_hmma = len(hmma_idx)
    assert n_hmma % old_chunks == 0, f"n_hmma={n_hmma} not divisible by old_chunks={old_chunks}"
    h_per_chunk = n_hmma // old_chunks
    cut_keep_end = hmma_idx[(new_chunks - 2) * h_per_chunk - 1] + 1
    tail_start = hmma_idx[(old_chunks - 2) * h_per_chunk - 1] + 1

    # Rewrite the final chunk's A-loads (and any +0x800 base-advance if crossing boundary right there)
    step = 64 if m_pad == 16 else 32
    pair_step = 0x20 if m_pad == 16 else 0x10
    expected_base = ((new_chunks - 1) * step) % 0x800
    need_base_adv = (expected_base == 0)
    a_re = re.compile(r"(LDGSTS\.E(?:\.64)? \[R14[^\]]*\], desc\[UR4\]\[R(\d+)\.64)(?:\+0x([0-9a-fA-F]+))?\]")
    tail_lines = list(lines[tail_start:])
    a_positions = [idx for idx, ln in enumerate(tail_lines) if a_re.search(ln)]
    assert a_positions, "No A-loads found in tail!"
    adv_re = re.compile(r"IADD3 R\d+, P\d+, PT, R\d+, 0x800, RZ")
    filtered_tail: list[str] = []
    skip_next_hi = False
    for idx, ln in enumerate(tail_lines):
        if adv_re.search(ln) and not need_base_adv:
            skip_next_hi = True
            continue
        if skip_next_hi and "IADD3.X" in ln:
            skip_next_hi = False
            continue
        filtered_tail.append(ln)
    a_idx = 0
    for idx, ln in enumerate(filtered_tail):
        m = a_re.search(ln)
        if m:
            off = expected_base + a_idx * pair_step
            a_idx += 1
            repl = rf"\g<1>]" if off == 0 else rf"\g<1>+{hex(off)}]"
            filtered_tail[idx] = a_re.sub(repl, ln, count=1)
    assert a_idx == 2, f"Unexpected tail A-loads count={a_idx} for m_pad={m_pad}"
    return "\n".join(lines[:cut_keep_end] + filtered_tail) + "\n"


def _add_clamped_relu2_epilogue(sass_text: str) -> str:
    """Fuse `relu(bf16(16.0 * tanh(x / 16.0)))^2` into R8..R11 right before F2FP.BF16.F32.PACK_AB!

    Uses R16..R19, R24..R27, R28..R31 (all dead after final SVH FMUL!) and R36/R40 (dead).
    Exact match to vLLM ML5 `clamped_relu2(x, clamp_scale=16.0)` with BF16 rounding point!
    """
    lines = sass_text.splitlines()
    out: list[str] = []
    patched = 0
    for ln in lines:
        if "F2FP.BF16.F32.PACK_AB R24, R9, R8" in ln:
            indent = ln[: len(ln) - len(ln.lstrip())]
            # R8..R11 hold the 4 FP32 post-SVH outputs.
            # R28..R31, R16..R19, R36 are all dead here!
            # 1) R16..R19 = R8..R11 * (1/16 = 0x3d800000)
            # 2) R16..R19 = MUFU.TANH(R16..R19)
            # 3) R8..R11  = R16..R19 * 16.0 (0x41800000)
            # 4) Round to BF16: F2FP.BF16.F32.PACK_AB -> PRMT/SHL to f32 (exact BF16 round!)
            #    Wait: F2FP.BF16.F32.PACK_AB packs (R9, R8) into R16 (hi16=R9, lo16=R8)!
            #    Then SHF.L.U32 R8, RZ, 0x10, R16 (Wait: lo16<<16 -> BF16->FP32!) and LOP3 R9 = R16 & 0xFFFF0000!
            # 5) R8..R11 = FMNMX(R8..R11, RZ, !PT) (= max(x, 0.0) = relu!)
            # 6) R8..R11 = FMUL(R8..R11, R8..R11) (= relu^2!)
            out.extend([
                f"{indent}[B------:R-:W-:-:S01] FMUL R16, R8, 0.0625 ;",
                f"{indent}[B------:R-:W-:-:S01] FMUL R17, R9, 0.0625 ;",
                f"{indent}[B------:R-:W-:-:S01] FMUL R18, R10, 0.0625 ;",
                f"{indent}[B------:R-:W-:-:S05] FMUL R19, R11, 0.0625 ;",
                f"{indent}[B------:R-:W0:-:S01] MUFU.TANH R16, R16 ;",
                f"{indent}[B------:R-:W1:-:S01] MUFU.TANH R17, R17 ;",
                f"{indent}[B------:R-:W2:-:S01] MUFU.TANH R18, R18 ;",
                f"{indent}[B------:R-:W3:-:S01] MUFU.TANH R19, R19 ;",
                f"{indent}[B0-----:R-:W-:-:S01] FMUL R8, R16, 16.0 ;",
                f"{indent}[B-1----:R-:W-:-:S01] FMUL R9, R17, 16.0 ;",
                f"{indent}[B--2---:R-:W-:-:S01] FMUL R10, R18, 16.0 ;",
                f"{indent}[B---3--:R-:W-:-:S05] FMUL R11, R19, 16.0 ;",
                f"{indent}[B------:R-:W-:-:S01] F2FP.BF16.F32.PACK_AB R16, R9, R8 ;",
                f"{indent}[B------:R-:W-:-:S05] F2FP.BF16.F32.PACK_AB R17, R11, R10 ;",
                f"{indent}[B------:R-:W-:-:S01] SHF.L.U32 R8, R16, 0x10, RZ ;",
                f"{indent}[B------:R-:W-:-:S01] LOP3.LUT R9, R16, 0xffff0000, RZ, 0xc0, !PT ;",
                f"{indent}[B------:R-:W-:-:S01] SHF.L.U32 R10, R17, 0x10, RZ ;",
                f"{indent}[B------:R-:W-:-:S05] LOP3.LUT R11, R17, 0xffff0000, RZ, 0xc0, !PT ;",
                f"{indent}[B------:R-:W-:-:S01] FMNMX R8, R8, RZ, !PT ;",
                f"{indent}[B------:R-:W-:-:S01] FMNMX R9, R9, RZ, !PT ;",
                f"{indent}[B------:R-:W-:-:S01] FMNMX R10, R10, RZ, !PT ;",
                f"{indent}[B------:R-:W-:-:S05] FMNMX R11, R11, RZ, !PT ;",
                f"{indent}[B------:R-:W-:-:S01] FMUL R8, R8, R8 ;",
                f"{indent}[B------:R-:W-:-:S01] FMUL R9, R9, R9 ;",
                f"{indent}[B------:R-:W-:-:S01] FMUL R10, R10, R10 ;",
                f"{indent}[B------:R-:W-:-:S05] FMUL R11, R11, R11 ;",
            ])
            patched += 1
        out.append(ln)
    assert patched == 1, f"Expected 1 F2FP.BF16 site, got {patched}"
    return "\n".join(out) + "\n"


def main() -> int:
    print("Inspecting cubit.asm_template signature...", flush=True)
    ok_cnt = 0
    tot_cnt = 0

    # --- PART 1: SK-retargeted fe2r48 / fe2 cubins (ZERO K-loop edits!) ---
    SK_JOBS = [
        # (src_cubin, m_pad, old_k, new_k, old_sk, new_sk, dst_name)
        ("fe2r48_k7_m8_k1536_sk4_wk4_r2_pdl1.cubin",  8,  1536, 768,  4, 2, "fe2r48_k7_m8_k768_sk2_wk4_r2_pdl1"),
        ("fe2r48_k7_m8_k1536_sk4_wk4_r2_pdl1.cubin",  8,  1536, 3072, 4, 8, "fe2r48_k7_m8_k3072_sk8_wk4_r2_pdl1"),
        ("fe2r48_k7_m8_k2048_sk4_wk4_r2_pdl1.cubin",  8,  2048, 3072, 4, 6, "fe2r48_k7_m8_k3072_sk6_wk4_r2_pdl1"),
        ("fe2r48_k7_m8_k2048_sk4_wk4_r2_pdl1.cubin",  8,  2048, 4096, 4, 8, "fe2r48_k7_m8_k4096_sk8_wk4_r2_pdl1"),
        ("fe2r48_k7_m16_k2048_sk4_wk4_r2_pdl1.cubin", 16, 2048, 3072, 4, 6, "fe2r48_k7_m16_k3072_sk6_wk4_r2_pdl1"),
        ("fe2r48_k7_m16_k2048_sk4_wk4_r2_pdl1.cubin", 16, 2048, 4096, 4, 8, "fe2r48_k7_m16_k4096_sk8_wk4_r2_pdl1"),
        ("fe2_k7_m16_k1536_sk4_wk4_r2_pdl1.cubin",    16, 1536, 768,  4, 2, "fe2_k7_m16_k768_sk2_wk4_r2_pdl1"),
        ("fe2_k7_m16_k1536_sk4_wk4_r2_pdl1.cubin",    16, 1536, 3072, 4, 8, "fe2_k7_m16_k3072_sk8_wk4_r2_pdl1"),
        ("fe2_k7_m8_k2048_sk4_wk8_r2_pdl1.cubin",     8,  2048, 3072, 4, 6, "fe2_k7_m8_k3072_sk6_wk8_r2_pdl1"),
        ("fe2_k7_m16_k2048_sk4_wk8_r2_pdl1.cubin",    16, 2048, 3072, 4, 6, "fe2_k7_m16_k3072_sk6_wk8_r2_pdl1"),
        ("fe2_k6_m8_k2048_sk4_wk4_r2_pdl1.cubin",     8,  2048, 3072, 4, 6, "fe2_k6_m8_k3072_sk6_wk4_r2_pdl1"),
        ("fe2_k6_m16_k2048_sk4_wk4_r2_pdl1.cubin",    16, 2048, 3072, 4, 6, "fe2_k6_m16_k3072_sk6_wk4_r2_pdl1"),
    ]
    print(f"=== Part 1: Building {len(SK_JOBS)} SK-retargeted fe2r48/fe2 cubins ===", flush=True)
    for src_fn, mp, ok_d, nk_d, osk, nsk, dst_sym in SK_JOBS:
        tot_cnt += 1
        src_p = FLASH_FUSED / src_fn
        raw = src_p.read_bytes()
        smap = cubit.disassemble_frozen(raw)
        old_sym = next(iter(smap))
        sass2 = _retarget_sk(smap[old_sym], mp, ok_d, nk_d, osk, nsk)
        if _verify_and_save(sass2, raw, old_sym, dst_sym, OUT_DIR / f"{dst_sym}.cubin"):
            ok_cnt += 1

    # --- PART 2: Exact RING=2 K=5632 -> K=3072 truncation ---
    TRUNC_JOBS = [
        # (src_cubin, m_pad, old_chunks, new_chunks, dst_sym)
        ("fe2_k3_m8_k5632_sk1_wk4_r2_pdl1.cubin",   8,  88, 48, "fe2_k3_m8_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k3_m8_k5632_sk1_wk8_r2_pdl1.cubin",   8,  44, 24, "fe2_k3_m8_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k3_m8_k5632_sk1_wk16_r2_pdl1.cubin",  8,  22, 12, "fe2_k3_m8_k3072_sk1_wk16_r2_pdl1"),
        ("fe2_k3_m16_k5632_sk1_wk4_r2_pdl1.cubin",  16, 88, 48, "fe2_k3_m16_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k3_m16_k5632_sk1_wk8_r2_pdl1.cubin",  16, 44, 24, "fe2_k3_m16_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k4_m8_k5632_sk1_wk4_r2_pdl1.cubin",   8,  88, 48, "fe2_k4_m8_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k4_m8_k5632_sk1_wk8_r2_pdl1.cubin",   8,  44, 24, "fe2_k4_m8_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k4_m8_k5632_sk1_wk16_r2_pdl1.cubin",  8,  22, 12, "fe2_k4_m8_k3072_sk1_wk16_r2_pdl1"),
        ("fe2_k4_m16_k5632_sk1_wk4_r2_pdl1.cubin",  16, 88, 48, "fe2_k4_m16_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k4_m16_k5632_sk1_wk8_r2_pdl1.cubin",  16, 44, 24, "fe2_k4_m16_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k6_m8_k5632_sk1_wk4_r2_pdl1.cubin",   8,  88, 48, "fe2_k6_m8_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k6_m8_k5632_sk1_wk8_r2_pdl1.cubin",   8,  44, 24, "fe2_k6_m8_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k6_m16_k5632_sk1_wk4_r2_pdl1.cubin",  16, 88, 48, "fe2_k6_m16_k3072_sk1_wk4_r2_pdl1"),
        ("fe2_k6_m16_k5632_sk1_wk8_r2_pdl1.cubin",  16, 44, 24, "fe2_k6_m16_k3072_sk1_wk8_r2_pdl1"),
        ("fe2_k7_m8_k5632_sk2_wk8_r2_pdl1.cubin",   8,  22, 12, "fe2_k7_m8_k3072_sk2_wk8_r2_pdl1"),
        ("fe2_k7_m16_k5632_sk2_wk8_r2_pdl1.cubin",  16, 22, 12, "fe2_k7_m16_k3072_sk2_wk8_r2_pdl1"),
        ("fe2_k7_m8_k5632_sk4_wk4_r2_pdl1.cubin",   8,  22, 12, "fe2_k7_m8_k3072_sk4_wk4_r2_pdl1"),
        ("fe2_k7_m16_k5632_sk4_wk4_r2_pdl1.cubin",  16, 22, 12, "fe2_k7_m16_k3072_sk4_wk4_r2_pdl1"),
    ]
    print(f"\n=== Part 2: Building {len(TRUNC_JOBS)} K=3072 truncated fe2 cubins ===", flush=True)
    for src_fn, mp, oc, nc, dst_sym in TRUNC_JOBS:
        tot_cnt += 1
        src_p = FLASH_FUSED / src_fn
        raw = src_p.read_bytes()
        smap = cubit.disassemble_frozen(raw)
        old_sym = next(iter(smap))
        sass2 = _truncate_k5632_to_k3072(smap[old_sym], mp, oc, nc)
        if _verify_and_save(sass2, raw, old_sym, dst_sym, OUT_DIR / f"{dst_sym}.cubin"):
            ok_cnt += 1

    # --- PART 3: Fused clamped_relu2(limit=16.0) inside fe2r48 for 28x shared_experts.w1! ---
    CR2_JOBS = [
        ("fe2r48_k7_m8_k2048_sk4_wk4_r2_pdl1.cubin",  8,  2048, 3072, 4, 6, "fe2r48_k7_m8_k3072_sk6_wk4_r2_pdl1_cr2"),
        ("fe2r48_k7_m16_k2048_sk4_wk4_r2_pdl1.cubin", 16, 2048, 3072, 4, 6, "fe2r48_k7_m16_k3072_sk6_wk4_r2_pdl1_cr2"),
    ]
    print(f"\n=== Part 3: Building {len(CR2_JOBS)} clamped_relu2-fused fe2r48 cubins (28x shared_w1!) ===", flush=True)
    for src_fn, mp, ok_d, nk_d, osk, nsk, dst_sym in CR2_JOBS:
        tot_cnt += 1
        src_p = FLASH_FUSED / src_fn
        raw = src_p.read_bytes()
        smap = cubit.disassemble_frozen(raw)
        old_sym = next(iter(smap))
        sass2 = _add_clamped_relu2_epilogue(_retarget_sk(smap[old_sym], mp, ok_d, nk_d, osk, nsk))
        if _verify_and_save(sass2, raw, old_sym, dst_sym, OUT_DIR / f"{dst_sym}.cubin"):
            ok_cnt += 1

    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(OUT_DIR.glob("*.cubin"))]
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")

    print(f"\nSUMMARY: {ok_cnt}/{tot_cnt} Wave-4B Nano fe2/fe2r48 cubins CUBIT_VERIFY+FLOW PASSED!", flush=True)
    return 0 if ok_cnt == tot_cnt else 1


if __name__ == "__main__":
    raise SystemExit(main())
