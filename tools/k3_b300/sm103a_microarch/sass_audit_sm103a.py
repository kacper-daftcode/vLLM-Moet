#!/usr/bin/env python3
"""Reusable B300 (`sm_103a`) SASS linter & microarchitecture auditor.

Checks any `sm_103a` (or `sm_100a`) cubin, `cubit --frozen` SASS dump, or `cuobjdump -sass` dump
against the five silicon-verified B300 microarchitecture laws:

  1. `LDTM_16X256B_CLIFF`: flags `LDTM.16dp256bit*` / `STTM.16dp256bit*` (`2.25x` TMEM readback
     cliff: `181.8-193.6 B/cy/SM` vs `435.6 B/cy/SM` for `32x32b.x32`) and split half-warp
     `LDTM.16dp32bit_t0_t15`/`t16_t31`.
  2. `FFMA2_IMAD_HFMA2_HAZARD`: flags `d=1` same-basic-block adjacencies between packed FP32
     (`FFMA2`/`FMUL2`/`FADD2`) and `{IMAD, HFMA2, HMUL2, HADD2}` (`0%` overlap on B300 SMSP).
  3. `MUFU_EX2_B2B_STALL`: flags back-to-back `MUFU.EX2` instructions with `S >= 6` unoverlapped
     SFU drain stalls (target `1x FFMA2 : 2x MUFU.EX2` interleave at `~5.3-5.5 hw cy/EX2`).
  4. `MUFU_EX2_BF16X2_TRAP`: flags `MUFU.EX2.BF16x2` / `MUFU.EX2.F16x2` (`1.00x` element rate,
     `+30%` latency `18.69` vs `14.38 cy`, `10,870x` error vs FP32, `-9.86%` FA4 E2E regression).
  5. `SCALAR_FP32_OR_SHFL_MAX`: flags multi-stage `SHFL.BFLY + FMNMX` warp-max trees missing
     `CREDUX.MAX.F32` (`4.04x` slower in 32-lane row-coop) and hot loops dominated by scalar
     `FFMA`/`FMUL`/`FADD` alongside `MUFU.EX2` without packed `FFMA2`/`FMUL2`/`FADD2`.

CLI usage:
    python3 tools/k3_b300/sm103a_microarch/sass_audit_sm103a.py <file.sass|file.cubin> [--json] [--strict]
"""
from __future__ import annotations

import argparse
import collections
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

SCALAR_FP32_OPS: frozenset[str] = frozenset({"FFMA", "FMUL", "FADD"})
PACKED_FP32_OPS: frozenset[str] = frozenset({"FFMA2", "FMUL2", "FADD2"})
FFMA2_HAZARD_OPS: frozenset[str] = frozenset({"IMAD", "HFMA2", "HMUL2", "HADD2"})

# Frozen cubit SASS: optional label + [B......:R-:W-:-:S05] + optional predicate + opcode + rest ;
_FROZEN_INSN_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*"
    r"\[(?P<bar>B[-0-5]{6}):(?P<r>R[-0-5]):(?P<w>W[-0-5]):(?P<y>[Y-]):S(?P<s>\d{2})\]\s*"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)\s*(?P<rest>.*?)\s*;\s*$"
)
_FROZEN_RAW_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*__raw__0x(?P<hex>[0-9a-fA-F]+)\s*;\s*$"
)
# Unfrozen cubit SASS fallback
_UNFROZEN_INSN_RE = re.compile(
    r"^\s*(?:(?P<label>[A-Za-z0-9_.$]+):)?\s*"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)(?:\s+(?P<rest>.*?))?\s*;\s*$"
)
# cuobjdump -sass lines:
#   Function : <symbol>
#   /*0120*/  [@P0]  FFMA2 R4, ... ;  /* 0x... */
#                                      /* 0x<hi_ctrl_word> */
_CUOBJ_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$", re.MULTILINE)
_CUOBJ_INSN_RE = re.compile(
    r"^\s*/\*(?P<pc>[0-9a-fA-F]+)\*/\s+"
    r"(?:(?P<pred>@!?U?P\d+)\s+)?"
    r"(?P<op>[A-Z][A-Za-z0-9_.]*)(?:\s+(?P<rest>.*?))?\s*;\s*"
    r"(?:/\*\s*0x(?P<lo>[0-9a-fA-F]+)\s*\*/)?\s*$",
    re.MULTILINE,
)
_CUOBJ_HI_RE = re.compile(r"^\s*/\*\s*0x(?P<hi>[0-9a-fA-F]{16})\s*\*/\s*$")
_CUOBJ_LABEL_RE = re.compile(r"^\s*(\.[A-Za-z0-9_.$]+):\s*$")


@dataclass(frozen=True)
class AuditFinding:
    """Single microarchitecture lint finding for a B300 (`sm_103a`) kernel."""

    law_id: str
    severity: str  # "error" | "warn" | "info"
    entry: str
    insn_index: int
    location: str
    opcode: str
    message: str


@dataclass(frozen=True)
class KernelAuditResult:
    """Quantitative B300 (`sm_103a`) microarchitecture audit summary for one kernel entry."""

    entry: str
    source_format: str
    n_insns: int
    n_loop_insns: int
    loop_hw_cycles: int
    scalar_fp32_loop: int
    packed_fp32_loop: int
    mufu_ex2_f32: int
    mufu_ex2_bf16_f16: int
    mufu_ex2_b2b_s6: int
    mufu_ex2_hw_cyc_per_op: float
    ldtm_32x32b: int
    ldtm_16x256b: int
    ldtm_16x32b_split: int
    sttm_16x256b: int
    ldtm_max_stat: int
    shfl_bfly_fmnmx: int
    credux_max_f32: int
    ffma2_imad_hfma2_d1_arith: int
    ffma2_imad_hfma2_d1_imad_mov: int
    ffma2_imad_hfma2_d1_total: int
    findings: tuple[AuditFinding, ...]

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warn")


@dataclass(frozen=True)
class SassAuditReport:
    """Top-level report covering all kernel entries in one SASS text or cubin."""

    source: str
    kernels: tuple[KernelAuditResult, ...]

    @property
    def total_findings(self) -> int:
        return sum(len(k.findings) for k in self.kernels)

    @property
    def total_errors(self) -> int:
        return sum(k.error_count for k in self.kernels)

    @property
    def total_warnings(self) -> int:
        return sum(k.warning_count for k in self.kernels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total_findings": self.total_findings,
            "total_errors": self.total_errors,
            "total_warnings": self.total_warnings,
            "kernels": [
                {
                    **{k: v for k, v in asdict(kr).items() if k != "findings"},
                    "findings": [asdict(f) for f in kr.findings],
                }
                for kr in self.kernels
            ],
        }


def decode_blackwell_ctrl_word(hi_word: int) -> tuple[int, bool]:
    """Decode `(stall, yield_flag)` from a 64-bit upper Blackwell SASS instruction word.

    On `sm_100a`/`sm_103a` 128-bit encodings:
      - `stall = (hi >> 41) & 0xF`
      - `yield = (((hi >> 45) & 1) == 0)` (bit 45 is active-low `!yield`)
    """
    stall = (hi_word >> 41) & 0xF
    y_flag = ((hi_word >> 45) & 1) == 0
    return int(stall), bool(y_flag)


def classify_ldtm_sttm(op: str) -> tuple[str, str, str, bool]:
    """Classify an `LDTM` / `STTM` mnemonic into `(signature, shape, vec, has_stat)`."""
    parts = op.split(".")
    kind = parts[0]
    mods = parts[1:]
    shape = "32x32b"
    for m in mods:
        if m == "16dp256bit" or m == "16x256b":
            shape = "16x256b"
        elif m == "16dp128bit":
            shape = "16x128b"
        elif m == "16dp64bit":
            shape = "16x64b"
        elif m.startswith("16dp32bit") or m.startswith("16x32b"):
            shape = m.replace("16dp32bit", "16x32b")
    vec = "x1"
    for m in mods:
        if re.fullmatch(r"x\d+", m):
            vec = m
    stat = [m for m in mods if m in ("STAT", "MAX", "MIN", "PACK16BIT", "EXPAND16BIT", "F32")]
    stat_str = "." + ".".join(stat) if stat else ""
    return f"{kind}.{shape}.{vec}{stat_str}", shape, vec, ("STAT" in mods)


def _parse_cuobjdump_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_label: str | None = None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        fm = _CUOBJ_FUNC_RE.match(raw_line)
        if fm:
            if cur is not None:
                entries.append(cur)
            cur = {
                "entry": fm.group(1).strip(),
                "source_format": "cuobjdump",
                "insns": [],
                "labels": {},
                "pc_to_idx": {},
            }
            pending_label = None
            continue
        if cur is None:
            continue

        lm = _CUOBJ_LABEL_RE.match(raw_line)
        if lm:
            pending_label = lm.group(1)
            continue

        im = _CUOBJ_INSN_RE.match(raw_line)
        if im:
            idx = len(cur["insns"])
            pc = int(im.group("pc"), 16)
            cur["pc_to_idx"][pc] = idx
            if pending_label is not None:
                cur["labels"][pending_label] = idx
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": pc,
                    "label": pending_label,
                    "stall": 1,
                    "y": False,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "pred": im.group("pred") or "",
                    "op": im.group("op"),
                    "rest": (im.group("rest") or "").strip(),
                    "raw": False,
                }
            )
            pending_label = None
            continue

        hm = _CUOBJ_HI_RE.match(raw_line)
        if hm and cur["insns"]:
            last = cur["insns"][-1]
            if not last["has_ctrl"]:
                hi_word = int(hm.group("hi"), 16)
                s, y = decode_blackwell_ctrl_word(hi_word)
                last["stall"] = s
                last["y"] = y
                last["hw_stall"] = max(2, s) if y else s
                last["has_ctrl"] = True

    if cur is not None:
        entries.append(cur)
    return entries


def _parse_cubit_entries(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    pending_label: str | None = None

    for lineno, raw_line in enumerate(text.splitlines(), 1):
        sline = raw_line.strip()
        if not sline or sline.startswith("//"):
            continue
        if sline.startswith(".entry "):
            if cur is not None:
                entries.append(cur)
            cur = {
                "entry": sline[len(".entry ") :].strip(),
                "source_format": "cubit_frozen",
                "insns": [],
                "labels": {},
                "pc_to_idx": {},
            }
            pending_label = None
            continue
        if sline.startswith(".endentry"):
            if cur is not None:
                entries.append(cur)
                cur = None
            pending_label = None
            continue
        if cur is None:
            # Allow bare frozen snippets without `.entry`
            if _FROZEN_INSN_RE.match(raw_line) or _FROZEN_RAW_RE.match(raw_line):
                cur = {
                    "entry": "<anonymous>",
                    "source_format": "cubit_frozen",
                    "insns": [],
                    "labels": {},
                    "pc_to_idx": {},
                }
            else:
                continue
        if sline.startswith("."):
            continue
        if re.fullmatch(r"[A-Za-z0-9_.$]+:", sline):
            pending_label = sline[:-1]
            continue

        fm = _FROZEN_INSN_RE.match(raw_line)
        if fm:
            idx = len(cur["insns"])
            lbl = fm.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            st = int(fm.group("s"))
            y = fm.group("y") == "Y"
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": st,
                    "y": y,
                    "hw_stall": max(2, st) if y else st,
                    "has_ctrl": True,
                    "pred": fm.group("pred") or "",
                    "op": fm.group("op"),
                    "rest": fm.group("rest").strip(),
                    "raw": False,
                }
            )
            pending_label = None
            continue

        rm = _FROZEN_RAW_RE.match(raw_line)
        if rm:
            idx = len(cur["insns"])
            lbl = rm.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": 1,
                    "y": False,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "pred": "",
                    "op": "__RAW__",
                    "rest": rm.group("hex"),
                    "raw": True,
                }
            )
            pending_label = None
            continue

        um = _UNFROZEN_INSN_RE.match(raw_line)
        if um:
            idx = len(cur["insns"])
            lbl = um.group("label") or pending_label
            if lbl:
                cur["labels"][lbl] = idx
            cur["source_format"] = "cubit_unfrozen"
            cur["insns"].append(
                {
                    "idx": idx,
                    "lineno": lineno,
                    "pc": None,
                    "label": lbl,
                    "stall": 1,
                    "y": False,
                    "hw_stall": 1,
                    "has_ctrl": False,
                    "pred": um.group("pred") or "",
                    "op": um.group("op"),
                    "rest": (um.group("rest") or "").strip(),
                    "raw": False,
                }
            )
            pending_label = None

    if cur is not None:
        entries.append(cur)
    return entries


def parse_sass_entries(text: str) -> list[dict[str, Any]]:
    """Auto-detect and parse either `cuobjdump -sass` or `cubit` frozen/unfrozen SASS."""
    if _CUOBJ_FUNC_RE.search(text) or _CUOBJ_INSN_RE.search(text):
        return _parse_cuobjdump_entries(text)
    return _parse_cubit_entries(text)


def _find_loops(entry: dict[str, Any]) -> list[bool]:
    insns = entry["insns"]
    labels: dict[str, int] = entry["labels"]
    pc_to_idx: dict[int, int] = entry["pc_to_idx"]
    in_loop = [False] * len(insns)

    for insn in insns:
        op = insn["op"]
        if not op.startswith(("BRA", "BREAK")):
            continue
        rest = insn["rest"]
        tgt: int | None = None
        # Label targets (cubit or cuobjdump `.L_x_...`)
        for tok in re.findall(r"[.A-Za-z0-9_$]+", rest):
            if tok in labels:
                tgt = labels[tok]
                break
        # Hex PC targets (`BRA 0x240` in cuobjdump)
        if tgt is None and pc_to_idx:
            hm = re.search(r"\b0x([0-9a-fA-F]+)\b", rest)
            if hm:
                pc = int(hm.group(1), 16)
                if pc in pc_to_idx:
                    tgt = pc_to_idx[pc]
        if tgt is not None and tgt <= insn["idx"]:
            for j in range(tgt, insn["idx"] + 1):
                in_loop[j] = True
    return in_loop


def _format_loc(insn: dict[str, Any]) -> str:
    if insn["pc"] is not None:
        return f"0x{insn['pc']:04x} (line {insn['lineno']})"
    return f"@{insn['idx']} (line {insn['lineno']})"


def audit_parsed_entry(
    entry: dict[str, Any],
    *,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
) -> KernelAuditResult:
    """Audit a single parsed kernel entry against the 5 B300 (`sm_103a`) silicon laws."""
    insns: list[dict[str, Any]] = entry["insns"]
    n = len(insns)
    in_loop = _find_loops(entry)

    # Assign basic-block ids
    bb_id = [0] * n
    cur_bb = 0
    for i, insn in enumerate(insns):
        if insn["label"] is not None and i > 0:
            cur_bb += 1
        bb_id[i] = cur_bb
        if insn["op"].startswith(("BRA", "BRX", "EXIT", "RET", "BSYNC")):
            cur_bb += 1

    findings: list[AuditFinding] = []
    entry_name = str(entry["entry"])

    scalar_fp32_loop = 0
    packed_fp32_loop = 0
    scalar_fp32_all = 0
    packed_fp32_all = 0
    mufu_ex2_f32 = 0
    mufu_ex2_bf16_f16 = 0
    mufu_ex2_b2b_s6 = 0
    ldtm_32x32b = 0
    ldtm_16x256b = 0
    ldtm_16x32b_split = 0
    sttm_16x256b = 0
    ldtm_max_stat = 0
    shfl_bfly_fmnmx = 0
    credux_max_f32 = 0
    ffma2_haz_d1_arith = 0
    ffma2_haz_d1_mov = 0

    ex2_indices: list[int] = []
    loop_hw_cycles = 0

    for i, insn in enumerate(insns):
        op = insn["op"]
        base = op.split(".")[0]
        il = in_loop[i]
        if il:
            loop_hw_cycles += int(insn["hw_stall"])

        if base in SCALAR_FP32_OPS:
            scalar_fp32_all += 1
            if il:
                scalar_fp32_loop += 1
        elif base in PACKED_FP32_OPS:
            packed_fp32_all += 1
            if il:
                packed_fp32_loop += 1

        # Law 1: LDTM / STTM 16x256b cliff & split 16x32b
        if base == "LDTM":
            _sig, shape, _vec, has_stat = classify_ldtm_sttm(op)
            if has_stat:
                ldtm_max_stat += 1
            if shape == "16x256b":
                ldtm_16x256b += 1
                findings.append(
                    AuditFinding(
                        law_id="LDTM_16X256B_CLIFF",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "LDTM.16dp256bit hits B300's 2.25x TMEM readback cliff "
                            "(181.8-193.6 vs 435.6 B/cy/SM); use LDTM.32x32b.x16/x32/x64."
                        ),
                    )
                )
            elif shape.startswith("16x32b"):
                ldtm_16x32b_split += 1
                findings.append(
                    AuditFinding(
                        law_id="LDTM_16X256B_CLIFF",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "Split half-warp LDTM.16dp32bit doubles TMEM load issue overhead; "
                            "prefer full-warp LDTM.32x32b."
                        ),
                    )
                )
            elif shape == "32x32b":
                ldtm_32x32b += 1
        elif base == "STTM":
            _sig, shape, _vec, _has_stat = classify_ldtm_sttm(op)
            if shape == "16x256b":
                sttm_16x256b += 1
                findings.append(
                    AuditFinding(
                        law_id="LDTM_16X256B_CLIFF",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "STTM.16dp256bit pays B300's 16x256b TMEM layout cliff; "
                            "prefer STTM.32x32b.x16/x32."
                        ),
                    )
                )

        # Law 3 & Law 4: MUFU.EX2.BF16x2 regression trap & back-to-back MUFU.EX2 S>=6 stalls
        if op.startswith("MUFU.EX2"):
            ex2_indices.append(i)
            if "BF16" in op or "F16" in op:
                mufu_ex2_bf16_f16 += 1
                findings.append(
                    AuditFinding(
                        law_id="MUFU_EX2_BF16X2_TRAP",
                        severity="error",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            "MUFU.EX2.BF16x2/F16x2 runs at 1.00x element rate with +30% latency "
                            "(18.69 vs 14.38 cy), 10,870x larger error, and -9.86% E2E FA4 regression; "
                            "use FP32 MUFU.EX2 interleaved with FFMA2."
                        ),
                    )
                )
            else:
                mufu_ex2_f32 += 1
            if (
                insn["has_ctrl"]
                and int(insn["stall"]) >= b2b_ex2_stall_threshold
                and i + 1 < n
                and bb_id[i + 1] == bb_id[i]
                and insns[i + 1]["op"].startswith("MUFU.EX2")
            ):
                mufu_ex2_b2b_s6 += 1
                findings.append(
                    AuditFinding(
                        law_id="MUFU_EX2_B2B_STALL",
                        severity="warn",
                        entry=entry_name,
                        insn_index=i,
                        location=_format_loc(insn),
                        opcode=op,
                        message=(
                            f"Back-to-back MUFU.EX2 with S{insn['stall']:02d} >= S{b2b_ex2_stall_threshold:02d} "
                            "drains SFU unoverlapped; interleave 1x FFMA2 : 2x MUFU.EX2."
                        ),
                    )
                )

        # Law 2: FFMA2/FMUL2/FADD2 x {IMAD, HFMA2, HMUL2, HADD2} d=1 0%-overlap hazard
        if base in PACKED_FP32_OPS:
            for d in (-1, 1):
                j = i + d
                if j < 0 or j >= n or bb_id[j] != bb_id[i]:
                    continue
                jop = insns[j]["op"]
                jb = jop.split(".")[0]
                if jb in FFMA2_HAZARD_OPS:
                    is_mov = jop.startswith("IMAD.MOV")
                    if is_mov:
                        ffma2_haz_d1_mov += 1
                    else:
                        ffma2_haz_d1_arith += 1
                    findings.append(
                        AuditFinding(
                            law_id="FFMA2_IMAD_HFMA2_HAZARD",
                            severity="warn" if is_mov else "error",
                            entry=entry_name,
                            insn_index=i,
                            location=_format_loc(insn),
                            opcode=f"{op} <-> {jop}",
                            message=(
                                "d=1 adjacency between packed FP32 (FFMA2/FMUL2/FADD2) and "
                                f"{jop} has 0% overlap on B300 SMSP; separate address/HFMA2 ops "
                                "outside the FFMA2 window."
                            ),
                        )
                    )

        # Law 5a: SHFL.BFLY + FMNMX missing CREDUX.MAX.F32
        if base == "CREDUX" and "MAX" in op and "F32" in op:
            credux_max_f32 += 1
        elif op.startswith("SHFL.BFLY"):
            next_ops = [insns[j]["op"] for j in range(i + 1, min(n, i + 5)) if bb_id[j] == bb_id[i]]
            if any(o.startswith("FMNMX") for o in next_ops):
                shfl_bfly_fmnmx += 1

    if shfl_bfly_fmnmx > 0 and credux_max_f32 == 0:
        findings.append(
            AuditFinding(
                law_id="SCALAR_FP32_OR_SHFL_MAX",
                severity="warn",
                entry=entry_name,
                insn_index=0,
                location=entry_name,
                opcode="SHFL.BFLY+FMNMX",
                message=(
                    f"Detected {shfl_bfly_fmnmx} SHFL.BFLY+FMNMX warp-max stage(s) with 0 "
                    "CREDUX.MAX.F32; replace with redux.sync.max.f32 (up to 4.04x faster)."
                ),
            )
        )

    # Law 5b: Hot loops dominated by scalar FP32 alongside MUFU.EX2 with no FFMA2 packing
    sc_eff = scalar_fp32_loop if scalar_fp32_loop > 0 else scalar_fp32_all
    pk_eff = packed_fp32_loop if packed_fp32_loop > 0 else packed_fp32_all
    if mufu_ex2_f32 > 0 and sc_eff >= scalar_fp32_loop_threshold and pk_eff == 0:
        findings.append(
            AuditFinding(
                law_id="SCALAR_FP32_OR_SHFL_MAX",
                severity="warn",
                entry=entry_name,
                insn_index=0,
                location=entry_name,
                opcode="FFMA/FMUL/FADD",
                message=(
                    f"Kernel issues {sc_eff} scalar FP32 ops alongside {mufu_ex2_f32} MUFU.EX2 "
                    "with 0 packed FFMA2/FMUL2/FADD2; pack into fma/mul/add.rn.f32x2 to "
                    "eliminate SMSP dispatch starvation."
                ),
            )
        )

    # Compute MUFU.EX2 burst hardware cycles per EX2 op
    hw_cyc_per_ex2 = 0.0
    if ex2_indices:
        bursts: list[tuple[int, int, int]] = []
        bs = cur = ex2_indices[0]
        bcnt = 1
        for idx in ex2_indices[1:]:
            if idx - cur <= 24:
                cur = idx
                bcnt += 1
            else:
                if bcnt >= 4:
                    bursts.append((bs, cur, bcnt))
                bs = cur = idx
                bcnt = 1
        if bcnt >= 4:
            bursts.append((bs, cur, bcnt))
        if bursts:
            tot_hw = sum(
                sum(int(insns[j]["hw_stall"]) for j in range(max(0, a - 2), min(n, b + 3)))
                for a, b, _ in bursts
            )
            tot_ex2 = sum(c for _, _, c in bursts)
            hw_cyc_per_ex2 = round(tot_hw / float(max(1, tot_ex2)), 2)

    return KernelAuditResult(
        entry=entry_name,
        source_format=str(entry["source_format"]),
        n_insns=n,
        n_loop_insns=sum(1 for x in in_loop if x),
        loop_hw_cycles=loop_hw_cycles,
        scalar_fp32_loop=scalar_fp32_loop,
        packed_fp32_loop=packed_fp32_loop,
        mufu_ex2_f32=mufu_ex2_f32,
        mufu_ex2_bf16_f16=mufu_ex2_bf16_f16,
        mufu_ex2_b2b_s6=mufu_ex2_b2b_s6,
        mufu_ex2_hw_cyc_per_op=hw_cyc_per_ex2,
        ldtm_32x32b=ldtm_32x32b,
        ldtm_16x256b=ldtm_16x256b,
        ldtm_16x32b_split=ldtm_16x32b_split,
        sttm_16x256b=sttm_16x256b,
        ldtm_max_stat=ldtm_max_stat,
        shfl_bfly_fmnmx=shfl_bfly_fmnmx,
        credux_max_f32=credux_max_f32,
        ffma2_imad_hfma2_d1_arith=ffma2_haz_d1_arith,
        ffma2_imad_hfma2_d1_imad_mov=ffma2_haz_d1_mov,
        ffma2_imad_hfma2_d1_total=ffma2_haz_d1_arith + ffma2_haz_d1_mov,
        findings=tuple(findings),
    )


def audit_sass_text(
    text: str,
    *,
    source: str = "<memory>",
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
) -> SassAuditReport:
    """Audit raw `cubit` or `cuobjdump -sass` text against the 5 B300 silicon laws."""
    entries = parse_sass_entries(text)
    results = tuple(
        audit_parsed_entry(
            e,
            b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
            scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
        )
        for e in entries
    )
    return SassAuditReport(source=source, kernels=results)


def audit_sass_file(
    path: str | Path,
    *,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
) -> SassAuditReport:
    """Audit a `.sass` text file on disk."""
    p = Path(path)
    return audit_sass_text(
        p.read_text(encoding="utf-8", errors="replace"),
        source=str(p),
        b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
        scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
    )


def audit_cubin_file(
    cubin_path: str | Path,
    *,
    cuobjdump_bin: str | None = None,
    b2b_ex2_stall_threshold: int = 6,
    scalar_fp32_loop_threshold: int = 32,
) -> SassAuditReport:
    """Disassemble a `.cubin` or fatbin executable via `cuobjdump -sass` and audit it."""
    p = Path(cubin_path)
    if not p.is_file():
        raise FileNotFoundError(f"sass_audit_sm103a: file not found: {p}")
    tool = cuobjdump_bin or shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not os.path.isfile(tool):
        raise FileNotFoundError("sass_audit_sm103a: cuobjdump not found")
    proc = subprocess.run(
        [tool, "-sass", str(p)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sass_audit_sm103a: cuobjdump failed (rc={proc.returncode}): {proc.stderr[:300]}")
    return audit_sass_text(
        proc.stdout,
        source=str(p),
        b2b_ex2_stall_threshold=b2b_ex2_stall_threshold,
        scalar_fp32_loop_threshold=scalar_fp32_loop_threshold,
    )


def format_report_table(report: SassAuditReport) -> str:
    """Render a compact ASCII summary table of kernel metrics and findings."""
    lines = [
        f"B300 (sm_103a) SASS Audit: {report.source}",
        (
            f"{'Entry':44s} | {'Insns':5s} | {'ScFP32':6s} | {'PkFP32':6s} | "
            f"{'EX2(32/16)':10s} | {'B2B>=6':6s} | {'HW/EX2':6s} | "
            f"{'LDTM(32/256)':12s} | {'SHFL/CRD':8s} | {'FP2xHaz':7s} | {'Err/Wrn':7s}"
        ),
        "-" * 144,
    ]
    for kr in report.kernels:
        short = kr.entry if len(kr.entry) <= 44 else (kr.entry[:41] + "...")
        lines.append(
            f"{short:44s} | {kr.n_insns:5d} | {kr.scalar_fp32_loop:6d} | {kr.packed_fp32_loop:6d} | "
            f"{kr.mufu_ex2_f32:4d}/{kr.mufu_ex2_bf16_f16:<5d} | {kr.mufu_ex2_b2b_s6:6d} | "
            f"{kr.mufu_ex2_hw_cyc_per_op:6.2f} | "
            f"{kr.ldtm_32x32b:5d}/{kr.ldtm_16x256b:<6d} | "
            f"{kr.shfl_bfly_fmnmx:3d}/{kr.credux_max_f32:<4d} | "
            f"{kr.ffma2_imad_hfma2_d1_total:7d} | "
            f"{kr.error_count:3d}/{kr.warning_count:<3d}"
        )
    if report.total_findings > 0:
        lines.append("")
        lines.append(
            f"Findings ({report.total_errors} error(s), {report.total_warnings} warning(s)):"
        )
        for kr in report.kernels:
            for f in kr.findings[:25]:
                lines.append(
                    f"  [{f.severity.upper():5s}] {f.law_id} {f.entry} @ {f.location} "
                    f"({f.opcode}): {f.message}"
                )
            if len(kr.findings) > 25:
                lines.append(f"  ... ({len(kr.findings) - 25} more finding(s) in {kr.entry})")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit sm_103a SASS or cubin binaries against the 5 B300 silicon laws."
    )
    parser.add_argument("target", help="Path to a .sass text file, .cubin, or CUDA binary")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any error-level finding is detected",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit with code 1 if any error or warning finding is detected",
    )
    parser.add_argument(
        "--cuobjdump",
        default=None,
        help="Explicit path to cuobjdump when auditing a cubin or CUDA executable",
    )
    args = parser.parse_args(argv)

    target = Path(args.target)
    if target.suffix.lower() in (".sass", ".asm", ".txt"):
        report = audit_sass_file(target)
    else:
        report = audit_cubin_file(target, cuobjdump_bin=args.cuobjdump)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report_table(report))

    if args.strict_warnings and report.total_findings > 0:
        return 1
    if args.strict and report.total_errors > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
