#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""verify_glm54_kernels_cpu.py — Fail-Closed SM120 SASS/ptxas Certifier + Host C++/Python
Numerical Reference Verification Suite for GLM-5.4 Custom CUDA 13 & Cubit SASS Kernels.

100% CPU-ONLY (never touches any GPU or running Docker container!).

Checks performed (FAILS CLOSED on any violation):
  1. `ptxas -v` register, SMEM, stack-frame, and spill certification for EVERY compiled kernel:
       - 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads across ALL kernels
       - `glm54_loop_boundary_sm120`: ALL kernels strictly <= 64 registers
       - `glm54_dualbank_mla_sm120`: compact NVFP4 & Trellis-KV SMEM strictly < 48 KiB (2 CTAs/SM)
       - `glm54_dsa_indexer_topk_sm120`: SMEM strictly < 48 KiB (2 CTAs/SM)
  2. `cuobjdump -sass` instruction-level silicon-law audit (ALL 3 CUDA cubins + ALL 28 EXL3 cubins):
       - FORBIDS: `LDL`, `STL`, `ATOMS.CAST.SPIN`, `CCTL.E.RML2`, `CCTL.IVALL`, `FFMA2`,
         `MATCH.ANY`, `STG.E.EF`
       - REQUIRES:
           * `glm54_dsa_indexer_topk_sm120`: `ATOMS.POPC.INC.32 RZ` (native SM120 popc-inc, zero cliff)
             and `QMMA.16832`
           * `glm54_loop_boundary_sm120`: `MUFU.TANH` (`9.91 pJ/op`), `.SYS` PCIe IPC (`LDG.E.STRONG.SYS`, `LDG.E.128.STRONG.SYS`, `STG.E.STRONG.SYS`), and 0 `.STRONG.GPU` / `.STRONG.SM`
           * `glm54_dualbank_mla_sm120`: `HMMA.16816`, `LDSM.16`, `MUFU.EX2`, and `UTMAPF.L2.2D`
           * `exl3_sass/*_l2ef.cubin`: `0x12f00000` (`L2::evict_first`) + `HMMA.16816`
           * `exl3_sass/*_l2norm.cubin`: NO `0x12f00000` (Cycle-0 `evict_normal`) + `HMMA.16816`
  3. Compiled host C++ (`g++ -O3 -std=c++20`) + Python numerical reference tests:
       - Exact FWHT-256 orthogonality (`||H(H(x)) - x|| < 1e-6`) & 512-dim block-diagonal
         Trellis-KV Q-prologue / O-epilogue rotation equivalence (ZERO inverse FWHT in KV loop!)
       - Exact Cycle-1 Dual-Bank overlap softmax equivalence (2,048 prefix + 128 SWA preserving
         overlap double-counting + `-1` masking + `-128.0f` FTZ ex2 + Split-K `1/2/4/8` LSE combine
         vs FP64 naive concatenation; BOTH NVFP4 352 B/tok layouts + Trellis-KV 400 B/tok)
       - Exact `FLT_EPSILON` (`1.1920929e-7f`) damp-gate commit + parameter-free RMSNorm +
         `0.5*(1+tanh(0.5*z))` + fused next-layer weighted RMSNorm (`1e-5f`) + TP4/TP8 hierarchical
         inbound-pull AllReduceNorm
       - Exact MRoPE `[8, 12, 12]` 32-lane axis map `[0,1,2]*8 + [1,2]*4` + interleaved RoPE +
         exact 11-bit coarse-to-fine radix Top-2048 selection on synthetic 16,384-key inputs
         (FP32 random, heavy pivot ties > 4096, exact pivot ties, NaN/-Inf, L < 2048, and FP16)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

FORBIDDEN_SASS: list[tuple[str, str]] = [
    ("LDL",             r"\bLDL(?:\.[A-Z0-9]+)?\b"),
    ("STL",             r"\bSTL(?:\.[A-Z0-9]+)?\b"),
    ("ATOMS.CAST.SPIN", r"\bATOMS\.CAST\.SPIN\b"),
    ("CCTL.E.RML2",     r"\bCCTL\.E\.RML2\b"),
    ("CCTL.IVALL",      r"\bCCTL\.IVALL\b"),
    ("FFMA2",           r"\bFFMA2(?:\.[A-Z0-9]+)?\b"),
    ("MATCH.ANY",       r"\bMATCH\.ANY\b"),
    ("STG.E.EF",        r"\bSTG\.E\.EF\b"),
]

REQUIRED_SO_EXPORTS: dict[str, list[str]] = {
    "glm54_dualbank_mla_sm120": [
        "glm54_launch_dualbank_mla_sm120",
        "glm54_launch_dualbank_mla_strided_sm120",
    ],
    "glm54_loop_boundary_sm120": [
        "glm54_launch_loop_gate_commit_rmsnorm_sm120",
        "glm54_launch_pcie_ipc_allreduce_norm_sm120",
        "glm54_launch_pcie_ipc_allreduce_norm_graph_sm120",
        "glm54_launch_pcie_ipc_allreduce_bf16_sm120",
        "glm54_launch_hring_allreduce_bf16_sm120",
        "glm54_launch_hring_allreduce_norm_bf16_sm120",
        "glm54_pcie_ipc_alloc_arena_sm120",
        "glm54_pcie_ipc_open_peer_sm120",
        "glm54_pcie_ipc_close_peer_sm120",
        "glm54_pcie_ipc_free_arena_sm120",
    ],
    "glm54_dsa_indexer_topk_sm120": [
        "glm54_launch_dsa_radix_topk2048_sm120",
        "glm54_launch_mrope_interleave_sm120",
        "glm54_launch_dsa_indexer_mqa_32x128_sm120",
    ],
}


def _docker_prefix() -> list[str]:
    r = subprocess.run(["docker", "info"], capture_output=True)
    return ["docker"] if r.returncode == 0 else ["sudo", "-n", "docker"]


def _run_in_cuda_container(work_dir: Path, bash_cmd: str) -> subprocess.CompletedProcess[str]:
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    cmd = _docker_prefix() + [
        "run", "--rm", "--runtime", "runc", "--cpus", "16",
        "-u", uid_gid,
        "-e", "CUDA_VISIBLE_DEVICES=",
        "-e", "NVIDIA_VISIBLE_DEVICES=void",
        "-v", f"{work_dir.resolve()}:/work",
        "-w", "/work",
        "nvidia/cuda:13.0.3-devel-ubuntu24.04",
        "bash", "-c", bash_cmd,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def _short_kernel_name(mangled: str) -> str:
    # Demangle concisely for readable tables
    m = re.search(r"((?:k_)?glm54_[a-z0-9_]+)", mangled)
    base = m.group(1) if m else mangled
    # Extract template args suffix after base name
    idx = mangled.find(base)
    tail = mangled[idx + len(base):]
    # Trim parameter list `Ev...`
    ev = tail.find("Ev")
    targs = tail[:ev] if ev != -1 else tail
    return f"{base}{targs}" if targs else base


def parse_ptxas_log(log_path: Path) -> list[dict[str, Any]]:
    txt = log_path.read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for line in txt.splitlines():
        m = re.search(r"Compiling entry function '([^']+)' for '([^']+)'", line)
        if m:
            cur = {
                "mangled": m.group(1),
                "name": _short_kernel_name(m.group(1)),
                "arch": m.group(2),
                "stack": 0, "spill_stores": 0, "spill_loads": 0,
                "regs": 0, "barriers": 0, "smem": 0,
            }
            entries.append(cur)
            continue
        if cur is None:
            continue
        m_sp = re.search(r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads", line)
        if m_sp:
            cur["stack"] = int(m_sp.group(1))
            cur["spill_stores"] = int(m_sp.group(2))
            cur["spill_loads"] = int(m_sp.group(3))
            continue
        m_reg = re.search(r"Used (\d+) registers(?:, used (\d+) barriers)?", line)
        if m_reg:
            cur["regs"] = int(m_reg.group(1))
            if m_reg.group(2):
                cur["barriers"] = int(m_reg.group(2))
            m_smem = re.search(r"(\d+) bytes smem", line)
            if m_smem:
                cur["smem"] = int(m_smem.group(1))
    return entries


def audit_sass_text(sass_txt: str, label: str) -> dict[str, int]:
    # Strip header/comment noise; match only instruction lines (`/*xxxx*/ ... ;`)
    insn_lines = [ln for ln in sass_txt.splitlines() if re.match(r"^\s*/\*[0-9a-fA-F]+\*/", ln)]
    if not insn_lines:
        raise AssertionError(f"[FAIL-CLOSED] {label}: empty or unparseable SASS disassembly!")
    body = "\n".join(insn_lines)
    counts: dict[str, int] = {"_total_insns": len(insn_lines)}
    for name, pat in FORBIDDEN_SASS:
        hits = re.findall(pat, body)
        counts[name] = len(hits)
    for name, pat in [
        ("ATOMS.POPC.INC.32",    r"\bATOMS\.POPC\.INC\.32\s+RZ\b"),
        ("MUFU.TANH",            r"\bMUFU\.TANH\b"),
        ("MUFU.EX2",             r"\bMUFU\.EX2\b"),
        ("HMMA.16816",           r"\bHMMA\.16816\b"),
        ("QMMA.16832",           r"\bQMMA\.16832\b"),
        ("LDSM.16",              r"\bLDSM\.16\b"),
        ("LDSM.16.MT88.4",       r"\bLDSM\.16\.MT88\.4\b"),
        ("UTMAPF.L2.2D",         r"\bUTMAPF\.L2\.2D\b"),
        ("LDG.E.STRONG.GPU",     r"\bLDG\.E(?:\.[0-9A-Z]+)*\.STRONG\.GPU\b"),
        ("LDG.E.STRONG.SYS",     r"\bLDG\.E\.STRONG\.SYS\b"),
        ("LDG.E.128.STRONG.SYS", r"\bLDG\.E\.128\.STRONG\.SYS\b"),
        ("STG.E.STRONG.SYS",     r"\bSTG\.E\.STRONG\.SYS\b"),
        ("LDG.E.STRONG.SM",      r"\bLDG\.E(?:\.[0-9A-Z]+)*\.STRONG\.SM\b"),
        ("UMOV_L2EF_0x12f00000", r"\bUMOV\s+UR7,\s*0x12f00000\b"),
    ]:
        counts[name] = len(re.findall(pat, body))
    return counts


def _audit_exl3_remediations(kernels_dir: Path, exl3_dir: Path, failures: list[str]) -> None:
    print("\n" + "=" * 108)
    print("PART 2B: EXL3 STRUCTURAL REMEDIATION, MANIFEST & PORTABILITY AUDIT (P0-1..P0-4, P0-6, P0-13)")
    print("=" * 108)

    # P0-13: Zero hardcoded legacy absolute paths in any source or build metadata file inside kernels/
    forbidden_prefix = "/" + "k3/"
    k3_hits: list[str] = []
    scan_files = [
        p for p in sorted(kernels_dir.iterdir())
        if p.is_file() and p.suffix in (".py", ".cu", ".cpp", ".h", ".hpp", "") and p.name != ".DS_Store"
    ]
    for meta_p in (exl3_dir / "manifest.json", exl3_dir / "SHA256SUMS"):
        if meta_p.is_file():
            scan_files.append(meta_p)
    for p in scan_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if forbidden_prefix in txt:
            k3_hits.append(p.name)
    if k3_hits:
        failures.append(f"[P0-13] Hardcoded {forbidden_prefix!r} path found in: {k3_hits}")
    else:
        print(f"[PASS] P0-13: 0 hardcoded {forbidden_prefix!r} paths across all kernel sources & manifest artifacts")

    # P0-6: Verify broken bit-84 UTMAPF.L2.2D.GATHER4 patch anchor removed from MLA kernel
    mla_cu = (kernels_dir / "glm54_dualbank_mla_sm120.cu").read_text(encoding="utf-8")
    if "GLM54_UTMAPF_L2_2D_GATHER4_ANCHOR" in mla_cu or "hi |= 0x00100000" in mla_cu:
        failures.append("[P0-6] Broken bit-84 UTMAPF.L2.2D.GATHER4 anchor still present in glm54_dualbank_mla_sm120.cu!")
    else:
        print("[PASS] P0-6:  Broken bit-84 UTMAPF.L2.2D.GATHER4 patch anchor cleanly removed")

    # P0-4: Verify manifest.json & SHA256SUMS + all dn canons use 256 threads
    manifest_p = exl3_dir / "manifest.json"
    sha_p = exl3_dir / "SHA256SUMS"
    required_keys = {"cubin", "entry", "block_threads", "smem_bytes", "k", "n", "bits", "mode", "l2_policy"}
    if not manifest_p.is_file() or not sha_p.is_file():
        failures.append(f"[P0-4] Missing manifest.json or SHA256SUMS under {exl3_dir}")
        return
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    canons = manifest.get("canons", [])
    if len(canons) != 28:
        failures.append(f"[P0-4] manifest.json expected 28 canons, got {len(canons)}")
    sha_map: dict[str, str] = {}
    for ln in sha_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, fname = ln.split()
            sha_map[fname] = h
    for c in canons:
        missing = required_keys - set(c.keys())
        if missing:
            failures.append(f"[P0-4] manifest entry {c.get('entry')} missing keys: {sorted(missing)}")
        cubin_p = exl3_dir / c["cubin"]
        if not cubin_p.is_file():
            failures.append(f"[P0-4] manifest cubin missing on disk: {cubin_p}")
        else:
            actual_h = hashlib.sha256(cubin_p.read_bytes()).hexdigest()
            if sha_map.get(c["cubin"]) != actual_h or c.get("sha256") != actual_h:
                failures.append(f"[P0-4] SHA256 mismatch for {c['cubin']}")
        if c.get("mode") == "moe-m8" and c.get("dir") == "dn":
            if c.get("block_threads") != 256:
                failures.append(
                    f"[P0-4] moe-m8 dn canon {c['entry']} has block_threads={c.get('block_threads')} (expected 256!)"
                )
    print(f"[PASS] P0-4:  manifest.json certified ({len(canons)} canons, SHA256 verified, ALL moe-m8 dn = 256t)")

    # P0-1, P0-2, P0-3 structural checks directly on disassembled cuobjdump SASS!
    moe_m8_dumps = sorted(exl3_dir.glob("glm54_moe_[ud]k*_m8g_*.cuobjdump.sass"))
    moe_up_dumps = [p for p in moe_m8_dumps if "_uk" in p.name]
    moe_dn_dumps = [p for p in moe_m8_dumps if "_dk" in p.name]
    k3_dumps = sorted(exl3_dir.glob("glm54_moe_[ud]k3_m8g_*.cuobjdump.sass"))
    x4c_dumps = sorted(exl3_dir.glob("glm54_moe_x4c_*.cuobjdump.sass"))
    if (
        len(moe_m8_dumps) != 14
        or len(moe_up_dumps) != 7
        or len(moe_dn_dumps) != 7
        or len(k3_dumps) != 4
        or len(x4c_dumps) != 8
    ):
        failures.append(
            f"[EXL3-COUNT] Unexpected moe counts: moe_m8={len(moe_m8_dumps)} up={len(moe_up_dumps)} "
            f"dn={len(moe_dn_dumps)} k3={len(k3_dumps)} x4c={len(x4c_dumps)}"
        )

    # P0-1: R15 != R18 in all 12 moe-m8 epilogues (and R1 != R2 in all 12 guards)
    for dp in moe_m8_dumps:
        txt = dp.read_text(encoding="utf-8")
        name = dp.name.replace(".cuobjdump.sass", "")
        # Epilogue follows BAR.SYNC.DEFER_BLOCKING
        bar_idx = txt.find("BAR.SYNC.DEFER_BLOCKING")
        if bar_idx == -1:
            failures.append(f"[P0-1] {name}: missing BAR.SYNC.DEFER_BLOCKING")
            continue
        guard_txt = txt[:bar_idx]
        epi_txt = txt[bar_idx:]
        if not re.search(r"\bS2R\s+R15,\s*SR_CTAID\.X\b", epi_txt):
            failures.append(f"[P0-1] {name}: epilogue missing `S2R R15, SR_CTAID.X`!")
        if re.search(r"\bS2R\s+R18,\s*SR_CTAID\.X\b", epi_txt):
            failures.append(f"[P0-1] {name}: epilogue clobbers R18 via `S2R R18, SR_CTAID.X`!")
        if not re.search(r"\bSHF\.R\.U32\.HI\s+R18,\s*RZ,\s*0x[0-9a-fA-F]+,\s*R15\b", epi_txt):
            failures.append(f"[P0-1] {name}: epilogue missing `SHF.R.U32.HI R18, RZ, ..., R15`!")
        if not (re.search(r"\bIMAD\s+R19,\s*R18,\s*[^,]+,\s*R15\b", epi_txt) or
                re.search(r"\bLOP3\.LUT\s+R19,\s*R15,", epi_txt)):
            failures.append(f"[P0-1] {name}: epilogue missing R19 derivation from R15!")
        if not re.search(r"\bS2R\s+R1,\s*SR_CTAID\.X\b", guard_txt):
            failures.append(f"[P0-1/2] {name}: guard missing distinct `S2R R1, SR_CTAID.X`!")
    print(f"[PASS] P0-1:  All {len(moe_m8_dumps)} moe-m8 epilogues use distinct R15 -> (R18, R19) (0 R18 clobbers)")

    # P0-2: slot >> 1 present in all 6 moe-m8 up guards BEFORE SHF.L.U32 R2, R2, 0x5, RZ
    for dp in moe_up_dumps:
        txt = dp.read_text(encoding="utf-8")
        name = dp.name.replace(".cuobjdump.sass", "")
        exit_idx = txt.find("@P0 EXIT")
        guard_head = txt[:exit_idx] if exit_idx != -1 else txt[:1500]
        m_shr = re.search(r"\bSHF\.R\.U32\.HI\s+R2,\s*RZ,\s*0x1,\s*R2\b", guard_head)
        m_shl = re.search(r"\bSHF\.L\.U32\s+R2,\s*R2,\s*0x5,\s*RZ\b", guard_head)
        if not m_shr or not m_shl or m_shr.start() >= m_shl.start():
            failures.append(f"[P0-2] {name}: missing `slot >> 1` (`SHF.R.U32.HI R2, RZ, 0x1, R2`) before `SHF.L.U32 R2, R2, 0x5, RZ`!")
    for dp in moe_dn_dumps:
        txt = dp.read_text(encoding="utf-8")
        name = dp.name.replace(".cuobjdump.sass", "")
        exit_idx = txt.find("@P0 EXIT")
        guard_head = txt[:exit_idx] if exit_idx != -1 else txt[:1500]
        if re.search(r"\bSHF\.R\.U32\.HI\s+R2,\s*RZ,\s*0x1,\s*R2\b", guard_head):
            failures.append(f"[P0-2] {name}: unexpected `slot >> 1` shift in `dn` guard!")
    print(f"[PASS] P0-2:  All {len(moe_up_dumps)} moe-m8 `up` guards shift `slot >> 1` before `* 32B` (0 OOB row_map)")

    # P0-3: @!P4 MOV R1, RZ in all 4 K=3 cubins (and all 18 moe-m8 + dense-splitk cubins), 0 negative step-back
    non_x4c_dumps = sorted(
        p for p in exl3_dir.glob("*.cuobjdump.sass") if "_x4c_" not in p.name
    )
    for dp in non_x4c_dumps:
        txt = dp.read_text(encoding="utf-8")
        name = dp.name.replace(".cuobjdump.sass", "")
        if not re.search(r"@!P4\s+MOV\s+R1,\s*RZ\b", txt):
            failures.append(f"[P0-3] {name}: missing `@!P4 MOV R1, RZ` dummy-lane offset clamp!")
        if re.search(r"@!P4\s+IADD3\s+R1,", txt):
            failures.append(f"[P0-3] {name}: forbidden negative step-back `@!P4 IADD3 R1, ...` still present!")
    print(f"[PASS] P0-3:  All {len(k3_dumps)} K=3 cubins (and all {len(non_x4c_dumps)} non-x4c canons) emit `@!P4 MOV R1, RZ` (0 +4GiB wrap)")

    # Also verify assert item_r != slot_r exists inside gen_glm54_exl3_sass.py
    gen_src = (kernels_dir / "gen_glm54_exl3_sass.py").read_text(encoding="utf-8")
    if "assert item_r != slot_r" not in gen_src:
        failures.append("[P0-1] gen_glm54_exl3_sass.py missing `assert item_r != slot_r` in slot_group_items()!")
    else:
        print("[PASS] P0-1:  `assert item_r != slot_r` invariant verified in slot_group_items()")


def audit_all_kernels(build_dir: Path) -> None:
    modules = [
        "glm54_dualbank_mla_sm120",
        "glm54_loop_boundary_sm120",
        "glm54_dsa_indexer_topk_sm120",
    ]
    failures: list[str] = []

    print("=" * 108)
    print("PART 1: PTXAS -V REGISTER / SMEM / SPILL CERTIFICATION (sm_120a)")
    print("=" * 108)
    print(f"{'Module':28s} {'Kernel Variant':44s} {'Regs':>4s} {'SMEM(B)':>8s} {'Stack':>5s} {'StSp':>5s} {'LdSp':>5s}")
    print("-" * 108)

    total_cuda_kernels = 0
    for mod in modules:
        log_p = build_dir / f"{mod}.ptxas.log"
        if not log_p.is_file():
            failures.append(f"Missing ptxas log: {log_p}")
            continue
        entries = parse_ptxas_log(log_p)
        if not entries:
            failures.append(f"No compiled entries found in {log_p}")
            continue
        for e in entries:
            total_cuda_kernels += 1
            print(f"{mod:28s} {e['name'][:44]:44s} {e['regs']:4d} {e['smem']:8d} {e['stack']:5d} {e['spill_stores']:5d} {e['spill_loads']:5d}")
            if e["spill_stores"] > 0 or e["spill_loads"] > 0 or e["stack"] > 0:
                failures.append(
                    f"[SPILL] {mod}::{e['name']}: stack={e['stack']} st={e['spill_stores']} ld={e['spill_loads']}"
                )
            if mod == "glm54_loop_boundary_sm120" and e["regs"] > 64:
                failures.append(f"[REG-CAP] {mod}::{e['name']}: {e['regs']} regs > 64!")
            if mod == "glm54_dualbank_mla_sm120" and e["smem"] >= 49152:
                failures.append(f"[SMEM-CAP] {mod}::{e['name']}: static smem {e['smem']} >= 48 KiB!")
            if mod == "glm54_dsa_indexer_topk_sm120" and e["smem"] >= 49152:
                failures.append(f"[SMEM-CAP] {mod}::{e['name']}: static smem {e['smem']} >= 48 KiB!")

    print(f"Total certified CUDA 13 SM120 entry points: {total_cuda_kernels}\n")

    print("=" * 108)
    print("PART 2: CUOBJDUMP -SASS & NM -D FAIL-CLOSED SILICON-LAW AUDIT (CUBIN + .SO + CUBIT EXL3)")
    print("=" * 108)

    for mod in modules:
        for rel in (f"{mod}.cubin", f"{mod}.fatbin", f"{mod}.o", f"{mod}.sass",
                    f"lib{mod}.so", f"lib{mod}.so.sass", f"lib{mod}.so.nm"):
            p = build_dir / rel
            if not p.is_file() or p.stat().st_size == 0:
                failures.append(f"Missing or empty artifact: {p}")

        # Verify nm -D exported locked C ABI symbols in lib<mod>.so
        nm_p = build_dir / f"lib{mod}.so.nm"
        if nm_p.is_file():
            nm_txt = nm_p.read_text(encoding="utf-8")
            exported = set(re.findall(r"^[0-9a-fA-F]+\s+T\s+(\S+)$", nm_txt, flags=re.MULTILINE))
            for sym in REQUIRED_SO_EXPORTS[mod]:
                if sym not in exported:
                    failures.append(f"[ABI-MISSING] lib{mod}.so missing exported symbol `{sym}` (got {sorted(exported)})")
            print(f"[ABI ] lib{mod}.so exports: {', '.join(sorted(exported))}")

        # Audit BOTH .cubin SASS and .so SASS!
        for tag, sass_p in ((f"{mod}.cubin", build_dir / f"{mod}.sass"),
                            (f"lib{mod}.so", build_dir / f"lib{mod}.so.sass")):
            if not sass_p.is_file():
                continue
            c = audit_sass_text(sass_p.read_text(encoding="utf-8"), tag)
            for fname, _ in FORBIDDEN_SASS:
                if c[fname] > 0:
                    failures.append(f"[FORBIDDEN] {tag}: emitted {c[fname]}x {fname}!")

            if mod == "glm54_dsa_indexer_topk_sm120":
                if c["ATOMS.POPC.INC.32"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit ATOMS.POPC.INC.32 RZ!")
                if c["QMMA.16832"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit QMMA.16832!")
            elif mod == "glm54_loop_boundary_sm120":
                if c["MUFU.TANH"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit MUFU.TANH!")
                if c["LDG.E.STRONG.SYS"] == 0 or c["LDG.E.128.STRONG.SYS"] == 0 or c["STG.E.STRONG.SYS"] == 0:
                    failures.append(f"[MISSING-P0-9] {tag}: failed to emit .SYS PCIe IPC loads/stores!")
                if c["LDG.E.STRONG.GPU"] > 0:
                    failures.append(f"[P0-9] {tag}: emitted {c['LDG.E.STRONG.GPU']}x forbidden .STRONG.GPU scope mismatch!")
                if c["LDG.E.STRONG.SM"] > 0:
                    failures.append(f"[P0-9] {tag}: emitted {c['LDG.E.STRONG.SM']}x .STRONG.SM local loads!")
            elif mod == "glm54_dualbank_mla_sm120":
                if c["HMMA.16816"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit HMMA.16816!")
                if c["LDSM.16"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit LDSM.16!")
                if c["LDSM.16.MT88.4"] == 0:
                    failures.append(f"[MISSING-TP8] {tag}: failed to emit LDSM.16.MT88.4 for transposed H_LOCAL=8 PV!")
                if c["MUFU.EX2"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit MUFU.EX2!")
                if c["UTMAPF.L2.2D"] == 0:
                    failures.append(f"[MISSING] {tag}: failed to emit UTMAPF.L2.2D!")
                # Verify exact 2x HMMA.16816 reduction for TP8 (H_LOCAL=8) vs TP4 (H_LOCAL=16)
                sass_full = sass_p.read_text(encoding="utf-8")
                h8_hmma = h16_hmma = None
                for fn_blk in sass_full.split("Function : ")[1:]:
                    hdr = fn_blk.splitlines()[0]
                    if "ILNS_8KvFormatE0ELNS_11Nvfp4LayoutE0ELi8ELb0ELb0" in hdr:
                        h8_hmma = len(re.findall(r"\bHMMA\.16816\b", fn_blk))
                    elif "ILNS_8KvFormatE0ELNS_11Nvfp4LayoutE0ELi16ELb0ELb0" in hdr:
                        h16_hmma = len(re.findall(r"\bHMMA\.16816\b", fn_blk))
                if h8_hmma is None or h16_hmma is None or h8_hmma * 2 != h16_hmma:
                    failures.append(
                        f"[TP8-HMMA] {tag}: expected transposed H=8 HMMA.16816 ({h8_hmma}) == 0.5 * H=16 ({h16_hmma})!"
                    )

            print(
                f"[PASS] {tag:34s} insns={c['_total_insns']:5d} | "
                f"LDL={c['LDL']} STL={c['STL']} SPIN={c['ATOMS.CAST.SPIN']} CCTL={c['CCTL.IVALL']+c['CCTL.E.RML2']} "
                f"MATCH={c['MATCH.ANY']} FFMA2={c['FFMA2']} | "
                f"HMMA={c['HMMA.16816']:3d} QMMA={c['QMMA.16832']:2d} POPC={c['ATOMS.POPC.INC.32']:2d} "
                f"TANH={c['MUFU.TANH']:2d} EX2={c['MUFU.EX2']:3d} UTMAPF={c['UTMAPF.L2.2D']:2d} "
                f"LDG.SYS={c['LDG.E.STRONG.SYS']+c['LDG.E.128.STRONG.SYS']:2d} GPU={c['LDG.E.STRONG.GPU']}"
            )

    exl3_dir = build_dir / "exl3_sass"
    exl3_dumps = sorted(exl3_dir.glob("*.cuobjdump.sass"))
    if not exl3_dumps:
        failures.append(f"No disassembled Cubit EXL3 SASS dumps found in {exl3_dir}")
    for dp in exl3_dumps:
        name = dp.name.replace(".cuobjdump.sass", "")
        c = audit_sass_text(dp.read_text(encoding="utf-8"), name)
        for fname, _ in FORBIDDEN_SASS:
            if c[fname] > 0:
                failures.append(f"[FORBIDDEN-EXL3] {name}: emitted {c[fname]}x {fname}!")
        if c["HMMA.16816"] == 0:
            failures.append(f"[MISSING-EXL3] {name}: failed to emit HMMA.16816!")
        if name.endswith("_l2ef") and c["UMOV_L2EF_0x12f00000"] == 0:
            failures.append(f"[MISSING-EXL3] {name}: expected L2::evict_first UMOV UR7, 0x12f00000!")
        if name.endswith("_l2norm") and c["UMOV_L2EF_0x12f00000"] > 0:
            failures.append(f"[UNEXPECTED-EXL3] {name}: Cycle-0 l2norm canon must NOT set 0x12f00000!")
        print(
            f"[PASS] {name:46s} insns={c['_total_insns']:4d} | "
            f"LDL={c['LDL']} STL={c['STL']} STG.EF={c['STG.E.EF']} | "
            f"HMMA.16816={c['HMMA.16816']:3d} L2EF_UR7={c['UMOV_L2EF_0x12f00000']}"
        )

    _audit_exl3_remediations(build_dir.parent, exl3_dir, failures)

    if failures:
        print("\n[FAIL-CLOSED] STATIC CERTIFICATION FAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        raise SystemExit(1)
    print(f"\n[CERTIFIED] ALL {total_cuda_kernels} CUDA 13 kernels (cubin+.so) + {len(exl3_dumps)} Cubit EXL3 canons PASSED 100% fail-closed audit!\n")


# ---------------------------------------------------------------------------
# PART 3: Standalone Host C++20 Numerical Reference Test Harness
# ---------------------------------------------------------------------------
CPP_REF_TEST = r'''
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static inline uint32_t float_as_u32(float x) {
    uint32_t u; std::memcpy(&u, &x, 4); return u;
}
static inline float u32_as_float(uint32_t u) {
    float x; std::memcpy(&x, &u, 4); return x;
}
static inline float bf16_round(float x) {
    uint32_t u = float_as_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return u32_as_float(u & 0xFFFF0000u);
}

// Exact normalized Sylvester FWHT-256 (H_256 / 16) matching fwht256_cta / fwht256_warp_reg8
static void fwht256_cpu(float* v) {
    for (int stride = 1; stride <= 128; stride <<= 1) {
        for (int base = 0; base < 256; base += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                float a = v[base + j];
                float b = v[base + j + stride];
                v[base + j]          = a + b;
                v[base + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) v[i] *= 0.0625f;
}

// Exact E2M1 (NVFP4) 4-bit decode table: sign * {0, 0.5, 1, 1.5, 2, 3, 4, 6}
static float decode_e2m1(uint8_t nib) {
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}

// Exact FP8 E4M3 (IEEE-like, bias=7, no inf, 0x7f/0xff=NaN) decode
static float decode_e4m3(uint8_t b, bool unsigned_ue4m3 = false) {
    if (unsigned_ue4m3) b &= 0x7Fu;
    int sgn = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    float val;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(man), -9);
    } else {
        val = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    }
    return sgn ? -val : val;
}

// Exact FP16 (IEEE-754 binary16) encode/decode for Trellis-KV LUT & RMS scale + FP16 Top-K
static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    if (e == 0) {
        if (m == 0) return u32_as_float(s);
        float v = std::ldexp(static_cast<float>(m), -24);
        return s ? -v : v;
    }
    if (e == 31) {
        return u32_as_float(s | 0x7F800000u | (m << 13));
    }
    return u32_as_float(s | ((e + 112u) << 23) | (m << 13));
}
static uint16_t f32_to_fp16(float x) {
    uint32_t u = float_as_u32(x);
    uint16_t s = (uint16_t)((u >> 16) & 0x8000u);
    int e = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        return (uint16_t)(s | 0x7C00u | (m ? 0x0200u : 0u));
    }
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)(m >> 13));
}

// Exact 12-bit trellis decoder (256 dims from 128 code bytes + 4-byte side word)
static void decode_trellis256_cpu(const uint8_t* code128, uint32_t side_word, const float* lut4096, float* out256) {
    uint32_t prev_byte = side_word & 0xFFu;
    uint16_t sc_bits = (uint16_t)((side_word >> 8) & 0xFFFFu);
    float scale = fp16_to_f32(sc_bits);
    const uint32_t* wptr = reinterpret_cast<const uint32_t*>(code128);
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t cur = wptr[lane];
        uint32_t pb = (lane == 0) ? prev_byte : (wptr[lane - 1] >> 24);
        uint64_t win = ((uint64_t)cur << 8) | (uint64_t)pb;
        for (int j = 0; j < 8; ++j) {
            uint32_t st = (uint32_t)(win >> (4 * j)) & 0xFFFu;
            out256[lane * 8 + j] = lut4096[st] * scale;
        }
    }
}

// Exact RD9 §3.3 FTZ ex2 with |x| >= 128 early-out
static float ex2_ftz_cpu(float x) {
    if (x <= -128.0f) return 0.0f;
    return std::exp2(x);
}

// Exact order-preserving radix keys matching k_glm54_dsa_radix_topk2048_sm120
static uint32_t fp32_to_ordered(float v) {
    uint32_t b = float_as_u32(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    uint32_t mask = (uint32_t)(-(int32_t)(b >> 31)) | 0x80000000u;
    return b ^ mask;
}
static uint32_t fp16_to_ordered(uint16_t h) {
    uint32_t b = h;
    if ((b & 0x7FFFu) > 0x7C00u) return 0u;
    uint32_t mask = (b & 0x8000u) ? 0xFFFFu : 0x8000u;
    return (b ^ mask) & 0xFFFFu;
}

static void find_pivot_desc_cpu(const uint32_t* hist, int nbins, uint32_t target_k,
                                uint32_t& out_b, uint32_t& out_rem, uint32_t& out_eq) {
    uint32_t run = 0;
    for (int bin = nbins - 1; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if (run + c >= target_k) {
            out_b = (uint32_t)bin;
            out_rem = target_k - run;
            out_eq = c;
            return;
        }
        run += c;
    }
    assert(false && "pivot not found");
}

// Exact CPU mirror of k_glm54_dsa_radix_topk2048_sm120<float> (including SMEM cap=4096 fallback!)
static std::vector<int32_t> radix_topk2048_fp32_cpu(const std::vector<float>& scores, int L) {
    constexpr int K = 2048;
    constexpr int kSmemCandCap = 4096;
    std::vector<int32_t> out(K, -1);
    if (L <= K) {
        for (int i = 0; i < L; ++i) out[i] = i;
        return out;
    }
    uint32_t hist1[2048] = {};
    for (int i = 0; i < L; ++i) hist1[fp32_to_ordered(scores[i]) >> 21]++;
    uint32_t b1, rem1, eq1;
    find_pivot_desc_cpu(hist1, 2048, K, b1, rem1, eq1);

    int out_cnt = 0;
    if (rem1 == eq1) {
        for (int i = 0; i < L; ++i) {
            if ((fp32_to_ordered(scores[i]) >> 21) >= b1) out[out_cnt++] = i;
        }
        assert(out_cnt == K);
        return out;
    }

    bool use_cand = (eq1 <= (uint32_t)kSmemCandCap);
    uint32_t hist2[2048] = {};
    std::vector<uint32_t> cand_k;
    std::vector<int32_t> cand_i;
    for (int i = 0; i < L; ++i) {
        uint32_t k = fp32_to_ordered(scores[i]);
        uint32_t t11 = k >> 21;
        if (t11 > b1) out[out_cnt++] = i;
        else if (t11 == b1) {
            hist2[(k >> 10) & 0x7FFu]++;
            if (use_cand) { cand_k.push_back(k); cand_i.push_back(i); }
        }
    }
    uint32_t b2, rem2, eq2;
    find_pivot_desc_cpu(hist2, 2048, rem1, b2, rem2, eq2);
    uint32_t pfx2 = (b1 << 11) | b2;

    if (use_cand) {
        if (rem2 == eq2) {
            for (size_t i = 0; i < cand_k.size(); ++i)
                if (((cand_k[i] >> 10) & 0x7FFu) >= b2) out[out_cnt++] = cand_i[i];
            assert(out_cnt == K);
            return out;
        }
        uint32_t hist3[1024] = {};
        for (size_t i = 0; i < cand_k.size(); ++i) {
            uint32_t m11 = (cand_k[i] >> 10) & 0x7FFu;
            if (m11 > b2) out[out_cnt++] = cand_i[i];
            else if (m11 == b2) hist3[cand_k[i] & 0x3FFu]++;
        }
        uint32_t b3, rem3, eq3;
        find_pivot_desc_cpu(hist3, 1024, rem2, b3, rem3, eq3);
        uint32_t target_key = (pfx2 << 10) | b3;
        uint32_t tie_cnt = 0;
        for (size_t i = 0; i < cand_k.size(); ++i) {
            if ((cand_k[i] >> 10) == pfx2) {
                if ((cand_k[i] & 0x3FFu) > b3) out[out_cnt++] = cand_i[i];
                else if (cand_k[i] == target_key && tie_cnt < rem3) {
                    out[out_cnt++] = cand_i[i];
                    tie_cnt++;
                }
            }
        }
    } else {
        uint32_t hist3[1024] = {};
        for (int i = 0; i < L; ++i) {
            uint32_t k = fp32_to_ordered(scores[i]);
            if ((k >> 21) == b1) {
                uint32_t k22 = k >> 10;
                if (k22 > pfx2) out[out_cnt++] = i;
                else if (k22 == pfx2) hist3[k & 0x3FFu]++;
            }
        }
        uint32_t b3, rem3, eq3;
        find_pivot_desc_cpu(hist3, 1024, rem2, b3, rem3, eq3);
        uint32_t target_key = (pfx2 << 10) | b3;
        uint32_t tie_cnt = 0;
        for (int i = 0; i < L; ++i) {
            uint32_t k = fp32_to_ordered(scores[i]);
            if ((k >> 10) == pfx2) {
                if ((k & 0x3FFu) > b3) out[out_cnt++] = i;
                else if (k == target_key && tie_cnt < rem3) {
                    out[out_cnt++] = i;
                    tie_cnt++;
                }
            }
        }
    }
    assert(out_cnt == K);
    return out;
}

static std::vector<int32_t> radix_topk2048_fp16_cpu(const std::vector<uint16_t>& scores, int L) {
    constexpr int K = 2048;
    std::vector<int32_t> out(K, -1);
    uint32_t hist1[2048] = {};
    for (int i = 0; i < L; ++i) hist1[fp16_to_ordered(scores[i]) >> 5]++;
    uint32_t b1, rem1, eq1;
    find_pivot_desc_cpu(hist1, 2048, K, b1, rem1, eq1);
    int out_cnt = 0;
    uint32_t hist2[32] = {};
    for (int i = 0; i < L; ++i) {
        uint32_t k = fp16_to_ordered(scores[i]);
        if ((k >> 5) > b1) out[out_cnt++] = i;
        else if ((k >> 5) == b1) hist2[k & 0x1Fu]++;
    }
    uint32_t b2, rem2, eq2;
    find_pivot_desc_cpu(hist2, 32, rem1, b2, rem2, eq2);
    uint32_t target_key = (b1 << 5) | b2;
    uint32_t tie_cnt = 0;
    for (int i = 0; i < L; ++i) {
        uint32_t k = fp16_to_ordered(scores[i]);
        if ((k >> 5) == b1) {
            if (k > target_key) out[out_cnt++] = i;
            else if (k == target_key && tie_cnt < rem2) {
                out[out_cnt++] = i;
                tie_cnt++;
            }
        }
    }
    assert(out_cnt == K);
    return out;
}

// ---------------------------------------------------------------------------
// Test 1: FWHT-256 Orthogonality & 400B Trellis-KV Q-Prologue / O-Epilogue Equivalence
// ---------------------------------------------------------------------------
static void test_fwht256_and_trellis() {
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    double max_inv_err = 0.0;
    double max_dot_err = 0.0;
    for (int t = 0; t < 64; ++t) {
        float x[256], y[256], hx[256], hy[256], hhx[256];
        double dot_orig = 0.0, dot_rot = 0.0;
        for (int i = 0; i < 256; ++i) {
            x[i] = nd(rng); y[i] = nd(rng);
            hx[i] = x[i]; hy[i] = y[i];
            dot_orig += (double)x[i] * y[i];
        }
        fwht256_cpu(hx);
        fwht256_cpu(hy);
        for (int i = 0; i < 256; ++i) {
            hhx[i] = hx[i];
            dot_rot += (double)hx[i] * hy[i];
        }
        fwht256_cpu(hhx);
        for (int i = 0; i < 256; ++i) {
            max_inv_err = std::max(max_inv_err, std::fabs((double)hhx[i] - (double)x[i]));
        }
        max_dot_err = std::max(max_dot_err, std::fabs(dot_rot - dot_orig));
    }
    assert(max_inv_err < 1e-6);
    assert(max_dot_err < 1e-4);

    // Full 400 B/tok L=12 Trellis-KV attention equivalence (Q-prologue + O-epilogue vs unrotated KV loop!)
    std::vector<float> lut(4096);
    for (int i = 0; i < 4096; ++i) lut[i] = fp16_to_f32(f32_to_fp16(nd(rng) * 0.5f));

    constexpr int NKEYS = 2176;  // 2048 prefix + 128 SWA
    std::vector<uint8_t> rows(NKEYS * 400);
    std::uniform_int_distribution<int> bd(0, 255);
    for (int k = 0; k < NKEYS; ++k) {
        uint8_t* r = &rows[k * 400];
        for (int i = 0; i < 256; ++i) r[i] = (uint8_t)bd(rng);
        uint16_t sc0 = f32_to_fp16(0.25f + 0.05f * (k % 7));
        uint16_t sc1 = f32_to_fp16(0.30f + 0.04f * (k % 5));
        uint32_t side0 = ((uint32_t)bd(rng) & 0xFFu) | ((uint32_t)sc0 << 8);
        uint32_t side1 = ((uint32_t)bd(rng) & 0xFFu) | ((uint32_t)sc1 << 8);
        std::memcpy(r + 256, &side0, 4);
        std::memcpy(r + 260, &side1, 4);
        std::memset(r + 264, 0, 8);
        uint16_t* rope = reinterpret_cast<uint16_t*>(r + 272);
        for (int i = 0; i < 64; ++i) {
            float rv = bf16_round(nd(rng) * 0.25f);
            rope[i] = (uint16_t)(float_as_u32(rv) >> 16);
        }
    }

    float q_nope[512], q_rope[64], q_rot[512];
    for (int i = 0; i < 512; ++i) { q_nope[i] = nd(rng) * 0.25f; q_rot[i] = q_nope[i]; }
    for (int i = 0; i < 64; ++i)  { q_rope[i] = nd(rng) * 0.25f; }
    fwht256_cpu(q_rot);
    fwht256_cpu(q_rot + 256);

    const float sm_scale = 1.0f / std::sqrt(576.0f);
    // Method A: Kernel path (rotate Q once, stay in rotated space for all 2176 keys, un-rotate O once!)
    std::vector<double> scores_a(NKEYS), scores_b(NKEYS);
    std::vector<std::vector<float>> kv_rot(NKEYS, std::vector<float>(512));
    std::vector<std::vector<float>> kv_unrot(NKEYS, std::vector<float>(512));

    for (int k = 0; k < NKEYS; ++k) {
        const uint8_t* r = &rows[k * 400];
        uint32_t side0, side1;
        std::memcpy(&side0, r + 256, 4);
        std::memcpy(&side1, r + 260, 4);
        decode_trellis256_cpu(r,       side0, lut.data(), kv_rot[k].data());
        decode_trellis256_cpu(r + 128, side1, lut.data(), kv_rot[k].data() + 256);
        kv_unrot[k] = kv_rot[k];
        fwht256_cpu(kv_unrot[k].data());
        fwht256_cpu(kv_unrot[k].data() + 256);

        double da = 0.0, db = 0.0;
        for (int i = 0; i < 512; ++i) {
            da += (double)q_rot[i] * kv_rot[k][i];
            db += (double)q_nope[i] * kv_unrot[k][i];
        }
        const uint16_t* rope = reinterpret_cast<const uint16_t*>(r + 272);
        for (int i = 0; i < 64; ++i) {
            float rv = u32_as_float((uint32_t)rope[i] << 16);
            da += (double)q_rope[i] * rv;
            db += (double)q_rope[i] * rv;
        }
        scores_a[k] = da * sm_scale;
        scores_b[k] = db * sm_scale;
    }

    auto softmax_out = [&](const std::vector<double>& sc, const std::vector<std::vector<float>>& vals, float* out) {
        double mx = -1e30;
        for (double v : sc) mx = std::max(mx, v);
        double den = 0.0;
        std::vector<double> acc(512, 0.0);
        for (int k = 0; k < NKEYS; ++k) {
            double p = std::exp(sc[k] - mx);
            den += p;
            for (int i = 0; i < 512; ++i) acc[i] += p * vals[k][i];
        }
        for (int i = 0; i < 512; ++i) out[i] = (float)(acc[i] / den);
    };

    float out_a[512], out_b[512];
    softmax_out(scores_a, kv_rot, out_a);
    fwht256_cpu(out_a);
    fwht256_cpu(out_a + 256);
    softmax_out(scores_b, kv_unrot, out_b);

    double max_o_err = 0.0;
    for (int i = 0; i < 512; ++i) max_o_err = std::max(max_o_err, std::fabs((double)out_a[i] - (double)out_b[i]));
    assert(max_o_err < 1e-5);
    std::printf("[PASS] Test 1 (FWHT-256 + 400B Trellis-KV Q/O rotation): max||H(H(x))-x||=%.2e, max|dot_err|=%.2e, max|O_rot_err|=%.2e\n",
                max_inv_err, max_dot_err, max_o_err);
}

// ---------------------------------------------------------------------------
// Test 2: Dual-Bank Cycle-1 Overlap Softmax + NVFP4 Both Layouts + Split-K Combine
// ---------------------------------------------------------------------------
static void test_dualbank_overlap_and_nvfp4() {
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // Check UE4M3 bit-7 mask (RD9 §2.2: 0xB8 == 0x38 == +1.0f), both 352B NVFP4 offsets,
    // AND exact P0-5 nvfp4_latent_global_scale auto-default (1.0f upstream, 2^-6 = 0.015625f local)!
    assert(std::fabs(decode_e4m3(0xB8, true) - 1.0f) == 0.0f);
    assert(std::fabs(decode_e4m3(0x38, true) - 1.0f) == 0.0f);
    assert(std::fabs(decode_e4m3(0xFE, true) - 448.0f) == 0.0f);

    auto resolve_nvfp4_global_scale = [](int nvfp4_layout, float req_scale) -> float {
        if (req_scale > 0.0f) return req_scale;
        return (nvfp4_layout == 1) ? 0.015625f : 1.0f;  // 2^-6 for LOCAL_SCALE256_ROPE288
    };
    assert(resolve_nvfp4_global_scale(0, 0.0f) == 1.0f);
    assert(resolve_nvfp4_global_scale(0, -1.0f) == 1.0f);
    assert(resolve_nvfp4_global_scale(1, 0.0f) == 0.015625f);
    assert(resolve_nvfp4_global_scale(1, -2.0f) == 0.015625f);
    assert(resolve_nvfp4_global_scale(1, 0.03125f) == 0.03125f);

    // Encode identical logical KV row in UPSTREAM (UE4M3 scale = 1.0 -> 0x38, global=1.0)
    // and LOCAL_SCALE256_ROPE288 (UE4M3 scale = 64.0 -> 0x68, global=2^-6=0.015625f => product = 1.0 exact!).
    // Verify latent scales by 2^-6 while signed E4M3 RoPE remains unscaled!
    uint8_t row_up[352] = {}, row_loc[352] = {};
    for (int i = 0; i < 256; ++i) { row_up[i] = row_loc[i] = (uint8_t)((i * 37) & 0xFF); }
    for (int i = 0; i < 64; ++i)  { uint8_t b = (uint8_t)(0x30 + (i % 16)); row_up[256 + i] = b; row_loc[288 + i] = b; }
    for (int i = 0; i < 32; ++i)  {
        // E4M3 exponent field shifts by +6 (64x) between UPSTREAM [0x38..0x3F] and LOCAL [0x68..0x6F]
        uint8_t sc_up  = (uint8_t)(0x38 + (i % 8));          // 1.0 .. 1.875
        uint8_t sc_loc = (uint8_t)(sc_up + (6u << 3));       // 64.0 .. 120.0 (exact 64x)
        row_up[320 + i]  = sc_up;
        row_loc[256 + i] = sc_loc;
    }
    const float g_up  = resolve_nvfp4_global_scale(0, 0.0f);
    const float g_loc = resolve_nvfp4_global_scale(1, 0.0f);
    assert(g_loc == 0.015625f);
    for (int i = 0; i < 512; ++i) {
        uint8_t nib = (i & 1) ? (row_up[i >> 1] >> 4) : (row_up[i >> 1] & 0xF);
        float vu = decode_e2m1(nib) * (decode_e4m3(row_up[320 + (i >> 4)], true) * g_up);
        float vl = decode_e2m1(nib) * (decode_e4m3(row_loc[256 + (i >> 4)], true) * g_loc);
        assert(vu == vl);
    }
    for (int i = 0; i < 64; ++i) {
        // RoPE MUST NOT be scaled by nvfp4_latent_global_scale!
        assert(decode_e4m3(row_up[256 + i], false) == decode_e4m3(row_loc[288 + i], false));
    }

    // Cycle-1 Dual-Bank overlap test:
    //   Bank A: 2048 prefix keys (last 100 masked -1, AND 64 keys INTENTIONALLY overlap SWA [pos-127..pos]!)
    //   Bank B: 128 SWA keys at 1D causal pos = 3000 -> [3000, 2999, ..., 2873]
    //   Verify Split-K in {1, 2, 4, 8} online softmax with -128.0f FTZ ex2 matches FP64 naive concatenation!
    constexpr int PFX = 2048, WIN = 128, TOT = PFX + WIN;
    constexpr int POS_1D = 3000;
    std::vector<int32_t> pfx_ids(PFX);
    for (int i = 0; i < PFX; ++i) {
        if (i >= PFX - 100) pfx_ids[i] = -1;
        else if (i < 64)    pfx_ids[i] = POS_1D - i;  // Explicit 64-token overlap with SWA Bank B!
        else                pfx_ids[i] = i;
    }

    // Distinct Cycle-0 prefix cache & Cycle-1 SWA cache
    std::vector<std::vector<float>> pfx_kv(POS_1D + 1, std::vector<float>(576));
    std::vector<std::vector<float>> win_kv(POS_1D + 1, std::vector<float>(576));
    for (int t = 0; t <= POS_1D; ++t) {
        for (int d = 0; d < 576; ++d) {
            pfx_kv[t][d] = nd(rng) * 0.2f;
            win_kv[t][d] = nd(rng) * 0.2f;
        }
    }
    std::vector<float> q(576);
    for (int d = 0; d < 576; ++d) q[d] = nd(rng);
    const float sm_scale = 1.0f / std::sqrt(576.0f);
    const float kLog2E = 1.44269504088896340736f;

    // Naive FP64 concatenation reference (preserving overlap double-counting!)
    std::vector<double> ref_scores(TOT, -1e30);
    std::vector<bool>   ref_valid(TOT, false);
    std::vector<const float*> ref_v(TOT, nullptr);
    double ref_max = -1e30;
    int overlap_counted = 0;
    for (int k = 0; k < TOT; ++k) {
        int idx = (k < PFX) ? pfx_ids[k] : (POS_1D - (k - PFX));
        if (idx < 0) continue;
        const float* kv = (k < PFX) ? pfx_kv[idx].data() : win_kv[idx].data();
        if (k < PFX && idx >= POS_1D - WIN + 1) overlap_counted++;
        double dot = 0.0;
        for (int d = 0; d < 576; ++d) dot += (double)q[d] * kv[d];
        ref_scores[k] = dot * sm_scale;
        ref_valid[k] = true;
        ref_v[k] = kv;
        ref_max = std::max(ref_max, ref_scores[k]);
    }
    assert(overlap_counted == 64);

    std::vector<double> ref_o(512, 0.0);
    double ref_den = 0.0;
    for (int k = 0; k < TOT; ++k) {
        if (!ref_valid[k]) continue;
        double p = std::exp(ref_scores[k] - ref_max);
        ref_den += p;
        for (int d = 0; d < 512; ++d) ref_o[d] += p * ref_v[k][d];
    }
    for (int d = 0; d < 512; ++d) ref_o[d] /= ref_den;

    // Check online tiled (BN=16) + Split-K in {1, 2, 4, 8} + base-2 LSE combine with -128.0f early-out
    double worst_split_err = 0.0;
    for (int splits : {1, 2, 4, 8}) {
        std::vector<std::vector<float>> po(splits, std::vector<float>(512, 0.0f));
        std::vector<float> plse(splits, -1.0e30f);
        int total_tiles = (TOT + 15) / 16;
        for (int sp = 0; sp < splits; ++sp) {
            float m = -1.0e30f, l = 0.0f;
            std::vector<float> o(512, 0.0f);
            for (int tile = sp; tile < total_tiles; tile += splits) {
                float s_tile[16];
                bool v_tile[16];
                const float* vp[16];
                float tmax = -1.0e30f;
                for (int r = 0; r < 16; ++r) {
                    int gk = tile * 16 + r;
                    int idx = (gk >= TOT) ? -1 : ((gk < PFX) ? pfx_ids[gk] : (POS_1D - (gk - PFX)));
                    v_tile[r] = (idx >= 0);
                    if (v_tile[r]) {
                        vp[r] = (gk < PFX) ? pfx_kv[idx].data() : win_kv[idx].data();
                        float dot = 0.0f;
                        for (int d = 0; d < 576; ++d) dot = std::fma(q[d], vp[r][d], dot);
                        s_tile[r] = dot * sm_scale * kLog2E;
                        tmax = std::max(tmax, s_tile[r]);
                    } else {
                        vp[r] = nullptr;
                        s_tile[r] = -1.0e30f;
                    }
                }
                bool has_v = (tmax > -0.5e30f);
                float m_new = has_v ? std::max(m, tmax) : m;
                float alpha = (l > 0.0f && has_v) ? ex2_ftz_cpu(m - m_new)
                            : ((l > 0.0f) ? 1.0f : 0.0f);
                for (int d = 0; d < 512; ++d) o[d] *= alpha;
                float tsum = 0.0f;
                for (int r = 0; r < 16; ++r) {
                    float p = ex2_ftz_cpu(v_tile[r] ? (s_tile[r] - m_new) : -128.0f);
                    tsum += p;
                    if (v_tile[r]) {
                        for (int d = 0; d < 512; ++d) o[d] = std::fma(p, vp[r][d], o[d]);
                    }
                }
                m = m_new;
                l = l * alpha + tsum;
            }
            if (l > 0.0f) {
                for (int d = 0; d < 512; ++d) po[sp][d] = o[d] / l;
                plse[sp] = m + std::log2(l);
            }
        }
        // Combine splits
        float lse_max = -1.0e30f;
        for (int sp = 0; sp < splits; ++sp) if (plse[sp] > -0.5e30f) lse_max = std::max(lse_max, plse[sp]);
        float den = 0.0f;
        for (int sp = 0; sp < splits; ++sp) den += ex2_ftz_cpu((plse[sp] > -0.5e30f) ? (plse[sp] - lse_max) : -128.0f);
        std::vector<float> comb(512, 0.0f);
        for (int sp = 0; sp < splits; ++sp) {
            if (plse[sp] > -0.5e30f) {
                float w = ex2_ftz_cpu(plse[sp] - lse_max) / den;
                for (int d = 0; d < 512; ++d) comb[d] = std::fma(w, po[sp][d], comb[d]);
            }
        }
        for (int d = 0; d < 512; ++d) {
            worst_split_err = std::max(worst_split_err, std::fabs((double)comb[d] - ref_o[d]));
        }
    }
    assert(worst_split_err < 1e-5);
    // Also verify single-bank mode (window_size == 0 for 78 non-Cycle-1 layers, seq_pos_1d == nullptr)
    {
        std::vector<double> sb_ref(512, 0.0);
        double sb_max = -1e30, sb_den = 0.0;
        for (int k = 0; k < PFX; ++k) {
            if (pfx_ids[k] < 0) continue;
            double dot = 0.0;
            for (int d = 0; d < 576; ++d) dot += (double)q[d] * pfx_kv[pfx_ids[k]][d];
            sb_max = std::max(sb_max, dot * sm_scale);
        }
        for (int k = 0; k < PFX; ++k) {
            if (pfx_ids[k] < 0) continue;
            double dot = 0.0;
            for (int d = 0; d < 576; ++d) dot += (double)q[d] * pfx_kv[pfx_ids[k]][d];
            double p = std::exp(dot * sm_scale - sb_max);
            sb_den += p;
            for (int d = 0; d < 512; ++d) sb_ref[d] += p * pfx_kv[pfx_ids[k]][d];
        }
        for (int d = 0; d < 512; ++d) sb_ref[d] /= sb_den;

        float m = -1.0e30f, l = 0.0f;
        std::vector<float> o(512, 0.0f);
        for (int tile = 0; tile < PFX / 16; ++tile) {
            float s_tile[16]; bool v_tile[16]; float tmax = -1.0e30f;
            for (int r = 0; r < 16; ++r) {
                int idx = pfx_ids[tile * 16 + r];
                v_tile[r] = (idx >= 0);
                if (v_tile[r]) {
                    float dot = 0.0f;
                    for (int d = 0; d < 576; ++d) dot = std::fma(q[d], pfx_kv[idx][d], dot);
                    s_tile[r] = dot * sm_scale * kLog2E;
                    tmax = std::max(tmax, s_tile[r]);
                } else s_tile[r] = -1.0e30f;
            }
            bool has_v = (tmax > -0.5e30f);
            float m_new = has_v ? std::max(m, tmax) : m;
            float alpha = (l > 0.0f && has_v) ? ex2_ftz_cpu(m - m_new) : ((l > 0.0f) ? 1.0f : 0.0f);
            for (int d = 0; d < 512; ++d) o[d] *= alpha;
            float tsum = 0.0f;
            for (int r = 0; r < 16; ++r) {
                float p = ex2_ftz_cpu(v_tile[r] ? (s_tile[r] - m_new) : -128.0f);
                tsum += p;
                if (v_tile[r]) {
                    int idx = pfx_ids[tile * 16 + r];
                    for (int d = 0; d < 512; ++d) o[d] = std::fma(p, pfx_kv[idx][d], o[d]);
                }
            }
            m = m_new; l = l * alpha + tsum;
        }
        double sb_err = 0.0;
        for (int d = 0; d < 512; ++d) sb_err = std::max(sb_err, std::fabs((double)(o[d] / l) - sb_ref[d]));
        assert(sb_err < 1e-5);
    }
    std::printf("[PASS] Test 2 (Dual-Bank 2048+128 + Single-Bank W=0 + NVFP4 2^-6 LOCAL dequant + Split-K 1/2/4/8): overlap=%d, max_err=%.2e\n",
                overlap_counted, worst_split_err);

    // Test 2B: Exact warp/lane fragment simulation of TP8 (H_LOCAL=8) transposed HMMA.16816:
    //   - S^T = K @ Q^T  (M=16 keys, N=8 heads, K=576) -> s_part[w][c0+0/1][grp/+8]
    //   - O^T = V^T @ P^T (M=16 dims, N=8 heads, K=16 keys via ldmatrix.m8n8.x4.trans)
    //     -> s_out_f32[(c0+0/1)*512 + warp*64 + mt*16 + grp/+8]
    {
        constexpr int H8 = 8;
        std::vector<std::vector<float>> q8(H8, std::vector<float>(576));
        for (int h = 0; h < H8; ++h)
            for (int d = 0; d < 576; ++d) q8[h][d] = bf16_round(nd(rng) * 0.4f);

        // FP64 reference across 32 keys (2 tiles, with 3 invalid keys masked)
        constexpr int TK = 32;
        std::vector<std::vector<float>> kv32(TK, std::vector<float>(576));
        std::vector<bool> val32(TK, true);
        val32[5] = val32[19] = val32[31] = false;
        for (int k = 0; k < TK; ++k)
            for (int d = 0; d < 576; ++d) kv32[k][d] = val32[k] ? bf16_round(nd(rng) * 0.3f) : 0.0f;

        std::vector<std::vector<double>> ref_o8(H8, std::vector<double>(512, 0.0));
        for (int h = 0; h < H8; ++h) {
            double mx = -1e30;
            std::vector<double> sc(TK, -1e30);
            for (int k = 0; k < TK; ++k) {
                if (!val32[k]) continue;
                double dot = 0.0;
                for (int d = 0; d < 576; ++d) dot += (double)q8[h][d] * kv32[k][d];
                sc[k] = dot * sm_scale;
                mx = std::max(mx, sc[k]);
            }
            double den = 0.0;
            for (int k = 0; k < TK; ++k) {
                if (!val32[k]) continue;
                double p = std::exp(sc[k] - mx);
                den += p;
                for (int d = 0; d < 512; ++d) ref_o8[h][d] += p * kv32[k][d];
            }
            for (int d = 0; d < 512; ++d) ref_o8[h][d] /= den;
        }

        // Exact CTA warp/lane simulation of transposed H_LOCAL=8 path
        float m_st[H8], l_st[H8], a_st[H8];
        for (int h = 0; h < H8; ++h) { m_st[h] = -1e30f; l_st[h] = 0.0f; a_st[h] = 0.0f; }
        // Per-thread o_acc[warp][lane][mt][4]
        float o_acc[8][32][4][4] = {};
        for (int tile = 0; tile < TK / 16; ++tile) {
            float s_part[4][8][16] = {};
            for (int warp = 0; warp < 8; ++warp) {
                for (int lane = 0; lane < 32; ++lane) {
                    int grp = lane >> 2;
                    int c0  = (lane & 3) * 2;
                    float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    // 4 latent slices: dims [warp*64 .. warp*64+63]
                    for (int ks = 0; ks < 4; ++ks) {
                        int d_base = warp * 64 + ks * 16;
                        for (int kk = 0; kk < 16; ++kk) {
                            st[0] = std::fma(kv32[tile * 16 + grp][d_base + kk],     q8[c0 + 0][d_base + kk], st[0]);
                            st[1] = std::fma(kv32[tile * 16 + grp][d_base + kk],     q8[c0 + 1][d_base + kk], st[1]);
                            st[2] = std::fma(kv32[tile * 16 + grp + 8][d_base + kk], q8[c0 + 0][d_base + kk], st[2]);
                            st[3] = std::fma(kv32[tile * 16 + grp + 8][d_base + kk], q8[c0 + 1][d_base + kk], st[3]);
                        }
                    }
                    // RoPE slice for warps 0..3: dims [512 + warp*16 .. +15]
                    if (warp < 4) {
                        int d_base = 512 + warp * 16;
                        for (int kk = 0; kk < 16; ++kk) {
                            st[0] = std::fma(kv32[tile * 16 + grp][d_base + kk],     q8[c0 + 0][d_base + kk], st[0]);
                            st[1] = std::fma(kv32[tile * 16 + grp][d_base + kk],     q8[c0 + 1][d_base + kk], st[1]);
                            st[2] = std::fma(kv32[tile * 16 + grp + 8][d_base + kk], q8[c0 + 0][d_base + kk], st[2]);
                            st[3] = std::fma(kv32[tile * 16 + grp + 8][d_base + kk], q8[c0 + 1][d_base + kk], st[3]);
                        }
                    }
                    int slot = (warp < 4) ? warp : (warp - 4);
                    s_part[slot][c0 + 0][grp]     += st[0];
                    s_part[slot][c0 + 1][grp]     += st[1];
                    s_part[slot][c0 + 0][grp + 8] += st[2];
                    s_part[slot][c0 + 1][grp + 8] += st[3];
                }
            }
            // Online softmax (tid < 128 -> H8 heads x 16 keys)
            float s_p[H8][16] = {};
            for (int h = 0; h < H8; ++h) {
                float tmax = -1e30f;
                float slog[16];
                for (int k = 0; k < 16; ++k) {
                    float raw_s = (s_part[0][h][k] + s_part[1][h][k]) + (s_part[2][h][k] + s_part[3][h][k]);
                    slog[k] = val32[tile * 16 + k] ? (raw_s * sm_scale * kLog2E) : -1e30f;
                    tmax = std::max(tmax, slog[k]);
                }
                bool has_v = (tmax > -0.5e30f);
                float m_new = has_v ? std::max(m_st[h], tmax) : m_st[h];
                float alpha = (l_st[h] > 0.0f && has_v) ? ex2_ftz_cpu(m_st[h] - m_new)
                            : ((l_st[h] > 0.0f) ? 1.0f : 0.0f);
                float tsum = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    float p = ex2_ftz_cpu(val32[tile * 16 + k] ? (slog[k] - m_new) : -128.0f);
                    tsum += p;
                    s_p[h][k] = bf16_round(p);
                }
                m_st[h] = m_new;
                l_st[h] = l_st[h] * alpha + tsum;
                a_st[h] = alpha;
            }
            // Transposed O^T = V^T @ P^T (4 M=16 tiles/warp)
            for (int warp = 0; warp < 8; ++warp) {
                for (int lane = 0; lane < 32; ++lane) {
                    int grp = lane >> 2;
                    int c0  = (lane & 3) * 2;
                    float ah0 = a_st[c0 + 0], ah1 = a_st[c0 + 1];
                    for (int mt = 0; mt < 4; ++mt) {
                        o_acc[warp][lane][mt][0] *= ah0;
                        o_acc[warp][lane][mt][1] *= ah1;
                        o_acc[warp][lane][mt][2] *= ah0;
                        o_acc[warp][lane][mt][3] *= ah1;
                        int d0 = warp * 64 + mt * 16 + grp;
                        int d1 = d0 + 8;
                        for (int k = 0; k < 16; ++k) {
                            o_acc[warp][lane][mt][0] = std::fma(kv32[tile * 16 + k][d0], s_p[c0 + 0][k], o_acc[warp][lane][mt][0]);
                            o_acc[warp][lane][mt][1] = std::fma(kv32[tile * 16 + k][d0], s_p[c0 + 1][k], o_acc[warp][lane][mt][1]);
                            o_acc[warp][lane][mt][2] = std::fma(kv32[tile * 16 + k][d1], s_p[c0 + 0][k], o_acc[warp][lane][mt][2]);
                            o_acc[warp][lane][mt][3] = std::fma(kv32[tile * 16 + k][d1], s_p[c0 + 1][k], o_acc[warp][lane][mt][3]);
                        }
                    }
                }
            }
        }
        // Epilogue scatter into s_out_f32[H8][512]
        float s_out[H8][512] = {};
        for (int warp = 0; warp < 8; ++warp) {
            for (int lane = 0; lane < 32; ++lane) {
                int grp = lane >> 2;
                int c0  = (lane & 3) * 2;
                float inv0 = 1.0f / l_st[c0 + 0], inv1 = 1.0f / l_st[c0 + 1];
                for (int mt = 0; mt < 4; ++mt) {
                    int d0 = warp * 64 + mt * 16 + grp;
                    int d1 = d0 + 8;
                    s_out[c0 + 0][d0] = o_acc[warp][lane][mt][0] * inv0;
                    s_out[c0 + 1][d0] = o_acc[warp][lane][mt][1] * inv1;
                    s_out[c0 + 0][d1] = o_acc[warp][lane][mt][2] * inv0;
                    s_out[c0 + 1][d1] = o_acc[warp][lane][mt][3] * inv1;
                }
            }
        }
        double max_tp8_err = 0.0;
        for (int h = 0; h < H8; ++h)
            for (int d = 0; d < 512; ++d)
                max_tp8_err = std::max(max_tp8_err, std::fabs((double)s_out[h][d] - ref_o8[h][d]));
        assert(max_tp8_err < 1e-3);  // BF16 P quantization envelope
        std::printf("[PASS] Test 2B (TP8 H_LOCAL=8 transposed S^T=K@Q^T & O^T=V^T@P^T lane-exact): max_err=%.2e\n",
                    max_tp8_err);
    }
}

// ---------------------------------------------------------------------------
// Test 3: FLT_EPSILON Damp-Gate + Commit + Next-Layer RMSNorm + TP4/TP8 AllReduceNorm
// ---------------------------------------------------------------------------
static void test_loop_damp_gate_and_allreduce() {
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    constexpr int H = 6144;
    constexpr float kFltEps = 1.1920929e-7f;
    constexpr float kNormEps = 1.0e-5f;

    // 3a. MUFU.TANH sigmoid equivalence across [-20, +20]
    double max_sig_err = 0.0;
    for (int i = -200; i <= 200; ++i) {
        double z = i * 0.1;
        double ref_sig = 1.0 / (1.0 + std::exp(-z));
        float  tanh_sig = std::fma(0.5f, std::tanh(0.5f * (float)z), 0.5f);
        max_sig_err = std::max(max_sig_err, std::fabs((double)tanh_sig - ref_sig));
    }
    assert(max_sig_err < 1e-6);

    // 3b. Slot-54 full fused boundary (commit + FLT_EPSILON gate + next RMSNorm)
    //     Use small-magnitude stream (~5e-4) where FLT_EPSILON vs 1e-5 makes a >3x difference!
    std::vector<float> x_prev(H), y_raw(H), w_gate(H), w_norm(H);
    for (int i = 0; i < H; ++i) {
        x_prev[i] = bf16_round(nd(rng) * 5.0e-4f);
        y_raw[i]  = bf16_round(nd(rng) * 5.0e-4f);
        w_gate[i] = bf16_round(nd(rng) * 0.1f);
        w_norm[i] = bf16_round(1.0f + nd(rng) * 0.05f);
    }
    float beta_prev = bf16_round(0.625f);
    float b_gate    = bf16_round(-0.15f);

    std::vector<float> x_commit(H);
    double sq_ref = 0.0;
    for (int i = 0; i < H; ++i) {
        x_commit[i] = bf16_round(std::fma(beta_prev, y_raw[i] - x_prev[i], x_prev[i]));
        sq_ref += (double)x_commit[i] * x_commit[i];
    }
    float inv_rms_flt  = 1.0f / std::sqrt((float)(sq_ref / H) + kFltEps);
    float inv_rms_1e5  = 1.0f / std::sqrt((float)(sq_ref / H) + kNormEps);
    // Confirm FLT_EPSILON materially differs from 1e-5 on this test vector!
    assert(inv_rms_flt / inv_rms_1e5 > 2.0f);

    double dot_ref = 0.0;
    for (int i = 0; i < H; ++i) {
        float xn = bf16_round(x_commit[i] * inv_rms_flt);
        dot_ref += (double)xn * w_gate[i];
    }
    double z_ref = dot_ref + b_gate;
    double beta_ref = 1.0 / (1.0 + std::exp(-z_ref));
    float  beta_ker = std::fma(0.5f, std::tanh(0.5f * (float)z_ref), 0.5f);
    assert(std::fabs((double)beta_ker - beta_ref) < 1e-5);

    // 3c. Hierarchical TP8 AllReduceNorm vs FP64 reference
    std::vector<std::vector<float>> partials(8, std::vector<float>(H));
    std::vector<float> res(H);
    for (int i = 0; i < H; ++i) {
        res[i] = bf16_round(nd(rng));
        for (int r = 0; r < 8; ++r) partials[r][i] = bf16_round(nd(rng) * 0.25f);
    }
    std::vector<float> stream_tp8(H), stream_ref(H);
    double sq_tp8 = 0.0, sq_r = 0.0;
    for (int i = 0; i < H; ++i) {
        float n0 = bf16_round((partials[0][i] + partials[1][i]) + (partials[2][i] + partials[3][i]));
        float n1 = bf16_round((partials[4][i] + partials[5][i]) + (partials[6][i] + partials[7][i]));
        stream_tp8[i] = bf16_round((n0 + n1) + res[i]);
        double s = res[i];
        for (int r = 0; r < 8; ++r) s += partials[r][i];
        stream_ref[i] = (float)s;
        sq_tp8 += (double)stream_tp8[i] * stream_tp8[i];
        sq_r   += (double)stream_ref[i] * stream_ref[i];
    }
    float ir_tp8 = 1.0f / std::sqrt((float)(sq_tp8 / H) + kNormEps);
    float ir_ref = 1.0f / std::sqrt((float)(sq_r   / H) + kNormEps);
    double max_ar_err = 0.0;
    for (int i = 0; i < H; ++i) {
        float o_ker = bf16_round(stream_tp8[i] * ir_tp8 * w_norm[i]);
        float o_ref = stream_ref[i] * ir_ref * w_norm[i];
        max_ar_err = std::max(max_ar_err, std::fabs((double)o_ker - (double)o_ref));
    }
    assert(max_ar_err < 0.03);  // BF16 quantization envelope

    // 3d. Device-side per-CTA epoch counter wrap-safety (0 -> 1..106,000, 21-bit & 32-bit wrap!)
    {
        auto check_step = [](uint32_t prev_counter, uint32_t prev_peer_flag) {
            uint32_t eff_gen = prev_counter + 1u;
            uint32_t wave0 = (eff_gen << 11) | 0u;
            uint32_t done  = (eff_gen << 11) | 0x7FFu;
            // Must wait when peer is still at previous generation's flag, and pass once peer reaches wave0
            assert(static_cast<int32_t>(prev_peer_flag - wave0) < 0);
            assert(static_cast<int32_t>(wave0 - wave0) >= 0);
            assert(static_cast<int32_t>(done - wave0) >= 0);
            // Parity must strictly alternate from previous generation
            assert(((eff_gen & 1u) ^ (prev_counter & 1u)) == 1u);
            return eff_gen;
        };
        uint32_t ctr = 0u, peer_flag = 0u;
        for (int step = 0; step < 106000; ++step) {
            ctr = check_step(ctr, peer_flag);
            peer_flag = (ctr << 11) | ((step % 7 == 0) ? 0x7FFu : 0u);
        }
        assert(ctr == 106000u);
        // 21-bit wave_flag wrap: 0x001FFFFF -> 0x00200000 (wave0 wraps to 0x00000000)
        check_step(0x001FFFFFu, (0x001FFFFFu << 11) | 0u);
        check_step(0x001FFFFFu, (0x001FFFFFu << 11) | 0x7FFu);
        // 32-bit dev_gen_counter wrap: 0xFFFFFFFF -> 0x00000000
        check_step(0xFFFFFFFFu, (0xFFFFFFFFu << 11) | 0u);
        check_step(0xFFFFFFFFu, (0xFFFFFFFFu << 11) | 0x7FFu);
    }
    // 3e. General-purpose arbitrary numel (numel % 8 == 0) TP4/TP8 chunked AllReduce
    //     + dynamic multi-T CTA interleaving per-CTA dev_gen_counter lockstep proof!
    {
        const int64_t test_numels[] = {1000, 1536, 6144, 7680, 129 * 6144, 256 * 6144};
        uint32_t dev_gen[8][128] = {};
        uint32_t last_flag[8][128] = {};
        uint32_t last_slot[8][128] = {};
        for (int s = 0; s < 6; ++s) {
            int64_t numel = test_numels[s];
            assert((numel & 7) == 0);
            int64_t total_u4 = numel >> 3;
            int32_t num_chunks = (int32_t)((total_u4 + 767) / 768);
            int32_t grid_ctas = (num_chunks < 128) ? num_chunks : 128;
            // Verify every active CTA on all 8 ranks advances identically and never collides on slot
            for (int cta = 0; cta < grid_ctas; ++cta) {
                bool multi_wave = (cta + grid_ctas) < num_chunks;
                for (int r = 0; r < 8; ++r) {
                    uint32_t eff_gen = dev_gen[r][cta] + 1u;
                    uint32_t wave0 = (eff_gen << 11) | 0u;
                    assert(static_cast<int32_t>(last_flag[r][cta] - wave0) < 0);
                    uint32_t slot0 = (eff_gen + 0u) & 1u;
                    // If previous launch was single-wave, slot0 MUST differ from previous slot;
                    // if previous launch was multi-wave, done_flag drained it!
                    if (dev_gen[r][cta] > 0 && (last_flag[r][cta] & 0x7FFu) != 0x7FFu) {
                        assert(slot0 != last_slot[r][cta]);
                    }
                    uint32_t last_w = 0u;
                    for (int ch = cta; ch < num_chunks; ch += grid_ctas, ++last_w) {
                        last_slot[r][cta] = (eff_gen + last_w) & 1u;
                    }
                    last_flag[r][cta] = multi_wave ? ((eff_gen << 11) | 0x7FFu) : ((eff_gen << 11) | (last_w - 1u));
                    dev_gen[r][cta] = eff_gen;
                }
                for (int r = 1; r < 8; ++r) {
                    assert(dev_gen[r][cta] == dev_gen[0][cta]);
                    assert(last_flag[r][cta] == last_flag[0][cta]);
                }
            }
        }
        // Check exact numerical reduction on non-multiple-of-6144 shape (numel=7680 = 6144 + 1536)
        constexpr int N7680 = 7680;
        std::vector<std::vector<float>> p8(8, std::vector<float>(N7680));
        for (int i = 0; i < N7680; ++i)
            for (int r = 0; r < 8; ++r) p8[r][i] = bf16_round(nd(rng) * 0.25f);
        double max_tp4_err = 0.0, max_tp8_err = 0.0;
        for (int i = 0; i < N7680; ++i) {
            float n0 = bf16_round((p8[0][i] + p8[1][i]) + (p8[2][i] + p8[3][i]));
            float n1 = bf16_round((p8[4][i] + p8[5][i]) + (p8[6][i] + p8[7][i]));
            float out8 = bf16_round(n0 + n1);
            double ref4 = (double)p8[0][i] + p8[1][i] + p8[2][i] + p8[3][i];
            double ref8 = ref4 + p8[4][i] + p8[5][i] + p8[6][i] + p8[7][i];
            max_tp4_err = std::max(max_tp4_err, std::fabs((double)n0 - ref4));
            max_tp8_err = std::max(max_tp8_err, std::fabs((double)out8 - ref8));
        }
        assert(max_tp4_err < 0.02 && max_tp8_err < 0.03);
    }
    std::printf("[PASS] Test 3 (FLT_EPSILON damp-gate + MUFU.TANH + TP4/TP8 AllReduce & AllReduceNorm + dev_gen_counter wrap): sig_err=%.2e, inv_rms_ratio=%.2fx, tp8_bf16_err=%.2e\n",
                max_sig_err, inv_rms_flt / inv_rms_1e5, max_ar_err);
}

// ---------------------------------------------------------------------------
// Test 4: MRoPE [8,12,12] Axis Map + Interleaved RoPE + 11-bit Radix Top-2048 (16K keys!)
// ---------------------------------------------------------------------------
static void verify_topk_result(const std::vector<float>& scores, int L, const std::vector<int32_t>& got) {
    assert(got.size() == 2048);
    if (L <= 2048) {
        for (int i = 0; i < L; ++i) assert(got[i] == i);
        for (int i = L; i < 2048; ++i) assert(got[i] == -1);
        return;
    }
    // Check uniqueness & bounds
    std::vector<uint8_t> seen(L, 0);
    std::vector<uint32_t> got_keys(2048);
    for (int j = 0; j < 2048; ++j) {
        int idx = got[j];
        assert(idx >= 0 && idx < L);
        assert(!seen[idx]);
        seen[idx] = 1;
        got_keys[j] = fp32_to_ordered(scores[idx]);
    }
    std::vector<uint32_t> ref_keys(L);
    for (int i = 0; i < L; ++i) ref_keys[i] = fp32_to_ordered(scores[i]);
    std::sort(ref_keys.begin(), ref_keys.end(), std::greater<uint32_t>());
    std::sort(got_keys.begin(), got_keys.end(), std::greater<uint32_t>());
    for (int j = 0; j < 2048; ++j) assert(got_keys[j] == ref_keys[j]);
}

static void test_mrope_and_radix_topk() {
    // 4a. Exact 32-lane MRoPE axis map [0,1,2]*8 + [1,2]*4
    const int expected[32] = {
        0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2, 0,1,2,
        1,2, 1,2, 1,2, 1,2
    };
    int counts[3] = {0, 0, 0};
    for (int i = 0; i < 32; ++i) {
        int ax = (i < 24) ? (i - ((i * 43) >> 7) * 3) : (1 + ((i - 24) & 1));
        assert(ax == expected[i]);
        counts[ax]++;
    }
    assert(counts[0] == 8 && counts[1] == 12 && counts[2] == 12);

    // Interleaved RoPE norm preservation
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double norm_before = 0.0, norm_after = 0.0;
    for (int i = 0; i < 32; ++i) {
        float x0 = nd(rng), x1 = nd(rng);
        float theta = 0.17f * (i + 1);
        float c = std::cos(theta), s = std::sin(theta);
        float y0 = std::fma(x0, c, -x1 * s);
        float y1 = std::fma(x1, c,  x0 * s);
        norm_before += (double)x0 * x0 + (double)x1 * x1;
        norm_after  += (double)y0 * y0 + (double)y1 * y1;
    }
    assert(std::fabs(norm_before - norm_after) < 1e-5);

    // 4b. 11-bit Radix Top-2048 across 5 synthetic 16K-key regimes + FP16
    constexpr int L16K = 16384;
    // Case 1: Random Gaussian FP32 (mixed positive/negative)
    {
        std::vector<float> s(L16K);
        for (int i = 0; i < L16K; ++i) s[i] = nd(rng) * 10.0f;
        verify_topk_result(s, L16K, radix_topk2048_fp32_cpu(s, L16K));
    }
    // Case 2: Heavy top-11-bit collision (> 6,000 keys in same 11-bit bin -> exercises global fallback!)
    {
        std::vector<float> s(L16K);
        for (int i = 0; i < L16K; ++i) {
            if (i < 6000) s[i] = 1.0f + (float)i * 1.0e-6f;
            else          s[i] = -5.0f + nd(rng);
        }
        verify_topk_result(s, L16K, radix_topk2048_fp32_cpu(s, L16K));
    }
    // Case 3: Exact 3,000-way float ties at pivot boundary + NaNs + -Inf
    {
        std::vector<float> s(L16K);
        for (int i = 0; i < L16K; ++i) {
            if (i < 500)       s[i] = 100.0f + (float)i;
            else if (i < 3500) s[i] = 42.0f;
            else if (i < 3600) s[i] = std::numeric_limits<float>::quiet_NaN();
            else if (i < 3700) s[i] = -std::numeric_limits<float>::infinity();
            else               s[i] = -10.0f - (float)i * 1e-3f;
        }
        verify_topk_result(s, L16K, radix_topk2048_fp32_cpu(s, L16K));
    }
    // Case 4: Short sequence fast path L = 777 < 2048
    {
        std::vector<float> s(777, 1.0f);
        verify_topk_result(s, 777, radix_topk2048_fp32_cpu(s, 777));
    }
    // Case 5: FP16 2-pass 11-bit + 5-bit Radix Top-2048 on 16,384 keys
    {
        std::vector<uint16_t> sh(L16K);
        for (int i = 0; i < L16K; ++i) sh[i] = f32_to_fp16(nd(rng) * 8.0f);
        auto got = radix_topk2048_fp16_cpu(sh, L16K);
        std::vector<uint32_t> gk(2048), rk(L16K);
        std::vector<uint8_t> seen(L16K, 0);
        for (int j = 0; j < 2048; ++j) {
            assert(got[j] >= 0 && got[j] < L16K && !seen[got[j]]);
            seen[got[j]] = 1;
            gk[j] = fp16_to_ordered(sh[got[j]]);
        }
        for (int i = 0; i < L16K; ++i) rk[i] = fp16_to_ordered(sh[i]);
        std::sort(rk.begin(), rk.end(), std::greater<uint32_t>());
        std::sort(gk.begin(), gk.end(), std::greater<uint32_t>());
        for (int j = 0; j < 2048; ++j) assert(gk[j] == rk[j]);
    }
    std::printf("[PASS] Test 4 (MRoPE [8,12,12] + Interleaved RoPE + 11-bit Radix Top-2048 on 16K FP32/FP16 keys): ALL 5 CASES EXACT!\n");
}

// ---------------------------------------------------------------------------
// Test 5 (P0-11 & P1-3): UE8M0 Indexer Scale Decode (0x7f7f7f7f -> 1.0f) + q_s1 != 128 + phys_blk < 0
// ---------------------------------------------------------------------------
static void test_indexer_ue8m0_and_strided_q() {
    auto decode_ue8m0_word = [](uint32_t w) -> float {
        return u32_as_float((w & 0xFFu) << 23);
    };
    assert(decode_ue8m0_word(0x7f7f7f7fu) == 1.0f);
    assert(decode_ue8m0_word(0x80808080u) == 2.0f);
    assert(decode_ue8m0_word(0x7e7e7e7eu) == 0.5f);
    assert(decode_ue8m0_word(0x7b7b7b7bu) == 0.0625f);
    assert(decode_ue8m0_word(0x00000000u) == 0.0f);
    assert(decode_ue8m0_word(0xdeadbe7fu) == 1.0f);  // low byte = 0x7f -> 1.0f

    // Test non-contiguous q_s1 != 128 (q_s1 = 192 with poisoned 0xFF gap bytes [128..191])
    constexpr int kQ = 3;
    constexpr int kH = 32;
    constexpr int kD = 128;
    constexpr int64_t q_s1 = 192;           // != 128!
    constexpr int64_t q_s0 = kH * q_s1 + 32;
    std::vector<uint8_t> q_strided((size_t)(kQ * q_s0), 0xFFu);  // poison all padding bytes
    std::vector<uint8_t> q_dense((size_t)(kQ * kH * kD), 0u);
    std::mt19937 rng(54120);
    std::uniform_int_distribution<int> e4m3_valid(0x10, 0x48);  // non-NaN E4M3 codes
    for (int q = 0; q < kQ; ++q) {
        for (int h = 0; h < kH; ++h) {
            for (int d = 0; d < kD; ++d) {
                uint8_t v = (uint8_t)e4m3_valid(rng);
                q_dense[(q * kH + h) * kD + d] = v;
                q_strided[q * q_s0 + h * q_s1 + d] = v;
            }
        }
    }

    // Mirror exact GPU CTA s_q load: h_ld = tid >> 3, c16 = tid & 7
    for (int q = 0; q < kQ; ++q) {
        std::vector<uint8_t> s_q(kH * kD, 0u);
        for (int tid = 0; tid < 256; ++tid) {
            int h_ld = tid >> 3;
            int c16  = tid & 7;
            const uint8_t* src = q_strided.data() + q * q_s0 + h_ld * q_s1 + c16 * 16;
            std::memcpy(s_q.data() + tid * 16, src, 16);
        }
        assert(std::memcmp(s_q.data(), q_dense.data() + q * kH * kD, kH * kD) == 0);
    }

    // Verify 32x128 MQA score with UE8M0 scales & phys_blk < 0 skip
    constexpr int kPages = 3;
    constexpr int kPageKV = 64;
    constexpr int64_t kv_block_stride = kPageKV * kD + kPageKV * 4;
    std::vector<uint8_t> kv_cache((size_t)(2 * kv_block_stride), 0u);
    std::vector<int32_t> bt = {0, -1, 1};  // page 1 is invalid (-1) -> must be skipped safely!
    for (int blk = 0; blk < 2; ++blk) {
        uint8_t* base = kv_cache.data() + blk * kv_block_stride;
        for (int r = 0; r < kPageKV; ++r) {
            for (int d = 0; d < kD; ++d) base[r * kD + d] = (uint8_t)e4m3_valid(rng);
            uint32_t ue_word = (r % 3 == 0) ? 0x7f7f7f7fu : ((r % 3 == 1) ? 0x80808080u : 0x7e7e7e7eu);
            std::memcpy(base + kPageKV * kD + r * 4, &ue_word, 4);
        }
    }
    float weights[kH];
    for (int h = 0; h < kH; ++h) weights[h] = 0.05f * (float)(h + 1);

    int skipped_pages = 0;
    double max_logit_err = 0.0;
    for (int page = 0; page < kPages; ++page) {
        int phys_blk = bt[page];
        if (phys_blk < 0) { skipped_pages++; continue; }
        const uint8_t* base = kv_cache.data() + phys_blk * kv_block_stride;
        for (int row = 0; row < kPageKV; ++row) {
            uint32_t sc_word;
            std::memcpy(&sc_word, base + kPageKV * kD + row * 4, 4);
            float sc_ker = decode_ue8m0_word(sc_word);
            float sc_ref = (row % 3 == 0) ? 1.0f : ((row % 3 == 1) ? 2.0f : 0.5f);
            assert(sc_ker == sc_ref);

            float sum_ker = 0.0f;
            double sum_ref = 0.0;
            for (int h = 0; h < kH; ++h) {
                float dot_k = 0.0f;
                double dot_r = 0.0;
                const uint8_t* qh = q_strided.data() + 1 * q_s0 + h * q_s1;
                const uint8_t* kr = base + row * kD;
                for (int d = 0; d < kD; ++d) {
                    float qv = decode_e4m3(qh[d], false);
                    float kv = decode_e4m3(kr[d], false);
                    dot_k = std::fma(qv, kv, dot_k);
                    dot_r += (double)qv * (double)kv;
                }
                sum_ker = std::fma(std::max(dot_k, 0.0f), weights[h], sum_ker);
                sum_ref += std::max(dot_r, 0.0) * (double)weights[h];
            }
            max_logit_err = std::max(max_logit_err, std::fabs((double)(sum_ker * sc_ker) - sum_ref * (double)sc_ref));
        }
    }
    assert(skipped_pages == 1);
    assert(max_logit_err < 1e-3);
    std::printf("[PASS] Test 5 (UE8M0 0x7f7f7f7f->1.0f + strided q_s1=%ld != 128 + phys_blk<0 skip): max_logit_err=%.2e\n",
                (long)q_s1, max_logit_err);
}

int main() {
    test_fwht256_and_trellis();
    test_dualbank_overlap_and_nvfp4();
    test_loop_damp_gate_and_allreduce();
    test_mrope_and_radix_topk();
    test_indexer_ue8m0_and_strided_q();
    std::printf("\n[ALL NUMERICAL REFERENCE TESTS PASSED 100%%]\n");
    return 0;
}
'''


def run_numerical_reference_tests(build_dir: Path) -> None:
    print("=" * 108)
    print("PART 3: COMPILED HOST C++20 NUMERICAL REFERENCE VERIFICATION SUITE")
    print("=" * 108)
    cpp_path = build_dir / "glm54_cpu_ref_test.cpp"
    bin_path = build_dir / "glm54_cpu_ref_test"
    cpp_path.write_text(CPP_REF_TEST, encoding="utf-8")

    # Prefer local g++ if available, else compile & run inside CPU-only CUDA 13.0.3 container
    gxx = shutil.which("g++")
    if gxx:
        subprocess.run([gxx, "-O3", "-std=c++20", str(cpp_path), "-lm", "-o", str(bin_path)], check=True)
        r = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        print(r.stdout.strip())
    else:
        r = _run_in_cuda_container(
            build_dir.parent,
            "g++ -O3 -std=c++20 build/glm54_cpu_ref_test.cpp -lm -o build/glm54_cpu_ref_test && ./build/glm54_cpu_ref_test",
        )
        if r.returncode != 0:
            print(r.stdout, r.stderr, file=sys.stderr)
            raise SystemExit(r.returncode)
        print(r.stdout.strip())


def main() -> int:
    ap = argparse.ArgumentParser(description="Fail-closed SM120 SASS/ptxas certifier + CPU numerical tests")
    ap.add_argument("--build-dir", type=Path, default=Path(__file__).resolve().parent / "build")
    args = ap.parse_args()
    audit_all_kernels(args.build_dir)
    run_numerical_reference_tests(args.build_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
