#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""gen_k31_x4c_cubins_sm103.py — Turnkey SM103a (B300) x4c-ws8-v3 SASS Generator & CUBIT Verifier
for Kimi-K3.1-Pro EXL3 MoE Prefill (Plan M3d / Plan M3a).

Generates, `cubit stallfix` legalizes (B300 sm_103a v3 silicon rules, 0 d1_sites, 0 high_stall_risk),
assembles (`--table sm103a.json.gz`, `CUBIT_VERIFY=1`, `CUBIT_DEP_VERIFY=1`, `CUBIT_DEP_TABLE=sm103a`),
and `roundtrip-strict` verifies ALL 4 native SM103a Blackwell `x4c-ws8-v3` SASS cubins for
Kimi-K3.1-Pro TP8 routed MoE (`H=3584, I_rank=384`):
  1. `uk3_m16x4c_k3584_n384.cubin`  (up/gate K=3, KDIM=3584, NDIM=384,  GROUPS=3,  GMAGIC3)
  2. `uk4_m16x4c_k3584_n384.cubin`  (up/gate K=4, KDIM=3584, NDIM=384,  GROUPS=3,  GMAGIC3)
  3. `dk3_m16x4c_k384_n3584.cubin`  (down    K=3, KDIM=384,  NDIM=3584, GROUPS=28, GMAGIC7)
  4. `dk4_m16x4c_k384_n3584.cubin`  (down    K=4, KDIM=384,  NDIM=3584, GROUPS=28, GMAGIC7)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Reuse exact x4c generator geometry from k31_sm120 and apply sm_103a legalization cleanly
_SM120_MOE_DIR = Path(__file__).resolve().parent.parent / "k31_sm120" / "exl3_moe"
sys.path.insert(0, str(_SM120_MOE_DIR))
import gen_k31_x4c_cubins as _base  # noqa: E402

CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/root/work/cubit/target/release/cubit"))
CUBIT_DIR = Path(os.environ.get("CUBIT_DIR", "/root/work/cubit"))
SM103A_TABLE = Path(os.environ.get("CUBIT_SM103A_TABLE", "/root/work/cubit/tables/sm103a.json.gz"))
OUT_DIR = Path(__file__).resolve().parent / "cubins_x4c_sm103"


def patch_x4c_sass_for_sm103a(sass_text: str) -> str:
    """Eliminate sm_103a stallfix high-stall (>11) and d1_sites on loop predicates cleanly.

    In the base SM120 x4c generator:
      - `ISETP.GT.AND P4, PT, R10, 0x1, PT` had S14 (> cap_stall=11) before `@P0 BRA L_EVEN_MMA`
      - `ISETP.GT.AND P3, PT, R10, RZ, PT` had S14 (> cap_stall=11) at d1 before `@!P3 BRA L_BAR_ODD`
      - `LOP3.LUT R2, R5, 0x3, RZ, 0xc0, !PT` had S14 (> cap_stall=11) before `@P0 BRA L_INIT_MMA`
      - Last `HMMA` had S14 (> cap_stall=11) before `BAR.SYNC.DEFER_BLOCKING`
    On sm_103a (cap_stall=11, guard_d2>=9), replacing S14 with S09 + a NOP padding where needed
    keeps every stall <= 11 AND guarantees d>=2 on every ISETP -> @P guard (0 d1_sites, 0 high_risk!).
    """
    out = sass_text
    # 1. Init LOP3 S14 -> S09 (P0 was set 2 insns earlier, so P0->@P0 BRA is already d=2!)
    out = out.replace(
        "[B------:R-:W-:-:S14] LOP3.LUT R2, R5, 0x3, RZ, 0xc0, !PT ;",
        "[B------:R-:W-:-:S09] LOP3.LUT R2, R5, 0x3, RZ, 0xc0, !PT ;",
    )
    # 2. L_LOOP_TOP ISETP P4 S14 -> S09 (P4 is used many instructions later inside decode role, d>>2)
    out = out.replace(
        "L_LOOP_TOP:  [B------:R-:W-:-:S14] ISETP.GT.AND P4, PT, R10, 0x1, PT ;",
        "L_LOOP_TOP:  [B------:R-:W-:-:S09] ISETP.GT.AND P4, PT, R10, 0x1, PT ;",
    )
    # 3. L_BAR_EVEN loop tail: insert NOP between ISETP P3 (S09) and @P0 BRA so P3 -> @!P3 BRA is d=2 (0 d1_sites!)
    old_p3 = (
        "    [B------:R-:W-:-:S14] ISETP.GT.AND P3, PT, R10, RZ, PT ;\n"
        "    [B------:R-:W-:-:S06] @P0 BRA L_ODD_MMA ;\n"
        "    [B------:R-:W-:-:S06] @!P3 BRA L_BAR_ODD ;"
    )
    new_p3 = (
        "    [B------:R-:W-:-:S09] ISETP.GT.AND P3, PT, R10, RZ, PT ;\n"
        "    [B------:R-:W-:-:S04] NOP ;\n"
        "    [B------:R-:W-:-:S06] @P0 BRA L_ODD_MMA ;\n"
        "    [B------:R-:W-:-:S06] @!P3 BRA L_BAR_ODD ;"
    )
    assert old_p3 in out, "Expected P3 loop branch anchor not found in x4c SASS"
    out = out.replace(old_p3, new_p3, 1)

    # 4. Last HMMA S14 -> S11 + NOP(S04) before BAR.SYNC (preserves >=15 cycles while keeping every stall <= 11!)
    out = re.sub(
        r"(\[B------:R-:W-:-:)S14(\] HMMA\.16816\.F32 R48, R16, R56, R48 ;)",
        r"\g<1>S11\g<2>\n    [B------:R-:W-:-:S04] NOP ;",
        out,
    )
    # 5. Also ensure initial ISETP P0 in prolog has stall >= 9 (d=2 to @P0 BRA L_INIT_MMA)
    out = out.replace(
        "[B------:R-:W-:-:S06] ISETP.LT.AND P0, PT, R5, 0x8, PT ;",
        "[B------:R-:W-:-:S09] ISETP.LT.AND P0, PT, R5, 0x8, PT ;",
    )
    return out


def assemble_and_verify_sm103a(
    spec: dict[str, Any],
    out_dir: Path,
    cubit_bin: Path,
    table_path: Path,
    *,
    layout: str = "mmajor",
    ldg_mod: str = "EF",
    hsi: int = 4,
) -> dict[str, Any]:
    raw_sass, meta = _base.generate_x4c_sass(
        bits=spec["bits"],
        direction=spec["dir"],
        kdim=spec["kdim"],
        ndim=spec["ndim"],
        entry=spec["entry"],
        layout=layout,
        ldg_mod=ldg_mod,
        hsi=hsi,
    )
    sass_103 = patch_x4c_sass_for_sm103a(raw_sass)
    n_ins = sum(1 for ln in sass_103.splitlines() if "[B" in ln)

    sass_p = out_dir / f"{spec['name']}.sass"
    cubin_p = out_dir / f"{spec['name']}.cubin"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_p = td_p / "raw.sass"
        plan_p = td_p / "plan.json"
        raw_p.write_text(sass_103, encoding="utf-8")
        plan_p.write_text(json.dumps({
            "arch": "sm_103a",
            "kernels": {spec["entry"]: {"windows": [[0, n_ins]]}},
        }), encoding="utf-8")

        sf = subprocess.run(
            [str(cubit_bin), "stallfix", "--plan", str(plan_p), "--rules", str(table_path), "-o", str(sass_p), str(raw_p)],
            cwd=str(CUBIT_DIR), capture_output=True, text=True,
        )
        if sf.returncode != 0:
            raise RuntimeError(f"cubit stallfix(sm_103a) FAILED for {spec['name']}:\n{sf.stdout}\n{sf.stderr}")
        sf_rep = json.loads(sf.stdout)["kernels"][0]
        if sf_rep.get("high_stall_risk") or sf_rep.get("d1_sites"):
            raise RuntimeError(
                f"sm_103a stallfix high_risk/d1_sites in {spec['name']}: "
                f"hr={sf_rep.get('high_stall_risk')} d1={sf_rep.get('d1_sites')}"
            )

    env = dict(os.environ)
    env["CUBIT_VERIFY"] = "1"
    env["CUBIT_DEP_VERIFY"] = "1"
    env["CUBIT_DEP_TABLE"] = "sm103a"

    proc = subprocess.run(
        [str(cubit_bin), "asm", "--table", str(table_path), str(sass_p), "-o", str(cubin_p)],
        env=env, cwd=str(CUBIT_DIR), capture_output=True, text=True, check=False,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"cubit asm(sm_103a) failed for {spec['name']}:\n{out}")

    m_ver = re.search(r"CUBIT_VERIFY:\s+(\d+)\s+unprotected RAW,\s+(\d+)\s+broken WAR,\s+(\d+)\s+recycle-stale", out)
    m_ten = re.search(r"CUBIT_VERIFY_TENSOR:\s+(\d+)\s+source register\(s\).*?,\s+(\d+)\s+branch\(es\)", out)
    m_enc = re.search(r"Total:\s+(\d+)\s+encoded\s+\((\d+)\s+failed\)", out)
    m_dep = re.search(
        r"DEP_VERIFY\s+(\d+)\s+below a table cell,\s+(\d+)\s+waits closer than the arming distance.*?,\s+(\d+)\s+below a resource spacing,\s+(\d+)\s+below a default.*table\s+(\S+)\)",
        out,
    )
    assert m_ver and m_enc and m_dep, f"Unexpected cubit output for {spec['name']}:\n{out}"

    raw_haz, war_haz, recycle_stale = int(m_ver.group(1)), int(m_ver.group(2)), int(m_ver.group(3))
    tensor_src_haz = int(m_ten.group(1)) if m_ten else 0
    tensor_br_haz = int(m_ten.group(2)) if m_ten else 0
    encoded, failed = int(m_enc.group(1)), int(m_enc.group(2))
    dep_cell, dep_arm, dep_res, dep_dflt, dep_tbl = (
        int(m_dep.group(1)), int(m_dep.group(2)), int(m_dep.group(3)), int(m_dep.group(4)), m_dep.group(5)
    )

    if any((raw_haz, war_haz, tensor_src_haz, tensor_br_haz, failed, dep_cell, dep_arm, dep_dflt)) or dep_tbl != "sm_103a":
        raise RuntimeError(
            f"sm_103a verify failure on {spec['name']}: RAW={raw_haz} WAR={war_haz} "
            f"T_SRC={tensor_src_haz} T_BR={tensor_br_haz} failed={failed} "
            f"DEP(cell={dep_cell}, arm={dep_arm}, dflt={dep_dflt}, tbl={dep_tbl})"
        )

    rt = subprocess.run(
        [str(cubit_bin), "roundtrip-strict", "--table", str(table_path), str(cubin_p)],
        cwd=str(CUBIT_DIR), capture_output=True, text=True, check=False,
    )
    rt_out = (rt.stdout or "") + "\n" + (rt.stderr or "")
    if rt.returncode != 0 or "PASS" not in rt_out:
        raise RuntimeError(f"cubit roundtrip-strict(sm103a) failed for {cubin_p.name}:\n{rt_out}")

    hdr = subprocess.check_output(["readelf", "-h", str(cubin_p)], text=True)
    if "0x6006702" not in hdr:
        raise RuntimeError(f"Unexpected ELF Flags for sm_103a cubin {cubin_p}:\n{hdr}")

    sha256 = hashlib.sha256(cubin_p.read_bytes()).hexdigest()
    return {
        **meta,
        "arch": "sm_103a",
        "elf_flags": "0x6006702",
        "hsi": hsi,
        "instr_count": n_ins,
        "stallfix_raises": len(sf_rep.get("raises", [])),
        "d1_sites": 0,
        "high_stall_risk": 0,
        "cubin_bytes": cubin_p.stat().st_size,
        "sha256": sha256,
        "encoded": encoded,
        "failed": failed,
        "hazards_raw_war_tsrc_tbr": [raw_haz, war_haz, tensor_src_haz, tensor_br_haz],
        "dep_verify_sm103a_cell_arm_res_dflt": [dep_cell, dep_arm, dep_res, dep_dflt],
        "warp_spec_cross_role_recycle_notes": recycle_stale,
        "roundtrip_strict": "PASS",
        "file": cubin_p.name,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--cubit", type=Path, default=CUBIT_BIN)
    ap.add_argument("--table", type=Path, default=SM103A_TABLE)
    ap.add_argument("--layout", choices=["mmajor", "kmajor"], default="mmajor")
    ap.add_argument("--ldg-mod", default="EF")
    ap.add_argument("--hsi", type=int, default=4)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "arch": "sm_103a",
        "elf_flags": "0x6006702",
        "layout": args.layout,
        "ldg_mod": args.ldg_mod,
        "cubins": {},
    }
    sha_lines: list[str] = []

    print(f"=== Generating & CUBIT-Verifying 4 K3.1 SM103a x4c Cubins ({args.layout}, LDG={args.ldg_mod}, hsi={args.hsi}) ===")
    for sp in _base.K31_CUBIN_SPECS:
        rec = assemble_and_verify_sm103a(
            sp, args.out_dir, args.cubit, args.table,
            layout=args.layout, ldg_mod=args.ldg_mod, hsi=args.hsi,
        )
        manifest["cubins"][sp["name"]] = rec
        sha_lines.append(f"{rec['sha256']}  {rec['file']}")
        h = rec["hazards_raw_war_tsrc_tbr"]
        d = rec["dep_verify_sm103a_cell_arm_res_dflt"]
        print(
            f"  [PASS] {rec['file']:30s} | {rec['encoded']:3d}/{rec['encoded']:3d} | "
            f"{rec['cubin_bytes']:5d} B | stallfix={rec['stallfix_raises']:3d} d1=0 hr=0 | "
            f"haz={h[0]}/{h[1]}/{h[2]}/{h[3]} dep={d[0]}/{d[1]}/{d[2]}/{d[3]} | ELF=0x6006702 | rt=PASS"
        )

    (args.out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'SHA256SUMS'} and {args.out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
