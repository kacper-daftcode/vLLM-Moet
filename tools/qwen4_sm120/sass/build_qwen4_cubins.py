#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and CUBIT_VERIFY SM120 SASS EXL3 MUL1 decode-wave cubins for Qwen4-35B-A3B
(H=2048, I=512, TP=1 on single RTX 5090), covering K=5 and K=6 (gate/up wide + down guarded).

All geometries are clean powers of two (up: GROUPS=16 -> shift5 wide guard; down: GROUPS=64 ->
shift6 guard, regcount=64, 0 unprotected RAW / 0 broken WAR / 0 recycle-stale).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

GEN_DIR = Path(os.environ.get("EXL3_SASS_GEN_DIR", "./exl3-glm-sass/gen"))
STUB = Path(os.environ.get("EXL3_MERC_STUB", "./exl3-glm-sass/toolchain/qmma_e4m3.merc.stub"))
CUBIT = Path(os.environ.get("CUBIT_BIN", "cubit"))
CUBIT_TABLES = Path(os.environ.get("CUBIT_TABLES_DIR", "./cubit-tables-bin"))
OUT_DIR = Path(__file__).resolve().parent / "out"


def _run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.run(cmd, env=e, cwd=str(cwd) if cwd else None, check=True)


def _inject_down_shift6_guard(src_sass: Path, dst_sass: Path) -> None:
    """Inject empty-group guard for GROUPS=64 down canon (expert = ctaid >> 6) using gen_m8_guard's
    audited SHIFT7 block with the shift immediate changed from 0x7 to 0x6."""
    sys.path.insert(0, str(GEN_DIR))
    import gen_m8_guard as gm  # type: ignore

    old = "SHF.R.U32.HI R2, RZ, 0x7, R2 ;  // slot = expert"
    assert old in gm.GUARD_SHIFT7
    guard = gm.GUARD_SHIFT7.replace(old, "SHF.R.U32.HI R2, RZ, 0x6, R2 ;  // expert = ctaid>>6 (GROUPS=64)")
    lines = src_sass.read_text(encoding="utf-8").splitlines(keepends=True)
    gm.first_use_audit([l for l in lines if l.lstrip().startswith("[B")])
    out = []
    injected_param = injected_guard = False
    for ln in lines:
        if not injected_param and ln.strip() == ".param u64 d_c":
            out.append(ln)
            out.append("    .param u64 d_rmap\n")
            injected_param = True
            continue
        if injected_param and not injected_guard and ln.lstrip().startswith("[B"):
            out.append(guard)
            injected_guard = True
        out.append(ln)
    assert injected_param and injected_guard
    dst_sass.write_text("".join(out), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []

    for K in (5, 6):
        up_raw = OUT_DIR / f"uk{K}_m8_k2048_n512.sass"
        up_w = OUT_DIR / f"uk{K}_m8w_k2048_n512.sass"
        up_cubin = OUT_DIR / f"uk{K}_m8w_k2048_n512.cubin"
        _run(
            [sys.executable, str(GEN_DIR / "gen_exl3_wave_k56g.py"), str(up_raw)],
            env={"K56_BITS": str(K), "K56_DIR": "up", "K56_M": "8",
                 "K56_KDIM": "2048", "K56_NDIM": "512", "K56_WK": "16"},
        )
        _run([sys.executable, str(GEN_DIR / "gen_m8_guard.py"), str(up_raw), str(up_w), "shift5"])
        _run(
            [str(CUBIT), "asm", str(up_w), "-o", str(up_cubin),
             "--kernel", f"exl3_wave_uk{K}cb2", "--mercury-stub", str(STUB)],
            env={"CUBIT_VERIFY": "1"},
            cwd=CUBIT_TABLES,
        )
        built.append(up_cubin)

        dn_raw = OUT_DIR / f"dk{K}_m8_k512_n2048.sass"
        dn_g = OUT_DIR / f"dk{K}_m8g_k512_n2048.sass"
        dn_cubin = OUT_DIR / f"dk{K}_m8g_k512_n2048.cubin"
        _run(
            [sys.executable, str(GEN_DIR / "gen_exl3_wave_k56g.py"), str(dn_raw)],
            env={"K56_BITS": str(K), "K56_DIR": "dn", "K56_M": "8",
                 "K56_KDIM": "512", "K56_NDIM": "2048", "K56_WK": "8"},
        )
        _inject_down_shift6_guard(dn_raw, dn_g)
        _run(
            [str(CUBIT), "asm", str(dn_g), "-o", str(dn_cubin),
             "--kernel", f"exl3_wave_dk{K}cb2", "--mercury-stub", str(STUB)],
            env={"CUBIT_VERIFY": "1"},
            cwd=CUBIT_TABLES,
        )
        built.append(dn_cubin)

    sums = []
    for p in sorted(built):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.name}")
        print(f"VERIFIED: {p.name:28s} {p.stat().st_size:6d} B  sha256={h[:16]}")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
