#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and CUBIT_VERIFY SM120 SASS EXL3 MUL1 L2::evict_first decode-wave cubins for
Qwen4-35B-A3B (H=2048, I=512, TP=1 on single RTX 5090), covering K=5 and K=6:
  - gate/up wide guarded (GROUPS=16 -> shift5): WK=16 (512t) and WK=8 (256t, 4 CTA/SM)
  - down guarded (GROUPS=64 -> shift6): WK=8 (256t, 4 CTA/SM)
All cubins carry the SM120 L2::evict_first weight cache policy (UR6:UR7=0x12f00000 on
LDGSTS.E.BYPASS.128 streaming weight loads, activation LDGSTS.E kept on UR4, normal STG.E.U16,
.regcount 64, 0 RAW/WAR/recycle-stale hazards).
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GEN_DIR = Path(os.environ.get("EXL3_SASS_GEN_DIR", "./exl3-glm-sass/gen"))
STUB = Path(os.environ.get("EXL3_MERC_STUB", "./exl3-glm-sass/toolchain/qmma_e4m3.merc.stub"))
CUBIT = Path(os.environ.get("CUBIT_BIN", "cubit"))
CUBIT_TABLES = Path(os.environ.get("CUBIT_TABLES_DIR", "./cubit-tables-bin"))
OUT_DIR = Path(__file__).resolve().parent / "out"

WEIGHT_LDGSTS_RE = re.compile(
    r"LDGSTS\.E(?:\.BYPASS)?\.(?:64|128) \[R10(?:\+0x[0-9a-fA-F]+)?\], desc\[UR4\]\[(R12|R46|R48)\.64\] ;"
)
ACT_LDGSTS_RE = re.compile(r"LDGSTS\.E \[R14(?:\+0x[0-9a-fA-F]+)?\], desc\[UR4\]\[R50\.64")


def _run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.run(cmd, env=e, cwd=str(cwd) if cwd else None, check=True)


def _inject_down_shift6_guard(src_sass: Path, dst_sass: Path) -> None:
    """Inject empty-group guard for GROUPS=64 down canon (expert = ctaid >> 6)."""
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


def _apply_l2ef(src_sass: Path, dst_sass: Path) -> tuple[int, int]:
    """Redirect streaming weight LDGSTS.E.BYPASS.128 to UR6:UR7=0x12f00000 (L2::evict_first)."""
    txt = src_sass.read_text(encoding="utf-8")
    assert ".regcount 64" in txt, f"{src_sass}: expected .regcount 64"
    assert not re.search(r"\bUR[67]\b", txt), f"{src_sass}: UR6/UR7 already used"

    lines = txt.splitlines(keepends=True)
    ldcu_hits = [
        i for i, ln in enumerate(lines)
        if not ln.lstrip().startswith("//") and "LDCU.64 UR4, c[0x0][0x358] ;" in ln
    ]
    assert len(ldcu_hits) == 2, f"{src_sass}: expected 2 LDCU.64 UR4 anchors, got {len(ldcu_hits)}"
    body_ldcu = ldcu_hits[1]
    assert "@P0 EXIT" in lines[body_ldcu - 1], f"{src_sass}: expected @P0 EXIT before body LDCU"

    out: list[str] = []
    w_rewritten = 0
    a_kept = 0
    stg_kept = 0
    for idx, ln in enumerate(lines):
        if idx == body_ldcu:
            out.append(ln)
            out.append("    [B------:R-:W-:-:S01] UMOV UR6, URZ ;  // L2::evict_first policy lo\n")
            out.append("    [B------:R-:W-:-:S06] UMOV UR7, 0x12f00000 ;  // L2::evict_first policy hi\n")
            continue
        if not ln.lstrip().startswith("//") and WEIGHT_LDGSTS_RE.search(ln):
            out.append(ln.replace("desc[UR4]", "desc[UR6]", 1))
            w_rewritten += 1
            continue
        if not ln.lstrip().startswith("//") and ACT_LDGSTS_RE.search(ln):
            a_kept += 1
        if not ln.lstrip().startswith("//") and "STG.E.U16" in ln:
            stg_kept += 1
        out.append(ln)
    assert w_rewritten > 0 and a_kept > 0 and stg_kept == 1, (
        f"{src_sass}: anchor mismatch w={w_rewritten} a={a_kept} stg={stg_kept}"
    )
    dst_sass.write_text("".join(out), encoding="utf-8")
    return w_rewritten, a_kept


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="qwen4_sass_") as td:
        tmp = Path(td)
        for K in (5, 6):
            for wk, suffix in ((16, ""), (8, "_wk8")):
                up_raw = tmp / f"uk{K}_wk{wk}_raw.sass"
                up_w = tmp / f"uk{K}_wk{wk}_w.sass"
                up_ef = tmp / f"uk{K}_wk{wk}_ef.sass"
                up_cubin = OUT_DIR / f"uk{K}_m8w{suffix}_k2048_n512.cubin"
                _run(
                    [sys.executable, str(GEN_DIR / "gen_exl3_wave_k56g.py"), str(up_raw)],
                    env={"K56_BITS": str(K), "K56_DIR": "up", "K56_M": "8",
                         "K56_KDIM": "2048", "K56_NDIM": "512", "K56_WK": str(wk),
                         "K56_HMMA_STALL": "02", "K56_U64LAT": "6"},
                )
                _run([sys.executable, str(GEN_DIR / "gen_m8_guard.py"), str(up_raw), str(up_w), "shift5"])
                w_cnt, a_cnt = _apply_l2ef(up_w, up_ef)
                _run(
                    [str(CUBIT), "asm", str(up_ef), "-o", str(up_cubin),
                     "--kernel", f"exl3_wave_uk{K}cb2", "--mercury-stub", str(STUB)],
                    env={"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"},
                    cwd=CUBIT_TABLES,
                )
                print(f"  L2EF {up_cubin.name}: {w_cnt} weight LDGSTS -> UR6, {a_cnt} act kept on UR4")
                built.append(up_cubin)

            dn_raw = tmp / f"dk{K}_raw.sass"
            dn_g = tmp / f"dk{K}_g.sass"
            dn_ef = tmp / f"dk{K}_ef.sass"
            dn_cubin = OUT_DIR / f"dk{K}_m8g_k512_n2048.cubin"
            _run(
                [sys.executable, str(GEN_DIR / "gen_exl3_wave_k56g.py"), str(dn_raw)],
                env={"K56_BITS": str(K), "K56_DIR": "dn", "K56_M": "8",
                     "K56_KDIM": "512", "K56_NDIM": "2048", "K56_WK": "8",
                     "K56_HMMA_STALL": "02", "K56_U64LAT": "6"},
            )
            _inject_down_shift6_guard(dn_raw, dn_g)
            w_cnt, a_cnt = _apply_l2ef(dn_g, dn_ef)
            _run(
                [str(CUBIT), "asm", str(dn_ef), "-o", str(dn_cubin),
                 "--kernel", f"exl3_wave_dk{K}cb2", "--mercury-stub", str(STUB)],
                env={"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"},
                cwd=CUBIT_TABLES,
            )
            print(f"  L2EF {dn_cubin.name}: {w_cnt} weight LDGSTS -> UR6, {a_cnt} act kept on UR4")
            built.append(dn_cubin)

        # Direct SM120 SASS L2::evict_first EXL3 MUL1 K=7 dense canons (M=8/16, K=2048/4096)
        dense_gen = Path(__file__).resolve().parent / "gen_exl3_dense_k7.py"
        for M, K_dim, wk in ((8, 2048, 8), (16, 2048, 8), (8, 4096, 16), (16, 4096, 16)):
            entry = f"exl3_dense_k7_m{M}_k{K_dim}"
            d_sass = tmp / f"dense_k7_m{M}_k{K_dim}.sass"
            d_cubin = OUT_DIR / f"dense_k7_m{M}_k{K_dim}.cubin"
            _run(
                [sys.executable, str(dense_gen), str(d_sass)],
                env={"K7_M": str(M), "K7_KDIM": str(K_dim), "K7_WK": str(wk), "K7_ENTRY": entry,
                     "K7_HOIST_UR": os.environ.get("K7_HOIST_UR", "1")},
            )
            _run(
                [str(CUBIT), "asm", str(d_sass), "-o", str(d_cubin),
                 "--kernel", entry, "--mercury-stub", str(STUB)],
                env={"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"},
                cwd=CUBIT_TABLES,
            )
            built.append(d_cubin)

    sums = []
    for p in sorted(built):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.name}")
        print(f"VERIFIED: {p.name:32s} {p.stat().st_size:6d} B  sha256={h[:16]}")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
