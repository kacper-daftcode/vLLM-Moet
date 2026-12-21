#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and strictly CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 (0 RAW, 0 WAR, 0 recycle-stale)
all production SM120 direct SASS L2::evict_first EXL3 K=7 Split-K cubins for NemoChonk-Flash-422B.

Outputs verified `.cubin` files into `./cubins/` and writes `./SHA256SUMS`.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
GEN = HERE / "gen_exl3_dense_k7_splitk.py"
OUT_DIR = HERE / "cubins"
CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/root/workspace/cubit/target/release/cubit"))
CUBIT_CWD = Path(os.environ.get("CUBIT_CWD", "/root/workspace/cubit"))
MERC_STUB = Path(os.environ.get("EXL3_MERC_STUB", "/workspace/vllm-moet/kernels/sass/qmma_e4m3.merc.stub"))

# Production Split-K cubin matrix: (M, K, SK, WK, PDL)
# Covers all TP=4 / TP=2 / TP=1 narrow shapes (K=5632, 1536) plus extra K widths (640, 1792, 2048),
# in both non-PDL (pdl=0) and Hardware PDL (pdl=1/2) variants.
SPECS: list[tuple[int, int, int, int, int]] = [
    # K=5632 (352 slices):
    #   - SK=11, WK=8 (CHUNK=4): winner on idx_wqb (N=1024), down_proj (N=1536), sh_w1 (N=1792)
    #   - SK=11, WK=4 (CHUNK=8): winner on dsa_wqkv (N=2560), tp2_w1 (N=3584)
    #   - SK=22, WK=4 (CHUNK=4): ultra-narrow M=16 winner on idx_wqb (N=1024)
    #   - SK=8,  WK=4 (CHUNK=11): winner on tp1_wqkv (N=5120) M=1..4 & tp2_w1 M=16
    #   - SK=4,  WK=8 (CHUNK=11): winner on tp1_wqkv (N=5120) M=8..16
    #   - SK=2,  WK=8 (CHUNK=22): wide-N fallback
    *((m, 5632, sk, wk, pdl)
      for m in (8, 16)
      for sk, wk in ((2, 8), (4, 8), (8, 4), (11, 4), (11, 8), (22, 4))
      for pdl in (0, 1, 2)),

    # K=1536 (96 slices):
    #   - SK=8,  WK=4 (CHUNK=3): winner on up_proj (N=1408) & tp2_up (N=2816) M=1..8
    #   - SK=12, WK=4 (CHUNK=2): co-winner on up_proj (N=1408)
    #   - SK=4,  WK=8 (CHUNK=3): winner on tp2_up (N=2816) M=1..4
    #   - SK=6,  WK=4 (CHUNK=4): winner on tp2_up (N=2816) M=8..16
    #   - SK=3,  WK=8 (CHUNK=4): winner on tp2_up M=16
    *((m, 1536, sk, wk, pdl)
      for m in (8, 16)
      for sk, wk in ((3, 8), (4, 8), (6, 4), (8, 4), (12, 4))
      for pdl in (0, 2)),

    # Additional Flash narrow K widths: K=1792 (112 slices), K=2048 (128 slices), K=640 (40 slices)
    *((m, 1792, sk, wk, pdl)
      for m in (8, 16)
      for sk, wk in ((2, 8), (4, 4), (7, 4))
      for pdl in (0, 2)),
    *((m, 2048, sk, wk, pdl)
      for m in (8, 16)
      for sk, wk in ((2, 8), (4, 8), (4, 4), (8, 4))
      for pdl in (0, 2)),
    *((m, 640, sk, wk, pdl)
      for m in (8, 16)
      for sk, wk in ((2, 4), (5, 4))
      for pdl in (0, 2)),
]


def _entry_name(m: int, k: int, sk: int, wk: int, pdl: int) -> str:
    return f"exl3_dense_k7_sk{sk}_wk{wk}_m{m}_k{k}" + (f"_pdl{pdl}" if pdl else "")


def _build_one(spec: tuple[int, int, int, int, int]) -> tuple[str, bool, str]:
    m, k, sk, wk, pdl = spec
    entry = _entry_name(m, k, sk, wk, pdl)
    out_cubin = OUT_DIR / f"{entry}.cubin"
    with tempfile.TemporaryDirectory(prefix="k7sk_") as td:
        sass_p = Path(td) / f"{entry}.sass"
        env = os.environ.copy()
        env.update({
            "K7_M": str(m),
            "K7_KDIM": str(k),
            "K7_SK": str(sk),
            "K7_WK": str(wk),
            "K7_RING": "2",
            "K7_PDL": str(pdl),
            "K7_OUT_FP32": "1",
            "K7_REUSE": "1",
            "K7_HMMA_STALL": "02",
            "K7_ENTRY": entry,
        })
        r1 = subprocess.run([sys.executable, str(GEN), str(sass_p)], env=env, capture_output=True, text=True)
        if r1.returncode != 0:
            return (entry, False, r1.stderr)
        env2 = os.environ.copy()
        env2.update({"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"})
        r2 = subprocess.run(
            [str(CUBIT_BIN), "asm", str(sass_p), "-o", str(out_cubin),
             "--kernel", entry, "--mercury-stub", str(MERC_STUB)],
            env=env2, cwd=str(CUBIT_CWD), capture_output=True, text=True,
        )
        txt = r2.stdout + r2.stderr
        ok_v = "CUBIT_VERIFY: 0 unprotected RAW, 0 broken WAR, 0 recycle-stale" in txt
        ok_f = "CUBIT_VERIFY_FLOW: 0 unprotected RAW, 0 broken WAR, 0 recycle-stale" in txt
        if r2.returncode != 0 or not (ok_v and ok_f):
            return (entry, False, f"rc={r2.returncode} ok_v={ok_v} ok_f={ok_f}\n{txt[:500]}")
        return (entry, True, r1.stdout.strip())


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(_build_one, SPECS))

    bad = [r for r in results if not r[1]]
    if bad:
        for e, _, msg in bad[:5]:
            print(f"FAIL {e}: {msg}", file=sys.stderr)
        return 1

    sums = []
    for p in sorted(OUT_DIR.glob("*.cubin")):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  cubins/{p.name}")
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"STRICTLY VERIFIED (0 RAW, 0 WAR, 0 recycle-stale): {len(sums)} cubins -> {OUT_DIR}")
    print(f"Wrote {HERE / 'SHA256SUMS'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
