#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate and CUBIT_VERIFY SM120 direct SASS L2::evict_first EXL3 MUL1 K=7 dense cubins
covering ALL NemoChonk-Flash-422B (TP=1, TP=2, TP=4) K widths:
  - WK=8  (256t, 4 CTA/SM): K in {640, 1280, 1536, 1792, 2048, 2560}
  - WK=16 (512t, 2 CTA/SM): K in {3584, 4096, 5632, 7168, 8192}
for both M=8 and M=16 (22 cubins total).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]  # /workspace/vllm-moet
DENSE_GEN = ROOT / "tools" / "qwen4_sm120" / "sass" / "gen_exl3_dense_k7.py"
STUB = Path(os.environ.get("EXL3_MERC_STUB", str(ROOT / "kernels" / "sass" / "qmma_e4m3.merc.stub")))
CUBIT = Path(os.environ.get("CUBIT_BIN", "/root/workspace/cubit/target/release/cubit"))
CUBIT_CWD = Path(os.environ.get("CUBIT_CWD", "/root/workspace/cubit"))
OUT_DIR = Path(__file__).resolve().parent

SPECS: list[tuple[int, int]] = [
    # (K_dim, WK)
    (640, 8),
    (1280, 8),
    (1536, 8),
    (1792, 8),
    (2048, 8),
    (2560, 8),
    (3584, 16),
    (4096, 16),
    (5632, 16),
    (7168, 16),
    (8192, 16),
]


def _run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    e = os.environ.copy()
    if env:
        e.update(env)
    subprocess.run(cmd, env=e, cwd=str(cwd) if cwd else None, check=True)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="flash_sass_k7_") as td:
        tmp = Path(td)
        for k_dim, wk in SPECS:
            for m in (8, 16):
                entry = f"exl3_dense_k7_m{m}_k{k_dim}"
                d_sass = tmp / f"dense_k7_m{m}_k{k_dim}.sass"
                d_cubin = OUT_DIR / f"dense_k7_m{m}_k{k_dim}.cubin"
                _run(
                    [sys.executable, str(DENSE_GEN), str(d_sass)],
                    env={
                        "K7_M": str(m),
                        "K7_KDIM": str(k_dim),
                        "K7_WK": str(wk),
                        "K7_ENTRY": entry,
                        "K7_HOIST_UR": "1",
                    },
                )
                _run(
                    [
                        str(CUBIT), "asm", str(d_sass), "-o", str(d_cubin),
                        "--kernel", entry, "--mercury-stub", str(STUB),
                    ],
                    env={"CUBIT_VERIFY": "1", "CUBIT_VERIFY_FLOW": "1"},
                    cwd=CUBIT_CWD,
                )
                built.append(d_cubin)

    sums = []
    for p in sorted(built):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sums.append(f"{h}  {p.name}")
        print(f"VERIFIED: {p.name:30s} {p.stat().st_size:7d} B  sha256={h[:16]}")
    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"All {len(built)} Flash SM120 K=7 SASS cubins built & CUBIT_VERIFY=1+FLOW=1 PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
