#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build and strictly CUBIT_VERIFY=1 + CUBIT_VERIFY_FLOW=1 (0 RAW, 0 WAR, 0 recycle-stale)
all next-gen SM120 direct SASS L2::evict_first Hardware-PDL cubins for NemoChonk-Nano-95B (TP=1 & TP=2):

  1. k7_v2_pdl/   : dense_k7_v2 (.regcount 48, HMMA Y=1, pipelined LDS+tree FADD, PDL=2)
                    K in {1536, 2048, 3072, 4096, 6144}, M in {8, 16}
  2. k7_splitk/   : zero-atomic Split-K FP32-partials (57 cyc/tile, 8-way interleaved, PDL=2)
                    K in {1536, 2048, 3072, 4096}, M in {8, 16}
  3. k6_pdl/      : 3-funnel K=6 PDL=2 for lm_head (K=3072 -> 262K/131K) & MTP dense (K=2048, 4096, 6144)
  4. k4_pdl/      : 100%-coalesced WNT=4 1-funnel K=4 PDL=2 for lossless real-Hessian MTP draft lm_head (K=3072)
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
FLASH_SASS = ROOT / "tools" / "nemochonk_sm120" / "flash_pro6000" / "sass"
FLASH_SK = ROOT / "tools" / "nemochonk_sm120" / "flash_pro6000" / "sass_splitk"
OUT_ROOT = Path(__file__).resolve().parent

CUBIT_BIN = Path(os.environ.get("CUBIT_BIN", "/mnt/nvme/cubit/target/release/cubit"))
CUBIT_CWD = Path(os.environ.get("CUBIT_CWD", "/mnt/nvme/cubit"))
MERC_STUB = Path(os.environ.get("EXL3_MERC_STUB", str(ROOT / "kernels" / "sass" / "qmma_e4m3.merc.stub")))

JOBS: list[tuple[str, Path, Path, str, dict[str, str]]] = []


def add_job(subdir: str, gen: Path, filename: str, entry: str, env_vars: dict[str, str]) -> None:
    JOBS.append((subdir, gen, OUT_ROOT / subdir / filename, entry, env_vars))


# 1. K=7 v2 PDL=2 (.regcount 48, 5+ CTA/SM)
for kdim, wk in ((1536, 8), (2048, 8), (3072, 8), (3072, 16), (4096, 16), (6144, 16)):
    for m in (8, 16):
        suf = f"_wk{wk}" if kdim == 3072 else ""
        entry = f"exl3_dense_k7_m{m}_k{kdim}"
        add_job(
            "k7_v2_pdl",
            FLASH_SASS / "gen_exl3_dense_k7_v2.py",
            f"dense_k7_m{m}_k{kdim}{suf}.cubin",
            entry,
            {"K7_M": str(m), "K7_KDIM": str(kdim), "K7_WK": str(wk), "K7_PDL": "2", "K7_RING": "2", "K7_ENTRY": entry},
        )

# 2. K=7 Zero-Atomic Split-K PDL=2 (57 cyc/tile, 8-way interleaved, FP32 partials)
SPLITK_SPECS: list[tuple[int, int, int]] = [
    # K=768 (48 slices): GDP wo TP=2 (768->3072, 32 layers!)
    (768, 6, 4), (768, 4, 4), (768, 3, 4), (768, 2, 8),
    # K=1536 (96 slices): gdp_wo TP=1 (3072) & TP=2 (1536)
    (1536, 8, 4), (1536, 6, 4), (1536, 4, 8), (1536, 3, 8),
    # K=2048 (128 slices): sh_w2 / dsa_o_proj TP=2 (3072)
    (2048, 8, 4), (2048, 4, 8), (2048, 4, 4), (2048, 2, 8),
    # K=3072 (192 slices): idx_wqb(512), sh_w1(2048/4096), dsa_qkv(2304/4608), dense_w1(6144), wqkv_gate(9216)
    (3072, 12, 4), (3072, 8, 4), (3072, 6, 8), (3072, 4, 8), (3072, 3, 8), (3072, 2, 8),
    # K=4096 (256 slices): sh_w2 / dsa_o_proj TP=1 (3072)
    (4096, 8, 8), (4096, 8, 4), (4096, 4, 8), (4096, 2, 16),
    # K=6144 (384 slices): Dense ffn.w2 TP=2 (6144->3072, 4 layers!)
    (6144, 8, 8), (6144, 6, 8), (6144, 4, 8),
    # K=12288 (768 slices): Dense ffn.w2 TP=1 (12288->3072, 4 layers!)
    (12288, 8, 8), (12288, 6, 16), (12288, 4, 16),
]
for kdim, sk, wk in SPLITK_SPECS:
    for m in (8, 16):
        entry = f"exl3_dense_k7_sk{sk}_wk{wk}_m{m}_k{kdim}_pdl2"
        add_job(
            "k7_splitk",
            FLASH_SK / "gen_exl3_dense_k7_splitk.py",
            f"{entry}.cubin",
            entry,
            {
                "K7_M": str(m), "K7_KDIM": str(kdim), "K7_SK": str(sk), "K7_WK": str(wk),
                "K7_RING": "2", "K7_PDL": "2", "K7_OUT_FP32": "1", "K7_REUSE": "1",
                "K7_HMMA_STALL": "02", "K7_ENTRY": entry,
            },
        )

# 3. K=6 PDL=2 (3-funnel lm_head K=3072 + MTP dense K=2048, 4096, 6144)
for kdim, wk in ((3072, 8), (3072, 16), (2048, 8), (4096, 16), (6144, 16)):
    for m in (8, 16):
        suf = f"_wk{wk}" if kdim == 3072 else ""
        entry = f"exl3_dense_k6_m{m}_k{kdim}"
        add_job(
            "k6_pdl",
            FLASH_SASS / "gen_exl3_dense_k6.py",
            f"dense_k6_m{m}_k{kdim}{suf}.cubin",
            entry,
            {"K6_M": str(m), "K6_KDIM": str(kdim), "K6_WK": str(wk), "K6_PDL": "2", "K6_RING": "2", "K6_ENTRY": entry},
        )

# 4. K=4 WNT=4 PDL=2 (100%-coalesced 1-funnel lossless real-Hessian MTP draft lm_head K=3072)
for wk in (8, 16):
    for m in (8, 16):
        entry = f"exl3_dense_k4_m{m}_k3072"
        add_job(
            "k4_pdl",
            FLASH_SASS / "gen_exl3_dense_k4.py",
            f"dense_k4_m{m}_k3072_wk{wk}.cubin",
            entry,
            {"K4_M": str(m), "K4_KDIM": "3072", "K4_WNT": "4", "K4_WK": str(wk), "K4_PDL": "2", "K4_RING": "2", "K4_ENTRY": entry},
        )


def _run_one(job: tuple[str, Path, Path, str, dict[str, str]]) -> tuple[str, bool, str]:
    subdir, gen, out_cubin, entry, extra_env = job
    out_cubin.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nano_r6_sass_") as td:
        sass_p = Path(td) / f"{entry}.sass"
        env1 = os.environ.copy()
        env1.update(extra_env)
        r1 = subprocess.run([sys.executable, str(gen), str(sass_p)], env=env1, capture_output=True, text=True)
        if r1.returncode != 0:
            return (f"{subdir}/{out_cubin.name}", False, f"GEN FAIL: {r1.stderr.strip()}")
        env2 = os.environ.copy()
        env2["CUBIT_VERIFY"] = "1"
        env2["CUBIT_VERIFY_FLOW"] = "1"
        r2 = subprocess.run(
            [str(CUBIT_BIN), "asm", str(sass_p), "-o", str(out_cubin),
             "--kernel", entry, "--mercury-stub", str(MERC_STUB)],
            env=env2, cwd=str(CUBIT_CWD), capture_output=True, text=True,
        )
        if r2.returncode != 0:
            return (f"{subdir}/{out_cubin.name}", False, f"ASM FAIL: {(r2.stderr or r2.stdout).strip()[:400]}")
        return (f"{subdir}/{out_cubin.name}", True, f"{out_cubin.stat().st_size} B")


def main() -> int:
    print(f"Building {len(JOBS)} Nano R6 SM120 direct SASS PDL cubins via {CUBIT_BIN}...", flush=True)
    ok_n = 0
    fails: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=16) as ex:
        for name, ok, msg in ex.map(_run_one, JOBS):
            if ok:
                ok_n += 1
            else:
                fails.append((name, msg))
                print(f"  FAIL {name}: {msg}", flush=True)
    print(f"Summary: {ok_n}/{len(JOBS)} cubins built & CUBIT_VERIFY=1+FLOW=1 PASSED!", flush=True)
    if fails:
        return 1
    sums = []
    for p in sorted(OUT_ROOT.rglob("*.cubin")):
        rel = p.relative_to(OUT_ROOT)
        sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel}")
    (OUT_ROOT / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
