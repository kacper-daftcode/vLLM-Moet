#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent installer for K31CompactTieringSpec v2 (`k31_compact_kv_offload_v2.py`).

Installs `k31_compact_kv_offload_v2.py` as `k31_compact_kv_offload.py` into the target
vLLM r12 image/container site-packages (and `/opt/vllm-moet/k31_fast_sm120/` if present),
creating `.v1.bak` backups on first install and verifying SHA256 + Python AST syntax.

Safe by design:
  - Idempotent: re-running when already installed is a verified no-op.
  - Supports `--check`, `--dry-run`, and `--target-dir` for CI / ephemeral container tests.
"""
from __future__ import annotations

import argparse
import hashlib
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = 'SPEC_IMPL_VERSION = "k31_compact_v2_dual_numa"'
DEFAULT_SRC = Path(__file__).resolve().parent / "k31_compact_kv_offload_v2.py"
DEFAULT_TARGETS = (
    Path("/usr/local/lib/python3.14/dist-packages/k31_compact_kv_offload.py"),
    Path("/opt/vllm-moet/k31_fast_sm120/k31_compact_kv_offload.py"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _install_one(src: Path, dst: Path, *, dry_run: bool, check_only: bool) -> str:
    src_hash = _sha256(src)
    if dst.exists() and _sha256(dst) == src_hash:
        return f"OK (already v2, sha256={src_hash[:12]}): {dst}"
    if check_only:
        cur = _sha256(dst)[:12] if dst.exists() else "missing"
        return f"NEEDS_UPDATE (cur={cur}, want={src_hash[:12]}): {dst}"
    if dry_run:
        return f"DRY_RUN would install v2 ({src_hash[:12]}) -> {dst}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    bak = dst.with_suffix(".py.v1.bak")
    if dst.exists() and not bak.exists():
        shutil.copy2(dst, bak)
    tmp = dst.with_suffix(".py.tmp_v2")
    shutil.copy2(src, tmp)
    py_compile.compile(str(tmp), doraise=True)
    tmp.replace(dst)
    assert _sha256(dst) == src_hash
    return f"INSTALLED v2 (sha256={src_hash[:12]}, backup={bak.name if bak.exists() else 'none'}): {dst}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument(
        "--target-dir",
        type=Path,
        action="append",
        default=[],
        help="Override target directory (repeatable); installs k31_compact_kv_offload.py inside.",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    if not args.src.is_file():
        print(f"ERROR: source not found: {args.src}", file=sys.stderr)
        return 2
    src_text = args.src.read_text(encoding="utf-8")
    if MARKER not in src_text:
        print(f"ERROR: source missing v2 marker {MARKER!r}", file=sys.stderr)
        return 2

    if args.target_dir:
        targets = [d / "k31_compact_kv_offload.py" for d in args.target_dir]
    else:
        targets = [p for p in DEFAULT_TARGETS if p.parent.is_dir()]
        if not targets:
            print("ERROR: no default target directories exist; pass --target-dir", file=sys.stderr)
            return 2

    rc = 0
    for dst in targets:
        msg = _install_one(args.src, dst, dry_run=args.dry_run, check_only=args.check)
        print(msg)
        if msg.startswith("NEEDS_UPDATE"):
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
