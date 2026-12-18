#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Overlay Mistral5-NemoChonk-Preview Python & JSON files onto the matching vLLM base package."""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fork", type=Path, required=True, help="Mistral5-NemoChonk-Preview/vllm directory")
    ap.add_argument("--target", type=Path, required=True, help="Installed vllm package directory")
    args = ap.parse_args()

    assert args.fork.is_dir(), f"missing fork dir {args.fork}"
    assert args.target.is_dir(), f"missing target dir {args.target}"

    added, modified = 0, 0
    for root, dirs, files in os.walk(args.fork):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in files:
            if not (fn.endswith(".py") or fn.endswith(".json") or fn.endswith(".md")):
                continue
            src = Path(root) / fn
            rel = src.relative_to(args.fork)
            dst = args.target / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                added += 1
            elif not filecmp.cmp(src, dst, shallow=False):
                shutil.copy2(src, dst)
                modified += 1
    print(f"apply_mistral_fork: overlaid {added} added + {modified} modified files onto {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
