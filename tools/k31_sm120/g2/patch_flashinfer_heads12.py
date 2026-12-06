#!/usr/bin/env python3
"""FlashInfer's sparse-MLA SM120 prefill for 12 heads per rank (Kimi-K3.1-Pro at TP8: 96 heads / 8).

The single-group FP8 prefill kernel computes a 16-head tile per CTA and is written for any head count below the
tile (zero-padded query rows; loads and stores gated by the valid count) - that is how 8 heads run. Only the list of
instantiated head counts stops at {8, 16} for the inline-scale record family (DSV3_2 / GLM_NSA / GLM53_NOPE), so a
12-head call of more than 64 tokens finds no prefill kernel. This patcher adds the instantiation:

    execution/attention_plan.h, visit_prefill_heads:   + if constexpr (sg && inline_scale) { HEAD(12) }

and, because the installed package may carry a prebuilt library of the unpatched sources that would be loaded
instead, moves that library aside so the module is rebuilt from the sources on its next use (about a minute).

    python3 patch_flashinfer_heads12.py [--check] [--keep-prebuilt] [--build]

--check: only report whether the anchor is there / the patch is applied. --build: build the module at once (needs a
visible GPU or FLASHINFER_CUDA_ARCH_LIST) instead of on its first use. Idempotent. Exit 0 = patched (or, with
--check, patchable or patched); 1 = the anchor was not found.
"""
from __future__ import annotations

import argparse
import os
import sys

ANCHOR = "    HEAD(8) HEAD(16)\n  }\n"
ADDED = "  if constexpr (sg && inline_scale) {\n    HEAD(12)\n  }\n"
MODULE = "sparse_mla_sm120"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--keep-prebuilt", action="store_true")
    ap.add_argument("--build", action="store_true", help="build the module from the patched sources right away")
    args = ap.parse_args()
    from flashinfer.jit import env as jit_env

    header = jit_env.FLASHINFER_INCLUDE_DIR / "flashinfer/attention/sparse_mla_sm120/execution/attention_plan.h"
    text = header.read_text()
    applied = ANCHOR + ADDED in text
    if not applied and text.count(ANCHOR) != 1:
        print(f"FAIL: {header}: the anchor occurs {text.count(ANCHOR)} times, expected once")
        return 1
    if args.check:
        print(f"{header}: {'patched' if applied else 'anchor found, not patched'}")
        return 0
    if not applied:
        header.write_text(text.replace(ANCHOR, ANCHOR + ADDED))
    print(f"{header}: single-group prefill of the inline-scale records now instantiates 12 heads"
          + (" (was already patched)" if applied else ""))
    if not args.keep_prebuilt:
        from flashinfer.jit.mla import gen_sparse_mla_sm120_module

        try:
            spec = gen_sparse_mla_sm120_module()
        except RuntimeError as ex:
            # without a visible GPU the target architecture must be named: FLASHINFER_CUDA_ARCH_LIST=12.0f
            print(f"FAIL: the module's build description is not available ({ex}); the prebuilt library was not moved")
            return 1
        moved = 0
        for path in spec.get_library_paths() if spec.is_aot else ():
            if path.exists():
                os.replace(path, str(path) + ".unpatched")
                moved += 1
                print(f"moved aside the prebuilt {path}")
        print(f"prebuilt libraries moved aside: {moved}; the module builds from the sources on first use")
        if args.build:   # now, in this process, so that a server's workers find it built
            spec = gen_sparse_mla_sm120_module()
            spec.build_and_load()
            print(f"built: {spec.jit_library_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
