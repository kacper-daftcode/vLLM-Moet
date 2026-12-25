#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M5 patcher enabling fused side-stream `_mxfp8_prologue`
(`norm_rope("kv")` + `fused_q_into` + shared `QuantizedActivation(q_c)`) for
`nvfp4_ds_mla` on `FlashInferMLASparseSM120Impl`.

Root cause fixed (Swarm-M5C Target B audit):
  `vllm/models/glm_loop/nvidia/attention.py:1014` checked
  `self.kv_cache_dtype == "fp8_ds_mla"` even though line 1022 explicitly allows
  `"nvfp4_ds_mla"` and `norm_rope_quant` (`kernels.py:228-259`) already implements
  exact SM120 PTX `nvfp4_ds_mla` encoding (`cvt.rn.satfinite.e2m1x2.f32` +
  permuted `8*(s%4)+(s//4)` UE4M3 scales). Fixing that check + line 1339's
  `_FLASHINFER_SPARSE_IMPLS` guard unlocks:
    1. Side-stream overlapped `norm_rope("kv")` (RMSNorm + RoPE + NVFP4 cache store)
       behind `q_b_proj` + `wq_b`,
    2. Shared `QuantizedActivation(q_c)` across `q_b_proj` & `indexer.wq_b`
       (eliminates 21/step duplicate `K=2048` MXFP8 quantizations),
    3. Side-stream overlapped `fused_q_into` behind `W_UK` bmm, eliminating all
       106/step `CatArrayBatchedCopy` launches!
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER = "[vllm-moet-glm54-sm120]:m5-nvfp4-mxfp8-prologue"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


HUNKS: tuple[Hunk, ...] = (
    Hunk(
        name="enable_mxfp8_prologue_for_nvfp4_ds_mla",
        old=(
            "        if (\n"
            "            q_b is None\n"
            '            and self.kv_cache_dtype == "fp8_ds_mla"\n'
            "            and not self.use_pcp\n"
            "            and self._vllm_config.parallel_config.decode_context_parallel_size == 1\n"
            "        ):\n"
        ),
        new=(
            f"        # {MARKER}\n"
            "        if (\n"
            "            q_b is None\n"
            '            and self.kv_cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla")\n'
            "            and not self.use_pcp\n"
            "            and self._vllm_config.parallel_config.decode_context_parallel_size == 1\n"
            "        ):\n"
        ),
    ),
    Hunk(
        name="use_flashinfer_sparse_impls_in_can_pregather",
        old=(
            "        if isinstance(self.impl, FlashInferMLASparseImpl):\n"
            "            can_pregather = (\n"
            "                isinstance(self, GlmLoopLaterCycleAttention) or not self.impl.use_shardq\n"
            "            )\n"
        ),
        new=(
            "        if isinstance(self.impl, _FLASHINFER_SPARSE_IMPLS):\n"
            "            can_pregather = (\n"
            "                isinstance(self, GlmLoopLaterCycleAttention) or not self.impl.use_shardq\n"
            "            )\n"
        ),
    ),
)

REL_PATH = "models/glm_loop/nvidia/attention.py"


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    import vllm  # type: ignore[import-not-found]

    return pathlib.Path(vllm.__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    path = discover_vllm_root(args.vllm_root) / REL_PATH
    src = path.read_text(encoding="utf-8")
    if MARKER in src:
        compile(ast.parse(src, filename=str(path)), str(path), "exec")
        status = "already-patched"
    else:
        out = src
        for h in HUNKS:
            cnt = out.count(h.old)
            if cnt != 1:
                raise AssertionError(f"Anchor mismatch in {REL_PATH} [{h.name}]: count={cnt}")
            out = out.replace(h.old, h.new, 1)
        compile(ast.parse(out, filename=str(path)), str(path), "exec")
        if args.apply:
            path.write_text(out, encoding="utf-8")
            status = "patched"
        else:
            status = "would-patch"
    mode_tag = "apply" if args.apply else "check"
    print(f"[{mode_tag}] {REL_PATH}: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
