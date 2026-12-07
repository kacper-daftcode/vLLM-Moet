#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 Zero-Plane 12+4 bit-exact BF16 `lm_head` patcher for DeepSeek-V4.1.

Provides a 100% bit-exact BF16 alternative to MXFP8 `lm_head` at decode token counts
(`M <= 8`, automatic handoff to standard BF16/cuBLAS for `M > 8`). Packs `lm_head.weight`
into Zero-Plane 12+4 (`W_lo8`, `W_mid4`, and `W_hi4` in SM120 VMM `COMP_GENERIC=1`) via a
GPU SM kernel on the first eager call and falls back cleanly to RAW BF16 if calibration
falls below `VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC` (default 0.85) or VMM grant fails.

Patched file: `vllm/models/deepseek_v41/nvidia/model.py` (`DeepseekV41LLMForCausalLM.compute_logits`).
Compatible with both stock `model.py` and `model.py` already patched by
`tools/dsv41_sm120/patch_vllm_target_lm_head_mxfp8_sm120.py`.

Runtime switch:
  VLLM_MOET_ZPLANE_LMHEAD=1     default 0 (off; zero overhead when off).

Usage:
  python3 patch_vllm_zplane_lm_head_sm120.py [--file PATH] [--out PATH] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_PATH = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/nvidia/model.py")
MARKER = "[vllm-moet] sm_120 target lm_head Zero-Plane 12+4"

CLASS_ANCHOR = "class DeepseekV41LLMForCausalLM(\n"
COMPUTE_LOGITS_ANCHOR = (
    "    def compute_logits(\n"
    "        self,\n"
    "        hidden_states: torch.Tensor,\n"
    "    ) -> torch.Tensor | None:\n"
)

HELPER = f'''# {MARKER} (tools/sm120_zplane/patch_vllm_zplane_lm_head_sm120.py)
_MOET_LM_HEAD_ZPLANE_CACHE: dict = {{}}
_MOET_LM_HEAD_ZPLANE_MOD = None


def _moet_zplane_lm_head_requested() -> bool:
    import os

    return os.environ.get("VLLM_MOET_ZPLANE_LMHEAD", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _moet_load_zplane_lm_head_mod():
    global _MOET_LM_HEAD_ZPLANE_MOD
    import os
    import sys

    if _MOET_LM_HEAD_ZPLANE_MOD is not None:
        return _MOET_LM_HEAD_ZPLANE_MOD
    _MOET_LM_HEAD_ZPLANE_MOD = False
    for d in (
        os.environ.get("VLLM_MOET_ZPLANE_DIR", ""),
        "/opt/vllm-moet/sm120_zplane",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import zplane_bf16_sm120 as _zp

        _MOET_LM_HEAD_ZPLANE_MOD = _zp
    except Exception:  # noqa: BLE001
        _MOET_LM_HEAD_ZPLANE_MOD = False
    return _MOET_LM_HEAD_ZPLANE_MOD


def _moet_target_zplane_lm_head(model, hidden_states):
    if not _moet_zplane_lm_head_requested():
        return None
    if (
        hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
    ):
        return None
    zp = _moet_load_zplane_lm_head_mod()
    if not zp:
        return None
    max_m = zp.zplane_max_m()
    rows = hidden_states.shape[0]
    if rows < 1 or rows > max_m:
        return None
    lp = model.logits_processor
    if (
        lp.logits_as_input
        or lp.soft_cap is not None
        or lp.scale != 1.0
        or lp.head_dtype not in (None, hidden_states.dtype, torch.float32)
    ):
        return None
    if not zp.is_sm120_device(hidden_states.device):
        return None
    weight = model.lm_head.weight
    if weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] % 512 != 0:
        return None
    key = weight.data_ptr()
    packed = _MOET_LM_HEAD_ZPLANE_CACHE.get(key)
    if packed is False:
        return None
    if packed is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            packed = zp.ZPlaneBF16Weight.from_tensor(
                weight.data,
                keep_raw=True,
                compress=True,
                require_grant=True,
            )
            if not packed.active:
                _MOET_LM_HEAD_ZPLANE_CACHE[key] = False
                return None
            _MOET_LM_HEAD_ZPLANE_CACHE[key] = packed
            logger.info(
                "vllm-moet: target lm_head %s via Zero-Plane 12+4 for M <= %d "
                "(bias=%d, mode=%d, 128B-zero=%.2f%%; VLLM_MOET_ZPLANE_LMHEAD=0 restores cuBLAS)",
                tuple(weight.shape),
                max_m,
                packed.calib.bias,
                packed.calib.mode,
                packed.calib.line_zero_frac * 100.0,
            )
        except Exception as exc:  # noqa: BLE001
            _MOET_LM_HEAD_ZPLANE_CACHE[key] = False
            logger.warning("vllm-moet: Zero-Plane lm_head init failed (%r); keeping cuBLAS", exc)
            return None
    out_dtype = torch.float32 if lp.head_dtype == torch.float32 else hidden_states.dtype
    logits = packed.linear(hidden_states, out_dtype=out_dtype, max_m=max_m)
    if model.lm_head.tp_size > 1:
        logits = lp._gather_logits(logits)
    return logits[..., : lp.org_vocab_size]


'''

COMPUTE_LOGITS_REPLACEMENT = (
    COMPUTE_LOGITS_ANCHOR
    + f"        # {MARKER}: bit-exact BF16 decode-sized row counts (M <= 8)\n"
    + "        logits = _moet_target_zplane_lm_head(self, hidden_states)\n"
    + "        if logits is not None:\n"
    + "            return logits\n"
)


def patch_text(src: str) -> str:
    if MARKER in src:
        return src
    for name, anchor in (
        ("target class", CLASS_ANCHOR),
        ("compute_logits", COMPUTE_LOGITS_ANCHOR),
        ("logger", "logger = init_logger(__name__)\n"),
    ):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"model.py: {name} anchor found {n} times (expected 1)")
    out = src.replace(CLASS_ANCHOR, HELPER + CLASS_ANCHOR, 1)
    return out.replace(COMPUTE_LOGITS_ANCHOR, COMPUTE_LOGITS_REPLACEMENT, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"{args.file}: already patched")
        return 0
    patched = patch_text(src)
    compile(patched, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: patch applies cleanly (not written)")
        return 0
    target = args.out or args.file
    target.write_text(patched, encoding="utf-8")
    print(f"{target}: patched ({MARKER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
