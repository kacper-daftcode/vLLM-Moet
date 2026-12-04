#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent patcher wiring Exl3QuantConfig into vLLM for Qwen4-35B-A3B:
  1. vllm/model_executor/layers/quantization/__init__.py — auto-register "exl3" when
     VLLM_MOET_EXL3_CKPT is set (or "--quantization exl3" is requested).
  2. vllm/models/qwen4_exp/nvidia/model.py — pass `quant_config=self.quant_config` to
     `ParallelLMHead` when quant_config is "exl3" (so lm_head runs in EXL3 6-bpw instead of BF16).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "# [vLLM-Moet Qwen4 EXL3]"


def _patch_file(path: Path, replacements: list[tuple[str, str]], dry_run: bool = False) -> str:
    src = path.read_text(encoding="utf-8")
    if MARKER in src:
        return "already_patched"
    out = src
    for old, new in replacements:
        c = out.count(old)
        if c != 1:
            raise RuntimeError(f"{path}: anchor matched {c} times (expected 1):\n{old[:200]!r}")
        out = out.replace(old, new, 1)
    if not dry_run:
        path.write_text(out, encoding="utf-8")
    return "patched"


def patch_all(vllm_root: Path, dry_run: bool = False) -> dict[str, str]:
    res: dict[str, str] = {}

    res["model_executor/layers/quantization/__init__.py"] = _patch_file(
        vllm_root / "model_executor" / "layers" / "quantization" / "__init__.py",
        [
            (
                '    "inkling2",\n'
                '    "online",\n',
                f'    "inkling2",\n    "exl3",  {MARKER}\n    "online",\n',
            ),
            (
                'def get_quantization_config(quantization: str) -> type[QuantizationConfig]:\n'
                '    if quantization not in QUANTIZATION_METHODS:\n'
                '        raise ValueError(f"Invalid quantization method: {quantization}")\n',
                'def _maybe_register_moet_exl3() -> None:\n'
                '    import os, sys\n'
                '    d = os.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '    if d and os.path.isdir(d) and d not in sys.path:\n'
                '        sys.path.insert(0, d)\n'
                '    from exl3_vllm import register_exl3_quant_config\n'
                '    register_exl3_quant_config()\n'
                '\n'
                '\n'
                'def get_quantization_config(quantization: str) -> type[QuantizationConfig]:\n'
                '    if quantization == "exl3" and "exl3" not in _CUSTOMIZED_METHOD_TO_QUANT_CONFIG:\n'
                '        _maybe_register_moet_exl3()\n'
                '    if quantization not in QUANTIZATION_METHODS:\n'
                '        raise ValueError(f"Invalid quantization method: {quantization}")\n',
            ),
        ],
        dry_run=dry_run,
    )

    res["models/qwen4_exp/nvidia/model.py"] = _patch_file(
        vllm_root / "models" / "qwen4_exp" / "nvidia" / "model.py",
        [
            (
                '        if get_pp_group().is_last_rank:\n'
                '            self.lm_head = ParallelLMHead(\n'
                '                config.vocab_size,\n'
                '                config.hidden_size,\n'
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                '            )',
                '        if get_pp_group().is_last_rank:\n'
                f'            _lm_qcfg = self.quant_config if (self.quant_config is not None and self.quant_config.get_name() == "exl3") else None  {MARKER}\n'
                '            self.lm_head = ParallelLMHead(\n'
                '                config.vocab_size,\n'
                '                config.hidden_size,\n'
                '                quant_config=_lm_qcfg,\n'
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                '            )',
            ),
        ],
        dry_run=dry_run,
    )

    res["models/qwen4_exp/nvidia/mtp.py"] = _patch_file(
        vllm_root / "models" / "qwen4_exp" / "nvidia" / "mtp.py",
        [
            (
                '        if config.tie_word_embeddings:\n'
                '            self.lm_head = self.model.embed_tokens\n'
                '        else:\n'
                '            self.lm_head = ParallelLMHead(\n'
                '                config.vocab_size,\n'
                '                config.hidden_size,\n'
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                '            )',
                '        if config.tie_word_embeddings:\n'
                '            self.lm_head = self.model.embed_tokens\n'
                '        else:\n'
                f'            _lm_qcfg = self.quant_config if (self.quant_config is not None and self.quant_config.get_name() == "exl3") else None  {MARKER}\n'
                '            self.lm_head = ParallelLMHead(\n'
                '                config.vocab_size,\n'
                '                config.hidden_size,\n'
                '                quant_config=_lm_qcfg,\n'
                '                prefix=maybe_prefix(prefix, "lm_head"),\n'
                '            )',
            ),
        ],
        dry_run=dry_run,
    )

    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch vLLM Qwen4Exp for EXL3 6-bpw dense + routed MoE.")
    ap.add_argument("--vllm-root", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.vllm_root is None:
        import vllm
        vllm_root = Path(vllm.__file__).resolve().parent
    else:
        vllm_root = args.vllm_root.resolve()
    for k, v in patch_all(vllm_root, dry_run=args.dry_run).items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
