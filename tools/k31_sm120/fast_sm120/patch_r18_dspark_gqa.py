#!/usr/bin/env python3
"""Idempotent, `--check`-Verified Pure-Python Patcher Enabling `Inferact/Kimi-K3.1-Pro-DSpark`
(5-layer GQA sliding_window=2048, block_size=7, Qwen3DSparkForCausalLM) on `r17`.

100% Backward-Compatible & Opt-In:
  1. `k31_exl3_linear_sm120.py`: adds `VLLM_MOET_K31_EXL3_SKIP_DRAFT` (default `"0"`).
     When `"1"`, skips non-`language_model.*` prefixes in `try_create_exl3_weights()` so
     `/data/packs/k31-exl3-6bpw` (whose `model.layers.93..97.mlp.*` tensors belong to
     `DSpark-preview`) NEVER collide with `Inferact/Kimi-K3.1-Pro-DSpark`'s identical MLP
     shapes — leaving all 628 target EXL3 layers active while loading the GQA draft in pure BF16!
  2. `vllm/model_executor/models/qwen3_dspark.py`: adds `sample_markov_chain()` bridge
     calling `k31_adaptive_dspark.k31_sample_markov_chain_fused` (gated by `VLLM_MOET_K31_FUSED_MARKOV=1`),
     mirroring `dspark_mla.py`.
  3. `k31_adaptive_dspark.py`: raises `max_k_cap` from `6 -> 7` (`1 + 7 = 8 <= COMPACT_MAX_TOKENS=8`),
     so `Inferact/Kimi-K3.1-Pro-DSpark`'s full `block_size=7` stays 100% inside `T <= 8` FULL CGs!
"""
from __future__ import annotations

import argparse
import py_compile
import shutil
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r18 dspark-gqa"
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(f"Anchor mismatch in {path} for '{desc}'.")
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times.")
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def edits_k31_exl3_linear_py() -> list[tuple[str, str, str]]:
    old_flag = """EXL3_ENABLED = os.environ.get("VLLM_MOET_K31_EXL3", "0") == "1" """.strip()
    new_flag = (
        f'EXL3_ENABLED = os.environ.get("VLLM_MOET_K31_EXL3", "0") == "1"\n'
        f'# {MARKER}: skip draft prefixes so GQA DSpark (model.layers.93..97) never loads MLA preview EXL3 weights!\n'
        f'EXL3_SKIP_DRAFT = os.environ.get("VLLM_MOET_K31_EXL3_SKIP_DRAFT", "0") == "1"'
    )

    old_guard = """    prefix = getattr(layer, "prefix", "")
    if not prefix:
        return False"""
    new_guard = f"""    prefix = getattr(layer, "prefix", "")
    if not prefix:
        return False
    if (EXL3_SKIP_DRAFT or os.environ.get("VLLM_MOET_K31_EXL3_SKIP_DRAFT", "0") == "1") and not prefix.startswith("language_model."):  # {MARKER}
        return False"""

    return [
        ("add EXL3_SKIP_DRAFT toggle to k31_exl3_linear_sm120.py", old_flag, new_flag),
        ("skip non-language_model prefixes when EXL3_SKIP_DRAFT=1", old_guard, new_guard),
    ]


def edits_qwen3_dspark_py() -> list[tuple[str, str, str]]:
    old_mc = """    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)"""
    new_mc = f"""    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.bias(markov_embed, self.logits_processor)

    def sample_markov_chain(
        self,
        speculator,
        base_logits: torch.Tensor,
        prev: torch.Tensor,
        idx_map: torch.Tensor,
        sample_pos: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        prev_indices: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        \"\"\"{MARKER}: fused Triton Markov chain with confidence_head embedding support.\"\"\"
        import os as _k31_os
        if _k31_os.environ.get("VLLM_MOET_K31_FUSED_MARKOV", "0") != "1":
            return None
        from k31_adaptive_dspark import k31_sample_markov_chain_fused

        return k31_sample_markov_chain_fused(
            self,
            speculator,
            base_logits,
            prev,
            idx_map,
            sample_pos,
            out_tokens,
            prev_indices=prev_indices,
        )"""

    return [("add FusedMarkov sample_markov_chain bridge to Qwen3DSparkForCausalLM", old_mc, new_mc)]


def edits_k31_adaptive_dspark_py() -> list[tuple[str, str, str]]:
    old_cap = """        max_k_cap = max(1, min(int(num_spec_steps), 6))"""
    new_cap = f"""        max_k_cap = max(1, min(int(num_spec_steps), 7))  # {MARKER}: allow k=7 (T=1+7=8 <= COMPACT_MAX_TOKENS)"""
    return [("allow adaptive max_k up to 7 (T=8 FULL CG)", old_cap, new_cap)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    print(f"=== patch_r18_dspark_gqa ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    exl3_py = args.fast_dir / "k31_exl3_linear_sm120.py"
    q3_py = args.site_packages / "vllm" / "model_executor" / "models" / "qwen3_dspark.py"
    ad_py = args.site_packages / "k31_adaptive_dspark.py"

    c1 = _apply_edits(exl3_py, edits_k31_exl3_linear_py(), args.check)
    c2 = _apply_edits(q3_py, edits_qwen3_dspark_py(), args.check)
    c3 = _apply_edits(ad_py, edits_k31_adaptive_dspark_py(), args.check)

    c4 = False
    ad_fast = args.fast_dir / "k31_adaptive_dspark.py"
    if ad_fast.is_file() and ad_fast.resolve() != ad_py.resolve():
        same = ad_fast.read_bytes() == ad_py.read_bytes()
        if not same:
            c4 = True
            if not args.check:
                shutil.copy2(ad_py, ad_fast)
        print(f"[{'OK-SYNCED' if same else ('WOULD-SYNC' if args.check else 'SYNCED'):11s}] {ad_fast}", flush=True)

    changed = any((c1, c2, c3, c4))
    if args.check:
        if changed:
            print("[CHECK-FAIL ] Unpatched r18 dspark-gqa changes pending.", flush=True)
            return 1
        print("[DONE ] patch_r18_dspark_gqa --check PASSED.", flush=True)
        return 0

    for pyf in (exl3_py, q3_py, ad_py):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)
    print(f"[DONE ] patch_r18_dspark_gqa completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
