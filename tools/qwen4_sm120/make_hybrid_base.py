#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Create a zero-copy hybrid-base model directory for serving Qwen4-35B-A3B with vLLM + EXL3.

Why:
  When `--quantization exl3` serves routed experts + 6-bpw dense Linears directly from
  `VLLM_MOET_EXL3_CKPT`, vLLM only needs the unquantized tensors from the BF16 checkpoint
  (embed_tokens, 128 PLE n-gram shards for host RAM, hyper_connections, routers, in_proj_a/b,
  norms, conv1d, visual patch_embed/pos_embed/biases, tokenizer, config.json).
  Filtering the 33B BF16 expert tensors out of `model.safetensors.index.json` avoids reading
  66 GB of unused BF16 expert weights on every server boot (zero extra disk space: symlinks only).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Tensors served from EXL3_CKPT_DIR (routed experts + 6-bpw dense linears)
_EXL3_SKIP_PATTERNS = (
    re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$"),
    re.compile(r"^mtp\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)$"),
)


def make_hybrid_base(bf16_dir: Path, out_dir: Path, skip_dense_linears: bool = False) -> dict:
    bf16_dir = bf16_dir.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    idx_src = bf16_dir / "model.safetensors.index.json"
    idx = json.loads(idx_src.read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    dense_skip = (
        re.compile(r"^lm_head\.weight$"),
        re.compile(r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"),
        re.compile(r"^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)\.weight$"),
        re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
        re.compile(r"^mtp\.(fc_embedding|fc_hidden)\.weight$"),
        re.compile(r"^mtp\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)\.weight$"),
        re.compile(r"^mtp\.layers\.\d+\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
    )

    kept_wm = {}
    skipped = 0
    for name, shard in wm.items():
        if any(p.match(name) for p in _EXL3_SKIP_PATTERNS):
            skipped += 1
            continue
        if skip_dense_linears and any(p.match(name) for p in dense_skip):
            skipped += 1
            continue
        kept_wm[name] = shard

    needed_shards = sorted(set(kept_wm.values()))
    all_shards = sorted(set(wm.values()))

    # Symlink all non-safetensors files + only the needed safetensors shards
    for entry in sorted(bf16_dir.iterdir()):
        if entry.name == "model.safetensors.index.json":
            continue
        if entry.name.endswith(".safetensors") and entry.name not in needed_shards:
            continue
        dst = out_dir / entry.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(entry, dst)

    new_idx = {"metadata": dict(idx.get("metadata", {})), "weight_map": kept_wm}
    new_idx["metadata"]["vllm_moet_hybrid_base"] = True
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(new_idx, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "total_tensors": len(wm),
        "kept_tensors": len(kept_wm),
        "skipped_tensors": skipped,
        "total_shards": len(all_shards),
        "linked_shards": len(needed_shards),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Create zero-copy hybrid-base dir for Qwen4-35B-A3B EXL3.")
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-dense", action="store_true",
                    help="Also omit 6-bpw dense Linear weights from index (loaded from EXL3 ckpt instead)")
    args = ap.parse_args()
    stats = make_hybrid_base(args.bf16_dir, args.out_dir, skip_dense_linears=args.skip_dense)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
