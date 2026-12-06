#!/usr/bin/env python3
"""Assemble a unified 1-repo HuggingFace EXL3 package (`base/` + `exl3/` + model card).

Creates a zero-copy (hardlink, or `--copy`) unified staging directory ready for `hf upload`
under `thepiratelab/*` so external agents run a single `hf download` and pass one `MODEL_DIR`
to `run-glm53-exl3.sh` or `run-qwen4-5090.sh`.

Usage:
  python3 tools/pack_hf_unified.py \
    --recipe glm53-exl3-4xpro6000 \
    --base-dir /srv/models/glm53-base \
    --exl3-dir /srv/models/glm53-exl3-3.08 \
    --out-dir /srv/hf-stage/GLM-5.3-EXL3-3.08bpw \
    --base-model zai-org/GLM-5.3 \
    --license mit
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_YAML = os.path.join(ROOT, "recipes", "CATALOG.yaml")


def link_or_copy_tree(src: str, dst: str, *, copy: bool) -> int:
    count = 0
    for dirpath, _, filenames in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        out_dir = dst if rel == "." else os.path.join(dst, rel)
        os.makedirs(out_dir, exist_ok=True)
        for fn in filenames:
            if fn.startswith("."):
                continue
            s = os.path.join(dirpath, fn)
            d = os.path.join(out_dir, fn)
            if copy:
                shutil.copy2(s, d)
            else:
                os.link(s, d)
            count += 1
    return count


def render_model_card(rec: dict, *, hf_repo: str, base_model: str, license_id: str) -> str:
    return f"""---
base_model: {base_model}
license: {license_id}
tags:
  - vllm-moet
  - exl3
  - sm120
  - blackwell
  - thepiratelab
---

# {hf_repo}

Unified vLLM-Moet EXL3 serving pack (`base/` + `exl3/`) built for NVIDIA Blackwell (`sm_120`).

- **Recipe & agent prompt:** [{rec['blog_url']}]({rec['blog_url']})
- **Serving stack:** [kacper-daftcode/vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet) (`{rec['recipe_doc']}`)
- **Pre-built Docker image:** `{rec['docker']['ghcr_image']}`
- **Headline silicon results:** {rec['headline']['short_summary']}

## Layout

- `base/` — non-expert tensors, tokenizer, and `config.json`
- `exl3/` — quantized EXL3 MUL1 shards and `model.safetensors.index.json`

## Deploy with an AI agent

Paste the prompt below into your coding agent (Cursor, Claude Code, Codex):

> {rec['agent_prompt']}
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage a unified base/+exl3/ HF repo for vLLM-Moet")
    ap.add_argument("--recipe", required=True, help="Recipe id from recipes/CATALOG.yaml")
    ap.add_argument("--base-dir", required=True, help="Hybrid base directory (must contain config.json)")
    ap.add_argument("--exl3-dir", required=True, help="EXL3 shard directory (must contain model.safetensors.index.json)")
    ap.add_argument("--out-dir", required=True, help="Output staging directory (must not exist)")
    ap.add_argument("--base-model", required=True, help="Upstream HF base_model id (e.g. zai-org/GLM-5.3)")
    ap.add_argument("--license", default="apache-2.0", dest="license_id", help="SPDX license id for model card")
    ap.add_argument("--copy", action="store_true", help="Copy files instead of hardlinking")
    args = ap.parse_args(argv)

    with open(CATALOG_YAML, encoding="utf-8") as fh:
        catalog = yaml.safe_load(fh)
    recipes = {r["id"]: r for r in catalog["recipes"]}
    if args.recipe not in recipes:
        print(f"Unknown recipe '{args.recipe}'", file=sys.stderr)
        return 2
    rec = recipes[args.recipe]

    if not os.path.isfile(os.path.join(args.base_dir, "config.json")):
        print(f"Missing {args.base_dir}/config.json", file=sys.stderr)
        return 1
    if not os.path.isfile(os.path.join(args.exl3_dir, "model.safetensors.index.json")):
        print(f"Missing {args.exl3_dir}/model.safetensors.index.json", file=sys.stderr)
        return 1
    if os.path.exists(args.out_dir):
        print(f"Output directory already exists: {args.out_dir}", file=sys.stderr)
        return 1

    os.makedirs(args.out_dir, exist_ok=False)
    n_base = link_or_copy_tree(args.base_dir, os.path.join(args.out_dir, "base"), copy=args.copy)
    n_exl3 = link_or_copy_tree(args.exl3_dir, os.path.join(args.out_dir, "exl3"), copy=args.copy)
    hf_repo = rec["hf_models"][0]["repo"]
    card = render_model_card(rec, hf_repo=hf_repo, base_model=args.base_model, license_id=args.license_id)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(card)

    print(f"Staged {hf_repo} in {args.out_dir} ({n_base} base files, {n_exl3} exl3 files).")
    print(f"Next: hf repo create {hf_repo} --type model && hf upload {hf_repo} {args.out_dir} .")
    return 0


if __name__ == "__main__":
    sys.exit(main())
