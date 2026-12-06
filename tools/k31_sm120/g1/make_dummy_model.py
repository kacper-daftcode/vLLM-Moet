#!/usr/bin/env python3
"""A model directory for booting Kimi-K3.1-Pro with dummy weights and fewer routed experts per layer.

    python3 make_dummy_model.py --src <checkpoint directory> --out <directory> [--experts 32]

Copies the checkpoint's small files (config, tokenizer, the model's Python files) and writes a config.json whose
text_config.num_experts is `--experts` (at least the experts per token; everything else as in the checkpoint: 93
layers, the attention layout, top-16 routing, the latent expert size). No weights: serve it with
`--load-format dummy`. With E experts per layer the routed experts take E x 17.5 MB x 92 layers instead of 1,347 GiB,
so the whole model fits the cards without any CPU tier: what the first boot on sm_120 needs to answer - does the
model start there, and how long is a decode step outside the routed experts. The routing of a dummy model says
nothing about the real model's.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

EXPERT_BYTES = 3 * (3072 * 3584 // 2 + 3072 * 3584 // 32)   # one routed expert in MXFP4: 17,547,264 B
SKIP_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")
SKIP_NAMES = ("model.safetensors.index.json",)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", type=int, default=32)
    args = ap.parse_args()
    with open(os.path.join(args.src, "config.json")) as f:
        cfg = json.load(f)
    text = cfg["text_config"]
    full, topk, layers = int(text["num_experts"]), int(text["num_experts_per_token"]), int(text["num_hidden_layers"])
    if not topk <= args.experts <= full:
        raise SystemExit(f"--experts must be in [{topk}, {full}], got {args.experts}")
    os.makedirs(args.out, exist_ok=True)
    copied = []
    for name in sorted(os.listdir(args.src)):
        path = os.path.join(args.src, name)
        if not os.path.isfile(path) or name == "config.json" or name in SKIP_NAMES or name.endswith(SKIP_SUFFIXES):
            continue
        shutil.copy2(path, os.path.join(args.out, name))
        copied.append(name)
    text["num_experts"] = args.experts
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    moe_layers = layers - int(text.get("first_k_dense_replace", 1))
    gib = args.experts * EXPERT_BYTES * moe_layers / 2**30
    print(f"{args.out}: config.json with num_experts {args.experts} (the checkpoint: {full}), top-{topk}, {layers} layers; copied "
          f"{', '.join(copied)}")
    print(f"routed experts of this model: {gib:.1f} GiB in all ({moe_layers} layers), {gib / 8:.1f} GiB per card at TP8; serve with "
          f"--load-format dummy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
