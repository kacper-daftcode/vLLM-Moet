#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a zero-copy (hardlink) per-expert mixed-precision EXL3 checkpoint directory.

Combines an existing base EXL3 checkpoint (e.g. layerwise 3.24) with K3 and K4 source checkpoints
according to a per-layer K4 expert map (e.g. `glm53_exl3_3.08_k4_map.json`):

  - Experts whose target K matches `--base` keep the exact tensors from `--base`.
  - Experts upgraded from K3 -> K4 take their tensors from `--k4`.
  - Experts downgraded from K4 -> K3 take their tensors from `--k3`.
  - Draft layer (e.g. L78) and all non-expert tensors come unchanged from `--base`.

Shards are hardlinked under distinct prefixes (`base-`, `k3-`, `k4-`) so the resulting directory is
self-contained (mountable directly as `:ro` inside Docker) and uses ~20 MB of disk instead of ~280 GB.
Use `--copy` when source checkpoints live on a different filesystem.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

_EXPERT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(trellis|suh|svh|mul1)$"
)
_AUX_FILES = (
    ".gitattributes",
    "LICENSE",
    "README.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_st_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def _link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.link(src, dst)


def build_mixed_checkpoint(
    base_dir: Path,
    k3_dir: Path,
    k4_dir: Path,
    map_path: Path,
    out_dir: Path,
    *,
    copy: bool = False,
    verify: bool = True,
) -> dict:
    alloc = json.loads(map_path.read_text())
    k4_by_layer = {int(L): set(int(e) for e in es) for L, es in alloc["k4_experts"].items()}
    trunk_lo, trunk_hi = int(alloc["model_layers_trunk"][0]), int(alloc["model_layers_trunk"][1])
    draft_layer = int(alloc.get("draft_layer", 78))
    draft_bits = int(alloc.get("draft_bits", 4))
    default_bits = int(alloc.get("default_bits", 3))
    num_experts = int(alloc.get("num_experts_per_layer", 256))

    base_idx_path = base_dir / "model.safetensors.index.json"
    k3_idx_path = k3_dir / "model.safetensors.index.json"
    k4_idx_path = k4_dir / "model.safetensors.index.json"

    base_idx = json.loads(base_idx_path.read_text())
    k3_idx = json.loads(k3_idx_path.read_text())
    k4_idx = json.loads(k4_idx_path.read_text())

    base_wm = base_idx["weight_map"]
    k3_wm = k3_idx["weight_map"]
    k4_wm = k4_idx["weight_map"]

    # Determine each layer's native K in base_dir from shard headers (fast: 1 header read per shard)
    hdr_cache: dict[tuple[str, str], dict] = {}

    def get_hdr(tag: str, root: Path, shard: str) -> dict:
        key = (tag, shard)
        if key not in hdr_cache:
            hdr_cache[key] = _read_st_header(root / shard)
        return hdr_cache[key]

    def tensor_bits(tag: str, root: Path, wm: dict, layer: int, expert: int) -> int:
        name = f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.trellis"
        h = get_hdr(tag, root, wm[name])
        shape = h[name]["shape"]
        assert shape[2] % 16 == 0, f"{name}: unexpected trellis shape {shape}"
        return int(shape[2] // 16)

    base_layer_bits: dict[int, int] = {}
    for L in range(trunk_lo, trunk_hi + 1):
        b0 = tensor_bits("base", base_dir, base_wm, L, 0)
        base_layer_bits[L] = b0

    out_wm: dict[str, str] = {}
    referenced: dict[tuple[str, str], Path] = {}
    counts = {"base": 0, "k3": 0, "k4": 0}
    expert_src_counts = {"base": 0, "k3": 0, "k4": 0}
    total_size = 0
    trunk_expert_bytes = 0

    for name, base_shard in base_wm.items():
        m = _EXPERT_RE.match(name)
        if not m:
            tag, root, shard = "base", base_dir, base_shard
        else:
            L, e, proj, part = int(m.group(1)), int(m.group(2)), m.group(3), m.group(4)
            if trunk_lo <= L <= trunk_hi:
                want_k = 4 if e in k4_by_layer.get(L, ()) else default_bits
                have_k = base_layer_bits[L]
                if want_k == have_k:
                    tag, root, shard = "base", base_dir, base_shard
                elif want_k == 4:
                    tag, root, shard = "k4", k4_dir, k4_wm[name]
                elif want_k == 3:
                    tag, root, shard = "k3", k3_dir, k3_wm[name]
                else:
                    raise ValueError(f"Unsupported target K={want_k} at L{L} e{e}")
                if proj == "gate_proj" and part == "trellis":
                    expert_src_counts[tag] += 1
            else:
                tag, root, shard = "base", base_dir, base_shard

        out_shard = f"{tag}-{shard}"
        out_wm[name] = out_shard
        referenced[(tag, out_shard)] = root / shard
        counts[tag] += 1

        h = get_hdr(tag, root, shard)
        meta = h[name]
        o0, o1 = meta["data_offsets"]
        nbytes = o1 - o0
        total_size += nbytes
        if m and trunk_lo <= int(m.group(1)) <= trunk_hi:
            trunk_expert_bytes += nbytes
            if m.group(4) == "trellis":
                L, e = int(m.group(1)), int(m.group(2))
                want_k = 4 if e in k4_by_layer.get(L, ()) else default_bits
                got_k = meta["shape"][2] // 16
                assert got_k == want_k, f"{name}: got K={got_k}, expected K={want_k}"

    out_dir.mkdir(parents=True, exist_ok=True)
    for (_, out_shard), src_path in sorted(referenced.items()):
        _link_or_copy(src_path, out_dir / out_shard, copy=copy)

    for aux in _AUX_FILES:
        sp = base_dir / aux
        if sp.is_file():
            shutil.copy2(sp, out_dir / aux)

    index_obj = {
        "metadata": {
            "total_size": total_size,
            "exl3_mixed_per_expert": True,
            "name": alloc.get("name", out_dir.name),
        },
        "weight_map": out_wm,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")

    k4_per_layer_counts = {str(L): len(k4_by_layer.get(L, ())) for L in range(trunk_lo, trunk_hi + 1)}
    mix_meta = {
        "format": "mix_ckpt_per_expert/1",
        "name": alloc.get("name", out_dir.name),
        "complete": True,
        "link_mode": "copy" if copy else "hardlink",
        "map_file": map_path.name,
        "pilot_signature": alloc.get("pilot_signature"),
        "sources": {
            "base": {"index_sha256": _sha256(base_idx_path)},
            "k3": {"index_sha256": _sha256(k3_idx_path)},
            "k4": {"index_sha256": _sha256(k4_idx_path)},
        },
        "trunk_layers": [trunk_lo, trunk_hi],
        "draft_layer": draft_layer,
        "draft_bits": draft_bits,
        "total_k4_trunk": sum(k4_per_layer_counts.values()),
        "total_experts_trunk": (trunk_hi - trunk_lo + 1) * num_experts,
        "trunk_expert_bytes": trunk_expert_bytes,
        "total_size_bytes": total_size,
        "referenced_shards": len(referenced),
        "tensor_source_counts": counts,
        "expert_source_counts": expert_src_counts,
        "k4_per_layer_counts": k4_per_layer_counts,
    }
    (out_dir / "MIX.json").write_text(json.dumps(mix_meta, indent=2) + "\n")
    shutil.copy2(map_path, out_dir / map_path.name)

    if verify:
        # Verify draft layer is intact K=draft_bits and every trunk expert matches map
        out_hdr_cache: dict[str, dict] = {}
        for L in list(range(trunk_lo, trunk_hi + 1)) + [draft_layer]:
            for e in range(num_experts):
                want_k = draft_bits if L == draft_layer else (4 if e in k4_by_layer.get(L, ()) else default_bits)
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    tname = f"model.layers.{L}.mlp.experts.{e}.{proj}.trellis"
                    sh = out_wm[tname]
                    if sh not in out_hdr_cache:
                        out_hdr_cache[sh] = _read_st_header(out_dir / sh)
                    got_k = out_hdr_cache[sh][tname]["shape"][2] // 16
                    assert got_k == want_k, f"verify failed {tname}: got K={got_k} != {want_k}"

    return mix_meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Base EXL3 checkpoint dir (e.g. 3.24)")
    ap.add_argument("--k3", type=Path, required=True, help="K=3 EXL3 source checkpoint dir (e.g. 3.0)")
    ap.add_argument("--k4", type=Path, required=True, help="K=4 EXL3 source checkpoint dir (e.g. d4)")
    ap.add_argument("--map", type=Path, required=True, help="Per-expert K4 JSON map (e.g. glm53_exl3_3.08_k4_map.json)")
    ap.add_argument("--out", type=Path, required=True, help="Output mixed checkpoint directory")
    ap.add_argument("--copy", action="store_true", help="Copy shards instead of hardlinking")
    ap.add_argument("--no-verify", action="store_true", help="Skip full header verification pass")
    args = ap.parse_args()

    meta = build_mixed_checkpoint(
        args.base,
        args.k3,
        args.k4,
        args.map,
        args.out,
        copy=args.copy,
        verify=not args.no_verify,
    )
    print(
        f"Built {args.out}: {meta['total_k4_trunk']}/{meta['total_experts_trunk']} K4 trunk experts "
        f"(L{meta['draft_layer']} K={meta['draft_bits']}), "
        f"trunk_expert_bytes={meta['trunk_expert_bytes']:,} ({meta['trunk_expert_bytes'] / 2**30:.3f} GiB), "
        f"shards={meta['referenced_shards']}, expert_sources={meta['expert_source_counts']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
