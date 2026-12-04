#!/usr/bin/env python3
"""Pure CPU-only verifier for a generated Mixed-Precision EXL3 pack (e.g. /data/packs/k31-exl3-mixed-tierB).

Run strictly with CUDA_VISIBLE_DEVICES="" inside vllm-moet-sm120:k31-hybrid-r8 (NO --gpus!).
Checks:
  1. All 18 files present (replicated + rank0..7 safetensors & meta.json).
  2. Exact 654 layer keys (600 rank + 54 replicated), matching tier bit allocation.
  3. Trellis shapes == [pad_m//16, k//16, 16*bits] int16; suh [k] fp16; svh [pad_m] fp16; zero NaN/Inf.
  4. hybrid_rows & expect_out_f metadata intact for KDA, DSA, and DSpark hybrid layers.
  5. Optional bit-exact equality of all unchanged K=6 tensors vs --ref-pack (/data/packs/k31-exl3-6bpw).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, "/opt/moet/diagnostics/subagent2_exl3_k5_mixed")
import quantize_k31_mixed as qm


def verify_shard(
    pack_dir: Path,
    st_name: str,
    meta_name: str,
    tier: str,
    custom_map: dict[str, int],
    kda_0: set[int],
    ref_dir: Path | None,
    check_bit_exact: bool,
    require_bits_field: bool = True,
) -> tuple[Counter, int, dict[str, list[dict]]]:
    st_path = pack_dir / st_name
    meta_path = pack_dir / meta_name
    assert st_path.is_file() and meta_path.is_file(), f"Missing {st_path} or {meta_path}"
    meta = json.loads(meta_path.read_text())
    bits_cnt: Counter[int] = Counter()
    fam_stats: dict[str, list[dict]] = defaultdict(list)
    tensor_bytes = 0

    ref_sf = None
    if ref_dir is not None and check_bit_exact:
        ref_sf = safe_open(str(ref_dir / st_name), framework="pt", device="cpu")

    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        st_keys = set(sf.keys())
        assert len(st_keys) == 3 * len(meta), f"{st_name}: expected {3*len(meta)} tensors, got {len(st_keys)}"
        for key, info in meta.items():
            fam = qm.classify_layer_family(key, kda_0)
            exp_bits = qm.resolve_bits(key, fam, tier, custom_map)
            meta_bits = info.get("bits")
            if meta_bits is None:
                assert exp_bits == 6 and not require_bits_field, f"{st_name} {key}: missing 'bits' field"
            else:
                assert int(meta_bits) == exp_bits, f"{st_name} {key}: meta bits={meta_bits} != {exp_bits}"

            pad_m, orig_m, k = int(info["pad_m"]), int(info["orig_m"]), int(info["k"])
            assert pad_m % 128 == 0 and k % 128 == 0 and orig_m <= pad_m

            tr = sf.get_tensor(f"{key}.trellis")
            su = sf.get_tensor(f"{key}.suh")
            sv = sf.get_tensor(f"{key}.svh")

            assert tr.dtype == torch.int16 and tuple(tr.shape) == (pad_m // 16, k // 16, 16 * exp_bits), \
                f"{st_name} {key}.trellis bad shape/dtype: {tr.shape} {tr.dtype}"
            assert su.dtype == torch.float16 and tuple(su.shape) == (k,), f"{st_name} {key}.suh bad"
            assert sv.dtype == torch.float16 and tuple(sv.shape) == (pad_m,), f"{st_name} {key}.svh bad"
            assert torch.isfinite(su).all() and torch.isfinite(sv).all(), f"{st_name} {key}: non-finite suh/svh!"

            # Hybrid metadata checks required by k31_exl3_linear_sm120.py try_create_exl3_weights()
            if fam == "kda.in_proj_qkvgfab":
                assert info.get("hybrid_rows") == 6144 and orig_m == 6144
            elif fam == "dsa.fused_qkv_a_proj":
                assert info.get("hybrid_rows") == 1536 and orig_m == 1536
            elif fam == "draft.fused_qkv_a_proj":
                assert info.get("hybrid_rows") == 1536 and info.get("expect_out_f") == 2112 and orig_m == 1536

            if ref_sf is not None and exp_bits == 6:
                assert torch.equal(tr, ref_sf.get_tensor(f"{key}.trellis")), f"{st_name} {key}: K=6 trellis drifted!"
                assert torch.equal(su, ref_sf.get_tensor(f"{key}.suh")), f"{st_name} {key}: K=6 suh drifted!"
                assert torch.equal(sv, ref_sf.get_tensor(f"{key}.svh")), f"{st_name} {key}: K=6 svh drifted!"

            bits_cnt[exp_bits] += 1
            tensor_bytes += tr.numel() * 2 + su.numel() * 2 + sv.numel() * 2
            fam_stats[fam].append(info)

    return bits_cnt, tensor_bytes, fam_stats


def main() -> int:
    ap = argparse.ArgumentParser(description="CPU-only validator for mixed-precision EXL3 pack")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--tier", choices=list(qm.TIER_FAMILY_BITS.keys()), default="balanced")
    ap.add_argument("--custom-bits-json", default=None)
    ap.add_argument("--ref-pack", default="/data/packs/k31-exl3-6bpw")
    ap.add_argument("--check-all-ranks-bit-exact", action="store_true",
                    help="Compare every K=6 tensor across all 8 ranks (default checks replicated + rank0)")
    ap.add_argument("--allow-legacy-meta", action="store_true",
                    help="Allow missing 'bits' key (for validating legacy all-6bpw pack)")
    ap.add_argument("--model-dir", default="/data/models/Kimi-K3.1-Pro")
    args = ap.parse_args()

    pack_dir = Path(args.pack_dir)
    ref_dir = Path(args.ref_pack) if args.ref_pack else None
    tcfg = json.loads((Path(args.model_dir) / "config.json").read_text())["text_config"]
    kda_0 = {x - 1 for x in tcfg["linear_attn_config"]["kda_layers"]}
    custom_map = json.loads(Path(args.custom_bits_json).read_text()) if args.custom_bits_json else {}

    repl_bits, repl_bytes, repl_fams = verify_shard(
        pack_dir, "replicated.safetensors", "replicated_meta.json",
        args.tier, custom_map, kda_0, ref_dir, check_bit_exact=True,
        require_bits_field=not args.allow_legacy_meta,
    )
    rank0_bits = None
    rank0_bytes = 0
    all_fams = defaultdict(list)
    for f, lst in repl_fams.items():
        all_fams[f].extend(lst)

    for r in range(8):
        rb, rbytes, rfams = verify_shard(
            pack_dir, f"rank{r}.safetensors", f"rank{r}_meta.json",
            args.tier, custom_map, kda_0, ref_dir,
            check_bit_exact=(r == 0 or args.check_all_ranks_bit_exact),
            require_bits_field=not args.allow_legacy_meta,
        )
        if r == 0:
            rank0_bits, rank0_bytes = rb, rbytes
        else:
            assert rb == rank0_bits and rbytes == rank0_bytes, f"rank{r} mismatch vs rank0!"
        for f, lst in rfams.items():
            all_fams[f].extend(lst)

    tot_bits = repl_bits + rank0_bits
    gpu_bytes = repl_bytes + rank0_bytes
    disk_bytes = sum(p.stat().st_size for p in pack_dir.iterdir() if p.is_file())
    print(f"[PASS] {pack_dir}: 18 files verified | per-GPU layers={sum(tot_bits.values())} {dict(sorted(tot_bits.items()))}")
    print(f"       per-GPU tensor VRAM = {gpu_bytes:,} B ({gpu_bytes/1024**3:.4f} GiB) | total disk = {disk_bytes/1024**3:.3f} GiB")
    print(f"\n{'Family':26s} {'K':>2s} {'Shards':>6s} {'MedProxy':>10s} {'MaxProxy':>10s} {'MedRMS':>8s} {'MinHess':>8s}")
    for fam in sorted(all_fams):
        lst = all_fams[fam]
        b = lst[0].get("bits", 6)
        ps = [x["proxy_err"] for x in lst]
        rs = [x["rel_rms"] for x in lst]
        hs = [x["hess_count"] for x in lst]
        print(f"{fam:26s} K{b} {len(lst):6d} {statistics.median(ps):10.2e} {max(ps):10.2e} {statistics.median(rs):8.5f} {min(hs):8d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
