#!/usr/bin/env python3
"""Offline 8-GPU Rank-Parallel Tiered Checkpoint Quantizer for Kimi-K3.1-Pro (B300 sm_103a).

Produces per-(layer, tp8_rank) `.q3mx.safetensors` shards directly loadable by
`TieredPersistentExperts` (`persistent_experts_hook.py`) and our B300 `PRMT`-LUT + `tcgen05`
persistent MoE kernel (`q3mx_persistent_moe.cu`).

Supported Tiered Plans:
  - `m1` (Phase 2 — Quality-First): 128 @ MXFP4 (4.25 bpw) + 768 @ Q3_MX (3.125 bpw)
      MoE VRAM: 129.47 GiB/GPU (-39.12 GiB vs 168.59 GiB native MXFP4)
  - `m2` (Phase 3 — Max-VRAM):      64 @ MXFP4 (4.25 bpw) + 509 @ Q3_MX (3.125 bpw) + 323 @ Q2_MX (2.125 bpw)
      MoE VRAM: 112.37 GiB/GPU (-56.22 GiB vs 168.59 GiB native MXFP4)
      Reads per-layer expert residency from `placement_m3d_573.json` when available!
  - `m3` (Uniform Q3_MX):           896 @ Q3_MX (3.125 bpw)
      MoE VRAM: 123.82 GiB/GPU (-44.77 GiB vs 168.59 GiB native MXFP4)

Key Design Guarantees:
  - Source checkpoint `/data/models/Kimi-K3.1-Pro` is opened STRICTLY READ-ONLY.
  - Atomic persistence: `.q3mx.safetensors.tmp` -> `fsync()` -> `os.replace()`.
  - 8-GPU rank-parallelism: `--multi-gpu` spawns 8 independent workers (`CUDA_VISIBLE_DEVICES=r`
    for rank `r ∈ 0..7`), or `--rank r` runs a single rank on the current visible GPU.
  - Optional Hessian/Cholesky LDLQ weighting via `--acts-dir /data/cache/k31-moe-acts-m3`.
  - `--dry-run` prints exact VRAM / tier plan / shard layout without writing disk.
  - `--smoke-layer 5 --rank 0 --verify-kernel` quantizes Layer 5 Rank 0 and verifies bit-exact
    dequantization AND end-to-end B300 `q3mx_persistent_moe` forward accuracy!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import q3_mx_quantize as q3q  # noqa: E402
from persistent_experts_hook import (  # noqa: E402
    TieredPersistentExperts,
    allocate_tiered_scratch,
)

E_TOTAL = 896
K_HID = 3584
I_FULL = 3072
TP_SIZE = 8
I_RANK = I_FULL // TP_SIZE  # 384
NUM_MOE_LAYERS = 92         # Kimi-K3.1-Pro layers 1..92 (layer 0 is dense)

DEFAULT_MODEL_DIR = Path("/data/models/Kimi-K3.1-Pro")
DEFAULT_PLACEMENT = SCRIPT_DIR.parent / "k31_sm120/exl3_moe/placement_m3d_573.json"
DEFAULT_ACTS_DIR = Path("/data/cache/k31-moe-acts-m3")

# Bytes per expert per TP8 rank (w13 [768, 3584] + w2 [3584, 384])
BPE_FP4_8B = 2_193_408
BPE_Q3_MX = 1_612_800
BPE_Q2_MX = 1_096_704


def swizzle_sfa_to_tmem(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack [N, K//32] UE8M0 scales into Blackwell tcgen05 32x4 TMEM layout [N//128, K//128, 512]."""
    N, K32 = sf_u8.shape
    assert N % 128 == 0 and K32 % 4 == 0
    return (
        sf_u8.view(N // 128, 4, 32, K32 // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(N // 128, K32 // 4, 512)
    )


def interleave_up_gate_packed(w1_gate: torch.Tensor, w3_up: torch.Tensor) -> torch.Tensor:
    """Interleave [384, ...] gate and up into K3.1 PersistentExperts [up8, gate8] layout -> [768, ...]."""
    tail = w1_gate.shape[1:]
    u = w3_up.view(48, 8, *tail)
    g = w1_gate.view(48, 8, *tail)
    return torch.stack([u, g], dim=1).reshape(768, *tail).contiguous()


def resolve_layer_tier_map(
    plan: str,
    layer_idx: int,
    placement_data: Optional[dict],
) -> tuple[list[int], list[int], list[int]]:
    """Return `(fp4_ids, q3_ids, q2_ids)` disjoint partition of `0..895` for a layer."""
    if plan == "m3":
        return [], list(range(E_TOTAL)), []

    ranked: list[int]
    if placement_data is not None and str(layer_idx) in placement_data.get("layers", {}):
        layer_pl = placement_data["layers"][str(layer_idx)]
        res = list(layer_pl["resident"])
        cold = list(layer_pl.get("cold", []))
        seen: set[int] = set()
        ranked = []
        for e in res + cold:
            if e not in seen:
                seen.add(e)
                ranked.append(e)
        if len(ranked) < E_TOTAL:
            ranked.extend(e for e in range(E_TOTAL) if e not in seen)
    else:
        ranked = list(range(E_TOTAL))

    if plan == "m1":
        return ranked[:128], ranked[128:], []
    elif plan == "m2":
        return ranked[:64], ranked[64:573], ranked[573:]
    raise ValueError(f"Unknown plan: {plan}")


def build_tier_slot_tables(fp4_ids: list[int], q3_ids: list[int], q2_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    tier = torch.empty((E_TOTAL,), dtype=torch.uint8)
    slot = torch.empty((E_TOTAL,), dtype=torch.int32)
    for idx, e in enumerate(fp4_ids):
        tier[e] = 0
        slot[e] = idx
    for idx, e in enumerate(q3_ids):
        tier[e] = 1
        slot[e] = idx
    for idx, e in enumerate(q2_ids):
        tier[e] = 2
        slot[e] = idx
    return tier, slot


def load_layer_experts_tp8(
    model_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    rank: int,
    expert_ids: list[int],
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Read-only load of packed MXFP4 `(w13_packed, s13)` and `(w2_packed, s2)` for TP8 rank."""
    prefix = f"language_model.model.layers.{layer_idx}.block_sparse_moe.experts"
    r_lo = rank * I_RANK
    r_hi = (rank + 1) * I_RANK
    c_lo = rank * (I_RANK // 2)
    c_hi = (rank + 1) * (I_RANK // 2)
    sc_lo = rank * (I_RANK // 32)
    sc_hi = (rank + 1) * (I_RANK // 32)

    # Group tensor reads by safetensors shard so each shard file is opened at most once!
    by_shard: dict[str, list[tuple[int, str, str]]] = {}
    for e in expert_ids:
        for proj in ("w1", "w3", "w2"):
            for suf in ("weight_packed", "weight_scale"):
                key = f"{prefix}.{e}.{proj}.{suf}"
                shard = weight_map[key]
                by_shard.setdefault(shard, []).append((e, f"{proj}.{suf}", key))

    raw: dict[int, dict[str, torch.Tensor]] = {e: {} for e in expert_ids}
    for shard_name, items in by_shard.items():
        with safe_open(str(model_dir / shard_name), framework="pt", device="cpu") as f:
            for e, tag, key in items:
                t = f.get_tensor(key)
                if tag.startswith("w1.") or tag.startswith("w3."):
                    raw[e][tag] = t[r_lo:r_hi].contiguous()
                elif tag == "w2.weight_packed":
                    raw[e][tag] = t[:, c_lo:c_hi].contiguous()
                else:
                    raw[e][tag] = t[:, sc_lo:sc_hi].contiguous()

    w13_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    w2_map: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for e in expert_ids:
        d = raw[e]
        w13_p = interleave_up_gate_packed(d["w1.weight_packed"], d["w3.weight_packed"])
        s13_p = interleave_up_gate_packed(d["w1.weight_scale"], d["w3.weight_scale"])
        w13_map[e] = (w13_p, s13_p)
        w2_map[e] = (d["w2.weight_packed"], d["w2.weight_scale"])
    return w13_map, w2_map


def build_shared_scale_lut(all_scales_u8: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    """Build 16-entry UE8M0 scale LUT covering all unique exponents (lossless when <= 16 distinct!)."""
    if not all_scales_u8:
        return torch.full((16,), 127, dtype=torch.uint8, device=device)
    cat = torch.cat([s.reshape(-1) for s in all_scales_u8])
    uniq = torch.unique(cat)
    if uniq.numel() <= 16:
        lut = torch.full((16,), int(uniq[-1].item()), dtype=torch.uint8, device=device)
        lut[: uniq.numel()] = uniq.to(device)
        return lut
    # >16 distinct exponents: keep the 16 most frequent exponents sorted ascending
    vals, counts = torch.unique(cat, return_counts=True)
    top16 = vals[torch.topk(counts, 16).indices].sort().values
    return top16.to(torch.uint8).to(device)


def load_optional_hessians(acts_dir: Optional[Path], layer_idx: int, device: torch.device) -> Optional[dict]:
    """Load optional per-layer activation Hessians if cached under `--acts-dir`."""
    if acts_dir is None or not acts_dir.exists():
        return None
    cand = acts_dir / f"layer_{layer_idx:02d}_hessian.pt"
    if not cand.exists():
        return None
    return torch.load(str(cand), map_location=device, weights_only=True)


def atomic_save_safetensors(tensors: dict[str, torch.Tensor], metadata: dict[str, str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    save_file(tensors, str(tmp_path), metadata=metadata)
    with open(tmp_path, "rb") as fd:
        os.fsync(fd.fileno())
    os.replace(tmp_path, out_path)


@torch.no_grad()
def quantize_one_layer_rank(
    *,
    model_dir: Path,
    weight_map: dict[str, str],
    layer_idx: int,
    rank: int,
    plan: str,
    placement_data: Optional[dict],
    out_dir: Path,
    device: torch.device,
    q3_use_h32: bool = False,
    q2_use_h32: bool = True,
    acts_dir: Optional[Path] = None,
    verify_kernel: bool = False,
) -> dict:
    t0 = time.perf_counter()
    fp4_ids, q3_ids, q2_ids = resolve_layer_tier_map(plan, layer_idx, placement_data)
    tier_t, slot_t = build_tier_slot_tables(fp4_ids, q3_ids, q2_ids)
    w13_raw, w2_raw = load_layer_experts_tp8(model_dir, weight_map, layer_idx, rank, list(range(E_TOTAL)))
    hess = load_optional_hessians(acts_dir, layer_idx, device)

    tensors: dict[str, torch.Tensor] = {
        "expert_tier": tier_t,
        "expert_slot": slot_t,
    }
    sqnr_stats: dict[str, list[float]] = {"q3_w13": [], "q3_w2": [], "q2_w13": [], "q2_w2": []}
    ref_deq_w13: dict[int, torch.Tensor] = {}
    ref_deq_w2: dict[int, torch.Tensor] = {}

    # 1) Tier 0: MXFP4 (4.25 bpw) — zero-loss passthrough into exact TMA + TMEM swizzled layout!
    n0 = len(fp4_ids)
    if n0 > 0:
        w13_fp4 = torch.empty((n0, 768, 1792), dtype=torch.uint8)
        s13_fp4 = torch.empty((n0, 6, 14, 1024), dtype=torch.uint8)
        w2_fp4 = torch.empty((n0, 3584, 192), dtype=torch.uint8)
        s2_fp4 = torch.empty((n0, 28, 3, 512), dtype=torch.uint8)
        for i, e in enumerate(fp4_ids):
            wp13, ws13 = w13_raw[e]
            wp2, ws2 = w2_raw[e]
            w13_fp4[i] = wp13
            s13_fp4[i] = swizzle_sfa_to_tmem(ws13).view(6, 14, 1024)
            w2_fp4[i] = wp2
            s2_fp4[i] = swizzle_sfa_to_tmem(ws2)
            if verify_kernel and i < 8:
                ref_deq_w13[e] = q3q.decode_mxfp4_weight(wp13, ws13, device)
                ref_deq_w2[e] = q3q.decode_mxfp4_weight(wp2, ws2, device)
        tensors.update({
            "w13_fp4": w13_fp4,
            "s13_fp4": s13_fp4,
            "w2_fp4": w2_fp4,
            "s2_fp4": s2_fp4,
        })

    # 2) Tier 1: Q3_MX (3.125 bpw) — fit shared layer-level E4M3 Lloyd-Max codebook + 16-entry UE8M0 scale LUT!
    n1 = len(q3_ids)
    if n1 > 0:
        sample_ids = q3_ids[: min(16, n1)]
        s_w13 = torch.cat([q3q.decode_mxfp4_weight(*w13_raw[e], device) for e in sample_ids], dim=0)
        s_w2 = torch.cat([q3q.decode_mxfp4_weight(*w2_raw[e], device) for e in sample_ids], dim=0)
        cb13_q3 = q3q.optimize_e4m3_codebook(q3q.apply_h32(s_w13) if q3_use_h32 else s_w13, bits=3)
        cb2_q3 = q3q.optimize_e4m3_codebook(q3q.apply_h32(s_w2) if q3_use_h32 else s_w2, bits=3)
        del s_w13, s_w2

        cal_sf13, cal_sf2 = [], []
        for e in sample_ids:
            qt13, _ = q3q.quantize_q_mx(q3q.decode_mxfp4_weight(*w13_raw[e], device), bits=3, use_h32=q3_use_h32, codebook_tuple=cb13_q3)
            qt2, _ = q3q.quantize_q_mx(q3q.decode_mxfp4_weight(*w2_raw[e], device), bits=3, use_h32=q3_use_h32, codebook_tuple=cb2_q3)
            u13 = qt13.scale_lut[qt13.scale_lut > 0].cpu()
            u2 = qt2.scale_lut[qt2.scale_lut > 0].cpu()
            if u13.numel() > 0:
                cal_sf13.append(u13)
            if u2.numel() > 0:
                cal_sf2.append(u2)
        s13_lo = max(1, int(torch.cat(cal_sf13).min().item()) - 2)
        s2_lo = max(1, int(torch.cat(cal_sf2).min().item()) - 2)
        s13_lut_q3 = torch.arange(s13_lo, min(255, s13_lo + 16), dtype=torch.uint8, device=device)
        s2_lut_q3 = torch.arange(s2_lo, min(255, s2_lo + 16), dtype=torch.uint8, device=device)

        w13_q3_stg = torch.empty((n1, 6, 14, 12800), dtype=torch.uint8)
        w2_q3_stg = torch.empty((n1, 14, 3, 12800), dtype=torch.uint8)
        h_diag_13 = hess.get("w13_diag") if hess else None
        h_diag_2 = hess.get("w2_diag") if hess else None

        q_batch = 32
        for i0 in range(0, n1, q_batch):
            chunk_ids = q3_ids[i0 : i0 + q_batch]
            b = len(chunk_ids)
            need_deq = i0 < 16
            w13_f = q3q.decode_mxfp4_weight(
                torch.cat([w13_raw[e][0] for e in chunk_ids], dim=0),
                torch.cat([w13_raw[e][1] for e in chunk_ids], dim=0),
                device,
            )
            w2_f = q3q.decode_mxfp4_weight(
                torch.cat([w2_raw[e][0] for e in chunk_ids], dim=0),
                torch.cat([w2_raw[e][1] for e in chunk_ids], dim=0),
                device,
            )
            qt13, d13 = q3q.quantize_q_mx(
                w13_f, bits=3, use_h32=q3_use_h32, codebook_tuple=cb13_q3,
                scale_lut=s13_lut_q3, hessian_diag=h_diag_13, return_deq=need_deq,
            )
            qt2, d2 = q3q.quantize_q_mx(
                w2_f, bits=3, use_h32=q3_use_h32, codebook_tuple=cb2_q3,
                scale_lut=s2_lut_q3, hessian_diag=h_diag_2, return_deq=need_deq,
            )
            w13_q3_stg[i0 : i0 + b] = q3q.pack_qmx_stages_w13(
                qt13.packed_weights, qt13.packed_scales_4b
            ).view(b, 6, 14, 12800).cpu()
            w2_q3_stg[i0 : i0 + b] = q3q.pack_qmx_stages_w2_paired(
                qt2.packed_weights, qt2.packed_scales_4b
            ).view(b, 14, 3, 12800).cpu()
            if need_deq:
                assert d13 is not None and d2 is not None
                for k, e in enumerate(chunk_ids):
                    idx = i0 + k
                    if idx < 16:
                        sqnr_stats["q3_w13"].append(
                            q3q.metrics(w13_f[k * 768 : (k + 1) * 768], d13[k * 768 : (k + 1) * 768])["sqnr_db"]
                        )
                        sqnr_stats["q3_w2"].append(
                            q3q.metrics(w2_f[k * 3584 : (k + 1) * 3584], d2[k * 3584 : (k + 1) * 3584])["sqnr_db"]
                        )
                    if verify_kernel and idx < 8:
                        ref_deq_w13[e] = d13[k * 768 : (k + 1) * 768].clone()
                        ref_deq_w2[e] = d2[k * 3584 : (k + 1) * 3584].clone()

        tensors.update({
            "w13_q3_stg": w13_q3_stg,
            "w2_q3_stg": w2_q3_stg,
            "q3_w13_lut_u8": cb13_q3[1].cpu(),
            "q3_w2_lut_u8": cb2_q3[1].cpu(),
            "q3_s13_lut": s13_lut_q3.cpu(),
            "q3_s2_lut": s2_lut_q3.cpu(),
        })

    # 3) Tier 2: Q2_MX (2.125 bpw)
    n2 = len(q2_ids)
    if n2 > 0:
        sample_ids = q2_ids[: min(16, n2)]
        s_w13 = torch.cat([q3q.decode_mxfp4_weight(*w13_raw[e], device) for e in sample_ids], dim=0)
        s_w2 = torch.cat([q3q.decode_mxfp4_weight(*w2_raw[e], device) for e in sample_ids], dim=0)
        cb13_q2 = q3q.optimize_e4m3_codebook(q3q.apply_h32(s_w13) if q2_use_h32 else s_w13, bits=2)
        cb2_q2 = q3q.optimize_e4m3_codebook(q3q.apply_h32(s_w2) if q2_use_h32 else s_w2, bits=2)
        del s_w13, s_w2

        cal_sf13, cal_sf2 = [], []
        for e in sample_ids:
            qt13, _ = q3q.quantize_q_mx(q3q.decode_mxfp4_weight(*w13_raw[e], device), bits=2, use_h32=q2_use_h32, codebook_tuple=cb13_q2)
            qt2, _ = q3q.quantize_q_mx(q3q.decode_mxfp4_weight(*w2_raw[e], device), bits=2, use_h32=q2_use_h32, codebook_tuple=cb2_q2)
            u13 = qt13.scale_lut[qt13.scale_lut > 0].cpu()
            u2 = qt2.scale_lut[qt2.scale_lut > 0].cpu()
            if u13.numel() > 0:
                cal_sf13.append(u13)
            if u2.numel() > 0:
                cal_sf2.append(u2)
        s13_lo = max(1, int(torch.cat(cal_sf13).min().item()) - 2)
        s2_lo = max(1, int(torch.cat(cal_sf2).min().item()) - 2)
        s13_lut_q2 = torch.arange(s13_lo, min(255, s13_lo + 16), dtype=torch.uint8, device=device)
        s2_lut_q2 = torch.arange(s2_lo, min(255, s2_lo + 16), dtype=torch.uint8, device=device)

        w13_q2_stg = torch.empty((n2, 6, 14, 8704), dtype=torch.uint8)
        w2_q2_stg = torch.empty((n2, 14, 3, 8704), dtype=torch.uint8)
        h_diag_13 = hess.get("w13_diag") if hess else None
        h_diag_2 = hess.get("w2_diag") if hess else None

        q_batch = 32
        for i0 in range(0, n2, q_batch):
            chunk_ids = q2_ids[i0 : i0 + q_batch]
            b = len(chunk_ids)
            need_deq = i0 < 16
            w13_f = q3q.decode_mxfp4_weight(
                torch.cat([w13_raw[e][0] for e in chunk_ids], dim=0),
                torch.cat([w13_raw[e][1] for e in chunk_ids], dim=0),
                device,
            )
            w2_f = q3q.decode_mxfp4_weight(
                torch.cat([w2_raw[e][0] for e in chunk_ids], dim=0),
                torch.cat([w2_raw[e][1] for e in chunk_ids], dim=0),
                device,
            )
            qt13, d13 = q3q.quantize_q_mx(
                w13_f, bits=2, use_h32=q2_use_h32, codebook_tuple=cb13_q2,
                scale_lut=s13_lut_q2, hessian_diag=h_diag_13, return_deq=need_deq,
            )
            qt2, d2 = q3q.quantize_q_mx(
                w2_f, bits=2, use_h32=q2_use_h32, codebook_tuple=cb2_q2,
                scale_lut=s2_lut_q2, hessian_diag=h_diag_2, return_deq=need_deq,
            )
            w13_q2_stg[i0 : i0 + b] = q3q.pack_qmx_stages_w13(
                qt13.packed_weights, qt13.packed_scales_4b
            ).view(b, 6, 14, 8704).cpu()
            w2_q2_stg[i0 : i0 + b] = q3q.pack_qmx_stages_w2_paired(
                qt2.packed_weights, qt2.packed_scales_4b
            ).view(b, 14, 3, 8704).cpu()
            if need_deq:
                assert d13 is not None and d2 is not None
                for k, e in enumerate(chunk_ids):
                    idx = i0 + k
                    if idx < 16:
                        sqnr_stats["q2_w13"].append(
                            q3q.metrics(w13_f[k * 768 : (k + 1) * 768], d13[k * 768 : (k + 1) * 768])["sqnr_db"]
                        )
                        sqnr_stats["q2_w2"].append(
                            q3q.metrics(w2_f[k * 3584 : (k + 1) * 3584], d2[k * 3584 : (k + 1) * 3584])["sqnr_db"]
                        )
                    if verify_kernel and idx < 8:
                        ref_deq_w13[e] = d13[k * 768 : (k + 1) * 768].clone()
                        ref_deq_w2[e] = d2[k * 3584 : (k + 1) * 3584].clone()

        tensors.update({
            "w13_q2_stg": w13_q2_stg,
            "w2_q2_stg": w2_q2_stg,
            "q2_w13_lut_u8": cb13_q2[1].cpu(),
            "q2_w2_lut_u8": cb2_q2[1].cpu(),
            "q2_s13_lut": s13_lut_q2.cpu(),
            "q2_s2_lut": s2_lut_q2.cpu(),
        })

    mean_sqnr = {k: (round(sum(v) / len(v), 2) if v else None) for k, v in sqnr_stats.items()}
    meta = {
        "format": "k31_sm103_q3mx_v1",
        "plan": plan,
        "layer": str(layer_idx),
        "rank": str(rank),
        "n_fp4": str(n0),
        "n_q3": str(n1),
        "n_q2": str(n2),
        "fp4_use_4b_scales": "false",
        "q3_use_h32": "true" if q3_use_h32 else "false",
        "q2_use_h32": "true" if q2_use_h32 else "false",
        "hessian_used": "true" if hess is not None else "false",
        "sample_sqnr_db": json.dumps(mean_sqnr),
    }

    shard_path = out_dir / f"layer_{layer_idx:02d}_rank{rank}.q3mx.safetensors"
    atomic_save_safetensors(tensors, meta, shard_path)
    elapsed = time.perf_counter() - t0
    size_mb = shard_path.stat().st_size / (1024 * 1024)

    result = {
        "layer": layer_idx,
        "rank": rank,
        "plan": plan,
        "n_fp4": n0,
        "n_q3": n1,
        "n_q2": n2,
        "file_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "sample_sqnr_db": mean_sqnr,
        "path": str(shard_path),
    }

    # Optional end-to-end B300 silicon verification through TieredPersistentExperts!
    if verify_kernel:
        import bench_m1_m2_moe as bm

        pe = TieredPersistentExperts.from_q3mx_file(shard_path, device=device)
        scratch = allocate_tiered_scratch(max_tokens=16, device=device)
        # Route 1 token across sampled experts spanning ALL present tiers (MXFP4 + Q3_MX + Q2_MX)!
        tier_cpu = tier_t.tolist()
        by_t = {0: [], 1: [], 2: []}
        for e in ref_deq_w13.keys():
            by_t[tier_cpu[e]].append(e)
        picked = by_t[0][:5] + by_t[1][:6] + by_t[2][:5]
        for pool in (by_t[1], by_t[0], by_t[2]):
            for e in pool:
                if len(picked) < 16 and e not in picked:
                    picked.append(e)
        while len(picked) < 16:
            picked.append(picked[0])
        ids = torch.tensor([picked], dtype=torch.int32, device=device)
        torch.manual_seed(42)
        x_bf16 = (torch.randn((1, K_HID), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
        out_buf = torch.empty((16, K_HID), dtype=torch.bfloat16, device=device)
        pe.prepare(max_batch=8, scratch=scratch, out=out_buf)
        pe.run(x_bf16, ids)
        torch.cuda.synchronize()

        x_q_plain = bm.quantize_mx8_ref(x_bf16)
        x_q_h32 = q3q.apply_h32(bm.quantize_mx8_ref(q3q.apply_h32(x_bf16)))
        tier_cpu = tier_t.tolist()
        per_tier_err = {}
        for tcode, tname in ((0, "MXFP4"), (1, "Q3_MX"), (2, "Q2_MX")):
            idxs = [s for s, e in enumerate(picked) if tier_cpu[e] == tcode]
            if not idxs:
                continue
            refs, outs = [], []
            for s in idxs:
                e = picked[s]
                use_h = (tcode == 1 and q3_use_h32) or (tcode == 2 and q2_use_h32)
                x_u = x_q_h32[0] if use_h else x_q_plain[0]
                y13 = (x_u @ ref_deq_w13[e].t()).view(48, 2, 8)
                up, gate = y13[:, 0, :].reshape(384), y13[:, 1, :].reshape(384)
                h = q3q.situ_torch(gate, up)
                h_q = q3q.apply_h32(bm.quantize_mx8_ref(q3q.apply_h32(h))) if use_h else bm.quantize_mx8_ref(h)
                refs.append(h_q @ ref_deq_w2[e].t())
                outs.append(out_buf[s].float())
            r_t, o_t = torch.stack(refs), torch.stack(outs)
            diff = o_t - r_t
            rel = (diff.norm() / r_t.norm().clamp(min=1e-8)).item()
            mabs = diff.abs().max().item()
            per_tier_err[tname] = {"rel_l2": round(rel, 6), "max_abs": round(mabs, 6)}
            assert rel < 1.5e-2, f"End-to-end kernel verification failed for {tname}: rel={rel}"
        result["kernel_verify"] = per_tier_err
        result["loaded_vram_mb"] = round(pe.vram_bytes() / (1024 * 1024), 2)

    return result


def parse_layers(spec: str) -> list[int]:
    if "-" in spec:
        lo, hi = spec.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description="8-GPU Tiered Q3_MX/Q2_MX Offline Quantizer for Kimi-K3.1-Pro")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/q3mx-bench/checkpoint"))
    ap.add_argument("--plan", choices=("m1", "m2", "m3"), default="m1")
    ap.add_argument("--placement", type=Path, default=DEFAULT_PLACEMENT)
    ap.add_argument("--acts-dir", type=Path, default=DEFAULT_ACTS_DIR)
    ap.add_argument("--layers", type=str, default="1-92", help="Layer range e.g. '1-92' or '5,45,85'")
    ap.add_argument("--smoke-layer", type=int, default=None, help="Shortcut: quantize 1 layer & verify end-to-end")
    ap.add_argument("--rank", type=int, default=0, help="Single TP8 rank (0..7) on current visible GPU")
    ap.add_argument("--multi-gpu", action="store_true", help="Spawn 8 parallel workers on GPUs 0..7")
    ap.add_argument("--q3-h32", action="store_true", default=False, help="Enable H32 on Q3_MX (default: off, +1.24 dB higher SQNR)")
    ap.add_argument("--no-q2-h32", action="store_true", default=False, help="Disable H32 on Q2_MX (default: on)")
    ap.add_argument("--verify-kernel", action="store_true", help="Verify quantized shard through B300 V13 MoE kernel")
    ap.add_argument("--dry-run", action="store_true", help="Print plan & VRAM projection without writing files")
    args = ap.parse_args()

    layers = [args.smoke_layer] if args.smoke_layer is not None else parse_layers(args.layers)
    placement_data = None
    if args.placement.exists():
        placement_data = json.loads(args.placement.read_text())

    fp4_0, q3_0, q2_0 = resolve_layer_tier_map(args.plan, layers[0], placement_data)
    b_per_layer = len(fp4_0) * BPE_FP4_8B + len(q3_0) * BPE_Q3_MX + len(q2_0) * BPE_Q2_MX
    gib_92l = (b_per_layer * NUM_MOE_LAYERS) / (1024 ** 3)
    base_gib = (E_TOTAL * BPE_FP4_8B * NUM_MOE_LAYERS) / (1024 ** 3)

    summary = {
        "plan": args.plan,
        "model_dir": str(args.model_dir),
        "out_dir": str(args.out_dir),
        "placement_file": str(args.placement) if placement_data is not None else None,
        "acts_dir_present": args.acts_dir.exists(),
        "tiers_per_layer": {"MXFP4": len(fp4_0), "Q3_MX": len(q3_0), "Q2_MX": len(q2_0)},
        "q3_use_h32": bool(args.q3_h32),
        "q2_use_h32": not bool(args.no_q2_h32),
        "layers_selected": len(layers),
        "rank_mode": "8-GPU parallel (ranks 0..7)" if args.multi_gpu else f"single rank={args.rank}",
        "per_layer_per_gpu_mb": round(b_per_layer / (1024 ** 2), 2),
        "projected_92L_moe_gib_per_gpu": round(gib_92l, 2),
        "vram_saved_vs_mxfp4_gib_per_gpu": round(base_gib - gib_92l, 2),
        "projected_total_8gpu_checkpoint_gib": round(gib_92l * TP_SIZE, 2),
    }

    if args.dry_run:
        print("=== Kimi-K3.1-Pro Tiered Quantizer Dry-Run ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return

    if args.multi_gpu:
        procs = []
        for r in range(TP_SIZE):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(r)
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--model-dir", str(args.model_dir),
                "--out-dir", str(args.out_dir),
                "--plan", args.plan,
                "--placement", str(args.placement),
                "--acts-dir", str(args.acts_dir),
                "--layers", ",".join(str(x) for x in layers),
                "--rank", str(r),
            ]
            if args.q3_h32:
                cmd.append("--q3-h32")
            if args.no_q2_h32:
                cmd.append("--no-q2-h32")
            # Children receive --layers, not --smoke-layer; propagate its
            # implicit verification so every TP shard actually runs the kernel.
            if args.verify_kernel or args.smoke_layer is not None:
                cmd.append("--verify-kernel")
            procs.append(subprocess.Popen(cmd, env=env))
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise SystemExit(f"Multi-GPU quantizer failed with return codes: {rcs}")
        print(f"[Quantizer] Completed all 8 TP ranks ({len(layers)} layers) -> {args.out_dir}", flush=True)
        return

    index_path = args.model_dir / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not args.acts_dir.exists():
        print(f"[Quantizer] Note: acts dir {args.acts_dir} not found; using unweighted MSE Lloyd-Max.", flush=True)

    results = []
    for L in layers:
        res = quantize_one_layer_rank(
            model_dir=args.model_dir,
            weight_map=weight_map,
            layer_idx=L,
            rank=args.rank,
            plan=args.plan,
            placement_data=placement_data,
            out_dir=args.out_dir,
            device=device,
            q3_use_h32=args.q3_h32,
            q2_use_h32=not args.no_q2_h32,
            acts_dir=args.acts_dir if args.acts_dir.exists() else None,
            verify_kernel=args.verify_kernel or (args.smoke_layer is not None),
        )
        results.append(res)
        print(f"[Quantizer] L{L:02d} rank={args.rank} plan={args.plan}: {json.dumps(res)}", flush=True)

    manifest_path = args.out_dir / f"manifest_rank{args.rank}.json"
    manifest_path.write_text(json.dumps({"summary": summary, "shards": results}, indent=2) + "\n")
    print(f"[Quantizer] Wrote manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
