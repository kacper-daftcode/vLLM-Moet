#!/usr/bin/env python3
"""Derive a Ripple-65B Preview checkpoint with the attention projections in MXFP8 from the ModelOpt NVFP4 checkpoint.

The NVFP4 export keeps q/k/v/g/o_proj in BF16 (82 "ignore" entries: lm_head, embed_tokens, every self_attn*). On the
4x RTX PRO 6000 decode step those BF16 projections are 6.6 GB of the 16.1 GB a TP rank reads per step (41 %); in MXFP8
(fp8-e4m3 values, one e8m0 scale per 32 elements along K, the OCP MX block format vLLM's ModelOpt loader reads as
quant_algo "MXFP8") the same layers are 3.4 GB. Measured on 4x RTX PRO 6000 (FlashInfer-CUTLASS MXFP8 with the dynamic activation quant included, per rank, M = 16 rows): qkg 31.8 -> 19.3 us,
o_proj 17.4 -> 10.3 us; the 256-wide v_proj is faster in BF16 (4.4 vs 12.0 us), so it stays BF16 by default.

Output: the same shard layout (one safetensors per input shard, same names), every selected
`model.layers.N.self_attn.<proj>.weight` replaced by `<proj>.weight` (F8_E4M3 [N, K]) + `<proj>.weight_scale` (U8 e8m0
bits [N, K/32]), every other tensor copied bit for bit, config.json with quantization_config.quant_algo =
"MIXED_PRECISION" and the per-layer `quantized_layers` map (MLP linears NVFP4 group 16 as before, the converted
projections MXFP8), the other files copied. The quantization follows vLLM's `_mxfp8_e4m3_quantize_torch` exactly
(scale = 2^ceil(log2(amax / 448)), values = round-to-nearest-even e4m3 of x / scale), so the loader's dequantization
reproduces the intended values.

The checkpoint's outputs differ from the NVFP4 checkpoint's (a numerics change): gate it (GSM8K, needle, tool calls,
parity against the NVFP4 arm) before serving - docs/ripple-sm120.md.

usage: make_mxfp8_attn_checkpoint.py SRC_DIR DST_DIR [--projs q_proj,k_proj,g_proj,o_proj] [--fp8-format {e4m3,e3m4}] [--threads 32]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MXFP8_BLOCK = 32
E4M3_MAX = 448.0
E3M4_MAX = 30.0
E3M4_NAN_POS = 0x7F
E3M4_NAN_NEG = 0xFF
FP8_FORMATS = ("e4m3", "e3m4")
LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|g_proj|o_proj)\.weight$")


def encode_e3m4_u8(x: torch.Tensor) -> torch.Tensor:
    """Silicon-exact Blackwell E3M4 ([S:1][E:3][M:4], bias=3) byte encoder with IEEE-754 RNE.

    Mandatory hard clamp to [-30.0, +30.0] (codes 0x7E / 0xFE) guarantees 0x7F / 0xFF hardware
    NaN codes are never emitted. Preserves all 254 finite codes (0x00..0x7E and 0x80..0xFE),
    including signed zero.
    """
    xf = x.to(torch.float32)
    # Preserve sign bit (including -0.0, excluding NaN) before sanitizing NaN/Inf.
    neg_mask = (xf.view(torch.int32) < 0) & (~torch.isnan(xf))
    xf = torch.nan_to_num(xf, nan=0.0, posinf=E3M4_MAX, neginf=-E3M4_MAX)
    ax = xf.abs().clamp(max=E3M4_MAX)

    # Subnormal range (< 0.25 = 2^-2): step = 2^-6 = 1/64, RNE via torch.round.
    # Midpoint 15.5/64 rounds to even 16 = 0x10 (carries cleanly into E=1, M=0).
    sub_code = torch.round(ax * 64.0).to(torch.int32)

    # Normal range (0.25 <= ax <= 30.0): round FP32 23-bit mantissa to 4 bits (shift 19) with RNE.
    ax_norm = torch.where(ax < 0.25, torch.full_like(ax, 0.25), ax)
    u = ax_norm.view(torch.int32)
    m4 = (u >> 19) & 0xF
    rem = u & 0x7FFFF
    inc = (rem > 0x40000) | ((rem == 0x40000) & ((m4 & 1) == 1))
    u_r = (u & ~0x7FFFF) + (inc.to(torch.int32) << 19)
    e3 = ((u_r >> 23) & 0xFF) - 124
    m4_r = (u_r >> 19) & 0xF
    norm_code = ((e3 << 4) | m4_r).clamp(0, 0x7E)

    mag_code = torch.where(ax < 0.25, sub_code, norm_code).clamp(0, 0x7E)
    sign_u8 = torch.where(neg_mask, 0x80, 0x00)
    return (mag_code | sign_u8).to(torch.uint8)


def decode_e3m4_u8(codes: torch.Tensor) -> torch.Tensor:
    """Decode raw E3M4 uint8 bytes into exact FP32 values (0x7F and 0xFF decode to NaN)."""
    c = codes.to(torch.int32)
    sign = torch.where((c & 0x80) != 0, -1.0, 1.0)
    e = (c >> 4) & 0x7
    m = c & 0xF
    sub = m.to(torch.float32) * (2.0 ** -6)
    norm = (16 + m).to(torch.float32) * torch.exp2((e - 7).to(torch.float32))
    val = torch.where(e == 0, sub, norm) * sign
    is_nan = (c & 0x7F) == E3M4_NAN_POS
    return torch.where(is_nan, torch.full_like(val, float("nan")), val)


def mxfp8_quantize(x: torch.Tensor, fp8_format: str = "e4m3") -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's MXFP8 convention (vllm/model_executor/layers/quantization/utils/mxfp8_utils.py): per 32-block e8m0 scale
    that fits the block amax into the element format's finite range.

    - `fp8_format="e4m3"` (default): returns `(float8_e4m3fn [N, K], uint8 scale bits [N, K/32])`.
    - `fp8_format="e3m4"`: returns `(uint8 E3M4 codes [N, K], uint8 scale bits [N, K/32])` with
      mandatory hard clamp to `[-30.0, +30.0]` (`0x7E`/`0xFE`, zero `0x7F`/`0xFF` NaN codes).
    """
    if fp8_format not in FP8_FORMATS:
        raise ValueError(f"Unsupported fp8_format {fp8_format!r}; expected one of {FP8_FORMATS}")
    n, k = x.shape
    assert k % MXFP8_BLOCK == 0, (n, k)
    xf = x.to(torch.float32).view(n, k // MXFP8_BLOCK, MXFP8_BLOCK)
    amax = xf.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    max_val = E4M3_MAX if fp8_format == "e4m3" else E3M4_MAX
    scale_biased = (torch.ceil(torch.log2(amax / max_val)) + 127.0).clamp(0, 254)
    descale = torch.exp2(scale_biased - 127.0)
    scaled = (xf / descale.unsqueeze(-1)).view(n, k)
    if fp8_format == "e4m3":
        q = scaled.to(torch.float8_e4m3fn)
    else:
        q = encode_e3m4_u8(scaled)
    return q, scale_biased.to(torch.uint8).contiguous()


def mxfp8_dequantize(
    q: torch.Tensor,
    scale_biased: torch.Tensor,
    fp8_format: str = "e4m3",
) -> torch.Tensor:
    """Dequantize block-32 MXFP8 (`e4m3` or `e3m4`) values back to FP32."""
    if fp8_format not in FP8_FORMATS:
        raise ValueError(f"Unsupported fp8_format {fp8_format!r}; expected one of {FP8_FORMATS}")
    n, k = q.shape
    vals = q.to(torch.float32) if fp8_format == "e4m3" else decode_e3m4_u8(q)
    scale = torch.exp2(scale_biased.to(torch.float32) - 127.0)
    return (vals.view(n, k // MXFP8_BLOCK, MXFP8_BLOCK) * scale.unsqueeze(-1)).view(n, k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--projs", default="q_proj,k_proj,g_proj,o_proj")
    ap.add_argument("--fp8-format", choices=FP8_FORMATS, default="e4m3")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    projs = set(a.projs.split(","))
    src, dst = a.src.rstrip("/"), a.dst.rstrip("/")
    os.makedirs(dst, exist_ok=True)
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    new_map: dict[str, str] = {}
    total_bytes = 0
    converted: list[str] = []
    t_start = time.time()
    for shard in shards:
        t0 = time.time()
        out: dict[str, torch.Tensor] = {}
        n_conv = 0
        with safe_open(os.path.join(src, shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                m = LAYER_RE.match(name)
                if m and m.group(2) in projs:
                    assert t.dtype == torch.bfloat16, (name, t.dtype)
                    q, s = mxfp8_quantize(t, fp8_format=a.fp8_format)
                    base = name[: -len(".weight")]
                    out[name] = q
                    out[base + ".weight_scale"] = s
                    converted.append(base)
                    n_conv += 1
                else:
                    out[name] = t
        for name, t in out.items():
            new_map[name] = shard
            total_bytes += t.numel() * t.element_size()
        save_file(out, os.path.join(dst, shard), metadata={"format": "pt"})
        fmt_tag = "MXFP8" if a.fp8_format == "e4m3" else "MX-E3M4"
        print(f"{shard}: {len(out)} tensors, {n_conv} projections -> {fmt_tag}, {time.time() - t0:.0f} s", flush=True)
        del out
    index_out = {"metadata": {"total_size": total_bytes}, "weight_map": new_map}
    json.dump(index_out, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)

    cfg = json.load(open(os.path.join(src, "config.json")))
    qc = cfg["quantization_config"]
    num_layers = cfg["num_hidden_layers"]
    group_size = qc["config_groups"]["group_0"]["weights"]["group_size"]
    quantized_layers: dict[str, dict] = {}
    for i in range(num_layers):
        for p in ("gate_proj", "up_proj", "down_proj"):
            quantized_layers[f"model.layers.{i}.mlp.{p}"] = {"quant_algo": "NVFP4", "group_size": group_size}
    for base in converted:
        layer_entry: dict[str, object] = {"quant_algo": "MXFP8"}
        if a.fp8_format != "e4m3":
            layer_entry["fp8_format"] = a.fp8_format
        quantized_layers[base] = layer_entry
    ignore = ["lm_head", "model.embed_tokens"]
    kept_bf16 = sorted({"q_proj", "k_proj", "v_proj", "g_proj", "o_proj"} - projs)
    derived_meta: dict[str, object] = {
        "from": "ricursiveAI/Ripple-65B-Preview-NVFP4",
        "attention_projections_mxfp8": sorted(projs),
        "attention_projections_bf16": kept_bf16,
        "tool": "tools/ripple_sm120/make_mxfp8_attn_checkpoint.py",
    }
    if a.fp8_format != "e4m3":
        derived_meta["fp8_format"] = a.fp8_format
        derived_meta["e3m4_max_finite"] = E3M4_MAX
    cfg["quantization_config"] = {
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "producer": qc.get("producer"),
        "group_size": group_size,
        "ignore": ignore,
        "quantized_layers": quantized_layers,
        "vllm_moet_derived": derived_meta,
    }
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    for fn in os.listdir(src):
        p = os.path.join(src, fn)
        if fn in ("config.json", "model.safetensors.index.json") or fn.endswith(".safetensors") or fn == ".download-complete":
            continue
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(dst, fn), dirs_exist_ok=True)
        else:
            shutil.copy2(p, os.path.join(dst, fn))
    fmt_tag = "MXFP8" if a.fp8_format == "e4m3" else "MX-E3M4"
    print(f"done: {len(converted)} projections -> {fmt_tag} ({sorted(projs)}), {total_bytes / 2**30:.1f} GiB of tensors, "
          f"{time.time() - t_start:.0f} s; BF16 kept: {kept_bf16}", flush=True)


if __name__ == "__main__":
    main()
