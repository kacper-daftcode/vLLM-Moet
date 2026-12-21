# SPDX-License-Identifier: Apache-2.0
"""EXL3 7/6-bpw SM120 dense Linear + LMHead + Vision + UVA CPU Embedding methods for NemoChonk-Nano.

Upgraded R6 Direct SM120 SASS + Hardware PDL Dispatch (TP=1, TP=2, TP=4):
  0. Fused-Epilogue COLS=128 (`fe2r48` / `fe2`, 0 `epilogue_reduce` launch, co-resident `.regcount 48`):
     K=1536 (`GDP wo`, 32 layers) & K=2048 (`TP=2 Shared w2 / DSA o_proj`, 40 layers) + any future K=3072/4096 cubins!
  1. Narrow/Medium-N K=7 (N <= 5120, M=1..16, INCLUDING side-stream `routed_expert_{down,up}_proj` via disjoint workspace):
     Zero-atomic cubit SM120 direct SASS L2::evict_first Split-K + fused epilogue_reduce / ClampedReLU2 / MXFP8 + PDL.
  2. Wide-N K=7 v2 PDL=2 (N >= 6144, M=1..16, `.regcount 48`):
     GDP `wqkv_gate` & Dense `w1`.
  3. Direct SASS K=6 PDL=2 (M=1..16):
     Target `lm_head` (`3072 -> 262K/131K`) & MTP `K=6` dense linears.
  4. Fallback: SM120 fused HMMA CUDA kernel (`M <= 32`) & pure-BF16 reconstruct + cuBLAS for prefill (`M > 16`).
  5. Zero-VRAM pinned Host-RAM UVA `tok_embeddings` (split-4 concurrent PCIe Gen5 loads when `VLLM_MOET_NANO_FAST_OPS=1`).
"""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .exl3_nano_ckpt import Exl3LinearPayload, Exl3NanoCheckpoint

_EXL3_EXT = None
_SM120_EXT = None
_NARROW_EXT = None
_UVA_EXT = None
_DENSE_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_DENSE_SASS_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_PDL_SASS_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FE_SK_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_CKPT_CACHE: dict[str, Exl3NanoCheckpoint] = {}
_VLLM_TO_CKPT_CACHE: dict[str, dict[str, str]] = {}
_SHARED_RUNNERS: dict[tuple[int, str], Any] = {}

_SM120_DENSE = os.environ.get("VLLM_MOET_NANO_SM120_DENSE", "1") != "0"
_SM120_DENSE_MAX_M = int(os.environ.get("VLLM_MOET_NANO_SM120_DENSE_MAX_M", "32"))
_SM120_SASS_K7 = os.environ.get("VLLM_MOET_NANO_SASS_K7", "1") != "0"
_SM120_SASS_K6 = os.environ.get("VLLM_MOET_NANO_SASS_K6", "1") != "0"
_SM120_SASS_SPLITK = os.environ.get("VLLM_MOET_NANO_SASS_SPLITK", "1") != "0"
_SM120_SASS_PDL = os.environ.get("VLLM_MOET_NANO_SASS_PDL", "1") != "0"
_SM120_SASS_FUSED = os.environ.get("VLLM_MOET_NANO_SASS_FUSED", "1") != "0"
_RECON_THRESHOLD = int(os.environ.get("VLLM_MOET_EXL3_RECON_THRESHOLD", "144"))


def _select_stage_in_v4(m_actual: int, num_shards: int) -> tuple[int, int]:
    """V4 zero-spill 0-carveout stage_in (variant, wpc) policy."""
    if m_actual >= 8 or (num_shards >= 3 and m_actual >= 4):
        return (1, 4)
    return (1, 1)


def load_narrow_sass_ext():
    """Load unified W10/W14b SM120 Zero-Atomic Split-K + Fused-Epilogue + 1-Launch + Hardware PDL SASS launcher."""
    global _NARROW_EXT
    if _NARROW_EXT is not None:
        return _NARROW_EXT
    for cand in (
        os.path.join(
            os.environ.get("VLLM_MOET_FLASH_BUILD_DIR", "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build"),
            "vllm_moet_flash_exl3_narrow.so",
        ),
        os.path.join(
            os.environ.get("VLLM_MOET_NANO_1GPU_BUILD_DIR", "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build"),
            "vllm_moet_flash_exl3_narrow.so",
        ),
    ):
        if os.path.isfile(cand):
            spec = importlib.util.spec_from_file_location("vllm_moet_flash_exl3_narrow", cand)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _NARROW_EXT = mod
            return _NARROW_EXT
    return None


def get_fused_sk_workspace(
    device: torch.device, is_side: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Disjoint static L2-hot FP32 partials + self-resetting uint32 counters for Fused-Epilogue SK>1."""
    key = (device, bool(is_side))
    ws = _FE_SK_WS.get(key)
    if ws is None:
        partials = torch.empty((8 * 16 * 18432,), dtype=torch.float32, device=device)
        counters = torch.zeros((512,), dtype=torch.uint32, device=device)
        ws = (partials, counters)
        _FE_SK_WS[key] = ws
    return ws


def get_pdl_sass_workspace(
    device: torch.device, is_side: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Disjoint main-stream vs moe_side_stream static workspaces (CUDA-graph safe!)."""
    key = (device, bool(is_side))
    ws = _PDL_SASS_WS.get(key)
    if ws is None:
        a_had = torch.zeros((4 * 16 * 12288,), dtype=torch.float16, device=device)
        c_f16 = torch.empty((16 * (8192 if is_side else 262144),), dtype=torch.float16, device=device)
        c_f32 = torch.empty((12 * 16 * 5120,), dtype=torch.float32, device=device)
        ws = (a_had, c_f16, c_f32)
        _PDL_SASS_WS[key] = ws
    return ws


def _default_fused_cubin_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_k in ("VLLM_MOET_NANO_FUSED_DIR", "VLLM_MOET_FLASH_FUSED_DIR"):
        v = os.environ.get(env_k, "").strip()
        if v and os.path.isdir(v):
            dirs.append(Path(v))
    here = Path(__file__).resolve().parent
    for cand in (
        here / "sass" / "fused",
        here.parent / "flash_pro6000" / "sass_fused",
        Path("/opt/vllm-moet/nemochonk_sm120/nano_1gpu/sass/fused"),
        Path("/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass_fused"),
    ):
        if cand.is_dir() and cand not in dirs:
            dirs.append(cand)
    return dirs


def _find_fused_cubin(filename: str) -> Path | None:
    for d in _default_fused_cubin_dirs():
        p = d / filename
        if p.is_file():
            return p
    return None


def _select_nano_fused_policy(
    bits: int, in_f: int, tot_out: int, m_pad: int
) -> tuple[int, int, int, int, str] | None:
    """Return RTX 5090 (170-SM) silicon-certified (sk, wk, ring, wn, prefix) for Fused-Epilogue COLS=128 SASS.

    Wave-4B cold-L2 silicon winners (cos=1.000000, maxd=0.0000 on fe2r48):
      - K=768  N=3072  (32x TP2 GDP wo)   : m8 fe2r48 sk2 wk4 (-3.1% + 0 epilogue + rc=48); m16 -> k7_splitk!
      - K=1536 N=1536/3072 (32x TP1 wo)   : fe2r48 sk4 wk4/wk6
      - K=2048 N=3072  (40x TP2 w2/o_proj): fe2r48 sk4 wk4 (m8) / fe2 sk4 wk4 (m16)
      - K=3072 N=512   (8x TP2 DSA kv)    : fe2r48 sk8 wk4 (m8, -3.1%) / fe2 sk8 wk4 (m16)
      - K=3072 N=6144..9216 (wqkv/Dense1) : fe2 sk4 wk4 (-6.0% on 32x GDP wqkv_gate, -30.5% on 4x Dense w1!)
      - K=3072 N>=18432 (1x5090 wqkv)     : fe2 sk2 wk8
      - K=4096 N=3072  (40x 1x5090 w2/o)  : fe2r48 sk8 wk4 (-14.3% m8, -12.9% m16 -> -108 us/step on 1x5090!)
      - K=3072 K=6 N<=4096 (MTP K=6)      : fe2 sk6 wk4 (-20.5%, kills last legacy q4_exl3 decode fallback!)
    """
    if (tot_out % 128) != 0:
        return None
    if bits == 6 and in_f == 3072 and tot_out == 131072 and m_pad == 8:
        # Wave-5A TRUE 1-launch target lm_head (ol1_k6_m8_k3072, 0 stage_in, 0 epilogue, -3.85%, cos=1.000000!)
        return (1, 8, 3, 4, "ol1")
    if bits == 6 and in_f == 3072 and 512 <= tot_out <= 4096:
        return (6, 4, 2, 4, "fe2")
    if bits == 6 and in_f == 2048 and tot_out == 3072:
        return (4, 4, 2, 4, "fe2")
    if bits == 7 and in_f == 768 and tot_out == 3072:
        # Wave-5A: m8 co-resident fe2r48 sk6 wk4 (144 CTAs = 0.85 single wave on 170 SMs, -12.87% vs sk2!); m16 -> k7_splitk!
        return (6, 4, 2, 4, "fe2r48") if m_pad == 8 else None
    if bits == 7 and in_f == 1536 and tot_out in (1536, 3072):
        return (4, 4, 2, 4, "fe2r48") if m_pad == 8 else (4, 6, 2, 4, "fe2r48")
    if bits == 7 and in_f == 2048 and tot_out in (1536, 3072):
        return (4, 4, 2, 4, "fe2r48") if m_pad == 8 else (4, 4, 2, 4, "fe2")
    if bits == 7 and in_f == 4096 and tot_out == 3072:
        return (8, 4, 2, 4, "fe2r48")
    if bits == 7 and in_f == 3072:
        if tot_out == 512:
            return (8, 4, 2, 4, "fe2r48") if m_pad == 8 else (8, 4, 2, 4, "fe2")
        if tot_out >= 18432:
            return (2, 8, 2, 4, "fe2")
        if tot_out >= 6144:
            return (4, 4, 2, 4, "fe2")
    return None


def _select_nano_splitk_policy(in_f: int, tot_out: int, m_pad: int) -> tuple[int, int] | None:
    """Return (sk, wk) for Nano R6 Zero-Atomic Split-K K=7 PDL=2 cubins, or None."""
    if tot_out > 5120 or tot_out < 512:
        return None
    if in_f == 768:
        if tot_out <= 3072:   # GDP wo TP=2 (768->3072, 32 layers -> 96*4=384 CTAs!)
            return (4, 4) if m_pad == 8 else (3, 4)
    if in_f == 3072:
        if tot_out <= 1024:   # idx_wqb(512), routed_down(768)
            return (12, 4)
        if tot_out <= 2560:   # sh_w1 TP2(2048), dsa_qkv TP2(2304)
            return (6, 8)
        return (3, 8)         # sh_w1 TP1(4096), dsa_qkv TP1(4608)
    if in_f == 4096:
        if tot_out <= 4096:   # sh_w2 / dsa_o_proj TP1(3072)
            return (4, 8)
    if in_f == 2048:
        if tot_out <= 4096:   # sh_w2 / dsa_o_proj TP2(3072)
            return (4, 8)
    if in_f == 1536:
        if tot_out <= 1536:   # gdp_wo TP2(1536)
            return (8, 4)
        if tot_out <= 3072:   # gdp_wo TP1(3072)
            return (4, 8) if m_pad == 8 else (6, 4)
    if in_f == 6144:
        if tot_out <= 4096:   # Dense ffn.w2 TP=2 (6144->3072, 4 layers -> 96*6=576 CTAs!)
            return (6, 8)
    if in_f == 12288:
        if tot_out <= 4096:   # Dense ffn.w2 TP=1 (12288->3072, 4 layers -> 96*6=576 CTAs!)
            return (6, 16)
    return None


def _build_1launch_descs(
    runners: list[Any],
    bits: int,
    dev: torch.device,
) -> torch.Tensor:
    """Build static OneLaunchCtaDesc[tot_out/128] for 1-Launch EXL3 Direct SASS."""
    twords = 8 * bits
    blobs = bytearray()
    g128_off = 0
    for r in runners:
        p = r.payload
        n_g128 = p.out_features // 128
        slice_gb = (p.out_features // 16) * twords * 4
        tr0 = p.trellis.data_ptr()
        suh0 = p.suh.data_ptr()
        sv0 = p.svh.data_ptr()
        for lg in range(n_g128):
            g_id = g128_off + lg
            blobs += struct.pack("<QQQII", tr0 + lg * 8 * twords * 4, suh0, sv0 + lg * 128 * 2, slice_gb, g_id * 256)
        g128_off += n_g128
    return torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()


def _build_fused_descs(
    runners: list[Any],
    a_had_ptr: int,
    in_f: int,
    m_pad: int,
    sk: int,
    bits: int,
    dev: torch.device,
) -> torch.Tensor:
    """Build static DenseCtaDesc[(tot_out/128) * SK] for Fused-Epilogue COLS=128 SASS."""
    twords = 8 * bits
    kslices_total = in_f // 16
    assert kslices_total % sk == 0
    kslices_per_sk = kslices_total // sk
    a_step_b = kslices_per_sk * (64 if m_pad == 16 else 32)
    blobs = bytearray()
    for sk_idx in range(sk):
        g128_off = 0
        for s_idx, r in enumerate(runners):
            p = r.payload
            n_g128 = p.out_features // 128
            slice_gb = (p.out_features // 16) * twords * 4
            tr0 = p.trellis.data_ptr() + sk_idx * kslices_per_sk * slice_gb
            ap = a_had_ptr + s_idx * m_pad * in_f * 2 + sk_idx * a_step_b
            sv0 = p.svh.data_ptr()
            for lg in range(n_g128):
                g_id = g128_off + lg
                meta = (g_id * 256) if sk == 1 else (g_id | (sk_idx << 16))
                blobs += struct.pack("<QQQII", tr0 + lg * 8 * twords * 4, ap, sv0 + lg * 128 * 2, slice_gb, meta)
            g128_off += n_g128
    return torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()


def _build_splitk_descs(
    runners: list[Any],
    a_had_ptr: int,
    c_buf_ptr: int,
    in_f: int,
    tot_out: int,
    m_pad: int,
    sk: int,
    bits: int,
    c_elem_bytes: int,
    dev: torch.device,
) -> torch.Tensor:
    twords = 8 * bits
    kslices_total = in_f // 16
    assert kslices_total % sk == 0
    kslices_per_sk = kslices_total // sk
    a_step_bytes = kslices_per_sk * (64 if m_pad == 16 else 32)
    out_stride = tot_out * c_elem_bytes
    slice_c_bytes = m_pad * tot_out * c_elem_bytes
    blobs = bytearray()
    for sk_idx in range(sk):
        g_off = 0
        for s_idx, r in enumerate(runners):
            p = r.payload
            n_groups = p.out_features // 32
            slice_gb = (p.out_features // 16) * twords * 4
            tr0 = p.trellis.data_ptr() + sk_idx * kslices_per_sk * slice_gb
            a_ptr = a_had_ptr + s_idx * m_pad * in_f * 2 + sk_idx * a_step_bytes
            c_base = c_buf_ptr + sk_idx * slice_c_bytes
            for lg in range(n_groups):
                blobs += struct.pack(
                    "<QQQII",
                    tr0 + lg * (2 * twords * 4),
                    a_ptr,
                    c_base + (g_off + lg) * 32 * c_elem_bytes,
                    slice_gb,
                    out_stride,
                )
            g_off += n_groups
    return torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()


def _default_sass_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_NANO_SASS_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/sass"


def load_exl3_ext():
    global _EXL3_EXT
    if _EXL3_EXT is not None:
        return _EXL3_EXT
    repo = os.environ.get("VLLM_MOET_EXL3_REPO", "/opt/exllamav3")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    from exllamav3.ext import exllamav3_ext

    _EXL3_EXT = exllamav3_ext
    return _EXL3_EXT


def load_sm120_dense_ext():
    global _SM120_EXT
    if _SM120_EXT is not None:
        return _SM120_EXT
    for cand in (
        os.environ.get("VLLM_MOET_QWEN4_EXL3_SO", ""),
        "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build/vllm_moet_qwen4_exl3_sm120.so",
        "/opt/vllm-moet/qwen4_sm120/exl3_vllm/build/vllm_moet_qwen4_exl3_sm120.so",
    ):
        if cand and os.path.isfile(cand):
            spec = importlib.util.spec_from_file_location("vllm_moet_qwen4_exl3_sm120", cand)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _SM120_EXT = mod
            return _SM120_EXT
    raise FileNotFoundError("Missing SM120 EXL3 dense .so")


def load_uva_embed_ext():
    global _UVA_EXT
    if _UVA_EXT is not None:
        return _UVA_EXT
    build_dir = os.environ.get(
        "VLLM_MOET_NANO_1GPU_BUILD_DIR",
        "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build",
    )
    prebuilt = os.path.join(build_dir, "vllm_moet_nano_uva_embed.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_nano_uva_embed", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _UVA_EXT = mod
        return _UVA_EXT
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nano_uva_embed.cu")
    _UVA_EXT = load(
        name="vllm_moet_nano_uva_embed",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )
    return _UVA_EXT


def get_dense_workspace(device: torch.device, is_side: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, bool(is_side))
    ws = _DENSE_WS.get(key)
    if ws is not None:
        return ws
    max_ctr = 4 * 2048
    max_part = 4 * (64 if is_side else 256) * 16 * 8 * 128
    counters = torch.zeros((max_ctr,), dtype=torch.int32, device=device)
    partials = torch.empty((max_part,), dtype=torch.float32, device=device)
    _DENSE_WS[key] = (counters, partials)
    return counters, partials


def get_dense_sass_workspace(device: torch.device, is_side: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, bool(is_side))
    ws = _DENSE_SASS_WS.get(key)
    if ws is not None:
        return ws
    a_had = torch.zeros((4 * 16 * 6144,), dtype=torch.float16, device=device)
    c_buf = torch.empty((16 * (8192 if is_side else 24576),), dtype=torch.float16, device=device)
    _DENSE_SASS_WS[key] = (a_had, c_buf)
    return a_had, c_buf


def get_nano_exl3_ckpt() -> Exl3NanoCheckpoint | None:
    d = os.environ.get("VLLM_MOET_NANO_EXL3_CKPT", "").strip()
    if not d:
        return None
    if d not in _CKPT_CACHE:
        _CKPT_CACHE[d] = Exl3NanoCheckpoint(d)
    return _CKPT_CACHE[d]


def _get_vllm_to_ckpt_map(ckpt: Exl3NanoCheckpoint) -> dict[str, str]:
    if ckpt.dir in _VLLM_TO_CKPT_CACHE:
        return _VLLM_TO_CKPT_CACHE[ckpt.dir]
    from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
    from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name
    from vllm.models.mistral.mistral_large5.nvidia.mtp import map_ml5_mtp_weight_name

    params_path = None
    for cand in (
        os.environ.get("VLLM_MOET_NANO_MODEL_DIR", ""),
        "/model",
        ckpt.dir,
    ):
        if cand and os.path.isfile(os.path.join(cand, "params.json")):
            params_path = os.path.join(cand, "params.json")
            break
    assert params_path is not None, "Could not locate params.json for NemoChonk-Nano EXL3 key mapping"
    params = json.loads(open(params_path, encoding="utf-8").read())
    sb = blocks_of_sublayers(params["hybrid_layer_pattern"])
    n_blocks = max(sb) + 1  # 40

    m: dict[str, str] = {}
    for k in ckpt.linear_keys:
        if k.startswith("layers."):
            mapped = map_ml5_weight_name(k + ".weight", sb)
            if mapped and mapped.endswith(".weight"):
                m[mapped[:-7]] = k
        elif k.startswith("mtp_"):
            mapped = map_ml5_mtp_weight_name(k + ".weight", n_blocks, latent_moe_shortcut=True)
            if mapped and mapped.endswith(".weight"):
                m[mapped[:-7]] = k
        elif k == "output":
            m["lm_head"] = "output"
        else:
            m[k] = k
    _VLLM_TO_CKPT_CACHE[ckpt.dir] = m
    return m


def resolve_nano_exl3_shards(prefix: str, ckpt: Exl3NanoCheckpoint) -> list[str] | None:
    """Map vLLM module prefix -> ordered list of EXL3 checkpoint shard keys, or None if unquantized."""
    vmap = _get_vllm_to_ckpt_map(ckpt)

    norm = prefix
    if norm.startswith("language_model."):
        norm = norm[len("language_model."):]

    if norm in vmap:
        return [vmap[norm]]

    if norm.endswith(".self_attn.wqkv_gate"):
        parent = norm[: -len(".wqkv_gate")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv", f"{parent}.wo_gate"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    if norm.endswith(".self_attn.qkv_proj"):
        parent = norm[: -len(".qkv_proj")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    if norm.endswith(".attention.wqkv"):
        parent = norm[: -len(".wqkv")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    if norm.endswith(".feed_forward.w13"):
        parent = norm[: -len(".w13")]
        cands = [f"{parent}.w1", f"{parent}.w3"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    return None


@dataclass
class _Exl3ShardRunner:
    payload: Exl3LinearPayload
    bc: object

    def forward_bf16(self, x_bf: torch.Tensor, ext) -> torch.Tensor:
        """Prefill / vision reconstruction path: reconstruct EXL3 slice, multiply in BF16 (no FP16 overflow!)."""
        M = x_bf.shape[0]
        p = self.payload
        max_slice_n = 16384
        if p.out_features <= max_slice_n:
            w = torch.empty((p.in_features, p.out_features), dtype=torch.float16, device=x_bf.device)
            ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh, p.K, p.mcg, p.mul1, 0)
            return torch.mm(x_bf, w.to(torch.bfloat16))
        y = torch.empty((M, p.out_features), dtype=torch.bfloat16, device=x_bf.device)
        w_buf = torch.empty((p.in_features * max_slice_n,), dtype=torch.float16, device=x_bf.device)
        for n0 in range(0, p.out_features, max_slice_n):
            n1 = min(n0 + max_slice_n, p.out_features)
            w = w_buf[: p.in_features * (n1 - n0)].view(p.in_features, n1 - n0)
            ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh[n0:], p.K, p.mcg, p.mul1, n0)
            torch.mm(x_bf, w.to(torch.bfloat16), out=y[:, n0:n1])
        return y


def build_exl3_nano_linear_method(ckpt: Exl3NanoCheckpoint, prefix: str, shard_keys: list[str]):
    from vllm.model_executor.layers.linear import LinearMethodBase, RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.utils import set_weight_attrs

    class Exl3NanoLinearMethod(LinearMethodBase):
        def __init__(self):
            self.ckpt = ckpt
            self.prefix = prefix
            self.shard_keys = shard_keys
            self._runners: list[_Exl3ShardRunner] = []
            self._ext = None
            self._sm120 = None
            self._narrow = None
            self._ws = None
            self._fast_meta = None
            self._fused_sass_meta = None
            self._pdl_sass_meta = None
            self._sass_k7_meta = None
            self._in_size = 0
            self._out_sizes: list[int] = []

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            self._in_size = int(input_size_per_partition)
            self._out_sizes = [int(x) for x in output_partition_sizes]

            def _noop_loader(param, loaded_weight, *args, **kwargs):
                return None

            dummy = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            set_weight_attrs(dummy, {"weight_loader": _noop_loader})
            layer.register_parameter("weight", dummy)

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            ext = load_exl3_ext()
            self._ext = ext
            self._runners = []

            tp_size = int(getattr(layer, "tp_size", 1))
            tp_rank = int(getattr(layer, "tp_rank", 0))
            is_row = isinstance(layer, RowParallelLinear)
            is_lm_head = isinstance(layer, ParallelLMHead)

            for s_idx, key in enumerate(self.shard_keys):
                cache_k = (dev.index or 0, f"{key}:tp{tp_size}r{tp_rank}")
                if is_lm_head and cache_k in _SHARED_RUNNERS:
                    self._runners.append(_SHARED_RUNNERS[cache_k])
                    continue

                in_sl = None
                out_sl = None
                tr_shape = self.ckpt._header(self.ckpt._wm[f"{key}.trellis"])[0][f"{key}.trellis"]["shape"]
                full_in = int(tr_shape[0]) * 16
                full_out = int(tr_shape[1]) * 16
                if is_lm_head and tp_size > 1:
                    si = layer.shard_indices
                    out_sl = (int(si.org_vocab_start_index), int(si.org_vocab_end_index))
                elif is_row and self._in_size < full_in:
                    i0 = tp_rank * self._in_size
                    in_sl = (i0, i0 + self._in_size)
                elif (not is_row) and tp_size > 1:
                    want_out = (
                        self._out_sizes[s_idx]
                        if len(self._out_sizes) == len(self.shard_keys)
                        else (full_out // tp_size)
                    )
                    if want_out < full_out:
                        out_sl = (tp_rank * want_out, (tp_rank + 1) * want_out)

                p = self.ckpt.load_linear(key, dev, in_slice=in_sl, out_slice=out_sl)
                xh_dec = torch.empty((1, p.in_features), dtype=torch.float16, device=dev)
                bc = ext.BC_LinearEXL3(p.trellis, p.suh, p.svh, p.K, None, p.mcg, p.mul1, xh_dec)
                runner = _Exl3ShardRunner(p, bc)
                self._runners.append(runner)
                if is_lm_head:
                    _SHARED_RUNNERS[cache_k] = runner

            if _SM120_DENSE and 1 <= len(self._runners) <= 4:
                r0 = self._runners[0]
                K0 = int(round(r0.payload.K))
                ok = (
                    K0 in (6, 7)
                    and abs(r0.payload.K - K0) < 1e-6
                    and all(
                        r.payload.mul1
                        and abs(r.payload.K - K0) < 1e-6
                        and (r.payload.in_features % 128 == 0)
                        and (r.payload.out_features % 128 == 0)
                        for r in self._runners
                    )
                )
                if ok:
                    self._sm120 = load_sm120_dense_ext()
                    is_side_stream_proj = (
                        self.prefix.endswith(".routed_expert_down_proj")
                        or self.prefix.endswith(".routed_expert_up_proj")
                    )
                    self._ws = get_dense_workspace(dev, is_side=is_side_stream_proj)
                    b_ptrs = [r.payload.trellis.data_ptr() for r in self._runners]
                    suh_ptrs = [r.payload.suh.data_ptr() for r in self._runners]
                    svh_ptrs = [r.payload.svh.data_ptr() for r in self._runners]
                    out_w = [r.payload.out_features for r in self._runners]
                    tot_out = sum(out_w)
                    max_m = 64 if tot_out >= 65536 else _SM120_DENSE_MAX_M
                    self._fast_meta = (b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, max_m)

                    in_f = r0.payload.in_features
                    cub_root = Path(_default_sass_cubin_dir())
                    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()

                    narrow = load_narrow_sass_ext()
                    if narrow is not None and hasattr(narrow, "exl3_splitk_preload"):
                        self._narrow = narrow
                        a_had, c_f16, c_f32 = get_pdl_sass_workspace(dev, is_side=is_side_stream_proj)

                        # Path 0: W10 Fused-Epilogue COLS=128 (`fe2r48`/`fe2`, 0 epilogue_reduce launch!)
                        # + optional 1-Launch `ol1_k6` for K=3072 lm_head when present
                        want_epilogue_fusion = (
                            self.prefix.endswith(".routed_expert_down_proj")
                            or self.prefix.endswith(".shared_experts.w1")
                        )
                        if (
                            _SM120_SASS_FUSED
                            and not want_epilogue_fusion
                            and K0 in (6, 7)
                            and hasattr(narrow, "exl3_dense_sass_fused_bf16")
                        ):
                            f8 = _select_nano_fused_policy(K0, in_f, tot_out, 8)
                            f16 = _select_nano_fused_policy(K0, in_f, tot_out, 16)
                            if f8 is not None or f16 is not None:
                                fe_parts, fe_ctrs = get_fused_sk_workspace(dev, is_side=is_side_stream_proj)
                                cfgs: dict[int, Any] = {8: None, 16: None}
                                for m_pad, pol_m in ((8, f8), (16, f16)):
                                    if pol_m is None:
                                        continue
                                    sk, wk, ring, wn, pfx = pol_m
                                    if pfx == "ol1" and m_pad == 8 and hasattr(narrow, "exl3_dense_sass_1launch_bf16"):
                                        ol_sym = f"ol1_k{K0}_m8_k{in_f}_wk{wk}_bb4_r{ring}_pdl1"
                                        ol_path = _find_fused_cubin(f"{ol_sym}.cubin")
                                        if ol_path is not None and narrow.exl3_splitk_preload(int(dev_idx), str(ol_path), ol_sym) == 0:
                                            ol_desc = _build_1launch_descs(self._runners, K0, dev)
                                            cfgs[8] = ("1launch", ol_desc, wn * wk, _SM120_SASS_PDL, str(ol_path), ol_sym)
                                            continue
                                    sym = f"{pfx}_k{K0}_m{m_pad}_k{in_f}_sk{sk}_wk{wk}_r{ring}_pdl1"
                                    cpath = _find_fused_cubin(f"{sym}.cubin")
                                    if cpath is None and pfx != "fe2":
                                        fb_sym = f"fe2_k{K0}_m{m_pad}_k{in_f}_sk{sk}_wk{wk}_r{ring}_pdl1"
                                        fb_path = _find_fused_cubin(f"{fb_sym}.cubin")
                                        if fb_path is not None:
                                            sym, cpath = fb_sym, fb_path
                                    if cpath is None or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                        continue
                                    desc = _build_fused_descs(self._runners, a_had.data_ptr(), in_f, m_pad, sk, K0, dev)
                                    cfgs[m_pad] = ("fe2", desc, sk, wn * wk, _SM120_SASS_PDL, str(cpath), sym)
                                if cfgs[8] is not None or cfgs[16] is not None:
                                    self._fused_sass_meta = (
                                        cfgs[8], cfgs[16], a_had, suh_ptrs, tot_out, fe_parts, fe_ctrs
                                    )
                                    if cfgs[8] is not None and cfgs[16] is not None:
                                        return

                        # Wave-5A: Fused fe2r48 + clamped_relu2(16.0) for 1x5090 28x shared_experts.w1 (3072->4096, -10.2%!)
                        if (
                            _SM120_SASS_FUSED
                            and self.prefix.endswith(".shared_experts.w1")
                            and K0 == 7 and in_f == 3072 and tot_out == 4096
                            and hasattr(narrow, "exl3_dense_sass_fused_bf16")
                        ):
                            cr_sym = "fe2r48_k7_m8_k3072_sk8_wk4_r2_pdl1_cr2"
                            cr_path = _find_fused_cubin(f"{cr_sym}.cubin")
                            if cr_path is not None and narrow.exl3_splitk_preload(int(dev_idx), str(cr_path), cr_sym) == 0:
                                fe_parts, fe_ctrs = get_fused_sk_workspace(dev, is_side=is_side_stream_proj)
                                cr_desc = _build_fused_descs(self._runners, a_had.data_ptr(), in_f, 8, 8, 7, dev)
                                self._cr2_fused_meta = (cr_desc, 8, 16, _SM120_SASS_PDL, str(cr_path), cr_sym, a_had, suh_ptrs, tot_out, fe_parts, fe_ctrs)

                        # Path 1: Narrow/Medium-N K=7 Zero-Atomic Split-K PDL=2 (also enables fused ClampedReLU2 & MXFP8!)
                        if _SM120_SASS_SPLITK and K0 == 7:
                            sk_dir = cub_root / "k7_splitk"
                            cfgs = {}
                            ok_sk = True
                            for m_pad in (8, 16):
                                pol = _select_nano_splitk_policy(in_f, tot_out, m_pad)
                                if pol is None:
                                    ok_sk = False
                                    break
                                sk, wk = pol
                                sym = f"exl3_dense_k7_sk{sk}_wk{wk}_m{m_pad}_k{in_f}_pdl2"
                                cpath = sk_dir / f"{sym}.cubin"
                                if not cpath.is_file() or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                    ok_sk = False
                                    break
                                desc = _build_splitk_descs(
                                    self._runners, a_had.data_ptr(), c_f32.data_ptr(),
                                    in_f, tot_out, m_pad, sk, 7, 4, dev,
                                )
                                cfgs[m_pad] = (desc, sk, wk, True, _SM120_SASS_PDL, 1, str(cpath), sym)
                            if ok_sk:
                                self._pdl_sass_meta = (
                                    cfgs[8], cfgs[16], a_had, c_f32, suh_ptrs, svh_ptrs, out_w, tot_out, 1
                                )
                                return

                        # Path 2: Wide-N K=7 v2 PDL=2 (.regcount 48, 5+ CTA/SM: GDP wqkv_gate, Dense w1)
                        if _SM120_SASS_K7 and K0 == 7 and in_f in (1536, 2048, 3072, 4096, 6144) and 6144 <= tot_out <= 32768:
                            v2_dir = cub_root / "k7_v2_pdl"
                            wk = 8 if (in_f == 3072 and tot_out >= 18432) else (16 if in_f >= 3072 else 8)
                            suf = f"_wk{wk}" if in_f == 3072 else ""
                            cfgs = {}
                            ok_v2 = True
                            for m_pad in (8, 16):
                                sym = f"exl3_dense_k7_m{m_pad}_k{in_f}"
                                cpath = v2_dir / f"dense_k7_m{m_pad}_k{in_f}{suf}.cubin"
                                if not cpath.is_file() or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                    ok_v2 = False
                                    break
                                desc = _build_splitk_descs(
                                    self._runners, a_had.data_ptr(), c_f16.data_ptr(),
                                    in_f, tot_out, m_pad, 1, 7, 2, dev,
                                )
                                cfgs[m_pad] = (desc, 1, wk, False, _SM120_SASS_PDL, 4, str(cpath), sym)
                            if ok_v2:
                                self._pdl_sass_meta = (
                                    cfgs[8], cfgs[16], a_had, c_f16, suh_ptrs, svh_ptrs, out_w, tot_out, 1
                                )
                                return

                        # Path 3: Direct SASS K=6 PDL=2 (target lm_head 3072->262K/131K & MTP K=6 dense)
                        if _SM120_SASS_K6 and K0 == 6 and in_f in (2048, 3072, 4096, 6144) and tot_out >= 2048:
                            k6_dir = cub_root / "k6_pdl"
                            wk = 8 if (in_f == 3072 and tot_out >= 262144) else (16 if in_f >= 3072 else 8)
                            suf = f"_wk{wk}" if in_f == 3072 else ""
                            cfgs = {}
                            ok_k6 = True
                            for m_pad in (8, 16):
                                sym = f"exl3_dense_k6_m{m_pad}_k{in_f}"
                                cpath = k6_dir / f"dense_k6_m{m_pad}_k{in_f}{suf}.cubin"
                                if not cpath.is_file() or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                    ok_k6 = False
                                    break
                                desc = _build_splitk_descs(
                                    self._runners, a_had.data_ptr(), c_f16.data_ptr(),
                                    in_f, tot_out, m_pad, 1, 6, 2, dev,
                                )
                                cfgs[m_pad] = (desc, 1, wk, False, _SM120_SASS_PDL, 4, str(cpath), sym)
                            if ok_k6:
                                self._pdl_sass_meta = (
                                    cfgs[8], cfgs[16], a_had, c_f16, suh_ptrs, svh_ptrs, out_w, tot_out, 1
                                )
                                return

                    # Legacy fallback: Direct cubit SM120 SASS L2::evict_first K=7 dense cubins (regcount=64)
                    if (
                        _SM120_SASS_K7
                        and K0 == 7
                        and in_f in (1536, 2048, 3072, 4096)
                        and 2048 <= tot_out <= 24576
                        and hasattr(self._sm120, "qwen4_dense_k7_init")
                    ):
                        cub_dir = str(cub_root)
                        rc8 = self._sm120.qwen4_dense_k7_init(int(dev_idx), 8, int(in_f), cub_dir)
                        rc16 = self._sm120.qwen4_dense_k7_init(int(dev_idx), 16, int(in_f), cub_dir)
                        if rc8 == 0 and rc16 == 0:
                            a_had, c_buf = get_dense_sass_workspace(dev, is_side=is_side_stream_proj)
                            out_stride = tot_out * 2
                            descs = {}
                            for m_pad in (8, 16):
                                blobs = bytearray()
                                g_off = 0
                                for s_idx, r in enumerate(self._runners):
                                    p = r.payload
                                    n_groups = p.out_features // 32
                                    slice_gb = (p.out_features // 16) * 56 * 4
                                    tr0 = p.trellis.data_ptr()
                                    a_ptr = a_had.data_ptr() + s_idx * m_pad * in_f * 2
                                    for lg in range(n_groups):
                                        blobs += struct.pack(
                                            "<QQQII",
                                            tr0 + lg * 112 * 4,
                                            a_ptr,
                                            c_buf.data_ptr() + (g_off + lg) * 32 * 2,
                                            slice_gb,
                                            out_stride,
                                        )
                                    g_off += n_groups
                                descs[m_pad] = torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()
                            min_m_sass = 2 if tot_out >= 6144 else (5 if in_f in (2048, 4096) else 9)
                            self._sass_k7_meta = (
                                descs[8], descs[16], a_had, c_buf,
                                suh_ptrs, svh_ptrs, out_w, tot_out, cub_dir, min_m_sass,
                            )

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor):
                x = x.data
            orig_shape = x.shape[:-1]
            orig_dtype = x.dtype
            x2d = x.reshape(-1, x.shape[-1])
            M = int(x2d.shape[0])

            fem = self._fused_sass_meta
            if fem is not None and orig_dtype == torch.bfloat16 and 1 <= M <= 16:
                cfg8, cfg16, a_had, suh_ptrs, tot_out, fe_parts, fe_ctrs = fem
                m_pad = 8 if M <= 8 else 16
                cfg = cfg8 if m_pad == 8 else cfg16
                if cfg is not None:
                    xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                    y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                    if cfg[0] == "1launch":
                        _, ol_desc, total_warps, use_pdl, cpath, sym = cfg
                        self._narrow.exl3_dense_sass_1launch_bf16(
                            xc, y2d, ol_desc, total_warps, use_pdl, cpath, sym,
                        )
                    else:
                        _, desc, sk, total_warps, use_pdl, cpath, sym = cfg
                        sv, swpc = _select_stage_in_v4(M, len(suh_ptrs))
                        self._narrow.exl3_dense_sass_fused_bf16(
                            xc, y2d, desc, a_had, suh_ptrs,
                            m_pad, total_warps, use_pdl, -1, cpath, sym,
                            sv, swpc, 3, sk,
                            fe_parts if sk > 1 else None,
                            fe_ctrs if sk > 1 else None,
                        )
                    y = y2d.reshape(*orig_shape, tot_out)
                    if bias is not None:
                        y = y + bias
                    return y

            pm = self._pdl_sass_meta
            if pm is not None and orig_dtype == torch.bfloat16 and pm[8] <= M <= 16:
                cfg8, cfg16, a_had, c_buf, suh_ptrs, svh_ptrs, out_w, tot_out, _ = pm
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                m_pad = 8 if M <= 8 else 16
                desc, sk, wk, c_is_fp32, use_pdl, epi_wpc, cpath, sym = cfg8 if m_pad == 8 else cfg16
                sv, swpc = _select_stage_in_v4(M, len(suh_ptrs))
                self._narrow.exl3_dense_sass_k7_splitk_bf16(
                    xc, y2d, desc, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w,
                    m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                    cpath, sym, swpc, 7, 32, sv, 1,
                )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            sk = self._sass_k7_meta
            if sk is not None and orig_dtype == torch.bfloat16 and sk[9] <= M <= 16:
                d8, d16, a_had, c_buf, suh_ptrs, svh_ptrs, out_w, tot_out, cub_dir, _ = sk
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                m_pad = 8 if M <= 8 else 16
                self._sm120.qwen4_exl3_dense_sass_k7_bf16(
                    xc, y2d, d8 if m_pad == 8 else d16, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w, m_pad, cub_dir,
                )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            fm = self._fast_meta
            if fm is not None and orig_dtype == torch.bfloat16 and 0 < M <= fm[6]:
                b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, _ = fm
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                counters, partials = self._ws
                if tot_out >= 65536 and M > 16:
                    for m0 in range(0, M, 16):
                        m1 = min(m0 + 16, M)
                        self._sm120.qwen4_exl3_dense_bf16(
                            xc[m0:m1], y2d[m0:m1], b_ptrs, suh_ptrs, svh_ptrs, out_w,
                            counters, partials, K0, 0, -1,
                        )
                else:
                    self._sm120.qwen4_exl3_dense_bf16(
                        xc, y2d, b_ptrs, suh_ptrs, svh_ptrs, out_w,
                        counters, partials, K0, 0, -1,
                    )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            x_bf = (
                x2d.to(torch.bfloat16).contiguous()
                if orig_dtype != torch.bfloat16
                else (x2d if x2d.is_contiguous() else x2d.contiguous())
            )
            ext = self._ext
            if len(self._runners) == 1:
                y_bf = self._runners[0].forward_bf16(x_bf, ext)
            else:
                parts = [r.forward_bf16(x_bf, ext) for r in self._runners]
                y_bf = torch.cat(parts, dim=-1)
            y = (y_bf if orig_dtype == torch.bfloat16 else y_bf.to(orig_dtype)).reshape(*orig_shape, -1)
            if bias is not None:
                y = y + bias
            return y

        def try_apply_clamped_relu2(
            self,
            x: torch.Tensor,
            clamp_scale: float = 16.0,
        ) -> torch.Tensor | None:
            """Fused Split-K SASS + ClampedReLU2 (0-ULP bit-exact, eliminates activation launch)."""
            cm = getattr(self, "_cr2_fused_meta", None)
            if cm is not None and abs(float(clamp_scale) - 16.0) < 1e-6 and self._narrow is not None:
                _x = x.data if (hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor)) else x
                if isinstance(_x, torch.Tensor) and _x.dtype == torch.bfloat16:
                    orig_shape = _x.shape[:-1]
                    x2d = _x.reshape(-1, _x.shape[-1])
                    M = int(x2d.shape[0])
                    if 1 <= M <= 8:
                        desc, sk, tw, use_pdl, cpath, sym, a_had, suh_ptrs, tot_out, fe_parts, fe_ctrs = cm
                        xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                        y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                        sv, swpc = _select_stage_in_v4(M, len(suh_ptrs))
                        self._narrow.exl3_dense_sass_fused_bf16(
                            xc, y2d, desc, a_had, suh_ptrs,
                            8, tw, use_pdl, -1, cpath, sym,
                            sv, swpc, 3, sk, fe_parts, fe_ctrs,
                        )
                        return y2d.reshape(*orig_shape, tot_out)
            pm = self._pdl_sass_meta
            if pm is None or self._narrow is None or not hasattr(self._narrow, "exl3_dense_sass_splitk_clamped_relu2"):
                return None
            if hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor):
                x = x.data
            if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
                return None
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1])
            M = int(x2d.shape[0])
            if not (pm[8] <= M <= 16):
                return None
            cfg8, cfg16, a_had, c_buf, suh_ptrs, svh_ptrs, out_w, tot_out, _ = pm
            m_pad = 8 if M <= 8 else 16
            desc, sk, wk, c_is_fp32, use_pdl, epi_wpc, cpath, sym = cfg8 if m_pad == 8 else cfg16
            if not c_is_fp32:
                return None
            xc = x2d if x2d.is_contiguous() else x2d.contiguous()
            y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
            sv, swpc = _select_stage_in_v4(M, len(suh_ptrs))
            self._narrow.exl3_dense_sass_splitk_clamped_relu2(
                xc, y2d, desc, a_had, c_buf,
                suh_ptrs, svh_ptrs, out_w,
                m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                float(clamp_scale), True, cpath, sym,
                sv, swpc, 7, 1,
            )
            return y2d.reshape(*orig_shape, tot_out)

        def try_apply_mxfp8(
            self,
            x: torch.Tensor,
            q_out: torch.Tensor,
            sf_out: torch.Tensor,
            y_bf16: torch.Tensor | None = None,
        ) -> bool:
            """Fused Split-K SASS + MXFP8 quantizer (0 bit diffs vs down_proj + quant_bf16_mxfp8_ex)."""
            pm = self._pdl_sass_meta
            if pm is None or self._narrow is None or not hasattr(self._narrow, "exl3_dense_sass_splitk_mxfp8"):
                return False
            if hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor):
                x = x.data
            if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
                return False
            x2d = x.reshape(-1, x.shape[-1])
            M = int(x2d.shape[0])
            if not (pm[8] <= M <= 16):
                return False
            cfg8, cfg16, a_had, c_buf, suh_ptrs, svh_ptrs, out_w, tot_out, _ = pm
            m_pad = 8 if M <= 8 else 16
            desc, sk, wk, c_is_fp32, use_pdl, epi_wpc, cpath, sym = cfg8 if m_pad == 8 else cfg16
            if not c_is_fp32:
                return False
            xc = x2d if x2d.is_contiguous() else x2d.contiguous()
            sv, swpc = _select_stage_in_v4(M, len(suh_ptrs))
            self._narrow.exl3_dense_sass_splitk_mxfp8(
                xc, q_out, sf_out, y_bf16, desc, a_had, c_buf,
                suh_ptrs, svh_ptrs, out_w,
                m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                cpath, sym, sv, swpc, 7, 1,
            )
            return True

    return Exl3NanoLinearMethod()


def build_cpu_uva_embedding_method():
    """Zero-VRAM pinned Host-RAM UVA BF16 embedding method with split-4 concurrent PCIe Gen5 loads."""
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    class CpuUvaEmbeddingMethod(QuantizeMethodBase):
        supports_pre_processed_weights = True

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            vocab_part = sum(output_partition_sizes)
            hidden = int(input_size_per_partition)
            cpu_w = torch.zeros((vocab_part, hidden), dtype=params_dtype, device="cpu")
            layer._uva_cpu_weight = cpu_w
            layer._uva_vocab_part = vocab_part
            layer._uva_hidden = hidden
            layer._uva_dev_ptr = 0

            def _cpu_embed_loader(param, loaded_weight):
                si = layer.shard_indices
                start = si.org_vocab_start_index
                n_org = si.num_org_elements
                sliced = loaded_weight.narrow(0, start, n_org)
                layer._uva_cpu_weight[:n_org].copy_(sliced.to(dtype=params_dtype, device="cpu"))

            dummy = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            set_weight_attrs(dummy, {"weight_loader": _cpu_embed_loader})
            layer.register_parameter("weight", dummy)

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            ext = load_uva_embed_ext()
            layer._uva_ext = ext
            layer._uva_cpu_weight = layer._uva_cpu_weight.contiguous()
            layer._uva_dev_ptr = int(ext.host_register_mapped(layer._uva_cpu_weight))
            layer._uva_use_split4 = False
            if os.environ.get("VLLM_MOET_NANO_FAST_OPS", "0") == "1":
                try:
                    _d = os.environ.get("VLLM_MOET_NANO_1GPU_DIR", "/opt/vllm-moet/nemochonk_sm120")
                    if _d not in sys.path:
                        sys.path.insert(0, _d)
                    from flash_pro6000.sm120_flash_ops import sm120_embed_uva_bf16

                    layer._uva_split4_fn = sm120_embed_uva_bf16
                    layer._uva_use_split4 = True
                except Exception:
                    pass

        def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (*input_.shape, layer._uva_hidden),
                dtype=torch.bfloat16,
                device=input_.device,
            )
            if getattr(layer, "_uva_use_split4", False):
                layer._uva_split4_fn(
                    input_,
                    layer._uva_dev_ptr,
                    layer._uva_vocab_part,
                    layer._uva_hidden,
                    out,
                )
            else:
                layer._uva_ext.embed_tokens_uva_bf16(
                    input_,
                    layer._uva_dev_ptr,
                    layer._uva_vocab_part,
                    layer._uva_hidden,
                    out,
                )
            return out

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
            raise NotImplementedError("CpuUvaEmbeddingMethod is for embed_tokens only, not lm_head")

    return CpuUvaEmbeddingMethod()
