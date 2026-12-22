# SPDX-License-Identifier: Apache-2.0
"""EXL3 7/6-bpw SM120 dense Linear + LMHead + Vision + UVA CPU Embedding methods for NemoChonk-Flash-422B.

Upgraded R10 Direct SM120 SASS + Hardware PDL Dispatch (TP=1, TP=2, TP=4):
  1. Narrow-N K=7 (N <= 5120, M=1..16, INCLUDING side-stream routed_expert_{down,up}_proj via disjoint workspace):
     Zero-atomic cubit SM120 direct SASS L2::evict_first Split-K + fused epilogue_reduce + Hardware PDL (~1,780 GB/s).
  2. Wide-N K=7 (N >= 5632, M=1..16):
     cubit SM120 dense_k7_v2 (pipelined LDS+tree FADD epilogue, HMMA Y=1, .regcount 48, reuse-inject, WK=10/16) + PDL.
  3. Direct SASS K=6 (lm_head [5632 -> 65536/131072/262144] & MTP K=6 linears, M=1..16):
     3-funnel cubit SM120 dense_k6 + Hardware PDL (1,782-1,800 GB/s on lm_head).
  4. Fallback: SM120 8-warp/4w2t HMMA CUDA kernel (M <= 32/64) and pure-BF16 reconstruct + cuBLAS for prefill (M > 16).
  5. Zero-VRAM pinned Host-RAM UVA tok_embeddings via split-4 concurrent PCIe Gen5 loads.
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

from .exl3_flash_ckpt import Exl3FlashCheckpoint, Exl3LinearPayload

_EXL3_EXT = None
_SM120_EXT = None
_NARROW_EXT = None
_UVA_EXT = None
_DENSE_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_PDL_SASS_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_CKPT_CACHE: dict[str, Exl3FlashCheckpoint] = {}
_VLLM_TO_CKPT_CACHE: dict[str, dict[str, str]] = {}
_SHARED_RUNNERS: dict[tuple[int, str], Any] = {}

_SM120_DENSE = os.environ.get("VLLM_MOET_FLASH_SM120_DENSE", "1") != "0"
_SM120_DENSE_MAX_M = int(os.environ.get("VLLM_MOET_FLASH_SM120_DENSE_MAX_M", "32"))
_SM120_SASS_K7 = os.environ.get("VLLM_MOET_FLASH_SASS_K7", "1") != "0"
_SM120_SASS_K6 = os.environ.get("VLLM_MOET_FLASH_SASS_K6", "1") != "0"
_SM120_SASS_SPLITK = os.environ.get("VLLM_MOET_FLASH_SASS_SPLITK", "1") != "0"
_SM120_SASS_PDL = os.environ.get("VLLM_MOET_FLASH_SASS_PDL", "1") != "0"
_SM120_SASS_FUSED = os.environ.get("VLLM_MOET_FLASH_SASS_FUSED", "1") != "0"
_SM120_SASS_FUSED_ALL = os.environ.get("VLLM_MOET_FLASH_SASS_FUSED_ALL", "1") != "0"
_SM120_SASS_DOWNPROJ_MXFP8 = os.environ.get("VLLM_MOET_FLASH_DOWNPROJ_MXFP8", "0") == "1"
_SUPPORTED_SASS_K7 = (640, 1280, 1536, 1792, 2048, 2560, 3584, 4096, 5632, 7168, 8192)


def _select_stage_in_v4(m_actual: int, num_shards: int) -> tuple[int, int]:
    """W19b GPU-5 certified stage_in (variant, wpc) policy (0-spill, 0-carveout).
    - M >= 8 or multi-shard (>=3, e.g. 40x gdp_wqkv_gate & dsa_wqkv) at M >= 4: (v1, wpc=4)
    - Single-shard M <= 4 (down_proj, sh_w1, idx_wqb, o_proj, sh_w2, up_proj): (v1, wpc=1)
    """
    if m_actual >= 8 or (num_shards >= 3 and m_actual >= 4):
        return (1, 4)
    return (1, 1)
_SUPPORTED_SASS_K6 = (1536, 1792, 2048, 5632, 7168, 8192)


def _default_fused_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_FLASH_FUSED_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass_fused"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass_fused"


def _default_k6_splitk_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_FLASH_K6_SPLITK_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass_k6_splitk"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass_k6_splitk"


def _default_sass_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_FLASH_SASS_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass"


def _default_splitk_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_FLASH_SPLITK_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass_splitk"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/sass_splitk"


_FE_SK_WS: dict[tuple[torch.device, bool], tuple[torch.Tensor, torch.Tensor]] = {}


def get_fused_sk_workspace(
    device: torch.device, is_side: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static L2-hot FP32 partials + self-resetting uint32 counters for W10 Fused-Epilogue SK>1."""
    key = (device, bool(is_side))
    ws = _FE_SK_WS.get(key)
    if ws is None:
        partials = torch.empty((4 * 16 * 8192,), dtype=torch.float32, device=device)
        counters = torch.zeros((256,), dtype=torch.uint32, device=device)
        ws = (partials, counters)
        _FE_SK_WS[key] = ws
    return ws


def get_pdl_sass_workspace(
    device: torch.device, is_side: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Disjoint main-stream vs moe_side_stream static workspaces (CUDA-graph safe!).

    Returns (a_had_fp16, c_buf_fp16, c_buf_fp32):
      - a_had_fp16: pre-zeroed [4 * 16 * 8192] fp16 (1 MiB)
      - c_buf_fp16: [16 * 262144] fp16 (8 MiB main, supports TP=1 lm_head!) or [16 * 8192] (side)
      - c_buf_fp32: [11 * 16 * 5120] fp32 (3.6 MiB) for zero-atomic Split-K FP32 partials!
    """
    key = (device, bool(is_side))
    ws = _PDL_SASS_WS.get(key)
    if ws is None:
        a_had = torch.zeros((4 * 16 * 8192,), dtype=torch.float16, device=device)
        c_f16 = torch.empty((16 * (8192 if is_side else 262144),), dtype=torch.float16, device=device)
        c_f32 = torch.empty((11 * 16 * 5120,), dtype=torch.float32, device=device)
        ws = (a_had, c_f16, c_f32)
        _PDL_SASS_WS[key] = ws
    return ws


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
    so_path = os.environ.get(
        "VLLM_MOET_FLASH_EXL3_SO",
        os.environ.get(
            "VLLM_MOET_QWEN4_EXL3_SO",
            "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build/vllm_moet_qwen4_exl3_sm120.so",
        ),
    )
    assert os.path.isfile(so_path), f"Missing SM120 EXL3 dense .so: {so_path}"
    spec = importlib.util.spec_from_file_location("vllm_moet_qwen4_exl3_sm120", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SM120_EXT = mod
    return _SM120_EXT


def load_narrow_sass_ext():
    global _NARROW_EXT
    if _NARROW_EXT is not None:
        return _NARROW_EXT
    build_dir = os.environ.get(
        "VLLM_MOET_FLASH_BUILD_DIR",
        "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build",
    )
    prebuilt = os.path.join(build_dir, "vllm_moet_flash_exl3_narrow.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_flash_exl3_narrow", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NARROW_EXT = mod
        return _NARROW_EXT
    from torch.utils.cpp_extension import load
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exl3_narrow_ext.cu")
    _NARROW_EXT = load(
        name="vllm_moet_flash_exl3_narrow",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
        extra_ldflags=["-ldl"],
        verbose=False,
    )
    return _NARROW_EXT


def load_uva_embed_ext():
    global _UVA_EXT
    if _UVA_EXT is not None:
        return _UVA_EXT
    build_dir = os.environ.get(
        "VLLM_MOET_FLASH_BUILD_DIR",
        "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build",
    )
    prebuilt = os.path.join(build_dir, "vllm_moet_flash_uva_embed.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_flash_uva_embed", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _UVA_EXT = mod
        return _UVA_EXT
    from torch.utils.cpp_extension import load
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flash_uva_embed.cu")
    _UVA_EXT = load(
        name="vllm_moet_flash_uva_embed",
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


def get_flash_exl3_ckpt() -> Exl3FlashCheckpoint | None:
    d = os.environ.get("VLLM_MOET_FLASH_EXL3_CKPT", "").strip()
    if not d:
        return None
    if d not in _CKPT_CACHE:
        _CKPT_CACHE[d] = Exl3FlashCheckpoint(d)
    return _CKPT_CACHE[d]


def _get_vllm_to_ckpt_map(ckpt: Exl3FlashCheckpoint) -> dict[str, str]:
    if ckpt.dir in _VLLM_TO_CKPT_CACHE:
        return _VLLM_TO_CKPT_CACHE[ckpt.dir]
    from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
    from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name
    from vllm.models.mistral.mistral_large5.nvidia.mtp import map_ml5_mtp_weight_name

    params_path = None
    for cand in (
        os.environ.get("VLLM_MOET_FLASH_MODEL_DIR", ""),
        "/model",
        ckpt.dir,
    ):
        if cand and os.path.isfile(os.path.join(cand, "params.json")):
            params_path = os.path.join(cand, "params.json")
            break
    assert params_path is not None, "Could not locate params.json for NemoChonk-Flash EXL3 key mapping"
    params = json.loads(open(params_path, encoding="utf-8").read())
    sb = blocks_of_sublayers(params["hybrid_layer_pattern"])
    n_blocks = max(sb) + 1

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


def resolve_flash_exl3_shards(prefix: str, ckpt: Exl3FlashCheckpoint) -> list[str] | None:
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


def _select_splitk_policy(in_f: int, tot_out: int, m_pad: int) -> tuple[int, int, int] | None:
    """Return GPU-5 certified (sk, wk, pdl_ver) for narrow-N K=7 shapes, or None."""
    if tot_out > 5120 or tot_out < 512:
        return None
    if in_f == 5632:
        if tot_out <= 1536:  # idx_wqb (1024), down_proj (1536)
            return (11, 8, 2 if m_pad == 8 else 1)
        if tot_out <= 2048:  # sh_w1 (1792)
            return (11, 8, 1)
        if tot_out <= 2560:  # dsa_wqkv (2560)
            return (11, 4, 2 if m_pad == 8 else 1)
        if tot_out <= 3584:  # tp2_w1 (3584)
            return (11, 4, 1) if m_pad == 8 else (8, 4, 1)
        return (4, 8, 1)  # tp1_wqkv (5120)
    if in_f == 1536:
        if tot_out <= 1536:  # up_proj TP4 (1408)
            return (8, 4, 2)
        if tot_out <= 3072:  # up_proj TP2 (2816)
            return (4, 8, 2) if m_pad == 8 else (6, 4, 2)
    return None


def _select_k6_splitk_policy(in_f: int, tot_out: int, m_pad: int) -> tuple[int, int, int] | None:
    """Return W10 GPU-4 certified (sk, wk, pdl_ver) for narrow-N K=6 MTP shapes, or None."""
    if tot_out > 5120 or tot_out < 512:
        return None
    if in_f == 5632:
        if tot_out <= 1536:
            return (11, 8, 2 if m_pad == 8 else 1)
        if tot_out <= 2048:
            return (11, 8, 1)
        if tot_out <= 2560:
            return (11, 4, 2 if m_pad == 8 else 1)
        if tot_out <= 3584:
            return (8, 4, 1)
        return (4, 8, 1)
    if in_f == 1536:
        if tot_out <= 1536:
            return (4, 8, 2) if m_pad == 8 else (8, 4, 2)
        if tot_out <= 3072:
            return (4, 8, 2) if m_pad == 8 else (6, 4, 2)
    return None


def _select_fused_epilogue_policy(
    bits: int, in_f: int, tot_out: int, m_pad: int, fused_all: bool, *, is_170sm: bool = False
) -> tuple[int, int, int, int, str] | None:
    """Return W19 GPU-5 certified (sk, wk, ring, wn, prefix) for Fused-Epilogue COLS=128 SASS, or None.

    W19 M1+M2 co-resident `.regcount 48` (`fe2r48`) & `K=640 M=16 sk2_wk5` winners (`results_m1_m2_final.json`):
      - K=640  m8:  fe2r48 sk1 wk4 r2 (-17.47 us DS || MoE, +0.07 us MoE, 16/16 wins, zero atomics!)
      - K=640  m16: fe2    sk2 wk5 r2 (-186.33 us DS || MoE, -0.51 us ST, 16/16 wins!)
      - K=1536 m8:  fe2r48 sk4 wk4 r2 (-13.19 us DS || MoE, 16/16 wins)
      - K=1536 m16: fe2r48 sk4 wk6 r2 (-0.50 us ST, -0.93 us med DS); on 170-SM RTX 5090 fe2 sk4 wk4 avoids 176=170+6 wave cliff (-18.0%)
      - K=1792 m8:  fe2r48 sk4 wk4 r2 (-12.73 us DS || MoE, -0.24 us ST, 16/16 wins)
      - K=1792 m16: fe2r48 sk4 wk4 r2 (-1.09 us med ST, tie DS)
      - K=2048 m8:  fe2r48 sk4 wk4 r2 (-11.42 us DS || MoE, 16/16 wins)
      - K=2048 m16: fe2r48 sk4 wk4 r2 (-0.27 us ST, -0.80 us med DS)
    """
    if bits == 6 and in_f == 5632 and tot_out >= 65536:
        if is_170sm and tot_out == 131072:
            # TP=2 (N=131072, 1024 CTAs) on 170-SM RTX 5090: wk=8 (6.02 waves) beats wk=4 (3.01 waves) by -5.1..-10.8 us!
            return (1, 8, 3, 4, "fe2")
        if m_pad == 8:
            # On 170-SM RTX 5090 TP=4 (N=65536): wk=4 fits 2 CTAs/SM -> avoids 512=3*170+2 cliff (-10.2% at M=8 vs ol1/wk8!)
            wk = 4 if (tot_out >= 262144 or is_170sm) else 8
        else:
            wk = 4
        return (1, wk, 3, 4, "fe2")
    if bits == 7 and in_f == 5632 and tot_out in (7168, 7680, 8192):
        # Certified r11/r12 live trace winner: SK=4 WK=4 R=2 (26.50 us/call vs SK=1 39.20 us/call -> -508 us/step!)
        return (4, 4, 2, 4, "fe2")
    if is_170sm and bits == 7 and in_f == 5632 and tot_out in (11264, 15360):
        # TP=2 on 170-SM RTX 5090: GDP wqkv_gate (15360, 40x: 120 CTAs, frees 50 SMs) & Dense FFN w1 (11264, 3x: avoids 352 cliff)
        return (1, 8, 3, 4, "fe2")
    if bits == 7 and in_f == 7168 and tot_out == 5632:
        return (4, 8 if m_pad == 8 else 4, 2, 4, "fe2")
    if fused_all and bits == 7 and tot_out == 5632:
        if in_f == 640:
            # On 170-SM RTX 5090: fe2_sk4_wk5 (20 warps, 1 CTA/SM) spills 176=170+6 -> fe2_sk1_wk8 wins -10.6%..-12.3%!
            if is_170sm:
                return (1, 8, 2, 4, "fe2") if m_pad == 8 else (2, 5, 2, 4, "fe2")
            # Live 4x PRO 6000 certified: M=8 keeps sk4_wk5 (-28 us vs fe2r48 sk1); M=16 W19 sk2_wk5 (-406 us/step!)
            return (4, 5, 2, 4, "fe2") if m_pad == 8 else (2, 5, 2, 4, "fe2")
        if in_f == 1536:
            if is_170sm:
                return (4, 4, 2, 4, "fe2r48") if m_pad == 8 else (4, 4, 2, 4, "fe2")
            return (4, 4, 2, 4, "fe2r48") if m_pad == 8 else (4, 6, 2, 4, "fe2r48")
        if in_f == 1792:
            # Live 4x PRO 6000 certified: M=16 keeps fe2 sk4_wk4 (-218 us/step vs fe2r48!)
            return (4, 4, 2, 4, "fe2")
        if in_f == 2048:
            # Live 4x PRO 6000 certified: M=8 W19 fe2r48 (-55 us/step!); M=16 fe2
            return (4, 4, 2, 4, "fe2r48") if m_pad == 8 else (4, 4, 2, 4, "fe2")
        if in_f == 3584:
            return (4, 4, 2, 4, "fe2")
    return None


def _build_1launch_descs(
    runners: list[Any],
    bits: int,
    dev: torch.device,
) -> torch.Tensor:
    """Build static OneLaunchCtaDesc[tot_out/128] for W14b 1-Launch EXL3 Direct SASS (0 stage_in, 0 epilogue)."""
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
    """Build static DenseCtaDesc[(tot_out/128) * SK] for W10 Fused-Epilogue COLS=128 SASS."""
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
    """Build static DenseCtaDesc[(tot_out/32) * SK] for zero-atomic Split-K (or SK=1)."""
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


@dataclass
class _Exl3ShardRunner:
    payload: Exl3LinearPayload
    bc: object

    def forward_bf16(self, x_bf: torch.Tensor, ext) -> torch.Tensor:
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


def build_exl3_flash_linear_method(ckpt: Exl3FlashCheckpoint, prefix: str, shard_keys: list[str]):
    from vllm.model_executor.layers.linear import LinearMethodBase, RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.utils import set_weight_attrs

    class Exl3FlashLinearMethod(LinearMethodBase):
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
            self._pdl_sass_meta = None  # unified W2/W10 Split-K PDL / W3 K=7 v2 / K=6 PDL
            self._fused_sass_meta = None  # W10 Fused-Epilogue COLS=128 (0 epilogue_reduce launch!)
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
                    self._is_side_stream_proj = is_side_stream_proj
                    self._ws = None  # Lazy-allocated only if M=17..32 CUDA fallback executes (-80 MiB/card VRAM!)
                    b_ptrs = [r.payload.trellis.data_ptr() for r in self._runners]
                    suh_ptrs = [r.payload.suh.data_ptr() for r in self._runners]
                    svh_ptrs = [r.payload.svh.data_ptr() for r in self._runners]
                    out_w = [r.payload.out_features for r in self._runners]
                    tot_out = sum(out_w)
                    max_m = 64 if tot_out >= 65536 else _SM120_DENSE_MAX_M
                    self._fast_meta = (b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, max_m)

                    in_f = r0.payload.in_features
                    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    narrow = load_narrow_sass_ext()
                    self._narrow = narrow
                    a_had, c_f16, c_f32 = get_pdl_sass_workspace(dev, is_side=is_side_stream_proj)

                    # Path 0: W10 Fused-Epilogue Direct SM120 SASS COLS=128 (0 epilogue_reduce launch!)
                    # + W14b 1-LAUNCH K=6 lm_head (M<=8 on 188 SM; M<=2 on 170 SM where fe2_wk4_r3 wins M>=3!)
                    sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
                    is_170sm = sms < 176
                    if _SM120_SASS_FUSED and K0 in (6, 7) and hasattr(narrow, "exl3_dense_sass_fused_bf16"):
                        f8 = _select_fused_epilogue_policy(K0, in_f, tot_out, 8, _SM120_SASS_FUSED_ALL, is_170sm=is_170sm)
                        f16 = _select_fused_epilogue_policy(K0, in_f, tot_out, 16, _SM120_SASS_FUSED_ALL, is_170sm=is_170sm)
                        if f8 is not None and f16 is not None:
                            fdir = Path(_default_fused_cubin_dir())
                            fe_parts, fe_ctrs = get_fused_sk_workspace(dev, is_side=is_side_stream_proj)
                            cfgs = {}
                            ok_fe = True
                            for m_pad, (sk, wk, ring, wn, pfx) in ((8, f8), (16, f16)):
                                ol_cfg = None
                                if (
                                    m_pad == 8
                                    and K0 == 6
                                    and in_f == 5632
                                    and tot_out >= 65536
                                    and hasattr(narrow, "exl3_dense_sass_1launch_bf16")
                                ):
                                    ol_sym = "ol1_k6_m8_k5632_wk8_bb4_r3_pdl1"
                                    ol_path = fdir / f"{ol_sym}.cubin"
                                    if ol_path.is_file() and narrow.exl3_splitk_preload(int(dev_idx), str(ol_path), ol_sym) == 0:
                                        ol_desc = _build_1launch_descs(self._runners, K0, dev)
                                        ol_cfg = ("1launch", ol_desc, 32, _SM120_SASS_PDL, str(ol_path), ol_sym)
                                        if not is_170sm:
                                            cfgs[8] = ol_cfg
                                            continue
                                sym = f"{pfx}_k{K0}_m{m_pad}_k{in_f}_sk{sk}_wk{wk}_r{ring}_pdl1"
                                cpath = fdir / f"{sym}.cubin"
                                if not cpath.is_file() and pfx != "fe2":
                                    # Graceful fallback to baseline fe2 cubin if fe2r48 cubin not yet copied
                                    fb_sk, fb_wk = (4, 5) if (in_f == 640 and m_pad == 8) else (4, 4)
                                    fb_sym = f"fe2_k{K0}_m{m_pad}_k{in_f}_sk{fb_sk}_wk{fb_wk}_r{ring}_pdl1"
                                    fb_path = fdir / f"{fb_sym}.cubin"
                                    if fb_path.is_file():
                                        sk, wk, sym, cpath = fb_sk, fb_wk, fb_sym, fb_path
                                if not cpath.is_file() and in_f == 640 and m_pad == 16:
                                    fb_sym = f"fe2_k{K0}_m16_k640_sk1_wk8_r2_pdl1"
                                    fb_path = fdir / f"{fb_sym}.cubin"
                                    if fb_path.is_file():
                                        sk, wk, sym, cpath = 1, 8, fb_sym, fb_path
                                if not cpath.is_file() or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                    if ol_cfg is not None:
                                        cfgs[8] = ol_cfg
                                        continue
                                    ok_fe = False
                                    break
                                desc = _build_fused_descs(self._runners, a_had.data_ptr(), in_f, m_pad, sk, K0, dev)
                                fe_cfg = ("fe2", desc, sk, wn * wk, _SM120_SASS_PDL, str(cpath), sym)
                                if ol_cfg is not None:
                                    # 170-SM split: M<=2 uses 1launch ol1 (195.3 us), M=3..8 uses 2-CTA/SM fe2_wk4_r3 (185.8-198.5 us!)
                                    cfgs[8] = ("1launch_or_fe2", ol_cfg, fe_cfg)
                                else:
                                    cfgs[m_pad] = fe_cfg
                            if ok_fe:
                                self._fused_sass_meta = (
                                    cfgs[8], cfgs[16], a_had, suh_ptrs, tot_out, fe_parts, fe_ctrs
                                )
                                return

                    # Path 1A: Narrow-N K=7 Zero-Atomic Split-K PDL (including side-stream!)
                    if _SM120_SASS_SPLITK and K0 == 7:
                        p8 = _select_splitk_policy(in_f, tot_out, 8)
                        p16 = _select_splitk_policy(in_f, tot_out, 16)
                        if p8 is not None and p16 is not None:
                            sk_dir = Path(_default_splitk_cubin_dir())
                            cfgs = {}
                            ok_sk = True
                            for m_pad, (sk, wk, pdl_v) in ((8, p8), (16, p16)):
                                base = f"exl3_dense_k7_sk{sk}_wk{wk}_m{m_pad}_k{in_f}"
                                sym = f"{base}_pdl{pdl_v}"
                                cpath = sk_dir / f"{sym}.cubin"
                                if not cpath.is_file():
                                    ok_sk = False
                                    break
                                if narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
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

                    # Path 1B: W10 Narrow-N K=6 Zero-Atomic Split-K PDL (eliminates ALL 12 MTP CUDA fallbacks!)
                    if _SM120_SASS_SPLITK and K0 == 6:
                        p8 = _select_k6_splitk_policy(in_f, tot_out, 8)
                        p16 = _select_k6_splitk_policy(in_f, tot_out, 16)
                        if p8 is not None and p16 is not None:
                            sk_dir = Path(_default_k6_splitk_cubin_dir())
                            cfgs = {}
                            ok_sk = True
                            for m_pad, (sk, wk, pdl_v) in ((8, p8), (16, p16)):
                                base = f"exl3_dense_k6_sk{sk}_wk{wk}_m{m_pad}_k{in_f}"
                                sym = f"{base}_pdl{pdl_v}"
                                cpath = sk_dir / f"{sym}.cubin"
                                if not cpath.is_file():
                                    ok_sk = False
                                    break
                                if narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                    ok_sk = False
                                    break
                                desc = _build_splitk_descs(
                                    self._runners, a_had.data_ptr(), c_f32.data_ptr(),
                                    in_f, tot_out, m_pad, sk, 6, 4, dev,
                                )
                                cfgs[m_pad] = (desc, sk, wk, True, _SM120_SASS_PDL, 1, str(cpath), sym)
                            if ok_sk:
                                self._pdl_sass_meta = (
                                    cfgs[8], cfgs[16], a_had, c_f32, suh_ptrs, svh_ptrs, out_w, tot_out, 1
                                )
                                return

                    # Path 2: Wide-N K=7 v2 PDL (N >= 5632, M=1..16)
                    if _SM120_SASS_K7 and K0 == 7 and in_f in _SUPPORTED_SASS_K7 and 5632 <= tot_out <= 32768:
                        sdir = Path(_default_sass_cubin_dir()) / "k7_v2_pdl"
                        wk = 10 if in_f == 640 else 16
                        cfgs = {}
                        ok_k7 = True
                        for m_pad in (8, 16):
                            sym = f"exl3_dense_k7_m{m_pad}_k{in_f}"
                            cpath = sdir / f"dense_k7_m{m_pad}_k{in_f}.cubin"
                            if not cpath.is_file() or narrow.exl3_splitk_preload(int(dev_idx), str(cpath), sym) != 0:
                                ok_k7 = False
                                break
                            desc = _build_splitk_descs(
                                self._runners, a_had.data_ptr(), c_f16.data_ptr(),
                                in_f, tot_out, m_pad, 1, 7, 2, dev,
                            )
                            cfgs[m_pad] = (desc, 1, wk, False, _SM120_SASS_PDL, 4, str(cpath), sym)
                        if ok_k7:
                            self._pdl_sass_meta = (
                                cfgs[8], cfgs[16], a_had, c_f16, suh_ptrs, svh_ptrs, out_w, tot_out, 1
                            )
                            return

                    # Path 3: Direct SASS K=6 PDL (target lm_head + MTP K=6 linears, M=1..16)
                    if _SM120_SASS_K6 and K0 == 6 and in_f in _SUPPORTED_SASS_K6 and tot_out >= 5632:
                        sdir = Path(_default_sass_cubin_dir()) / "k6_pdl"
                        cfgs = {}
                        ok_k6 = True
                        for m_pad in (8, 16):
                            sym = f"exl3_dense_k6_m{m_pad}_k{in_f}"
                            # Optimal WK for K=6 lm_head (GPU 6 certified): WK=8 for TP4 M=1..4/16 & TP2 M=1, else WK=16
                            use_wk8 = (in_f == 5632 and tot_out == 65536)
                            wk = 8 if use_wk8 else 16
                            cpath = sdir / (f"dense_k6_m{m_pad}_k{in_f}_wk8.cubin" if use_wk8 else f"dense_k6_m{m_pad}_k{in_f}.cubin")
                            if not cpath.is_file():
                                wk = 16
                                cpath = sdir / f"dense_k6_m{m_pad}_k{in_f}.cubin"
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
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                m_pad = 8 if M <= 8 else 16
                cfg = cfg8 if m_pad == 8 else cfg16
                if cfg[0] == "1launch_or_fe2":
                    ol_max_m = 1 if (tot_out == 131072) else 2
                    cfg = cfg[1] if M <= ol_max_m else cfg[2]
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
                if hasattr(self._narrow, "exl3_epilogue_bench"):
                    self._narrow.exl3_dense_sass_k7_splitk_bf16(
                        xc, y2d, desc, a_had, c_buf,
                        suh_ptrs, svh_ptrs, out_w,
                        m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                        cpath, sym, swpc, 7, 32, sv, 1,
                    )
                else:
                    self._narrow.exl3_dense_sass_k7_splitk_bf16(
                        xc, y2d, desc, a_had, c_buf,
                        suh_ptrs, svh_ptrs, out_w,
                        m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                        cpath, sym, swpc, 7, 32, sv,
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
                if self._ws is None:
                    self._ws = get_dense_workspace(xc.device, is_side=getattr(self, "_is_side_stream_proj", False))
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
            """W10 Mission 3B: fused Split-K SASS + ClampedReLU2 (0-ULP bit-exact, 0 activation launch)."""
            pm = self._pdl_sass_meta
            if pm is None or not hasattr(self._narrow, "exl3_dense_sass_splitk_clamped_relu2"):
                return None
            if hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor):
                x = x.data
            if x.dtype != torch.bfloat16:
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
            if hasattr(self._narrow, "exl3_epilogue_bench"):
                self._narrow.exl3_dense_sass_splitk_clamped_relu2(
                    xc, y2d, desc, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w,
                    m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                    float(clamp_scale), True, cpath, sym,
                    sv, swpc, 7, 1,
                )
            else:
                self._narrow.exl3_dense_sass_splitk_clamped_relu2(
                    xc, y2d, desc, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w,
                    m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                    float(clamp_scale), True, cpath, sym,
                    sv, swpc, 7,
                )
            return y2d.reshape(*orig_shape, tot_out)

        def try_apply_mxfp8(
            self,
            x: torch.Tensor,
            q_out: torch.Tensor,
            sf_out: torch.Tensor,
            y_bf16: torch.Tensor | None = None,
        ) -> bool:
            """W19b Mission 4: fused Split-K SASS + MXFP8 quantizer (0 BIT DIFFS vs down_proj + quant_bf16_mxfp8_ex).
            Writes pre-quantized `(q_out, sf_out)` directly into `moe_w4a8` static workspace with 0-carveout & PDL.
            """
            pm = self._pdl_sass_meta
            if pm is None or not hasattr(self._narrow, "exl3_dense_sass_splitk_mxfp8"):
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
            if hasattr(self._narrow, "exl3_epilogue_bench"):
                self._narrow.exl3_dense_sass_splitk_mxfp8(
                    xc, q_out, sf_out, y_bf16, desc, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w,
                    m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                    cpath, sym, sv, swpc, 7, 1,
                )
            else:
                self._narrow.exl3_dense_sass_splitk_mxfp8(
                    xc, q_out, sf_out, y_bf16, desc, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w,
                    m_pad, sk, wk, c_is_fp32, use_pdl, -1, epi_wpc,
                    cpath, sym, sv, swpc, 7,
                )
            return True

    return Exl3FlashLinearMethod()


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
            if os.environ.get("VLLM_MOET_FLASH_FAST_OPS", "1") != "0":
                try:
                    from .sm120_flash_ops import sm120_embed_uva_bf16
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
