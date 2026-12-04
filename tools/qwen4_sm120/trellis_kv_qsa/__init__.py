# SPDX-License-Identifier: Apache-2.0
"""vLLM-Moet QSA 4-bit trellis-coded KV cache extension (head_dim=256, L=12, K=4, 132 B/vec).

Wraps `trellis_kv_qsa.cu` with cached per-device codebooks, engine decode LUTs,
and CUDA-graph-safe reusable scratch buffers (~64 MiB/device for encoder traceback).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

TRELLIS_HEAD_DIM = 256
TRELLIS_CACHE_BYTES = 132  # 128 symbol bytes + 4-byte side word [prefix, fp16_rms, pad]
TRELLIS_L = 12
_DIR = Path(__file__).resolve().parent

_EXT = None
_DEVICE_STATE: dict[torch.device, dict[str, torch.Tensor]] = {}


def trellis_kv_cache_full_dim(head_size: int = TRELLIS_HEAD_DIM) -> int:
    if head_size != TRELLIS_HEAD_DIM:
        raise NotImplementedError(f"trellis-kv requires head_dim={TRELLIS_HEAD_DIM}, got {head_size}")
    return TRELLIS_CACHE_BYTES


def load_codebook_np(path: str | os.PathLike | None = None) -> np.ndarray:
    if path is None:
        path = os.environ.get("VLLM_QWEN4_TRELLIS_CODEBOOK") or (_DIR / "lloyd_kv12a.f32")
    cb = np.fromfile(str(path), dtype="<f4")
    if cb.size != (1 << TRELLIS_L):
        raise ValueError(f"{path}: expected {1 << TRELLIS_L} fp32 entries, got {cb.size}")
    return np.ascontiguousarray(cb, dtype=np.float32)


def build_engine_table_np(cb: np.ndarray) -> np.ndarray:
    """Permuted fp16 LUT matching trellis_kv.reference.engine_table (nibble-reversed 12-bit state)."""
    e = np.arange(1 << TRELLIS_L, dtype=np.int32)
    rev = ((e & 15) << 8) | (e & 0xF0) | (e >> 8)
    return np.ascontiguousarray(cb[rev].astype(np.float16))


def _load_ext(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT
    import importlib.util

    build_dir = os.environ.get("VLLM_QWEN4_TRELLIS_BUILD_DIR") or str(_DIR / "build")
    prebuilt = os.path.join(build_dir, "vllm_moet_trellis_kv_qsa.so")
    if os.path.isfile(prebuilt) and os.environ.get("VLLM_QWEN4_TRELLIS_REBUILD", "0") != "1":
        spec = importlib.util.spec_from_file_location("vllm_moet_trellis_kv_qsa", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")
    extra_inc = []
    for cand in (
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include",
        "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include",
    ):
        if os.path.isdir(cand):
            extra_inc.append(cand)
    extra_cuda = ["-O3", "-lineinfo", "-DKTC_MINB12=5"]
    _EXT = load(
        name="vllm_moet_trellis_kv_qsa",
        sources=[str(_DIR / "trellis_kv_qsa.cu")],
        build_directory=build_dir,
        extra_include_paths=extra_inc,
        extra_cuda_cflags=extra_cuda,
        verbose=verbose,
    )
    return _EXT


def _device_state(device: torch.device) -> dict[str, torch.Tensor]:
    st = _DEVICE_STATE.get(device)
    if st is not None:
        return st
    cb_np = load_codebook_np()
    tbl_np = build_engine_table_np(cb_np)
    # Split-K scratch for decode/verify up to 256 rows x 16 heads x 8 splits = ~8 MiB
    # (k_store_fused_smem uses 36 KB on-chip SMEM only -> 0 global traceback scratch!)
    max_split_rows = int(os.environ.get("VLLM_QWEN4_TRELLIS_SPLIT_ROWS", "256"))
    max_splits = 8
    max_heads = 16
    empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
    empty_i16 = torch.empty((0,), dtype=torch.int16, device=device)
    st = {
        "cb": torch.from_numpy(cb_np).to(device=device, dtype=torch.float32).contiguous(),
        "table": torch.from_numpy(tbl_np).to(device=device, dtype=torch.float16).contiguous(),
        "tb": empty_i32,
        "best": empty_i32,
        "scale": empty_i16,
        "partial_o": torch.empty((max_splits, max_split_rows, max_heads, TRELLIS_HEAD_DIM),
                                 dtype=torch.float32, device=device),
        "partial_lse": torch.empty((max_splits, max_split_rows, max_heads),
                                   dtype=torch.float32, device=device),
    }
    _DEVICE_STATE[device] = st
    return st


def qsa_store_trellis_cache(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
    *,
    do_rotate: bool = True,
) -> None:
    """Encode post-RoPE K or V rows [T, H_kv, 256] into paged trellis-kv cache [B, page, H_kv, 132]."""
    if slot_mapping.numel() == 0:
        return
    ext = _load_ext()
    st = _device_state(cache.device)
    ext.store_trellis_cache(
        cache, slot_mapping, rows, st["cb"], st["tb"], st["best"], st["scale"], do_rotate
    )


def qsa_store_trellis_kv_cache(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    *,
    do_rotate: bool = True,
) -> None:
    """Single-launch fused SMEM K+V trellis-kv encode into paged caches."""
    if slot_mapping.numel() == 0:
        return
    ext = _load_ext()
    st = _device_state(k_cache.device)
    ext.store_trellis_kv_cache(k_cache, v_cache, slot_mapping, k_rows, v_rows, st["cb"], do_rotate)


def qsa_trellis_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_ids: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    is_prefill: bool,
    out: torch.Tensor,
    output_gate: torch.Tensor,
    *,
    sm_scale: float | None = None,
    num_splits: int | None = None,
) -> None:
    """Run QSA sparse paged attention over trellis-kv with fused FWHT-256 + sigmoid output gate."""
    num_rows = q.shape[0]
    if num_rows == 0:
        return
    ext = _load_ext()
    st = _device_state(q.device)
    scale = float(q.shape[-1] ** -0.5) if sm_scale is None else float(sm_scale)

    if num_splits is None:
        if is_prefill or num_rows > 64:
            splits = 1
        elif num_rows <= 8:
            splits = 8
        elif num_rows <= 24:
            splits = 4
        else:
            splits = 2
    else:
        splits = max(1, int(num_splits))

    if splits > 1 and (
        num_rows > st["partial_o"].shape[1]
        or q.shape[1] > st["partial_o"].shape[2]
        or splits > st["partial_o"].shape[0]
    ):
        partial_o = torch.empty((splits, num_rows, q.shape[1], TRELLIS_HEAD_DIM),
                                dtype=torch.float32, device=q.device)
        partial_lse = torch.empty((splits, num_rows, q.shape[1]),
                                  dtype=torch.float32, device=q.device)
    else:
        partial_o = st["partial_o"]
        partial_lse = st["partial_lse"]

    if output_gate.ndim != 3:
        output_gate = output_gate.reshape_as(q)
    if out.ndim != 3:
        out = out.view_as(q)
    ext.qsa_trellis_attention(
        q, k_cache, v_cache, block_ids, block_table, token_to_req, positions,
        st["table"], output_gate, out, partial_o, partial_lse,
        int(compress_ratio), scale, splits,
    )


def decode_trellis_rows(cache_rows: torch.Tensor, *, do_unrotate: bool = True) -> torch.Tensor:
    ext = _load_ext()
    st = _device_state(cache_rows.device)
    return ext.decode_trellis_rows(cache_rows.contiguous(), st["table"], do_unrotate)


__all__ = [
    "TRELLIS_CACHE_BYTES",
    "TRELLIS_HEAD_DIM",
    "TRELLIS_L",
    "build_engine_table_np",
    "decode_trellis_rows",
    "load_codebook_np",
    "qsa_store_trellis_cache",
    "qsa_store_trellis_kv_cache",
    "qsa_trellis_paged_attention",
    "trellis_kv_cache_full_dim",
]
