#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2/3 (M1/M2) Tiered PRMT-LUT Q3_MX/Q2_MX MoE Runtime Adapter for vLLM Kimi-K3.1-Pro on B300.

Wires `TieredPersistentExperts` (`libq3mx_persistent_moe.so`, proven on B300 GPU 3 with
15.90 dB Q3_MX / 9.31 dB Q2_MX, 6.97 TB/s PRMT unpack, rel_l2 <= 0.0017 across T=1,8,24)
into ALL THREE vLLM Kimi-K3.1-Pro MoE execution paths:
  1. Specialized Decode (`B <= 64`, `TieredPersistentExpertsAdapter` inside `PreparedMoE`
     paired with `MoeTail(mode="front")` so `SharedFront`, `Lamport`, `AttnRes`,
     `OprojMailbox`, and FULL CUDA Graphs remain 100% active!).
  2. Wide Decode (`65 <= B <= 320`, `WideMoE` chunked 64-token execution).
  3. Eager Prefill (`T > 64`, `TrtLlmMxfp4Experts` chunked 64-token execution with exact
     weighted top-16 reduction, zero 1.83 GiB per-layer dequant spike).

Activated when `VLLM_K31_Q3MX_DIR` points to a quantized checkpoint directory containing
`layer_{layer_idx:02d}_rank{tp_rank}.q3mx.safetensors` produced by
`quantize_k31_tiered_checkpoint.py --plan m1|m2|m3 --multi-gpu`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Optional

import torch

from persistent_experts_hook import (
    TieredPersistentExperts,
    allocate_prefill_scratch,
    allocate_tiered_scratch,
    prefill_scratch_bytes,
)

DEFAULT_Q3MX_SO_PATHS = (
    Path("/opt/vllm-moet/k31_sm103_q3mx/libq3mx_persistent_moe.so"),
    Path(__file__).resolve().parent / "libq3mx_persistent_moe.so",
    Path("/tmp/q3mx-bench/libq3mx_persistent_moe.so"),
)

PREFILL_MAX_CHUNK = 8192
_PREFILL_CAP_BUCKETS = (512, 2048, 8192)

_SCRATCH_BY_DEVICE: dict[torch.device, dict[str, torch.Tensor]] = {}
_EXPANDED_SCRATCH_BY_DEVICE: dict[torch.device, torch.Tensor] = {}
_PREFILL_SCRATCH_BY_DEVICE: dict[torch.device, dict[str, torch.Tensor]] = {}
_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


def q3mx_prefill_fast_enabled() -> bool:
    raw = os.environ.get("VLLM_K31_Q3MX_PREFILL_FAST", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def q3mx_prefill_min_tokens() -> int:
    raw = os.environ.get("VLLM_K31_Q3MX_PREFILL_MIN_T", "65").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 65


def get_shared_prefill_scratch(
    device: torch.device,
    min_tokens: int,
    *,
    need_h32: bool = False,
) -> dict[str, torch.Tensor]:
    """Return a single reusable per-device prefill scratch dict shared across all 92 layers (<= 220 MiB @ T=8192)."""
    want = min(PREFILL_MAX_CHUNK, max(1, int(min_tokens)))
    cur = _PREFILL_SCRATCH_BY_DEVICE.get(device)
    if cur is not None:
        cur_cap = int(cur["X_fp8"].shape[0])
        has_h32 = cur["X_fp8_h32"].numel() >= cur_cap * 3584
        if cur_cap >= want:
            if need_h32 and not has_h32:
                cur["X_fp8_h32"] = torch.empty((cur_cap, 3584), dtype=torch.uint8, device=device)
                cur["XSF_h32"] = torch.empty((cur_cap, 112), dtype=torch.uint8, device=device)
            return cur
        # Release smaller workspace before upgrading bucket so peak extra VRAM stays bounded.
        del _PREFILL_SCRATCH_BY_DEVICE[device]
        need_h32 = need_h32 or has_h32
    cap = PREFILL_MAX_CHUNK
    for b in _PREFILL_CAP_BUCKETS:
        if want <= b:
            cap = b
            break
    ws = allocate_prefill_scratch(max_tokens=cap, need_h32=need_h32, device=device)
    _PREFILL_SCRATCH_BY_DEVICE[device] = ws
    return ws


def q3mx_dir() -> Optional[Path]:
    raw = os.environ.get("VLLM_K31_Q3MX_DIR", "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


def q3mx_enabled() -> bool:
    return q3mx_dir() is not None


def resolve_q3mx_so_path() -> Path:
    env_p = os.environ.get("VLLM_K31_Q3MX_SO", "").strip()
    if env_p:
        return Path(env_p)
    for cand in DEFAULT_Q3MX_SO_PATHS:
        if cand.is_file():
            return cand
    return DEFAULT_Q3MX_SO_PATHS[-1]


def extract_layer_idx_from_prefix(prefix: str) -> Optional[int]:
    m = _LAYER_RE.search(prefix)
    return int(m.group(1)) if m else None


def shard_path_for(base_dir: Path, layer_idx: int, tp_rank: int) -> Path:
    return base_dir / f"layer_{layer_idx:02d}_rank{tp_rank}.q3mx.safetensors"


def get_shared_tiered_scratch(device: torch.device, max_tokens: int = 64) -> dict[str, torch.Tensor]:
    if device not in _SCRATCH_BY_DEVICE:
        _SCRATCH_BY_DEVICE[device] = allocate_tiered_scratch(max_tokens=max_tokens, device=device)
    return _SCRATCH_BY_DEVICE[device]


def get_shared_expanded_buf(device: torch.device, max_tokens: int = 64) -> torch.Tensor:
    if device not in _EXPANDED_SCRATCH_BY_DEVICE:
        _EXPANDED_SCRATCH_BY_DEVICE[device] = torch.empty(
            (max_tokens * 16, 3584), dtype=torch.bfloat16, device=device
        )
    return _EXPANDED_SCRATCH_BY_DEVICE[device]


def maybe_load_layer_q3mx(
    layer: Any,
    layer_idx: int,
    tp_rank: int,
    device: torch.device,
) -> Optional[TieredPersistentExperts]:
    """If `VLLM_K31_Q3MX_DIR` has a shard for `(layer_idx, tp_rank)`, load it onto `device`
    and immediately release the original MXFP4 weights & scales on `layer`."""
    base = q3mx_dir()
    if base is None:
        return None
    sp = shard_path_for(base, layer_idx, tp_rank)
    if not sp.is_file():
        return None

    pe = TieredPersistentExperts.from_q3mx_file(
        sp, device=device, so_path=resolve_q3mx_so_path()
    )
    layer._k31_q3mx_experts = pe
    layer._k31_q3mx_layer_idx = layer_idx

    # Immediately free raw MXFP4 weights/scales (keeping 0-byte dummy tensors so metadata checks survive).
    empty_u8 = torch.empty((0,), dtype=torch.uint8, device=device)
    for attr in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        t = getattr(layer, attr, None)
        if isinstance(t, torch.Tensor):
            t.data = empty_u8
    for attr in ("w13_weight_scale_lut", "w2_weight_scale_lut"):
        if hasattr(layer, attr):
            setattr(layer, attr, None)
    return pe


def ensure_bf16_activations(
    x: torch.Tensor,
    a1q_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return unscaled BF16 `[T, K]` activations, defensively dequantizing MXFP8 if `a1q_scale` is provided."""
    if a1q_scale is None:
        return x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
    if x.ndim != 2:
        raise RuntimeError(f"Q3_MX MXFP8 dequant expects 2D activations, got {tuple(x.shape)}")
    t, k = int(x.shape[0]), int(x.shape[1])
    if k % 32 != 0 or tuple(a1q_scale.shape) != (t, k // 32):
        raise RuntimeError(
            f"Q3_MX expects unquantized BF16 inputs (expects_unquantized_inputs=True) or "
            f"unswizzled [T, K//32] UE8M0 a1q_scale; got x={tuple(x.shape)} ({x.dtype}), "
            f"a1q_scale={tuple(a1q_scale.shape)} ({a1q_scale.dtype})"
        )
    x_fp8 = x.view(torch.float8_e4m3fn) if x.dtype == torch.uint8 else x
    sf_u8 = a1q_scale.view(torch.uint8)
    scale_f32 = torch.where(
        sf_u8 == 0,
        torch.zeros((t, k // 32), dtype=torch.float32, device=x.device),
        torch.pow(2.0, sf_u8.float() - 127.0),
    )
    return (x_fp8.float().view(t, k // 32, 32) * scale_f32.unsqueeze(-1)).view(t, k).to(torch.bfloat16)


def _can_use_fast_prefill(pe: Any, t_total: int) -> bool:
    if t_total < q3mx_prefill_min_tokens() or not q3mx_prefill_fast_enabled():
        return False
    has_fn = getattr(pe, "has_prefill_kernel", None)
    return bool(has_fn()) if callable(has_fn) else False


def default_decode_grid(pe: Any) -> int:
    """Uniform decode CTA grid shared by `TieredPersistentExpertsAdapter` and chunked fallbacks.

    Using a consistent grid across all callers sharing `get_shared_tiered_scratch` prevents
    `call_counter[cta]` parity skew on 148-SM GPUs where `pe.sms (148) != adapter.grid (136)`.
    """
    return min(136, int(getattr(pe, "sms", 136)))


def run_tiered_moe_expanded(
    pe: TieredPersistentExperts,
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    a1q_scale: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Execute `TieredPersistentExperts` returning unfinalized route-major `[T * 16, 3584]` BF16."""
    t_total = int(x_bf16.shape[0])
    dev = pe.device
    out_exp = torch.empty((t_total * 16, 3584), dtype=torch.bfloat16, device=dev)
    if t_total == 0:
        return out_exp
    x_in = ensure_bf16_activations(x_bf16, a1q_scale)
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    if _can_use_fast_prefill(pe, t_total):
        need_h32 = bool(getattr(pe, "q3_use_h32", 0) or getattr(pe, "q2_use_h32", 0))
        pf_ws = get_shared_prefill_scratch(dev, min(t_total, PREFILL_MAX_CHUNK), need_h32=need_h32)
        for s0 in range(0, t_total, PREFILL_MAX_CHUNK):
            s1 = min(s0 + PREFILL_MAX_CHUNK, t_total)
            pe.run_prefill(
                x_in[s0:s1],
                ids_i32[s0:s1],
                scratch=pf_ws,
                out=out_exp[s0 * 16 : s1 * 16],
                expanded=True,
            )
        return out_exp
    ws = get_shared_tiered_scratch(dev, max_tokens=chunk_size)
    grid = default_decode_grid(pe)
    for s0 in range(0, t_total, chunk_size):
        s1 = min(s0 + chunk_size, t_total)
        ct = s1 - s0
        sub_out = out_exp[s0 * 16 : s1 * 16]
        pe.prepare(max_batch=ct, scratch=ws, out=sub_out)
        pe.run(x_in[s0:s1], ids_i32[s0:s1], out=sub_out, grid=grid)
    return out_exp


def run_tiered_moe_chunked(
    pe: TieredPersistentExperts,
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    a1q_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute `TieredPersistentExperts` for arbitrary `T` (WideMoE / Prefill) with exact top-16 reduction."""
    t_total = int(x_bf16.shape[0])
    dev = pe.device
    out = (
        output
        if output is not None
        else torch.empty((t_total, 3584), dtype=torch.bfloat16, device=dev)
    )
    if t_total == 0:
        return out

    x_in = ensure_bf16_activations(x_bf16, a1q_scale)
    ids_i32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    w_f32 = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.float().contiguous()

    if _can_use_fast_prefill(pe, t_total):
        need_h32 = bool(getattr(pe, "q3_use_h32", 0) or getattr(pe, "q2_use_h32", 0))
        pf_ws = get_shared_prefill_scratch(dev, min(t_total, PREFILL_MAX_CHUNK), need_h32=need_h32)
        for s0 in range(0, t_total, PREFILL_MAX_CHUNK):
            s1 = min(s0 + PREFILL_MAX_CHUNK, t_total)
            pe.run_prefill(
                x_in[s0:s1],
                ids_i32[s0:s1],
                w_f32[s0:s1],
                scratch=pf_ws,
                out=out[s0:s1],
                expanded=False,
            )
        return out

    ws = get_shared_tiered_scratch(dev, max_tokens=chunk_size)
    exp_buf = get_shared_expanded_buf(dev, max_tokens=chunk_size)
    grid = default_decode_grid(pe)
    for s0 in range(0, t_total, chunk_size):
        s1 = min(s0 + chunk_size, t_total)
        ct = s1 - s0
        sub_exp = exp_buf[: ct * 16]
        pe.prepare(max_batch=ct, scratch=ws, out=sub_exp)
        pe.run(x_in[s0:s1], ids_i32[s0:s1], out=sub_exp, grid=grid)
        # Exact weighted sum across top-16 experts: [ct, 16, 3584] * [ct, 16, 1] -> [ct, 3584]
        reduced = (
            sub_exp.view(ct, 16, 3584).float() * w_f32[s0:s1].unsqueeze(-1)
        ).sum(dim=1)
        out[s0:s1].copy_(reduced.to(out.dtype))
    return out


class TieredPersistentExpertsAdapter:
    """Drop-in replacement for vLLM's `PersistentExperts` inside `PreparedMoE` (`B <= 64`).

    Matches every attribute & method `PreparedMoE` and `WideMoE` access:
      - `grids`, `grid_for(b)`, `ahead`
      - `prepare(batch, buffers, out, publish=..., planned=..., twoshot=..., early=..., ahead=..., listed=..., tags=...)`
      - `group(ids)`
      - `run(x, ids, weights=None, ahead=None) -> expanded [B * 16, 3584]`
    """

    def __init__(self, pe: TieredPersistentExperts, *, tp: int = 8) -> None:
        self.pe = pe
        self.tp = tp
        self.device = pe.device
        self.experts = 896
        self.grid = default_decode_grid(pe)
        self.grids: dict[int, int] = {}
        self.ahead: dict[int, bool] = {}
        self._scratch = get_shared_tiered_scratch(self.device, max_tokens=64)
        self._prepared_out: dict[int, torch.Tensor] = {}
        self._publish: dict[int, tuple[int, int, int]] = {}

    def grid_for(self, batch: int) -> int:
        return self.grids.get(batch, self.grid)

    def prepare(
        self,
        batch: int,
        buffers: dict[str, torch.Tensor],
        out: torch.Tensor,
        publish: tuple = (),
        planned: bool = False,
        twoshot: bool = False,
        early: bool = False,
        ahead: bool = False,
        listed: bool = False,
        tags: Optional[torch.Tensor] = None,
    ) -> None:
        self._prepared_out[batch] = out
        self.ahead[batch] = False
        if publish and not twoshot:
            mc, par, rank = publish
            self._publish[batch] = (int(mc), int(par), int(rank))
        else:
            self._publish.pop(batch, None)
        self.pe.prepare(max_batch=max(batch, 64), scratch=self._scratch, out=out)

    def group(self, ids: torch.Tensor) -> None:
        # `q3mx_persistent_moe.cu` handles both inline (T<=8) and grouped (T>8) routing internally.
        return None

    def run(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
        ahead: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch = int(x.shape[0])
        out = self._prepared_out[batch]
        grid = self.grid_for(batch)
        if batch <= 64:
            self.pe.prepare(max_batch=batch, scratch=self._scratch, out=out)
            self.pe.run(x, ids, out=out, grid=grid)
            pub = self._publish.get(batch)
            if pub is not None:
                assert weights is not None, f"WaveMoeTail publish for batch={batch} requires routing weights"
                mc, par, rank = pub
                self.pe.publish_latent(out, weights, mc, par, rank, tp=self.tp)
            return out
        # Wide step fallback (`65 <= B <= 320`): execute in 64-token chunks directly into `out`.
        for s0 in range(0, batch, 64):
            s1 = min(s0 + 64, batch)
            sub_out = out[s0 * 16 : s1 * 16]
            self.pe.prepare(max_batch=s1 - s0, scratch=self._scratch, out=sub_out)
            self.pe.run(x[s0:s1], ids[s0:s1], out=sub_out, grid=grid)
        return out
