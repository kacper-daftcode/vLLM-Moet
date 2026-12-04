"""Rank-0-only filtered real-activation X^T X Hessian collector for Kimi-K3.1-Pro + DSpark EXL3 Tier A/B.

Optimized incremental replacement for /opt/moet/k31_exl3_6bpw/hessian_hook.py when using:
  quantize_k31_mixed.py --tier {balanced,conservative} --patch-from /data/packs/k31-exl3-6bpw

Key savings over full 6bpw Hessian collection:
  - Ranks 1..7 are completely bypassed (ZERO per-rank r{r}.* Hessians are needed by Tier A or Tier B!).
  - Skips draft.ctx_in (35840x35840 = 5.14 GB), L1..92.moe_in (18.9 GB), L1..92.routed_up_in (4.73 GB),
    LatentMoERunner monkeypatch, and all 1,568 per-rank matrices.
  - Tier B (balanced):     collects ONLY 133 unique rank-0 keys (20.16 GiB vs 59 GB / 1,886 files!).
  - Tier A (conservative): collects ONLY  69 unique rank-0 keys (13.21 GiB, pure prefill!).

Environment variables:
  VLLM_MOET_K31_HESSIAN_DIR  : output dir (e.g. /hessians -> /tmp/k31_hessians_tierB)
  VLLM_MOET_K31_HESSIAN_TIER : "balanced" (default, 133 keys) or "conservative" (69 keys)
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import torch

_HESS_DIR_STR = os.environ.get("VLLM_MOET_K31_HESSIAN_DIR", "")
_HESS_TIER = os.environ.get("VLLM_MOET_K31_HESSIAN_TIER", "balanced").strip().lower()
_INSTALLED = False
_LOCK = threading.Lock()
_ACCUM: dict[str, tuple[torch.Tensor, int]] = {}
_ROW_BUFS: dict[str, tuple[list[torch.Tensor], int]] = {}
_DUMPED = False
_RANK: int | None = None

_RE_TARGET_LAYER = re.compile(r"^language_model\.model\.layers\.(\d+)\.(.+)$")
_RE_DRAFT_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


def _get_rank() -> int:
    global _RANK
    if _RANK is None:
        try:
            from vllm.distributed import get_tensor_model_parallel_rank
            _RANK = int(get_tensor_model_parallel_rank())
        except Exception:
            _RANK = 0
    return _RANK


def _classify_linear_tier(prefix: str, weight_shape: tuple[int, int]) -> str | None:
    """Return required rank-0 Hessian key for Tier A/B, or None to skip."""
    out_f, in_f = weight_shape

    m = _RE_TARGET_LAYER.match(prefix)
    if m:
        L = int(m.group(1))
        rest = m.group(2)
        # 69 KDA layers: in_proj_qkvgfab -> L{L}.attn_in (needed by both Tier A and Tier B)
        if rest == "self_attn.in_proj_qkvgfab" and in_f == 7168:
            return f"L{L}.attn_in"
        if _HESS_TIER == "conservative":
            return None
        # 24 DSA layers: fused_qkv_a_proj shares L{L}.attn_in with dsa.g_proj!
        if rest == "self_attn.fused_qkv_a_proj" and in_f == 7168:
            return f"L{L}.attn_in"
        # 24 DSA layers: q_b_proj shares L{L}.q_a_norm_in with dsa.wq_index!
        if rest == "self_attn.q_b_proj" and in_f == 1536:
            return f"L{L}.q_a_norm_in"
        # 1 dense L0 MLP gate_up_proj -> L0.mlp_in
        if rest == "mlp.gate_up_proj" and L == 0 and in_f == 7168:
            return "L0.mlp_in"
        return None

    if _HESS_TIER == "conservative":
        return None

    m = _RE_DRAFT_LAYER.match(prefix)
    if m:
        d = int(m.group(1)) - 93
        if d < 0 or d >= 16:
            return None
        rest = m.group(2)
        # 5 draft layers: out_f == 2112 excludes K3DSparkModel.context_kv_proj (out_f == 2880)!
        if rest == "self_attn.fused_qkv_a_proj" and out_f == 2112 and in_f == 7168:
            return f"draft.L{d}.attn_in"
        if rest == "self_attn.q_b_proj" and in_f == 1536:
            return f"draft.L{d}.q_a_norm_in"
        if rest == "mlp.gate_up_proj" and in_f == 7168:
            return f"draft.L{d}.mlp_in"
        return None

    return None


def _accum_gpu_mat(key: str, x2d_gpu: torch.Tensor) -> None:
    """Compute X.T @ X on GPU (K <= 7168) and accumulate into FP32 CPU matrix (caller holds _LOCK)."""
    T, K = int(x2d_gpu.shape[0]), int(x2d_gpu.shape[1])
    if T == 0:
        return
    entry = _ACCUM.get(key)
    if entry is None:
        buf = torch.zeros((K, K), dtype=torch.float32, device="cpu")
        cnt = 0
    else:
        buf, cnt = entry

    xf = x2d_gpu.float()
    g = (xf.T @ xf).to(device="cpu", dtype=torch.float32)
    buf.add_(g)
    _ACCUM[key] = (buf, cnt + T)


def _record_x(key: str, x: torch.Tensor) -> None:
    if x.numel() == 0:
        return
    x2d = x.detach().reshape(-1, x.shape[-1])
    T = int(x2d.shape[0])
    if T == 0:
        return
    if not torch.isfinite(x2d).all():
        return

    with _LOCK:
        if T >= 256:
            _accum_gpu_mat(key, x2d)
            return
        lst, tot = _ROW_BUFS.get(key, ([], 0))
        lst.append(x2d.to(device="cpu", dtype=torch.bfloat16))
        tot += T
        if tot >= 512:
            cat_gpu = torch.cat(lst, dim=0).to(device=x2d.device)
            _accum_gpu_mat(key, cat_gpu)
            del cat_gpu
            _ROW_BUFS[key] = ([], 0)
        else:
            _ROW_BUFS[key] = (lst, tot)


def _maybe_dump(device: torch.device) -> None:
    global _DUMPED
    if _DUMPED or not _HESS_DIR_STR or _get_rank() != 0:
        return
    hdir = Path(_HESS_DIR_STR)
    if not (hdir / "DUMP_NOW").is_file():
        return
    with _LOCK:
        if _DUMPED:
            return
        _DUMPED = True
        for key, (lst, tot) in list(_ROW_BUFS.items()):
            if tot > 0 and lst:
                cat_gpu = torch.cat(lst, dim=0).to(device=device)
                _accum_gpu_mat(key, cat_gpu)
                del cat_gpu
        _ROW_BUFS.clear()

        out_dir = hdir / "rank0"
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {}
        for key, (buf, cnt) in sorted(_ACCUM.items()):
            if cnt > 0:
                h_mean = (buf / float(cnt)).to(torch.float32).contiguous()
            else:
                h_mean = torch.zeros(buf.shape, dtype=torch.float32)
            torch.save({"H_mean": h_mean, "count": int(cnt)}, str(out_dir / f"{key}.pt"))
            meta[key] = {"shape": list(buf.shape), "count": int(cnt)}
        (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
        (hdir / "DONE_0").write_text(f"rank=0 tier={_HESS_TIER} keys={len(meta)}\n")
        print(
            f"[k31-hessian-tierB] rank 0 dumped {len(meta)} Hessians (tier={_HESS_TIER}) -> {out_dir}",
            flush=True,
        )


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not _HESS_DIR_STR:
        return
    if _HESS_TIER not in ("balanced", "conservative"):
        raise ValueError(f"Unsupported VLLM_MOET_K31_HESSIAN_TIER={_HESS_TIER!r}")
    _INSTALLED = True
    hdir = Path(_HESS_DIR_STR)
    collect_flag = hdir / "COLLECT_ON"

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    orig_apply = UnquantizedLinearMethod.apply

    def hooked_apply(self, layer, x, bias=None):
        if _get_rank() == 0:
            if collect_flag.is_file():
                prefix = getattr(layer, "prefix", "")
                w = getattr(layer, "weight", None)
                if prefix and w is not None and w.ndim == 2:
                    key = _classify_linear_tier(prefix, (int(w.shape[0]), int(w.shape[1])))
                    if key is not None:
                        _record_x(key, x)
            elif not _DUMPED and (hdir / "DUMP_NOW").is_file():
                _maybe_dump(x.device)
        return orig_apply(self, layer, x, bias)

    UnquantizedLinearMethod.apply = hooked_apply
    print(
        f"[k31-hessian-tierB] hooks installed (dir={_HESS_DIR_STR}, tier={_HESS_TIER}, rank0-only)",
        flush=True,
    )
