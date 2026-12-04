"""Fast, buffered real-activation X^T X Hessian collector for Kimi-K3.1-Pro + DSpark (EXL3 6bpw).

- Only accumulates when <HESSIAN_DIR>/COLLECT_ON exists (skips warmup/profile dummy runs).
- Buffers small-batch activations (T < 256, e.g. decode steps) in BF16 on CPU (~KB/step) and
  flushes X.T @ X on GPU once >= 512 rows accumulate (or at DUMP_NOW) -> ZERO decode slowdown!
- Accumulates X.T @ X in FP32 on CPU (~38 GB total on rank 0, ~0.6 GB on ranks 1..7),
  tiled in 7168x7168 blocks for draft context_proj [35840, 35840] (<= 205 MB peak GPU scratch!).
- When <HESSIAN_DIR>/DUMP_NOW appears, flushes all pending row buffers, dumps
  <HESSIAN_DIR>/rank{r}/<key>.pt (fp32 H_mean + count) and writes <HESSIAN_DIR>/DONE_{r}.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import torch

_HESS_DIR_STR = os.environ.get("VLLM_MOET_K31_HESSIAN_DIR", "")
_INSTALLED = False
_LATENT_HOOKED = False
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


def _classify_linear(prefix: str, weight_shape: tuple[int, int], rank: int) -> str | None:
    out_f, in_f = weight_shape
    if prefix == "model.context_proj" and in_f == 35840:
        return "draft.ctx_in" if rank == 0 else None

    m = _RE_TARGET_LAYER.match(prefix)
    if m:
        L = int(m.group(1))
        rest = m.group(2)
        if rest in ("self_attn.in_proj_qkvgfab", "self_attn.fused_qkv_a_proj") and in_f == 7168:
            return f"L{L}.attn_in" if rank == 0 else None
        if rest == "self_attn.q_b_proj" and in_f == 1536:
            return f"L{L}.q_a_norm_in" if rank == 0 else None
        if rest == "mlp.gate_up_proj" and L == 0 and in_f == 7168:
            return "L0.mlp_in" if rank == 0 else None
        if rest == "block_sparse_moe.shared_experts.gate_up_proj" and in_f == 7168:
            return f"L{L}.moe_in" if rank == 0 else None
        if rest == "self_attn.o_proj" and in_f == 1536:
            return f"r{rank}.L{L}.o_in"
        if rest == "mlp.down_proj" and L == 0 and in_f == 4224:
            return f"r{rank}.L0.mlp_down_in"
        if rest == "block_sparse_moe.shared_experts.down_proj" and in_f == 768:
            return f"r{rank}.L{L}.shared_down_in"
        return None

    m = _RE_DRAFT_LAYER.match(prefix)
    if m:
        d = int(m.group(1)) - 93
        if d < 0 or d >= 16:
            return None
        rest = m.group(2)
        if rest == "self_attn.fused_qkv_a_proj" and out_f == 2112 and in_f == 7168:
            return f"draft.L{d}.attn_in" if rank == 0 else None
        if rest == "self_attn.q_b_proj" and in_f == 1536:
            return f"draft.L{d}.q_a_norm_in" if rank == 0 else None
        if rest == "mlp.gate_up_proj" and in_f == 7168:
            return f"draft.L{d}.mlp_in" if rank == 0 else None
        if rest == "self_attn.o_proj" and in_f == 1536:
            return f"r{rank}.draft.L{d}.o_in"
        if rest == "mlp.down_proj" and in_f == 1792:
            return f"r{rank}.draft.L{d}.mlp_down_in"
        return None

    return None


def _accum_gpu_mat(key: str, x2d_gpu: torch.Tensor) -> None:
    """Compute X.T @ X on GPU and add to CPU fp32 accumulator (caller holds _LOCK)."""
    T, K = int(x2d_gpu.shape[0]), int(x2d_gpu.shape[1])
    if T == 0:
        return
    entry = _ACCUM.get(key)
    if entry is None:
        buf = torch.zeros((K, K), dtype=torch.float32, device="cpu")
        cnt = 0
    else:
        buf, cnt = entry

    if K <= 8192:
        xf = x2d_gpu.float()
        g = (xf.T @ xf).to(device="cpu", dtype=torch.float32)
        buf.add_(g)
    else:
        blk = 7168
        nblk = (K + blk - 1) // blk
        for i in range(nblk):
            i0, i1 = i * blk, min((i + 1) * blk, K)
            xi = x2d_gpu[:, i0:i1].float()
            for j in range(i, nblk):
                j0, j1 = j * blk, min((j + 1) * blk, K)
                xj = xi if i == j else x2d_gpu[:, j0:j1].float()
                g = (xi.T @ xj).to(device="cpu", dtype=torch.float32)
                buf[i0:i1, j0:j1].add_(g)
                if i != j:
                    buf[j0:j1, i0:i1].add_(g.T)
    _ACCUM[key] = (buf, cnt + T)


def _record_x(key: str, x: torch.Tensor) -> None:
    if x.numel() == 0:
        return
    x2d = x.detach().reshape(-1, x.shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    if T == 0:
        return
    # Skip non-finite rows safely (fast GPU check on large chunks)
    if not torch.isfinite(x2d).all():
        return

    with _LOCK:
        # Large prefill chunks (T >= 256): accumulate directly on GPU (fast, runs once per chunk!)
        if T >= 256:
            _accum_gpu_mat(key, x2d)
            return
        # Small batches (decode steps, T < 256): skip target layers if already large? No, buffer in BF16 on CPU
        # and flush once >= 512 rows (only ~7 MB per key max, 0.01 ms/step)!
        # For draft.ctx_in (K=35840), skip tiny T < 32 since prefill feeds 60K+ rows!
        if K > 8192 and T < 32:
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
    if _DUMPED or not _HESS_DIR_STR:
        return
    hdir = Path(_HESS_DIR_STR)
    if not (hdir / "DUMP_NOW").is_file():
        return
    with _LOCK:
        if _DUMPED:
            return
        _DUMPED = True
        rank = _get_rank()
        # Flush all buffered small-batch rows first!
        for key, (lst, tot) in list(_ROW_BUFS.items()):
            if tot > 0 and lst:
                cat_gpu = torch.cat(lst, dim=0).to(device=device)
                _accum_gpu_mat(key, cat_gpu)
                del cat_gpu
        _ROW_BUFS.clear()

        out_dir = hdir / f"rank{rank}"
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {}
        for key, (buf, cnt) in _ACCUM.items():
            if cnt > 0:
                h_mean = (buf / float(cnt)).to(torch.float32).contiguous()
            else:
                h_mean = torch.zeros(buf.shape, dtype=torch.float32)
            torch.save({"H_mean": h_mean, "count": int(cnt)}, str(out_dir / f"{key}.pt"))
            meta[key] = {"shape": list(buf.shape), "count": int(cnt)}
        (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2))
        (hdir / f"DONE_{rank}").write_text(f"rank={rank} keys={len(meta)}\n")
        print(f"[k31-hessian] rank {rank} dumped {len(meta)} Hessians -> {out_dir}", flush=True)


def _ensure_latent_hook(collect_flag: Path) -> None:
    global _LATENT_HOOKED
    if _LATENT_HOOKED:
        return
    _LATENT_HOOKED = True
    try:
        from vllm.models.kimi_k3.nvidia.latent_moe_runner import LatentMoERunner

        orig_ar_norm = LatentMoERunner.allreduce_norm_latent_out

        def hooked_ar_norm(self, fused_output, norm):
            latent = orig_ar_norm(self, fused_output, norm)
            if collect_flag.is_file() and _get_rank() == 0:
                transform = getattr(self, "routed_output_transform", None)
                if transform is not None:
                    prefix = getattr(transform.up_proj, "prefix", "")
                    m = _RE_TARGET_LAYER.match(prefix)
                    if m:
                        _record_x(f"L{int(m.group(1))}.routed_up_in", latent)
            return latent

        LatentMoERunner.allreduce_norm_latent_out = hooked_ar_norm
        print(f"[k31-hessian] rank {_get_rank()} hooked LatentMoERunner.allreduce_norm_latent_out", flush=True)
    except Exception as e:
        print(f"[k31-hessian] warning: failed to hook LatentMoERunner: {e}", flush=True)


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not _HESS_DIR_STR:
        return
    _INSTALLED = True
    hdir = Path(_HESS_DIR_STR)
    collect_flag = hdir / "COLLECT_ON"

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    orig_apply = UnquantizedLinearMethod.apply

    def hooked_apply(self, layer, x, bias=None):
        if collect_flag.is_file():
            if not _LATENT_HOOKED:
                _ensure_latent_hook(collect_flag)
            prefix = getattr(layer, "prefix", "")
            w = getattr(layer, "weight", None)
            if prefix and w is not None and w.ndim == 2:
                key = _classify_linear(prefix, (int(w.shape[0]), int(w.shape[1])), _get_rank())
                if key is not None:
                    _record_x(key, x)
        elif not _DUMPED and (hdir / "DUMP_NOW").is_file():
            _maybe_dump(x.device)
        return orig_apply(self, layer, x, bias)

    UnquantizedLinearMethod.apply = hooked_apply
    print(f"[k31-hessian] hooks installed (dir={_HESS_DIR_STR})", flush=True)
