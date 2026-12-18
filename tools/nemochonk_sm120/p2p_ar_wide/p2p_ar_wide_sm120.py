# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for Fused SM120 P2P All-Reduce + ML5 Wide-Residual Write+Read+RMSNorm."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        _EXT = load(
            name="vllm_moet_nemochonk_p2p_ar_wide_sm120",
            sources=[str(_HERE / "p2p_ar_wide_sm120.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            verbose=False,
        )
    return _EXT


def enabled() -> bool:
    return (
        os.environ.get("VLLM_MOET_P2P_AR", "0") == "1"
        and os.environ.get("VLLM_MOET_P2P_AR_WIDE", "0") == "1"
    )


def try_fused_ar_wide_bf16(
    streams: torch.Tensor,
    update: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    store_normed1: bool,
    quantize1: bool,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    store_normed2: bool,
    quantize2: bool,
):
    """Run fused 1-shot P2P AR + wide-residual write+read+RMSNorm if eligible, else return None."""
    if not enabled() or quantize1 or quantize2 or not store_normed1:
        return None
    if read_logit2 is not None and not store_normed2:
        return None
    if not (
        streams.is_cuda
        and streams.dtype == torch.bfloat16
        and streams.is_contiguous()
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.ndim == 2
        and update.shape[1] == 5632
        and streams.shape == (update.shape[0], 3 * 5632)
        and weight1.dtype == torch.bfloat16
        and (extra_update is None or (extra_update.dtype == torch.bfloat16 and extra_update.is_contiguous()))
        and (weight2 is None or weight2.dtype == torch.bfloat16)
    ):
        return None

    import sys

    for d in ("/opt/vllm-moet/nemochonk_sm120", "/workspace/vllm-moet/tools/nemochonk_sm120"):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import p2p_ar_multi as p2p

    st = p2p._init_width(5632)
    if st is None:
        return None
    M = update.shape[0]
    if M <= 0 or M > min(p2p.oneshot_max_rows(), st["m_max_oneshot"]) or M not in st["orders"]:
        return None

    u_c = update.contiguous()
    pdl = p2p.pdl_enabled()
    ux = p2p.xor_enabled()
    # Step 1: 1-shot phased P2P push (identical to p2p_ar_multi!)
    st["ext"].push(
        u_c,
        st["m_max_oneshot"],
        st["rank"],
        st["peers_data"],
        st["peers_flags"],
        st["ctrl"],
        p2p.push_ctas(),
        ux,
        pdl,
    )
    # Step 2: Fused wait + exact NCCL-order reduce + wide-residual write + 1-or-2 read + RMSNorm!
    new_streams = torch.empty_like(streams)
    out1 = torch.empty((M, 5632), dtype=torch.bfloat16, device=streams.device)
    empty = streams.new_empty((0,))
    out2 = torch.empty((M, 5632), dtype=torch.bfloat16, device=streams.device) if read_logit2 is not None else None
    _ext().wait_reduce_wide_bf16(
        u_c,
        st["rank"],
        st["m_max_oneshot"],
        st["data"],
        st["flags"],
        st["ctrl"],
        st["orders"][M],
        extra_update,
        streams,
        new_streams,
        write_logit.contiguous(),
        retention_logit.contiguous(),
        float(max_forget),
        read_logit1.contiguous(),
        weight1.contiguous(),
        float(eps1),
        out1,
        read_logit2.contiguous() if read_logit2 is not None else None,
        weight2.contiguous() if weight2 is not None else None,
        float(eps2),
        out2,
        st["timeout"],
        pdl,
    )
    return (
        new_streams,
        out1,
        empty,
        empty,
        out2 if out2 is not None else empty,
        empty,
        empty,
    )


def try_allgather_small_f32(x: torch.Tensor, dim: int = -1) -> torch.Tensor | None:
    """Single-CTA (~3.5 us) P2P all-gather for small [M<=8, D<=4] FP32 tensors (e.g. MTP local argmax)."""
    if not enabled():
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 2
        and (dim == -1 or dim == 1)
        and 1 <= x.shape[0] <= 8
        and 1 <= x.shape[1] <= 4
        and x.numel() <= 32
    ):
        return None
    import sys

    for d in ("/opt/vllm-moet/nemochonk_sm120", "/workspace/vllm-moet/tools/nemochonk_sm120"):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import p2p_ar_multi as p2p

    st = p2p._init_width(5632)
    if st is None:
        return None
    xc = x.contiguous()
    out = torch.empty((xc.shape[0], xc.shape[1] * 4), dtype=torch.float32, device=xc.device)
    _ext().allgather_small_f32(
        xc,
        st["rank"],
        st["m_max_oneshot"],
        st["peers_data"],
        st["peers_flags"],
        st["data"],
        st["flags"],
        st["ctrl"],
        out,
        st["timeout"],
    )
    return out


_AG_STATE: dict[str, Any] | None = None
_AG_FAILED = False


def _init_ag_bf16() -> dict[str, Any] | None:
    global _AG_STATE, _AG_FAILED
    if _AG_STATE is not None:
        return _AG_STATE
    if _AG_FAILED or not enabled():
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if tp.world_size != 4:
            _AG_FAILED = True
            return None
        rank = tp.rank_in_group
        dev = torch.cuda.current_device()
        ext = _ext()
        # 4 slots * 4 ranks * 1 MiB = 16 MiB data + 16 KB flags
        data_ptr = ext.raw_malloc(4 * 4 * 1024 * 1024)
        flags_ptr = ext.raw_malloc(4 * 4 * 32 * 4)
        handles: list[Any] = [None] * 4
        dist.all_gather_object(
            handles,
            (ext.raw_ipc_handle(data_ptr), ext.raw_ipc_handle(flags_ptr)),
            group=tp.cpu_group,
        )
        peers_d = []
        peers_f = []
        for r in range(4):
            if r != rank:
                peers_d.append(ext.raw_open_ipc(handles[r][0]))
                peers_f.append(ext.raw_open_ipc(handles[r][1]))
        ctrl = torch.zeros(8, dtype=torch.int32, device=f"cuda:{dev}")
        timeout = torch.zeros(1, dtype=torch.int32, device=f"cuda:{dev}")
        _AG_STATE = dict(
            rank=rank,
            data_ptr=data_ptr,
            flags_ptr=flags_ptr,
            peers_d=peers_d,
            peers_f=peers_f,
            ctrl=ctrl,
            timeout=timeout,
        )
        return _AG_STATE
    except Exception:
        _AG_FAILED = True
        return None


def warmup() -> bool:
    if not enabled():
        return False
    _init_ag_bf16()
    return True


def try_allgather_bf16(x: torch.Tensor, dim: int = -1) -> torch.Tensor | None:
    """Bit-exact phased 1-shot P2P all-gather for BF16 [M<=8, N] up to 1 MiB/rank (e.g. target-verify logits)."""
    if not enabled():
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and (dim == -1 or dim == 1)
        and 1 <= x.shape[0] <= 8
        and (x.shape[1] % 8) == 0
        and x.numel() * 2 <= 1024 * 1024
    ):
        return None
    st = _init_ag_bf16()
    if st is None:
        return None
    xc = x.contiguous()
    out = torch.empty((xc.shape[0], xc.shape[1] * 4), dtype=torch.bfloat16, device=xc.device)
    _ext().allgather_bf16(
        xc,
        st["rank"],
        st["peers_d"],
        st["peers_f"],
        st["data_ptr"],
        st["flags_ptr"],
        st["ctrl"],
        out,
        st["timeout"],
        8,
        1,
    )
    return out


