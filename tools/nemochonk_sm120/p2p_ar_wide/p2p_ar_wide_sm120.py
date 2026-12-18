# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for Fused SM120 P2P All-Reduce + ML5 Wide-Residual Write+Read+RMSNorm (+ MXFP8 Quant), TP=4 & TP=2."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None
SUPPORTED_WIDE_H = (5632, 3072)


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


def _import_p2p():
    import sys

    for d in ("/opt/vllm-moet/nemochonk_sm120", "/workspace/vllm-moet/tools/nemochonk_sm120"):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import p2p_ar_multi as p2p

    return p2p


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
    """Run fused 1-shot P2P AR + wide-residual write+read+RMSNorm (+ in-register MXFP8 quant)."""
    if not enabled():
        return None
    if not (
        streams.is_cuda
        and streams.dtype == torch.bfloat16
        and streams.is_contiguous()
        and update.is_cuda
        and update.dtype == torch.bfloat16
        and update.ndim == 2
        and update.shape[1] in SUPPORTED_WIDE_H
        and streams.shape == (update.shape[0], 3 * update.shape[1])
        and weight1.dtype == torch.bfloat16
        and (extra_update is None or (extra_update.dtype == torch.bfloat16 and extra_update.is_contiguous()))
        and (weight2 is None or weight2.dtype == torch.bfloat16)
    ):
        return None

    H = int(update.shape[1])
    p2p = _import_p2p()
    st = p2p._init_width(H)
    if st is None:
        return None
    M = int(update.shape[0])
    ws = st["ws"]
    if M <= 0 or M > min(p2p.oneshot_max_rows(), st["m_max_oneshot"]):
        return None
    if ws == 4 and M not in st["orders"]:
        return None

    dev = streams.device
    num_scales = ((M + 127) // 128) * 128 * (H // 32)
    read2 = read_logit2 is not None
    flags_mask = (
        (1 if store_normed1 else 0)
        | (2 if quantize1 else 0)
        | (4 if (read2 and store_normed2) else 0)
        | (8 if (read2 and quantize2) else 0)
    )

    new_streams = torch.empty_like(streams)
    empty_bf16 = streams.new_empty((0,), dtype=torch.bfloat16)
    empty_fp8 = streams.new_empty((0,), dtype=torch.float8_e4m3fn)
    empty_u8 = streams.new_empty((0,), dtype=torch.uint8)

    out1 = torch.empty((M, H), dtype=torch.bfloat16, device=dev) if store_normed1 else None
    q1 = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev) if quantize1 else None
    sf1 = torch.empty((num_scales,), dtype=torch.uint8, device=dev) if quantize1 else None

    out2 = torch.empty((M, H), dtype=torch.bfloat16, device=dev) if (read2 and store_normed2) else None
    q2 = torch.empty((M, H), dtype=torch.float8_e4m3fn, device=dev) if (read2 and quantize2) else None
    sf2 = torch.empty((num_scales,), dtype=torch.uint8, device=dev) if (read2 and quantize2) else None

    u_c = update.contiguous()
    pdl = p2p.pdl_enabled()

    if ws == 4:
        ux = p2p.xor_enabled()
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
            flags_mask,
            out1,
            q1,
            sf1,
            read_logit2.contiguous() if read2 else None,
            weight2.contiguous() if read2 else None,
            float(eps2),
            out2,
            q2,
            sf2,
            st["timeout"],
            pdl,
        )
    else:
        ext = _ext()
        ext.push_tp2(
            u_c,
            st["m_max_oneshot"],
            st["pool_H"],
            st["rank"],
            st["peers_data"][0],
            st["peers_flags"][0],
            st["ctrl"],
            p2p.push_ctas(),
            pdl,
        )
        ext.wait_reduce_wide_bf16_tp2(
            u_c,
            st["rank"],
            st["m_max_oneshot"],
            st["pool_H"],
            st["data"],
            st["flags"],
            st["ctrl"],
            extra_update,
            streams,
            new_streams,
            write_logit.contiguous(),
            retention_logit.contiguous(),
            float(max_forget),
            read_logit1.contiguous(),
            weight1.contiguous(),
            float(eps1),
            flags_mask,
            out1,
            q1,
            sf1,
            read_logit2.contiguous() if read2 else None,
            weight2.contiguous() if read2 else None,
            float(eps2),
            out2,
            q2,
            sf2,
            st["timeout"],
            pdl,
        )

    return (
        new_streams,
        out1 if out1 is not None else empty_bf16,
        q1 if q1 is not None else empty_fp8,
        sf1 if sf1 is not None else empty_u8,
        out2 if out2 is not None else empty_bf16,
        q2 if q2 is not None else empty_fp8,
        sf2 if sf2 is not None else empty_u8,
    )


def try_allgather_small_f32(x: torch.Tensor, dim: int = -1) -> torch.Tensor | None:
    """Single-CTA (~3-4 us) P2P all-gather for small [M<=8, D<=4] FP32 tensors (TP=4 or TP=2)."""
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
    p2p = _import_p2p()
    pool = p2p.get_or_init_shared_pool()
    if pool is None:
        return None
    ws = pool["ws"]
    xc = x.contiguous()
    out = torch.empty((xc.shape[0], xc.shape[1] * ws), dtype=torch.float32, device=xc.device)
    _ext().allgather_small_f32(
        xc,
        pool["rank"],
        pool["m_max_oneshot"],
        pool["pool_H"],
        pool["peers_data"],
        pool["peers_flags"],
        pool["data"],
        pool["flags"],
        pool["ctrl"],
        out,
        pool["timeout"],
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
        ws = tp.world_size
        if ws not in (2, 4):
            _AG_FAILED = True
            return None
        rank = tp.rank_in_group
        dev = torch.cuda.current_device()
        ext = _ext()
        slot_bytes = (2 * 1024 * 1024) if ws == 2 else (1 * 1024 * 1024)
        data_ptr = ext.raw_malloc(4 * ws * slot_bytes)
        flags_ptr = ext.raw_malloc(4 * ws * 32 * 4)
        handles: list[Any] = [None] * ws
        dist.all_gather_object(
            handles,
            (ext.raw_ipc_handle(data_ptr), ext.raw_ipc_handle(flags_ptr)),
            group=tp.cpu_group,
        )
        peers_d = []
        peers_f = []
        for r in range(ws):
            if r != rank:
                peers_d.append(ext.raw_open_ipc(handles[r][0]))
                peers_f.append(ext.raw_open_ipc(handles[r][1]))
        ctrl = torch.zeros(8, dtype=torch.int32, device=f"cuda:{dev}")
        timeout = torch.zeros(1, dtype=torch.int32, device=f"cuda:{dev}")
        _AG_STATE = dict(
            ws=ws,
            slot_bytes=slot_bytes,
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
    """Bit-exact phased 1-shot P2P all-gather for BF16 [M<=8, N] (TP=4 <=1 MiB/rank, TP=2 <=2 MiB/rank)."""
    if not enabled():
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and (dim == -1 or dim == 1)
        and 1 <= x.shape[0] <= 8
        and (x.shape[1] % 8) == 0
    ):
        return None
    st = _init_ag_bf16()
    if st is None:
        return None
    if x.numel() * 2 > st["slot_bytes"]:
        return None
    ws = st["ws"]
    xc = x.contiguous()
    out = torch.empty((xc.shape[0], xc.shape[1] * ws), dtype=torch.bfloat16, device=xc.device)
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
