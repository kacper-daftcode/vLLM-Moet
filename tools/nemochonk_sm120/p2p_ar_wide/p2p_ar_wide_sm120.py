# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for Wave-5 W18 SM120 P2P All-Reduce + ML5 Wide-Residual Write+Read+RMSNorm (+ MXFP8 Quant),
supporting M=1..64 (0-phase Oneshot-Wide & 1-launch 0-phase Twoshot-Wide) + M<=32 4 MiB AllGather (TP=4 & TP=2)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None
SUPPORTED_WIDE_H = (5632, 3072)


def _wide_cu_path() -> str:
    for p in (
        os.environ.get("VLLM_MOET_P2P_AR_WIDE_CU", ""),
        str(_HERE / "p2p_ar_wide_sm120_v5.cu"),
        str(_HERE / "p2p_ar_wide_sm120.cu"),
    ):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("p2p_ar_wide_sm120_v5.cu / p2p_ar_wide_sm120.cu not found")


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        _EXT = load(
            name="vllm_moet_nemochonk_p2p_ar_wide_sm120",
            sources=[_wide_cu_path()],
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


def wide_oneshot_max_rows() -> int:
    # Real 4-GPU PCIe Gen5 certified: M=1..4 -> mode=2 (per-row 0-phase, -2.0%),
    # M=5..16 -> mode=4 (0-phase 1-launch Twoshot-Wide: -6.8..-8.7% M=8, 15.78 us fused M=16!)
    return int(os.environ.get("VLLM_MOET_P2P_WIDE_ONESHOT_MAX_ROWS", "4"))


def wide_max_rows() -> int:
    # Real 4-GPU PCIe Gen5 certified: cap fused wide at M<=16 (M=32 uses phased twoshot to avoid dual-stream PCIe incast)
    return int(os.environ.get("VLLM_MOET_P2P_WIDE_MAX_ROWS", "16"))


def _import_p2p():
    import sys

    for d in (
        os.environ.get("VLLM_MOET_NEMOCHONK_DIR", ""),
        str(_HERE),
        "/opt/vllm-moet/nemochonk_sm120",
        "/workspace/vllm-moet/tools/nemochonk_sm120",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import p2p_ar_multi as p2p
        return p2p
    except ImportError:
        import p2p_ar_multi_v5 as p2p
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
    """Run fused P2P AR + wide-residual write+read+RMSNorm (+ in-register MXFP8 quant) for M=1..32 (up to 64)."""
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

    ext = _ext()
    has_v5 = hasattr(ext, "push_wait_reduce_wide_bf16_v5")
    if ws == 4:
        max_m = min(wide_max_rows(), p2p.max_rows(), st["m_max"]) if has_v5 else min(p2p.oneshot_max_rows(), st["m_max_oneshot"])
        if M <= 0 or M > max_m:
            return None
        if M not in st["orders"]:
            return None
    else:
        if M <= 0 or M > min(p2p.max_rows(), st["m_max_oneshot"]):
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
        if has_v5:
            os_cap = min(wide_oneshot_max_rows(), st["m_max_oneshot"])
            if M <= os_cap:
                # Pool 1 (oneshot seq = ctrl+1): default mode=2 (per-row 0-phase, 0 spin under moe_w4a8_v5!)
                w_mode = int(os.environ.get("VLLM_MOET_P2P_WIDE_MODE", "2"))
                use_pool2 = w_mode in (4, 5, 6)
            else:
                # Pool 2 (twoshot seq = 2*n+1/2): default mode=4 (0-phase per-row 1-launch Twoshot-Wide, HALF PCIe bytes!)
                w_mode = int(os.environ.get("VLLM_MOET_P2P_WIDE_TWOSHOT_MODE", "4"))
                use_pool2 = w_mode in (4, 5, 6)
                if not use_pool2 and M > st["m_max_oneshot"]:
                    w_mode = 4
                    use_pool2 = True

            if use_pool2:
                mm_p, pd_p, pf_p = st["m_max"], st["peers_data2"], st["peers_flags2"]
                rb_p, fl_p, ct_p = st["data2"], st["flags2"], st["ctrl2"]
            else:
                mm_p, pd_p, pf_p = st["m_max_oneshot"], st["peers_data"], st["peers_flags"]
                rb_p, fl_p, ct_p = st["data"], st["flags"], st["ctrl"]

            ext.push_wait_reduce_wide_bf16_v5(
                u_c,
                st["rank"],
                mm_p,
                pd_p,
                pf_p,
                rb_p,
                fl_p,
                ct_p,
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
                w_mode,
                pdl,
            )
        elif hasattr(ext, "push_wait_reduce_wide_bf16_v4"):
            w_mode = 2
            ext.push_wait_reduce_wide_bf16_v4(
                u_c,
                st["rank"],
                st["m_max_oneshot"],
                st["peers_data"],
                st["peers_flags"],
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
                w_mode,
                pdl,
            )
        else:
            ext.push_wait_reduce_wide_bf16_v3(
                u_c,
                st["rank"],
                st["m_max_oneshot"],
                st["peers_data"],
                st["peers_flags"],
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
                ux,
                True,
                pdl,
            )
    else:
        if (
            M <= 32
            and hasattr(ext, "push_wait_reduce_wide_bf16_tp2_v5")
            and os.environ.get("VLLM_MOET_P2P_TP2_FUSED", "1") != "0"
        ):
            ext.push_wait_reduce_wide_bf16_tp2_v5(
                u_c,
                st["rank"],
                st["m_max_oneshot"],
                st["pool_H"],
                st["peers_data"][0],
                st["peers_flags"][0],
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
        else:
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
    """Single-CTA (~3-4 us) P2P all-gather for small [M<=32, D<=4] FP32 tensors (TP=4 or TP=2)."""
    if not enabled():
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 2
        and (dim == -1 or dim == 1)
        and 1 <= x.shape[0] <= 32
        and 1 <= x.shape[1] <= 4
        and x.numel() <= 128
    ):
        return None
    p2p = _import_p2p()
    pool = p2p.get_or_init_shared_pool()
    if pool is None:
        return None
    ws = pool["ws"]
    ext = _ext()
    if ws == 2 and (x.shape[0] > 8 or x.numel() > 32):
        return None
    if ws == 4 and not hasattr(ext, "allgather_small_f32_v4") and (x.shape[0] > 8 or x.numel() > 32):
        return None
    xc = x.contiguous()
    out = torch.empty((xc.shape[0], xc.shape[1] * ws), dtype=torch.float32, device=xc.device)
    fn = (
        getattr(ext, "allgather_small_f32_v4", ext.allgather_small_f32_v3)
        if ws == 4
        else ext.allgather_small_f32
    )
    fn(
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
        # TP=4: 4 MiB/rank/slot (fits [32, 65536] BF16 = 4 MiB/rank, 64 MiB total IPC!)
        # TP=2: 8 MiB/rank/slot (fits [32, 131072] BF16 = 8 MiB/rank, 64 MiB total IPC!)
        slot_bytes = (8 * 1024 * 1024) if ws == 2 else (4 * 1024 * 1024)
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
    """Bit-exact strict CYCLIC 1-shot P2P all-gather for BF16 [M<=32, N] (TP=4 <=4 MiB/rank, TP=2 <=8 MiB/rank)."""
    if not enabled():
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and (dim == -1 or dim == 1)
        and 1 <= x.shape[0] <= 32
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
    ext = _ext()
    if ws == 4:
        ag_impl = os.environ.get("VLLM_MOET_P2P_AG_MODE", "auto").strip().lower()
        M_ag = int(xc.shape[0])
        cpd_env = os.environ.get("VLLM_MOET_P2P_AG_CTAS")
        if (xc.shape[1] % 16) != 0:
            cpd = int(cpd_env) if cpd_env else 16
            ext.allgather_bf16(
                xc, st["rank"], st["peers_d"], st["peers_f"],
                st["data_ptr"], st["flags_ptr"], st["ctrl"], out, st["timeout"], cpd, 1,
            )
        elif ag_impl == "fused" and hasattr(ext, "allgather_bf16_fused_v4"):
            cpd = int(cpd_env) if cpd_env else 32
            ext.allgather_bf16_fused_v4(
                xc, st["rank"], st["peers_d"], st["peers_f"],
                st["data_ptr"], st["flags_ptr"], st["ctrl"], out, st["timeout"], cpd, True,
            )
        elif ag_impl == "v3" or (ag_impl == "auto" and M_ag <= 8):
            # Real 4-GPU PCIe Gen5 winner for M<=8: allgather_bf16_v3 (66.5 us at M=4)
            cpd = int(cpd_env) if cpd_env else 16
            ext.allgather_bf16_v3(
                xc, st["rank"], st["peers_d"], st["peers_f"],
                st["data_ptr"], st["flags_ptr"], st["ctrl"], out, st["timeout"], cpd, 2, True,
            )
        elif hasattr(ext, "allgather_bf16_v4"):
            # Real 4-GPU PCIe Gen5 winners: M=9..16 -> v4 cpd=16 (-32.0% vs NCCL); M=17..32 -> v4 cpd=8 (-30.4% vs NCCL)
            cpd = int(cpd_env) if cpd_env else (8 if M_ag > 16 else 16)
            ext.allgather_bf16_v4(
                xc, st["rank"], st["peers_d"], st["peers_f"],
                st["data_ptr"], st["flags_ptr"], st["ctrl"], out, st["timeout"], cpd, 2, True,
            )
        else:
            cpd = int(cpd_env) if cpd_env else 16
            ext.allgather_bf16_v3(
                xc, st["rank"], st["peers_d"], st["peers_f"],
                st["data_ptr"], st["flags_ptr"], st["ctrl"], out, st["timeout"], cpd, 2, True,
            )
    else:
        ext.allgather_bf16(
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
