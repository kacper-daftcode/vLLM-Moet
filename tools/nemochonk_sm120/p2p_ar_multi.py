# SPDX-License-Identifier: Apache-2.0
"""Multi-width SM120 Wave-2 PDL PCIe P2P all-reduce wrapper for NemoChonk Flash & Nano (TP=4 & TP=2).

- TP=4: compiles `tools/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu` independently for each row width H
  (5632 / 1536 = Flash, 3072 / 768 = Nano) and shares ONE cudaMalloc IPC pool across widths.
- TP=2: uses the single-peer full-duplex PCIe Gen5 P2P kernels in `p2p_ar_wide_sm120` (generic H%16==0,
  100% commutative bit-exact vs NCCL for M=1..64, zero phasing, ~3-4 us at decode).
"""
from __future__ import annotations

import logging
import os
import sys
from typing import Any

import torch

logger = logging.getLogger("vllm.moet.nemochonk.p2p_ar_multi")

SUPPORTED_WIDTHS = (5632, 3072, 1536, 768)
MAX_WIDTH = max(SUPPORTED_WIDTHS)
NSLOTS = 4

_EXTS: dict[int, Any] = {}
_POOL: dict[str, Any] | None = None
_STATES: dict[int, dict[str, Any]] = {}
_DISABLED: set[int] = set()

_POPC = (0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4)
_LOW = (0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0)
_HIGH = (0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)


def _p2p_cu_path() -> str:
    for p in (
        os.environ.get("VLLM_MOET_P2P_AR_CU", ""),
        "/opt/vllm-moet/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu",
        "/workspace/vllm-moet/tools/dsv41_sm120/p2p_ar/p2p_allreduce_sm120.cu",
    ):
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("p2p_allreduce_sm120.cu not found")


def _wide_ext():
    for d in (
        os.environ.get("VLLM_MOET_P2P_AR_WIDE_DIR", ""),
        "/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide",
        "/workspace/vllm-moet/tools/nemochonk_sm120/p2p_ar_wide",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import p2p_ar_wide_sm120 as wm

    return wm._ext()


def enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AR", "0") == "1"


def m_max() -> int:
    return int(os.environ.get("VLLM_MOET_P2P_AR_M_MAX", "64"))


def max_rows() -> int:
    return min(int(os.environ.get("VLLM_MOET_P2P_AR_MAX_ROWS", "64")), m_max())


def oneshot_max_rows() -> int:
    return int(os.environ.get("VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS", "8"))


def xor_enabled() -> int:
    v = os.environ.get("VLLM_MOET_P2P_XOR", os.environ.get("VLLM_MOET_P2P_AR_XOR", "1"))
    return 1 if v == "1" else 0


def pdl_enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AR_PDL", "1") == "1"


def twoshot_w2_enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AR_TWOSHOT_W2", "1") != "0"


def push_ctas() -> int:
    v = os.environ.get("VLLM_MOET_P2P_PUSH_CTAS", os.environ.get("VLLM_MOET_P2P_AR_CTAS", "16"))
    return int(v)


def twoshot_ctas() -> int:
    return int(os.environ.get("VLLM_MOET_P2P_TWOSHOT_CTAS", "0"))


def build_for_width(H: int):
    if H in _EXTS:
        return _EXTS[H]
    assert H % 128 == 0 and H > 0, f"P2P AR width {H} must be a positive multiple of 128"
    from torch.utils.cpp_extension import load

    ext = load(
        name=f"vllm_moet_p2p_ar_sm120_h{H}",
        sources=[_p2p_cu_path()],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_120a,code=sm_120a",
            f"-DP2P_AR_H={H}",
        ],
        verbose=False,
    )
    _EXTS[H] = ext
    return ext


def _nccl_order_tables(nccl_all_reduce, rank: int, device, H: int, sizes) -> dict[int, torch.Tensor]:
    sizes_list = list(sizes)
    if not sizes_list:
        return {}
    popc, low, high = (torch.tensor(t, dtype=torch.int32, device=device) for t in (_POPC, _LOW, _HIGH))
    hit = torch.tensor(1.0 + 2.0**-7, dtype=torch.bfloat16, device=device)
    max_n = max(sizes_list) * H
    x_buf = torch.empty((max_n,), dtype=torch.bfloat16, device=device)
    last_buf = torch.empty((max_n,), dtype=torch.int32, device=device)
    late_buf = torch.empty((max_n,), dtype=torch.int32, device=device)
    tables = {}
    for m in sizes_list:
        n = m * H
        last = last_buf[:n]
        late = late_buf[:n]
        last.zero_()
        late.zero_()
        x = x_buf[:n]
        for r in range(4):
            for s, mask in ((2.0**-9, last), (3 * 2.0**-10, late)):
                x.fill_(1.0 if rank == r else s)
                mask |= (nccl_all_reduce(x) == hit).int() << r
        first = 15 ^ late
        ok = (popc[last] == 1) & (popc[late] == 2) & ((late & last) == last)
        code = low[first] | (high[first] << 2) | (low[late ^ last] << 4) | (low[last] << 6)
        code = code.view(-1, 8)
        if bool((ok.all() & (code == code[:, :1]).all()).item()):
            tables[m] = code[:, 0].to(torch.uint8).contiguous()
    return tables


def _run_internal_tp4(st: dict[str, Any], x: torch.Tensor, order: torch.Tensor, how: str) -> torch.Tensor:
    ext = st["ext"]
    out = torch.empty_like(x)
    w2 = twoshot_w2_enabled()
    pdl = pdl_enabled()
    ux = xor_enabled()
    if how == "oneshot":
        m_max_os = st["m_max_oneshot"]
        ext.push(x, m_max_os, st["rank"], st["peers_data"], st["peers_flags"], st["ctrl"], push_ctas(), ux, pdl)
        ext.wait_reduce(
            x,
            st["rank"],
            m_max_os,
            st["data"],
            st["flags"],
            st["ctrl"],
            order,
            out,
            None,
            None,
            None,
            0.0,
            st["timeout"],
            w2 and pdl,
        )
        return out
    if w2:
        ext.all_reduce_twoshot(
            x,
            out,
            st["m_max"],
            st["rank"],
            st["data2"],
            st["flags2"],
            st["peers_data2"],
            st["peers_flags2"],
            st["ctrl2"],
            order,
            st["timeout"],
            twoshot_ctas(),
            ux,
            pdl,
        )
    else:
        ext.all_reduce_twoshot(
            x,
            out,
            st["m_max"],
            st["rank"],
            st["data2"],
            st["flags2"],
            st["peers_data2"],
            st["peers_flags2"],
            st["ctrl2"],
            order,
            st["timeout"],
            64,
            0,
            False,
        )
    return out


def _run_internal_tp2(st: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    wext = st["wide_ext"]
    out = torch.empty_like(x)
    pdl = pdl_enabled()
    wext.push_tp2(
        x,
        st["m_max_oneshot"],
        st["pool_H"],
        st["rank"],
        st["peers_data"][0],
        st["peers_flags"][0],
        st["ctrl"],
        push_ctas(),
        pdl,
    )
    wext.wait_reduce_tp2(
        x,
        st["m_max_oneshot"],
        st["pool_H"],
        st["rank"],
        st["data"],
        st["flags"],
        st["ctrl"],
        out,
        st["timeout"],
        pdl,
    )
    return out


def _mode_for(st: dict[str, Any], x: torch.Tensor) -> str:
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[1] == st["H"]):
        return "nccl"
    m = x.shape[0]
    if m <= 0:
        return "nccl"
    if st["ws"] == 2:
        return "tp2" if m <= min(max_rows(), st["m_max_oneshot"]) else "nccl"
    if m not in st["orders"]:
        return "nccl"
    if m <= oneshot_max_rows() and m <= st["m_max_oneshot"]:
        return "oneshot"
    if m <= max_rows() and m <= st["m_max"]:
        return "twoshot"
    return "nccl"


def _ensure_shared_pool(tp) -> dict[str, Any]:
    """Allocate ONE shared cudaMalloc IPC buffer pool sized for MAX_WIDTH (5632)."""
    global _POOL
    if _POOL is not None:
        return _POOL
    import torch.distributed as dist

    ws, rank = tp.world_size, tp.rank_in_group
    dev = torch.cuda.current_device()
    mm = m_max()
    peers = [r for r in range(ws) if r != rank]

    if ws == 4:
        ext = build_for_width(MAX_WIDTH)
        mm1 = min(mm, max(oneshot_max_rows(), 16))
        data = ext.alloc_shared(NSLOTS * 4 * mm1 * MAX_WIDTH * 2)
        flags = ext.alloc_shared(NSLOTS * 4 * 32 * 4)
        handles: list = [None] * ws
        dist.all_gather_object(handles, (ext.ipc_handle(data), ext.ipc_handle(flags)), group=tp.cpu_group)
        peers_data = [ext.ipc_open(handles[r][0]) for r in peers]
        peers_flags = [ext.ipc_open(handles[r][1]) for r in peers]
        ctrl = torch.zeros(8, dtype=torch.int32, device=dev)
        timeout = torch.zeros(1, dtype=torch.int32, device=dev)

        data2 = ext.alloc_shared(NSLOTS * 4 * mm * MAX_WIDTH * 2)
        flags2 = ext.alloc_shared(NSLOTS * 4 * 32 * 4)
        h2: list = [None] * ws
        dist.all_gather_object(h2, (ext.ipc_handle(data2), ext.ipc_handle(flags2)), group=tp.cpu_group)
        peers_data2 = [ext.ipc_open(h2[r][0]) for r in peers]
        peers_flags2 = [ext.ipc_open(h2[r][1]) for r in peers]
        ctrl2 = torch.zeros(8, dtype=torch.int32, device=dev)

        _POOL = dict(
            ws=4,
            rank=rank,
            pool_H=MAX_WIDTH,
            m_max=mm,
            m_max_oneshot=mm1,
            data=data,
            flags=flags,
            peers_data=peers_data,
            peers_flags=peers_flags,
            ctrl=ctrl,
            timeout=timeout,
            handles=handles,
            data2=data2,
            flags2=flags2,
            peers_data2=peers_data2,
            peers_flags2=peers_flags2,
            ctrl2=ctrl2,
            h2=h2,
        )
    else:
        # TP=2: single 1-shot pool handles M=1..mm cleanly (at H=3072, mm=64 -> 4*2*64*5632*2 = 5.76 MiB!)
        wext = _wide_ext()
        mm1 = mm
        data = wext.alloc_shared_raw(NSLOTS * 2 * mm1 * MAX_WIDTH * 2)
        flags = wext.alloc_shared_raw(NSLOTS * 2 * 32 * 4)
        handles = [None] * ws
        dist.all_gather_object(handles, (wext.tensor_ipc_handle(data), wext.tensor_ipc_handle(flags)), group=tp.cpu_group)
        peers_data = [wext.raw_open_ipc(handles[r][0]) for r in peers]
        peers_flags = [wext.raw_open_ipc(handles[r][1]) for r in peers]
        ctrl = torch.zeros(8, dtype=torch.int32, device=dev)
        timeout = torch.zeros(1, dtype=torch.int32, device=dev)

        _POOL = dict(
            ws=2,
            rank=rank,
            pool_H=MAX_WIDTH,
            m_max=mm,
            m_max_oneshot=mm1,
            data=data,
            flags=flags,
            peers_data=peers_data,
            peers_flags=peers_flags,
            ctrl=ctrl,
            timeout=timeout,
            handles=handles,
            wide_ext=wext,
        )
    return _POOL


def get_or_init_shared_pool() -> dict[str, Any] | None:
    if _POOL is not None:
        return _POOL
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if tp.world_size not in (2, 4):
            return None
        return _ensure_shared_pool(tp)
    except Exception:
        return None


def _init_width(H: int) -> dict[str, Any] | None:
    if H in _STATES:
        return _STATES[H]
    if H in _DISABLED:
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        ws, rank = tp.world_size, tp.rank_in_group
        if ws not in (2, 4):
            _DISABLED.add(H)
            return None
        comm = getattr(tp.device_communicator, "pynccl_comm", None)
        if comm is None or comm.disabled:
            _DISABLED.add(H)
            return None

        pool = _ensure_shared_pool(tp)
        dev = torch.cuda.current_device()

        if ws == 2:
            st = dict(pool, H=H, orders={})
            cap = min(max(oneshot_max_rows(), max_rows()), st["m_max_oneshot"])
            ok_cnt = 0
            for m in range(1, cap + 1):
                g = torch.Generator(device=torch.device("cuda", dev)).manual_seed(1009 * m + rank)
                x = torch.randn((m, H), dtype=torch.bfloat16, device=dev, generator=g)
                ref = comm.all_reduce(x).view(torch.int16)
                got = _run_internal_tp2(st, x).view(torch.int16)
                if torch.equal(got, ref):
                    ok_cnt += 1
            every: list = [None] * ws
            dist.all_gather_object(every, ok_cnt == cap, group=tp.cpu_group)
            if not all(every):
                raise RuntimeError(f"TP2 P2P AR H={H} parity failed ({ok_cnt}/{cap})")
            _STATES[H] = st
            if rank == 0:
                logger.info(
                    "vllm-moet sm_120 TP2 P2P AR H=%d ready: %d/%d sizes bit-exact vs NCCL (max<=%d, pdl=%d)",
                    H,
                    ok_cnt,
                    cap,
                    cap,
                    int(pdl_enabled()),
                )
            return st

        ext = build_for_width(H)
        st = dict(pool, H=H, ext=ext, orders={})
        cap = min(max(oneshot_max_rows(), max_rows()), st["m_max"])
        sizes = list(range(1, cap + 1))
        raw_orders = _nccl_order_tables(comm.all_reduce, rank, dev, H, sizes)
        good = []
        for m, ord_t in raw_orders.items():
            g = torch.Generator(device=torch.device("cuda", dev)).manual_seed(1009 * m + rank)
            x = torch.randn((m, H), dtype=torch.bfloat16, device=dev, generator=g)
            ref = comm.all_reduce(x).view(torch.int16)
            hows = ("oneshot", "twoshot") if m <= st["m_max_oneshot"] else ("twoshot",)
            if all(torch.equal(_run_internal_tp4(st, x, ord_t, how).view(torch.int16), ref) for how in hows):
                good.append(m)
        every = [None] * ws
        dist.all_gather_object(every, good, group=tp.cpu_group)
        keep = set(good).intersection(*map(set, every))
        st["orders"] = {m: raw_orders[m] for m in sorted(keep)}
        _STATES[H] = st
        if rank == 0:
            logger.info(
                "vllm-moet sm_120 P2P AR H=%d ready: %d/%d sizes bit-exact vs NCCL (oneshot<=%d, max<=%d, w2=%d, pdl=%d, xor=%d)",
                H,
                len(st["orders"]),
                len(sizes),
                oneshot_max_rows(),
                max_rows(),
                int(twoshot_w2_enabled()),
                int(pdl_enabled()),
                xor_enabled(),
            )
        return st
    except Exception as exc:  # noqa: BLE001
        logger.warning("vllm-moet sm_120 P2P AR H=%d init failed, falling back to NCCL: %r", H, exc)
        _DISABLED.add(H)
        return None


def try_all_reduce(x: torch.Tensor) -> torch.Tensor | None:
    if not enabled() or not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim != 2:
        return None
    H = int(x.shape[1])
    if H not in SUPPORTED_WIDTHS:
        return None
    st = _init_width(H)
    if st is None:
        return None
    how = _mode_for(st, x)
    if how == "nccl":
        return None
    if how == "tp2":
        return _run_internal_tp2(st, x.contiguous())
    return _run_internal_tp4(st, x.contiguous(), st["orders"][x.shape[0]], how)
