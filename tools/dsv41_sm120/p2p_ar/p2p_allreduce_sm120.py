"""vllm-moet sm_120: one-shot push all-reduce over PCIe P2P for the decode-sized TP4 all-reduces of DeepSeek-V4.1.

Replaces NCCL's ring all-reduce ([M, 5120] bf16, M <= VLLM_MOET_P2P_AR_MAX_ROWS) inside the decode graphs with one
phased push kernel (one peer at a time - the platform serialises writes to different peers) and one consumer kernel
that adds the 4 contributions in NCCL's own order with NCCL's bf16 rounding after every add, so the result has NCCL's
bits. That order depends on the element's position (ring chunks, channels, protocol steps); it is measured once at
start-up on the TP group's NCCL communicator for every M (nccl_order_tables) and each M is then checked against NCCL
on random data - an M that does not reproduce NCCL bit for bit stays on NCCL. Larger M and every other shape fall back
to the TP group's all-reduce.

Switches: VLLM_MOET_P2P_AR=1 enables it (default off), VLLM_MOET_P2P_AR_MAX_ROWS (16), VLLM_MOET_P2P_AR_DIR (this
directory; the CUDA source p2p_allreduce_v3.cu lives next to this file), TORCH_EXTENSIONS_DIR for the build cache,
VLLM_MOET_P2P_AR_H (row width the kernels are compiled for: 5120 = DeepSeek-V4.1-Flash, the default and the extension
name the shipped images cache; 4096 = GLM-5.3-Flash, built as p2p_allreduce_sm120_h4096 with -DP2P_AR_H=4096).

The first call is collective (IPC handle exchange over the TP group's CPU group) and must happen at the same point on
every rank - it does, because every rank reaches the first boundary all-reduce of the first forward together, and the
decision whether the fast path applies depends only on the tensor shape, which is identical across TP ranks.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger("vllm.moet.p2p_allreduce_sm120")  # under vLLM's logger: its handler shows INFO

H = int(os.environ.get("VLLM_MOET_P2P_AR_H", "5120"))
if H % 128 != 0 or H <= 0:
    raise ValueError(f"VLLM_MOET_P2P_AR_H={H}: the kernels need a multiple of 128 (H/16 threads per row, H/32 per slice)")
NSLOTS = 4
# Rows the symmetric buffers hold (and the NCCL order tables cover); the kernels take it at runtime. 64 = the DeepSeek
# decode shapes; a dense TP4 model at k = 7 and 32 requests all-reduces [256, H] per step (VLLM_MOET_P2P_AR_M_MAX=256,
# with VLLM_MOET_P2P_AR_MAX_ROWS raised alongside). Two-shot buffer: NSLOTS * 4 * M_MAX * H * 2 bytes (10 MiB at 64,
# 20 MiB at 128, 40 MiB at 256 for H = 5120); one-shot buffer is sized only to max(oneshot, fused, 16) rows.
M_MAX = int(os.environ.get("VLLM_MOET_P2P_AR_M_MAX", "64"))
if M_MAX <= 0:
    raise ValueError(f"VLLM_MOET_P2P_AR_M_MAX={M_MAX}: needs a positive row count")
_state: dict | None = None
_disabled_reason: str | None = None


def _guard_not_vmm_compressed(tensor_or_ptr, context: str) -> None:
    """Fail-closed guard against SM120 PCIe P2P over `CU_MEM_ALLOCATION_COMP_GENERIC = 1`.

    On RTX PRO 6000 (sm_120), `cuMemSetAccess` with a remote PCIe peer on a `COMP_GENERIC=1`
    VMM allocation silently returns `CUDA_SUCCESS (0)`, then the first peer P2P load faults
    with `CUDA_ERROR_ILLEGAL_ADDRESS (700)` and poisons the CUDA context. Zero overhead when
    `vmm_compress_sm120` is not loaded in the process.
    """
    import sys

    vmm = sys.modules.get("vmm_compress_sm120")
    if vmm is None:
        return
    guard = getattr(vmm, "assert_not_vmm_compressed_for_p2p", None)
    if guard is not None:
        guard(tensor_or_ptr, context=context)


def enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AR", "0") == "1"


def stream_memops_caps(device: int = 0) -> dict[str, bool]:
    """Query CUDA StreamMemOPs v1 (attr 92, unlocked by NVreg_EnableStreamMemOPs=1) and
    v2 (attr 122, available on stock 610.43.02). Note: p2p_ar replays inside captured decode
    CUDA graphs with advancing device seq counters, so in-kernel spin remains its default;
    v2 zero-SM cuStreamWaitValue32_v2 is wired opt-in in p2p_rs (eager prefill)."""
    import ctypes

    cu = ctypes.CDLL("libcuda.so.1")
    cu.cuInit(0)
    out = {}
    for k, aid in (("v1", 92), ("v2", 122)):
        val = ctypes.c_int(0)
        rc = cu.cuDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(aid), ctypes.c_int(device))
        out[k] = (rc == 0 and val.value == 1)
    return out


def oneshot_max_rows() -> int:
    """Rows up to which the one-shot push is used (default 0: measured neutral against NCCL at C1, so NCCL keeps the bits)."""
    return int(os.environ.get("VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS", "0"))


def max_rows() -> int:
    """Rows up to which the two-shot (reduce-scatter + all-gather) push is used above the one-shot range (<= M_MAX)."""
    return min(int(os.environ.get("VLLM_MOET_P2P_AR_MAX_ROWS", "64")), M_MAX)


def xor_enabled() -> int:
    """Use 1-to-1 XOR peer rotation (rank ^ (p+1)) to eliminate 3-to-1 PCIe fan-in (default 0)."""
    v = os.environ.get("VLLM_MOET_P2P_XOR")
    if v is None:
        v = os.environ.get("VLLM_MOET_P2P_AR_XOR", "0")
    return 1 if v == "1" else 0


def ar_ctas() -> int:
    return int(os.environ.get("VLLM_MOET_P2P_AR_CTAS", "64"))


def ag_ctas() -> int:
    return int(os.environ.get("VLLM_MOET_P2P_AG_CTAS", "64"))


def ag_multi_cta_enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AG_MULTI_CTA", "0") == "1"


def topksum_push_enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_TOPKSUM_PUSH", "0") == "1"


def pdl_enabled() -> bool:
    return os.environ.get("VLLM_MOET_P2P_AR_PDL", "0") == "1"


def push_ctas() -> int:
    v = os.environ.get("VLLM_MOET_P2P_PUSH_CTAS", "")
    return int(v) if v else ar_ctas()


def twoshot_w2_enabled() -> bool:
    """Gate Wave-2 SM120 two-shot PDL+XOR+contiguous-slice path (default 1 when PDL/XOR is enabled; 0 forces legacy cyclic two-shot)."""
    return os.environ.get("VLLM_MOET_P2P_AR_TWOSHOT_W2", "1") != "0"


def trap_on_timeout_enabled() -> bool:
    """Fail closed with __trap() if a peer flag spin-wait times out (default 1 = on; 0 = diagnostic break without trap)."""
    return os.environ.get("VLLM_MOET_P2P_AR_TRAP_ON_TIMEOUT", "1") != "0"


def twoshot_ctas() -> int:
    """Max CTAs/dest for two-shot all-reduce (0 = auto-tuned by slice bytes when Wave-2 is enabled, 64 on legacy path)."""
    return int(os.environ.get("VLLM_MOET_P2P_TWOSHOT_CTAS", "0"))


def _oneshot_buffer_rows() -> int:
    """Row capacity of the one-shot symmetric buffer `data` (<= M_MAX). Keeps VRAM overhead < 32 MiB/rank
    even when `M_MAX = 256` for large-batch two-shot all-reduce."""
    return min(M_MAX, max(oneshot_max_rows(), fused_max_rows(), 16))


def _gather_cpr(m: int, row_chunks: int) -> int:
    if not ag_multi_cta_enabled():
        return 1
    cpr = max(1, (row_chunks + 255) // 256)
    return max(1, min(16, cpr, 128 // max(1, m)))


def _build():
    from torch.utils.cpp_extension import load

    here = os.path.dirname(os.path.abspath(__file__))
    # H = 5120 keeps the name and flags the shipped DeepSeek images have cached; other widths get their own extension
    name, flags = "p2p_allreduce_sm120", ["-O3", "-gencode=arch=compute_120a,code=sm_120a"]
    if H != 5120:
        name, flags = f"p2p_allreduce_sm120_h{H}", flags + [f"-DP2P_AR_H={H}"]
    if not trap_on_timeout_enabled():
        name, flags = f"{name}_notrap", flags + ["-DP2P_AR_TRAP_ON_TIMEOUT=0"]
    return load(
        name=name,
        sources=[os.path.join(here, "p2p_allreduce_sm120.cu")],
        extra_cuda_cflags=flags,
        verbose=False,
    )


_POPC = (0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4)
_LOW = (0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0)  # lowest set bit of a 4-bit mask
_HIGH = (0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)  # highest set bit


def nccl_order_tables(nccl_all_reduce, rank: int, device, sizes) -> dict[int, torch.Tensor]:
    """NCCL's summation order for every 8 consecutive elements of an [m, H] bf16 all-reduce, per m in sizes: a uint8
    [m * H / 8] tensor, r0 | r1 << 2 | r2 << 4 | r3 << 6 for ((x_r0 + x_r1) + x_r2) + x_r3 with a bf16 rounding per add
    (what the kernels add up). Collective: every rank calls it with the same sizes. An m whose sums are not such
    chains, the same for the 8 elements of a group, is left out.

    Rank r holds 1.0 and the others s: with s = 2^-9 the result is 1 + 2^-7 exactly where 1.0 is added last
    (2^-8 + 2^-9 + 1 rounds up, 1 + 2^-9 and the tie 1 + 2^-8 round to 1), with s = 3 * 2^-10 where it is added third
    or last. Which of the first two comes first does not change the bits.
    """
    sizes_list = list(sizes)
    if not sizes_list:
        return {}
    popc, low, high = (torch.tensor(t, dtype=torch.int32, device=device) for t in (_POPC, _LOW, _HIGH))
    hit = torch.tensor(1.0 + 2.0 ** -7, dtype=torch.bfloat16, device=device)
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
            for s, mask in ((2.0 ** -9, last), (3 * 2.0 ** -10, late)):
                x.fill_(1.0 if rank == r else s)
                mask |= (nccl_all_reduce(x) == hit).int() << r
        first = 15 ^ late
        ok = (popc[last] == 1) & (popc[late] == 2) & ((late & last) == last)
        code = low[first] | (high[first] << 2) | (low[late ^ last] << 4) | (low[last] << 6)
        code = code.view(-1, 8)
        if bool((ok.all() & (code == code[:, :1]).all()).item()):
            tables[m] = code[:, 0].to(torch.uint8).contiguous()
    return tables


def _init() -> dict | None:
    """Collective over the TP group: allocate the symmetric buffers and exchange IPC handles."""
    global _state, _disabled_reason
    if _state is not None or _disabled_reason is not None:
        return _state
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        ws, rank = tp.world_size, tp.rank_in_group
        if ws != 4:
            _disabled_reason = f"tp_size={ws} (needs 4)"
            return None
        ext = _build()
        dev = torch.cuda.current_device()
        m_max_oneshot = _oneshot_buffer_rows()
        data = ext.alloc_shared(NSLOTS * 4 * m_max_oneshot * H * 2)
        flags = ext.alloc_shared(NSLOTS * 4 * 32 * 4)
        _guard_not_vmm_compressed(data, "p2p_ar._init(data)")
        _guard_not_vmm_compressed(flags, "p2p_ar._init(flags)")
        handles: list = [None] * ws
        dist.all_gather_object(handles, (ext.ipc_handle(data), ext.ipc_handle(flags)), group=tp.cpu_group)
        peers = [r for r in range(ws) if r != rank]
        peers_data = [ext.ipc_open(handles[r][0]) for r in peers]
        peers_flags = [ext.ipc_open(handles[r][1]) for r in peers]
        ctrl = torch.zeros(8, dtype=torch.int32, device=dev)
        timeout = torch.zeros(1, dtype=torch.int32, device=dev)
        # all-gather buffers (64 KB rows x 64 x 4 sources x 4 slots = 64 MB: the lm_head's 32,320-wide bf16 logits) with
        # their own flags and counters
        gdata = ext.alloc_shared(NSLOTS * 4 * 64 * 4096 * 16)
        gflags = ext.alloc_shared(NSLOTS * 4 * 32 * 4)
        _guard_not_vmm_compressed(gdata, "p2p_ar._init(gdata)")
        _guard_not_vmm_compressed(gflags, "p2p_ar._init(gflags)")
        ghandles: list = [None] * ws
        dist.all_gather_object(ghandles, (ext.ipc_handle(gdata), ext.ipc_handle(gflags)), group=tp.cpu_group)
        gpeers_data = [ext.ipc_open(ghandles[r][0]) for r in peers]
        gpeers_flags = [ext.ipc_open(ghandles[r][1]) for r in peers]
        gctrl = torch.zeros(8, dtype=torch.int32, device=dev)
        # two-shot buffers (own slots and flags: a one-shot all-reduce of another shape in the same step must not alias)
        data2 = ext.alloc_shared(NSLOTS * 4 * M_MAX * H * 2)
        flags2 = ext.alloc_shared(NSLOTS * 4 * 32 * 4)
        _guard_not_vmm_compressed(data2, "p2p_ar._init(data2)")
        _guard_not_vmm_compressed(flags2, "p2p_ar._init(flags2)")
        h2: list = [None] * ws
        dist.all_gather_object(h2, (ext.ipc_handle(data2), ext.ipc_handle(flags2)), group=tp.cpu_group)
        peers_data2 = [ext.ipc_open(h2[r][0]) for r in peers]
        peers_flags2 = [ext.ipc_open(h2[r][1]) for r in peers]
        ctrl2 = torch.zeros(8, dtype=torch.int32, device=dev)
        _state = dict(ext=ext, rank=rank, m_max_oneshot=m_max_oneshot, data=data, flags=flags, peers_data=peers_data,
                      peers_flags=peers_flags, ctrl=ctrl, timeout=timeout, handles=handles, gdata=gdata, gflags=gflags,
                      gpeers_data=gpeers_data, gpeers_flags=gpeers_flags, gctrl=gctrl, data2=data2, flags2=flags2,
                      peers_data2=peers_data2, peers_flags2=peers_flags2, ctrl2=ctrl2, orders={}, pre_pushed=None)
        _state["orders"] = _measure_orders(tp, rank)
        kept = sorted(_state["orders"])
        span = ("none" if not kept else f"{kept[0]}-{kept[-1]}" if len(kept) == kept[-1] - kept[0] + 1 else str(kept))
        w2 = twoshot_w2_enabled()
        tw_pdl = int(w2 and pdl_enabled())
        tw_xor = xor_enabled() if w2 else 0
        tw_ctas = twoshot_ctas() if w2 else 64
        logger.info("vllm-moet sm_120 P2P all-reduce: rank %d of %d, NCCL's summation order reproduced for %d of %d row "
                    "counts (%s); one-shot push for M <= %d rows (buf=%d), two-shot (reduce-scatter + all-gather) up to %d rows "
                    "(twoshot_w2=%d, twoshot_pdl=%d, twoshot_xor=%d, twoshot_ctas=%d), NCCL otherwise (VLLM_MOET_P2P_AR=0 turns it off)",
                    rank, ws, len(kept), M_MAX, span, min(oneshot_max_rows(), m_max_oneshot), m_max_oneshot, max_rows(),
                    int(w2), tw_pdl, tw_xor, tw_ctas)
        return _state
    except Exception as exc:  # noqa: BLE001
        _state = None
        _disabled_reason = repr(exc)
        logger.warning("vllm-moet sm_120 P2P all-reduce unavailable, NCCL stays: %r", exc)
        return None


def _run(st: dict, x: torch.Tensor, order: torch.Tensor, how: str, out: torch.Tensor | None = None) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(x)
    _guard_not_vmm_compressed(x, "p2p_ar._run(x)")
    _guard_not_vmm_compressed(out, "p2p_ar._run(out)")
    ext = st["ext"]
    w2 = twoshot_w2_enabled()
    pdl = pdl_enabled()
    ux = xor_enabled()
    if how == "oneshot":
        m_max_os = st.get("m_max_oneshot", M_MAX)
        ext.push(x, m_max_os, st["rank"], st["peers_data"], st["peers_flags"], st["ctrl"], push_ctas(), ux, pdl)
        ext.wait_reduce(x, st["rank"], m_max_os, st["data"], st["flags"], st["ctrl"], order, out, None, None, None, 0.0,
                        st["timeout"], w2 and pdl)
    else:
        if w2:
            ext.all_reduce_twoshot(x, out, M_MAX, st["rank"], st["data2"], st["flags2"], st["peers_data2"], st["peers_flags2"],
                                   st["ctrl2"], order, st["timeout"], twoshot_ctas(), ux, pdl)
        else:
            ext.all_reduce_twoshot(x, out, M_MAX, st["rank"], st["data2"], st["flags2"], st["peers_data2"], st["peers_flags2"],
                                   st["ctrl2"], order, st["timeout"], 64, 0, False)
    return out


def _measure_orders(tp, rank: int) -> dict[int, torch.Tensor]:
    """NCCL's order for M = 1..M_MAX (nccl_order_tables) on the TP group's NCCL communicator - the one the decode graphs
    capture - then, per M, the applicable P2P path(s) against NCCL's on random data. Kept: the M that every rank
    reproduced bit for bit (the same set on every rank, so all ranks take the same path)."""
    import torch.distributed as dist

    comm = getattr(tp.device_communicator, "pynccl_comm", None)
    if comm is None or comm.disabled or torch.cuda.is_current_stream_capturing():
        logger.warning("vllm-moet sm_120 P2P all-reduce: NCCL's order cannot be measured here (no PyNccl communicator or "
                       "inside a graph capture), NCCL stays")
        return {}
    dev = torch.cuda.current_device()
    tables = nccl_order_tables(comm.all_reduce, rank, dev, range(1, M_MAX + 1))
    m_max_os = _state.get("m_max_oneshot", M_MAX)
    good = []
    for m, order in tables.items():
        g = torch.Generator(device=torch.device("cuda", dev)).manual_seed(1009 * m + rank)
        x = torch.randn(m, H, generator=g, device=dev).to(torch.bfloat16)
        ref = comm.all_reduce(x).view(torch.int16)
        hows = ("oneshot", "twoshot") if m <= m_max_os else ("twoshot",)
        if all(torch.equal(_run(_state, x, order, how).view(torch.int16), ref) for how in hows):
            good.append(m)
    every: list = [None] * tp.world_size
    dist.all_gather_object(every, good, group=tp.cpu_group)
    keep = set(good).intersection(*map(set, every))
    return {m: tables[m] for m in sorted(keep)}


def mode(x: torch.Tensor) -> str:
    """'oneshot', 'twoshot' or 'nccl' for this tensor (shape-only decision, identical on every TP rank)."""
    if not (x.dim() == 2 and x.shape[1] == H and x.dtype == torch.bfloat16 and x.is_cuda):
        return "nccl"
    m = x.shape[0]
    if _state is None or m not in _state["orders"]:
        return "nccl"
    if 0 < m <= min(oneshot_max_rows(), _state.get("m_max_oneshot", M_MAX)):
        return "oneshot"
    if 0 < m <= min(max_rows(), M_MAX):
        return "twoshot"
    return "nccl"


def applicable(x: torch.Tensor) -> bool:
    return mode(x) != "nccl"


def topksum_push(
    route_output: torch.Tensor,
    route_ids: torch.Tensor,
    shared: torch.Tensor,
    output: torch.Tensor,
    m: int,
    num_topk: int,
    k: int,
) -> bool:
    """Fused MoE topk-sum + shared add + Phase-0 P2P push (non-collective: requires _state initialized)."""
    st = _state
    if st is None or not enabled() or not topksum_push_enabled():
        return False
    if st["pre_pushed"] is not None:
        return False
    m_max_os = st.get("m_max_oneshot", M_MAX)
    max_m = min(max(oneshot_max_rows(), fused_max_rows()), m_max_os)
    if (
        k != H
        or not (0 < m <= max_m)
        or m not in st["orders"]
        or not (1 <= num_topk <= 8)
        or (shared.stride(0) % 8) != 0
        or (shared.data_ptr() % 16) != 0
        or (output.data_ptr() % 16) != 0
        or (route_output.data_ptr() % 16) != 0
    ):
        return False
    _guard_not_vmm_compressed(output, "p2p_ar.topksum_push(output)")
    st["ext"].topksum_push(
        route_output, route_ids, shared, output, num_topk,
        m_max_os, st["rank"], st["peers_data"], st["peers_flags"], st["ctrl"], ar_ctas(), xor_enabled(), pdl_enabled(),
    )
    st["pre_pushed"] = (output.data_ptr(), m)
    return True


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    """TP all-reduce of x: the P2P fast path when applicable, otherwise the TP group's all-reduce."""
    from vllm.distributed.parallel_state import get_tp_group

    st = _init() if enabled() else None
    if st is not None and st["pre_pushed"] is not None:
        pp_ptr, pp_m = st["pre_pushed"]
        if pp_ptr != x.data_ptr() or pp_m != x.shape[0]:
            st["pre_pushed"] = None
            raise RuntimeError(
                f"p2p_allreduce_sm120: unconsumed topksum_push ({pp_ptr:#x}, m={pp_m}) before all_reduce({x.data_ptr():#x}, shape={tuple(x.shape)})"
            )
        st["pre_pushed"] = None
        out = torch.empty_like(x)
        m_max_os = st.get("m_max_oneshot", M_MAX)
        st["ext"].wait_reduce(
            x, st["rank"], m_max_os, st["data"], st["flags"], st["ctrl"],
            st["orders"][pp_m], out, None, None, None, 0.0, st["timeout"], twoshot_w2_enabled() and pdl_enabled(),
        )
        return out
    how = mode(x) if st is not None else "nccl"
    if how == "nccl":
        return get_tp_group().all_reduce(x)
    _guard_not_vmm_compressed(x, "p2p_ar.all_reduce(x)")
    x = x.contiguous()
    return _run(st, x, st["orders"][x.shape[0]], how)


def fused_max_rows() -> int:
    """Rows up to which the one-shot push feeds the boundary kernel's fused consumer (step 24; default 0 = off)."""
    return int(os.environ.get("VLLM_MOET_P2P_AR_FUSED_MAX_ROWS", "0"))


def push_for_fused(x: torch.Tensor) -> dict | None:
    """Issue the one-shot push of x (this rank's partial) for a consumer fused into the next kernel; returns the
    buffers that consumer needs (data, flags, ctrl, rank, m_max, order) or None when the fused path does not apply."""
    st = _init() if enabled() else None
    if st is None:
        return None
    m_max_os = st.get("m_max_oneshot", M_MAX)
    if st["pre_pushed"] is not None:
        pp_ptr, pp_m = st["pre_pushed"]
        if pp_ptr != x.data_ptr() or pp_m != x.shape[0]:
            st["pre_pushed"] = None
            raise RuntimeError(
                f"p2p_allreduce_sm120: unconsumed topksum_push ({pp_ptr:#x}, m={pp_m}) before push_for_fused({x.data_ptr():#x}, shape={tuple(x.shape)})"
            )
        if 0 < x.shape[0] <= min(fused_max_rows(), m_max_os) and x.shape[0] in st["orders"]:
            st["pre_pushed"] = None
            return dict(data=st["data"], flags=st["flags"], ctrl=st["ctrl"], rank=st["rank"], m_max=m_max_os,
                        order=st["orders"][x.shape[0]], x=x)
        return None
    if not (x.dim() == 2 and x.shape[1] == H and x.dtype == torch.bfloat16 and x.is_cuda
            and 0 < x.shape[0] <= min(fused_max_rows(), m_max_os) and x.shape[0] in st["orders"]):
        return None
    _guard_not_vmm_compressed(x, "p2p_ar.push_for_fused(x)")
    x = x.contiguous()
    st["ext"].push(x, m_max_os, st["rank"], st["peers_data"], st["peers_flags"], st["ctrl"], push_ctas(), xor_enabled(), pdl_enabled())
    return dict(data=st["data"], flags=st["flags"], ctrl=st["ctrl"], rank=st["rank"], m_max=m_max_os,
                order=st["orders"][x.shape[0]], x=x)


def gather_applicable(x: torch.Tensor) -> bool:
    if not (x.dim() == 2 and x.is_cuda and 0 < x.shape[0] <= 64):
        return False
    row_bytes = x.shape[1] * x.element_size()
    return row_bytes % 16 == 0 and row_bytes <= 4096 * 16


def all_gather(x: torch.Tensor) -> torch.Tensor:
    """TP all-gather of x along the last dim (bit-exact): the P2P fast path when applicable, else the TP group's."""
    from vllm.distributed.parallel_state import get_tp_group

    st = _init() if enabled() else None
    if st is None or not gather_applicable(x):
        return get_tp_group().all_gather(x, dim=-1)
    _guard_not_vmm_compressed(x, "p2p_ar.all_gather(x)")
    x = x.contiguous()
    out = torch.empty((x.shape[0], 4 * x.shape[1]), dtype=x.dtype, device=x.device)
    ext = st["ext"]
    row_chunks = (x.shape[1] * x.element_size()) // 16
    ext.gather_push(x, st["rank"], st["gpeers_data"], st["gpeers_flags"], st["gctrl"], ag_ctas(), xor_enabled())
    ext.wait_gather(x, st["rank"], st["gdata"], st["gflags"], st["gctrl"], out, st["timeout"],
                    _gather_cpr(x.shape[0], row_chunks))
    return out


def recommend_tp4_pcie_regime(nbytes: int) -> str:
    """RD12 Front FF certified 4-regime TP=4 PCIe Gen5 AllReduce dispatch selector (SM120).

      - `<= 4 KiB`: `direct_1shot_naive` (`10.06 us`, below write-combining burst collapse)
      - `<= 64 KiB` (`16-64 KiB`, e.g. `M=2..6 @ H=5120`): `direct_3phase_single_aperture`
        (`10.88-16.90 us`, `2.74-5.95x` vs Naive, `1.32-1.66x` faster vs fastest NCCL `SYS_AUTO`)
      - `< 16 MiB` (`256 KiB-4 MiB`, e.g. `M=26..400 @ H=5120`): `sym2shot_rsag_stg`
        (`28.65-75.76 us`, `13.98-21.34x` vs Naive, `1.13-1.59x` vs `SYS_AUTO`)
      - `>= 16 MiB`: `asym3cycle_handoff_ce` (`37.48-38.64 GB/s`, `+36.8-40.9%` BW & `-40-42%`
        4-GPU energy vs best rescued NCCL `USE_CUDA_MEMCPY=1 + BUFFSIZE=16M`)
    """
    if nbytes <= 4 * 1024:
        return "direct_1shot_naive"
    if nbytes <= 64 * 1024:
        return "direct_3phase_single_aperture"
    if nbytes < 16 * 1024 * 1024:
        return "sym2shot_rsag_stg"
    return "asym3cycle_handoff_ce"


def validate_nccl_p2p_pcie_env(env: dict[str, str] | None = None) -> None:
    """Fail closed if both NCCL_P2P_USE_CUDA_MEMCPY=1 and NCCL_P2P_READ_ENABLE=1 are set (RD12 FF-1).

    In NCCL 2.30.7, combining both flags crashes immediately with `ncclInternalError: Internal check failed`.
    """
    env_map = os.environ if env is None else env
    use_mc = str(env_map.get("NCCL_P2P_USE_CUDA_MEMCPY", "0")).strip().lower() in ("1", "true", "yes", "on")
    rd_en = str(env_map.get("NCCL_P2P_READ_ENABLE", "0")).strip().lower() in ("1", "true", "yes", "on")
    if use_mc and rd_en:
        raise ValueError(
            "NCCL 2.30.7 forbids NCCL_P2P_USE_CUDA_MEMCPY=1 + NCCL_P2P_READ_ENABLE=1 simultaneously "
            "(crashes with ncclInternalError); pick READ_ENABLE=1 (A2A/Tree) or USE_CUDA_MEMCPY=1 + BUFFSIZE=16M (AR)."
        )


def timeouts() -> int:
    """Number of flag-wait timeouts seen so far (debug; synchronises)."""
    return int(_state["timeout"].item()) if _state else 0
