"""Runtime integration of ce_comm_v2 (Skew-Tolerant Chunked Ring Copy-Engine Collectives) for PREFILL_PIPE=2!

Live-switchable via /dev/shm/vllm_moet_ab.json key "PREFILL_PIPE_CE_COMM_V2" (or env VLLM_MOET_PREFILL_PIPE_CE_COMM_V2):
  0 = NCCL baseline (default)
  1 = V2_ring_K4  (RS + 0-SM AG, true ring K=4, 16 CTA high-prio add2)
  2 = V2_ring_K8  (RS + 0-SM AG, true ring K=8, 16 CTA high-prio add2)
  3 = V2_synced   (RS + 0-SM AG, CE entry-barrier direct, 64 CTA high-prio reduce)
  4 = HYBRID      (NCCL RS + V2_ring_K4 0-SM Ring AG ONLY)
  5 = V2_ring_K2  (RS + 0-SM AG, true ring K=2, 16 CTA high-prio add2)

Drops straight into vllm.v1.worker.moet_device_comm's exact interface (reduce_scatter, all_gather,
all_gather_many, all_gatherv) when VLLM_MOET_PREFILL_PIPE_DEVICE_COMM=1!
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import torch

logger = logging.getLogger("vllm.vllm_moet.ce_comm_v2")
_INIT_LOCK = threading.Lock()

NSRC = 4
_POPC = (0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4)
_LOW = (0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0)
_HIGH = (0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3)

_RT = {"on": None, "val": None, "next_poll": 0.0, "sig": None}


def ce_v2_mode() -> int:
    rt = _RT
    if rt["val"] is None:
        rt["val"] = int(os.environ.get("VLLM_MOET_PREFILL_PIPE_CE_COMM_V2", "0"))
    if rt["on"] is None:
        rt["on"] = os.environ.get("VLLM_MOET_RUNTIME_AB", "0") == "1"
    if not rt["on"]:
        return rt["val"]
    now = time.monotonic()
    if now < rt["next_poll"]:
        return rt["val"]
    rt["next_poll"] = now + 0.1
    path = os.environ.get("VLLM_MOET_RUNTIME_AB_FILE", "/dev/shm/vllm_moet_ab.json")
    try:
        st = os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
        if sig != rt["sig"]:
            rt["sig"] = sig
            with open(path, encoding="utf-8") as f:
                vals = json.load(f)
            if isinstance(vals, dict) and "PREFILL_PIPE_CE_COMM_V2" in vals:
                v = int(vals["PREFILL_PIPE_CE_COMM_V2"])
                if 0 <= v <= 5 and v != rt["val"]:
                    dev = torch.cuda.current_device() if torch.cuda.is_available() else "?"
                    print(
                        f"[vllm-moet ce_comm_v2, device {dev}] runtime A/B: PREFILL_PIPE_CE_COMM_V2 {rt['val']} -> {v}",
                        file=sys.stderr, flush=True,
                    )
                    rt["val"] = v
    except Exception:
        pass
    return rt["val"]


def _ext():
    from torch.utils.cpp_extension import load
    here = Path(__file__).resolve().parent
    src = here / "moet_ce_comm_v2_sm120.cu"
    if not src.exists():
        src = Path("/opt/vllm-moet/dsv41_sm120/sp_pipeline/moet_ce_comm_v2_sm120.cu")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0a"
    return load(
        name="vllm_moet_ce_comm_v2_sm120",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a"],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _pipe():
    from vllm.v1.worker import moet_prefill_pipe
    return moet_prefill_pipe


def _group_in_phase():
    g = _pipe().current_group()
    if g is None or g.step is None or not g.step.pipelined or not g.phase_open:
        return None
    return g


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class _State:
    def __init__(self) -> None:
        self.ext = None
        self.rank = 0
        self.slot_bytes = 0
        self.arena_bytes = 0
        self.ag_only = False
        self.warned_ag_only_rs = False
        self.ring = [0, 1, 2, 3]
        self.ring_uniform = False
        self.tables: dict[tuple[int, int], torch.Tensor | None] = {}
        self.pseq = [0, 0]
        self.cur_pseq = [-1, -1]
        self.cur_mode = [0, 0]
        self.ag_index = [0, 0]
        self.arena_cursor = [0, 0]
        self.use: dict[tuple[int, int, int], int] = {}
        self.verified: dict[tuple[str, int, int], int] = {}
        self.trusted: dict[tuple[str, int, int], bool] = {}
        self.stats = {"rs": 0, "ag": 0, "fb": 0, "v_ok": 0, "v_bad": 0}


_STATE: _State | None = None
_INIT_FAILED = False


def _probe_order(rs_fn: Callable[[torch.Tensor], torch.Tensor], rank: int, dev, m: int, h: int):
    popc, low, high = (torch.tensor(t, dtype=torch.int32, device=dev) for t in (_POPC, _LOW, _HIGH))
    hit = torch.tensor(1.0 + 2.0 ** -7, dtype=torch.bfloat16, device=dev)
    c = m // 4
    last = torch.zeros(c * h, dtype=torch.int32, device=dev)
    late = torch.zeros(c * h, dtype=torch.int32, device=dev)
    for r in range(4):
        for s, mask in ((2.0 ** -9, last), (3 * 2.0 ** -10, late)):
            x = torch.full((m, h), 1.0 if rank == r else s, dtype=torch.bfloat16, device=dev)
            out = rs_fn(x)
            mask |= (out.reshape(-1) == hit).int() << r
    first = 15 ^ late
    ok = (popc[last] == 1) & (popc[late] == 2) & ((late & last) == last)
    if not bool(ok.all()):
        return None, None, False
    code = low[first] | (high[first] << 2) | (low[late ^ last] << 4) | (low[last] << 6)
    code4 = code.view(-1, 4)
    if not bool((code4 == code4[:, :1]).all()):
        return None, None, False
    t = code4[:, 0].to(torch.uint8)
    uniform = bool((t == t[0]).all())
    c0 = int(t[0].item())
    seq = [c0 & 3, (c0 >> 2) & 3, (c0 >> 4) & 3, (c0 >> 6) & 3]
    pad = (-t.numel()) % 64
    if pad:
        t = torch.cat([t, torch.zeros(pad, dtype=torch.uint8, device=dev)])
    return t.contiguous(), seq, uniform


def _init(rs_fallback: Callable[[torch.Tensor], torch.Tensor] | None = None) -> _State | None:
    global _STATE, _INIT_FAILED
    if _STATE is not None:
        return _STATE
    if _INIT_FAILED:
        return None
    with _INIT_LOCK:
        if _STATE is not None:
            return _STATE
        if _INIT_FAILED:
            return None
        return _init_locked(rs_fallback)


def _init_locked(rs_fallback: Callable[[torch.Tensor], torch.Tensor] | None = None) -> _State | None:
    global _STATE, _INIT_FAILED
    ext = None
    try:
        import torch.distributed as dist
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        if tp.world_size != NSRC:
            _INIT_FAILED = True
            return None
        rank = tp.rank_in_group
        dev = torch.device("cuda", torch.cuda.current_device())

        # Step 1: Load/build extension with 4-rank collective agreement
        ext_err = None
        try:
            ext = _ext()
        except Exception as exc:
            ext_err = repr(exc)
        ext_errs = [None] * NSRC
        dist.all_gather_object(ext_errs, ext_err, group=tp.cpu_group)
        if any(e is not None for e in ext_errs):
            _INIT_FAILED = True
            print(f"[vllm-moet ce_comm_v2, rank {rank}] ext load failed ({ext_errs}) -> falling back to NCCL", file=sys.stderr, flush=True)
            return None

        # Step 2: Probe NCCL ring order at M=4096, H=5120 (discovers physical PCIe ring topology)
        ring = [0, 1, 2, 3]
        ring_uniform = False
        table_4k = None
        if rs_fallback is not None:
            try:
                table_4k, seq, unif = _probe_order(rs_fallback, rank, dev, 4096, 5120)
            except Exception:
                table_4k, seq, unif = None, None, False
            seqs = [None] * NSRC
            unifs = [None] * NSRC
            dist.all_gather_object(seqs, seq, group=tp.cpu_group)
            dist.all_gather_object(unifs, unif, group=tp.cpu_group)
            if all(unifs) and all(s is not None for s in seqs):
                prev_of = {r: seqs[r][2] for r in range(NSRC)}
                cur = 0
                rev = [0]
                for _ in range(3):
                    cur = prev_of[cur]
                    rev.append(cur)
                if len(set(rev)) == 4 and prev_of[cur] == 0:
                    ring = [rev[0], rev[3], rev[2], rev[1]]
                    ring_uniform = True

        # Step 3: BAR1-safe sizing. In HYBRID (=4) default to ag_only (slot_bytes=0, n_par=1 -> only 2*arena_mb IPC,
        # e.g. 48.3 MiB at ARENA_MB=24 or 32.3 MiB at ARENA_MB=16, fitting inside 256 MiB BAR1!).
        # Set VLLM_MOET_CE_COMM_V2_AG_ONLY=0 to allocate RS slots too (for =1/=2/=3/=5 on 128 GiB BAR1).
        ag_only_env = os.environ.get("VLLM_MOET_CE_COMM_V2_AG_ONLY", "").strip()
        if ag_only_env in ("0", "1"):
            ag_only = ag_only_env == "1"
        else:
            ag_only = ce_v2_mode() == 4
        slot_bytes = 0 if ag_only else (1024 * 5120 * 2)  # 0 in ag_only, 10.49 MB in full RS+AG
        n_par = 1 if ag_only else 2
        default_arena = "24" if ag_only else "48"
        arena_mb = max(16, int(os.environ.get("VLLM_MOET_CE_COMM_V2_ARENA_MB", default_arena)))
        arena_bytes = arena_mb * 1024 * 1024

        reg_err = None
        my_handle = None
        reg_info = None
        try:
            total, flush_ok, rn, rp = ext.init_region(rank, slot_bytes, arena_bytes, ring, n_par)
            my_handle = ext.ipc_handle()
            reg_info = (total, flush_ok, rn, rp)
        except Exception as exc:
            reg_err = repr(exc)
        reg_all = [None] * NSRC
        dist.all_gather_object(reg_all, (reg_err, my_handle), group=tp.cpu_group)
        if any(r[0] is not None for r in reg_all):
            try:
                ext.reset_region()
            except Exception:
                pass
            _INIT_FAILED = True
            errs = [r[0] for r in reg_all if r[0] is not None]
            print(
                f"[vllm-moet ce_comm_v2, rank {rank}] init_region failed (ag_only={ag_only} arena_mb={arena_mb}: {errs}) -> falling back cleanly to NCCL",
                file=sys.stderr, flush=True,
            )
            return None

        # Step 4: Open peer IPC handles with 4-rank collective error check (NEVER deadlock or crash on BAR1 exhaustion!)
        handles = [r[1] for r in reg_all]
        open_err = None
        try:
            for r in range(NSRC):
                ext.open_peer(r, handles[r])
        except Exception as exc:
            open_err = repr(exc)
        open_errs = [None] * NSRC
        dist.all_gather_object(open_errs, open_err, group=tp.cpu_group)
        if any(e is not None for e in open_errs):
            try:
                ext.reset_region()
            except Exception:
                pass
            _INIT_FAILED = True
            errs = [(i, e) for i, e in enumerate(open_errs) if e is not None]
            print(
                f"[vllm-moet ce_comm_v2, rank {rank}] cudaIpcOpenMemHandle failed (ag_only={ag_only} arena_mb={arena_mb} "
                f"ipc={reg_info[0]/1048576:.1f} MiB: {errs}) -> falling back cleanly to NCCL",
                file=sys.stderr, flush=True,
            )
            return None

        dist.barrier(group=tp.cpu_group)
        total, flush_ok, rn, rp = reg_info

        st = _State()
        st.ext = ext
        st.rank = rank
        st.slot_bytes = slot_bytes
        st.arena_bytes = arena_bytes
        st.ag_only = ag_only
        st.ring = ring
        st.ring_uniform = ring_uniform
        if table_4k is not None:
            st.tables[(4096, 5120)] = table_4k
        _STATE = st
        print(
            f"[vllm-moet ce_comm_v2, rank {rank}] init OK: ipc={total/1048576:.1f} MiB "
            f"(ag_only={ag_only} arena_mb={arena_mb} n_par={n_par}) flush_ok={flush_ok} "
            f"ring={ring} uniform={ring_uniform} next={rn} prev={rp}",
            file=sys.stderr, flush=True,
        )
        return st
    except Exception as exc:
        if ext is not None:
            try:
                ext.reset_region()
            except Exception:
                pass
        _INIT_FAILED = True
        print(f"[vllm-moet ce_comm_v2] init FAILED ({exc!r}) -> falling back cleanly to NCCL", file=sys.stderr, flush=True)
        return None


def _table_for(st: _State, m: int, h: int, fallback):
    key = (m, h)
    if key in st.tables:
        return st.tables[key]
    dev = torch.device("cuda", torch.cuda.current_device())
    tbl, _seq, _unif = _probe_order(fallback, st.rank, dev, m, h)
    st.tables[key] = tbl
    return tbl


def _mode_params(mval: int) -> tuple[int, int, int, bool, bool]:
    # Returns (ce_mode, K, rgrid, use_rs, use_ag)
    if mval == 1:
        return (3, 4, 16, True, True)    # V2_ring_K4
    if mval == 2:
        return (3, 8, 16, True, True)    # V2_ring_K8
    if mval == 3:
        return (2, 1, 64, True, True)    # V2_synced
    if mval == 4:
        return (3, 4, 16, False, True)   # HYBRID: NCCL RS + V2_ring_K4 AG
    if mval == 5:
        return (3, 2, 16, True, True)    # V2_ring_K2
    return (0, 1, 0, False, False)


def reduce_scatter(x: torch.Tensor, fallback: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor | None:
    mval = ce_v2_mode()
    if mval == 0:
        if _STATE is not None:
            g = _group_in_phase()
            if g is not None:
                gidx = g.idx & 1
                _STATE.cur_mode[gidx] = 0
                _STATE.cur_pseq[gidx] = -1
        return None
    g = _group_in_phase()
    if g is None or _capturing():
        return None
    st = _init(fallback)
    if st is None:
        return None
    gidx = g.idx & 1
    st.cur_pseq[gidx] = -1
    st.cur_mode[gidx] = mval
    ce_mode, K, rgrid, use_rs, use_ag = _mode_params(mval)
    if use_rs and st.slot_bytes == 0:
        if not st.warned_ag_only_rs:
            st.warned_ag_only_rs = True
            if st.rank == 0:
                print(
                    f"[vllm-moet ce_comm_v2] mode={mval} requested RS but initialized ag_only (slot_bytes=0) -> running HYBRID (NCCL RS + Ring AG)",
                    file=sys.stderr, flush=True,
                )
        use_rs = False

    # For HYBRID mode (mval==4 or ag_only), run NCCL RS without advancing st.pseq (so peer_rs_done stays in lockstep!)
    if not use_rs:
        st.cur_pseq[gidx] = 0
        st.ag_index[gidx] = 0
        st.arena_cursor[gidx] = 0
        return None  # caller runs NCCL RS!

    if x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or x.shape[0] % NSRC or x.shape[1] % 8:
        st.stats["fb"] += 1
        return None
    m, h = x.shape
    c = m // NSRC
    if m < 256 or c * h * 2 > st.slot_bytes or (c * h * 2) % 16 != 0:
        st.stats["fb"] += 1
        return None
    if ce_mode == 3 and not st.ring_uniform:
        ce_mode, K, rgrid = 2, 1, 64
    table = _table_for(st, m, h, fallback)
    if table is None:
        st.stats["fb"] += 1
        return None

    x = x.contiguous()
    out = torch.empty((c, h), dtype=x.dtype, device=x.device)
    comm = torch.cuda.current_stream()
    pseq = st.pseq[gidx]
    st.pseq[gidx] = pseq + 1
    st.cur_pseq[gidx] = pseq
    st.ag_index[gidx] = 0
    st.arena_cursor[gidx] = 0
    use_key = (gidx, pseq & 1, 0)
    st.use[use_key] = st.use.get(use_key, 0) + 1

    st.ext.rs_run(comm.cuda_stream, x, out, table, gidx, pseq, st.use[use_key], ce_mode, K, rgrid, 1)
    st.stats["rs"] += 1

    vkey = ("rs", mval, m)
    if not st.trusted.get(vkey, False):
        ref = fallback(x)
        ok = torch.equal(out.view(torch.int16), ref.view(torch.int16))
        if ok:
            st.stats["v_ok"] += 1
            st.verified[vkey] = st.verified.get(vkey, 0) + 1
            if st.verified[vkey] >= 4:
                st.trusted[vkey] = True
                if st.rank == 0:
                    print(f"[vllm-moet ce_comm_v2] RS mode={mval} M={m} verified 4/4 bit-exact vs NCCL -> live!", file=sys.stderr, flush=True)
        else:
            st.stats["v_bad"] += 1
            print(f"[vllm-moet ce_comm_v2, rank {st.rank}] RS MISMATCH mode={mval} M={m}!", file=sys.stderr, flush=True)
            return ref
    return out


def all_gather_many(ts: list[torch.Tensor], fallback: Callable[[torch.Tensor], torch.Tensor]) -> list[torch.Tensor]:
    g = _group_in_phase()
    st = _STATE
    if g is None or st is None or not ts or len(ts) > 3 or _capturing():
        return [fallback(t) for t in ts]
    gidx = g.idx & 1
    pmode = st.cur_mode[gidx]
    pseq = st.cur_pseq[gidx]
    if pmode == 0 or pseq < 0 or st.ag_index[gidx] >= 4:
        return [fallback(t) for t in ts]
    ce_mode, K, _rgrid, use_rs, use_ag = _mode_params(pmode)
    if st.slot_bytes == 0:
        use_rs = False
    if not use_ag:
        return [fallback(t) for t in ts]

    cur = st.arena_cursor[gidx]
    offs = []
    for t in ts:
        if t.dim() != 2 or not t.is_cuda or t.shape[0] < 64 or (t.shape[1] * t.element_size()) % 16 != 0:
            return [fallback(u) for u in ts]
        nb = NSRC * t.shape[0] * t.shape[1] * t.element_size()
        offs.append(cur)
        cur = (cur + nb + 255) & ~255
    if cur > st.arena_bytes:
        return [fallback(u) for u in ts]

    ts = [t.contiguous() for t in ts]
    slot = 1 + st.ag_index[gidx]
    st.ag_index[gidx] += 1
    st.arena_cursor[gidx] = cur
    par = pseq & 1
    use_key = (gidx, par, slot)
    st.use[use_key] = st.use.get(use_key, 0) + 1
    comm = torch.cuda.current_stream()

    # For HYBRID mode (use_rs == False), NCCL RS already synchronized all 4 ranks before this AG -> check_reuse=0!
    check_reuse = 1 if use_rs else 0
    st.ext.ag_run(comm.cuda_stream, ts, offs, gidx, pseq, slot, st.use[use_key], ce_mode, K, check_reuse)
    st.stats["ag"] += len(ts)
    views = [st.ext.arena_view(gidx, par, off, NSRC * t.shape[0], t.shape[1], t) for off, t in zip(offs, ts)]

    vkey = ("ag", pmode, ts[0].shape[0])
    if not st.trusted.get(vkey, False):
        refs = [fallback(t) for t in ts]
        ok = all(torch.equal(v.reshape(-1).view(torch.uint8), r.reshape(-1).view(torch.uint8)) for v, r in zip(views, refs))
        if ok:
            st.stats["v_ok"] += 1
            st.verified[vkey] = st.verified.get(vkey, 0) + 1
            if st.verified[vkey] >= 4:
                st.trusted[vkey] = True
                if st.rank == 0:
                    print(f"[vllm-moet ce_comm_v2] AG mode={pmode} c={ts[0].shape[0]} verified 4/4 bit-exact vs NCCL -> live!", file=sys.stderr, flush=True)
        else:
            st.stats["v_bad"] += 1
            print(f"[vllm-moet ce_comm_v2, rank {st.rank}] AG MISMATCH mode={pmode} c={ts[0].shape[0]}!", file=sys.stderr, flush=True)
            return refs
    return views


def all_gather(t: torch.Tensor, fallback: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    return all_gather_many([t], fallback)[0]


def all_gatherv(local: torch.Tensor, sizes: list[int], out: torch.Tensor, fallback: Callable[[torch.Tensor], torch.Tensor]) -> bool:
    return False  # Indexer topk stays on NCCL


def step_done() -> None:
    pass


def stats() -> dict:
    return dict(_STATE.stats) if _STATE is not None else {}
