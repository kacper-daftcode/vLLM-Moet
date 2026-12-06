"""The CPU expert tier of one TP rank for Kimi-K3.1-Pro, host side (numpy + ctypes, no torch): the library
(libcpu_tier_k31_tp{8,4}.so = cpu_tier.cpp + the expert kernel), the expert store and a tier whose mailboxes live in
plain host memory - the dispatcher, the kernel pool, the store and its NVMe tail exactly as the serving path runs
them, with the GPU's two kernels (publish, wait + inject) played by the caller.

    lib = host_lib(8)                                    # TP8: 384 intermediate rows per rank
    cpus = rank_cpus(rank)                               # main_cpu, dispatcher_cpu, pool
    store = ExpertStore(store_dir, rank, layers=range(1, 93), lib=lib, cpus=cpus["pool"])
    tier = HostTier(lib, n_layers=92, n_experts=896, **cpus)
    store.attach(tier)
    tier.start()
    rows = tier.request(layer, pairs=[(token, expert, weight), ...], aq=aq, as_=as_)   # bf16 bits [n_pairs, 3584]

The mailbox layout is cpu_tier_abi.h; the structures below mirror it and are checked against the library's sizes.
The GPU-side operations (mapped mailboxes, the publish / wait + inject / promotion kernels) are not in this module.
"""
from __future__ import annotations

import ctypes
import functools
import mmap
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))
import k31_b12x as B  # noqa: E402
import k31_mxfp4 as K  # noqa: E402

CORES_PER_CCD = 8


class _Config(ctypes.Structure):
    _fields_ = [("n_layers", ctypes.c_int), ("n_experts", ctypes.c_int), ("n_cpus", ctypes.c_int),
                ("cpu_ids", ctypes.POINTER(ctypes.c_int)), ("dispatcher_cpu", ctypes.c_int),
                ("vs1", ctypes.c_float), ("vs2", ctypes.c_float)]


class HostLib:
    """libcpu_tier_k31_tp<tp>.so: the tier's C API (`lib`), the kernel's bindings over the same file (`kernel`:
    rows quant, the scalar reference, the tables) and the geometry the file was built for."""

    def __init__(self, tp: int, path: str | None = None):
        self.tp = tp
        self.path = path or os.environ.get(f"K31_CPU_TIER_LIB_TP{tp}") or os.path.join(_HERE, f"libcpu_tier_k31_tp{tp}.so")
        lib = ctypes.CDLL(self.path)
        vp, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
        p64, p32 = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32)
        proto = {
            "cpu_tier_create": (vp, [ctypes.POINTER(_Config)]),
            "cpu_tier_destroy": (None, [vp]),
            "cpu_tier_set_mailboxes": (i32, [vp, i32, vp, vp, vp]),
            "cpu_tier_set_record": (i32, [vp, i32, i32, vp]),
            "cpu_tier_start": (i32, [vp, ctypes.c_uint32]),
            "cpu_tier_start_seq": (i32, [vp, ctypes.POINTER(ctypes.c_uint32)]),
            "cpu_tier_stop": (i32, [vp]),
            "cpu_tier_totals": (None, [vp, p64]),
            "cpu_tier_kpis": (i32, [vp, p64, i32]),
            "cpu_tier_misses": (i32, [vp, p64, p32, i32]),
            "cpu_tier_uses": (i32, [vp, p64, p32, i32]),
            "cpu_tier_store_load": (i64, [ctypes.c_char_p, i32, i32, i32, vp, vp, i64, vp, i32, vp, i32, vp, i32]),
            "cpu_tier_request_bytes": (i64, []),
            "cpu_tier_ack_bytes": (i64, []),
            "cpu_tier_staging_bytes": (i64, []),
            "cpu_tier_now_ns": (i64, []),
            "cpu_tier_record_bytes": (i64, []),
            "cpu_tier_hid": (i32, []),
            "cpu_tier_max_pairs": (i32, []),
            "cpu_tier_max_tokens": (i32, []),
            "cpu_tier_use_entry_ints": (i32, []),
            "cpu_tier_set_kernel_ns": (None, [vp, i64]),
            "cpu_tier_pool_stats": (None, [vp, p64, i32]),
            "cpu_tier_store_tail_init": (i32, [vp, ctypes.c_char_p, i32, vp, i64, i32, i32, vp, i32, i32, vp]),
            "cpu_tier_set_record_cold": (i32, [vp, i32, i32]),
            "cpu_tier_store_tail_adopt": (i64, [vp]),
            "cpu_tier_record_acquire": (i64, [vp, i32, i32]),
            "cpu_tier_record_release": (None, [vp, i32, i32]),
            "cpu_tier_prefill_fetch": (i64, [vp, i32, vp, i32, i32, vp, i32]),
            "cpu_tier_prefill_release": (None, [vp, i32, vp, i32]),
            "cpu_tier_record_state": (i32, [vp, i32, i32]),
            "cpu_tier_tail_stats": (None, [vp, p64, i32]),
            "cpu_tier_set_poll_hook": (i32, [vp, vp, vp]),
            "cpu_tier_bind_node": (i32, [vp, i64, i32]),
            "cpu_tier_set_thread_node": (i32, [i32]),
            "cpu_tier_node_of_cpu": (i32, [i32]),
            "cpu_tier_node_of_addr": (i32, [vp]),
            "cpu_tier_policy_create": (vp, [i32, i32, p32, i32, i32, vp]),
            "cpu_tier_policy_set_mode": (None, [vp, i32, ctypes.c_float, ctypes.c_float, i32]),
            "cpu_tier_policy_destroy": (None, [vp]),
            "cpu_tier_policy_fill": (None, [vp, i32, i32, p32]),
            "cpu_tier_policy_snapshot": (None, [vp, i32, p32]),
            "cpu_tier_policy_prefill_warm": (i32, [vp, i32, p32, i32, p32, p32, p32, i32]),
            "cpu_tier_policy_step": (i32, [vp, vp, p64, p64, p32, p32, p32, p32, p64, i32, p64]),
        }
        for name, (res, args) in proto.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = res, args
        self.lib = lib
        self.kernel = B.Lib(tp, path=self.path)   # the same file: its tables are the tier's tables
        self.HID = int(lib.cpu_tier_hid())
        self.SCALES = self.HID // 32
        self.MAX_PAIRS = int(lib.cpu_tier_max_pairs())
        self.MAX_TOKENS = int(lib.cpu_tier_max_tokens())
        self.RECORD_BYTES = int(lib.cpu_tier_record_bytes())
        self.USE_ENTRY_INTS = int(lib.cpu_tier_use_entry_ints())
        assert self.HID == K.LATENT and self.RECORD_BYTES == K.record_bytes(tp), (self.path, self.HID, self.RECORD_BYTES)

        class Pair(ctypes.Structure):
            _fields_ = [("token", ctypes.c_uint16), ("expert", ctypes.c_uint16), ("row", ctypes.c_uint16),
                        ("pad", ctypes.c_uint16), ("weight", ctypes.c_float)]

        class Req(ctypes.Structure):
            _fields_ = [("step", ctypes.c_uint32), ("n_pairs", ctypes.c_uint32), ("n_tokens", ctypes.c_uint32),
                        ("flags", ctypes.c_uint32), ("t_publish_ns", ctypes.c_uint64), ("n_all", ctypes.c_uint32),
                        ("reserved", ctypes.c_uint32), ("ids", ctypes.c_int16 * self.MAX_PAIRS),
                        ("pairs", Pair * self.MAX_PAIRS), ("a_values", (ctypes.c_uint8 * self.HID) * self.MAX_TOKENS),
                        ("a_scales", (ctypes.c_uint8 * self.SCALES) * self.MAX_TOKENS)]

        class Ack(ctypes.Structure):
            _fields_ = [("step", ctypes.c_uint32), ("status", ctypes.c_uint32), ("t_seen_ns", ctypes.c_uint64),
                        ("t_done_ns", ctypes.c_uint64), ("n_pairs", ctypes.c_uint32), ("n_experts", ctypes.c_uint32)]

        self.Pair, self.Req, self.Ack = Pair, Req, Ack
        assert ctypes.sizeof(Req) == lib.cpu_tier_request_bytes() and ctypes.sizeof(Ack) == lib.cpu_tier_ack_bytes(), \
            "the ctypes mirror of cpu_tier_abi.h is out of date"

    def init_tables(self, tables_dir: str) -> None:
        """Replace the fp64 model of the SiTU tables with tables read from a GPU: k31_situ_gate.f32 and
        k31_situ_up.f32 (65,536 fp32 each, indexed by the bf16 pattern) and b12x_ue8m0_inv.f32 (256 fp32)."""
        gate = np.ascontiguousarray(np.fromfile(os.path.join(tables_dir, "k31_situ_gate.f32"), dtype=np.float32))
        up = np.ascontiguousarray(np.fromfile(os.path.join(tables_dir, "k31_situ_up.f32"), dtype=np.float32))
        inv = np.ascontiguousarray(np.fromfile(os.path.join(tables_dir, "b12x_ue8m0_inv.f32"), dtype=np.float32))
        assert gate.shape == (65536,) and up.shape == (65536,) and inv.shape == (256,)
        k = self.kernel
        k.gate, k.up, k.inv = gate, up, inv
        assert k.lib.moe_b12x_init_tables(gate.ctypes.data, up.ctypes.data, inv.ctypes.data) == 0


@functools.lru_cache(maxsize=None)
def host_lib(tp: int = 8, path: str | None = None) -> HostLib:
    return HostLib(tp, path)


def rank_cpus(rank: int, ccds_per_rank: int = 2, pool_threads: int | None = None, smt_offset: int = 0) -> dict:
    """The CPU layout of TP rank `rank` on a host whose CCDs are 8 consecutive cores and whose NUMA nodes are
    consecutive CCDs: the rank takes CCDs rank * ccds_per_rank .. + ccds_per_rank - 1; its first core is left to the
    serving process's main thread, the second is the dispatcher's, the rest is the kernel pool (14 threads on two
    CCDs, 6 on one). `pool_threads` takes fewer of them; `smt_offset` > 0 (the distance of a core's SMT sibling)
    doubles the pool with the siblings of its cores."""
    first = rank * ccds_per_rank * CORES_PER_CCD
    n = ccds_per_rank * CORES_PER_CCD
    pool = list(range(first + 2, first + n))
    if pool_threads is not None:
        pool = pool[len(pool) - pool_threads:]
    if smt_offset:
        pool = pool + [c + smt_offset for c in pool]
    return dict(main_cpu=first, dispatcher_cpu=first + 1, pool=pool)


class Arena:
    """Anonymous memory for records: page-aligned (the tail's O_DIRECT reads land in it), advised to transparent
    huge pages, optionally bound to a NUMA node; not touched here - the first write decides where a page lives."""

    def __init__(self, nbytes: int, lib: HostLib | None = None, numa_node: int | None = None):
        self.nbytes = int(nbytes)
        self.mm = mmap.mmap(-1, max(self.nbytes, mmap.PAGESIZE), flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        if hasattr(mmap, "MADV_HUGEPAGE"):
            self.mm.madvise(mmap.MADV_HUGEPAGE)
        self.view = np.frombuffer(self.mm, dtype=np.uint8)
        self.base = int(self.view.ctypes.data)
        self.bound = None
        if numa_node is not None and lib is not None:
            self.bound = int(lib.lib.cpu_tier_bind_node(self.base, self.nbytes, int(numa_node)))   # 0 = bound

    def close(self) -> None:
        self.view = None
        try:
            self.mm.close()
        except BufferError:   # a caller still holds a view: the mapping goes with the process
            pass


class ExpertStore:
    """A rank's expert records in one host arena, loaded from build_store.py's files for the (layer, expert) pairs
    of `mask` ([n_layers, n_experts] bool; None = all). `layers` = the model layer of every store layer (the number
    in the file name: 1..92 for the full model).

    The store tail (dram_records = N > 0): only the first N experts of each layer's mask (in `warm_order` if given,
    else by id) are read into the arena; the rest are "cold" - the tier reads them from the store files on a miss
    into spare arena slots (an LRU of N records per layer: the arena has N x layers + spare slots) and the prefill
    streaming reads them into its own arena (prefill_sets x prefill_slots records). attach() wires it all.

    `cpus`: the loader's reader threads run there, so the arena is faulted in on their NUMA node; `numa_node` also
    binds the arena to that node (needs CAP_SYS_NICE in a container; `arena.bound` tells). `direct`: the loader
    reads with O_DIRECT, so the page cache does not hold a second copy of the store while the arena fills."""

    def __init__(self, store_dir: str, rank: int, layers, n_experts: int = K.E_PER_LAYER, mask=None, nthreads: int = 16,
                 lib: HostLib | None = None, dram_records: int = 0, spare_slots: int = 10, warm_order=None,
                 prefill_sets: int = 0, prefill_slots: int = 0, tail_qd: int = 8, cpus=None, numa_node: int | None = None,
                 direct: bool = False):
        self.L = lib or host_lib()
        self.dir, self.rank, self.n_experts = store_dir, rank, n_experts
        self.layers = [int(x) for x in layers]
        self.n_layers = n_layers = len(self.layers)
        rec = self.RECORD_BYTES = self.L.RECORD_BYTES
        m = np.ones((n_layers, n_experts), dtype=np.uint8) if mask is None else np.ascontiguousarray(mask, dtype=np.uint8)
        assert m.shape == (n_layers, n_experts)
        self.tail = dram_records > 0
        self.dram_records, self.tail_qd = dram_records, tail_qd
        self.cold = np.zeros((n_layers, n_experts), dtype=np.uint8)
        if self.tail:
            # the warm subset: N per layer; everything else in the mask is cold
            warm = np.zeros_like(m)
            for l in range(n_layers):
                cand = np.nonzero(m[l])[0]
                if warm_order is not None:
                    order = [e for e in warm_order[l] if m[l, e]]
                    seen = set(order)
                    cand = np.array(order + [e for e in cand if e not in seen], dtype=np.int64)
                warm[l, cand[:dram_records]] = 1
            self.cold = (m & ~warm).astype(np.uint8)
            m = warm
        self.n_records = int(m.sum())
        self.n_cold = int(self.cold.sum())
        self.n_slots = (dram_records * n_layers + spare_slots) if self.tail else self.n_records
        self.nbytes = self.n_slots * rec
        self.slot_of = np.full((n_layers, n_experts), -1, dtype=np.int32)
        self.load_seconds = 0.0
        self.prefill_sets, self.prefill_slots = (prefill_sets, prefill_slots) if self.tail else (0, 0)
        self.prefill_base = 0
        self.arena = self.prefill_arena = None
        self.base = 0
        if self.n_slots == 0:   # nothing to hold (e.g. every expert resident on the GPU): an empty store
            return
        self.arena = Arena(self.nbytes, self.L, numa_node)
        self.base = self.arena.base
        if self.prefill_sets * self.prefill_slots:
            self.prefill_arena = Arena(self.prefill_sets * self.prefill_slots * rec, self.L, numa_node)
            self.prefill_base = self.prefill_arena.base
        t0 = time.perf_counter()
        if self.n_records:
            fl = np.ascontiguousarray(self.layers, dtype=np.int32)
            cp = None if cpus is None else np.ascontiguousarray(list(cpus), dtype=np.int32)
            rc = self.L.lib.cpu_tier_store_load(store_dir.encode(), rank, n_layers, n_experts, m.ctypes.data, self.base,
                                                self.nbytes, self.slot_of.ctypes.data, nthreads, fl.ctypes.data,
                                                0 if cp is None else len(cp), None if cp is None else cp.ctypes.data,
                                                1 if direct else 0)
            if rc != self.n_records:
                raise RuntimeError(f"store load failed: rc={rc} (dir {store_dir}, rank {rank}, {self.n_records} records)")
        self.load_seconds = time.perf_counter() - t0

    def ptr(self, layer: int, expert: int) -> int:
        """`layer` = the store's layer index (not the model layer)."""
        s = int(self.slot_of[layer, expert])
        if s < 0:
            raise KeyError((layer, expert))
        return self.base + s * self.RECORD_BYTES

    def record(self, layer: int, expert: int) -> np.ndarray:
        s = int(self.slot_of[layer, expert])
        if s < 0:
            raise KeyError((layer, expert))
        return self.arena.view[s * self.RECORD_BYTES:(s + 1) * self.RECORD_BYTES]

    def attach(self, tier, tier_layers=None) -> None:
        """Hands the records to the tier: the loaded ones by pointer, and in tail mode the cold ones as fetchable, the
        arena as the tier's LRU (the loaded records become its resident slots) and the prefill arena. tier_layers:
        the store layer index of every tier layer (None = the tier's layers are the store's, in order)."""
        tl = list(range(self.n_layers)) if tier_layers is None else list(tier_layers)
        for li, layer in enumerate(tl):
            for e in np.nonzero(self.slot_of[layer] >= 0)[0]:
                tier.set_record(li, int(e), self.base + int(self.slot_of[layer, e]) * self.RECORD_BYTES)
        if self.tail:
            tier.store_tail_init(self.dir, self.rank, self.base, self.n_slots, self.dram_records, self.tail_qd,
                                 self.prefill_base, self.prefill_sets, self.prefill_slots,
                                 file_layers=[self.layers[i] for i in tl])
            for li, layer in enumerate(tl):
                for e in np.nonzero(self.cold[layer])[0]:
                    tier.set_record_cold(li, int(e))
            tier.store_tail_adopt()

    def close(self) -> None:
        for a in (self.arena, self.prefill_arena):
            if a is not None:
                a.close()
        self.arena = self.prefill_arena = None


class TierBase:
    """The handle-level calls every tier shares (the mailboxes are the subclass's: host memory here, mapped memory
    on the GPU side)."""

    def __init__(self, lib: HostLib, n_layers: int, n_experts: int, pool, dispatcher_cpu: int, vs1: float = 1.0,
                 vs2: float = 1.0):
        self.L = lib
        self.lib = lib.lib
        self.n_layers, self.n_experts = n_layers, n_experts
        cpus = [int(c) for c in pool]
        arr = (ctypes.c_int * len(cpus))(*cpus)
        cfg = _Config(n_layers, n_experts, len(cpus), arr, int(dispatcher_cpu), vs1, vs2)
        self.handle = self.lib.cpu_tier_create(ctypes.byref(cfg))
        assert self.handle, "cpu_tier_create failed"
        self._cfg_keep = (cfg, arr)
        self.pool_cpus, self.dispatcher_cpu = cpus, int(dispatcher_cpu)
        self._miss_cursor = ctypes.c_int64(0)
        self._use_cursor = ctypes.c_int64(0)
        self.started = False
        self.tail = False

    # ---- store ------------------------------------------------------------------------------------------------
    def set_record(self, layer: int, expert: int, host_ptr: int) -> None:
        assert self.lib.cpu_tier_set_record(self.handle, layer, expert, host_ptr) == 0

    def store_tail_init(self, store_dir: str, rank: int, arena_ptr: int, n_slots: int, per_layer: int, qd: int,
                        prefill_ptr: int = 0, prefill_sets: int = 0, prefill_slots: int = 0, file_layers=None) -> None:
        fl = None if file_layers is None else np.ascontiguousarray(file_layers, dtype=np.int32)
        rc = self.lib.cpu_tier_store_tail_init(self.handle, store_dir.encode(), rank, arena_ptr, n_slots, per_layer, qd,
                                               prefill_ptr or None, prefill_sets, prefill_slots,
                                               None if fl is None else fl.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"cpu_tier_store_tail_init failed: rc {rc} (store files? io_uring denied by seccomp?)")
        self.tail = True

    def set_record_cold(self, layer: int, expert: int) -> None:
        assert self.lib.cpu_tier_set_record_cold(self.handle, layer, expert) == 0

    def store_tail_adopt(self) -> int:
        return int(self.lib.cpu_tier_store_tail_adopt(self.handle))

    def record_acquire(self, layer: int, expert: int) -> int:
        """A host pointer to the record that stays valid until record_release (resident: pinned in place; cold: read
        now, inserted, pinned). 0 = none."""
        return int(self.lib.cpu_tier_record_acquire(self.handle, layer, expert))

    def record_release(self, layer: int, expert: int) -> None:
        self.lib.cpu_tier_record_release(self.handle, layer, expert)

    def record_state(self, layer: int, expert: int) -> int:
        """1 = in DRAM now, 0 = cold (fetchable), -1 = not in the store."""
        return int(self.lib.cpu_tier_record_state(self.handle, layer, expert))

    def prefill_fetch(self, layer: int, experts, set_index: int, nthreads: int = 8) -> list[int]:
        """Host pointers for a prefill round's experts: resident records pinned in place, cold ones read into the
        prefill arena's set `set_index`. Blocking (the NVMe reads). Release the pins with prefill_release."""
        ex = np.ascontiguousarray(experts, dtype=np.int32)
        out = np.zeros(len(ex), dtype=np.int64)
        rc = self.lib.cpu_tier_prefill_fetch(self.handle, layer, ex.ctypes.data, len(ex), set_index, out.ctypes.data, nthreads)
        if rc < 0:
            raise RuntimeError(f"cpu_tier_prefill_fetch failed: rc {rc}")
        self.prefill_read = int(rc)
        return [int(p) for p in out]

    def prefill_release(self, layer: int, experts) -> None:
        ex = np.ascontiguousarray(experts, dtype=np.int32)
        self.lib.cpu_tier_prefill_release(self.handle, layer, ex.ctypes.data, len(ex))

    def tail_stats(self, reset: bool = False) -> dict:
        buf = (ctypes.c_int64 * 11)()
        self.lib.cpu_tier_tail_stats(self.handle, buf, 1 if reset else 0)
        return dict(fetches=buf[0], fetch_ns=buf[1], fetch_wait_ns=buf[2], sync_fetches=buf[3], prefill_fetches=buf[4],
                    prefill_ns=buf[5], io_errors=buf[6], evictions=buf[7], resident_serves=buf[8], resident=buf[9],
                    spares=buf[10])

    def set_kernel_ns(self, ns: int) -> None:
        self.lib.cpu_tier_set_kernel_ns(self.handle, int(ns))

    # ---- lifecycle --------------------------------------------------------------------------------------------
    def start(self, first_step: int = 1) -> None:
        assert self.lib.cpu_tier_start(self.handle, first_step) == 0
        self.started = True

    def stop(self) -> None:
        if self.started:
            self.lib.cpu_tier_stop(self.handle)
            self.started = False

    def close(self) -> None:
        self.stop()
        if self.handle:
            self.lib.cpu_tier_destroy(self.handle)
            self.handle = None

    # ---- observation ------------------------------------------------------------------------------------------
    def totals(self) -> dict:
        buf = (ctypes.c_int64 * 7)()
        self.lib.cpu_tier_totals(self.handle, buf)
        return dict(steps=buf[0], layers=buf[1], pairs=buf[2], busy_ns=buf[3], errors=buf[4], expected_step=buf[5],
                    layer_cursor=buf[6])

    def kpis(self, cap: int = 4096) -> np.ndarray:
        """[n, 8]: step, layer, pairs, experts, t_publish_gpu_ns, t_seen_ns, t_done_ns, status (oldest first)."""
        buf = (ctypes.c_int64 * (8 * cap))()
        n = self.lib.cpu_tier_kpis(self.handle, buf, cap)
        return np.frombuffer(buf, dtype=np.int64, count=8 * n).reshape(n, 8).copy()

    def misses(self, cap: int = 65536) -> np.ndarray:
        """New miss-log entries since the last call: [n, 4] int32 (step, layer, expert, pairs), one per distinct
        (step, layer, expert) the CPU served."""
        buf = (ctypes.c_int32 * (4 * cap))()
        n = self.lib.cpu_tier_misses(self.handle, ctypes.byref(self._miss_cursor), buf, cap)
        return np.frombuffer(buf, dtype=np.int32, count=4 * n).reshape(n, 4).copy()

    def uses(self, cap: int = 16384) -> list[tuple[int, int, np.ndarray]]:
        """New use-log entries since the last call: (step, layer, ids[int16] of all the step's pairs, -1 = padding)."""
        w = self.L.USE_ENTRY_INTS
        buf = (ctypes.c_int32 * (w * cap))()
        n = self.lib.cpu_tier_uses(self.handle, ctypes.byref(self._use_cursor), buf, cap)
        raw = np.frombuffer(buf, dtype=np.int32, count=w * n).reshape(n, w)
        out = []
        for i in range(n):
            ids = raw[i, 3:].view(np.int16)[: int(raw[i, 2])]
            out.append((int(raw[i, 0]), int(raw[i, 1]), ids.copy()))
        return out

    def now_ns(self) -> int:
        return int(self.lib.cpu_tier_now_ns())

    def pool_stats(self, reset: bool = True) -> dict:
        """The kernel pool's counters: FC2 blocks (all / general path) and worker 0's TSC cycles per phase
        (prepare, FC1, activation, FC2; barrier waits included)."""
        buf = (ctypes.c_int64 * 8)()
        self.lib.cpu_tier_pool_stats(self.handle, buf, 1 if reset else 0)
        return dict(fc2_blocks=buf[0], fc2_general=buf[1], cyc_prepare=buf[2], cyc_fc1=buf[3], cyc_act=buf[4],
                    cyc_fc2=buf[5], fc2_q0=buf[6])


class HostTier(TierBase):
    """A tier whose mailboxes are host memory: post() writes a layer's request the way the publish kernel does (the
    pairs, the quantized tokens, the step number last), wait() spins on the ack the way the wait kernel does and
    returns the staging rows. One caller thread per tier."""

    def __init__(self, lib: HostLib, n_layers: int, n_experts: int, pool, dispatcher_cpu: int, vs1: float = 1.0,
                 vs2: float = 1.0, main_cpu: int | None = None):
        super().__init__(lib, n_layers, n_experts, pool, dispatcher_cpu, vs1, vs2)
        self.main_cpu = main_cpu   # where the caller's thread belongs (rank_cpus); the tier itself does not use it
        self.reqs = [lib.Req() for _ in range(n_layers)]
        self.acks = [lib.Ack() for _ in range(n_layers)]
        self.staging = [np.zeros((lib.MAX_PAIRS, lib.HID), dtype=np.uint16) for _ in range(n_layers)]
        self.seq = [0] * n_layers
        for l in range(n_layers):
            assert self.lib.cpu_tier_set_mailboxes(self.handle, l, ctypes.addressof(self.reqs[l]),
                                                   ctypes.addressof(self.acks[l]), self.staging[l].ctypes.data) == 0

    def post(self, layer: int, pairs, aq: np.ndarray, as_: np.ndarray, all_ids=None) -> int:
        """pairs: (token, expert, weight) in route order - pair i's row comes back as staging row i and belongs to
        route_output row pairs[i].row = i here. aq [T, HID] e4m3, as_ [T, HID / 32] ue8m0. Returns the request's
        sequence number."""
        L, R = self.L, self.reqs[layer]
        n, T = len(pairs), aq.shape[0]
        assert n <= L.MAX_PAIRS and T <= L.MAX_TOKENS and aq.shape == (T, L.HID) and as_.shape == (T, L.SCALES)
        for i, (t, e, w) in enumerate(pairs):
            R.pairs[i] = L.Pair(int(t), int(e), i, 0, float(w))
        ids = [int(p[1]) for p in pairs] if all_ids is None else [int(x) for x in all_ids]
        for i, e in enumerate(ids[: L.MAX_PAIRS]):
            R.ids[i] = e
        R.n_pairs, R.n_tokens, R.n_all = n, T, min(len(ids), L.MAX_PAIRS)
        ctypes.memmove(ctypes.addressof(R.a_values), np.ascontiguousarray(aq).ctypes.data, T * L.HID)
        ctypes.memmove(ctypes.addressof(R.a_scales), np.ascontiguousarray(as_).ctypes.data, T * L.SCALES)
        R.t_publish_ns = self.now_ns()
        self.seq[layer] += 1
        R.step = self.seq[layer]
        return self.seq[layer]

    def wait(self, layer: int, seq: int, timeout_s: float = 30.0) -> int:
        """Spin until the layer's ack carries `seq`; returns the ack's status (0 = ok)."""
        A = self.acks[layer]
        t0 = time.perf_counter()
        while A.step != seq:
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError(f"layer {layer} request {seq}: no ack")
        return int(A.status)

    def request(self, layer: int, pairs, aq: np.ndarray, as_: np.ndarray, all_ids=None, timeout_s: float = 30.0) -> np.ndarray:
        """post + wait; the staging rows [n_pairs, HID] (bf16 bits; a view, overwritten by the layer's next request)."""
        st = self.wait(layer, self.post(layer, pairs, aq, as_, all_ids), timeout_s)
        if st != 0:
            raise RuntimeError(f"layer {layer}: ack status {st}")
        return self.staging[layer][: len(pairs)]
