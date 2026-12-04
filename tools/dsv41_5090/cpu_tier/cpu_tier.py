"""The CPU expert tier of one TP rank, Python side: mapped mailboxes, the host dispatcher (libcpu_tier.so: the b12x-exact
kernel's pool on one CCD + the request/ack protocol) and the capturable GPU ops (cpu_tier_cuda.cu: step counter,
publish, wait + inject).

    tier = CpuTier(n_layers, n_experts, cpu_ids=range(8, 16), dispatcher_cpu=40, device=torch.device("cuda", 0))
    tier.set_record(layer, expert, host_ptr)          # the pinned expert store, record = cpu_moe/dsv41_b12x layout
    tier.start()
    # per forward (eager or captured), in order:
    tier.step_begin()
    for layer: remapped = tier.publish(layer, topk_ids, topk_weights, slot_table, a_values, a_scales, n_tokens, remapped)
               ... the GPU's MoE on `remapped` (missing pairs -1 -> zero rows) ...
               tier.wait_inject(layer, route_output)   # before TopKSum
    tier.error()  # the engine's host loop: nonzero = a step failed closed (timeout / missing record)
"""
from __future__ import annotations

import ctypes
import functools
import os
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
HID, SCALES, MAX_PAIRS, MAX_TOKENS = 5120, 160, 96, 16


@functools.lru_cache(maxsize=None)
def cuda_ext():
    from torch.utils.cpp_extension import load

    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("MOET_CPU_TIER_ARCH", "12.0")
    return load(name="moet_cpu_tier_cuda", sources=[os.path.join(_HERE, "cpu_tier_cuda.cu")],
                extra_include_paths=[_HERE], extra_cuda_cflags=["-O3", "-std=c++20"], extra_cflags=["-O3", "-std=c++20"],
                verbose=False)


class _Config(ctypes.Structure):
    _fields_ = [("n_layers", ctypes.c_int), ("n_experts", ctypes.c_int), ("n_cpus", ctypes.c_int),
                ("cpu_ids", ctypes.POINTER(ctypes.c_int)), ("dispatcher_cpu", ctypes.c_int),
                ("vs1", ctypes.c_float), ("vs2", ctypes.c_float)]


@functools.lru_cache(maxsize=None)
def host_lib(path: str | None = None):
    lib = ctypes.CDLL(path or os.environ.get("CPU_TIER_LIB") or os.path.join(_HERE, "libcpu_tier.so"))
    lib.cpu_tier_create.restype = ctypes.c_void_p
    lib.cpu_tier_create.argtypes = [ctypes.POINTER(_Config)]
    lib.cpu_tier_destroy.argtypes = [ctypes.c_void_p]
    lib.cpu_tier_set_mailboxes.restype = ctypes.c_int
    lib.cpu_tier_set_mailboxes.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.cpu_tier_set_record.restype = ctypes.c_int
    lib.cpu_tier_set_record.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.cpu_tier_start.restype = ctypes.c_int
    lib.cpu_tier_start.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.cpu_tier_start_seq.restype = ctypes.c_int
    lib.cpu_tier_start_seq.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    lib.cpu_tier_stop.restype = ctypes.c_int
    lib.cpu_tier_stop.argtypes = [ctypes.c_void_p]
    lib.cpu_tier_totals.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
    lib.cpu_tier_kpis.restype = ctypes.c_int
    lib.cpu_tier_kpis.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
    lib.cpu_tier_misses.restype = ctypes.c_int
    lib.cpu_tier_misses.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.cpu_tier_uses.restype = ctypes.c_int
    lib.cpu_tier_uses.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.cpu_tier_store_load.restype = ctypes.c_int64
    lib.cpu_tier_store_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int]
    lib.cpu_tier_request_bytes.restype = ctypes.c_int64
    lib.cpu_tier_ack_bytes.restype = ctypes.c_int64
    lib.cpu_tier_staging_bytes.restype = ctypes.c_int64
    lib.cpu_tier_now_ns.restype = ctypes.c_int64
    lib.cpu_tier_pool_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
    lib.moe_b12x_init_tables.restype = ctypes.c_int
    lib.moe_b12x_init_tables.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    # the store tail (2026-11-04)
    lib.cpu_tier_store_tail_init.restype = ctypes.c_int
    lib.cpu_tier_store_tail_init.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                                             ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.cpu_tier_set_record_cold.restype = ctypes.c_int
    lib.cpu_tier_set_record_cold.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cpu_tier_store_tail_adopt.restype = ctypes.c_int64
    lib.cpu_tier_store_tail_adopt.argtypes = [ctypes.c_void_p]
    lib.cpu_tier_record_acquire.restype = ctypes.c_int64
    lib.cpu_tier_record_acquire.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cpu_tier_record_release.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cpu_tier_prefill_fetch.restype = ctypes.c_int64
    lib.cpu_tier_prefill_fetch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.cpu_tier_prefill_release.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.cpu_tier_record_state.restype = ctypes.c_int
    lib.cpu_tier_record_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.cpu_tier_tail_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
    lib.cpu_tier_set_poll_hook.restype = ctypes.c_int
    lib.cpu_tier_set_poll_hook.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def init_tables(lib, tables_dir: str):
    act = np.ascontiguousarray(np.fromfile(os.path.join(tables_dir, "b12x_act_m_limit10.f32"), dtype=np.float32))
    inv = np.ascontiguousarray(np.fromfile(os.path.join(tables_dir, "b12x_ue8m0_inv.f32"), dtype=np.float32))
    assert act.shape == (65536,) and inv.shape == (256,)
    assert lib.moe_b12x_init_tables(act.ctypes.data, inv.ctypes.data) == 0


RECORD_BYTES = 4700160


def _moet_host_2m_mod():
    """Opt-in (`VLLM_MOET_HOST_2M_PTE=vmm`, default off): 2 MiB VMM pinned arena for ExpertStore.

    Intentionally does NOT activate for `mode=uvm`: silicon ABBA on sm_120 proved bulk Copy-Engine
    H2D DMA (`cudaMemcpyAsync` of 4.48 MiB expert records) drops from 57.11 to 35.59 GB/s on UVM,
    whereas `mode=vmm` (`cuMemCreate(HOST_NUMA)`) matches full 57.10 GB/s wire speed (+0.01%) and
    unlocks 2 MiB pinned GMMU PTEs + 2.95x faster alloc/map under RmEnableLargePageSizeSysmemDefault=1.
    """
    if os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower() != "vmm":
        return None
    import sys

    for cand in (
        os.environ.get("VLLM_MOET_HOST_2M_PTE_DIR", ""),
        "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
        os.path.normpath(os.path.join(_HERE, "../../dsv41_sm120/engram_2m_pte")),
    ):
        if cand and os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    try:
        import host_2m_pte_sm120 as _h2m

        return _h2m
    except Exception:
        return None


class ExpertStore:
    """A rank's expert records in one host arena (pinned through the extension, or a plain allocation), loaded
    from build_store.py's files for the (layer, expert) pairs of `mask` ([n_layers, n_experts] bool; None = all).

    The store tail (dram_records = N > 0): only the first N experts of each layer's mask (in `warm_order` if given,
    else by id) are read into the arena; the rest are "cold" - the tier reads them from the store files on a miss
    into spare arena slots (an LRU of N records per layer: the arena has N x layers + spare slots) and the prefill
    streaming reads them into its own pinned arena (prefill_sets x prefill_slots records). attach() wires it all."""

    def __init__(self, store_dir: str, rank: int, n_layers: int, n_experts: int, mask=None, pinned: bool = True,
                 nthreads: int = 16, lib=None, ext=None, dram_records: int = 0, spare_slots: int = 10, warm_order=None,
                 prefill_sets: int = 0, prefill_slots: int = 0, tail_qd: int = 8):
        self.lib = lib or host_lib()
        self.dir, self.rank, self.n_layers, self.n_experts = store_dir, rank, n_layers, n_experts
        m = np.ones((n_layers, n_experts), dtype=np.uint8) if mask is None else np.ascontiguousarray(mask, dtype=np.uint8)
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
                    cand = np.array(order + [e for e in cand if e not in set(order)], dtype=np.int64)
                warm[l, cand[:dram_records]] = 1
            self.cold = (m & ~warm).astype(np.uint8)
            m = warm
        self.n_records = int(m.sum())
        self.n_cold = int(self.cold.sum())
        self.n_slots = (dram_records * n_layers + spare_slots) if self.tail else self.n_records
        self.nbytes = self.n_slots * RECORD_BYTES
        self.pinned = pinned
        self.slot_of = np.full((n_layers, n_experts), -1, dtype=np.int32)
        self.load_seconds = 0.0
        self.prefill_sets, self.prefill_slots = (prefill_sets, prefill_slots) if self.tail else (0, 0)
        self.prefill_base = 0
        if self.n_slots == 0:   # nothing to pin (e.g. every expert resident): an empty store
            self.base = 0
            return
        self._host_2m_mod = None
        self._host_2m_ptrs: list[int] = []
        if pinned:
            self.ext = ext or cuda_ext()
            _h2m = _moet_host_2m_mod()
            if _h2m is not None:
                try:
                    _dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
                    self.base = int(_h2m.alloc_raw(self.nbytes, devices=[_dev_idx], prefault=0))
                    self._host_2m_ptrs.append(self.base)
                    if self.prefill_sets * self.prefill_slots:
                        self.prefill_base = int(
                            _h2m.alloc_raw(self.prefill_sets * self.prefill_slots * RECORD_BYTES, devices=[_dev_idx], prefault=0)
                        )
                        self._host_2m_ptrs.append(self.prefill_base)
                    self._host_2m_mod = _h2m
                except Exception:
                    for _p in self._host_2m_ptrs:
                        _h2m.free_raw(_p)
                    self._host_2m_ptrs.clear()
                    self._host_2m_mod = None
            if self._host_2m_mod is None:
                self.base = int(self.ext.alloc_pinned(self.nbytes))
                if self.prefill_sets * self.prefill_slots:
                    self.prefill_base = int(self.ext.alloc_pinned(self.prefill_sets * self.prefill_slots * RECORD_BYTES))
        else:
            # plain memory, 4 KB-aligned (the tail's O_DIRECT reads land in the arena)
            self._buf = np.empty(self.nbytes + 4096, dtype=np.uint8)
            self.base = (int(self._buf.ctypes.data) + 4095) // 4096 * 4096
            if self.prefill_sets * self.prefill_slots:
                self._pbuf = np.empty(self.prefill_sets * self.prefill_slots * RECORD_BYTES + 4096, dtype=np.uint8)
                self.prefill_base = (int(self._pbuf.ctypes.data) + 4095) // 4096 * 4096
        t0 = time.perf_counter()
        if self.n_records:
            rc = self.lib.cpu_tier_store_load(store_dir.encode(), rank, n_layers, n_experts, m.ctypes.data, self.base,
                                              self.nbytes, self.slot_of.ctypes.data, nthreads)
            if rc != self.n_records:
                raise RuntimeError(f"store load failed: rc={rc} (dir {store_dir}, rank {rank}, {self.n_records} records)")
        self.load_seconds = time.perf_counter() - t0
        if self._host_2m_mod is not None:
            _dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
            for _p in self._host_2m_ptrs:
                self._host_2m_mod.eager_map_devices(_p, [_dev_idx])

    def ptr(self, layer: int, expert: int) -> int:
        s = int(self.slot_of[layer, expert])
        if s < 0:
            raise KeyError((layer, expert))
        return self.base + s * RECORD_BYTES

    def record(self, layer: int, expert: int) -> torch.Tensor:
        """uint8 [RECORD_BYTES] CPU tensor view (pinned when the arena is: a non_blocking H2D source)."""
        if self.pinned:
            return self.ext.host_view(self.ptr(layer, expert), RECORD_BYTES)
        off = self.ptr(layer, expert) - int(self._buf.ctypes.data)
        return torch.from_numpy(self._buf[off:off + RECORD_BYTES])

    def attach(self, tier: "CpuTier", tier_layers=None) -> None:
        """Hands the records to the tier: the loaded ones by pointer, and in tail mode the cold ones as fetchable, the
        arena as the tier's LRU (the loaded records become its resident slots) and the prefill arena. tier_layers:
        the store (model) layer of every tier layer (None = the tier's layers are the store's, in order)."""
        tl = list(range(self.n_layers)) if tier_layers is None else list(tier_layers)
        for li, layer in enumerate(tl):
            for e in range(self.n_experts):
                s = int(self.slot_of[layer, e])
                if s >= 0:
                    tier.set_record(li, e, self.base + s * RECORD_BYTES)
        if self.tail:
            tier.store_tail_init(self.dir, self.rank, self.base, self.n_slots, self.dram_records, self.tail_qd, self.prefill_base,
                                 self.prefill_sets, self.prefill_slots, file_layers=tl)
            for li, layer in enumerate(tl):
                for e in np.nonzero(self.cold[layer])[0]:
                    tier.set_record_cold(li, int(e))
            tier.store_tail_adopt()

    def close(self) -> None:
        if getattr(self, "_host_2m_mod", None) is not None and getattr(self, "_host_2m_ptrs", None):
            for _p in self._host_2m_ptrs:
                self._host_2m_mod.free_raw(_p)
            self._host_2m_ptrs.clear()
            self.base = 0
            self.prefill_base = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class CpuTier:
    def __init__(self, n_layers: int, n_experts: int, cpu_ids, dispatcher_cpu: int, device: torch.device,
                 tables_dir: str, timeout_ms: float = 500.0, vs1: float = 1.0, vs2: float = 1.0, lib_path: str | None = None):
        self.ext = cuda_ext()
        self.lib = host_lib(lib_path)
        init_tables(self.lib, tables_dir)
        assert self.lib.cpu_tier_request_bytes() == self.ext.request_bytes()
        assert self.lib.cpu_tier_ack_bytes() == self.ext.ack_bytes()
        self.n_layers, self.n_experts, self.device = n_layers, n_experts, device
        self.timeout_ns = int(timeout_ms * 1e6)
        cpus = list(cpu_ids)
        arr = (ctypes.c_int * len(cpus))(*cpus)
        cfg = _Config(n_layers, n_experts, len(cpus), arr, dispatcher_cpu, vs1, vs2)
        self.handle = self.lib.cpu_tier_create(ctypes.byref(cfg))
        assert self.handle, "cpu_tier_create failed"
        self._cfg_keep = (cfg, arr)
        with torch.cuda.device(device):
            rb, ab, sb = self.ext.request_bytes(), self.ext.ack_bytes(), self.ext.staging_bytes()
            self.req = [self.ext.alloc_mapped(rb) for _ in range(n_layers)]
            self.ack = [self.ext.alloc_mapped(ab) for _ in range(n_layers)]
            self.staging = [self.ext.alloc_mapped(sb) for _ in range(n_layers)]
            self.err = self.ext.alloc_mapped(64)
            self.req_d = [self.ext.device_ptr(p) for p in self.req]
            self.ack_d = [self.ext.device_ptr(p) for p in self.ack]
            self.staging_d = [self.ext.device_ptr(p) for p in self.staging]
            self.err_d = self.ext.device_ptr(self.err)
            self.step_dev = torch.zeros(1, dtype=torch.int32, device=device)       # the forward counter (KPIs)
            self.seq_dev = torch.zeros(n_layers, dtype=torch.int32, device=device)  # per-layer request numbers
        for L in range(n_layers):
            assert self.lib.cpu_tier_set_mailboxes(self.handle, L, self.req[L], self.ack[L], self.staging[L]) == 0
        self._err_view = (ctypes.c_uint32 * 16).from_address(self.err)
        self._miss_cursor = ctypes.c_int64(0)
        self._use_cursor = ctypes.c_int64(0)
        self.started = False
        self.tail = False

    # ---- store ------------------------------------------------------------------------------------------------
    def set_record(self, layer: int, expert: int, host_ptr: int) -> None:
        assert self.lib.cpu_tier_set_record(self.handle, layer, expert, host_ptr) == 0

    # ---- the store tail (the 256 / 128 GB tiers) ----------------------------------------------------------------
    def store_tail_init(self, store_dir: str, rank: int, arena_ptr: int, n_slots: int, per_layer: int, qd: int,
                        prefill_ptr: int = 0, prefill_sets: int = 0, prefill_slots: int = 0, file_layers=None) -> None:
        fl = None if file_layers is None else np.ascontiguousarray(file_layers, dtype=np.int32)
        rc = self.lib.cpu_tier_store_tail_init(self.handle, store_dir.encode(), rank, arena_ptr, n_slots, per_layer, qd,
                                               prefill_ptr, prefill_sets, prefill_slots, None if fl is None else fl.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"cpu_tier_store_tail_init failed: rc {rc} (store files? io_uring denied by seccomp?)")
        self.tail = True

    def set_record_cold(self, layer: int, expert: int) -> None:
        assert self.lib.cpu_tier_set_record_cold(self.handle, layer, expert) == 0

    def store_tail_adopt(self) -> int:
        return int(self.lib.cpu_tier_store_tail_adopt(self.handle))

    def record_acquire(self, layer: int, expert: int) -> int:
        """A pinned host pointer to the record (resident: pinned in place; cold: read now, inserted, pinned). 0 = none.
        Release with record_release once the copy that uses it has completed (host-observed)."""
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
        return [int(p) for p in out]

    def prefill_release(self, layer: int, experts) -> None:
        ex = np.ascontiguousarray(experts, dtype=np.int32)
        self.lib.cpu_tier_prefill_release(self.handle, layer, ex.ctypes.data, len(ex))

    def set_poll_hook(self, fn, arg) -> None:
        """fn: a C function pointer `void fn(void*)` (ctypes) the dispatcher calls once per loop iteration; None clears it."""
        fp = None if fn is None else ctypes.cast(fn, ctypes.c_void_p)
        assert self.lib.cpu_tier_set_poll_hook(self.handle, fp, arg) == 0

    def tail_stats(self, reset: bool = False) -> dict:
        buf = (ctypes.c_int64 * 11)()
        self.lib.cpu_tier_tail_stats(self.handle, buf, 1 if reset else 0)
        return dict(fetches=buf[0], fetch_ns=buf[1], fetch_wait_ns=buf[2], sync_fetches=buf[3], prefill_fetches=buf[4],
                    prefill_ns=buf[5], io_errors=buf[6], evictions=buf[7], resident_serves=buf[8], resident=buf[9], spares=buf[10])

    # ---- lifecycle --------------------------------------------------------------------------------------------
    def start(self, first_step: int = 1) -> None:
        assert self.lib.cpu_tier_start(self.handle, first_step) == 0
        self.started = True

    def restart_from_device(self) -> None:
        """After a stop: expect every layer's next request number = its device counter + 1 (syncs the device)."""
        seq = self.seq_dev.cpu().numpy().astype(np.uint32) + 1
        arr = (ctypes.c_uint32 * self.n_layers)(*seq.tolist())
        assert self.lib.cpu_tier_start_seq(self.handle, arr) == 0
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
            for p in self.req + self.ack + self.staging + [self.err]:
                self.ext.free_mapped(p)

    # ---- the captured ops -------------------------------------------------------------------------------------
    def step_begin(self) -> None:
        self.ext.step_begin(self.step_dev)

    def publish(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,
                a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int, remapped: torch.Tensor) -> torch.Tensor:
        self.ext.publish(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights, slot_table, remapped,
                         a_values, a_scales, int(n_tokens))
        return remapped

    def wait_inject(self, layer: int, route_output: torch.Tensor) -> None:
        self.ext.wait_inject(self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],
                             route_output, self.err_d, self.timeout_ns)

    # ---- host-side observation (no device syncs) -------------------------------------------------------------
    def error(self) -> int:
        return int(self._err_view[0])

    def clear_error(self) -> None:
        self._err_view[0] = 0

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
        buf = (ctypes.c_int32 * (67 * cap))()
        n = self.lib.cpu_tier_uses(self.handle, ctypes.byref(self._use_cursor), buf, cap)
        raw = np.frombuffer(buf, dtype=np.int32, count=67 * n).reshape(n, 67)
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
        buf = (ctypes.c_int64 * 7)()
        self.lib.cpu_tier_pool_stats(self.handle, buf, 1 if reset else 0)
        return dict(fc2_blocks=buf[0], fc2_general=buf[1], cyc_prepare=buf[2], cyc_fc1=buf[3], cyc_act=buf[4], cyc_fc2=buf[5], fc2_q0=buf[6])


class TierGroup:
    """Virtual ranks (TP2 / TP1 on one GPU, 2026-11-04): V CpuTiers in one process - one per 576-row slice of the
    experts, each with its own mailboxes, dispatcher thread, kernel pool (its CCD) and record set (the store's rank
    r * V + v) - driven as one: one publish launch writes the V requests of a layer from the EXPANDED routing
    (topk_ids [T, K * V], pair p -> slice p % V), one wait launch waits for the V acks and injects every slice's rows.
    The step counter, the per-layer sequence numbers and the error word are tier 0's (shared). The host-side
    observation (uses / misses / kpis) is tier 0's: every virtual rank serves the same (token, expert) misses; the
    pool statistics are per virtual rank. Same interface as CpuTier where the runtime needs it."""

    def __init__(self, n_layers: int, n_experts: int, cpu_ids_per_rank: list, dispatcher_cpus: list, device: torch.device,
                 tables_dir: str, timeout_ms: float = 500.0, vs1: float = 1.0, vs2: float = 1.0, lib_path: str | None = None):
        V = len(cpu_ids_per_rank)
        assert 2 <= V <= cuda_ext().max_vranks(), V
        assert len(dispatcher_cpus) == V
        self.tiers = [CpuTier(n_layers, n_experts, cpu_ids_per_rank[v], dispatcher_cpus[v], device, tables_dir,
                              timeout_ms=timeout_ms, vs1=vs1, vs2=vs2, lib_path=lib_path) for v in range(V)]
        t0 = self.tiers[0]
        self.V, self.ext, self.lib = V, t0.ext, t0.lib
        self.n_layers, self.n_experts, self.device = n_layers, n_experts, device
        self.timeout_ns = t0.timeout_ns
        self.step_dev, self.seq_dev, self.err_d = t0.step_dev, t0.seq_dev, t0.err_d
        self.req_d = [[t.req_d[L] for t in self.tiers] for L in range(n_layers)]
        self.ack_d = [[t.ack_d[L] for t in self.tiers] for L in range(n_layers)]
        self.staging_d = [[t.staging_d[L] for t in self.tiers] for L in range(n_layers)]
        self.started = False

    # ---- store: the record of (layer, expert) for virtual rank v ---------------------------------------------------
    def set_record(self, layer: int, expert: int, host_ptr: int, v: int = 0) -> None:
        self.tiers[v].set_record(layer, expert, host_ptr)

    # ---- the store tail: PER virtual rank (ExpertStore v attaches to tiers[v]: its own LRU, io_uring fetcher on its
    # dispatcher thread, prefill arena; the runtime acquires / fetches / releases on every tier) -----------------------
    @property
    def tail(self) -> bool:
        return any(t.tail for t in self.tiers)

    def tail_stats(self, reset: bool = False) -> dict:
        """The V tiers' tail counters summed (a cold expert is V record fetches, one per slice; resident / spares too)."""
        out: dict = {}
        for t in self.tiers:
            s = t.tail_stats(reset)
            out = s if not out else {k: out[k] + s[k] for k in out}
        return out

    def set_poll_hook(self, fn, arg) -> None:
        """A poll hook (Engram v2's fetcher) runs on virtual rank 0's dispatcher thread."""
        self.tiers[0].set_poll_hook(fn, arg)

    # ---- lifecycle --------------------------------------------------------------------------------------------
    def start(self, first_step: int = 1) -> None:
        for t in self.tiers:
            t.start(first_step)
        self.started = True

    def restart_from_device(self) -> None:
        seq = self.seq_dev.cpu().numpy().astype(np.uint32) + 1
        arr = (ctypes.c_uint32 * self.n_layers)(*seq.tolist())
        for t in self.tiers:
            assert self.lib.cpu_tier_start_seq(t.handle, arr) == 0
            t.started = True
        self.started = True

    def stop(self) -> None:
        for t in self.tiers:
            t.stop()
        self.started = False

    def close(self) -> None:
        for t in self.tiers:
            t.close()

    # ---- the captured ops -------------------------------------------------------------------------------------
    def step_begin(self) -> None:
        self.ext.step_begin(self.step_dev)

    def publish(self, layer: int, topk_ids: torch.Tensor, topk_weights: torch.Tensor, slot_table: torch.Tensor,
                a_values: torch.Tensor, a_scales: torch.Tensor, n_tokens: int, remapped: torch.Tensor) -> torch.Tensor:
        """topk_ids / topk_weights: the expanded routing [T, K * V]; remapped gets slot * V + v (-1 = missing)."""
        self.ext.publish_v(self.req_d[layer], self.seq_dev[layer:layer + 1], topk_ids, topk_weights, slot_table, remapped,
                           a_values, a_scales, int(n_tokens))
        return remapped

    def wait_inject(self, layer: int, route_output: torch.Tensor) -> None:
        self.ext.wait_inject_v(self.ack_d[layer], self.req_d[layer], self.staging_d[layer], self.seq_dev[layer:layer + 1],
                               route_output, self.err_d, self.timeout_ns)

    # ---- host-side observation --------------------------------------------------------------------------------
    def error(self) -> int:
        return self.tiers[0].error()

    def clear_error(self) -> None:
        self.tiers[0].clear_error()

    def totals(self) -> dict:
        """Tier 0's totals (the shared sequence), plus per virtual rank: busy ns, errors, layers served."""
        tot = self.tiers[0].totals()
        per = [t.totals() for t in self.tiers]
        tot["busy_ns_v"] = [p["busy_ns"] for p in per]
        tot["errors_v"] = [p["errors"] for p in per]
        tot["layers_v"] = [p["layers"] for p in per]
        tot["errors"] = sum(p["errors"] for p in per)
        tot["busy_ns"] = max(p["busy_ns"] for p in per)
        return tot

    def kpis(self, cap: int = 4096) -> np.ndarray:
        return self.tiers[0].kpis(cap)

    def kpis_v(self, v: int, cap: int = 4096) -> np.ndarray:
        return self.tiers[v].kpis(cap)

    def misses(self, cap: int = 65536) -> np.ndarray:
        """Tier 0's miss log (the virtual ranks serve the same (step, layer, expert) misses); the other tiers' logs
        are drained so that their cursors do not fall behind the rings."""
        out = self.tiers[0].misses(cap)
        for t in self.tiers[1:]:
            t.misses(cap)
        return out

    def uses(self, cap: int = 16384):
        out = self.tiers[0].uses(cap)
        for t in self.tiers[1:]:
            t.uses(cap)
        return out

    def now_ns(self) -> int:
        return self.tiers[0].now_ns()

    def pool_stats(self, reset: bool = True) -> dict:
        """Tier 0's pool counters (the KPI line's worker-0 cycles) ..."""
        return self.tiers[0].pool_stats(reset)

    def pool_stats_v(self, reset: bool = True) -> list[dict]:
        """... and every virtual rank's (tier 0's included, read once: call either this or pool_stats per interval)."""
        return [t.pool_stats(reset) for t in self.tiers]
