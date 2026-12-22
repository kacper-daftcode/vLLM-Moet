# SPDX-License-Identifier: Apache-2.0
"""MoET Hybrid GPU+CPU MXFP4 Runtime for NemoChonk-Flash-422B (TP=1, TP=2, TP=4).

Architecture:
  - Supports TP=1 (1x PRO 6000, N_shard=7168, ~180/512 slots), TP=2 (2x PRO 6000, N_shard=3584, ~384/512 slots),
    AND TP=4 (4x RTX 5090 32 GiB, N_shard=1792, ~196..228/512 slots -> ~20-23 GiB/card).
  - Single 206.39 GiB MXFP4 store shared via Linux MAP_SHARED page cache across all TP ranks (ZERO RAM duplication!):
    * Smart 246 GiB host-RAM discipline (`VLLM_MOET_FLASH_MADV_MODE=smart` auto-enabled when MemTotal < 320 GiB):
      maps with MADV_RANDOM (no upfront 206 GiB MADV_WILLNEED), drops GPU-resident records via MADV_DONTNEED +
      POSIX_FADV_DONTNEED, and preloads ONLY the (512 - R) cold experts (~125 GiB -> fits 100% in 246 GiB RAM!).
    * Follower ranks 1..tp-1 use MAP_SHARED + MADV_RANDOM by default (`VLLM_MOET_FLASH_FOLLOWER_MMAP=1`) instead of
      pread(), sharing the exact same physical OS page-cache pages with zero syscall overhead and zero RAM duplication.
  - 4x/2x Sharded H2D + compact staging (`raw_stage_gpu` = `(stage_slots, FLASH_REC_BYTES // tp_size)`):
    * At TP=4: transfers 2.79 MiB/expert instead of 11.16 MiB (4x less PCIe traffic) and shrinks `raw_stage_gpu`
      from 357 MiB -> 89 MiB (SCRATCH=32) or 45 MiB (SCRATCH=16), saving 268-312 MiB VRAM/card!
  - In-graph `shortcut_moe` overlap:
      * Rank 0 fires `publish_flash_hybrid(L)` BEFORE GDP/DSA mixer -> AVX-512 VNNI CPU tier computes
        FULL missing experts in parallel with GPU mixer + shared_experts + resident GPU W4A8 MoE!
      * Follower ranks 1..tp-1 fire `remap_only_flash_hybrid(L)` (no CPU tier traffic) and run their GPU hits.
      * Rank 0 calls `wait_inject_flash_hybrid(L)` adding FULL CPU miss result before TP P2P All-Reduce
        so `(GPU0_hits + CPU_misses) + sum_{r>0} GPU_r_hits == EXACT ALL_HITS + ALL_MISSES`!
  - Zero-recapture async DMA promotions on a dedicated copy stream synchronized lockstep across all TP ranks via
    Gloo `dist.broadcast`, with deferred main-stream `slot_map` activation in `before_step()` so ranks NEVER diverge!
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

FLASH_H = 1536
FLASH_N = 7168
FLASH_E = 512
FLASH_TOPK = 10
FLASH_MAX_M = 32
FLASH_MAX_PAIRS = FLASH_MAX_M * FLASH_TOPK
FLASH_N_LAYERS = 37
FLASH_REC_BYTES = 11698176
FLASH_LAYER_BYTES = FLASH_E * FLASH_REC_BYTES

_CUDA_EXT = None
_TIER_LIB = None
_MOE_MOD = None
_RUNTIME: "FlashHybridRuntime | None" = None


def _load_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    build_dir = os.environ.get(
        "VLLM_MOET_FLASH_BUILD_DIR",
        "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build",
    )
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flash_hybrid_cuda.cu")
    prebuilt = os.path.join(build_dir, "vllm_moet_flash_hybrid_cuda.so")
    if os.path.isfile(prebuilt) and (not os.path.isfile(src) or os.path.getmtime(prebuilt) >= os.path.getmtime(src)):
        spec = importlib.util.spec_from_file_location("vllm_moet_flash_hybrid_cuda", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "repack_sharded_slots_gpu_only") and hasattr(mod, "mmap_store_file"):
            _CUDA_EXT = mod
            return _CUDA_EXT
    from torch.utils.cpp_extension import load
    parent = build_dir if os.path.isdir(build_dir) else os.path.dirname(build_dir)
    if not (parent and os.access(parent, os.W_OK)):
        build_dir = "/tmp/vllm_moet_flash_hybrid_build"
    os.makedirs(build_dir, exist_ok=True)
    _CUDA_EXT = load(
        name="vllm_moet_flash_hybrid_cuda",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
    )
    return _CUDA_EXT


def _load_tier_lib():
    global _TIER_LIB
    if _TIER_LIB is not None:
        return _TIER_LIB
    so_path = os.environ.get(
        "VLLM_MOET_FLASH_TIER_SO",
        "/opt/vllm-moet/nemochonk_sm120/flash_pro6000/build/libflash_tier.so",
    )
    assert os.path.isfile(so_path), f"Missing libflash_tier.so: {so_path}"
    lib = ctypes.CDLL(so_path)
    lib.flash_req_bytes.restype = ctypes.c_int64
    lib.flash_ack_bytes.restype = ctypes.c_int64
    lib.flash_tier_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int64
    ]
    lib.flash_tier_create.restype = ctypes.c_void_p
    lib.flash_tier_bind_layer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.flash_tier_start.argtypes = [ctypes.c_void_p]
    lib.flash_tier_stop.argtypes = [ctypes.c_void_p]
    lib.flash_tier_drain_misses.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.flash_tier_drain_misses.restype = ctypes.c_int
    lib.flash_tier_drain_uses.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.flash_tier_drain_uses.restype = ctypes.c_int
    lib.flash_tier_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _TIER_LIB = lib
    return lib


def _load_moe_mod():
    global _MOE_MOD
    if _MOE_MOD is not None:
        return _MOE_MOD
    for d in ("/opt/vllm-moet/nemochonk_sm120/moe_w4a8", "/workspace/vllm-moet/tools/nemochonk_sm120/moe_w4a8"):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import nemochonk_moe_w4a8_sm120 as _m
    _MOE_MOD = _m
    return _m


def _host_mem_total_gib() -> float:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _resolve_r_per_layer(plc: dict, target_slots: str, alloc_mode: str = "interp") -> list[int]:
    allocs = plc.get("allocs", {})
    if target_slots in allocs:
        return [int(x) for x in allocs[target_slots]["R"]]
    r_uni = int(target_slots)
    assert 1 <= r_uni <= FLASH_E, f"Invalid VLLM_MOET_FLASH_SLOTS={target_slots!r} (must be 1..{FLASH_E})"
    if alloc_mode != "uniform":
        num_keys = sorted(int(k) for k in allocs if k.isdigit())
        lo_k = max((k for k in num_keys if k < r_uni), default=None)
        hi_k = min((k for k in num_keys if k > r_uni), default=None)
        if lo_k is not None and hi_k is not None:
            r_lo = [int(x) for x in allocs[str(lo_k)]["R"]]
            r_hi = [int(x) for x in allocs[str(hi_k)]["R"]]
            if len(r_lo) == FLASH_N_LAYERS and len(r_hi) == FLASH_N_LAYERS and all(b >= a for a, b in zip(r_lo, r_hi)):
                alpha = float(r_uni - lo_k) / float(hi_k - lo_k)
                cont = [a + alpha * (b - a) for a, b in zip(r_lo, r_hi)]
                r_vec = [max(a, min(b, (int(c) // 8) * 8)) for a, b, c in zip(r_lo, r_hi, cont)]
                budget = r_uni * FLASH_N_LAYERS
                rem_steps = max(0, (budget - sum(r_vec)) // 8)
                order = sorted(range(FLASH_N_LAYERS), key=lambda l: cont[l] - r_vec[l], reverse=True)
                for l in order:
                    if rem_steps <= 0:
                        break
                    if r_vec[l] + 8 <= r_hi[l]:
                        r_vec[l] += 8
                        rem_steps -= 1
                return r_vec
    return [r_uni] * FLASH_N_LAYERS


@dataclass
class _HybridLayer:
    layer_id: int
    R: int
    w1_pool: torch.Tensor
    w1_sf_pool: torch.Tensor
    w2_pool: torch.Tensor
    w2_sf_pool: torch.Tensor
    slot_map: torch.Tensor          # [512] int32 GPU (-1 = not resident)
    mapped_ids_buf: torch.Tensor    # [FLASH_MAX_M, FLASH_TOPK] int32 GPU
    dev_seq: torch.Tensor           # [1] int32 GPU
    store_host_ptr: int             # MAP_SHARED host store ptr (leader & follower_mmap=1) or 0
    store_fd: int                   # file fd (follower_mmap=0) or -1
    store_path: str
    init_resident_cpu: torch.Tensor
    init_cold_cpu: torch.Tensor
    req_host_ptr: int
    req_dev_ptr: int
    ack_host_ptr: int
    ack_dev_ptr: int
    lru: OrderedDict                # expert_id -> slot_id (MRU at end)
    slot_to_exp: list[int]
    last_miss_step: dict[int, int]
    routed_last: set[int]


class FlashHybridRuntime:
    def __init__(self, device: torch.device):
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            get_tp_group,
        )

        self.device = device
        self.tp_size = int(get_tensor_model_parallel_world_size())
        self.tp_rank = int(get_tensor_model_parallel_rank())
        assert self.tp_size in (1, 2, 4), f"FlashHybridRuntime supports TP in (1, 2, 4), got TP={self.tp_size}"
        self.is_leader = (self.tp_rank == 0)
        self.n_shard = FLASH_N // self.tp_size
        self.n_off = self.tp_rank * self.n_shard
        self.rec_shard_bytes = FLASH_REC_BYTES // self.tp_size
        tp_grp = get_tp_group() if self.tp_size > 1 else None
        self.tp_cpu_group = tp_grp.cpu_group if tp_grp is not None else None
        self.tp_src_rank = int(tp_grp.ranks[0]) if tp_grp is not None else 0

        self.cuda_ext = _load_cuda_ext()
        self.tier_lib = _load_tier_lib() if self.is_leader else None
        self.moe_mod = _load_moe_mod()

        self.store_dir = Path(os.environ.get("VLLM_MOET_FLASH_STORE", "/store"))
        assert self.store_dir.is_dir(), f"Missing MXFP4 store dir: {self.store_dir}"

        plc_path = Path(os.environ.get(
            "VLLM_MOET_FLASH_PLACEMENT",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement_flash_pro6000.json"),
        ))
        plc = json.loads(plc_path.read_text(encoding="utf-8"))
        default_slots = {1: "180", 2: "384", 4: "196"}[self.tp_size]
        self.target_slots = os.environ.get("VLLM_MOET_FLASH_SLOTS", default_slots).strip()
        alloc_mode = os.environ.get("VLLM_MOET_FLASH_ALLOC_MODE", "interp").strip().lower()
        self.R_per_layer: list[int] = _resolve_r_per_layer(plc, self.target_slots, alloc_mode)
        # Optional zero-extra-VRAM MTP layer36 boosting (MTP runs k=2..3x per decode step!)
        # Budget-invariant: deducts from highest-R main layers first (dynamic floor) before adding to layer36.
        mtp_slots_env = os.environ.get("VLLM_MOET_FLASH_MTP_SLOTS", "").strip()
        if mtp_slots_env:
            budget_before = sum(self.R_per_layer)
            want_mtp = max(8, min(FLASH_E, (int(mtp_slots_env) // 8) * 8))
            delta = want_mtp - self.R_per_layer[FLASH_N_LAYERS - 1]
            if delta > 0:
                min_main_r = min(self.R_per_layer[: FLASH_N_LAYERS - 1])
                min_r_floor = min(40, max(24, min_main_r // 2))
                taken = 0
                while taken < delta:
                    best_l = max(range(FLASH_N_LAYERS - 1), key=lambda i: self.R_per_layer[i])
                    avail = self.R_per_layer[best_l] - min_r_floor
                    if avail <= 0:
                        break
                    step = min(8, delta - taken, avail)
                    self.R_per_layer[best_l] -= step
                    taken += step
                self.R_per_layer[FLASH_N_LAYERS - 1] += taken
            assert sum(self.R_per_layer) == budget_before, (
                f"MTP_SLOTS redistribution broke budget: {sum(self.R_per_layer)} != {budget_before}"
            )
        self.hot_order: list[list[int]] = plc["hot_order"]

        self.promote_policy = os.environ.get(
            "VLLM_MOET_FLASH_PROMOTE_POLICY",
            "ema" if (self.target_slots.isdigit() and int(self.target_slots) <= 128) else "lru",
        ).strip().lower()
        assert self.promote_policy in ("ema", "lru"), f"Invalid VLLM_MOET_FLASH_PROMOTE_POLICY={self.promote_policy!r}"
        self.promote_window = int(os.environ.get("VLLM_MOET_FLASH_PROMOTE_WINDOW", "12"))
        self.promote_cap = int(os.environ.get("VLLM_MOET_FLASH_PROMOTE_CAP", "3" if self.promote_policy == "ema" else "4"))
        self.promote_every = int(os.environ.get(
            "VLLM_MOET_FLASH_PROMOTE_EVERY",
            "1" if (self.tp_size == 1 or self.promote_policy == "ema") else "8",
        ))
        self.promote_global_cap = int(os.environ.get(
            "VLLM_MOET_FLASH_PROMOTE_GLOBAL_CAP",
            "16" if self.promote_policy == "ema" else "0",
        ))
        self.ema_decay = float(os.environ.get("VLLM_MOET_FLASH_EMA_DECAY", "0.985"))
        self.ema_margin = float(os.environ.get("VLLM_MOET_FLASH_EMA_MARGIN", "1.5"))
        self.ema_min_delta = float(os.environ.get("VLLM_MOET_FLASH_EMA_MIN_DELTA", "4.5"))
        self.ema_mtp_weight = float(os.environ.get("VLLM_MOET_FLASH_EMA_MTP_WEIGHT", "2.0"))
        if self.is_leader and self.promote_policy == "ema":
            self.ema_scores = np.zeros((FLASH_N_LAYERS, FLASH_E), dtype=np.float32)
            for l_idx in range(FLASH_N_LAYERS):
                for rk, e_id in enumerate(self.hot_order[l_idx]):
                    self.ema_scores[l_idx, e_id] = np.float32(2.0 * np.exp(-rk / 64.0) / 64.0)
        else:
            self.ema_scores = None
        self.timeout_ms = int(os.environ.get("VLLM_MOET_FLASH_TIMEOUT_MS", "3000"))
        self.scratch_slots = int(os.environ.get("VLLM_MOET_FLASH_SCRATCH", "32"))
        self.cpu_prefill_max_m = int(os.environ.get("VLLM_MOET_FLASH_CPU_PREFILL_MAX_M", "96"))
        self.enable_promotions = os.environ.get("VLLM_MOET_FLASH_PROMOTIONS", "1") != "0"

        # Host-RAM page-cache discipline (default "smart" on <=320 GiB hosts like 246 GiB 4x5090, else "willneed")
        self.host_mem_gib = _host_mem_total_gib()
        default_madv = "smart" if (self.host_mem_gib > 0.0 and self.host_mem_gib < 320.0) else "willneed"
        self.madv_mode = os.environ.get("VLLM_MOET_FLASH_MADV_MODE", default_madv).strip().lower()
        assert self.madv_mode in ("smart", "willneed", "random", "none"), f"Invalid VLLM_MOET_FLASH_MADV_MODE={self.madv_mode!r}"
        self.smart_preload_cold = os.environ.get("VLLM_MOET_FLASH_SMART_PRELOAD_COLD", "1") != "0"
        # Smart host-RAM page-cache discipline:
        # On >=235 GiB hosts (e.g. 246.8 GiB 4x5090), after dropping dead /model/*.safetensors (240 GiB),
        # ALL 206.39 GiB (512/512 experts) fit cleanly in RAM (~21 GiB spare), so do NOT MADV_DONTNEED or
        # fadvise-drop resident records — otherwise LRU-evicted experts hit a 28-core filemap_add_folio spinlock storm!
        # Only drop resident pages when host RAM < 235 GiB.
        self.smart_fadvise_drop = os.environ.get(
            "VLLM_MOET_FLASH_SMART_FADVISE_DROP",
            "0" if self.host_mem_gib >= 235.0 else "1",
        ) != "0"
        self.follower_mmap = os.environ.get("VLLM_MOET_FLASH_FOLLOWER_MMAP", "1") != "0"

        self.layers: dict[int, _HybridLayer] = {}
        self.tier_ptr: int | None = None
        self.started = False
        self.err_flag = torch.zeros((1,), dtype=torch.int32, device=device)

        self.copy_stream = torch.cuda.Stream(device=device)
        self.ev_unmap: torch.cuda.Event | None = None
        self.ev_map_prev: torch.cuda.Event | None = None
        self.ev_map_cur: torch.cuda.Event | None = None
        self._pending_map_prev: tuple[int, list[tuple[_HybridLayer, int, int]]] | None = None
        self._pending_map_cur: tuple[int, list[tuple[_HybridLayer, int, int]]] | None = None
        self._promo_bank = 0

        # Pre-allocated static copy-stream buffers sized to compact SHARDED records (4x smaller at TP=4!)
        cap_max = max(self.promote_cap, 1)
        stage_slots = max(self.scratch_slots, cap_max)
        self.raw_stage_gpu = torch.empty((stage_slots, self.rec_shard_bytes), dtype=torch.uint8, device=device)
        self.host_bounce_ptr = int(self.cuda_ext.alloc_pinned_host_bytes(stage_slots * self.rec_shard_bytes))
        # 2-bank pinned host promotion bounce buffers -> ZERO cudaStreamSynchronize in after_step()!
        # When promote_global_cap > 0 (e.g. GlobEMA K_global=16), use compact flat bank (89.2 MiB vs 825.6 MiB -> -1.47 GiB RAM!)
        self._promo_cap_max = cap_max
        self._promo_layer_stride_b = cap_max * self.rec_shard_bytes
        if self.promote_global_cap > 0:
            self._promo_bank_bytes = self.promote_global_cap * self.rec_shard_bytes
            self._max_sync_entries = self.promote_global_cap
        else:
            self._promo_bank_bytes = FLASH_N_LAYERS * self._promo_layer_stride_b
            self._max_sync_entries = FLASH_N_LAYERS * cap_max
        self.promo_bounce_ptrs = [
            int(self.cuda_ext.alloc_pinned_host_bytes(self._promo_bank_bytes))
            for _ in range(2)
        ]
        self._ev_promo_bank: list[torch.cuda.Event | None] = [None, None]
        self.promo_vic_gpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_neg1_gpu = torch.full((cap_max,), -1, dtype=torch.int32, device=device)
        self.promo_slots_gpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_exps_gpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_vic_cpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_slots_cpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_exps_cpu = torch.empty((2, FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)

        # TP>1 lockstep promotion broadcast buffer: [1 + _max_sync_entries * 4] int32 CPU
        self._sync_buf = torch.zeros((1 + self._max_sync_entries * 4,), dtype=torch.int32, device="cpu")

        # 2 banks of scratch_slots prepared weights for double-buffered prefill streaming
        S = self.scratch_slots
        self.n_banks = 2 if os.environ.get("VLLM_MOET_FLASH_PREFILL_OVERLAP", "1") != "0" else 1
        self.scratch_banks = []
        for _ in range(self.n_banks):
            w1_s = torch.empty((S, self.n_shard // 128, FLASH_H // 32, 4, 32, 4), dtype=torch.uint32, device=device)
            w1sf_s = torch.empty((S, self.n_shard // 128, FLASH_H // 128, 128), dtype=torch.uint32, device=device)
            w2_s = torch.empty((S, FLASH_H // 128, self.n_shard // 32, 4, 32, 4), dtype=torch.uint32, device=device)
            w2sf_s = torch.empty((S, FLASH_H // 128, self.n_shard // 128, 128), dtype=torch.uint32, device=device)
            self.scratch_banks.append((w1_s, w1sf_s, w2_s, w2sf_s))
        self.scratch_round_table = torch.full((FLASH_E,), -1, dtype=torch.int32, device=device)
        self.scratch_dst_slots = torch.arange(S, dtype=torch.int32, device=device)

        self._step_num = 0
        self._early_state: dict[int, tuple] = {}

        # Optional Dual-Stream Hybrid Overlap (VLLM_MOET_FLASH_HYBRID_OVERLAP=1):
        # Runs resident GPU moe_w4a8 on moe_side_stream (prio 0) concurrently with Mixer + shared_experts
        # on high-priority main_stream (prio -1) while CPU computes misses concurrently with BOTH!
        self.hybrid_overlap = os.environ.get("VLLM_MOET_FLASH_HYBRID_OVERLAP", "0") == "1"
        self.moe_side_stream: torch.cuda.Stream | None = None
        self.ev_fork: torch.cuda.Event | None = None
        self.ev_join: torch.cuda.Event | None = None
        self.side_out_buf: torch.Tensor | None = None
        self._captures_whole_fn = None
        if self.hybrid_overlap:
            try:
                from vllm.models.mistral.mistral_large5.nvidia.routed_moe_overlap import (
                    _captures_whole_forward,
                    _install_main_stream_priority,
                    _install_node_priorities,
                )
                _install_main_stream_priority()
                _install_node_priorities()
                self._captures_whole_fn = _captures_whole_forward
            except Exception as exc:
                print(f"[FlashHybrid] WARNING: could not install stream/node priorities ({exc}); proceeding", flush=True)
            self.moe_side_stream = torch.cuda.Stream(device=device, priority=0)
            self.ev_fork = torch.cuda.Event()
            self.ev_join = torch.cuda.Event()
            self.side_out_buf = torch.empty((FLASH_MAX_M, FLASH_H), dtype=torch.bfloat16, device=device)

        stage_mib = stage_slots * self.rec_shard_bytes / (1024**2)
        pool_gib = sum(self.R_per_layer) * self.rec_shard_bytes / (1024**3)
        if self.is_leader:
            self._miss_buf = np.empty((4096, 4), dtype=np.int32)
            self._use_meta = np.empty((2048, 3), dtype=np.int32)
            self._use_ids = np.empty((2048, FLASH_MAX_PAIRS), dtype=np.int16)

            avail = sorted(os.sched_getaffinity(0))
            worker_spec = os.environ.get("VLLM_MOET_FLASH_POOL_CPUS", "").strip()
            if worker_spec:
                self.pool_cpus = [int(x) for x in worker_spec.split(",") if x.strip()]
            else:
                # Default: reserve first 2 CPUs in affinity set for OS/vLLM + dispatcher, up to 60 workers
                self.pool_cpus = avail[2 : min(len(avail), 62)] if len(avail) >= 6 else avail
            disp_env = os.environ.get("VLLM_MOET_FLASH_DISPATCHER_CPU", "").strip()
            self.dispatcher_cpu = int(disp_env) if disp_env else (avail[1] if len(avail) > 1 else avail[0])
            self.max_waves = int(os.environ.get("VLLM_MOET_FLASH_WAVES", "8"))
            self.spin_us = int(os.environ.get("VLLM_MOET_FLASH_SPIN_US", "5000"))

            c_cpus = (ctypes.c_int * len(self.pool_cpus))(*self.pool_cpus)
            self.tier_ptr = self.tier_lib.flash_tier_create(
                FLASH_N_LAYERS, len(self.pool_cpus), c_cpus, self.dispatcher_cpu, self.max_waves, self.spin_us
            )
            print(
                f"[FlashHybrid rank=0/{self.tp_size}] Initialized: target_slots={self.target_slots} "
                f"(sum={sum(self.R_per_layer)} slots = {pool_gib:.2f} GiB/card, R36={self.R_per_layer[-1]}, N_shard={self.n_shard}), "
                f"scratch={S}x{self.n_banks}, stage={stage_mib:.1f} MiB, policy={self.promote_policy}"
                f"(every={self.promote_every},cap={self.promote_cap},gcap={self.promote_global_cap}), "
                f"madv={self.madv_mode} (host={self.host_mem_gib:.0f} GiB, follower_mmap={int(self.follower_mmap)}), "
                f"CPU pool={len(self.pool_cpus)}t (disp={self.dispatcher_cpu}, waves={self.max_waves})",
                flush=True,
            )
        else:
            print(
                f"[FlashHybrid rank={self.tp_rank}/{self.tp_size}] Follower initialized: "
                f"target_slots={self.target_slots} ({pool_gib:.2f} GiB/card, N_shard={self.n_shard}, "
                f"stage={stage_mib:.1f} MiB, mmap={int(self.follower_mmap)}, zero RAM dup)",
                flush=True,
            )

    def register_layer(self, layer_id: int) -> _HybridLayer:
        assert layer_id not in self.layers, f"Duplicate layer_id {layer_id}"
        R = self.R_per_layer[layer_id] if layer_id < len(self.R_per_layer) else self.R_per_layer[-1]
        dev = self.device
        store_path = str(self.store_dir / f"layer{layer_id:02d}.bin")

        if self.is_leader:
            madv_init = 2 if self.madv_mode == "willneed" else (1 if self.madv_mode in ("smart", "random") else 0)
            store_ptr = int(self.cuda_ext.mmap_store_file(store_path, FLASH_LAYER_BYTES, madv_init))
            store_fd = -1
        elif self.follower_mmap:
            # Linux MAP_SHARED maps identical OS page-cache pages across all TP processes (0 RAM duplication!)
            store_ptr = int(self.cuda_ext.mmap_store_file(store_path, FLASH_LAYER_BYTES, 1))
            store_fd = -1
        else:
            store_ptr = 0
            store_fd = int(self.cuda_ext.open_store_fd(store_path))

        w1_p = torch.empty((R, self.n_shard // 128, FLASH_H // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w1sf_p = torch.empty((R, self.n_shard // 128, FLASH_H // 128, 128), dtype=torch.uint32, device=dev)
        w2_p = torch.empty((R, FLASH_H // 128, self.n_shard // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w2sf_p = torch.empty((R, FLASH_H // 128, self.n_shard // 128, 128), dtype=torch.uint32, device=dev)

        init_exps = self.hot_order[layer_id][:R]
        init_exps_cpu = torch.tensor(init_exps, dtype=torch.int32, device="cpu")
        slot_map_cpu = np.full((FLASH_E,), -1, dtype=np.int32)
        lru = OrderedDict()
        for slot, e in enumerate(init_exps):
            slot_map_cpu[e] = slot
            lru[e] = slot
        slot_map = torch.from_numpy(slot_map_cpu).to(dev)

        S = self.scratch_slots
        for i0 in range(0, R, S):
            i1 = min(R, i0 + S)
            exps_t = init_exps_cpu[i0:i1].contiguous()
            slots_t = torch.arange(i0, i1, dtype=torch.int32, device=dev)
            self.cuda_ext.h2d_and_repack_slots_tp(
                store_ptr, store_fd, self.host_bounce_ptr,
                exps_t, slots_t, self.raw_stage_gpu,
                w1_p, w1sf_p, w2_p, w2sf_p,
                self.n_shard, self.n_off,
            )
        torch.cuda.synchronize(dev)

        # Smart host-RAM page-cache discipline: unmap resident PTEs on every rank right after copying to VRAM.
        # (Cold-only MADV_WILLNEED runs in ensure_started() AFTER POSIX_FADV_DONTNEED drops the ~79 GiB resident
        # pages so peak page cache stays ~127 GiB instead of 206 GiB on a 246 GiB host!)
        cold_exps = self.hot_order[layer_id][R:]
        cold_exps_cpu = torch.tensor(cold_exps, dtype=torch.int32, device="cpu")
        if self.madv_mode == "smart" and self.smart_fadvise_drop and store_ptr != 0:
            self.cuda_ext.madvise_records(store_ptr, FLASH_LAYER_BYTES, init_exps_cpu, FLASH_REC_BYTES, 0)

        req_h = req_d = ack_h = ack_d = 0
        if self.is_leader:
            req_b = int(self.tier_lib.flash_req_bytes())
            ack_b = int(self.tier_lib.flash_ack_bytes())
            req_h = int(self.cuda_ext.alloc_mapped_host_bytes(req_b))
            req_d = int(self.cuda_ext.host_ptr_to_dev_ptr(req_h))
            ack_h = int(self.cuda_ext.alloc_mapped_host_bytes(ack_b))
            ack_d = int(self.cuda_ext.host_ptr_to_dev_ptr(ack_h))
            self.tier_lib.flash_tier_bind_layer(self.tier_ptr, layer_id, store_ptr, req_h, ack_h)

        hl = _HybridLayer(
            layer_id=layer_id,
            R=R,
            w1_pool=w1_p,
            w1_sf_pool=w1sf_p,
            w2_pool=w2_p,
            w2_sf_pool=w2sf_p,
            slot_map=slot_map,
            mapped_ids_buf=torch.empty((FLASH_MAX_M, FLASH_TOPK), dtype=torch.int32, device=dev),
            dev_seq=torch.zeros((1,), dtype=torch.int32, device=dev),
            store_host_ptr=store_ptr,
            store_fd=store_fd,
            store_path=store_path,
            init_resident_cpu=init_exps_cpu,
            init_cold_cpu=cold_exps_cpu,
            req_host_ptr=req_h,
            req_dev_ptr=req_d,
            ack_host_ptr=ack_h,
            ack_dev_ptr=ack_d,
            lru=lru,
            slot_to_exp=list(init_exps),
            last_miss_step={},
            routed_last=set(),
        )
        self.layers[layer_id] = hl
        return hl

    def ensure_started(self) -> None:
        if not self.started:
            self.started = True
            if self.is_leader and self.madv_mode == "smart":
                import time as _t
                from concurrent.futures import ThreadPoolExecutor

                t0 = _t.time()
                # 1. Evict dead checkpoint safetensors (/model + /exl3) from OS page cache!
                #    On a 256 GiB host, the 240.5 GiB official safetensors would otherwise fill 100% of page
                #    cache and evict cold MXFP4 store records back to NVMe, causing 300+ MB/s decode page faults!
                dropped_ckpt_files = 0
                for env_k, fallback_dir in (
                    ("VLLM_MOET_FLASH_MODEL_DIR", "/model"),
                    ("VLLM_MOET_FLASH_EXL3_CKPT", "/exl3"),
                ):
                    d_str = os.environ.get(env_k, fallback_dir).strip()
                    if d_str and os.path.isdir(d_str):
                        for fn in os.listdir(d_str):
                            if fn.endswith(".safetensors"):
                                fp = os.path.join(d_str, fn)
                                try:
                                    fd = os.open(fp, os.O_RDONLY)
                                    try:
                                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                                        dropped_ckpt_files += 1
                                    finally:
                                        os.close(fd)
                                except OSError:
                                    pass
                if self.smart_fadvise_drop:
                    # 2. Drop GPU-resident hot expert records (~79-82 GiB) from OS page cache!
                    for hl in self.layers.values():
                        self.cuda_ext.fadvise_dontneed_records(
                            hl.store_path, FLASH_LAYER_BYTES, hl.init_resident_cpu, FLASH_REC_BYTES
                        )
                if self.smart_preload_cold:
                    # 3. Synchronously pre-fault (and mlock if ample RAM headroom) ONLY the (512 - R) cold experts
                    #    (~124 GiB) into the freed ~220 GiB RAM so decode has ZERO NVMe major page faults!
                    cold_gib = sum(int(hl.init_cold_cpu.numel()) for hl in self.layers.values()) * FLASH_REC_BYTES / (1024**3)
                    mlock_env = os.environ.get("VLLM_MOET_FLASH_MLOCK_COLD", "auto").strip().lower()
                    if mlock_env in ("1", "true", "yes"):
                        do_mlock = True
                    elif mlock_env in ("0", "false", "no"):
                        do_mlock = False
                    else:
                        # When all 512/512 experts fit in RAM (smart_fadvise_drop=False on >=235 GiB hosts),
                        # synchronous prefault WITHOUT mlock avoids Unevictable swap pressure while keeping 100% PTEs hot!
                        do_mlock = bool(self.smart_fadvise_drop and self.host_mem_gib > 0.0 and cold_gib < 0.68 * self.host_mem_gib)
                    if hasattr(self.cuda_ext, "prefault_records"):
                        def _pf_cold(hl: _HybridLayer) -> int:
                            if hl.store_host_ptr != 0 and hl.init_cold_cpu.numel() > 0:
                                return int(self.cuda_ext.prefault_records(
                                    hl.store_host_ptr, FLASH_LAYER_BYTES, hl.init_cold_cpu, FLASH_REC_BYTES, do_mlock
                                ))
                            return 0
                        with ThreadPoolExecutor(max_workers=12) as ex:
                            tot_b = sum(ex.map(_pf_cold, self.layers.values()))
                        res_b = 0
                        if not self.smart_fadvise_drop:
                            # Also synchronously pre-fault (WITHOUT mlock) the R initially-resident experts so all
                            # 512/512 experts have live RAM pages & PTEs -> 0 major/minor page faults on LRU evictions!
                            def _pf_res(hl: _HybridLayer) -> int:
                                if hl.store_host_ptr != 0 and hl.init_resident_cpu.numel() > 0:
                                    return int(self.cuda_ext.prefault_records(
                                        hl.store_host_ptr, FLASH_LAYER_BYTES, hl.init_resident_cpu, FLASH_REC_BYTES, False
                                    ))
                                return 0
                            with ThreadPoolExecutor(max_workers=12) as ex:
                                res_b = sum(ex.map(_pf_res, self.layers.values()))
                        dt_pf = _t.time() - t0
                        print(
                            f"[FlashHybrid] Smart page-cache ready in {dt_pf:.1f}s: "
                            f"dropped {dropped_ckpt_files} ckpt safetensors; "
                            f"{'mlocked' if do_mlock else 'prefaulted'} {tot_b / 1024**3:.1f}/{cold_gib:.1f} GiB cold "
                            f"+ prefaulted {res_b / 1024**3:.1f} GiB resident experts in RAM (512/512 hot)!",
                            flush=True,
                        )
                    else:
                        for hl in self.layers.values():
                            if hl.store_host_ptr != 0 and hl.init_cold_cpu.numel() > 0:
                                self.cuda_ext.madvise_records(
                                    hl.store_host_ptr, FLASH_LAYER_BYTES, hl.init_cold_cpu, FLASH_REC_BYTES, 1
                                )
            if self.is_leader and self.tier_lib is not None:
                self.tier_lib.flash_tier_start(self.tier_ptr)
                print(
                    f"[FlashHybrid] CPU tier dispatcher + {len(self.pool_cpus)} workers STARTED "
                    f"({len(self.layers)} layers, madv={self.madv_mode}, "
                    f"fadv_drop={int(self.smart_fadvise_drop)}, preload_cold={int(self.smart_preload_cold)})",
                    flush=True,
                )

    def early_publish(
        self,
        layer_id: int,
        routed_input: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        clamp_scale: float = 16.0,
    ) -> None:
        self.ensure_started()
        hl = self.layers[layer_id]
        M = int(topk_ids.shape[0])
        assert M <= FLASH_MAX_M
        mapped = hl.mapped_ids_buf[:M]
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        x_c = routed_input.contiguous()
        if self.is_leader:
            self.cuda_ext.publish_flash_hybrid(
                x_c, ids_c, wts_c, hl.slot_map, mapped, hl.dev_seq, hl.req_dev_ptr
            )
        else:
            self.cuda_ext.remap_only_flash_hybrid(ids_c, hl.slot_map, mapped)

        can_ovl = False
        if self.hybrid_overlap and self.moe_side_stream is not None and self.side_out_buf is not None:
            if not torch.cuda.is_current_stream_capturing():
                can_ovl = True
            elif self._captures_whole_fn is not None:
                can_ovl = bool(self._captures_whole_fn())

        if can_ovl:
            main_st = torch.cuda.current_stream(self.device)
            out = self.side_out_buf[:M]
            self.ev_fork.record(main_st)
            with torch.cuda.stream(self.moe_side_stream):
                self.moe_side_stream.wait_event(self.ev_fork)
                self.moe_mod.run_moe_w4a8_sm120(
                    x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                    mapped, wts_c, out,
                    clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
                    decode_max_m=FLASH_MAX_M, pf_depth=4, use_ef=1,
                )
                self.ev_join.record(self.moe_side_stream)
            self._early_state[layer_id] = (x_c, mapped, wts_c, out, True)
        else:
            self._early_state[layer_id] = (x_c, mapped, wts_c, None, False)

    def finish_shortcut_moe(self, layer_id: int, clamp_scale: float = 16.0) -> torch.Tensor:
        x_c, mapped, wts_c, side_out, overlapped = self._early_state.pop(layer_id)
        hl = self.layers[layer_id]
        if overlapped:
            main_st = torch.cuda.current_stream(self.device)
            main_st.wait_event(self.ev_join)
            out = side_out
        else:
            out = torch.empty_like(x_c)
            self.moe_mod.run_moe_w4a8_sm120(
                x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                mapped, wts_c, out,
                clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
                decode_max_m=FLASH_MAX_M, pf_depth=4, use_ef=1,
            )
        if self.is_leader:
            self.cuda_ext.wait_inject_flash_hybrid(
                out, hl.dev_seq, hl.req_dev_ptr, hl.ack_dev_ptr, self.err_flag, self.timeout_ms
            )
        return out

    def apply_direct(
        self,
        layer_id: int,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        clamp_scale: float = 16.0,
    ) -> None:
        self.ensure_started()
        hl = self.layers[layer_id]
        M = int(topk_ids.shape[0])
        if M == 0:
            return
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        x_c = hidden_states.contiguous()

        if M <= FLASH_MAX_M:
            mapped = hl.mapped_ids_buf[:M]
            if self.is_leader:
                self.cuda_ext.publish_flash_hybrid(
                    x_c, ids_c, wts_c, hl.slot_map, mapped, hl.dev_seq, hl.req_dev_ptr
                )
            else:
                self.cuda_ext.remap_only_flash_hybrid(ids_c, hl.slot_map, mapped)
            self.moe_mod.run_moe_w4a8_sm120(
                x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                mapped, wts_c, output,
                clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
                decode_max_m=FLASH_MAX_M, pf_depth=4, use_ef=1,
            )
            if self.is_leader:
                self.cuda_ext.wait_inject_flash_hybrid(
                    output, hl.dev_seq, hl.req_dev_ptr, hl.ack_dev_ptr, self.err_flag, self.timeout_ms
                )
            return

        # ---- Short-prompt fast chunked CPU-tier prefill (32 < M <= cpu_prefill_max_m):
        #      Avoids streaming ~250 missing experts x 37 layers over PCIe for a 42-96 token prompt
        #      (TTFT ~45 ms instead of 1,353 ms = 30x faster, 100% bit-exact!). ----
        if M <= self.cpu_prefill_max_m and not torch.cuda.is_current_stream_capturing():
            main_stream = torch.cuda.current_stream(self.device)
            self._flush_pending_maps(main_stream)
            for m0 in range(0, M, FLASH_MAX_M):
                m1 = min(m0 + FLASH_MAX_M, M)
                sm = m1 - m0
                mapped = hl.mapped_ids_buf[:sm]
                xs = x_c[m0:m1].contiguous()
                is_ = ids_c[m0:m1].contiguous()
                ws = wts_c[m0:m1].contiguous()
                os_ = output[m0:m1]
                if self.is_leader:
                    self.cuda_ext.publish_flash_hybrid(
                        xs, is_, ws, hl.slot_map, mapped, hl.dev_seq, hl.req_dev_ptr
                    )
                else:
                    self.cuda_ext.remap_only_flash_hybrid(is_, hl.slot_map, mapped)
                self.moe_mod.run_moe_w4a8_sm120(
                    xs, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                    mapped, ws, os_,
                    clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
                    decode_max_m=FLASH_MAX_M, pf_depth=4, use_ef=1,
                )
                if self.is_leader:
                    self.cuda_ext.wait_inject_flash_hybrid(
                        os_, hl.dev_seq, hl.req_dev_ptr, hl.ack_dev_ptr, self.err_flag, self.timeout_ms
                    )
            return

        # ---- Eager / Piecewise Prefill (M > cpu_prefill_max_m): resident pass + double-buffered streamed scratch ----
        main_stream = torch.cuda.current_stream(self.device)
        # Ensure GPU slot_map matches CPU hl.lru 100% before running prefill resident + missing split!
        self._flush_pending_maps(main_stream)

        mapped = torch.empty_like(ids_c)
        self.cuda_ext.prefill_remap(ids_c, hl.slot_map, mapped)
        self.moe_mod.run_moe_w4a8_sm120(
            x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
            mapped, wts_c, output,
            clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
            decode_max_m=0, pf_depth=4, use_ef=0,
        )

        main_stream.wait_stream(self.copy_stream)

        ids_cpu = ids_c.cpu().numpy().reshape(-1)
        valid_ids = ids_cpu[(ids_cpu >= 0) & (ids_cpu < FLASH_E)]
        if valid_ids.size == 0:
            return
        uniq = np.unique(valid_ids)
        resident_set = hl.lru
        missing = [int(e) for e in uniq if int(e) not in resident_set]
        if not missing:
            return

        S = self.scratch_slots
        rounds = [missing[i : i + S] for i in range(0, len(missing), S)]
        round_out = torch.empty_like(output)
        round_mapped = torch.empty_like(ids_c)
        events = [torch.cuda.Event() for _ in range(len(rounds))]
        done_events = [torch.cuda.Event() for _ in range(self.n_banks)]

        def _stage_round(r_idx: int) -> None:
            bank = r_idx % self.n_banks
            w1_s, w1sf_s, w2_s, w2sf_s = self.scratch_banks[bank]
            exps = rounds[r_idx]
            exps_cpu = torch.tensor(exps, dtype=torch.int32, device="cpu")
            with torch.cuda.stream(self.copy_stream):
                if r_idx >= self.n_banks:
                    self.copy_stream.wait_event(done_events[bank])
                self.cuda_ext.h2d_and_repack_slots_tp(
                    hl.store_host_ptr, hl.store_fd, self.host_bounce_ptr,
                    exps_cpu, self.scratch_dst_slots[: len(exps)],
                    self.raw_stage_gpu, w1_s, w1sf_s, w2_s, w2sf_s,
                    self.n_shard, self.n_off,
                )
                events[r_idx].record(self.copy_stream)

        _stage_round(0)
        for r_idx, exps in enumerate(rounds):
            if r_idx + 1 < len(rounds) and self.n_banks >= 2:
                _stage_round(r_idx + 1)
            bank = r_idx % self.n_banks
            w1_s, w1sf_s, w2_s, w2sf_s = self.scratch_banks[bank]
            main_stream.wait_event(events[r_idx])
            rtab = np.full((FLASH_E,), -1, dtype=np.int32)
            for si, e in enumerate(exps):
                rtab[e] = si
            self.scratch_round_table.copy_(torch.from_numpy(rtab), non_blocking=False)
            self.cuda_ext.prefill_remap(ids_c, self.scratch_round_table, round_mapped)
            self.moe_mod.run_moe_w4a8_sm120(
                x_c, w1_s, w1sf_s, w2_s, w2sf_s,
                round_mapped, wts_c, round_out,
                clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=len(exps),
                decode_max_m=0, pf_depth=4, use_ef=0,
            )
            output.add_(round_out)
            done_events[bank].record(main_stream)

    def _commit_map_plan(self, pending: tuple[int, list[tuple[_HybridLayer, int, int]]]) -> None:
        bank, exec_plan = pending
        for hl, l, k in exec_plan:
            self.cuda_ext.update_slot_map(
                hl.slot_map, self.promo_exps_gpu[bank, l, :k], self.promo_slots_gpu[bank, l, :k]
            )

    def _flush_pending_maps(self, main_stream: torch.cuda.Stream) -> None:
        if self.ev_unmap is not None:
            main_stream.wait_event(self.ev_unmap)
            self.ev_unmap = None
        if self.ev_map_prev is not None:
            main_stream.wait_event(self.ev_map_prev)
            self.ev_map_prev = None
        if self._pending_map_prev is not None:
            self._commit_map_plan(self._pending_map_prev)
            self._pending_map_prev = None
        if self.ev_map_cur is not None:
            main_stream.wait_event(self.ev_map_cur)
            self.ev_map_cur = None
        if self._pending_map_cur is not None:
            self._commit_map_plan(self._pending_map_cur)
            self._pending_map_cur = None

    def before_step(self) -> None:
        if not self.started:
            return
        main_stream = torch.cuda.current_stream(self.device)
        if self.ev_unmap is not None:
            main_stream.wait_event(self.ev_unmap)
            self.ev_unmap = None
        if self.ev_map_prev is not None:
            main_stream.wait_event(self.ev_map_prev)
            self.ev_map_prev = None
        if self._pending_map_prev is not None:
            # Deterministic lockstep slot_map activation across all TP ranks before step starts!
            self._commit_map_plan(self._pending_map_prev)
            self._pending_map_prev = None
        self.ev_map_prev = self.ev_map_cur
        self.ev_map_cur = None
        self._pending_map_prev = self._pending_map_cur
        self._pending_map_cur = None

    def _compute_leader_promotions(self) -> list[tuple[int, list[int], list[int], list[int]]]:
        """Rank 0 drains CPU tier rings and returns [(layer, victims, slots, accepted_new_exps)]."""
        n_u = int(self.tier_lib.flash_tier_drain_uses(
            self.tier_ptr, self._use_meta.ctypes.data, self._use_ids.ctypes.data, 2048
        ))
        is_ema = (self.promote_policy == "ema" and self.ema_scores is not None)
        if is_ema and n_u > 0:
            self.ema_scores *= np.float32(self.ema_decay ** max(1, self.promote_every))

        touched_layers: set[int] = set()
        for i in range(n_u):
            l = int(self._use_meta[i, 1])
            n = int(self._use_meta[i, 2])
            hl = self.layers.get(l)
            if hl is None:
                continue
            if l not in touched_layers:
                hl.routed_last.clear()
                touched_layers.add(l)
            row = self._use_ids[i, :n]
            valid = row[(row >= 0) & (row < FLASH_E)]
            if is_ema and valid.size > 0:
                np.add.at(self.ema_scores[l], valid, 1.0)
            for e_raw in valid:
                e = int(e_raw)
                hl.routed_last.add(e)
                if (not is_ema) and (e in hl.lru):
                    hl.lru.move_to_end(e)

        n_m = int(self.tier_lib.flash_tier_drain_misses(
            self.tier_ptr, self._miss_buf.ctypes.data, 4096
        ))
        if (not self.enable_promotions) or n_m == 0:
            return []

        if is_ema:
            layer_cands: dict[int, set[int]] = {}
            for i in range(n_m):
                l = int(self._miss_buf[i, 1])
                e = int(self._miss_buf[i, 2])
                hl = self.layers.get(l)
                if hl is not None and 0 <= e < FLASH_E and e not in hl.lru:
                    layer_cands.setdefault(l, set()).add(e)

            all_pairs: list[tuple[float, int, int, int]] = []
            for l, cands in layer_cands.items():
                hl = self.layers[l]
                sc = self.ema_scores[l]
                w_l = self.ema_mtp_weight if l == FLASH_N_LAYERS - 1 else 1.0
                cold_sorted = sorted(cands, key=lambda x: float(sc[x]), reverse=True)[: self.promote_cap]
                elig_vics = [c for c in hl.lru if c not in hl.routed_last]
                elig_vics.sort(key=lambda x: float(sc[x]))
                for ce, ve in zip(cold_sorted, elig_vics):
                    sce, sve = float(sc[ce]), float(sc[ve])
                    if sce > sve * self.ema_margin + self.ema_min_delta:
                        all_pairs.append((w_l * (sce - sve), l, ve, ce))

            all_pairs.sort(key=lambda x: x[0], reverse=True)
            k_lim = self.promote_global_cap if self.promote_global_cap > 0 else len(all_pairs)
            by_l: dict[int, tuple[list[int], list[int], list[int]]] = {}
            for _g, l, vic, ce in all_pairs[:k_lim]:
                hl = self.layers[l]
                if vic in hl.lru and ce not in hl.lru:
                    sl = hl.lru.pop(vic)
                    hl.slot_to_exp[sl] = ce
                    hl.lru[ce] = sl
                    vl, sls, el = by_l.setdefault(l, ([], [], []))
                    vl.append(vic)
                    sls.append(sl)
                    el.append(ce)
            return [(l, vl, sls, el) for l, (vl, sls, el) in by_l.items()]

        # Legacy LRU policy with fixed per-seq step-delta admission (prevents same-step multi-token self-triggering)
        seen_seq_e: set[tuple[int, int, int]] = set()
        per_layer_promo: dict[int, list[int]] = {}
        for i in range(n_m):
            seq = int(self._miss_buf[i, 0])
            l = int(self._miss_buf[i, 1])
            e = int(self._miss_buf[i, 2])
            if (seq, l, e) in seen_seq_e:
                continue
            seen_seq_e.add((seq, l, e))
            hl = self.layers.get(l)
            if hl is None or e in hl.lru:
                continue
            prev_seq = hl.last_miss_step.get(e, -10**9)
            delta = seq - prev_seq
            admit = (self.promote_window == 0) or (1 <= delta <= self.promote_window)
            hl.last_miss_step[e] = seq
            if admit:
                lst = per_layer_promo.setdefault(l, [])
                if len(lst) < self.promote_cap and e not in lst:
                    lst.append(e)

        plan_ops: list[tuple[int, list[int], list[int], list[int]]] = []
        total_acc = 0
        for l, new_exps in per_layer_promo.items():
            hl = self.layers[l]
            victims: list[int] = []
            slots: list[int] = []
            accepted: list[int] = []
            for e in new_exps:
                if self.promote_global_cap > 0 and total_acc >= self.promote_global_cap:
                    break
                vic = None
                for cand in hl.lru:
                    if cand not in hl.routed_last:
                        vic = cand
                        break
                if vic is None:
                    break
                sl = hl.lru.pop(vic)
                victims.append(vic)
                slots.append(sl)
                accepted.append(e)
                hl.slot_to_exp[sl] = e
                hl.lru[e] = sl
                total_acc += 1
            if accepted:
                plan_ops.append((l, victims, slots, accepted))
        return plan_ops

    def after_step(self) -> None:
        if not self.started:
            return
        self._step_num += 1
        if not self.enable_promotions:
            if self.is_leader and self._step_num % 500 == 0:
                self._log_kpi()
            return

        if self.tp_size == 1:
            plan_ops = self._compute_leader_promotions()
        else:
            if self._step_num % self.promote_every != 0:
                if self.is_leader and self._step_num % 500 == 0:
                    self._log_kpi()
                return
            import torch.distributed as dist

            if self.is_leader:
                plan_ops = self._compute_leader_promotions()
                idx = 1
                cnt = 0
                for l, victims, slots, accepted in plan_ops:
                    for vic, sl, new_e in zip(victims, slots, accepted):
                        if cnt >= self._max_sync_entries:
                            break
                        self._sync_buf[idx] = l
                        self._sync_buf[idx + 1] = vic
                        self._sync_buf[idx + 2] = sl
                        self._sync_buf[idx + 3] = new_e
                        idx += 4
                        cnt += 1
                self._sync_buf[0] = cnt
                dist.broadcast(self._sync_buf, src=self.tp_src_rank, group=self.tp_cpu_group)
            else:
                dist.broadcast(self._sync_buf, src=self.tp_src_rank, group=self.tp_cpu_group)
                cnt = int(self._sync_buf[0].item())
                by_l: dict[int, tuple[list[int], list[int], list[int]]] = {}
                for i in range(cnt):
                    base = 1 + i * 4
                    l = int(self._sync_buf[base].item())
                    vic = int(self._sync_buf[base + 1].item())
                    sl = int(self._sync_buf[base + 2].item())
                    new_e = int(self._sync_buf[base + 3].item())
                    hl = self.layers[l]
                    hl.lru.pop(vic, None)
                    hl.slot_to_exp[sl] = new_e
                    hl.lru[new_e] = sl
                    v_l, s_l, e_l = by_l.setdefault(l, ([], [], []))
                    v_l.append(vic)
                    s_l.append(sl)
                    e_l.append(new_e)
                plan_ops = [(l, v_l, s_l, e_l) for l, (v_l, s_l, e_l) in by_l.items()]

        if plan_ops:
            main_stream = torch.cuda.current_stream(self.device)
            if self._pending_map_cur is not None:
                # Defensive: if after_step() was called without an intervening before_step(), flush cleanly first.
                self._flush_pending_maps(main_stream)
            if self.ev_map_prev is not None:
                self.copy_stream.wait_event(self.ev_map_prev)

            ev_main_done = torch.cuda.Event()
            ev_main_done.record(main_stream)

            bank = self._promo_bank
            self._promo_bank ^= 1

            # Wait ONLY for this host bounce bank from 2 promotions ago (already finished -> ~0 us wait!).
            # Gather all promoted expert shards into promo_bounce_ptrs[bank] on CPU WITHOUT synchronizing
            # copy_stream -> overlaps 100% with the running GPU decode step (eliminates 753 host stalls!).
            prev_bank_ev = self._ev_promo_bank[bank]
            if prev_bank_ev is not None:
                prev_bank_ev.synchronize()

            use_async_bounce = (
                hasattr(self.cuda_ext, "gather_shards_to_bounce")
                and hasattr(self.cuda_ext, "h2d_from_bounce_and_repack_sharded")
            )
            use_batched_gather = use_async_bounce and hasattr(self.cuda_ext, "gather_all_layers_to_bounce")
            exec_plan: list[tuple[_HybridLayer, int, int]] = []
            bounce_dsts: list[int] = []
            g_ptrs: list[int] = []
            g_fds: list[int] = []
            g_exps: list[int] = []
            g_cnts: list[int] = []
            off_b = 0
            for l, victims, slots, accepted in plan_ops:
                hl = self.layers[l]
                k = len(accepted)
                if self.promote_global_cap > 0:
                    if off_b + k * self.rec_shard_bytes > self._promo_bank_bytes:
                        break
                    dst_ptr = self.promo_bounce_ptrs[bank] + off_b
                    off_b += k * self.rec_shard_bytes
                else:
                    dst_ptr = self.promo_bounce_ptrs[bank] + l * self._promo_layer_stride_b
                for idx_k in range(k):
                    self.promo_vic_cpu[bank, l, idx_k] = victims[idx_k]
                    self.promo_slots_cpu[bank, l, idx_k] = slots[idx_k]
                    self.promo_exps_cpu[bank, l, idx_k] = accepted[idx_k]
                if use_batched_gather:
                    g_ptrs.append(hl.store_host_ptr)
                    g_fds.append(hl.store_fd)
                    g_exps.extend(accepted)
                    g_cnts.append(k)
                elif use_async_bounce:
                    self.cuda_ext.gather_shards_to_bounce(
                        hl.store_host_ptr, hl.store_fd,
                        dst_ptr,
                        self.promo_exps_cpu[bank, l, :k],
                        self.n_shard, self.n_off,
                    )
                exec_plan.append((hl, l, k))
                bounce_dsts.append(dst_ptr)

            if use_batched_gather and g_cnts:
                self.cuda_ext.gather_all_layers_to_bounce(
                    g_ptrs, g_fds, bounce_dsts, g_exps, g_cnts,
                    self.n_shard, self.n_off,
                )

            ev_u = torch.cuda.Event()
            ev_m = torch.cuda.Event()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ev_main_done)

                for hl, l, k in exec_plan:
                    self.promo_vic_gpu[bank, l, :k].copy_(self.promo_vic_cpu[bank, l, :k], non_blocking=True)
                    self.promo_slots_gpu[bank, l, :k].copy_(self.promo_slots_cpu[bank, l, :k], non_blocking=True)
                    self.promo_exps_gpu[bank, l, :k].copy_(self.promo_exps_cpu[bank, l, :k], non_blocking=True)
                    self.cuda_ext.update_slot_map(hl.slot_map, self.promo_vic_gpu[bank, l, :k], self.promo_neg1_gpu[:k])
                ev_u.record(self.copy_stream)

                for (hl, l, k), dst_ptr in zip(exec_plan, bounce_dsts):
                    if use_async_bounce:
                        self.cuda_ext.h2d_from_bounce_and_repack_sharded(
                            dst_ptr,
                            self.promo_slots_gpu[bank, l, :k], self.raw_stage_gpu,
                            hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                            self.n_shard,
                        )
                    else:
                        self.cuda_ext.h2d_and_repack_slots_tp(
                            hl.store_host_ptr, hl.store_fd, self.host_bounce_ptr,
                            self.promo_exps_cpu[bank, l, :k], self.promo_slots_gpu[bank, l, :k], self.raw_stage_gpu,
                            hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                            self.n_shard, self.n_off,
                        )
                ev_m.record(self.copy_stream)

            self._ev_promo_bank[bank] = ev_m
            self.ev_unmap = ev_u
            self.ev_map_cur = ev_m
            self._pending_map_cur = (bank, exec_plan)

        if self.is_leader and self._step_num % 500 == 0:
            self._log_kpi()

    def _log_kpi(self) -> None:
        err_val = int(self.err_flag.item())
        assert err_val == 0, f"[FlashHybrid] FATAL fail-closed CPU tier error={err_val} at step {self._step_num}"
        st = np.zeros((6,), dtype=np.int64)
        self.tier_lib.flash_tier_stats(self.tier_ptr, st.ctypes.data)
        tot_p = max(1, int(st[3]))
        hit = 1.0 - float(st[2]) / tot_p
        print(
            f"[FlashHybrid KPI step={self._step_num} tp={self.tp_size}] hit={hit:.4f} misses={int(st[2])}/{tot_p} "
            f"cpu_us={int(st[4])} gpu_wait_us={int(st[5])}",
            flush=True,
        )


def get_flash_hybrid_runtime(device: torch.device | None = None) -> FlashHybridRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        dev = device if device is not None else torch.device(f"cuda:{torch.cuda.current_device()}")
        _RUNTIME = FlashHybridRuntime(dev)
    return _RUNTIME


def _prefix_to_moe_ord(prefix: str) -> int:
    """Map vLLM MoE layer prefix -> 0..35 (main 36 MoE layers) or 36 (MTP layer 52)."""
    m = re.search(r"layers\.(\d+)\.", prefix)
    assert m is not None, f"Cannot parse layer index from prefix {prefix!r}"
    blk = int(m.group(1))
    params_path = "/model/params.json"
    if not os.path.isfile(params_path):
        params_path = os.path.join(os.environ.get("VLLM_MOET_FLASH_MODEL_DIR", "/model"), "params.json")
    from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
    params = json.loads(open(params_path, encoding="utf-8").read())
    pat = params["hybrid_layer_pattern"]
    sb = blocks_of_sublayers(pat)
    n_blocks = max(sb) + 1  # 52
    if blk >= n_blocks:
        return FLASH_N_LAYERS - 1  # 36
    moe_blks = [sb[i] for i, ch in enumerate(pat) if ch == "E"]
    assert blk in moe_blks, f"Block {blk} is not an MoE block! moe_blks={moe_blks}"
    return moe_blks.index(blk)


def build_flash_hybrid_moe_method(moe, prefix: str):
    """Build vLLM FusedMoEMethodBase subclass for NemoChonk-Flash TP=1/2/4 MoET Hybrid."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig, mxfp4_mxfp8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    moe_ord = _prefix_to_moe_ord(prefix)

    class FlashHybridFusedExperts(mk.FusedMoEExpertsModular):
        def __init__(self, moe_config, quant_config, layer_id: int):
            super().__init__(moe_config=moe_config, quant_config=quant_config)
            self.layer_id = layer_id
            self._clamp_scale = float(moe_config.activation_clamped_relu2_limit or 16.0)

        @property
        def expects_unquantized_inputs(self) -> bool:
            return True

        @staticmethod
        def activation_format() -> mk.FusedMoEActivationFormat:
            return mk.FusedMoEActivationFormat.Standard

        @staticmethod
        def _supports_current_device() -> bool:
            return True

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            return True

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key) -> bool:
            return True

        @staticmethod
        def _supports_activation(activation) -> bool:
            return True

        @staticmethod
        def _supports_parallel_config(moe_parallel_config) -> bool:
            return True

        def finalize_weight_and_reduce_impl(self):
            from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
            return TopKWeightAndReduceNoOP()

        def workspace_shapes(self, M, N, K, topk, global_num_experts, local_num_experts, expert_tokens_meta, activation):
            return (1,), (0,), (M, K)

        def apply(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
            global_num_experts, expert_map, a1q_scale, a2_scale, workspace13, workspace2,
            expert_tokens_meta, apply_router_weight_on_input,
        ) -> None:
            rt = get_flash_hybrid_runtime(hidden_states.device)
            rt.apply_direct(self.layer_id, output, hidden_states, topk_ids, topk_weights, self._clamp_scale)

    class FlashHybridMxfp4MoEMethod(FusedMoEMethodBase):
        is_flash_hybrid_mxfp4 = True

        def __init__(self, moe_cfg):
            super().__init__(moe_cfg)
            self.layer_id = moe_ord
            self.moe_quant_config: FusedMoEQuantConfig | None = None

        def create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        ) -> None:
            def _noop_loader(param, loaded_weight, *args, **kwargs):
                return None

            for pname in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                p = torch.nn.Parameter(torch.empty((0,), dtype=torch.uint8), requires_grad=False)
                set_weight_attrs(p, {"weight_loader": _noop_loader})
                layer.register_parameter(pname, p)
            layer.w13_input_scale = None
            layer.w2_input_scale = None
            layer._flash_hybrid_layer_id = self.layer_id

        def process_weights_after_loading(self, layer) -> None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            rt = get_flash_hybrid_runtime(dev)
            hl = rt.register_layer(self.layer_id)
            self.moe_quant_config = mxfp4_mxfp8_moe_quant_config(
                w1_scale=hl.w1_sf_pool, w2_scale=hl.w2_sf_pool, mx_alignment=128, is_scale_swizzled=False
            )
            from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
            pf = maybe_make_prepare_finalize(
                moe=self.moe,
                quant_config=self.moe_quant_config,
                routing_tables=layer._expert_routing_tables(),
                allow_new_interface=True,
                use_monolithic=False,
            )
            self.moe_kernel = mk.FusedMoEKernel(
                pf, FlashHybridFusedExperts(self.moe, self.moe_quant_config, self.layer_id)
            )

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            out = torch.empty_like(x)
            rt = get_flash_hybrid_runtime(x.device)
            clamp = float(self.moe.activation_clamped_relu2_limit or 16.0)
            rt.apply_direct(self.layer_id, out, x, topk_ids, topk_weights, clamp)
            return out

    return FlashHybridMxfp4MoEMethod(moe)
