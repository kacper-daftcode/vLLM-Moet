# SPDX-License-Identifier: Apache-2.0
"""MoET Hybrid GPU+CPU MXFP4 Runtime for NemoChonk-Flash-422B on 1x & 2x RTX PRO 6000 (96 GB).

Architecture:
  - Supports BOTH TP=1 (1x PRO 6000, N_shard=7168, ~180-192/512 slots = ~68-73 GiB GPU pool)
    AND TP=2 (2x PRO 6000 Hybrid-Turbo, N_shard=3584, ~384-400/512 slots = ~75-78 GiB/card -> ~99% hit rate!).
  - Full 37-layer (36 main + 1 MTP) 206.39 GiB MXFP4 store mapped & pinned ONCE in Host RAM on Rank 0
    (Rank 1 on TP=2 reads its half via pread() into a tiny pinned bounce buffer -> ZERO duplicate 206 GiB RAM!).
  - In-graph `shortcut_moe` overlap:
      * Rank 0 fires `publish_flash_hybrid(L)` BEFORE GDP/DSA mixer -> AVX-512 VNNI CPU tier computes
        FULL missing experts in parallel with GPU mixer + shared_experts + resident GPU W4A8 MoE!
      * Rank 1 (TP=2) fires `remap_only_flash_hybrid(L)` (no CPU tier traffic) and runs its GPU hits.
      * Rank 0 calls `wait_inject_flash_hybrid(L)` adding FULL CPU miss result before TP=2 P2P All-Reduce
        so `(GPU0_hits + CPU_misses) + (GPU1_hits + 0) == EXACT ALL_HITS + ALL_MISSES`!
  - Zero-recapture async DMA promotions on a dedicated copy stream (synchronized lockstep across TP=2
    via a tiny Gloo broadcast so Rank 0 and Rank 1 slot_maps NEVER diverge!).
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
    prebuilt = os.path.join(build_dir, "vllm_moet_flash_hybrid_cuda.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_flash_hybrid_cuda", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CUDA_EXT = mod
        return _CUDA_EXT
    from torch.utils.cpp_extension import load
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flash_hybrid_cuda.cu")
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
    store_host_ptr: int             # pinned host store ptr (rank 0) or 0 (follower)
    store_fd: int                   # file fd (follower) or -1 (rank 0)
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
        assert self.tp_size in (1, 2), f"FlashHybridRuntime supports TP=1 or TP=2, got TP={self.tp_size}"
        self.is_leader = (self.tp_rank == 0)
        self.n_shard = FLASH_N // self.tp_size
        self.n_off = self.tp_rank * self.n_shard
        self.tp_cpu_group = get_tp_group().cpu_group if self.tp_size > 1 else None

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
        default_slots = "180" if self.tp_size == 1 else "384"
        self.target_slots = os.environ.get("VLLM_MOET_FLASH_SLOTS", default_slots).strip()
        if self.target_slots in plc["allocs"]:
            self.R_per_layer: list[int] = list(plc["allocs"][self.target_slots]["R"])
        else:
            r_uni = int(self.target_slots)
            self.R_per_layer = [r_uni] * FLASH_N_LAYERS
        self.hot_order: list[list[int]] = plc["hot_order"]

        self.promote_window = int(os.environ.get("VLLM_MOET_FLASH_PROMOTE_WINDOW", "12"))
        self.promote_cap = int(os.environ.get("VLLM_MOET_FLASH_PROMOTE_CAP", "4"))
        self.promote_every = int(os.environ.get("VLLM_MOET_FLASH_PROMOTE_EVERY", "1" if self.tp_size == 1 else "8"))
        self.timeout_ms = int(os.environ.get("VLLM_MOET_FLASH_TIMEOUT_MS", "3000"))
        self.scratch_slots = int(os.environ.get("VLLM_MOET_FLASH_SCRATCH", "32"))
        self.enable_promotions = os.environ.get("VLLM_MOET_FLASH_PROMOTIONS", "1") != "0"

        self.layers: dict[int, _HybridLayer] = {}
        self.tier_ptr: int | None = None
        self.started = False
        self.err_flag = torch.zeros((1,), dtype=torch.int32, device=device)

        self.copy_stream = torch.cuda.Stream(device=device)
        self.ev_unmap: torch.cuda.Event | None = None
        self.ev_map_prev: torch.cuda.Event | None = None
        self.ev_map_cur: torch.cuda.Event | None = None

        # Pre-allocated static copy-stream buffers (ZERO steady-state GPU allocations!)
        cap_max = max(self.promote_cap, 32)
        stage_slots = max(self.scratch_slots, cap_max)
        self.raw_stage_gpu = torch.empty((stage_slots, FLASH_REC_BYTES), dtype=torch.uint8, device=device)
        self.host_bounce_ptr = int(self.cuda_ext.alloc_pinned_host_bytes(stage_slots * FLASH_REC_BYTES))
        self.promo_vic_gpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_neg1_gpu = torch.full((cap_max,), -1, dtype=torch.int32, device=device)
        self.promo_slots_gpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_exps_gpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, device=device)
        self.promo_vic_cpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_slots_cpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_exps_cpu = torch.empty((FLASH_N_LAYERS, cap_max), dtype=torch.int32, pin_memory=True)

        # TP=2 lockstep promotion broadcast buffer: [1 + 37 * promote_cap * 4] int32 CPU
        self._max_sync_entries = FLASH_N_LAYERS * self.promote_cap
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
        self._early_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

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
            pool_gib = sum(self.R_per_layer) * (FLASH_REC_BYTES / self.tp_size) / 1024**3
            print(
                f"[FlashHybrid rank=0/{self.tp_size}] Initialized: target_slots={self.target_slots} "
                f"(sum={sum(self.R_per_layer)} slots = {pool_gib:.2f} GiB/card, N_shard={self.n_shard}), "
                f"scratch={S}x{self.n_banks}, CPU pool={len(self.pool_cpus)}t (disp={self.dispatcher_cpu}, waves={self.max_waves})",
                flush=True,
            )
        else:
            pool_gib = sum(self.R_per_layer) * (FLASH_REC_BYTES / self.tp_size) / 1024**3
            print(
                f"[FlashHybrid rank={self.tp_rank}/{self.tp_size}] Follower initialized: "
                f"target_slots={self.target_slots} ({pool_gib:.2f} GiB/card, N_shard={self.n_shard}, zero RAM dup)",
                flush=True,
            )

    def register_layer(self, layer_id: int) -> _HybridLayer:
        assert layer_id not in self.layers, f"Duplicate layer_id {layer_id}"
        R = self.R_per_layer[layer_id] if layer_id < len(self.R_per_layer) else self.R_per_layer[-1]
        dev = self.device
        store_path = str(self.store_dir / f"layer{layer_id:02d}.bin")

        if self.is_leader:
            store_ptr = int(self.cuda_ext.mmap_and_pin_file(store_path, FLASH_LAYER_BYTES))
            store_fd = -1
        else:
            store_ptr = 0
            store_fd = int(self.cuda_ext.open_store_fd(store_path))

        w1_p = torch.empty((R, self.n_shard // 128, FLASH_H // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w1sf_p = torch.empty((R, self.n_shard // 128, FLASH_H // 128, 128), dtype=torch.uint32, device=dev)
        w2_p = torch.empty((R, FLASH_H // 128, self.n_shard // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w2sf_p = torch.empty((R, FLASH_H // 128, self.n_shard // 128, 128), dtype=torch.uint32, device=dev)

        init_exps = self.hot_order[layer_id][:R]
        slot_map_cpu = np.full((FLASH_E,), -1, dtype=np.int32)
        lru = OrderedDict()
        for slot, e in enumerate(init_exps):
            slot_map_cpu[e] = slot
            lru[e] = slot
        slot_map = torch.from_numpy(slot_map_cpu).to(dev)

        S = self.scratch_slots
        for i0 in range(0, R, S):
            i1 = min(R, i0 + S)
            exps_t = torch.tensor(init_exps[i0:i1], dtype=torch.int32, device="cpu")
            slots_t = torch.arange(i0, i1, dtype=torch.int32, device=dev)
            self.cuda_ext.h2d_and_repack_slots_tp(
                store_ptr, store_fd, self.host_bounce_ptr,
                exps_t, slots_t, self.raw_stage_gpu,
                w1_p, w1sf_p, w2_p, w2sf_p,
                self.n_shard, self.n_off,
            )
        torch.cuda.synchronize(dev)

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
            if self.is_leader and self.tier_lib is not None:
                self.tier_lib.flash_tier_start(self.tier_ptr)
                print(
                    f"[FlashHybrid] CPU tier dispatcher + {len(self.pool_cpus)} workers STARTED ({len(self.layers)} layers)",
                    flush=True,
                )

    def early_publish(
        self, layer_id: int, routed_input: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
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
        self._early_state[layer_id] = (x_c, mapped, wts_c)

    def finish_shortcut_moe(self, layer_id: int, clamp_scale: float = 16.0) -> torch.Tensor:
        x_c, mapped, wts_c = self._early_state.pop(layer_id)
        hl = self.layers[layer_id]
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

        # ---- Eager / Piecewise Prefill (M > FLASH_MAX_M): resident pass + double-buffered streamed scratch ----
        mapped = torch.empty_like(ids_c)
        self.cuda_ext.prefill_remap(ids_c, hl.slot_map, mapped)
        self.moe_mod.run_moe_w4a8_sm120(
            x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
            mapped, wts_c, output,
            clamp_scale=clamp_scale, H=FLASH_H, N=self.n_shard, num_experts=hl.R,
            decode_max_m=0, pf_depth=4, use_ef=0,
        )

        main_stream = torch.cuda.current_stream(self.device)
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
        self.ev_map_prev = self.ev_map_cur
        self.ev_map_cur = None

    def _compute_leader_promotions(self) -> list[tuple[int, list[int], list[int], list[int]]]:
        """Rank 0 drains CPU tier rings and returns [(layer, victims, slots, accepted_new_exps)]."""
        n_u = int(self.tier_lib.flash_tier_drain_uses(
            self.tier_ptr, self._use_meta.ctypes.data, self._use_ids.ctypes.data, 2048
        ))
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
            for e_raw in row:
                e = int(e_raw)
                if e >= 0:
                    hl.routed_last.add(e)
                    if e in hl.lru:
                        hl.lru.move_to_end(e)

        n_m = int(self.tier_lib.flash_tier_drain_misses(
            self.tier_ptr, self._miss_buf.ctypes.data, 4096
        ))
        if (not self.enable_promotions) or n_m == 0:
            return []

        per_layer_promo: dict[int, list[int]] = {}
        for i in range(n_m):
            l = int(self._miss_buf[i, 1])
            e = int(self._miss_buf[i, 2])
            hl = self.layers.get(l)
            if hl is None or e in hl.lru:
                continue
            prev = hl.last_miss_step.get(e, -10**9)
            admit = (self.promote_window == 0) or ((self._step_num - prev) <= self.promote_window)
            hl.last_miss_step[e] = self._step_num
            if admit:
                lst = per_layer_promo.setdefault(l, [])
                if len(lst) < self.promote_cap and e not in lst:
                    lst.append(e)

        plan_ops: list[tuple[int, list[int], list[int], list[int]]] = []
        for l, new_exps in per_layer_promo.items():
            hl = self.layers[l]
            victims: list[int] = []
            slots: list[int] = []
            accepted: list[int] = []
            for e in new_exps:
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
                dist.broadcast(self._sync_buf, src=0, group=self.tp_cpu_group)
            else:
                dist.broadcast(self._sync_buf, src=0, group=self.tp_cpu_group)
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
            if self.ev_map_cur is not None:
                self.copy_stream.wait_event(self.ev_map_cur)

            main_stream = torch.cuda.current_stream(self.device)
            ev_main_done = torch.cuda.Event()
            ev_main_done.record(main_stream)

            ev_u = torch.cuda.Event()
            ev_m = torch.cuda.Event()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ev_main_done)

                exec_plan: list[tuple[_HybridLayer, int, int]] = []
                for l, victims, slots, accepted in plan_ops:
                    hl = self.layers[l]
                    k = len(accepted)
                    for idx_k in range(k):
                        self.promo_vic_cpu[l, idx_k] = victims[idx_k]
                        self.promo_slots_cpu[l, idx_k] = slots[idx_k]
                        self.promo_exps_cpu[l, idx_k] = accepted[idx_k]
                    self.promo_vic_gpu[l, :k].copy_(self.promo_vic_cpu[l, :k], non_blocking=True)
                    self.promo_slots_gpu[l, :k].copy_(self.promo_slots_cpu[l, :k], non_blocking=True)
                    self.promo_exps_gpu[l, :k].copy_(self.promo_exps_cpu[l, :k], non_blocking=True)
                    self.cuda_ext.update_slot_map(hl.slot_map, self.promo_vic_gpu[l, :k], self.promo_neg1_gpu[:k])
                    exec_plan.append((hl, l, k))
                ev_u.record(self.copy_stream)

                for hl, l, k in exec_plan:
                    self.cuda_ext.h2d_and_repack_slots_tp(
                        hl.store_host_ptr, hl.store_fd, self.host_bounce_ptr,
                        self.promo_exps_cpu[l, :k], self.promo_slots_gpu[l, :k], self.raw_stage_gpu,
                        hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                        self.n_shard, self.n_off,
                    )
                    self.cuda_ext.update_slot_map(hl.slot_map, self.promo_exps_gpu[l, :k], self.promo_slots_gpu[l, :k])
                ev_m.record(self.copy_stream)

            self.ev_unmap = ev_u
            self.ev_map_cur = ev_m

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
    """Build vLLM FusedMoEMethodBase subclass for NemoChonk-Flash 1x/2x PRO 6000 MoET Hybrid."""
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
