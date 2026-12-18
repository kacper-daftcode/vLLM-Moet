# SPDX-License-Identifier: Apache-2.0
"""MoET Hybrid GPU+CPU MXFP4 Runtime for NemoChonk-Nano-95B-A7B on 1x RTX 5090 (32 GB).

Architecture:
  - Non-uniform per-layer resident GPU pool R[0..28] (from G0 optimal curve: avg ~232-246/512,
    ~94.1-94.9% decode hit rate, min layer >= 92-93%), warm-started at boot from top-R[L] hot experts.
  - Full 29-layer 46.22 GiB MXFP4 store pinned in Host RAM (MADV_HUGEPAGE, zero GPU VRAM spike).
  - In-graph `shortcut_moe` overlap:
      * publish_nano_hybrid(L) fires BEFORE the GDP/DSA mixer (single read of slot_map[512])
      * CPU AVX-512 VNNI multi-wave pool computes misses (~37-40 us/exp) IN PARALLEL with
        GPU GDP/DSA mixer + shared_experts + resident GPU Sm120Mxfp4W4A8Experts (~95-115 us window!)
      * wait_inject_nano_hybrid(L) adds CPU fp32 staging into bf16 routed_output before up_proj
  - Zero-recapture async DMA promotions on a dedicated copy stream (all-LRU w=12, cap=4):
      * unmap victims -> event U (next step waits U) -> H2D + bit-exact repack into pool slots
      * map new experts -> event M (step n+2 waits M)
  - Double-buffered streamed scratch prefill (SCRATCH=64) over PCIe Gen5 x16 (~6-9K tok/s).
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

NANO_H = 768
NANO_N = 4096
NANO_E = 512
NANO_TOPK = 10
NANO_MAX_M = 32
NANO_MAX_PAIRS = NANO_MAX_M * NANO_TOPK
NANO_REC_BYTES = 3342336
NANO_LAYER_BYTES = NANO_E * NANO_REC_BYTES

_CUDA_EXT = None
_TIER_LIB = None
_MOE_MOD = None
_RUNTIME: "NanoHybridRuntime | None" = None


def _load_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is not None:
        return _CUDA_EXT
    build_dir = os.environ.get("VLLM_MOET_NANO_1GPU_BUILD_DIR", "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build")
    prebuilt = os.path.join(build_dir, "vllm_moet_nano_hybrid_cuda.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_nano_hybrid_cuda", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CUDA_EXT = mod
        return _CUDA_EXT
    from torch.utils.cpp_extension import load
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nano_hybrid_cuda.cu")
    _CUDA_EXT = load(
        name="vllm_moet_nano_hybrid_cuda",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
    )
    return _CUDA_EXT


def _load_tier_lib():
    global _TIER_LIB
    if _TIER_LIB is not None:
        return _TIER_LIB
    so_path = os.environ.get("VLLM_MOET_NANO_TIER_SO", "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build/libnano_tier.so")
    assert os.path.isfile(so_path), f"Missing libnano_tier.so: {so_path}"
    lib = ctypes.CDLL(so_path)
    lib.nano_req_bytes.restype = ctypes.c_int64
    lib.nano_ack_bytes.restype = ctypes.c_int64
    lib.nano_tier_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    lib.nano_tier_create.restype = ctypes.c_void_p
    lib.nano_tier_bind_layer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nano_tier_start.argtypes = [ctypes.c_void_p]
    lib.nano_tier_stop.argtypes = [ctypes.c_void_p]
    lib.nano_tier_drain_misses.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.nano_tier_drain_misses.restype = ctypes.c_int
    lib.nano_tier_drain_uses.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.nano_tier_drain_uses.restype = ctypes.c_int
    lib.nano_tier_stats.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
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
    mapped_ids_buf: torch.Tensor    # [NANO_MAX_M, NANO_TOPK] int32 GPU (fixed address for CUDA graphs!)
    dev_seq: torch.Tensor           # [1] int32 GPU
    store_host_ptr: int
    req_host_ptr: int
    req_dev_ptr: int
    ack_host_ptr: int
    ack_dev_ptr: int
    # Host-side all-LRU state
    lru: OrderedDict                # expert_id -> slot_id (MRU at end)
    slot_to_exp: list[int]          # [R]
    last_miss_step: dict[int, int]
    routed_last: set[int]


class NanoHybridRuntime:
    def __init__(self, device: torch.device):
        self.device = device
        self.cuda_ext = _load_cuda_ext()
        self.tier_lib = _load_tier_lib()
        self.moe_mod = _load_moe_mod()

        self.store_dir = Path(os.environ.get("VLLM_MOET_NANO_STORE", "/store"))
        assert self.store_dir.is_dir(), f"Missing MXFP4 store dir: {self.store_dir}"

        # Load G0 optimal non-uniform per-layer allocation + hot warm-start order
        plc_path = Path(os.environ.get(
            "VLLM_MOET_NANO_PLACEMENT",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "placement_nano_1x5090.json"),
        ))
        plc = json.loads(plc_path.read_text(encoding="utf-8"))
        self.target_slots = os.environ.get("VLLM_MOET_NANO_SLOTS", os.environ.get("VLLM_MOET_NANO_SLOTS_TARGET", "216")).strip()
        if self.target_slots in plc["allocs"]:
            self.R_per_layer: list[int] = list(plc["allocs"][self.target_slots]["R"])
        else:
            r_uni = int(self.target_slots)
            self.R_per_layer = [r_uni] * 29
        self.hot_order: list[list[int]] = plc["hot_order"]

        self.promote_window = int(os.environ.get("VLLM_MOET_NANO_PROMOTE_WINDOW", "12"))
        self.promote_cap = int(os.environ.get("VLLM_MOET_NANO_PROMOTE_CAP", "4"))
        self.timeout_ms = int(os.environ.get("VLLM_MOET_NANO_TIMEOUT_MS", "2000"))
        self.scratch_slots = int(os.environ.get("VLLM_MOET_NANO_SCRATCH", "64"))
        self.enable_promotions = os.environ.get("VLLM_MOET_NANO_PROMOTIONS", "1") != "0"

        # CPU pool config (default: auto-detect physical cores; on 32c TR PRO -> dispatcher=1, workers=2..31)
        n_cpus = os.cpu_count() or 16
        default_workers = min(30, max(4, (n_cpus // 2) - 2)) if n_cpus >= 32 else max(4, n_cpus - 2)
        worker_spec = os.environ.get("VLLM_MOET_NANO_POOL_CPUS", "").strip()
        if worker_spec:
            self.pool_cpus = [int(x) for x in worker_spec.split(",") if x.strip()]
        else:
            self.pool_cpus = list(range(2, 2 + default_workers))
        self.dispatcher_cpu = int(os.environ.get("VLLM_MOET_NANO_DISPATCHER_CPU", "1"))
        self.max_waves = int(os.environ.get("VLLM_MOET_NANO_WAVES", "8"))
        self.spin_us = int(os.environ.get("VLLM_MOET_NANO_SPIN_US", "5000"))

        self.layers: dict[int, _HybridLayer] = {}
        self.tier_ptr: int | None = None
        self.started = False
        self.err_flag = torch.zeros((1,), dtype=torch.int32, device=device)

        # Dedicated copy stream + double-buffered scratch pool (shared across all 29 layers!)
        self.copy_stream = torch.cuda.Stream(device=device)
        self.ev_unmap: torch.cuda.Event | None = None
        self.ev_map_prev: torch.cuda.Event | None = None
        self.ev_map_cur: torch.cuda.Event | None = None

        # Pre-allocated static copy-stream buffers (Rule R2: ZERO steady-state GPU allocations!)
        cap_max = max(self.promote_cap, 64)
        self.raw_stage_gpu = torch.empty((max(self.scratch_slots, cap_max), NANO_REC_BYTES), dtype=torch.uint8, device=device)
        self.promo_vic_gpu = torch.empty((29, cap_max), dtype=torch.int32, device=device)
        self.promo_neg1_gpu = torch.full((cap_max,), -1, dtype=torch.int32, device=device)
        self.promo_slots_gpu = torch.empty((29, cap_max), dtype=torch.int32, device=device)
        self.promo_exps_gpu = torch.empty((29, cap_max), dtype=torch.int32, device=device)
        self.promo_vic_cpu = torch.empty((29, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_slots_cpu = torch.empty((29, cap_max), dtype=torch.int32, pin_memory=True)
        self.promo_exps_cpu = torch.empty((29, cap_max), dtype=torch.int32, pin_memory=True)

        # 2 banks of scratch_slots prepared weights for double-buffered prefill streaming (~428 MiB total, or 1 bank ~214 MiB)
        S = self.scratch_slots
        self.n_banks = 2 if os.environ.get("VLLM_MOET_NANO_PREFILL_OVERLAP", "1") != "0" else 1
        self.scratch_banks = []
        for _ in range(self.n_banks):
            w1_s = torch.empty((S, NANO_N // 128, NANO_H // 32, 4, 32, 4), dtype=torch.uint32, device=device)
            w1sf_s = torch.empty((S, NANO_N // 128, NANO_H // 128, 128), dtype=torch.uint32, device=device)
            w2_s = torch.empty((S, NANO_H // 128, NANO_N // 32, 4, 32, 4), dtype=torch.uint32, device=device)
            w2sf_s = torch.empty((S, NANO_H // 128, NANO_N // 128, 128), dtype=torch.uint32, device=device)
            self.scratch_banks.append((w1_s, w1sf_s, w2_s, w2sf_s))
        self.scratch_round_table = torch.full((NANO_E,), -1, dtype=torch.int32, device=device)
        self.scratch_dst_slots = torch.arange(S, dtype=torch.int32, device=device)

        # Host ring drain scratch buffers
        self._miss_buf = np.empty((4096, 4), dtype=np.int32)
        self._use_meta = np.empty((2048, 3), dtype=np.int32)
        self._use_ids = np.empty((2048, NANO_MAX_PAIRS), dtype=np.int16)
        self._step_num = 0
        self._early_state: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Allocate tier handle (will start threads once all layers register)
        c_cpus = (ctypes.c_int * len(self.pool_cpus))(*self.pool_cpus)
        self.tier_ptr = self.tier_lib.nano_tier_create(
            29, len(self.pool_cpus), c_cpus, self.dispatcher_cpu, self.max_waves, self.spin_us
        )
        print(
            f"[NanoHybrid] Initialized: target_slots={self.target_slots} (sum={sum(self.R_per_layer)} slots = "
            f"{sum(self.R_per_layer)*NANO_REC_BYTES/1024**3:.2f} GiB), scratch={S}x{self.n_banks}, "
            f"CPU pool={len(self.pool_cpus)} threads (disp={self.dispatcher_cpu}, waves={self.max_waves})",
            flush=True,
        )

    def register_layer(self, layer_id: int) -> _HybridLayer:
        assert layer_id not in self.layers, f"Duplicate layer_id {layer_id}"
        R = self.R_per_layer[layer_id] if layer_id < len(self.R_per_layer) else self.R_per_layer[-1]
        dev = self.device
        store_path = str(self.store_dir / f"layer{layer_id:02d}.bin")
        store_ptr = int(self.cuda_ext.mmap_and_pin_file(store_path, NANO_LAYER_BYTES))

        # Allocate resident GPU pool [R] in exact Sm120Mxfp4W4A8Experts prepared layout
        w1_p = torch.empty((R, NANO_N // 128, NANO_H // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w1sf_p = torch.empty((R, NANO_N // 128, NANO_H // 128, 128), dtype=torch.uint32, device=dev)
        w2_p = torch.empty((R, NANO_H // 128, NANO_N // 32, 4, 32, 4), dtype=torch.uint32, device=dev)
        w2sf_p = torch.empty((R, NANO_H // 128, NANO_N // 128, 128), dtype=torch.uint32, device=dev)

        # Warm-start top-R hot experts from G0 frequencies!
        init_exps = self.hot_order[layer_id][:R]
        slot_map_cpu = np.full((NANO_E,), -1, dtype=np.int32)
        lru = OrderedDict()
        for slot, e in enumerate(init_exps):
            slot_map_cpu[e] = slot
            lru[e] = slot
        slot_map = torch.from_numpy(slot_map_cpu).to(dev)

        # Load & repack initial R experts in chunks of self.scratch_slots
        S = self.scratch_slots
        for i0 in range(0, R, S):
            i1 = min(R, i0 + S)
            exps_t = torch.tensor(init_exps[i0:i1], dtype=torch.int32, device="cpu")
            slots_t = torch.arange(i0, i1, dtype=torch.int32, device=dev)
            self.cuda_ext.h2d_and_repack_slots(
                store_ptr, exps_t, slots_t, self.raw_stage_gpu, w1_p, w1sf_p, w2_p, w2sf_p
            )
        torch.cuda.synchronize(dev)

        # Allocate mapped pinned NanoRequest + NanoAck mailboxes
        req_b = int(self.tier_lib.nano_req_bytes())
        ack_b = int(self.tier_lib.nano_ack_bytes())
        req_h = int(self.cuda_ext.alloc_mapped_host_bytes(req_b))
        req_d = int(self.cuda_ext.host_ptr_to_dev_ptr(req_h))
        ack_h = int(self.cuda_ext.alloc_mapped_host_bytes(ack_b))
        ack_d = int(self.cuda_ext.host_ptr_to_dev_ptr(ack_h))

        self.tier_lib.nano_tier_bind_layer(self.tier_ptr, layer_id, store_ptr, req_h, ack_h)

        hl = _HybridLayer(
            layer_id=layer_id,
            R=R,
            w1_pool=w1_p,
            w1_sf_pool=w1sf_p,
            w2_pool=w2_p,
            w2_sf_pool=w2sf_p,
            slot_map=slot_map,
            mapped_ids_buf=torch.empty((NANO_MAX_M, NANO_TOPK), dtype=torch.int32, device=dev),
            dev_seq=torch.zeros((1,), dtype=torch.int32, device=dev),
            store_host_ptr=store_ptr,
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
            self.tier_lib.nano_tier_start(self.tier_ptr)
            print(f"[NanoHybrid] CPU tier dispatcher + {len(self.pool_cpus)} workers STARTED ({len(self.layers)} layers)", flush=True)

    # ---- Called BEFORE GDP/DSA mixer in MistralLarge5DecoderLayer (shortcut_moe overlap!) ----
    def early_publish(
        self, layer_id: int, routed_input: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> None:
        self.ensure_started()
        hl = self.layers[layer_id]
        M = int(topk_ids.shape[0])
        assert M <= NANO_MAX_M
        mapped = hl.mapped_ids_buf[:M]
        ids_c = topk_ids.to(torch.int32).contiguous()
        wts_c = topk_weights.to(torch.float32).contiguous()
        x_c = routed_input.contiguous()
        self.cuda_ext.publish_nano_hybrid(
            x_c, ids_c, wts_c, hl.slot_map, mapped, hl.dev_seq, hl.req_dev_ptr
        )
        self._early_state[layer_id] = (x_c, mapped, wts_c)

    # ---- Called AFTER mixer + shared_experts in MistralLarge5DecoderLayer ----
    def finish_shortcut_moe(self, layer_id: int, clamp_scale: float = 16.0) -> torch.Tensor:
        x_c, mapped, wts_c = self._early_state.pop(layer_id)
        hl = self.layers[layer_id]
        out = torch.empty_like(x_c)
        self.moe_mod.run_moe_w4a8_sm120(
            x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
            mapped, wts_c, out,
            clamp_scale=clamp_scale, H=NANO_H, N=NANO_N, num_experts=hl.R,
            decode_max_m=NANO_MAX_M, pf_depth=4, use_ef=0,
        )
        self.cuda_ext.wait_inject_nano_hybrid(
            out, hl.dev_seq, hl.req_dev_ptr, hl.ack_dev_ptr, self.err_flag, self.timeout_ms
        )
        return out

    # ---- Direct apply (used for MTP layer 28 decode AND for ALL layers prefill M > NANO_MAX_M!) ----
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

        if M <= NANO_MAX_M:
            mapped = hl.mapped_ids_buf[:M]
            self.cuda_ext.publish_nano_hybrid(
                x_c, ids_c, wts_c, hl.slot_map, mapped, hl.dev_seq, hl.req_dev_ptr
            )
            self.moe_mod.run_moe_w4a8_sm120(
                x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                mapped, wts_c, output,
                clamp_scale=clamp_scale, H=NANO_H, N=NANO_N, num_experts=hl.R,
                decode_max_m=NANO_MAX_M, pf_depth=4, use_ef=0,
            )
            self.cuda_ext.wait_inject_nano_hybrid(
                output, hl.dev_seq, hl.req_dev_ptr, hl.ack_dev_ptr, self.err_flag, self.timeout_ms
            )
            return

        # ---- Eager / Piecewise Prefill (M > NANO_MAX_M): resident pass + double-buffered streamed scratch ----
        # 1. Resident pass
        mapped = torch.empty_like(ids_c)
        self.cuda_ext.prefill_remap(ids_c, hl.slot_map, mapped)
        self.moe_mod.run_moe_w4a8_sm120(
            x_c, hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
            mapped, wts_c, output,
            clamp_scale=clamp_scale, H=NANO_H, N=NANO_N, num_experts=hl.R,
            decode_max_m=0, pf_depth=4, use_ef=0,
        )

        # 2. Identify unique missing experts in this chunk
        # Synchronize any pending copy_stream promotions before using shared scratch / raw_stage_gpu
        main_stream = torch.cuda.current_stream(self.device)
        main_stream.wait_stream(self.copy_stream)

        ids_cpu = ids_c.cpu().numpy().reshape(-1)
        valid_ids = ids_cpu[(ids_cpu >= 0) & (ids_cpu < NANO_E)]
        if valid_ids.size == 0:
            return
        uniq = np.unique(valid_ids)
        resident_set = hl.lru
        missing = [int(e) for e in uniq if int(e) not in resident_set]
        if not missing:
            return

        # 3. Stream missing experts in rounds of S=self.scratch_slots with side-stream double buffering!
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
                self.cuda_ext.h2d_and_repack_slots(
                    hl.store_host_ptr, exps_cpu, self.scratch_dst_slots[: len(exps)],
                    self.raw_stage_gpu, w1_s, w1sf_s, w2_s, w2sf_s,
                )
                events[r_idx].record(self.copy_stream)

        # Kick off round 0 (and round 1 if n_banks >= 2)
        _stage_round(0)
        for r_idx, exps in enumerate(rounds):
            if r_idx + 1 < len(rounds) and self.n_banks >= 2:
                _stage_round(r_idx + 1)
            bank = r_idx % self.n_banks
            w1_s, w1sf_s, w2_s, w2sf_s = self.scratch_banks[bank]
            # Wait for this round's H2D + repack
            main_stream.wait_event(events[r_idx])
            # Build round remap table [512] -> 0..len(exps)-1
            rtab = np.full((NANO_E,), -1, dtype=np.int32)
            for si, e in enumerate(exps):
                rtab[e] = si
            self.scratch_round_table.copy_(torch.from_numpy(rtab), non_blocking=False)
            self.cuda_ext.prefill_remap(ids_c, self.scratch_round_table, round_mapped)
            self.moe_mod.run_moe_w4a8_sm120(
                x_c, w1_s, w1sf_s, w2_s, w2sf_s,
                round_mapped, wts_c, round_out,
                clamp_scale=clamp_scale, H=NANO_H, N=NANO_N, num_experts=len(exps),
                decode_max_m=0, pf_depth=4, use_ef=0,
            )
            output.add_(round_out)
            done_events[bank].record(main_stream)

    # ---- Step boundaries (called by V2 GPUModelRunner around execute_model — zero recapture!) ----
    def before_step(self) -> None:
        if not self.started:
            return
        main_stream = torch.cuda.current_stream(self.device)
        # Wait for previous step's unmap (U) and step n-2's map (M)
        if self.ev_unmap is not None:
            main_stream.wait_event(self.ev_unmap)
            self.ev_unmap = None
        if self.ev_map_prev is not None:
            main_stream.wait_event(self.ev_map_prev)
            self.ev_map_prev = None
        self.ev_map_prev = self.ev_map_cur
        self.ev_map_cur = None

    def after_step(self) -> None:
        if not self.started:
            return
        self._step_num += 1
        # Drain use_ring (updates LRU recency for all hits & tracks routed_last!)
        n_u = int(self.tier_lib.nano_tier_drain_uses(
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

        # Drain miss_ring -> admission window -> schedule async DMA promotions on copy_stream!
        n_m = int(self.tier_lib.nano_tier_drain_misses(
            self.tier_ptr, self._miss_buf.ctypes.data, 4096
        ))
        if (not self.enable_promotions) or n_m == 0:
            return

        # Group admitted misses per layer (deduplicated, capped at self.promote_cap)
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

        if not per_layer_promo:
            return

        # Wait for previous copy_stream batch before reusing static promo buffers!
        if self.ev_map_cur is not None:
            self.copy_stream.wait_event(self.ev_map_cur)

        main_stream = torch.cuda.current_stream(self.device)
        ev_main_done = torch.cuda.Event()
        ev_main_done.record(main_stream)

        ev_u = torch.cuda.Event()
        ev_m = torch.cuda.Event()
        with torch.cuda.stream(self.copy_stream):
            # Copy stream waits for main stream's step to finish reading old slots!
            self.copy_stream.wait_event(ev_main_done)

            # Phase A: Unmap ALL victims across all layers using static pre-allocated buffers, then record event U
            plan: list[tuple[_HybridLayer, int, int]] = []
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
                k = len(accepted)
                if k > 0:
                    for idx_k in range(k):
                        self.promo_vic_cpu[l, idx_k] = victims[idx_k]
                        self.promo_slots_cpu[l, idx_k] = slots[idx_k]
                        self.promo_exps_cpu[l, idx_k] = accepted[idx_k]
                    self.promo_vic_gpu[l, :k].copy_(self.promo_vic_cpu[l, :k], non_blocking=True)
                    self.promo_slots_gpu[l, :k].copy_(self.promo_slots_cpu[l, :k], non_blocking=True)
                    self.promo_exps_gpu[l, :k].copy_(self.promo_exps_cpu[l, :k], non_blocking=True)
                    self.cuda_ext.update_slot_map(hl.slot_map, self.promo_vic_gpu[l, :k], self.promo_neg1_gpu[:k])
                    plan.append((hl, l, k))
            ev_u.record(self.copy_stream)

            # Phase B: Async H2D + bit-exact repack into freed slots, then map new experts & record M
            for hl, l, k in plan:
                self.cuda_ext.h2d_and_repack_slots(
                    hl.store_host_ptr, self.promo_exps_cpu[l, :k], self.promo_slots_gpu[l, :k], self.raw_stage_gpu,
                    hl.w1_pool, hl.w1_sf_pool, hl.w2_pool, hl.w2_sf_pool,
                )
                self.cuda_ext.update_slot_map(hl.slot_map, self.promo_exps_gpu[l, :k], self.promo_slots_gpu[l, :k])
            ev_m.record(self.copy_stream)

        self.ev_unmap = ev_u
        self.ev_map_cur = ev_m

        # Periodic KPI log + fail-closed error check every 500 decode steps
        if self._step_num % 500 == 0:
            err_val = int(self.err_flag.item())
            assert err_val == 0, f"[NanoHybrid] FATAL fail-closed CPU tier error={err_val} at step {self._step_num}"
            st = np.zeros((6,), dtype=np.int64)
            self.tier_lib.nano_tier_stats(self.tier_ptr, st.ctypes.data)
            tot_p = max(1, int(st[3]))
            hit = 1.0 - float(st[2]) / tot_p
            print(
                f"[NanoHybrid KPI step={self._step_num}] hit={hit:.4f} misses={int(st[2])}/{tot_p} "
                f"cpu_us={int(st[4])} gpu_wait_us={int(st[5])}",
                flush=True,
            )


def get_nano_hybrid_runtime(device: torch.device | None = None) -> NanoHybridRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        dev = device if device is not None else torch.device(f"cuda:{torch.cuda.current_device()}")
        _RUNTIME = NanoHybridRuntime(dev)
    return _RUNTIME


def _prefix_to_moe_ord(prefix: str) -> int:
    """Map vLLM MoE layer prefix -> 0..27 (main 28 MoE layers) or 28 (MTP layer 40)."""
    import re
    m = re.search(r"layers\.(\d+)\.", prefix)
    assert m is not None, f"Cannot parse layer index from prefix {prefix!r}"
    blk = int(m.group(1))
    if blk >= 40:
        return 28
    # Main model has 40 blocks; blocks 0,1,2,38,39 are GDP+dense/no-ffn; blocks 3..37 have 28 MoE layers!
    # Exact mapping from params.json hybrid_layer_pattern:
    # Let's compute exact block -> moe_ord dynamically from params.json!
    params_path = "/model/params.json"
    if not os.path.isfile(params_path):
        params_path = os.path.join(os.environ.get("VLLM_MOET_NANO_MODEL_DIR", "/model"), "params.json")
    from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
    params = json.loads(open(params_path, encoding="utf-8").read())
    pat = params["hybrid_layer_pattern"]
    sb = blocks_of_sublayers(pat)
    moe_blks = [sb[i] for i, ch in enumerate(pat) if ch == "E"]
    assert blk in moe_blks, f"Block {blk} is not an MoE block! moe_blks={moe_blks}"
    return moe_blks.index(blk)


def build_nano_hybrid_moe_method(moe, prefix: str):
    """Build vLLM FusedMoEMethodBase subclass for NemoChonk-Nano 1x RTX 5090 MoET Hybrid."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig, mxfp4_mxfp8_moe_quant_config
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    moe_ord = _prefix_to_moe_ord(prefix)

    class NanoHybridFusedExperts(mk.FusedMoEExpertsModular):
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
            rt = get_nano_hybrid_runtime(hidden_states.device)
            rt.apply_direct(self.layer_id, output, hidden_states, topk_ids, topk_weights, self._clamp_scale)

    class NanoHybridMxfp4MoEMethod(FusedMoEMethodBase):
        is_nano_hybrid_mxfp4 = True

        def __init__(self, moe_cfg):
            super().__init__(moe_cfg)
            self.layer_id = moe_ord
            self.moe_quant_config: FusedMoEQuantConfig | None = None

        def create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype, **extra_weight_attrs
        ) -> None:
            def _noop_loader(param, loaded_weight, *args, **kwargs):
                return None

            # Register 0-byte placeholders so vLLM safetensors loader skips all 46.22 GiB of routed experts!
            for pname in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
                p = torch.nn.Parameter(torch.empty((0,), dtype=torch.uint8), requires_grad=False)
                set_weight_attrs(p, {"weight_loader": _noop_loader})
                layer.register_parameter(pname, p)
            layer.w13_input_scale = None
            layer.w2_input_scale = None
            layer._nano_hybrid_layer_id = self.layer_id

        def process_weights_after_loading(self, layer) -> None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            rt = get_nano_hybrid_runtime(dev)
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
                pf, NanoHybridFusedExperts(self.moe, self.moe_quant_config, self.layer_id)
            )

        def get_fused_moe_quant_config(self, layer):
            return self.moe_quant_config

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            out = torch.empty_like(x)
            rt = get_nano_hybrid_runtime(x.device)
            clamp = float(self.moe.activation_clamped_relu2_limit or 16.0)
            rt.apply_direct(self.layer_id, out, x, topk_ids, topk_weights, clamp)
            return out

    return NanoHybridMxfp4MoEMethod(moe)
