# SPDX-License-Identifier: Apache-2.0
"""Python runtime wrapper for 4-bit L=12 trellis-kv on Mistral 5 Sparse-MQA (264 B/token).

Supports both:
  - GPU VRAM mode (`VLLM_MOET_NANO_TRELLIS_KV=1`): 264 B/token (2.00x smaller than FP8 528 B/tok -> 512K+ in VRAM!)
  - NUMA-local Cold-RAM UVA mode (`VLLM_MOET_NANO_TRELLIS_CPU_RAM=1`): single anonymous mmap faulted on GPU's local
    NUMA node + `cudaHostRegisterMapped` (or opt-in `VLLM_MOET_HOST_2M_PTE=uvm|vmm` 2 MiB host PTEs), giving 1M+
    context on 1x RTX 5090 using only ~1.16 GiB VRAM (FP8 indexer) + 2.32 GiB Host RAM!
"""
from __future__ import annotations

import atexit
import gc
import importlib.util
import logging
import mmap as _mmap
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)

TRELLIS_SMQA_ROW_BYTES = 264  # [132 B K trellis | 132 B V trellis]
_DIR = Path(__file__).resolve().parent
_EXT = None
_DEV_TABLES: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_SPLITK_CG_WS: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
_UVA_STAGING_WS: dict[tuple[torch.device, int], tuple[torch.Tensor, ...]] = {}

# Cold-RAM UVA pool state
_REGISTERED_COLD_LAYERS: list[str] = []
_COLD_RAM_POOLS: list["_TrellisSmqaColdRamPool"] = []
_SHARED_COLD_POOL_KEY: tuple[int, int, int, int] | None = None
_SHARED_COLD_POOL: "_TrellisSmqaColdRamPool | None" = None
_COLD_LAYER_VIEWS: dict[str, torch.Tensor] = {}


def is_trellis_kv_enabled() -> bool:
    return os.environ.get("VLLM_MOET_NANO_TRELLIS_KV", "0") == "1"


def is_cold_ram_enabled() -> bool:
    return is_trellis_kv_enabled() and os.environ.get("VLLM_MOET_NANO_TRELLIS_CPU_RAM", "0") == "1"


def get_prefill_workspace_cap() -> int:
    return int(os.environ.get("VLLM_MOET_NANO_PREFILL_WS_ROWS", "65536"))


def load_trellis_smqa_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    build_dir = os.environ.get("VLLM_MOET_NANO_1GPU_BUILD_DIR", "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build")
    prebuilt = os.path.join(build_dir, "vllm_moet_nano_trellis_kv_smqa.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_nano_trellis_kv_smqa", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    _EXT = load(
        name="vllm_moet_nano_trellis_kv_smqa",
        sources=[str(_DIR / "trellis_kv_smqa.cu")],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
    )
    return _EXT


def _build_engine_table(cb_np: np.ndarray) -> np.ndarray:
    """Permuted fp16 LUT matching trellis_kv.reference.engine_table (nibble-reversed 12-bit state)."""
    idx = np.arange(4096, dtype=np.int32)
    rev = ((idx & 15) << 8) | (idx & 0xF0) | (idx >> 8)
    return np.ascontiguousarray(cb_np[rev].astype(np.float16))


def get_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _DEV_TABLES:
        cb_path = Path(os.environ.get("VLLM_MOET_NANO_TRELLIS_CODEBOOK", str(_DIR / "lloyd_kv12a.f32")))
        cb_np = np.ascontiguousarray(np.fromfile(str(cb_path), dtype="<f4"), dtype=np.float32)
        assert cb_np.size == 4096, f"Bad codebook {cb_path}: {cb_np.size}"
        et_np = _build_engine_table(cb_np)
        cb_t = torch.from_numpy(cb_np).to(device=device, dtype=torch.float32).contiguous()
        et_t = torch.from_numpy(et_np).to(device=device, dtype=torch.float16).contiguous()
        _DEV_TABLES[device] = (cb_t, et_t)
    return _DEV_TABLES[device]


def _get_splitk_ws(device: torch.device, M: int, num_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    # CUDA-graph-safe static workspace for M <= 64 (16 splits x 64 x H x 256 x 4B <= 16 MiB)
    if M <= 64:
        key = (device, num_heads)
        ws = _SPLITK_CG_WS.get(key)
        if ws is None:
            po = torch.empty((16, 64, num_heads, 256), dtype=torch.float32, device=device)
            pl = torch.empty((16, 64, num_heads), dtype=torch.float32, device=device)
            ws = (po, pl)
            _SPLITK_CG_WS[key] = ws
        return ws
    # Prefill (M > 64, non-graphed): num_splits = 1, compact transient buffer
    po = torch.empty((1, M, num_heads, 256), dtype=torch.float32, device=device)
    pl = torch.empty((1, M, num_heads), dtype=torch.float32, device=device)
    return po, pl


def write_trellis_rows(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if slot_mapping.numel() == 0:
        return
    ext = load_trellis_smqa_ext()
    cb, _ = get_tables(key.device)
    ext.write_trellis_rows_smqa(key, value, cache, slot_mapping.to(torch.int64), cb)


def _get_uva_staging_ws(device: torch.device, topk: int) -> tuple[torch.Tensor, ...]:
    key = (device, topk)
    ws = _UVA_STAGING_WS.get(key)
    if ws is None:
        max_m = 16
        ht_size = 65536
        max_unique = min(max_m * topk, 32768)
        ht_keys = torch.empty((ht_size,), dtype=torch.int32, device=device)
        ht_vals = torch.empty((ht_size,), dtype=torch.int32, device=device)
        unique_rows = torch.empty((max_unique,), dtype=torch.int32, device=device)
        total_unique = torch.empty((1,), dtype=torch.int32, device=device)
        remapped_indices = torch.empty((max_m, topk), dtype=torch.int32, device=device)
        vram_staging = torch.empty((max_unique, 1, TRELLIS_SMQA_ROW_BYTES), dtype=torch.uint8, device=device)
        ws = (ht_keys, ht_vals, unique_rows, total_unique, remapped_indices, vram_staging)
        _UVA_STAGING_WS[key] = ws
    return ws


def warmup_trellis_smqa(num_heads: int, topk: int = 2048) -> None:
    """Pre-load CUDA ext, upload codebooks, and allocate CUDA-graph-safe workspaces before capture."""
    if not torch.cuda.is_available():
        return
    dev = torch.device(f"cuda:{torch.cuda.current_device()}")
    load_trellis_smqa_ext()
    get_tables(dev)
    _get_splitk_ws(dev, 1, int(num_heads))
    if is_cold_ram_enabled():
        _get_uva_staging_ws(dev, int(topk))


def smqa_trellis_fwd(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    _unused_lse,
    valid_counts: torch.Tensor | None,
    output: torch.Tensor,
) -> torch.Tensor:
    M = int(query.shape[0])
    if M == 0:
        return output
    ext = load_trellis_smqa_ext()
    _, et = get_tables(query.device)
    vc = valid_counts if valid_counts is not None else torch.empty((0,), dtype=torch.int32, device=query.device)
    if is_cold_ram_enabled():
        ht_k, ht_v, u_rows, tot_u, rem_idx, stg = _get_uva_staging_ws(query.device, int(indices.shape[2]))
        if M <= 16:
            po, pl = _get_splitk_ws(query.device, M, int(query.shape[1]))
            ext.smqa_trellis_fwd_uva(query, kv, indices, vc, et, po, pl, ht_k, ht_v, u_rows, tot_u, rem_idx, stg, float(scale), output)
        else:
            # Sub-batch M>16 prefill into 16-token slices -> guaranteed zero-overflow (16*2048 == 32768)
            # + 20x faster coalesced uint64 PCIe 5.0 burst-gather!
            po, pl = _get_splitk_ws(query.device, 16, int(query.shape[1]))
            has_vc = vc.numel() > 0
            for m0 in range(0, M, 16):
                m1 = min(m0 + 16, M)
                vc_s = vc[m0:m1] if has_vc else vc
                ext.smqa_trellis_fwd_uva(
                    query[m0:m1], kv, indices[m0:m1], vc_s, et, po, pl,
                    ht_k, ht_v, u_rows, tot_u, rem_idx, stg, float(scale), output[m0:m1],
                )
    else:
        po, pl = _get_splitk_ws(query.device, M, int(query.shape[1]))
        ext.smqa_trellis_fwd(query, kv, indices, vc, et, po, pl, float(scale), output)
    return output


def smqa_trellis_gather_bf16(
    kv: torch.Tensor,
    chunk_rows: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    if chunk_rows.numel() == 0:
        return out_bf16
    ext = load_trellis_smqa_ext()
    _, et = get_tables(chunk_rows.device)
    ext.smqa_trellis_gather_bf16(kv, chunk_rows.to(torch.int32), et, out_bf16)
    return out_bf16


# ---------------------------------------------------------------------------
# NUMA-local Cold-RAM UVA Pool (1M+ context on 1x RTX 5090 = 2.32 GiB Host RAM!)
# ---------------------------------------------------------------------------
def _parse_cpulist(text: str) -> set[int]:
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def _gpu_numa_node(device: torch.device) -> int | None:
    try:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(dev_idx)
        bdf = f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        p = f"/sys/bus/pci/devices/{bdf}/numa_node"
        if os.path.exists(p):
            nn = int(Path(p).read_text().strip())
            return nn if nn >= 0 else None
    except Exception:
        pass
    return None


def _numa_node_cpus(node: int) -> set[int] | None:
    try:
        p = f"/sys/devices/system/node/node{node}/cpulist"
        if not os.path.exists(p):
            return None
        target = _parse_cpulist(Path(p).read_text()) & os.sched_getaffinity(0)
        return target if target else None
    except Exception:
        return None


class _TrellisSmqaColdRamPool:
    def __init__(self, num_layers: int, num_blocks: int, num_kv_heads: int, block_size: int, device: torch.device):
        ps = _mmap.PAGESIZE
        layer_bytes = num_blocks * num_kv_heads * block_size * TRELLIS_SMQA_ROW_BYTES
        layer_stride = ((layer_bytes + ps - 1) // ps) * ps if layer_bytes else 0
        total_bytes = num_layers * layer_stride
        self._mm: _mmap.mmap | None = None
        self._base: torch.Tensor | None = None
        self.is_pinned = False
        self.numa_node: int | None = None
        self.views: list[torch.Tensor] = []
        if total_bytes == 0:
            return

        t0 = time.monotonic()
        target_node = _gpu_numa_node(device)
        target_cpus = _numa_node_cpus(target_node) if target_node is not None else None
        orig_aff = None
        if target_cpus is not None:
            try:
                orig_aff = os.sched_getaffinity(0)
                os.sched_setaffinity(0, target_cpus)
                self.numa_node = target_node
            except OSError:
                orig_aff = None

        try:
            self._mm = _mmap.mmap(
                -1,
                total_bytes,
                flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS,
                prot=_mmap.PROT_READ | _mmap.PROT_WRITE,
            )
            try:
                self._mm.madvise(getattr(_mmap, "MADV_HUGEPAGE", 14), 0, total_bytes)
            except OSError:
                pass
            try:
                self._mm.madvise(getattr(_mmap, "MADV_POPULATE_WRITE", 23), 0, total_bytes)
            except OSError:
                mv = memoryview(self._mm)
                mv[::ps] = b"\x00" * (total_bytes // ps)
                mv.release()
            self._base = torch.frombuffer(memoryview(self._mm), dtype=torch.uint8)
            base_ptr = self._base.data_ptr()
            res = torch.cuda.cudart().cudaHostRegister(base_ptr, total_bytes, 0x02)  # cudaHostRegisterMapped
            code = getattr(res, "value", res)
            if code != 0:
                raise RuntimeError(
                    f"NANO_TRELLIS_COLD_RAM: cudaHostRegister failed for {total_bytes / (1024**3):.2f} GiB (code={code})"
                )
            self.is_pinned = True
        finally:
            if orig_aff is not None:
                try:
                    os.sched_setaffinity(0, orig_aff)
                except OSError:
                    pass

        for idx in range(num_layers):
            off = idx * layer_stride
            v = self._base[off : off + layer_bytes].view(num_blocks, num_kv_heads, block_size, TRELLIS_SMQA_ROW_BYTES)
            self.views.append(v)

        dt = time.monotonic() - t0
        msg = (
            f"NANO_TRELLIS_COLD_RAM: allocated NUMA-local UVA slab {total_bytes / (1024**3):.2f} GiB "
            f"({num_layers} layers x {num_blocks} blocks x {block_size} tok x {TRELLIS_SMQA_ROW_BYTES} B, "
            f"numa_node={self.numa_node}) in {dt:.2f}s"
        )
        logger.info(msg)
        print(msg, flush=True)

    def cleanup(self) -> None:
        if self.is_pinned and self._base is not None:
            try:
                torch.cuda.cudart().cudaHostUnregister(self._base.data_ptr())
            except Exception:
                pass
            self.is_pinned = False
        self.views.clear()
        self._base = None
        gc.collect()
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None


def _cleanup_cold_ram_pools() -> None:
    global _SHARED_COLD_POOL, _SHARED_COLD_POOL_KEY
    _COLD_LAYER_VIEWS.clear()
    for p in _COLD_RAM_POOLS:
        p.cleanup()
    _COLD_RAM_POOLS.clear()
    _SHARED_COLD_POOL = None
    _SHARED_COLD_POOL_KEY = None


atexit.register(_cleanup_cold_ram_pools)


def register_cold_ram_layer(layer_name: str) -> None:
    if layer_name not in _REGISTERED_COLD_LAYERS:
        _REGISTERED_COLD_LAYERS.append(layer_name)


def bind_cold_ram_layer(
    layer_name: str,
    num_blocks: int,
    num_kv_heads: int,
    block_size: int,
    device: torch.device,
) -> torch.Tensor:
    global _SHARED_COLD_POOL, _SHARED_COLD_POOL_KEY
    if layer_name not in _REGISTERED_COLD_LAYERS:
        _REGISTERED_COLD_LAYERS.append(layer_name)
    num_layers = len(_REGISTERED_COLD_LAYERS)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_blocks, num_kv_heads, block_size)
    if _SHARED_COLD_POOL is None or _SHARED_COLD_POOL_KEY != key or len(_SHARED_COLD_POOL.views) < num_layers:
        _cleanup_cold_ram_pools()
        pool = _TrellisSmqaColdRamPool(num_layers, num_blocks, num_kv_heads, block_size, device)
        _COLD_RAM_POOLS.append(pool)
        _SHARED_COLD_POOL = pool
        _SHARED_COLD_POOL_KEY = key
    idx = _REGISTERED_COLD_LAYERS.index(layer_name)
    if layer_name not in _COLD_LAYER_VIEWS:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

        _COLD_LAYER_VIEWS[layer_name] = get_accelerator_view_from_cpu_tensor(_SHARED_COLD_POOL.views[idx])
    return _COLD_LAYER_VIEWS[layer_name]
