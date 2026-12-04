#!/usr/bin/env python3
"""Opt-in 2 MiB GMMU PTE host sysmem allocation for vLLM private CPU KV offload & UVAOffloader.

Complements `patch_vllm_engram_host_2m_pte_sm120.py` by routing large (>= VLLM_MOET_HOST_2M_PTE_MIN_BYTES,
default 64 MiB) host-resident allocations in:
  1. `vllm/v1/kv_offload/cpu/gpu_worker.py` (private non-mmap CPU KV offload pools accessed by
     Triton zero-copy `swap_blocks_triton` for small 8.5 KiB indexer / 18 KiB nvfp4 KV blocks), and
  2. `vllm/model_executor/offloader/uva.py` (`UVAOffloader` GPU zero-copy offloaded parameters)
through `host_2m_pte_sm120` when `VLLM_MOET_HOST_2M_PTE=uvm|vmm` (default `off` = 100% inert!).

Usage:
    python3 patch_vllm_kv_uva_host_2m_pte_sm120.py [--dist /usr/local/lib/python3.12/dist-packages/vllm] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "# [vllm-moet] 2 MiB GMMU PTE host sysmem (VLLM_MOET_HOST_2M_PTE)"

HELPER_SNIPPET = f'''
{MARKER}
_MOET_HOST_2M_MOD = None


def _moet_host_2m_mod():
    global _MOET_HOST_2M_MOD
    import os as _os
    import sys as _sys

    if _os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower() not in ("uvm", "vmm"):
        return None
    if _MOET_HOST_2M_MOD is None:
        _MOET_HOST_2M_MOD = False
        _dir = _os.environ.get(
            "VLLM_MOET_HOST_2M_PTE_DIR",
            "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
        )
        if _dir and _dir not in _sys.path and _os.path.isdir(_dir):
            _sys.path.insert(0, _dir)
        try:
            import host_2m_pte_sm120 as _h2m

            _MOET_HOST_2M_MOD = _h2m
        except Exception:  # noqa: BLE001
            _MOET_HOST_2M_MOD = False
    return _MOET_HOST_2M_MOD or None
'''

KV_EDITS = [
    (
        "helper",
        "logger = init_logger(__name__)\n",
        "logger = init_logger(__name__)\n" + HELPER_SNIPPET,
    ),
    (
        "private_cpu_kv_alloc",
        (
            "            else:\n"
            "                t0 = time.monotonic()\n"
            "                cpu_tensor = torch.zeros(\n"
            "                    (num_cpu_chunks, cpu_page_size_bytes),\n"
            "                    dtype=torch.int8,\n"
            "                    device=\"cpu\",\n"
            "                    pin_memory=pin_memory,\n"
            "                )\n"
        ),
        (
            "            else:\n"
            "                t0 = time.monotonic()\n"
            "                # Private KV offload uses bulk Copy-Engine DMA for GPU->CPU stores; only use mode=vmm\n"
            "                # (57.10 GB/s DMA parity; mode=uvm regresses bulk Copy-Engine DMA to 35.6 GB/s).\n"
            "                _moet_h2m = _moet_host_2m_mod() if pin_memory else None\n"
            "                _total_kv_bytes = num_cpu_chunks * cpu_page_size_bytes\n"
            "                cpu_tensor = None\n"
            "                if _moet_h2m is not None and _moet_h2m.get_mode() == \"vmm\" and _total_kv_bytes >= _moet_h2m.min_bytes_threshold():\n"
            "                    try:\n"
            "                        cpu_tensor = _moet_h2m.alloc_host_2m_tensor(\n"
            "                            (num_cpu_chunks, cpu_page_size_bytes),\n"
            "                            torch.int8,\n"
            "                            devices=[gpu_tensor.device.index or 0],\n"
            "                            prefault=2,\n"
            "                        )\n"
            "                        logger.info(\n"
            "                            \"KV offload 2 MiB host PTE (%s): %d x %d (%.2f GB)\",\n"
            "                            _moet_h2m.get_mode(),\n"
            "                            num_cpu_chunks,\n"
            "                            cpu_page_size_bytes,\n"
            "                            _total_kv_bytes / 1e9,\n"
            "                        )\n"
            "                    except Exception as _exc:  # noqa: BLE001\n"
            "                        logger.warning(\"KV offload 2 MiB host PTE failed (%s); falling back\", _exc)\n"
            "                        cpu_tensor = None\n"
            "                if cpu_tensor is None:\n"
            "                    cpu_tensor = torch.zeros(\n"
            "                        (num_cpu_chunks, cpu_page_size_bytes),\n"
            "                        dtype=torch.int8,\n"
            "                        device=\"cpu\",\n"
            "                        pin_memory=pin_memory,\n"
            "                    )\n"
        ),
    ),
]

UVA_EDITS = [
    (
        "helper",
        "logger = init_logger(__name__)\n",
        "logger = init_logger(__name__)\n" + HELPER_SNIPPET,
    ),
    (
        "uva_offload_param",
        (
            "            cpu_data = p.data.to(device=\"cpu\")\n"
            "            if self.pin_memory:\n"
            "                cpu_data = cpu_data.pin_memory()\n"
            "\n"
            "            if not self.uva_offloading:\n"
            "                p.data = cpu_data\n"
            "            else:\n"
            "                p.data = get_accelerator_view_from_cpu_tensor(cpu_data)\n"
            "                p._vllm_is_uva_offloaded = True\n"
        ),
        (
            "            _moet_h2m = _moet_host_2m_mod() if (self.pin_memory and self.uva_offloading) else None\n"
            "            _param_bytes = p.data.numel() * p.data.element_size()\n"
            "            _used_2m = False\n"
            "            if _moet_h2m is not None and _param_bytes >= _moet_h2m.min_bytes_threshold():\n"
            "                try:\n"
            "                    _dev_idx = int(device.index or 0)\n"
            "                    cpu_data = _moet_h2m.alloc_host_2m_tensor(\n"
            "                        tuple(p.data.shape), p.data.dtype, devices=[_dev_idx], prefault=0\n"
            "                    )\n"
            "                    cpu_data.copy_(p.data)\n"
            "                    _moet_h2m.eager_map_devices(cpu_data, [_dev_idx])\n"
            "                    p.data = _moet_h2m.cuda_view_from_host_2m(cpu_data, _dev_idx, ensure_mapped=False)\n"
            "                    p._vllm_is_uva_offloaded = True\n"
            "                    _used_2m = True\n"
            "                except Exception as _exc:  # noqa: BLE001\n"
            "                    logger.warning(\"UVAOffloader 2 MiB host PTE failed (%s); falling back\", _exc)\n"
            "            if not _used_2m:\n"
            "                cpu_data = p.data.to(device=\"cpu\")\n"
            "                if self.pin_memory:\n"
            "                    cpu_data = cpu_data.pin_memory()\n"
            "\n"
            "                if not self.uva_offloading:\n"
            "                    p.data = cpu_data\n"
            "                else:\n"
            "                    p.data = get_accelerator_view_from_cpu_tensor(cpu_data)\n"
            "                    p._vllm_is_uva_offloaded = True\n"
        ),
    ),
]


def apply_edits(src: str, edits: list[tuple[str, str, str]], name: str) -> str:
    if MARKER in src:
        return src
    for label, old, new in edits:
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"{name} [{label}]: anchor found {n} times (expected 1)")
        src = src.replace(old, new, 1)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=Path, default=Path("/usr/local/lib/python3.12/dist-packages/vllm"))
    ap.add_argument("--kv-file", type=Path, default=None)
    ap.add_argument("--uva-file", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.kv_file or (args.dist / "v1/kv_offload/cpu/gpu_worker.py"), KV_EDITS, "kv_offload/cpu/gpu_worker.py"),
        (args.uva_file or (args.dist / "model_executor/offloader/uva.py"), UVA_EDITS, "model_executor/offloader/uva.py"),
    ]
    for path, edits, name in targets:
        src = path.read_text()
        out = apply_edits(src, edits, name)
        compile(out, str(path), "exec")
        if args.check:
            print(f"{path}: {'already patched' if MARKER in src else 'patch applies cleanly (not written)'}")
        elif out != src:
            path.write_text(out)
            print(f"{path}: patched")
        else:
            print(f"{path}: already patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
