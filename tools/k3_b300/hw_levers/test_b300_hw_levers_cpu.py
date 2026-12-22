#!/usr/bin/env python3
"""CPU-only unit tests for B300 hardware lever modules (no GPU required)."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from . import host_2m_pte_b300 as h2m
from . import vmm_compress_b300 as vcomp


def test_env_defaults_off() -> None:
    os.environ.pop(vcomp.ENV_VMM_COMPRESS, None)
    os.environ.pop(h2m.ENV_HOST_2M_PTE, None)
    assert vcomp.is_vmm_compress_enabled() is False
    assert h2m.get_host_2m_mode() == "off"


def test_compile_and_cpu_alloc_roundtrip() -> None:
    with tempfile.TemporaryDirectory(prefix="b300_hw_levers_test_") as td:
        cache = Path(td)
        vlib, vso = vcomp.ensure_b300_vmm_lib(cache_dir=cache)
        assert vso.is_file() and vlib is not None
        # RD10 Front W: B300 >= 32 MiB VMM chunk coalescing floor (SM120 keeps 2 MiB)
        assert vcomp.recommended_vmm_pool_chunk_bytes(2 * 1024 * 1024, is_b300=True, cache_dir=cache) == 32 * 1024 * 1024
        assert vcomp.recommended_vmm_pool_chunk_bytes(16 * 1024 * 1024, is_b300=True, cache_dir=cache) == 32 * 1024 * 1024
        assert vcomp.recommended_vmm_pool_chunk_bytes(64 * 1024 * 1024, is_b300=True, cache_dir=cache) == 64 * 1024 * 1024
        assert vcomp.recommended_vmm_pool_chunk_bytes(2 * 1024 * 1024, is_b300=False, cache_dir=cache) == 2 * 1024 * 1024
        hlib, hso = h2m.ensure_b300_host_2m_lib(cache_dir=cache)
        assert hso.is_file() and hlib is not None

        blk = h2m.alloc_host_2m_block(65536, mode="cpu_test", cache_dir=cache)
        assert blk.ptr != 0 and blk.req_bytes == 65536 and blk.alloc_bytes >= 65536
        cap = h2m.export_dlpack_capsule(blk.ptr, cuda_view=False, cache_dir=cache)
        assert cap is not None
        # Free base handle (capsule still holds refcount until consumed/GC'd)
        h2m.free_host_2m_block(blk, cache_dir=cache)


if __name__ == "__main__":
    test_env_defaults_off()
    test_compile_and_cpu_alloc_roundtrip()
    print("b300_hw_levers CPU unit tests: PASS")
