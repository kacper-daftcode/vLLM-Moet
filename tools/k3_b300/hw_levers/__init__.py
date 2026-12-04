"""Opt-in Blackwell Ultra B300 (sm_103a) hardware lever modules.

- `vmm_compress_b300`: HBM3e `CU_MEM_ALLOCATION_COMP_GENERIC = 1` VMM pool (`VLLM_MOET_B300_VMM_COMPRESS=1`).
- `host_2m_pte_b300`:  Host sysmem 2 MiB UVM / HOST_NUMA VMM allocator (`VLLM_MOET_B300_HOST_2M_PTE=uvm|vmm`).
"""
from .host_2m_pte_b300 import (
    ENV_HOST_2M_PTE,
    Host2MAllocation,
    alloc_host_2m_block,
    ensure_b300_host_2m_lib,
    export_dlpack_capsule,
    free_host_2m_block,
    get_host_2m_mode,
)
from .vmm_compress_b300 import (
    ENV_VMM_COMPRESS,
    B300CompressionCaps,
    b300_compressible_pool,
    empty_b300_vmm_cache,
    ensure_b300_vmm_lib,
    get_b300_compressible_mem_pool,
    is_vmm_compress_enabled,
    query_b300_compression_caps,
    to_b300_compressible,
)

__all__ = [
    "B300CompressionCaps",
    "ENV_HOST_2M_PTE",
    "ENV_VMM_COMPRESS",
    "Host2MAllocation",
    "alloc_host_2m_block",
    "b300_compressible_pool",
    "empty_b300_vmm_cache",
    "ensure_b300_host_2m_lib",
    "ensure_b300_vmm_lib",
    "export_dlpack_capsule",
    "free_host_2m_block",
    "get_b300_compressible_mem_pool",
    "get_host_2m_mode",
    "is_vmm_compress_enabled",
    "query_b300_compression_caps",
    "to_b300_compressible",
]
