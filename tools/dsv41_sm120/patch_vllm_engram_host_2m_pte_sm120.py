#!/usr/bin/env python3
"""Opt-in 2 MiB GMMU PTE host sysmem allocation for DeepSeek-V4.1 Engram tables.

Materializes DRV-2-GSP-KNOBS's 2 MiB GMMU PTE discovery on vLLM's
`vllm/models/deepseek_v41/common/engram.py` (`ParallelEngramEmbedding`):

  - VLLM_MOET_HOST_2M_PTE=off (default): 100% inert (stock vLLM allocation & UVA views).
  - VLLM_MOET_HOST_2M_PTE=uvm: Zero-downtime stock 610.43.02 path (`cuMemAllocManaged` +
    `SET_PREFERRED_LOCATION(HOST_NUMA/CPU)` + `SET_ACCESSED_BY(dev)`). Replaces 6.19M 4 KiB
    PTEs/layer/rank (378x L2 TLB overflow!) with 12,086 2 MiB PTEs/layer/rank (fits 100%
    inside GB202's ~16,384-entry L2 GMMU TLB!) with ZERO driver reload & ZERO GPU migration.
  - VLLM_MOET_HOST_2M_PTE=vmm: Deterministic pinned CUDA VMM path
    (`cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)`), unlocking 2 MiB pinned GMMU PTEs once
    `NVreg_RegistryDwords="RmEnableLargePageSizeSysmemDefault=1"` is active.

Idempotent, anchor-based; composes cleanly with `patch_vllm_engram_wkv_tp.py`,
`patch_vllm_p2p_decode_sites_sm120.py`, `patch_vllm_prefill_pipe_sm120.py`, and
`patch_vllm_engram_v2.py`.

Usage:
    python3 patch_vllm_engram_host_2m_pte_sm120.py [--file PATH] [--out PATH] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_PATH = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/common/engram.py")
MARKER = "# [vllm-moet] Engram 2 MiB GMMU PTE host sysmem (VLLM_MOET_HOST_2M_PTE)"

HELPER_ANCHOR = "logger = init_logger(__name__)\n"
HELPER = '''

{marker}
_MOET_HOST_2M_MOD = None  # None = unresolved, False = disabled/unavailable, else module


def _moet_host_2m_mod():
    global _MOET_HOST_2M_MOD
    mode = os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower()
    if mode not in ("uvm", "vmm"):
        return None
    if _MOET_HOST_2M_MOD is None:
        _MOET_HOST_2M_MOD = False
        _dir = os.environ.get(
            "VLLM_MOET_HOST_2M_PTE_DIR",
            "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
        )
        if _dir and _dir not in sys.path and os.path.isdir(_dir):
            sys.path.insert(0, _dir)
        try:
            import host_2m_pte_sm120 as _h2m

            _MOET_HOST_2M_MOD = _h2m
        except Exception as _exc:  # noqa: BLE001
            logger.warning_once(
                "vllm-moet: VLLM_MOET_HOST_2M_PTE=%s requested but host_2m_pte_sm120 unavailable: %s",
                mode,
                _exc,
            )
            _MOET_HOST_2M_MOD = False
    return _MOET_HOST_2M_MOD or None


def _moet_engram_bg_ctas(num_sms: int, device: torch.device) -> int:
    """Opt-in SM120 background Engram lookup CTA cap (VLLM_MOET_ENGRAM_BG_CTAS).
    Default "0" = stock num_sms // 2 (94 CTAs on RTX PRO 6000 Blackwell).
    Positive int or "auto" (=32 CTAs on SM120) caps PCIe-bound background CTAs
    to avoid starving concurrent L0 compute GEMMs on the main stream (100% bit-exact)."""
    raw = os.environ.get("VLLM_MOET_ENGRAM_BG_CTAS", "0").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return num_sms // 2
    res = num_sms // 2
    if raw == "auto":
        if current_platform.is_cuda() and current_platform.is_device_capability_family(
            120, device.index or 0
        ):
            res = min(num_sms // 2, 32)
    else:
        try:
            cap = int(raw)
            if cap > 0:
                res = min(num_sms, cap)
        except ValueError:
            pass
    logger.info_once(
        "Engram SM120 bg CTAs: %d (VLLM_MOET_ENGRAM_BG_CTAS=%s, stock=%d)",
        res, raw, num_sms // 2,
    )
    return res
'''

CLASS_ATTR_OLD = "    _packed: torch.Tensor | None = None\n"
CLASS_ATTR_NEW = (
    "    _packed: torch.Tensor | None = None\n"
    "    _moet_host_2m_packed: torch.Tensor | None = None\n"
)

ALLOC_OLD = "        if self.use_thp:\n"
ALLOC_NEW = (
    "        _moet_h2m = _moet_host_2m_mod()\n"
    "        if _moet_h2m is not None:\n"
    "            try:\n"
    "                _dev_idx = int(torch.accelerator.current_device_index())\n"
    "                _packed, _w, _s, _meta = _moet_h2m.alloc_packed_engram_storage(\n"
    "                    self.part_num_embeddings,\n"
    "                    self.dim,\n"
    "                    self.block_size,\n"
    "                    devices=[_dev_idx],\n"
    "                )\n"
    "                self._moet_host_2m_packed = _packed\n"
    "                logger.info(\n"
    '                    "Engram 2 MiB host PTE (%s): %d rows x %d, %.2f GiB "\n'
    '                    "(%d 2 MiB PTEs vs %d 4 KiB PTEs, numa=%d)",\n'
    '                    _meta["mode"],\n'
    "                    self.part_num_embeddings,\n"
    "                    self.dim,\n"
    '                    _meta["alloc_bytes"] / 1024**3,\n'
    '                    _meta["pte_2m_count"],\n'
    '                    _meta["pte_4k_count"],\n'
    '                    _meta["numa_node"],\n'
    "                )\n"
    "                return _w, _s\n"
    "            except Exception as _exc:  # noqa: BLE001\n"
    "                logger.warning(\n"
    '                    "Engram 2 MiB host PTE allocation failed (%s); falling back to stock allocator.",\n'
    "                    _exc,\n"
    "                )\n"
    "        if self.use_thp:\n"
)

STORAGE_OLD = (
    "        if self._view_src != src:\n"
    "            self._views = (\n"
    "                get_accelerator_view_from_cpu_tensor(self.weight.data),\n"
    "                get_accelerator_view_from_cpu_tensor(self.weight_scale_inv.data),\n"
    "            )\n"
    "            self._view_src = src\n"
)
STORAGE_NEW = (
    "        if self._view_src != src:\n"
    "            if self._moet_host_2m_packed is not None:\n"
    "                _moet_h2m = _moet_host_2m_mod()\n"
    "                assert _moet_h2m is not None\n"
    "                _dev_idx = int(torch.accelerator.current_device_index())\n"
    "                _moet_h2m.eager_map_devices(self._moet_host_2m_packed, [_dev_idx])\n"
    "                _q = _moet_h2m.query_ptr(self._moet_host_2m_packed)\n"
    "                logger.info(\n"
    '                    "Engram 2 MiB host PTE mapped (dev=%d, mode=%s, pte_2m=%d, "\n'
    '                    "zero_mig=%s, pref=%d, accessed_by=%s)",\n'
    "                    _dev_idx,\n"
    '                    _q.get("mode"),\n'
    '                    int(_q.get("alloc_bytes", 0)) // (2 << 20),\n'
    '                    bool(_q.get("uvm_is_host_resident_zero_migration", 0)),\n'
    '                    int(_q.get("uvm_preferred_location", -2)),\n'
    '                    _q.get("uvm_accessed_by"),\n'
    "                )\n"
    "                self._views = (\n"
    "                    _moet_h2m.cuda_view_from_host_2m(\n"
    "                        self.weight.data, _dev_idx, ensure_mapped=False\n"
    "                    ),\n"
    "                    _moet_h2m.cuda_view_from_host_2m(\n"
    "                        self.weight_scale_inv.data, _dev_idx, ensure_mapped=False\n"
    "                    ),\n"
    "                )\n"
    "            else:\n"
    "                self._views = (\n"
    "                    get_accelerator_view_from_cpu_tensor(self.weight.data),\n"
    "                    get_accelerator_view_from_cpu_tensor(self.weight_scale_inv.data),\n"
    "                )\n"
    "            self._view_src = src\n"
)

SORT_OLD = (
    "        sort = (\n"
    "            self.cpu_offload\n"
    "            and self._packed is None\n"
    "            and sort_min_rows is not None\n"
    "            and rows >= sort_min_rows\n"
    "        )\n"
)
SORT_NEW = (
    "        sort = (\n"
    "            self.cpu_offload\n"
    "            and self._packed is None\n"
    "            and self._moet_host_2m_packed is None\n"
    "            and sort_min_rows is not None\n"
    "            and rows >= sort_min_rows\n"
    "        )\n"
)

THRESH_OLD = "    # TODO: Add hand-tuned thresholds for other GPU families.\n    return None, None\n"
THRESH_NEW = (
    "    if current_platform.is_cuda() and current_platform.is_device_capability_family(\n"
    "        120, device.index or 0\n"
    "    ):\n"
    "        _s = int(os.environ.get(\"VLLM_MOET_ENGRAM_SORT_MIN_ROWS\", \"0\") or \"0\")\n"
    "        _i = int(os.environ.get(\"VLLM_MOET_ENGRAM_INLINE_MIN_TOKENS\", \"0\") or \"0\")\n"
    "        return (_s if _s > 0 else None), (_i if _i > 0 else None)\n"
    "    # TODO: Add hand-tuned thresholds for other GPU families.\n"
    "    return None, None\n"
)

GRID_OLD = "        grid = min(tiles, self._num_sms // 2 if background else self._num_sms)\n"
GRID_NEW = (
    "        grid = min(\n"
    "            tiles,\n"
    "            _moet_engram_bg_ctas(self._num_sms, indices.device) if background else self._num_sms,\n"
    "        )\n"
)


BG_CTAS_HELPER_ANCHOR = "    return _MOET_HOST_2M_MOD or None\n"
BG_CTAS_HELPER = '''


def _moet_engram_bg_ctas(num_sms: int, device: torch.device) -> int:
    """Opt-in SM120 background Engram lookup CTA cap (VLLM_MOET_ENGRAM_BG_CTAS).
    Default "0" = stock num_sms // 2 (94 CTAs on RTX PRO 6000 Blackwell).
    Positive int or "auto" (=32 CTAs on SM120) caps PCIe-bound background CTAs
    to avoid starving concurrent L0 compute GEMMs on the main stream (100% bit-exact)."""
    raw = os.environ.get("VLLM_MOET_ENGRAM_BG_CTAS", "0").strip().lower()
    if raw in ("", "0", "off", "false", "none"):
        return num_sms // 2
    res = num_sms // 2
    if raw == "auto":
        if current_platform.is_cuda() and current_platform.is_device_capability_family(
            120, device.index or 0
        ):
            res = min(num_sms // 2, 32)
    else:
        try:
            cap = int(raw)
            if cap > 0:
                res = min(num_sms, cap)
        except ValueError:
            pass
    logger.info_once(
        "Engram SM120 bg CTAs: %d (VLLM_MOET_ENGRAM_BG_CTAS=%s, stock=%d)",
        res, raw, num_sms // 2,
    )
    return res
'''


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"engram.py [{label}]: anchor found {n} times (expected 1)")
    return src.replace(old, new, 1)


def patch_text(src: str) -> str:
    if MARKER not in src:
        src = _replace_once(src, HELPER_ANCHOR, HELPER_ANCHOR + HELPER.replace("{marker}", MARKER), "helper")
        src = _replace_once(src, CLASS_ATTR_OLD, CLASS_ATTR_NEW, "class attr")
        src = _replace_once(src, ALLOC_OLD, ALLOC_NEW, "_allocate_weights")
        src = _replace_once(src, STORAGE_OLD, STORAGE_NEW, "_storage")
        src = _replace_once(src, SORT_OLD, SORT_NEW, "lookup sort guard")
        src = _replace_once(src, THRESH_OLD, THRESH_NEW, "sm120 thresholds")
        src = _replace_once(src, GRID_OLD, GRID_NEW, "sm120 bg cta cap")
        return src
    if "_moet_engram_bg_ctas" not in src:
        src = _replace_once(
            src,
            BG_CTAS_HELPER_ANCHOR,
            BG_CTAS_HELPER_ANCHOR + BG_CTAS_HELPER,
            "bg_ctas helper (upgrade)",
        )
        if "VLLM_MOET_ENGRAM_SORT_MIN_ROWS" not in src:
            src = _replace_once(src, THRESH_OLD, THRESH_NEW, "sm120 thresholds (upgrade)")
        src = _replace_once(src, GRID_OLD, GRID_NEW, "sm120 bg cta cap (upgrade)")
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text()
    if MARKER in src and "_moet_engram_bg_ctas" in src:
        print(f"{args.file}: already patched")
        return 0
    patched = patch_text(src)
    compile(patched, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: patch applies cleanly (not written)")
        return 0
    (args.out or args.file).write_text(patched)
    print(f"{args.out or args.file}: patched (Engram 2 MiB host PTE + SM120 bg CTA cap)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
