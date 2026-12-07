#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 Zero-Plane 12+4 BF16 KV-cache page writer/reader hook.

Hooks `FlashAttentionImpl.do_kv_cache_update` behind `VLLM_MOET_ZPLANE_KV=1` (default 0,
zero overhead when off) to maintain a bit-exact Zero-Plane 12+4 page store
(`ZPlaneBF16KVCache`, `hi4` plane in SM120 VMM `COMP_GENERIC=1`) alongside BF16 KV caches
and expose `moet_zplane_kv_read_pages(kv_cache, page_ids)` for compressed page reads.

Patched file: `vllm/v1/attention/backends/flash_attn.py`.

Runtime switch:
  VLLM_MOET_ZPLANE_KV=1     default 0 (off; zero overhead when off).

Usage:
  python3 patch_vllm_zplane_kv_sm120.py [--file PATH] [--out PATH] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_PATH = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/attention/backends/flash_attn.py")
MARKER = "[vllm-moet] sm_120 Zero-Plane 12+4 BF16 KV hook"

CLASS_ANCHOR = "class FlashAttentionImpl(AttentionImpl):\n"
KV_UPDATE_CALL_ANCHOR = (
    "        reshape_and_cache_flash(\n"
    "            key,\n"
    "            value,\n"
    "            key_cache,\n"
    "            value_cache,\n"
    "            slot_mapping,\n"
    "            self.kv_cache_dtype,\n"
    "            layer._k_scale,\n"
    "            layer._v_scale,\n"
    "        )\n"
)

HELPERS = f'''# {MARKER} (tools/sm120_zplane/patch_vllm_zplane_kv_sm120.py)
_MOET_ZPLANE_KV_MOD = None
_MOET_ZPLANE_KV_STORES: dict = {{}}


def _moet_zplane_kv_requested() -> bool:
    import os

    return os.environ.get("VLLM_MOET_ZPLANE_KV", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _moet_zplane_kv_mod():
    global _MOET_ZPLANE_KV_MOD
    import os
    import sys

    if _MOET_ZPLANE_KV_MOD is not None:
        return _MOET_ZPLANE_KV_MOD
    _MOET_ZPLANE_KV_MOD = False
    for d in (
        os.environ.get("VLLM_MOET_ZPLANE_DIR", ""),
        "/opt/vllm-moet/sm120_zplane",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import zplane_bf16_sm120 as _zp

        _MOET_ZPLANE_KV_MOD = _zp
    except Exception:  # noqa: BLE001
        _MOET_ZPLANE_KV_MOD = False
    return _MOET_ZPLANE_KV_MOD


def _moet_zplane_kv_get_or_init_store(kv_cache: torch.Tensor):
    zp = _moet_zplane_kv_mod()
    if not zp or not kv_cache.is_cuda or kv_cache.dtype != torch.bfloat16:
        return None
    if not zp.is_sm120_device(kv_cache.device):
        return None
    key = kv_cache.data_ptr()
    store = _MOET_ZPLANE_KV_STORES.get(key)
    if store is not None:
        return store if store is not False else None
    if torch.cuda.is_current_stream_capturing():
        return None
    num_pages = int(kv_cache.shape[0])
    page_elems = int(kv_cache.numel() // max(num_pages, 1))
    if num_pages <= 0 or page_elems % 256 != 0:
        _MOET_ZPLANE_KV_STORES[key] = False
        return None
    try:
        store = zp.ZPlaneBF16KVCache.allocate(
            num_pages,
            page_elems,
            kv_cache.device,
            compress=True,
            require_grant=True,
        )
        _MOET_ZPLANE_KV_STORES[key] = store
        return store
    except Exception:  # noqa: BLE001
        _MOET_ZPLANE_KV_STORES[key] = False
        return None


def _moet_zplane_kv_sync_pages(kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    if not _moet_zplane_kv_requested():
        return
    if kv_cache.dtype != torch.bfloat16 or not kv_cache.is_cuda:
        return
    store = _moet_zplane_kv_get_or_init_store(kv_cache)
    if store is None:
        return
    block_size = int(kv_cache.shape[2]) if kv_cache.dim() >= 4 else 16
    if block_size <= 0:
        return
    valid = slot_mapping[slot_mapping >= 0]
    if valid.numel() == 0:
        return
    page_ids = torch.unique(torch.div(valid, block_size, rounding_mode="floor")).to(torch.int32)
    if page_ids.numel() == 0:
        return
    src_pages = kv_cache.index_select(0, page_ids.to(torch.int64)).contiguous()
    store.write_pages(src_pages, page_ids)


def moet_zplane_kv_read_pages(kv_cache: torch.Tensor, page_ids: torch.Tensor) -> torch.Tensor | None:
    """Bit-exact Zero-Plane 12+4 read of selected BF16 KV pages (returns None if store inactive)."""
    store = _MOET_ZPLANE_KV_STORES.get(kv_cache.data_ptr())
    if not store:
        return None
    flat = store.read_pages(page_ids)
    return flat.view(page_ids.numel(), *kv_cache.shape[1:])


'''

KV_UPDATE_CALL_NEW = (
    KV_UPDATE_CALL_ANCHOR
    + f"        _moet_zplane_kv_sync_pages(kv_cache, slot_mapping)  # {MARKER}\n"
)


def patch_text(src: str) -> str:
    if MARKER in src:
        return src
    for label, anchor in (
        ("FlashAttentionImpl", CLASS_ANCHOR),
        ("reshape_and_cache_flash", KV_UPDATE_CALL_ANCHOR),
    ):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"flash_attn.py [{label}]: anchor found {n} times (expected 1)")
    src = src.replace(CLASS_ANCHOR, HELPERS + CLASS_ANCHOR, 1)
    src = src.replace(KV_UPDATE_CALL_ANCHOR, KV_UPDATE_CALL_NEW, 1)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"{args.file}: already patched")
        return 0
    patched = patch_text(src)
    compile(patched, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: patch applies cleanly (not written)")
        return 0
    target = args.out or args.file
    target.write_text(patched, encoding="utf-8")
    print(f"{target}: patched ({MARKER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
