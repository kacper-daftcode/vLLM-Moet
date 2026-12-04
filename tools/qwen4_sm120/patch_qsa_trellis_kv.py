#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent patcher adding 4-bit trellis-coded KV cache (`--kv-cache-dtype trellis`)
to vLLM's NVIDIA Qwen4Exp QSA attention (`vllm/models/qwen4_exp/nvidia/qsa.py`,
`vllm/config/cache.py`, `vllm/utils/torch_utils.py`, `vllm/v1/kv_cache_interface.py`).

Run against an installed vLLM package root (or pass `--vllm-root <path>` to test against an
extracted tree without touching the live container).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "# [vLLM-Moet Qwen4 trellis-kv]"


def _patch_file(path: Path, replacements: list[tuple[str, str]], dry_run: bool = False) -> str:
    src = path.read_text(encoding="utf-8")
    if MARKER in src:
        return "already_patched"
    out = src
    for old, new in replacements:
        count = out.count(old)
        if count != 1:
            raise RuntimeError(
                f"{path}: anchor matched {count} times (expected 1):\n{old[:200]!r}"
            )
        out = out.replace(old, new, 1)
    if not dry_run:
        path.write_text(out, encoding="utf-8")
    return "patched"


def patch_all(vllm_root: Path, dry_run: bool = False) -> dict[str, str]:
    results: dict[str, str] = {}

    # 1. vllm/config/cache.py — allow "trellis" in CacheDType Literal
    results["config/cache.py"] = _patch_file(
        vllm_root / "config" / "cache.py",
        [
            (
                '    "nvfp4_4over6",\n    "mxfp4_mla",\n]',
                f'    "nvfp4_4over6",\n    "mxfp4_mla",\n    "trellis",  {MARKER}\n]',
            ),
        ],
        dry_run=dry_run,
    )

    # 2. vllm/utils/torch_utils.py — map "trellis" -> torch.uint8 & 132-byte helper
    results["utils/torch_utils.py"] = _patch_file(
        vllm_root / "utils" / "torch_utils.py",
        [
            (
                '    "nvfp4": torch.uint8,\n',
                f'    "nvfp4": torch.uint8,\n    "trellis": torch.uint8,  {MARKER}\n',
            ),
            (
                'def nvfp4_kv_cache_full_dim(head_size: int) -> int:\n'
                '    """Packed last dim for NVFP4 KV cache: fp4 data + fp8 block scales."""\n'
                '    return head_size // 2 + head_size // 16\n',
                'def nvfp4_kv_cache_full_dim(head_size: int) -> int:\n'
                '    """Packed last dim for NVFP4 KV cache: fp4 data + fp8 block scales."""\n'
                '    return head_size // 2 + head_size // 16\n'
                f'\n\n{MARKER}\n'
                'def trellis_kv_cache_full_dim(head_size: int) -> int:\n'
                '    """Packed last dim for 4-bit L=12 trellis KV cache: 128 code B + 4 side B."""\n'
                '    assert head_size == 256, f"trellis KV requires head_dim=256, got {head_size}"\n'
                '    return 132\n',
            ),
        ],
        dry_run=dry_run,
    )

    # 3. vllm/v1/kv_cache_interface.py — KVQuantMode.TRELLIS (CUSTOM)
    results["v1/kv_cache_interface.py"] = _patch_file(
        vllm_root / "v1" / "kv_cache_interface.py",
        [
            (
                '    if kv_cache_dtype.startswith("nvfp4"):\n'
                '        return KVQuantMode.NVFP4\n',
                '    if kv_cache_dtype.startswith("nvfp4"):\n'
                '        return KVQuantMode.NVFP4\n'
                f'    if kv_cache_dtype == "trellis":  {MARKER}\n'
                '        return KVQuantMode.CUSTOM\n',
            ),
        ],
        dry_run=dry_run,
    )

    # 4. vllm/models/qwen4_exp/nvidia/qsa.py — trellis KV cache storage, encoder & QSA sparse attention
    results["models/qwen4_exp/nvidia/qsa.py"] = _patch_file(
        vllm_root / "models" / "qwen4_exp" / "nvidia" / "qsa.py",
        [
            # 4a. Import trellis_kv_cache_full_dim + lazy trellis-kv hooks
            (
                "from vllm.utils.torch_utils import (\n"
                "    kv_cache_dtype_str_to_dtype,\n"
                "    nvfp4_kv_cache_full_dim,\n"
                ")",
                "from vllm.utils.torch_utils import (\n"
                "    kv_cache_dtype_str_to_dtype,\n"
                "    nvfp4_kv_cache_full_dim,\n"
                f"    trellis_kv_cache_full_dim,  {MARKER}\n"
                ")\n"
                "\n"
                "def _trellis_kv_mod():\n"
                "    import os, sys\n"
                "    d = os.environ.get('VLLM_MOET_QWEN4_DIR', '/opt/vllm-moet/qwen4_sm120')\n"
                "    if d and d not in sys.path:\n"
                "        sys.path.insert(0, d)\n"
                "    import trellis_kv_qsa\n"
                "    return trellis_kv_qsa",
            ),
            # 4b. Qwen4ExpQSAImpl.__init__: admit "trellis" (132 B/head)
            (
                '        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n'
                '            )\n'
                '        self.num_heads = num_heads\n'
                '        self.head_size = head_size\n'
                '        self.scale = float(scale)\n'
                '        self.num_kv_heads = num_kv_heads\n'
                '        self.kv_cache_dtype = kv_cache_dtype\n'
                '        self.is_nvfp4 = kv_cache_dtype == "nvfp4"',
                '        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4", "trellis"):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16, FP8-e4m3, NVFP4 or trellis main KV cache"\n'
                '            )\n'
                '        self.num_heads = num_heads\n'
                '        self.head_size = head_size\n'
                '        self.scale = float(scale)\n'
                '        self.num_kv_heads = num_kv_heads\n'
                '        self.kv_cache_dtype = kv_cache_dtype\n'
                '        self.is_nvfp4 = kv_cache_dtype == "nvfp4"\n'
                '        self.is_trellis = kv_cache_dtype == "trellis"\n'
                '        if self.is_trellis and head_size != 256:\n'
                '            raise NotImplementedError("QSA trellis-kv requires head_dim=256")',
            ),
            (
                '        self.cache_head_size = (\n'
                '            nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size\n'
                '        )\n'
                '        self.index_group = index_group\n'
                '        if self.is_nvfp4 and index_group is not None:\n'
                '            raise NotImplementedError("QSA NVFP4 does not support HiSparse")',
                '        self.cache_head_size = (\n'
                '            trellis_kv_cache_full_dim(head_size)\n'
                '            if self.is_trellis\n'
                '            else (nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size)\n'
                '        )\n'
                '        self.index_group = index_group\n'
                '        if (self.is_nvfp4 or self.is_trellis) and index_group is not None:\n'
                '            raise NotImplementedError("QSA NVFP4/trellis does not support HiSparse")',
            ),
            # 4c. Qwen4ExpQSAImpl.do_kv_cache_update: store trellis KV
            (
                '        if self.is_nvfp4:\n'
                '            qsa_store_nvfp4_cache(key_cache, slot_mapping, key)\n'
                '            qsa_store_nvfp4_cache(value_cache, slot_mapping, value)\n'
                '            return',
                '        if self.is_trellis:\n'
                '            tkv = _trellis_kv_mod()\n'
                '            tkv.qsa_store_trellis_cache(key_cache, slot_mapping, key)\n'
                '            tkv.qsa_store_trellis_cache(value_cache, slot_mapping, value)\n'
                '            return\n'
                '        if self.is_nvfp4:\n'
                '            qsa_store_nvfp4_cache(key_cache, slot_mapping, key)\n'
                '            qsa_store_nvfp4_cache(value_cache, slot_mapping, value)\n'
                '            return',
            ),
            # 4d. Qwen4ExpQSAImpl.forward: attend over trellis KV
            (
                '        if self.is_nvfp4:\n'
                '            nvidia_metadata = cast(Qwen4ExpQSANvidiaMetadata, attn_metadata)',
                '        if self.is_trellis:\n'
                '            key_cache, value_cache = kv_cache.transpose(1, 2).split(\n'
                '                self.cache_head_size, dim=-1\n'
                '            )\n'
                '            tkv = _trellis_kv_mod()\n'
                '            tkv.qsa_trellis_paged_attention(\n'
                '                query,\n'
                '                key_cache,\n'
                '                value_cache,\n'
                '                block_indices,\n'
                '                attn_metadata.block_table,\n'
                '                token_to_req,\n'
                '                positions,\n'
                '                layer.indexer.compress_ratio,\n'
                '                use_prefill_config,\n'
                '                out,\n'
                '                output_gate,\n'
                '                sm_scale=self.scale,\n'
                '            )\n'
                '            return output\n'
                '        if self.is_nvfp4:\n'
                '            nvidia_metadata = cast(Qwen4ExpQSANvidiaMetadata, attn_metadata)',
            ),
            # 4e. Qwen4ExpQSAAttention.__init__: admit "trellis" + disable fused prepare + size bytes
            (
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4",\n'
                '        ):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"\n'
                '            )',
                '        if cache_config.cache_dtype not in (\n'
                '            "auto",\n'
                '            "bfloat16",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4",\n'
                '            "trellis",\n'
                '        ):\n'
                '            raise NotImplementedError(\n'
                '                "Qwen4Exp QSA requires a BF16, FP8-e4m3, NVFP4 or trellis main KV cache"\n'
                '            )',
            ),
            (
                '        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (\n'
                '            self.kv_cache_torch_dtype == torch.uint8\n'
                '            and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")\n'
                '        ):',
                '        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (\n'
                '            self.kv_cache_torch_dtype == torch.uint8\n'
                '            and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4", "trellis")\n'
                '        ):',
            ),
            (
                '        self.flashinfer_qsa_supported = (\n'
                '            index_group is None\n'
                '            and not self.impl.is_nvfp4\n',
                '        self.flashinfer_qsa_supported = (\n'
                '            index_group is None\n'
                '            and not self.impl.is_nvfp4\n'
                '            and not self.impl.is_trellis\n',
            ),
            (
                '        self.use_fused_qsa_prepare = (\n'
                '            self.use_fused_qk_norm_rope_gate\n'
                '            and self.indexer.use_fused_pre_indexer\n',
                '        self.use_fused_qsa_prepare = (\n'
                '            not self.impl.is_trellis\n'
                '            and self.use_fused_qk_norm_rope_gate\n'
                '            and self.indexer.use_fused_pre_indexer\n',
            ),
            (
                '            state_content_bytes=(\n'
                '                2 * self.impl.cache_head_size if self.impl.is_nvfp4 else None\n'
                '            ),',
                '            state_content_bytes=(\n'
                '                2 * self.impl.cache_head_size\n'
                '                if (self.impl.is_nvfp4 or self.impl.is_trellis)\n'
                '                else None\n'
                '            ),',
            ),
        ],
        dry_run=dry_run,
    )

    # 5. vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py — skip BF16/FP8 Triton QSA warmup for trellis
    results["model_executor/warmup/qwen4_exp_qsa_warmup.py"] = _patch_file(
        vllm_root / "model_executor" / "warmup" / "qwen4_exp_qsa_warmup.py",
        [
            (
                '            and isinstance(layer, attn_module.Qwen4ExpQSAAttention)\n'
                '            and not layer.impl.is_nvfp4\n',
                '            and isinstance(layer, attn_module.Qwen4ExpQSAAttention)\n'
                f'            and not layer.impl.is_nvfp4 and not layer.impl.is_trellis  {MARKER}\n',
            ),
        ],
        dry_run=dry_run,
    )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch vLLM Qwen4Exp QSA for 4-bit trellis-kv.")
    ap.add_argument("--vllm-root", type=Path, default=None, help="Path to vllm package dir")
    ap.add_argument("--dry-run", action="store_true", help="Verify all anchors without editing files")
    args = ap.parse_args()
    if args.vllm_root is None:
        import vllm
        vllm_root = Path(vllm.__file__).resolve().parent
    else:
        vllm_root = args.vllm_root.resolve()
    res = patch_all(vllm_root, dry_run=args.dry_run)
    for k, v in res.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
