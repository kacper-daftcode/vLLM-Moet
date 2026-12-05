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
                '            tkv.qsa_store_trellis_kv_cache(key_cache, value_cache, slot_mapping, key, value)\n'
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
                '                (\n'
                '                    1\n'
                '                    if _trellis_kv_mod().is_cold_ram_enabled()\n'
                '                    else 2 * self.impl.cache_head_size\n'
                '                )\n'
                '                if self.impl.is_trellis\n'
                '                else (2 * self.impl.cache_head_size if self.impl.is_nvfp4 else None)\n'
                '            ),',
            ),
            # 4f. Register cold-RAM QSA layer & override bind_kv_cache for NUMA-local UVA pool
            (
                '        self.kv_sharing_target_layer_name = None\n'
                '        self.kv_cache = torch.tensor([])',
                '        self.kv_sharing_target_layer_name = None\n'
                '        self.kv_cache = torch.tensor([])\n'
                '        if self.kv_cache_dtype == "trellis" and _trellis_kv_mod().is_cold_ram_enabled():\n'
                '            _trellis_kv_mod().register_cold_ram_layer(self.layer_name)',
            ),
            (
                '    def get_attn_backend(self) -> type[AttentionBackend]:\n'
                '        return self.attn_backend',
                '    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:\n'
                '        try:\n'
                '            import os, sys\n'
                '            _d = os.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '            if _d and _d not in sys.path:\n'
                '                sys.path.insert(0, _d)\n'
                '            from exl3_vllm.exl3_ckpt_qwen4 import release_all_checkpoint_mmaps\n'
                '            release_all_checkpoint_mmaps()\n'
                '        except Exception:\n'
                '            pass\n'
                '        if (\n'
                '            self.impl.is_trellis\n'
                '            and kv_cache.numel() > 0\n'
                '            and _trellis_kv_mod().is_cold_ram_enabled()\n'
                '        ):\n'
                '            self.kv_cache = _trellis_kv_mod().bind_cold_ram_layer(\n'
                '                self.layer_name,\n'
                '                int(kv_cache.shape[0]),\n'
                '                int(kv_cache.shape[1]),\n'
                '                int(kv_cache.shape[2]),\n'
                '                kv_cache.device,\n'
                '            )\n'
                '            return\n'
                '        self.kv_cache = kv_cache\n'
                '\n'
                '    def get_attn_backend(self) -> type[AttentionBackend]:\n'
                '        return self.attn_backend',
            ),
        ],
        dry_run=dry_run,
    )

    # 5. vllm/models/qwen4_exp/nvidia/model.py — packed hybrid block size for cold-RAM trellis-kv
    results["models/qwen4_exp/nvidia/model.py"] = _patch_file(
        vllm_root / "models" / "qwen4_exp" / "nvidia" / "model.py",
        [
            (
                '            MambaSpec(\n'
                '                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),\n'
                '                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),\n'
                '                block_size=-1,\n'
                '                tp_replicated=True,\n'
                '            ),\n'
                '        )\n',
                '            MambaSpec(\n'
                '                shapes=cls.get_ple_mamba_state_shape_from_config(vllm_config),\n'
                '                dtypes=cls.get_ple_mamba_state_dtype_from_config(vllm_config),\n'
                '                block_size=-1,\n'
                '                tp_replicated=True,\n'
                '            ),\n'
                '        )\n'
                '\n'
                f'    @classmethod  {MARKER}\n'
                '    def get_packed_hybrid_block_size(\n'
                '        cls,\n'
                '        vllm_config: VllmConfig,\n'
                '        attn_page_size_1_token: int,\n'
                '        mamba_page_size: int,\n'
                '        alignment: int,\n'
                '    ) -> int | None:\n'
                '        import os\n'
                '        if (\n'
                '            vllm_config.cache_config.cache_dtype != "trellis"\n'
                '            or os.environ.get("VLLM_QWEN4_TRELLIS_CPU_RAM", "0") != "1"\n'
                '        ):\n'
                '            return None\n'
                '        states_per_block = int(os.environ.get("VLLM_QWEN4_TRELLIS_STATES_PER_BLOCK", "3"))\n'
                '        if states_per_block <= 0:\n'
                '            return None\n'
                '        tc = vllm_config.model_config.hf_text_config\n'
                '        layer_types = getattr(tc, "layer_types", None) or ()\n'
                '        n_qsa = sum(1 for t in layer_types if t != "linear_attention")\n'
                '        if n_qsa == 0:\n'
                '            interval = int(getattr(tc, "full_attention_interval", 4) or 4)\n'
                '            n_layers = int(getattr(tc, "num_hidden_layers", 40) or 40)\n'
                '            n_qsa = max(1, n_layers // interval)\n'
                '        if vllm_config.speculative_config is not None:\n'
                '            n_qsa += int(getattr(tc, "mtp_num_hidden_layers", 0) or 0)\n'
                '        n_qsa = max(1, n_qsa)\n'
                '        idx_elem = 1 if vllm_config.attention_config.indexer_kv_dtype == "fp8" else 2\n'
                '        idx_head_dim = int(getattr(tc, "indexer_head_dim", 128))\n'
                '        cr = int(getattr(tc, "indexer_compress_ratio", 4))\n'
                '        n_kv_heads = int(getattr(tc, "num_key_value_heads", 2))\n'
                '        row_bytes_per_tok = n_qsa * ((idx_head_dim * idx_elem) // cr + n_kv_heads)\n'
                '        align = max(128, int(alignment))\n'
                '        units = (\n'
                '            states_per_block * mamba_page_size + align * row_bytes_per_tok - 1\n'
                '        ) // (align * row_bytes_per_tok)\n'
                '        return align * max(1, units)\n',
            ),
            (
                '    @classmethod\n'
                '    def get_mamba_specs_from_config(\n'
                '        cls, vllm_config: VllmConfig\n'
                '    ) -> tuple[MambaSpec, ...]:\n'
                '        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)\n',
                '    @classmethod\n'
                '    def get_mamba_specs_from_config(\n'
                '        cls, vllm_config: VllmConfig\n'
                '    ) -> tuple[MambaSpec, ...]:\n'
                '        return Qwen4ExpForCausalLM.get_mamba_specs_from_config(vllm_config)\n'
                '\n'
                f'    @classmethod  {MARKER}\n'
                '    def get_packed_hybrid_block_size(\n'
                '        cls,\n'
                '        vllm_config: VllmConfig,\n'
                '        attn_page_size_1_token: int,\n'
                '        mamba_page_size: int,\n'
                '        alignment: int,\n'
                '    ) -> int | None:\n'
                '        return Qwen4ExpForCausalLM.get_packed_hybrid_block_size(\n'
                '            vllm_config, attn_page_size_1_token, mamba_page_size, alignment\n'
                '        )\n',
            ),
        ],
        dry_run=dry_run,
    )

    # 6. vllm/models/qwen4_exp/common/ngram_embedding.py — exact NUMA-local pinned mmap (and opt-in
    #    VLLM_MOET_HOST_2M_PTE=uvm|vmm 2 MiB GMMU PTEs) for BF16/NVFP4 PLE host-RAM tables.
    #    Avoids PyTorch CachingHostAllocator power-of-two rounding (38.15 GiB -> 64.00 GiB, saving 25.85 GiB!)
    results["models/qwen4_exp/common/ngram_embedding.py"] = _patch_file(
        vllm_root / "models" / "qwen4_exp" / "common" / "ngram_embedding.py",
        [
            (
                '    def process_weights_after_loading(self, layer: nn.Module) -> None:\n'
                '        """Bind disk-offloaded tables once every checkpoint shard is loaded."""\n'
                '        if isinstance(layer, Qwen4ExpPLEEmbedding):\n'
                '            layer.bind_file_shards()\n',
                f'    def process_weights_after_loading(self, layer: nn.Module) -> None:  {MARKER}\n'
                '        """Bind disk-offloaded tables and eagerly map 2 MiB host-PTE PLE tables after load."""\n'
                '        if isinstance(layer, Qwen4ExpPLEEmbedding):\n'
                '            layer.bind_file_shards()\n'
                '        if isinstance(layer, Qwen4ExpPLEPinnedHostEmbedding):\n'
                '            import os, sys\n'
                '            if os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower() in ("uvm", "vmm", "cpu_test"):\n'
                '                try:\n'
                '                    d = os.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '                    if d and d not in sys.path:\n'
                '                        sys.path.insert(0, d)\n'
                '                    import trellis_kv_qsa as _tkv\n'
                '                    _tkv.eager_map_host_2m_tensor(layer.weight, tag="PLE_HOST_2M")\n'
                '                    if hasattr(layer, "weight_scale") and isinstance(layer.weight_scale, torch.Tensor):\n'
                '                        _tkv.eager_map_host_2m_tensor(layer.weight_scale, tag="PLE_SCALE_HOST_2M")\n'
                '                except Exception as _exc:\n'
                '                    logger.warning("PLE_HOST_2M post-load eager_map failed (%s)", _exc)\n',
            ),
            (
                '        if layer.weight_scale.is_pinned():\n'
                '            self._uva_weight_scale = get_accelerator_view_from_cpu_tensor(\n'
                '                layer.weight_scale\n'
                '            )\n',
                f'        if layer.weight_scale.is_pinned():  {MARKER}\n'
                '            self._uva_weight_scale = get_accelerator_view_from_cpu_tensor(\n'
                '                layer.weight_scale\n'
                '            )\n'
                '        else:\n'
                '            import os, sys\n'
                '            if os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower() in ("uvm", "vmm", "cpu_test"):\n'
                '                try:\n'
                '                    d = os.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '                    if d and d not in sys.path:\n'
                '                        sys.path.insert(0, d)\n'
                '                    import trellis_kv_qsa as _tkv\n'
                '                    if _tkv.is_host_2m_backed(layer.weight_scale):\n'
                '                        self._uva_weight_scale = _tkv.get_uva_view_for_host_tensor(layer.weight_scale)\n'
                '                except Exception:\n'
                '                    pass\n',
            ),
            (
                '        self._uva_weight = get_accelerator_view_from_cpu_tensor(self.weight)\n',
                f'        self._uva_weight = None  {MARKER}\n'
                '        import os as _os_h2m, sys as _sys_h2m\n'
                '        if _os_h2m.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower() in ("uvm", "vmm", "cpu_test"):\n'
                '            try:\n'
                '                _d = _os_h2m.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '                if _d and _d not in _sys_h2m.path:\n'
                '                    _sys_h2m.path.insert(0, _d)\n'
                '                import trellis_kv_qsa as _tkv\n'
                '                if _tkv.is_host_2m_backed(self.weight):\n'
                '                    self._uva_weight = _tkv.get_uva_view_for_host_tensor(self.weight)\n'
                '            except Exception as _exc:\n'
                '                logger.warning("PLE_HOST_2M UVA view failed (%s); falling back", _exc)\n'
                '        if self._uva_weight is None:\n'
                '            self._uva_weight = get_accelerator_view_from_cpu_tensor(self.weight)\n',
            ),
            (
                '        return torch.empty(\n'
                '            num_embeddings,\n'
                '            embedding_dim,\n'
                '            dtype=dtype,\n'
                '            device="cpu",\n'
                '            pin_memory=True,\n'
                '        )\n',
                f'        import os, sys  {MARKER}\n'
                '        nbytes = num_embeddings * embedding_dim * dtype.itemsize\n'
                '        if os.environ.get("VLLM_QWEN4_PLE_EXACT_MMAP", "1") != "0" and nbytes >= (64 << 20):\n'
                '            try:\n'
                '                d = os.environ.get("VLLM_MOET_QWEN4_DIR", "/opt/vllm-moet/qwen4_sm120")\n'
                '                if d and d not in sys.path:\n'
                '                    sys.path.insert(0, d)\n'
                '                import trellis_kv_qsa as _tkv\n'
                '                return _tkv.allocate_pinned_numa_tensor(\n'
                '                    (num_embeddings, embedding_dim),\n'
                '                    dtype,\n'
                '                    tag="PLE_EXACT_MMAP",\n'
                '                    allow_host_2m=True,\n'
                '                )\n'
                '            except Exception as _exc:\n'
                '                logger.warning(\n'
                '                    "PLE_EXACT_MMAP failed (%s); falling back to torch.empty(pin_memory=True)",\n'
                '                    _exc,\n'
                '                )\n'
                '        return torch.empty(\n'
                '            num_embeddings,\n'
                '            embedding_dim,\n'
                '            dtype=dtype,\n'
                '            device="cpu",\n'
                '            pin_memory=True,\n'
                '        )\n',
            ),
        ],
        dry_run=dry_run,
    )

    # 7. vllm/model_executor/warmup/qwen4_exp_qsa_warmup.py — skip BF16/FP8 Triton QSA warmup for trellis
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
