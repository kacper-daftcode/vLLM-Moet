#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, `--check`-verified patcher wiring NemoChonk-Nano 1x5090 EXL3 trunk/Vision/lm_head
+ UVA CPU embed_tokens (+ optional MoET Hybrid GPU+CPU MXFP4) into vLLM MistralLarge5."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "# [vllm-moet] nemochonk nano-1gpu"


def _patch_one(path: Path, replacements: list[tuple[str, str]], check: bool) -> str:
    src = path.read_text(encoding="utf-8")
    if MARKER in src:
        return "already_patched"
    if check:
        raise RuntimeError(f"CHECK FAIL: {path} missing {MARKER}")
    out = src
    for old, new in replacements:
        c = out.count(old)
        if c != 1:
            raise RuntimeError(f"{path}: anchor matched {c} times (expected 1):\n{old[:240]!r}")
        out = out.replace(old, new, 1)
    path.write_text(out, encoding="utf-8")
    return "patched"


def patch_all(vllm_root: Path, check: bool = False) -> dict[str, str]:
    ml5 = vllm_root / "models" / "mistral" / "mistral_large5" / "nvidia"
    res: dict[str, str] = {}

    # 1. mxfp4_routed_experts.py: dispatch EXL3 7/6-bpw dense/Vision/lm_head when VLLM_MOET_NANO_EXL3_CKPT is set
    res["mxfp4_routed_experts.py"] = _patch_one(
        ml5 / "mxfp4_routed_experts.py",
        [
            (
                "    def get_quant_method(\n"
                "        self, layer: torch.nn.Module, prefix: str\n"
                "    ) -> QuantizeMethodBase | None:\n"
                "        if isinstance(layer, LinearBase | ParallelLMHead):\n"
                "            return UnquantizedLinearMethod()\n"
                "        return super().get_quant_method(layer, prefix)\n",
                "    def get_quant_method(\n"
                "        self, layer: torch.nn.Module, prefix: str\n"
                "    ) -> QuantizeMethodBase | None:\n"
                f"        import os as _os, sys as _sys  {MARKER}\n"
                "        if isinstance(layer, LinearBase | ParallelLMHead):\n"
                "            if _os.environ.get('VLLM_MOET_NANO_EXL3_CKPT', '').strip():\n"
                "                _d = _os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "                if _d not in _sys.path:\n"
                "                    _sys.path.insert(0, _d)\n"
                "                from nano_1gpu.exl3_nano_linear import (\n"
                "                    build_exl3_nano_linear_method,\n"
                "                    get_nano_exl3_ckpt,\n"
                "                    resolve_nano_exl3_shards,\n"
                "                )\n"
                "                _ckpt = get_nano_exl3_ckpt()\n"
                "                if _ckpt is not None:\n"
                "                    _shards = resolve_nano_exl3_shards(prefix, _ckpt)\n"
                "                    if _shards is not None:\n"
                "                        return build_exl3_nano_linear_method(_ckpt, prefix, _shards)\n"
                "            return UnquantizedLinearMethod()\n"
                "        if isinstance(layer, RoutedExperts) and _os.environ.get('VLLM_MOET_NANO_HYBRID', '0') == '1':\n"
                "            _d = _os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "            if _d not in _sys.path:\n"
                "                _sys.path.insert(0, _d)\n"
                "            from nano_1gpu.nano_hybrid_moe import build_nano_hybrid_moe_method\n"
                "            return build_nano_hybrid_moe_method(moe=layer.moe_config, prefix=prefix)\n"
                "        return super().get_quant_method(layer, prefix)\n",
            ),
        ],
        check=check,
    )

    # 2. model.py: (a) UVA CPU embed_tokens, (b) EXL3 lm_head head_dtype=None, (c) Pixtral Vision EXL3 quant_config
    res["model.py"] = _patch_one(
        ml5 / "model.py",
        [
            (
                "            if isinstance(module.quant_method, UnquantizedLinearMethod):\n"
                "                bf16_linears.update(expanded)\n",
                f"            if isinstance(module.quant_method, UnquantizedLinearMethod) or getattr(module.quant_method, 'ckpt', None) is not None:  {MARKER}\n"
                "                bf16_linears.update(expanded)\n",
            ),
            (
                "        elif isinstance(module, RoutedExperts) and isinstance(\n"
                "            getattr(module, \"quant_method\", None),\n"
                "            ML5_MXFP4_MOE_METHODS,\n"
                "        ):\n",
                "        elif isinstance(module, RoutedExperts) and (\n"
                "            isinstance(getattr(module, \"quant_method\", None), ML5_MXFP4_MOE_METHODS)\n"
                f"            or getattr(getattr(module, \"quant_method\", None), \"is_nano_hybrid_mxfp4\", False)\n"
                "        ):\n",
            ),
            (
                "        if get_pp_group().is_first_rank:\n"
                "            self.embed_tokens = VocabParallelEmbedding(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                "                prefix=maybe_prefix(prefix, \"embed_tokens\"),\n"
                "            )\n",
                "        if get_pp_group().is_first_rank:\n"
                f"            import os as _os, sys as _sys  {MARKER}\n"
                "            _emb_qm = None\n"
                "            if _os.environ.get('VLLM_MOET_NANO_CPU_EMBED', '0') == '1':\n"
                "                _d = _os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "                if _d not in _sys.path:\n"
                "                    _sys.path.insert(0, _d)\n"
                "                from nano_1gpu.exl3_nano_linear import build_cpu_uva_embedding_method\n"
                "                _emb_qm = build_cpu_uva_embedding_method()\n"
                "            self.embed_tokens = VocabParallelEmbedding(\n"
                "                config.vocab_size,\n"
                "                config.hidden_size,\n"
                "                prefix=maybe_prefix(prefix, \"embed_tokens\"),\n"
                "                quant_method=_emb_qm,\n"
                "            )\n",
            ),
            (
                "            self.logits_processor = LogitsProcessor(\n"
                "                config.vocab_size,\n"
                "                soft_cap=getattr(config, \"softmax_tanh_gating\", None),\n"
                "            )\n",
                "            self.logits_processor = LogitsProcessor(\n"
                "                config.vocab_size,\n"
                "                soft_cap=getattr(config, \"softmax_tanh_gating\", None),\n"
                "            )\n"
                f"            if not isinstance(self.lm_head.quant_method, (UnquantizedLinearMethod,)) and getattr(self.lm_head.quant_method, 'ckpt', None) is not None:  {MARKER}\n"
                "                self.logits_processor.head_dtype = None\n",
            ),
            (
                "        if isinstance(self.self_attn, MistralGDPAttention):\n"
                "            assert normed is not None\n",
                f"        _nano_hyb_lid = -1  {MARKER}\n"
                "        _nano_hyb_rt = None\n"
                "        if (\n"
                "            overlap is None\n"
                "            and gather is None\n"
                "            and isinstance(self.mlp, MistralLatentMoE)\n"
                "            and num_tokens <= 32\n"
                "            and getattr(getattr(self.mlp.experts, 'routed_experts', None), '_nano_hybrid_layer_id', -1) >= 0\n"
                "        ):\n"
                "            import os as _nh_os, sys as _nh_sys\n"
                "            _nh_d = _nh_os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "            if _nh_d not in _nh_sys.path:\n"
                "                _nh_sys.path.insert(0, _nh_d)\n"
                "            from nano_1gpu.nano_hybrid_moe import get_nano_hybrid_runtime\n"
                "            from vllm.models.mistral.mistral_large5.nvidia.moe import sigmoid_bias_routing\n"
                "            _nano_hyb_lid = int(self.mlp.experts.routed_experts._nano_hybrid_layer_id)\n"
                "            _nano_hyb_rt = get_nano_hybrid_runtime(residual_streams.device)\n"
                "            _nh_sc, _ = block_input[1]\n"
                "            _nh_ri, _nh_rl = self.mlp.routed_prologue(_nh_sc, None)\n"
                "            _nh_tw, _nh_ti = sigmoid_bias_routing(\n"
                "                _nh_ri, _nh_rl, 10, True,\n"
                "                router_biases=self.mlp.router_biases,\n"
                "                routed_scale=float(getattr(self.mlp.experts.routed_experts.moe_config, 'routed_scaling_factor', 3.16)),\n"
                "                bias_space='score',\n"
                "            )\n"
                "            _nano_hyb_rt.early_publish(_nano_hyb_lid, _nh_ri, _nh_ti, _nh_tw)\n"
                "        if isinstance(self.self_attn, MistralGDPAttention):\n"
                "            assert normed is not None\n",
            ),
            (
                "                    routed_output, shared_output = self.mlp(\n"
                "                        ffn_input,\n"
                "                        shortcut,\n"
                "                        down_proj_input,\n"
                "                        scatter=scatter,\n"
                "                        gather_routed=gather if use_local_moe else None,\n"
                "                    )\n",
                f"                    if _nano_hyb_lid >= 0 and _nano_hyb_rt is not None:  {MARKER}\n"
                "                        shared_output = self.mlp.shared_experts(ffn_input)\n"
                "                        _nh_raw = _nano_hyb_rt.finish_shortcut_moe(_nano_hyb_lid, clamp_scale=float(self.mlp.shared_experts.clamp_scale))\n"
                "                        routed_output = self.mlp.routed_epilogue(_nh_raw, reduced=True)\n"
                "                    else:\n"
                "                        routed_output, shared_output = self.mlp(\n"
                "                            ffn_input,\n"
                "                            shortcut,\n"
                "                            down_proj_input,\n"
                "                            scatter=scatter,\n"
                "                            gather_routed=gather if use_local_moe else None,\n"
                "                        )\n",
            ),
            (
                "                vllm_config.model_config.hf_text_config.rms_norm_eps\n"
                "            )\n"
                "        self._sync_moe_metadata_from_language_model()\n",
                "                vllm_config.model_config.hf_text_config.rms_norm_eps\n"
                "            )\n"
                "        self._sync_moe_metadata_from_language_model()\n"
                f"        import os as _os  {MARKER}\n"
                "        if _os.environ.get('VLLM_MOET_NANO_EXL3_CKPT', '').strip() and vllm_config.quant_config is not None and getattr(self, 'vision_encoder', None) is not None:\n"
                "            from vllm.model_executor.models.pixtral import VisionTransformer\n"
                "            from vllm.model_executor.layers.linear import ReplicatedLinear\n"
                "            _qc = vllm_config.quant_config\n"
                "            with self._mark_tower_model(vllm_config, 'image'):\n"
                "                self.vision_encoder = VisionTransformer(self.vision_args, quant_config=_qc, prefix=maybe_prefix(prefix, 'vision_encoder'))\n"
                "                if getattr(self, 'patch_merger', None) is not None:\n"
                "                    _in_d = self.vision_args.hidden_size * (self.vision_args.spatial_merge_size ** 2)\n"
                "                    self.patch_merger.merging_layer = ReplicatedLinear(_in_d, self.vision_args.hidden_size, bias=False, quant_config=_qc, return_bias=False, prefix='patch_merger.merging_layer')\n"
                "                if getattr(self, 'vision_language_adapter', None) is not None:\n"
                "                    _tdim = self.config.text_config.hidden_size\n"
                "                    self.vision_language_adapter.w_in = ReplicatedLinear(self.vision_args.hidden_size, _tdim, bias=self.vision_args.adapter_bias, quant_config=_qc, return_bias=False, prefix='vision_language_adapter.w_in')\n"
                "                    self.vision_language_adapter.w_out = ReplicatedLinear(_tdim, _tdim, bias=self.vision_args.adapter_bias, quant_config=_qc, return_bias=False, prefix='vision_language_adapter.w_out')\n",
            ),
        ],
        check=check,
    )

    # 3. v1/worker/gpu/model_runner.py: before_step / after_step hooks for zero-recapture DMA promotions
    res["v1/worker/gpu/model_runner.py"] = _patch_one(
        vllm_root / "v1" / "worker" / "gpu" / "model_runner.py",
        [
            (
                "        # Run model.\n"
                "        if batch_desc.cg_mode == CUDAGraphMode.FULL:\n",
                f"        import os as _nh_os  {MARKER}\n"
                "        if _nh_os.environ.get('VLLM_MOET_NANO_HYBRID', '0') == '1':\n"
                "            import sys as _nh_sys\n"
                "            _nh_d = _nh_os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "            if _nh_d not in _nh_sys.path: _nh_sys.path.insert(0, _nh_d)\n"
                "            from nano_1gpu.nano_hybrid_moe import get_nano_hybrid_runtime\n"
                "            get_nano_hybrid_runtime().before_step()\n"
                "        # Run model.\n"
                "        if batch_desc.cg_mode == CUDAGraphMode.FULL:\n",
            ),
            (
                "        if self.speculator is not None and self.kv_connector.requires_step_completion:\n"
                "            # The output copy was enqueued before the drafter's KV writes.\n"
                "            async_output.wait_for_stream(self.main_stream)\n"
                "\n"
                "        return self.kv_connector.add_kv_checksums(async_output)\n",
                "        if self.speculator is not None and self.kv_connector.requires_step_completion:\n"
                "            # The output copy was enqueued before the drafter's KV writes.\n"
                "            async_output.wait_for_stream(self.main_stream)\n"
                "\n"
                f"        import os as _nh_os  {MARKER}\n"
                "        if _nh_os.environ.get('VLLM_MOET_NANO_HYBRID', '0') == '1':\n"
                "            import sys as _nh_sys\n"
                "            _nh_d = _nh_os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "            if _nh_d not in _nh_sys.path: _nh_sys.path.insert(0, _nh_d)\n"
                "            from nano_1gpu.nano_hybrid_moe import get_nano_hybrid_runtime\n"
                "            get_nano_hybrid_runtime().after_step()\n"
                "        return self.kv_connector.add_kv_checksums(async_output)\n",
            ),
        ],
        check=check,
    )

    # 4. sparse_mqa.py: opt-in 4-bit L=12 trellis-kv (264 B/tok VRAM or NUMA-local Cold-RAM UVA -> 512K-1M!)
    res["sparse_mqa.py"] = _patch_one(
        vllm_root / "models" / "mistral" / "mistral_large5" / "nvidia" / "sparse_mqa.py",
        [
            (
                "def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:\n"
                '    """Rows of the bf16 prefill workspace, sized as sparse MLA\'s."""\n'
                "    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor\n"
                "    assert factor is not None\n"
                "    return vllm_config.model_config.max_model_len * factor\n",
                f"def _prefill_workspace_rows(vllm_config: VllmConfig) -> int:  {MARKER}\n"
                '    """Rows of the bf16 prefill workspace, sized as sparse MLA\'s (capped under trellis-kv)."""\n'
                "    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor\n"
                "    assert factor is not None\n"
                "    rows = vllm_config.model_config.max_model_len * factor\n"
                "    import os as _tkv_os\n"
                "    if _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_KV', '0') == '1' or _tkv_os.environ.get('VLLM_MOET_NANO_HYBRID', '0') == '1' or _tkv_os.environ.get('VLLM_MOET_NANO_EXL3_CKPT', '').strip():\n"
                "        cap = int(_tkv_os.environ.get('VLLM_MOET_NANO_PREFILL_WS_ROWS', '65536'))\n"
                "        return min(rows, cap)\n"
                "    return rows\n",
            ),
            (
                "    @classmethod\n"
                "    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:\n"
                "        if spec.dtype == torch.uint8:  # fp8_ds_mla: FP8 K and V, and 4 scales\n"
                "            spec = replace(spec, state_content_bytes=FP8_ROW_BYTES)\n",
                f"    @classmethod  {MARKER}\n"
                "    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:\n"
                "        if spec.dtype == torch.uint8:  # fp8_ds_mla or trellis-kv (264 B / 4 B cold-RAM UVA)\n"
                "            import os as _tkv_os\n"
                "            if _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_KV', '0') == '1':\n"
                "                _scb = 4 if _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_CPU_RAM', '0') == '1' else 264\n"
                "                spec = replace(spec, state_content_bytes=_scb)\n"
                "            else:\n"
                "                spec = replace(spec, state_content_bytes=FP8_ROW_BYTES)\n",
            ),
            (
                "            num_short = num_fp8_prefills(\n"
                "                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),\n"
                "                seq_lens_cpu[prefills].numpy(),\n"
                "                self.rows_per_prefill_query,\n"
                "            )\n"
                "            num_decodes += num_short\n"
                "            num_prefills -= num_short\n",
                f"            _pf_seq_np = seq_lens_cpu[prefills].numpy()  {MARKER}\n"
                "            num_short = num_fp8_prefills(\n"
                "                np.diff(query_start_loc[num_decodes : prefills.stop + 1]),\n"
                "                _pf_seq_np,\n"
                "                self.rows_per_prefill_query,\n"
                "            )\n"
                "            _over = np.nonzero(_pf_seq_np > self.workspace_rows)[0]\n"
                "            if _over.size > 0:\n"
                "                num_short = max(num_short, int(_over[-1]) + 1)\n"
                "            num_decodes += num_short\n"
                "            num_prefills -= num_short\n",
            ),
            (
                "        self.fp8_kv_cache_scale_floor = 0.0\n"
                "        if self.is_fp8:\n"
                "            if sm100_kernels is not None:\n"
                "                self.kernel = sm100_kernels[1]\n"
                "                self.dequantize_rows = sm100_kernels[2]\n"
                "            else:\n"
                "                self.kernel = triton_sparse_mqa_fp8_fwd\n"
                "                self.dequantize_rows = triton_sparse_mqa_fp8_gather_bf16\n",
                f"        self.fp8_kv_cache_scale_floor = 0.0  {MARKER}\n"
                "        self.is_trellis = False\n"
                "        if self.is_fp8:\n"
                "            import os as _tkv_os, sys as _tkv_sys\n"
                "            if _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_KV', '0') == '1':\n"
                "                _tkv_d = _tkv_os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "                if _tkv_d not in _tkv_sys.path: _tkv_sys.path.insert(0, _tkv_d)\n"
                "                from nano_1gpu.trellis_kv_smqa import smqa_trellis_fwd, smqa_trellis_gather_bf16, warmup_trellis_smqa\n"
                "                self.is_trellis = True\n"
                "                self.kernel = smqa_trellis_fwd\n"
                "                self.dequantize_rows = smqa_trellis_gather_bf16\n"
                "                warmup_trellis_smqa(num_heads)\n"
                "                logger.info_once('SPARSE_MQA: 4-bit L=12 trellis-kv ACTIVE (264 B/tok, cold_ram=%s)', _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_CPU_RAM', '0'))\n"
                "            elif sm100_kernels is not None:\n"
                "                self.kernel = sm100_kernels[1]\n"
                "                self.dequantize_rows = sm100_kernels[2]\n"
                "            else:\n"
                "                self.kernel = triton_sparse_mqa_fp8_fwd\n"
                "                self.dequantize_rows = triton_sparse_mqa_fp8_gather_bf16\n",
            ),
            (
                "        if self.is_fp8:\n"
                "            write_fp8_rows(\n"
                "                key,\n"
                "                value,\n"
                "                kv_cache[:, 0],\n"
                "                slot_mapping,\n"
                "                scale_floor=self.fp8_kv_cache_scale_floor,\n"
                "            )\n"
                "            return\n",
                f"        if self.is_fp8:  {MARKER}\n"
                "            if getattr(self, 'is_trellis', False):\n"
                "                from nano_1gpu.trellis_kv_smqa import write_trellis_rows\n"
                "                write_trellis_rows(key, value, kv_cache[:, 0], slot_mapping)\n"
                "                return\n"
                "            write_fp8_rows(\n"
                "                key,\n"
                "                value,\n"
                "                kv_cache[:, 0],\n"
                "                slot_mapping,\n"
                "                scale_floor=self.fp8_kv_cache_scale_floor,\n"
                "            )\n"
                "            return\n",
            ),
            (
                "        self.attn.register_buffer(\n"
                '            "topk_indices_buffer", topk_indices_buffer, persistent=False\n'
                "        )\n",
                "        self.attn.register_buffer(\n"
                '            "topk_indices_buffer", topk_indices_buffer, persistent=False\n'
                "        )\n"
                f"        import os as _tkv_os, sys as _tkv_sys  {MARKER}\n"
                "        if _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_KV', '0') == '1' and _tkv_os.environ.get('VLLM_MOET_NANO_TRELLIS_CPU_RAM', '0') == '1':\n"
                "            _tkv_d = _tkv_os.environ.get('VLLM_MOET_NANO_1GPU_DIR', '/opt/vllm-moet/nemochonk_sm120')\n"
                "            if _tkv_d not in _tkv_sys.path: _tkv_sys.path.insert(0, _tkv_d)\n"
                "            from nano_1gpu.trellis_kv_smqa import register_cold_ram_layer, bind_cold_ram_layer\n"
                "            _attn_ref = self.attn\n"
                "            register_cold_ram_layer(_attn_ref.layer_name)\n"
                "            def _bind_cold(kv_cache, _a=_attn_ref):\n"
                "                if kv_cache.numel() > 0:\n"
                "                    _a.kv_cache = bind_cold_ram_layer(_a.layer_name, int(kv_cache.shape[0]), int(kv_cache.shape[1]), int(kv_cache.shape[2]), kv_cache.device)\n"
                "                else:\n"
                "                    _a.kv_cache = kv_cache\n"
                "            self.attn.bind_kv_cache = _bind_cold\n",
            ),
        ],
        check=check,
    )

    # 5. indexer.py: reclaim 15x max_model_len (~1-2 GiB!) of unused DeepSeek-MLA-sized prefill workspace
    res["indexer.py"] = _patch_one(
        vllm_root / "models" / "mistral" / "mistral_large5" / "nvidia" / "indexer.py",
        [
            (
                '    if getattr(hf_text_config, "kv_lora_rank", None) is None:\n'
                "        return max_model_len * (576 * 2 // 132) * factor\n",
                f'    if getattr(hf_text_config, "kv_lora_rank", None) is None:  {MARKER}\n'
                "        import os as _idx_os\n"
                "        if _idx_os.environ.get('VLLM_MOET_NANO_TRELLIS_KV', '0') == '1' or _idx_os.environ.get('VLLM_MOET_NANO_HYBRID', '0') == '1' or _idx_os.environ.get('VLLM_MOET_NANO_EXL3_CKPT', '').strip():\n"
                "            _m = int(_idx_os.environ.get('VLLM_MOET_NANO_INDEXER_WS_MULT', '1'))\n"
                "            return max_model_len * max(1, _m)\n"
                "        return max_model_len * (576 * 2 // 132) * factor\n",
            ),
        ],
        check=check,
    )

    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    res = patch_all(args.root, check=args.check)
    for k, v in res.items():
        print(f"patch_nano_1gpu: {k} -> {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
