#!/usr/bin/env python3
"""Idempotent patcher enabling 400-byte Trellis-4 (L=12, lloyd_kv12a) KV cache for the DSpark drafter on SM120.

Gated by VLLM_MOET_K31_DRAFT_TRELLIS_KV=1 (defaults to VLLM_MOET_K31_TRELLIS_KV).
Patches:
  1. vllm/models/kimi_k3/common/dsa_cache.py       (dense_mla_draft_bytes_per_token -> 400B/tok/layer)
  2. vllm/models/kimi_k3/nvidia/dspark_mla.py      (K3DSparkAttention 400B uint8 spec + Trellis-4 context KV encode)
  3. vllm/models/kimi_k3/nvidia/mla.py             (pre-rotate W_UK_T/W_UV + uint8 cache view + Trellis-4 decode insert)
  4. vllm/v1/attention/backends/mla/triton_mla.py  (dense split-KV Trellis-4 MLA decode + pre-allocated scratch)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MARK = "[vllm-moet] k31 draft trellis-4 kv"

IMPORT_T4 = (
    f"# {MARK}\n"
    "try:\n"
    "    import k31_trellis_kv_sm120 as _k31_t4\n"
    "except ImportError:\n"
    "    _k31_t4 = None\n"
)


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str, *, marker: str = MARK) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        if old not in new_text:
            raise RuntimeError(f"Anchor not found in {path} ({label}):\n{old[:240]!r}")
        new_text = new_text.replace(old, new, 1)
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def build_trellis_ext(install_dir: Path, trellis_kv_dir: Path, kv_trellis_dir: Path) -> None:
    sys.path.insert(0, str(kv_trellis_dir))
    import k31_kv_t4 as T4

    R = T4.trellis_kv(str(trellis_kv_dir))
    cb = R.load_codebook(T4.CODEBOOK, T4.L_BITS)
    table, shift = T4.e4m3_table(cb)
    cbq = T4.table_codebook(cb)
    np.save(str(install_dir / "lloyd_kv12a_q.npy"), cbq.astype(np.float32))

    build_dir = install_dir / "ext" / "k31_trellis_kv_sm120"
    build_dir.mkdir(parents=True, exist_ok=True)
    T4.emit_header(str(build_dir / "k31_t4_table.h"), table, shift, T4.CODEBOOK)

    from torch.utils.cpp_extension import load
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    print("[build] rebuilding k31_trellis_kv_sm120 (sm_120, target + draft dense MLA)...", flush=True)
    load(
        name="k31_trellis_kv_sm120",
        sources=[str(install_dir / "k31_trellis_kv_sm120.cu")],
        extra_include_paths=[str(build_dir), str(kv_trellis_dir)],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )
    print(f"[ok  ] precompiled k31_trellis_kv_sm120 -> {build_dir}/k31_trellis_kv_sm120.so")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--install-dir", type=Path, default=Path("/opt/vllm-moet/k31_fast_sm120"))
    ap.add_argument("--trellis-kv-dir", type=Path, default=Path("/opt/trellis-kv"))
    ap.add_argument("--kv-trellis-dir", type=Path, default=Path("/opt/vllm-moet/src/tools/k31_sm120/kv_trellis"))
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    vllm_root = site / "vllm"

    # 1. Install updated k31_trellis_kv_sm120 sources & rebuild .so
    args.install_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("k31_trellis_kv_sm120.cu", "k31_trellis_kv_sm120.py"):
        shutil.copy2(HERE / fn, args.install_dir / fn)
    if not args.no_build:
        build_trellis_ext(args.install_dir, args.trellis_kv_dir, args.kv_trellis_dir)

    # 2. Patch dsa_cache.py: account for 400B draft MLA rows in packed_dsa_block_size
    patch_file(
        vllm_root / "models/kimi_k3/common/dsa_cache.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "    kv_lora_rank = getattr(draft_config, \"kv_lora_rank\", None)\n"
                "    if kv_lora_rank is None:\n"
                "        return 0\n",
                "    kv_lora_rank = getattr(draft_config, \"kv_lora_rank\", None)\n"
                "    if kv_lora_rank is None:\n"
                "        return 0\n"
                f"    # {MARK}\n"
                "    if (\n"
                "        _k31_t4 is not None\n"
                "        and _k31_t4.DRAFT_TRELLIS_KV\n"
                "        and kv_lora_rank == 512\n"
                "        and getattr(draft_config, 'qk_rope_head_dim', 0) == 64\n"
                "    ):\n"
                "        return draft_config.num_hidden_layers * _k31_t4.ROW_BYTES\n",
            ),
        ],
        "kimi_k3/common/dsa_cache.py",
    )

    # 3. Patch dspark_mla.py: 400B uint8 KV spec + Trellis-4 encode in _precompute_fused_context_kv
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/dspark_mla.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "class K3DSparkAttention(MultiHeadLatentAttention):\n"
                "    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:\n"
                "        # DFlash derives the slots of every draft KV write from the block table.\n"
                "        layer_config = super().get_kv_cache_config(vllm_config)\n"
                "        return replace(\n"
                "            layer_config, spec=SelfAddressedMLASpec.from_spec(layer_config.spec)\n"
                "        )\n",
                "class K3DSparkAttention(MultiHeadLatentAttention):\n"
                "    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:\n"
                "        # DFlash derives the slots of every draft KV write from the block table.\n"
                "        layer_config = super().get_kv_cache_config(vllm_config)\n"
                "        spec = SelfAddressedMLASpec.from_spec(layer_config.spec)\n"
                f"        # {MARK}\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and _k31_t4.DRAFT_TRELLIS_KV\n"
                "            and self.kv_lora_rank == 512\n"
                "            and self.qk_rope_head_dim == 64\n"
                "        ):\n"
                "            spec = replace(spec, dtype=torch.uint8, state_content_bytes=_k31_t4.ROW_BYTES)\n"
                "        return replace(layer_config, spec=spec)\n",
            ),
            (
                "        cache_layers = [layer.self_attn for layer in self.layers]\n"
                "        cache_dtype = cache_layers[0].kv_cache_dtype\n",
                "        cache_layers = [layer.self_attn for layer in self.layers]\n"
                f"        # {MARK}: Trellis-4 400B draft context KV encode\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and _k31_t4.DRAFT_TRELLIS_KV\n"
                "            and cache_layers[0].kv_cache.numel() > 0\n"
                "            and cache_layers[0].kv_cache.shape[-1] == _k31_t4.ROW_BYTES\n"
                "        ):\n"
                "            for layer_idx, attn in enumerate(cache_layers):\n"
                "                sm = (\n"
                "                    context_slot_mapping[layer_idx]\n"
                "                    if isinstance(context_slot_mapping, (list, tuple))\n"
                "                    else context_slot_mapping\n"
                "                )\n"
                "                if sm is None:\n"
                "                    continue\n"
                "                _k31_t4.trellis_encode_insert(\n"
                "                    all_kv_c_normed[layer_idx], all_k_pe[layer_idx], attn.kv_cache, sm\n"
                "                )\n"
                "            return\n"
                "        cache_dtype = cache_layers[0].kv_cache_dtype\n",
            ),
        ],
        "kimi_k3/nvidia/dspark_mla.py",
    )

    # 4. Patch mla.py: pre-rotate W_UK_T/W_UV + uint8 cache view + Trellis-4 decode/prefill cache ops
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/mla.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "            # (L, N, V) -> (N, L, V)\n"
                '            replace_parameter(self, "W_UV", W_UV.transpose(0, 1))\n'
                "            # (L, N, P) -> (N, P, L)\n"
                '            replace_parameter(self, "W_UK_T", W_UK.permute(1, 2, 0))\n',
                "            # (L, N, V) -> (N, L, V)\n"
                "            _w_uv = W_UV.transpose(0, 1)\n"
                "            # (L, N, P) -> (N, P, L)\n"
                "            _w_uk_t = W_UK.permute(1, 2, 0)\n"
                f"            # {MARK}: pre-rotate absorbed decode weights by diag(H_256, H_256)\n"
                "            if (\n"
                "                _k31_t4 is not None\n"
                "                and _k31_t4.DRAFT_TRELLIS_KV\n"
                "                and type(self.impl).__name__ == 'TritonMLAImpl'\n"
                "                and self.kv_lora_rank == 512\n"
                "                and self.qk_rope_head_dim == 64\n"
                "            ):\n"
                "                _w_uk_t, _w_uv = _k31_t4.prerotate_absorbed_weights(_w_uk_t, _w_uv)\n"
                '            replace_parameter(self, "W_UV", _w_uv)\n'
                '            replace_parameter(self, "W_UK_T", _w_uk_t)\n',
            ),
            (
                "        cache = self.kv_cache\n"
                "        if (\n"
                "            is_quantized_kv_cache(self.kv_cache_dtype)\n"
                '            and self.kv_cache_dtype != "fp8_ds_mla"\n'
                "        ):\n"
                "            return cache.view(current_platform.fp8_dtype())\n"
                "        return cache\n",
                "        cache = self.kv_cache\n"
                f"        # {MARK}\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and cache.numel() > 0\n"
                "            and cache.shape[-1] == _k31_t4.ROW_BYTES\n"
                "            and cache.dtype == torch.uint8\n"
                "        ):\n"
                "            return cache\n"
                "        if (\n"
                "            is_quantized_kv_cache(self.kv_cache_dtype)\n"
                '            and self.kv_cache_dtype != "fp8_ds_mla"\n'
                "        ):\n"
                "            return cache.view(current_platform.fp8_dtype())\n"
                "        return cache\n",
            ),
            (
                '        """Fused decode query-concat + latent cache insert, dispatched by cache\n'
                '        dtype (same policy as prefill: fp8 cache -> fp8 query)."""\n'
                '        if self.kv_cache_dtype == "fp8_ds_mla":\n',
                '        """Fused decode query-concat + latent cache insert, dispatched by cache\n'
                '        dtype (same policy as prefill: fp8 cache -> fp8 query)."""\n'
                f"        # {MARK}: Trellis-4 400B decode concat + RoPE + cache insert\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and _k31_t4.DRAFT_TRELLIS_KV\n"
                "            and self.kv_cache.numel() > 0\n"
                "            and self.kv_cache.shape[-1] == _k31_t4.ROW_BYTES\n"
                "        ):\n"
                "            return _k31_t4.trellis_decode_q_concat_insert(\n"
                "                ql_nope, q_pe, kv_c_normed, k_pe, self.kv_cache, slot_mapping, positions, cos_sin_cache\n"
                "            )\n"
                '        if self.kv_cache_dtype == "fp8_ds_mla":\n',
            ),
            (
                '        if self.kv_cache_dtype == "fp8_ds_mla":\n'
                "            ops.cp_gather_and_upconvert_fp8_kv_cache(\n",
                f"        # {MARK}\n"
                "        if _k31_t4 is not None and kv_cache.numel() > 0 and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:\n"
                "            _k31_t4.trellis_gather_upconvert_bf16(\n"
                "                src_cache=kv_cache,\n"
                "                dst=workspace[:toks],\n"
                "                block_table=block_table,\n"
                "                workspace_starts=chunk.cu_seq_lens,\n"
                "                batch_size=chunk.num_requests,\n"
                "                seq_starts=chunk.starts,\n"
                "            )\n"
                '        elif self.kv_cache_dtype == "fp8_ds_mla":\n'
                "            ops.cp_gather_and_upconvert_fp8_kv_cache(\n",
            ),
        ],
        "kimi_k3/nvidia/mla.py",
    )

    # 5. Patch triton_mla.py: skip Triton FP8 warmup & dispatch 400B Trellis-4 cache to SM120 CUDA kernel
    patch_file(
        vllm_root / "v1/attention/backends/mla/triton_mla.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "    def register_decode_warmup(\n"
                "        self, kv_cache: torch.Tensor, kv_cache_dtype: str\n"
                "    ) -> None:\n",
                "    def register_decode_warmup(\n"
                "        self, kv_cache: torch.Tensor, kv_cache_dtype: str\n"
                "    ) -> None:\n"
                f"        # {MARK}\n"
                "        if _k31_t4 is not None and kv_cache.numel() > 0 and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:\n"
                "            _k31_t4._state(kv_cache.device).mla_decode_scratch(\n"
                "                max(8, self._vllm_config.scheduler_config.max_num_seqs * 8),\n"
                "                self.num_heads * self.dcp_world_size,\n"
                "                376,\n"
                "            )\n"
                "            return\n",
            ),
            (
                "        # For batch invariance, use only 1 split to ensure deterministic reduction\n"
                "        if envs.VLLM_BATCH_INVARIANT:\n"
                "            num_kv_splits = 1\n"
                "        else:\n"
                "            max_kv_len = attn_metadata.max_seq_len\n"
                "            if self.decode_sliding_window is not None:\n"
                "                max_kv_len = min(max_kv_len, self.decode_sliding_window)\n"
                "            num_kv_splits = _compute_num_kv_splits(max_kv_len, self._sm_count)\n",
                "        # For batch invariance, use only 1 split to ensure deterministic reduction\n"
                "        if envs.VLLM_BATCH_INVARIANT:\n"
                "            num_kv_splits = 1\n"
                "        else:\n"
                "            max_kv_len = attn_metadata.max_seq_len\n"
                "            if self.decode_sliding_window is not None:\n"
                "                max_kv_len = min(max_kv_len, self.decode_sliding_window)\n"
                "            num_kv_splits = _compute_num_kv_splits(max_kv_len, self._sm_count)\n"
                f"        # {MARK}: SM120 Tensor-Core dense split-KV Trellis-4 MLA decode\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and _k31_t4.DRAFT_TRELLIS_KV\n"
                "            and kv_c_and_k_pe_cache.shape[-1] == _k31_t4.ROW_BYTES\n"
                "        ):\n"
                "            return _k31_t4.trellis_mla_decode(\n"
                "                q,\n"
                "                kv_c_and_k_pe_cache,\n"
                "                attn_metadata.decode.block_table,\n"
                "                attn_metadata.decode.seq_lens,\n"
                "                self.scale,\n"
                "                num_kv_splits=min(num_kv_splits, 376),\n"
                "                sliding_window=self.decode_sliding_window,\n"
                "                causal=attn_metadata.causal,\n"
                "            )\n",
            ),
        ],
        "v1/attention/backends/mla/triton_mla.py",
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
