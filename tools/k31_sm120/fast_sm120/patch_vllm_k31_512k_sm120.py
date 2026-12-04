#!/usr/bin/env python3
"""Idempotent patcher enabling >= 512K-1M+ KV context & faster prefill on SM120 Kimi-K3.1-Pro:

  1. Builds & installs k31_trellis_kv_sm120 (400 B trellis-4 L=12 lloyd_kv12a MLA KV cache, -39% KV VRAM!)
  2. Patches vllm/v1/attention/backends/mla/indexer.py (sm_120 MXFP4 68 B indexer KV cache, -48.5% indexer VRAM!)
  3. Patches vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py:
       - DCP > 1 support (return_lse=True, q.shape[1] heads=96, CUDA-graph-safe empty-rank -inf LSE guard)
       - trellis-kv 400B row bytes, do_kv_cache_update, gather-expand + arbitrary_fp32 scale format
  4. Patches vllm/model_executor/layers/attention/mla_attention.py:
       - Pre-rotate decode-only W_UK_T and W_UV once after weight load by diag(H_256, H_256) (0.0 us decode rotation!)
  5. Patches vllm/models/kimi_k3/nvidia/dsa.py:
       - Skip hardcoded-656B pack_projections when VLLM_MOET_K31_TRELLIS_KV=1
  6. Patches /opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py:
       - 2-stream ping-pong double buffering for prefill streaming (HtoD + repack overlapped with b12x MoE!)
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MARK = "[vllm-moet] k31 512k trellis+dcp+fp4idx"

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
    print("[build] compiling k31_trellis_kv_sm120 (sm_120)...", flush=True)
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
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--indexer-fp4-patcher", type=Path, default=Path("/opt/vllm-moet/src/tools/dsv41_sm120/patch_vllm_indexer_fp4_sm120.py"))
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    vllm_root = site / "vllm"

    # 1. Install k31_trellis_kv_sm120 sources & precompile
    args.install_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("k31_trellis_kv_sm120.cu", "k31_trellis_kv_sm120.py"):
        shutil.copy2(HERE / fn, args.install_dir / fn)
    if not args.no_build:
        build_trellis_ext(args.install_dir, args.trellis_kv_dir, args.kv_trellis_dir)

    # 2. Patch indexer.py for MXFP4 68B indexer KV cache on sm_120
    idx_file = vllm_root / "v1/attention/backends/mla/indexer.py"
    if args.indexer_fp4_patcher.is_file():
        subprocess.run([sys.executable, str(args.indexer_fp4_patcher), "--file", str(idx_file)], check=True)

    # 3. Patch flashinfer_mla_sparse_sm120.py: DCP > 1 (return_lse + q.shape[1] heads) + trellis-kv 400B!
    patch_file(
        vllm_root / "v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "from vllm.v1.attention.backends.mla.sparse_utils import (\n"
                "    flat_kv_row_view,\n"
                "    triton_convert_req_index_to_global_index,\n"
                ")\n",
                "from vllm.v1.attention.backends.mla.sparse_utils import (\n"
                "    flat_kv_row_view,\n"
                "    triton_convert_req_index_to_global_index,\n"
                "    triton_filter_and_convert_dcp_index,\n"
                ")\n",
            ),
            (
                "    def get_fp8_ds_mla_row_bytes(self) -> int:\n"
                "        if self.kv_lora_rank == 512 and self.qk_rope_head_dim == 0:\n"
                "            return 528\n"
                "        return super().get_fp8_ds_mla_row_bytes()\n",
                "    supports_dcp: bool = True\n"
                "    can_return_lse_for_decode: bool = True\n"
                "    lse_base_on_e: bool = False\n"
                "\n"
                "    def get_fp8_ds_mla_row_bytes(self) -> int:\n"
                f"        # {MARK}\n"
                "        if _k31_t4 is not None and _k31_t4.TRELLIS_KV and self.kv_lora_rank == 512 and self.qk_rope_head_dim == 64:\n"
                "            return _k31_t4.ROW_BYTES\n"
                "        if self.kv_lora_rank == 512 and self.qk_rope_head_dim == 0:\n"
                "            return 528\n"
                "        return super().get_fp8_ds_mla_row_bytes()\n"
                "\n"
                "    def do_kv_cache_update(\n"
                "        self,\n"
                "        kv_c_normed: torch.Tensor,\n"
                "        k_pe: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        slot_mapping: torch.Tensor,\n"
                "        kv_cache_dtype: str,\n"
                "        k_scale: torch.Tensor,\n"
                "        skip_scale: bool = False,\n"
                "    ) -> None:\n"
                "        if (\n"
                "            _k31_t4 is not None\n"
                "            and _k31_t4.TRELLIS_KV\n"
                "            and kv_cache_dtype == 'fp8_ds_mla'\n"
                "            and kv_cache.numel() > 0\n"
                "            and kv_cache.shape[-1] == _k31_t4.ROW_BYTES\n"
                "        ):\n"
                "            _k31_t4.trellis_encode_insert(kv_c_normed, k_pe, kv_cache, slot_mapping)\n"
                "            return\n"
                "        super().do_kv_cache_update(\n"
                "            kv_c_normed, k_pe, kv_cache, slot_mapping, kv_cache_dtype, k_scale, skip_scale\n"
                "        )\n",
            ),
            (
                "        self.supports_quant_query_input = False\n"
                "        self._workspace_buffer: torch.Tensor | None = None\n",
                "        self.supports_quant_query_input = False\n"
                "        self._workspace_buffer: torch.Tensor | None = None\n"
                "        if self.dcp_world_size > 1:\n"
                "            self.need_to_return_lse_for_decode = True\n"
                "        self.supports_mtp_with_cp_non_trivial_interleave_size = True\n",
            ),
            (
                "        assert self.topk_indices_buffer is not None\n"
                "        topk_indices = self.topk_indices_buffer[:num_actual_toks]\n",
                "        assert self.topk_indices_buffer is not None\n"
                "        topk_start = getattr(attn_metadata, 'topk_start', 0)\n"
                "        topk_indices = self.topk_indices_buffer[topk_start : topk_start + num_actual_toks]\n",
            ),
            (
                "        kv_rows, block_stride_rows = flat_kv_row_view(\n"
                "            kv_c_and_k_pe_cache, attn_metadata.block_size\n"
                "        )\n"
                "        topk_indices_physical = cast(\n"
                "            torch.Tensor,\n"
                "            triton_convert_req_index_to_global_index(\n"
                "                attn_metadata.req_id_per_token[:num_actual_toks],\n"
                "                attn_metadata.block_table,\n"
                "                topk_indices,\n"
                "                BLOCK_SIZE=attn_metadata.block_size,\n"
                "                BLOCK_STRIDE_ROWS=block_stride_rows,\n"
                "                NUM_TOPK_TOKENS=topk_indices.shape[1],\n"
                "            ),\n"
                "        )\n"
                "        return (\n"
                "            self._run_mqa_kernel(\n"
                "                q,\n"
                "                # The SM120 kernels are built for 64-row pages only.\n"
                "                kv_rows.view(-1, 64, kv_rows.shape[-1]),\n"
                "                topk_indices_physical,\n"
                "            ),\n"
                "            None,\n"
                "        )\n"
                "\n"
                "    def _run_mqa_kernel(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        topk_indices_physical: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        num_actual_toks = q.shape[0]\n"
                "\n"
                "        output = q.new_empty(\n"
                "            (num_actual_toks, self.num_heads, self.kv_lora_rank),\n"
                "            dtype=q.dtype,\n"
                "        )\n"
                "\n"
                "        if self._workspace_buffer is None:\n"
                "            self._workspace_buffer = _get_workspace_buffer(q.device)\n"
                "\n"
                "        from vllm.utils.flashinfer import (\n"
                "            flashinfer_trtllm_batch_decode_with_kv_cache_mla,\n"
                "        )\n"
                "\n"
                "        sparse_capacity = topk_indices_physical.shape[1]\n"
                "        out = flashinfer_trtllm_batch_decode_with_kv_cache_mla(\n"
                "            query=q.unsqueeze(1),\n"
                "            kv_cache=kv_cache.view(torch.uint8).unsqueeze(1),\n"
                "            workspace_buffer=self._workspace_buffer,\n"
                "            qk_nope_head_dim=self.qk_nope_head_dim,\n"
                "            kv_lora_rank=self.kv_lora_rank,\n"
                "            qk_rope_head_dim=self.qk_rope_head_dim,\n"
                "            block_tables=topk_indices_physical.unsqueeze(1),\n"
                "            seq_lens=None,\n"
                "            max_seq_len=sparse_capacity,\n"
                "            out=output.unsqueeze(1),\n"
                "            bmm1_scale=self.scale,\n"
                "            bmm2_scale=1.0,\n"
                "            sparse_mla_top_k=sparse_capacity,\n"
                "            kv_scale_format=self.kv_scale_format,\n"
                "        )\n"
                "        return out.squeeze(1)\n",
                "        kv_rows, block_stride_rows = flat_kv_row_view(\n"
                "            kv_c_and_k_pe_cache, attn_metadata.block_size\n"
                "        )\n"
                "        dcp_sharded = self.dcp_world_size > 1 and not getattr(attn_metadata, 'kv_gathered', False)\n"
                "        valid_counts = None\n"
                "        if dcp_sharded:\n"
                "            topk_indices_physical, valid_counts = triton_filter_and_convert_dcp_index(\n"
                "                attn_metadata.req_id_per_token[:num_actual_toks],\n"
                "                attn_metadata.block_table,\n"
                "                topk_indices,\n"
                "                dcp_size=self.dcp_world_size,\n"
                "                dcp_rank=self.dcp_rank,\n"
                "                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,\n"
                "                BLOCK_SIZE=attn_metadata.block_size,\n"
                "                BLOCK_STRIDE_ROWS=block_stride_rows,\n"
                "                NUM_TOPK_TOKENS=topk_indices.shape[1],\n"
                "                return_valid_counts=True,\n"
                "            )\n"
                "        else:\n"
                "            topk_indices_physical = cast(\n"
                "                torch.Tensor,\n"
                "                triton_convert_req_index_to_global_index(\n"
                "                    attn_metadata.req_id_per_token[:num_actual_toks],\n"
                "                    attn_metadata.block_table,\n"
                "                    topk_indices,\n"
                "                    BLOCK_SIZE=attn_metadata.block_size,\n"
                "                    BLOCK_STRIDE_ROWS=block_stride_rows,\n"
                "                    NUM_TOPK_TOKENS=topk_indices.shape[1],\n"
                "                ),\n"
                "            )\n"
                "        need_lse = bool(dcp_sharded or self.need_to_return_lse_for_decode)\n"
                "        return self._run_mqa_kernel_ex(\n"
                "            q,\n"
                "            kv_rows.view(-1, 64, kv_rows.shape[-1]),\n"
                "            topk_indices_physical,\n"
                "            return_lse=need_lse,\n"
                "            valid_counts=valid_counts,\n"
                "        )\n"
                "\n"
                "    def _run_mqa_kernel(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        topk_indices_physical: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        out, _ = self._run_mqa_kernel_ex(q, kv_cache, topk_indices_physical, return_lse=False)\n"
                "        return out\n"
                "\n"
                "    def _run_mqa_kernel_ex(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        topk_indices_physical: torch.Tensor,\n"
                "        return_lse: bool = False,\n"
                "        valid_counts: torch.Tensor | None = None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor | None]:\n"
                "        num_actual_toks = q.shape[0]\n"
                "        num_heads = q.shape[1]\n"
                "        scale_fmt = self.kv_scale_format\n"
                "\n"
                "        empty_mask = None\n"
                "        if return_lse:\n"
                "            # CUDA-graph-safe empty-query guard for DCP ranks with 0 local keys\n"
                "            empty_mask = (valid_counts == 0) if valid_counts is not None else (topk_indices_physical < 0).all(dim=-1)\n"
                "            safe_col0 = torch.where(empty_mask, torch.zeros_like(topk_indices_physical[:, 0]), topk_indices_physical[:, 0])\n"
                "            topk_indices_physical = torch.cat([safe_col0.unsqueeze(1), topk_indices_physical[:, 1:]], dim=1)\n"
                "\n"
                "        if _k31_t4 is not None and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:\n"
                "            kv_cache, topk_indices_physical = _k31_t4.prepare_mqa_fp8_cache(\n"
                "                kv_cache, topk_indices_physical\n"
                "            )\n"
                "            scale_fmt = 'arbitrary_fp32'\n"
                "\n"
                "        padded_heads = num_heads\n"
                "        if num_actual_toks > 64 and num_heads not in (12, 16, 32, 64, 128):\n"
                "            for _hc in (16, 32, 64, 128):\n"
                "                if _hc >= num_heads:\n"
                "                    padded_heads = _hc\n"
                "                    break\n"
                "        q_run = torch.nn.functional.pad(q, (0, 0, 0, padded_heads - num_heads)) if padded_heads != num_heads else q\n"
                "\n"
                "        output = q.new_empty(\n"
                "            (num_actual_toks, padded_heads, self.kv_lora_rank),\n"
                "            dtype=q.dtype,\n"
                "        )\n"
                "        lse = q.new_empty((num_actual_toks, padded_heads), dtype=torch.float32) if return_lse else None\n"
                "\n"
                "        if self._workspace_buffer is None:\n"
                "            self._workspace_buffer = _get_workspace_buffer(q.device)\n"
                "\n"
                "        from vllm.utils.flashinfer import (\n"
                "            flashinfer_trtllm_batch_decode_with_kv_cache_mla,\n"
                "        )\n"
                "\n"
                "        sparse_capacity = topk_indices_physical.shape[1]\n"
                "        extra_kw = {'return_lse': True, 'lse': lse} if lse is not None else {}\n"
                "        res = flashinfer_trtllm_batch_decode_with_kv_cache_mla(\n"
                "            query=q_run.unsqueeze(1),\n"
                "            kv_cache=kv_cache.view(torch.uint8).unsqueeze(1),\n"
                "            workspace_buffer=self._workspace_buffer,\n"
                "            qk_nope_head_dim=self.qk_nope_head_dim,\n"
                "            kv_lora_rank=self.kv_lora_rank,\n"
                "            qk_rope_head_dim=self.qk_rope_head_dim,\n"
                "            block_tables=topk_indices_physical.unsqueeze(1),\n"
                "            seq_lens=None,\n"
                "            max_seq_len=sparse_capacity,\n"
                "            out=output.unsqueeze(1),\n"
                "            bmm1_scale=self.scale,\n"
                "            bmm2_scale=1.0,\n"
                "            sparse_mla_top_k=sparse_capacity,\n"
                "            kv_scale_format=scale_fmt,\n"
                "            **extra_kw,\n"
                "        )\n"
                "        if isinstance(res, tuple):\n"
                "            out, lse_ret = res\n"
                "            if lse_ret is not None:\n"
                "                lse = lse_ret.squeeze(1) if lse_ret.ndim == 3 else lse_ret\n"
                "        else:\n"
                "            out = res\n"
                "        out_sq = out.squeeze(1)\n"
                "        if padded_heads != num_heads:\n"
                "            out_sq = out_sq[:, :num_heads].contiguous()\n"
                "            if lse is not None:\n"
                "                lse = lse[:, :num_heads].contiguous()\n"
                "        if empty_mask is not None and lse is not None:\n"
                "            lse = lse.masked_fill(empty_mask[:, None], float('-inf'))\n"
                "            out_sq = out_sq.masked_fill(empty_mask[:, None, None], 0.0)\n"
                "        if num_actual_toks > 8 and _k31_t4 is not None and __import__('os').environ.get('K31_DEBUG_DSPARK_NAN') == '1':\n"
                "            if torch.isnan(out_sq).any().item() or (lse is not None and torch.isnan(lse).any().item()):\n"
                "                _nr = torch.isnan(out_sq).any(dim=(1,2)).nonzero().flatten()[:8].tolist()\n"
                "                _lr = torch.isnan(lse).any(dim=1).nonzero().flatten()[:8].tolist() if lse is not None else []\n"
                "                print(f'[k31-mla-nan] rank={self.dcp_rank} T={num_actual_toks} out_nan_rows={_nr} lse_nan_rows={_lr}', flush=True)\n"
                "        return out_sq, lse\n",
            ),
        ],
        "flashinfer_mla_sparse_sm120.py",
    )

    # 4. Patch mla_attention.py: pre-rotate W_UK_T & W_UV once after weight loading for trellis-kv!
    patch_file(
        vllm_root / "model_executor/layers/attention/mla_attention.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                "            # Convert from (L, N, V) to (N, L, V)\n"
                '            replace_parameter(self, "W_UV", W_UV.transpose(0, 1))\n'
                "            # Convert from (L, N, P) to (N, P, L)\n"
                '            replace_parameter(self, "W_UK_T", W_UK.permute(1, 2, 0))\n',
                "            # Convert from (L, N, V) to (N, L, V)\n"
                "            _w_uv = W_UV.transpose(0, 1)\n"
                "            # Convert from (L, N, P) to (N, P, L)\n"
                "            _w_uk_t = W_UK.permute(1, 2, 0)\n"
                f"            # {MARK}: pre-rotate absorbed decode weights by diag(H_256, H_256) (0.0 us runtime!)\n"
                "            if (\n"
                "                _k31_t4 is not None\n"
                "                and _k31_t4.TRELLIS_KV\n"
                "                and type(self.impl).__name__ == 'FlashInferMLASparseSM120Impl'\n"
                "                and self.kv_lora_rank == 512\n"
                "                and self.qk_rope_head_dim == 64\n"
                "            ):\n"
                "                _w_uk_t, _w_uv = _k31_t4.prerotate_absorbed_weights(_w_uk_t, _w_uv)\n"
                '            replace_parameter(self, "W_UV", _w_uv)\n'
                '            replace_parameter(self, "W_UK_T", _w_uk_t)\n',
            ),
        ],
        "mla_attention.py",
    )

    # 5. Patch kimi_k3/nvidia/dsa.py: disable hardcoded-656B pack_projections when TRELLIS_KV=1
    patch_file(
        vllm_root / "models/kimi_k3/nvidia/dsa.py",
        [
            (
                "import torch\n",
                "import torch\n" + IMPORT_T4,
            ),
            (
                '            and attn.kv_cache_dtype == "fp8_ds_mla"\n',
                '            and attn.kv_cache_dtype == "fp8_ds_mla"\n'
                f"            # {MARK}\n"
                "            and not (_k31_t4 is not None and _k31_t4.TRELLIS_KV)\n",
            ),
        ],
        "kimi_k3/nvidia/dsa.py",
    )

    # 6. Patch vllm_moet_k31_cpu_tier.py: 2-stream ping-pong double buffering for prefill streaming!
    ct_py = args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py"
    if ct_py.is_file():
        patch_file(
            ct_py,
            [
                (
                    "        self.n = n\n"
                    "        w1 = torch.zeros(n, 2 * ir, HID // 2, dtype=torch.uint8, device=device)\n"
                    "        w2 = torch.zeros(n, HID, ir // 2, dtype=torch.uint8, device=device)\n"
                    "        w1s = torch.zeros(n, 2 * ir, HID // 32, dtype=torch.uint8, device=device)\n"
                    "        w2s = torch.zeros(n, HID, ir // 32, dtype=torch.uint8, device=device)\n"
                    "        qc = experts_impl.quant_config\n"
                    "        saved = (qc._w1.scale, qc._w2.scale)\n"
                    "        try:\n"
                    "            qc._w1.scale, qc._w2.scale = w1s, w2s\n"
                    "            self.prepared = experts_impl._prepare_experts(w1=w1, w2=w2, activation=layer.activation,\n"
                    "                                                          params_dtype=experts_impl.moe_config.in_dtype)\n"
                    "        finally:\n"
                    "            qc._w1.scale, qc._w2.scale = saved\n"
                    "        self.weights = _Weights(b12x_impl._w4a8_prepared_dict(self.prepared.representation_for(\"w4a8_mx\")), n)\n"
                    "        W = self.weights\n"
                    "        self.pool = dict(w13=W.w13.view(n, -1), w13s=W.w13s.view(n, -1), w2=W.w2.view(n, -1), w2s=W.w2s.view(n, -1))\n"
                    "        self.staging = torch.empty(n, S.rec, dtype=torch.uint8, device=device)\n"
                    "        self.table = torch.full((S.E,), -1, dtype=torch.int32, device=device)\n",
                    f"        # {MARK}: 2-stream ping-pong prefill streaming (2 x n//2 slots = SAME VRAM, overlaps HtoD+repack with MoE!)\n"
                    "        self.pipe = (os.environ.get('VLLM_MOET_K31_PREFILL_PIPE', '1') == '1' and n >= 64 and (S.store is None or not S.store.tail))\n"
                    "        n_half = (n // 2) if self.pipe else n\n"
                    "        self.n = n_half\n"
                    "        n_bufs = 2 if self.pipe else 1\n"
                    "        self.prepared_bufs = []\n"
                    "        self.pool_bufs = []\n"
                    "        self.staging_bufs = []\n"
                    "        self.table_bufs = []\n"
                    "        qc = experts_impl.quant_config\n"
                    "        saved = (qc._w1.scale, qc._w2.scale)\n"
                    "        try:\n"
                    "            for _bi in range(n_bufs):\n"
                    "                w1 = torch.zeros(n_half, 2 * ir, HID // 2, dtype=torch.uint8, device=device)\n"
                    "                w2 = torch.zeros(n_half, HID, ir // 2, dtype=torch.uint8, device=device)\n"
                    "                w1s = torch.zeros(n_half, 2 * ir, HID // 32, dtype=torch.uint8, device=device)\n"
                    "                w2s = torch.zeros(n_half, HID, ir // 32, dtype=torch.uint8, device=device)\n"
                    "                qc._w1.scale, qc._w2.scale = w1s, w2s\n"
                    "                prep = experts_impl._prepare_experts(w1=w1, w2=w2, activation=layer.activation,\n"
                    "                                                     params_dtype=experts_impl.moe_config.in_dtype)\n"
                    "                W = _Weights(b12x_impl._w4a8_prepared_dict(prep.representation_for('w4a8_mx')), n_half)\n"
                    "                self.prepared_bufs.append(prep)\n"
                    "                self.pool_bufs.append(dict(w13=W.w13.view(n_half, -1), w13s=W.w13s.view(n_half, -1), w2=W.w2.view(n_half, -1), w2s=W.w2s.view(n_half, -1)))\n"
                    "                self.staging_bufs.append(torch.empty(n_half, S.rec, dtype=torch.uint8, device=device))\n"
                    "                self.table_bufs.append(torch.full((S.E,), -1, dtype=torch.int32, device=device))\n"
                    "        finally:\n"
                    "            qc._w1.scale, qc._w2.scale = saved\n"
                    "        self.prepared = self.prepared_bufs[0]\n"
                    "        self.pool = self.pool_bufs[0]\n"
                    "        self.staging = self.staging_bufs[0]\n"
                    "        self.table = self.table_bufs[0]\n"
                    "        self.stage_stream = torch.cuda.Stream(device=device) if self.pipe else None\n"
                    "        self.ready_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n"
                    "        self.done_ev = [torch.cuda.Event() for _ in range(2)] if self.pipe else None\n",
                ),
                (
                    "    for rnd in rounds:\n"
                    "        if prof is not None:\n"
                    '            prof.enter("k31: stage + repack of streamed experts")\n'
                    "        _stage_and_repack(sc, _round_ptrs(sc, li, rnd))\n"
                    "        if prof is not None:\n"
                    "            prof.exit()\n"
                    '            prof.enter("k31: extra run on streamed experts")\n'
                    "        sc.table.fill_(-1)\n"
                    "        sc.table[torch.tensor(rnd, dtype=torch.long, device=ids.device)] = torch.arange(len(rnd), dtype=torch.int32, device=ids.device)\n"
                    "        rids = _scratch_ids(sc, ids, valid)\n"
                    "        part = tmp\n"
                    "        if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                    "            part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                    "        else:\n"
                    "            run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights,\n"
                    "                     topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                    "        if acc is None:\n"
                    "            output.add_(tmp)\n"
                    "        else:\n"
                    "            acc.add_(part)\n"
                    "        if prof is not None:\n"
                    "            prof.exit()\n",
                    "    if sc.pipe and len(rounds) > 1:\n"
                    "        cstream = torch.cuda.current_stream()\n"
                    "        sstream = sc.stage_stream\n"
                    "        ext, lay = S.tier.ext, S.layout\n"
                    "        def _stage_into(bi, rnd_e):\n"
                    "            ptrs = [_record_ptr(li, e) for e in rnd_e]\n"
                    "            stg = sc.staging_bufs[bi]\n"
                    "            pl = sc.pool_bufs[bi]\n"
                    "            ext.stage_records(stg, ptrs)\n"
                    "            slots = list(range(len(ptrs)))\n"
                    "            ext.repack_batch(stg[:len(ptrs)], lay['w13'], lay['w13s'], lay['w2'], lay['w2s'],\n"
                    "                             pl['w13'], pl['w13s'], pl['w2'], pl['w2s'], slots)\n"
                    "        sc.done_ev[0].record(cstream)\n"
                    "        sc.done_ev[1].record(cstream)\n"
                    "        with torch.cuda.stream(sstream):\n"
                    "            sstream.wait_event(sc.done_ev[0])\n"
                    "            _stage_into(0, rounds[0])\n"
                    "            sc.ready_ev[0].record(sstream)\n"
                    "        for r_i, rnd in enumerate(rounds):\n"
                    "            bi = r_i & 1\n"
                    "            if r_i + 1 < len(rounds):\n"
                    "                nbi = (r_i + 1) & 1\n"
                    "                with torch.cuda.stream(sstream):\n"
                    "                    sstream.wait_event(sc.done_ev[nbi])\n"
                    "                    _stage_into(nbi, rounds[r_i + 1])\n"
                    "                    sc.ready_ev[nbi].record(sstream)\n"
                    "            cstream.wait_event(sc.ready_ev[bi])\n"
                    "            tbl = sc.table_bufs[bi]\n"
                    "            tbl.fill_(-1)\n"
                    "            tbl[torch.tensor(rnd, dtype=torch.long, device=ids.device)] = torch.arange(len(rnd), dtype=torch.int32, device=ids.device)\n"
                    "            rids = torch.where(valid, tbl[ids.clamp(min=0).long()], ids.new_full((), -1)).contiguous()\n"
                    "            part = tmp\n"
                    "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                    "                sc.prepared = sc.prepared_bufs[bi]\n"
                    "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                    "            else:\n"
                    "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared_bufs[bi], topk_weights=weights,\n"
                    "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                    "            sc.done_ev[bi].record(cstream)\n"
                    "            if acc is None:\n"
                    "                output.add_(tmp)\n"
                    "            else:\n"
                    "                acc.add_(part)\n"
                    "    else:\n"
                    "        for rnd in rounds:\n"
                    "            if prof is not None:\n"
                    '                prof.enter("k31: stage + repack of streamed experts")\n'
                    "            _stage_and_repack(sc, _round_ptrs(sc, li, rnd))\n"
                    "            if prof is not None:\n"
                    "                prof.exit()\n"
                    '                prof.enter("k31: extra run on streamed experts")\n'
                    "            sc.table.fill_(-1)\n"
                    "            sc.table[torch.tensor(rnd, dtype=torch.long, device=ids.device)] = torch.arange(len(rnd), dtype=torch.int32, device=ids.device)\n"
                    "            rids = _scratch_ids(sc, ids, valid)\n"
                    "            part = tmp\n"
                    "            if PREFILL_FP32 >= 2 and sc.fp32_rounds is not False:\n"
                    "                part = _round_fp32(sc, run_plan, plan, buf, hidden_states, weights, rids, tmp, T)\n"
                    "            else:\n"
                    "                run_plan(plan=plan, scratch=buf, hidden_states=hidden_states, prepared=sc.prepared, topk_weights=weights,\n"
                    "                         topk_ids=rids, output=tmp, unit_scale_contract=False)\n"
                    "            if acc is None:\n"
                    "                output.add_(tmp)\n"
                    "            else:\n"
                    "                acc.add_(part)\n"
                    "            if prof is not None:\n"
                    "                prof.exit()\n",
                ),
            ],
            "vllm_moet_k31_cpu_tier.py (2-stream prefill pipe)",
        )

    # 7. Patch rejection_sampler_utils.py: never accept NaN drafts (h=1.0) or emit token 1023 (' @') on NaN draft_lse!
    patch_file(
        vllm_root / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        [
            (
                "            log_p = tl.minimum(log_p + (target_logprob - draft_logprob), 0.0)\n",
                f"            # {MARK}: IEEE minNum(NaN, 0.0)==0.0 turned NaN draft into p=1.0; map NaN -> -inf!\n"
                "            _lp_cand = log_p + (target_logprob - draft_logprob)\n"
                "            log_p = tl.where(_lp_cand == _lp_cand, tl.minimum(_lp_cand, 0.0), float(\"-inf\"))\n",
            ),
            (
                "                    denom = residual_mass + 1.0 - prefix_joint_ratio\n"
                "                    h = tl.where(denom > 0.0, residual_mass / denom, 1.0)\n"
                "                else:\n"
                "                    h = prefix_joint_ratio\n",
                f"                    # {MARK}: reject on NaN instead of h=1.0 accepting 1023 (' @')!\n"
                "                    denom = residual_mass + 1.0 - prefix_joint_ratio\n"
                "                    _ok = (denom == denom) & (residual_mass == residual_mass) & (prefix_joint_ratio == prefix_joint_ratio)\n"
                "                    h = tl.where(_ok, tl.where(denom > 0.0, residual_mass / denom, 1.0), 0.0)\n"
                "                else:\n"
                "                    h = tl.where(prefix_joint_ratio == prefix_joint_ratio, prefix_joint_ratio, 0.0)\n",
            ),
            (
                "        ratio = tl.exp(draft_log_probs - target_log_probs)\n"
                "        residual_logits = tl.where(\n"
                "            ratio < 1.0,\n"
                "            target_log_probs + tldevice.log1p(-ratio),\n"
                "            float(\"-inf\"),\n"
                "        ).to(tl.float32)\n",
                f"        # {MARK}: fall back to clean target_logits when draft_lse is NaN\n"
                "        ratio = tl.exp(draft_log_probs - target_log_probs)\n"
                "        _d_ok = (draft_lse == draft_lse) & (draft_lse > float(\"-inf\"))\n"
                "        residual_logits = tl.where(\n"
                "            _d_ok,\n"
                "            tl.where(ratio < 1.0, target_log_probs + tldevice.log1p(-ratio), float(\"-inf\")),\n"
                "            target_logits,\n"
                "        ).to(tl.float32)\n",
            ),
        ],
        "rejection_sampler_utils.py",
    )

    # Upgrade already-patched r4 samplers as well as clean builds from r3.
    # An unusable lookahead is a block boundary, not evidence against the
    # preceding proposal. Its threshold must match the -1 placeholder path.
    lookahead_mark = "[vllm-moet] k31 invalid draft lookahead"
    patch_file(
        vllm_root / "v1/worker/gpu/spec_decode/rejection_sampler_utils.py",
        [
            (
                "    sumexp = tl.where(\n"
                "        max > float(\"-inf\"),\n"
                "        tl.sum(tl.exp(logits - max)),\n"
                "        0.0,\n"
                "    )",
                "    # All -inf is a valid masked tile; an all-NaN tile must still poison the row LSE.\n"
                "    shift = tl.where(max > float(\"-inf\"), max, 0.0)\n"
                "    sumexp = tl.sum(tl.exp(logits - shift))",
            ),
            (
                "    target_log_probs, draft_log_probs, _, _ = _compute_global_logprobs_and_logsumexp(",
                "    target_log_probs, draft_log_probs, _, draft_lse = _compute_global_logprobs_and_logsumexp(",
            ),
            (
                "    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)\n",
                "    partial = tl.sum(tl.maximum(p * m_b - m_s, 0.0), axis=0)\n"
                f"    # {lookahead_mark}: a negative mass marks an unusable following row.\n"
                "    valid_row = (draft_lse > float(\"-inf\")) & (draft_lse < float(\"inf\"))\n"
                "    partial = tl.where(valid_row, partial, -1.0)\n",
            ),
            (
                "                    h = tl.where(_ok, tl.where(denom > 0.0, residual_mass / denom, 1.0), 0.0)\n",
                "                    h = tl.where(_ok, tl.where(denom > 0.0, residual_mass / denom, 1.0), 0.0)\n"
                "                    # No valid lookahead: use the same threshold as at the end of the block.\n"
                "                    h = tl.where(residual_mass < 0.0, prefix_joint_ratio, h)\n",
            ),
        ],
        "rejection_sampler_utils.py (invalid lookahead)",
        marker=lookahead_mark,
    )

    # 8. Optional diagnostic in dflash/speculator.py (only when K31_DEBUG_DSPARK_NAN=1) to pinpoint DSpark NaN layer!
    speculator = vllm_root / "v1/worker/gpu/spec_decode/dflash/speculator.py"
    # The memory profile calls _store_hidden_states before set_attn supplies block_tables.
    debug_gate = "        if num_tokens > 8 and __import__('os').environ.get('K31_DEBUG_DSPARK_NAN') == '1' and "
    rank_guard = "getattr(getattr(self, 'block_tables', None), 'cp_rank', None) == 0"
    patch_file(
        speculator,
        [
            (
                "        self.hidden_states[start:num_tokens].copy_(hidden_states)\n",
                "        self.hidden_states[start:num_tokens].copy_(hidden_states)\n"
                f"{debug_gate}{rank_guard}:\n"
                "            _an = [torch.isnan(h[start:num_tokens]).any(dim=-1).nonzero().flatten()[:5].tolist() for h in (aux_hidden_states or [])]\n"
                "            _hn = torch.isnan(hidden_states).any(dim=-1).nonzero().flatten()[:5].tolist()\n"
                "            if any(_an) or _hn:\n"
                "                print(f'[k31-store-nan] num_tokens={num_tokens} start={start} aux_nan_rows={_an} comb_nan_rows={_hn}', flush=True)\n",
            ),
            (
                "        return self.draft_tokens[:num_reqs]\n"
                "\n"
                "\n"
                "# Extra programs that pad the buffers past the batch (up to max_num_tokens).\n",
                f"        # {MARK}: diagnostic when K31_DEBUG_DSPARK_NAN=1\n"
                "        import os as _os\n"
                "        if _os.environ.get('K31_DEBUG_DSPARK_NAN', '0') == '1' and not dummy_run and num_reqs > 0:\n"
                "            _dt = self.draft_tokens[:num_reqs]\n"
                "            if (_dt == 1023).any().item() or (self.draft_logits is not None and torch.isnan(self.draft_logits.values[:num_reqs]).any().item()):\n"
                "                _cnt = getattr(self, '_k31_nan_logs', 0)\n"
                "                if _cnt < 2 and self.block_tables.cp_rank == 0:\n"
                "                    self._k31_nan_logs = _cnt + 1\n"
                "                    _gid = self.draft_kv_cache_group_id\n"
                "                    _bt = [b for b in self.block_tables.input_block_tables[_gid][0, :12].tolist() if b > 0]\n"
                "                    _kc0 = self.model.model.layers[0].self_attn.kv_cache\n"
                "                    _v0 = _kc0[_bt].view(torch.float8_e4m3fn).float() if _kc0.element_size() == 1 else _kc0[_bt].float()\n"
                "                    _nan_pos = torch.isnan(_v0).any(dim=-1).nonzero().tolist()[:8]\n"
                "                    print(f'[k31-dspark-nan] dt={_dt.tolist()} seq={self.input_buffers.seq_lens[:num_reqs].tolist()} bt={_bt} nan_blk_slot={_nan_pos}', flush=True)\n"
                "        return self.draft_tokens[:num_reqs]\n"
                "\n"
                "\n"
                "# Extra programs that pad the buffers past the batch (up to max_num_tokens).\n",
            ),
        ],
        "dflash/speculator.py (NaN diag)",
    )
    # Older diagnostic images already carry MARK, so also upgrade the exact
    # unguarded hook in those images. Images without this hook need no change.
    old_gate = debug_gate + "self.block_tables.cp_rank == 0:\n"
    if old_gate in speculator.read_text(encoding="utf-8"):
        patch_file(
            speculator,
            [(old_gate, f"{debug_gate}{rank_guard}:\n")],
            "dflash/speculator.py (pre-KV profile guard)",
            marker=debug_gate + rank_guard,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
