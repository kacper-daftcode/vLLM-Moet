#!/usr/bin/env python3
"""Step 53: Batched metadata-build launches across SWA target, SWA drafter, compressor ring, and indexer uniform decode.

Switches (all default 0):
  - VLLM_MOET_SWA_DECODE_BATCHED=1: 8x target causal SWA decode metadata builds in 1 Triton launch.
  - VLLM_MOET_SWA_DRAFT_BATCHED=1: 3x drafter non-causal SWA metadata updates + FlashInfer decode lens in 1 launch (CUDA-graph safe).
  - VLLM_MOET_EAGER_PREP_BATCHED=1: 3x compressor _ring_slot_mapping in 1 launch + fused tail-zero & compress_ratio
    division in indexer uniform decode prep.

Usage: python3 patch_vllm_swa_batched_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
SWA = VLLM / "v1/attention/backends/mla/sparse_swa.py"
AU = VLLM / "v1/worker/gpu/attn_utils.py"
SPEC = VLLM / "v1/worker/gpu/spec_decode/speculator.py"
FI = VLLM / "models/deepseek_v41/nvidia/flashinfer_sparse.py"
COMP = VLLM / "models/deepseek_v41/compressor.py"
IDX = VLLM / "v1/attention/backends/mla/indexer.py"

EDITS: list[tuple[Path, list[tuple[str, str, str]]]] = [
    (
        SWA,
        [
            (
                """def _moet_swa_decode_build(
    builder, slot_mapping, is_valid_token, num_decode_tokens, non_causal, query_start_loc, seq_lens,
    token_to_req_indices, block_table, replay_start,
) -> bool:
    \"\"\"The causal decode build's three operations in one launch; False = not applicable (the caller runs them).\"\"\"
    if not _moet_swa_decode_build_enabled() or non_causal or num_decode_tokens <= 0:
        return False""",
                """def _moet_swa_decode_build(
    builder, slot_mapping, is_valid_token, num_decode_tokens, non_causal, query_start_loc, seq_lens,
    token_to_req_indices, block_table, replay_start,
) -> bool:
    \"\"\"The causal decode build's three operations in one launch; False = not applicable (the caller runs them).\"\"\"
    if getattr(builder, "_moet_batched_done", False):
        builder._moet_batched_done = False
        return True
    if not _moet_swa_decode_build_enabled() or non_causal or num_decode_tokens <= 0:
        return False""",
                "swa_decode_batched_flag",
            ),
            (
                """def _moet_swa_draft_build(builder, metadata, num_tokens) -> bool:
    \"\"\"The non-causal draft update's three operations in one launch; False = not applicable (the caller runs them).\"\"\"
    if not _moet_swa_draft_build_enabled() or num_tokens <= 0:
        return False""",
                """def _moet_swa_draft_build(builder, metadata, num_tokens) -> bool:
    \"\"\"The non-causal draft update's three operations in one launch; False = not applicable (the caller runs them).\"\"\"
    if getattr(builder, "_moet_draft_batched_done", False):
        builder._moet_draft_batched_done = False
        return True
    if not _moet_swa_draft_build_enabled() or num_tokens <= 0:
        return False""",
                "swa_draft_batched_flag",
            ),
        ],
    ),
    (
        FI,
        [
            (
                """    def _fill_noncausal_decode_lens(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        num_tokens = metadata.num_decode_tokens""",
                """    def _fill_noncausal_decode_lens(
        self, metadata: "DeepseekSparseSWAMetadata"
    ) -> None:
        if getattr(self, "_moet_fi_lens_batched_done", False):
            self._moet_fi_lens_batched_done = False
            return
        num_tokens = metadata.num_decode_tokens""",
                "fi_lens_batched_flag",
            )
        ],
    ),
    (
        SPEC,
        [
            (
                """        for groups in self.attn_groups:
            for group in groups:
                group.update_draft_decode_metadata(attn_metadata)""",
                """        # [vllm-moet] step 53: batch 2..4x non-causal SWA draft metadata + FlashInfer decode lens in 1 launch
        import os as _os_swa, sys as _sys_swa
        _sd = _os_swa.environ.get("VLLM_MOET_SWA_BATCHED_DIR", "/opt/vllm-moet/dsv41_sm120/swa_batched")
        if _sd not in _sys_swa.path:
            _sys_swa.path.insert(0, _sd)
        import swa_decode_batched_sm120 as _swab
        if _swab.draft_enabled():
            from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder as _SwaB
            _cands = []
            _ref = None
            for _groups in self.attn_groups:
                for _group in _groups:
                    _b = _group.get_metadata_builder(0)
                    if not isinstance(_b, _SwaB):
                        continue
                    _m = attn_metadata.get(_group.layer_names[0]) if _group.layer_names else None
                    if _m is None:
                        continue
                    _si = getattr(_m, "decode_swa_indices", None)
                    _sl = getattr(_m, "decode_swa_lens", None)
                    _nc_buf = getattr(_b, "decode_swa_indices_noncausal", None)
                    _nt = getattr(_m, "num_decode_tokens", 0)
                    if (
                        _si is None or _sl is None or _nc_buf is None or _nt <= 0
                        or _si.data_ptr() != _nc_buf.data_ptr()
                    ):
                        continue
                    _sm = _m.slot_mapping
                    _iv = _m.is_valid_token
                    _t2r = _m.token_to_req_indices
                    _qsl = _m.query_start_loc
                    _seq = _m.seq_lens
                    _bt = _m.block_table
                    _iw = _b.noncausal_index_width
                    if not (
                        _sm.dim() == 1 and _sm.is_contiguous() and _sm.dtype == torch.int64
                        and _iv.shape == _sm.shape and _iv.is_contiguous() and _iv.dtype == torch.bool
                        and _t2r.dim() == 1 and _t2r.is_contiguous() and _t2r.dtype == torch.int32
                        and _si.dim() in (2, 3) and (_si.dim() != 3 or _si.shape[1] == 1)
                        and _si.stride(-1) == 1 and _si.dtype == torch.int32 and _si.shape[-1] >= _iw
                        and _sl.is_contiguous() and _sl.dtype == torch.int32
                        and _qsl.dim() == 1 and _qsl.is_contiguous() and _qsl.dtype == torch.int32
                        and _seq.dtype == torch.int32
                        and _bt.dim() == 2 and _bt.dtype == torch.int32 and _bt.stride(-1) == 1
                        and _qsl.shape[0] - 1 >= 1 and _sm.shape[0] >= _nt
                        and _t2r.shape[0] >= _nt and _sl.shape[0] >= _nt and _si.shape[0] >= _nt
                    ):
                        continue
                    _nreqs = _qsl.shape[0] - 1
                    _fit = _b._decode_topk_lens[:_nt] if (
                        getattr(_m, "flashinfer_decode_topk_lens", None) is not None
                        and hasattr(_b, "_decode_topk_lens")
                    ) else None
                    _fis = _b._decode_seq_lens[:_nt] if _fit is not None else None
                    _key = (_nreqs, _nt, _sm.shape[0], _qsl.data_ptr(), _seq.data_ptr(), _fit is not None)
                    if _ref is None:
                        _ref = (_key, _qsl, _seq)
                    elif _key != _ref[0]:
                        continue
                    _cands.append((_b, _m, (_sm, _iv, _t2r, _si, _sl, _bt, _fit, _fis, _b.window_size, _iw, _b.block_size)))
            if 2 <= len(_cands) <= 4 and _ref is not None:
                _rk, _qsl0, _seq0 = _ref
                if _swab.run_draft_batched([c[2] for c in _cands], _qsl0, _seq0, _rk[0], _rk[1], _rk[2]):
                    for _b, _m, _it in _cands:
                        _b._moet_draft_batched_done = True
                        if _it[6] is not None:
                            _m.flashinfer_decode_topk_lens = _it[6]
                            _m.flashinfer_decode_seq_lens = _it[7]
                            _b._moet_fi_lens_batched_done = True
        for groups in self.attn_groups:
            for group in groups:
                group.update_draft_decode_metadata(attn_metadata)""",
                "speculator_batched_draft",
            )
        ],
    ),
    (
        COMP,
        [
            (
                """        token_to_req_indices = common_attn_metadata.token_to_req_indices(
            self.token_to_req_indices
        )
        slot_mapping = self.slot_mapping_buffer[:num_tokens]
        block_table = common_attn_metadata.block_table_tensor
        _ring_slot_mapping_kernel[(triton.cdiv(num_tokens, 256),)](
            slot_mapping,
            block_table,
            block_table.stride(0),
            token_to_req_indices,
            positions,
            common_attn_metadata.num_actual_tokens,
            num_tokens,
            CAPACITY=self.capacity,
            BLOCK=256,
        )""",
                """        _batched = getattr(self, "_moet_ring_batched", None)
        if _batched is not None:
            self._moet_ring_batched = None
            slot_mapping, token_to_req_indices = _batched
        else:
            token_to_req_indices = common_attn_metadata.token_to_req_indices(
                self.token_to_req_indices
            )
            slot_mapping = self.slot_mapping_buffer[:num_tokens]
            block_table = common_attn_metadata.block_table_tensor
            _ring_slot_mapping_kernel[(triton.cdiv(num_tokens, 256),)](
                slot_mapping,
                block_table,
                block_table.stride(0),
                token_to_req_indices,
                positions,
                common_attn_metadata.num_actual_tokens,
                num_tokens,
                CAPACITY=self.capacity,
                BLOCK=256,
            )""",
                "compressor_batched_ring",
            )
        ],
    ),
    (
        AU,
        [
            (
                """    num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_kv_cache_groups):""",
                """    num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
    # [vllm-moet] step 53: pre-batch causal SWA decode + Compressor ring_slot_mapping
    if not for_cudagraph_capture and num_kv_cache_groups >= 2:
        import os as _os_swa, sys as _sys_swa
        _sd = _os_swa.environ.get("VLLM_MOET_SWA_BATCHED_DIR", "/opt/vllm-moet/dsv41_sm120/swa_batched")
        if _sd not in _sys_swa.path:
            _sys_swa.path.insert(0, _sd)
        import swa_decode_batched_sm120 as _swab
        if _swab.enabled():
            from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder as _SwaB
            _cands = []
            _ref_shape = None
            for _gi in range(num_kv_cache_groups):
                if not attn_groups[_gi]:
                    continue
                _gc = causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(_gi, True)
                if not (_gc is True):
                    continue
                _sm = slot_mappings[_gi]
                _bt = block_tables[_gi]
                for _ag in attn_groups[_gi]:
                    _b = _ag.get_metadata_builder(ubatch_idx)
                    if not isinstance(_b, _SwaB):
                        continue
                    if max_query_len > _b.decode_threshold or num_tokens <= 0:
                        continue
                    _iv = _b.is_valid_token[: _sm.shape[0]]
                    _si = _b.decode_swa_indices
                    _sl = _b.decode_swa_lens
                    _ex = (
                        model_specific_attn_metadata.get_extra_attn_kwargs(_b, num_reqs)
                        if model_specific_attn_metadata is not None
                        else {}
                    )
                    _rs = _ex.get("replay_start", None)
                    if _rs is None:
                        _rs = _b.no_replay_start
                    if not (
                        _sm.is_contiguous() and _sm.dtype == torch.int64
                        and _iv.is_contiguous() and _iv.dtype == torch.bool
                        and _si.stride(-1) == 1 and _sl.is_contiguous() and _sl.dtype == torch.int32
                        and _bt.dtype == torch.int32 and _bt.stride(-1) == 1
                        and _rs.dtype == torch.int32
                        and query_start_loc_gpu.dtype == torch.int32 and seq_lens.dtype == torch.int32
                    ):
                        continue
                    _sh = (num_tokens, _sm.shape[0], _sl.shape[0])
                    if _ref_shape is None:
                        _ref_shape = _sh
                    elif _sh != _ref_shape:
                        continue
                    _cands.append((_b, _sm, _iv, _si, _sl, _bt, _rs, _b.window_size, _si.shape[-1], _b.block_size))
            if len(_cands) >= 2:
                if token_to_req_indices is None:
                    _cam0 = CommonAttentionMetadata(
                        query_start_loc=query_start_loc_gpu,
                        query_start_loc_cpu=query_start_loc_cpu,
                        seq_lens=seq_lens,
                        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                        max_seq_len=max_seq_len,
                        num_reqs=num_reqs,
                        num_actual_tokens=num_tokens,
                        max_query_len=max_query_len,
                        block_table_tensor=_cands[0][5],
                        slot_mapping=_cands[0][1],
                        causal=True,
                        positions=positions,
                    )
                    token_to_req_indices = _cam0.token_to_req_indices(_cands[0][0].token_to_req_indices)
                if token_to_req_indices.dtype == torch.int32:
                    if _swab.run_batched(
                        [c[1:] for c in _cands],
                        query_start_loc_gpu,
                        seq_lens,
                        token_to_req_indices,
                        _ref_shape[0],
                        _ref_shape[1],
                        _ref_shape[2],
                    ):
                        for _c in _cands:
                            _c[0]._moet_batched_done = True
        if _swab.ring_enabled() and positions is not None:
            from vllm.models.deepseek_v41.compressor import CompressorMetadataBuilder as _CompB
            _rcands = []
            _r_nt = None
            for _gi in range(num_kv_cache_groups):
                if not attn_groups[_gi]:
                    continue
                _sm = slot_mappings[_gi]
                _bt = block_tables[_gi]
                for _ag in attn_groups[_gi]:
                    _b = _ag.get_metadata_builder(ubatch_idx)
                    if not isinstance(_b, _CompB) or _b.pcp_size != 1:
                        continue
                    _nt = _sm.numel()
                    if _nt <= 0:
                        continue
                    if _r_nt is None:
                        _r_nt = _nt
                    elif _nt != _r_nt:
                        continue
                    _rcands.append((_b, _b.slot_mapping_buffer[:_nt], _bt, _b.capacity))
            if 2 <= len(_rcands) <= 4 and _r_nt is not None:
                if token_to_req_indices is None:
                    _cam_r = CommonAttentionMetadata(
                        query_start_loc=query_start_loc_gpu,
                        query_start_loc_cpu=query_start_loc_cpu,
                        seq_lens=seq_lens,
                        seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
                        max_seq_len=max_seq_len,
                        num_reqs=num_reqs,
                        num_actual_tokens=num_tokens,
                        max_query_len=max_query_len,
                        block_table_tensor=_rcands[0][2],
                        slot_mapping=slot_mappings[0],
                        causal=True,
                        positions=positions,
                    )
                    token_to_req_indices = _cam_r.token_to_req_indices(_rcands[0][0].token_to_req_indices)
                if _swab.run_ring_batched(
                    [(c[1], c[2], c[3]) for c in _rcands],
                    token_to_req_indices,
                    positions,
                    num_tokens,
                    _r_nt,
                ):
                    for _b, _sm_buf, _bt, _cap in _rcands:
                        _b._moet_ring_batched = (_sm_buf, token_to_req_indices)
    for i in range(num_kv_cache_groups):""",
                "attn_utils_batched_swa_and_ring",
            )
        ],
    ),
    (
        IDX,
        [
            (
                """class PrepareUniformDecodeKernel(""",
                """@triton.jit(do_not_specialize=["num_decode_tokens", "buf_len", "max_decode_len", "compress_ratio"])
def _moet_prepare_uniform_decode_fused_kernel(
    seq_lens_ptr,
    decode_seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    expanded_block_table_ptr,
    expanded_bt_stride,
    decode_lens_ptr,
    num_decode_tokens,
    buf_len,
    max_decode_len,
    compress_ratio,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0)
    if idx >= num_decode_tokens:
        offs = num_decode_tokens + (idx - num_decode_tokens) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        tl.store(decode_seq_lens_ptr + offs, 0, mask=offs < buf_len)
        return
    req_id = idx // max_decode_len
    local_idx = idx % max_decode_len
    seq_len = tl.load(seq_lens_ptr + req_id)
    per_token_seq_len = tl.maximum(seq_len - max_decode_len + local_idx + 1, 0)
    if compress_ratio > 1:
        per_token_seq_len = per_token_seq_len // compress_ratio
    tl.store(decode_seq_lens_ptr + idx, per_token_seq_len)
    src = block_table_ptr + req_id * block_table_stride
    dst = expanded_block_table_ptr + idx * expanded_bt_stride
    for i in tl.range(0, expanded_bt_stride, BLOCK_SIZE):
        off = i + tl.arange(0, BLOCK_SIZE)
        mask = off < expanded_bt_stride
        src_block = tl.load(src + off, mask=mask)
        tl.store(dst + off, src_block, mask=mask)
    tl.store(decode_lens_ptr + idx, 1)


_MOET_UNIFORM_DECODE_FUSED = None


class PrepareUniformDecodeKernel(""",
                "indexer_fused_uniform_kernel",
            ),
            (
                """                # Uniform decode lengths with no cudagraph token padding.
                _PREPARE_UNIFORM_DECODE_KERNEL(
                    seq_lens,
                    self.decode_seq_lens_buffer,
                    block_table,
                    self.expanded_block_table_buffer,
                    self.decode_lens_buffer,
                    num_decode_tokens,
                    max_decode_len,
                )
                self.decode_seq_lens_buffer[num_decode_tokens:] = 0
                seq_lens = self.decode_seq_lens_buffer[:num_decode_tokens]
                block_table = self.expanded_block_table_buffer[:num_decode_tokens]
                decode_lens = self.decode_lens_buffer[:num_decode_tokens]
                return seq_lens, block_table, decode_lens, num_decode_tokens, False""",
                """                # Uniform decode lengths with no cudagraph token padding.
                global _MOET_UNIFORM_DECODE_FUSED
                if _MOET_UNIFORM_DECODE_FUSED is None:
                    import os as _os
                    _MOET_UNIFORM_DECODE_FUSED = _os.environ.get("VLLM_MOET_EAGER_PREP_BATCHED", "0") == "1"
                if _MOET_UNIFORM_DECODE_FUSED and self.dcp_world_size == 1:
                    _buf_len = self.decode_seq_lens_buffer.numel()
                    _tail_ctas = triton.cdiv(max(0, _buf_len - num_decode_tokens), 1024)
                    _cr = int(self.compress_ratio) if self.compress_ratio > 1 else 1
                    _moet_prepare_uniform_decode_fused_kernel[(num_decode_tokens + _tail_ctas,)](
                        seq_lens,
                        self.decode_seq_lens_buffer,
                        block_table,
                        block_table.stride(0),
                        self.expanded_block_table_buffer,
                        self.expanded_block_table_buffer.stride(0),
                        self.decode_lens_buffer,
                        num_decode_tokens,
                        _buf_len,
                        max_decode_len,
                        _cr,
                        BLOCK_SIZE=1024,
                    )
                    self._moet_uniform_compressed = _cr > 1
                else:
                    _PREPARE_UNIFORM_DECODE_KERNEL(
                        seq_lens,
                        self.decode_seq_lens_buffer,
                        block_table,
                        self.expanded_block_table_buffer,
                        self.decode_lens_buffer,
                        num_decode_tokens,
                        max_decode_len,
                    )
                    self.decode_seq_lens_buffer[num_decode_tokens:] = 0
                    self._moet_uniform_compressed = False
                seq_lens = self.decode_seq_lens_buffer[:num_decode_tokens]
                block_table = self.expanded_block_table_buffer[:num_decode_tokens]
                decode_lens = self.decode_lens_buffer[:num_decode_tokens]
                return seq_lens, block_table, decode_lens, num_decode_tokens, False""",
                "indexer_fused_uniform_launch",
            ),
            (
                """            # For DeepseekV4 (compress_ratio > 1), the indexer KV cache stores
            # compressed tokens. Convert uncompressed seq_lens to compressed.
            if self.compress_ratio > 1:
                if seq_lens_is_buffer_view:
                    seq_lens //= self.compress_ratio""",
                """            # For DeepseekV4 (compress_ratio > 1), the indexer KV cache stores
            # compressed tokens. Convert uncompressed seq_lens to compressed.
            if getattr(self, "_moet_uniform_compressed", False):
                self._moet_uniform_compressed = False
            elif self.compress_ratio > 1:
                if seq_lens_is_buffer_view:
                    seq_lens //= self.compress_ratio""",
                "indexer_skip_floor_div",
            ),
        ],
    ),
]


def apply_one(path: Path, pairs: list[tuple[str, str, str]], check: bool) -> None:
    s = path.read_text()
    out = s
    for old, new, label in pairs:
        if new in out:
            continue
        if out.count(old) != 1:
            raise SystemExit(f"{path}: anchor '{label}' found {out.count(old)} times (expected 1)")
        out = out.replace(old, new, 1)
    if check:
        if out != s:
            raise SystemExit(f"{path}: not patched")
        return
    if out != s:
        compile(out, str(path), "exec")
        path.write_text(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for path, pairs in EDITS:
        apply_one(path, pairs, a.check)
    print("step 53 batched SWA + compressor ring + uniform decode prep:", "OK" if a.check else "patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
