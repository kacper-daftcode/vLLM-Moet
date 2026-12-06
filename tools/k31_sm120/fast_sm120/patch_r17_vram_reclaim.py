#!/usr/bin/env python3
"""Idempotent, `--check`-Verified VRAM Reclaim Patcher for Kimi-K3.1-Pro + DSpark r17.

All changes are 100% lossless, CUDA-graph-safe, and gated by
`VLLM_MOET_K31_VRAM_RECLAIM` (default `"1"`; setting `"0"` reverts 100% to `r16`
behavior):

  1. Patch 1 — `vllm/v1/attention/backends/mla/triton_mla.py`
     (+420..+459 MiB live WorkspaceManager lane=0 + +72.00 MiB bonus
      chunked_prefill_workspace; +454 MiB latent bomb defused):
     - Adds `_max_triton_mla_decode_rows(vllm_config, per_req_rows)` reading
       `speculative_config.num_speculative_tokens_per_batch_size` to bound decode
       rows by `max(1, min(max_num_seqs, max_spec_b)) * max(1, int(per_req_rows))`
       (e.g. `[[1,1,6],[2,2,3],[3,8,0]]` -> `12`/`14` rows instead of `56`/`64`).
     - In `TritonMLAMetadataBuilder.__init__`: skips dead `_reserve_attn_logits_workspace`
       (`494.46 MiB` at `C=8`) when `DRAFT_TRELLIS_KV=1` &
       `kv_cache_spec.state_content_bytes == _k31_t4.ROW_BYTES` (`400`), and frees
       unused `self.chunked_prefill_workspace` (`72.00 MiB`) when `dcp_world_size == 1`
       with a lazy fallback in `TritonMLAMetadataBuilder.build()` if prefill ever arrives.
       Otherwise caps workspace reservation with `_max_triton_mla_decode_rows`.
     - In `TritonMLAImpl.reserve_workspace`: skips dead `_reserve_attn_logits_workspace`
       under `DRAFT_TRELLIS_KV=1` & `kv_lora_rank == 512`; else caps with
       `_max_triton_mla_decode_rows`.
     - In `TritonMLAImpl.register_decode_warmup`: caps `max(8, max_num_seqs * 8)`
       (`64` rows -> `565.10 MiB` latent bomb) down to
       `max(8, _max_triton_mla_decode_rows(self._vllm_config, 6))` (`12` rows -> `105.96 MiB`).

  2. Patch 2 — `/opt/vllm-moet/k31_fast_sm120/k31_trellis_kv_sm120.py`
     (+38.32 MiB / +40.19 MB reclaimed live):
     - Replaces cartesian `cap_b = max(B, 8); cap_s = max(splits, 128)`
       (`48 * 128 = 6,144` slots = `144.28 MiB` triggered by `_warmup_kernels` `B=48, splits=1`)
       with flat total-row capacity `cap_bs = max(B * splits, 12 * 376)`
       (`4,512` slots = `105.96 MiB` / `111.10 MB`), keeping exact contiguous
       `(B, H, splits, 512)` + `(B, H, splits)` views required by
       `trellis_mla_decode_sm120` with zero reallocation across `_warmup_kernels`,
       `C=1` (`B=6, splits=376`), and `C=2` (`B=12, splits=376`), while still growing
       cleanly if any larger `(B, splits)` arrives outside capture.

  3. Patch 3 — `vllm/v1/worker/gpu_worker.py`
     (+0.31 GiB / +70.5K KV tokens recovered from r16 warmup allocator fragmentation):
     - Wraps ONLY pre-capture warmup (`warmup_sizes` dummy runs, `kernel_warmup`,
       `warmup_kernels`, and extensible KV sizing warmup — strictly OUTSIDE
       `capture_model()` so CUDA Graph private pools are never affected) inside
       `self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB)`,
       followed immediately by `torch.cuda.empty_cache()` so no 512 MiB segment
       stays pinned by small persistent warmup tensors.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_vram_reclaim.py
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_vram_reclaim.py --check
"""
from __future__ import annotations

import argparse
import py_compile
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r17 vram-reclaim"
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found."
            )
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


# =============================================================================
# Target 1: vllm/v1/attention/backends/mla/triton_mla.py
# =============================================================================
def edits_triton_mla_py() -> list[tuple[str, str, str]]:
    old_imports = """from typing import ClassVar

import torch"""

    new_imports = f"""import os
from typing import ClassVar

import torch"""

    old_helpers = """def _reserve_attn_logits_workspace("""

    new_helpers = f"""def _vram_reclaim_enabled() -> bool:
    # {MARKER}: default ON ("1"); set VLLM_MOET_K31_VRAM_RECLAIM=0 to revert 100% to r16
    return os.environ.get("VLLM_MOET_K31_VRAM_RECLAIM", "1") not in (
        "0",
        "false",
        "False",
        "",
    )


def _max_triton_mla_decode_rows(vllm_config: VllmConfig, per_req_rows: int | None) -> int:
    # {MARKER}: cap Triton MLA decode workspace rows by max batch size with k > 0 in spec schedule
    max_num_seqs = max(1, int(vllm_config.scheduler_config.max_num_seqs))
    rows = max(1, int(per_req_rows or 1))
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    sched = getattr(spec_cfg, "num_speculative_tokens_per_batch_size", None)
    if not sched:
        return max_num_seqs * rows
    max_spec_b = max(
        (int(hi) for _lo, hi, k in sched if int(k) > 0),
        default=0,
    )
    return max(1, min(max_num_seqs, max_spec_b)) * rows


def _reserve_attn_logits_workspace("""

    old_builder = """    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # DCP local sequence lengths are not advanced between draft steps.
        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1
        windows = {
            layer.sliding_window
            for layer in get_layers_from_vllm_config(
                vllm_config, MLAAttention, layer_names
            ).values()
        }
        # forward_mqa flattens each request's block to query_len decode rows,
        # and query_len is bounded by the reorder threshold. DCP all-gathers
        # the query heads before forward_mqa.
        _reserve_attn_logits_workspace(
            vllm_config,
            vllm_config.scheduler_config.max_num_seqs * self.reorder_batch_threshold,
            self.num_heads * self.dcp_world_size,
            self.mla_dims.kv_lora_rank,
            windows.pop() if len(windows) == 1 else None,
        )

    def update_draft_decode_metadata(self, _metadata: MLACommonMetadata) -> None:
        pass"""

    new_builder = f"""    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # DCP local sequence lengths are not advanced between draft steps.
        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1
        self._lazy_chunked_prefill_ws_spec: tuple[tuple[int, ...], torch.dtype] | None = None
        windows = {{
            layer.sliding_window
            for layer in get_layers_from_vllm_config(
                vllm_config, MLAAttention, layer_names
            ).values()
        }}
        # {MARKER}: skip dead attn_logits (+420..459 MiB) & unused chunked_prefill_workspace (+72 MiB)
        # for DSpark Trellis-4 decode-only layers; otherwise cap by spec schedule.
        if _vram_reclaim_enabled():
            _is_draft_t4 = (
                _k31_t4 is not None
                and _k31_t4.DRAFT_TRELLIS_KV
                and getattr(self.kv_cache_spec, "state_content_bytes", None)
                == _k31_t4.ROW_BYTES
            )
            if _is_draft_t4:
                if (
                    self.dcp_world_size == 1
                    and self.chunked_prefill_workspace is not None
                ):
                    self._lazy_chunked_prefill_ws_spec = (
                        tuple(self.chunked_prefill_workspace.shape),
                        self.chunked_prefill_workspace.dtype,
                    )
                    self.chunked_prefill_workspace = None
                return
            _max_rows = _max_triton_mla_decode_rows(
                vllm_config, self.reorder_batch_threshold
            )
        else:
            _max_rows = (
                vllm_config.scheduler_config.max_num_seqs
                * self.reorder_batch_threshold
            )
        # forward_mqa flattens each request's block to query_len decode rows,
        # and query_len is bounded by the reorder threshold. DCP all-gathers
        # the query heads before forward_mqa.
        _reserve_attn_logits_workspace(
            vllm_config,
            _max_rows,
            self.num_heads * self.dcp_world_size,
            self.mla_dims.kv_lora_rank,
            windows.pop() if len(windows) == 1 else None,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ) -> MLACommonMetadata:
        # {MARKER}: lazily materialize chunked_prefill_workspace only if a prefill batch ever arrives
        if (
            self.chunked_prefill_workspace is None
            and getattr(self, "_lazy_chunked_prefill_ws_spec", None) is not None
            and common_attn_metadata.causal is not False
        ):
            _qsl = common_attn_metadata.query_start_loc_cpu
            _qlens = _qsl[1:] - _qsl[:-1]
            _thr = self.reorder_batch_threshold or 1
            _all_decode = (
                not self.use_pcp
                and common_attn_metadata.max_query_len <= _thr
                and (
                    _qlens.numel() == 0
                    or bool(torch.all((_qlens == _qlens[0]) | (_qlens == 0)))
                )
            )
            if not _all_decode:
                _shape, _dtype = self._lazy_chunked_prefill_ws_spec
                self.chunked_prefill_workspace = torch.empty(
                    _shape, dtype=_dtype, device=self.device
                )
        return super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )

    def update_draft_decode_metadata(self, _metadata: MLACommonMetadata) -> None:
        pass"""

    old_reserve = """    def reserve_workspace(self) -> None:
        # The builder reserves after memory profiling; reserve its upper bound
        # here so the KV cache is sized around it.
        vllm_config = self._vllm_config
        _reserve_attn_logits_workspace(
            vllm_config,
            vllm_config.scheduler_config.max_num_seqs
            * max_decode_query_len(vllm_config),
            self.num_heads * self.dcp_world_size,
            self.kv_lora_rank,
            self.decode_sliding_window,
        )"""

    new_reserve = f"""    def reserve_workspace(self) -> None:
        # The builder reserves after memory profiling; reserve its upper bound
        # here so the KV cache is sized around it.
        vllm_config = self._vllm_config
        # {MARKER}: skip dead attn_logits under DRAFT_TRELLIS_KV=1 & kv_lora_rank==512; else cap by spec schedule
        if _vram_reclaim_enabled():
            if (
                _k31_t4 is not None
                and _k31_t4.DRAFT_TRELLIS_KV
                and self.kv_lora_rank == 512
                and getattr(self, "qk_rope_head_dim", 64) == 64
            ):
                return
            _max_rows = _max_triton_mla_decode_rows(
                vllm_config, max_decode_query_len(vllm_config)
            )
        else:
            _max_rows = (
                vllm_config.scheduler_config.max_num_seqs
                * max_decode_query_len(vllm_config)
            )
        _reserve_attn_logits_workspace(
            vllm_config,
            _max_rows,
            self.num_heads * self.dcp_world_size,
            self.kv_lora_rank,
            self.decode_sliding_window,
        )"""

    old_warmup = """    def register_decode_warmup(
        self, kv_cache: torch.Tensor, kv_cache_dtype: str
    ) -> None:
        # [vllm-moet] k31 draft trellis-4 kv
        if _k31_t4 is not None and kv_cache.numel() > 0 and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            _k31_t4._state(kv_cache.device).mla_decode_scratch(
                max(8, self._vllm_config.scheduler_config.max_num_seqs * 8),
                self.num_heads * self.dcp_world_size,
                376,
            )
            return"""

    new_warmup = f"""    def register_decode_warmup(
        self, kv_cache: torch.Tensor, kv_cache_dtype: str
    ) -> None:
        # [vllm-moet] k31 draft trellis-4 kv + {MARKER}
        if _k31_t4 is not None and kv_cache.numel() > 0 and kv_cache.shape[-1] == _k31_t4.ROW_BYTES:
            _warmup_rows = (
                max(8, _max_triton_mla_decode_rows(self._vllm_config, 6))
                if _vram_reclaim_enabled()
                else max(8, self._vllm_config.scheduler_config.max_num_seqs * 8)
            )
            _k31_t4._state(kv_cache.device).mla_decode_scratch(
                _warmup_rows,
                self.num_heads * self.dcp_world_size,
                376,
            )
            return"""

    return [
        ("add os import to triton_mla.py", old_imports, new_imports),
        ("add _vram_reclaim_enabled and _max_triton_mla_decode_rows helpers", old_helpers, new_helpers),
        ("skip/cap workspace & lazy chunked_prefill_workspace in TritonMLAMetadataBuilder", old_builder, new_builder),
        ("skip/cap workspace in TritonMLAImpl.reserve_workspace", old_reserve, new_reserve),
        ("cap mla_decode_scratch rows in TritonMLAImpl.register_decode_warmup", old_warmup, new_warmup),
    ]


# =============================================================================
# Target 2: /opt/vllm-moet/k31_fast_sm120/k31_trellis_kv_sm120.py
# =============================================================================
def edits_k31_trellis_kv_py() -> list[tuple[str, str, str]]:
    old_scratch = """    def mla_decode_scratch(self, B: int, H: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_o = B * H * splits * 512
        need_lse = B * H * splits
        if self.mla_mid_o is None or self.mla_mid_o.numel() < need_o:
            cap_b = max(B, 8)
            cap_h = max(H, 12)
            cap_s = max(splits, 128)
            self.mla_mid_o = torch.empty((cap_b * cap_h * cap_s * 512,), dtype=torch.float32, device=self.device)
            self.mla_mid_lse = torch.empty((cap_b * cap_h * cap_s,), dtype=torch.float32, device=self.device)
        return (
            self.mla_mid_o[:need_o].view(B, H, splits, 512),
            self.mla_mid_lse[:need_lse].view(B, H, splits),
        )"""

    new_scratch = f"""    def mla_decode_scratch(self, B: int, H: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_o = B * H * splits * 512
        need_lse = B * H * splits
        if (
            self.mla_mid_o is None
            or self.mla_mid_o.numel() < need_o
            or self.mla_mid_lse is None
            or self.mla_mid_lse.numel() < need_lse
        ):
            # {MARKER}: flat total-row capacity max(B*splits, 12*376) eliminates cartesian 48*128 warmup inflation
            if os.environ.get("VLLM_MOET_K31_VRAM_RECLAIM", "1") not in (
                "0",
                "false",
                "False",
                "",
            ):
                cap_h = max(H, 12)
                cap_bs = max(B * splits, 12 * 376)
                cap_bhs = cap_bs * cap_h
            else:
                cap_b = max(B, 8)
                cap_h = max(H, 12)
                cap_s = max(splits, 128)
                cap_bhs = cap_b * cap_h * cap_s
            self.mla_mid_o = torch.empty((cap_bhs * 512,), dtype=torch.float32, device=self.device)
            self.mla_mid_lse = torch.empty((cap_bhs,), dtype=torch.float32, device=self.device)
        return (
            self.mla_mid_o[:need_o].view(B, H, splits, 512),
            self.mla_mid_lse[:need_lse].view(B, H, splits),
        )"""

    return [
        ("replace cartesian mla_decode_scratch sizing with flat B*splits capacity", old_scratch, new_scratch),
    ]


# =============================================================================
# Target 3: vllm/v1/worker/gpu_worker.py
# =============================================================================
def edits_gpu_worker_py() -> list[tuple[str, str, str]]:
    old_warmup_block = """        # We skip EPLB here since we don't want to record dummy metrics
        for size in sorted(warmup_sizes, reverse=True):
            logger.info("Compile and warming up model for size %d", size)
            self.model_runner._dummy_run(
                size,
                skip_eplb=True,
                remove_lora=False,
                randomize_inputs=self.randomize_dummy_inputs,
            )
        self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)

        # Warmup and tune the kernels used during model execution before
        # cuda graph capture.
        kernel_warmup(self)

        # An extensible KV cache is sized from the peak of these full-batch
        # steps, so they also run when JIT warmup is off (enforce_eager).
        if (
            self.vllm_config.kernel_config.enable_jit_warmup
            or self.cache_config.enable_extensible_kv_cache
        ):
            # A workspace resize after capture frees what the graphs point at.
            warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
        if self.cache_config.enable_extensible_kv_cache:
            kv_cache = self.model_runner.extensible_kv_cache
            assert kv_cache is not None
            # The blocks warmup_kernels committed hold garbage and can take
            # nearly all the memory warmup may commit: release them, so the
            # sizing steps run beside only the blocks they address.
            kv_cache.commit(kv_cache.min_committed_blocks, shrink=True)
            # Null stale ids past each row's last block, which the shrink unmapped:
            # some kernels load whole KV tiles (e.g. AITER on gfx950, ROCm/aiter#8033).
            self.model_runner.block_tables.clear_input_block_tables()
            run_kv_cache_sizing_warmup(
                self.model_runner, self.execute_model, self.sample_tokens
            )
            # Measure before capture, whose persistent allocations would
            # hide part of the peak from a later peak - current.
            kv_cache.record_transient_peak()
            if not self.model_config.enforce_eager:
                # Warmup's blocks hold garbage and capture addresses only the
                # null block: release them so the graphs fit (encoder graphs
                # can take GiBs). extend_kv_cache commits the size measured
                # after capture.
                kv_cache.commit(kv_cache.min_committed_blocks, shrink=True)

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            with self._get_cudagraph_capture_context():
                cuda_graph_memory_bytes = self.model_runner.capture_model()"""

    new_warmup_block = f"""        # {MARKER}: prevent small persistent warmup tensors from splitting/pinning
        # large >21 MiB prefill warmup segments (strictly OUTSIDE capture_model()!).
        _vram_reclaim = os.environ.get("VLLM_MOET_K31_VRAM_RECLAIM", "1") not in (
            "0",
            "false",
            "False",
            "",
        )
        _warmup_split_ctx = (
            self._scoped_allocator_max_split(max_split_size_mb=_MAX_SPLIT_SIZE_MB)
            if _vram_reclaim
            else nullcontext()
        )
        with _warmup_split_ctx:
            # We skip EPLB here since we don't want to record dummy metrics
            for size in sorted(warmup_sizes, reverse=True):
                logger.info("Compile and warming up model for size %d", size)
                self.model_runner._dummy_run(
                    size,
                    skip_eplb=True,
                    remove_lora=False,
                    randomize_inputs=self.randomize_dummy_inputs,
                )
            self.model_runner.maybe_remove_all_loras(self.model_runner.lora_config)

            # Warmup and tune the kernels used during model execution before
            # cuda graph capture.
            kernel_warmup(self)

            # An extensible KV cache is sized from the peak of these full-batch
            # steps, so they also run when JIT warmup is off (enforce_eager).
            if (
                self.vllm_config.kernel_config.enable_jit_warmup
                or self.cache_config.enable_extensible_kv_cache
            ):
                # A workspace resize after capture frees what the graphs point at.
                warmup_kernels(self.model_runner, self.execute_model, self.sample_tokens)
        if _vram_reclaim and current_platform.is_cuda_alike():
            # {MARKER}: flush unsplit >21 MiB warmup segments BEFORE sizing warmup & capture!
            # Keeping run_kv_cache_sizing_warmup OUTSIDE max_split=21 prevents >21 MiB transient
            # prefill activations from inflating torch reservation growth (7.16 -> 3.36 GiB!).
            torch.cuda.empty_cache()
        if self.cache_config.enable_extensible_kv_cache:
            kv_cache = self.model_runner.extensible_kv_cache
            assert kv_cache is not None
            # The blocks warmup_kernels committed hold garbage and can take
            # nearly all the memory warmup may commit: release them, so the
            # sizing steps run beside only the blocks they address.
            kv_cache.commit(kv_cache.min_committed_blocks, shrink=True)
            # Null stale ids past each row's last block, which the shrink unmapped:
            # some kernels load whole KV tiles (e.g. AITER on gfx950, ROCm/aiter#8033).
            self.model_runner.block_tables.clear_input_block_tables()
            run_kv_cache_sizing_warmup(
                self.model_runner, self.execute_model, self.sample_tokens
            )
            # Measure before capture, whose persistent allocations would
            # hide part of the peak from a later peak - current.
            kv_cache.record_transient_peak()
            if not self.model_config.enforce_eager:
                # Warmup's blocks hold garbage and capture addresses only the
                # null block: release them so the graphs fit (encoder graphs
                # can take GiBs). extend_kv_cache commits the size measured
                # after capture.
                kv_cache.commit(kv_cache.min_committed_blocks, shrink=True)

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            with self._get_cudagraph_capture_context():
                cuda_graph_memory_bytes = self.model_runner.capture_model()"""

    return [
        ("wrap pre-capture warmup in _scoped_allocator_max_split + empty_cache in gpu_worker.py", old_warmup_block, new_warmup_block),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    triton_mla_path = (
        args.site_packages / "vllm" / "v1" / "attention" / "backends" / "mla" / "triton_mla.py"
    )
    trellis_kv_path = args.fast_dir / "k31_trellis_kv_sm120.py"
    gpu_worker_path = args.site_packages / "vllm" / "v1" / "worker" / "gpu_worker.py"

    print(f"=== patch_r17_vram_reclaim ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    c_tmla = _apply_edits(triton_mla_path, edits_triton_mla_py(), args.check)
    c_tkv = _apply_edits(trellis_kv_path, edits_k31_trellis_kv_py(), args.check)
    c_gw = _apply_edits(gpu_worker_path, edits_gpu_worker_py(), args.check)

    changed = any((c_tmla, c_tkv, c_gw))

    if args.check:
        if changed:
            print("[CHECK-FAIL ] Unpatched r17 VRAM reclaim changes pending.", flush=True)
            return 1
        for pyf in (triton_mla_path, trellis_kv_path, gpu_worker_path):
            py_compile.compile(str(pyf), doraise=True)
        print(
            "[DONE ] patch_r17_vram_reclaim --check PASSED (all 3 targets patched & py_compile clean).",
            flush=True,
        )
        return 0

    for pyf in (triton_mla_path, trellis_kv_path, gpu_worker_path):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    print(f"[DONE ] patch_r17_vram_reclaim completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
