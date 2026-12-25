#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M3 patcher for FlashInfer SM120 Sparse MLA dispatch.

Root cause fixed (Wave M3 Strike #1):
  FlashInfer's SM120 sparse MLA auto-dispatcher (`functional_run` ->
  `resolve_execution`) hardcodes a 64-token cutoff for `DECODE_SPLITK`
  (`sparse_mla_decode_dsv3_2_kernel`) in BOTH Python and the precompiled AOT
  `sparse_mla_sm120.so`:
    - `flashinfer/mla/_sparse_mla_sm120/_policy.py:66`: `_DECODE_MAX_TOKENS = 64`
    - `flashinfer/mla/_sparse_mla_sm120/_policy.py:436`: `decode_splitk_eligible`
    - `flashinfer/mla/_sparse_mla_sm120/_calibration.py:1693,1811`: `_PROFILE_T`
    - `flashinfer/data/csrc/sparse_mla_sm120/attention_resolve.cu:304`:
      `if (variant == 0 && m.tokens > 64) continue;` in `metadata_candidates()`

  As a result, every `C=32` DFlash2 verify batch (`T = 96..256`, `H = 8`,
  `topk = 2048`) falls back to `sparse_mla_prefill_kernel` (`PREFILL_SG`),
  which runs 1 CTA per token with NO split-K (`active_splits = 1`) and
  `L2_EVICT_FIRST = true` — causing severe SM wave-quantization penalties on
  188-SM RTX PRO 6000 Blackwell (e.g. `189–192 us` for `T = 192..256` across
  2 waves with 32–49% idle SMs, vs `95 us` for 1 wave).

  Meanwhile, the exported TVM-FFI C++ entrypoint
  `get_sparse_mla_sm120_module().sparse_mla_sm120_decode_dsv3_2`
  (`SparseMlaSm120DecodeDsv3_2` -> `resolve_attention(variant=0)`) has NO
  `tokens <= 64` limit (`0 < m.tokens <= INT_MAX / 8`), accepts exact
  `num_splits = active_splits` (eliminating 29-30 early-exit ghost splits/token,
  shrinking workspace from 64 MiB to 4-6 MiB at `T=256`, and shrinking merge
  kernel scans from 32 splits to 2-3 splits), preserves normal L2 caching
  (no `L2_EVICT_FIRST`) across DFlash2's 8 shared-context tokens/request, and
  bypasses per-layer `_functional_plan()` / `refresh_store()` CPU overhead.

Environment controls:
  - `VLLM_MOET_GLM54_FORCE_DECODE_MLA` (default `"1"`):
      - `"1"` / `"force"` / `"true"` / `"on"`: route eligible `fp8_ds_mla` calls
        (`1 <= T <= MAX_TOKENS`, `topk >= MIN_TOPK`) directly to
        `sparse_mla_sm120_decode_dsv3_2` for both single-bank (`_run_mqa_kernel`,
        78 Cycle-0 layers) and dual-bank (`_run_mqa_kernel_with_lse`, 28 Cycle-1
        prefix layers; `topk=128` window layers stay on fast `prefill_sg` by
        default).
      - `"wave"`: Graham list-scheduling wave-aware selector (only routes
        `T > 64` to split-K decode when predicted split-K decode + merge
        makespan beats `prefill_sg`'s wave-quantized makespan, skipping near-full
        SM waves like `T=176..188`).
      - `"0"` / `"false"` / `"off"`: disabled (stock `trtllm_batch_decode_with_kv_cache_mla`).
  - `VLLM_MOET_GLM54_FORCE_DECODE_MLA_MAX_TOKENS` (default `"288"`):
      Upper token bound for direct split-K decode (covers `C=32` DFlash2 `T=256`
      while leaving huge chunked-prefill batches like `T=1032..3335` on prefill).
  - `VLLM_MOET_GLM54_FORCE_DECODE_MLA_MIN_TOPK` (default `"512"`):
      Minimum `sparse_capacity` (keeps `topk=128` window banks on 9-18 us
      `prefill_sg` instead of 15-28 us decode+merge).
  - `VLLM_MOET_GLM54_FORCE_DECODE_MLA_CPB` (optional int, default unset):
      Explicit `chunks_per_block` override for live A/B sweeps.

Usage:
  python3 tools/glm54_sm120/patch_m3_mla_dispatch.py --check [--vllm-root DIR]
  python3 tools/glm54_sm120/patch_m3_mla_dispatch.py --apply [--vllm-root DIR]
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER_PREFIX = "[vllm-moet-glm54-sm120]"
MARKER = f"{MARKER_PREFIX}:m3-force-decode-mla"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    rel_path: str
    marker: str
    hunks: tuple[Hunk, ...]


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    try:
        import vllm  # type: ignore[import-not-found]

        return pathlib.Path(vllm.__file__).resolve().parent
    except ImportError:
        for cand in (
            "/usr/local/lib/python3.14/dist-packages/vllm",
            "/usr/local/lib/python3.13/dist-packages/vllm",
            "/usr/local/lib/python3.12/dist-packages/vllm",
            "/usr/local/lib/python3.11/dist-packages/vllm",
        ):
            p = pathlib.Path(cand)
            if p.is_dir():
                return p
        raise RuntimeError(
            "Could not locate vLLM package root; pass --vllm-root or set VLLM_ROOT"
        ) from None


_M3_HELPERS_BLOCK = (
    f"# {MARKER}\n"
    "import functools as _moet_functools\n"
    "import math as _moet_math\n"
    "\n"
    "_MOET_SM120_DECODE_FN = None\n"
    "_MOET_SM120_DECODE_CHECKED = False\n"
    "_MOET_SM120_SM_COUNT_CACHE: dict[int, int] = {}\n"
    "\n"
    "\n"
    "def _get_sm120_direct_decode_fn():\n"
    "    global _MOET_SM120_DECODE_FN, _MOET_SM120_DECODE_CHECKED\n"
    "    if _MOET_SM120_DECODE_CHECKED:\n"
    "        return _MOET_SM120_DECODE_FN\n"
    "    _MOET_SM120_DECODE_CHECKED = True\n"
    "    try:\n"
    "        from flashinfer.mla._sparse_mla_sm120._execution import (\n"
    "            get_sparse_mla_sm120_module,\n"
    "        )\n"
    "\n"
    "        mod = get_sparse_mla_sm120_module()\n"
    "        fn = getattr(mod, 'sparse_mla_sm120_decode_dsv3_2', None)\n"
    "        if callable(fn):\n"
    "            _MOET_SM120_DECODE_FN = fn\n"
    "    except Exception:\n"
    "        _MOET_SM120_DECODE_FN = None\n"
    "    return _MOET_SM120_DECODE_FN\n"
    "\n"
    "\n"
    "def _get_sm120_sm_count(device: torch.device) -> int:\n"
    "    dev_idx = 0 if device.index is None else int(device.index)\n"
    "    cached = _MOET_SM120_SM_COUNT_CACHE.get(dev_idx)\n"
    "    if cached is not None:\n"
    "        return cached\n"
    "    sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)\n"
    "    _MOET_SM120_SM_COUNT_CACHE[dev_idx] = sm_count\n"
    "    return sm_count\n"
    "\n"
    "\n"
    "def _resolve_sm120_v32_model_type(d_qk: int, kv_scale_format: str) -> int | None:\n"
    "    fmt = str(kv_scale_format).lower().replace('-', '_')\n"
    "    if d_qk == 576:\n"
    "        if fmt == 'arbitrary_fp32':\n"
    "            return 2  # ModelType::GLM_NSA\n"
    "        if fmt in ('auto', 'pow2_fp32'):\n"
    "            return 0  # ModelType::DSV3_2\n"
    "    elif d_qk == 512 and fmt == 'arbitrary_fp32':\n"
    "        return 3  # ModelType::GLM53_NOPE\n"
    "    return None\n"
    "\n"
    "\n"
    "def _graham_two_tier_makespan(\n"
    "    sm_count: int, n_hi: int, d_hi: float, n_lo: int, d_lo: float\n"
    ") -> float:\n"
    "    '''Exact O(1) Graham list-scheduling makespan for n_hi blocks of d_hi\n"
    "    followed by n_lo blocks of d_lo (0 < d_lo <= d_hi) on sm_count SMs.'''\n"
    "    q, r = divmod(n_hi, sm_count)\n"
    "    if r == 0:\n"
    "        return q * d_hi + ((n_lo + sm_count - 1) // sm_count) * d_lo\n"
    "    h0, c0 = q * d_hi, sm_count - r\n"
    "    h1, c1 = (q + 1) * d_hi, r\n"
    "    rem = n_lo\n"
    "    while rem > 0:\n"
    "        if abs(h1 - h0) <= 1e-12:\n"
    "            return h0 + ((rem + sm_count - 1) // sm_count) * d_lo\n"
    "        if h0 > h1:\n"
    "            h0, c0, h1, c1 = h1, c1, h0, c0\n"
    "        layers = max(1, int(_moet_math.ceil((h1 - h0 - 1e-12) / d_lo)))\n"
    "        cap = c0 * layers\n"
    "        if rem <= cap:\n"
    "            full, extra = divmod(rem, c0)\n"
    "            peak = h0 + (full + (1 if extra else 0)) * d_lo\n"
    "            return h1 if h1 >= peak else peak\n"
    "        rem -= cap\n"
    "        h0 += layers * d_lo\n"
    "        if rem >= sm_count:\n"
    "            rounds, rem = divmod(rem, sm_count)\n"
    "            h0 += rounds * d_lo\n"
    "            h1 += rounds * d_lo\n"
    "    return h1 if h1 >= h0 else h0\n"
    "\n"
    "\n"
    "@_moet_functools.lru_cache(maxsize=2048)\n"
    "def _plan_sm120_decode_cpb(\n"
    "    num_tokens: int, h_blocks: int, num_chunks: int, sm_count: int\n"
    ") -> tuple[int, int, float, float]:\n"
    "    '''Return (best_cpb, active_splits, decode_est_us, prefill_est_us).\n"
    "\n"
    "    Constants calibrated to live RTX PRO 6000 Blackwell (SM120, 188 SMs)\n"
    "    DFlash2 traces: decode c0=5.0 us, t_c=3.60 us/chunk, merge=2.0 us;\n"
    "    prefill_sg ~2.90 us/chunk + 2.7 us startup (95.5 us per 32-chunk wave).\n"
    "    Ties within 0.1 us prefer larger cpb (fewer splits & smaller scratch).\n"
    "    '''\n"
    "    c0 = 5.0\n"
    "    t_c = 3.60\n"
    "    merge_us = 2.0\n"
    "    m = num_tokens * h_blocks\n"
    "    prefill_waves = (m + sm_count - 1) // sm_count\n"
    "    prefill_us = prefill_waves * (2.7 + num_chunks * 2.90)\n"
    "    best_t = float('inf')\n"
    "    best_cpb = num_chunks\n"
    "    best_splits = 1\n"
    "    for cpb in range(1, num_chunks + 1):\n"
    "        splits = (num_chunks + cpb - 1) // cpb\n"
    "        c_last = num_chunks - (splits - 1) * cpb\n"
    "        t = (\n"
    "            _graham_two_tier_makespan(\n"
    "                sm_count,\n"
    "                m * (splits - 1),\n"
    "                c0 + cpb * t_c,\n"
    "                m,\n"
    "                c0 + c_last * t_c,\n"
    "            )\n"
    "            + merge_us\n"
    "        )\n"
    "        if t < best_t - 0.1 or (abs(t - best_t) <= 0.1 and cpb > best_cpb):\n"
    "            best_t = t\n"
    "            best_cpb = cpb\n"
    "            best_splits = splits\n"
    "    return best_cpb, best_splits, best_t, prefill_us\n"
    "\n"
    "\n"
    "def _slice_sm120_decode_workspace(\n"
    "    workspace_buffer: torch.Tensor,\n"
    "    num_tokens: int,\n"
    "    num_heads: int,\n"
    "    num_splits: int,\n"
    "    d_v: int,\n"
    "    need_dummy_lse: bool,\n"
    ") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:\n"
    "    if not workspace_buffer.is_contiguous():\n"
    "        return None\n"
    "    ws_u8 = workspace_buffer.view(torch.uint8).reshape(-1)\n"
    "    ws_bytes = ws_u8.numel()\n"
    "    base_ptr = ws_u8.data_ptr()\n"
    "    scratch_heads = 8 if num_heads == 8 else ((num_heads + 15) // 16) * 16\n"
    "\n"
    "    def _alloc(numel: int, elem_size: int, dtype: torch.dtype, off: int):\n"
    "        off += (-(base_ptr + off)) % 16\n"
    "        end = off + numel * elem_size\n"
    "        if end > ws_bytes:\n"
    "            return None, off\n"
    "        return ws_u8[off:end].view(dtype), end\n"
    "\n"
    "    mid_out, off = _alloc(\n"
    "        num_tokens * scratch_heads * num_splits * d_v, 2, torch.bfloat16, 0\n"
    "    )\n"
    "    if mid_out is None:\n"
    "        return None\n"
    "    mid_lse, off = _alloc(\n"
    "        num_tokens * scratch_heads * num_splits, 4, torch.float32, off\n"
    "    )\n"
    "    if mid_lse is None:\n"
    "        return None\n"
    "    dummy_lse = None\n"
    "    if need_dummy_lse:\n"
    "        dummy_lse_flat, off = _alloc(\n"
    "            num_tokens * num_heads, 4, torch.float32, off\n"
    "        )\n"
    "        if dummy_lse_flat is None:\n"
    "            return None\n"
    "        dummy_lse = dummy_lse_flat.view(num_tokens, num_heads)\n"
    "    return mid_out, mid_lse, dummy_lse\n"
    "\n"
    "\n"
)

_RUN_DECODE_DIRECT_METHOD = (
    "    def _maybe_run_sm120_decode_direct(\n"
    "        self,\n"
    "        q: torch.Tensor,\n"
    "        kv_cache: torch.Tensor,\n"
    "        topk_indices_physical: torch.Tensor,\n"
    "        output: torch.Tensor,\n"
    "        lse: torch.Tensor | None,\n"
    "    ) -> bool:\n"
    f"        # {MARKER}\n"
    "        mode = (\n"
    "            _moet_os.environ.get('VLLM_MOET_GLM54_FORCE_DECODE_MLA', '1')\n"
    "            .strip()\n"
    "            .lower()\n"
    "        )\n"
    "        if mode in ('0', 'false', 'off', 'no', ''):\n"
    "            return False\n"
    "        if self.kv_cache_dtype != 'fp8_ds_mla':\n"
    "            return False\n"
    "        num_tokens = int(q.shape[0])\n"
    "        if num_tokens <= 0:\n"
    "            return True\n"
    "        if not q.is_cuda or q.dtype != torch.bfloat16 or q.ndim != 3:\n"
    "            return False\n"
    "        num_heads = int(q.shape[1])\n"
    "        d_qk = int(q.shape[2])\n"
    "        if num_heads <= 0 or num_heads > 128 or self.kv_lora_rank != 512:\n"
    "            return False\n"
    "        model_type = _resolve_sm120_v32_model_type(d_qk, self.kv_scale_format)\n"
    "        if model_type is None:\n"
    "            return False\n"
    "        if (\n"
    "            topk_indices_physical.ndim != 2\n"
    "            or topk_indices_physical.dtype != torch.int32\n"
    "            or int(topk_indices_physical.shape[0]) != num_tokens\n"
    "        ):\n"
    "            return False\n"
    "        sparse_capacity = int(topk_indices_physical.shape[1])\n"
    "        if sparse_capacity <= 0:\n"
    "            return False\n"
    "        min_topk = int(\n"
    "            _moet_os.environ.get('VLLM_MOET_GLM54_FORCE_DECODE_MLA_MIN_TOPK', '512')\n"
    "        )\n"
    "        if sparse_capacity < min_topk:\n"
    "            return False\n"
    "        max_tokens = int(\n"
    "            _moet_os.environ.get('VLLM_MOET_GLM54_FORCE_DECODE_MLA_MAX_TOKENS', '288')\n"
    "        )\n"
    "        if num_tokens > max_tokens:\n"
    "            return False\n"
    "        decode_fn = _get_sm120_direct_decode_fn()\n"
    "        if decode_fn is None:\n"
    "            return False\n"
    "        kv_u8 = kv_cache.view(torch.uint8)\n"
    "        if (\n"
    "            kv_u8.ndim not in (2, 3, 4)\n"
    "            or kv_u8.stride(-1) != 1\n"
    "            or (kv_u8.data_ptr() & 15) != 0\n"
    "            or (kv_u8.stride(0) & 15) != 0\n"
    "        ):\n"
    "            return False\n"
    "        num_chunks = (sparse_capacity + 63) // 64\n"
    "        h_blocks = (num_heads + 15) // 16\n"
    "        sm_count = _get_sm120_sm_count(q.device)\n"
    "        cpb, active_splits, dec_us, pf_us = _plan_sm120_decode_cpb(\n"
    "            num_tokens, h_blocks, num_chunks, sm_count\n"
    "        )\n"
    "        if mode == 'wave' and num_tokens > 64 and dec_us >= pf_us:\n"
    "            return False\n"
    "        cpb_env = _moet_os.environ.get('VLLM_MOET_GLM54_FORCE_DECODE_MLA_CPB', '').strip()\n"
    "        if cpb_env:\n"
    "            cpb = max(1, min(num_chunks, int(cpb_env)))\n"
    "            active_splits = (num_chunks + cpb - 1) // cpb\n"
    "        if self._workspace_buffer is None:\n"
    "            self._workspace_buffer = _get_workspace_buffer(q.device)\n"
    "        ws = _slice_sm120_decode_workspace(\n"
    "            self._workspace_buffer,\n"
    "            num_tokens,\n"
    "            num_heads,\n"
    "            active_splits,\n"
    "            self.kv_lora_rank,\n"
    "            need_dummy_lse=(lse is None),\n"
    "        )\n"
    "        if ws is None:\n"
    "            return False\n"
    "        mid_out, mid_lse, dummy_lse = ws\n"
    "        out_lse = dummy_lse if lse is None else lse\n"
    "        if out_lse.ndim != 2 or out_lse.stride(-1) != 1 or out_lse.stride(0) < num_heads:\n"
    "            return False\n"
    "        q_in = q if (q.is_contiguous() and (q.data_ptr() & 15) == 0) else q.contiguous()\n"
    "        idx_in = (\n"
    "            topk_indices_physical\n"
    "            if (\n"
    "                topk_indices_physical.stride(-1) == 1\n"
    "                and topk_indices_physical.stride(0) >= sparse_capacity\n"
    "            )\n"
    "            else topk_indices_physical.contiguous()\n"
    "        )\n"
    "        # Preserves exact lse_scale=1.0 (base-2) matching trtllm_batch_decode_with_kv_cache_mla.\n"
    "        decode_fn(\n"
    "            q_in,\n"
    "            kv_u8,\n"
    "            idx_in,\n"
    "            mid_out,\n"
    "            mid_lse,\n"
    "            output,\n"
    "            out_lse,\n"
    "            int(active_splits),\n"
    "            float(self.scale),\n"
    "            None,\n"
    "            None,\n"
    "            int(model_type),\n"
    "            int(cpb),\n"
    "            1.0,\n"
    "        )\n"
    "        return True\n"
    "\n"
)


PATCH_M3_MLA_DISPATCH = FilePatch(
    rel_path="v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
    marker=MARKER,
    hunks=(
        Hunk(
            name="add_sm120_direct_decode_helpers",
            old=(
                "def _kv_scale_format_for_model(model_type: str | None) -> str:\n"
                '    if model_type is not None and model_type.startswith("glm"):\n'
                '        return "arbitrary_fp32"\n'
                '    return "pow2_fp32"\n'
            ),
            new=(
                _M3_HELPERS_BLOCK
                + "def _kv_scale_format_for_model(model_type: str | None) -> str:\n"
                '    if model_type is not None and model_type.startswith("glm"):\n'
                '        return "arbitrary_fp32"\n'
                '    return "pow2_fp32"\n'
            ),
        ),
        Hunk(
            name="wire_direct_decode_into_run_mqa_kernel_with_lse",
            old=(
                "    def _run_mqa_kernel_with_lse(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        topk_indices_physical: torch.Tensor,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        num_actual_toks = q.shape[0]\n"
                "        output = q.new_empty(\n"
                "            (num_actual_toks, self.num_heads, self.kv_lora_rank),\n"
                "            dtype=q.dtype,\n"
                "        )\n"
                "        lse = q.new_empty(\n"
                "            (num_actual_toks, self.num_heads), dtype=torch.float32\n"
                "        )\n"
                "        if self._workspace_buffer is None:\n"
                "            self._workspace_buffer = _get_workspace_buffer(q.device)\n"
                "        from vllm.utils.flashinfer import (\n"
                "            flashinfer_trtllm_batch_decode_with_kv_cache_mla,\n"
                "        )\n"
            ),
            new=(
                _RUN_DECODE_DIRECT_METHOD
                + "    def _run_mqa_kernel_with_lse(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        topk_indices_physical: torch.Tensor,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        num_actual_toks = q.shape[0]\n"
                "        output = q.new_empty(\n"
                "            (num_actual_toks, self.num_heads, self.kv_lora_rank),\n"
                "            dtype=q.dtype,\n"
                "        )\n"
                "        lse = q.new_empty(\n"
                "            (num_actual_toks, self.num_heads), dtype=torch.float32\n"
                "        )\n"
                "        if self._workspace_buffer is None:\n"
                "            self._workspace_buffer = _get_workspace_buffer(q.device)\n"
                "        if self._maybe_run_sm120_decode_direct(\n"
                "            q, kv_cache, topk_indices_physical, output, lse\n"
                "        ):\n"
                "            return output, lse\n"
                "        from vllm.utils.flashinfer import (\n"
                "            flashinfer_trtllm_batch_decode_with_kv_cache_mla,\n"
                "        )\n"
            ),
        ),
        Hunk(
            name="wire_direct_decode_into_run_mqa_kernel",
            old=(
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
            ),
            new=(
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
                "        if self._maybe_run_sm120_decode_direct(\n"
                "            q, kv_cache, topk_indices_physical, output, None\n"
                "        ):\n"
                "            return output\n"
                "\n"
                "        from vllm.utils.flashinfer import (\n"
                "            flashinfer_trtllm_batch_decode_with_kv_cache_mla,\n"
                "        )\n"
            ),
        ),
    ),
)


def apply_file_patch(
    vllm_root: pathlib.Path,
    fp: FilePatch,
    *,
    apply: bool,
) -> str:
    path = vllm_root / fp.rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Target vLLM file not found: {path}")

    src = path.read_text(encoding="utf-8")
    if fp.marker in src:
        compile(ast.parse(src, filename=str(path)), str(path), "exec")
        return "already-patched"

    out = src
    for hunk in fp.hunks:
        count = out.count(hunk.old)
        if count != 1:
            raise AssertionError(
                f"Anchor mismatch in {fp.rel_path} [{hunk.name}]: "
                f"found {count} matches (expected 1)\n--- anchor ---\n{hunk.old[:280]}"
            )
        out = out.replace(hunk.old, hunk.new, 1)

    if fp.marker not in out:
        raise AssertionError(f"Marker {fp.marker!r} missing after patching {fp.rel_path}")
    compile(ast.parse(out, filename=str(path)), str(path), "exec")

    if apply:
        path.write_text(out, encoding="utf-8")
        return "patched"
    return "would-patch"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Anchored, idempotent M3 SM120 FlashInfer sparse MLA dispatch patcher "
            "(kills T>64 sparse_mla_prefill_kernel trap via direct decode_dsv3_2)."
        )
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify anchors without modifying files")
    mode.add_argument("--apply", action="store_true", help="Apply patch in place with AST check")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None, help="Path to vllm package root")
    args = ap.parse_args(argv)

    vllm_root = discover_vllm_root(args.vllm_root)
    status = apply_file_patch(vllm_root, PATCH_M3_MLA_DISPATCH, apply=args.apply)
    mode_tag = "apply" if args.apply else "check"
    print(f"[{mode_tag}] {PATCH_M3_MLA_DISPATCH.rel_path}: {status}")
    print(f"patch_m3_mla_dispatch ({mode_tag}): 1 file ({status}=1)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
