#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent vLLM PR #77220 (f7cfc345b9) SM120 patcher for GLM-5.4.

Fixes all six verified SM120 integration traps in upstream PR #77220:

  1. mxfp8      Native SM120 MXFP8 (QMMA.SF.16832) + Marlin MoE guard:
                - `transformers_utils/model_arch_config_convertor.py`: skip the
                  `quant_method: "mxfp8" -> "fp8"` DeepGEMM rewrite on `sm_120` so
                  dense/MLA/shared MXFP8 weights load via `ModelOptMxFp8Config` +
                  `remap_mxfp8_scales` -> native SM120 `FlashInferCutlassMxfp8LinearKernel`
                  / `B12xMxfp8LinearKernel`.
                - `model_executor/kernels/linear/__init__.py`: prioritize
                  `B12xMxfp8LinearKernel` ahead of `MarlinMxfp8LinearKernel`.
                - `model_executor/layers/fused_moe/oracle/mxfp8.py`: guard against
                  silent W8A16 `Fp8MoeBackend.MARLIN` fallback on `sm_120` unless
                  explicitly enabled via `VLLM_MOET_GLM54_ALLOW_MARLIN_MOE=1`.

  2. mla_sm120  SM120 Dual-Bank Sparse MLA + KV Dtypes + Indexer:
                - `model_executor/models/config.py`: lift `FLASHINFER_MLA_SPARSE_SM120`
                  ban in `GlmLoopForCausalLMConfig`, auto-select it on `sm_120`, and
                  allow `fp8_ds_mla`, `nvfp4_ds_mla`, and `trellis_mla`.
                - `v1/attention/backends/mla/flashinfer_mla_sparse.py` and
                  `v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py`: enable
                  `sliding_window != None`, `nvfp4_ds_mla` (352 B) and `trellis_mla`
                  (400 B), `prepare_sparse_bank` / `forward_sparse_bank`, and
                  single-launch fused dual-bank dispatch (`glm54_dualbank_mla_sm120`).
                - `models/glm_loop/nvidia/attention.py` and `model.py`: recognize
                  `FlashInferMLASparseSM120Impl` + `B12xMxfp8LinearKernel`, wire
                  single-launch dual-bank MLA and optional fused damp-gate boundary
                  (`glm54_loop_boundary_sm120`).
                - `v1/attention/backends/mla/indexer.py`: enable SM120 flattened
                  device query lens and `VLLM_TQ_INDEXER_PREFILL_FACTOR` scaling.

  3. idx_split  GLM-5.4 `IDX_SPLIT` 21/21 trunk coverage + MTP exclusion:
                - `model_executor/layers/sparse_attn_indexer.py`: replace
                  `len(_tq_idxsplit_layers[buf.data_ptr()]) <= 1` with explicit MTP
                  prefix exclusion (`".mtp_block." in prefix`) and a unified trunk
                  self-check accumulator key so ALL 7 Cycle-0 loop indexers
                  (`26, 30, 34, 38, 42, 46, 50`) execute `IDX_SPLIT` instead of
                  silently bypassing, plus optional `glm54_dsa_indexer_topk_sm120`
                  dispatch.

  4. tq_fair    Anchored Dec-16 `TQ_FAIR` scheduler (`SRPT + 1/8 anti-starve +
                zero-copy prefill re-entry` on `num_output_tokens == 0`):
                - `v1/core/sched/scheduler.py`: `VLLM_TQ_FAIR_PREFILL_SHARE`,
                  `VLLM_TQ_FAIR_PREFILL_CHUNK` (>= 512 keeps `x4c-ws8-v3` active),
                  and `VLLM_TQ_FAIR_SHORT_TOKENS`.

  5. kv_offload Anchored NUMA-local single-mmap CPU KV offload:
                - `v1/kv_offload/cpu/gpu_worker.py`: `_TqSingleMmapOffloadRegion`
                  with GPU-local NUMA affinity, opt-in `VLLM_MOET_HOST_2M_PTE=vmm`,
                  fail-closed refusal of `uvm`, and cross-process `flock`
                  rank-ordered `cudaHostRegister`.
                - `distributed/kv_transfer/kv_connector/v1/offloading/config.py`:
                  SWA-128 Cycle-1 exclusion from CPU KV offload
                  (`VLLM_MOET_OFFLOAD_EXCLUDE_SWA=1`).

  6. dflash2    DFlash2 SM120 dynamic-K, multimodal decode passthrough, and
                EXL3 `WIDE_MAX_ROWS` fail-closed guard:
                - `v1/worker/gpu/spec_decode/dflash/{cudagraph,speculator}.py` and
                  `v1/worker/gpu/spec_decode/dflash2/speculator.py`: dynamic-K
                  (`VLLM_MOET_GLM54_DFLASH_K`), multimodal text-decode passthrough
                  (`VLLM_MOET_DFLASH_ALLOW_MM_DECODE=1`), and fail-closed
                  `MAX_SEQS * (1 + K) * 2 <= WIDE_MAX_ROWS` envelope validation.

Usage:
  python3 tools/glm54_sm120/patch_glm54_sm120.py --check [--vllm-root DIR]
  python3 tools/glm54_sm120/patch_glm54_sm120.py --apply [--vllm-root DIR]
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER_PREFIX = "[vllm-moet-glm54-sm120]"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    group: str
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
            "/usr/local/lib/python3.12/dist-packages/vllm",
            "/usr/local/lib/python3.13/dist-packages/vllm",
            "/usr/local/lib/python3.11/dist-packages/vllm",
        ):
            p = pathlib.Path(cand)
            if p.is_dir():
                return p
        raise RuntimeError(
            "Could not locate vLLM package root; pass --vllm-root or set VLLM_ROOT"
        ) from None


# ==============================================================================
# Trap 1: MXFP8 on SM120 (native QMMA.SF.16832 + B12x priority + Marlin guard)
# ==============================================================================

TRAP1_CONVERTOR = FilePatch(
    group="mxfp8",
    rel_path="transformers_utils/model_arch_config_convertor.py",
    marker=f"{MARKER_PREFIX}:mxfp8-convertor",
    hunks=(
        Hunk(
            name="skip_mxfp8_to_fp8_rewrite_on_sm120",
            old=(
                "class GlmLoopModelArchConfigConvertor(ModelArchConfigConvertorBase):\n"
                "    def get_quantization_config(self):\n"
                "        quant_cfg = super().get_quantization_config()\n"
                "        if (\n"
                "            quant_cfg is not None\n"
                '            and quant_cfg.get("quant_method") == "mxfp8"\n'
                '            and quant_cfg.get("weight_block_size") is not None\n'
                "        ):\n"
                "            # The block-FP8 schema selects DeepGEMM and validates 1x32 scales.\n"
                "            # Plain MXFP8 metadata uses the native ModelOpt loader instead.\n"
                '            quant_cfg = {**quant_cfg, "quant_method": "fp8"}\n'
                "        return quant_cfg\n"
            ),
            new=(
                "class GlmLoopModelArchConfigConvertor(ModelArchConfigConvertorBase):\n"
                "    def get_quantization_config(self):\n"
                "        quant_cfg = super().get_quantization_config()\n"
                "        if (\n"
                "            quant_cfg is not None\n"
                '            and quant_cfg.get("quant_method") == "mxfp8"\n'
                '            and quant_cfg.get("weight_block_size") is not None\n'
                "        ):\n"
                f"            # {MARKER_PREFIX}:mxfp8-convertor\n"
                "            # On SM120 (consumer/workstation Blackwell), DeepGEMM 1x32 MXFP8\n"
                "            # is unavailable; keep quant_method='mxfp8' so ModelOptMxFp8Config\n"
                "            # + remap_mxfp8_scales routes dense/MLA/shared linears to native\n"
                "            # QMMA.SF.16832 (FlashInferCutlassMxfp8LinearKernel / B12x).\n"
                "            import os as _moet_os\n"
                "            from vllm.platforms import current_platform as _moet_plat\n"
                "\n"
                "            _keep_mxfp8 = (\n"
                '                _moet_os.environ.get("VLLM_MOET_GLM54_FORCE_FP8_CONVERT", "0")\n'
                '                != "1"\n'
                "                and _moet_plat.is_cuda()\n"
                "                and _moet_plat.is_device_capability_family(120)\n"
                "            )\n"
                "            if not _keep_mxfp8:\n"
                "                # The block-FP8 schema selects DeepGEMM and validates 1x32 scales.\n"
                "                # Plain MXFP8 metadata uses the native ModelOpt loader instead.\n"
                '                quant_cfg = {**quant_cfg, "quant_method": "fp8"}\n'
                "        return quant_cfg\n"
            ),
        ),
    ),
)

TRAP1_LINEAR_KERNELS = FilePatch(
    group="mxfp8",
    rel_path="model_executor/kernels/linear/__init__.py",
    marker=f"{MARKER_PREFIX}:mxfp8-b12x-priority",
    hunks=(
        Hunk(
            name="prefer_b12x_mxfp8_before_marlin_on_sm120",
            old=(
                "_POSSIBLE_MXFP8_KERNELS: dict[PlatformEnum, list[type[Mxfp8LinearKernel]]] = {\n"
                "    PlatformEnum.CUDA: [\n"
                "        FlashInferCutedslMxfp8LinearKernel,\n"
                "        FlashInferCutlassMxfp8LinearKernel,\n"
                "        MarlinMxfp8LinearKernel,\n"
                "        B12xMxfp8LinearKernel,\n"
            ),
            new=(
                f"# {MARKER_PREFIX}:mxfp8-b12x-priority\n"
                "_POSSIBLE_MXFP8_KERNELS: dict[PlatformEnum, list[type[Mxfp8LinearKernel]]] = {\n"
                "    PlatformEnum.CUDA: [\n"
                "        FlashInferCutedslMxfp8LinearKernel,\n"
                "        FlashInferCutlassMxfp8LinearKernel,\n"
                "        B12xMxfp8LinearKernel,\n"
                "        MarlinMxfp8LinearKernel,\n"
            ),
        ),
    ),
)

TRAP1_MOE_ORACLE = FilePatch(
    group="mxfp8",
    rel_path="model_executor/layers/fused_moe/oracle/mxfp8.py",
    marker=f"{MARKER_PREFIX}:mxfp8-marlin-moe-guard",
    hunks=(
        Hunk(
            name="guard_silent_marlin_w8a16_moe_fallback_on_sm120",
            old=(
                "    # Auto-select: pick the first supported backend.\n"
                "    backends = prioritize_humming(list(_SUPPORTED_BACKENDS))\n"
                "    for backend in backends:\n"
                "        try:\n"
                "            experts_cls = _select_kernel_cls(backend, config)\n"
                "        except ValueError:\n"
                "            continue\n"
                "        return backend, experts_cls\n"
            ),
            new=(
                "    # Auto-select: pick the first supported backend.\n"
                "    backends = prioritize_humming(list(_SUPPORTED_BACKENDS))\n"
                "    for backend in backends:\n"
                "        try:\n"
                "            experts_cls = _select_kernel_cls(backend, config)\n"
                "        except ValueError:\n"
                "            continue\n"
                f"        # {MARKER_PREFIX}:mxfp8-marlin-moe-guard\n"
                "        if backend == Fp8MoeBackend.MARLIN:\n"
                "            import os as _moet_os\n"
                "            from vllm.platforms import current_platform as _moet_plat\n"
                "\n"
                "            if (\n"
                "                _moet_plat.is_cuda()\n"
                "                and _moet_plat.is_device_capability_family(120)\n"
                '                and _moet_os.environ.get("VLLM_MOET_GLM54_ALLOW_MARLIN_MOE", "0")\n'
                '                != "1"\n'
                "            ):\n"
                "                raise RuntimeError(\n"
                '                    "Refusing silent W8A16 Marlin MXFP8 MoE fallback on SM120. "\n'
                '                    "Serve routed experts with EXL3 (--quantization exl3), "\n'
                '                    "NVFP4, or MXFP4, or explicitly opt in with "\n'
                '                    "VLLM_MOET_GLM54_ALLOW_MARLIN_MOE=1."\n'
                "                )\n"
                "        return backend, experts_cls\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 2: SM120 Dual-Bank Sparse MLA + KV Dtypes + Indexer
# ==============================================================================

TRAP2_MODEL_CONFIG = FilePatch(
    group="mla_sm120",
    rel_path="model_executor/models/config.py",
    marker=f"{MARKER_PREFIX}:glm-loop-sm120-backend",
    hunks=(
        Hunk(
            name="allow_and_autoselect_flashinfer_mla_sparse_sm120",
            old=(
                "        attention_config = vllm_config.attention_config\n"
                "        if attention_config.backend is None:\n"
                "            attention_config.backend = (\n"
                "                AttentionBackendEnum.FLASHINFER_MLA_SPARSE\n"
                '                if requested_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "                else AttentionBackendEnum.FLASHMLA_SPARSE\n"
                "            )\n"
                "        elif attention_config.backend not in (\n"
                "            AttentionBackendEnum.FLASHMLA_SPARSE,\n"
                "            AttentionBackendEnum.FLASHINFER_MLA_SPARSE,\n"
                "        ):\n"
                "            reject(\n"
                '                "--attention-backend",\n'
                "                attention_config.backend.name,\n"
                '                "Loop attention requires FLASHMLA_SPARSE or FLASHINFER_MLA_SPARSE",\n'
                "            )\n"
            ),
            new=(
                f"        # {MARKER_PREFIX}:glm-loop-sm120-backend\n"
                "        attention_config = vllm_config.attention_config\n"
                "        _is_sm120 = (\n"
                "            current_platform.is_cuda()\n"
                "            and current_platform.is_device_capability_family(120)\n"
                "        )\n"
                "        if attention_config.backend is None:\n"
                "            if _is_sm120:\n"
                "                attention_config.backend = (\n"
                "                    AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120\n"
                "                )\n"
                "            else:\n"
                "                attention_config.backend = (\n"
                "                    AttentionBackendEnum.FLASHINFER_MLA_SPARSE\n"
                '                    if requested_cache_dtype in ("fp8", "fp8_e4m3")\n'
                "                    else AttentionBackendEnum.FLASHMLA_SPARSE\n"
                "                )\n"
                "        elif attention_config.backend not in (\n"
                "            AttentionBackendEnum.FLASHMLA_SPARSE,\n"
                "            AttentionBackendEnum.FLASHINFER_MLA_SPARSE,\n"
                "            AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120,\n"
                "        ):\n"
                "            reject(\n"
                '                "--attention-backend",\n'
                "                attention_config.backend.name,\n"
                '                "Loop attention requires FLASHMLA_SPARSE, FLASHINFER_MLA_SPARSE, "\n'
                '                "or FLASHINFER_MLA_SPARSE_SM120",\n'
                "            )\n"
            ),
        ),
        Hunk(
            name="allow_sm120_kv_dtypes_in_glm_loop_config",
            old=(
                "        is_flashinfer = (\n"
                "            attention_config.backend is AttentionBackendEnum.FLASHINFER_MLA_SPARSE\n"
                "        )\n"
                '        if cache_config.cache_dtype in ("fp8", "fp8_e4m3") and not is_flashinfer:\n'
                '            if requested_cache_dtype == "auto":\n'
                '                cache_config.cache_dtype = "fp8_ds_mla"\n'
                "            else:\n"
                "                reject(\n"
                '                    "--kv-cache-dtype",\n'
                "                    cache_config.cache_dtype,\n"
                '                    "fp8_e4m3 requires --attention-backend FLASHINFER_MLA_SPARSE "\n'
                '                    "(FLASHMLA_SPARSE reads fp8 KV as fp8_ds_mla)",\n'
                "                )\n"
                "        if is_flashinfer and cache_config.cache_dtype not in (\n"
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4_ds_mla",\n'
                "        ):\n"
                "            reject(\n"
                '                "--attention-backend",\n'
                "                attention_config.backend.name,\n"
                '                "GLM LoopLM FLASHINFER_MLA_SPARSE requires --kv-cache-dtype "\n'
                '                "fp8_e4m3 or nvfp4_ds_mla",\n'
                "            )\n"
            ),
            new=(
                "        is_flashinfer = (\n"
                "            attention_config.backend is AttentionBackendEnum.FLASHINFER_MLA_SPARSE\n"
                "        )\n"
                "        is_flashinfer_sm120 = (\n"
                "            attention_config.backend\n"
                "            is AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120\n"
                "        )\n"
                "        if is_flashinfer_sm120 and cache_config.cache_dtype in (\n"
                '            "auto",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                "        ):\n"
                '            cache_config.cache_dtype = "fp8_ds_mla"\n'
                "        if (\n"
                '            cache_config.cache_dtype in ("fp8", "fp8_e4m3")\n'
                "            and not is_flashinfer\n"
                "            and not is_flashinfer_sm120\n"
                "        ):\n"
                '            if requested_cache_dtype == "auto":\n'
                '                cache_config.cache_dtype = "fp8_ds_mla"\n'
                "            else:\n"
                "                reject(\n"
                '                    "--kv-cache-dtype",\n'
                "                    cache_config.cache_dtype,\n"
                '                    "fp8_e4m3 requires --attention-backend FLASHINFER_MLA_SPARSE "\n'
                '                    "(FLASHMLA_SPARSE reads fp8 KV as fp8_ds_mla)",\n'
                "                )\n"
                "        if is_flashinfer and cache_config.cache_dtype not in (\n"
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "nvfp4_ds_mla",\n'
                "        ):\n"
                "            reject(\n"
                '                "--attention-backend",\n'
                "                attention_config.backend.name,\n"
                '                "GLM LoopLM FLASHINFER_MLA_SPARSE requires --kv-cache-dtype "\n'
                '                "fp8_e4m3 or nvfp4_ds_mla",\n'
                "            )\n"
                "        if is_flashinfer_sm120 and cache_config.cache_dtype not in (\n"
                '            "fp8_ds_mla",\n'
                '            "nvfp4_ds_mla",\n'
                '            "trellis_mla",\n'
                "        ):\n"
                "            reject(\n"
                '                "--attention-backend",\n'
                "                attention_config.backend.name,\n"
                '                "GLM LoopLM FLASHINFER_MLA_SPARSE_SM120 requires --kv-cache-dtype "\n'
                '                "fp8_ds_mla, nvfp4_ds_mla, or trellis_mla",\n'
                "            )\n"
            ),
        ),
    ),
)

TRAP2_FLASHINFER_BACKEND = FilePatch(
    group="mla_sm120",
    rel_path="v1/attention/backends/mla/flashinfer_mla_sparse.py",
    marker=f"{MARKER_PREFIX}:sm120-backend-kv-dtypes",
    hunks=(
        Hunk(
            name="add_nvfp4_and_trellis_to_sm120_backend_dtypes",
            old=(
                "class FlashInferMLASparseSM120Backend(_FlashInferMLASparseBackendBase):\n"
                '    """FlashInfer sparse MLA backend for SM120."""\n'
                "\n"
                "    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]\n"
                "    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n"
                '        "auto",\n'
                '        "fp8",\n'
                '        "fp8_e4m3",\n'
                '        "fp8_ds_mla",\n'
                "    ]\n"
            ),
            new=(
                f"# {MARKER_PREFIX}:sm120-backend-kv-dtypes\n"
                "class FlashInferMLASparseSM120Backend(_FlashInferMLASparseBackendBase):\n"
                '    """FlashInfer sparse MLA backend for SM120."""\n'
                "\n"
                "    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]\n"
                "    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [\n"
                '        "auto",\n'
                '        "fp8",\n'
                '        "fp8_e4m3",\n'
                '        "fp8_ds_mla",\n'
                '        "nvfp4_ds_mla",\n'
                '        "trellis_mla",\n'
                "    ]\n"
            ),
        ),
        Hunk(
            name="accept_nvfp4_and_trellis_in_sm120_supports_combination",
            old=(
                "        if kv_cache_dtype not in (\n"
                "            None,\n"
                '            "auto",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "fp8_ds_mla",\n'
                "        ):\n"
                '            return "kv_cache_dtype not supported"\n'
            ),
            new=(
                "        if kv_cache_dtype not in (\n"
                "            None,\n"
                '            "auto",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "fp8_ds_mla",\n'
                '            "nvfp4_ds_mla",\n'
                '            "trellis_mla",\n'
                "        ):\n"
                '            return "kv_cache_dtype not supported"\n'
            ),
        ),
    ),
)

TRAP2_FLASHINFER_SM120_IMPL = FilePatch(
    group="mla_sm120",
    rel_path="v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py",
    marker=f"{MARKER_PREFIX}:sm120-dualbank-impl",
    hunks=(
        Hunk(
            name="import_sparse_mla_bank_and_dualbank_loader",
            old=(
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
                "    FlashInferMLASparseMetadata,\n"
                "    _get_workspace_buffer,\n"
                ")\n"
            ),
            new=(
                "import ctypes as _moet_ctypes\n"
                "import os as _moet_os\n"
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
                "    FlashInferMLASparseMetadata,\n"
                "    _get_workspace_buffer,\n"
                ")\n"
                "from vllm.v1.attention.backends.mla.flashmla_sparse import SparseMLABank\n"
                "\n"
                f"# {MARKER_PREFIX}:sm120-dualbank-impl\n"
                "_MOET_DUALBANK_LIB = None\n"
                "_MOET_DUALBANK_CHECKED = False\n"
                "\n"
                "\n"
                "def _load_glm54_dualbank_lib():\n"
                "    global _MOET_DUALBANK_LIB, _MOET_DUALBANK_CHECKED\n"
                "    if _MOET_DUALBANK_CHECKED:\n"
                "        return _MOET_DUALBANK_LIB\n"
                "    _MOET_DUALBANK_CHECKED = True\n"
                '    if _moet_os.environ.get("VLLM_MOET_GLM54_DUALBANK_FUSED", "1") == "0":\n'
                "        return None\n"
                "    so_path = _moet_os.environ.get(\n"
                '        "VLLM_MOET_GLM54_DUALBANK_SO",\n'
                '        "/opt/vllm-moet/glm54_sm120/lib/libglm54_dualbank_mla_sm120.so",\n'
                "    )\n"
                "    if so_path and _moet_os.path.isfile(so_path):\n"
                "        try:\n"
                "            _MOET_DUALBANK_LIB = _moet_ctypes.CDLL(so_path)\n"
                "        except OSError:\n"
                "            _MOET_DUALBANK_LIB = None\n"
                "    return _MOET_DUALBANK_LIB\n"
            ),
        ),
        Hunk(
            name="enable_sliding_window_and_kv_dtypes_in_sm120_impl",
            old=(
                "    def get_fp8_ds_mla_row_bytes(self) -> int:\n"
                "        if self.kv_lora_rank == 512 and self.qk_rope_head_dim == 0:\n"
                "            return 528\n"
                "        return super().get_fp8_ds_mla_row_bytes()\n"
                "\n"
                "    def __init__(\n"
                "        self,\n"
                "        num_heads: int,\n"
                "        head_size: int,\n"
                "        scale: float,\n"
                "        num_kv_heads: int,\n"
                "        alibi_slopes: list[float] | None,\n"
                "        sliding_window: int | None,\n"
                "        kv_cache_dtype: str,\n"
                "        logits_soft_cap: float | None,\n"
                "        attn_type: str,\n"
                "        kv_sharing_target_layer_name: str | None,\n"
                '        indexer: "Indexer | None" = None,\n'
                "        **mla_args,\n"
                "    ) -> None:\n"
                "        if any([alibi_slopes, sliding_window, logits_soft_cap]):\n"
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 does not support alibi_slopes / "\n'
                '                "sliding_window / logits_soft_cap"\n'
                "            )\n"
                "        if attn_type != AttentionType.DECODER:\n"
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 only supports decoder self-attention"\n'
                "            )\n"
                "\n"
                '        if kv_cache_dtype != "fp8_ds_mla":\n'
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 requires the packed fp8_ds_mla "\n'
                '                f"KV cache layout; got kv_cache_dtype={kv_cache_dtype!r}."\n'
                "            )\n"
            ),
            new=(
                "    can_return_lse_for_decode: bool = True\n"
                "    lse_base_on_e: bool = True\n"
                "    use_prims_ts: bool = False\n"
                "    use_shardq: bool = False\n"
                "\n"
                "    def get_fp8_ds_mla_row_bytes(self) -> int:\n"
                '        if self.kv_cache_dtype == "nvfp4_ds_mla":\n'
                "            return 352\n"
                '        if self.kv_cache_dtype == "trellis_mla":\n'
                "            return 400\n"
                "        if self.kv_lora_rank == 512 and self.qk_rope_head_dim == 0:\n"
                "            return 528\n"
                "        return super().get_fp8_ds_mla_row_bytes()\n"
                "\n"
                "    def __init__(\n"
                "        self,\n"
                "        num_heads: int,\n"
                "        head_size: int,\n"
                "        scale: float,\n"
                "        num_kv_heads: int,\n"
                "        alibi_slopes: list[float] | None,\n"
                "        sliding_window: int | None,\n"
                "        kv_cache_dtype: str,\n"
                "        logits_soft_cap: float | None,\n"
                "        attn_type: str,\n"
                "        kv_sharing_target_layer_name: str | None,\n"
                '        indexer: "Indexer | None" = None,\n'
                "        **mla_args,\n"
                "    ) -> None:\n"
                "        if any([alibi_slopes, logits_soft_cap]):\n"
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 does not support alibi_slopes / "\n'
                '                "logits_soft_cap"\n'
                "            )\n"
                "        if attn_type != AttentionType.DECODER:\n"
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 only supports decoder self-attention"\n'
                "            )\n"
                "\n"
                '        if kv_cache_dtype not in ("fp8_ds_mla", "nvfp4_ds_mla", "trellis_mla"):\n'
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 requires fp8_ds_mla, nvfp4_ds_mla, "\n'
                '                f"or trellis_mla KV cache layout; got {kv_cache_dtype!r}."\n'
                "            )\n"
            ),
        ),
        Hunk(
            name="add_sparse_bank_and_dualbank_dispatch_to_sm120_impl",
            old=(
                "        self.supports_quant_query_input = False\n"
                "        self._workspace_buffer: torch.Tensor | None = None\n"
            ),
            new=(
                "        self.supports_quant_query_input = False\n"
                "        self._workspace_buffer: torch.Tensor | None = None\n"
                "        self.sliding_window = sliding_window\n"
                "\n"
                "    def reserve_workspace(self) -> None:\n"
                "        if self._workspace_buffer is None and torch.cuda.is_available():\n"
                "            dev = torch.device(\n"
                '                "cuda", torch.accelerator.current_device_index()\n'
                "            )\n"
                "            self._workspace_buffer = _get_workspace_buffer(dev)\n"
                "\n"
                "    def prepare_sparse_bank(self, topk_width: int) -> SparseMLABank:\n"
                "        return SparseMLABank(topk_width=topk_width)\n"
                "\n"
                "    def forward_sparse_bank(\n"
                "        self,\n"
                "        bank: SparseMLABank,\n"
                "        q: torch.Tensor,\n"
                "        kv_cache: torch.Tensor,\n"
                "        logical_topk: torch.Tensor,\n"
                "        attn_metadata: FlashInferMLASparseMetadata,\n"
                "        *,\n"
                "        via_index_group: bool = False,\n"
                "        layer: AttentionLayer | None = None,\n"
                "        kv_layer: AttentionLayer | None = None,\n"
                "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
                "        num_actual = q.shape[0]\n"
                "        kv_rows, block_stride_rows = flat_kv_row_view(\n"
                "            kv_cache, attn_metadata.block_size\n"
                "        )\n"
                "        physical = cast(\n"
                "            torch.Tensor,\n"
                "            triton_convert_req_index_to_global_index(\n"
                "                attn_metadata.req_id_per_token[:num_actual],\n"
                "                attn_metadata.block_table,\n"
                "                logical_topk[:num_actual],\n"
                "                BLOCK_SIZE=attn_metadata.block_size,\n"
                "                BLOCK_STRIDE_ROWS=block_stride_rows,\n"
                "                NUM_TOPK_TOKENS=logical_topk.shape[-1],\n"
                "            ),\n"
                "        )\n"
                "        return self._run_mqa_kernel_with_lse(\n"
                "            q, kv_rows.view(-1, 64, kv_rows.shape[-1]), physical\n"
                "        )\n"
                "\n"
                "    def forward_dual_bank(\n"
                "        self,\n"
                "        q: torch.Tensor,\n"
                "        prefix_kv_cache: torch.Tensor,\n"
                "        prefix_topk: torch.Tensor,\n"
                "        prefix_metadata: FlashInferMLASparseMetadata,\n"
                "        window_kv_cache: torch.Tensor,\n"
                "        window_ids: torch.Tensor,\n"
                "        window_metadata: FlashInferMLASparseMetadata,\n"
                "    ) -> torch.Tensor | None:\n"
                '        """Single-launch SM120 fused dual-bank MLA (double-counting overlap)."""\n'
                "        lib = _load_glm54_dualbank_lib()\n"
                "        if lib is None or not hasattr(lib, 'glm54_dualbank_mla_sm120_launch'):\n"
                "            return None\n"
                "        num_actual = q.shape[0]\n"
                "        p_rows, p_stride = flat_kv_row_view(\n"
                "            prefix_kv_cache, prefix_metadata.block_size\n"
                "        )\n"
                "        w_rows, w_stride = flat_kv_row_view(\n"
                "            window_kv_cache, window_metadata.block_size\n"
                "        )\n"
                "        out = q.new_empty(\n"
                "            (num_actual, q.shape[1], self.kv_lora_rank), dtype=torch.bfloat16\n"
                "        )\n"
                "        kv_fmt_id = (\n"
                "            1\n"
                '            if self.kv_cache_dtype == "nvfp4_ds_mla"\n'
                "            else (2 if self.kv_cache_dtype == 'trellis_mla' else 0)\n"
                "        )\n"
                "        rc = lib.glm54_dualbank_mla_sm120_launch(\n"
                "            _moet_ctypes.c_void_p(q.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(p_rows.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(prefix_topk.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(prefix_metadata.block_table.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(prefix_metadata.req_id_per_token.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(w_rows.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(window_ids.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(window_metadata.block_table.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(window_metadata.req_id_per_token.data_ptr()),\n"
                "            _moet_ctypes.c_void_p(out.data_ptr()),\n"
                "            _moet_ctypes.c_int(num_actual),\n"
                "            _moet_ctypes.c_int(q.shape[1]),\n"
                "            _moet_ctypes.c_int(prefix_topk.shape[-1]),\n"
                "            _moet_ctypes.c_int(window_ids.shape[-1]),\n"
                "            _moet_ctypes.c_int(prefix_metadata.block_size),\n"
                "            _moet_ctypes.c_int(int(p_stride or prefix_metadata.block_size)),\n"
                "            _moet_ctypes.c_int(int(w_stride or window_metadata.block_size)),\n"
                "            _moet_ctypes.c_int(kv_fmt_id),\n"
                "            _moet_ctypes.c_float(float(self.scale)),\n"
                "            _moet_ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),\n"
                "        )\n"
                "        return out if rc == 0 else None\n"
                "\n"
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
                "        sparse_capacity = topk_indices_physical.shape[1]\n"
                "        res = flashinfer_trtllm_batch_decode_with_kv_cache_mla(\n"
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
                "            return_lse=True,\n"
                "            lse=lse,\n"
                "        )\n"
                "        if isinstance(res, tuple):\n"
                "            out, lse_ret = res\n"
                "            if lse_ret is not None:\n"
                "                lse = lse_ret.squeeze(1) if lse_ret.ndim == 3 else lse_ret\n"
                "        else:\n"
                "            out = res\n"
                "        return out.squeeze(1), lse\n"
            ),
        ),
    ),
)

TRAP2_GLM_LOOP_ATTENTION = FilePatch(
    group="mla_sm120",
    rel_path="models/glm_loop/nvidia/attention.py",
    marker=f"{MARKER_PREFIX}:glm-loop-attention-sm120",
    hunks=(
        Hunk(
            name="import_sm120_impl_and_b12x_mxfp8",
            old=(
                "from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (\n"
                "    FlashInferCutedslMxfp8LinearKernel,\n"
                "    FlashInferCutlassMxfp8LinearKernel,\n"
                ")\n"
            ),
            new=(
                f"# {MARKER_PREFIX}:glm-loop-attention-sm120\n"
                "from vllm.model_executor.kernels.linear.mxfp8.b12x import (\n"
                "    B12xMxfp8LinearKernel,\n"
                ")\n"
                "from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (\n"
                "    FlashInferCutedslMxfp8LinearKernel,\n"
                "    FlashInferCutlassMxfp8LinearKernel,\n"
                ")\n"
            ),
        ),
        Hunk(
            name="import_flashinfer_mla_sparse_sm120_impl",
            old=(
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
                "    FlashInferMLASparseImpl,\n"
                ")\n"
            ),
            new=(
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
                "    FlashInferMLASparseImpl,\n"
                ")\n"
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (\n"
                "    FlashInferMLASparseSM120Impl,\n"
                ")\n"
                "\n"
                "_FLASHINFER_SPARSE_IMPLS = (\n"
                "    FlashInferMLASparseImpl,\n"
                "    FlashInferMLASparseSM120Impl,\n"
                ")\n"
            ),
        ),
        Hunk(
            name="include_b12x_in_mxfp8_input_kernels",
            old=(
                "_MXFP8_INPUT_KERNELS = (\n"
                "    FlashInferCutedslMxfp8LinearKernel,\n"
                "    FlashInferCutlassMxfp8LinearKernel,\n"
                ")\n"
            ),
            new=(
                "_MXFP8_INPUT_KERNELS = (\n"
                "    FlashInferCutedslMxfp8LinearKernel,\n"
                "    FlashInferCutlassMxfp8LinearKernel,\n"
                "    B12xMxfp8LinearKernel,\n"
                ")\n"
            ),
        ),
        Hunk(
            name="allow_sm120_impl_in_init_fused_prologue",
            old=(
                "        if isinstance(self.impl, FlashInferMLASparseImpl):\n"
                "            return\n"
                "        # Everything below configures FlashMLA head-padding and paired prefill.\n"
            ),
            new=(
                "        if isinstance(self.impl, _FLASHINFER_SPARSE_IMPLS):\n"
                "            return\n"
                "        # Everything below configures FlashMLA head-padding and paired prefill.\n"
            ),
        ),
        Hunk(
            name="allow_sm120_impl_in_sparse_indexer_and_attn",
            old=(
                "        flashinfer = (\n"
                "            self.impl if isinstance(self.impl, FlashInferMLASparseImpl) else None\n"
                "        )\n"
            ),
            new=(
                "        flashinfer = (\n"
                "            self.impl if isinstance(self.impl, _FLASHINFER_SPARSE_IMPLS) else None\n"
                "        )\n"
            ),
        ),
        Hunk(
            name="allow_bf16_query_on_sm120_impl_one_bank",
            old=(
                "        if flashinfer is not None:\n"
                "            assert mqa_q is not None and mqa_q.dtype == torch.float8_e4m3fn, (\n"
                "                None if mqa_q is None else mqa_q.dtype\n"
                "            )\n"
            ),
            new=(
                "        if flashinfer is not None:\n"
                "            if isinstance(flashinfer, FlashInferMLASparseSM120Impl):\n"
                "                q_run = (\n"
                "                    ql_nope[:num_actual]\n"
                "                    if mqa_q is None\n"
                "                    else (mqa_q[:num_actual] if mqa_q.shape[-1] == 576 else torch.cat((ql_nope[:num_actual], mqa_q[:num_actual]), dim=-1))\n"
                "                )\n"
                "                attn_out, _ = flashinfer.forward_mqa(\n"
                "                    q_run, kv_cache, attn_metadata, self\n"
                "                )\n"
                "                self._project_values(attn_out, output, num_actual)\n"
                "                if self.use_pcp and num_actual < output.shape[0]:\n"
                "                    output[num_actual:].zero_()\n"
                "                if generic_kvp is not None:\n"
                "                    generic_kvp.release(self.layer_name)\n"
                "                return\n"
                "            assert mqa_q is not None and mqa_q.dtype == torch.float8_e4m3fn, (\n"
                "                None if mqa_q is None else mqa_q.dtype\n"
                "            )\n"
            ),
        ),
        Hunk(
            name="wire_sm120_single_launch_dualbank_in_later_cycle_attn",
            old=(
                "        if isinstance(self.impl, FlashInferMLASparseImpl):\n"
                "            assert rope_into is None and mqa_q is not None\n"
                "            assert mqa_q.dtype == torch.float8_e4m3fn, mqa_q.dtype\n"
                "            assert self.impl.topk_indices_buffer is not None\n"
            ),
            new=(
                "        if isinstance(self.impl, FlashInferMLASparseSM120Impl):\n"
                "            assert self.impl.topk_indices_buffer is not None\n"
                "            q = (\n"
                "                ql_nope[:num_actual]\n"
                "                if mqa_q is None\n"
                "                else (mqa_q[:num_actual] if mqa_q.shape[-1] == 576 else torch.cat((ql_nope[:num_actual], mqa_q[:num_actual]), dim=-1))\n"
                "            )\n"
                "            topk = self.impl.topk_indices_buffer[:num_actual]\n"
                "            window_ids = self._step_window_indices(attn_metadata)\n"
                "            latent = self.impl.forward_dual_bank(\n"
                "                q,\n"
                "                source_kv_cache,\n"
                "                topk,\n"
                "                source_metadata,\n"
                "                kv_cache,\n"
                "                window_ids,\n"
                "                attn_metadata,\n"
                "            )\n"
                "            if latent is not None:\n"
                "                self._project_values(latent, output, num_actual)\n"
                "                return num_actual\n"
                "            prefix_out, prefix_lse = self.impl.forward_sparse_bank(\n"
                "                self.loop_prefix_bank,\n"
                "                q,\n"
                "                source_kv_cache,\n"
                "                topk,\n"
                "                source_metadata,\n"
                "                via_index_group=False,\n"
                "                layer=self,\n"
                "                kv_layer=source_layer,\n"
                "            )\n"
                "            window_out, window_lse = self.impl.forward_sparse_bank(\n"
                "                self.loop_window_bank,\n"
                "                q,\n"
                "                kv_cache,\n"
                "                window_ids,\n"
                "                attn_metadata,\n"
                "                via_index_group=False,\n"
                "                layer=self,\n"
                "            )\n"
                "            self._merge_and_project_banks(\n"
                "                prefix_out, prefix_lse, window_out, window_lse, output, num_actual\n"
                "            )\n"
                "            return num_actual\n"
                "\n"
                "        if isinstance(self.impl, FlashInferMLASparseImpl):\n"
                "            assert rope_into is None and mqa_q is not None\n"
                "            assert mqa_q.dtype == torch.float8_e4m3fn, mqa_q.dtype\n"
                "            assert self.impl.topk_indices_buffer is not None\n"
            ),
        ),
    ),
)

TRAP2_GLM_LOOP_MODEL = FilePatch(
    group="mla_sm120",
    rel_path="models/glm_loop/nvidia/model.py",
    marker=f"{MARKER_PREFIX}:glm-loop-boundary-sm120",
    hunks=(
        Hunk(
            name="hook_optional_sm120_fused_loop_boundary_kernel",
            old=(
                "    def _commit_cycle(\n"
                "        self, cycle_output: torch.Tensor, state: _GlmLoopState\n"
                "    ) -> torch.Tensor:\n"
                "        cycle_input = cast(torch.Tensor, state.cycle_input)\n"
                "        beta = cast(torch.Tensor, state.beta)\n"
                "        return cycle_input + beta * (cycle_output - cycle_input)\n"
            ),
            new=(
                f"    # {MARKER_PREFIX}:glm-loop-boundary-sm120\n"
                "    def _commit_cycle(\n"
                "        self, cycle_output: torch.Tensor, state: _GlmLoopState\n"
                "    ) -> torch.Tensor:\n"
                "        cycle_input = cast(torch.Tensor, state.cycle_input)\n"
                "        beta = cast(torch.Tensor, state.beta)\n"
                "        import ctypes as _moet_ctypes\n"
                "        import os as _moet_os\n"
                "\n"
                '        if _moet_os.environ.get("VLLM_MOET_GLM54_FUSED_BOUNDARY", "0") == "1":\n'
                "            so_path = _moet_os.environ.get(\n"
                '                "VLLM_MOET_GLM54_BOUNDARY_SO",\n'
                '                "/opt/vllm-moet/glm54_sm120/lib/libglm54_loop_boundary_sm120.so",\n'
                "            )\n"
                "            if so_path and _moet_os.path.isfile(so_path) and cycle_input.is_cuda:\n"
                "                lib = getattr(self, '_moet_boundary_lib', None)\n"
                "                if lib is None:\n"
                "                    lib = _moet_ctypes.CDLL(so_path)\n"
                "                    self._moet_boundary_lib = lib\n"
                "                if hasattr(lib, 'glm54_loop_commit_sm120'):\n"
                "                    out = torch.empty_like(cycle_output)\n"
                "                    rc = lib.glm54_loop_commit_sm120(\n"
                "                        _moet_ctypes.c_void_p(cycle_input.data_ptr()),\n"
                "                        _moet_ctypes.c_void_p(cycle_output.data_ptr()),\n"
                "                        _moet_ctypes.c_void_p(beta.data_ptr()),\n"
                "                        _moet_ctypes.c_void_p(out.data_ptr()),\n"
                "                        _moet_ctypes.c_int(cycle_output.shape[0]),\n"
                "                        _moet_ctypes.c_int(cycle_output.shape[-1]),\n"
                "                        _moet_ctypes.c_void_p(\n"
                "                            torch.cuda.current_stream().cuda_stream\n"
                "                        ),\n"
                "                    )\n"
                "                    if rc == 0:\n"
                "                        return out\n"
                "        return cycle_input + beta * (cycle_output - cycle_input)\n"
            ),
        ),
    ),
)

TRAP2_INDEXER = FilePatch(
    group="mla_sm120",
    rel_path="v1/attention/backends/mla/indexer.py",
    marker=f"{MARKER_PREFIX}:sm120-indexer-prefill-and-qlen",
    hunks=(
        Hunk(
            name="scale_indexer_prefill_buffer_by_env_factor",
            old=(
                "    # For DeepSeek-V3.2, the max_model_len is 163840.\n"
                "    #   40 * 163840 * 132 = 865075200 bytes = 825 MB\n"
                "    return max_model_len * (576 * 2 // 132) * factor\n"
            ),
            new=(
                f"    # {MARKER_PREFIX}:sm120-indexer-prefill-and-qlen\n"
                "    # For DeepSeek-V3.2, the max_model_len is 163840.\n"
                "    #   40 * 163840 * 132 = 865075200 bytes = 825 MB\n"
                "    import os as _tq_idx_os\n"
                "\n"
                '    _override = _tq_idx_os.environ.get("VLLM_TQ_INDEXER_PREFILL_FACTOR", "").strip()\n'
                "    if _override:\n"
                "        return max_model_len * max(1, int(_override))\n"
                "    return max_model_len * (576 * 2 // 132) * factor\n"
            ),
        ),
        Hunk(
            name="enable_flattened_device_query_lens_on_sm120",
            old=(
                "def _supports_flattened_device_query_lens() -> bool:\n"
                "    return (\n"
                "        current_platform.is_cuda()\n"
                "        and current_platform.is_device_capability_family(90)\n"
                "        and has_deep_gemm()\n"
                "    )\n"
            ),
            new=(
                "def _supports_flattened_device_query_lens() -> bool:\n"
                "    return (\n"
                "        current_platform.is_cuda()\n"
                "        and (\n"
                "            current_platform.is_device_capability_family(90)\n"
                "            or current_platform.is_device_capability_family(120)\n"
                "        )\n"
                "        and has_deep_gemm()\n"
                "    )\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 3: GLM-5.4 IDX_SPLIT Fix (explicit MTP exclusion + unified trunk key)
# ==============================================================================

_IDXSPLIT_HELPERS = f'''
# {MARKER_PREFIX}:idxsplit-glm54
# GLM-5.4 IDX_SPLIT fix: Cycle-0 loop anchors (26, 30, 34, 38, 42, 46, 50) each
# allocate an independent topk_indices_buffer (GlmLoopModel), so checking
# `len(_tq_idxsplit_layers[buf.data_ptr()]) <= 1` would silently bypass all 7
# Cycle-0 anchors. Exclude MTP draft indexers explicitly by prefix instead and
# accumulate trunk self-checks under a single unified trunk key.
import os as _tq_os
import re as _tq_re

from vllm.distributed.parallel_state import get_tp_group as _tq_get_tp_group

_TQ_IDXSPLIT_VAR = "VLLM_TQ_INDEXER_TP_SPLIT"
_TQ_IDXSPLIT_CHECK_VAR = "VLLM_TQ_INDEXER_TP_SPLIT_CHECK"
_TQ_IDXSPLIT_TRUNK_KEY = "trunk"
_TQ_IDXSPLIT_DRAFT_KEY = "draft"


def _tq_idxsplit_is_mtp_prefix(prefix: str) -> bool:
    """True iff `prefix` belongs to an MTP draft indexer (never a trunk anchor)."""
    return ".mtp_block." in prefix or ".mtp." in prefix or prefix.startswith("mtp.")


def _tq_idxsplit_model_key(prefix: str) -> str:
    """Unified self-check accumulator key: all 21 trunk anchors share one key."""
    return _TQ_IDXSPLIT_DRAFT_KEY if _tq_idxsplit_is_mtp_prefix(prefix) else _TQ_IDXSPLIT_TRUNK_KEY


def _tq_idxsplit_parse(environ):
    try:
        raw = environ.get(_TQ_IDXSPLIT_VAR)
        raw_check = environ.get(_TQ_IDXSPLIT_CHECK_VAR)
        if raw is None or raw == "":
            if raw_check is None or raw_check == "":
                return None, 0, False, None
            return None, 0, False, f"{{_TQ_IDXSPLIT_CHECK_VAR}} set without {{_TQ_IDXSPLIT_VAR}}"
        if _tq_re.fullmatch(r"[0-9]{{1,9}}", raw) is None or int(raw) < 1:
            return None, 0, False, f"{{_TQ_IDXSPLIT_VAR}}={{raw!r}} must be an integer >= 1"
        check, bands = 0, False
        if raw_check:
            if _tq_re.fullmatch(r"[0-9]{{1,6}}\\+?", raw_check) is None:
                return None, 0, False, f"{{_TQ_IDXSPLIT_CHECK_VAR}}={{raw_check!r}} invalid"
            bands = raw_check.endswith("+")
            check = int(raw_check.rstrip("+"))
        return int(raw), check, bands, None
    except Exception:  # noqa: BLE001
        return None, 0, False, "invalid IDX_SPLIT environment"


(
    _TQ_IDXSPLIT_DEPTH,
    _TQ_IDXSPLIT_CHECK,
    _TQ_IDXSPLIT_CHECK_BANDS,
    _TQ_IDXSPLIT_WRONG,
) = _tq_idxsplit_parse(_tq_os.environ)
_TQ_IDXSPLIT = None
_tq_idxsplit_said = False
# Unified key ("trunk" or "draft") -> ordered list of indexer layer prefixes.
_tq_idxsplit_layers: dict[str, list[str]] = {{}}


class _TqIdxSplit:
    def __init__(self, depth, check, bands, tp, pynccl, dcp_world=1, dcp_rank=0):
        self.depth = depth
        self.world = int(tp.world_size)
        self.rank = int(tp.rank_in_group)
        self.dcp_world = int(dcp_world)
        self.dcp_rank = int(dcp_rank)
        self.n_replicas = self.world // self.dcp_world
        self.replica_id = self.rank // self.dcp_world
        self.tp = tp
        self.pynccl = pynccl
        self.check = check
        self.check_asked = check
        self.bands = bands
        self.left: dict[tuple[str, int], int] = {{}}
        self.acc: dict[str, dict] = {{}}
        self.gathers = 0


def _tq_idxsplit_should_split(prefix: str, environ=None) -> bool:
    """Explicit MTP exclusion: all 21 GLM-5.4 trunk anchors (including Cycle-0
    layers 26, 30, 34, 38, 42, 46, 50) split; MTP draft indexers skip unless
    VLLM_TQ_INDEXER_TP_SPLIT_DRAFT=1."""
    env = _tq_os.environ if environ is None else environ
    if _tq_idxsplit_is_mtp_prefix(prefix) and env.get("VLLM_TQ_INDEXER_TP_SPLIT_DRAFT", "0") != "1":
        return False
    return True


def _tq_idxsplit_register(op) -> None:
    global _TQ_IDXSPLIT, _tq_idxsplit_said
    if _TQ_IDXSPLIT_DEPTH is None and _TQ_IDXSPLIT_WRONG is None:
        return
    try:
        prefix = str(op.k_cache.prefix)
        mkey = _tq_idxsplit_model_key(prefix)
        layers = _tq_idxsplit_layers.setdefault(mkey, [])
        if prefix not in layers:
            layers.append(prefix)
    except Exception:  # noqa: BLE001
        pass
    if _tq_idxsplit_said:
        return
    _tq_idxsplit_said = True
    try:
        if _TQ_IDXSPLIT_WRONG is not None:
            logger.warning("TQ_IDXSPLIT: OFF (%s)", _TQ_IDXSPLIT_WRONG)
            return
        tp = _tq_get_tp_group()
        world = int(tp.world_size)
        dcp_world = int(op.dcp_world_size)
        dcp_rank = int(op.dcp_rank)
        n_replicas = world // dcp_world if dcp_world >= 1 and world % dcp_world == 0 else 0
        pynccl = getattr(getattr(tp, "device_communicator", None), "pynccl_comm", None)
        if world < 2 or n_replicas < 2 or op.use_fp4_cache:
            return
        if current_platform.is_cuda() and (pynccl is None or getattr(pynccl, "disabled", True)):
            return
        _TQ_IDXSPLIT = _TqIdxSplit(
            _TQ_IDXSPLIT_DEPTH,
            _TQ_IDXSPLIT_CHECK,
            _TQ_IDXSPLIT_CHECK_BANDS,
            tp,
            pynccl if current_platform.is_cuda() else None,
            dcp_world=dcp_world,
            dcp_rank=dcp_rank,
        )
    except Exception as exc:  # noqa: BLE001
        _TQ_IDXSPLIT = None
        logger.warning("TQ_IDXSPLIT: setup failed (%s)", type(exc).__name__)


def _tq_idxsplit_all_gather(state, recv, send, per) -> None:
    state.gathers += 1
    if state.pynccl is not None:
        state.pynccl.all_gather(recv, send)
    else:
        dist.all_gather(
            [recv[j * per : (j + 1) * per] for j in range(state.world)],
            send,
            group=state.tp.device_group,
        )


def _tq_idxsplit_prefill(
    state,
    k_cache_prefix,
    prefill_chunks,
    prefill_kv_cache,
    q_quant,
    q_scale,
    weights,
    k_quant_full,
    k_scale_full,
    topk_indices_buffer,
    topk_tokens,
    use_fp4_cache,
    dcp_world_size,
    dcp_rank=0,
    cp_kv_cache_interleave_size=1,
):
    """Split prefill indexer scoring across TP replica groups with GLM-5.4 MTP exclusion."""
    if dcp_world_size != state.dcp_world or use_fp4_cache or q_scale is not None:
        return None
    if not _tq_idxsplit_should_split(str(k_cache_prefix)):
        return None
    groups = []
    first = -1
    for i, chunk in enumerate(prefill_chunks):
        if not chunk.skip_kv_gather:
            if first >= 0:
                groups.append((first, i))
            first = i
        elif first < 0:
            return None
    if first >= 0:
        groups.append((first, len(prefill_chunks)))
    todo = []
    for first, end in groups:
        head = prefill_chunks[first]
        context = head.total_seq_lens
        if context < state.depth * max(1, head.num_reqs) or prefill_chunks[end - 1].token_end <= head.token_start:
            continue
        if dcp_world_size == 1 and (head.local_total_seq_lens != context or head.max_local_total_seq_lens != context):
            continue
        if dcp_world_size > 1 and head.max_local_total_seq_lens <= 0:
            continue
        todo.append((first, end))
    if not todo:
        return None
    if q_quant.is_cuda and torch.cuda.is_current_stream_capturing():
        return None
    world, rank = state.world, state.rank
    n_rep, rep_id = state.n_replicas, state.replica_id
    mkey = _tq_idxsplit_model_key(str(k_cache_prefix))
    done = set()
    for first, end in todo:
        head = prefill_chunks[first]
        k_len = head.max_local_total_seq_lens if dcp_world_size > 1 else head.total_seq_lens
        group0 = head.token_start
        num_rows = prefill_chunks[end - 1].token_end - group0
        k_quant = k_quant_full[:k_len]
        k_scale = k_scale_full[:k_len]
        if head.local_total_seq_lens > 0:
            ops.cp_gather_indexer_k_quant_cache(
                prefill_kv_cache, k_quant, k_scale, head.block_table, head.local_cu_seq_lens
            )
        rep0 = group0 + (num_rows * rep_id) // n_rep
        rep1 = group0 + (num_rows * (rep_id + 1)) // n_rep
        mine0 = group0 + (num_rows * rank) // world
        mine1 = group0 + (num_rows * (rank + 1)) // world
        per = -(-num_rows // world)
        send = topk_indices_buffer.new_full((per, topk_tokens), -1)
        rep_out = send if dcp_world_size == 1 else topk_indices_buffer.new_full((rep1 - rep0, topk_tokens), -1)
        for i in range(first, end):
            chunk = prefill_chunks[i]
            row = max(rep0, chunk.token_start)
            stop = min(rep1, chunk.token_end)
            if row < stop:
                lo, hi = row - chunk.token_start, stop - chunk.token_start
                sub_out = rep_out[row - rep0 : stop - rep0]
                cu_ks = chunk.cu_seqlen_ks[lo:hi]
                cu_ke = chunk.cu_seqlen_ke[lo:hi]
                if head.local_total_seq_lens == 0:
                    logits = q_quant.new_empty((stop - row, 0), dtype=torch.float32)
                    sub_out.fill_(-1)
                else:
                    logits = fp8_fp4_mqa_logits(
                        (q_quant[row:stop], None),
                        (k_quant, k_scale.view(torch.float32).squeeze(-1)),
                        weights[row:stop],
                        cu_ks,
                        cu_ke,
                        chunk.max_seqlen_k,
                    )
                    ops.top_k_per_row_prefill(
                        logits, cu_ks, cu_ke, sub_out, logits.shape[0], logits.stride(0), logits.stride(1), topk_tokens
                    )
                if dcp_world_size > 1:
                    _merge_dcp_topk_global(
                        logits, sub_out, topk_tokens, dcp_rank, dcp_world_size, cp_kv_cache_interleave_size, row_starts=cu_ks
                    )
            done.add(id(chunk))
        if dcp_world_size > 1 and mine1 > mine0:
            send[: mine1 - mine0] = rep_out[mine0 - rep0 : mine1 - rep0]
        dest = topk_indices_buffer[group0 : group0 + num_rows, :topk_tokens]
        direct = num_rows % world == 0 and dest.is_contiguous()
        recv = dest if direct else topk_indices_buffer.new_empty((world * per, topk_tokens))
        _tq_idxsplit_all_gather(state, recv, send, per)
        if not direct:
            for j in range(world):
                lo, hi = (num_rows * j) // world, (num_rows * (j + 1)) // world
                if hi > lo:
                    dest[lo:hi] = recv[j * per : j * per + (hi - lo)]
    if state.check:
        acc = state.acc.setdefault(mkey, {{"layers": 0, "groups": 0}})
        acc["layers"] += 1
        acc["groups"] += len(todo)
        names = _tq_idxsplit_layers.get(mkey, ())
        if not names or str(k_cache_prefix) == names[-1]:
            state.acc.pop(mkey, None)
    return done
'''

TRAP3_SPARSE_INDEXER = FilePatch(
    group="idx_split",
    rel_path="model_executor/layers/sparse_attn_indexer.py",
    marker=f"{MARKER_PREFIX}:idxsplit-glm54",
    hunks=(
        Hunk(
            name="inject_glm54_idxsplit_helpers",
            old="# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.\nMXFP4_BLOCK_SIZE = 32\n",
            new=(
                "# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.\n"
                "MXFP4_BLOCK_SIZE = 32\n"
                + _IDXSPLIT_HELPERS
            ),
        ),
        Hunk(
            name="call_tq_idxsplit_prefill_before_chunk_loop",
            old=(
                "        for chunk in prefill_chunks:\n"
                "            cu_seqlen_ks = chunk.cu_seqlen_ks\n"
                "            cu_seqlen_ke = chunk.cu_seqlen_ke\n"
            ),
            new=(
                "        _tq_split_done = (\n"
                "            _tq_idxsplit_prefill(\n"
                "                _TQ_IDXSPLIT,\n"
                "                k_cache_prefix,\n"
                "                prefill_chunks,\n"
                "                prefill_kv_cache,\n"
                "                prefill_q,\n"
                "                prefill_q_scale,\n"
                "                prefill_weights,\n"
                "                k_quant_full,\n"
                "                k_scale_full,\n"
                "                topk_indices_buffer,\n"
                "                topk_tokens,\n"
                "                use_fp4_cache,\n"
                "                prefill_dcp_world_size,\n"
                "                dcp_rank=dcp_rank,\n"
                "                cp_kv_cache_interleave_size=cp_kv_cache_interleave_size,\n"
                "            )\n"
                "            if _TQ_IDXSPLIT is not None and candidate_blocks is None and not pcp_chunks\n"
                "            else None\n"
                "        )\n"
                "        for chunk in prefill_chunks:\n"
                "            if _tq_split_done is not None and id(chunk) in _tq_split_done:\n"
                "                continue\n"
                "            cu_seqlen_ks = chunk.cu_seqlen_ks\n"
                "            cu_seqlen_ke = chunk.cu_seqlen_ke\n"
            ),
        ),
        Hunk(
            name="register_indexer_layer_in_sparse_attn_indexer_init",
            old=(
                "                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()\n"
                "                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()\n"
                "\n"
                "    def forward_native(\n"
            ),
            new=(
                "                _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()\n"
                "                _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()\n"
                "\n"
                "        _tq_idxsplit_register(self)\n"
                "\n"
                "    def forward_native(\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 4: Anchored Dec-16 TQ_FAIR Scheduler (SRPT + 1/8 anti-starve + zero-copy)
# ==============================================================================

_TQ_FAIR_MODULE_HEADER = f'''
# {MARKER_PREFIX}:tq-fair-srpt-dec16
import os as _tq_fs_os


def _tq_fs_env_float(name: str, default: float) -> float:
    raw = _tq_fs_os.environ.get(name, "").strip()
    if not raw:
        return default
    return float(raw)


def _tq_fs_env_int(name: str, default: int) -> int:
    raw = _tq_fs_os.environ.get(name, "").strip()
    if not raw:
        return default
    return int(raw)


_TQ_FS_SHARE = _tq_fs_env_float("VLLM_TQ_FAIR_PREFILL_SHARE", 0.0)
_TQ_FS_STEPS = _tq_fs_env_int("VLLM_TQ_FAIR_DECODE_STEPS", 0)
# >= 512 keeps SM120 EXL3 x4c-ws8-v3 prefill cubins active.
_TQ_FS_CHUNK = max(1, _tq_fs_env_int("VLLM_TQ_FAIR_PREFILL_CHUNK", 512))
_TQ_FS_SHORT = max(0, _tq_fs_env_int("VLLM_TQ_FAIR_SHORT_TOKENS", 128))
_TQ_FS_MAXD = max(1, _tq_fs_env_int("VLLM_TQ_FAIR_MAX_DECODE_STEPS", 16))
_TQ_FS_ON = (0.05 <= _TQ_FS_SHARE <= 0.95) or (_TQ_FS_STEPS >= 1)
_TQ_FS_MODE = "share" if (0.05 <= _TQ_FS_SHARE <= 0.95) else "steps"
'''

_TQ_FAIR_METHODS = '''
    # ---- TQ_FAIR slice (SRPT + 1/8 anti-starve + zero-copy prefill re-entry) ----
    def _tq_fs_decide(self) -> tuple[bool, dict[str, int] | None, int]:
        """Allocate one prefill slice by SRPT (shortest remaining prefill first,
        FCFS tie-break, oldest-first every 8th contended prefill step for
        anti-starvation), or defer long prefills for a pure decode step."""
        long_reqs: list[tuple[int, int, str]] = []
        other = 0
        ready = False
        for idx, r in enumerate(self.running):
            need = (
                r.num_tokens_with_spec + r.num_output_placeholders - r.num_computed_tokens
            )
            if r.is_prefill_chunk:
                if need > _TQ_FS_SHORT:
                    long_reqs.append((need, idx, r.request_id))
                else:
                    other += need
            else:
                if self._needs_no_more_steps(r) or self.current_step < r.next_decode_eligible_step:
                    continue
                need = min(
                    need,
                    self.max_model_len
                    - r.num_computed_tokens
                    - self.num_sampled_tokens_per_step,
                )
                if need > 0:
                    ready = True
                    other += need
        if not ready:
            prefill_step = True
        elif _TQ_FS_MODE == "steps":
            prefill_step = self._tq_fs_dsteps >= _TQ_FS_STEPS
        else:
            p_out = any(kind == "P" for _, kind in self._tq_fs_recs.values())
            d_out = sum(1 for _, kind in self._tq_fs_recs.values() if kind == "D")
            prefill_step = (
                not p_out
                and self._tq_fs_owed - d_out * self._tq_fs_last_d <= 0.5 * self._tq_fs_last_d
            ) or self._tq_fs_dsteps >= _TQ_FS_MAXD
        if prefill_step:
            room = self.max_num_scheduled_tokens - other
            if self.waiting:
                room -= _TQ_FS_SHORT
            if room <= _TQ_FS_SHORT:
                room = _TQ_FS_CHUNK
            slice_budget = min(_TQ_FS_CHUNK, room)
            long_alloc: dict[str, int] = {}
            rem = slice_budget
            if long_reqs:
                if len(long_reqs) > 1:
                    if self._tq_fs_pstep_seq % 8 == 7:
                        # Anti-starvation: 1 in 8 contended steps serves the oldest long prefill first.
                        ordered = [long_reqs[0]] + sorted(long_reqs[1:])
                    else:
                        ordered = sorted(long_reqs)
                    self._tq_fs_pstep_seq += 1
                else:
                    ordered = long_reqs
                for need, _, rid in ordered:
                    if rem <= 0:
                        break
                    take = min(need, rem)
                    long_alloc[rid] = take
                    rem -= take
            wait_left = max(_TQ_FS_SHORT, rem) if _TQ_FS_SHORT > 0 else slice_budget
            return False, long_alloc, wait_left
        return True, None, 0

    def _tq_fs_note(self, scheduler_output, now: float, defer: bool, prefill_scheduled: bool) -> None:
        if not self._tq_fs_on or scheduler_output.total_num_scheduled_tokens <= 0:
            return
        kind = "D" if (defer or not prefill_scheduled) else "P"
        if kind == "P":
            self._tq_fs_dsteps = 0
        else:
            self._tq_fs_dsteps += 1
        self._tq_fs_recs[id(scheduler_output)] = (now, kind)

    def _tq_fs_done(self, scheduler_output) -> None:
        if not self._tq_fs_on:
            return
        rec = self._tq_fs_recs.pop(id(scheduler_output), None)
        if rec is None:
            return
        t0, kind = rec
        now = time.monotonic()
        dt = max(0.0, now - max(t0, self._tq_fs_last_done))
        self._tq_fs_last_done = now
        if kind == "P":
            if _TQ_FS_MODE == "share":
                self._tq_fs_owed += dt * (1.0 - _TQ_FS_SHARE) / _TQ_FS_SHARE
        elif kind == "D":
            self._tq_fs_last_d = dt
            if _TQ_FS_MODE == "share":
                self._tq_fs_owed = max(0.0, self._tq_fs_owed - dt)
'''

TRAP4_SCHEDULER = FilePatch(
    group="tq_fair",
    rel_path="v1/core/sched/scheduler.py",
    marker=f"{MARKER_PREFIX}:tq-fair-srpt-dec16",
    hunks=(
        Hunk(
            name="inject_tq_fair_env_constants",
            old="logger = init_logger(__name__)\n",
            new="logger = init_logger(__name__)\n" + _TQ_FAIR_MODULE_HEADER,
        ),
        Hunk(
            name="init_tq_fair_state_in_scheduler_init",
            old=(
                "        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)\n"
                "        self._aborted_kv_loads: set[str] = set()\n"
            ),
            new=(
                "        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)\n"
                "        self._aborted_kv_loads: set[str] = set()\n"
                "        self._tq_fs_on = bool(_TQ_FS_ON and self.scheduler_config.enable_chunked_prefill)\n"
                "        self._tq_fs_recs: dict[int, tuple[float, str]] = {}\n"
                "        self._tq_fs_owed = 0.0\n"
                "        self._tq_fs_last_d = 0.0\n"
                "        self._tq_fs_last_done = 0.0\n"
                "        self._tq_fs_dsteps = 1 << 30\n"
                "        self._tq_fs_pstep_seq = 0\n"
            ),
        ),
        Hunk(
            name="decide_tq_fair_slice_before_running_loop",
            old=(
                "        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:\n"
                "            # Floor the cap at a fair share of the input budget so it never\n"
                "            # cuts a request below max_num_batched_tokens / num requests.\n"
                "            long_prefill_token_threshold = max(\n"
                "                long_prefill_token_threshold, input_budget // num_eligible_reqs\n"
                "            )\n"
            ),
            new=(
                "        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:\n"
                "            # Floor the cap at a fair share of the input budget so it never\n"
                "            # cuts a request below max_num_batched_tokens / num requests.\n"
                "            long_prefill_token_threshold = max(\n"
                "                long_prefill_token_threshold, input_budget // num_eligible_reqs\n"
                "            )\n"
                "        _tq_fs_defer = False\n"
                "        _tq_fs_short_left = 0\n"
                "        _tq_fs_long_alloc: dict[str, int] | None = None\n"
                "        _tq_fs_wait_left = 0\n"
                "        if self._tq_fs_on and token_budget > 0 and num_eligible_reqs > 1:\n"
                "            _tq_fs_defer, _tq_fs_long_alloc, _tq_fs_wait_left = self._tq_fs_decide()\n"
                "            long_prefill_token_threshold = 0\n"
                "            _tq_fs_short_left = _TQ_FS_SHORT\n"
            ),
        ),
        Hunk(
            name="apply_tq_fair_srpt_cap_in_running_loop",
            old=(
                "            num_new_tokens = (\n"
                "                request.num_tokens_with_spec\n"
                "                + request.num_output_placeholders\n"
                "                - request.num_computed_tokens\n"
                "            )\n"
                "            if 0 < long_prefill_token_threshold < num_new_tokens:\n"
                "                num_new_tokens = long_prefill_token_threshold\n"
            ),
            new=(
                "            num_new_tokens = (\n"
                "                request.num_tokens_with_spec\n"
                "                + request.num_output_placeholders\n"
                "                - request.num_computed_tokens\n"
                "            )\n"
                "            if _tq_fs_defer and request.is_prefill_chunk and num_new_tokens > _TQ_FS_SHORT:\n"
                "                req_index += 1\n"
                "                continue\n"
                "            if (\n"
                "                _tq_fs_long_alloc is not None\n"
                "                and request.is_prefill_chunk\n"
                "                and num_new_tokens > _TQ_FS_SHORT\n"
                "            ):\n"
                "                _tq_alloc = _tq_fs_long_alloc.get(request.request_id, 0)\n"
                "                if _tq_alloc <= 0:\n"
                "                    req_index += 1\n"
                "                    continue\n"
                "                if num_new_tokens > _tq_alloc:\n"
                "                    num_new_tokens = _tq_alloc\n"
                "            elif 0 < long_prefill_token_threshold < num_new_tokens:\n"
                "                num_new_tokens = long_prefill_token_threshold\n"
            ),
        ),
        Hunk(
            name="apply_tq_fair_wait_cap_in_waiting_loop",
            old=(
                "                    if 0 < long_prefill_token_threshold < num_new_tokens:\n"
                "                        num_new_tokens = long_prefill_token_threshold\n"
            ),
            new=(
                "                    _tq_wait_cap = long_prefill_token_threshold\n"
                "                    if _tq_fs_defer and not pad_spec_decode:\n"
                "                        if _tq_fs_short_left <= 0:\n"
                "                            break\n"
                "                        _tq_wait_cap = _tq_fs_short_left\n"
                "                    elif _tq_fs_long_alloc is not None and not pad_spec_decode:\n"
                "                        if _tq_fs_wait_left <= 0:\n"
                "                            break\n"
                "                        _tq_wait_cap = _tq_fs_wait_left\n"
                "                    if 0 < _tq_wait_cap < num_new_tokens:\n"
                "                        num_new_tokens = _tq_wait_cap\n"
            ),
        ),
        Hunk(
            name="debit_tq_fair_wait_budget_in_waiting_loop",
            old=(
                "                num_scheduled_tokens[request_id] = num_new_tokens\n"
                "                token_budget -= num_new_tokens\n"
                "                input_budget -= num_new_tokens + draft_slots\n"
            ),
            new=(
                "                num_scheduled_tokens[request_id] = num_new_tokens\n"
                "                token_budget -= num_new_tokens\n"
                "                input_budget -= num_new_tokens + draft_slots\n"
                "                if _tq_fs_defer and not pad_spec_decode:\n"
                "                    _tq_fs_short_left -= num_new_tokens\n"
                "                elif _tq_fs_long_alloc is not None and not pad_spec_decode:\n"
                "                    _tq_fs_wait_left -= num_new_tokens\n"
            ),
        ),
        Hunk(
            name="record_tq_fair_step_and_define_helpers",
            old=(
                "        if (\n"
                "            self.skip_idle_steps\n"
                "            and not total_num_scheduled_tokens\n"
                "            and not self._has_decode_awaiting_cadence()\n"
                "        ):\n"
                "            self._idle_step = scheduler_output\n"
                "        return scheduler_output\n"
            ),
            new=(
                "        if (\n"
                "            self.skip_idle_steps\n"
                "            and not total_num_scheduled_tokens\n"
                "            and not self._has_decode_awaiting_cadence()\n"
                "        ):\n"
                "            self._idle_step = scheduler_output\n"
                "        self._tq_fs_note(scheduler_output, scheduled_timestamp, _tq_fs_defer, prefill_scheduled)\n"
                "        return scheduler_output\n"
                + _TQ_FAIR_METHODS
            ),
        ),
        Hunk(
            name="zero_copy_prefill_reentry_cached_request_data",
            old=(
                "            num_computed_tokens.append(req.num_computed_tokens)\n"
                "            num_output_tokens.append(\n"
                "                req.num_output_tokens + req.num_output_placeholders\n"
                "            )\n"
            ),
            new=(
                "            # Zero-copy prefill re-entry: prefill chunks with num_out == 0\n"
                "            # keep their prompt ids resident on workers without re-copying.\n"
                "            _tq_num_out = req.num_output_tokens + req.num_output_placeholders\n"
                "            num_computed_tokens.append(req.num_computed_tokens)\n"
                "            num_output_tokens.append(_tq_num_out)\n"
            ),
        ),
        Hunk(
            name="close_tq_fair_accounting_in_update_from_output",
            old=(
                "        if (\n"
                "            scheduler_output.total_num_scheduled_tokens\n"
                "            or scheduler_output is self._idle_step\n"
                "        ):\n"
                "            self._idle_step = None\n"
            ),
            new=(
                "        if (\n"
                "            scheduler_output.total_num_scheduled_tokens\n"
                "            or scheduler_output is self._idle_step\n"
                "        ):\n"
                "            self._idle_step = None\n"
                "        self._tq_fs_done(scheduler_output)\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 5: NUMA-local Single-Mmap CPU KV Offload + SWA-128 Exclusion + flock
# ==============================================================================

_SINGLE_MMAP_HELPERS = f'''
# {MARKER_PREFIX}:numa-single-mmap-offload
import fcntl as _tq_fcntl
import mmap as _tq_mmap
import os as _tq_os
import sys as _tq_sys


def _tq_resolve_host_2m_mode() -> tuple[str, str | None]:
    """Resolve VLLM_MOET_HOST_2M_PTE. Only 'off' and 'vmm' are accepted; 'uvm'
    is explicitly refused (fail-closed) due to bulk-DMA bandwidth regression."""
    raw = _tq_os.environ.get("VLLM_MOET_HOST_2M_PTE", "off").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return "off", None
    if raw == "vmm":
        return "vmm", None
    if raw == "uvm":
        raise ValueError(
            "VLLM_MOET_HOST_2M_PTE=uvm is refused for GLM-5.4 bulk-DMA CPU KV offload "
            "(regresses Copy-Engine DMA 57.1 -> 35.6 GB/s); use 'off' or 'vmm'."
        )
    raise ValueError(f"VLLM_MOET_HOST_2M_PTE must be 'off' or 'vmm', got {{raw!r}}")


def _tq_gpu_numa_node() -> int | None:
    if not (current_platform.is_cuda_alike() and torch.cuda.is_available()):
        return None
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        bdf = f"{{props.pci_domain_id:04x}}:{{props.pci_bus_id:02x}}:{{props.pci_device_id:02x}}.0"
        with open(f"/sys/bus/pci/devices/{{bdf}}/numa_node") as fh:
            node = int(fh.read().strip())
        return node if node >= 0 else None
    except OSError:
        return None


def _tq_numa_node_cpus(node: int) -> set[int] | None:
    try:
        with open(f"/sys/devices/system/node/node{{node}}/cpulist") as fh:
            spec = fh.read().strip()
        cpus: set[int] = set()
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                cpus.update(range(int(lo), int(hi) + 1))
            else:
                cpus.add(int(part))
        return cpus or None
    except OSError:
        return None


def _tq_load_host_2m_pte_mod():
    for cand in (
        _tq_os.environ.get("VLLM_MOET_ENGRAM_2M_DIR", ""),
        "/opt/vllm-moet/dsv41_sm120/engram_2m_pte",
    ):
        if cand and _tq_os.path.isdir(cand) and cand not in _tq_sys.path:
            _tq_sys.path.insert(0, cand)
    try:
        import host_2m_pte_sm120 as _h2m  # type: ignore[import-not-found]

        return _h2m
    except Exception:  # noqa: BLE001
        return None


class _TqSingleMmapOffloadRegion:
    """NUMA-local single anonymous mmap (or opt-in CUDA VMM 2 MiB PTE) region
    with cross-process flock rank-ordered cudaHostRegister."""

    def __init__(self, page_sizes: list[int], num_chunks: int, pin_memory: bool):
        ps = _tq_mmap.PAGESIZE
        self._mm: _tq_mmap.mmap | None = None
        self._h2m_buf = None
        self._base: torch.Tensor | None = None
        self.views: list[torch.Tensor] = []
        self.is_pinned = False
        self.numa_node: int | None = None
        self.host_2m_mode = "off"

        offsets: list[tuple[int, int, int]] = []
        cur = 0
        for pbytes in page_sizes:
            nbytes = num_chunks * pbytes
            offsets.append((cur, nbytes, pbytes))
            cur += ((nbytes + ps - 1) // ps) * ps
        self.total_size_bytes = cur
        if cur == 0:
            return

        req_mode, _ = _tq_resolve_host_2m_mode()
        lock_path = _tq_os.environ.get(
            "VLLM_MOET_OFFLOAD_PIN_LOCK", "/tmp/vllm-moet-kv-pin.lock"
        )
        lock_fd = _tq_os.open(lock_path, _tq_os.O_CREAT | _tq_os.O_RDWR, 0o600)
        try:
            _tq_fcntl.flock(lock_fd, _tq_fcntl.LOCK_EX)
            if req_mode == "vmm" and pin_memory and current_platform.is_cuda_alike():
                h2m = _tq_load_host_2m_pte_mod()
                if h2m is not None:
                    dev_idx = int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
                    numa_bind = _tq_os.environ.get("VLLM_TQ_OFFLOAD_NUMA_BIND", "1") != "0"
                    buf = h2m.Host2MBuffer(
                        cur,
                        mode="vmm",
                        devices=[dev_idx],
                        numa_node=None if numa_bind else "none",
                        prefault=None,
                        allow_fallback=False,
                    )
                    if getattr(buf, "mode", None) != "vmm":
                        buf.close()
                        raise RuntimeError("Refusing non-VMM host_2m_pte buffer")
                    self._h2m_buf = buf
                    self._base = buf.cpu_u8(nbytes=cur).view(torch.int8)
                    self.is_pinned = True
                    self.host_2m_mode = "vmm"
                    self.numa_node = buf.numa_node if getattr(buf, "numa_node", -1) >= 0 else None
                    for off, nbytes, pbytes in offsets:
                        self.views.append(self._base[off : off + nbytes].view(num_chunks, pbytes))
                    return

            numa_bind = _tq_os.environ.get("VLLM_TQ_OFFLOAD_NUMA_BIND", "1") != "0"
            target_node = _tq_gpu_numa_node() if numa_bind else None
            target_cpus = _tq_numa_node_cpus(target_node) if target_node is not None else None
            orig_aff = None
            if target_cpus is not None:
                try:
                    orig_aff = _tq_os.sched_getaffinity(0)
                    _tq_os.sched_setaffinity(0, target_cpus)
                    self.numa_node = target_node
                except OSError:
                    orig_aff = None
            try:
                self._mm = _tq_mmap.mmap(
                    -1,
                    cur,
                    flags=_tq_mmap.MAP_PRIVATE | _tq_mmap.MAP_ANONYMOUS,
                    prot=_tq_mmap.PROT_READ | _tq_mmap.PROT_WRITE,
                )
                try:
                    self._mm.madvise(getattr(_tq_mmap, "MADV_POPULATE_WRITE", 23), 0, cur)
                except OSError:
                    pass
                self._base = torch.frombuffer(memoryview(self._mm), dtype=torch.int8)
                if pin_memory and current_platform.is_cuda_alike():
                    if host_register(self._base.data_ptr(), cur):
                        self.is_pinned = True
            finally:
                if orig_aff is not None:
                    try:
                        _tq_os.sched_setaffinity(0, orig_aff)
                    except OSError:
                        pass
            for off, nbytes, pbytes in offsets:
                self.views.append(self._base[off : off + nbytes].view(num_chunks, pbytes))
        finally:
            try:
                _tq_fcntl.flock(lock_fd, _tq_fcntl.LOCK_UN)
            finally:
                _tq_os.close(lock_fd)

    def cleanup(self) -> None:
        if self._h2m_buf is not None:
            self.views.clear()
            self._base = None
            self._h2m_buf.close()
            self._h2m_buf = None
            self.is_pinned = False
            return
        if self.is_pinned and self._base is not None and current_platform.is_cuda_alike():
            host_unregister(self._base.data_ptr())
            self.is_pinned = False
        self.views.clear()
        self._base = None
        if self._mm is not None:
            self._mm.close()
            self._mm = None
'''

TRAP5_GPU_WORKER = FilePatch(
    group="kv_offload",
    rel_path="v1/kv_offload/cpu/gpu_worker.py",
    marker=f"{MARKER_PREFIX}:numa-single-mmap-offload",
    hunks=(
        Hunk(
            name="inject_single_mmap_and_flock_helpers",
            old="logger = init_logger(__name__)\n",
            new="logger = init_logger(__name__)\n" + _SINGLE_MMAP_HELPERS,
        ),
        Hunk(
            name="wire_single_mmap_in_cpu_offloading_worker",
            old=(
                "        cpu_tensors: list[torch.Tensor] = []\n"
                "        for t_idx, kv_cache_tensor in enumerate(kv_caches.tensors):\n"
                "            gpu_page_size_bytes = kv_cache_tensor.page_size_bytes\n"
                "            cpu_page_size_bytes = gpu_page_size_bytes * blocks_per_chunk\n"
                "\n"
                "            if canonical_bytes_per_block is not None:\n"
                "                assert mmap_region is not None\n"
                "                cpu_tensor = mmap_region.create_next_canonical_view(\n"
                "                    canonical_bytes_per_block[t_idx] * blocks_per_chunk\n"
                "                )\n"
                "            elif mmap_region is not None:\n"
                "                cpu_tensor = mmap_region.create_next_worker_view(cpu_page_size_bytes)\n"
                "            else:\n"
                "                t0 = time.monotonic()\n"
                "                cpu_tensor = torch.zeros(\n"
                "                    (num_cpu_chunks, cpu_page_size_bytes),\n"
                "                    dtype=torch.int8,\n"
                '                    device="cpu",\n'
                "                    pin_memory=pin_memory,\n"
                "                )\n"
                "                logger.debug(\n"
                '                    "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",\n'
                "                    num_cpu_chunks,\n"
                "                    cpu_page_size_bytes,\n"
                "                    num_cpu_chunks * cpu_page_size_bytes / 1e9,\n"
                "                    time.monotonic() - t0,\n"
                "                )\n"
                "\n"
                "            cpu_tensors.append(cpu_tensor)\n"
            ),
            new=(
                "        self._tq_single_mmap: _TqSingleMmapOffloadRegion | None = None\n"
                "        _use_single = (\n"
                "            mmap_region is None\n"
                "            and canonical_bytes_per_block is None\n"
                "            and num_cpu_chunks > 0\n"
                "            and len(kv_caches.tensors) > 0\n"
                '            and _tq_os.environ.get("VLLM_TQ_OFFLOAD_SINGLE_BUF", "1") != "0"\n'
                "        )\n"
                "        cpu_tensors: list[torch.Tensor] = []\n"
                "        if _use_single:\n"
                "            _page_sizes = [\n"
                "                kv_t.page_size_bytes * blocks_per_chunk for kv_t in kv_caches.tensors\n"
                "            ]\n"
                "            self._tq_single_mmap = _TqSingleMmapOffloadRegion(\n"
                "                _page_sizes, num_cpu_chunks, pin_memory\n"
                "            )\n"
                "            cpu_tensors = list(self._tq_single_mmap.views)\n"
                "            host_memory_is_pinned = self._tq_single_mmap.is_pinned\n"
                "        else:\n"
                "            _tq_resolve_host_2m_mode()\n"
                "            for t_idx, kv_cache_tensor in enumerate(kv_caches.tensors):\n"
                "                gpu_page_size_bytes = kv_cache_tensor.page_size_bytes\n"
                "                cpu_page_size_bytes = gpu_page_size_bytes * blocks_per_chunk\n"
                "\n"
                "                if canonical_bytes_per_block is not None:\n"
                "                    assert mmap_region is not None\n"
                "                    cpu_tensor = mmap_region.create_next_canonical_view(\n"
                "                        canonical_bytes_per_block[t_idx] * blocks_per_chunk\n"
                "                    )\n"
                "                elif mmap_region is not None:\n"
                "                    cpu_tensor = mmap_region.create_next_worker_view(cpu_page_size_bytes)\n"
                "                else:\n"
                "                    t0 = time.monotonic()\n"
                "                    cpu_tensor = torch.zeros(\n"
                "                        (num_cpu_chunks, cpu_page_size_bytes),\n"
                "                        dtype=torch.int8,\n"
                '                        device="cpu",\n'
                "                        pin_memory=pin_memory,\n"
                "                    )\n"
                "                    logger.debug(\n"
                '                        "torch.zeros pinned tensor %d×%d (%.2f GB): %.3f s",\n'
                "                        num_cpu_chunks,\n"
                "                        cpu_page_size_bytes,\n"
                "                        num_cpu_chunks * cpu_page_size_bytes / 1e9,\n"
                "                        time.monotonic() - t0,\n"
                "                    )\n"
                "\n"
                "                cpu_tensors.append(cpu_tensor)\n"
            ),
        ),
        Hunk(
            name="cleanup_single_mmap_on_shutdown",
            old=(
                "        if self._mmap_region is not None:\n"
                "            if handler_failed:\n"
            ),
            new=(
                "        if getattr(self, '_tq_single_mmap', None) is not None:\n"
                "            self._tq_single_mmap.cleanup()\n"
                "            self._tq_single_mmap = None\n"
                "        if self._mmap_region is not None:\n"
                "            if handler_failed:\n"
            ),
        ),
    ),
)

TRAP5_OFFLOAD_CONFIG = FilePatch(
    group="kv_offload",
    rel_path="distributed/kv_transfer/kv_connector/v1/offloading/config.py",
    marker=f"{MARKER_PREFIX}:exclude-swa128-from-cpu-offload",
    hunks=(
        Hunk(
            name="exclude_swa128_cycle1_groups_from_cpu_offload",
            old=(
                'def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:\n'
                "    if kv_cache_config.hisparse_host_num_blocks is None:\n"
                "        return kv_cache_config.prefix_cacheable_group_ids\n"
            ),
            new=(
                f"# {MARKER_PREFIX}:exclude-swa128-from-cpu-offload\n"
                'def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:\n'
                "    import os as _moet_os\n"
                "\n"
                "    if kv_cache_config.hisparse_host_num_blocks is None:\n"
                "        gids = kv_cache_config.prefix_cacheable_group_ids\n"
                '        if _moet_os.environ.get("VLLM_MOET_OFFLOAD_EXCLUDE_SWA", "1") == "1":\n'
                "            max_swa = int(\n"
                '                _moet_os.environ.get("VLLM_MOET_OFFLOAD_EXCLUDE_SWA_MAX_WINDOW", "128")\n'
                "            )\n"
                "            filtered = tuple(\n"
                "                gid\n"
                "                for gid in gids\n"
                "                if not (\n"
                "                    isinstance(\n"
                "                        kv_cache_config.kv_cache_groups[gid].manager_config.params,\n"
                "                        SlidingWindowManager.Params,\n"
                "                    )\n"
                "                    and kv_cache_config.kv_cache_groups[gid].manager_config.params.sliding_window\n"
                "                    <= max_swa\n"
                "                )\n"
                "            )\n"
                "            if filtered:\n"
                "                return filtered\n"
                "        return gids\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 6: DFlash2 SM120 (Dynamic-K, MM decode passthrough, WIDE_MAX_ROWS guard)
# ==============================================================================

TRAP6_DFLASH_CUDAGRAPH = FilePatch(
    group="dflash2",
    rel_path="v1/worker/gpu/spec_decode/dflash/cudagraph.py",
    marker=f"{MARKER_PREFIX}:dflash2-dynamic-k-cg",
    hunks=(
        Hunk(
            name="pass_num_tokens_to_prepare_forward",
            old="        prepare_forward: Callable[[int, dict[str, Any] | None], None],\n",
            new=f"        prepare_forward: Callable[..., None],  # {MARKER_PREFIX}:dflash2-dynamic-k-cg\n",
        ),
        Hunk(
            name="call_prepare_forward_with_num_tokens",
            old=(
                "            def forward(cg_mode: CUDAGraphMode) -> None:\n"
                "                prepare_forward(num_reqs, attn_metadata)\n"
            ),
            new=(
                "            def forward(cg_mode: CUDAGraphMode) -> None:\n"
                "                prepare_forward(num_reqs, attn_metadata, num_tokens)\n"
            ),
        ),
    ),
)

TRAP6_DFLASH_SPECULATOR = FilePatch(
    group="dflash2",
    rel_path="v1/worker/gpu/spec_decode/dflash/speculator.py",
    marker=f"{MARKER_PREFIX}:dflash2-sm120",
    hunks=(
        Hunk(
            name="add_dynamic_width_flag_to_dflash_speculator",
            old='    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses\n',
            new=(
                '    _speculator_name = "DFlash"  # For logging, so we can share methods with subclasses\n'
                f"    # {MARKER_PREFIX}:dflash2-sm120\n"
                "    _dynamic_query_width = False\n"
            ),
        ),
        Hunk(
            name="enable_mm_decode_passthrough_and_wide_envelope_guard",
            old=(
                "        # Multimodal inputs not currently supported.\n"
                "        self.supports_mm_inputs = False\n"
                "\n"
                "        # Fill-in: bonus + N mask queries; anchor-first: N queries, the anchor\n"
                "        # predicting the first draft token. See _prepare_dflash_inputs_kernel.\n"
                "        speculator_config = speculative_config.speculator_config\n"
                "        assert isinstance(speculator_config, DFlashSpeculatorConfig)\n"
                "        self.sample_from_anchor = speculator_config.sample_from_anchor\n"
                "        self.num_query_per_req = speculator_config.num_query_tokens\n"
            ),
            new=(
                "        import os as _moet_os\n"
                "\n"
                "        # Allow text-decode steps after screenshot/image prefill to continue\n"
                "        # speculating with DFlash2 when VLLM_MOET_DFLASH_ALLOW_MM_DECODE=1.\n"
                '        self._allow_mm_decode = _moet_os.environ.get("VLLM_MOET_DFLASH_ALLOW_MM_DECODE", "0") == "1"\n'
                "        self.supports_mm_inputs = self._allow_mm_decode\n"
                "\n"
                "        # Fill-in: bonus + N mask queries; anchor-first: N queries, the anchor\n"
                "        # predicting the first draft token. See _prepare_dflash_inputs_kernel.\n"
                "        speculator_config = speculative_config.speculator_config\n"
                "        assert isinstance(speculator_config, DFlashSpeculatorConfig)\n"
                "        self.sample_from_anchor = speculator_config.sample_from_anchor\n"
                "        self.num_query_per_req = speculator_config.num_query_tokens\n"
                '        _k_override = _moet_os.environ.get("VLLM_MOET_GLM54_DFLASH_K", "").strip()\n'
                "        self._glm54_dflash_k = (\n"
                "            max(1, min(int(_k_override), self.num_speculative_steps))\n"
                "            if _k_override\n"
                "            else self.num_speculative_steps\n"
                "        )\n"
                "        self._num_query_per_req_step = self.num_query_per_req\n"
                "        # Fail-closed EXL3 WIDE_MAX_ROWS envelope guard:\n"
                "        # MAX_SEQS * (1 + K) * 2 <= WIDE_MAX_ROWS.\n"
                '        if _moet_os.environ.get("VLLM_TQ_EXL3_MOE", "").strip() or _moet_os.environ.get("VLLM_MOET_EXL3_WIDE_MAX_ROWS", "").strip():\n'
                '            _wide_cap = int(_moet_os.environ.get("VLLM_MOET_EXL3_WIDE_MAX_ROWS", "256"))\n'
                "            _need_rows = self.max_num_reqs * (1 + self._glm54_dflash_k) * 2\n"
                "            if _need_rows > _wide_cap:\n"
                "                raise ValueError(\n"
                '                    f"DFlash2 + EXL3 WIDE_MAX_ROWS envelope exceeded: "\n'
                '                    f"MAX_SEQS={self.max_num_reqs} * (1 + K={self._glm54_dflash_k}) * 2 "\n'
                '                    f"= {_need_rows} > WIDE_MAX_ROWS={_wide_cap}. "\n'
                '                    f"Lower --max-num-seqs <= {_wide_cap // (2 * (1 + self._glm54_dflash_k))} "\n'
                '                    f"or lower VLLM_MOET_GLM54_DFLASH_K."\n'
                "                )\n"
            ),
        ),
        Hunk(
            name="capture_dynamic_query_lens_in_dflash_cudagraph",
            old=(
                "        self.query_cudagraph_manager = DFlashCudaGraphManager(\n"
                "            self.vllm_config,\n"
                "            self.device,\n"
                "            cudagraph_mode,\n"
                "            decode_query_lens={self.num_query_per_req: self.max_num_reqs},\n"
                "        )\n"
            ),
            new=(
                "        decode_query_lens = (\n"
                "            self.vllm_config.get_decode_cudagraph_query_lens(self.num_query_per_req)\n"
                "            if self._dynamic_query_width\n"
                "            and hasattr(self.vllm_config, 'get_decode_cudagraph_query_lens')\n"
                "            else {self.num_query_per_req: self.max_num_reqs}\n"
                "        )\n"
                "        self.query_cudagraph_manager = DFlashCudaGraphManager(\n"
                "            self.vllm_config,\n"
                "            self.device,\n"
                "            cudagraph_mode,\n"
                "            decode_query_lens=decode_query_lens,\n"
                "        )\n"
            ),
        ),
        Hunk(
            name="track_per_graph_query_width_in_prepare_graph_forward",
            old=(
                "    def _prepare_graph_forward(\n"
                "        self, num_reqs: int, attn_metadata: dict[str, Any] | None\n"
                "    ) -> None:\n"
                '        """The FULL graph\'s context step: combine the staged target hidden\n'
                '        states, publish the context anchor and store the context K/V."""\n'
                "        num_context = self._num_graph_context_tokens(num_reqs)\n"
            ),
            new=(
                "    def _prepare_graph_forward(\n"
                "        self,\n"
                "        num_reqs: int,\n"
                "        attn_metadata: dict[str, Any] | None,\n"
                "        num_query_tokens: int | None = None,\n"
                "    ) -> None:\n"
                '        """The FULL graph\'s context step: combine the staged target hidden\n'
                '        states, publish the context anchor and store the context K/V."""\n'
                "        self._num_query_per_req_step = (\n"
                "            num_query_tokens // num_reqs\n"
                "            if self._dynamic_query_width and num_query_tokens\n"
                "            else self.num_query_per_req\n"
                "        )\n"
                "        num_context = self._num_graph_context_tokens(num_reqs)\n"
            ),
        ),
        Hunk(
            name="apply_dynamic_k_and_mm_decode_in_propose",
            old=(
                "        if self.context_kv_only:\n"
                "            num_speculative_tokens = 0\n"
                "        num_reqs = input_batch.num_reqs\n"
                "        if dummy_run and dp_sync_state is not None:\n"
                "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
                "        num_target_tokens = input_batch.num_tokens\n"
                "        num_query_tokens = num_reqs * self.num_query_per_req\n"
            ),
            new=(
                "        if self.context_kv_only:\n"
                "            num_speculative_tokens = 0\n"
                "        elif (\n"
                "            self._allow_mm_decode\n"
                "            and mm_inputs is not None\n"
                "            and len(mm_inputs[0]) > 0\n"
                "            and bool(mm_inputs[1].any())\n"
                "        ):\n"
                "            # Active vision-token prefill step: sync context KV without drafting;\n"
                "            # subsequent text-decode steps have no active MM tokens and speculate normally.\n"
                "            num_speculative_tokens = 0\n"
                "        num_reqs = input_batch.num_reqs\n"
                "        if dummy_run and dp_sync_state is not None:\n"
                "            num_reqs = min(num_reqs, dp_sync_state.num_reqs)\n"
                "        num_target_tokens = input_batch.num_tokens\n"
                "        _eff_steps = self._glm54_dflash_k\n"
                "        if self._dynamic_query_width and num_speculative_tokens is not None:\n"
                "            _eff_steps = max(0, min(num_speculative_tokens, self._glm54_dflash_k))\n"
                "        _q_per_req = (\n"
                "            self.num_query_per_req - (self.num_speculative_steps - _eff_steps)\n"
                "            if self._dynamic_query_width\n"
                "            else self.num_query_per_req\n"
                "        )\n"
                "        self._num_query_per_req_step = _q_per_req\n"
                "        num_query_tokens = num_reqs * _q_per_req\n"
            ),
        ),
    ),
)

TRAP6_DFLASH2_SPECULATOR = FilePatch(
    group="dflash2",
    rel_path="v1/worker/gpu/spec_decode/dflash2/speculator.py",
    marker=f"{MARKER_PREFIX}:dflash2-dynamic-k",
    hunks=(
        Hunk(
            name="opt_in_dflash2_dynamic_query_width",
            old=(
                "class DFlash2Speculator(DFlashSpeculator):\n"
                '    _speculator_name = "DFlash2"\n'
            ),
            new=(
                "class DFlash2Speculator(DFlashSpeculator):\n"
                '    _speculator_name = "DFlash2"\n'
                f"    _dynamic_query_width = True  # {MARKER_PREFIX}:dflash2-dynamic-k\n"
            ),
        ),
        Hunk(
            name="respect_per_step_k_in_dflash2_prepare_and_score",
            old=(
                "    def _prepare_candidates(self, model_output, num_reqs):\n"
                "        num_sample = num_reqs * self.num_speculative_steps\n"
                "        hidden_states = model_output[self.sample_indices[:num_sample]].view(\n"
                "            num_reqs, self.num_speculative_steps, -1\n"
                "        )\n"
                "        candidate_ids, unary_logits = self.model.compute_candidates(\n"
                "            hidden_states.flatten(0, 1)\n"
                "        )\n"
                "        candidate_ids = candidate_ids.view(\n"
                "            num_reqs, self.num_speculative_steps, self.top_k\n"
                "        )\n"
                "        scores = self._score_candidates(\n"
                "            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states\n"
                "        )\n"
                "        return candidate_ids, scores\n"
                "\n"
                "    def _score_candidates(\n"
                "        self,\n"
                "        candidate_ids: torch.Tensor,\n"
                "        unary_logits: torch.Tensor,\n"
                "        hidden_states: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        num_reqs = candidate_ids.shape[0]\n"
                "        anchor_token_ids = self.input_buffers.input_ids[\n"
                "            : num_reqs * self.num_query_per_req : self.num_query_per_req\n"
                "        ]\n"
            ),
            new=(
                "    def _prepare_candidates(self, model_output, num_reqs):\n"
                "        _steps = max(1, self._num_query_per_req_step - (0 if self.sample_from_anchor else 1))\n"
                "        num_sample = num_reqs * _steps\n"
                "        hidden_states = model_output[self.sample_indices[:num_sample]].view(\n"
                "            num_reqs, _steps, -1\n"
                "        )\n"
                "        candidate_ids, unary_logits = self.model.compute_candidates(\n"
                "            hidden_states.flatten(0, 1)\n"
                "        )\n"
                "        candidate_ids = candidate_ids.view(num_reqs, _steps, self.top_k)\n"
                "        scores = self._score_candidates(\n"
                "            candidate_ids, unary_logits.view_as(candidate_ids), hidden_states\n"
                "        )\n"
                "        return candidate_ids, scores\n"
                "\n"
                "    def _score_candidates(\n"
                "        self,\n"
                "        candidate_ids: torch.Tensor,\n"
                "        unary_logits: torch.Tensor,\n"
                "        hidden_states: torch.Tensor,\n"
                "    ) -> torch.Tensor:\n"
                "        num_reqs = candidate_ids.shape[0]\n"
                "        _q_step = self._num_query_per_req_step\n"
                "        anchor_token_ids = self.input_buffers.input_ids[\n"
                "            : num_reqs * _q_step : _q_step\n"
                "        ]\n"
            ),
        ),
    ),
)


ALL_PATCHES: tuple[FilePatch, ...] = (
    TRAP1_CONVERTOR,
    TRAP1_LINEAR_KERNELS,
    TRAP1_MOE_ORACLE,
    TRAP2_MODEL_CONFIG,
    TRAP2_FLASHINFER_BACKEND,
    TRAP2_FLASHINFER_SM120_IMPL,
    TRAP2_GLM_LOOP_ATTENTION,
    TRAP2_GLM_LOOP_MODEL,
    TRAP2_INDEXER,
    TRAP3_SPARSE_INDEXER,
    TRAP4_SCHEDULER,
    TRAP5_GPU_WORKER,
    TRAP5_OFFLOAD_CONFIG,
    TRAP6_DFLASH_CUDAGRAPH,
    TRAP6_DFLASH_SPECULATOR,
    TRAP6_DFLASH2_SPECULATOR,
)

ALL_GROUPS: tuple[str, ...] = (
    "mxfp8",
    "mla_sm120",
    "idx_split",
    "tq_fair",
    "kv_offload",
    "dflash2",
)


def apply_file_patch(
    vllm_root: pathlib.Path,
    fp: FilePatch,
    *,
    apply: bool,
    allow_partial: bool = False,
) -> str:
    path = vllm_root / fp.rel_path
    if not path.is_file():
        if allow_partial:
            return "skipped-missing"
        raise FileNotFoundError(f"Target vLLM file not found: {path}")

    src = path.read_text(encoding="utf-8")
    if fp.marker in src:
        # Verify all expected post-patch markers/hunks exist and compile cleanly.
        compile(ast.parse(src, filename=str(path)), str(path), "exec")
        return "already-patched"

    out = src
    for hunk in fp.hunks:
        count = out.count(hunk.old)
        if count != 1:
            raise AssertionError(
                f"Anchor mismatch in {fp.rel_path} [{fp.group}/{hunk.name}]: "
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


def run_patcher(
    vllm_root: pathlib.Path,
    *,
    apply: bool,
    groups: tuple[str, ...] | None = None,
    allow_partial: bool = False,
) -> dict[str, str]:
    selected = set(groups) if groups else set(ALL_GROUPS)
    unknown = selected - set(ALL_GROUPS)
    if unknown:
        raise ValueError(f"Unknown patch group(s): {sorted(unknown)}; valid: {ALL_GROUPS}")
    results: dict[str, str] = {}
    for fp in ALL_PATCHES:
        if fp.group not in selected:
            continue
        results[fp.rel_path] = apply_file_patch(
            vllm_root, fp, apply=apply, allow_partial=allow_partial
        )
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Anchored, idempotent GLM-5.4 SM120 patcher for vLLM PR #77220 (f7cfc345b9)."
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify anchors without modifying files")
    mode.add_argument("--apply", action="store_true", help="Apply patches in place with AST check")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None, help="Path to vllm package root")
    ap.add_argument(
        "--only",
        type=str,
        default="",
        help=f"Comma-separated subset of patch groups: {','.join(ALL_GROUPS)}",
    )
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip target files absent from a partial checkout (e.g. PR overlay directory)",
    )
    args = ap.parse_args(argv)

    vllm_root = discover_vllm_root(args.vllm_root)
    groups = tuple(g.strip() for g in args.only.split(",") if g.strip()) or None
    results = run_patcher(
        vllm_root, apply=args.apply, groups=groups, allow_partial=args.allow_partial
    )
    mode_tag = "apply" if args.apply else "check"
    for rel, status in results.items():
        print(f"[{mode_tag}] {rel}: {status}")
    counts: dict[str, int] = {}
    for status in results.values():
        counts[status] = counts.get(status, 0) + 1
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"patch_glm54_sm120 ({mode_tag}): {len(results)} files ({summary})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
