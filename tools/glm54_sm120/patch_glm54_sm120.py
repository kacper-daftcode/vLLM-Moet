#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent vLLM PR #77220 (f7cfc345b9) SM120 patcher for GLM-5.4.

Fixes all six verified SM120 integration traps in upstream PR #77220:

  1. mxfp8      Native SM120 MXFP8 (QMMA.SF.16832), hybrid NVFP4/EXL3 loading &
                Marlin MoE guard:
                - `transformers_utils/model_arch_config_convertor.py`: skip the
                  `quant_method: "mxfp8" -> "fp8"` DeepGEMM rewrite on `sm_120` so
                  dense/MLA/shared MXFP8 weights load via `ModelOptMxFp8Config` +
                  `remap_mxfp8_scales` -> native SM120 `FlashInferCutlassMxfp8LinearKernel`
                  / `B12xMxfp8LinearKernel`.
                - `model_executor/kernels/linear/__init__.py`: prioritize
                  `B12xMxfp8LinearKernel` ahead of `MarlinMxfp8LinearKernel`.
                - `model_executor/layers/fused_moe/oracle/mxfp8.py`: skip silent
                  W8A16 `Fp8MoeBackend.MARLIN` on `sm_120` (allowing later non-Marlin
                  backends to run) and raise fail-closed only if no non-Marlin
                  backend succeeds, unless `VLLM_MOET_GLM54_ALLOW_MARLIN_MOE=1`.
                - `model_executor/layers/quantization/modelopt.py`: default
                  `moe_quant_format="nvfp4-pack-quantized"` and `group_size=16`
                  in `ModelOptMxFp8Config.from_config` for hybrid MXFP8+NVFP4
                  checkpoints (`Inferact/GLM-5.4-NVFP4`).
                - `models/glm_loop/common/mxfp8.py`: accept both `"modelopt_mxfp8"`
                  and `"exl3"` in `remap_mxfp8_scales`.

  2. mla_sm120  SM120 Dual-Bank & Single-Bank Sparse MLA + KV Dtypes + Indexer:
                - `model_executor/models/config.py`: lift `FLASHINFER_MLA_SPARSE_SM120`
                  ban in `GlmLoopForCausalLMConfig`, auto-select it on `sm_120`, and
                  allow `fp8_ds_mla`, `nvfp4_ds_mla`, and `trellis_mla`.
                - `v1/attention/backends/mla/flashinfer_mla_sparse.py` and
                  `v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py`: enable
                  `sliding_window != None`, `nvfp4_ds_mla` (352 B) and `trellis_mla`
                  (400 B), fail-closed `DCP > 1` guard, `prepare_sparse_bank` /
                  `forward_sparse_bank`, and exact 36-arg `glm54_launch_dualbank_mla_sm120`
                  wired into BOTH dual-bank `forward_dual_bank()` (`window_size=128`)
                  and single-bank `forward_mqa()` (`window_size=0`).
                - `models/glm_loop/nvidia/attention.py` and `model.py`: recognize
                  `FlashInferMLASparseSM120Impl`, wire single-launch dual-bank MLA
                  and optional 15-arg fused damp-gate boundary
                  (`glm54_launch_loop_gate_commit_rmsnorm_sm120`).
                - `v1/attention/backends/mla/indexer.py`: enable SM120 flattened
                  device query lens and `VLLM_TQ_INDEXER_PREFILL_FACTOR` scaling.

  3. idx_split  GLM-5.4 `IDX_SPLIT` 21/21 trunk coverage + MTP exclusion + SM120 Top-K:
                - `model_executor/layers/sparse_attn_indexer.py`: replace
                  `len(_tq_idxsplit_layers[buf.data_ptr()]) <= 1` with explicit MTP
                  prefix exclusion (`".mtp_block." in prefix`), unified trunk
                  self-check accumulator key, and compressed-row `row_ends = cu_ke - cu_ks`
                  bounds for `top_k_per_row_prefill` / `_merge_dcp_topk_global`.
                - `model_executor/layers/indexer_topk.py`: wire exact 8-arg
                  `glm54_launch_dsa_radix_topk2048_sm120` (`VLLM_MOET_GLM54_TOPK_SO`)
                  into `SparseIndexerTopk` on `sm_120`.

  4. tq_fair    Anchored Dec-16 `TQ_FAIR` scheduler (`SRPT + 1/8 anti-starve`):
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
                  (`VLLM_MOET_OFFLOAD_EXCLUDE_SWA=1`) with accurate selected-group
                  `worker_kv_bytes_per_block`.

  6. dflash2    DFlash2 SM120 config-time K override & EXL3 `WIDE_MAX_ROWS` guard:
                - `config/speculative.py`: config-time `VLLM_MOET_GLM54_DFLASH_K`
                  override in `SpeculativeConfig` so all draft buffers,
                  `CandidateSampler.num_steps`, and CUDA graphs agree 100%.
                - `v1/worker/gpu/spec_decode/dflash/speculator.py`: fail-closed
                  `MAX_SEQS * (1 + K) * 2 <= WIDE_MAX_ROWS` envelope validation.

  7. ipc_ar     SM120 PCIe Gen5 CUDA IPC Inbound-Pull BF16 AllReduce (TP4 & TP8):
                - `distributed/device_communicators/cuda_communicator.py`: opt-in
                  `VLLM_MOET_GLM54_PCIE_IPC_AR=1` wiring for `Sm120PcieIpcAllReduce`
                  (`tools.glm54_sm120.pcie_ipc_ar_sm120`, 2-level hierarchical TP8
                  opening 4 IPC handles/GPU, 3 for TP4, zero-host-barrier CUDA
                  Graph `dev_gen_counter`, configurable `VLLM_MOET_GLM54_PCIE_IPC_MAX_BYTES`
                  defaulting to 3 MiB = `T <= 256` at `H = 6144` BF16).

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
                "\n"
                '    raise ValueError("No MXFP8 MoE backends available.")\n'
            ),
            new=(
                "    # Auto-select: pick the first supported backend.\n"
                "    backends = prioritize_humming(list(_SUPPORTED_BACKENDS))\n"
                "    _moet_skipped_marlin = False\n"
                "    for backend in backends:\n"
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
                "                _moet_skipped_marlin = True\n"
                "                continue\n"
                "        try:\n"
                "            experts_cls = _select_kernel_cls(backend, config)\n"
                "        except ValueError:\n"
                "            continue\n"
                "        return backend, experts_cls\n"
                "\n"
                "    if _moet_skipped_marlin:\n"
                "        raise RuntimeError(\n"
                '            "Refusing silent W8A16 Marlin MXFP8 MoE fallback on SM120. "\n'
                '            "Serve routed experts with EXL3 (--quantization exl3), "\n'
                '            "NVFP4, or MXFP4, or explicitly opt in with "\n'
                '            "VLLM_MOET_GLM54_ALLOW_MARLIN_MOE=1."\n'
                "        )\n"
                '    raise ValueError("No MXFP8 MoE backends available.")\n'
            ),
        ),
    ),
)

TRAP1_MODELOPT_MXFP8 = FilePatch(
    group="mxfp8",
    rel_path="model_executor/layers/quantization/modelopt.py",
    marker=f"{MARKER_PREFIX}:modelopt-mxfp8-nvfp4-hybrid",
    hunks=(
        Hunk(
            name="default_nvfp4_format_and_group_size_for_hybrid_mxfp8_checkpoints",
            old=(
                '        if "quantization" not in config and not config.get("quant_algo"):\n'
                '            moe_quant_algo = (config.get("moe_quant_algo") or "").upper() or None\n'
                "            if moe_quant_algo is not None and (\n"
                '                moe_quant_algo != "NVFP4"\n'
                '                or config.get("moe_quant_format") != "nvfp4-pack-quantized"\n'
                '                or config.get("group_size") != 16\n'
                "            ):\n"
                "                raise ValueError(\n"
                '                    "Unsupported MXFP8 checkpoint MoE quantization: "\n'
                "                    f\"moe_quant_algo={config.get('moe_quant_algo')!r}, \"\n"
                "                    f\"moe_quant_format={config.get('moe_quant_format')!r}, \"\n"
                "                    f\"group_size={config.get('group_size')!r}.\"\n"
                "                )\n"
            ),
            new=(
                '        if "quantization" not in config and not config.get("quant_algo"):\n'
                f"            # {MARKER_PREFIX}:modelopt-mxfp8-nvfp4-hybrid\n"
                '            moe_quant_algo = (config.get("moe_quant_algo") or "").upper() or None\n'
                '            moe_quant_format = config.get("moe_quant_format")\n'
                '            group_size = config.get("group_size")\n'
                '            if moe_quant_algo == "NVFP4" and (\n'
                '                list(config.get("weight_block_size") or ()) == [1, 32]\n'
                '                or config.get("moe_nvfp4_layers") is not None\n'
                "            ):\n"
                "                if moe_quant_format is None:\n"
                '                    moe_quant_format = "nvfp4-pack-quantized"\n'
                "                if group_size is None:\n"
                "                    group_size = 16\n"
                "            if moe_quant_algo is not None and (\n"
                '                moe_quant_algo != "NVFP4"\n'
                '                or moe_quant_format != "nvfp4-pack-quantized"\n'
                "                or group_size != 16\n"
                "            ):\n"
                "                raise ValueError(\n"
                '                    "Unsupported MXFP8 checkpoint MoE quantization: "\n'
                "                    f\"moe_quant_algo={config.get('moe_quant_algo')!r}, \"\n"
                '                    f"moe_quant_format={moe_quant_format!r}, "\n'
                '                    f"group_size={group_size!r}."\n'
                "                )\n"
            ),
        ),
    ),
)

TRAP1_GLM_LOOP_MXFP8 = FilePatch(
    group="mxfp8",
    rel_path="models/glm_loop/common/mxfp8.py",
    marker=f"{MARKER_PREFIX}:glm-loop-mxfp8-scales-exl3",
    hunks=(
        Hunk(
            name="accept_exl3_in_remap_mxfp8_scales",
            old=(
                '    modelopt = quant_config is not None and quant_config.get_name() == "modelopt_mxfp8"\n'
            ),
            new=(
                f"    # {MARKER_PREFIX}:glm-loop-mxfp8-scales-exl3\n"
                "    modelopt = quant_config is not None and quant_config.get_name() in (\n"
                '        "modelopt_mxfp8",\n'
                '        "exl3",\n'
                "    )\n"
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
            name="accept_nvfp4_and_trellis_and_reject_dcp_in_sm120_supports_combination",
            old=(
                "        if kv_cache_dtype not in (\n"
                "            None,\n"
                '            "auto",\n'
                '            "fp8",\n'
                '            "fp8_e4m3",\n'
                '            "fp8_ds_mla",\n'
                "        ):\n"
                '            return "kv_cache_dtype not supported"\n'
                "        vllm_config = get_current_vllm_config()\n"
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
                "        vllm_config = get_current_vllm_config()\n"
                "        if (\n"
                "            vllm_config.parallel_config is not None\n"
                "            and vllm_config.parallel_config.decode_context_parallel_size > 1\n"
                "        ):\n"
                "            return (\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 does not support "\n'
                '                f"decode_context_parallel_size={vllm_config.parallel_config.decode_context_parallel_size} > 1"\n'
                "            )\n"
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
                "_MOET_DUALBANK_FN = None\n"
                "_MOET_DUALBANK_CHECKED = False\n"
                "_DUALBANK_SPLITK_BUFFERS: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}\n"
                "_MOET_DUALBANK_ARGTYPES = (\n"
                "    _moet_ctypes.c_int,     # 1. kv_format (0=nvfp4_ds_mla, 1=trellis_mla)\n"
                "    _moet_ctypes.c_int,     # 2. nvfp4_layout\n"
                "    _moet_ctypes.c_float,   # 3. nvfp4_latent_global_scale (<=0 => auto)\n"
                "    _moet_ctypes.c_int,     # 4. h_local (16=TP4, 8=TP8)\n"
                "    _moet_ctypes.c_int,     # 5. num_splits (1..32)\n"
                "    _moet_ctypes.c_int,     # 6. dual_half_smem (0 or 1)\n"
                "    _moet_ctypes.c_void_p,  # 7. q_ptr\n"
                "    _moet_ctypes.c_int64,   # 8. q_stride_tok\n"
                "    _moet_ctypes.c_int64,   # 9. q_stride_head\n"
                "    _moet_ctypes.c_void_p,  # 10. prefix_kv_ptr\n"
                "    _moet_ctypes.c_int64,   # 11. prefix_kv_row_stride\n"
                "    _moet_ctypes.c_void_p,  # 12. prefix_logical_topk\n"
                "    _moet_ctypes.c_int64,   # 13. prefix_topk_stride\n"
                "    _moet_ctypes.c_int,     # 14. prefix_topk_len\n"
                "    _moet_ctypes.c_void_p,  # 15. prefix_block_table\n"
                "    _moet_ctypes.c_int64,   # 16. prefix_bt_stride\n"
                "    _moet_ctypes.c_int,     # 17. prefix_max_blocks\n"
                "    _moet_ctypes.c_void_p,  # 18. window_kv_ptr\n"
                "    _moet_ctypes.c_int64,   # 19. window_kv_row_stride\n"
                "    _moet_ctypes.c_void_p,  # 20. seq_pos_1d\n"
                "    _moet_ctypes.c_int,     # 21. window_size (0=single-bank, 128=dual-bank)\n"
                "    _moet_ctypes.c_void_p,  # 22. window_block_table\n"
                "    _moet_ctypes.c_int64,   # 23. window_bt_stride\n"
                "    _moet_ctypes.c_int,     # 24. window_max_blocks\n"
                "    _moet_ctypes.c_void_p,  # 25. req_ids\n"
                "    _moet_ctypes.c_void_p,  # 26. trellis_lut\n"
                "    _moet_ctypes.c_void_p,  # 27. prefix_tmap_desc\n"
                "    _moet_ctypes.c_void_p,  # 28. out_ptr\n"
                "    _moet_ctypes.c_int64,   # 29. out_stride_tok\n"
                "    _moet_ctypes.c_int64,   # 30. out_stride_head\n"
                "    _moet_ctypes.c_void_p,  # 31. partial_o\n"
                "    _moet_ctypes.c_void_p,  # 32. partial_lse\n"
                "    _moet_ctypes.c_int,     # 33. num_tokens\n"
                "    _moet_ctypes.c_int,     # 34. page_shift\n"
                "    _moet_ctypes.c_float,   # 35. sm_scale\n"
                "    _moet_ctypes.c_void_p,  # 36. stream\n"
                ")\n"
                "_MOET_DUALBANK_STRIDED_ARGTYPES = (\n"
                "    *_MOET_DUALBANK_ARGTYPES[:32],\n"
                "    _moet_ctypes.c_int64,   # 33. prefix_block_stride_rows (BLNHC)\n"
                "    _moet_ctypes.c_int64,   # 34. window_block_stride_rows (BLNHC)\n"
                "    *_MOET_DUALBANK_ARGTYPES[32:],\n"
                ")\n"
                "_MOET_DUALBANK_STRIDED_FN = None\n"
                "\n"
                "\n"
                "def _load_glm54_dualbank_lib():\n"
                "    global _MOET_DUALBANK_LIB, _MOET_DUALBANK_FN, _MOET_DUALBANK_STRIDED_FN, _MOET_DUALBANK_CHECKED\n"
                "    if _MOET_DUALBANK_CHECKED:\n"
                "        return _MOET_DUALBANK_FN\n"
                "    _MOET_DUALBANK_CHECKED = True\n"
                '    if _moet_os.environ.get("VLLM_MOET_GLM54_DUALBANK_FUSED", "1") == "0":\n'
                "        return None\n"
                "    so_path = _moet_os.environ.get(\n"
                '        "VLLM_MOET_GLM54_DUALBANK_SO",\n'
                '        "/opt/vllm-moet/glm54_sm120/lib/libglm54_dualbank_mla_sm120.so",\n'
                "    )\n"
                "    if so_path and _moet_os.path.isfile(so_path):\n"
                "        try:\n"
                "            lib = _moet_ctypes.CDLL(so_path)\n"
                "            fn = lib.glm54_launch_dualbank_mla_sm120\n"
                "            fn.argtypes = list(_MOET_DUALBANK_ARGTYPES)\n"
                "            fn.restype = _moet_ctypes.c_int\n"
                "            _MOET_DUALBANK_LIB = lib\n"
                "            _MOET_DUALBANK_FN = fn\n"
                "            sfn = getattr(lib, 'glm54_launch_dualbank_mla_strided_sm120', None)\n"
                "            if sfn is not None:\n"
                "                sfn.argtypes = list(_MOET_DUALBANK_STRIDED_ARGTYPES)\n"
                "                sfn.restype = _moet_ctypes.c_int\n"
                "                _MOET_DUALBANK_STRIDED_FN = sfn\n"
                "        except (OSError, AttributeError):\n"
                "            _MOET_DUALBANK_LIB = None\n"
                "            _MOET_DUALBANK_FN = None\n"
                "            _MOET_DUALBANK_STRIDED_FN = None\n"
                "    return _MOET_DUALBANK_FN\n"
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
            name="fail_closed_dcp_gt_1_in_sm120_impl_init",
            old=(
                "        vllm_config = get_current_vllm_config()\n"
                "        model_type = None\n"
            ),
            new=(
                "        vllm_config = get_current_vllm_config()\n"
                "        if (\n"
                "            vllm_config.parallel_config is not None\n"
                "            and vllm_config.parallel_config.decode_context_parallel_size > 1\n"
                "        ):\n"
                "            raise NotImplementedError(\n"
                '                "FLASHINFER_MLA_SPARSE_SM120 does not support "\n'
                '                f"decode_context_parallel_size={vllm_config.parallel_config.decode_context_parallel_size} > 1 "\n'
                '                "(use DCP=1 to prevent silent attention corruption)."\n'
                "            )\n"
                "        model_type = None\n"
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
                "        self._trellis_lut: torch.Tensor | None = None\n"
                "\n"
                "    def reserve_workspace(self) -> None:\n"
                "        if self._workspace_buffer is None and torch.cuda.is_available():\n"
                "            dev = torch.device(\n"
                '                "cuda", torch.accelerator.current_device_index()\n'
                "            )\n"
                "            self._workspace_buffer = _get_workspace_buffer(dev)\n"
                '            if self.kv_cache_dtype in ("nvfp4_ds_mla", "trellis_mla"):\n'
                "                # Shared module-level Split-K workspace pre-allocated ONCE per\n"
                "                # (device, h_local) across all 106 layers (12 MiB total vs 848 MiB!)\n"
                "                _pre_slots = 768 if self.num_heads <= 8 else 384\n"
                "                self._ensure_dualbank_splitk_buffers(2, _pre_slots // 2, self.num_heads, dev)\n"
                "\n"
                "    def _get_trellis_lut(self, device: torch.device) -> torch.Tensor | None:\n"
                "        if self._trellis_lut is not None:\n"
                "            if self._trellis_lut.device != device or self._trellis_lut.dtype != torch.float16:\n"
                "                self._trellis_lut = self._trellis_lut.to(device=device, dtype=torch.float16).contiguous()\n"
                "            return self._trellis_lut\n"
                '        lut_path = _moet_os.environ.get("VLLM_MOET_GLM54_TRELLIS_LUT", "").strip()\n'
                "        if not lut_path or not _moet_os.path.isfile(lut_path):\n"
                "            return None\n"
                "        try:\n"
                '            if lut_path.endswith(".pt"):\n'
                "                lut = torch.load(lut_path, map_location=device, weights_only=True)\n"
                '            elif lut_path.endswith(".npy"):\n'
                "                import numpy as _moet_np\n"
                "\n"
                "                lut = torch.from_numpy(_moet_np.load(lut_path))\n"
                "            else:\n"
                '                with open(lut_path, "rb") as fh:\n'
                "                    raw = fh.read()\n"
                "                lut = torch.frombuffer(bytearray(raw), dtype=torch.float16)\n"
                "            lut = lut.to(device=device, dtype=torch.float16).reshape(-1).contiguous()\n"
                "            if lut.numel() != 4096:\n"
                "                return None\n"
                "            self._trellis_lut = lut\n"
                "            return self._trellis_lut\n"
                "        except (OSError, ValueError, RuntimeError):\n"
                "            return None\n"
                "\n"
                "    def _ensure_dualbank_splitk_buffers(\n"
                "        self, num_splits: int, num_tokens: int, h_local: int, device: torch.device\n"
                "    ) -> tuple[int, int]:\n"
                "        if num_splits <= 1:\n"
                "            return 0, 0\n"
                "        dev_idx = (\n"
                "            device.index\n"
                "            if device.index is not None\n"
                '            else (-1 if device.type == "cpu" else torch.cuda.current_device())\n'
                "        )\n"
                "        key = (dev_idx, h_local)\n"
                "        min_slots = 768 if h_local <= 8 else 384\n"
                "        slots = max(num_splits * num_tokens, min_slots)\n"
                "        need_o = slots * h_local * self.kv_lora_rank\n"
                "        need_lse = slots * h_local\n"
                "        entry = _DUALBANK_SPLITK_BUFFERS.get(key)\n"
                "        if (\n"
                "            entry is None\n"
                "            or entry[0].device != device\n"
                "            or entry[0].numel() < need_o\n"
                "            or entry[1].numel() < need_lse\n"
                "        ):\n"
                "            po = torch.empty((need_o,), dtype=torch.float32, device=device)\n"
                "            plse = torch.empty((need_lse,), dtype=torch.float32, device=device)\n"
                "            _DUALBANK_SPLITK_BUFFERS[key] = (po, plse)\n"
                "        else:\n"
                "            po, plse = entry\n"
                "        return po.data_ptr(), plse.data_ptr()\n"
                "\n"
                "    def _launch_glm54_mla_sm120(\n"
                "        self,\n"
                "        *,\n"
                "        q: torch.Tensor,\n"
                "        prefix_kv_cache: torch.Tensor,\n"
                "        prefix_topk: torch.Tensor,\n"
                "        prefix_metadata: FlashInferMLASparseMetadata,\n"
                "        window_kv_cache: torch.Tensor | None,\n"
                "        window_metadata: FlashInferMLASparseMetadata | None,\n"
                "        seq_pos_1d: torch.Tensor | None,\n"
                "        window_size: int,\n"
                "    ) -> torch.Tensor | None:\n"
                '        """Exact 36-arg C ABI launcher for glm54_launch_dualbank_mla_sm120.\n'
                "\n"
                "        Handles both Cycle-1 dual-bank (`window_size=128`) and single-bank\n"
                "        (`window_size=0`, all 78 non-later-cycle layers) for `nvfp4_ds_mla`\n"
                "        (`kv_format=0`) and `trellis_mla` (`kv_format=1`); returns `None` for\n"
                '        `fp8_ds_mla`."""\n'
                '        if self.kv_cache_dtype == "nvfp4_ds_mla":\n'
                "            kv_format = 0\n"
                '        elif self.kv_cache_dtype == "trellis_mla":\n'
                "            kv_format = 1\n"
                "        else:\n"
                "            return None\n"
                "        fn = _load_glm54_dualbank_lib()\n"
                "        if fn is None:\n"
                "            return None\n"
                "        num_actual = int(q.shape[0])\n"
                "        h_local = int(q.shape[1])\n"
                "        if h_local not in (8, 16) or int(q.shape[-1]) != 576:\n"
                "            return None\n"
                "        block_size = int(prefix_metadata.block_size)\n"
                "        if block_size <= 0 or (block_size & (block_size - 1)) != 0:\n"
                "            return None\n"
                "        page_shift = block_size.bit_length() - 1\n"
                "        p_rows, p_stride_rows = flat_kv_row_view(\n"
                "            prefix_kv_cache.view(torch.uint8), block_size\n"
                "        )\n"
                "        sfn = _MOET_DUALBANK_STRIDED_FN\n"
                "        if sfn is None and p_stride_rows != block_size:\n"
                "            return None\n"
                "        p_row_stride = int(p_rows.stride(0) * p_rows.element_size())\n"
                "        q_bf16 = (\n"
                "            q\n"
                "            if (q.dtype == torch.bfloat16 and q.stride(-1) == 1)\n"
                "            else q.to(torch.bfloat16).contiguous()\n"
                "        )\n"
                "        p_topk = prefix_topk[:num_actual]\n"
                "        if p_topk.dtype != torch.int32 or p_topk.stride(-1) != 1:\n"
                "            p_topk = p_topk.to(torch.int32).contiguous()\n"
                "        p_bt = prefix_metadata.block_table\n"
                "        if p_bt.dtype != torch.int32 or p_bt.stride(-1) != 1:\n"
                "            p_bt = p_bt.to(torch.int32).contiguous()\n"
                "        req_ids = prefix_metadata.req_id_per_token[:num_actual]\n"
                "        if req_ids.dtype != torch.int32 or not req_ids.is_contiguous():\n"
                "            req_ids = req_ids.to(torch.int32).contiguous()\n"
                "        w_ptr = 0\n"
                "        w_row_stride = 0\n"
                "        w_stride_rows = 0\n"
                "        seq_pos_ptr = 0\n"
                "        w_bt_ptr = 0\n"
                "        w_bt_stride = 0\n"
                "        w_max_blocks = 0\n"
                "        if window_size > 0:\n"
                "            if (\n"
                "                window_kv_cache is None\n"
                "                or window_metadata is None\n"
                "                or seq_pos_1d is None\n"
                "                or int(window_metadata.block_size) != block_size\n"
                "            ):\n"
                "                return None\n"
                "            w_rows, w_stride_rows = flat_kv_row_view(\n"
                "                window_kv_cache.view(torch.uint8), block_size\n"
                "            )\n"
                "            if sfn is None and w_stride_rows != block_size:\n"
                "                return None\n"
                "            w_bt = window_metadata.block_table\n"
                "            if w_bt.dtype != torch.int32 or w_bt.stride(-1) != 1:\n"
                "                w_bt = w_bt.to(torch.int32).contiguous()\n"
                "            s_pos = seq_pos_1d[:num_actual]\n"
                "            if s_pos.dtype != torch.int32 or not s_pos.is_contiguous():\n"
                "                s_pos = s_pos.to(torch.int32).contiguous()\n"
                "            w_ptr = w_rows.data_ptr()\n"
                "            w_row_stride = int(w_rows.stride(0) * w_rows.element_size())\n"
                "            seq_pos_ptr = s_pos.data_ptr()\n"
                "            w_bt_ptr = w_bt.data_ptr()\n"
                "            w_bt_stride = int(w_bt.stride(0))\n"
                "            w_max_blocks = int(w_bt.shape[1])\n"
                "        lut_ptr = 0\n"
                "        if kv_format == 1:\n"
                "            lut = self._get_trellis_lut(q_bf16.device)\n"
                "            if lut is None:\n"
                "                return None\n"
                "            lut_ptr = lut.data_ptr()\n"
                '        splits_env = _moet_os.environ.get("VLLM_MOET_GLM54_DUALBANK_SPLITS", "").strip()\n'
                "        if splits_env:\n"
                "            num_splits = int(splits_env)\n"
                "            if num_splits < 1 or num_splits > 32:\n"
                "                return None\n"
                "        else:\n"
                "            # Wave-aligned SM120 Split-K auto-heuristic (188 SMs):\n"
                "            #   NVFP4 H=8 (4 CTAs/SM -> 704-752 CTAs/wave): T<=16->32, 32->22, 64->11, 128->5, 256->2, >=353->1\n"
                "            #   NVFP4 H=16 / Trellis (2 CTAs/SM -> 376 CTAs/wave): T<=11->32, 32->11, 64->5, 128->2, >=189->1\n"
                "            _wave_ctas = 704 if (kv_format == 0 and h_local == 8) else 376\n"
                "            if num_actual * 2 > _wave_ctas:\n"
                "                num_splits = 1\n"
                "            else:\n"
                "                num_splits = min(32, max(1, _wave_ctas // num_actual))\n"
                '        nvfp4_layout = int(_moet_os.environ.get("VLLM_MOET_GLM54_NVFP4_LAYOUT", "0"))\n'
                "        dual_half_smem = (\n"
                '            1 if _moet_os.environ.get("VLLM_MOET_GLM54_DUAL_HALF_SMEM", "0") == "1" else 0\n'
                "        )\n"
                "        partial_o_ptr, partial_lse_ptr = self._ensure_dualbank_splitk_buffers(\n"
                "            num_splits, num_actual, h_local, q_bf16.device\n"
                "        )\n"
                "        out = q_bf16.new_empty(\n"
                "            (num_actual, h_local, self.kv_lora_rank), dtype=torch.bfloat16\n"
                "        )\n"
                "        stream_ptr = (\n"
                "            torch.cuda.current_stream(q_bf16.device).cuda_stream\n"
                "            if q_bf16.is_cuda\n"
                "            else 0\n"
                "        )\n"
                "        if sfn is not None:\n"
                "            rc = sfn(\n"
                "                kv_format,\n"
                "                nvfp4_layout,\n"
                "                -1.0,\n"
                "                h_local,\n"
                "                num_splits,\n"
                "                dual_half_smem,\n"
                "                q_bf16.data_ptr(),\n"
                "                int(q_bf16.stride(0)),\n"
                "                int(q_bf16.stride(1)),\n"
                "                p_rows.data_ptr(),\n"
                "                p_row_stride,\n"
                "                p_topk.data_ptr(),\n"
                "                int(p_topk.stride(0)),\n"
                "                int(p_topk.shape[-1]),\n"
                "                p_bt.data_ptr(),\n"
                "                int(p_bt.stride(0)),\n"
                "                int(p_bt.shape[1]),\n"
                "                w_ptr,\n"
                "                w_row_stride,\n"
                "                seq_pos_ptr,\n"
                "                int(window_size),\n"
                "                w_bt_ptr,\n"
                "                w_bt_stride,\n"
                "                w_max_blocks,\n"
                "                req_ids.data_ptr(),\n"
                "                lut_ptr,\n"
                "                0,\n"
                "                out.data_ptr(),\n"
                "                int(out.stride(0)),\n"
                "                int(out.stride(1)),\n"
                "                partial_o_ptr,\n"
                "                partial_lse_ptr,\n"
                "                int(p_stride_rows),\n"
                "                int(w_stride_rows),\n"
                "                num_actual,\n"
                "                page_shift,\n"
                "                float(self.scale),\n"
                "                stream_ptr,\n"
                "            )\n"
                "        else:\n"
                "            rc = fn(\n"
                "                kv_format,\n"
                "                nvfp4_layout,\n"
                "                -1.0,\n"
                "                h_local,\n"
                "                num_splits,\n"
                "                dual_half_smem,\n"
                "                q_bf16.data_ptr(),\n"
                "                int(q_bf16.stride(0)),\n"
                "                int(q_bf16.stride(1)),\n"
                "                p_rows.data_ptr(),\n"
                "                p_row_stride,\n"
                "                p_topk.data_ptr(),\n"
                "                int(p_topk.stride(0)),\n"
                "                int(p_topk.shape[-1]),\n"
                "                p_bt.data_ptr(),\n"
                "                int(p_bt.stride(0)),\n"
                "                int(p_bt.shape[1]),\n"
                "                w_ptr,\n"
                "                w_row_stride,\n"
                "                seq_pos_ptr,\n"
                "                int(window_size),\n"
                "                w_bt_ptr,\n"
                "                w_bt_stride,\n"
                "                w_max_blocks,\n"
                "                req_ids.data_ptr(),\n"
                "                lut_ptr,\n"
                "                0,\n"
                "                out.data_ptr(),\n"
                "                int(out.stride(0)),\n"
                "                int(out.stride(1)),\n"
                "                partial_o_ptr,\n"
                "                partial_lse_ptr,\n"
                "                num_actual,\n"
                "                page_shift,\n"
                "                float(self.scale),\n"
                "                stream_ptr,\n"
                "            )\n"
                "        return out if rc == 0 else None\n"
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
                "        window_ids: torch.Tensor | None,\n"
                "        window_metadata: FlashInferMLASparseMetadata,\n"
                "        *,\n"
                "        seq_pos_1d: torch.Tensor | None = None,\n"
                "        window_size: int | None = None,\n"
                "    ) -> torch.Tensor | None:\n"
                '        """Single-launch SM120 fused dual-bank MLA (double-counting overlap)."""\n'
                '        if self.kv_cache_dtype == "fp8_ds_mla":\n'
                "            return None\n"
                "        eff_window = (\n"
                "            int(window_size)\n"
                "            if window_size is not None\n"
                "            else (int(window_ids.shape[-1]) if window_ids is not None else 128)\n"
                "        )\n"
                "        if seq_pos_1d is None and eff_window > 0:\n"
                "            if (\n"
                "                getattr(window_metadata, 'req_id_per_token', None) is not None\n"
                "                and getattr(window_metadata, 'query_start_loc', None) is not None\n"
                "                and getattr(window_metadata, 'seq_lens', None) is not None\n"
                "            ):\n"
                "                num_actual = q.shape[0]\n"
                "                rows = window_metadata.req_id_per_token[:num_actual].long()\n"
                "                ends = window_metadata.query_start_loc[rows + 1]\n"
                "                offsets = torch.arange(rows.numel(), device=rows.device)\n"
                "                seq_pos_1d = (window_metadata.seq_lens[rows] - ends + offsets).to(\n"
                "                    torch.int32\n"
                "                )\n"
                "            elif window_ids is not None:\n"
                "                seq_pos_1d = window_ids[: q.shape[0], 0].to(torch.int32)\n"
                "        return self._launch_glm54_mla_sm120(\n"
                "            q=q,\n"
                "            prefix_kv_cache=prefix_kv_cache,\n"
                "            prefix_topk=prefix_topk,\n"
                "            prefix_metadata=prefix_metadata,\n"
                "            window_kv_cache=window_kv_cache,\n"
                "            window_metadata=window_metadata,\n"
                "            seq_pos_1d=seq_pos_1d,\n"
                "            window_size=eff_window,\n"
                "        )\n"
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
        Hunk(
            name="wire_single_bank_glm54_mla_in_forward_mqa",
            old=(
                "        kv_rows, block_stride_rows = flat_kv_row_view(\n"
                "            kv_c_and_k_pe_cache, attn_metadata.block_size\n"
                "        )\n"
            ),
            new=(
                '        if self.kv_cache_dtype in ("nvfp4_ds_mla", "trellis_mla"):\n'
                "            out = self._launch_glm54_mla_sm120(\n"
                "                q=q,\n"
                "                prefix_kv_cache=kv_c_and_k_pe_cache,\n"
                "                prefix_topk=topk_indices,\n"
                "                prefix_metadata=attn_metadata,\n"
                "                window_kv_cache=None,\n"
                "                window_metadata=None,\n"
                "                seq_pos_1d=None,\n"
                "                window_size=0,\n"
                "            )\n"
                "            if out is None:\n"
                "                raise RuntimeError(\n"
                '                    f"FLASHINFER_MLA_SPARSE_SM120 single-bank {self.kv_cache_dtype!r} "\n'
                '                    "requires libglm54_dualbank_mla_sm120.so "\n'
                '                    "(glm54_launch_dualbank_mla_sm120); refusing fallback to "\n'
                '                    "fp8_ds_mla FlashInfer kernel."\n'
                "                )\n"
                "            return out, None\n"
                "        kv_rows, block_stride_rows = flat_kv_row_view(\n"
                "            kv_c_and_k_pe_cache, attn_metadata.block_size\n"
                "        )\n"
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
            name="import_flashinfer_mla_sparse_sm120_impl",
            old=(
                "from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (\n"
                "    FlashInferMLASparseImpl,\n"
                ")\n"
            ),
            new=(
                f"# {MARKER_PREFIX}:glm-loop-attention-sm120\n"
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
            name="reserve_workspace_in_later_cycle_attn",
            old=(
                "        if attn_metadata is None:\n"
                "            if isinstance(self.impl, FlashInferMLASparseImpl):\n"
                "                # GlmLoop bypasses MLAAttention.forward during profile_run, so\n"
                "                # pre-plan prims_ts / NVFP4 workspaces before CUDA graph capture.\n"
                "                self.impl.reserve_workspace()\n"
            ),
            new=(
                "        if attn_metadata is None:\n"
                "            if isinstance(self.impl, _FLASHINFER_SPARSE_IMPLS):\n"
                "                # GlmLoop bypasses MLAAttention.forward during profile_run, so\n"
                "                # pre-plan prims_ts / NVFP4 workspaces before CUDA graph capture.\n"
                "                self.impl.reserve_workspace()\n"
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
                '            if self.kv_cache_dtype in ("nvfp4_ds_mla", "trellis_mla"):\n'
                "                seq_pos_1d = self._sequence_positions(attn_metadata)\n"
                "                window_size = self.loop_window_offsets.numel()\n"
                "                latent = self.impl.forward_dual_bank(\n"
                "                    q,\n"
                "                    source_kv_cache,\n"
                "                    topk,\n"
                "                    source_metadata,\n"
                "                    kv_cache,\n"
                "                    None,\n"
                "                    attn_metadata,\n"
                "                    seq_pos_1d=seq_pos_1d,\n"
                "                    window_size=window_size,\n"
                "                )\n"
                "                if latent is None:\n"
                "                    raise RuntimeError(\n"
                '                        f"FLASHINFER_MLA_SPARSE_SM120 dual-bank {self.kv_cache_dtype!r} "\n'
                '                        "requires libglm54_dualbank_mla_sm120.so "\n'
                '                        "(glm54_launch_dualbank_mla_sm120); refusing fallback to "\n'
                '                        "fp8_ds_mla FlashInfer kernel."\n'
                "                    )\n"
                "                self._project_values(latent, output, num_actual)\n"
                "                return num_actual\n"
                "            window_ids = self._step_window_indices(attn_metadata)\n"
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
            name="inject_sm120_boundary_c_abi_loader",
            old=(
                "@dataclass\n"
                "class _GlmLoopState:\n"
                "    cycle_input: torch.Tensor | None = None\n"
                "    beta: torch.Tensor | None = None\n"
            ),
            new=(
                "import ctypes as _moet_ctypes\n"
                "import os as _moet_os\n"
                "\n"
                f"# {MARKER_PREFIX}:glm-loop-boundary-sm120\n"
                "_MOET_BOUNDARY_LIB = None\n"
                "_MOET_BOUNDARY_FN = None\n"
                "_MOET_BOUNDARY_CHECKED = False\n"
                "_MOET_BOUNDARY_ARGTYPES = (\n"
                "    _moet_ctypes.c_int,     # 1. do_commit\n"
                "    _moet_ctypes.c_int,     # 2. do_gate\n"
                "    _moet_ctypes.c_int,     # 3. do_next_norm\n"
                "    _moet_ctypes.c_void_p,  # 4. y_raw\n"
                "    _moet_ctypes.c_void_p,  # 5. x_prev\n"
                "    _moet_ctypes.c_void_p,  # 6. beta_prev\n"
                "    _moet_ctypes.c_void_p,  # 7. gate_weight\n"
                "    _moet_ctypes.c_void_p,  # 8. gate_bias\n"
                "    _moet_ctypes.c_void_p,  # 9. next_norm_weight\n"
                "    _moet_ctypes.c_void_p,  # 10. x_commit_out\n"
                "    _moet_ctypes.c_void_p,  # 11. beta_next_out\n"
                "    _moet_ctypes.c_void_p,  # 12. next_norm_out\n"
                "    _moet_ctypes.c_int,     # 13. num_tokens\n"
                "    _moet_ctypes.c_float,   # 14. next_norm_eps\n"
                "    _moet_ctypes.c_void_p,  # 15. stream\n"
                ")\n"
                "\n"
                "\n"
                "def _load_glm54_boundary_lib():\n"
                "    global _MOET_BOUNDARY_LIB, _MOET_BOUNDARY_FN, _MOET_BOUNDARY_CHECKED\n"
                "    if _MOET_BOUNDARY_CHECKED:\n"
                "        return _MOET_BOUNDARY_FN\n"
                "    _MOET_BOUNDARY_CHECKED = True\n"
                '    if _moet_os.environ.get("VLLM_MOET_GLM54_FUSED_BOUNDARY", "0") != "1":\n'
                "        return None\n"
                "    so_path = _moet_os.environ.get(\n"
                '        "VLLM_MOET_GLM54_BOUNDARY_SO",\n'
                '        "/opt/vllm-moet/glm54_sm120/lib/libglm54_loop_boundary_sm120.so",\n'
                "    )\n"
                "    if so_path and _moet_os.path.isfile(so_path):\n"
                "        try:\n"
                "            lib = _moet_ctypes.CDLL(so_path)\n"
                "            fn = lib.glm54_launch_loop_gate_commit_rmsnorm_sm120\n"
                "            fn.argtypes = list(_MOET_BOUNDARY_ARGTYPES)\n"
                "            fn.restype = _moet_ctypes.c_int\n"
                "            _MOET_BOUNDARY_LIB = lib\n"
                "            _MOET_BOUNDARY_FN = fn\n"
                "        except (OSError, AttributeError):\n"
                "            _MOET_BOUNDARY_LIB = None\n"
                "            _MOET_BOUNDARY_FN = None\n"
                "    return _MOET_BOUNDARY_FN\n"
                "\n"
                "\n"
                "@dataclass\n"
                "class _GlmLoopState:\n"
                "    cycle_input: torch.Tensor | None = None\n"
                "    beta: torch.Tensor | None = None\n"
            ),
        ),
        Hunk(
            name="hook_optional_sm120_fused_loop_boundary_enter_region",
            old=(
                "        hidden_states = self._leave_region(\n"
                "            slot, hidden_states, residual, state, mlp_reduced\n"
                "        )\n"
                "        if slot >= layout.first_coda_slot:\n"
                "            return hidden_states, None, None\n"
                "\n"
                "        cycle = layout.cycle_index(slot)\n"
                "        state.beta = compute_glm_loop_damp_beta(\n"
                "            self.loop_damp_gates[cycle], hidden_states\n"
                "        )\n"
                "        # The next layer may update its residual in place; retain the cycle input.\n"
                "        state.cycle_input = hidden_states\n"
                "        hidden_states = hidden_states.clone()\n"
                "        return hidden_states, None, None\n"
            ),
            new=(
                "        _bfn = _load_glm54_boundary_lib()\n"
                "        if _bfn is not None and hidden_states.is_cuda:\n"
                "            _y_raw = hidden_states\n"
                "            if residual is not None:\n"
                "                if mlp_reduced:\n"
                "                    _y_raw = _y_raw + residual\n"
                "                else:\n"
                "                    _y_raw = tensor_model_parallel_all_reduce(_y_raw) + residual\n"
                "            if _y_raw.dtype == torch.bfloat16 and _y_raw.shape[-1] == 6144:\n"
                "                _y_raw = _y_raw.contiguous()\n"
                "                _ends_cycle = (\n"
                "                    slot >= layout.first_coda_slot or layout.cycle_index(slot) > 0\n"
                "                )\n"
                "                _do_commit = (\n"
                "                    1\n"
                "                    if (_ends_cycle and state.cycle_input is not None and state.beta is not None)\n"
                "                    else 0\n"
                "                )\n"
                "                _do_gate = 1 if slot < layout.first_coda_slot else 0\n"
                "                _gate = self.loop_damp_gates[layout.cycle_index(slot)] if _do_gate else None\n"
                "                _gate_ok = (\n"
                "                    not _do_gate\n"
                "                    or (\n"
                "                        _gate is not None\n"
                "                        and _gate.weight.dtype == torch.bfloat16\n"
                "                        and _gate.bias is not None\n"
                "                        and _gate.bias.dtype == torch.bfloat16\n"
                "                    )\n"
                "                )\n"
                "                _commit_ok = (\n"
                "                    not _do_commit\n"
                "                    or (\n"
                "                        cast(torch.Tensor, state.cycle_input).dtype == torch.bfloat16\n"
                "                        and cast(torch.Tensor, state.beta).dtype == torch.bfloat16\n"
                "                    )\n"
                "                )\n"
                "                if _gate_ok and _commit_ok:\n"
                "                    _do_next_norm = (\n"
                "                        1\n"
                "                        if (\n"
                "                            norm is not None\n"
                "                            and getattr(norm, 'weight', None) is not None\n"
                "                            and norm.weight.dtype == torch.bfloat16\n"
                "                        )\n"
                "                        else 0\n"
                "                    )\n"
                "                    _x_prev = (\n"
                "                        cast(torch.Tensor, state.cycle_input).contiguous()\n"
                "                        if _do_commit\n"
                "                        else None\n"
                "                    )\n"
                "                    _beta_prev = (\n"
                "                        cast(torch.Tensor, state.beta).contiguous()\n"
                "                        if _do_commit\n"
                "                        else None\n"
                "                    )\n"
                "                    _x_commit_out = torch.empty_like(_y_raw)\n"
                "                    _beta_next_out = (\n"
                "                        _y_raw.new_empty((_y_raw.shape[0], 1), dtype=torch.bfloat16)\n"
                "                        if _do_gate\n"
                "                        else None\n"
                "                    )\n"
                "                    _next_norm_out = (\n"
                "                        torch.empty_like(_y_raw) if _do_next_norm else None\n"
                "                    )\n"
                "                    _nw = norm.weight.contiguous() if _do_next_norm else None\n"
                "                    _gw = _gate.weight.contiguous() if _do_gate else None\n"
                "                    _gb = _gate.bias.contiguous() if _do_gate else None\n"
                "                    _rc = _bfn(\n"
                "                        _do_commit,\n"
                "                        _do_gate,\n"
                "                        _do_next_norm,\n"
                "                        _y_raw.data_ptr(),\n"
                "                        _x_prev.data_ptr() if _x_prev is not None else 0,\n"
                "                        _beta_prev.data_ptr() if _beta_prev is not None else 0,\n"
                "                        _gw.data_ptr() if _gw is not None else 0,\n"
                "                        _gb.data_ptr() if _gb is not None else 0,\n"
                "                        _nw.data_ptr() if _nw is not None else 0,\n"
                "                        _x_commit_out.data_ptr(),\n"
                "                        _beta_next_out.data_ptr() if _beta_next_out is not None else 0,\n"
                "                        _next_norm_out.data_ptr() if _next_norm_out is not None else 0,\n"
                "                        int(_y_raw.shape[0]),\n"
                "                        float(norm.variance_epsilon) if _do_next_norm else 0.0,\n"
                "                        torch.cuda.current_stream(_y_raw.device).cuda_stream,\n"
                "                    )\n"
                "                    if _rc == 0:\n"
                "                        if _do_gate:\n"
                "                            state.beta = _beta_next_out\n"
                "                            state.cycle_input = _x_commit_out\n"
                "                            return _x_commit_out.clone(), None, _next_norm_out\n"
                "                        return _x_commit_out, None, _next_norm_out\n"
                "        hidden_states = self._leave_region(\n"
                "            slot, hidden_states, residual, state, mlp_reduced\n"
                "        )\n"
                "        if slot >= layout.first_coda_slot:\n"
                "            return hidden_states, None, None\n"
                "\n"
                "        cycle = layout.cycle_index(slot)\n"
                "        state.beta = compute_glm_loop_damp_beta(\n"
                "            self.loop_damp_gates[cycle], hidden_states\n"
                "        )\n"
                "        # The next layer may update its residual in place; retain the cycle input.\n"
                "        state.cycle_input = hidden_states\n"
                "        hidden_states = hidden_states.clone()\n"
                "        return hidden_states, None, None\n"
            ),
        ),
        Hunk(
            name="hook_optional_sm120_fused_loop_boundary_commit_cycle",
            old=(
                "    def _commit_cycle(\n"
                "        self, cycle_output: torch.Tensor, state: _GlmLoopState\n"
                "    ) -> torch.Tensor:\n"
                "        cycle_input = cast(torch.Tensor, state.cycle_input)\n"
                "        beta = cast(torch.Tensor, state.beta)\n"
                "        return cycle_input + beta * (cycle_output - cycle_input)\n"
            ),
            new=(
                "    def _commit_cycle(\n"
                "        self, cycle_output: torch.Tensor, state: _GlmLoopState\n"
                "    ) -> torch.Tensor:\n"
                "        cycle_input = cast(torch.Tensor, state.cycle_input)\n"
                "        beta = cast(torch.Tensor, state.beta)\n"
                "        _bfn = _load_glm54_boundary_lib()\n"
                "        if (\n"
                "            _bfn is not None\n"
                "            and cycle_output.is_cuda\n"
                "            and cycle_output.dtype == torch.bfloat16\n"
                "            and cycle_input.dtype == torch.bfloat16\n"
                "            and beta.dtype == torch.bfloat16\n"
                "            and cycle_output.shape[-1] == 6144\n"
                "        ):\n"
                "            y_raw = cycle_output.contiguous()\n"
                "            x_prev = cycle_input.contiguous()\n"
                "            beta_prev = beta.contiguous()\n"
                "            out = torch.empty_like(y_raw)\n"
                "            rc = _bfn(\n"
                "                1,\n"
                "                0,\n"
                "                0,\n"
                "                y_raw.data_ptr(),\n"
                "                x_prev.data_ptr(),\n"
                "                beta_prev.data_ptr(),\n"
                "                0,\n"
                "                0,\n"
                "                0,\n"
                "                out.data_ptr(),\n"
                "                0,\n"
                "                0,\n"
                "                int(y_raw.shape[0]),\n"
                "                0.0,\n"
                "                torch.cuda.current_stream(y_raw.device).cuda_stream,\n"
                "            )\n"
                "            if rc == 0:\n"
                "                return out\n"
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
                    row_ends = cu_ke - cu_ks
                    logits = fp8_fp4_mqa_logits(
                        (q_quant[row:stop], None),
                        (k_quant, k_scale.view(torch.float32).squeeze(-1)),
                        weights[row:stop],
                        cu_ks,
                        cu_ke,
                        chunk.max_seqlen_k,
                    )
                    ops.top_k_per_row_prefill(
                        logits,
                        torch.zeros_like(row_ends),
                        row_ends,
                        sub_out,
                        logits.shape[0],
                        logits.stride(0),
                        logits.stride(1),
                        topk_tokens,
                    )
                if dcp_world_size > 1:
                    _merge_dcp_topk_global(
                        logits,
                        sub_out,
                        topk_tokens,
                        dcp_rank,
                        dcp_world_size,
                        cp_kv_cache_interleave_size,
                        row_starts=None,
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

TRAP3_INDEXER_TOPK = FilePatch(
    group="idx_split",
    rel_path="model_executor/layers/indexer_topk.py",
    marker=f"{MARKER_PREFIX}:sm120-dsa-radix-topk2048",
    hunks=(
        Hunk(
            name="inject_sm120_dsa_radix_topk2048_c_abi_loader",
            old="RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024\n",
            new=(
                "RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024\n"
                "\n"
                "import ctypes as _moet_ctypes\n"
                "import os as _moet_os\n"
                "\n"
                f"# {MARKER_PREFIX}:sm120-dsa-radix-topk2048\n"
                "_MOET_TOPK_LIB = None\n"
                "_MOET_TOPK_FN = None\n"
                "_MOET_TOPK_CHECKED = False\n"
                "_MOET_TOPK_ARGTYPES = (\n"
                "    _moet_ctypes.c_int,     # 1. is_fp16\n"
                "    _moet_ctypes.c_void_p,  # 2. scores\n"
                "    _moet_ctypes.c_int64,   # 3. scores_stride\n"
                "    _moet_ctypes.c_void_p,  # 4. seq_lens\n"
                "    _moet_ctypes.c_void_p,  # 5. out_indices\n"
                "    _moet_ctypes.c_int64,   # 6. out_stride\n"
                "    _moet_ctypes.c_int,     # 7. num_queries\n"
                "    _moet_ctypes.c_void_p,  # 8. stream\n"
                ")\n"
                "\n"
                "\n"
                "def _load_glm54_topk_lib():\n"
                "    global _MOET_TOPK_LIB, _MOET_TOPK_FN, _MOET_TOPK_CHECKED\n"
                "    if _MOET_TOPK_CHECKED:\n"
                "        return _MOET_TOPK_FN\n"
                "    _MOET_TOPK_CHECKED = True\n"
                '    if _moet_os.environ.get("VLLM_MOET_GLM54_TOPK_FUSED", "1") == "0":\n'
                "        return None\n"
                "    so_path = _moet_os.environ.get(\n"
                '        "VLLM_MOET_GLM54_TOPK_SO",\n'
                '        "/opt/vllm-moet/glm54_sm120/lib/libglm54_dsa_indexer_topk_sm120.so",\n'
                "    )\n"
                "    if so_path and _moet_os.path.isfile(so_path):\n"
                "        try:\n"
                "            lib = _moet_ctypes.CDLL(so_path)\n"
                "            fn = lib.glm54_launch_dsa_radix_topk2048_sm120\n"
                "            fn.argtypes = list(_MOET_TOPK_ARGTYPES)\n"
                "            fn.restype = _moet_ctypes.c_int\n"
                "            _MOET_TOPK_LIB = lib\n"
                "            _MOET_TOPK_FN = fn\n"
                "        except (OSError, AttributeError):\n"
                "            _MOET_TOPK_LIB = None\n"
                "            _MOET_TOPK_FN = None\n"
                "    return _MOET_TOPK_FN\n"
                "\n"
                "\n"
                "def _try_glm54_radix_topk2048(\n"
                "    logits: torch.Tensor,\n"
                "    row_ends: torch.Tensor,\n"
                "    topk_indices: torch.Tensor,\n"
                "    topk_tokens: int,\n"
                ") -> bool:\n"
                "    if (\n"
                "        topk_tokens != 2048\n"
                "        or not logits.is_cuda\n"
                "        or not topk_indices.is_cuda\n"
                "        or logits.dim() != 2\n"
                "        or logits.stride(1) != 1\n"
                "        or logits.dtype not in (torch.float32, torch.float16)\n"
                "        or logits.shape[1] > 1048576\n"
                "        or topk_indices.dtype != torch.int32\n"
                "        or topk_indices.stride(1) != 1\n"
                "        or topk_indices.shape[1] < 2048\n"
                "    ):\n"
                "        return False\n"
                "    fn = _load_glm54_topk_lib()\n"
                "    if fn is None:\n"
                "        return False\n"
                "    row_ends_c = (\n"
                "        row_ends\n"
                "        if (row_ends.dtype == torch.int32 and row_ends.is_contiguous())\n"
                "        else row_ends.to(torch.int32).contiguous()\n"
                "    )\n"
                "    rc = fn(\n"
                "        1 if logits.dtype == torch.float16 else 0,\n"
                "        logits.data_ptr(),\n"
                "        int(logits.stride(0)),\n"
                "        row_ends_c.data_ptr(),\n"
                "        topk_indices.data_ptr(),\n"
                "        int(topk_indices.stride(0)),\n"
                "        int(logits.shape[0]),\n"
                "        torch.cuda.current_stream(logits.device).cuda_stream,\n"
                "    )\n"
                "    return rc == 0\n"
            ),
        ),
        Hunk(
            name="dispatch_sm120_radix_topk2048_in_forward_prefill",
            old=(
                "        num_rows = logits.shape[0]\n"
                "        backend = self.resolve_prefill_backend(logits, topk_tokens, row_starts)\n"
            ),
            new=(
                "        num_rows = logits.shape[0]\n"
                "        if (\n"
                '            self._backend == "auto"\n'
                "            and row_starts is None\n"
                "            and not envs.VLLM_BATCH_INVARIANT\n"
                "            and self._is_cuda\n"
                "            and current_platform.is_device_capability_family(120)\n"
                "            and _try_glm54_radix_topk2048(logits, row_ends, topk_indices, topk_tokens)\n"
                "        ):\n"
                "            logger.info_once(\n"
                '                "Sparse indexer prefill top-k backend: glm54_radix_topk2048_sm120"\n'
                "            )\n"
                "            return\n"
                "        backend = self.resolve_prefill_backend(logits, topk_tokens, row_starts)\n"
            ),
        ),
        Hunk(
            name="dispatch_sm120_radix_topk2048_in_forward_decode",
            old=(
                "        if envs.VLLM_BATCH_INVARIANT:\n"
                "            self._forward_batch_invariant(\n"
                "                logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len\n"
                "            )\n"
                "            return\n"
                "        backend = self.resolve_backend(logits, topk_tokens, logits.shape[0])\n"
            ),
            new=(
                "        if envs.VLLM_BATCH_INVARIANT:\n"
                "            self._forward_batch_invariant(\n"
                "                logits, seq_lens, next_n, topk_indices, topk_tokens, max_seq_len\n"
                "            )\n"
                "            return\n"
                "        if (\n"
                '            self._backend == "auto"\n'
                "            and self._is_cuda\n"
                "            and current_platform.is_device_capability_family(120)\n"
                "            and max_seq_len <= 1048576\n"
                "        ):\n"
                "            row_ends = self._row_ends(seq_lens, next_n, logits.shape[0])\n"
                "            if _try_glm54_radix_topk2048(logits, row_ends, topk_indices, topk_tokens):\n"
                "                logger.info_once(\n"
                '                    "Sparse indexer decode top-k backend: glm54_radix_topk2048_sm120"\n'
                "                )\n"
                "                return\n"
                "        backend = self.resolve_backend(logits, topk_tokens, logits.shape[0])\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 4: Anchored Dec-16 TQ_FAIR Scheduler (SRPT + 1/8 anti-starve)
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
        Hunk(
            name="use_selected_groups_page_size_bytes_when_swa_excluded",
            old=(
                "    if (\n"
                "        kv_cache_config.hisparse_host_num_blocks is None\n"
                "        and kv_cache_config.num_blocks > 0\n"
                "        and kv_cache_config.kv_cache_tensors\n"
                "    ):\n"
            ),
            new=(
                "    if (\n"
                "        kv_cache_config.hisparse_host_num_blocks is None\n"
                "        and len(selected_groups) == len(kv_cache_config.prefix_cacheable_group_ids)\n"
                "        and kv_cache_config.num_blocks > 0\n"
                "        and kv_cache_config.kv_cache_tensors\n"
                "    ):\n"
            ),
        ),
    ),
)


# ==============================================================================
# Trap 6: DFlash2 SM120 (Config-time K override + EXL3 WIDE_MAX_ROWS guard)
# ==============================================================================

TRAP6_SPECULATIVE_CONFIG = FilePatch(
    group="dflash2",
    rel_path="config/speculative.py",
    marker=f"{MARKER_PREFIX}:dflash2-config-time-k",
    hunks=(
        Hunk(
            name="apply_config_time_glm54_dflash_k_override",
            old=(
                "        config_cls.configure(self)\n"
                "        # The draft checkpoint may have determined the speculator.\n"
                "        config_cls = get_speculator_config_class(self)\n"
            ),
            new=(
                f"        # {MARKER_PREFIX}:dflash2-config-time-k\n"
                "        # Config-time VLLM_MOET_GLM54_DFLASH_K override so DFlashSpeculator,\n"
                "        # DFlash2Speculator, CandidateSampler.num_steps, CUDA graphs, and\n"
                "        # scheduler buffers all agree 100% with zero runtime slicing OOB.\n"
                "        import os as _moet_os\n"
                "\n"
                '        _moet_dflash_k_raw = _moet_os.environ.get("VLLM_MOET_GLM54_DFLASH_K", "").strip()\n'
                "        _moet_dflash_k: int | None = None\n"
                "        if _moet_dflash_k_raw:\n"
                "            _moet_dflash_k = int(_moet_dflash_k_raw)\n"
                "            if _moet_dflash_k <= 0:\n"
                "                raise ValueError(\n"
                '                    f"VLLM_MOET_GLM54_DFLASH_K must be a positive integer, got {_moet_dflash_k_raw!r}"\n'
                "                )\n"
                '            if self.method == "dflash":\n'
                "                self.num_speculative_tokens = _moet_dflash_k\n"
                "        config_cls.configure(self)\n"
                "        # The draft checkpoint may have determined the speculator.\n"
                "        config_cls = get_speculator_config_class(self)\n"
                '        if _moet_dflash_k is not None and self.method == "dflash":\n'
                "            self.num_speculative_tokens = _moet_dflash_k\n"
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
            name="fail_closed_exl3_wide_max_rows_envelope_guard",
            old=(
                "        # Fill-in: bonus + N mask queries; anchor-first: N queries, the anchor\n"
                "        # predicting the first draft token. See _prepare_dflash_inputs_kernel.\n"
                "        speculator_config = speculative_config.speculator_config\n"
                "        assert isinstance(speculator_config, DFlashSpeculatorConfig)\n"
                "        self.sample_from_anchor = speculator_config.sample_from_anchor\n"
                "        self.num_query_per_req = speculator_config.num_query_tokens\n"
            ),
            new=(
                "        # Fill-in: bonus + N mask queries; anchor-first: N queries, the anchor\n"
                "        # predicting the first draft token. See _prepare_dflash_inputs_kernel.\n"
                "        speculator_config = speculative_config.speculator_config\n"
                "        assert isinstance(speculator_config, DFlashSpeculatorConfig)\n"
                "        self.sample_from_anchor = speculator_config.sample_from_anchor\n"
                "        self.num_query_per_req = speculator_config.num_query_tokens\n"
                f"        # {MARKER_PREFIX}:dflash2-sm120\n"
                "        # Fail-closed EXL3 WIDE_MAX_ROWS envelope guard:\n"
                "        # MAX_SEQS * (1 + K) * 2 <= WIDE_MAX_ROWS.\n"
                "        import os as _moet_os\n"
                "\n"
                "        if (\n"
                '            _moet_os.environ.get("VLLM_TQ_EXL3_MOE", "").strip()\n'
                '            or _moet_os.environ.get("VLLM_MOET_EXL3_WIDE_MAX_ROWS", "").strip()\n'
                "        ):\n"
                '            _wide_cap = int(_moet_os.environ.get("VLLM_MOET_EXL3_WIDE_MAX_ROWS", "256"))\n'
                "            _need_rows = self.max_num_reqs * (1 + self.num_speculative_steps) * 2\n"
                "            if _need_rows > _wide_cap:\n"
                "                raise ValueError(\n"
                '                    f"DFlash2 + EXL3 WIDE_MAX_ROWS envelope exceeded: "\n'
                '                    f"MAX_SEQS={self.max_num_reqs} * (1 + K={self.num_speculative_steps}) * 2 "\n'
                '                    f"= {_need_rows} > WIDE_MAX_ROWS={_wide_cap}. "\n'
                '                    f"Lower --max-num-seqs <= {_wide_cap // (2 * (1 + self.num_speculative_steps))} "\n'
                '                    f"or lower VLLM_MOET_GLM54_DFLASH_K."\n'
                "                )\n"
            ),
        ),
    ),
)


TRAP7_CUDA_COMMUNICATOR = FilePatch(
    group="ipc_ar",
    rel_path="distributed/device_communicators/cuda_communicator.py",
    marker=f"{MARKER_PREFIX}:ipc-ar-sm120",
    hunks=(
        Hunk(
            name="init_sm120_pcie_ipc_allreduce",
            old=(
                "        if (\n"
                "            self.use_flashinfer_pcie_ipc_allreduce\n"
                "            and self.world_size > 1\n"
                "            and self.device_group is not None\n"
                "        ):\n"
                "            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(\n"
                "                group=self.device_group,\n"
                "                tune_group=self.cpu_group,\n"
                "                device=self.device,\n"
                "            )\n"
            ),
            new=(
                "        if (\n"
                "            self.use_flashinfer_pcie_ipc_allreduce\n"
                "            and self.world_size > 1\n"
                "            and self.device_group is not None\n"
                "        ):\n"
                "            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(\n"
                "                group=self.device_group,\n"
                "                tune_group=self.cpu_group,\n"
                "                device=self.device,\n"
                "            )\n"
                "\n"
                f"        # {MARKER_PREFIX}:ipc-ar-sm120\n"
                "        import os as _moet_os\n"
                "\n"
                "        self.sm120_pcie_ipc_ar_comm = None\n"
                "        if (\n"
                '            unique_name.split(":")[0] == "tp"\n'
                "            and self.world_size in (4, 8)\n"
                "            and current_platform.is_cuda()\n"
                '            and _moet_os.environ.get("VLLM_MOET_GLM54_PCIE_IPC_AR", "")\n'
                "            .strip()\n"
                "            .lower()\n"
                '            in ("1", "true", "yes", "on")\n'
                "        ):\n"
                "            try:\n"
                "                from tools.glm54_sm120.pcie_ipc_ar_sm120 import (\n"
                "                    Sm120PcieIpcAllReduce,\n"
                "                )\n"
                "\n"
                "                self.sm120_pcie_ipc_ar_comm = Sm120PcieIpcAllReduce(\n"
                "                    group=self.cpu_group,\n"
                "                    device=self.device,\n"
                "                )\n"
                "            except Exception as _moet_ipc_exc:\n"
                "                logger.warning_once(\n"
                '                    "Failed to initialize SM120 PCIe IPC all-reduce; "\n'
                '                    "falling back to PYNCCL: %s",\n'
                "                    _moet_ipc_exc,\n"
                "                )\n"
                "                self.sm120_pcie_ipc_ar_comm = None\n"
            ),
        ),
        Hunk(
            name="log_sm120_pcie_ipc_backend",
            old=(
                "        all_potential_ar_backends = [\n"
                '            "FLASHINFER_PCIE_IPC",\n'
                '            "FLASHINFER",\n'
                '            "NCCL_SYMM_MEM",\n'
                '            "QUICK_REDUCE",\n'
                '            "AITER_CUSTOM",\n'
                '            "CUSTOM",\n'
                '            "SYMM_MEM",\n'
                '            "PYNCCL",\n'
                "        ]\n"
                "        enabled_ar_backends: list[str] = []\n"
                "        if (\n"
                "            self.fi_pcie_ipc_ar_comm is not None\n"
                "            and not self.fi_pcie_ipc_ar_comm.disabled\n"
                "        ):\n"
                '            enabled_ar_backends.append("FLASHINFER_PCIE_IPC")\n'
            ),
            new=(
                "        all_potential_ar_backends = [\n"
                '            "SM120_PCIE_IPC",\n'
                '            "FLASHINFER_PCIE_IPC",\n'
                '            "FLASHINFER",\n'
                '            "NCCL_SYMM_MEM",\n'
                '            "QUICK_REDUCE",\n'
                '            "AITER_CUSTOM",\n'
                '            "CUSTOM",\n'
                '            "SYMM_MEM",\n'
                '            "PYNCCL",\n'
                "        ]\n"
                "        enabled_ar_backends: list[str] = []\n"
                "        if (\n"
                '            getattr(self, "sm120_pcie_ipc_ar_comm", None) is not None\n'
                "            and not self.sm120_pcie_ipc_ar_comm.disabled\n"
                "        ):\n"
                '            enabled_ar_backends.append("SM120_PCIE_IPC")\n'
                "        if (\n"
                "            self.fi_pcie_ipc_ar_comm is not None\n"
                "            and not self.fi_pcie_ipc_ar_comm.disabled\n"
                "        ):\n"
                '            enabled_ar_backends.append("FLASHINFER_PCIE_IPC")\n'
            ),
        ),
        Hunk(
            name="dispatch_sm120_pcie_ipc_all_reduce",
            old=(
                "    def all_reduce(self, input_):\n"
                "        fi_ar_comm = self.fi_ar_comm\n"
                "        use_fi_ar = (\n"
                "            fi_ar_comm is not None\n"
                "            and not fi_ar_comm.disabled\n"
                "            and fi_ar_comm.should_use_fi_ar(input_)\n"
                "        )\n"
            ),
            new=(
                "    def all_reduce(self, input_):\n"
                '        sm120_pcie_ipc_ar_comm = getattr(self, "sm120_pcie_ipc_ar_comm", None)\n'
                "        if sm120_pcie_ipc_ar_comm is not None and sm120_pcie_ipc_ar_comm.should_use(\n"
                "            input_\n"
                "        ):\n"
                "            return sm120_pcie_ipc_ar_comm.all_reduce(input_)\n"
                "        fi_ar_comm = self.fi_ar_comm\n"
                "        use_fi_ar = (\n"
                "            fi_ar_comm is not None\n"
                "            and not fi_ar_comm.disabled\n"
                "            and fi_ar_comm.should_use_fi_ar(input_)\n"
                "        )\n"
            ),
        ),
        Hunk(
            name="destroy_sm120_pcie_ipc_all_reduce",
            old=(
                "        if self.fi_pcie_ipc_ar_comm is not None:\n"
                "            self.fi_pcie_ipc_ar_comm.destroy()\n"
                "            self.fi_pcie_ipc_ar_comm = None\n"
                "        if self.all2all_manager is not None:\n"
            ),
            new=(
                "        if self.fi_pcie_ipc_ar_comm is not None:\n"
                "            self.fi_pcie_ipc_ar_comm.destroy()\n"
                "            self.fi_pcie_ipc_ar_comm = None\n"
                '        if getattr(self, "sm120_pcie_ipc_ar_comm", None) is not None:\n'
                "            self.sm120_pcie_ipc_ar_comm.destroy()\n"
                "            self.sm120_pcie_ipc_ar_comm = None\n"
                "        if self.all2all_manager is not None:\n"
            ),
        ),
    ),
)


ALL_PATCHES: tuple[FilePatch, ...] = (
    TRAP1_CONVERTOR,
    TRAP1_LINEAR_KERNELS,
    TRAP1_MOE_ORACLE,
    TRAP1_MODELOPT_MXFP8,
    TRAP1_GLM_LOOP_MXFP8,
    TRAP2_MODEL_CONFIG,
    TRAP2_FLASHINFER_BACKEND,
    TRAP2_FLASHINFER_SM120_IMPL,
    TRAP2_GLM_LOOP_ATTENTION,
    TRAP2_GLM_LOOP_MODEL,
    TRAP2_INDEXER,
    TRAP3_SPARSE_INDEXER,
    TRAP3_INDEXER_TOPK,
    TRAP4_SCHEDULER,
    TRAP5_GPU_WORKER,
    TRAP5_OFFLOAD_CONFIG,
    TRAP6_SPECULATIVE_CONFIG,
    TRAP6_DFLASH_SPECULATOR,
    TRAP7_CUDA_COMMUNICATOR,
)

ALL_GROUPS: tuple[str, ...] = (
    "mxfp8",
    "mla_sm120",
    "idx_split",
    "tq_fair",
    "kv_offload",
    "dflash2",
    "ipc_ar",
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
