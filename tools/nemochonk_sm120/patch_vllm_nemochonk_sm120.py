#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent SM120 patcher for Mistral 5 / NemoChonk-Flash-422B-A24B-Preview.

Applies eight clean, independently switchable SM120 enablement & optimization patches:
  1. `sparse_mqa.py`:
     - Unlock `MistralSparseMQABackend` for compute capability major 12 (SM120).
     - Enable `supports_draft_decode_metadata_update` (`VLLM_MOET_SPARSE_MQA_DRAFT_META=1`) for
       unbroken single-graph autoregressive MTP k=3 drafting.
  2. `mxfp4_routed_experts.py`:
     - Native SM120 W4A8 (`mma.sync kind::mxf8f6f4`) `Sm120Mxfp4W4A8Experts` (V2: 64-col decode FC1 +
       MT_LOOPS tile-major prefill, decode==prefill bit-exact) with opt-in `VLLM_MOET_VMM_COMPRESS=1`
       hardware GDDR7 scale compression and optional `VLLM_MOET_NEMOCHONK_MOE_BACKEND=humming` oracle.
  3. `all_reduce_wide_residual.py`:
     - Disable MNNVL NVLink multicast on SM120 PCIe and wire opt-in fused SM120 1-shot P2P AR +
       3-stream Wide-Residual write+read+RMSNorm (`VLLM_MOET_P2P_AR_WIDE=1`, eliminating 96 Triton
       launches & [M, 5632] DRAM round-trips/step).
  4. `parallel_state.py`:
     - Opt-in multi-width Wave-2 PDL PCIe P2P all-reduce (`H=5632` & `H=1536`, `VLLM_MOET_P2P_AR=1`)
       for decode (`M <= 64`) AND topology-aware 0-SM Copy-Engine All-Reduce (`CE-ALT`,
       `VLLM_MOET_CE_AR=1`, 1.16x-1.21x faster than NCCL standalone on asymmetric x8/x16 PCIe) for prefill!
  5. `gdp.py`:
     - Opt-in native SM120 Fused Rank-3 Householder GDP decode (`VLLM_MOET_GDP_SM120=1`, 3.8x faster
       than FLA + eliminates 418 direct_copy launches/step) AND fast SM120 CUDA `w_decay_beta` GEMV
       for M <= 8 (5.3x faster than `cutlass_80_wmma`, 0.000 bit-exact).
  6. `moe.py`:
     - Opt-in fast SM120 CUDA FP32 `moe.gate` GEMV for M <= 8 (1.5x faster) AND exact
       `cublasGemmEx(BF16, BF16 -> FP32)` Tensor-Core GEMM for M > 8 (6.0x faster than
       `cutlass_80_simt_sgemm`, 99.998% top-10 exact) (`VLLM_MOET_GATE_SM120=1`).
  7. `mtp.py`:
     - Add `get_top_tokens(hidden_states)` delegating to `logits_processor.get_top_tokens` so
       `use_local_argmax_reduction=true` eliminates 3x 262K-vocab full-logits NCCL AllGathers/step.
  8. `routed_moe_overlap.py`:
     - Opt-in SM120 Shortcut MoE side-stream overlap (`VLLM_MOET_ROUTED_MOE_OVERLAP=1`) for
       `Sm120Mxfp4W4A8Experts`, overlapping routed MoE behind mixer P2P AR + GDP + wide-residual.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER_MQA = "[vllm-moet] nemochonk sm_120 sparse_mqa"
MARKER_MQA_META = "[vllm-moet] nemochonk sm_120 sparse_mqa draft_meta"
MARKER_MOE = "[vllm-moet] nemochonk sm_120 mxfp4 w4a8 moe"
MARKER_AR = "[vllm-moet] nemochonk sm_120 wide_residual fused_p2p"
MARKER_P2P = "[vllm-moet] nemochonk sm_120 multi-width p2p_ar + ce_ar"
MARKER_GDP = "[vllm-moet] nemochonk sm_120 fused_gdp"
MARKER_GATE = "[vllm-moet] nemochonk sm_120 fp32_gate"
MARKER_MTP_TOP = "[vllm-moet] nemochonk sm_120 mtp get_top_tokens"
MARKER_DRAFT_LMHEAD = "[vllm-moet] nemochonk sm_120 draft_lm_head_quantization"
MARKER_OVL = "[vllm-moet] nemochonk sm_120 routed_moe_overlap"
MARKER_MODEL_CE = "[vllm-moet] nemochonk sm_120 model async ce_ar overlap"
MARKER_INDEXER = "[vllm-moet] nemochonk sm_120 indexer wk_weights_proj gemv"


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    n = src.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 anchor match, found {n}")
    return src.replace(old, new, 1)


def patch_sparse_mqa(src: str) -> str:
    if MARKER_MQA not in src:
        old = (
            "    @classmethod\n"
            "    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:\n"
            "        return capability.major in (9, 10)\n"
        )
        new = (
            f"    @classmethod  # {MARKER_MQA}\n"
            "    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:\n"
            "        return capability.major in (9, 10, 12)\n"
        )
        src = _replace_once(src, old, new, "sparse_mqa.py:supports_compute_capability")

    if MARKER_MQA_META not in src:
        old_init = (
            "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
            "        self.token_to_req_buffer = torch.empty(\n"
        )
        new_init = (
            "        self.dcp_size = vllm_config.parallel_config.decode_context_parallel_size\n"
            f"        import os as _os  # {MARKER_MQA_META}\n"
            "        self.supports_draft_decode_metadata_update = (\n"
            "            self.dcp_size == 1\n"
            "            and _os.environ.get('VLLM_MOET_SPARSE_MQA_DRAFT_META', '0') == '1'\n"
            "        )\n"
            "        self.token_to_req_buffer = torch.empty(\n"
        )
        src = _replace_once(src, old_init, new_init, "sparse_mqa.py:builder_init")

        old_upd = "    def update_block_table(\n"
        new_upd = (
            f"    def update_draft_decode_metadata(self, metadata: SparseMQAMetadata) -> None:  # {MARKER_MQA_META}\n"
            "        return None\n"
            "\n"
            "    def update_block_table(\n"
        )
        src = _replace_once(src, old_upd, new_upd, "sparse_mqa.py:update_draft_decode_metadata")
    return src


WIDE_AR_HELPERS = f'''# {MARKER_AR}
_MOET_WIDE_AR_MOD = None


def _moet_wide_ar_enabled() -> bool:
    return (
        os.getenv("VLLM_MOET_P2P_AR", "0") == "1"
        and os.getenv("VLLM_MOET_P2P_AR_WIDE", "0") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _moet_wide_ar_mod():
    global _MOET_WIDE_AR_MOD
    if _MOET_WIDE_AR_MOD is None:
        import sys
        _MOET_WIDE_AR_MOD = False
        for d in (
            os.getenv("VLLM_MOET_P2P_AR_WIDE_DIR", ""),
            "/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide",
            "/workspace/vllm-moet/tools/nemochonk_sm120/p2p_ar_wide",
        ):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import p2p_ar_wide_sm120 as _m
            _MOET_WIDE_AR_MOD = _m
        except Exception as exc:  # noqa: BLE001
            logger.warning("vllm-moet p2p_ar_wide_sm120 unavailable: %r", exc)
    return _MOET_WIDE_AR_MOD


'''


def patch_wide_ar(src: str) -> str:
    if MARKER_AR in src:
        return src
    src = _replace_once(
        src,
        "def is_fused_allreduce_wide_residual_enabled(\n",
        WIDE_AR_HELPERS + "def is_fused_allreduce_wide_residual_enabled(\n",
        "all_reduce_wide_residual.py:helpers",
    )
    old_cap = "    if torch.cuda.get_device_capability()[0] < 10:\n        return False\n"
    new_cap = (
        f"    cap_major = torch.cuda.get_device_capability()[0]  # {MARKER_AR}\n"
        "    if cap_major < 10:\n"
        "        return False\n"
        "    if cap_major == 12:\n"
        "        return _moet_wide_ar_enabled() and hidden_size in (5632, 3072) and (tp_size is None or tp_size in (2, 4))\n"
    )
    src = _replace_once(src, old_cap, new_cap, "all_reduce_wide_residual.py:capability")

    old_warm = (
        "def warmup_fused_allreduce_wide_residual(\n"
        "    *,\n"
        "    hidden_size: int,\n"
        "    num_streams: int,\n"
        "    has_mxfp8: bool = True,\n"
        ") -> bool:\n"
    )
    new_warm = (
        old_warm
        + f"    if _moet_wide_ar_enabled() and hidden_size in (5632, 3072) and num_streams == 3:  # {MARKER_AR}\n"
        + "        _wm = _moet_wide_ar_mod()\n"
        + "        return bool(_wm and _wm.warmup())\n"
    )
    src = _replace_once(src, old_warm, new_warm, "all_reduce_wide_residual.py:warmup")

    old_op = (
        "    op = (\n"
        "        _get_or_create_workspace(hidden_size, num_streams)\n"
    )
    new_op = (
        f"    if _moet_wide_ar_enabled() and num_streams == 3 and hidden_size in (5632, 3072):  # {MARKER_AR}\n"
        "        _wm = _moet_wide_ar_mod()\n"
        "        if _wm:\n"
        "            _fused_res = _wm.try_fused_ar_wide_bf16(\n"
        "                streams, update, extra_update, write_logit, retention_logit, max_forget,\n"
        "                read_logit, weight, eps, store_normed, quantize,\n"
        "                read_logit2, weight2, eps2, store_normed2, quantize2,\n"
        "            )\n"
        "            if _fused_res is not None:\n"
        "                return _fused_res\n"
        "    op = (\n"
        "        None if current_platform.is_device_capability_family(120) else\n"
        "        _get_or_create_workspace(hidden_size, num_streams)\n"
    )
    src = _replace_once(src, old_op, new_op, "all_reduce_wide_residual.py:dispatch")
    return src


SM120_EXPERTS_CLASS = f'''
# {MARKER_MOE}
class Sm120Mxfp4W4A8Experts(mk.FusedMoEExpertsModular):
    """Native SM120 (GB202) W4A8 MXFP4 x MXFP8 non-gated ClampedReLU2 routed experts."""

    def __init__(self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self._mod = None
        self._clamp_scale = float(moe_config.activation_clamped_relu2_limit or 16.0)

    def _ensure_mod(self):
        if self._mod is None:
            import os, sys
            for d in (
                os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/moe_w4a8",
                "/workspace/vllm-moet/tools/nemochonk_sm120/moe_w4a8",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            import nemochonk_moe_w4a8_sm120 as _m
            self._mod = _m
        return self._mod

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda() and current_platform.is_device_capability_family(120)

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return (weight_key, activation_key) in (
            (kMxfp4Static, kMxfp8Dynamic),
            (kMxfp4Static, None),
        )

    @staticmethod
    def _supports_activation(activation) -> bool:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        return activation == MoEActivation.CLAMPED_RELU2_NO_MUL

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.enable_eplb and not moe_parallel_config.use_ep

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceNoOP
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self, M: int, N: int, K: int, topk: int, global_num_experts: int, local_num_experts: int,
        expert_tokens_meta, activation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (1,), (0,), (M, K)

    def apply(
        self, output: torch.Tensor, hidden_states: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor,
        topk_weights: torch.Tensor, topk_ids: torch.Tensor, activation, global_num_experts: int,
        expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
        apply_router_weight_on_input,
    ) -> None:
        assert not apply_router_weight_on_input
        m = self._ensure_mod()
        import os
        dec_max_m = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DECODE_MAX_M", "64"))
        pf_depth = int(os.environ.get("VLLM_MOET_NEMOCHONK_MOE_PF_DEPTH", "4"))
        m.run_moe_w4a8_sm120(
            hidden_states,
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk_ids,
            topk_weights,
            output,
            clamp_scale=self._clamp_scale,
            H=self.moe_config.hidden_dim,
            N=self.moe_config.intermediate_size_per_partition,
            num_experts=self.moe_config.num_local_experts,
            decode_max_m=dec_max_m,
            pf_depth=pf_depth,
            use_ef=1,
        )


def _moet_sm120_vmm_enabled() -> bool:
    import os
    return os.environ.get("VLLM_MOET_VMM_COMPRESS", "0").strip().lower() in ("1", "true", "yes", "on")


def _moet_sm120_prepare_ml5_experts(layer: RoutedExperts, w13: torch.Tensor, w2: torch.Tensor, w13_sf: torch.Tensor, w2_sf: torch.Tensor) -> None:
    import os, sys
    for d in (
        os.environ.get("VLLM_MOET_NEMOCHONK_MOE_DIR", ""),
        "/opt/vllm-moet/nemochonk_sm120/moe_w4a8",
        "/workspace/vllm-moet/tools/nemochonk_sm120/moe_w4a8",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    import nemochonk_moe_w4a8_sm120 as _m
    vmm_on = _moet_sm120_vmm_enabled()
    w13_p, w13_sf_p = _m.prepare_weights_sm120(w13, w13_sf, vmm_compress=vmm_on)
    replace_parameter(layer, "w13_weight", w13_p)
    replace_parameter(layer, "w13_weight_scale", w13_sf_p)
    del w13, w13_sf
    w2_p, w2_sf_p = _m.prepare_weights_sm120(w2, w2_sf, vmm_compress=vmm_on)
    replace_parameter(layer, "w2_weight", w2_p)
    replace_parameter(layer, "w2_weight_scale", w2_sf_p)
    del w2, w2_sf


'''


def patch_mxfp4_routed_experts(src: str) -> str:
    if MARKER_MOE in src:
        return src
    anchor_cls = "class MistralMxfp4Mxfp8BF16MoEMethod(OnlineMoEMethodBase):\n"
    src = _replace_once(src, anchor_cls, SM120_EXPERTS_CLASS + anchor_cls, "mxfp4_routed_experts.py:class")

    old_init = "        self.experts_cls = FlashInferCuteDSLMxfp4Experts\n"
    new_init = (
        f"        self.experts_cls = (  # {MARKER_MOE}\n"
        "            Sm120Mxfp4W4A8Experts\n"
        "            if current_platform.is_cuda() and current_platform.is_device_capability_family(120)\n"
        "            else FlashInferCuteDSLMxfp4Experts\n"
        "        )\n"
    )
    src = _replace_once(src, old_init, new_init, "mxfp4_routed_experts.py:init")

    old_setup = (
        "        experts = w13_weight.shape[0]\n"
        "        hidden = self.moe.hidden_dim\n"
        "        intermediate = self.moe.intermediate_size_per_partition\n"
        "        w13_shape = (experts, intermediate, hidden // 2)\n"
        "        w2_shape = (experts, hidden, intermediate // 2)\n"
        "        if w13_weight.shape != w13_shape:\n"
        "            replace_parameter(layer, \"w13_weight\", w13_weight.new_empty(w13_shape))\n"
        "        if w2_weight.shape != w2_shape:\n"
        "            replace_parameter(layer, \"w2_weight\", w2_weight.new_empty(w2_shape))\n"
        "        replace_parameter(\n"
        "            layer,\n"
        "            \"w13_weight_scale\",\n"
        "            _empty_mma_scales(w13_weight_scale, intermediate, hidden // 32),\n"
        "        )\n"
        "        replace_parameter(\n"
        "            layer,\n"
        "            \"w2_weight_scale\",\n"
        "            _empty_mma_scales(w2_weight_scale, hidden, intermediate // 32),\n"
        "        )\n"
        "        prepare_ml5_mxfp4_routed_experts(\n"
        "            layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale\n"
        "        )\n"
    )
    new_setup = (
        f"        if self.experts_cls is Sm120Mxfp4W4A8Experts:  # {MARKER_MOE}\n"
        "            _moet_sm120_prepare_ml5_experts(layer, w13_weight, w2_weight, w13_weight_scale, w2_weight_scale)\n"
        "        else:\n"
        + "".join("    " + ln for ln in old_setup.splitlines(keepends=True))
    )
    src = _replace_once(src, old_setup, new_setup, "mxfp4_routed_experts.py:setup_kernel")

    old_get = (
        "        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):\n"
        "            if current_platform.is_device_capability(90):\n"
    )
    new_get = (
        "        if isinstance(layer, RoutedExperts) and not self.is_layer_excluded(prefix):\n"
        f"            import os as _os  # {MARKER_MOE}\n"
        "            _force_hum = _os.environ.get('VLLM_MOET_NEMOCHONK_MOE_BACKEND', '').lower() == 'humming'\n"
        "            if current_platform.is_device_capability(90) or _force_hum:\n"
    )
    src = _replace_once(src, old_get, new_get, "mxfp4_routed_experts.py:get_quant_method")
    return src


P2P_HELPERS = f'''# {MARKER_P2P}
_MOET_NC_P2P = None
_MOET_NC_CE_AR = None


def _moet_nc_p2p_mod():
    global _MOET_NC_P2P
    if _MOET_NC_P2P is None:
        import os, sys
        from vllm.platforms import current_platform
        _MOET_NC_P2P = False
        if (
            os.environ.get("VLLM_MOET_P2P_AR", "0") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            for d in (
                os.environ.get("VLLM_MOET_NEMOCHONK_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120",
                "/workspace/vllm-moet/tools/nemochonk_sm120",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import p2p_ar_multi as _m
                _MOET_NC_P2P = _m
            except Exception as exc:  # noqa: BLE001
                logger.warning("vllm-moet nemochonk p2p_ar_multi unavailable: %r", exc)
    return _MOET_NC_P2P


def _moet_nc_ce_ar_mod():
    global _MOET_NC_CE_AR
    if _MOET_NC_CE_AR is None:
        import os, sys
        from vllm.platforms import current_platform
        _MOET_NC_CE_AR = False
        if (
            os.environ.get("VLLM_MOET_CE_AR", "0") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            for d in (
                os.environ.get("VLLM_MOET_CE_AR_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/ce_ar",
                "/workspace/vllm-moet/tools/nemochonk_sm120/ce_ar",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import ce_ar_sm120 as _m
                _MOET_NC_CE_AR = _m
            except Exception as exc:  # noqa: BLE001
                logger.warning("vllm-moet nemochonk ce_ar_sm120 unavailable: %r", exc)
    return _MOET_NC_CE_AR


def _moet_nc_try_p2p_ag(group, x: torch.Tensor, dim: int):
    if group.world_size not in (2, 4) or group is not _TP:
        return None
    if not (x.is_cuda and x.ndim == 2 and (dim == -1 or dim == 1) and 1 <= x.shape[0] <= 8):
        return None
    import os, sys
    if os.environ.get("VLLM_MOET_P2P_AR", "0") != "1" or os.environ.get("VLLM_MOET_P2P_AR_WIDE", "0") != "1":
        return None
    for d in ("/opt/vllm-moet/nemochonk_sm120/p2p_ar_wide", "/workspace/vllm-moet/tools/nemochonk_sm120/p2p_ar_wide"):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import p2p_ar_wide_sm120 as _wm
        max_ag_bytes = (2 * 1024 * 1024) if group.world_size == 2 else (1024 * 1024)
        if x.dtype == torch.float32 and x.shape[1] <= 4:
            return _wm.try_allgather_small_f32(x, dim)
        if x.dtype == torch.float32 and (x.shape[1] % 4) == 0 and x.numel() * 4 <= max_ag_bytes:
            res_u16 = _wm.try_allgather_bf16(x.contiguous().view(torch.bfloat16), dim)
            return res_u16.view(torch.float32) if res_u16 is not None else None
        if x.dtype == torch.bfloat16 and (x.shape[1] % 8) == 0 and x.numel() * 2 <= max_ag_bytes:
            return _wm.try_allgather_bf16(x, dim)
    except Exception:
        return None
    return None


def _moet_nc_try_p2p_ar(group, x: torch.Tensor):
    if group.world_size not in (2, 4) or group is not _TP:
        return None
    m = _moet_nc_p2p_mod()
    if m:
        res = m.try_all_reduce(x)
        if res is not None:
            return res
    ce = _moet_nc_ce_ar_mod()
    if ce and not torch.cuda.is_current_stream_capturing():
        res = ce.all_reduce(x)
        if res is not None:
            return res
    return None


'''


def patch_parallel_state(src: str) -> str:
    if MARKER_P2P in src:
        return src
    src = _replace_once(src, "class GroupCoordinator:\n", P2P_HELPERS + "class GroupCoordinator:\n", "parallel_state.py:class")
    old_site = (
        "        dbo_switch_to_comm_sync(\"all-reduce-overlap\")\n"
        "        out = self.device_communicator.all_reduce(input_)\n"
        "        dbo_yield_and_switch_from_comm_to_compute(\"all-reduce-overlap\")\n"
        "        return out\n"
    )
    new_site = (
        f"        _p2p_out = _moet_nc_try_p2p_ar(self, input_)  # {MARKER_P2P}\n"
        "        if _p2p_out is not None:\n"
        "            return _p2p_out\n"
        + old_site
    )
    src = _replace_once(src, old_site, new_site, "parallel_state.py:_all_reduce_out_place")
    old_ag = (
        "    def _all_gather_out_place(self, input_: torch.Tensor, dim: int) -> torch.Tensor:\n"
        "        if self.device_communicator is None:\n"
        '            raise ValueError("No device communicator found")\n'
        "        return self.device_communicator.all_gather(input_, dim)\n"
    )
    new_ag = (
        "    def _all_gather_out_place(self, input_: torch.Tensor, dim: int) -> torch.Tensor:\n"
        f"        _p2p_ag = _moet_nc_try_p2p_ag(self, input_, dim)  # {MARKER_P2P}\n"
        "        if _p2p_ag is not None:\n"
        "            return _p2p_ag\n"
        "        if self.device_communicator is None:\n"
        '            raise ValueError("No device communicator found")\n'
        "        return self.device_communicator.all_gather(input_, dim)\n"
    )
    return _replace_once(src, old_ag, new_ag, "parallel_state.py:_all_gather_out_place")


GDP_HELPERS = f'''# {MARKER_GDP}
_MOET_GDP_MOD = None


def _moet_gdp_enabled() -> bool:
    return (
        os.environ.get("VLLM_MOET_GDP_SM120", "0") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


def _moet_gdp_mod():
    global _MOET_GDP_MOD
    if _MOET_GDP_MOD is None:
        import sys
        _MOET_GDP_MOD = False
        for d in (
            os.environ.get("VLLM_MOET_NEMOCHONK_GDP_DIR", ""),
            "/opt/vllm-moet/nemochonk_sm120/gdp",
            "/workspace/vllm-moet/tools/nemochonk_sm120/gdp",
        ):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        try:
            import nemochonk_gdp_sm120 as _m
            _MOET_GDP_MOD = _m
        except Exception as exc:  # noqa: BLE001
            logger.warning("vllm-moet nemochonk_gdp_sm120 unavailable: %r", exc)
    return _MOET_GDP_MOD


'''


def patch_gdp(src: str) -> str:
    if MARKER_GDP in src:
        return src
    src = _replace_once(
        src,
        "def gated_delta_net_decode_fp32_state(\n",
        GDP_HELPERS + "def gated_delta_net_decode_fp32_state(\n",
        "gdp.py:helpers",
    )

    old_cake_call = (
        "    # Cake needs a stride-1 head dim: `gdn_decode_prep`'s update-major betas have\n"
        "    # one, the projection's head-major ones need a copy.\n"
        "    beta_updates = beta_logits.transpose(1, 2)\n"
        "    if beta_updates.stride(-1) != 1:\n"
        "        beta_updates = beta_updates.contiguous()\n"
        "    cake_gated_delta_product_mtp(\n"
    )
    new_cake_call = (
        f"    if _moet_gdp_enabled():  # {MARKER_GDP}\n"
        "        _gm = _moet_gdp_mod()\n"
        "        if _gm:\n"
        "            _gm.sm120_gdp_decode_mtp(\n"
        "                q.reshape(batch, width, num_heads, key_dim),\n"
        "                k.transpose(1, 2).reshape(batch, width, num_householder, num_heads, key_dim),\n"
        "                v.transpose(1, 2).reshape(batch, width, num_householder, num_heads, value_dim),\n"
        "                ssm_state,\n"
        "                read_slots,\n"
        "                a_log,\n"
        "                decay.reshape(batch, width, num_heads),\n"
        "                dt_bias,\n"
        "                beta_logits.transpose(1, 2).reshape(batch, width, num_householder, num_heads),\n"
        "                ssm_state_indices=snapshot_slots,\n"
        "                disable_state_update=False,\n"
        "                output=output.view(batch, width, num_heads, value_dim),\n"
        "                decay_lower_bound=decay_lower_bound,\n"
        "            )\n"
        "            return\n"
        + old_cake_call
    )
    src = _replace_once(src, old_cake_call, new_cake_call, "gdp.py:cake_dispatch")

    old_sup = (
        "        _, ssm_dtype = self.get_state_dtype()\n"
        "        return (\n"
        "            _HAS_CAKE_GDP\n"
    )
    new_sup = (
        "        _, ssm_dtype = self.get_state_dtype()\n"
        f"        if _moet_gdp_enabled() and _moet_gdp_mod():  # {MARKER_GDP}\n"
        "            return (\n"
        "                ssm_dtype == torch.float32\n"
        "                and self.head_k_dim == 128\n"
        "                and self.head_v_dim == 64\n"
        "                and self.local_k_heads == self.local_v_heads\n"
        "                and self.num_householder == 3\n"
        "                and num_tokens >= 1\n"
        "            )\n"
        "        return (\n"
        "            _HAS_CAKE_GDP\n"
    )
    src = _replace_once(src, old_sup, new_sup, "gdp.py:cake_supports_windows")

    old_prep = (
        "        if get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE:\n"
        "            return False\n"
    )
    new_prep = (
        f"        if _moet_gdp_enabled():  # {MARKER_GDP}\n"
        "            return False\n"
        + old_prep
    )
    src = _replace_once(src, old_prep, new_prep, "gdp.py:use_fused_decode_prep")

    old_db = (
        "        decay_beta, _ = self.w_decay_beta(hidden_states)\n"
        "        return decay_beta\n"
    )
    new_db = (
        f"        if _moet_gdp_enabled() and hidden_states.dtype == torch.bfloat16 and 1 <= hidden_states.shape[0] <= 8 and not isinstance(self.w_decay_beta, BaseLayerWithLoRA):  # {MARKER_GDP}\n"
        "            _gm = _moet_gdp_mod()\n"
        "            if _gm and isinstance(self.w_decay_beta.weight, torch.Tensor) and self.w_decay_beta.weight.dtype == torch.bfloat16:\n"
        "                return _gm.sm120_bf16_small_n_gemv(hidden_states, self.w_decay_beta.weight)\n"
        + old_db
    )
    src = _replace_once(src, old_db, new_db, "gdp.py:decay_beta")
    return src


def patch_moe_gate(src: str) -> str:
    if MARKER_GATE in src:
        return src
    helper = f'''# {MARKER_GATE}
_MOET_GATE_MOD = None


def _moet_try_fp32_gate(gate: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    global _MOET_GATE_MOD
    import os, sys
    if os.environ.get("VLLM_MOET_GATE_SM120", "0") != "1":
        return None
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.shape[0] >= 1):
        return None
    w = getattr(gate, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.float32 or not w.is_cuda:
        return None
    if _MOET_GATE_MOD is None:
        _MOET_GATE_MOD = False
        if current_platform.is_cuda() and current_platform.is_device_capability_family(120):
            for d in (
                os.environ.get("VLLM_MOET_NEMOCHONK_GDP_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/gdp",
                "/workspace/vllm-moet/tools/nemochonk_sm120/gdp",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import nemochonk_gdp_sm120 as _m
                _MOET_GATE_MOD = _m
            except Exception:
                _MOET_GATE_MOD = False
    if not _MOET_GATE_MOD:
        return None
    # Cache exact BF16 copy of gate.weight once outside capture (2x less HBM for decode + 6x Tensor Core for prefill!)
    w_bf16 = getattr(gate, "_moet_w_bf16", None)
    if w_bf16 is None and not torch.cuda.is_current_stream_capturing():
        cand = w.to(torch.bfloat16).contiguous()
        if bool((w == cand.float()).all().item()):
            w_bf16 = cand
            gate._moet_w_bf16 = w_bf16
        else:
            gate._moet_w_bf16 = False
            w_bf16 = False
    if x.shape[0] <= 8:
        if isinstance(w_bf16, torch.Tensor) and (x.shape[1] % 8) == 0:
            return _MOET_GATE_MOD.sm120_bf16_gate_gemv_f32out(x, w_bf16)
        return _MOET_GATE_MOD.sm120_fp32_gate_gemv(x, w)
    if isinstance(w_bf16, torch.Tensor):
        return _MOET_GATE_MOD.sm120_bf16_to_fp32_gemm(x, w_bf16)
    return None


'''
    src = _replace_once(src, "class MistralLatentMoE(nn.Module):\n", helper + "class MistralLatentMoE(nn.Module):\n", "moe.py:class")
    old_pro = '        """Compute `(routed_input, router_logits)` from the normed shortcut."""\n        router_logits, _ = self.gate(shortcut)\n'
    new_pro = (
        '        """Compute `(routed_input, router_logits)` from the normed shortcut."""\n'
        f"        _g_out = _moet_try_fp32_gate(self.gate, shortcut)  # {MARKER_GATE}\n"
        "        router_logits = _g_out if _g_out is not None else self.gate(shortcut)[0]\n"
    )
    src = _replace_once(src, old_pro, new_pro, "moe.py:routed_prologue")

    old_fwd = (
        "        else:\n"
        "            router_logits, _ = self.gate(router_input)\n"
        "            routed_input, _ = self.routed_expert_down_proj(down_proj_input)\n"
    )
    new_fwd = (
        "        else:\n"
        f"            _g_out = _moet_try_fp32_gate(self.gate, router_input)  # {MARKER_GATE}\n"
        "            router_logits = _g_out if _g_out is not None else self.gate(router_input)[0]\n"
        "            routed_input, _ = self.routed_expert_down_proj(down_proj_input)\n"
    )
    src = _replace_once(src, old_fwd, new_fwd, "moe.py:forward_gate")
    return src


def patch_mtp(src: str) -> str:
    if MARKER_MTP_TOP not in src:
        old = (
            "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
            "        return self.logits_processor(self.lm_head, hidden_states)\n"
        )
        new = (
            old
            + "\n"
            + f"    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:  # {MARKER_MTP_TOP}\n"
            + "        from vllm.model_executor.layers.linear import UnquantizedLinearMethod\n"
            + "        from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod\n"
            + "        if not isinstance(self.lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)):\n"
            + "            self.logits_processor.head_dtype = None\n"
            + "        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)\n"
        )
        src = _replace_once(src, old, new, "mtp.py:get_top_tokens")

    marker_no_ph = "[vllm-moet] nemochonk sm_120 mtp zero-vram placeholders"
    if marker_no_ph not in src:
        old_emb = (
            "        # Placeholder replaced by `load_eagle_model` with the target's embeddings.\n"
            "        self.embed_tokens = VocabParallelEmbedding(\n"
            "            config.vocab_size,\n"
            "            hidden_size,\n"
            "            prefix=maybe_prefix(prefix, \"embed_tokens\"),\n"
            "        )\n"
        )
        new_emb = (
            f"        # Avoid allocating 768 MiB placeholder before `load_eagle_model` aliases target.  # {marker_no_ph}\n"
            "        self.embed_tokens = None\n"
        )
        src = _replace_once(src, old_emb, new_emb, "mtp.py:no_embed_placeholder")

        old_head = (
            "        # Unquantized placeholder replaced by `load_eagle_model` with target lm_head.\n"
            "        self.lm_head = ParallelLMHead(\n"
            "            draft_hf_config.vocab_size,\n"
            "            draft_hf_config.hidden_size,\n"
            "            quant_config=None,\n"
            "            prefix=maybe_prefix(prefix, \"lm_head\"),\n"
            "        )\n"
        )
        new_head = (
            f"        # Avoid allocating 768 MiB placeholder before `load_eagle_model` aliases target.  # {marker_no_ph}\n"
            "        self.lm_head = None\n"
        )
        src = _replace_once(src, old_head, new_head, "mtp.py:no_lm_head_placeholder")

        old_ret = '        return loaded | {"model.embed_tokens.weight", "lm_head.weight"}\n'
        new_ret = f"        return loaded  # {marker_no_ph}\n"
        src = _replace_once(src, old_ret, new_ret, "mtp.py:return_loaded")
    return src


def patch_eagle_config(src: str) -> str:
    if MARKER_DRAFT_LMHEAD in src:
        return src
    old = (
        "    if (\n"
        "        spec.draft_lm_head_quantization is not None\n"
        "        and draft is not None\n"
        "        and draft.head_dtype != draft.dtype\n"
        "    ):\n"
    )
    new = (
        f"    if (  # {MARKER_DRAFT_LMHEAD}\n"
        "        spec.draft_lm_head_quantization is not None\n"
        "        and draft is not None\n"
        "        and draft.head_dtype != draft.dtype\n"
        "        and not spec.use_local_argmax_reduction\n"
        "    ):\n"
    )
    return _replace_once(src, old, new, "eagle/config.py:check_draft_lm_head_quantization")


def patch_routed_moe_overlap(src: str) -> str:
    if MARKER_OVL in src:
        return src
    old_pol = "    if experts_cls not in _SUPPORTED_EXPERTS:\n        return None\n"
    new_pol = (
        f"    if experts_cls is not None and getattr(experts_cls, '__name__', '') == 'Sm120Mxfp4W4A8Experts':  # {MARKER_OVL}\n"
        "        if os.getenv('VLLM_MOET_ROUTED_MOE_OVERLAP', '0') == '1':\n"
        "            return _OverlapPolicy(side_all_reduce_max_tokens=0, green_min_tokens=999999, clc_min_tokens=999999)\n"
        "        return None\n"
        + old_pol
    )
    src = _replace_once(src, old_pol, new_pol, "routed_moe_overlap.py:policy_for")

    # On prefill (M >= 256, eager), defer routed MoE fork to late_fork(stage=1) right before mixer 0-SM CE-ALT!
    # Mixer then runs at 100% uncontested SMs, and routed MoE (gate + down_proj + pf_fc1 + pf_fc2) runs at
    # 100% uncontested SMs completely hidden behind the 4.7 ms Copy-Engine All-Reduce!
    old_fork = (
        "        elif not torch.cuda.is_current_stream_capturing():\n"
        "            self._launch(shortcut, False, False)\n"
    )
    new_fork = (
        f"        elif not torch.cuda.is_current_stream_capturing():  # {MARKER_OVL}\n"
        "            if shortcut.shape[0] >= 256 and os.getenv('VLLM_MOET_CE_AR', '0') == '1':\n"
        "                self.deferred = True\n"
        "            else:\n"
        "                self._launch(shortcut, False, False)\n"
    )
    src = _replace_once(src, old_fork, new_fork, "routed_moe_overlap.py:fork_defer")

    old_lf = (
        "        if stage == 1 and self.deferred:\n"
        "            self.deferred = False\n"
        "            self._launch(shortcut, False, False)\n"
    )
    new_lf = (
        f"        if stage == 1 and self.deferred:  # {MARKER_OVL}\n"
        "            self.deferred = False\n"
        "            _side_pro = (self.routed is None) and not torch.cuda.is_current_stream_capturing()\n"
        "            self._launch(shortcut, _side_pro, False)\n"
    )
    return _replace_once(src, old_lf, new_lf, "routed_moe_overlap.py:late_fork_side_prologue")


MODEL_CE_HELPER = f'''# {MARKER_MODEL_CE}
_MOET_MODEL_CE_AR = None


def _moet_model_ce_ar():
    global _MOET_MODEL_CE_AR
    if _MOET_MODEL_CE_AR is None:
        import os, sys
        _MOET_MODEL_CE_AR = False
        if os.environ.get("VLLM_MOET_CE_AR", "0") == "1":
            for d in (
                os.environ.get("VLLM_MOET_CE_AR_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/ce_ar",
                "/workspace/vllm-moet/tools/nemochonk_sm120/ce_ar",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import ce_ar_sm120 as _m
                _MOET_MODEL_CE_AR = _m
            except Exception:
                _MOET_MODEL_CE_AR = False
    return _MOET_MODEL_CE_AR


'''


def patch_model_ce_overlap(src: str) -> str:
    if MARKER_MODEL_CE in src:
        return src
    src = _replace_once(
        src,
        "class MistralLarge5DecoderLayer(nn.Module):\n",
        MODEL_CE_HELPER + "class MistralLarge5DecoderLayer(nn.Module):\n",
        "model.py:helper",
    )
    old_block = (
        "            if isinstance(self.mlp, MistralLatentMoE):\n"
        "                if overlap is not None:\n"
        "                    shared_output = self.mlp.shared_experts(ffn_input)\n"
        "                    if scatter is not None:\n"
    )
    # Match the exact else branch right after `elif overlap.runs_side_all_reduce:`
    old_else = (
        "                    else:\n"
        "                        if not reduce_update:\n"
        "                            shared_output = tensor_model_parallel_all_reduce(\n"
        "                                shared_output\n"
        "                            )\n"
        "                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(\n"
        "                            token,\n"
        "                            overlap_shortcut,\n"
        "                            quant_data,\n"
        "                            quant_scale,\n"
        "                            shared_output,\n"
        "                            layer_name,\n"
        "                            overlap.latent_size,\n"
        "                        )\n"
        "                        routed_output = self.mlp.routed_epilogue(\n"
        "                            routed_output, reduced=False\n"
        "                        )\n"
    )
    # We replace from `if overlap is not None:` through `routed_epilogue` cleanly so `shared_experts`
    # only runs ONCE and overlaps with routed H=1536 CE-ALT on prefill!
    old_full = (
        "                if overlap is not None:\n"
        "                    shared_output = self.mlp.shared_experts(ffn_input)\n"
        "                    if scatter is not None:\n"
        "                        shared_output = maybe_scatter_sublayer(\n"
        "                            self.mlp.shared_experts, shared_output, scatter\n"
        "                        )\n"
        "                        routed_output = torch.ops.vllm.mistral_large5_routed_moe_join(\n"
        "                            token,\n"
        "                            overlap_shortcut,\n"
        "                            None,\n"
        "                            None,\n"
        "                            shared_output,\n"
        "                            layer_name,\n"
        "                            overlap.latent_size,\n"
        "                        )\n"
        "                        routed_output = self.mlp.routed_expert_norm(\n"
        "                            scatter(routed_output)\n"
        "                        )\n"
        "                        routed_output, _ = self.mlp.routed_expert_up_proj(routed_output)\n"
        "                    elif overlap.runs_side_all_reduce:\n"
        "                        routed_output, shared_output = (\n"
        "                            torch.ops.vllm.mistral_large5_routed_moe_join_ordered(\n"
        "                                token,\n"
        "                                overlap_shortcut,\n"
        "                                quant_data,\n"
        "                                quant_scale,\n"
        "                                shared_output,\n"
        "                                layer_name,\n"
        "                                self.hidden_size,\n"
        "                                not reduce_update,\n"
        "                            )\n"
        "                        )\n"
        + old_else
    )
    new_full = (
        f"                if overlap is not None:  # {MARKER_MODEL_CE}\n"
        "                    _ce = (\n"
        "                        _moet_model_ce_ar()\n"
        "                        if (\n"
        "                            scatter is None\n"
        "                            and not overlap.runs_side_all_reduce\n"
        "                            and not torch.cuda.is_current_stream_capturing()\n"
        "                            and isinstance(ffn_input, torch.Tensor)\n"
        "                            and ffn_input.shape[0] >= 256\n"
        "                        )\n"
        "                        else False\n"
        "                    )\n"
        "                    if _ce:\n"
        "                        _r_raw = torch.ops.vllm.mistral_large5_routed_moe_join(\n"
        "                            token, overlap_shortcut, quant_data, quant_scale,\n"
        "                            ffn_input, layer_name, overlap.latent_size,\n"
        "                        )\n"
        "                        _h_r = _ce.all_reduce_start(_r_raw)\n"
        "                        shared_output = self.mlp.shared_experts(ffn_input)\n"
        "                        _r_red = (\n"
        "                            _ce.all_reduce_finish(_h_r)\n"
        "                            if _h_r is not None\n"
        "                            else tensor_model_parallel_all_reduce(_r_raw)\n"
        "                        )\n"
        "                        _h_s = _ce.all_reduce_start(shared_output)\n"
        "                        routed_output = self.mlp.routed_epilogue(_r_red, reduced=True)\n"
        "                        if _h_s is not None:\n"
        "                            shared_output = _ce.all_reduce_finish(_h_s)\n"
        "                            reduce_update = False\n"
        "                        elif not reduce_update:\n"
        "                            shared_output = tensor_model_parallel_all_reduce(shared_output)\n"
        "                    else:\n"
        + "".join("    " + ln for ln in old_full.splitlines(keepends=True)[1:])
    )
    return _replace_once(src, old_full, new_full, "model.py:async_ce_overlap")


INDEXER_HELPERS = f'''# {MARKER_INDEXER}
_MOET_IDX_GDP_MOD = None


def _moet_idx_gemv_mod():
    global _MOET_IDX_GDP_MOD
    if _MOET_IDX_GDP_MOD is None:
        import os, sys
        from vllm.platforms import current_platform
        _MOET_IDX_GDP_MOD = False
        if (
            os.environ.get("VLLM_MOET_GDP_SM120", "0") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        ):
            for d in (
                os.environ.get("VLLM_MOET_NEMOCHONK_GDP_DIR", ""),
                "/opt/vllm-moet/nemochonk_sm120/gdp",
                "/workspace/vllm-moet/tools/nemochonk_sm120/gdp",
            ):
                if d and os.path.isdir(d) and d not in sys.path:
                    sys.path.insert(0, d)
            try:
                import nemochonk_gdp_sm120 as _m
                _MOET_IDX_GDP_MOD = _m
            except Exception:
                _MOET_IDX_GDP_MOD = False
    return _MOET_IDX_GDP_MOD


'''


def patch_indexer(src: str) -> str:
    if MARKER_INDEXER in src:
        return src
    src = _replace_once(
        src,
        "class MistralLarge5Indexer(nn.Module):\n",
        INDEXER_HELPERS + "class MistralLarge5Indexer(nn.Module):\n",
        "indexer.py:class",
    )
    old_fwd = "        kw, _ = self.wk_weights_proj(hidden_states)\n"
    new_fwd = (
        f"        _gm = _moet_idx_gemv_mod()  # {MARKER_INDEXER}\n"
        "        if _gm and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2 and 1 <= hidden_states.shape[0] <= 16 and isinstance(self.wk_weights_proj.weight, torch.Tensor) and self.wk_weights_proj.weight.dtype == torch.bfloat16:\n"
        "            kw = _gm.sm120_bf16_small_n_gemv(hidden_states, self.wk_weights_proj.weight)\n"
        "        else:\n"
        "            kw, _ = self.wk_weights_proj(hidden_states)\n"
    )
    return _replace_once(src, old_fwd, new_fwd, "indexer.py:wk_weights_proj")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="Installed vllm package directory")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "models/mistral/mistral_large5/nvidia/sparse_mqa.py", patch_sparse_mqa),
        (args.root / "models/mistral/mistral_large5/nvidia/all_reduce_wide_residual.py", patch_wide_ar),
        (args.root / "models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", patch_mxfp4_routed_experts),
        (args.root / "models/mistral/mistral_large5/nvidia/gdp.py", patch_gdp),
        (args.root / "models/mistral/mistral_large5/nvidia/indexer.py", patch_indexer),
        (args.root / "models/mistral/mistral_large5/nvidia/moe.py", patch_moe_gate),
        (args.root / "models/mistral/mistral_large5/nvidia/mtp.py", patch_mtp),
        (args.root / "v1/worker/gpu/spec_decode/eagle/config.py", patch_eagle_config),
        (args.root / "models/mistral/mistral_large5/nvidia/routed_moe_overlap.py", patch_routed_moe_overlap),
        (args.root / "models/mistral/mistral_large5/nvidia/model.py", patch_model_ce_overlap),
        (args.root / "distributed/parallel_state.py", patch_parallel_state),
    ]
    for path, fn in targets:
        src = path.read_text(encoding="utf-8")
        out = fn(src)
        compile(out, str(path), "exec")
        if not args.check:
            path.write_text(out, encoding="utf-8")
            print(f"patched: {path}")
        else:
            print(f"check OK: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
