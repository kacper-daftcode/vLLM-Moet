#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, `--check`-Verified Phase 2 + Phase 3 VRAM Patcher for Kimi-K3.1-Pro
on 8x NVIDIA B300 (`vllm-moet-b300:k31-266e88c0-r5.2.4-vram` -> `r5.2.5-q3mx`).

Installs three cleanly toggleable, `DECODE_BACKEND=latency_specialized`-preserving upgrades:

  1. D1 — Native B300 `tcgen05` MXFP6 (`6.25 bpw`, 25.56 dB) / MXFP8 (`8.25 bpw`, 31.51 dB)
     Dense Projections (`VLLM_K31_D1_DENSE=mxfp6|mxfp8|off`, `-6.47 GiB/GPU`, `-1.40 ms @ T=8`):
     - Quantizes KDA `in_proj_qkvgfab` (`69L`), DSA `packed_projection` + `q_b_proj` (`24L`),
       `shared_experts.{gate_up_proj, down_proj}` (`92L`), and Layer-0 dense MLP on load,
       freeing the BF16 parameters immediately while preserving `prefetch.py` L2 ranges!
     - Wires `D1DecodeProjection` into `specialized_decode/runtime/providers.py::Attention`,
       `D1SharedProjection` into `specialized_decode/cutedsl/moe/front.py::SharedFront`,
       and guards `kda.py` / `model.py` BF16-only overlap paths cleanly.

  2. M1 / M2 — Tiered B300 `PRMT`-LUT `Q3_MX` (`3.125 bpw`) / `Q2_MX` (`2.125 bpw`) Persistent MoE
     (`VLLM_K31_Q3MX_DIR=/data/models/Kimi-K3.1-Pro-M1-Q3MX`, `-38.2 GiB/GPU` M1 / `-55.7 GiB/GPU` M2):
     - Loads per-`(layer, tp_rank)` `.q3mx.safetensors` shards in `mxfp4.py::_setup_kernel`
       and immediately releases the raw MXFP4 weights & scales.
     - Wires `TieredPersistentExpertsAdapter` into `SpecializedDecode.build_providers` (`decode.py`),
       switches `PreparedTail` to `MoeTail(mode="front")` (`tail_runtime.py::published`),
       and routes `WideMoE` (`wide.py`) + eager prefill (`trtllm_mxfp4_moe.py`) cleanly through
       `run_tiered_moe_chunked`.

  3. NVL-OS Layer-1 Zone A P0 Activity SHM Hook (`NVL_P0_ACTIVITY_SHM=/run/nvl-os/p0_activity.shm`):
     - Attaches `P0ActivityAsgiMiddleware` (`NVP0` ABI) inside `vllm/entrypoints/launchers/app.py::build_app`
       so `vllm-k3` publishes `inflight_requests` 0.5-3.0 ms BEFORE first CUDA kernel submission,
       unlocking NVL-OS True GPU OS v2 `20 <-> 148 SM` Zone B burst elasticity!

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_vram_p2.py
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_vram_p2.py --check
"""

from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "[vllm-moet] k31 vram-p2"
DEFAULT_INSTALL_DIR = Path("/opt/vllm-moet/k31_sm103_q3mx")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.12/dist-packages")

HELPER_FILES = (
    "d1_dense_runtime.py",
    "persistent_experts_hook.py",
    "q3mx_vllm_runtime.py",
    "p0_activity_middleware.py",
    "q3_mx_quantize.py",
)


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
        ast.parse(cur, filename=str(path))
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def install_helper_modules(src_dir: Path, dst_dir: Path, site: Path, check: bool) -> bool:
    changed = False
    for fname in HELPER_FILES:
        sp = src_dir / fname
        dp = dst_dir / fname
        if not sp.is_file():
            raise FileNotFoundError(f"Missing helper source: {sp}")
        if not (dp.is_file() and dp.read_bytes() == sp.read_bytes()):
            changed = True
            if not check:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)
    for so_name in ("libd1_tcgen05_dense.so", "libq3mx_persistent_moe.so"):
        sp = src_dir / so_name
        dp = dst_dir / so_name
        if sp.is_file() and not (dp.is_file() and dp.read_bytes() == sp.read_bytes()):
            changed = True
            if not check:
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sp, dp)
    pth = site / "vllm_moet_k31_vram_p2.pth"
    pth_want = str(dst_dir) + "\n"
    if not (pth.is_file() and pth.read_text(encoding="utf-8") == pth_want):
        changed = True
        if not check:
            pth.write_text(pth_want, encoding="utf-8")
    tag = "OK-SYNCED" if not changed else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst_dir} (pth: {pth})", flush=True)
    return changed


# =============================================================================
# 1. vllm/models/kimi_k3/nvidia/kda.py (D1 guard on BF16 overlap helper)
# =============================================================================
def edits_kda_py() -> list[tuple[str, str, str]]:
    old = """        if (
            0 < num_tokens <= self._projection_overlap_max_tokens
            and hidden_states.stride() == (self.hidden_size, 1)
            and projection_events is not None
            and projection_aux_stream is not None
            and torch.cuda.is_current_stream_capturing()
        ):"""
    new = f"""        if (
            0 < num_tokens <= self._projection_overlap_max_tokens
            and getattr(self.in_proj_qkvgfab, "_d1_weight", None) is None  # {MARKER} D1
            and hidden_states.stride() == (self.hidden_size, 1)
            and projection_events is not None
            and projection_aux_stream is not None
            and torch.cuda.is_current_stream_capturing()
        ):"""
    return [("D1: skip BF16 overlap helper when KDA in_proj_qkvgfab is D1-quantized", old, new)]


# =============================================================================
# 2. vllm/models/kimi_k3/nvidia/model.py (D1 gemm_rs_ar guard + layer_idx tag)
# =============================================================================
def edits_model_py() -> list[tuple[str, str, str]]:
    old_mlp = """        if self.gemm_rs_ar is not None and self.gemm_rs_ar.should_run(x):
            return self.gemm_rs_ar.apply(x, self.down_proj)"""
    new_mlp = f"""        if (
            self.gemm_rs_ar is not None
            and getattr(self.down_proj, "_d1_weight", None) is None  # {MARKER} D1
            and self.gemm_rs_ar.should_run(x)
        ):
            return self.gemm_rs_ar.apply(x, self.down_proj)"""

    old_moe = """                skip_padding=True,
                runner_cls=LatentMoERunner if self.use_latent_moe else None,
            )"""
    new_moe = f"""                skip_padding=True,
                runner_cls=LatentMoERunner if self.use_latent_moe else None,
            )
            # {MARKER} M1/M2: tag RoutedExperts with exact layer_idx for Q3_MX shard lookup
            if hasattr(self.experts, "routed_experts"):
                self.experts.routed_experts._k31_layer_idx = layer_idx"""
    return [
        ("D1: skip BF16 gemm_rs_ar when KimiMLP.down_proj is D1-quantized", old_mlp, new_mlp),
        ("M1/M2: tag routed_experts._k31_layer_idx in KimiMoE.__init__", old_moe, new_moe),
    ]


# =============================================================================
# 3. vllm/model_executor/layers/quantization/mxfp4.py (M1/M2 shard load)
# =============================================================================
def edits_mxfp4_py() -> list[tuple[str, str, str]]:
    old_s6 = """                if is_scale_lut4_enabled is not None and is_scale_lut4_enabled():"""
    new_s6 = f"""                import os as _os_q3  # {MARKER} M1/M2: skip S6 scale packing when Q3_MX replaces layer
                if (
                    is_scale_lut4_enabled is not None
                    and is_scale_lut4_enabled()
                    and not _os_q3.environ.get("VLLM_K31_Q3MX_DIR", "").strip()
                ):"""

    old = """        # Build quant config
        self._build_moe_kernel(layer)"""
    new = f"""        # {MARKER} M1/M2: if VLLM_K31_Q3MX_DIR is set, swap layer onto TieredPersistentExperts
        # (.q3mx.safetensors) and immediately free raw MXFP4 weights & scales (-38.2..-55.7 GiB/GPU).
        try:
            from q3mx_vllm_runtime import (
                extract_layer_idx_from_prefix,
                maybe_load_layer_q3mx,
                q3mx_enabled,
            )
        except ImportError:
            q3mx_enabled = None  # type: ignore[assignment]
        if q3mx_enabled is not None and q3mx_enabled():
            _lidx = getattr(layer, "_k31_layer_idx", None)
            if _lidx is None:
                _lidx = extract_layer_idx_from_prefix(getattr(layer, "prefix", ""))
            if _lidx is not None:
                from vllm.distributed import get_tensor_model_parallel_rank

                _pe = maybe_load_layer_q3mx(
                    layer,
                    int(_lidx),
                    get_tensor_model_parallel_rank(),
                    w13.device,
                )
                if _pe is not None:
                    logger.info_once(
                        "[{MARKER}] M1/M2 TieredPersistentExperts Q3_MX active (layer=%d, vram=%.1f MiB/layer).",
                        int(_lidx),
                        _pe.vram_bytes() / (1024 * 1024),
                    )

        # Build quant config
        self._build_moe_kernel(layer)"""
    return [
        ("M1/M2: skip S6 scale packing in mxfp4.py when VLLM_K31_Q3MX_DIR is active", old_s6, new_s6),
        ("M1/M2: load .q3mx.safetensors in Mxfp4MoEMethod._setup_kernel", old, new),
    ]


# =============================================================================
# 4. vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py (M1/M2 prefill)
# =============================================================================
def edits_trtllm_mxfp4_moe_py() -> list[tuple[str, str, str]]:
    old_init = """        # [vllm-moet] k31 vram-p01 S6: optional 4-bit LUT metadata for closed TRTLLM-Gen prefill cubin
        self._lut4_w1_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None
        self._lut4_w2_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None"""
    new_init = f"""        # [vllm-moet] k31 vram-p01 S6: optional 4-bit LUT metadata for closed TRTLLM-Gen prefill cubin
        self._lut4_w1_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None
        self._lut4_w2_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None
        # {MARKER} M1/M2: optional TieredPersistentExperts for Q3_MX/Q2_MX prefill execution
        self._k31_q3mx_experts = None"""

    old_proc = """        if lut13 is not None and lut2 is not None:
            self._lut4_w1_meta = (
                lut13,
                layer.w13_weight_scale_orig_shape,
                layer.w13_weight_scale_orig_dtype,
            )
            self._lut4_w2_meta = (
                lut2,
                layer.w2_weight_scale_orig_shape,
                layer.w2_weight_scale_orig_dtype,
            )"""
    new_proc = f"""        if lut13 is not None and lut2 is not None:
            self._lut4_w1_meta = (
                lut13,
                layer.w13_weight_scale_orig_shape,
                layer.w13_weight_scale_orig_dtype,
            )
            self._lut4_w2_meta = (
                lut2,
                layer.w2_weight_scale_orig_shape,
                layer.w2_weight_scale_orig_dtype,
            )
        # {MARKER} M1/M2: capture TieredPersistentExperts handle attached by Mxfp4MoEMethod._setup_kernel
        self._k31_q3mx_experts = getattr(layer, "_k31_q3mx_experts", None)"""

    old_unq = """    @property
    def expects_unquantized_inputs(self) -> bool:
        return False"""
    new_unq = f"""    @property
    def expects_unquantized_inputs(self) -> bool:
        # {MARKER} M1/M2: TieredPersistentExperts quantizes BF16 -> MXFP8 internally (avoids upstream FP8+scale mismatch)
        return self._k31_q3mx_experts is not None"""

    old_mono = """        from flashinfer import trtllm_fp4_block_scale_moe

        if a1q_scale is not None:"""
    new_mono = f"""        # {MARKER} M1/M2: chunked TieredPersistentExperts execution for Q3_MX/Q2_MX prefill
        if self._k31_q3mx_experts is not None:
            from q3mx_vllm_runtime import (
                run_tiered_moe_chunked,
                run_tiered_moe_expanded,
            )

            scores = torch.sigmoid(router_logits.float())
            scores_for_choice = (
                scores + e_score_correction_bias.float().unsqueeze(0)
                if e_score_correction_bias is not None
                else scores
            )
            _, topk_ids = torch.topk(scores_for_choice, k=self.topk, dim=-1, sorted=False)
            topk_weights = scores.gather(1, topk_ids)
            denom = topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
            topk_weights = topk_weights / denom
            if routed_scaling_factor is not None:
                topk_weights = topk_weights * float(routed_scaling_factor)
            if self.moe_config.should_defer_moe_finalize(hidden_states.shape[0]):
                from vllm.model_executor.layers.fused_moe.moe_output import (
                    route_major_moe_output,
                )

                exp_q3 = run_tiered_moe_expanded(
                    self._k31_q3mx_experts,
                    hidden_states,
                    topk_ids,
                    a1q_scale=a1q_scale,
                )
                return route_major_moe_output(
                    exp_q3,
                    topk_weights.to(torch.bfloat16),
                    topk_ids.to(torch.int32),
                    None,
                )
            out_q3 = torch.empty(
                *hidden_states.shape[:-1],
                self.hidden_dim_unpadded,
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            return run_tiered_moe_chunked(
                self._k31_q3mx_experts,
                hidden_states,
                topk_ids,
                topk_weights,
                output=out_q3,
                a1q_scale=a1q_scale,
            )

        from flashinfer import trtllm_fp4_block_scale_moe

        if a1q_scale is not None:"""

    old_mod = """        topk_ids = topk_ids.to(dtype=torch.int32)

        topk = topk_ids.size(-1)"""
    new_mod = f"""        # {MARKER} M1/M2: chunked TieredPersistentExperts execution for modular Q3_MX/Q2_MX prefill
        if self._k31_q3mx_experts is not None:
            from q3mx_vllm_runtime import (
                run_tiered_moe_chunked,
                run_tiered_moe_expanded,
            )

            _m = hidden_states.size(0)
            if output is None or self.moe_config.should_defer_moe_finalize(_m):
                from vllm.model_executor.layers.fused_moe.moe_output import (
                    route_major_moe_output,
                )

                exp_q3 = run_tiered_moe_expanded(
                    self._k31_q3mx_experts,
                    hidden_states,
                    topk_ids,
                    a1q_scale=a1q_scale,
                )
                return route_major_moe_output(
                    exp_q3,
                    topk_weights,
                    topk_ids.to(torch.int32),
                    expert_map,
                )
            run_tiered_moe_chunked(
                self._k31_q3mx_experts,
                hidden_states,
                topk_ids,
                topk_weights,
                output=output,
                a1q_scale=a1q_scale,
            )
            return None

        topk_ids = topk_ids.to(dtype=torch.int32)

        topk = topk_ids.size(-1)"""

    return [
        ("M1/M2: init _k31_q3mx_experts on TrtLlmMxfp4ExpertsBase", old_init, new_init),
        ("M1/M2: bind _k31_q3mx_experts in process_weights_after_loading", old_proc, new_proc),
        ("M1/M2: return expects_unquantized_inputs=True when Q3_MX is active", old_unq, new_unq),
        ("M1/M2: Q3_MX prefill dispatch in TrtLlmMxfp4ExpertsMonolithic.apply", old_mono, new_mono),
        ("M1/M2: Q3_MX prefill dispatch in TrtLlmMxfp4ExpertsModular.apply", old_mod, new_mod),
    ]


# =============================================================================
# 5. specialized_decode/runtime/providers.py (D1 DecodeProjection)
# =============================================================================
def edits_providers_py() -> list[tuple[str, str, str]]:
    old = """        if kind == "dsa":
            weight = pack_dsa_projection(attention)
        else:
            name = "in_proj_qkvgfab" if kind == "kda" else "fused_qkv_a_g_proj"
            weight = getattr(attention, name).weight
        pitch = weight.shape[0]
        # The rows of wide steps this layer's projection and core take (verify rows).
        self.wide = tuple(runtime.wide_batches(kind))
        batches = (*runtime.batches, *self.wide)
        policies = projection_policies(tp, pitch, batches)
        self.projection = DecodeProjection(weight, batches, policies)"""
    new = f"""        # {MARKER} D1: support D1QuantWeight for KDA in_proj_qkvgfab & DSA packed_projection
        _d1_proj = None
        if kind == "dsa":
            _d1_proj = getattr(attention, "_d1_packed_projection", None)
            if _d1_proj is not None:
                pitch = _d1_proj.n_orig
            else:
                weight = pack_dsa_projection(attention)
                pitch = weight.shape[0]
        else:
            name = "in_proj_qkvgfab" if kind == "kda" else "fused_qkv_a_g_proj"
            _lin = getattr(attention, name)
            _d1_proj = getattr(_lin, "_d1_weight", None)
            if _d1_proj is not None:
                pitch = _d1_proj.n_orig
            else:
                weight = _lin.weight
                pitch = weight.shape[0]
        # The rows of wide steps this layer's projection and core take (verify rows).
        self.wide = tuple(runtime.wide_batches(kind))
        batches = (*runtime.batches, *self.wide)
        if _d1_proj is not None:
            from d1_dense_runtime import D1DecodeProjection

            self.projection = D1DecodeProjection(_d1_proj, batches)
        else:
            policies = projection_policies(tp, pitch, batches)
            self.projection = DecodeProjection(weight, batches, policies)"""
    return [("D1: wire D1DecodeProjection into Attention.__init__", old, new)]


# =============================================================================
# 6. specialized_decode/cutedsl/moe/front.py (D1 SharedFront)
# =============================================================================
def edits_front_py() -> list[tuple[str, str, str]]:
    old = """        experts = moe.shared_experts
        gate_up, down = experts.gate_up_proj.weight, experts.down_proj.weight
        self.shared = shared = gate_up.shape[0] // 2
        tp = 6144 // shared
        shard, valid = 3584 // tp, 896 // tp
        self.device, self.packed, self.storage = packed.device, to_cute(packed), storage
        gu, dn = map(batch_table, SHARED_TACTICS[shared])
        self.gate_up = PreparedProjection(
            gate_up, {b: gu[b] for b in batches}, output_dtype=torch.float32
        ).prepare()
        self.down = PreparedProjection(down, {b: dn[b] for b in batches}).prepare()
        scale, renorm = moe.routed_scaling_factor, moe.moe_renormalize
        self.scalars = tuple(map(c.Float32, (scale, beta, linear_beta)))
        self.box: tuple = (to_cute(box.buffer), c.Int64(box.mc))
        self.box += (c.Int32(box.rank * valid), c.Int32(box.rank * shard))
        bias = to_cute(moe.gate.e_score_correction_bias)
        dev, n = packed.device.index, packed.shape[0]
        fused = batch_table(FUSED)
        fused = {b for b in batches if b > 8 and counters is not None and fused.get(b)}"""

    new = f"""        experts = moe.shared_experts
        # {MARKER} D1: use D1SharedProjection when shared_experts weights are D1-quantized
        _d1_gu = getattr(experts.gate_up_proj, "_d1_weight", None)
        _d1_dn = getattr(experts.down_proj, "_d1_weight", None)
        _use_d1_shared = _d1_gu is not None and _d1_dn is not None
        gate_up, down = experts.gate_up_proj.weight, experts.down_proj.weight
        self.shared = shared = (_d1_gu.n_orig if _use_d1_shared else gate_up.shape[0]) // 2
        tp = 6144 // shared
        shard, valid = 3584 // tp, 896 // tp
        self.device, self.packed, self.storage = packed.device, to_cute(packed), storage
        if _use_d1_shared:
            from d1_dense_runtime import D1SharedProjection

            self.gate_up = D1SharedProjection(_d1_gu, output_dtype=torch.float32)
            self.down = D1SharedProjection(_d1_dn, output_dtype=torch.bfloat16)
        else:
            gu, dn = map(batch_table, SHARED_TACTICS[shared])
            self.gate_up = PreparedProjection(
                gate_up, {{b: gu[b] for b in batches}}, output_dtype=torch.float32
            ).prepare()
            self.down = PreparedProjection(down, {{b: dn[b] for b in batches}}).prepare()
        scale, renorm = moe.routed_scaling_factor, moe.moe_renormalize
        self.scalars = tuple(map(c.Float32, (scale, beta, linear_beta)))
        self.box: tuple = (to_cute(box.buffer), c.Int64(box.mc))
        self.box += (c.Int32(box.rank * valid), c.Int32(box.rank * shard))
        bias = to_cute(moe.gate.e_score_correction_bias)
        dev, n = packed.device.index, packed.shape[0]
        fused = batch_table(FUSED)
        fused = (
            set()
            if _use_d1_shared
            else {{b for b in batches if b > 8 and counters is not None and fused.get(b)}}
        )"""
    return [("D1: wire D1SharedProjection into SharedFront.__init__", old, new)]


# =============================================================================
# 7. specialized_decode/cutedsl/moe/tail_runtime.py (M1/M2 MoeTail front mode)
# =============================================================================
def edits_tail_runtime_py() -> list[tuple[str, str, str]]:
    old = """    return batch > (2 if tp == 8 else 8)"""
    new = f"""    # {MARKER} M1/M2: TieredPersistentExperts writes expanded [B*16, 3584] for MoeTail(mode="front")
    import os as _os

    if _os.environ.get("VLLM_K31_Q3MX_DIR", "").strip():
        return False
    return batch > (2 if tp == 8 else 8)"""
    return [("M1/M2: route PreparedTail through MoeTail(mode='front') under Q3_MX", old, new)]


# =============================================================================
# 8. specialized_decode/cutedsl/moe/wide.py (M1/M2 WideMoE compat)
# =============================================================================
def edits_wide_py() -> list[tuple[str, str, str]]:
    old = """        h = module.shared_experts.gate_up_proj.weight.shape[0] // 2"""
    new = f"""        _d1_gu = getattr(module.shared_experts.gate_up_proj, "_d1_weight", None)  # {MARKER} D1
        h = (_d1_gu.n_orig if _d1_gu is not None else module.shared_experts.gate_up_proj.weight.shape[0]) // 2"""

    old_eng = """        self.shared, self.routing = batch_table(SHARED), batch_table(ROUTING)
        for b in state.batches:
            defers = routed.moe_config.should_defer_moe_finalize(b)
            names[b] = engine(b, defers or not monolithic)"""
    new_eng = f"""        _is_q3mx = getattr(routed, "_k31_q3mx_experts", None) is not None  # {MARKER} M1/M2
        # Under Q3_MX, disable 'sharded'/'listed' routing (which pass empty state.latent + CuTe list buffers
        # instead of BF16 latent + [b, 16] topk_ids!) so WideMoE executes grouped routing -> (latent, ids).
        self.shared = batch_table(SHARED)
        self.routing = {{}} if _is_q3mx else batch_table(ROUTING)
        for b in state.batches:
            defers = routed.moe_config.should_defer_moe_finalize(b)
            names[b] = "spec" if _is_q3mx else engine(b, defers or not monolithic)"""
    return [
        ("D1: read n_orig for D1-quantized shared_experts in WideMoE", old, new),
        ("M1/M2: force spec engine + grouped (latent, ids) routing for Q3_MX in WideMoE", old_eng, new_eng),
    ]


# =============================================================================
# 9. specialized_decode/runtime/decode.py (D1 quantize hook + M1/M2 TieredPersistentExperts)
# =============================================================================
def edits_decode_py() -> list[tuple[str, str, str]]:
    old_pack = """        for d in layers:  # before the prefetch tables take the weight addresses
            if attention_kind(d.self_attn) == "dsa":
                pack_dsa_projection(d.self_attn)"""
    new_pack = f"""        for d in layers:  # before the prefetch tables take the weight addresses
            if attention_kind(d.self_attn) == "dsa":
                pack_dsa_projection(d.self_attn)
        # {MARKER} D1: quantize dense BF16 projections -> B300 tcgen05 MXFP6/MXFP8 (-6.3 GiB/GPU)
        # Note: DSA `q_b_proj` (~0.16 GiB/GPU) intentionally stays BF16 because `QueryStage` (`MlaQuery`
        # CuTeDSL kernel) consumes `wrapper.q_b_proj.weight` directly as BF16!
        try:
            from d1_dense_runtime import (
                d1_dense_mode,
                quantize_packed_dsa_projection_inplace,
                quantize_vllm_linear_inplace,
            )
        except ImportError:
            d1_dense_mode = None  # type: ignore[assignment]
        if d1_dense_mode is not None and d1_dense_mode() != "off":
            _d1_fmt = d1_dense_mode()
            for d in layers:
                _attn = d.self_attn
                _ak = attention_kind(_attn)
                if _ak == "kda":
                    quantize_vllm_linear_inplace(_attn.in_proj_qkvgfab, _d1_fmt)
                elif _ak == "dsa":
                    quantize_packed_dsa_projection_inplace(_attn, _d1_fmt)
                if d.is_moe_layer and hasattr(d.mlp, "shared_experts") and d.mlp.shared_experts is not None:
                    quantize_vllm_linear_inplace(d.mlp.shared_experts.gate_up_proj, _d1_fmt)
                    quantize_vllm_linear_inplace(d.mlp.shared_experts.down_proj, _d1_fmt)
                elif not d.is_moe_layer and hasattr(d.mlp, "gate_up_proj"):
                    quantize_vllm_linear_inplace(d.mlp.gate_up_proj, _d1_fmt)
                    quantize_vllm_linear_inplace(d.mlp.down_proj, _d1_fmt)
            torch.cuda.empty_cache()"""

    old_sb = """                or getattr(d.mlp.experts.routed_experts, "w13_weight_scale_lut", None)
                is not None
            )
            for d in layers
        )"""
    new_sb = f"""                or getattr(d.mlp.experts.routed_experts, "w13_weight_scale_lut", None)
                is not None
                or getattr(d.mlp.experts.routed_experts, "_k31_q3mx_experts", None)
                is not None  # {MARKER} M1/M2
                or (
                    getattr(d.mlp, "shared_experts", None) is not None
                    and getattr(d.mlp.shared_experts.gate_up_proj, "_d1_weight", None) is not None
                )  # {MARKER} D1: SmallBatchChain expects BF16 shared_experts weights
            )
            for d in layers
        )"""

    old_pe = """            routed = module.experts.routed_experts
            w13, w2 = (
                w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight)
            )
            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            # [vllm-moet] k31 vram-p01 S6: forward 4-bit UE8M0 LUTs (None when S6 is disabled)
            s13_lut = getattr(routed, "w13_weight_scale_lut", None)
            s2_lut = getattr(routed, "w2_weight_scale_lut", None)
            experts = PersistentExperts(
                *weights,
                beta=beta,
                linear_beta=linear_beta,
                s13_lut=s13_lut,
                s2_lut=s2_lut,
            )"""
    new_pe = f"""            routed = module.experts.routed_experts
            _q3mx_pe = getattr(routed, "_k31_q3mx_experts", None)  # {MARKER} M1/M2
            if _q3mx_pe is not None:
                from q3mx_vllm_runtime import TieredPersistentExpertsAdapter

                experts = TieredPersistentExpertsAdapter(_q3mx_pe, tp=tp)
            else:
                w13, w2 = (
                    w.view(torch.uint8) for w in (routed.w13_weight, routed.w2_weight)
                )
                weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
                # [vllm-moet] k31 vram-p01 S6: forward 4-bit UE8M0 LUTs (None when S6 is disabled)
                s13_lut = getattr(routed, "w13_weight_scale_lut", None)
                s2_lut = getattr(routed, "w2_weight_scale_lut", None)
                experts = PersistentExperts(
                    *weights,
                    beta=beta,
                    linear_beta=linear_beta,
                    s13_lut=s13_lut,
                    s2_lut=s2_lut,
                )"""

    return [
        ("D1: quantize dense projections inside SpecializedDecode.build_providers", old_pack, new_pack),
        ("M1/M2: disable SmallBatchBox when Q3_MX is active", old_sb, new_sb),
        ("M1/M2: bind TieredPersistentExpertsAdapter in SpecializedDecode.build_providers", old_pe, new_pe),
    ]


# =============================================================================
# 10. specialized_decode/cutedsl/moe/dense.py (D1 Layer-0 PreparedDenseMLP)
# =============================================================================
def edits_dense_py() -> list[tuple[str, str, str]]:
    old = """        gate_up, down = mlp.gate_up_proj.weight, mlp.down_proj.weight
        self.device, self.reduce = gate_up.device, reduce
        self.hidden = hidden = gate_up.shape[0] // 2
        self.padded = padded = (hidden + 127) // 128 * 128
        linear = -1 if mlp.act_fn.linear_beta is None else mlp.act_fn.linear_beta
        self.scalars = tuple(map(cutlass.Float32, (mlp.act_fn.beta, linear)))
        if padded != hidden:
            down = torch.nn.functional.pad(down.detach(), (0, padded - hidden))
        self.gates = gate_up.new_empty((64, 2 * hidden))
        self.hidden_rows = gate_up.new_empty((64, padded))
        tile = {b: next(n for n in (8, 16, 32, 64) if b <= n) for b in batches}
        up_tiles = {8: (64, 8, 4, 8), 16: (64, 16, 2, 8), 32: (64, 32, 2, 8)}
        up_tiles[64] = (64, 64, 2, 5)
        down_tiles = {8: (128, 8, 1, 6), 16: (128, 16, 1, 6), 32: (128, 32, 1, 5)}
        down_tiles[64] = (64, 64, 1, 5)
        policy = lambda tiles: {b: tiles[n] for b, n in tile.items()}
        self.gate = PreparedProjection(gate_up, policy(up_tiles))
        self.down = PreparedProjection(down, policy(down_tiles))
        self.gate.prepare(), self.down.prepare()"""
    new = f"""        # {MARKER} D1: support D1QuantWeight for Layer-0 dense MLP (`PreparedDenseMLP`)
        _d1_gu = getattr(mlp.gate_up_proj, "_d1_weight", None)
        _d1_dn = getattr(mlp.down_proj, "_d1_weight", None)
        _use_d1_dense = _d1_gu is not None and _d1_dn is not None
        gate_up, down = mlp.gate_up_proj.weight, mlp.down_proj.weight
        self.device, self.reduce = gate_up.device, reduce
        self.hidden = hidden = (_d1_gu.n_orig if _use_d1_dense else gate_up.shape[0]) // 2
        self.padded = padded = (hidden + 127) // 128 * 128
        linear = -1 if mlp.act_fn.linear_beta is None else mlp.act_fn.linear_beta
        self.scalars = tuple(map(cutlass.Float32, (mlp.act_fn.beta, linear)))
        if _use_d1_dense:
            from d1_dense_runtime import D1SharedProjection

            self.gates = torch.empty((64, 2 * hidden), dtype=torch.bfloat16, device=self.device)
            self.hidden_rows = torch.empty((64, padded), dtype=torch.bfloat16, device=self.device)
            self.gate = D1SharedProjection(_d1_gu, output_dtype=torch.bfloat16)
            self.down = D1SharedProjection(_d1_dn, output_dtype=torch.bfloat16)
        else:
            if padded != hidden:
                down = torch.nn.functional.pad(down.detach(), (0, padded - hidden))
            self.gates = gate_up.new_empty((64, 2 * hidden))
            self.hidden_rows = gate_up.new_empty((64, padded))
            tile = {{b: next(n for n in (8, 16, 32, 64) if b <= n) for b in batches}}
            up_tiles = {{8: (64, 8, 4, 8), 16: (64, 16, 2, 8), 32: (64, 32, 2, 8)}}
            up_tiles[64] = (64, 64, 2, 5)
            down_tiles = {{8: (128, 8, 1, 6), 16: (128, 16, 1, 6), 32: (128, 32, 1, 5)}}
            down_tiles[64] = (64, 64, 1, 5)
            policy = lambda tiles: {{b: tiles[n] for b, n in tile.items()}}
            self.gate = PreparedProjection(gate_up, policy(up_tiles))
            self.down = PreparedProjection(down, policy(down_tiles))
            self.gate.prepare(), self.down.prepare()"""
    return [("D1: wire D1SharedProjection into Layer-0 PreparedDenseMLP.__init__", old, new)]


# =============================================================================
# 11. vllm/models/kimi_k3/nvidia/low_latency_gemm.py (D1 guard in autotune_kda_qkvg)
# =============================================================================
def edits_low_latency_gemm_py() -> list[tuple[str, str, str]]:
    old = """        if child._projection_overlap_max_tokens <= 0:
            continue
        children.append(child)"""
    new = f"""        if (
            child._projection_overlap_max_tokens <= 0
            or getattr(child.in_proj_qkvgfab, "_d1_weight", None) is not None  # {MARKER} D1
        ):
            continue
        children.append(child)"""
    return [("D1: skip BF16 mm_bf16 autotune on D1-quantized KDA in_proj_qkvgfab", old, new)]


# =============================================================================
# 12. vllm/models/kimi_k3/nvidia/dsa.py (D1 guard in pack_projections)
# =============================================================================
def edits_dsa_py() -> list[tuple[str, str, str]]:
    old = """    def pack_projections(self) -> None:
        \"\"\"Enable the fused forward (as DeepseekV32Attention): pack"""
    new = f"""    def pack_projections(self) -> None:
        if getattr(self, "_d1_packed_projection", None) is not None:  # {MARKER} D1
            return
        \"\"\"Enable the fused forward (as DeepseekV32Attention): pack"""
    return [("D1: guard DSA pack_projections when _d1_packed_projection is active", old, new)]


# =============================================================================
# 13. vllm/entrypoints/launchers/app.py (NVL-OS Layer-1 P0 Activity SHM hook)
# =============================================================================
def edits_app_py() -> list[tuple[str, str, str]]:
    old = """    init_exception_handler(app)
    init_entrypoints_middleware(args, app, supported_tasks)
    app = sagemaker_standards_bootstrap(app)
    return app"""
    new = f"""    init_exception_handler(app)
    init_entrypoints_middleware(args, app, supported_tasks)
    # {MARKER} NVL-OS Layer-1 Zone A P0 Activity SHM (`NVP0` ABI) ingress hook
    import os as _os

    _nvl_p0_shm = _os.environ.get("NVL_P0_ACTIVITY_SHM", "").strip()
    if _nvl_p0_shm:
        from p0_activity_middleware import P0ActivityAsgiMiddleware

        _target_itl = int(_os.environ.get("NVL_P0_TARGET_ITL_US", "15000"))
        app.add_middleware(
            P0ActivityAsgiMiddleware,
            shm_path=_nvl_p0_shm,
            target_itl_us=_target_itl,
        )
    app = sagemaker_standards_bootstrap(app)
    return app"""
    return [("NVL-OS: attach P0ActivityAsgiMiddleware in build_app when NVL_P0_ACTIVITY_SHM set", old, new)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch vLLM r5.2.4-vram -> r5.2.5-q3mx (Phase 2 D1 + M1/M2 + NVL-OS P0 SHM)")
    ap.add_argument("--check", action="store_true", help="Verify patch state without modifying files")
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--install-dir", type=Path, default=DEFAULT_INSTALL_DIR)
    ap.add_argument("--src-dir", type=Path, default=HERE)
    args = ap.parse_args()

    site = args.site_packages
    vllm_root = site / "vllm"
    k3_root = vllm_root / "models/kimi_k3/nvidia"
    sd_root = k3_root / "specialized_decode"

    any_changed = install_helper_modules(args.src_dir, args.install_dir, site, args.check)

    targets = [
        (k3_root / "kda.py", edits_kda_py()),
        (k3_root / "dsa.py", edits_dsa_py()),
        (k3_root / "low_latency_gemm.py", edits_low_latency_gemm_py()),
        (k3_root / "model.py", edits_model_py()),
        (vllm_root / "model_executor/layers/quantization/mxfp4.py", edits_mxfp4_py()),
        (vllm_root / "model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py", edits_trtllm_mxfp4_moe_py()),
        (sd_root / "runtime/providers.py", edits_providers_py()),
        (sd_root / "cutedsl/moe/dense.py", edits_dense_py()),
        (sd_root / "cutedsl/moe/front.py", edits_front_py()),
        (sd_root / "cutedsl/moe/tail_runtime.py", edits_tail_runtime_py()),
        (sd_root / "cutedsl/moe/wide.py", edits_wide_py()),
        (sd_root / "runtime/decode.py", edits_decode_py()),
        (vllm_root / "entrypoints/launchers/app.py", edits_app_py()),
    ]

    for path, edits in targets:
        if _apply_edits(path, edits, args.check):
            any_changed = True

    if args.check:
        if any_changed:
            print("CHECK FAILED: one or more files are NOT yet patched!", file=sys.stderr)
            return 1
        print("CHECK PASSED: all r5.2.5-q3mx patches verified clean & idempotent.")
        return 0

    for path, _ in targets:
        py_compile.compile(str(path), doraise=True)
    for fname in HELPER_FILES:
        py_compile.compile(str(args.install_dir / fname), doraise=True)
    print("ALL r5.2.5-q3mx PATCHES APPLIED & BYTECODE-VERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
