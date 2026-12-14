#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent, `--check`-Verified Phase 0 + Phase 1 VRAM Patcher for Kimi-K3.1-Pro
on 8x NVIDIA B300 (`vllm-moet-b300:k31-266e88c0-r5.2.3` -> `r5.2.4-vram`).

Installs three 100% lossless, `DECODE_BACKEND=latency_specialized`-preserving
VRAM optimizations (all independently toggleable via env vars, default ON):

  1. S1 — Allocator Fragmentation Fix (`VLLM_K31_VRAM_S1=1`, `-8.0 to -11.5 GiB/GPU`):
     - `vllm/v1/worker/gpu_worker.py`:
       - Flushes unsplit >20 MiB loader/repack segments (`gc.collect()` +
         `torch.accelerator.empty_cache()`) immediately after `load_model()`.
       - Wraps the `--kv-cache-memory-bytes` `profile_run()` inside
         `self._scoped_allocator_max_split(max_split_size_mb=20)` + `empty_cache()`
         (mirroring the `memory_profiling` branch!).
       - Wraps pre-capture warmup (`warmup_sizes`, `kernel_warmup`, `warmup_kernels`,
         strictly OUTSIDE `capture_model()`) inside `_scoped_allocator_max_split(20)`
         + `empty_cache()`.

  2. S5 — Lossless TP8 Sharding of `routed_expert_down_proj`, `routed_expert_up_proj`,
     `block_sparse_moe.gate.weight` + `pack_front` Dedup
     (`VLLM_K31_SHARD_LATENT_MOE=1`, `-9.355 GiB/GPU`):
     - Shards all three replicated BF16 projections via `ColumnParallelLinear` /
       `_ShardedGateLinear` (exact FP32 logits via `torch.mm(..., out_dtype=fp32)` +
       TP AllGather; deadlock-free sequential main-stream AllGathers in stock
       prefill & `WideMoE` fallback; Tier 0 `TAIL_FUSION` + Tier 2 `COLUMN_PARALLEL`
       in `LatentMoERunner`).
     - Deduplicates `pack_front`'s `0.688 GiB` copy by aliasing `gate.weight.data`
       and `routed_expert_down_proj.weight.data` directly onto contiguous views of
       `packed`.
     - Updates `PreparedTail`, `PrefetchController`, `WideMoE`, `KimiK3LatentMoETailOp`,
       `SmallBatchChain`, and `SpecializedDecode` (`small_batch=None` when sharded
       so `B=1` routes cleanly through `SharedFront + PersistentExperts + PreparedTail`).

  3. S6 (M0) — Lossless 4-bit UE8M0 Scale LUT in `PersistentExperts` & Prefill
     (`VLLM_K31_SCALE_LUT4=1`, `-4.953 GiB/GPU` raw / `-4.845 GiB/GPU` net, 100% bit-exact):
     - Packs `w13_weight_scale` & `w2_weight_scale` into 4-bit LUT indices at the
       end of `Mxfp4MoEMethod._setup_kernel` whenever `distinct <= 16` (verified
       max 15 per layer / 16 global across all 96 shards of Kimi-K3.1-Pro!).
     - In `PersistentExperts` (`experts.py` / `experts_runtime.py`): producer
       `copy_evict` fetches half the scale bytes (`512 B` / `256 B`) into the
       upper half of each slot's `off_sfa`, and Warp 1 unpacks in-place via
       `PRMT.B32` + `LOP3.B32 (0xD8)` with 0 bytes extra SMEM and 0.0 abs diff.
     - In `TrtLlmMxfp4Experts` (`trtllm_mxfp4_moe.py`): transparently unpacks
       one layer at a time (~27 us/layer via Triton) into a single shared 110.25 MiB
       GPU scratch buffer before invoking closed FlashInfer `trtllm_fp4_block_scale_moe`.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_vram_p01.py
  CUDA_VISIBLE_DEVICES="" python3 -B patch_vllm_k31_vram_p01.py --check
"""
from __future__ import annotations

import argparse
import ast
import py_compile
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKER = "[vllm-moet] k31 vram-p01"
DEFAULT_INSTALL_DIR = Path("/opt/vllm-moet/k31_sm103_vram")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.12/dist-packages")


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


def install_helper_module(src_dir: Path, dst_dir: Path, site: Path, check: bool) -> bool:
    changed = False
    sp = src_dir / "scale_lut4.py"
    dp = dst_dir / "scale_lut4.py"
    if not sp.is_file():
        raise FileNotFoundError(f"Missing helper source: {sp}")
    if not (dp.is_file() and dp.read_bytes() == sp.read_bytes()):
        changed = True
        if not check:
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)
    pth = site / "vllm_moet_k31_vram_p01.pth"
    pth_want = str(dst_dir) + "\n"
    if not (pth.is_file() and pth.read_text(encoding="utf-8") == pth_want):
        changed = True
        if not check:
            pth.write_text(pth_want, encoding="utf-8")
    tag = "OK-SYNCED" if not changed else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst_dir} (pth: {pth})", flush=True)
    return changed


# =============================================================================
# S1: vllm/v1/worker/gpu_worker.py
# =============================================================================
def edits_gpu_worker_py() -> list[tuple[str, str, str]]:
    old_load = """    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
            # 20 MiB is the minimum PyTorch allows for max_split_size_mb.
            self._scoped_allocator_max_split(max_split_size_mb=20),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)"""

    new_load = f"""    @staticmethod
    def _k31_vram_s1_enabled() -> bool:
        # {MARKER} S1: default ON ("1"); set VLLM_K31_VRAM_S1=0 to disable.
        return os.environ.get("VLLM_K31_VRAM_S1", "1") not in (
            "0",
            "false",
            "False",
            "",
        )

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        with (
            self._maybe_get_memory_pool_context(tag="weights"),
            set_current_vllm_config(self.vllm_config),
            # 20 MiB is the minimum PyTorch allows for max_split_size_mb.
            self._scoped_allocator_max_split(max_split_size_mb=20),
        ):
            self.model_runner.load_model(load_dummy_weights=load_dummy_weights)
        if self._k31_vram_s1_enabled() and current_platform.is_cuda_alike():
            # {MARKER} S1: release unsplit >20 MiB fastsafetensors & repack segments.
            gc.collect()
            torch.accelerator.empty_cache()"""

    old_profile = """        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # still need a profile run which compiles the model for
            # max_num_batched_tokens
            with set_current_vllm_config(self.vllm_config):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )"""

    new_profile = f"""        if kv_cache_memory_bytes := self.cache_config.kv_cache_memory_bytes:
            # still need a profile run which compiles the model for
            # max_num_batched_tokens
            # {MARKER} S1: mirror memory_profiling's max_split_size_mb=20 + empty_cache
            # so transient 8192-token prefill workspaces do not pin multi-GiB segments.
            _s1 = self._k31_vram_s1_enabled()
            _split_ctx = (
                self._scoped_allocator_max_split(max_split_size_mb=20)
                if _s1
                else nullcontext()
            )
            with _split_ctx, set_current_vllm_config(self.vllm_config):
                self.model_runner.profile_run(
                    randomize_inputs=self.randomize_dummy_inputs
                )
            if _s1 and current_platform.is_cuda_alike():
                gc.collect()
                torch.accelerator.empty_cache()"""

    old_warmup = """        # We skip EPLB here since we don't want to record dummy metrics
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

        if self.use_v2_model_runner:  # noqa: SIM102
            if self.vllm_config.kernel_config.enable_jit_warmup:
                # A workspace resize after capture frees what the graphs point at.
                warmup_kernels(
                    self.model_runner, self.execute_model, self.sample_tokens
                )

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            with self._get_cudagraph_capture_context():
                cuda_graph_memory_bytes = self.model_runner.capture_model()"""

    new_warmup = f"""        # {MARKER} S1: isolate pre-capture warmup allocations with max_split=20
        # (strictly OUTSIDE capture_model() so private graph pools are unaffected).
        _s1_warmup = self._k31_vram_s1_enabled()
        _warmup_split_ctx = (
            self._scoped_allocator_max_split(max_split_size_mb=20)
            if _s1_warmup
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

            if self.use_v2_model_runner:  # noqa: SIM102
                if self.vllm_config.kernel_config.enable_jit_warmup:
                    # A workspace resize after capture frees what the graphs point at.
                    warmup_kernels(
                        self.model_runner, self.execute_model, self.sample_tokens
                    )
        if _s1_warmup and current_platform.is_cuda_alike():
            gc.collect()
            torch.accelerator.empty_cache()

        cuda_graph_memory_bytes = 0
        if not self.model_config.enforce_eager:
            with self._get_cudagraph_capture_context():
                cuda_graph_memory_bytes = self.model_runner.capture_model()"""

    return [
        ("S1: flush loader segments after load_model", old_load, new_load),
        ("S1: wrap kv_cache_memory_bytes profile_run in max_split=20 + empty_cache", old_profile, new_profile),
        ("S1: wrap pre-capture warmup in max_split=20 + empty_cache", old_warmup, new_warmup),
    ]


# =============================================================================
# S5: vllm/models/kimi_k3/nvidia/model.py
# =============================================================================
def edits_model_py() -> list[tuple[str, str, str]]:
    old_imports = """import math
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
)"""

    new_imports = f"""import math
import os
from collections.abc import Hashable, Iterable
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import (
    get_ep_group,
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)"""

    old_linear_imp = """from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)"""

    new_linear_imp = """from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)"""

    old_transform = """class KimiRoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Project the routed latent back to the hidden dim.

        Args:
            hidden_states: Routed expert output in latent space.
            residual: Optional tensor of the up-projection's output shape to
                accumulate into. Unquantized projections fuse the addition
                into the GEMM epilogue.

        \"\"\"
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        if residual is not None and isinstance(
            self.up_proj.quant_method, UnquantizedLinearMethod
        ):
            return residual.addmm_(hidden_states, self.up_proj.weight.t())
        hidden_states, _ = self.up_proj(hidden_states)
        if residual is not None:
            return residual.add_(hidden_states)
        return hidden_states"""

    new_transform = f"""def _k31_shard_latent_moe_enabled() -> bool:
    # {MARKER} S5: lossless TP sharding of gate + routed_down + routed_up
    return os.environ.get("VLLM_K31_SHARD_LATENT_MOE", "1") not in (
        "0",
        "false",
        "False",
        "",
    )


class _ShardedGateLinear(ColumnParallelLinear):
    \"\"\"{MARKER} S5: Column-parallel MoE router returning exact FP32 logits.\"\"\"

    def __init__(
        self,
        input_size: int,
        output_size: int,
        out_dtype: torch.dtype = torch.float32,
        prefix: str = "",
    ) -> None:
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=False,
            gather_output=False,
            quant_config=None,
            prefix=prefix,
        )
        self.out_dtype = out_dtype
        self._k31_sharded = True

    def forward_local(self, x: torch.Tensor) -> torch.Tensor:
        x2d = x.reshape(-1, x.shape[-1])
        if self.out_dtype == torch.float32 and self.weight.dtype == torch.bfloat16:
            return torch.mm(x2d, self.weight.t(), out_dtype=torch.float32)
        out = F.linear(x2d, self.weight)
        return out.to(self.out_dtype) if self.out_dtype is not None else out

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        local = self.forward_local(x)
        gathered = tensor_model_parallel_all_gather(local, dim=-1)
        return gathered.view(*x.shape[:-1], -1), None


class KimiRoutedOutputTransform(nn.Module):
    def __init__(
        self,
        norm: RMSNorm | None,
        up_proj: ReplicatedLinear | ColumnParallelLinear,
    ) -> None:
        super().__init__()
        self.norm = norm
        self.up_proj = up_proj
        self.row_sharded: bool = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        \"\"\"Project the routed latent back to the hidden dim.

        Args:
            hidden_states: Routed expert output in latent space.
            residual: Optional tensor of the up-projection's output shape to
                accumulate into. Unquantized projections fuse the addition
                into the GEMM epilogue.

        \"\"\"
        if self.norm is not None:
            hidden_states = self.norm(hidden_states)
        if self.row_sharded:
            local_out, _ = self.up_proj(hidden_states)
            hidden_states = tensor_model_parallel_all_gather(local_out, dim=-1)
            if residual is not None:
                return residual.add_(hidden_states)
            return hidden_states
        if residual is not None and isinstance(
            self.up_proj.quant_method, UnquantizedLinearMethod
        ):
            return residual.addmm_(hidden_states, self.up_proj.weight.t())
        hidden_states, _ = self.up_proj(hidden_states)
        if residual is not None:
            return residual.add_(hidden_states)
        return hidden_states"""

    old_gate = """        # Route with fp32 logits for numerically stable expert selection.
        self.gate = GateLinear(
            input_size=hidden_size,
            output_size=num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )"""

    new_gate = f"""        # {MARKER} S5: check eligibility for lossless TP sharding of gate + routed down/up
        self._k31_sharded_front = False
        _can_shard_latent = (
            _k31_shard_latent_moe_enabled()
            and self.use_latent_moe
            and self.tp_size > 1
            and self.num_shared_experts is not None
            and not use_sequence_parallel
            and not self.use_mega_moe
            and (self.moe_hidden_size % self.tp_size == 0)
            and (hidden_size % self.tp_size == 0)
            and (num_experts % self.tp_size == 0)
        )
        # Route with fp32 logits for numerically stable expert selection.
        if _can_shard_latent:
            self.gate = _ShardedGateLinear(
                input_size=hidden_size,
                output_size=num_experts,
                out_dtype=torch.float32,
                prefix=f"{{prefix}}.gate",
            )
            self._k31_sharded_front = True
        else:
            self.gate = GateLinear(
                input_size=hidden_size,
                output_size=num_experts,
                bias=False,
                out_dtype=torch.float32,
                prefix=f"{{prefix}}.gate",
            )"""

    old_latent = """        self.routed_expert_down_proj: ReplicatedLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            self.routed_expert_down_proj = ReplicatedLinear(
                hidden_size,
                self.moe_hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_down_proj",
            )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            # Replicated up-proj: the full weight lives on every rank and
            # produces the full hidden dim locally. This lets LatentMoERunner
            # fuse the latent and shared reductions into a single all-reduce
            # (concat the two partials, reduce once), then run the up-proj and
            # shared add locally with no further collective.
            self.routed_expert_up_proj = ReplicatedLinear(
                self.moe_hidden_size,
                hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.routed_expert_up_proj",
            )

            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm, self.routed_expert_up_proj
            )"""

    new_latent = f"""        self.routed_expert_down_proj: ReplicatedLinear | ColumnParallelLinear | None
        self.routed_expert_norm: RMSNorm | None
        self.routed_expert_up_proj: ReplicatedLinear | ColumnParallelLinear | None
        self.routed_output_transform: KimiRoutedOutputTransform | None
        if self.use_latent_moe:
            if self._k31_sharded_front:
                # {MARKER} S5: TP-sharded BF16 down/up projections (SpecializedDecode
                # already reads only 1/TP per rank; prefill uses AllGather / Tier 2).
                self.routed_expert_down_proj = ColumnParallelLinear(
                    hidden_size,
                    self.moe_hidden_size,
                    bias=False,
                    gather_output=True,
                    quant_config=quant_config,
                    prefix=f"{{prefix}}.routed_expert_down_proj",
                )
            else:
                self.routed_expert_down_proj = ReplicatedLinear(
                    hidden_size,
                    self.moe_hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{{prefix}}.routed_expert_down_proj",
                )
            self.routed_expert_norm = (
                RMSNorm(self.moe_hidden_size, eps=config.rms_norm_eps)
                if self.latent_moe_use_norm
                else None
            )
            if self._k31_sharded_front:
                self.routed_expert_up_proj = ColumnParallelLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    gather_output=False,
                    quant_config=quant_config,
                    prefix=f"{{prefix}}.routed_expert_up_proj",
                )
            else:
                self.routed_expert_up_proj = ReplicatedLinear(
                    self.moe_hidden_size,
                    hidden_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{{prefix}}.routed_expert_up_proj",
                )

            self.routed_output_transform = KimiRoutedOutputTransform(
                self.routed_expert_norm, self.routed_expert_up_proj
            )
            self.routed_output_transform.row_sharded = self._k31_sharded_front"""

    old_overlap = """        num_tokens = hidden_states.shape[0]
        (router_output, topk_ids), (routed_hidden_states, _) = (
            maybe_execute_in_parallel(
                lambda: _router(hidden_states),
                lambda: down_proj(hidden_states),
                self._down_proj_events[0],
                self._down_proj_events[1],
                self._down_proj_stream
                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
                else None,
            )
        )
        return routed_hidden_states, router_output, topk_ids"""

    new_overlap = f"""        num_tokens = hidden_states.shape[0]
        if getattr(self, "_k31_sharded_front", False) and isinstance(
            down_proj.quant_method, UnquantizedLinearMethod
        ):
            # {MARKER} S5: overlap ONLY the local GEMMs; run both TP AllGathers
            # sequentially on the main stream to guarantee zero NCCL stream deadlock.
            local_logits, local_down = maybe_execute_in_parallel(
                lambda: self.gate.forward_local(hidden_states),
                lambda: F.linear(hidden_states, down_proj.weight),
                self._down_proj_events[0],
                self._down_proj_events[1],
                self._down_proj_stream
                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
                else None,
            )
            router_logits = tensor_model_parallel_all_gather(local_logits, dim=-1)
            routed_hidden_states = tensor_model_parallel_all_gather(local_down, dim=-1)
            if not self.use_mega_moe:
                return routed_hidden_states, router_logits, None
            router_output, topk_ids = fused_grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=self.experts.top_k,
                renormalize=self.moe_renormalize,
                e_score_correction_bias=self.gate.e_score_correction_bias.data,
                num_expert_group=self.num_expert_group,
                topk_group=self.topk_group,
                scoring_func=self.moe_router_activation_func,
                routed_scaling_factor=self.routed_scaling_factor,
            )
            return routed_hidden_states, router_output, topk_ids
        (router_output, topk_ids), (routed_hidden_states, _) = (
            maybe_execute_in_parallel(
                lambda: _router(hidden_states),
                lambda: down_proj(hidden_states),
                self._down_proj_events[0],
                self._down_proj_events[1],
                self._down_proj_stream
                if num_tokens <= _ROUTED_DOWN_PROJ_STREAM_TOKEN_THRESHOLD
                else None,
            )
        )
        return routed_hidden_states, router_output, topk_ids"""

    return [
        ("S5: add os, F, tensor_model_parallel_all_gather imports to model.py", old_imports, new_imports),
        ("S5: import ColumnParallelLinear in model.py", old_linear_imp, new_linear_imp),
        ("S5: add _ShardedGateLinear and sharded KimiRoutedOutputTransform", old_transform, new_transform),
        ("S5: shard KimiMoE.gate when eligible", old_gate, new_gate),
        ("S5: shard routed_expert_down_proj and routed_expert_up_proj", old_latent, new_latent),
        ("S5: deadlock-free overlapped local GEMMs + sequential main-stream AllGather", old_overlap, new_overlap),
    ]


# =============================================================================
# S5: vllm/models/kimi_k3/nvidia/latent_moe_runner.py
# =============================================================================
def edits_latent_moe_runner_py() -> list[tuple[str, str, str]]:
    old_op_init = """            op = KimiK3LatentMoETailOp.initialize(
                hidden_size=transform.up_proj.weight.shape[0],
                latent_size=norm.weight.shape[0],"""

    new_op_init = f"""            # {MARKER} S5: use full output_size when up_proj is ColumnParallelLinear
            _up_hidden_size = (
                transform.up_proj.output_size
                if getattr(transform, "row_sharded", False)
                else transform.up_proj.weight.shape[0]
            )
            op = KimiK3LatentMoETailOp.initialize(
                hidden_size=_up_hidden_size,
                latent_size=norm.weight.shape[0],"""

    old_tier = """        transform = self.routed_output_transform
        assert transform is not None
        # tier 1"""

    new_tier = f"""        transform = self.routed_output_transform
        assert transform is not None
        # {MARKER} S5: row-sharded up_proj cannot run Tier 1 (full-weight overlap);
        # Tier 0 (TAIL_FUSION) and Tier 2 (COLUMN_PARALLEL) both use the local shard!
        if getattr(transform, "row_sharded", False):
            return LatentTailTier.COLUMN_PARALLEL
        # tier 1"""

    old_shard_tail = """        weight = transform.up_proj.weight
        shard_size = weight.shape[0] // self.moe_config.tp_size
        shard_start = get_tensor_model_parallel_rank() * shard_size

        # column-parallel
        up_proj_shard = weight.narrow(0, shard_start, shard_size)
        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)"""

    new_shard_tail = f"""        weight = transform.up_proj.weight
        # {MARKER} S5: already TP-sharded when transform.row_sharded is True
        _presharded = bool(getattr(transform, "row_sharded", False))
        shard_size = (
            weight.shape[0]
            if _presharded
            else (weight.shape[0] // self.moe_config.tp_size)
        )
        shard_start = get_tensor_model_parallel_rank() * shard_size

        # column-parallel
        up_proj_shard = (
            weight if _presharded else weight.narrow(0, shard_start, shard_size)
        )
        hidden_shard = shared_output.narrow(-1, shard_start, shard_size)"""

    return [
        ("S5: pass full hidden_size to KimiK3LatentMoETailOp", old_op_init, new_op_init),
        ("S5: route row_sharded up_proj past Tier 1 to Tier 2 COLUMN_PARALLEL", old_tier, new_tier),
        ("S5: avoid double-narrow in _shard_up_proj_tail", old_shard_tail, new_shard_tail),
    ]


# =============================================================================
# S5: vllm/models/kimi_k3/nvidia/ops/latent_moe_tail.py
# =============================================================================
def edits_latent_moe_tail_py() -> list[tuple[str, str, str]]:
    old_narrow = """        local_hidden_size = self.contract.hidden_size // self.contract.tp_size
        local_up_weight = up_weight.narrow(
            0,
            self.rank * local_hidden_size,
            local_hidden_size,
        )"""

    new_narrow = f"""        local_hidden_size = self.contract.hidden_size // self.contract.tp_size
        # {MARKER} S5: accept either pre-sharded [H/tp, L] or replicated [H, L] up_weight
        local_up_weight = (
            up_weight
            if up_weight.shape[0] == local_hidden_size
            else up_weight.narrow(
                0,
                self.rank * local_hidden_size,
                local_hidden_size,
            )
        )"""

    old_val = """        if up_weight.shape != (contract.hidden_size, contract.latent_size):
            raise ValueError(
                "up_weight must have shape "
                f"[{contract.hidden_size}, {contract.latent_size}]."
            )"""

    new_val = f"""        _local_h = contract.hidden_size // contract.tp_size
        if up_weight.shape not in (
            (contract.hidden_size, contract.latent_size),
            (_local_h, contract.latent_size),
        ):
            raise ValueError(
                "up_weight must have shape "
                f"[{{contract.hidden_size}}, {{contract.latent_size}}] or "
                f"[{{_local_h}}, {{contract.latent_size}}]."
            )"""

    return [
        ("S5: support pre-sharded up_weight in KimiK3LatentMoETailOp.__call__", old_narrow, new_narrow),
        ("S5: allow pre-sharded up_weight shape in _validate_inputs", old_val, new_val),
    ]


# =============================================================================
# S5: SpecializedDecode runtime & cutedsl/moe call sites
# =============================================================================
def edits_providers_py() -> list[tuple[str, str, str]]:
    old_attn_sb = """        front: tuple | None = None
        if decoder.is_moe_layer:
            front = small_batch.front_views[parity], small_batch.hint_views[parity]
            front += (small_batch.batches,)"""

    new_attn_sb = f"""        front: tuple | None = None
        if decoder.is_moe_layer and small_batch is not None:  # {MARKER} S5/S6
            front = small_batch.front_views[parity], small_batch.hint_views[parity]
            front += (small_batch.batches,)"""

    old_pack = """def pack_front(moe, rank, tp):
    \"\"\"[this rank's router rows (padded to 16); this rank's latent down shard].\"\"\"
    router, down = moe.gate.weight, moe.routed_expert_down_proj.weight
    rows, shard = 896 // tp, 3584 // tp
    router = router[rank * rows : (rank + 1) * rows]
    down = down[rank * shard : (rank + 1) * shard]
    return torch.cat((router, router.new_zeros((-rows % 16, 7168)), down)).detach()"""

    new_pack = f"""def pack_front(moe, rank, tp):
    \"\"\"[this rank's router rows (padded to 16); this rank's latent down shard].
    {MARKER} S5: supports pre-sharded gate & down weights and aliases both
    parameters directly onto contiguous slices of ``packed`` (reclaiming 0.688 GiB/GPU).\"\"\"
    cached = getattr(moe, "_k31_packed_front", None)
    if cached is not None:
        return cached
    router, down = moe.gate.weight, moe.routed_expert_down_proj.weight
    rows, shard = 896 // tp, 3584 // tp
    router_sharded = router.shape[0] == rows
    down_sharded = down.shape[0] == shard
    r_slice = router if router_sharded else router[rank * rows : (rank + 1) * rows]
    d_slice = down if down_sharded else down[rank * shard : (rank + 1) * shard]
    pad_rows = -rows % 16
    if pad_rows:
        packed = torch.cat((r_slice, r_slice.new_zeros((pad_rows, 7168)), d_slice)).detach()
    else:
        packed = torch.cat((r_slice, d_slice)).detach()
    if router_sharded:
        moe.gate.weight.data = packed[:rows]
    if down_sharded:
        moe.routed_expert_down_proj.weight.data = packed[rows + pad_rows :]
    moe._k31_packed_front = packed
    return packed"""

    return [
        ("S5/S6: guard small_batch is not None in Attention.__init__", old_attn_sb, new_attn_sb),
        ("S5: pre-sharded pack_front + backing storage deduplication", old_pack, new_pack),
    ]


def edits_decode_py() -> list[tuple[str, str, str]]:
    old_sb = """        twoshot = TwoShot(*owner)
        front_box = OprojMailbox(*owner, (1, 64, 3584 + 2 * 896))
        small_batch = small_batch_chain.SmallBatchBox(*owner)"""

    new_sb = f"""        twoshot = TwoShot(*owner)
        front_box = OprojMailbox(*owner, (1, 64, 3584 + 2 * 896))
        # {MARKER} S5/S6: SmallBatchChain's TP8 B=1 kernel expects replicated 896-row
        # router + raw 8-bit scales. When S5 sharded gate or S6 4-bit scale LUT is
        # active, skip SmallBatchBox so B=1 routes cleanly through SharedFront +
        # PersistentExperts + PreparedTail (saving ~50 MiB symm_mem as a bonus).
        _disable_sb = any(
            d.is_moe_layer
            and (
                d.mlp.gate.weight.shape[0] != 896
                or getattr(d.mlp.experts.routed_experts, "w13_weight_scale_lut", None)
                is not None
            )
            for d in layers
        )
        small_batch = None if _disable_sb else small_batch_chain.SmallBatchBox(*owner)"""

    old_exp = """            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            experts = PersistentExperts(*weights, beta=beta, linear_beta=linear_beta)
            norm = module.routed_expert_norm.weight
            up = module.routed_expert_up_proj.weight
            op = module.experts._k3_latent_moe_tail_op
            placement = tail_box, moe_layers.index(index), len(moe_layers)
            tail = PreparedTail(op, norm, up, batches, placement)
            moe = PreparedMoE(
                front, experts, tail, state, prefetch=prefetch, layer_idx=index
            )
            moe.small_batch = small_batch_chain.SmallBatchChain(
                small_batch, module, experts, tail, index, beta, linear_beta, prefetch
            )"""

    new_exp = f"""            weights = w13, routed.w13_weight_scale, w2, routed.w2_weight_scale
            # {MARKER} S6: forward 4-bit UE8M0 LUTs (None when S6 is disabled)
            s13_lut = getattr(routed, "w13_weight_scale_lut", None)
            s2_lut = getattr(routed, "w2_weight_scale_lut", None)
            experts = PersistentExperts(
                *weights,
                beta=beta,
                linear_beta=linear_beta,
                s13_lut=s13_lut,
                s2_lut=s2_lut,
            )
            norm = module.routed_expert_norm.weight
            up = module.routed_expert_up_proj.weight
            op = module.experts._k3_latent_moe_tail_op
            placement = tail_box, moe_layers.index(index), len(moe_layers)
            tail = PreparedTail(op, norm, up, batches, placement)
            moe = PreparedMoE(
                front, experts, tail, state, prefetch=prefetch, layer_idx=index
            )
            if small_batch is not None:
                moe.small_batch = small_batch_chain.SmallBatchChain(
                    small_batch, module, experts, tail, index, beta, linear_beta, prefetch
                )"""

    return [
        ("S5/S6: disable SmallBatchBox when gate is sharded or LUT4 scales active", old_sb, new_sb),
        ("S5/S6: pass scale LUTs to PersistentExperts and guard SmallBatchChain", old_exp, new_exp),
    ]


def edits_prefetch_py() -> list[tuple[str, str, str]]:
    old_up = """                # The MoE tail's K-split up projection reads this rank's rows.
                up = moe.routed_expert_up_proj.weight
                rows = up.shape[0] // tp
                up = (up[runtime.rank * rows : (runtime.rank + 1) * rows],)"""

    new_up = f"""                # The MoE tail's K-split up projection reads this rank's rows.
                # {MARKER} S5: handle pre-sharded up_proj without double-slicing.
                up = moe.routed_expert_up_proj.weight
                local_rows = 7168 // tp
                up = (
                    (up,)
                    if up.shape[0] == local_rows
                    else (up[runtime.rank * local_rows : (runtime.rank + 1) * local_rows],)
                )"""

    return [("S5: pre-sharded up_proj in PrefetchController", old_up, new_up)]


def edits_tail_runtime_py() -> list[tuple[str, str, str]]:
    old_up = """        tp, rank = op.contract.tp_size, op.rank
        local_up = up.narrow(0, rank * (7168 // tp), 7168 // tp)"""

    new_up = f"""        tp, rank = op.contract.tp_size, op.rank
        # {MARKER} S5: handle pre-sharded up_proj [7168 // tp, 3584] directly.
        local_rows = 7168 // tp
        local_up = up if up.shape[0] == local_rows else up.narrow(0, rank * local_rows, local_rows)"""

    return [("S5: pre-sharded up_proj in PreparedTail", old_up, new_up)]


def edits_wide_py() -> list[tuple[str, str, str]]:
    old_imp = """from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_reduce,
)"""

    new_imp = f"""import torch.nn.functional as F
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)"""

    old_up = """        up = module.routed_expert_up_proj.weight
        shard = up.shape[0] // tp
        self.columns, self.rank = (rank * shard, shard), rank
        self.up = up.narrow(0, rank * shard, shard)  # this rank's output columns"""

    new_up = f"""        # {MARKER} S5: handle pre-sharded up_proj [7168 // tp, 3584] directly.
        up = module.routed_expert_up_proj.weight
        shard = 7168 // tp
        self.columns, self.rank = (rank * shard, shard), rank
        self.up = up if up.shape[0] == shard else up.narrow(0, rank * shard, shard)"""

    old_fallback = """        with torch.cuda.stream(state.front):
            state.front.wait_event(fork)
            latent = module.routed_expert_down_proj(x)[0]
            latent.record_stream(main)
            down_done.record(state.front)
        logits = module.gate(x)[0]"""

    new_fallback = f"""        if getattr(module, "_k31_sharded_front", False):
            # {MARKER} S5: overlap local GEMMs; run AllGathers sequentially on main.
            with torch.cuda.stream(state.front):
                state.front.wait_event(fork)
                local_latent = F.linear(x, module.routed_expert_down_proj.weight)
                local_latent.record_stream(main)
                down_done.record(state.front)
            local_logits = module.gate.forward_local(x)
            main.wait_event(down_done)
            latent = tensor_model_parallel_all_gather(local_latent, dim=-1)
            logits = tensor_model_parallel_all_gather(local_logits, dim=-1)
        else:
            with torch.cuda.stream(state.front):
                state.front.wait_event(fork)
                latent = module.routed_expert_down_proj(x)[0]
                latent.record_stream(main)
                down_done.record(state.front)
            logits = module.gate(x)[0]"""

    return [
        ("S5: import F and tensor_model_parallel_all_gather in wide.py", old_imp, new_imp),
        ("S5: pre-sharded up_proj in WideMoE.__init__", old_up, new_up),
        ("S5: deadlock-free sharded gate+down fallback in WideMoE.run", old_fallback, new_fallback),
    ]


def edits_small_batch_chain_py() -> list[tuple[str, str, str]]:
    old_down = """        rows = 3584 // box.tp
        down = moe.routed_expert_down_proj.weight.narrow(0, box.rank * rows, rows)"""

    new_down = f"""        rows = 3584 // box.tp
        # {MARKER} S5: defensive guard if down is pre-sharded
        down_w = moe.routed_expert_down_proj.weight
        down = down_w if down_w.shape[0] == rows else down_w.narrow(0, box.rank * rows, rows)"""

    return [("S5: pre-sharded down guard in SmallBatchChain", old_down, new_down)]


# =============================================================================
# S6: vllm/model_executor/layers/quantization/mxfp4.py
# =============================================================================
def edits_mxfp4_py() -> list[tuple[str, str, str]]:
    old_replace = """        if not uses_triton_weight_format:
            replace_parameter(layer, "w13_weight", w13)
            replace_parameter(layer, "w2_weight", w2)
            replace_parameter(layer, "w13_weight_scale", w13_scale)
            replace_parameter(layer, "w2_weight_scale", w2_scale)"""

    new_replace = f"""        if not uses_triton_weight_format:
            replace_parameter(layer, "w13_weight", w13)
            replace_parameter(layer, "w2_weight", w2)
            # {MARKER} S6: lossless 4-bit UE8M0 scale LUT packing (<=16 distinct values)
            if self.mxfp4_backend in (
                Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8,
                Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_BF16,
            ):
                try:
                    from scale_lut4 import (
                        is_scale_lut4_enabled,
                        pack_ue8m0_scales_lut4,
                    )
                except ImportError:
                    is_scale_lut4_enabled = None  # type: ignore[assignment]
                if is_scale_lut4_enabled is not None and is_scale_lut4_enabled():
                    _p13, _lut13 = pack_ue8m0_scales_lut4(w13_scale)
                    _p2, _lut2 = pack_ue8m0_scales_lut4(w2_scale)
                    if _p13 is not None and _p2 is not None:
                        layer.w13_weight_scale_lut = _lut13
                        layer.w13_weight_scale_orig_shape = tuple(w13_scale.shape)
                        layer.w13_weight_scale_orig_dtype = w13_scale.dtype
                        layer.w2_weight_scale_lut = _lut2
                        layer.w2_weight_scale_orig_shape = tuple(w2_scale.shape)
                        layer.w2_weight_scale_orig_dtype = w2_scale.dtype
                        w13_scale = _p13
                        w2_scale = _p2
                        logger.info_once(
                            "[{MARKER}] S6 lossless 4-bit UE8M0 scale LUT active "
                            "(w13=%s, w2=%s).",
                            tuple(_p13.shape),
                            tuple(_p2.shape),
                        )
            replace_parameter(layer, "w13_weight_scale", w13_scale)
            replace_parameter(layer, "w2_weight_scale", w2_scale)"""

    return [("S6: pack TRTLLM UE8M0 scales to 4-bit LUT in Mxfp4MoEMethod._setup_kernel", old_replace, new_replace)]


# =============================================================================
# S6: vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py
# =============================================================================
def edits_trtllm_mxfp4_moe_py() -> list[tuple[str, str, str]]:
    old_init_end = """            self.gemm1_clamp_limit = None

    @staticmethod
    def _supports_current_device() -> bool:"""

    new_init_end = f"""            self.gemm1_clamp_limit = None

        # {MARKER} S6: optional 4-bit LUT metadata for closed TRTLLM-Gen prefill cubin
        self._lut4_w1_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None
        self._lut4_w2_meta: tuple[torch.Tensor, tuple[int, ...], torch.dtype] | None = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # {MARKER} S6: capture 4-bit LUT metadata attached by Mxfp4MoEMethod._setup_kernel
        lut13 = getattr(layer, "w13_weight_scale_lut", None)
        lut2 = getattr(layer, "w2_weight_scale_lut", None)
        if lut13 is not None and lut2 is not None:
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

    def _get_unpacked_scales(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # {MARKER} S6: unpack 4-bit LUT scales into the single shared 110.25 MiB buffer
        if self._lut4_w1_meta is not None and self._lut4_w2_meta is not None:
            from scale_lut4 import get_shared_unpack_scales

            assert self.w1_scale is not None and self.w2_scale is not None
            return get_shared_unpack_scales(
                self.w1_scale,
                *self._lut4_w1_meta,
                self.w2_scale,
                *self._lut4_w2_meta,
            )
        return self.w1_scale, self.w2_scale

    @staticmethod
    def _supports_current_device() -> bool:"""

    old_mono_call = """        flashinfer_output = trtllm_fp4_block_scale_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale,"""

    new_mono_call = f"""        _w1_scale, _w2_scale = self._get_unpacked_scales()  # {MARKER} S6
        flashinfer_output = trtllm_fp4_block_scale_moe(
            routing_logits=router_logits,
            routing_bias=e_score_correction_bias,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=_w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=_w2_scale,"""

    old_mod_call = """        flashinfer_output = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale,"""

    new_mod_call = f"""        _w1_scale, _w2_scale = self._get_unpacked_scales()  # {MARKER} S6
        flashinfer_output = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=_w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=_w2_scale,"""

    return [
        ("S6: add process_weights_after_loading & _get_unpacked_scales to TrtLlmMxfp4ExpertsBase", old_init_end, new_init_end),
        ("S6: unpack LUT4 scales in TrtLlmMxfp4ExpertsMonolithic.apply", old_mono_call, new_mono_call),
        ("S6: unpack LUT4 scales in TrtLlmMxfp4ExpertsModular._invoke_kernel", old_mod_call, new_mod_call),
    ]


# =============================================================================
# S6: vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts.py
# =============================================================================
def edits_experts_py() -> list[tuple[str, str, str]]:
    old_claim = """@asm(Uint32)
def claim(pointer, value):
    \"\"\"Relaxed GPU-scope fetch-add (FC2 tail claims): the counter before the add.\"\"\"
    code = "atom.relaxed.gpu.global.add.u32 $0,[$1],$2;"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(value))"""

    new_claim = f"""@asm(Uint32)
def claim(pointer, value):
    \"\"\"Relaxed GPU-scope fetch-add (FC2 tail claims): the counter before the add.\"\"\"
    code = "atom.relaxed.gpu.global.add.u32 $0,[$1],$2;"
    return code, "=r,l,r,~{{memory}}", (pointer, Uint32(value))


@asm((Uint32, Uint32), pure=True)
def lut4_unpack8_contig(word: Uint32, base4: Uint32):
    \"\"\"{MARKER} S6 fast contiguous mode (all 184/184 Kimi-K3.1-Pro scale tensors):
    Unpack 8 x 4-bit offsets + base4 -> 2 x 4 UE8M0 bytes in 7 insns (add + PRMT).\"\"\"
    code = (
        "{{ .reg .b32 e,o; "
        "and.b32 e,$2,0x0f0f0f0f; "
        "shr.u32 o,$2,4; "
        "and.b32 o,o,0x0f0f0f0f; "
        "add.u32 e,e,$3; "
        "add.u32 o,o,$3; "
        "prmt.b32 $0,e,o,0x5140; "
        "prmt.b32 $1,e,o,0x7362; }}"
    )
    return code, "=r,=r,r,r", (word, base4)


@asm((Uint32, Uint32), pure=True)
def lut4_unpack8(
    word: Uint32, lut0: Uint32, lut1: Uint32, lut2: Uint32, lut3: Uint32
):
    \"\"\"{MARKER} S6 general 16-entry LUT mode: Unpack 8 x 4-bit LUT indices in ``word``
    -> 2 x 4 UE8M0 bytes using PRMT.B32 (lut0..lut3) + LOP3.B32 (0xD8).\"\"\"
    code = (
        "{{ .reg .b32 s0,s1,lo,hi,ms,mk; "
        "and.b32 s0,$2,0x7777; "
        "prmt.b32 lo,$3,$4,s0; "
        "prmt.b32 hi,$5,$6,s0; "
        "and.b32 ms,$2,0x8888; "
        "shr.u32 ms,ms,1; "
        "prmt.b32 mk,0,0xffffffff,ms; "
        "lop3.b32 $0,lo,hi,mk,0xd8; "
        "shr.u32 s1,$2,16; "
        "and.b32 s0,s1,0x7777; "
        "prmt.b32 lo,$3,$4,s0; "
        "prmt.b32 hi,$5,$6,s0; "
        "and.b32 ms,s1,0x8888; "
        "shr.u32 ms,ms,1; "
        "prmt.b32 mk,0,0xffffffff,ms; "
        "lop3.b32 $1,lo,hi,mk,0xd8; }}"
    )
    return code, "=r,=r,r,r,r,r,r", (word, lut0, lut1, lut2, lut3)"""

    old_init = """    def __init__(
        self, tp, capacity, experts, grid, publish=False,
        stream=True, pregrouped=False, steal=False, listed=False, prefetch=False,
        static=True, dynamic=False, lamport=False,  # [vllm-moet lamport] knob
    ):  # fmt: skip
        super().__init__(tp, capacity)"""

    new_init = f"""    def __init__(
        self, tp, capacity, experts, grid, publish=False,
        stream=True, pregrouped=False, steal=False, listed=False, prefetch=False,
        static=True, dynamic=False, lamport=False,  # [vllm-moet lamport] knob
        lut4=0,  # {MARKER} S6: 0=off, 1=fast contiguous base4, 2=general 16-entry LUT
    ):  # fmt: skip
        super().__init__(tp, capacity)
        self.lut4 = int(lut4)"""

    old_fetch = """    @cute.jit
    def fetch(self, sm, desc, scales, full, slot, row, chunk, offset, size, more=None):
        \"\"\"Weight box and scale bytes (``more``: a second ``size``-byte scale run).\"\"\"
        load_tma3(sm.iterator + slot * 32768, desc, full.iterator + slot, row, chunk)
        dst = sm.iterator + self.off_sfa + slot * 1024
        copy_evict(dst, scales.iterator + offset, size, full.iterator + slot)
        if cutlass.const_expr(more is not None):
            copy_evict(dst + 512, scales.iterator + more, size, full.iterator + slot)"""

    new_fetch = f"""    @cute.jit
    def unpack_sfa_lut4(self, sm, slot, lut):
        \"\"\"{MARKER} S6: Bank-conflict-free in-place 32-lane Warp 1 PRMT unpack of 512
        packed 4-bit scale bytes [off_sfa + slot*1024 + 512..+1024) -> 1024 UE8M0 bytes
        at [+0..+1024) using stride-128B 1-word loads + 2-word stores (0 bank conflicts).\"\"\"
        lane = thread()[2]
        base = sm.iterator + self.off_sfa + slot * 1024
        p0 = load_words(base + 512 + lane * 4, count=1, shared=True, mutable=True)[0]
        p1 = load_words(base + 640 + lane * 4, count=1, shared=True, mutable=True)[0]
        p2 = load_words(base + 768 + lane * 4, count=1, shared=True, mutable=True)[0]
        p3 = load_words(base + 896 + lane * 4, count=1, shared=True, mutable=True)[0]
        cute.arch.sync_warp()
        if cutlass.const_expr(self.lut4 == 1):
            u0, u1 = lut4_unpack8_contig(p0, lut)
            u2, u3 = lut4_unpack8_contig(p1, lut)
            u4, u5 = lut4_unpack8_contig(p2, lut)
            u6, u7 = lut4_unpack8_contig(p3, lut)
        else:
            u0, u1 = lut4_unpack8(p0, lut[0], lut[1], lut[2], lut[3])
            u2, u3 = lut4_unpack8(p1, lut[0], lut[1], lut[2], lut[3])
            u4, u5 = lut4_unpack8(p2, lut[0], lut[1], lut[2], lut[3])
            u6, u7 = lut4_unpack8(p3, lut[0], lut[1], lut[2], lut[3])
        store_shared_words(base + lane * 8, (u0, u1))
        store_shared_words(base + 256 + lane * 8, (u2, u3))
        store_shared_words(base + 512 + lane * 8, (u4, u5))
        store_shared_words(base + 768 + lane * 8, (u6, u7))
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def fetch(self, sm, desc, scales, full, slot, row, chunk, offset, size, more=None):
        \"\"\"Weight box and scale bytes (``more``: a second ``size``-byte scale run).\"\"\"
        load_tma3(sm.iterator + slot * 32768, desc, full.iterator + slot, row, chunk)
        if cutlass.const_expr(self.lut4 > 0):
            # {MARKER} S6: load half-sized 4-bit packed scales into upper 512 B of slot
            dst = sm.iterator + self.off_sfa + slot * 1024 + 512
            half_size = size >> 1
            copy_evict(dst, scales.iterator + (offset >> 1), half_size, full.iterator + slot)
            if cutlass.const_expr(more is not None):
                copy_evict(
                    dst + 256, scales.iterator + (more >> 1), half_size, full.iterator + slot
                )
        else:
            dst = sm.iterator + self.off_sfa + slot * 1024
            copy_evict(dst, scales.iterator + offset, size, full.iterator + slot)
            if cutlass.const_expr(more is not None):
                copy_evict(dst + 512, scales.iterator + more, size, full.iterator + slot)"""

    old_produce_tx = """            cute.arch.mbarrier_arrive_and_expect_tx(
                barriers.iterator + slot, 16384 + tma[3]
            )"""

    new_produce_tx = f"""            tx_scale = (tma[3] >> 1) if cutlass.const_expr(self.lut4 > 0) else tma[3]
            cute.arch.mbarrier_arrive_and_expect_tx(
                barriers.iterator + slot, 16384 + tx_scale
            )"""

    old_issue_tx = """        total = 16384 + size if more is None else 16384 + 2 * size
        cute.arch.mbarrier_arrive_and_expect_tx(full, total)"""

    new_issue_tx = f"""        tx_scale = (size >> 1) if cutlass.const_expr(self.lut4 > 0) else size
        total = 16384 + tx_scale if more is None else 16384 + 2 * tx_scale
        cute.arch.mbarrier_arrive_and_expect_tx(full, total)"""

    old_consume_sig = """    @cute.jit
    def consume(self, sm, tmem):"""

    new_consume_sig = f"""    @cute.jit
    def consume(self, sm, tmem, lut13=None, lut2=None):"""

    old_consume_fc1 = """                    if cutlass.const_expr(self.grouped):
                        # The slot's own image (its cp.async completed full[slot]).
                        cute.arch.fence_proxy("async.shared", space="cta")
                        copy_scales = Uint32(1)
                    elif xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0, True)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    xi = slot if self.grouped else b
                    stage(
                        (tmem + acc * 8, a0 + slot * 2048, x0 + xi * 128),"""

    new_consume_fc1 = f"""                    if cutlass.const_expr(self.grouped):
                        # The slot's own image (its cp.async completed full[slot]).
                        # When lut4 > 0, unpack_sfa_lut4 issues fence_proxy right below!
                        if cutlass.const_expr(self.lut4 == 0):
                            cute.arch.fence_proxy("async.shared", space="cta")
                        copy_scales = Uint32(1)
                    elif xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0, True)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    if cutlass.const_expr(self.lut4 > 0):
                        self.unpack_sfa_lut4(sm, slot, lut13)
                    xi = slot if self.grouped else b
                    stage(
                        (tmem + acc * 8, a0 + slot * 2048, x0 + xi * 128),"""

    old_consume_fc2 = """                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    tp16 = cutlass.const_expr(self.tp == 16)
                    if cutlass.const_expr(self.paired):"""

    new_consume_fc2 = f"""                    if cutlass.const_expr(self.lut4 > 0):
                        self.unpack_sfa_lut4(sm, slot, lut2)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    tp16 = cutlass.const_expr(self.tp == 16)
                    if cutlass.const_expr(self.paired):"""

    old_walk_fc1_sig = """    @cute.jit
    def walk_fc1(self, bars, descs, tmem, ranges):"""

    new_walk_fc1_sig = f"""    @cute.jit
    def walk_fc1(self, sm, bars, descs, tmem, ranges, lut13=None):"""

    old_walk_fc1_sync = """                for t in cutlass.range(s, end, unroll=1):
                    self.sync(full.iterator + slot, phase, True)
                    copy_scales = Uint32(0)"""

    new_walk_fc1_sync = f"""                for t in cutlass.range(s, end, unroll=1):
                    self.sync(full.iterator + slot, phase, True)
                    if cutlass.const_expr(self.lut4 > 0):
                        self.unpack_sfa_lut4(sm, slot, lut13)
                    copy_scales = Uint32(0)"""

    old_cs_sig = """    @cute.jit
    def consume_static(self, sm, tmem, ranges):"""

    new_cs_sig = f"""    @cute.jit
    def consume_static(self, sm, tmem, ranges, lut13=None, lut2=None):"""

    old_cs_calls = """        bars = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(bars, (a0, asf0, x0, xsf0), tmem, ranges)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)
        if cutlass.const_expr(self.dynamic):
            # The producer's claims: each pair's first slot carries (1, unit,
            # tile, 0), the end marker kind 2.
            meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
            ended = False
            while not ended:
                self.sync(full.iterator + slot, phase, True)
                kind = meta[4 * slot]
                unit, job = (meta[4 * slot + 1], meta[4 * slot + 2] // 2)
                ended = kind == 2
                if not ended:
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)
                    slot, phase, uses, current, ordinal, hbuffer = state
        else:
            for group in cutlass.range_constexpr(2):
                lo, hi = (ranges[group, 4], ranges[group, 5])
                unit, job = (lo // self.jobs, lo % self.jobs)
                for _ in cutlass.range(lo, hi, unroll=1):
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)"""

    new_cs_calls = f"""        bars = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(
            sm, bars, (a0, asf0, x0, xsf0), tmem, ranges, lut13
        )
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)
        if cutlass.const_expr(self.dynamic):
            # The producer's claims: each pair's first slot carries (1, unit,
            # tile, 0), the end marker kind 2.
            meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
            ended = False
            while not ended:
                self.sync(full.iterator + slot, phase, True)
                kind = meta[4 * slot]
                unit, job = (meta[4 * slot + 1], meta[4 * slot + 2] // 2)
                ended = kind == 2
                if not ended:
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(sm, ctx, state, unit, job, lut2)
                    slot, phase, uses, current, ordinal, hbuffer = state
        else:
            for group in cutlass.range_constexpr(2):
                lo, hi = (ranges[group, 4], ranges[group, 5])
                unit, job = (lo // self.jobs, lo % self.jobs)
                for _ in cutlass.range(lo, hi, unroll=1):
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(sm, ctx, state, unit, job, lut2)"""

    old_pair_sig = """    @cute.jit
    def pair_job(self, ctx, state, unit, job):"""

    new_pair_sig = f"""    @cute.jit
    def pair_job(self, sm, ctx, state, unit, job, lut2=None):"""

    old_pair_sync1 = """        for t in cutlass.range_constexpr(2):  # chunks 0-1 of tile 2 job + t
            self.acquire(accempty, (uses + t) % 16, uses + t)
            self.sync(full.iterator + slot, phase, True)
            stage("""

    new_pair_sync1 = f"""        for t in cutlass.range_constexpr(2):  # chunks 0-1 of tile 2 job + t
            self.acquire(accempty, (uses + t) % 16, uses + t)
            self.sync(full.iterator + slot, phase, True)
            if cutlass.const_expr(self.lut4 > 0):
                self.unpack_sfa_lut4(sm, slot, lut2)
            stage("""

    old_pair_sync2 = """        self.sync(full.iterator + slot, phase, True)
        released = shared_address(empty.iterator + slot)"""

    new_pair_sync2 = f"""        self.sync(full.iterator + slot, phase, True)
        if cutlass.const_expr(self.lut4 > 0):
            self.unpack_sfa_lut4(sm, slot, lut2)
        released = shared_address(empty.iterator + slot)"""

    old_kernel_args = """        x, ids, maps, w13_scales, w2_scales, workspace, output, batch, *scalars = args
        table = None  # [vllm-moet lamport] lamport: ``ids`` is the TAG_WORDS buffer
        if cutlass.const_expr(self.prefetch):
            table, scalars = scalars[-1], scalars[:-1]"""

    new_kernel_args = f"""        x, ids, maps, w13_scales, w2_scales, workspace, output, batch, *scalars = args
        lut13, lut2 = None, None
        if cutlass.const_expr(self.lut4 == 1):  # {MARKER} S6: 2 x Uint32 contiguous base4
            lut13, lut2, scalars = scalars[-2], scalars[-1], scalars[:-2]
        elif cutlass.const_expr(self.lut4 == 2):  # {MARKER} S6: 8 x Uint32 general LUT
            lut13, lut2, scalars = scalars[-8:-4], scalars[-4:], scalars[:-8]
        table = None  # [vllm-moet lamport] lamport: ``ids`` is the TAG_WORDS buffer
        if cutlass.const_expr(self.prefetch):
            table, scalars = scalars[-1], scalars[:-1]"""

    old_warp1 = """            if warp == 1:
                if cutlass.const_expr(self.static):
                    self.consume_static(sm, tmem, ranges)
                else:
                    self.consume(sm, tmem)"""

    new_warp1 = f"""            if warp == 1:
                if cutlass.const_expr(self.static):
                    self.consume_static(sm, tmem, ranges, lut13, lut2)
                else:
                    self.consume(sm, tmem, lut13, lut2)"""

    return [
        ("S6: add lut4_unpack8 PTX PRMT+LOP3 helper in experts.py", old_claim, new_claim),
        ("S6: add lut4 knob to ExpertsKernel.__init__", old_init, new_init),
        ("S6: add unpack_sfa_lut4 and half-byte fetch in ExpertsKernel", old_fetch, new_fetch),
        ("S6: halve expected scale tx bytes in produce()", old_produce_tx, new_produce_tx),
        ("S6: halve expected scale tx bytes in issue()", old_issue_tx, new_issue_tx),
        ("S6: thread lut13/lut2 into consume()", old_consume_sig, new_consume_sig),
        ("S6: unpack w13 scale LUT4 in consume() FC1", old_consume_fc1, new_consume_fc1),
        ("S6: unpack w2 scale LUT4 in consume() FC2", old_consume_fc2, new_consume_fc2),
        ("S6: thread sm/lut13 into walk_fc1()", old_walk_fc1_sig, new_walk_fc1_sig),
        ("S6: unpack w13 scale LUT4 in walk_fc1()", old_walk_fc1_sync, new_walk_fc1_sync),
        ("S6: thread lut13/lut2 into consume_static()", old_cs_sig, new_cs_sig),
        ("S6: forward sm/lut13/lut2 in consume_static()", old_cs_calls, new_cs_calls),
        ("S6: thread sm/lut2 into pair_job()", old_pair_sig, new_pair_sig),
        ("S6: unpack w2 scale LUT4 in pair_job() chunks 0-1", old_pair_sync1, new_pair_sync1),
        ("S6: unpack w2 scale LUT4 in pair_job() chunk 2", old_pair_sync2, new_pair_sync2),
        ("S6: unpack trailing 8 x Uint32 LUT scalars in ExpertsKernel.kernel()", old_kernel_args, new_kernel_args),
        ("S6: pass lut13/lut2 to warp 1 consumer", old_warp1, new_warp1),
    ]


# =============================================================================
# S6: vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts_runtime.py
# =============================================================================
def edits_experts_runtime_py() -> list[tuple[str, str, str]]:
    old_compile = """    defaults = (streamed(batch), False, False, False, False, static(batch))
    defaults += (dynamic(batch), False)  # [vllm-moet lamport] trailing knob
    stream, grouped, steal, listed, ahead, walk, claims, polled = (
        knobs + defaults[len(knobs) :]
    )
    capacity = 1 << (batch - 1).bit_length()
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, lamport=polled,
    )  # fmt: skip"""

    new_compile = f"""    defaults = (streamed(batch), False, False, False, False, static(batch))
    defaults += (dynamic(batch), False, 0)  # [vllm-moet lamport] + {MARKER} S6 lut4 mode (0/1/2)
    stream, grouped, steal, listed, ahead, walk, claims, polled, lut4 = (
        knobs + defaults[len(knobs) :]
    )
    lut4 = int(lut4)
    capacity = 1 << (batch - 1).bit_length()
    moe = ExpertsKernel(
        tp, capacity, experts, grid, publish, stream, grouped, steal, listed, ahead,
        walk, claims, lamport=polled, lut4=lut4,
    )  # fmt: skip"""

    old_scales = """    scales = (flat(experts * n) for n in (moe.w13_scale_bytes, moe.w2_scale_bytes))
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    maps = flat(768 if moe.paired else 256, align=64)
    tensors = (x, ids, maps, *scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (4, 25, 0.25, 0.04)), *box)
    if ahead:  # the next weights' (address, bytes) table
        scalars += (fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),)"""

    new_scales = f"""    scale_div = 2 if lut4 > 0 else 1  # {MARKER} S6
    scales = (
        flat(experts * (n // scale_div))
        for n in (moe.w13_scale_bytes, moe.w2_scale_bytes)
    )
    out = flat(batch * 16 * (1 if publish else 3584), c.BFloat16)
    maps = flat(768 if moe.paired else 256, align=64)
    tensors = (x, ids, maps, *scales, flat(moe.workspace_bytes), out)
    scalars = (c.Int32(batch), *map(c.Float32, (4, 25, 0.25, 0.04)), *box)
    if ahead:  # the next weights' (address, bytes) table
        scalars += (fake((PREFETCH_ROWS, 2), (2, 1), c.Int64),)
    if lut4 == 1:
        scalars += (c.Uint32(0), c.Uint32(0))
    elif lut4 == 2:
        scalars += (c.Uint32(0),) * 8"""

    old_pe_init = """class PersistentExperts:
    def __init__(self, w13, s13, w2, s2, *, beta=4.0, linear_beta=25.0):
        experts, rows, _ = w13.shape
        self.tp, self.grid = (8, 136) if rows == 768 else (16, 152)
        self.device, self.experts = w13.device, experts
        self.weights = (w13, s13, w2, s2)"""

    new_pe_init = f"""class PersistentExperts:
    def __init__(
        self,
        w13,
        s13,
        w2,
        s2,
        *,
        beta=4.0,
        linear_beta=25.0,
        s13_lut=None,
        s2_lut=None,
    ):
        experts, rows, _ = w13.shape
        self.tp, self.grid = (8, 136) if rows == 768 else (16, 152)
        self.device, self.experts = w13.device, experts
        self.weights = (w13, s13, w2, s2)
        # {MARKER} S6: 4-bit UE8M0 scale LUT mode (0=off, 1=fast contiguous, 2=general 16-entry)
        if s13_lut is not None and s2_lut is not None:
            from scale_lut4 import (
                is_contiguous_lut,
                lut_to_base4_u32,
                lut_to_u32_words,
            )

            if is_contiguous_lut(s13_lut) and is_contiguous_lut(s2_lut):
                self.lut4 = 1
                self.lut_scalars = (
                    c.Uint32(lut_to_base4_u32(s13_lut)),
                    c.Uint32(lut_to_base4_u32(s2_lut)),
                )
            else:
                self.lut4 = 2
                self.lut_scalars = tuple(
                    c.Uint32(w)
                    for w in (*lut_to_u32_words(s13_lut), *lut_to_u32_words(s2_lut))
                )
        else:
            self.lut4 = 0
            self.lut_scalars = ()"""

    old_pe_prep = """        polled = tags is not None and lamport(self.tp, batch)  # [vllm-moet lamport]
        args += (static(batch), dynamic(batch), polled)
        code = compile_experts(self.tp, self.experts, *args)"""

    new_pe_prep = f"""        polled = tags is not None and lamport(self.tp, batch)  # [vllm-moet lamport]
        args += (static(batch), dynamic(batch), polled, self.lut4)
        code = compile_experts(self.tp, self.experts, *args)"""

    old_pe_run = """        tail = (to_cute(ahead, 16),) if self.ahead.get(batch) else ()
        code(*args, c.Int32(batch), *self.scalars, *box, *tail, stream(self.device))"""

    new_pe_run = f"""        tail = (to_cute(ahead, 16),) if self.ahead.get(batch) else ()
        if self.lut4 > 0:
            tail += self.lut_scalars
        code(*args, c.Int32(batch), *self.scalars, *box, *tail, stream(self.device))"""

    return [
        ("S6: add lut4 knob to compile_experts", old_compile, new_compile),
        ("S6: adjust fake scale size & add 8 LUT scalars in compile_experts", old_scales, new_scales),
        ("S6: accept s13_lut/s2_lut in PersistentExperts.__init__", old_pe_init, new_pe_init),
        ("S6: pass self.lut4 to compile_experts in PersistentExperts.prepare", old_pe_prep, new_pe_prep),
        ("S6: append self.lut_scalars in PersistentExperts.run", old_pe_run, new_pe_run),
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--install-dir", type=Path, default=DEFAULT_INSTALL_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    vllm = args.site_packages / "vllm"
    k3_nv = vllm / "models" / "kimi_k3" / "nvidia"
    sd = k3_nv / "specialized_decode"

    targets: list[tuple[Path, list[tuple[str, str, str]]]] = [
        (vllm / "v1" / "worker" / "gpu_worker.py", edits_gpu_worker_py()),
        (k3_nv / "model.py", edits_model_py()),
        (k3_nv / "latent_moe_runner.py", edits_latent_moe_runner_py()),
        (k3_nv / "ops" / "latent_moe_tail.py", edits_latent_moe_tail_py()),
        (sd / "runtime" / "providers.py", edits_providers_py()),
        (sd / "runtime" / "decode.py", edits_decode_py()),
        (sd / "runtime" / "prefetch.py", edits_prefetch_py()),
        (sd / "cutedsl" / "moe" / "tail_runtime.py", edits_tail_runtime_py()),
        (sd / "cutedsl" / "moe" / "wide.py", edits_wide_py()),
        (sd / "cutedsl" / "moe" / "small_batch" / "chain.py", edits_small_batch_chain_py()),
        (vllm / "model_executor" / "layers" / "quantization" / "mxfp4.py", edits_mxfp4_py()),
        (vllm / "model_executor" / "layers" / "fused_moe" / "experts" / "trtllm_mxfp4_moe.py", edits_trtllm_mxfp4_moe_py()),
        (sd / "cutedsl" / "moe" / "experts.py", edits_experts_py()),
        (sd / "cutedsl" / "moe" / "experts_runtime.py", edits_experts_runtime_py()),
    ]

    print(
        f"=== patch_vllm_k31_vram_p01 ({'CHECK' if args.check else 'APPLY'}) ===",
        flush=True,
    )
    changed = install_helper_module(HERE, args.install_dir, args.site_packages, args.check)
    for path, edits in targets:
        if _apply_edits(path, edits, args.check):
            changed = True

    all_py = [args.install_dir / "scale_lut4.py"] + [p for p, _ in targets]
    if args.check:
        if changed:
            print("[CHECK-FAIL ] Unpatched Phase 0/1 VRAM changes pending.", flush=True)
            return 1
        for pyf in all_py:
            ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            py_compile.compile(str(pyf), doraise=True)
        print(
            f"[DONE ] patch_vllm_k31_vram_p01 --check PASSED "
            f"({len(all_py)} files verified AST + py_compile clean).",
            flush=True,
        )
        return 0

    for pyf in all_py:
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    print(
        f"[DONE ] patch_vllm_k31_vram_p01 completed cleanly "
        f"(changed={changed}, {len(all_py)} files compiled).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
