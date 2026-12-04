# SPDX-License-Identifier: Apache-2.0
"""EXL3 6-bpw dense Linear method for Qwen4-35B-A3B in vLLM.

Handles every quantizable dense Linear of Qwen4MoeForConditionalGeneration:
  - Unfused Linears (o_proj, out_proj, shared_expert.down_proj, lm_head, visual.attn.proj,
    visual.mlp.linear_fc1/fc2 with 4304<->4352 padding, visual.merger.linear_fc1/fc2,
    mtp.fc_embedding, mtp.fc_hidden, unfused indexer.index_qk_proj)
  - Fused multi-shard Linears (each shard keeps its exact exllamav3 trellis + suh + svh so
    Hadamard rotation basis parity with exllamav3 is 100% exact):
      * self_attn.qkv_proj       -> [q_proj, k_proj, v_proj] (+ [indexer.index_qk_proj] if fused)
      * linear_attn.in_proj_qkvz -> [in_proj_qkv, in_proj_z]
      * shared_expert.gate_up_proj -> [gate_proj, up_proj]
      * visual.blocks.N.attn.qkv -> [q_proj, k_proj, v_proj]
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .exl3_ckpt_qwen4 import Exl3LinearPayload, Exl3Qwen4Checkpoint
from .sm120_ext import get_dense_workspace, load_sm120_ext

_EXL3_EXT = None
_RECON_THRESHOLD = int(os.environ.get("VLLM_MOET_EXL3_RECON_THRESHOLD", "144"))
_INT8_PREFILL = os.environ.get("VLLM_MOET_EXL3_INT8_PREFILL", "1") != "0"
_INT8_MAX_K = float(os.environ.get("VLLM_MOET_EXL3_INT8_MAX_K", "5"))
_SM120_DENSE = os.environ.get("VLLM_MOET_QWEN4_SM120_DENSE", "1") != "0"
_SM120_DENSE_MAX_M = int(os.environ.get("VLLM_MOET_QWEN4_SM120_DENSE_MAX_M", "32"))
_SM120_DENSE_LD_MODE = int(os.environ.get("VLLM_MOET_QWEN4_SM120_DENSE_LD", "-1"))


def load_exl3_ext():
    global _EXL3_EXT
    if _EXL3_EXT is not None:
        return _EXL3_EXT
    repo = os.environ.get("VLLM_MOET_EXL3_REPO", "/opt/exllamav3")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    from exllamav3.ext import exllamav3_ext
    _EXL3_EXT = exllamav3_ext
    return _EXL3_EXT


# Map vLLM module prefix -> checkpoint key prefix
def _vllm_prefix_to_ckpt_base(prefix: str, num_trunk_layers: int = 40) -> str:
    # Qwen4ExpForConditionalGeneration prefixes:
    #   language_model.model.layers.L... -> model.language_model.layers.L...
    #   language_model.lm_head           -> lm_head
    #   model.visual.blocks.N...         -> model.visual.blocks.N...
    #   visual.blocks.N...               -> model.visual.blocks.N...
    #   MTP standalone draft: model.layers.40... -> mtp.layers.0..., model.fc_embedding -> mtp.fc_embedding
    p = prefix
    if p.startswith("language_model.model."):
        return "model.language_model." + p[len("language_model.model."):]
    if p == "language_model.lm_head" or p == "lm_head":
        return "lm_head"
    if p.startswith("model.visual."):
        return p
    if p.startswith("visual."):
        return "model." + p
    # Standalone MTP draft model remapping (vLLM uses mtp.layers.{40+idx} or model.layers.{40+idx})
    m = re.match(r"^(?:mtp|model)\.layers\.(\d+)\.(.*)$", p)
    if m:
        lid = int(m.group(1))
        if lid >= num_trunk_layers:
            return f"mtp.layers.{lid - num_trunk_layers}.{m.group(2)}"
        return f"model.language_model.layers.{lid}.{m.group(2)}"
    if p in ("model.fc_embedding", "model.fc_hidden", "mtp.fc_embedding", "mtp.fc_hidden"):
        return "mtp." + p.split(".", 1)[1]
    return p


def resolve_exl3_shard_keys(
    prefix: str,
    ckpt: Exl3Qwen4Checkpoint,
    output_partition_sizes: list[int],
    num_trunk_layers: int = 40,
) -> list[str] | None:
    """Return ordered list of exllamav3 checkpoint keys for a vLLM Linear `prefix`, or None if unquantized."""
    base = _vllm_prefix_to_ckpt_base(prefix, num_trunk_layers)

    # 1. Direct unfused key match
    if ckpt.has_linear(base):
        return [base]

    # 2. QSA qkv_proj (3 shards: q/k/v, or 4 shards when fused with indexer.index_qk_proj)
    if base.endswith(".self_attn.qkv_proj"):
        parent = base[:-len(".qkv_proj")]
        cands = [f"{parent}.q_proj", f"{parent}.k_proj", f"{parent}.v_proj"]
        if len(output_partition_sizes) == 4:
            cands.append(f"{parent}.indexer.index_qk_proj")
        if all(ckpt.has_linear(k) for k in cands):
            return cands

    # 3. GDN in_proj_qkvz -> [in_proj_qkv, in_proj_z]
    if base.endswith(".linear_attn.in_proj_qkvz"):
        parent = base[:-len(".in_proj_qkvz")]
        cands = [f"{parent}.in_proj_qkv", f"{parent}.in_proj_z"]
        if all(ckpt.has_linear(k) for k in cands):
            return cands

    # 4. Shared expert gate_up_proj -> [gate_proj, up_proj]
    if base.endswith(".shared_expert.gate_up_proj"):
        parent = base[:-len(".gate_up_proj")]
        cands = [f"{parent}.gate_proj", f"{parent}.up_proj"]
        if all(ckpt.has_linear(k) for k in cands):
            return cands

    # 5. Vision tower attn.qkv -> [q_proj, k_proj, v_proj]
    if ".visual.blocks." in base and base.endswith(".attn.qkv"):
        parent = base[:-len(".qkv")]
        cands = [f"{parent}.q_proj", f"{parent}.k_proj", f"{parent}.v_proj"]
        if all(ckpt.has_linear(k) for k in cands):
            return cands

    return None


@dataclass
class _Exl3ShardRunner:
    payload: Exl3LinearPayload
    bc: object          # exllamav3_ext.BC_LinearEXL3
    out_slice: int      # logical vLLM output width (may be < payload.out_features if padded, e.g. ViT 4304 vs 4352)
    in_slice: int       # logical vLLM input width (may be < payload.in_features if padded)
    xh_decode: torch.Tensor

    def forward_fp16(self, x_h: torch.Tensor, ext) -> torch.Tensor:
        """x_h: [M, in_slice] contiguous fp16 -> [M, out_slice] fp16."""
        M = x_h.shape[0]
        p = self.payload
        if self.in_slice < p.in_features:
            x_in = F.pad(x_h, (0, p.in_features - self.in_slice))
        else:
            x_in = x_h

        if M <= _RECON_THRESHOLD:
            y = torch.empty((M, p.out_features), dtype=torch.float16, device=x_in.device)
            self.bc.run(x_in, y)
        else:
            # Prefill: reconstruct + cuBLAS HGEMM (sliced for large vocab like lm_head)
            max_slice_n = 32768
            y = torch.empty((M, p.out_features), dtype=torch.float16, device=x_in.device)
            use_fused = (p.in_features % 128 == 0 and p.out_features % 128 == 0 and M >= 1024)
            if use_fused:
                xh = x_in
            else:
                xh = torch.empty_like(x_in)
                ext.had_r_128(x_in, xh, p.suh, None, 1.0)
            if p.out_features <= max_slice_n:
                w = torch.empty((p.in_features, p.out_features), dtype=torch.float16, device=x_in.device)
                if use_fused:
                    ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh, p.K, p.mcg, p.mul1, 0)
                else:
                    ext.reconstruct(w, p.trellis, p.K, p.mcg, p.mul1)
                ext.hgemm_recon(xh, w, y)
            else:
                w_buf = torch.empty((p.in_features * max_slice_n,), dtype=torch.float16, device=x_in.device)
                for n0 in range(0, p.out_features, max_slice_n):
                    n1 = min(n0 + max_slice_n, p.out_features)
                    w = w_buf[: p.in_features * (n1 - n0)].view(p.in_features, n1 - n0)
                    if use_fused:
                        ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh[n0:], p.K, p.mcg, p.mul1, n0)
                    else:
                        ext.reconstruct_slice(w, p.trellis, p.K, p.mcg, p.mul1, n0)
                    ext.hgemm_recon(xh, w, y[:, n0:n1])
            if not use_fused:
                ext.had_r_128(y, y, None, p.svh, 1.0)

        if self.out_slice < p.out_features:
            return y[:, : self.out_slice]
        return y


def build_exl3_linear_method_cls():
    """Lazily subclass vLLM's LinearMethodBase so this module can also be unit-tested without vLLM installed."""
    from vllm.model_executor.layers.linear import LinearMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    class Exl3Qwen4LinearMethod(LinearMethodBase):
        def __init__(self, quant_config, prefix: str, shard_keys: list[str]):
            self.quant_config = quant_config
            self.prefix = prefix
            self.shard_keys = shard_keys
            self._runners: list[_Exl3ShardRunner] = []
            self._ext = None
            self._sm120 = None
            self._sm120_ws = None
            self._fast_meta = None

        def create_weights(
            self,
            layer: torch.nn.Module,
            input_size_per_partition: int,
            output_partition_sizes: list[int],
            input_size: int,
            output_size: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ):
            # Register a zero-size dummy weight with a no-op weight_loader so AutoWeightsLoader
            # silently skips incoming BF16 shards (actual EXL3 weights are mmap-loaded in
            # process_weights_after_loading straight from the EXL3 checkpoint).
            self._in_size = input_size_per_partition
            self._out_sizes = list(output_partition_sizes)
            self._params_dtype = params_dtype

            def _noop_loader(param, loaded_weight, *args, **kwargs):
                return None

            dummy = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            set_weight_attrs(dummy, {"weight_loader": _noop_loader})
            layer.register_parameter("weight", dummy)

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            ckpt = self.quant_config.get_checkpoint()
            ext = load_exl3_ext()
            self._ext = ext
            self._runners = []

            payloads = []
            for key in self.shard_keys:
                cached = self.quant_config.get_cached_linear(key)
                if cached is not None:
                    payloads.append((key, cached, None))
                else:
                    payloads.append((key, None, ckpt.load_linear(key, dev)))

            total_vllm_out = sum(self._out_sizes)
            total_exl3_out = sum(
                (c.payload.out_features if c is not None else p.out_features)
                for _, c, p in payloads
            )
            if len(self._out_sizes) == len(payloads):
                out_slices = self._out_sizes
            elif total_exl3_out == total_vllm_out:
                out_slices = [
                    (c.payload.out_features if c is not None else p.out_features)
                    for _, c, p in payloads
                ]
            else:
                assert total_vllm_out % len(payloads) == 0, (
                    f"{self.prefix}: cannot split output {self._out_sizes} across {self.shard_keys}"
                )
                out_slices = [total_vllm_out // len(payloads)] * len(payloads)

            for (key, cached, p), out_sl in zip(payloads, out_slices):
                if cached is not None:
                    self._runners.append(cached)
                    continue
                assert p.in_features >= self._in_size and p.out_features >= out_sl, (
                    f"{self.prefix} -> {key}: EXL3 ({p.in_features},{p.out_features}) < vLLM ({self._in_size},{out_sl})"
                )
                xh_dec = torch.empty((1, p.in_features), dtype=torch.float16, device=dev)
                bc = ext.BC_LinearEXL3(p.trellis, p.suh, p.svh, p.K, None, p.mcg, p.mul1, xh_dec)
                runner = _Exl3ShardRunner(p, bc, out_sl, self._in_size, xh_dec)
                self._runners.append(runner)
                if key == "lm_head":
                    self.quant_config.cache_linear(key, runner)
                self.quant_config.account_dense_bytes(
                    p.trellis.numel() * 2 + p.suh.numel() * 2 + p.svh.numel() * 2
                )

            # Check eligibility for single-launch SM120 fused multi-shard BF16-native EXL3 dense kernel
            if _SM120_DENSE and 1 <= len(self._runners) <= 4:
                r0 = self._runners[0]
                K0 = int(round(r0.payload.K))
                ok = (
                    K0 in (6, 7)
                    and abs(r0.payload.K - K0) < 1e-6
                    and all(
                        r.payload.mul1
                        and abs(r.payload.K - K0) < 1e-6
                        and r.in_slice == r.payload.in_features
                        and r.out_slice == r.payload.out_features
                        and (r.payload.in_features % 128 == 0)
                        and (r.payload.out_features % 128 == 0)
                        for r in self._runners
                    )
                )
                if ok:
                    self._sm120 = load_sm120_ext()
                    self._sm120_ws = get_dense_workspace(dev)
                    b_ptrs = [r.payload.trellis.data_ptr() for r in self._runners]
                    suh_ptrs = [r.payload.suh.data_ptr() for r in self._runners]
                    svh_ptrs = [r.payload.svh.data_ptr() for r in self._runners]
                    out_w = [r.payload.out_features for r in self._runners]
                    tot_out = sum(out_w)
                    # lm_head (N>=65536): M<=2 uses SM120 scalar (1683 GB/s), M>=3 uses HMMA exl3_gemm;
                    # all trunk/MTP dense Linears use SM120 HMMA.16816 + L2EF fused multi-shard up to M<=32!
                    max_m = 2 if tot_out >= 65536 else _SM120_DENSE_MAX_M
                    self._fast_meta = (b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, max_m)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            orig_shape = x.shape[:-1]
            orig_dtype = x.dtype
            x2d = x.reshape(-1, x.shape[-1])
            M = x2d.shape[0]

            # Fast path: single-launch SM120 fused multi-shard BF16-native EXL3 GEMV/GEMM
            fm = self._fast_meta
            if fm is not None and orig_dtype == torch.bfloat16 and 0 < M <= fm[6]:
                b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, _ = fm
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                counters, partials = self._sm120_ws
                self._sm120.qwen4_exl3_dense_bf16(
                    xc, y2d, b_ptrs, suh_ptrs, svh_ptrs, out_w,
                    counters, partials, K0, 0, _SM120_DENSE_LD_MODE,
                )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            x_h = x2d.to(torch.float16).contiguous()
            ext = self._ext
            if len(self._runners) == 1:
                y_h = self._runners[0].forward_fp16(x_h, ext)
            else:
                parts = [r.forward_fp16(x_h, ext) for r in self._runners]
                y_h = torch.cat(parts, dim=-1)
            y = y_h.to(orig_dtype).reshape(*orig_shape, -1)
            if bias is not None:
                y = y + bias
            return y

    return Exl3Qwen4LinearMethod
