# SPDX-License-Identifier: Apache-2.0
"""EXL3 7/6-bpw SM120 dense Linear + LMHead + Vision + UVA CPU Embedding methods for NemoChonk-Nano.

Uses:
  - SM120 8-warp HMMA.16816 + L2::evict_first fused multi-shard BF16 kernel (`qwen4_exl3_dense_bf16`)
    for decode (M <= 32, K in {6, 7}, any 1..4 shards, any 128-aligned K/N).
  - `exllamav3_ext` fused `reconstruct_had_slice` + `hgemm_recon` for prefill (M > 32, sliced at 32K
    cols for 262K `lm_head`).
  - Zero-VRAM pinned Host-RAM UVA `embed_tokens_uva_bf16` for `[262144, 3072]` BF16 `tok_embeddings`
    (saves 1.50 GiB VRAM at < 1.5 us/token over PCIe Gen5, 100% CUDA-graph safe).
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .exl3_nano_ckpt import Exl3LinearPayload, Exl3NanoCheckpoint

_EXL3_EXT = None
_SM120_EXT = None
_UVA_EXT = None
_DENSE_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_DENSE_SASS_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_CKPT_CACHE: dict[str, Exl3NanoCheckpoint] = {}
_VLLM_TO_CKPT_CACHE: dict[str, dict[str, str]] = {}
_SHARED_RUNNERS: dict[tuple[int, str], Any] = {}

_SM120_DENSE = os.environ.get("VLLM_MOET_NANO_SM120_DENSE", "1") != "0"
_SM120_DENSE_MAX_M = int(os.environ.get("VLLM_MOET_NANO_SM120_DENSE_MAX_M", "32"))
_SM120_SASS_K7 = os.environ.get("VLLM_MOET_NANO_SASS_K7", "1") != "0"
_RECON_THRESHOLD = int(os.environ.get("VLLM_MOET_EXL3_RECON_THRESHOLD", "144"))


def _default_sass_cubin_dir() -> str:
    env_d = os.environ.get("VLLM_MOET_NANO_SASS_DIR", "").strip()
    if env_d and os.path.isdir(env_d):
        return env_d
    local = Path(__file__).resolve().parent / "sass"
    if local.is_dir():
        return str(local)
    return "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/sass"


def get_dense_sass_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if device not in _DENSE_SASS_WS:
        a_had = torch.empty((4 * 16 * 4096,), dtype=torch.float16, device=device)
        c_buf = torch.empty((16 * 24576,), dtype=torch.float16, device=device)
        _DENSE_SASS_WS[device] = (a_had, c_buf)
    return _DENSE_SASS_WS[device]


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


def load_sm120_dense_ext():
    global _SM120_EXT
    if _SM120_EXT is not None:
        return _SM120_EXT
    so_path = os.environ.get(
        "VLLM_MOET_QWEN4_EXL3_SO",
        "/opt/vllm-moet/qwen4_sm120/exl3_vllm/build/vllm_moet_qwen4_exl3_sm120.so",
    )
    assert os.path.isfile(so_path), f"Missing SM120 EXL3 dense .so: {so_path}"
    spec = importlib.util.spec_from_file_location("vllm_moet_qwen4_exl3_sm120", so_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _SM120_EXT = mod
    return _SM120_EXT


def load_uva_embed_ext():
    global _UVA_EXT
    if _UVA_EXT is not None:
        return _UVA_EXT
    build_dir = os.environ.get("VLLM_MOET_NANO_1GPU_BUILD_DIR", "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build")
    prebuilt = os.path.join(build_dir, "vllm_moet_nano_uva_embed.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_nano_uva_embed", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _UVA_EXT = mod
        return _UVA_EXT
    from torch.utils.cpp_extension import load
    os.makedirs(build_dir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nano_uva_embed.cu")
    _UVA_EXT = load(
        name="vllm_moet_nano_uva_embed",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-lineinfo"],
    )
    return _UVA_EXT


def get_dense_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _DENSE_WS.get(device)
    if ws is not None:
        return ws
    # Supports up to M=32 (4 chunks of 8), 2048 N-blocks (262K cols), split-K up to 16
    # Nano wqkv_gate has total_n=18432 -> 144 N-blocks @ ksplit=4 -> 4*144*4*8*128 = 2.36M floats (< 8.39M!)
    max_ctr = 4 * 2048
    max_part = 4 * 160 * 16 * 8 * 128  # 10.49M floats = 40 MiB
    counters = torch.zeros((max_ctr,), dtype=torch.int32, device=device)
    partials = torch.empty((max_part,), dtype=torch.float32, device=device)
    _DENSE_WS[device] = (counters, partials)
    return counters, partials


def get_nano_exl3_ckpt() -> Exl3NanoCheckpoint | None:
    d = os.environ.get("VLLM_MOET_NANO_EXL3_CKPT", "").strip()
    if not d:
        return None
    if d not in _CKPT_CACHE:
        _CKPT_CACHE[d] = Exl3NanoCheckpoint(d)
    return _CKPT_CACHE[d]


def _get_vllm_to_ckpt_map(ckpt: Exl3NanoCheckpoint) -> dict[str, str]:
    if ckpt.dir in _VLLM_TO_CKPT_CACHE:
        return _VLLM_TO_CKPT_CACHE[ckpt.dir]
    from vllm.models.mistral.common.layer_pattern import blocks_of_sublayers
    from vllm.models.mistral.mistral_large5.nvidia.model import map_ml5_weight_name
    from vllm.models.mistral.mistral_large5.nvidia.mtp import map_ml5_mtp_weight_name

    # Locate params.json from VLLM_MOET_NANO_MODEL_DIR or /model
    params_path = None
    for cand in (
        os.environ.get("VLLM_MOET_NANO_MODEL_DIR", ""),
        "/model",
        ckpt.dir,
    ):
        if cand and os.path.isfile(os.path.join(cand, "params.json")):
            params_path = os.path.join(cand, "params.json")
            break
    assert params_path is not None, "Could not locate params.json for NemoChonk-Nano EXL3 key mapping"
    params = json.loads(open(params_path, encoding="utf-8").read())
    sb = blocks_of_sublayers(params["hybrid_layer_pattern"])
    n_blocks = max(sb) + 1  # 40

    m: dict[str, str] = {}
    for k in ckpt.linear_keys:
        if k.startswith("layers."):
            mapped = map_ml5_weight_name(k + ".weight", sb)
            if mapped and mapped.endswith(".weight"):
                m[mapped[:-7]] = k
        elif k.startswith("mtp_"):
            mapped = map_ml5_mtp_weight_name(k + ".weight", n_blocks, latent_moe_shortcut=True)
            if mapped and mapped.endswith(".weight"):
                m[mapped[:-7]] = k
        elif k == "output":
            m["lm_head"] = "output"
        else:
            # Vision keys keep exact checkpoint names
            m[k] = k
    _VLLM_TO_CKPT_CACHE[ckpt.dir] = m
    return m


def resolve_nano_exl3_shards(prefix: str, ckpt: Exl3NanoCheckpoint) -> list[str] | None:
    """Map vLLM module prefix -> ordered list of EXL3 checkpoint shard keys, or None if unquantized."""
    vmap = _get_vllm_to_ckpt_map(ckpt)

    # Normalize language_model. prefix -> model. / lm_head
    norm = prefix
    if norm.startswith("language_model."):
        norm = norm[len("language_model."):]

    # 1. Direct unfused match (o_proj, indexer.wq_b, shared_experts.w1/w2, mlp.w1/w2, lm_head, eagle_linear, patch_merger, adapter)
    if norm in vmap:
        return [vmap[norm]]

    # 2. GDP wqkv_gate -> [wq, wk, wv, wo_gate]
    if norm.endswith(".self_attn.wqkv_gate"):
        parent = norm[: -len(".wqkv_gate")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv", f"{parent}.wo_gate"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    # 3. DSA & MTP qkv_proj -> [wq, wk, wv]
    if norm.endswith(".self_attn.qkv_proj"):
        parent = norm[: -len(".qkv_proj")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    # 4. Pixtral Vision attention.wqkv -> [wq, wk, wv], attention.wo -> [wo]
    if norm.endswith(".attention.wqkv"):
        parent = norm[: -len(".wqkv")]
        cands = [f"{parent}.wq", f"{parent}.wk", f"{parent}.wv"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    # 5. Pixtral Vision feed_forward.w13 -> [w1, w3]
    if norm.endswith(".feed_forward.w13"):
        parent = norm[: -len(".w13")]
        cands = [f"{parent}.w1", f"{parent}.w3"]
        if all(c in vmap for c in cands):
            return [vmap[c] for c in cands]

    return None


@dataclass
class _Exl3ShardRunner:
    payload: Exl3LinearPayload
    bc: object

    def forward_bf16(self, x_bf: torch.Tensor, ext) -> torch.Tensor:
        """Pure-BF16 prefill/medium-M path: reconstruct EXL3 weights (|w|<<65504) -> BF16 -> cuBLAS BF16 GEMM.
        Avoids ALL FP16 activation/output overflow on high-dynamic-range clamped_relu2 & Pixtral Vision inputs!"""
        M = x_bf.shape[0]
        p = self.payload
        max_slice_n = 16384
        if p.out_features <= max_slice_n:
            w = torch.empty((p.in_features, p.out_features), dtype=torch.float16, device=x_bf.device)
            ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh, p.K, p.mcg, p.mul1, 0)
            return torch.mm(x_bf, w.to(torch.bfloat16))
        y = torch.empty((M, p.out_features), dtype=torch.bfloat16, device=x_bf.device)
        w_buf = torch.empty((p.in_features * max_slice_n,), dtype=torch.float16, device=x_bf.device)
        for n0 in range(0, p.out_features, max_slice_n):
            n1 = min(n0 + max_slice_n, p.out_features)
            w = w_buf[: p.in_features * (n1 - n0)].view(p.in_features, n1 - n0)
            ext.reconstruct_had_slice(w, p.trellis, p.suh, p.svh[n0:], p.K, p.mcg, p.mul1, n0)
            torch.mm(x_bf, w.to(torch.bfloat16), out=y[:, n0:n1])
        return y


def build_exl3_nano_linear_method(ckpt: Exl3NanoCheckpoint, prefix: str, shard_keys: list[str]):
    from vllm.model_executor.layers.linear import LinearMethodBase, RowParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.utils import set_weight_attrs

    class Exl3NanoLinearMethod(LinearMethodBase):
        def __init__(self):
            self.ckpt = ckpt
            self.prefix = prefix
            self.shard_keys = shard_keys
            self._runners: list[_Exl3ShardRunner] = []
            self._ext = None
            self._sm120 = None
            self._ws = None
            self._fast_meta = None
            self._sass_k7_meta = None
            self._in_size = 0
            self._out_sizes: list[int] = []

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
            self._in_size = int(input_size_per_partition)
            self._out_sizes = [int(x) for x in output_partition_sizes]

            def _noop_loader(param, loaded_weight, *args, **kwargs):
                return None

            dummy = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            set_weight_attrs(dummy, {"weight_loader": _noop_loader})
            layer.register_parameter("weight", dummy)

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            ext = load_exl3_ext()
            self._ext = ext
            self._runners = []

            tp_size = int(getattr(layer, "tp_size", 1))
            tp_rank = int(getattr(layer, "tp_rank", 0))
            is_row = isinstance(layer, RowParallelLinear)
            is_lm_head = isinstance(layer, ParallelLMHead)

            for s_idx, key in enumerate(self.shard_keys):
                cache_k = (dev.index or 0, f"{key}:tp{tp_size}r{tp_rank}")
                if is_lm_head and cache_k in _SHARED_RUNNERS:
                    self._runners.append(_SHARED_RUNNERS[cache_k])
                    continue

                in_sl = None
                out_sl = None
                tr_shape = self.ckpt._header(self.ckpt._wm[f"{key}.trellis"])[0][f"{key}.trellis"]["shape"]
                full_in = int(tr_shape[0]) * 16
                full_out = int(tr_shape[1]) * 16
                if is_lm_head and tp_size > 1:
                    si = layer.shard_indices
                    out_sl = (int(si.org_vocab_start_index), int(si.org_vocab_end_index))
                elif is_row and self._in_size < full_in:
                    i0 = tp_rank * self._in_size
                    in_sl = (i0, i0 + self._in_size)
                elif (not is_row) and tp_size > 1:
                    # Respect exact per-shard partition size (e.g. DSA n_kv_heads=1 replicates wk/wv!)
                    want_out = self._out_sizes[s_idx] if len(self._out_sizes) == len(self.shard_keys) else (full_out // tp_size)
                    if want_out < full_out:
                        out_sl = (tp_rank * want_out, (tp_rank + 1) * want_out)

                p = self.ckpt.load_linear(key, dev, in_slice=in_sl, out_slice=out_sl)
                xh_dec = torch.empty((1, p.in_features), dtype=torch.float16, device=dev)
                bc = ext.BC_LinearEXL3(p.trellis, p.suh, p.svh, p.K, None, p.mcg, p.mul1, xh_dec)
                runner = _Exl3ShardRunner(p, bc)
                self._runners.append(runner)
                if is_lm_head:
                    _SHARED_RUNNERS[cache_k] = runner

            if _SM120_DENSE and 1 <= len(self._runners) <= 4:
                r0 = self._runners[0]
                K0 = int(round(r0.payload.K))
                ok = (
                    K0 in (6, 7)
                    and abs(r0.payload.K - K0) < 1e-6
                    and all(
                        r.payload.mul1
                        and abs(r.payload.K - K0) < 1e-6
                        and (r.payload.in_features % 128 == 0)
                        and (r.payload.out_features % 128 == 0)
                        for r in self._runners
                    )
                )
                if ok:
                    self._sm120 = load_sm120_dense_ext()
                    self._ws = get_dense_workspace(dev)
                    b_ptrs = [r.payload.trellis.data_ptr() for r in self._runners]
                    suh_ptrs = [r.payload.suh.data_ptr() for r in self._runners]
                    svh_ptrs = [r.payload.svh.data_ptr() for r in self._runners]
                    out_w = [r.payload.out_features for r in self._runners]
                    tot_out = sum(out_w)
                    # lm_head (N>=65536): M<=16 uses SM120 4w2t HMMA (1453 GB/s cold, 0 atomics!)
                    max_m = 16 if tot_out >= 65536 else _SM120_DENSE_MAX_M
                    self._fast_meta = (b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, max_m)

                    # Direct cubit SM120 SASS L2::evict_first K=7 dense canons (regcount=64, 4 CTA/SM)
                    # Silicon-measured crossover thresholds on RTX 5090:
                    #   tot_out >= 8192 (GDP wqkv_gate 18432, Dense w1 12288): M=2..16 (1.33x-1.55x faster!)
                    #   K == 4096 (Shared w2, DSA o_proj 3072):                M=5..16 (1.09x-1.35x faster!)
                    #   K in (1536, 3072), 2048 <= tot_out < 8192:             M=9..16 (1.07x-1.11x faster!)
                    in_f = r0.payload.in_features
                    if (
                        _SM120_SASS_K7
                        and K0 == 7
                        and in_f in (1536, 2048, 3072, 4096)
                        and 2048 <= tot_out <= 24576
                        and hasattr(self._sm120, "qwen4_dense_k7_init")
                    ):
                        cub_dir = _default_sass_cubin_dir()
                        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                        rc8 = self._sm120.qwen4_dense_k7_init(int(dev_idx), 8, int(in_f), cub_dir)
                        rc16 = self._sm120.qwen4_dense_k7_init(int(dev_idx), 16, int(in_f), cub_dir)
                        if rc8 == 0 and rc16 == 0:
                            a_had, c_buf = get_dense_sass_workspace(dev)
                            out_stride = tot_out * 2
                            descs = {}
                            for m_pad in (8, 16):
                                blobs = bytearray()
                                g_off = 0
                                for s_idx, r in enumerate(self._runners):
                                    p = r.payload
                                    n_groups = p.out_features // 32
                                    slice_gb = (p.out_features // 16) * 56 * 4
                                    tr0 = p.trellis.data_ptr()
                                    a_ptr = a_had.data_ptr() + s_idx * m_pad * in_f * 2
                                    for lg in range(n_groups):
                                        blobs += struct.pack(
                                            "<QQQII",
                                            tr0 + lg * 112 * 4,
                                            a_ptr,
                                            c_buf.data_ptr() + (g_off + lg) * 32 * 2,
                                            slice_gb,
                                            out_stride,
                                        )
                                    g_off += n_groups
                                descs[m_pad] = torch.frombuffer(blobs, dtype=torch.uint8).to(dev).contiguous()
                            min_m_sass = 2 if tot_out >= 6144 else (5 if in_f in (2048, 4096) else 9)
                            self._sass_k7_meta = (
                                descs[8], descs[16], a_had, c_buf,
                                suh_ptrs, svh_ptrs, out_w, tot_out, cub_dir, min_m_sass,
                            )

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if hasattr(x, "data") and isinstance(getattr(x, "data"), torch.Tensor) and not isinstance(x, torch.Tensor):
                x = x.data
            orig_shape = x.shape[:-1]
            orig_dtype = x.dtype
            x2d = x.reshape(-1, x.shape[-1])
            M = int(x2d.shape[0])

            sk = self._sass_k7_meta
            if sk is not None and orig_dtype == torch.bfloat16 and sk[9] <= M <= 16:
                d8, d16, a_had, c_buf, suh_ptrs, svh_ptrs, out_w, tot_out, cub_dir, _ = sk
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                m_pad = 8 if M <= 8 else 16
                self._sm120.qwen4_exl3_dense_sass_k7_bf16(
                    xc, y2d, d8 if m_pad == 8 else d16, a_had, c_buf,
                    suh_ptrs, svh_ptrs, out_w, m_pad, cub_dir,
                )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            fm = self._fast_meta
            if fm is not None and orig_dtype == torch.bfloat16 and 0 < M <= fm[6]:
                b_ptrs, suh_ptrs, svh_ptrs, out_w, K0, tot_out, _ = fm
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                y2d = torch.empty((M, tot_out), dtype=torch.bfloat16, device=xc.device)
                counters, partials = self._ws
                self._sm120.qwen4_exl3_dense_bf16(
                    xc, y2d, b_ptrs, suh_ptrs, svh_ptrs, out_w,
                    counters, partials, K0, 0, -1,
                )
                y = y2d.reshape(*orig_shape, tot_out)
                if bias is not None:
                    y = y + bias
                return y

            x_bf = x2d.to(torch.bfloat16).contiguous() if orig_dtype != torch.bfloat16 else (x2d if x2d.is_contiguous() else x2d.contiguous())
            ext = self._ext
            if len(self._runners) == 1:
                y_bf = self._runners[0].forward_bf16(x_bf, ext)
            else:
                parts = [r.forward_bf16(x_bf, ext) for r in self._runners]
                y_bf = torch.cat(parts, dim=-1)
            y = (y_bf if orig_dtype == torch.bfloat16 else y_bf.to(orig_dtype)).reshape(*orig_shape, -1)
            if bias is not None:
                y = y + bias
            return y

    return Exl3NanoLinearMethod()


def build_cpu_uva_embedding_method():
    """Zero-VRAM pinned Host-RAM UVA BF16 embedding method for VocabParallelEmbedding (saves 1.50 GiB VRAM)."""
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    class CpuUvaEmbeddingMethod(QuantizeMethodBase):
        supports_pre_processed_weights = True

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
            vocab_part = sum(output_partition_sizes)
            hidden = int(input_size_per_partition)
            cpu_w = torch.zeros((vocab_part, hidden), dtype=params_dtype, device="cpu")
            layer._uva_cpu_weight = cpu_w
            layer._uva_vocab_part = vocab_part
            layer._uva_hidden = hidden
            layer._uva_dev_ptr = 0

            def _cpu_embed_loader(param, loaded_weight):
                si = layer.shard_indices
                start = si.org_vocab_start_index
                n_org = si.num_org_elements
                sliced = loaded_weight.narrow(0, start, n_org)
                layer._uva_cpu_weight[:n_org].copy_(sliced.to(dtype=params_dtype, device="cpu"))

            # Register 0-byte dummy GPU param so vLLM never sees a CPU parameter during CUDA checks
            dummy = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            set_weight_attrs(dummy, {"weight_loader": _cpu_embed_loader})
            layer.register_parameter("weight", dummy)

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            ext = load_uva_embed_ext()
            layer._uva_ext = ext
            layer._uva_cpu_weight = layer._uva_cpu_weight.contiguous()
            layer._uva_dev_ptr = int(ext.host_register_mapped(layer._uva_cpu_weight))

        def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                (*input_.shape, layer._uva_hidden),
                dtype=torch.bfloat16,
                device=input_.device,
            )
            layer._uva_ext.embed_tokens_uva_bf16(
                input_,
                layer._uva_dev_ptr,
                layer._uva_vocab_part,
                layer._uva_hidden,
                out,
            )
            return out

        def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None):
            raise NotImplementedError("CpuUvaEmbeddingMethod is for embed_tokens only, not lm_head")

    return CpuUvaEmbeddingMethod()
