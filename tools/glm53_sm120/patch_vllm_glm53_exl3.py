#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent vLLM patcher for GLM-5.3 EXL3 (3.08 / 3.24 bpw) on sm_120.

Applies two patches on top of the GLM-5.3 base image (vLLM nightly 2afa3f7e9 + online FP8/NVFP4):
  1. model_executor/layers/quantization/modelopt.py
       Routes `RoutedExperts` matching `VLLM_TQ_EXL3_LAYERS` (default `mlp.experts`) to
       `TqExl3MoEMethod` whenever `VLLM_TQ_EXL3_MOE` points at an EXL3 checkpoint directory.
       Non-expert tensors stay on the base image's BF16 / online FP8 W8A8 / NVFP4 KV paths.
  2. v1/attention/backends/mla/indexer.py
       Scales `get_max_prefill_buffer_size()` by `VLLM_TQ_INDEXER_PREFILL_FACTOR` (default 40;
       launcher sets 2 to reduce the 1M-context indexer prefill workspace from 5.28 GB to 264 MB).

Usage:
  python3 tools/glm53_sm120/patch_vllm_glm53_exl3.py [--check]
  TQ_VLLM_ROOT=/path/to/vllm python3 tools/glm53_sm120/patch_vllm_glm53_exl3.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import os
import pathlib
import sys

VLLM_ROOT = pathlib.Path(os.environ.get("TQ_VLLM_ROOT", "/usr/local/lib/python3.12/dist-packages/vllm"))
MODELOPT_PY = VLLM_ROOT / "model_executor" / "layers" / "quantization" / "modelopt.py"
INDEXER_PY = VLLM_ROOT / "v1" / "attention" / "backends" / "mla" / "indexer.py"

MODELOPT_OLD_1 = (
    '_TQ_NVFP4_MOE_PATTERNS = [p.strip() for p in _tq_os.environ.get("VLLM_TQ_NVFP4_MOE", "").split(",") if p.strip()]\n'
)
MODELOPT_NEW_1 = '''_TQ_EXL3_DIR = _tq_os.environ.get("VLLM_TQ_EXL3_MOE", "").strip()
_TQ_EXL3_PATTERNS = [p.strip() for p in _tq_os.environ.get("VLLM_TQ_EXL3_LAYERS", "mlp.experts").split(",") if p.strip()]
_TQ_EXL3_LAYER_MAP = dict(
    (int(_a), int(_b)) for _a, _b in
    (_kv.split(":") for _kv in _tq_os.environ.get("VLLM_TQ_EXL3_LAYER_MAP", "").split(",") if ":" in _kv))
_TQ_EXL3_CAPTURE = _tq_os.environ.get("VLLM_TQ_EXL3_CAPTURE", "").strip()
_TqExl3MoEMethod = None
_TQ_EXL3_TIER = None


def _tq_exl3_tier():
    """One EXL3 tier per worker process holding this TP rank's routed-expert slices."""
    global _TQ_EXL3_TIER
    if _TQ_EXL3_TIER is None:
        import sys as _sys

        import torch as _torch

        from vllm.distributed import get_tensor_model_parallel_rank as _tp_rank
        from vllm.distributed import get_tensor_model_parallel_world_size as _tp_size

        d = _tq_os.environ.get("VLLM_TQ_EXL3_TIER_DIR", "/opt/exl3")
        if d not in _sys.path:
            _sys.path.insert(0, d)
        import exl3_tier as _tier

        _TQ_EXL3_TIER = _tier.Exl3Tier(
            _TQ_EXL3_DIR, (), device=f"cuda:{_torch.cuda.current_device()}", tp=_tp_size(), rank=_tp_rank(),
            act_limit=float(_tq_os.environ.get("VLLM_TQ_EXL3_ACT_LIMIT", "0")),
            prefill=_tq_os.environ.get("VLLM_TQ_EXL3_PREFILL", "auto"),
            drop_cache=_tq_os.environ.get("VLLM_TQ_EXL3_DROP_CACHE", "1") == "1", log=logger.info)
    return _TQ_EXL3_TIER


def _tq_make_exl3_moe_cls():
    import re as _re

    import torch as _torch

    class TqExl3MoEMethod(FusedMoEMethodBase):
        """Routed experts of one MoE layer served from an EXL3 MUL1 checkpoint (TP slice)."""

        def __init__(self, quant_config, moe_config, prefix):
            super().__init__(moe_config)
            self.quant_config = quant_config
            m = _re.search(r"layers\\.(\\d+)\\.mlp\\.experts", prefix)
            assert m, f"TQ_EXL3: no layer index in {prefix!r}"
            self._tq_model_layer = int(m.group(1))
            self._tq_layer = _TQ_EXL3_LAYER_MAP.get(self._tq_model_layer, self._tq_model_layer)
            self._tq_tier = None
            self._tq_ncap = 0

        def create_weights(self, layer, num_experts, hidden_size, intermediate_size_per_partition, params_dtype,
                           **extra_weight_attrs):
            assert self.moe.is_act_and_mul, "TQ_EXL3: only gated (w1/w3) MoE supported"
            assert not self.moe.has_bias, "TQ_EXL3: MoE bias not supported"
            layer.num_experts = num_experts
            layer.params_dtype = params_dtype
            layer.quant_config = self.quant_config
            self._tq_shape = (num_experts, hidden_size, intermediate_size_per_partition)

        def get_fused_moe_quant_config(self, layer):
            return None

        @_torch.no_grad()
        def process_weights_after_loading(self, layer):
            tier = _tq_exl3_tier()
            tier.add_layer(self._tq_layer)
            E, H, I = self._tq_shape
            assert (tier.E, tier.H, tier.I) == (E, H, I), (
                f"TQ_EXL3: layer {self._tq_layer}: checkpoint E/H/I {tier.E}/{tier.H}/{tier.I} != model {E}/{H}/{I}")
            assert getattr(layer, "expert_map", None) is None, "TQ_EXL3: expert parallelism is not wired (TP only)"
            assert not getattr(layer, "apply_router_weight_on_input", False)
            self._tq_tier = tier
            self._tq_shadow = None
            if _TQ_EXL3_CAPTURE:
                dv, n = tier.dev, tier.max_rows
                self._tq_shadow = dict(
                    x=_torch.zeros((n, H), dtype=_torch.float32, device=dv),
                    ids=_torch.zeros((n, tier.topk), dtype=_torch.int64, device=dv),
                    w=_torch.zeros((n, tier.topk), dtype=_torch.float32, device=dv),
                    y=_torch.zeros((n, H), dtype=_torch.float32, device=dv),
                    t=_torch.zeros((2,), dtype=_torch.int64, device=dv))
            st = tier.stores[self._tq_layer]
            klab = tier.k_label(self._tq_layer) if hasattr(tier, "k_label") else "K=%d" % tier.bits(self._tq_layer)
            logger.info("TQ_EXL3: %s -> EXL3 %s, TP rank %d/%d, I=%d, checkpoint layer %d, %.2f GiB in %.1f s "
                        "(%.2f GiB read from disk), tier now %.2f GiB (%s)", getattr(layer, "layer_name", "?"),
                        klab, tier.rank, tier.tp, tier.I, self._tq_layer, st.nbytes / 2**30,
                        st.load_s, getattr(st, "io_read_bytes", 0) / 2**30, tier.weight_bytes() / 2**30, _TQ_EXL3_DIR)

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            y = self._tq_tier.forward_topk(self._tq_layer, x, topk_ids, topk_weights)
            if _TQ_EXL3_CAPTURE:
                if _torch.cuda.is_current_stream_capturing():
                    sh, T = self._tq_shadow, x.shape[0]
                    if sh is not None and T <= sh["x"].shape[0]:
                        sh["x"][:T].copy_(x)
                        sh["ids"][:T].copy_(topk_ids)
                        sh["w"][:T].copy_(topk_weights)
                        sh["y"][:T].copy_(y)
                        sh["t"].fill_(T)
                else:
                    self._tq_capture(x, topk_ids, topk_weights, y)
            return y.to(x.dtype, copy=True)

        def _tq_capture(self, x, ids, w, y):
            if self._tq_ncap >= 8 or not _tq_os.path.exists(_tq_os.path.join(_TQ_EXL3_CAPTURE, "ARM")):
                return
            self._tq_ncap += 1
            tier = self._tq_tier
            meta = dict(layer=self._tq_layer, model_layer=self._tq_model_layer, bits=tier.bits(self._tq_layer),
                        tp=tier.tp, rank=tier.rank, act_limit=tier.act_limit, x_dtype=str(x.dtype),
                        w_dtype=str(w.dtype), ids_dtype=str(ids.dtype))
            sh = self._tq_shadow
            Tg = int(sh["t"][0]) if sh is not None else 0
            if Tg > 0:
                fn = "G%d_m%d_r%d_%02d_T%d.pt" % (self._tq_layer, self._tq_model_layer, tier.rank, self._tq_ncap, Tg)
                _torch.save(dict(meta, replayed=True, x=sh["x"][:Tg].cpu(), ids=sh["ids"][:Tg].cpu(),
                                 w=sh["w"][:Tg].cpu(), y=sh["y"][:Tg].cpu()), _tq_os.path.join(_TQ_EXL3_CAPTURE, fn))
                sh["t"].zero_()
            fn = "L%d_m%d_r%d_%02d_T%d.pt" % (self._tq_layer, self._tq_model_layer, tier.rank, self._tq_ncap,
                                              x.shape[0])
            _torch.save(dict(meta, replayed=False, x=x.detach().float().cpu(), ids=ids.detach().cpu(),
                             w=w.detach().float().cpu(), y=y.detach().float().cpu()),
                        _tq_os.path.join(_TQ_EXL3_CAPTURE, fn))

    return TqExl3MoEMethod


def _tq_exl3_moe_method(quant_config, prefix: str, layer):
    """Return TqExl3MoEMethod for matching RoutedExperts layers when VLLM_TQ_EXL3_MOE is set."""
    global _TqExl3MoEMethod
    if not _TQ_EXL3_DIR or not any(p in prefix for p in _TQ_EXL3_PATTERNS):
        return None
    if _TqExl3MoEMethod is None:
        _TqExl3MoEMethod = _tq_make_exl3_moe_cls()
    logger.info("TQ_EXL3: %s -> EXL3 routed experts (%s)", prefix, type(layer).__name__)
    return _TqExl3MoEMethod(quant_config, layer.moe_config, prefix)


_TQ_NVFP4_MOE_PATTERNS = [p.strip() for p in _tq_os.environ.get("VLLM_TQ_NVFP4_MOE", "").split(",") if p.strip()]
'''

MODELOPT_OLD_2 = """            return self.KVCacheMethodCls(self)

        # handle exclusion
        if self.is_layer_excluded(prefix):
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                _m = _tq_fp8_method_for_excluded(prefix, layer)  # TQ_FP8
"""
MODELOPT_NEW_2 = """            return self.KVCacheMethodCls(self)

        if isinstance(layer, RoutedExperts):
            _m = _tq_exl3_moe_method(self, prefix, layer)  # TQ_EXL3
            if _m is not None:
                return _m

        # handle exclusion
        if self.is_layer_excluded(prefix):
            if isinstance(layer, (LinearBase, ParallelLMHead)):
                _m = _tq_fp8_method_for_excluded(prefix, layer)  # TQ_FP8
"""

INDEXER_OLD = """    # For DeepSeek-V3.2, the max_model_len is 163840.
    #   40 * 163840 * 132 = 865075200 bytes = 825 MB
    return max_model_len * 40"""

INDEXER_NEW = """    # For DeepSeek-V3.2, the max_model_len is 163840.
    #   40 * 163840 * 132 = 865075200 bytes = 825 MB
    import os as _tq_idx_os

    factor = int(_tq_idx_os.environ.get("VLLM_TQ_INDEXER_PREFILL_FACTOR", "40"))
    return max_model_len * max(1, factor)"""


def apply_one(path: pathlib.Path, old: str, new: str, *, check: bool) -> str:
    src = path.read_text(encoding="utf-8")
    if new in src:
        return "already-patched"
    if old not in src:
        raise AssertionError(f"ANCHOR NOT FOUND in {path}:\n{old[:200]}")
    if src.count(old) != 1:
        raise AssertionError(f"anchor count {src.count(old)} != 1 in {path}")
    if check:
        return "would-patch"
    out = src.replace(old, new, 1)
    ast.parse(out)
    path.write_text(out, encoding="utf-8")
    return "patched"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Patch vLLM modelopt.py + indexer.py for GLM-5.3 EXL3")
    ap.add_argument("--check", action="store_true", help="Verify anchors without modifying files")
    args = ap.parse_args(argv)

    s1 = apply_one(MODELOPT_PY, MODELOPT_OLD_1, MODELOPT_NEW_1, check=args.check)
    s2 = apply_one(MODELOPT_PY, MODELOPT_OLD_2, MODELOPT_NEW_2, check=args.check)
    s3 = apply_one(INDEXER_PY, INDEXER_OLD, INDEXER_NEW, check=args.check)
    if not args.check:
        ast.parse(MODELOPT_PY.read_text(encoding="utf-8"))
        ast.parse(INDEXER_PY.read_text(encoding="utf-8"))
    print(f"patch_vllm_glm53_exl3: modelopt=({s1},{s2}) indexer={s3}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
