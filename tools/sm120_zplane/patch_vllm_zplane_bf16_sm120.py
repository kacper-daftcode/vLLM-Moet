#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Opt-in SM120 Zero-Plane 12+4 bit-exact BF16 linear & `lm_head` patcher.

Targets Ripple-65B BF16 projections (`lm_head`, `v_proj`, `qkg_proj`, `o_proj`, and
DFlash2 drafter linears) as well as any unquantized BF16 linear layer on SM120 at
`M <= 8` (automatic handoff to standard BF16/cuBLAS for `M > 8`).

Patched files (under `--root`, default `/usr/local/lib/python3.12/dist-packages/vllm`):
  - `model_executor/layers/linear.py`: `UnquantizedLinearMethod.process_weights_after_loading`
    and `UnquantizedLinearMethod.apply`
  - `model_executor/layers/logits_processor.py`: `LogitsProcessor._apply_head`

Runtime switches (all default OFF `0`):
  VLLM_MOET_ZPLANE_BF16=1              enable Zero-Plane 12+4 on BF16 linears & lm_head
  VLLM_MOET_ZPLANE_LMHEAD=1            enable Zero-Plane 12+4 on LogitsProcessor._apply_head only
  VLLM_MOET_ZPLANE_BF16_SITES=all      comma-separated layer prefix substrings (e.g. qkg_proj,o_proj,v_proj,dflash)
  VLLM_MOET_ZPLANE_MAX_M=4             max batch rows M routed to Zero-Plane BF16 linears (1..8; default 4; M > max_m -> cuBLAS)
  VLLM_MOET_ZPLANE_LMHEAD_MAX_M=8      max batch rows M routed to Zero-Plane lm_head (1..8; default 8)
  VLLM_MOET_ZPLANE_MIN_ZERO_LINE_FRAC=0.85  minimum 128 B zero-line fraction before falling back to RAW BF16

Usage:
  python3 patch_vllm_zplane_bf16_sm120.py [--root DIR] [--check]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/usr/local/lib/python3.12/dist-packages/vllm")
MARKER = "[vllm-moet] sm_120 Zero-Plane 12+4 BF16 linear"

LINEAR_CLASS_ANCHOR = "class UnquantizedLinearMethod(LinearMethodBase):\n"
LINEAR_PACK_ANCHOR = (
    "        elif self._gemm_impl is cuda_unquantized_gemm:\n"
    "            maybe_use_skinny_gemm(layer)\n"
)
LINEAR_APPLY_ANCHOR = "        return self._gemm_impl(layer, x, layer.weight, bias)\n"

LINEAR_HELPERS = f'''# {MARKER} (tools/sm120_zplane/patch_vllm_zplane_bf16_sm120.py)
_MOET_ZPLANE_LINEAR_MOD = None


def _moet_zplane_bf16_requested() -> bool:
    import os

    return os.environ.get("VLLM_MOET_ZPLANE_BF16", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _moet_zplane_linear_mod():
    global _MOET_ZPLANE_LINEAR_MOD
    import os
    import sys

    if _MOET_ZPLANE_LINEAR_MOD is not None:
        return _MOET_ZPLANE_LINEAR_MOD
    _MOET_ZPLANE_LINEAR_MOD = False
    for d in (
        os.environ.get("VLLM_MOET_ZPLANE_DIR", ""),
        "/opt/vllm-moet/sm120_zplane",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import zplane_bf16_sm120 as _zp

        _MOET_ZPLANE_LINEAR_MOD = _zp
    except Exception:  # noqa: BLE001
        _MOET_ZPLANE_LINEAR_MOD = False
    return _MOET_ZPLANE_LINEAR_MOD


def _moet_zplane_maybe_pack_layer(layer: torch.nn.Module) -> None:
    if not _moet_zplane_bf16_requested():
        return
    zp = _moet_zplane_linear_mod()
    if not zp:
        return
    weight = getattr(layer, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
        or weight.shape[1] % 512 != 0
        or weight.nbytes < zp.zplane_min_bytes()
    ):
        return
    if not zp.is_sm120_device(weight.device):
        return
    prefix = getattr(layer, "prefix", "")
    if not zp.zplane_site_allowed(prefix):
        return
    try:
        packed = zp.ZPlaneBF16Weight.from_tensor(
            weight.data,
            keep_raw=True,
            compress=True,
            require_grant=True,
        )
        if packed.active:
            layer._moet_zplane_weight = packed
            layer._moet_zplane_max_m = zp.zplane_bf16_max_m()
    except Exception:  # noqa: BLE001
        return


def _moet_zplane_try_apply(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    packed = getattr(layer, "_moet_zplane_weight", None)
    if packed is None or not _moet_zplane_bf16_requested():
        return None
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.dim() < 2:
        return None
    m = x.numel() // x.shape[-1]
    max_m = getattr(layer, "_moet_zplane_max_m", 4)
    if m < 1 or m > max_m:
        return None
    if bias is not None and (not bias.is_cuda or bias.dtype != torch.bfloat16):
        return None
    return packed.linear(x, bias=bias, out_dtype=torch.bfloat16, max_m=max_m)


'''

LINEAR_PACK_NEW = (
    LINEAR_PACK_ANCHOR
    + f"            _moet_zplane_maybe_pack_layer(layer)  # {MARKER}\n"
)

LINEAR_APPLY_NEW = (
    f"        _zp_out = _moet_zplane_try_apply(layer, x, bias)  # {MARKER}\n"
    "        if _zp_out is not None:\n"
    "            return _zp_out\n"
    + LINEAR_APPLY_ANCHOR
)

LP_CLASS_ANCHOR = (
    '@PluggableLayer.register("logits_processor")\n'
    "class LogitsProcessor(PluggableLayer):\n"
)
LP_APPLY_HEAD_ANCHOR = (
    "    def _apply_head(\n"
    "        self,\n"
    "        lm_head: VocabParallelEmbedding,\n"
    "        hidden_states: torch.Tensor,\n"
    "        embedding_bias: torch.Tensor | None,\n"
    "    ) -> torch.Tensor:\n"
    '        """Project hidden states through the lm_head, honoring head_dtype."""\n'
)

LP_HELPERS = f'''# {MARKER} (tools/sm120_zplane/patch_vllm_zplane_bf16_sm120.py)
_MOET_ZPLANE_HEAD_CACHE: dict = {{}}
_MOET_ZPLANE_HEAD_MOD = None


def _moet_zplane_head_requested() -> bool:
    import os

    for var in ("VLLM_MOET_ZPLANE_BF16", "VLLM_MOET_ZPLANE_LMHEAD"):
        if os.environ.get(var, "0").strip().lower() in ("1", "true", "yes", "on"):
            return True
    return False


def _moet_zplane_head_mod():
    global _MOET_ZPLANE_HEAD_MOD
    import os
    import sys

    if _MOET_ZPLANE_HEAD_MOD is not None:
        return _MOET_ZPLANE_HEAD_MOD
    _MOET_ZPLANE_HEAD_MOD = False
    for d in (
        os.environ.get("VLLM_MOET_ZPLANE_DIR", ""),
        "/opt/vllm-moet/sm120_zplane",
    ):
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import zplane_bf16_sm120 as _zp

        _MOET_ZPLANE_HEAD_MOD = _zp
    except Exception:  # noqa: BLE001
        _MOET_ZPLANE_HEAD_MOD = False
    return _MOET_ZPLANE_HEAD_MOD


def _moet_zplane_try_apply_head(
    lp,
    lm_head,
    hidden_states: torch.Tensor,
    embedding_bias: torch.Tensor | None,
) -> torch.Tensor | None:
    if not _moet_zplane_head_requested():
        return None
    if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16 or hidden_states.dim() < 2:
        return None
    if lp.head_dtype not in (None, hidden_states.dtype, torch.float32):
        return None
    if embedding_bias is not None and (
        not embedding_bias.is_cuda or embedding_bias.dtype != torch.bfloat16
    ):
        return None
    zp = _moet_zplane_head_mod()
    if not zp:
        return None
    max_m = zp.zplane_lmhead_max_m()
    m = hidden_states.numel() // hidden_states.shape[-1]
    if m < 1 or m > max_m:
        return None
    if not zp.is_sm120_device(hidden_states.device):
        return None
    weight = getattr(lm_head, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
        or weight.shape[1] % 512 != 0
    ):
        return None
    if not isinstance(
        getattr(lm_head, "quant_method", None),
        (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
    ):
        return None
    key = weight.data_ptr()
    packed = _MOET_ZPLANE_HEAD_CACHE.get(key)
    if packed is False:
        return None
    if packed is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            packed = zp.ZPlaneBF16Weight.from_tensor(
                weight.data,
                keep_raw=True,
                compress=True,
                require_grant=True,
            )
            if not packed.active:
                _MOET_ZPLANE_HEAD_CACHE[key] = False
                return None
            _MOET_ZPLANE_HEAD_CACHE[key] = packed
        except Exception:  # noqa: BLE001
            _MOET_ZPLANE_HEAD_CACHE[key] = False
            return None
    out_dtype = torch.float32 if lp.head_dtype == torch.float32 else hidden_states.dtype
    return packed.linear(hidden_states, bias=embedding_bias, out_dtype=out_dtype, max_m=max_m)


'''

LP_APPLY_HEAD_NEW = (
    LP_APPLY_HEAD_ANCHOR
    + f"        _zp_logits = _moet_zplane_try_apply_head(self, lm_head, hidden_states, embedding_bias)  # {MARKER}\n"
    + "        if _zp_logits is not None:\n"
    + "            return _zp_logits\n"
)


def patch_linear_text(src: str) -> str:
    if MARKER in src:
        return src
    for label, anchor in (
        ("UnquantizedLinearMethod", LINEAR_CLASS_ANCHOR),
        ("maybe_use_skinny_gemm", LINEAR_PACK_ANCHOR),
        ("UnquantizedLinearMethod.apply", LINEAR_APPLY_ANCHOR),
    ):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"linear.py [{label}]: anchor found {n} times (expected 1)")
    src = src.replace(LINEAR_CLASS_ANCHOR, LINEAR_HELPERS + LINEAR_CLASS_ANCHOR, 1)
    src = src.replace(LINEAR_PACK_ANCHOR, LINEAR_PACK_NEW, 1)
    src = src.replace(LINEAR_APPLY_ANCHOR, LINEAR_APPLY_NEW, 1)
    return src


def patch_logits_processor_text(src: str) -> str:
    if MARKER in src:
        return src
    for label, anchor in (
        ("LogitsProcessor", LP_CLASS_ANCHOR),
        ("_apply_head", LP_APPLY_HEAD_ANCHOR),
    ):
        n = src.count(anchor)
        if n != 1:
            raise SystemExit(f"logits_processor.py [{label}]: anchor found {n} times (expected 1)")
    src = src.replace(LP_CLASS_ANCHOR, LP_HELPERS + LP_CLASS_ANCHOR, 1)
    src = src.replace(LP_APPLY_HEAD_ANCHOR, LP_APPLY_HEAD_NEW, 1)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the vllm package directory")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    targets = [
        (args.root / "model_executor/layers/linear.py", patch_linear_text),
        (args.root / "model_executor/layers/logits_processor.py", patch_logits_processor_text),
    ]
    outputs: dict[Path, str] = {}
    for path, fn in targets:
        src = path.read_text(encoding="utf-8")
        if MARKER in src:
            print(f"{path}: already patched")
            continue
        patched = fn(src)
        compile(patched, str(path), "exec")
        outputs[path] = patched

    if args.check:
        print(f"{len(outputs)} file(s) patch cleanly (not written)")
        return 0
    for path, out in outputs.items():
        path.write_text(out, encoding="utf-8")
        print(f"{path}: patched ({MARKER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
