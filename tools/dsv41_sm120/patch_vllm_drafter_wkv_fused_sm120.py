#!/usr/bin/env python3
"""Step 55: Fused WKV-only MXFP8 GEMV for DSpark precompute_and_store_context_kv (VLLM_MOET_DRAFTER_WKV_FUSED=1, default 0).

Replaces 3x full fused_wqa_wkv [1792 x 5120] projections (which discard the 1280-row q_lora slice and quantize main_x
three times) with one MXFP8 quantization and one [1536 x 5120] GEMV over the concatenated WKV slices across layers.

Usage: python3 patch_vllm_drafter_wkv_fused_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DSPARK = Path("/usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v41/nvidia/dspark.py")

OLD = """        for i, layer in enumerate(self.layers):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            attn = layer.attn
            # Optimized DSV4 MLA path: wkv part of the fused wq_a|wkv projection
            # (q_lora part discarded), then RoPE/quant/insert via the fused op.
            qr_kv, _ = attn.fused_wqa_wkv(main_x)
            kv = qr_kv[..., attn.q_lora_rank :]
            kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            _insert_context_kv(attn, kv, context_positions, slot_mapping)"""

NEW = """        # [vllm-moet] step 55: WKV-only fused MXFP8 GEMV across all drafter layers
        import os as _os
        if (
            _os.environ.get("VLLM_MOET_DRAFTER_WKV_FUSED", "0") == "1"
            and main_x.dim() == 2
            and main_x.dtype == torch.bfloat16
            and 0 < main_x.shape[0] <= 16
            and len(self.layers) >= 1
        ):
            _wkv_state = getattr(self, "_moet_drafter_wkv_fused", None)
            if _wkv_state is None and not torch.cuda.is_current_stream_capturing():
                try:
                    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import _sm120_gemv_for
                    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
                    if _sm120_gemv_for(main_x.shape[0], torch.bfloat16) is None:
                        raise RuntimeError("no sm120 gemv")
                    _ws_list, _w_list, _slices = [], [], []
                    _offset = 0
                    for _layer in self.layers:
                        _attn = _layer.attn
                        _lin = _attn.fused_wqa_wkv
                        _qm = _lin.quant_method
                        _w = _lin.weight
                        _s = getattr(_lin, "weight_scale", None)
                        _qr = _attn.q_lora_rank
                        _rows = _w.shape[0]
                        _wkv_rows = _rows - _qr
                        if not (
                            _s is not None
                            and getattr(_lin, "bias", None) is None
                            and type(_qm).__name__ == "ModelOptLinearMethod"
                            and type(getattr(_qm, "kernel", None)).__name__ == "FlashInferCutlassMxfp8LinearKernel"
                            and _w.dtype == torch.float8_e4m3fn
                            and _w.is_contiguous()
                            and _s.dim() == 1
                            and (_qr % 128) == 0
                            and (_wkv_rows % 128) == 0
                            and _wkv_rows > 0
                            and (_rows % 128) == 0
                            and (_s.numel() % (_rows // 128)) == 0
                        ):
                            raise RuntimeError("incompatible fused_wqa_wkv layout")
                        _tb = _s.numel() // (_rows // 128)
                        _w_list.append(_w[_qr:_rows])
                        _ws_list.append(_s[(_qr // 128) * _tb : (_rows // 128) * _tb])
                        _slices.append((_offset, _offset + _wkv_rows))
                        _offset += _wkv_rows
                    _w_cat = torch.cat(_w_list, dim=0).contiguous()
                    _ws_cat = torch.cat(_ws_list, dim=0).contiguous()
                    _wkv_state = (mxfp8_e4m3_quantize, _w_cat, _ws_cat, _slices)
                    self._moet_drafter_wkv_fused = _wkv_state
                except Exception:  # noqa: BLE001
                    self._moet_drafter_wkv_fused = False
                    _wkv_state = False
            if _wkv_state and _wkv_state is not False:
                from vllm.model_executor.kernels.linear.mxfp8.flashinfer import _sm120_gemv_for
                _gemv = _sm120_gemv_for(main_x.shape[0], torch.bfloat16)
                if _gemv is not None:
                    _quantize, _w_cat, _ws_cat, _slices = _wkv_state
                    _aq, _asf = _quantize(main_x, is_sf_swizzled_layout=True)
                    _kv_all = _gemv(_aq, _asf, _w_cat, _ws_cat)
                    for i, layer in enumerate(self.layers):
                        slot_mapping = (
                            None if context_slot_mappings is None else context_slot_mappings[i]
                        )
                        attn = layer.attn
                        _lo, _hi = _slices[i]
                        kv = attn.kv_norm(_kv_all[:, _lo:_hi])
                        if slot_mapping is None:
                            continue
                        _insert_context_kv(attn, kv, context_positions, slot_mapping)
                    return

        for i, layer in enumerate(self.layers):
            slot_mapping = (
                None if context_slot_mappings is None else context_slot_mappings[i]
            )
            attn = layer.attn
            # Optimized DSV4 MLA path: wkv part of the fused wq_a|wkv projection
            # (q_lora part discarded), then RoPE/quant/insert via the fused op.
            qr_kv, _ = attn.fused_wqa_wkv(main_x)
            kv = qr_kv[..., attn.q_lora_rank :]
            kv = attn.kv_norm(kv)
            if slot_mapping is None:
                continue
            _insert_context_kv(attn, kv, context_positions, slot_mapping)"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    s = DSPARK.read_text()
    if NEW in s:
        print("step 55 drafter WKV-only fused GEMV: OK")
        return 0
    if a.check:
        raise SystemExit(f"{DSPARK}: not patched")
    if s.count(OLD) != 1:
        raise SystemExit(f"{DSPARK}: anchor found {s.count(OLD)} times (expected 1)")
    out = s.replace(OLD, NEW, 1)
    compile(out, str(DSPARK), "exec")
    DSPARK.write_text(out)
    print("step 55 drafter WKV-only fused GEMV: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
