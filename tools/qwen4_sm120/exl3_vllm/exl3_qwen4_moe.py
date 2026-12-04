# SPDX-License-Identifier: Apache-2.0
"""EXL3 routed-expert tier for Qwen4-35B-A3B (H=2048, I=512, E=256, topk=8) on 1x RTX 5090.

Routes:
  - Decode / MTP verify (T * topk <= 256, i.e. T <= 32 tokens with topk=8):
      `exllamav3_ext.exl3_moe_coop` — single-call, ZERO host sync, 100% CUDA-graph capture-safe,
      with native SM120 fp32 K=5/6 and dp4a K=4 kernels, <5 MiB shared scratch across all 41 layers.
  - Prefill / large batch (T * topk > 256, eager):
      `exllamav3_ext.exl3_moe` — fused EXL3 MoE with 16/32/64 row tiles and recursive halving
      when any single expert exceeds 128 rows.
"""
from __future__ import annotations

import os
import re

import torch

from .exl3_ckpt_qwen4 import Exl3Qwen4Checkpoint, Exl3Qwen4MoELayerStore
from .exl3_qwen4_linear import load_exl3_ext

COOP_MAX_SLOTS = 256   # exl3_moe_coop hard cap: 32 tokens x topk=8
GENERIC_MAX_ROWS = 128 # exl3_moe max rows per expert per launch


def _exl3_moe_coop_ctr_len(slots_max: int, bsz_max: int, I: int, Ho: int) -> int:
    return slots_max * (I // 128) + bsz_max * (Ho // 128) + 2 + (slots_max + 1) + slots_max


class Exl3Qwen4MoETier:
    """One shared EXL3 routed-expert tier per worker GPU covering trunk layers 0..39 + MTP layer 40."""

    def __init__(self, ckpt: Exl3Qwen4Checkpoint, device: torch.device, act_limit: float = 0.0):
        self.ckpt = ckpt
        self.dev = device
        self.ext = load_exl3_ext()
        self.act_limit = float(act_limit)
        self.stores: dict[int, Exl3Qwen4MoELayerStore] = {}
        self.H: int | None = None
        self.I: int | None = None
        self.E: int | None = None
        self._coop: dict[str, torch.Tensor] | None = None
        self._gen: tuple[torch.Tensor, ...] | None = None

    def add_layer(self, layer_id: int) -> Exl3Qwen4MoELayerStore:
        if layer_id not in self.stores:
            st = Exl3Qwen4MoELayerStore(self.ckpt, layer_id, self.dev)
            if self.H is None:
                self.H, self.I, self.E = st.H, st.I, st.E
            else:
                assert (st.H, st.I, st.E) == (self.H, self.I, self.E), (
                    f"layer {layer_id}: shape {(st.H, st.I, st.E)} != {(self.H, self.I, self.E)}"
                )
            self.stores[layer_id] = st
        return self.stores[layer_id]

    def weight_bytes(self) -> int:
        return sum(st.nbytes for st in self.stores.values())

    def _coop_bufs(self, topk: int) -> dict[str, torch.Tensor]:
        if self._coop is None:
            assert self.H is not None and self.I is not None
            slots_max = COOP_MAX_SLOTS
            bsz_max = max(1, slots_max // topk)
            ctr_len = _exl3_moe_coop_ctr_len(slots_max, bsz_max, self.I, self.H)
            self._coop = {
                "had_g": torch.empty((slots_max, self.H), dtype=torch.float16, device=self.dev),
                "had_u": torch.empty((slots_max, self.H), dtype=torch.float16, device=self.dev),
                "gu_g": torch.empty((slots_max, self.I), dtype=torch.float16, device=self.dev),
                "gu_u": torch.empty((slots_max, self.I), dtype=torch.float16, device=self.dev),
                "act_out": torch.empty((slots_max, self.I), dtype=torch.float16, device=self.dev),
                "d_out": torch.empty((slots_max, self.H), dtype=torch.float32, device=self.dev),
                "ctr": torch.zeros((ctr_len,), dtype=torch.int32, device=self.dev),
                "out": torch.empty((bsz_max, self.H), dtype=torch.float32, device=self.dev),
                "bsz_max": bsz_max,
            }
        return self._coop

    def _generic_bufs(self) -> tuple[torch.Tensor, ...]:
        if self._gen is None:
            assert self.H is not None and self.I is not None
            conc = int(self.ext.exl3_moe_max_concurrency(self.dev.index or 0))
            self._gen = (
                torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=torch.float16, device=self.dev),
                torch.empty((conc, GENERIC_MAX_ROWS, self.H), dtype=torch.float16, device=self.dev),
                torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=torch.float16, device=self.dev),
                torch.empty((conc, GENERIC_MAX_ROWS, self.I), dtype=torch.float16, device=self.dev),
            )
        return self._gen

    def forward_topk(
        self,
        layer_id: int,
        x: torch.Tensor,            # [T, H] bf16/fp16
        topk_ids: torch.Tensor,     # [T, topk] int32/int64
        topk_weights: torch.Tensor, # [T, topk] fp32/bf16/fp16
    ) -> torch.Tensor:
        st = self.stores[layer_id]
        T, k = int(x.shape[0]), int(topk_ids.shape[1])
        if T == 0:
            return torch.empty((0, st.H), dtype=x.dtype, device=self.dev)

        xh = x.to(torch.float16).contiguous()
        p = st.ptab

        # Fast CUDA-graph-safe decode/verify route: exl3_moe_coop
        if T * k <= COOP_MAX_SLOTS:
            bufs = self._coop_bufs(k)
            out_view = bufs["out"][:T]
            sel = topk_ids.to(torch.int64).contiguous()
            rw = topk_weights.to(torch.float16).contiguous()
            self.ext.exl3_moe_coop(
                xh, sel, rw,
                0, st.E, st.H,
                p[0], p[2], p[4],   # gate trellis, suh, svh
                p[1], p[3], p[5],   # up trellis, suh, svh
                p[6], p[7], p[8],   # down trellis, suh, svh
                None, None, None,   # biases
                float(st.bits), float(st.bits), float(st.bits),
                st.mcg, st.mul1,
                0,                  # act = SiLU
                self.act_limit, 0.0,
                True,               # gated
                bufs["had_g"], bufs["had_u"], bufs["gu_g"], bufs["gu_u"],
                bufs["act_out"], bufs["d_out"], bufs["ctr"], out_view,
                None, None,
            )
            return out_view.to(x.dtype, copy=True)

        assert not torch.cuda.is_current_stream_capturing(), (
            f"Exl3Qwen4MoETier: T={T}, k={k} exceeds COOP_MAX_SLOTS={COOP_MAX_SLOTS} during CUDA graph capture"
        )

        # Prefill / large batch route: fused exl3_moe with explicit stack halving on >128 rows/expert
        y = torch.zeros((T, st.H), dtype=torch.float32, device=self.dev)
        w = topk_weights.to(torch.float32)
        bufs = self._generic_bufs()
        E = st.E
        K = float(st.bits)

        stack = [(0, T)]
        while stack:
            t0, t1 = stack.pop()
            n = t1 - t0
            fe = topk_ids[t0:t1].reshape(-1).to(torch.long).clone()
            fw = w[t0:t1].reshape(-1)
            fe[(fw == 0) | (fe < 0) | (fe >= E)] = E
            cnt = torch.bincount(fe, minlength=E + 1)
            if n > 1 and int(cnt[:E].max().item()) > GENERIC_MAX_ROWS:
                mid = (t0 + t1) // 2
                stack.append((mid, t1))
                stack.append((t0, mid))
                continue
            na = int((cnt[:E] > 0).sum().item())
            if na == 0:
                continue
            order = torch.argsort(fe, stable=True)
            tok = torch.arange(n, device=self.dev).repeat_interleave(k)[order].to(torch.long)
            ws = fw[order].to(torch.float16)
            self.ext.exl3_moe(
                xh[t0:t1], y[t0:t1], cnt.to(torch.long), tok, ws,
                *bufs,
                0, K, K, K,
                p[0], p[2], p[4], p[1], p[3], p[5], p[6], p[7], p[8],
                st.mcg, st.mul1, st.mcg, st.mul1, st.mcg, st.mul1,
                self.act_limit, 0.0, na,
                None, None, 1, GENERIC_MAX_ROWS, 16, None,
            )
        return y.to(x.dtype)


def build_exl3_moe_method_cls():
    from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
    from vllm.model_executor.utils import set_weight_attrs

    class Exl3Qwen4MoEMethod(FusedMoEMethodBase):
        def __init__(self, quant_config, moe_config, prefix: str):
            super().__init__(moe_config)
            self.quant_config = quant_config
            self.prefix = prefix
            m = re.search(r"layers\.(\d+)\.mlp\.experts", prefix)
            assert m, f"Exl3Qwen4MoEMethod: cannot parse layer index from {prefix!r}"
            self._layer_id = int(m.group(1))
            self._tier: Exl3Qwen4MoETier | None = None

        def create_weights(
            self, layer, num_experts, hidden_size, intermediate_size_per_partition,
            params_dtype, **extra_weight_attrs
        ):
            assert not self.moe.has_bias, "Exl3Qwen4MoEMethod: biased MoE unsupported"
            layer.num_experts = num_experts
            layer.params_dtype = params_dtype
            layer.quant_config = self.quant_config
            self._shape = (num_experts, hidden_size, intermediate_size_per_partition)
            # Register zero-size placeholder parameters with a no-op weight_loader so vLLM's
            # safetensors loader cleanly skips any BF16 expert tensors in shared shards.
            def _noop_moe_loader(*args, **kwargs):
                return True
            for pname in ("w13_weight", "w2_weight"):
                p = torch.nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
                set_weight_attrs(p, {"weight_loader": _noop_moe_loader})
                layer.register_parameter(pname, p)

        def get_fused_moe_quant_config(self, layer):
            return None

        @torch.no_grad()
        def process_weights_after_loading(self, layer) -> None:
            tier = self.quant_config.get_moe_tier()
            st = tier.add_layer(self._layer_id)
            E, H, I = self._shape
            assert (st.E, st.H, st.I) == (E, H, I), (
                f"{self.prefix}: EXL3 ckpt {(st.E, st.H, st.I)} != model {(E, H, I)}"
            )
            self._tier = tier

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            assert self._tier is not None
            return self._tier.forward_topk(self._layer_id, x, topk_ids, topk_weights)

    return Exl3Qwen4MoEMethod
