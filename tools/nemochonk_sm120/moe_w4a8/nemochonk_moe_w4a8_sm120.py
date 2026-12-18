# SPDX-License-Identifier: Apache-2.0
"""Python wrapper and test/benchmark harness for native SM120 W4A8 MXFP4xMXFP8 MoE."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

_HERE = Path(__file__).resolve().parent
_EXT: Any = None
_WORKSPACES: dict[int, dict[str, Any]] = {}


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        _EXT = load(
            name="vllm_moet_nemochonk_moe_w4a8_sm120",
            sources=[str(_HERE / "nemochonk_moe_w4a8_sm120.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "-lineinfo",
            ],
            verbose=False,
        )
    return _EXT


def prepare_weights_sm120(
    w_raw: torch.Tensor,
    sf_raw: torch.Tensor,
    *,
    vmm_compress: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack [E, N, K/2] MXFP4 + [E, N, K/32] UE8M0 into SM120 step-major layout.

    When `vmm_compress=True`, moves the UE8M0 scale tensor into a device-private
    `CU_MEM_ALLOCATION_COMP_GENERIC=1` VMM allocation via GPU SM L2-ROP writeback
    (1.75x GDDR7 read bandwidth, 0 BAR1, 100% bit-exact).
    """
    w_prep, sf_prep = _ext().prepare_weights(w_raw.contiguous(), sf_raw.contiguous())
    # Expose contiguous step-major bytes as 3D uint8 views matching vLLM's (E, N, K//2) / (E, N, K//32) contract.
    w_prep = w_prep.view(torch.uint8).view(w_raw.shape)
    sf_prep = sf_prep.view(torch.uint8).view(sf_raw.shape)
    if vmm_compress:
        import sys

        vmm_dir = "/workspace/vllm-moet/tools/dsv41_sm120/moe_l2"
        for d in (os.environ.get("VLLM_MOET_VMM_DIR", ""), "/opt/vllm-moet/dsv41_sm120/moe_l2", vmm_dir):
            if d and os.path.isdir(d) and d not in sys.path:
                sys.path.insert(0, d)
        import vmm_compress_sm120 as vmm

        sf_prep = vmm.to_compressible_d2d(sf_prep, compress=True, via_sm_kernel=True, require_grant=True)
    return w_prep, sf_prep


def _get_ws(device: torch.device, max_m: int, topk: int, H: int, N: int, num_experts: int) -> dict[str, Any]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _WORKSPACES.get(dev_idx)
    max_pairs = max(max_m * topk, 640)
    max_chunks = max_pairs + num_experts
    if (
        ws is None
        or ws["max_m"] < max_m
        or ws["max_pairs"] < max_pairs
        or ws["H"] < H
        or ws["N"] < N
        or ws["E"] < num_experts
    ):
        ext = _ext()
        ctrl = torch.empty(ext.dec_ctrl_ints(), dtype=torch.int32, device=device)
        ext.dec_ctrl_init(ctrl)
        ws = {
            "max_m": max(max_m, 64),
            "max_pairs": max_pairs,
            "H": H,
            "N": N,
            "E": num_experts,
            "a_q": torch.empty((max(max_m, 64), H // 4), dtype=torch.uint32, device=device),
            "a_sf": torch.empty((max(max_m, 64), H // 128), dtype=torch.uint32, device=device),
            "inter_q": torch.empty((max_pairs, N // 4), dtype=torch.uint32, device=device),
            "inter_sf": torch.empty((max_pairs, N // 128), dtype=torch.uint32, device=device),
            "route_out": torch.empty((max_pairs, H), dtype=torch.bfloat16, device=device),
            "ctrl": ctrl,
            "counts": torch.empty(num_experts, dtype=torch.int32, device=device),
            "offsets": torch.empty(num_experts + 1, dtype=torch.int32, device=device),
            "cursors": torch.empty(num_experts, dtype=torch.int32, device=device),
            "sorted_pairs": torch.empty(max_pairs, dtype=torch.int32, device=device),
            "chunk_expert": torch.empty(max_chunks, dtype=torch.int32, device=device),
            "chunk_start": torch.empty(max_chunks, dtype=torch.int32, device=device),
            "chunk_nrows": torch.empty(max_chunks, dtype=torch.int32, device=device),
            "total_chunks": torch.empty(1, dtype=torch.int32, device=device),
        }
        _WORKSPACES[dev_idx] = ws
    return ws


def run_moe_w4a8_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w1_sf: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    output: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
    H: int = 1536,
    N: int = 1792,
    num_experts: int = 512,
    decode_max_m: int = 64,
    pf_depth: int = 4,
    use_ef: int = 1,
) -> torch.Tensor:
    M = hidden_states.shape[0]
    if M == 0:
        return output
    topk = topk_ids.shape[1]
    ws = _get_ws(hidden_states.device, M, topk, H, N, num_experts)
    ext = _ext()
    a_q = ws["a_q"][:M]
    a_sf = ws["a_sf"][:M]
    ext.quant_bf16_mxfp8(hidden_states.contiguous(), a_q, a_sf)

    num_pairs = M * topk
    inter_q = ws["inter_q"][:num_pairs]
    inter_sf = ws["inter_sf"][:num_pairs]
    route_out = ws["route_out"][:num_pairs]
    ids_c = topk_ids.to(torch.int32).contiguous()
    w_c = topk_weights.to(torch.float32).contiguous()

    if M <= decode_max_m and num_pairs <= 640 and num_experts <= 512:
        ext.moe_fused_decode(
            a_q, a_sf, w1, w1_sf, inter_q, inter_sf, w2, w2_sf,
            ids_c, w_c, route_out, output, ws["ctrl"],
            float(clamp_scale), H, N, num_experts, pf_depth, use_ef,
        )
    else:
        ext.moe_prefill(
            a_q, a_sf, w1, w1_sf, inter_q, inter_sf, w2, w2_sf,
            ids_c, w_c, route_out, output,
            ws["counts"], ws["offsets"], ws["cursors"], ws["sorted_pairs"],
            ws["chunk_expert"], ws["chunk_start"], ws["chunk_nrows"], ws["total_chunks"],
            float(clamp_scale), H, N, num_experts, use_ef,
        )
    return output
