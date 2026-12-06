"""JIT loader for b12x_moe_drafter_splitk_sm120.cu: opt-in Split-K fused decode MoE for DSpark Drafter
(VLLM_MOET_B12X_MOE_DRAFTER_SPLITK=1, default 0).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_CTRL: dict[int, torch.Tensor] = {}
_PARTIALS: dict[int, torch.Tensor] = {}
CALLS = 0


@functools.lru_cache(maxsize=None)
def _ext():
    from torch.utils.cpp_extension import load

    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("VLLM_MOET_B12X_MOE_FUSED_ARCH", "12.0a")
    return load(
        name="vllm_moet_b12x_moe_drafter_splitk_sm120",
        sources=[str(_HERE / "b12x_moe_drafter_splitk_sm120.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        verbose=False,
    )


def _ctrl(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    c = _CTRL.get(idx)
    if c is None:
        ext = _ext()
        c = torch.empty(int(ext.ctrl_ints()), dtype=torch.int32, device=torch.device("cuda", idx))
        ext.ctrl_init(c)
        _CTRL[idx] = c
    return c


def _partials(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    p = _PARTIALS.get(idx)
    if p is None:
        ext = _ext()
        p = torch.empty(int(ext.partials_floats()), dtype=torch.float32, device=torch.device("cuda", idx))
        _PARTIALS[idx] = p
    return p


def moe_drafter_splitk(
    a_values, a_scales, w13, w13_scales, projections, intermediate, w2, w2_scales, topk_ids, topk_weights,
    alpha1, input_scale, alpha2, down_scale, route_output, num_pairs: int, num_topk: int, rows_capacity: int,
    k: int, n: int, swiglu_limit: float,
) -> None:
    sk = int(os.environ.get("VLLM_MOET_B12X_MOE_DRAFTER_SPLIT_K", "0"))
    ctas = int(os.environ.get("VLLM_MOET_B12X_MOE_DRAFTER_CTAS_PER_SM", "1"))
    pf = int(os.environ.get("VLLM_MOET_B12X_MOE_DRAFTER_PF", "0"))
    wp = int(os.environ.get("VLLM_MOET_B12X_MOE_DRAFTER_WRITE_PROJ", "0"))
    spin = int(os.environ.get("VLLM_MOET_B12X_MOE_DRAFTER_SPIN_NS", "128"))
    dev = route_output.device
    global CALLS
    CALLS += 1
    if CALLS == 1:
        import sys
        print(f"[vllm-moet drafter splitk, device {dev.index}] active (num_pairs={num_pairs}, rows_capacity={rows_capacity}, topk={num_topk}, split_k={sk}, ctas={ctas})", file=sys.stderr, flush=True)
    _ext().moe_drafter_splitk(
        a_values, a_scales, w13, w13_scales, projections, intermediate, w2, w2_scales, topk_ids,
        topk_weights, alpha1, input_scale, alpha2, down_scale, route_output, _ctrl(dev), _partials(dev),
        int(num_pairs), int(num_topk), int(rows_capacity), int(k), int(n), float(swiglu_limit),
        sk, ctas, pf, wp, spin,
    )
