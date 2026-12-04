# SPDX-License-Identifier: Apache-2.0
"""Loader & shared device scratch for vllm_moet_qwen4_exl3_sm120 (cubit SASS MoE + SM120 dense)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_EXT = None
_DENSE_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
_DENSE_SASS_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def default_cubin_dir() -> str:
    env = os.environ.get("VLLM_MOET_QWEN4_CUBIN_DIR")
    if env and os.path.isdir(env):
        return env
    cand = _DIR.parent / "sass" / "out"
    return str(cand)


def load_sm120_ext(verbose: bool = False):
    global _EXT
    if _EXT is not None:
        return _EXT

    build_dir = os.environ.get("VLLM_QWEN4_EXL3_SM120_BUILD_DIR") or str(_DIR / "build")
    prebuilt = os.path.join(build_dir, "vllm_moet_qwen4_exl3_sm120.so")
    if os.path.isfile(prebuilt) and os.environ.get("VLLM_QWEN4_EXL3_SM120_REBUILD", "0") != "1":
        spec = importlib.util.spec_from_file_location("vllm_moet_qwen4_exl3_sm120", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT

    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("TORCH_CUDA_ARCH_LIST", "12.0")
    extra_inc = []
    for cand in (
        "/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include",
        "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include",
    ):
        if os.path.isdir(cand):
            extra_inc.append(cand)
    _EXT = load(
        name="vllm_moet_qwen4_exl3_sm120",
        sources=[str(_DIR / "qwen4_exl3_sm120.cu")],
        build_directory=build_dir,
        extra_include_paths=extra_inc,
        extra_cuda_cflags=["-O3", "-lineinfo"],
        verbose=verbose,
    )
    return _EXT


def get_dense_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _DENSE_WS.get(device)
    if ws is not None:
        return ws
    # Supports up to M=32 (4 chunks of 8), 2048 N-blocks (262K cols), split-K up to 16 -> ~24 MiB
    # Narrower N <= 128 blocks use ksplit <= 16; wide N >= 340 (lm_head) uses ksplit = 1 (0 partials)
    max_ctr = 4 * 2048
    max_part = 4 * 128 * 16 * 8 * 128  # 8.39M floats = 32 MiB
    counters = torch.zeros((max_ctr,), dtype=torch.int32, device=device)
    partials = torch.empty((max_part,), dtype=torch.float32, device=device)
    _DENSE_WS[device] = (counters, partials)
    return counters, partials


def get_dense_sass_workspace(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _DENSE_SASS_WS.get(device)
    if ws is not None:
        return ws
    # Shared scratch across all layers for cubit SM120 SASS K=7 dense canons (< 1 MiB total!)
    # a_had: up to 4 shards x 16 rows x 4096 fp16 = 512 KiB
    # c_buf: up to 16 rows x 16384 cols fp16 = 512 KiB
    a_had = torch.empty((4 * 16 * 4096,), dtype=torch.float16, device=device)
    c_buf = torch.empty((16 * 16384,), dtype=torch.float16, device=device)
    _DENSE_SASS_WS[device] = (a_had, c_buf)
    return a_had, c_buf
