# SPDX-License-Identifier: Apache-2.0
"""Python wrapper for NemoChonk-Nano Wave-3 SM120 zero-SMEM 256-bit latent projection
& wide-residual kernels (`sm120_nano_latent_proj.cu`)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import torch

_EXT: Any = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    build_dir = os.environ.get(
        "VLLM_MOET_NANO_1GPU_BUILD_DIR",
        "/opt/vllm-moet/nemochonk_sm120/nano_1gpu/build",
    )
    prebuilt = os.path.join(build_dir, "vllm_moet_sm120_nano_latent_proj.so")
    if os.path.isfile(prebuilt):
        spec = importlib.util.spec_from_file_location("vllm_moet_sm120_nano_latent_proj", prebuilt)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EXT = mod
        return _EXT
    from torch.utils.cpp_extension import load

    os.makedirs(build_dir, exist_ok=True)
    src = str(Path(__file__).resolve().parent / "sm120_nano_latent_proj.cu")
    _EXT = load(
        name="vllm_moet_sm120_nano_latent_proj",
        sources=[src],
        build_directory=build_dir,
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
        verbose=False,
    )
    return _EXT


def warmup_nano_latent_sm120() -> None:
    _load_ext().warmup_nano_latent_sm120()


def nano_down_proj_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    y = _load_ext().nano_down_proj_bf16_sm120(x2d, w)
    return y.reshape(*orig_shape, 768)


def nano_down_proj_mxfp8(
    x: torch.Tensor, w: torch.Tensor, q_out: torch.Tensor, sf_out: torch.Tensor, use_pdl: bool = True
) -> None:
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    _load_ext().nano_down_proj_mxfp8_sm120(x2d, w, q_out, sf_out, bool(use_pdl))


def nano_up_proj_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    y = _load_ext().nano_up_proj_bf16_sm120(x2d, w)
    return y.reshape(*orig_shape, 3072)


def nano_wide_residual_h3072(
    streams: torch.Tensor,
    update: torch.Tensor | None,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor | None,
    retention_logit: torch.Tensor | None,
    max_forget: float,
    new_streams: torch.Tensor | None,
    read_logit1: torch.Tensor,
    weight1: torch.Tensor,
    eps1: float,
    out1: torch.Tensor,
    read_logit2: torch.Tensor | None,
    weight2: torch.Tensor | None,
    eps2: float,
    out2: torch.Tensor | None,
) -> None:
    _load_ext().nano_wide_residual_h3072_sm120(
        streams,
        update,
        extra_update,
        write_logit,
        retention_logit,
        float(max_forget),
        new_streams,
        read_logit1,
        weight1,
        float(eps1),
        out1,
        read_logit2,
        weight2,
        float(eps2),
        out2,
    )
