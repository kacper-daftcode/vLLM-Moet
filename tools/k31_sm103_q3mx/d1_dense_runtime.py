#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Phase 2 (D1) Dense tcgen05 MXFP6 (6.25 bpw) / MXFP8 (8.25 bpw) Runtime for Kimi-K3.1-Pro on B300.

Wraps the silicon-verified `d1_tcgen05_dense.cu` (`libd1_tcgen05_dense.so`) kernel
(31.51 dB SQNR MXFP8 / 25.56 dB SQNR MXFP6, -1.404 ms speedup at T=8, -2.228 ms at T=1)
into drop-in vLLM adapters for:
  - `DecodeProjection` (`D1DecodeProjection`) in `SpecializedDecode` (`B=1..320`),
  - `SharedFront` (`D1ProjectionAdapter`) for `shared_experts.{gate_up_proj, down_proj}`,
  - Stock eager / prefill `ColumnParallelLinear`, `MergedColumnParallelLinear`,
    `RowParallelLinear`, and `ReplicatedLinear` (`install_d1_linear_forward`).

Toggleable via `VLLM_K31_D1_DENSE=mxfp6|mxfp8|off` (default `off` unless opted in).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
CU_SRC = SCRIPT_DIR / "d1_tcgen05_dense.cu"
DEFAULT_SO_PATHS = (
    Path("/opt/vllm-moet/k31_sm103_q3mx/libd1_tcgen05_dense.so"),
    SCRIPT_DIR / "libd1_tcgen05_dense.so",
    Path("/tmp/q3mx-bench/libd1_tcgen05_dense.so"),
)

A_FMT_MXFP8 = 0
A_FMT_MXFP6 = 4

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_E3M2_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_SCRATCH_CACHE: dict[torch.device, "D1Scratch"] = {}


def d1_dense_mode() -> str:
    """Return normalized D1 mode: `'mxfp6'`, `'mxfp8'`, or `'off'`."""
    raw = os.environ.get("VLLM_K31_D1_DENSE", "off").strip().lower()
    if raw in ("mxfp6", "fp6", "e3m2", "6"):
        return "mxfp6"
    if raw in ("mxfp8", "fp8", "e4m3", "8"):
        return "mxfp8"
    return "off"


def d1_dense_enabled() -> bool:
    return d1_dense_mode() != "off"


def resolve_d1_so_path(so_path: Optional[Path] = None) -> Path:
    if so_path is not None:
        return Path(so_path)
    env_p = os.environ.get("VLLM_K31_D1_SO", "").strip()
    if env_p:
        return Path(env_p)
    for cand in DEFAULT_SO_PATHS:
        if cand.is_file():
            return cand
    return DEFAULT_SO_PATHS[-1]


def load_d1_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    path = resolve_d1_so_path(so_path)
    if path in _LIB_CACHE:
        return _LIB_CACHE[path]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "nvcc",
            "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler", "-fPIC",
            str(CU_SRC),
            "-o", str(path),
            "-lcuda",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(path))
    if hasattr(lib, "d1_init_kernels"):
        lib.d1_init_kernels.argtypes = []
        lib.d1_init_kernels.restype = ctypes.c_int
        init_rc = lib.d1_init_kernels()
        if init_rc != 0:
            raise RuntimeError(f"d1_init_kernels failed cudaError={init_rc}")
    lib.d1_create_tmap.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.d1_create_tmap.restype = ctypes.c_int
    lib.d1_quantize_x.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.d1_quantize_x.restype = ctypes.c_int
    lib.d1_gemm_run.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.d1_gemm_run.restype = ctypes.c_int
    _LIB_CACHE[path] = lib
    return lib


def build_e3m2_lut(device: torch.device) -> torch.Tensor:
    if device in _E3M2_LUT_CACHE:
        return _E3M2_LUT_CACHE[device]
    lut = []
    for code in range(64):
        s = -1.0 if (code >> 5) & 1 else 1.0
        e = (code >> 2) & 7
        m = code & 3
        if e == 0:
            val = s * (m / 4.0) * (2.0 ** -2)
        else:
            val = s * (1.0 + m / 4.0) * (2.0 ** (e - 3))
        lut.append(val)
    t = torch.tensor(lut, dtype=torch.float32, device=device)
    _E3M2_LUT_CACHE[device] = t
    return t


def swizzle_sfa_to_tmem(sf_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[N, K // 32]` UE8M0 scales into Blackwell tcgen05 32x4 TMEM layout `[N//128, K//128, 512]`."""
    n, k32 = sf_u8.shape
    assert n % 128 == 0 and k32 % 4 == 0, f"Bad scale shape {(n, k32)}"
    t = sf_u8.view(n // 128, 4, 32, k32 // 4, 4)
    return t.permute(0, 3, 2, 1, 4).contiguous().view(n // 128, k32 // 4, 512)


@torch.no_grad()
def pack_e3m2_6bit(codes_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[N, K]` 6-bit codes (values 0..63) into `[N, K * 3 // 4]` uint8 for TMA 16U6_ALIGN16B."""
    n, k = codes_u8.shape
    assert k % 4 == 0
    c = codes_u8.to(torch.int32).view(n, k // 4, 4)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    b0 = (c0 & 0x3F) | ((c1 & 0x03) << 6)
    b1 = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)
    b2 = ((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2)
    return torch.stack((b0, b1, b2), dim=-1).to(torch.uint8).reshape(n, k * 3 // 4).contiguous()


@torch.no_grad()
def quantize_weight_mxfp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 -> `(w_e4m3_u8 [N, K], sf_u8 [N, K//32])` (~31.51 dB SQNR)."""
    n, k = w_bf16.shape
    w = w_bf16.float().view(n, k // 32, 32)
    amax = w.abs().amax(dim=-1)
    bits = amax.view(torch.int32)
    e = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    sf = torch.where(
        e == 0,
        torch.zeros_like(e),
        (e - 8 + (mant > 0x600000).to(torch.int32)).clamp(0, 254),
    )
    sf_u8 = sf.to(torch.uint8)
    inv_scale = torch.where(
        sf == 0,
        torch.zeros_like(amax),
        torch.pow(2.0, 127.0 - sf.float()),
    )
    q_fp8 = (w * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q_fp8.view(torch.uint8).view(n, k).contiguous(), sf_u8.contiguous()


@torch.no_grad()
def quantize_weight_mxfp6_e3m2(
    w_bf16: torch.Tensor,
    e3m2_lut: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 -> `(w_packed_u8 [N, K*3//4], sf_u8 [N, K//32])` (~25.56 dB SQNR).

    Chunked across rows (`<= 1024` rows/chunk) so peak temporary FP32 memory stays `< 160 MiB`.
    """
    n, k = w_bf16.shape
    dev = w_bf16.device
    lut = build_e3m2_lut(dev) if e3m2_lut is None else e3m2_lut
    pos_lut = lut[:32]
    mids = 0.5 * (pos_lut[:-1] + pos_lut[1:])

    packed_out = torch.empty((n, k * 3 // 4), dtype=torch.uint8, device=dev)
    sf_out = torch.empty((n, k // 32), dtype=torch.uint8, device=dev)

    row_chunk = 1024
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        w = w_bf16[r0:r1].float().view(r1 - r0, k // 32, 32)
        amax = w.abs().amax(dim=-1).clamp(min=1e-30)
        base_exp = (torch.ceil(torch.log2(amax / 28.0)).to(torch.int32) + 127).clamp(1, 254)
        sign_bit = (w < 0).to(torch.int32) << 5
        w_abs = w.abs()

        best_err = torch.full((r1 - r0, k // 32), float("inf"), device=dev)
        best_exp = base_exp.clone()
        best_codes = torch.zeros((r1 - r0, k // 32, 32), dtype=torch.int32, device=dev)

        for delta in (-1, 0, 1):
            exp = (base_exp + delta).clamp(1, 254)
            inv_s = torch.pow(2.0, 127.0 - exp.float()).unsqueeze(-1)
            s = torch.pow(2.0, exp.float() - 127.0).unsqueeze(-1)
            scaled = w_abs * inv_s
            idx = torch.bucketize(scaled, mids).clamp(0, 31).to(torch.int32)
            recon = pos_lut[idx] * s
            err = (w_abs - recon).square().sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_exp = torch.where(better, exp, best_exp)
            best_codes = torch.where(better.unsqueeze(-1), idx | sign_bit, best_codes)

        zero_blk = amax <= 1e-29
        best_exp = torch.where(zero_blk, torch.zeros_like(best_exp), best_exp)
        best_codes = torch.where(zero_blk.unsqueeze(-1), torch.zeros_like(best_codes), best_codes)

        packed_out[r0:r1] = pack_e3m2_6bit(best_codes.view(r1 - r0, k).to(torch.uint8))
        sf_out[r0:r1] = best_exp.to(torch.uint8)

    return packed_out, sf_out


def select_d1_mode_and_split_k(t: int, n_pad: int, k_pad: int, sms: int = 148) -> tuple[int, int]:
    """Select verified optimal `(mode, split_k)` for `d1_gemm_run` across decode and prefill."""
    n_tiles = max(1, n_pad // 128)
    k_stages = max(1, k_pad // 256)
    if t <= 8:
        # Mode 0: N_MMA=8 fused 4-lane X quantizer (wins T=1..8 by 1.17x-2.17x vs BF16)
        target_sk = max(1, min(12, sms // n_tiles))
        # Ensure k_stages splits evenly or cleanly without idle splits
        sk = min(target_sk, k_stages)
        return 0, sk
    if t <= 24:
        # Mode 3: N_MMA=24 prepacked X
        return 3, 1
    # Mode 2: N_MMA=128 prepacked X, L2-shared W (handles T=25..8192 cleanly)
    return 2, 1


class D1Scratch:
    """Shared per-device CUDA-Graph-safe scratch workspace for all D1 dense layers."""

    def __init__(self, device: torch.device, max_t: int = 8192, max_n: int = 8576, max_k: int = 7168):
        self.device = device
        self.max_t = max_t
        self.max_n = max_n
        self.max_k = max_k
        # Prepacked X buffer for mode 2 (N_MMA=128) / mode 3 (N_MMA=24): worst-case T_pad * K
        t_pad = ((max_t + 127) // 128) * 128
        self.x_swiz = torch.empty((t_pad * max_k,), dtype=torch.uint8, device=device)
        # SFB TMEM scales: [t_tiles, k_stages * 2, 512]
        self.sfb_tmem = torch.empty(((t_pad // 128 + 1) * (max_k // 128) * 512,), dtype=torch.uint8, device=device)
        # Split-K FP32 partials for decode: kernel indexes `Partials[k_split * T * N]` with
        # `split_k <= 12` and `T <= 24` -> must hold `12 * 24 * max_n` floats (never OOB!).
        self.partials = torch.empty((12 * 24 * max_n,), dtype=torch.float32, device=device)
        # Self-resetting last-CTA done counters
        self.done_cnt = torch.zeros((max(1024, (max_n // 128) * 16),), dtype=torch.int32, device=device)
        # Padded BF16 output scratch when N_orig % 128 != 0 (e.g. KDA 6288 -> 6400)
        self.out_pad = torch.empty((max_t, max_n), dtype=torch.bfloat16, device=device)
        # Small BF16 buffer for SharedFront float32 output & Layer-0 PreparedDenseMLP (T <= 64)
        self.shared_bf16 = torch.empty((64, max_n), dtype=torch.bfloat16, device=device)
        # Graph-safe K-padding scratch for Layer-0 down_proj (`K=4224 -> 4352`) at decode `T <= 64`
        self.x_pad_decode = torch.zeros((64, 4352), dtype=torch.bfloat16, device=device)

    def ensure_capacity(self, t: int, n_pad: int, k_pad: int) -> None:
        if t <= self.max_t and n_pad <= self.max_n and k_pad <= self.max_k:
            return
        self.max_t = max(self.max_t, t)
        self.max_n = max(self.max_n, n_pad)
        self.max_k = max(self.max_k, k_pad)
        t_pad = ((self.max_t + 127) // 128) * 128
        self.x_swiz = torch.empty((t_pad * self.max_k,), dtype=torch.uint8, device=self.device)
        self.sfb_tmem = torch.empty(
            ((t_pad // 128 + 1) * (self.max_k // 128) * 512,),
            dtype=torch.uint8,
            device=self.device,
        )
        self.partials = torch.empty((12 * 24 * self.max_n,), dtype=torch.float32, device=self.device)
        self.done_cnt = torch.zeros((max(1024, (self.max_n // 128) * 16),), dtype=torch.int32, device=self.device)
        self.out_pad = torch.empty((self.max_t, self.max_n), dtype=torch.bfloat16, device=self.device)
        self.shared_bf16 = torch.empty((64, self.max_n), dtype=torch.bfloat16, device=self.device)


def get_d1_scratch(device: torch.device) -> D1Scratch:
    if device not in _SCRATCH_CACHE:
        _SCRATCH_CACHE[device] = D1Scratch(device)
    return _SCRATCH_CACHE[device]


def _packed_rows(storage: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    # The CUDA ABI takes T, N, K but no strides. A rectangular slice would
    # keep the maximum workspace width as its pitch on all rows after row 0.
    return storage.view(-1)[: rows * cols].view(rows, cols)


class D1QuantWeight:
    """Quantized MXFP6/MXFP8 weight + 128B CUtensorMap executing `d1_tcgen05_dense.cu`."""

    def __init__(
        self,
        w_q: torch.Tensor,
        sfa_tmem: torch.Tensor,
        *,
        n_orig: int,
        k_orig: int,
        n_pad: int,
        k_pad: int,
        fmt: str,
        so_path: Optional[Path] = None,
    ) -> None:
        self.w_q = w_q.contiguous()
        self.sfa_tmem = sfa_tmem.contiguous()
        self.n_orig = int(n_orig)
        self.k_orig = int(k_orig)
        self.n_pad = int(n_pad)
        self.k_pad = int(k_pad)
        self.fmt = fmt
        self.a_fmt = A_FMT_MXFP6 if fmt == "mxfp6" else A_FMT_MXFP8
        self.device = self.w_q.device
        self.sms = (
            torch.cuda.get_device_properties(self.device).multi_processor_count
            if self.device.type == "cuda"
            else 148
        )
        self._tmap = (ctypes.c_ubyte * 128)()
        self.lib: Optional[ctypes.CDLL] = None
        if self.device.type == "cuda":
            self.lib = load_d1_lib(so_path)
            rc = self.lib.d1_create_tmap(
                ctypes.byref(self._tmap),
                ctypes.c_void_p(self.w_q.data_ptr()),
                self.a_fmt,
                self.n_pad,
                self.k_pad,
            )
            if rc != 0:
                raise RuntimeError(
                    f"d1_create_tmap(fmt={fmt}, N={n_pad}, K={k_pad}) failed CUresult={rc}"
                )

    @classmethod
    @torch.no_grad()
    def from_bf16(
        cls,
        weight_bf16: torch.Tensor,
        fmt: str = "mxfp6",
        so_path: Optional[Path] = None,
    ) -> "D1QuantWeight":
        assert weight_bf16.dim() == 2, f"Expected 2D weight, got {tuple(weight_bf16.shape)}"
        n_orig, k_orig = weight_bf16.shape
        n_pad = ((n_orig + 127) // 128) * 128
        k_pad = ((k_orig + 255) // 256) * 256
        if n_pad != n_orig or k_pad != k_orig:
            w = torch.zeros((n_pad, k_pad), dtype=torch.bfloat16, device=weight_bf16.device)
            w[:n_orig, :k_orig].copy_(weight_bf16)
        else:
            w = weight_bf16.to(torch.bfloat16).contiguous()

        if fmt == "mxfp6":
            w_q, sf_u8 = quantize_weight_mxfp6_e3m2(w)
        elif fmt == "mxfp8":
            w_q, sf_u8 = quantize_weight_mxfp8(w)
        else:
            raise ValueError(f"Unsupported D1 format: {fmt}")
        sfa_tmem = swizzle_sfa_to_tmem(sf_u8)
        return cls(
            w_q,
            sfa_tmem,
            n_orig=n_orig,
            k_orig=k_orig,
            n_pad=n_pad,
            k_pad=k_pad,
            fmt=fmt,
            so_path=so_path,
        )

    def vram_bytes(self) -> int:
        return self.w_q.numel() * self.w_q.element_size() + self.sfa_tmem.numel() * self.sfa_tmem.element_size()

    def run(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute `Y[T, N_orig] = X[T, K_orig] @ W^T` in BF16 via `d1_tcgen05_dense.cu`."""
        assert self.lib is not None, "D1QuantWeight.run requires CUDA device"
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.k_orig)
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        t = int(x2d.shape[0])
        if t == 0:
            res = out if out is not None else torch.empty((*orig_shape, self.n_orig), dtype=torch.bfloat16, device=self.device)
            return res

        ws = get_d1_scratch(self.device)
        ws.ensure_capacity(t, self.n_pad, self.k_pad)
        if self.k_pad != self.k_orig:
            if t <= ws.x_pad_decode.shape[0] and self.k_pad <= ws.x_pad_decode.shape[1]:
                x_in = _packed_rows(ws.x_pad_decode, t, self.k_pad)
                x_in[:, : self.k_orig].copy_(x2d)
                x_in[:, self.k_orig :].zero_()
            else:
                x_in = torch.zeros((t, self.k_pad), dtype=torch.bfloat16, device=self.device)
                x_in[:, : self.k_orig].copy_(x2d)
        else:
            x_in = x2d.contiguous()

        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

        mode, split_k = select_d1_mode_and_split_k(t, self.n_pad, self.k_pad, self.sms)
        if mode in (2, 3, 4):
            n_mma = 128 if mode == 2 else (24 if mode == 3 else 8)
            qrc = self.lib.d1_quantize_x(
                ctypes.c_void_p(x_in.data_ptr()),
                ctypes.c_void_p(ws.x_swiz.data_ptr()),
                ctypes.c_void_p(ws.sfb_tmem.data_ptr()),
                n_mma,
                t,
                self.k_pad,
                stream,
            )
            if qrc != 0:
                raise RuntimeError(f"d1_quantize_x failed cudaError={qrc}")

        need_pad_out = (self.n_pad != self.n_orig) or (out is None) or (out.dtype != torch.bfloat16) or (not out.is_contiguous())
        if not need_pad_out:
            assert out is not None
            out_buf = out.reshape(t, self.n_pad)
        else:
            out_buf = _packed_rows(ws.out_pad, t, self.n_pad)

        rc = self.lib.d1_gemm_run(
            ctypes.byref(self._tmap),
            ctypes.c_void_p(self.sfa_tmem.data_ptr()),
            ctypes.c_void_p(x_in.data_ptr()),
            ctypes.c_void_p(ws.x_swiz.data_ptr()),
            ctypes.c_void_p(ws.sfb_tmem.data_ptr()),
            ctypes.c_void_p(out_buf.data_ptr()),
            ctypes.c_void_p(ws.partials.data_ptr()),
            ctypes.c_void_p(ws.done_cnt.data_ptr()),
            self.a_fmt,
            mode,
            t,
            self.n_pad,
            self.k_pad,
            split_k,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"d1_gemm_run(fmt={self.fmt}, mode={mode}, T={t}) failed cudaError={rc}")

        if not need_pad_out:
            return out  # type: ignore[return-value]
        sliced = out_buf[:, : self.n_orig]
        if out is not None:
            out.copy_(sliced.reshape(out.shape))
            return out
        return sliced.clone().reshape(*orig_shape, self.n_orig)


class D1DecodeProjection:
    """Drop-in replacement for `specialized_decode.cutedsl.gemm.decode.DecodeProjection`."""

    def __init__(self, d1_weight: D1QuantWeight, batches: tuple[int, ...]) -> None:
        self.d1_weight = d1_weight
        self.weight = d1_weight.w_q
        kind = f"d1_{d1_weight.fmt}"
        self.kinds = {b: kind for b in batches}
        self.engines = {b: self.run for b in batches}

    def engine(self, rows: int) -> str:
        return self.kinds.get(rows, f"d1_{self.d1_weight.fmt}")

    def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        return self.d1_weight.run(x, out=out)


class D1SharedProjection:
    """Drop-in replacement for `SharedFront` / `PreparedDenseMLP` `PreparedProjection`."""

    def __init__(self, d1_weight: D1QuantWeight, *, output_dtype: torch.dtype = torch.bfloat16) -> None:
        self.d1_weight = d1_weight
        self.output_dtype = output_dtype

    def prepare(self) -> "D1SharedProjection":
        return self

    def run(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] > self.d1_weight.k_orig:
            x = x[..., : self.d1_weight.k_orig]
        if self.output_dtype == torch.bfloat16 and out.dtype == torch.bfloat16:
            return self.d1_weight.run(x, out=out)
        ws = get_d1_scratch(self.d1_weight.device)
        t = int(x.shape[0])
        if t <= ws.shared_bf16.shape[0] and self.d1_weight.n_orig <= ws.shared_bf16.shape[1]:
            tmp = _packed_rows(ws.shared_bf16, t, self.d1_weight.n_orig)
            self.d1_weight.run(x, out=tmp)
            out.copy_(tmp)
            return out
        return self.d1_weight.run(x, out=out)


def quantize_vllm_linear_inplace(
    linear: nn.Module,
    fmt: str,
    *,
    reduce_results: Optional[bool] = None,
) -> Optional[D1QuantWeight]:
    """Quantize a vLLM linear layer's BF16 `weight` into `D1QuantWeight`, freeing the BF16 buffer.

    Keeps `linear.weight.data` pointing to the packed uint8 `w_q` tensor so `prefetch.py`
    automatically prefetches the exact compressed bytes into L2 with 16-byte alignment.
    """
    existing = getattr(linear, "_d1_weight", None)
    if existing is not None:
        return existing
    w = getattr(linear, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2 or w.dtype != torch.bfloat16:
        return None
    d1 = D1QuantWeight.from_bf16(w.data, fmt=fmt)
    bias = getattr(linear, "bias", None)
    if reduce_results is None:
        reduce_results = bool(getattr(linear, "reduce_results", False))
    linear._d1_weight = d1
    linear._d1_orig_shape = (d1.n_orig, d1.k_orig)
    # Free BF16 tensor and alias `.weight` data to packed `w_q` for L2 prefetchers.
    w.data = d1.w_q

    def _d1_forward(input_: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        out = d1.run(input_)
        if reduce_results:
            from vllm.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        if bias is not None and not getattr(linear, "skip_bias_add", False):
            out = out + bias
            return out, None
        return out, bias if getattr(linear, "skip_bias_add", False) else None

    linear.forward = _d1_forward  # type: ignore[method-assign]
    return d1


def quantize_packed_dsa_projection_inplace(attention: nn.Module, fmt: str) -> Optional[D1QuantWeight]:
    """Quantize `attention.packed_projection` `[q_a | kv_a | gate | wk | wv]` into `D1QuantWeight`
    and bind slice-backed forwards onto the 3 component projections so BF16 `packed_projection` is freed."""
    existing = getattr(attention, "_d1_packed_projection", None)
    if existing is not None:
        return existing
    packed = getattr(attention, "packed_projection", None)
    if not isinstance(packed, torch.Tensor) or packed.dim() != 2 or packed.dtype != torch.bfloat16:
        return None
    linears = (
        attention.fused_qkv_a_proj,
        attention.g_proj,
        attention.dsa_indexer.wkv_index,
    )
    row_ranges: list[tuple[nn.Module, int, int]] = []
    row = 0
    for lin in linears:
        rows = int(lin.weight.shape[0])
        row_ranges.append((lin, row, row + rows))
        row += rows

    d1 = D1QuantWeight.from_bf16(packed, fmt=fmt)
    attention._d1_packed_projection = d1
    attention.packed_projection = d1.w_q  # Frees full BF16 packed tensor; keeps prefetch.py valid!

    for lin, r0, r1 in row_ranges:
        lin._d1_parent_packed = d1
        lin._d1_row_slice = (r0, r1)
        lin.weight.data = torch.empty((0,), dtype=torch.uint8, device=d1.device)
        bias = getattr(lin, "bias", None)

        def _make_slice_fwd(s0: int, s1: int, b: Optional[torch.Tensor], mod: nn.Module):
            def _fwd(x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                full = d1.run(x)
                out = full[..., s0:s1].contiguous()
                if b is not None and not getattr(mod, "skip_bias_add", False):
                    out = out + b
                    return out, None
                return out, b if getattr(mod, "skip_bias_add", False) else None

            return _fwd

        lin.forward = _make_slice_fwd(r0, r1, bias, lin)  # type: ignore[method-assign]

    return d1
