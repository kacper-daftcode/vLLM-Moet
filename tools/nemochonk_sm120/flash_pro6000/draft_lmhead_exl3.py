# SPDX-License-Identifier: Apache-2.0
"""Lossless MTP Draft `lm_head` EXL3 K=4 / K=3 Direct SM120 SASS (WNT=4, Hardware PDL) for `MistralLarge5MTP`.

100% mathematically lossless for target outputs:
  - Target `MistralLarge5ForCausalLM.lm_head` stays on exact `EXL3 K=6`.
  - Draft `MistralLarge5MTP.lm_head` loads the rank's TP=1/2/4 vocab shard from a real-Hessian-calibrated
    `draft_lm_head_k4.safetensors` (`0.688 GiB` total -> `0.172 GiB/GPU` TP4, `99.61%` peaked Top-1)
    or `draft_lm_head_k3.safetensors` (`0.516 GiB`) and executes direct `cubit` SM120 SASS `WNT=4` PDL cubins
    via the unified `vllm_moet_flash_exl3_narrow` extension (`1,699-1,871 GB/s`, 0 FP16 cast overhead).
"""
from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

try:
    from .exl3_flash_linear import load_exl3_ext, load_narrow_sass_ext
except ImportError:
    from nano_1gpu.exl3_nano_linear import load_exl3_ext, load_narrow_sass_ext

_DRAFT_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_draft_workspace(device: torch.device, max_n: int, k_dim: int = 5632) -> tuple[torch.Tensor, torch.Tensor]:
    ws = _DRAFT_WS.get(device)
    need_a = 16 * k_dim
    need_c = 16 * max_n
    if ws is None or ws[0].numel() < need_a or ws[1].numel() < need_c:
        a_had = torch.zeros((need_a,), dtype=torch.float16, device=device)
        c_buf = torch.empty((need_c,), dtype=torch.float16, device=device)
        ws = (a_had, c_buf)
        _DRAFT_WS[device] = ws
    return ws


def _make_dense_desc(tr: torch.Tensor, a_ptr: int, c_ptr: int, n_out: int, bits: int, wnt: int = 4) -> torch.Tensor:
    twords = 8 * bits
    cols = wnt * 16
    group_bytes = wnt * twords * 4
    slice_gb = (n_out // 16) * twords * 4
    out_stride = n_out * 2
    n_groups = n_out // cols
    blobs = bytearray()
    tr0 = tr.data_ptr()
    for lg in range(n_groups):
        blobs += struct.pack("<QQQII", tr0 + lg * group_bytes, a_ptr, c_ptr + lg * cols * 2, slice_gb, out_stride)
    return torch.frombuffer(blobs, dtype=torch.uint8).to(tr.device).contiguous()


def _make_fused_desc(tr: torch.Tensor, svh: torch.Tensor, a_ptr: int, in_f: int, n_out: int, m_pad: int, bits: int) -> torch.Tensor:
    twords = 8 * bits
    n_g128 = n_out // 128
    slice_gb = (n_out // 16) * twords * 4
    blobs = bytearray()
    tr0 = tr.data_ptr()
    sv0 = svh.data_ptr()
    for lg in range(n_g128):
        blobs += struct.pack("<QQQII", tr0 + lg * 8 * twords * 4, a_ptr, sv0 + lg * 128 * 2, slice_gb, lg * 256)
    return torch.frombuffer(blobs, dtype=torch.uint8).to(tr.device).contiguous()


def _select_draft_fused_cubin(
    fused_dir: Path, bits: int, m_pad: int, n_out: int, in_f: int = 5632, *, is_170sm: bool = False
) -> tuple[str, str, int] | None:
    if bits == 4:
        if is_170sm and in_f == 5632 and n_out <= 131072:
            # RTX 5090 (170 SM) TP=4 & TP=2 fallback: wk=8 beats wk=4 (-25%..-32% TP=4; TP=2 routes to k4_pdl below)
            wk = 8
            ring = 2
        else:
            wk = 8 if in_f == 3072 else (4 if m_pad == 8 else 8)
            ring = 2
        sym = f"fe2_k4_m{m_pad}_k{in_f}_sk1_wk{wk}_r{ring}_pdl1"
    elif bits == 3:
        if is_170sm and in_f == 5632 and n_out <= 131072:
            # RTX 5090 (170 SM) TP=4 & TP=2: wk=8, ring=3 (m8) avoids 512 cliff & beats r2 (0 bit diffs!)
            wk = 8
            ring = 3 if m_pad == 8 else 2
        else:
            wk = 8 if in_f == 3072 else ((16 if n_out <= 65536 else 8) if m_pad == 8 else 8)
            ring = 2
        sym = f"fe2_k3_m{m_pad}_k{in_f}_sk1_wk{wk}_r{ring}_pdl1"
    else:
        return None
    search_dirs = [fused_dir]
    nano_fused = Path(__file__).resolve().parent.parent / "nano_1gpu" / "sass" / "fused"
    if nano_fused.is_dir() and nano_fused not in search_dirs:
        search_dirs.insert(0, nano_fused)
    for sd in search_dirs:
        cand = sd / f"{sym}.cubin"
        if cand.is_file():
            return str(cand), sym, 2 * wk  # wn=2 for K=3/4
    return None


def _select_draft_cubin(
    cubin_dir: Path, bits: int, m_pad: int, n_out: int, in_f: int = 5632, *, is_170sm: bool = False
) -> tuple[str, str, int, int]:
    suite = f"k{bits}_pdl"
    entry = f"exl3_dense_k{bits}_m{m_pad}_k{in_f}"
    # On 170-SM RTX 5090 TP=2 K=4 (N=131072): m8 uses wk16_r3 (-8.7..-11.4 us/call), m16 uses wk8 (-8.2..-8.4 us/call)
    use_k4_tp2_170_m8 = (is_170sm and bits == 4 and in_f == 5632 and n_out == 131072 and m_pad == 8)
    use_wk8 = (not use_k4_tp2_170_m8) and ((n_out >= 131072) or (m_pad == 16) or (is_170sm and bits == 3 and in_f == 5632))
    wk = 8 if use_wk8 else 16
    suffix = "_wk8" if use_wk8 else "_wk16"
    search_dirs = [cubin_dir]
    nano_sass = Path(__file__).resolve().parent.parent / "nano_1gpu" / "sass"
    if nano_sass.is_dir() and nano_sass not in search_dirs:
        search_dirs.append(nano_sass)
    cands = (
        (f"dense_k{bits}_m{m_pad}_k{in_f}_wk16_r3.cubin", f"dense_k{bits}_m{m_pad}_k{in_f}_wk16.cubin", f"dense_k{bits}_m{m_pad}_k{in_f}.cubin")
        if use_k4_tp2_170_m8
        else (f"dense_k{bits}_m{m_pad}_k{in_f}{suffix}.cubin", f"dense_k{bits}_m{m_pad}_k{in_f}.cubin")
    )
    for sd in search_dirs:
        for fn in cands:
            cand = sd / suite / fn
            if cand.is_file():
                return str(cand), entry, wk, 64  # WNT=4 -> 64 cols/CTA
    raise AssertionError(f"Missing draft EXL3 SASS cubin for k{bits} m{m_pad} k{in_f} in {search_dirs}")


class DraftExl3LMHeadMethod:
    """Standalone EXL3 K=4 / K=3 SM120 Direct SASS Hardware PDL LinearMethod for `MistralLarge5MTP.lm_head`."""

    def __init__(self, safetensors_path: str, cubin_dir: str | None = None, use_pdl: bool | None = None):
        self.safetensors_path = os.path.abspath(safetensors_path)
        default_dir = str(Path(__file__).resolve().parent / "sass")
        env_dir = (
            os.environ.get("VLLM_MOET_NANO_SASS_DIR", "").strip()
            or os.environ.get("VLLM_MOET_FLASH_SASS_DIR", "").strip()
            or default_dir
        )
        self.cubin_dir = Path(cubin_dir or env_dir)
        self.use_pdl = (os.environ.get("VLLM_MOET_FLASH_DRAFT_PDL", "1") != "0") if use_pdl is None else bool(use_pdl)

        self.bits: int = 0
        self.in_features: int = 0
        self.out_features: int = 0
        self.trellis: torch.Tensor | None = None
        self.suh: torch.Tensor | None = None
        self.svh: torch.Tensor | None = None
        self._a_had: torch.Tensor | None = None
        self._c_buf: torch.Tensor | None = None
        self._desc8: torch.Tensor | None = None
        self._desc16: torch.Tensor | None = None
        self._cub8: tuple[str, str, int, int] | None = None
        self._cub16: tuple[str, str, int, int] | None = None
        self._fused8: tuple[str, str, int, torch.Tensor] | None = None
        self._fused16: tuple[str, str, int, torch.Tensor] | None = None
        self._narrow_ext: Any = None
        self._exl3_ext: Any = None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        self.in_features = int(input_size_per_partition)
        self.out_features = int(sum(output_partition_sizes))
        if hasattr(layer, "weight"):
            delattr(layer, "weight")
        layer.register_parameter("weight", None)

    @torch.no_grad()
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        tp_size = int(getattr(layer, "tp_size", 1))
        if tp_size > 1 and hasattr(layer, "shard_indices"):
            si = layer.shard_indices
            o0, o1 = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
        else:
            o0, o1 = 0, self.out_features
        assert o0 % 128 == 0 and o1 % 128 == 0, f"Draft EXL3 vocab slice [{o0}, {o1}) must be 128-aligned"

        with safe_open(self.safetensors_path, framework="pt", device="cpu") as f:
            tr_full = f.get_tensor("output.trellis")
            suh_cpu = f.get_tensor("output.suh")
            svh_cpu = f.get_tensor("output.svh")
            assert "output.mul1" in f.keys(), f"{self.safetensors_path} must use EXL3 MUL1 codebook"

        bits = int(tr_full.shape[2] // 16)
        assert bits in (3, 4), f"Expected K=3 or K=4 draft lm_head, got K={bits}"
        self.bits = bits
        self.in_features = int(suh_cpu.shape[0])
        self.out_features = o1 - o0

        self.trellis = tr_full[:, o0 // 16 : o1 // 16, :].contiguous().to(device=dev)
        self.suh = suh_cpu.contiguous().to(device=dev)
        self.svh = svh_cpu[o0:o1].contiguous().to(device=dev)

        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        sms = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        self._is_170sm = sms < 176
        self._a_had, self._c_buf = _get_draft_workspace(dev, self.out_features, self.in_features)
        self._desc8 = _make_dense_desc(self.trellis, self._a_had.data_ptr(), self._c_buf.data_ptr(), self.out_features, bits, wnt=4)
        self._desc16 = _make_dense_desc(self.trellis, self._a_had.data_ptr(), self._c_buf.data_ptr(), self.out_features, bits, wnt=4)
        self._cub8 = _select_draft_cubin(self.cubin_dir, bits, 8, self.out_features, self.in_features, is_170sm=self._is_170sm)
        self._cub16 = _select_draft_cubin(self.cubin_dir, bits, 16, self.out_features, self.in_features, is_170sm=self._is_170sm)
        self._narrow_ext = load_narrow_sass_ext()
        self._exl3_ext = load_exl3_ext()
        fused_dir = Path(os.environ.get("VLLM_MOET_FLASH_FUSED_DIR", str(Path(__file__).resolve().parent / "sass_fused")))
        f8 = _select_draft_fused_cubin(fused_dir, bits, 8, self.out_features, self.in_features, is_170sm=self._is_170sm)
        f16 = _select_draft_fused_cubin(fused_dir, bits, 16, self.out_features, self.in_features, is_170sm=self._is_170sm)
        if f8 is not None and f16 is not None and hasattr(self._narrow_ext, "exl3_dense_sass_fused_bf16"):
            if (
                self._narrow_ext.exl3_splitk_preload(int(dev_idx), f8[0], f8[1]) == 0
                and self._narrow_ext.exl3_splitk_preload(int(dev_idx), f16[0], f16[1]) == 0
            ):
                d8 = _make_fused_desc(self.trellis, self.svh, self._a_had.data_ptr(), self.in_features, self.out_features, 8, bits)
                d16 = _make_fused_desc(self.trellis, self.svh, self._a_had.data_ptr(), self.in_features, self.out_features, 16, bits)
                self._fused8 = (f8[0], f8[1], f8[2], d8)
                self._fused16 = (f16[0], f16[1], f16[2], d16)
                # On 170-SM RTX 5090 K=3 TP=4 and K=4 TP=2, also preload k_pdl cubins!
                if self._is_170sm and self.in_features == 5632 and (
                    (bits == 3 and self.out_features <= 65536)
                    or (bits == 4 and self.out_features == 131072)
                ):
                    assert self._narrow_ext.exl3_splitk_preload(int(dev_idx), self._cub8[0], self._cub8[1]) == 0
                    assert self._narrow_ext.exl3_splitk_preload(int(dev_idx), self._cub16[0], self._cub16[1]) == 0
                return
        assert self._narrow_ext.exl3_splitk_preload(int(dev_idx), self._cub8[0], self._cub8[1]) == 0
        assert self._narrow_ext.exl3_splitk_preload(int(dev_idx), self._cub16[0], self._cub16[1]) == 0

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.trellis is None:
            self.process_weights_after_loading(layer)
        orig_shape = x.shape[:-1]
        orig_dtype = x.dtype
        x2d = x.reshape(-1, x.shape[-1])
        M = int(x2d.shape[0])
        xc = x2d if (orig_dtype == torch.bfloat16 and x2d.is_contiguous()) else x2d.to(torch.bfloat16).contiguous()

        if 0 < M <= 16 and self.in_features in (3072, 5632):
            m_pad = 8 if M <= 8 else 16
            y2d = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=xc.device)
            sv, swpc = (2, 4) if M == 1 else (1, 1)
            use_pdl_170 = (
                getattr(self, "_is_170sm", False)
                and self.in_features == 5632
                and (
                    (self.bits == 3 and self.out_features <= 65536 and (M <= 4 or M > 8))
                    or (self.bits == 4 and self.out_features == 131072)
                )
            )
            if (not use_pdl_170) and self._fused8 is not None and self._fused16 is not None:
                cub_path, sym, total_warps, desc = self._fused8 if m_pad == 8 else self._fused16
                self._narrow_ext.exl3_dense_sass_fused_bf16(
                    xc, y2d, desc, self._a_had, [self.suh.data_ptr()],
                    m_pad, total_warps, self.use_pdl, 33, cub_path, sym,
                    sv, swpc, 3, 1, None, None,
                )
            else:
                cub_path, entry, wk, cols_per_cta = self._cub8 if m_pad == 8 else self._cub16
                desc = self._desc8 if m_pad == 8 else self._desc16
                self._narrow_ext.exl3_dense_sass_k7_splitk_bf16(
                    xc, y2d, desc, self._a_had, self._c_buf,
                    [self.suh.data_ptr()], [self.svh.data_ptr()], [self.out_features],
                    m_pad, 1, wk, False, self.use_pdl, 33, 4,
                    cub_path, entry, swpc, 7, cols_per_cta, sv,
                )
        else:
            y2d = torch.empty((M, self.out_features), dtype=torch.bfloat16, device=xc.device)
            max_n = 16384
            w_buf = torch.empty((self.in_features * max_n,), dtype=torch.float16, device=xc.device)
            for n0 in range(0, self.out_features, max_n):
                n1 = min(n0 + max_n, self.out_features)
                w = w_buf[: self.in_features * (n1 - n0)].view(self.in_features, n1 - n0)
                self._exl3_ext.reconstruct_had_slice(
                    w, self.trellis, self.suh, self.svh[n0:], self.bits, False, True, n0
                )
                torch.mm(xc, w.to(torch.bfloat16), out=y2d[:, n0:n1])

        y = (y2d if orig_dtype == torch.bfloat16 else y2d.to(orig_dtype)).reshape(*orig_shape, self.out_features)
        if bias is not None:
            y = y + bias
        return y


def build_draft_exl3_lmhead_method(
    safetensors_path: str,
    cubin_dir: str | None = None,
    use_pdl: bool | None = None,
):
    from vllm.model_executor.layers.linear import LinearMethodBase

    class _VllmDraftExl3LMHeadMethod(DraftExl3LMHeadMethod, LinearMethodBase):
        pass

    return _VllmDraftExl3LMHeadMethod(safetensors_path, cubin_dir=cubin_dir, use_pdl=use_pdl)
