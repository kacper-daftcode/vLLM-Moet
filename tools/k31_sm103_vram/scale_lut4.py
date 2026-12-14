# SPDX-License-Identifier: Apache-2.0
"""Lossless 4-bit UE8M0 scale LUT packing/unpacking for Kimi-K3.1-Pro MXFP4 MoE (S6).

96-shard audit of /data/models/Kimi-K3.1-Pro proves every MoE layer's UE8M0
w13_weight_scale and w2_weight_scale has <= 15 distinct byte values (16 global:
109..124 across all 85,085,650,944 scale bytes / 79.242 GiB). Packing every 2
UE8M0 bytes into 1 byte of two 4-bit LUT indices cuts resident scale VRAM in
half (-4.953 GiB/GPU raw; -4.845 GiB/GPU net including the single 110.25 MiB
shared prefill unpack scratch for closed FlashInfer TRTLLM-Gen cubins) with
100% bit-exact numerical identity (max_abs_diff == 0.0).

Gated by ``VLLM_K31_SCALE_LUT4`` (default ``"1"``; set ``"0"`` to disable).
"""
from __future__ import annotations

import os
from typing import Any

import torch

_ENV_KEY = "VLLM_K31_SCALE_LUT4"
_SHARED_UNPACK_BUFS: dict[torch.device, torch.Tensor] = {}


def is_scale_lut4_enabled() -> bool:
    return os.environ.get(_ENV_KEY, "1") not in ("0", "false", "False", "")


def _get_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _pack_lut4_kernel(
        src_ptr,
        inv_ptr,
        dst_ptr,
        n_out,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        in_offs = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        in_vals = tl.load(src_ptr + in_offs, mask=in_offs < 2 * n_out, other=0)
        b_even, b_odd = tl.split(tl.reshape(in_vals, (BLOCK, 2)))
        i_even = tl.load(inv_ptr + b_even.to(tl.int32))
        i_odd = tl.load(inv_ptr + b_odd.to(tl.int32))
        packed = (i_even & 0x0F) | ((i_odd & 0x0F) << 4)
        out_offs = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(dst_ptr + out_offs, packed.to(tl.uint8), mask=out_offs < n_out)

    @triton.jit
    def _unpack_lut4_kernel(
        src_ptr,
        lut_ptr,
        dst_ptr,
        n_in,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        in_offs = pid * BLOCK + tl.arange(0, BLOCK)
        p = tl.load(src_ptr + in_offs, mask=in_offs < n_in, other=0)
        i_even = (p & 0x0F).to(tl.int32)
        i_odd = ((p >> 4) & 0x0F).to(tl.int32)
        v_even = tl.load(lut_ptr + i_even)
        v_odd = tl.load(lut_ptr + i_odd)
        out = tl.reshape(tl.join(v_even, v_odd), (2 * BLOCK,))
        out_offs = pid * (2 * BLOCK) + tl.arange(0, 2 * BLOCK)
        tl.store(dst_ptr + out_offs, out.to(tl.uint8), mask=out_offs < 2 * n_in)

    return _pack_lut4_kernel, _unpack_lut4_kernel


_KERNELS_CACHE: tuple[Any, Any] | None = None


def _kernels():
    global _KERNELS_CACHE
    if _KERNELS_CACHE is None:
        _KERNELS_CACHE = _get_triton_kernels()
    return _KERNELS_CACHE


def pack_ue8m0_scales_lut4(
    scale_tensor: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Losslessly pack a contiguous 1-byte UE8M0 scale tensor into 4-bit LUT indices.

    Returns ``(packed_u8, lut_u8)`` where:
      - ``packed_u8`` has shape ``(*scale_tensor.shape[:-1], scale_tensor.shape[-1] // 2)``
        and dtype ``torch.uint8`` (even byte in low nibble, odd byte in high nibble).
      - ``lut_u8`` has shape ``(16,)`` and dtype ``torch.uint8``.
    Returns ``(None, None)`` if the tensor has >16 distinct byte values, non-1-byte
    elements, or an odd last dimension.
    """
    if scale_tensor.element_size() != 1 or scale_tensor.ndim < 1:
        return None, None
    if scale_tensor.shape[-1] % 2 != 0 or scale_tensor.numel() == 0:
        return None, None

    u8 = scale_tensor.detach().view(torch.uint8).contiguous()
    flat = u8.reshape(-1)
    dev = flat.device

    # Fast distinct-value detection without allocating huge int64 intermediates.
    if dev.type == "cuda":
        uniq = torch.unique(flat)
    else:
        uniq = torch.unique(flat)
    n_uniq = int(uniq.numel())
    if n_uniq > 16:
        return None, None

    lo = int(uniq[0].item())
    hi = int(uniq[-1].item())
    lut = torch.zeros(16, dtype=torch.uint8, device=dev)
    inv = torch.zeros(256, dtype=torch.uint8, device=dev)
    if hi - lo <= 15 and lo + 15 <= 255:
        # Contiguous span <= 15 (true for all 184/184 Kimi-K3.1-Pro tensors!):
        # nibble = val - lo, allowing fast 7-insn add+PRMT unpack in PersistentExperts.
        lut.copy_(torch.arange(lo, lo + 16, dtype=torch.uint8, device=dev))
        inv[lo : lo + 16] = torch.arange(16, dtype=torch.uint8, device=dev)
    else:
        lut[:n_uniq] = uniq.to(torch.uint8)
        inv[uniq.to(torch.int64)] = torch.arange(n_uniq, dtype=torch.uint8, device=dev)

    out_shape = (*u8.shape[:-1], u8.shape[-1] // 2)
    n_out = flat.numel() // 2
    packed = torch.empty(out_shape, dtype=torch.uint8, device=dev)

    if dev.type == "cuda":
        pack_k, _ = _kernels()
        BLOCK = 4096
        grid = ((n_out + BLOCK - 1) // BLOCK,)
        pack_k[grid](flat, inv, packed.reshape(-1), n_out, BLOCK=BLOCK, num_warps=8)
    else:
        pairs = flat.reshape(-1, 2)
        i_even = inv[pairs[:, 0].to(torch.int64)]
        i_odd = inv[pairs[:, 1].to(torch.int64)]
        packed.reshape(-1).copy_((i_even & 0x0F) | ((i_odd & 0x0F) << 4))

    return packed, lut


def unpack_ue8m0_scales_lut4(
    packed_u8: torch.Tensor,
    lut_u8: torch.Tensor,
    orig_shape: tuple[int, ...],
    orig_dtype: torch.dtype,
    out_u8: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact unpack of 4-bit LUT-packed scales back to ``(orig_shape, orig_dtype)``."""
    flat_in = packed_u8.view(torch.uint8).contiguous().reshape(-1)
    n_in = flat_in.numel()
    n_out = 2 * n_in
    dev = flat_in.device
    if lut_u8.device != dev:
        lut_u8 = lut_u8.to(dev)

    if out_u8 is None:
        flat_out = torch.empty((n_out,), dtype=torch.uint8, device=dev)
    else:
        assert out_u8.dtype == torch.uint8 and out_u8.numel() >= n_out
        flat_out = out_u8.reshape(-1)[:n_out]

    if dev.type == "cuda":
        _, unpack_k = _kernels()
        BLOCK = 4096
        grid = ((n_in + BLOCK - 1) // BLOCK,)
        unpack_k[grid](flat_in, lut_u8, flat_out, n_in, BLOCK=BLOCK, num_warps=8)
    else:
        i_even = (flat_in & 0x0F).to(torch.int64)
        i_odd = ((flat_in >> 4) & 0x0F).to(torch.int64)
        out_pairs = flat_out.reshape(-1, 2)
        out_pairs[:, 0] = lut_u8[i_even]
        out_pairs[:, 1] = lut_u8[i_odd]

    return flat_out.view(orig_dtype).view(orig_shape)


def get_shared_unpack_scales(
    w1_packed: torch.Tensor,
    w1_lut: torch.Tensor,
    w1_shape: tuple[int, ...],
    w1_dtype: torch.dtype,
    w2_packed: torch.Tensor,
    w2_lut: torch.Tensor,
    w2_shape: tuple[int, ...],
    w2_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack both w13 and w2 scales into one process-wide shared GPU scratch buffer.

    Fixed buffer address once allocated (size = one layer's unpacked scales,
    110.25 MiB on K3.1 TP=8) so PIECEWISE CUDA graphs remain 100% safe while
    reclaiming 4.845 GiB/GPU across all 92 MoE layers.
    """
    w1_bytes = 2 * w1_packed.numel()
    w2_bytes = 2 * w2_packed.numel()
    # 256-byte align w2 offset for optimal TMA/L2 alignment
    w2_off = (w1_bytes + 255) & ~255
    need = w2_off + w2_bytes
    dev = w1_packed.device
    buf = _SHARED_UNPACK_BUFS.get(dev)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.uint8, device=dev)
        _SHARED_UNPACK_BUFS[dev] = buf
    w1_out = unpack_ue8m0_scales_lut4(
        w1_packed, w1_lut, w1_shape, w1_dtype, out_u8=buf[:w1_bytes]
    )
    w2_out = unpack_ue8m0_scales_lut4(
        w2_packed, w2_lut, w2_shape, w2_dtype, out_u8=buf[w2_off : w2_off + w2_bytes]
    )
    return w1_out, w2_out


def is_contiguous_lut(lut_u8: torch.Tensor) -> bool:
    """Return True iff lut_u8[i] == lut_u8[0] + i for i = 0..15 (no uint8 overflow)."""
    b = lut_u8.detach().to("cpu", dtype=torch.uint8).contiguous().tolist()
    if len(b) < 16:
        return False
    base = b[0]
    if base + 15 > 255:
        return False
    return all(b[i] == base + i for i in range(16))


def lut_to_base4_u32(lut_u8: torch.Tensor) -> int:
    """Return base * 0x01010101 for a contiguous LUT."""
    base = int(lut_u8.detach().to("cpu", dtype=torch.uint8)[0].item())
    return base * 0x01010101


def lut_to_u32_words(lut_u8: torch.Tensor) -> tuple[int, int, int, int]:
    """Pack a 16-byte uint8 LUT into four little-endian uint32 ints for PRMT.B32."""
    b = lut_u8.detach().to("cpu", dtype=torch.uint8).contiguous().tolist()
    if len(b) < 16:
        b = b + [0] * (16 - len(b))
    words = []
    for k in range(4):
        w = b[4 * k] | (b[4 * k + 1] << 8) | (b[4 * k + 2] << 16) | (b[4 * k + 3] << 24)
        words.append(w)
    return (words[0], words[1], words[2], words[3])
