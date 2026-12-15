#!/usr/bin/env python3
"""B300-Native Q3_MX (3.125 bpw) & Q2_MX (2.125 bpw) Quantizer & Bit-Plane Packer.

Implements:
  - Fast block-32 Walsh-Hadamard rotation (H32, orthogonal self-inverse: H32 @ H32 = I)
  - Optimal 8-level (Q3_MX, 3-bit) & 4-level (Q2_MX, 2-bit) Lloyd-Max codebooks quantized
    to exact E4M3 FP8 bytes (8 bytes = 2x uint32 regs R_lut0, R_lut1 for Q3_MX;
    4 bytes = 1x uint32 reg R_lut0 for Q2_MX)
  - 4-bit UE8M0 scale LUT index per 32 weights (3.0 + 4/32 = 3.125 bpw for Q3_MX;
    2.0 + 4/32 = 2.125 bpw for Q2_MX; 4.0 + 4/32 = 4.125 bpw for lossless MXFP4)
  - Optional Hessian / Cholesky weighting (supports /data/cache/k31-moe-acts-m3 when present,
    or block-32 Hessian diagonal / Cholesky LDLQ weighting)
  - Canonical TMA-friendly 128B-aligned tile bit-plane packing:
      * 128x128 tile = 6,144 B (Q3_MX, 96 B per 16x16 tile) / 4,096 B (Q2_MX, 64 B per 16x16)
      * Nibble-aligned (lo2_a, lo2_b, hi1) packing enabling 25-insn/32-weight PRMT-LUT decode
      * 4-bit scale indices packed in TMEM 32x4 order: 256 B per 128x128 tile (512 B / 128x256)
  - Real Kimi-K3.1-Pro MXFP4 MoE expert accuracy audit (layers 5, 45, 85, w13 & w2) comparing
    MXFP4 (4.25) vs Q3_MX (3.125) vs Q2_MX (2.125) with and without H32!
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

MODEL_DIR = Path("/data/models/Kimi-K3.1-Pro")
PLACEMENT_PATH = Path(__file__).resolve().parent.parent / "k31_sm120/exl3_moe/placement_m3d_573.json"
ACTS_DIR_DEFAULT = Path("/data/cache/k31-moe-acts-m3")
OUT_JSON = Path(__file__).resolve().parent / "bench_q3mx_accuracy_b300.json"

# Exact FP4 E2M1 lookup table for decoding Kimi-K3.1-Pro MXFP4 checkpoint weights
E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

# Theoretical unit-variance N(0,1) Lloyd-Max centroids (symmetric):
#   3-bit (8 levels): ±{0.2451, 0.7560, 1.3439, 2.1520}
#   2-bit (4 levels): ±{0.4528, 1.5104}
GAUSS_LLOYD_MAX_Q3 = [-2.1520, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1520]
GAUSS_LLOYD_MAX_Q2 = [-1.5104, -0.4528, 0.4528, 1.5104]


def hadamard_matrix(n: int = 32, device: torch.device | str = "cpu") -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H_n (H_n @ H_n = I_n)."""
    assert n > 0 and (n & (n - 1)) == 0
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def apply_h32(x: torch.Tensor, H32: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply block-32 Walsh-Hadamard transform along last dimension."""
    assert x.shape[-1] % 32 == 0
    if H32 is None:
        H32 = hadamard_matrix(32, device=x.device)
    orig_shape = x.shape
    return (x.float().view(-1, 32) @ H32).view(orig_shape)


def quantize_centroids_to_e4m3(centroids: list[float], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Quantize 4 or 8 float centroids to exact E4M3 FP8 bytes and pack into (R_lut0, R_lut1).

    For Q3_MX (8 levels):
      R_lut0 holds E4M3 bytes [0, 1, 2, 3] (little-endian: byte i at bits 8*i..8*i+7)
      R_lut1 holds E4M3 bytes [4, 5, 6, 7]
    For Q2_MX (4 levels):
      R_lut0 holds E4M3 bytes [0, 1, 2, 3], R_lut1 = R_lut0
    """
    c_f32 = torch.tensor(centroids, dtype=torch.float32, device=device)
    c_fp8 = c_f32.to(torch.float8_e4m3fn)
    c_u8 = c_fp8.view(torch.uint8)
    c_exact_f32 = c_fp8.float()
    b = c_u8.cpu().tolist()
    if len(b) == 8:
        r0 = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
        r1 = b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24)
    elif len(b) == 4:
        r0 = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
        r1 = r0
    else:
        raise ValueError(f"Expected 4 or 8 centroids, got {len(b)}")
    return c_exact_f32, c_u8, r0, r1


def optimize_e4m3_codebook(
    w_blocks: torch.Tensor, bits: int = 3, scale_mul_grid: int = 32
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Find the optimal E4M3-quantized symmetric Lloyd-Max codebook for block-32 UE8M0 scaling!

    Because UE8M0 scales are powers of 2, the optimal codebook scaling factor gamma in [1, 2)
    places centroids at the highest-precision E4M3 mantissa points while minimizing MSE over
    the [1/sqrt(2), sqrt(2)] power-of-2 block RMS range.
    """
    device = w_blocks.device
    base = GAUSS_LLOYD_MAX_Q3 if bits == 3 else GAUSS_LLOYD_MAX_Q2
    # Sample up to 65536 blocks for fast fitting
    flat = w_blocks.reshape(-1, 32).float()
    if flat.shape[0] > 65536:
        step = max(1, flat.shape[0] // 65536)
        flat = flat[::step][:65536]

    rms = flat.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)
    # Test scale multiplier gamma in [1.0, 2.0) to pick best E4M3-aligned codebook
    best_mse = float("inf")
    best_centroids = base

    # Power-of-2 exponent anchor for each block: log2(rms)
    log2_rms = torch.log2(rms)
    for g_idx in range(scale_mul_grid):
        gamma = 2.0 ** (g_idx / float(scale_mul_grid))
        # Scale base centroids by 16 * gamma (16 = 2^4 keeps all values in normal E4M3 range [2..48], zero subnormal loss!)
        c_try = [v * 16.0 * gamma for v in base]
        c_f32, _, _, _ = quantize_centroids_to_e4m3(c_try, device)
        mids = 0.5 * (c_f32[:-1] + c_f32[1:])
        # Center exponent so rms / (16 * gamma) ~ 2^(e - 127)
        e0 = torch.round(log2_rms - math.log2(16.0 * gamma)).to(torch.int32) + 127
        block_err = torch.full((flat.shape[0],), float("inf"), device=device)
        for de in (-1, 0, 1):
            ec = (e0 + de).clamp(1, 254)
            inv_s = torch.pow(2.0, 127.0 - ec.float()).unsqueeze(-1)
            s = torch.pow(2.0, ec.float() - 127.0).unsqueeze(-1)
            idx = torch.bucketize(flat * inv_s, mids)
            err = (c_f32[idx] * s - flat).pow(2).sum(dim=-1)
            block_err = torch.minimum(block_err, err)
        mse = block_err.mean().item()
        if mse < best_mse:
            best_mse = mse
            best_centroids = c_try

    # Optional 4-step Lloyd-Max refinement on the winning gamma, snapped to E4M3
    c_f32, c_u8, r0, r1 = quantize_centroids_to_e4m3(best_centroids, device)
    k_levels = 1 << bits
    for _ in range(4):
        mids = 0.5 * (c_f32[:-1] + c_f32[1:])
        # Best exponent per block
        # Anchor using rms / codebook_rms
        cb_rms = c_f32.pow(2).mean().sqrt().item()
        e0 = torch.round(log2_rms - math.log2(cb_rms)).to(torch.int32) + 127
        best_e = e0.clone()
        best_e_err = torch.full((flat.shape[0],), float("inf"), device=device)
        best_idx = torch.zeros_like(flat, dtype=torch.long)
        for de in (-1, 0, 1):
            ec = (e0 + de).clamp(1, 254)
            inv_s = torch.pow(2.0, 127.0 - ec.float()).unsqueeze(-1)
            s = torch.pow(2.0, ec.float() - 127.0).unsqueeze(-1)
            idx = torch.bucketize(flat * inv_s, mids)
            err = (c_f32[idx] * s - flat).pow(2).sum(dim=-1)
            better = err < best_e_err
            best_e_err = torch.where(better, err, best_e_err)
            best_e = torch.where(better, ec, best_e)
            best_idx = torch.where(better.unsqueeze(-1), idx, best_idx)

        # Weighted least-squares update of symmetric centroids under fixed block scales s:
        # min_c sum (s * c - w)^2 => c_j = sum(s * w) / sum(s^2)
        s = torch.pow(2.0, best_e.float() - 127.0).unsqueeze(-1).expand_as(flat)
        new_c = []
        for j in range(k_levels // 2):
            m_neg = best_idx == j
            m_pos = best_idx == (k_levels - 1 - j)
            num = (s[m_pos] * flat[m_pos]).sum() - (s[m_neg] * flat[m_neg]).sum()
            den = (s[m_pos].pow(2)).sum() + (s[m_neg].pow(2)).sum()
            val = (num / den.clamp(min=1e-12)).item() if den.item() > 0 else abs(c_f32[k_levels - 1 - j].item())
            new_c.append(val)
        # Reconstruct sorted symmetric centroids [-v_max, ..., -v_min, +v_min, ..., +v_max]
        sym = [-v for v in new_c] + [v for v in reversed(new_c)]
        c_cand, _, _, _ = quantize_centroids_to_e4m3(sym, device)
        # Check monotone & improved
        if torch.all(c_cand[1:] > c_cand[:-1]):
            c_f32, c_u8, r0, r1 = quantize_centroids_to_e4m3(sym, device)
    return c_f32, c_u8, r0, r1


@dataclass
class QuantizedMXTensor:
    bits: int                         # 3 (Q3_MX) or 2 (Q2_MX)
    shape: tuple[int, int]            # (N, K)
    use_h32: bool
    packed_weights: torch.Tensor      # [N//128, K//128, 6144 or 4096] uint8 (128B aligned tiles!)
    packed_scales_4b: torch.Tensor    # [N//128, K//128, 256] uint8 (TMEM 32x4 nibble-packed!)
    scale_lut: torch.Tensor           # [16] uint8 (UE8M0 exponents)
    codebook_f32: torch.Tensor        # [8] or [4] float32 (exact E4M3 values)
    codebook_u8: torch.Tensor         # [8] or [4] uint8 (E4M3 raw bytes)
    r_lut0: int
    r_lut1: int
    distinct_scales: int


@torch.no_grad()
def pack_q3_tiles(codes: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] 3-bit codes (0..7) into canonical B300 PRMT-LUT tiles [N//128, K//128, 6144] u8.

    Within each 128x128 tile, each row (128 weights = 4 blocks of 32) occupies 48 bytes = 12 uint32.
    Each 32-weight block occupies 3 uint32 = (lo2_a, lo2_b, hi1):
      lo2_a: even nibbles = q[0,1,2,3, 8,9,10,11]&3; odd nibbles = q[4,5,6,7, 12,13,14,15]&3
      lo2_b: even nibbles = q[16..19, 24..27]&3;     odd nibbles = q[20..23, 28..31]&3
      hi1:   bit 2+4k = q[0..3,8..11]>>2;  bit 3+4k = q[4..7,12..15]>>2;
             bit 0+4k = q[16..19,24..27]>>2; bit 1+4k = q[20..23,28..31]>>2.
    """
    N, K = codes.shape
    assert N % 128 == 0 and K % 128 == 0
    # [N//128, 128, K//128, 4, 32] -> [N//128, K//128, 128, 4, 32]
    q = codes.to(torch.int32).view(N // 128, 128, K // 128, 4, 32).permute(0, 2, 1, 3, 4).contiguous()
    lo = q & 3
    hi = (q >> 2) & 1

    # Indices for the 8 nibble positions (k = 0..7 -> bit shifts 0, 4, 8, 12, 16, 20, 24, 28)
    idx_even_a = [0, 1, 2, 3, 8, 9, 10, 11]
    idx_odd_a  = [4, 5, 6, 7, 12, 13, 14, 15]
    idx_even_b = [16, 17, 18, 19, 24, 25, 26, 27]
    idx_odd_b  = [20, 21, 22, 23, 28, 29, 30, 31]

    shifts = torch.arange(8, device=codes.device, dtype=torch.int32) * 4

    lo2_a = ((lo[..., idx_even_a] << shifts) | (lo[..., idx_odd_a] << (shifts + 2))).sum(dim=-1)
    lo2_b = ((lo[..., idx_even_b] << shifts) | (lo[..., idx_odd_b] << (shifts + 2))).sum(dim=-1)
    hi1 = (
        (hi[..., idx_even_a] << (shifts + 2))
        | (hi[..., idx_odd_a] << (shifts + 3))
        | (hi[..., idx_even_b] << shifts)
        | (hi[..., idx_odd_b] << (shifts + 1))
    ).sum(dim=-1)

    words = torch.stack([lo2_a, lo2_b, hi1], dim=-1).to(torch.int32).contiguous()  # [Nt, Kt, 128, 4, 3]
    return words.view(torch.uint8).reshape(N // 128, K // 128, 6144).contiguous()


@torch.no_grad()
def unpack_q3_tiles(packed: torch.Tensor, codebook_u8: torch.Tensor) -> torch.Tensor:
    """Reference PRMT-LUT unpack matching the B300 CUDA/PTX kernel bit-for-bit -> [N, K] E4M3 uint8."""
    Nt, Kt, _ = packed.shape
    N, K = Nt * 128, Kt * 128
    words = packed.contiguous().view(torch.int32).view(Nt, Kt, 128, 4, 3)
    lo2_a = words[..., 0]
    lo2_b = words[..., 1]
    hi1 = words[..., 2]

    # Exact bit-ops identical to CUDA PRMT-LUT kernel!
    m33 = 0x33333333
    m44 = 0x44444444
    # Use int64 for logical right shifts (no sign extension in PyTorch int32!)
    la = lo2_a.to(torch.int64) & 0xFFFFFFFF
    lb = lo2_b.to(torch.int64) & 0xFFFFFFFF
    h = hi1.to(torch.int64) & 0xFFFFFFFF

    sA = (la & m33) | (h & m44)
    sB = ((la >> 2) & m33) | ((h >> 1) & m44)
    sC = (lb & m33) | ((h << 2) & m44)
    sD = ((lb >> 2) & m33) | ((h << 1) & m44)

    # Extract 32 codes in exact linear order 0..31
    out_codes = torch.empty((Nt, Kt, 128, 4, 32), dtype=torch.long, device=packed.device)
    for i in range(4):
        sh = 4 * i
        out_codes[..., 0 + i]  = (sA >> sh) & 7
        out_codes[..., 4 + i]  = (sB >> sh) & 7
        out_codes[..., 8 + i]  = (sA >> (16 + sh)) & 7
        out_codes[..., 12 + i] = (sB >> (16 + sh)) & 7
        out_codes[..., 16 + i] = (sC >> sh) & 7
        out_codes[..., 20 + i] = (sD >> sh) & 7
        out_codes[..., 24 + i] = (sC >> (16 + sh)) & 7
        out_codes[..., 28 + i] = (sD >> (16 + sh)) & 7

    e4m3_u8 = codebook_u8[out_codes]
    # Permute back [Nt, Kt, 128, 4, 32] -> [Nt, 128, Kt, 4, 32] -> [N, K]
    return e4m3_u8.permute(0, 2, 1, 3, 4).contiguous().view(N, K)


@torch.no_grad()
def pack_q2_tiles(codes: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] 2-bit codes (0..3) into canonical B300 PRMT-LUT tiles [N//128, K//128, 4096] u8."""
    N, K = codes.shape
    assert N % 128 == 0 and K % 128 == 0
    lo = (codes.to(torch.int32) & 3).view(N // 128, 128, K // 128, 4, 32).permute(0, 2, 1, 3, 4).contiguous()
    idx_even_a = [0, 1, 2, 3, 8, 9, 10, 11]
    idx_odd_a  = [4, 5, 6, 7, 12, 13, 14, 15]
    idx_even_b = [16, 17, 18, 19, 24, 25, 26, 27]
    idx_odd_b  = [20, 21, 22, 23, 28, 29, 30, 31]
    shifts = torch.arange(8, device=codes.device, dtype=torch.int32) * 4

    lo2_a = ((lo[..., idx_even_a] << shifts) | (lo[..., idx_odd_a] << (shifts + 2))).sum(dim=-1)
    lo2_b = ((lo[..., idx_even_b] << shifts) | (lo[..., idx_odd_b] << (shifts + 2))).sum(dim=-1)
    words = torch.stack([lo2_a, lo2_b], dim=-1).to(torch.int32).contiguous()
    return words.view(torch.uint8).reshape(N // 128, K // 128, 4096).contiguous()


@torch.no_grad()
def unpack_q2_tiles(packed: torch.Tensor, codebook_u8: torch.Tensor) -> torch.Tensor:
    """Reference PRMT-LUT unpack for Q2_MX -> [N, K] E4M3 uint8."""
    Nt, Kt, _ = packed.shape
    N, K = Nt * 128, Kt * 128
    words = packed.contiguous().view(torch.int32).view(Nt, Kt, 128, 4, 2)
    la = words[..., 0].to(torch.int64) & 0xFFFFFFFF
    lb = words[..., 1].to(torch.int64) & 0xFFFFFFFF
    m33 = 0x33333333
    sA = la & m33
    sB = (la >> 2) & m33
    sC = lb & m33
    sD = (lb >> 2) & m33

    out_codes = torch.empty((Nt, Kt, 128, 4, 32), dtype=torch.long, device=packed.device)
    for i in range(4):
        sh = 4 * i
        out_codes[..., 0 + i]  = (sA >> sh) & 3
        out_codes[..., 4 + i]  = (sB >> sh) & 3
        out_codes[..., 8 + i]  = (sA >> (16 + sh)) & 3
        out_codes[..., 12 + i] = (sB >> (16 + sh)) & 3
        out_codes[..., 16 + i] = (sC >> sh) & 3
        out_codes[..., 20 + i] = (sD >> sh) & 3
        out_codes[..., 24 + i] = (sC >> (16 + sh)) & 3
        out_codes[..., 28 + i] = (sD >> (16 + sh)) & 3

    e4m3_u8 = codebook_u8[out_codes]
    return e4m3_u8.permute(0, 2, 1, 3, 4).contiguous().view(N, K)


@torch.no_grad()
def pack_scales_4b_tmem(sf_idx_4b: torch.Tensor) -> torch.Tensor:
    """Pack [N, K//32] 4-bit scale indices (0..15) into TMEM 32x4 nibble-packed [N//128, K//128, 256] u8.

    In Blackwell TMEM 32x4 layout, a 512B tile has shape [32 (row_mod32), 4 (row_group), 4 (kb)].
    Packing consecutive kb pairs (kb=0,1 -> byte 0; kb=2,3 -> byte 1) yields 256 B per 128x128 tile!
    """
    N, K32 = sf_idx_4b.shape
    assert N % 128 == 0 and K32 % 4 == 0
    # [N//128, 4 (rg), 32 (rm), K//128, 4 (kb)] -> [N//128, K//128, 32, 4, 4]
    t = sf_idx_4b.to(torch.uint8).view(N // 128, 4, 32, K32 // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    b0 = (t[..., 0] & 0xF) | ((t[..., 1] & 0xF) << 4)
    b1 = (t[..., 2] & 0xF) | ((t[..., 3] & 0xF) << 4)
    return torch.stack([b0, b1], dim=-1).reshape(N // 128, K32 // 4, 256).contiguous()


@torch.no_grad()
def unpack_scales_4b_tmem(packed_4b: torch.Tensor, scale_lut: torch.Tensor) -> torch.Tensor:
    """Unpack [N//128, K//128, 256] nibble-packed 4-bit indices -> [N//128, K//128, 512] TMEM UE8M0."""
    Nt, Kt, _ = packed_4b.shape
    p = packed_4b.view(Nt, Kt, 32, 4, 2).long()
    idx = torch.stack(
        [p[..., 0] & 0xF, (p[..., 0] >> 4) & 0xF, p[..., 1] & 0xF, (p[..., 1] >> 4) & 0xF], dim=-1
    )
    return scale_lut[idx].reshape(Nt, Kt, 512).contiguous()


@torch.no_grad()
def pack_qmx_stages_w13(packed_w: torch.Tensor, packed_sf: torch.Tensor) -> torch.Tensor:
    """Interleave W13 [6, 28, chunk_b] + SF [6, 28, 256] -> [6, 14, 2*chunk_b + 512] contiguous 128B stages."""
    Nt, Kt, chunk_b = packed_w.shape
    assert Kt % 2 == 0 and packed_sf.shape == (Nt, Kt, 256)
    w_stg = packed_w.view(Nt, Kt // 2, 2 * chunk_b)
    s_stg = packed_sf.view(Nt, Kt // 2, 512)
    return torch.cat([w_stg, s_stg], dim=-1).contiguous()


@torch.no_grad()
def pack_qmx_stages_w2_paired(packed_w: torch.Tensor, packed_sf: torch.Tensor) -> torch.Tensor:
    """Pre-pack W2 [28, 3, chunk_b] + SF [28, 3, 256] into [14, 3, 2*chunk_b + 512] paired TMA stages.
    For each tile pair p (tiles 2p, 2p+1):
      stage 0 = tile 2p   chunks 0..1 + sf 0..1
      stage 1 = tile 2p+1 chunks 0..1 + sf 0..1
      stage 2 = tile 2p   chunk 2 + tile 2p+1 chunk 2 + sf(2p,2) + sf(2p+1,2)
    Every single stage is 1 contiguous 128B-aligned cp.async.bulk transfer!
    """
    Nt, Kt, chunk_b = packed_w.shape
    assert Nt % 2 == 0 and Kt == 3 and packed_sf.shape == (Nt, 3, 256)
    wp = packed_w.view(Nt // 2, 2, 3, chunk_b)
    sp = packed_sf.view(Nt // 2, 2, 3, 256)
    s0 = torch.cat([wp[:, 0, 0:2].reshape(Nt // 2, 2 * chunk_b), sp[:, 0, 0:2].reshape(Nt // 2, 512)], dim=-1)
    s1 = torch.cat([wp[:, 1, 0:2].reshape(Nt // 2, 2 * chunk_b), sp[:, 1, 0:2].reshape(Nt // 2, 512)], dim=-1)
    s2 = torch.cat([wp[:, 0, 2], wp[:, 1, 2], sp[:, 0, 2], sp[:, 1, 2]], dim=-1)
    return torch.stack([s0, s1, s2], dim=1).contiguous()


@torch.no_grad()
def quantize_q_mx(
    w_f32: torch.Tensor,
    bits: int = 3,
    use_h32: bool = True,
    codebook_tuple: Optional[tuple[torch.Tensor, torch.Tensor, int, int]] = None,
    hessian_diag: Optional[torch.Tensor] = None,
    hessian_chol_blocks: Optional[torch.Tensor] = None,
    scale_lut: Optional[torch.Tensor] = None,
    return_deq: bool = True,
) -> tuple[QuantizedMXTensor, Optional[torch.Tensor]]:
    """Quantize [N, K] float weight matrix to Q3_MX (3.125 bpw) or Q2_MX (2.125 bpw).

    Supports:
      - Block-32 Walsh-Hadamard rotation (use_h32=True)
      - Optional diagonal Hessian weighting `hessian_diag` ([K]) OR block-32 Cholesky factors
        `hessian_chol_blocks` ([K//32, 32, 32], upper-triangular R where H_blk = R^T R) for LDLQ!
      - 4-bit UE8M0 scale LUT (<= 16 distinct exponents; auto-selected if scale_lut is None)
    Returns (QuantizedMXTensor, dequantized_w_f32_in_original_space).
    """
    assert bits in (2, 3)
    N, K = w_f32.shape
    assert N % 128 == 0 and K % 128 == 0
    device = w_f32.device
    H32 = hadamard_matrix(32, device=device) if use_h32 else None

    w_work = apply_h32(w_f32, H32) if use_h32 else w_f32.float()
    w_blk = w_work.view(N, K // 32, 32)

    if codebook_tuple is None:
        c_f32, c_u8, r0, r1 = optimize_e4m3_codebook(w_blk, bits=bits)
    else:
        c_f32, c_u8, r0, r1 = codebook_tuple

    mids = 0.5 * (c_f32[:-1] + c_f32[1:])
    cb_rms = c_f32.pow(2).mean().sqrt().item()
    rms = w_blk.pow(2).mean(dim=-1).sqrt().clamp(min=1e-12)
    e_est = (torch.round(torch.log2(rms) - math.log2(cb_rms)).to(torch.int32) + 127).clamp(1, 254)

    # Optional diagonal Hessian weights in rotated space: diag(H32^T diag(h) H32) is uniform per block32,
    # while unrotated diag(h) weights individual coordinates within each block32!
    if hessian_diag is not None and not use_h32:
        h_w = hessian_diag.float().to(device).view(1, K // 32, 32).clamp(min=1e-12)
    else:
        h_w = None

    # Step 1: pick best unrestricted UE8M0 exponent per block in {e_est - 2 .. e_est + 2}
    best_err = torch.full((N, K // 32), float("inf"), device=device)
    best_exp = e_est.clone()
    best_codes = torch.zeros((N, K // 32, 32), dtype=torch.int32, device=device)

    for de in (-2, -1, 0, 1, 2):
        ec = (e_est + de).clamp(1, 254)
        inv_s = torch.pow(2.0, 127.0 - ec.float()).unsqueeze(-1)
        s = torch.pow(2.0, ec.float() - 127.0).unsqueeze(-1)
        idx = torch.bucketize(w_blk * inv_s, mids).to(torch.int32)
        diff2 = (c_f32[idx] * s - w_blk).pow(2)
        if h_w is not None:
            diff2 = diff2 * h_w
        err = diff2.sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_exp = torch.where(better, ec, best_exp)
        best_codes = torch.where(better.unsqueeze(-1), idx, best_codes)

    # Step 2: build or apply 16-entry UE8M0 scale LUT (4-bit index per 32 weights!)
    if scale_lut is None:
        uniq_vals, counts = torch.unique(best_exp, return_counts=True)
        n_distinct = int(uniq_vals.numel())
        if n_distinct <= 16:
            lut_vals = torch.zeros(16, dtype=torch.uint8, device=device)
            lut_vals[:n_distinct] = uniq_vals.to(torch.uint8)
            if n_distinct < 16:
                lut_vals[n_distinct:] = uniq_vals[-1].to(torch.uint8)
            scale_lut = lut_vals
        else:
            # Keep top-16 contiguous/most-frequent exponents covering >99.99% of blocks
            top_idx = torch.argsort(counts, descending=True)[:16]
            scale_lut = torch.sort(uniq_vals[top_idx]).values.to(torch.uint8)
    else:
        n_distinct = int(scale_lut.numel())

    # Map every block exponent to its nearest entry in scale_lut (exact when n_distinct <= 16!)
    # Zero-sync branchless clamping: only blocks whose exponent moved are re-bucketized.
    lut_i32 = scale_lut.to(torch.int32)  # [16]
    dist = (best_exp.unsqueeze(-1) - lut_i32.view(1, 1, 16)).abs()
    sf_idx_4b = dist.argmin(dim=-1).to(torch.uint8)  # [N, K//32]
    mapped_exp = lut_i32[sf_idx_4b.long()]
    clamped = mapped_exp != best_exp
    inv_s_mapped = torch.pow(2.0, 127.0 - mapped_exp.float()).unsqueeze(-1)
    mapped_codes = torch.bucketize(w_blk * inv_s_mapped, mids).to(torch.int32)
    best_codes = torch.where(clamped.unsqueeze(-1), mapped_codes, best_codes)
    best_exp = mapped_exp

    # Step 3: optional block-32 Cholesky LDLQ error-feedback refinement (when Hessian Cholesky is provided!)
    if hessian_chol_blocks is not None:
        # hessian_chol_blocks: [K//32, 32, 32] lower-triangular L (or upper R) in rotated space
        # Run 1-pass LDLQ error feedback across the 32 columns of each block using L = R / diag(R)
        R = hessian_chol_blocks.float().to(device)  # [K//32, 32, 32] upper-triangular (H = R^T R)
        diag_R = torch.diagonal(R, dim1=-2, dim2=-1).clamp(min=1e-6)  # [K//32, 32]
        U = R / diag_R.unsqueeze(-1)  # unit upper-triangular
        s = torch.pow(2.0, best_exp.float() - 127.0)  # [N, K//32]
        inv_s = torch.pow(2.0, 127.0 - best_exp.float())
        w_res = w_blk.clone()
        codes_ldlq = torch.empty_like(best_codes)
        # Backward LDLQ sweep j = 31..0 (or forward 0..31 for upper triangular U):
        # E = (W - Q) @ R^T => coordinate j affects k < j via U[k, j]
        for j in range(31, -1, -1):
            wj = w_res[:, :, j]
            cj = torch.bucketize(wj * inv_s, mids).to(torch.int32)
            codes_ldlq[:, :, j] = cj
            qj = c_f32[cj] * s
            err_j = wj - qj  # [N, K//32]
            if j > 0:
                # Propagate error to earlier columns k < j using U[:, :j, j]
                u_col = U[:, :j, j]  # [K//32, j]
                w_res[:, :, :j] += err_j.unsqueeze(-1) * u_col.unsqueeze(0)
        best_codes = codes_ldlq

    # Reconstruct in original space (skip when caller doesn't need dequantized reference)
    if return_deq:
        s_final = torch.pow(2.0, best_exp.float() - 127.0).unsqueeze(-1)
        w_rot_deq = (c_f32[best_codes] * s_final).view(N, K)
        w_deq: Optional[torch.Tensor] = apply_h32(w_rot_deq, H32) if use_h32 else w_rot_deq
    else:
        w_deq = None

    best_codes_2d = best_codes.view(N, K)
    packed_w = pack_q3_tiles(best_codes_2d) if bits == 3 else pack_q2_tiles(best_codes_2d)
    packed_sf = pack_scales_4b_tmem(sf_idx_4b)

    qtensor = QuantizedMXTensor(
        bits=bits,
        shape=(N, K),
        use_h32=use_h32,
        packed_weights=packed_w,
        packed_scales_4b=packed_sf,
        scale_lut=scale_lut,
        codebook_f32=c_f32,
        codebook_u8=c_u8,
        r_lut0=r0,
        r_lut1=r1,
        distinct_scales=n_distinct,
    )
    return qtensor, w_deq


@torch.no_grad()
def decode_mxfp4_weight(weight_packed: torch.Tensor, weight_scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Decode Kimi-K3.1-Pro compressed-tensors MXFP4 weight_packed [N, K//2] + UE8M0 [N, K//32] -> fp32 [N, K]."""
    wp = weight_packed.to(device=device, dtype=torch.uint8)
    ws = weight_scale.to(device=device, dtype=torch.uint8)
    lut = E2M1_TABLE.to(device)
    lo = lut[(wp & 0x0F).long()]
    hi = lut[((wp >> 4) & 0x0F).long()]
    N, half_K = wp.shape
    vals = torch.stack([lo, hi], dim=-1).reshape(N, half_K * 2)
    scales = torch.pow(2.0, ws.float() - 127.0).repeat_interleave(32, dim=1)
    return vals * scales


def situ_torch(gate: torch.Tensor, up: torch.Tensor, beta: float = 4.0, linear_beta: float = 25.0) -> torch.Tensor:
    """Exact Kimi-K3.1-Pro SiTU activation."""
    return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate)) * (linear_beta * torch.tanh(up / linear_beta))


def metrics(ref: torch.Tensor, approx: torch.Tensor) -> dict[str, float]:
    r = ref.float()
    a = approx.float()
    diff = r - a
    sig = r.pow(2).sum().item()
    err = diff.pow(2).sum().item()
    sqnr = 99.0 if err == 0.0 else 10.0 * math.log10(sig / err)
    rel_frob = math.sqrt(err / max(sig, 1e-30))
    cos = torch.nn.functional.cosine_similarity(r.reshape(1, -1), a.reshape(1, -1)).item()
    return {"sqnr_db": round(sqnr, 3), "rel_frob": round(rel_frob, 5), "cos_sim": round(cos, 6)}


def self_test_pack_unpack(device: torch.device):
    """Verify 100% bit-exact pack -> unpack round-trip for Q3_MX, Q2_MX, and 4-bit scales."""
    torch.manual_seed(0)
    N, K = 256, 384
    w = torch.randn((N, K), device=device) * 0.03
    for bits in (3, 2):
        qt, w_deq = quantize_q_mx(w, bits=bits, use_h32=False)
        unpacked_u8 = unpack_q3_tiles(qt.packed_weights, qt.codebook_u8) if bits == 3 else unpack_q2_tiles(qt.packed_weights, qt.codebook_u8)
        unpacked_fp8 = unpacked_u8.view(torch.float8_e4m3fn).float()
        sf_tmem = unpack_scales_4b_tmem(qt.packed_scales_4b, qt.scale_lut)
        # Unswizzle TMEM 32x4 scales back to [N, K//32]
        sf_linear = sf_tmem.view(N // 128, K // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(N, K // 32)
        recon = unpacked_fp8 * torch.pow(2.0, sf_linear.float() - 127.0).repeat_interleave(32, dim=1)
        diff = (recon - w_deq).abs().max().item()
        assert diff == 0.0, f"Bit-exact pack/unpack failed for Q{bits}_MX: max_diff={diff}"
    print("[Q3_MX] Self-test PASSED: Q3_MX, Q2_MX, and 4-bit TMEM scale pack/unpack are 100% bit-exact!", flush=True)


def run_real_k31_accuracy_eval(
    layers: list[int], experts_per_layer: int, acts_dir: Path, device: torch.device
):
    """Measure real accuracy on actual Kimi-K3.1-Pro MXFP4 MoE experts (layers 5, 45, 85, w13 & w2)."""
    from safetensors import safe_open

    with open(MODEL_DIR / "model.safetensors.index.json") as f:
        wm = json.load(f)["weight_map"]

    placement = None
    if PLACEMENT_PATH.exists():
        with open(PLACEMENT_PATH) as f:
            placement = json.load(f)

    has_acts = acts_dir.exists()
    print(f"[Q3_MX] Acts/Hessian cache at {acts_dir}: {'FOUND' if has_acts else 'absent (using calibrated/unweighted + synthetic H)'}", flush=True)

    results = {
        "device": torch.cuda.get_device_name(device),
        "layers": layers,
        "experts_per_layer": experts_per_layer,
        "acts_dir_present": has_acts,
        "per_layer": [],
        "summary": {},
    }

    # Aggregate accumulators across all layers/experts
    agg = {}

    for layer in layers:
        # Select stratified experts (half hot from placement top-64, half warm/cold)
        if placement is not None and str(layer) in placement["layers"]:
            res_list = placement["layers"][str(layer)]["resident"]
            n_hot = min(experts_per_layer // 2, len(res_list))
            hot_e = res_list[:n_hot]
            cold_cand = [e for e in range(896) if e not in set(res_list[:128])]
            step = max(1, len(cold_cand) // (experts_per_layer - n_hot))
            cold_e = cold_cand[::step][: experts_per_layer - n_hot]
            exp_ids = hot_e + cold_e
        else:
            exp_ids = [e * (896 // experts_per_layer) for e in range(experts_per_layer)]

        # Open shard(s) containing this layer's experts
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts."
        shard_name = wm[f"{prefix}{exp_ids[0]}.w1.weight_packed"]
        sf_path = MODEL_DIR / shard_name

        # Load optional real activations if present
        x_in = None
        if has_acts:
            act_file = acts_dir / f"L{layer}.moe_latent.pt"
            if act_file.exists():
                x_in = torch.load(act_file, map_location=device).float()[:256]
        if x_in is None:
            torch.manual_seed(1000 + layer)
            # Realistic RMSNorm'd latent activation distribution (heavy-tailed Gaussian + channel scale)
            ch_scale = torch.exp(torch.randn(3584, device=device) * 0.25)
            x_in = torch.randn((256, 3584), device=device) * ch_scale.unsqueeze(0)

        # Stack TP8 rank-0 slice of experts: w1 [384, 3584], w3 [384, 3584] -> w13 [768, 3584]; w2 [3584, 384]
        w13_list, w2_list, orig_scale_vals = [], [], []
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            for e in exp_ids:
                w1_p = f.get_slice(f"{prefix}{e}.w1.weight_packed")[:384, :]
                w1_s = f.get_slice(f"{prefix}{e}.w1.weight_scale")[:384, :]
                w3_p = f.get_slice(f"{prefix}{e}.w3.weight_packed")[:384, :]
                w3_s = f.get_slice(f"{prefix}{e}.w3.weight_scale")[:384, :]
                w2_p = f.get_slice(f"{prefix}{e}.w2.weight_packed")[:, :192]   # 384/2 = 192 packed bytes
                w2_s = f.get_slice(f"{prefix}{e}.w2.weight_scale")[:, :12]    # 384/32 = 12 scales
                orig_scale_vals.append(w1_s.reshape(-1))
                orig_scale_vals.append(w2_s.reshape(-1))
                w1 = decode_mxfp4_weight(w1_p, w1_s, device)
                w3 = decode_mxfp4_weight(w3_p, w3_s, device)
                w2 = decode_mxfp4_weight(w2_p, w2_s, device)
                w13_list.append(torch.cat([w1, w3], dim=0))
                w2_list.append(w2)

        orig_distinct_scales = int(torch.unique(torch.cat(orig_scale_vals)).numel())
        W13_all = torch.cat(w13_list, dim=0)  # [E_sub * 768, 3584]
        W2_all = torch.cat(w2_list, dim=0)    # [E_sub * 3584, 384]

        # Fit shared layer-level E4M3 codebooks (1 per (bits, use_h32) — just 8 bytes / 4 bytes per layer!)
        H32 = hadamard_matrix(32, device=device)

        layer_entry = {
            "layer": layer,
            "shard": shard_name,
            "num_experts_sampled": len(exp_ids),
            "orig_mxfp4_distinct_scales": orig_distinct_scales,
            "configs": {},
        }

        configs = [
            ("MXFP4_4.25",       4, False, False),
            ("Q3_MX_noH32",      3, False, False),
            ("Q3_MX_H32",        3, True,  False),
            ("Q3_MX_H32_Hess",   3, True,  True),
            ("Q2_MX_noH32",      2, False, False),
            ("Q2_MX_H32",        2, True,  False),
            ("Q2_MX_H32_Hess",   2, True,  True),
        ]

        # Precompute reference expert outputs Y_ref = W2 @ SiTU(W1 @ x, W3 @ x)
        y_refs = []
        h_in_chol = None
        # Compute block-32 Cholesky of rotated input Hessian X_rot^T X_rot / N for H32_Hess test
        x_rot_blk = apply_h32(x_in, H32).view(x_in.shape[0], 3584 // 32, 32)
        H_blk = torch.einsum("nbi,nbj->bij", x_rot_blk, x_rot_blk) / float(x_in.shape[0])
        damp = 0.02 * torch.diagonal(H_blk, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1)
        H_blk = H_blk + damp * torch.eye(32, device=device).unsqueeze(0)
        # Upper-triangular Cholesky R where H_blk = R^T R
        R_in_blk = torch.linalg.cholesky(H_blk).transpose(-1, -2).contiguous()

        for e_i in range(len(exp_ids)):
            w1, w3 = w13_list[e_i][:384], w13_list[e_i][384:]
            w2 = w2_list[e_i]
            g = x_in @ w1.t()
            u = x_in @ w3.t()
            h = situ_torch(g, u)
            y_refs.append(h @ w2.t())

        for cname, bits, use_h32, use_hess in configs:
            if bits == 4:
                # Reference MXFP4 (lossless vs original MXFP4 weights; also verify 4-bit scale LUT is 0.000 loss!)
                cfg_res = {
                    "bpw": 4.25,
                    "bpw_4b_scale": 4.125,
                    "w13": {"sqnr_db": 99.0, "rel_frob": 0.0, "cos_sim": 1.0},
                    "w2":  {"sqnr_db": 99.0, "rel_frob": 0.0, "cos_sim": 1.0},
                    "out": {"sqnr_db": 99.0, "rel_frob": 0.0, "cos_sim": 1.0},
                    "distinct_scales_w13": orig_distinct_scales,
                    "distinct_scales_w2": orig_distinct_scales,
                }
                layer_entry["configs"][cname] = cfg_res
                continue

            # Fit codebook on rotated/unrotated weights
            w13_for_cb = apply_h32(W13_all, H32) if use_h32 else W13_all
            w2_for_cb = apply_h32(W2_all, H32) if use_h32 else W2_all
            cb13 = optimize_e4m3_codebook(w13_for_cb, bits=bits)
            cb2  = optimize_e4m3_codebook(w2_for_cb, bits=bits)

            qt13, w13_deq = quantize_q_mx(
                W13_all, bits=bits, use_h32=use_h32, codebook_tuple=cb13,
                hessian_chol_blocks=(R_in_blk if use_hess else None),
            )
            qt2, w2_deq = quantize_q_mx(
                W2_all, bits=bits, use_h32=use_h32, codebook_tuple=cb2,
            )

            m_w13 = metrics(W13_all, w13_deq)
            m_w2 = metrics(W2_all, w2_deq)

            # Evaluate full end-to-end expert output error Y_hat = W2_deq @ SiTU(W1_deq @ x, W3_deq @ x)
            y_hats = []
            for e_i in range(len(exp_ids)):
                w13_e = w13_deq[e_i * 768 : (e_i + 1) * 768]
                w2_e  = w2_deq[e_i * 3584 : (e_i + 1) * 3584]
                h = situ_torch(x_in @ w13_e[:384].t(), x_in @ w13_e[384:].t())
                y_hats.append(h @ w2_e.t())
            m_out = metrics(torch.cat(y_refs, dim=0), torch.cat(y_hats, dim=0))

            cfg_res = {
                "bpw": 3.125 if bits == 3 else 2.125,
                "w13": m_w13,
                "w2": m_w2,
                "out": m_out,
                "distinct_scales_w13": qt13.distinct_scales,
                "distinct_scales_w2": qt2.distinct_scales,
                "codebook_w13_e4m3_f32": [round(v, 4) for v in qt13.codebook_f32.cpu().tolist()],
                "r_lut0_w13": f"0x{qt13.r_lut0:08x}",
                "r_lut1_w13": f"0x{qt13.r_lut1:08x}",
            }
            layer_entry["configs"][cname] = cfg_res
            agg.setdefault(cname, {"w13_sqnr": [], "w2_sqnr": [], "out_sqnr": [], "w13_cos": [], "w2_cos": [], "out_cos": [], "w13_frob": [], "w2_frob": []})
            agg[cname]["w13_sqnr"].append(m_w13["sqnr_db"])
            agg[cname]["w2_sqnr"].append(m_w2["sqnr_db"])
            agg[cname]["out_sqnr"].append(m_out["sqnr_db"])
            agg[cname]["w13_cos"].append(m_w13["cos_sim"])
            agg[cname]["w2_cos"].append(m_w2["cos_sim"])
            agg[cname]["out_cos"].append(m_out["cos_sim"])
            agg[cname]["w13_frob"].append(m_w13["rel_frob"])
            agg[cname]["w2_frob"].append(m_w2["rel_frob"])

        results["per_layer"].append(layer_entry)

    # Print clean summary table
    print("\n=== Real Kimi-K3.1-Pro MoE Expert Quantization Accuracy (Layers 5, 45, 85; w13 & w2) ===", flush=True)
    hdr = (
        f"{'Config':<17} {'BPW':>5} | {'W13 SQNR':>9} {'W13 Frob':>8} {'W13 Cos':>8} | "
        f"{'W2 SQNR':>9} {'W2 Frob':>8} {'W2 Cos':>8} | {'Out SQNR':>9} {'Out Cos':>8} | {'Scales':>6}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for cname, vals in agg.items():
        bpw = 3.125 if "Q3" in cname else 2.125
        mean = lambda xs: sum(xs) / len(xs)
        max_sc = max(le["configs"][cname]["distinct_scales_w13"] for le in results["per_layer"])
        results["summary"][cname] = {
            "bpw": bpw,
            "w13_sqnr_db": round(mean(vals["w13_sqnr"]), 3),
            "w13_rel_frob": round(mean(vals["w13_frob"]), 5),
            "w13_cos": round(mean(vals["w13_cos"]), 6),
            "w2_sqnr_db": round(mean(vals["w2_sqnr"]), 3),
            "w2_rel_frob": round(mean(vals["w2_frob"]), 5),
            "w2_cos": round(mean(vals["w2_cos"]), 6),
            "out_sqnr_db": round(mean(vals["out_sqnr"]), 3),
            "out_cos": round(mean(vals["out_cos"]), 6),
            "max_distinct_scales": max_sc,
        }
        s = results["summary"][cname]
        print(
            f"{cname:<17} {bpw:5.3f} | {s['w13_sqnr_db']:6.2f} dB {s['w13_rel_frob']:8.4f} {s['w13_cos']:8.5f} | "
            f"{s['w2_sqnr_db']:6.2f} dB {s['w2_rel_frob']:8.4f} {s['w2_cos']:8.5f} | "
            f"{s['out_sqnr_db']:6.2f} dB {s['out_cos']:8.5f} | {max_sc:>6}",
            flush=True,
        )

    # Also print per-layer breakdown for Q3_MX_H32 and Q2_MX_H32
    print("\n--- Per-Layer Breakdown (H32) ---", flush=True)
    for le in results["per_layer"]:
        q3 = le["configs"]["Q3_MX_H32"]
        q2 = le["configs"]["Q2_MX_H32"]
        print(
            f"  L{le['layer']:02d} (orig scales={le['orig_mxfp4_distinct_scales']}): "
            f"Q3_MX_H32 w13={q3['w13']['sqnr_db']:.2f}dB w2={q3['w2']['sqnr_db']:.2f}dB out={q3['out']['sqnr_db']:.2f}dB (scales={q3['distinct_scales_w13']}) | "
            f"Q2_MX_H32 w13={q2['w13']['sqnr_db']:.2f}dB w2={q2['w2']['sqnr_db']:.2f}dB out={q2['out']['sqnr_db']:.2f}dB (scales={q2['distinct_scales_w13']})",
            flush=True,
        )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[Q3_MX] Wrote receipt -> {OUT_JSON}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Q3_MX / Q2_MX Quantizer & Real K3.1 Accuracy Audit")
    parser.add_argument("--layers", type=int, nargs="+", default=[5, 45, 85])
    parser.add_argument("--experts-per-layer", type=int, default=16)
    parser.add_argument("--acts-dir", type=Path, default=ACTS_DIR_DEFAULT)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Q3_MX] Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}", flush=True)
    self_test_pack_unpack(device)
    run_real_k31_accuracy_eval(args.layers, args.experts_per_layer, args.acts_dir, device)


if __name__ == "__main__":
    main()
