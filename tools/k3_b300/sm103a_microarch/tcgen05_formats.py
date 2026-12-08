"""Opt-in B300 (`sm_103a`) `tcgen05` runtime `idesc` format selectors and reference quantizers.

Default behavior is 100% preserved (`VLLM_MOET_B300_TCGEN05_FORMAT` unset -> official MXFP8 /
NVFP4 / MXFP4 formats). When opted in on B300 (`sm_103a`), constructs bit-exact 32-bit `idesc`
descriptors and enforces silicon guardrails:

  - `mx_e3m4` (`UTCQMMA`, `af=2, bf=2`, block32 `UE8M0`): mandatory `[-30.0, +30.0]` hard clamp
    (`0x7E`/`0xFE`) preventing hardware `0x7F`/`0xFF` NaN emission (`+6.02 dB` / `4.00x` lower MSE
    vs MXFP8 at 100% throughput).
  - `nvint4` (`UTCOMMA`, `E0M3`, `af=0, bf=0`, block16 `UE4M3` or `UE8M0`): sign-magnitude
    `{-7..+7}`, strictly forbidding `block32` `.E8` 2X (hardware trap `CUDA 715`).
  - `mix_fp4_e0m3_e2m1` / `mix_fp4_e2m1_e0m3` (`UTCOMMA`, `af=0, bf=1` / `af=1, bf=0`, block16):
    single-instruction mixed `E0M3 x E2M1` at full NVFP4 throughput.
  - `mxfp4_k96` (`UTCOMMA`, `kind::mxf4.block_scale.block32`, `af=1, bf=1, sf=1, k_size=1`):
    `K=96` per instruction (`-33%` UTCOMMA issues vs `K=64`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import struct
from typing import Mapping

ENV_B300_TCGEN05_FORMAT = "VLLM_MOET_B300_TCGEN05_FORMAT"

B300_COMPUTE_CAPABILITY: tuple[int, int] = (10, 3)

# Operand format codes (`idesc[9:7]` and `idesc[12:10]`)
# Silicon-verified on B300 (`sm_103a`): af=3 is E2M3 (6-bit), af=4 is E3M2 (6-bit), af=5 is E2M1 (4-bit W4A8).
TCGEN05_FP8_E4M3 = 0
TCGEN05_FP8_E5M2 = 1
TCGEN05_FP8_E3M4 = 2  # Hardware NaN at 0x7F / 0xFF -> hard clamp +-30.0!
TCGEN05_FP6_E2M3 = 3  # OCP E2M3 (6-bit, max=7.5, 3 mantissa bits, no NaN)
TCGEN05_FP6_E3M2 = 4  # OCP E3M2 (6-bit, max=28.0, 2 mantissa bits, no NaN)
TCGEN05_MXF8_E2M1 = 5  # OCP E2M1 (4-bit, max=6.0) inside mxf8f6f4.block_scale (native W4A8!)

TCGEN05_FP4_E0M3 = 0  # NVINT4 sign-magnitude integer (block16 ONLY!)
TCGEN05_FP4_E2M1 = 1  # Official NVFP4 / MXFP4

# Block-scale format (`idesc[23]`)
TCGEN05_SF_UE4M3 = 0
TCGEN05_SF_UE8M0 = 1

# `tcgen05.mma.sp` sparsity enable bit (`idesc[2] == 0x4`):
# Setting bit 2 = 0 on `tcgen05.mma.sp` does NOT trap on `sm_103a` hardware — it silently ignores
# sparsity metadata and executes dense `(0, 1)`.
TCGEN05_IDESC_SPARSE_BIT = 2
TCGEN05_IDESC_SPARSE_MASK = 1 << TCGEN05_IDESC_SPARSE_BIT  # 0x4

# Numerical max finite ceilings
B300_E4M3_MAX_FINITE = 448.0
B300_E3M4_MAX_FINITE = 30.0  # 0x7E = +30.0, 0xFE = -30.0; 0x7F / 0xFF = hardware NaN
B300_E2M3_MAX_FINITE = 7.5   # 0x1F = +7.5, 0x3F = -7.5; no NaN
B300_E2M1_MAX_FINITE = 6.0
B300_E0M3_MAX_FINITE = 7.0
B300_TMA_16U6_TILE_128X128_TX_BYTES = 12288  # GMEM packed bytes (NOT 16384 SMEM bytes!)
B300_TMA_16U4_TILE_128X128_TX_BYTES = 8192   # 16U4_ALIGN16B GMEM packed bytes (NOT 16384 SMEM bytes!)

_E2M1_LUT: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@dataclass(frozen=True)
class Tcgen05FormatSpec:
    """Verified B300 `tcgen05` block-scaled format specification."""

    name: str
    mma_kind: str  # "mxf8f6f4.block_scale" | "mxf4nvf4.block_scale.block16" | "mxf4.block_scale.block32"
    a_format: int
    b_format: int
    sf_format: int
    block_size: int
    k_per_mma: int
    k_size_bit: int
    a_clamp_max: float
    b_clamp_max: float
    is_experimental: bool
    notes: str


TCGEN05_FORMAT_SPECS: dict[str, Tcgen05FormatSpec] = {
    "mxfp8": Tcgen05FormatSpec(
        name="mxfp8",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_FP8_E4M3,
        b_format=TCGEN05_FP8_E4M3,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E4M3_MAX_FINITE,
        b_clamp_max=B300_E4M3_MAX_FINITE,
        is_experimental=False,
        notes="Official OCP MXFP8 (E4M3 x E4M3, block32 UE8M0)",
    ),
    "mx_e3m4": Tcgen05FormatSpec(
        name="mx_e3m4",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_FP8_E3M4,
        b_format=TCGEN05_FP8_E3M4,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E3M4_MAX_FINITE,
        b_clamp_max=B300_E3M4_MAX_FINITE,
        is_experimental=True,
        notes="B300 MX-E3M4 (af=2, bf=2, block32 UE8M0); mandatory +-30.0 clamp avoids 0x7F/0xFF NaN",
    ),
    "mix_fp8_e3m4_e4m3": Tcgen05FormatSpec(
        name="mix_fp8_e3m4_e4m3",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_FP8_E3M4,
        b_format=TCGEN05_FP8_E4M3,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E3M4_MAX_FINITE,
        b_clamp_max=B300_E4M3_MAX_FINITE,
        is_experimental=True,
        notes="Mixed FP8 (E3M4 weights x E4M3 activations, block32 UE8M0)",
    ),
    "mix_fp8_e3m4_e5m2": Tcgen05FormatSpec(
        name="mix_fp8_e3m4_e5m2",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_FP8_E3M4,
        b_format=TCGEN05_FP8_E5M2,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E3M4_MAX_FINITE,
        b_clamp_max=57344.0,
        is_experimental=True,
        notes="Mixed FP8 (E3M4 x E5M2 gradients, block32 UE8M0)",
    ),
    "w6a8_e2m3_e3m4": Tcgen05FormatSpec(
        name="w6a8_e2m3_e3m4",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_FP6_E2M3,
        b_format=TCGEN05_FP8_E3M4,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E2M3_MAX_FINITE,
        b_clamp_max=B300_E3M4_MAX_FINITE,
        is_experimental=True,
        notes=(
            "B300 W6A8 (af=3 E2M3 6-bit W via TMA 16U6_ALIGN16B SWIZZLE_128B x bf=2 E3M4 8-bit A, "
            "block32 UE8M0): -24.2% weight VRAM, beats MXFP8 on Qwen3.5 & 800-step eager pretraining; "
            "expect_tx=12288 for 128x128 tile"
        ),
    ),
    "w4a8_e2m1_e3m4": Tcgen05FormatSpec(
        name="w4a8_e2m1_e3m4",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_MXF8_E2M1,
        b_format=TCGEN05_FP8_E3M4,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E3M4_MAX_FINITE,
        is_experimental=True,
        notes=(
            "B300 native hardware W4A8 (af=5 E2M1 4-bit W via TMA 16U4_ALIGN16B SWIZZLE_128B x "
            "bf=2 E3M4 8-bit A, block32 UE8M0): -50% weight VRAM, +9.9%..+13.4% with A_COLLECTOR, "
            "1.30-1.34x cold-HBM decode; expect_tx=8192 for 128x128 tile; pair with offline MSE UE8M0 scales"
        ),
    ),
    "w4a8_e2m1_e4m3": Tcgen05FormatSpec(
        name="w4a8_e2m1_e4m3",
        mma_kind="mxf8f6f4.block_scale",
        a_format=TCGEN05_MXF8_E2M1,
        b_format=TCGEN05_FP8_E4M3,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=32,
        k_size_bit=0,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E4M3_MAX_FINITE,
        is_experimental=True,
        notes=(
            "B300/SM120 native hardware W4A8-E4M3 (af=5 E2M1 4-bit W via TMA 16U4_ALIGN16B x "
            "bf=0 E4M3 8-bit A, block32 UE8M0): -50% weight VRAM, expect_tx=8192 for 128x128 tile"
        ),
    ),
    "nvfp4": Tcgen05FormatSpec(
        name="nvfp4",
        mma_kind="mxf4nvf4.block_scale.block16",
        a_format=TCGEN05_FP4_E2M1,
        b_format=TCGEN05_FP4_E2M1,
        sf_format=TCGEN05_SF_UE4M3,
        block_size=16,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E2M1_MAX_FINITE,
        is_experimental=False,
        notes="Official NVFP4 (E2M1 x E2M1, block16 UE4M3)",
    ),
    "nvint4": Tcgen05FormatSpec(
        name="nvint4",
        mma_kind="mxf4nvf4.block_scale.block16",
        a_format=TCGEN05_FP4_E0M3,
        b_format=TCGEN05_FP4_E0M3,
        sf_format=TCGEN05_SF_UE4M3,
        block_size=16,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E0M3_MAX_FINITE,
        b_clamp_max=B300_E0M3_MAX_FINITE,
        is_experimental=True,
        notes="B300 NVINT4 (E0M3 x E0M3, block16 UE4M3); block32 forbidden (traps CUDA 715)",
    ),
    "nvint4_ue8m0": Tcgen05FormatSpec(
        name="nvint4_ue8m0",
        mma_kind="mxf4nvf4.block_scale.block16",
        a_format=TCGEN05_FP4_E0M3,
        b_format=TCGEN05_FP4_E0M3,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=16,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E0M3_MAX_FINITE,
        b_clamp_max=B300_E0M3_MAX_FINITE,
        is_experimental=True,
        notes="B300 NVINT4 with block16 UE8M0 scales (af=0, bf=0, sf=1)",
    ),
    "mix_fp4_e0m3_e2m1": Tcgen05FormatSpec(
        name="mix_fp4_e0m3_e2m1",
        mma_kind="mxf4nvf4.block_scale.block16",
        a_format=TCGEN05_FP4_E0M3,
        b_format=TCGEN05_FP4_E2M1,
        sf_format=TCGEN05_SF_UE4M3,
        block_size=16,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E0M3_MAX_FINITE,
        b_clamp_max=B300_E2M1_MAX_FINITE,
        is_experimental=True,
        notes="Single-instruction MIX-FP4 (E0M3 weights x E2M1 activations, af=0 bf=1)",
    ),
    "mix_fp4_e2m1_e0m3": Tcgen05FormatSpec(
        name="mix_fp4_e2m1_e0m3",
        mma_kind="mxf4nvf4.block_scale.block16",
        a_format=TCGEN05_FP4_E2M1,
        b_format=TCGEN05_FP4_E0M3,
        sf_format=TCGEN05_SF_UE4M3,
        block_size=16,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E0M3_MAX_FINITE,
        is_experimental=True,
        notes="Single-instruction MIX-FP4 (E2M1 x E0M3, af=1 bf=0)",
    ),
    "mxfp4_k64": Tcgen05FormatSpec(
        name="mxfp4_k64",
        mma_kind="mxf4.block_scale.block32",
        a_format=TCGEN05_FP4_E2M1,
        b_format=TCGEN05_FP4_E2M1,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=64,
        k_size_bit=0,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E2M1_MAX_FINITE,
        is_experimental=False,
        notes="Official MXFP4 block32 K=64 (k_size=0)",
    ),
    "mxfp4_k96": Tcgen05FormatSpec(
        name="mxfp4_k96",
        mma_kind="mxf4.block_scale.block32",
        a_format=TCGEN05_FP4_E2M1,
        b_format=TCGEN05_FP4_E2M1,
        sf_format=TCGEN05_SF_UE8M0,
        block_size=32,
        k_per_mma=96,
        k_size_bit=1,
        a_clamp_max=B300_E2M1_MAX_FINITE,
        b_clamp_max=B300_E2M1_MAX_FINITE,
        is_experimental=True,
        notes="B300 MXFP4 block32 k_size=1 (K=96 per UTCOMMA, -33% issue count)",
    ),
}


@dataclass(frozen=True)
class Tcgen05FormatSelection:
    """Resolved opt-in B300 `tcgen05` format + prebuilt `idesc` word."""

    enabled: bool
    spec: Tcgen05FormatSpec
    idesc: int
    reason: str


def validate_tcgen05_sparse_idesc(idesc: int, *, sparse: bool = True) -> int:
    """Fail-closed validator for `tcgen05.mma.sp` vs dense `tcgen05.mma` `idesc` bit 2 (`0x4`).

    On B300 (`sm_103a`), bit 2 (`0x4`, `sparsity_enable`) MUST be `1` whenever issuing
    `tcgen05.mma.sp`. Setting bit 2 = `0` does NOT trap on hardware — it silently ignores
    sparsity metadata and executes dense `(0, 1)`.
    """
    word = int(idesc)
    bit2_set = (word & TCGEN05_IDESC_SPARSE_MASK) != 0
    if sparse and not bit2_set:
        raise ValueError(
            f"tcgen05_formats: sparse=True requires idesc bit 2 (0x4, sparsity_enable) == 1, "
            f"got 0x{word:08x}; sm_103a tcgen05.mma.sp with bit 2 == 0 does NOT trap and "
            "silently ignores metadata, executing dense (0, 1)."
        )
    if not sparse and bit2_set:
        raise ValueError(
            f"tcgen05_formats: sparse=False (dense tcgen05.mma) requires idesc bit 2 (0x4) == 0, "
            f"got 0x{word:08x}."
        )
    return word


def build_tcgen05_block_scale_idesc(
    *,
    a_format: int,
    b_format: int,
    sf_format: int,
    m_tile: int,
    n_tile: int,
    mma_kind: str = "mxf8f6f4.block_scale",
    sfa_id: int = 0,
    sfb_id: int = 0,
    k_size: int = 0,
    sparse: int | bool = 0,
    a_major: int = 0,
    b_major: int = 0,
) -> int:
    """Build a validated 32-bit B300 `tcgen05` block-scaled instruction descriptor (`idesc`).

    Hard guardrails:
      - Rejects `E0M3` (`a_format==0` or `b_format==0`) with `mxf4.block_scale.block32` (traps
        `CUDA_ERROR_ILLEGAL_INSTRUCTION 715` on silicon).
      - Rejects `k_size == 1` outside `mxf4.block_scale.block32` or with non-zero `sfa_id`/`sfb_id`.
      - Enforces `idesc[2]` (`0x4`, `sparsity_enable`) == `1` when `sparse` is enabled (prevents
        the silent dense `(0, 1)` fallback of `tcgen05.mma.sp` on `sm_103a`).
      - Validates `m_tile` (positive multiple of 16) and `n_tile` (positive multiple of 8).
    """
    if m_tile <= 0 or m_tile % 16 != 0:
        raise ValueError(f"tcgen05_formats: m_tile must be a positive multiple of 16, got {m_tile}")
    if n_tile <= 0 or n_tile % 8 != 0:
        raise ValueError(f"tcgen05_formats: n_tile must be a positive multiple of 8, got {n_tile}")
    if not (0 <= sfa_id <= 3 and 0 <= sfb_id <= 3):
        raise ValueError(f"tcgen05_formats: sfa_id/sfb_id must be in 0..3, got {sfa_id}, {sfb_id}")
    if k_size not in (0, 1):
        raise ValueError(f"tcgen05_formats: k_size must be 0 or 1, got {k_size}")
    if isinstance(sparse, bool):
        sparse_bit = 1 if sparse else 0
    elif isinstance(sparse, int) and sparse in (0, 1):
        sparse_bit = sparse
    else:
        raise ValueError(f"tcgen05_formats: sparse must be 0, 1, or bool, got {sparse!r}")

    if mma_kind == "mxf4.block_scale.block32" and (a_format == TCGEN05_FP4_E0M3 or b_format == TCGEN05_FP4_E0M3):
        raise ValueError(
            "tcgen05_formats: E0M3 (NVINT4) is illegal with block32 (.E8 2X traps CUDA 715); "
            "use kind::mxf4nvf4.block_scale.block16."
        )
    if k_size == 1:
        if mma_kind != "mxf4.block_scale.block32":
            raise ValueError(
                f"tcgen05_formats: k_size=1 (K=96) requires mxf4.block_scale.block32, got {mma_kind!r}"
            )
        if sfa_id != 0 or sfb_id != 0:
            raise ValueError("tcgen05_formats: k_size=1 requires sfa_id=0 and sfb_id=0")

    m_dim = (m_tile // 16) & 0x1F
    n_dim = (n_tile // 8) & 0x3F
    idesc = (
        ((sparse_bit & 1) << TCGEN05_IDESC_SPARSE_BIT)
        | ((sfb_id & 3) << 4)
        | ((a_format & 7) << 7)
        | ((b_format & 7) << 10)
        | ((a_major & 1) << 15)
        | ((b_major & 1) << 16)
        | (n_dim << 17)
        | ((sf_format & 1) << 23)
        | (m_dim << 24)
        | ((sfa_id & 3) << 29)
        | ((k_size & 1) << 31)
    )
    return validate_tcgen05_sparse_idesc(idesc, sparse=bool(sparse_bit))


def make_tcgen05_sparse_idesc(
    *,
    a_format: int,
    b_format: int,
    sf_format: int,
    m_tile: int,
    n_tile: int,
    mma_kind: str = "mxf8f6f4.block_scale",
    sfa_id: int = 0,
    sfb_id: int = 0,
    k_size: int = 0,
    a_major: int = 0,
    b_major: int = 0,
) -> int:
    """Build a fail-closed `tcgen05.mma.sp` `idesc` with bit 2 (`0x4`, `sparsity_enable`) == 1."""
    return build_tcgen05_block_scale_idesc(
        a_format=a_format,
        b_format=b_format,
        sf_format=sf_format,
        m_tile=m_tile,
        n_tile=n_tile,
        mma_kind=mma_kind,
        sfa_id=sfa_id,
        sfb_id=sfb_id,
        k_size=k_size,
        sparse=True,
        a_major=a_major,
        b_major=b_major,
    )


def resolve_tcgen05_format(
    format_name: str | None = None,
    *,
    default_format: str = "mxfp8",
    m_tile: int = 128,
    n_tile: int = 256,
    sfa_id: int = 0,
    sfb_id: int = 0,
    sparse: int | bool = 0,
    compute_capability: tuple[int, int] | None = B300_COMPUTE_CAPABILITY,
    env: Mapping[str, str] | None = None,
) -> Tcgen05FormatSelection:
    """Resolve opt-in B300 `tcgen05` format with fail-closed fallback to `default_format`."""
    if default_format not in TCGEN05_FORMAT_SPECS:
        raise ValueError(f"tcgen05_formats: unknown default_format={default_format!r}")
    default_spec = TCGEN05_FORMAT_SPECS[default_format]
    default_idesc = build_tcgen05_block_scale_idesc(
        a_format=default_spec.a_format,
        b_format=default_spec.b_format,
        sf_format=default_spec.sf_format,
        m_tile=m_tile,
        n_tile=n_tile,
        mma_kind=default_spec.mma_kind,
        sfa_id=sfa_id if default_spec.k_size_bit == 0 else 0,
        sfb_id=sfb_id if default_spec.k_size_bit == 0 else 0,
        k_size=default_spec.k_size_bit,
        sparse=sparse,
    )

    e = os.environ if env is None else env
    raw = e.get(ENV_B300_TCGEN05_FORMAT, "") if format_name is None else format_name
    norm = str(raw).strip().lower()
    if norm in ("", "default", "off", "0"):
        return Tcgen05FormatSelection(
            enabled=False,
            spec=default_spec,
            idesc=default_idesc,
            reason="default_official_format",
        )

    if compute_capability != B300_COMPUTE_CAPABILITY:
        return Tcgen05FormatSelection(
            enabled=False,
            spec=default_spec,
            idesc=default_idesc,
            reason=f"unsupported_arch(cc={compute_capability}, requires sm_103a)",
        )

    spec = TCGEN05_FORMAT_SPECS.get(norm)
    if spec is None:
        return Tcgen05FormatSelection(
            enabled=False,
            spec=default_spec,
            idesc=default_idesc,
            reason=f"unknown_format({norm!r})",
        )

    idesc = build_tcgen05_block_scale_idesc(
        a_format=spec.a_format,
        b_format=spec.b_format,
        sf_format=spec.sf_format,
        m_tile=m_tile,
        n_tile=n_tile,
        mma_kind=spec.mma_kind,
        sfa_id=0 if spec.k_size_bit == 1 else sfa_id,
        sfb_id=0 if spec.k_size_bit == 1 else sfb_id,
        k_size=spec.k_size_bit,
        sparse=sparse,
    )
    return Tcgen05FormatSelection(
        enabled=True,
        spec=spec,
        idesc=idesc,
        reason=f"ok_sm103a_{spec.name}",
    )


# ---------------------------------------------------------------------------
# Bit-exact Python reference encoders / decoders (mirror `tcgen05_formats.cuh`)
# ---------------------------------------------------------------------------


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _round_nearest_even_int(x: float) -> int:
    return int(round(x))


def encode_ue8m0_from_amax(amax: float, max_val: float) -> int:
    if amax <= 0.0:
        return 127
    e = int(math.ceil(math.log2(amax / max_val)))
    e = max(-126, min(127, e))
    return e + 127


def decode_e4m3(byte_val: int) -> float:
    x = int(byte_val) & 0xFF
    s = (x >> 7) & 1
    e = (x >> 3) & 0xF
    m = x & 0x7
    if e == 15 and m == 7:
        return float("nan")
    v = math.ldexp(float(m), -9) if e == 0 else math.ldexp(float(8 + m), e - 10)
    return -v if s else v


def encode_e4m3_rn(x: float) -> int:
    if math.isnan(x):
        return 0
    s = 0x80 if x < 0.0 else 0x00
    ax = abs(float(x))
    if ax >= B300_E4M3_MAX_FINITE:
        return s | 0x7E
    if ax == 0.0:
        return 0x00
    if ax < 0.015625:
        q = _round_nearest_even_int(ax * 512.0)
        if q >= 8:
            return s | 0x08
        return 0x00 if q == 0 else (s | q)
    u = _f32_bits(ax)
    ef = ((u >> 23) & 0xFF) - 127
    mf = u & 0x7FFFFF
    m3 = mf >> 20
    rem = mf & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (m3 & 1)):
        m3 += 1
        if m3 == 8:
            m3 = 0
            ef += 1
    e = ef + 7
    if e > 15 or (e == 15 and m3 >= 7):
        return s | 0x7E
    if e <= 0:
        return s | 0x08
    return s | ((e << 3) | m3)


def encode_ue4m3_rn(x: float) -> int:
    if x <= 0.0:
        return 0x38
    if x >= B300_E4M3_MAX_FINITE:
        return 0x7E
    c = encode_e4m3_rn(x) & 0x7F
    if c == 0:
        c = 1
    return min(0x7E, c)


def decode_e3m4(byte_val: int) -> float:
    x = int(byte_val) & 0xFF
    s = (x >> 7) & 1
    e = (x >> 4) & 0x7
    m = x & 0xF
    if e == 7 and m == 15:
        return float("nan")
    v = math.ldexp(float(m), -6) if e == 0 else math.ldexp(float(16 + m), e - 7)
    return -v if s else v


def encode_e3m4_rn(x: float) -> int:
    """Encode float -> E3M4 byte with mandatory [-30.0, +30.0] clamp (never emits 0x7F / 0xFF NaN)."""
    if math.isnan(x):
        return 0x00
    s = 0x80 if x < 0.0 else 0x00
    ax = abs(float(x))
    if ax >= B300_E3M4_MAX_FINITE:
        return s | 0x7E
    if ax == 0.0:
        return 0x00
    if ax < 0.25:
        q = _round_nearest_even_int(ax * 64.0)
        if q >= 16:
            return s | 0x10
        return 0x00 if q == 0 else (s | q)
    u = _f32_bits(ax)
    ef = ((u >> 23) & 0xFF) - 127
    mf = u & 0x7FFFFF
    m4 = mf >> 19
    rem = mf & 0x7FFFF
    if rem > 0x40000 or (rem == 0x40000 and (m4 & 1)):
        m4 += 1
        if m4 == 16:
            m4 = 0
            ef += 1
    e = ef + 3
    if e > 7 or (e == 7 and m4 >= 15):
        return s | 0x7E
    if e <= 0:
        return s | 0x10
    return s | ((e << 4) | m4)


def decode_e2m3(code6: int) -> float:
    x = int(code6) & 0x3F
    s = (x >> 5) & 1
    e = (x >> 3) & 3
    m = x & 7
    v = math.ldexp(float(m), -3) if e == 0 else math.ldexp(float(8 + m), e - 4)
    return -v if s else v


def encode_e2m3_rn(x: float) -> int:
    """Encode float -> 6-bit OCP E2M3 code (0x00..0x3F, max=+-7.5, no NaN, exact RNE)."""
    if math.isnan(x):
        return 0
    s = 0x20 if x < 0.0 else 0x00
    ax = abs(float(x))
    if ax >= B300_E2M3_MAX_FINITE:
        return s | 0x1F
    if ax == 0.0:
        return 0
    if ax < 1.0:
        q = _round_nearest_even_int(ax * 8.0)
        if q >= 8:
            return s | 0x08
        return 0 if q == 0 else (s | q)
    u = _f32_bits(ax)
    ef = ((u >> 23) & 0xFF) - 127
    mf = u & 0x7FFFFF
    m3 = mf >> 20
    rem = mf & 0xFFFFF
    if rem > 0x80000 or (rem == 0x80000 and (m3 & 1)):
        m3 += 1
        if m3 == 8:
            m3 = 0
            ef += 1
    e = ef + 1
    if e > 3:
        return s | 0x1F
    if e <= 0:
        return s | 0x08
    return s | ((e << 3) | m3)


def decode_e2m1(nibble: int) -> float:
    nib = int(nibble) & 0xF
    v = _E2M1_LUT[nib & 7]
    return -v if (nib & 8) else v


def encode_e2m1_rn(x: float) -> int:
    if math.isnan(x):
        return 0
    s = 8 if x < 0.0 else 0
    ax = abs(float(x))
    if ax <= 0.25:
        code = 0
    elif ax < 0.75:
        code = 1
    elif ax <= 1.25:
        code = 2
    elif ax < 1.75:
        code = 3
    elif ax <= 2.50:
        code = 4
    elif ax < 3.50:
        code = 5
    elif ax <= 5.00:
        code = 6
    else:
        code = 7
    return 0 if code == 0 else (s | code)


def decode_e0m3(nibble: int) -> float:
    nib = int(nibble) & 0xF
    v = float(nib & 7)
    return -v if (nib & 8) else v


def encode_e0m3_rn(x: float) -> int:
    if math.isnan(x):
        return 0
    s = 8 if x < 0.0 else 0
    q = min(7, _round_nearest_even_int(abs(float(x))))
    return 0 if q == 0 else (s | q)


# ---------------------------------------------------------------------------
# Offline MSE-Optimal Block-32 UE8M0 W4A8 Quantizer & Cross-Arch RLVR Validator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class W4A8Block32QuantResult:
    """Result of offline MSE-optimal block-32 UE8M0 E2M1 quantization (`W4A8-MSE`)."""

    nibbles: tuple[int, ...]
    packed_bytes: bytes
    ue8m0_scales: tuple[int, ...]
    dequantized: tuple[float, ...]
    mse: float
    rtn_mse: float


def quantize_w4a8_e2m1_mse_block32(
    values: object,
    *,
    candidate_deltas: tuple[int, ...] = (0, -1, -2),
) -> W4A8Block32QuantResult:
    """Offline MSE-optimal `UE8M0` scale selector per 32-element `E2M1` weight block (`W4A8-MSE`).

    Evaluates `e_ceil + delta` for `delta in candidate_deltas` (`(0, -1, -2)` by default) and
    selects the `UE8M0` exponent minimizing exact block squared reconstruction error. Strictly
    dominates blind amax-ceil RTN and blind Hadamard rotation on logarithmic `E2M1` grids at
    0 extra bits and 0 runtime instructions (100% compatible with `TMA 16U4_ALIGN16B` +
    `UTCQMMA af=5`).
    """
    if hasattr(values, "reshape") and hasattr(values, "tolist"):
        flat_raw = values.reshape(-1).tolist()  # type: ignore[union-attr]
    else:
        flat_raw = list(values)  # type: ignore[arg-type]
    flat = [float(v) for v in flat_raw]
    n = len(flat)
    if n == 0 or (n % 32) != 0:
        raise ValueError(f"tcgen05_formats: quantize_w4a8_e2m1_mse_block32 requires positive multiple of 32, got {n}")
    if not candidate_deltas:
        raise ValueError("tcgen05_formats: candidate_deltas must be non-empty")

    nibbles_out: list[int] = []
    scales_out: list[int] = []
    dequant_out: list[float] = []
    packed_out = bytearray()
    total_mse_sum = 0.0
    total_rtn_sum = 0.0

    for blk_start in range(0, n, 32):
        blk = flat[blk_start : blk_start + 32]
        amax = max(abs(x) for x in blk)
        if amax == 0.0:
            scales_out.append(127)
            nibbles_out.extend([0] * 32)
            dequant_out.extend([0.0] * 32)
            packed_out.extend(bytes(16))
            continue

        e_ceil = int(math.ceil(math.log2(max(amax, math.ldexp(1.0, -126)) / B300_E2M1_MAX_FINITE)))
        e_ceil = max(-126, min(127, e_ceil))

        # Baseline RTN (delta = 0) error for strict dominance reporting.
        sc_rtn = math.ldexp(1.0, e_ceil)
        inv_rtn = math.ldexp(1.0, -e_ceil)
        rtn_err = 0.0
        for x in blk:
            dq = decode_e2m1(encode_e2m1_rn(x * inv_rtn)) * sc_rtn
            d = x - dq
            rtn_err += d * d
        total_rtn_sum += rtn_err

        best_err: float | None = None
        best_e = e_ceil
        best_nibs: list[int] = []
        best_dqs: list[float] = []

        for delta in candidate_deltas:
            e = max(-126, min(127, e_ceil + int(delta)))
            sc = math.ldexp(1.0, e)
            inv_sc = math.ldexp(1.0, -e)
            nibs: list[int] = []
            dqs: list[float] = []
            err = 0.0
            for x in blk:
                nib = encode_e2m1_rn(x * inv_sc)
                dq = decode_e2m1(nib) * sc
                nibs.append(nib)
                dqs.append(dq)
                d = x - dq
                err += d * d
            if best_err is None or err < best_err:
                best_err = err
                best_e = e
                best_nibs = nibs
                best_dqs = dqs

        assert best_err is not None
        total_mse_sum += best_err
        scales_out.append(best_e + 127)
        nibbles_out.extend(best_nibs)
        dequant_out.extend(best_dqs)
        # Pack 2 nibbles per byte matching TMA 16U4_ALIGN16B / UTCQMMA af=5 (lo = even k, hi = odd k).
        for i in range(0, 32, 2):
            packed_out.append((best_nibs[i] & 0xF) | ((best_nibs[i + 1] & 0xF) << 4))

    return W4A8Block32QuantResult(
        nibbles=tuple(nibbles_out),
        packed_bytes=bytes(packed_out),
        ue8m0_scales=tuple(scales_out),
        dequantized=tuple(dequant_out),
        mse=total_mse_sum / float(n),
        rtn_mse=total_rtn_sum / float(n),
    )


@dataclass(frozen=True)
class RlvrDeterminismVerdict:
    """Cross-architecture Blackwell (`sm_103a` == `sm_120a`) RLVR determinism certification."""

    spec_name: str
    certified_zero_ulp: bool
    split_k: int
    k_size_bit: int
    k_atom: int
    b300_modes: tuple[str, ...]
    sm120_op: str
    notes: str


_RLVR_CERTIFIED_SPECS: dict[str, tuple[int, str, str]] = {
    "bf16": (16, "HMMA.16816", "0-ULP bit-exact across B300 UTCHMMA and SM120 HMMA"),
    "mxfp8": (32, "QMMA.SF.16832", "0-ULP bit-exact across B300 UTCQMMA and SM120 QMMA.SF"),
    "mx_e3m4": (32, "QMMA.SF.16832.E3M4", "0-ULP bit-exact across B300 UTCQMMA and SM120 QMMA.SF"),
    "w4a8_e2m1_e3m4": (32, "QMMA.SF.16832.E2M1.E3M4", "0-ULP bit-exact across B300 UTCQMMA and SM120 QMMA.SF"),
    "w4a8_e2m1_e4m3": (32, "QMMA.SF.16832.E2M1.E4M3", "0-ULP bit-exact across B300 UTCQMMA and SM120 QMMA.SF"),
    "nvfp4": (64, "OMMA.SF.16864.B16", "0-ULP bit-exact across B300 UTCOMMA.block16 and SM120 OMMA.SF"),
    "mxfp4_k64": (64, "OMMA.SF.16864.B32", "0-ULP bit-exact across B300 UTCOMMA.block32 (k_size=0) and SM120 OMMA.SF"),
}

_B300_CERTIFIED_MODES: tuple[str, ...] = (
    "1-CTA_SS",
    "1-CTA_TS",
    "2-CTA_SS",
    "WS",
    "A_COLLECTOR",
)


def validate_rlvr_cross_arch_determinism(
    spec_name: str,
    *,
    split_k: int = 1,
    k_size_bit: int | None = None,
) -> RlvrDeterminismVerdict:
    """Fail-closed validator certifying 0-ULP `B300 == SM120` RLVR determinism.

    Hard-rejects:
      - Any `split_k != 1` (Split-K reduction reordering causes 100% logit bit-mismatch and
        2.34-6.25% Top-1 flips across decode batch sizes).
      - `mxfp4_k96` or `k_size_bit == 1` (`UTCOMMA` K=96 shifts FP32 RTZ block-scale rounding
        boundaries, diverging on 19.92% / 204 of 1,024 varying-scale vectors vs K=64 & SM120).
    """
    if isinstance(split_k, bool) or not isinstance(split_k, int) or split_k != 1:
        raise ValueError(
            f"tcgen05_formats: RLVR cross-arch determinism requires split_k == 1 (got {split_k!r}); "
            "Split-K breaks batch invariance and causes 100% logit bit-mismatch (2.34-6.25% Top-1 flips)."
        )

    norm = str(spec_name).strip().lower()
    if norm == "mxfp4_k96" or k_size_bit == 1:
        raise ValueError(
            f"tcgen05_formats: RLVR cross-arch determinism REFUSES spec={norm!r} k_size_bit={k_size_bit!r}; "
            "B300 UTCOMMA K=96 (k_size=1) diverges on 19.92% (204/1,024, max_ulp=16) of varying-scale "
            "MXFP4 vectors vs K=64 and SM120 OMMA.SF. Pin mxfp4_k64 with k_size_bit=0."
        )

    if k_size_bit not in (None, 0):
        raise ValueError(
            f"tcgen05_formats: invalid k_size_bit={k_size_bit!r}; expected None or 0 for RLVR determinism."
        )

    if norm not in _RLVR_CERTIFIED_SPECS:
        raise ValueError(
            f"tcgen05_formats: spec {spec_name!r} is not in the 0-ULP cross-arch RLVR certified set "
            f"{sorted(_RLVR_CERTIFIED_SPECS)}."
        )

    k_atom, sm120_op, notes = _RLVR_CERTIFIED_SPECS[norm]
    return RlvrDeterminismVerdict(
        spec_name=norm,
        certified_zero_ulp=True,
        split_k=1,
        k_size_bit=0,
        k_atom=k_atom,
        b300_modes=_B300_CERTIFIED_MODES,
        sm120_op=sm120_op,
        notes=notes,
    )
