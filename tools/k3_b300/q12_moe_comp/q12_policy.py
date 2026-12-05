"""Opt-in B300 (sm_103a) OPT Q12 MoE HBM3e Compression & Multi-Layer Dispatch Policy.

Wires together the verified B300 (NVIDIA B300 SXM6 AC, sm_103a, 148 SMs, 126.5 MiB L2,
7.67 TB/s HBM3e) optimization levers into a single fail-closed policy layer:
  1. OPT Q12 HBM3e lossless compression (`VLLM_MOET_B300_VMM_COMPRESS=1`, default OFF):
       - Real UE8M0 MoE block-scale tables (>= 2 MiB, e.g. 112 MiB/layer):
         native PCIe Gen6 HtoD compression (zero D2D rewrite) + `LDG.E.EF.EFL2.256`
         (`1.38x-1.59x`, up to `10.43 TB/s`, `+27.3%` over `LDG.E.EF.128`).
       - Zero-padded MoE routed scratch (50%-87.5% zero-pad, H=7168 BF16 = 14,336 B/row):
         enforces B300 L2-ROP `>= 128 B` contiguous warp stores (`STG.E.EF.128` default,
         beating `STG.E.EF.EFL2.256` by `-16.9..-26.9%` on writes and avoiding the `< 128 B`
         `1.000x` partial-line cliff) + `LDG.E.EF.EFL2.256` gather-combine (`1.40x-1.91x`).
       - Dense weights, dense BF16 activations, and resident KDA state bypass compression
         so KDA state stays eligible for persisting L2.
  2. OPT Q11 warp-specialized `tcgen05` + KDA/B1 & Dequant/B2 (`4+4` / `4+8` auto-dispatcher).
  3. Co-resident `l2_persist_k3` persisting L2 cap (`48 MiB` Q12-safe ceiling):
       - Silicon ablation on B300 (`126.5 MiB` L2) proved `64 MiB` persisting L2 crosses
         B300's 50%-L2 write-partition cliff during heavy `448 MiB/L` 50%-pad prefill MoE
         scratch writes (`+8.82%` full-stack regression), whereas **`48 MiB`** avoids the
         write cliff (`+0.0%` overhead on 448 MiB scratch) while retaining the full `-25.0%`
         KDA state re-read gain and beating both `0 MiB` and `64 MiB` across decode and prefill.
  4. Strict fail-closed invariants:
       - Default OFF when `VLLM_MOET_B300_VMM_COMPRESS` is unset or `0`.
       - Disabled on non-sm_103a devices, when VMM/generic compression is unsupported, or
         whenever `GRANTED_COMP == 0`.
       - `CCTL.E.PF2` strictly OFF on `sm_103a`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

from hw_levers.host_2m_pte_b300 import ENV_HOST_2M_PTE, get_host_2m_mode  # noqa: E402
from hw_levers.vmm_compress_b300 import (  # noqa: E402
    B300CompressionCaps,
    ENV_VMM_COMPRESS,
    is_vmm_compress_enabled,
)

try:
    import l2_persist_k3 as k3l2  # noqa: E402
    from warpspec_tcgen05_kda.q11_policy import (  # noqa: E402
        Q11WarpspecConfig,
        select_q11_warpspec_config,
    )
except ImportError:  # Allow policy/ctypes use in torch-free driver environments
    k3l2 = None  # type: ignore[assignment]
    Q11WarpspecConfig = object  # type: ignore[misc,assignment]
    select_q11_warpspec_config = None  # type: ignore[assignment]

B300_COMPUTE_CAPABILITY: tuple[int, int] = (10, 3)
B300_STANDALONE_PERSIST_MB: int = 64

ENV_Q12_SCRATCH_STORE = "VLLM_MOET_B300_Q12_SCRATCH_STORE"
ENV_Q12_MIN_BYTES = "VLLM_MOET_B300_Q12_MIN_BYTES"
ENV_Q12_L2_PERSIST_MB = "VLLM_MOET_B300_Q12_L2_PERSIST_MB"

# Silicon-verified B300 (sm_103a) OPT Q12 constants
Q12_B300_L2_LINE_BYTES: int = 128
Q12_B300_VMM_GRAN_BYTES: int = 2 * 1024 * 1024
Q12_B300_SAFE_L2_PERSIST_MB: int = 48  # Avoids 64 MiB half-L2 prefill scratch write cliff
Q12_K31_TOTAL_LAYERS: int = 93
Q12_K31_KDA_LAYERS: int = 69
Q12_K31_MLA_LAYERS: int = 24
Q12_K31_HIDDEN_SIZE: int = 7168
Q12_K31_BF16_ROW_BYTES: int = Q12_K31_HIDDEN_SIZE * 2  # 14,336 B = 112 x 128 B = 14 x 1024 B

Q12_STORE_CS_256: int = 0
Q12_STORE_WB_256: int = 1
Q12_STORE_CS_128: int = 2
Q12_STORE_WB_128: int = 3

Q12_READ_EF_256: int = 0
Q12_READ_EF_128: int = 1

COMPRESSIBLE_ROLES: frozenset[str] = frozenset({
    "ue8m0_scales",
    "moe_routed_scratch",
    "topk_indices",
})
BYPASS_ROLES: frozenset[str] = frozenset({
    "dense_weights",
    "kda_state",
    "gaussian_bf16_act",
    "kv_cache_fp8",
})
VALID_SCRATCH_STORES: dict[str, int] = {
    "cs128": Q12_STORE_CS_128,
    "wb128": Q12_STORE_WB_128,
    "cs256": Q12_STORE_CS_256,
    "wb256": Q12_STORE_WB_256,
}


@dataclass(frozen=True)
class Q12ArenaDecision:
    """Fail-closed HBM3e compression decision for a single Kimi K3.1 / DeepSeek tensor arena."""

    role: str
    nbytes: int
    row_bytes: int | None
    use_vmm_compress: bool
    store_policy: str
    store_policy_id: int
    read_policy: str
    read_policy_id: int
    htod_native_compress: bool
    reason: str


@dataclass(frozen=True)
class K3B300LayerPlan:
    """Stacked Q11 + Q12 + l2_persist_k3 + HOST_2M_PTE dispatch plan for one K3.1 hybrid layer."""

    layer_idx: int
    layer_kind: str  # "kda" or "mla"
    k_dim: int
    q11: Q11WarpspecConfig
    scales_arena: Q12ArenaDecision
    scratch_arena: Q12ArenaDecision
    l2_persist_mb: int
    host_2m_pte_mode: str
    use_cctl_pf2: bool
    reason: str


def configured_q12_scratch_store(override: str | None = None) -> tuple[str, int]:
    """Return configured MoE scratch store policy (default: 'cs128' = STG.E.EF.128)."""
    raw = os.environ.get(ENV_Q12_SCRATCH_STORE, "cs128") if override is None else override
    norm = str(raw).strip().lower()
    if norm == "":
        norm = "cs128"
    if norm not in VALID_SCRATCH_STORES:
        raise ValueError(
            f"q12_policy: invalid {ENV_Q12_SCRATCH_STORE}={raw!r}; "
            f"expected one of {tuple(VALID_SCRATCH_STORES)}"
        )
    return norm, VALID_SCRATCH_STORES[norm]


def configured_q12_min_bytes(override: int | None = None) -> int:
    """Minimum allocation size routed to VMM COMP_GENERIC=1 (default: 2 MiB VMM granularity)."""
    if override is not None:
        return max(Q12_B300_VMM_GRAN_BYTES, int(override))
    raw = os.environ.get(ENV_Q12_MIN_BYTES)
    if raw is None or raw.strip() == "":
        return Q12_B300_VMM_GRAN_BYTES
    try:
        val = int(raw.strip())
    except ValueError:
        return Q12_B300_VMM_GRAN_BYTES
    return max(Q12_B300_VMM_GRAN_BYTES, val)


def configured_q12_l2_persist_mb(
    *,
    q12_compress_active: bool,
    compute_capability: tuple[int, int] | None = None,
    override_mb: int | None = None,
) -> int:
    """Resolve persisting L2 budget in MiB for Q11+Q12 co-resident execution on sm_103a.

    When Q12 compressed MoE scratch arenas are active on B300 (`126.5 MiB` L2), caps the
    default persisting L2 limit at `48 MiB` (instead of standalone Q5's `64 MiB`) to prevent
    the 50%-L2 write-partition cliff during heavy prefill MoE scratch writes (`+8.82%` at
    64 MiB vs `-0.89%` win at 48 MiB). Explicit `VLLM_MOET_B300_Q12_L2_PERSIST_MB` or
    `VLLM_MOET_K3_L2_PERSIST_MB=0` always takes precedence.
    """
    if override_mb is not None:
        return max(0, int(override_mb))
    raw_q12 = os.environ.get(ENV_Q12_L2_PERSIST_MB)
    if raw_q12 is not None and raw_q12.strip() != "":
        try:
            return max(0, int(raw_q12.strip()))
        except ValueError:
            return 0
    if k3l2 is not None:
        base_mb = k3l2.configured_persist_mb(compute_capability=compute_capability)
    else:
        raw_base = os.environ.get("VLLM_MOET_K3_L2_PERSIST_MB")
        if raw_base is not None and raw_base.strip() != "":
            try:
                base_mb = max(0, int(raw_base.strip()))
            except ValueError:
                base_mb = 0
        else:
            base_mb = B300_STANDALONE_PERSIST_MB if compute_capability == B300_COMPUTE_CAPABILITY else 0
    if base_mb <= 0:
        return 0
    if q12_compress_active and compute_capability == B300_COMPUTE_CAPABILITY:
        return min(base_mb, Q12_B300_SAFE_L2_PERSIST_MB)
    return base_mb


def is_b300_compression_capable(caps: B300CompressionCaps | None) -> tuple[bool, str]:
    """Fail-closed capability check: requires live sm_103a + VMM + generic compression."""
    if caps is None:
        return False, "compression capabilities unavailable (fail-closed)"
    if not caps.cuda_available:
        return False, "CUDA driver unavailable (fail-closed)"
    if (caps.cc_major, caps.cc_minor) != B300_COMPUTE_CAPABILITY:
        return False, f"non-B300 compute capability sm_{caps.cc_major}{caps.cc_minor} (fail-closed)"
    if not caps.vmm_supported:
        return False, "CUDA VMM unsupported on device (fail-closed)"
    if not caps.generic_comp_supported:
        return False, "CU_MEM_ALLOCATION_COMP_GENERIC unsupported on device (fail-closed)"
    return True, "sm_103a B300 VMM COMP_GENERIC=1 capable"


def decide_q12_arena(
    role: str,
    nbytes: int,
    *,
    row_bytes: int | None = None,
    pad_fraction: float | None = None,
    caps: B300CompressionCaps | None = None,
    enabled_override: bool | None = None,
    store_override: str | None = None,
    min_bytes_override: int | None = None,
) -> Q12ArenaDecision:
    """Decide whether to route a tensor arena into B300 VMM COMP_GENERIC=1 (fail-closed).

    Enforces:
      1. Opt-in switch (`VLLM_MOET_B300_VMM_COMPRESS=1`; default OFF).
      2. Strict B300 `sm_103a` hardware capability check (fail-closed on non-B300).
      3. Tensor role eligibility (`ue8m0_scales`, `moe_routed_scratch`, `topk_indices`).
      4. `>= 2 MiB` allocation granularity floor.
      5. For `moe_routed_scratch`: B300 L2-ROP `>= 128 B` contiguous warp-store span
         (`row_bytes >= 128` and `row_bytes % 128 == 0`, plus `row_bytes % 512 == 0` for
         `cs128`/`wb128` or `row_bytes % 1024 == 0` for `cs256`/`wb256`) and `pad_fraction >= 0.25`.
    """
    norm_role = str(role).strip().lower()
    store_name, store_id = configured_q12_scratch_store(store_override)
    min_bytes = configured_q12_min_bytes(min_bytes_override)
    enabled = is_vmm_compress_enabled() if enabled_override is None else bool(enabled_override)

    def _reject(reason: str) -> Q12ArenaDecision:
        return Q12ArenaDecision(
            role=norm_role,
            nbytes=int(nbytes),
            row_bytes=int(row_bytes) if row_bytes is not None else None,
            use_vmm_compress=False,
            store_policy=store_name,
            store_policy_id=store_id,
            read_policy="ef256",
            read_policy_id=Q12_READ_EF_256,
            htod_native_compress=False,
            reason=reason,
        )

    if not enabled:
        return _reject(f"disabled by default ({ENV_VMM_COMPRESS}!=1)")

    ok_hw, hw_reason = is_b300_compression_capable(caps)
    if not ok_hw:
        return _reject(hw_reason)

    if norm_role in BYPASS_ROLES:
        return _reject(f"role={norm_role!r} bypasses compression (incompressible or L2-persisted)")

    if norm_role not in COMPRESSIBLE_ROLES:
        return _reject(f"role={norm_role!r} not in verified compressible roles {sorted(COMPRESSIBLE_ROLES)}")

    if int(nbytes) < min_bytes:
        return _reject(f"nbytes={int(nbytes)} < min_bytes={min_bytes} (2 MiB VMM granularity guard)")

    if norm_role == "moe_routed_scratch":
        if row_bytes is None or int(row_bytes) < Q12_B300_L2_LINE_BYTES:
            return _reject(
                f"row_bytes={row_bytes} violates B300 L2-ROP >= {Q12_B300_L2_LINE_BYTES} B "
                "contiguous warp-store law (partial-line < 128 B stores collapse to 1.000x)"
            )
        if int(row_bytes) % Q12_B300_L2_LINE_BYTES != 0:
            return _reject(
                f"row_bytes={int(row_bytes)} not divisible by {Q12_B300_L2_LINE_BYTES} B cacheline"
            )
        req_align = 1024 if store_id in (Q12_STORE_CS_256, Q12_STORE_WB_256) else 512
        if int(row_bytes) % req_align != 0:
            return _reject(
                f"row_bytes={int(row_bytes)} not divisible by {req_align} B warp-slab for {store_name}"
            )
        if pad_fraction is not None and float(pad_fraction) < 0.25:
            return _reject(f"pad_fraction={float(pad_fraction):.2f} < 0.25 (insufficient zero padding)")

    assert caps is not None
    return Q12ArenaDecision(
        role=norm_role,
        nbytes=int(nbytes),
        row_bytes=int(row_bytes) if row_bytes is not None else None,
        use_vmm_compress=True,
        store_policy=store_name,
        store_policy_id=store_id,
        read_policy="ef256",
        read_policy_id=Q12_READ_EF_256,
        htod_native_compress=bool(caps.htod_compresses_natively),
        reason=(
            f"sm_103a Q12 ON for {norm_role}: {int(nbytes) / float(1 << 20):.1f} MiB, "
            f"store={store_name} (>=128B), read=LDG.E.EF.EFL2.256, "
            f"htod_native={bool(caps.htod_compresses_natively)}"
        ),
    )


def select_k3_b300_layer_plan(
    layer_idx: int,
    layer_kind: str,
    k_dim: int,
    *,
    scale_bytes: int = 112 << 20,
    scratch_bytes: int = 224 << 20,
    scratch_row_bytes: int = Q12_K31_BF16_ROW_BYTES,
    scratch_pad_fraction: float = 0.75,
    caps: B300CompressionCaps | None = None,
    compress_enabled_override: bool | None = None,
    q11_regime: str | None = None,
    l2_persist_mb_override: int | None = None,
    host_2m_mode_override: str | None = None,
) -> K3B300LayerPlan:
    """Build a unified Q11 + Q12 + l2_persist_k3 + HOST_2M_PTE plan for one Kimi K3.1 layer."""
    kind = str(layer_kind).strip().lower()
    if kind not in ("kda", "mla"):
        raise ValueError(f"q12_policy: layer_kind must be 'kda' or 'mla', got {layer_kind!r}")

    cc = (caps.cc_major, caps.cc_minor) if (caps is not None and caps.cuda_available) else B300_COMPUTE_CAPABILITY
    consumer_kind = "b1" if kind == "kda" else "b2"
    if select_q11_warpspec_config is None or k3l2 is None:
        raise RuntimeError("select_k3_b300_layer_plan requires PyTorch + warpspec_tcgen05_kda")
    q11_cfg = select_q11_warpspec_config(
        k=k_dim,
        consumer_kind=consumer_kind,
        regime=q11_regime,
        compute_capability=cc,
    )
    scales_dec = decide_q12_arena(
        "ue8m0_scales",
        scale_bytes,
        caps=caps,
        enabled_override=compress_enabled_override,
    )
    scratch_dec = decide_q12_arena(
        "moe_routed_scratch",
        scratch_bytes,
        row_bytes=scratch_row_bytes,
        pad_fraction=scratch_pad_fraction,
        caps=caps,
        enabled_override=compress_enabled_override,
    )
    q12_active = scales_dec.use_vmm_compress or scratch_dec.use_vmm_compress
    persist_mb = configured_q12_l2_persist_mb(
        q12_compress_active=q12_active,
        compute_capability=cc,
        override_mb=l2_persist_mb_override,
    )
    host_2m = get_host_2m_mode() if host_2m_mode_override is None else str(host_2m_mode_override).strip().lower()
    use_pf2 = k3l2.allow_cctl_pf2(compute_capability=cc, requested=False, raise_on_sm103a=True)

    reason = (
        f"L{layer_idx:02d}({kind.upper()}, K={k_dim}): Q11={q11_cfg.split}/{q11_cfg.regime.upper()}, "
        f"Q12_scales={'COMP' if scales_dec.use_vmm_compress else 'OFF'}, "
        f"Q12_scratch={'COMP/' + scratch_dec.store_policy if scratch_dec.use_vmm_compress else 'OFF'}, "
        f"L2_persist={persist_mb}MiB, {ENV_HOST_2M_PTE}={host_2m}, PF2=OFF"
    )
    return K3B300LayerPlan(
        layer_idx=int(layer_idx),
        layer_kind=kind,
        k_dim=int(k_dim),
        q11=q11_cfg,
        scales_arena=scales_dec,
        scratch_arena=scratch_dec,
        l2_persist_mb=persist_mb,
        host_2m_pte_mode=host_2m,
        use_cctl_pf2=use_pf2,
        reason=reason,
    )


def build_k31_model_dispatch_plan(
    *,
    num_layers: int = Q12_K31_TOTAL_LAYERS,
    kda_layers: int = Q12_K31_KDA_LAYERS,
    mla_layers: int = Q12_K31_MLA_LAYERS,
    scale_bytes_per_layer: int = 112 << 20,
    scratch_bytes_per_layer: int = 224 << 20,
    scratch_pad_fraction: float = 0.75,
    caps: B300CompressionCaps | None = None,
    compress_enabled_override: bool | None = None,
) -> list[K3B300LayerPlan]:
    """Generate the full Kimi K3.1 hybrid dispatch table (default: 69 KDA + 24 MLA = 93 layers)."""
    if kda_layers + mla_layers != num_layers:
        raise ValueError(
            f"q12_policy: kda_layers ({kda_layers}) + mla_layers ({mla_layers}) != num_layers ({num_layers})"
        )
    plans: list[K3B300LayerPlan] = []
    mla_emitted = 0
    kda_emitted = 0
    for idx in range(num_layers):
        # 3:1 KDA:MLA hybrid cadence matching Kimi K3.1 (69 KDA + 24 MLA)
        want_mla = (mla_emitted < mla_layers) and (
            (kda_emitted >= kda_layers) or (((idx + 1) % 4 == 0) and mla_emitted < mla_layers)
        )
        if want_mla:
            kind = "mla"
            k_dim = 3584 if (mla_emitted % 3 != 1) else 7168
            mla_emitted += 1
        else:
            kind = "kda"
            k_dim = 7168 if (kda_emitted % 3 == 0) else 3584
            kda_emitted += 1
        plans.append(
            select_k3_b300_layer_plan(
                idx,
                kind,
                k_dim,
                scale_bytes=scale_bytes_per_layer,
                scratch_bytes=scratch_bytes_per_layer,
                scratch_pad_fraction=scratch_pad_fraction,
                caps=caps,
                compress_enabled_override=compress_enabled_override,
            )
        )
    return plans
