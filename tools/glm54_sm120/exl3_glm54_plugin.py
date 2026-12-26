#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hybrid MXFP8 + EXL3 quantization plugin (`@register_quantization_config("exl3")`)
for `GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM` on SM120.

Key GLM-5.4 architectural properties handled cleanly:
  1. **Zero-duplication loop weight sharing**:
     Cycle-0 (`slots 26..53`) and Cycle-1 (`slots 54..81`) map to the same
     physical checkpoint layers (`L26..53`). `Exl3LoopTier.add_layer(phys_layer)`
     is idempotent and returns the single shared `Exl3LayerStore` backed by
     `Exl3Arena` (128 MiB exact power-of-2 slabs), guaranteeing 0 duplicated
     routed-expert bytes across loop cycles.
  2. **Pure-integer per-expert mixed K in {3, 4, 5, 6}**:
     Explicitly rejects fractional EXL3 widths (such as `2.5` or `3.5`) with an
     actionable `ValueError`, because SM120 MUL1 EXL3 cubins require integer
     trellis tile widths (`shape[2] == 16 * K`, `K in {3, 4, 5, 6}`).
  3. **Silicon-proven Dual L2 Policy metadata**:
     On 28-layer GLM-5.4 routed MoE (`~1,008 MiB >> 128 MiB` GB202 L2), live
     RTX PRO 6000 measurements (`Exp 3A-3C`) proved `C0=l2ef / C1=l2ef` beats
     `C0=l2norm / C1=l2ef` by `-28.6 us` across the loop and protects a 48 MiB
     KV Bank A by `2.18x-3.32x`. Accordingly, `slot_l2_policy()` tags ALL
     routed MoE regions (prelude `0..25`, Cycle-0 `26..53`, Cycle-1 `54..81`,
     coda `82..105`, and MTP) `"evict_first"`. `compact_weight_l2_policy()`
     returns `"retain"` (`l2norm`) ONLY for Cycle-0 compact looped weights
     `<= 128 MiB` (e.g. shared experts / compact dense projections, `+14.37%`
     silicon reuse win).
  4. **WIDE_MAX_ROWS envelope validation**:
     Fails closed whenever `max_num_seqs * (1 + spec_k) * 2 > wide_max_rows`
     across MTP3 (`K=3`) and DFlash2 (`K=5/7`) configurations.
"""
from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - pure-Python CLI / recipe generation
    torch = None  # type: ignore[assignment]

try:
    from tools.glm53_sm120.exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore
except ImportError:  # pragma: no cover - container /opt/exl3 path layout
    try:
        from exl3_ckpt import Exl3Arena, Exl3Checkpoint, Exl3LayerStore  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover
        Exl3Arena = None  # type: ignore[assignment]
        Exl3Checkpoint = None  # type: ignore[assignment]
        Exl3LayerStore = None  # type: ignore[assignment]

from tools.glm54_sm120.reentrant_pp2 import (
    GLM54_CODA_LAYERS,
    GLM54_EFFECTIVE_LAYERS,
    GLM54_LOOP_CYCLES,
    GLM54_LOOP_LAYERS,
    GLM54_PHYSICAL_LAYERS,
    GLM54_PRELUDE_LAYERS,
    effective_to_physical,
)

ALLOWED_INTEGER_K: frozenset[int] = frozenset({3, 4, 5, 6})
DEFAULT_SLAB_MB = 128
DEFAULT_WIDE_MAX_ROWS = 256
_LAYER_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def validate_integer_k(k: Any, *, context: str = "") -> int:
    """Validate that an EXL3 bit-width is a pure integer in {3, 4, 5, 6}.

    Rejects fractional widths (e.g. 2.5, 3.5) fail-closed with a clear error.
    """
    where = f" ({context})" if context else ""
    if isinstance(k, bool):
        raise ValueError(f"EXL3 bit-width K cannot be bool{where}")
    if isinstance(k, float):
        if not math.isfinite(k) or not k.is_integer():
            raise ValueError(
                f"Fractional EXL3 bit-width K={k!r} is unsupported on SM120{where}. "
                f"SM120 MUL1 EXL3 cubins require pure-integer K in {sorted(ALLOWED_INTEGER_K)}; "
                "use per-expert mixed integer K (e.g. K3/K4 or K4/K5) via "
                "tools/glm54_sm120/quantize_glm54_exl3.py instead of fractional 2.5/3.5 tiles."
            )
        k = int(k)
    if not isinstance(k, int):
        raise ValueError(
            f"EXL3 bit-width K must be an integer in {sorted(ALLOWED_INTEGER_K)}, got {k!r}{where}"
        )
    if k not in ALLOWED_INTEGER_K:
        raise ValueError(
            f"Unsupported EXL3 bit-width K={k}{where}; supported pure-integer widths are "
            f"{sorted(ALLOWED_INTEGER_K)}"
        )
    return k


def validate_trellis_shape_k(shape: tuple[int, ...], *, context: str = "") -> int:
    """Infer and strictly validate pure-integer K from a trellis tensor shape."""
    where = f" ({context})" if context else ""
    if len(shape) != 3 or shape[2] <= 0 or shape[2] % 16 != 0:
        raise ValueError(
            f"Invalid EXL3 trellis shape {shape!r}{where}: last dim must be a positive "
            f"multiple of 16 (16 * K with integer K in {sorted(ALLOWED_INTEGER_K)}); "
            "fractional 2.5/3.5 trellis tiles are rejected."
        )
    return validate_integer_k(shape[2] // 16, context=context)


def validate_wide_max_rows(
    *,
    max_num_seqs: int,
    spec_k: int,
    wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
    spec_method: str = "dflash2",
) -> int:
    """Fail-closed EXL3 CUDA-graph WIDE row envelope check:
    `max_num_seqs * (1 + spec_k) * 2 <= wide_max_rows`."""
    if max_num_seqs <= 0:
        raise ValueError(f"max_num_seqs must be > 0, got {max_num_seqs}")
    if spec_k < 0:
        raise ValueError(f"spec_k must be >= 0, got {spec_k}")
    if wide_max_rows <= 0:
        raise ValueError(f"wide_max_rows must be > 0, got {wide_max_rows}")
    needed = max_num_seqs * (1 + spec_k) * 2
    if needed > wide_max_rows:
        max_safe = wide_max_rows // (2 * (1 + spec_k))
        raise ValueError(
            f"EXL3 WIDE_MAX_ROWS envelope exceeded for {spec_method} (K={spec_k}): "
            f"max_num_seqs={max_num_seqs} * (1 + {spec_k}) * 2 = {needed} > "
            f"WIDE_MAX_ROWS={wide_max_rows}. Set MAX_SEQS <= {max_safe}, lower K, "
            f"or raise WIDE_MAX_ROWS."
        )
    return needed


SM120_L2_CAPACITY_MIB = 128.0
_VALID_L2_PHASES: frozenset[str] = frozenset(
    {"prelude", "cycle0", "cycle1", "coda", "mtp"}
)


@dataclasses.dataclass(frozen=True)
class SlotL2Policy:
    effective_slot: int
    physical_layer: int
    region: str  # "prelude" | "cycle0" | "cycle1" | "coda" | "mtp"
    l2_hint: str  # "evict_first" (all routed MoE regions) | "retain" (compact <= 128 MiB Cycle-0 only)


def compact_weight_l2_policy(
    phase: str,
    working_set_mib: float,
    *,
    l2_capacity_mib: float = SM120_L2_CAPACITY_MIB,
) -> str:
    """Silicon-proven L2 policy for compact looped weights on SM120 (`128 MiB` L2).

    Returns `"retain"` (`l2norm`) ONLY for Cycle-0 compact weights with
    `0 < working_set_mib <= l2_capacity_mib` (e.g. shared experts or compact
    dense projections fitting in L2, `+14.37%` measured silicon win).

    Returns `"evict_first"` (`l2ef`) for all non-Cycle-0 phases (`prelude`,
    `cycle1`, `coda`, `mtp`) and whenever `working_set_mib > l2_capacity_mib`
    (such as 28-layer GLM-5.4 routed MoE at `~1,008 MiB >> 128 MiB` L2, where
    live RTX PRO 6000 `Exp 3A-3C` measurements proved `C0=l2ef / C1=l2ef` wins
    by `-28.6 us` and protects 48 MiB KV Bank A by `2.18x-3.32x`).
    """
    p = str(phase).strip().lower()
    if p not in _VALID_L2_PHASES:
        raise ValueError(
            f"Unknown L2 policy phase {phase!r}; expected one of {sorted(_VALID_L2_PHASES)}"
        )
    ws = float(working_set_mib)
    cap = float(l2_capacity_mib)
    if not math.isfinite(ws) or ws < 0.0:
        raise ValueError(
            f"working_set_mib must be finite and >= 0, got {working_set_mib!r}"
        )
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(
            f"l2_capacity_mib must be finite and > 0, got {l2_capacity_mib!r}"
        )
    if p == "cycle0" and 0.0 < ws <= cap:
        return "retain"
    return "evict_first"


def slot_l2_policy(
    effective_slot: int,
    *,
    prelude: int = GLM54_PRELUDE_LAYERS,
    loop: int = GLM54_LOOP_LAYERS,
    cycles: int = GLM54_LOOP_CYCLES,
    coda: int = GLM54_CODA_LAYERS,
    is_mtp: bool = False,
) -> SlotL2Policy:
    """Silicon-proven Dual L2 Policy metadata for GLM-5.4 routed MoE on SM120.

    Live RTX PRO 6000 (`Exp 3A-3C`) benchmarks on 28-layer GLM-5.4 routed MoE
    (`1,008 MiB >> 128 MiB` L2) proved that `C0=l2ef / C1=l2ef` beats
    `C0=l2norm / C1=l2ef` by `-28.6 us` and protects 48 MiB KV Bank A by
    `2.18x-3.32x`. Every routed MoE slot (prelude `0..25`, Cycle-0 `26..53`,
    Cycle-1 `54..81`, coda `82..105`, and MTP) therefore uses `"evict_first"`.
    For compact looped weights (`<= 128 MiB`), call `compact_weight_l2_policy()`.
    """
    if is_mtp:
        return SlotL2Policy(
            effective_slot=effective_slot,
            physical_layer=GLM54_PHYSICAL_LAYERS,
            region="mtp",
            l2_hint="evict_first",
        )
    phys = effective_to_physical(
        effective_slot, prelude=prelude, loop=loop, cycles=cycles, coda=coda
    )
    if effective_slot < prelude:
        return SlotL2Policy(effective_slot, phys, "prelude", "evict_first")
    if effective_slot < prelude + loop:
        return SlotL2Policy(effective_slot, phys, "cycle0", "evict_first")
    if effective_slot < prelude + cycles * loop:
        return SlotL2Policy(effective_slot, phys, "cycle1", "evict_first")
    return SlotL2Policy(effective_slot, phys, "coda", "evict_first")


def resolve_physical_layer_from_prefix(prefix: str) -> tuple[int, int, bool]:
    """Return `(effective_slot, physical_layer, is_mtp)` from a vLLM module prefix.

    Effective slot 78 is Cycle-1 of physical layer 50 (`78 - 28 = 50`), NOT MTP.
    Only prefixes tagged with `.mtp_block.` / `.mtp.` / `mtp.` or slots >=
    `GLM54_EFFECTIVE_LAYERS` (106) resolve to MTP (`physical_layer = 78`).
    """
    is_mtp = ".mtp_block." in prefix or ".mtp." in prefix or prefix.startswith("mtp.")
    m = _LAYER_PREFIX_RE.search(prefix)
    if m is None:
        raise ValueError(f"Cannot resolve layer index from prefix {prefix!r}")
    slot = int(m.group(1))
    if is_mtp or slot >= GLM54_EFFECTIVE_LAYERS:
        return slot, GLM54_PHYSICAL_LAYERS, True
    return slot, effective_to_physical(slot), False


def _resolve_cubin_dir(cubin_dir: str | os.PathLike[str] | None = None) -> Path | None:
    raw = (
        str(cubin_dir)
        if cubin_dir is not None
        else (
            os.environ.get("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR", "").strip()
            or os.environ.get("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR", "").strip()
        )
    )
    return Path(raw) if raw else None


def validate_cubin_manifest(
    cubin_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any] | None:
    """Validate `manifest.json` (and optional `SHA256SUMS`) SHA-256 digests fail-closed.

    Returns the parsed manifest dict when `<cubin_dir>/manifest.json` exists and every
    listed `.cubin` matches its recorded SHA-256 digest; returns `None` when `cubin_dir`
    is unset or has no `manifest.json` (legacy GLM-5.3 directory layout).
    """
    cdir = _resolve_cubin_dir(cubin_dir)
    if cdir is None:
        return None
    manifest_p = cdir / "manifest.json"
    if not manifest_p.is_file():
        return None

    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"EXL3 cubin manifest is corrupt JSON at {manifest_p}: {exc}"
        ) from exc

    canons = manifest.get("canons") if isinstance(manifest, dict) else None
    if not isinstance(canons, list) or not canons:
        raise RuntimeError(
            f"EXL3 cubin manifest {manifest_p} missing non-empty 'canons' list"
        )

    sha_sums_map: dict[str, str] | None = None
    sha_p = cdir / "SHA256SUMS"
    if sha_p.is_file():
        sha_sums_map = {}
        for ln in sha_p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            parts = s.split()
            if len(parts) != 2:
                raise RuntimeError(f"Malformed SHA256SUMS line in {sha_p}: {ln!r}")
            sha_sums_map[parts[1]] = parts[0].lower()

    required_keys = {
        "cubin",
        "entry",
        "block_threads",
        "k",
        "n",
        "bits",
        "mode",
        "l2_policy",
        "sha256",
    }
    for c in canons:
        if not isinstance(c, dict):
            raise RuntimeError(f"Invalid canon entry in {manifest_p}: {c!r}")
        missing = required_keys - set(c.keys())
        if missing:
            raise RuntimeError(
                f"EXL3 manifest entry {c.get('entry')!r} in {manifest_p} missing keys: "
                f"{sorted(missing)}"
            )
        cubin_name = str(c["cubin"])
        cubin_p = cdir / cubin_name
        if not cubin_p.is_file():
            raise RuntimeError(
                f"EXL3 manifest {manifest_p} references missing cubin: {cubin_p}"
            )
        expected = str(c["sha256"]).strip().lower()
        actual = hashlib.sha256(cubin_p.read_bytes()).hexdigest().lower()
        if actual != expected:
            raise RuntimeError(
                f"EXL3 cubin SHA-256 mismatch for {cubin_p}: "
                f"manifest={expected}, actual={actual}"
            )
        if sha_sums_map is not None:
            sum_expected = sha_sums_map.get(cubin_name)
            if sum_expected != actual:
                raise RuntimeError(
                    f"EXL3 SHA256SUMS mismatch for {cubin_p}: "
                    f"SHA256SUMS={sum_expected!r}, actual={actual}"
                )
    return manifest


def _import_exl3_tier_symbols() -> tuple[Any, Any, Any]:
    """Import `(Exl3Tier, load_ext, _get_x4c_fast_lib)` from `exl3_tier`."""
    try:
        from tools.glm53_sm120.exl3_tier import Exl3Tier, _get_x4c_fast_lib, load_ext

        return Exl3Tier, load_ext, _get_x4c_fast_lib
    except ImportError:
        from exl3_tier import Exl3Tier, _get_x4c_fast_lib, load_ext  # type: ignore[import-not-found]

        return Exl3Tier, load_ext, _get_x4c_fast_lib


class Exl3LoopTier:
    """Loop-aware EXL3 routed-expert tier sharing ONE `Exl3LayerStore` per
    physical layer inside a single `Exl3Arena` (128 MiB power-of-2 slabs)."""

    def __init__(
        self,
        ckpt: Any,
        *,
        device: str = "cuda:0",
        tp: int = 4,
        rank: int = 0,
        topk: int = 8,
        slab_mb: int = DEFAULT_SLAB_MB,
        wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
        prefill: str | None = None,
        verify_mul1: bool = True,
        exec_tier: Any = None,
    ) -> None:
        if slab_mb < 0 or (slab_mb > 0 and (slab_mb & (slab_mb - 1)) != 0):
            raise ValueError(f"slab_mb must be 0 or a positive power of 2, got {slab_mb}")
        self.ckpt = (
            ckpt
            if not isinstance(ckpt, (str, os.PathLike))
            else Exl3Checkpoint(str(ckpt))
        )
        if torch is None:
            raise RuntimeError("Exl3LoopTier requires PyTorch")
        self.device = torch.device(device)
        self.tp = int(tp)
        self.rank = int(rank)
        self.topk = int(topk)
        self.wide_max_rows = int(wide_max_rows)
        self.prefill = prefill or os.environ.get("VLLM_TQ_EXL3_PREFILL", "x4c")
        self.verify_mul1 = bool(verify_mul1)
        self.arena = (
            Exl3Arena(self.device, slab_bytes=slab_mb * 1024 * 1024)
            if (slab_mb > 0 and Exl3Arena is not None)
            else None
        )
        self.stores: dict[int, Any] = {}
        self.slot_to_phys: dict[int, int] = {}
        self.slot_policies: dict[int, SlotL2Policy] = {}
        self._exec_tier: Any = exec_tier
        self._manifest: dict[str, Any] | None = validate_cubin_manifest()

    def has_layer(self, phys_layer: int) -> bool:
        """Return True if `phys_layer` is present in the EXL3 checkpoint."""
        return int(phys_layer) in self.ckpt.layers()

    def should_route_exl3(self, prefix: str) -> bool:
        """Return True if `prefix` should route to EXL3 routed experts.

        Skips EXL3 routing on MTP `L78` whenever `phys not in self.ckpt.layers()`
        so `draft_mode == "mxfp8"` keeps L78 in MXFP8 seamlessly.
        """
        if "mlp.experts" not in prefix:
            return False
        slot, phys, is_mtp = resolve_physical_layer_from_prefix(prefix)
        if (is_mtp or phys == GLM54_PHYSICAL_LAYERS) and not self.has_layer(phys):
            return False
        return True

    def add_layer(self, phys_layer: int) -> Any:
        """Idempotently load physical layer `phys_layer` into the shared `Exl3Arena`."""
        phys = int(phys_layer)
        if phys in self.stores:
            return self.stores[phys]
        meta = self.ckpt.layer_meta(phys)
        for e_idx, eb in enumerate(meta["expert_bits"]):
            validate_integer_k(eb, context=f"layer {phys} expert {e_idx}")
        store = Exl3LayerStore(
            self.ckpt,
            phys,
            self.device,
            tp=self.tp,
            rank=self.rank,
            arena=self.arena,
            verify_mul1=self.verify_mul1,
        )
        self.stores[phys] = store
        if self._exec_tier is not None:
            self._register_store_on_exec_tier(self._exec_tier, phys, store)
        return store

    def bind_slot(self, effective_slot: int, *, is_mtp: bool = False) -> tuple[Any, SlotL2Policy]:
        """Bind an effective execution slot (e.g. Cycle-0 26 or Cycle-1 54) to
        its shared physical `Exl3LayerStore` and record its Dual L2 Policy."""
        pol = slot_l2_policy(effective_slot, is_mtp=is_mtp)
        store = self.add_layer(pol.physical_layer)
        self.slot_to_phys[effective_slot] = pol.physical_layer
        self.slot_policies[effective_slot] = pol
        return store, pol

    def attach_exec_tier(self, exec_tier: Any) -> Any:
        """Attach a pre-initialized `Exl3Tier`-compatible execution backend."""
        self._exec_tier = exec_tier
        for phys, st in self.stores.items():
            self._register_store_on_exec_tier(exec_tier, phys, st)
        return exec_tier

    def _register_store_on_exec_tier(self, exec_tier: Any, phys: int, st: Any) -> None:
        """Share an already-loaded `Exl3LayerStore` with `exec_tier` (0 extra bytes)."""
        stores = getattr(exec_tier, "stores", None)
        if not isinstance(stores, dict) or phys in stores:
            return
        ext = getattr(exec_tier, "ext", None)
        bits_set = getattr(st, "bits_set", (st.bits,))
        is_mixed = bool(getattr(st, "is_mixed", False))
        dev_idx = self.device.index or 0

        fast_lib = None
        if ext is not None or self._manifest is not None or _resolve_cubin_dir() is not None:
            try:
                _, _, get_fast_lib = _import_exl3_tier_symbols()
                fast_lib = get_fast_lib()
            except Exception:  # noqa: BLE001
                fast_lib = None

        has_fast_av = fast_lib is not None and hasattr(fast_lib, "exl3_wide_available_c")
        has_ext_av = ext is not None and hasattr(ext, "exl3_wave_wide_available")
        has_manifest = self._manifest is not None or (
            (_resolve_cubin_dir() is not None)
            and (_resolve_cubin_dir() / "manifest.json").is_file()  # type: ignore[operator]
        )

        all_fast_ok = False
        all_ext_ok = False
        if has_fast_av or has_ext_av:
            all_fast_ok = True
            all_ext_ok = True
            for b in bits_set:
                f_ok = (
                    bool(fast_lib.exl3_wide_available_c(int(dev_idx), int(b), int(st.H), int(st.I)))
                    if has_fast_av
                    else False
                )
                e_ok = (
                    bool(ext.exl3_wave_wide_available(b, st.H, st.I, True))
                    if (has_ext_av and (not f_ok or not has_manifest))
                    else False
                )
                if not f_ok:
                    all_fast_ok = False
                if not e_ok:
                    all_ext_ok = False
                if not (f_ok or e_ok):
                    raise RuntimeError(
                        f"EXL3 physical layer {phys}: missing guarded SM120 wide canon pair "
                        f"for K={b} H={st.H} I={st.I} in "
                        f"VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR="
                        f"{os.environ.get('VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR', '')!r}"
                    )

        use_fast_wide = (
            (is_mixed and (ext is not None or fast_lib is not None))
            or (
                fast_lib is not None
                and hasattr(fast_lib, "exl3_wide_layer_mixed_c")
                and all_fast_ok
                and (has_manifest or not all_ext_ok)
            )
        )
        if use_fast_wide:
            if fast_lib is None or not hasattr(fast_lib, "exl3_wide_layer_mixed_c"):
                raise RuntimeError(
                    f"EXL3 physical layer {phys}: K={bits_set} requires "
                    "VLLM_TQ_EXL3_X4C_FAST_SO built with exl3_wide_layer_mixed_c + "
                    "exl3_x4c_layer_mixed_fast_c"
                )
            if hasattr(fast_lib, "exl3_wide_mixed_init_c") and (
                self.device.type == "cuda" or not isinstance(fast_lib, ctypes.CDLL)
            ):
                for b in bits_set:
                    rc = fast_lib.exl3_wide_mixed_init_c(int(dev_idx), int(b), int(st.H), int(st.I))
                    if rc != 0:
                        raise RuntimeError(
                            f"EXL3 physical layer {phys}: exl3_wide_mixed_init_c"
                            f"(dev={dev_idx}, K={b}, H={st.H}, I={st.I}) failed rc={rc}"
                        )
        if getattr(exec_tier, "layers", None):
            if (st.H, st.I, st.E) != (exec_tier.H, exec_tier.I, exec_tier.E):
                raise ValueError(
                    f"EXL3 geometry mismatch at layer {phys}: "
                    f"{(st.H, st.I, st.E)} != {(exec_tier.H, exec_tier.I, exec_tier.E)}"
                )
        else:
            exec_tier.H, exec_tier.I, exec_tier.E = st.H, st.I, st.E
        exec_tier.layers.append(phys)
        exec_tier.stores[phys] = st
        exec_tier.reach[phys] = len(st.owned)
        exec_tier.own[phys] = (
            None if len(st.owned) == st.E else st.owned_mask().to(torch.float32)
        )
        if hasattr(exec_tier, "_use_fast_wide") and isinstance(exec_tier._use_fast_wide, dict):
            exec_tier._use_fast_wide[phys] = use_fast_wide
        exec_tier._work_dirty = True

    def ensure_exec_tier(self, *, topk: int | None = None) -> Any:
        """Lazily initialize the backing `Exl3Tier` sharing our `Exl3Arena` and stores."""
        self._manifest = validate_cubin_manifest()
        if self._exec_tier is not None:
            for phys, st in self.stores.items():
                self._register_store_on_exec_tier(self._exec_tier, phys, st)
            return self._exec_tier

        try:
            Exl3TierCls, load_ext, _ = _import_exl3_tier_symbols()
            ext = load_ext()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Exl3LoopTier.forward_topk requires the compiled exllamav3_ext native "
                "extension (flying-dutchman /opt/exl3ext or VLLM_MOE_W2_EXL3_REPO) "
                f"and SM120 cubins in VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR: {exc}"
            ) from exc

        eff_topk = int(topk or self.topk)
        tier = Exl3TierCls(
            self.ckpt,
            layers=(),
            device=str(self.device),
            tp=self.tp,
            rank=self.rank,
            topk=eff_topk,
            max_rows=self.wide_max_rows,
            prefill=self.prefill,
            ext=ext,
            verify_mul1=self.verify_mul1,
        )
        tier.arena = self.arena
        for phys, st in self.stores.items():
            self._register_store_on_exec_tier(tier, phys, st)
        if tier.layers and hasattr(tier, "_ensure_work"):
            tier._ensure_work()
        self._exec_tier = tier
        return tier

    def forward_topk(
        self,
        phys_layer: int,
        x: Any,
        topk_ids: Any,
        topk_weights: Any,
        mask: Any = None,
    ) -> Any:
        """Execute routed MoE GEMM for `phys_layer` via the shared `Exl3Tier`."""
        phys = int(phys_layer)
        if phys not in self.stores:
            raise RuntimeError(
                f"EXL3 physical layer {phys} is not loaded in Exl3LoopTier; "
                "call add_layer() / bind_slot() during process_weights_after_loading()."
            )
        exec_tier = self.ensure_exec_tier(topk=int(topk_ids.shape[-1]))
        out = exec_tier.forward_topk(phys, x, topk_ids, topk_weights, mask=mask)
        if hasattr(out, "dtype") and hasattr(x, "dtype") and out.dtype != x.dtype:
            return out.to(x.dtype)
        return out

    @property
    def num_physical_loaded(self) -> int:
        return len(self.stores)

    def total_weight_bytes(self) -> int:
        return sum(int(st.nbytes) for st in self.stores.values())


class Exl3Glm54QuantConfig:
    """Hybrid MXFP8 (dense/MLA/shared) + EXL3 (routed MoE) quantization config
    for GLM-5.4 (`GlmLoopForConditionalGeneration` / `GlmLoopForCausalLM`)."""

    def __init__(
        self,
        *,
        exl3_dir: str,
        default_bits: int = 4,
        allowed_bits: tuple[int, ...] = (3, 4, 5, 6),
        non_routed_quant: str = "modelopt_mxfp8",
        draft_mode: str = "auto",
        slab_mb: int = DEFAULT_SLAB_MB,
        wide_max_rows: int = DEFAULT_WIDE_MAX_ROWS,
        modules_to_not_convert: list[str] | None = None,
    ) -> None:
        self.exl3_dir = str(exl3_dir)
        self.default_bits = validate_integer_k(default_bits, context="default_bits")
        self.allowed_bits = tuple(
            validate_integer_k(b, context="allowed_bits") for b in allowed_bits
        )
        self.non_routed_quant = str(non_routed_quant)
        dm = str(draft_mode).strip().lower()
        if dm not in ("auto", "mxfp8", "exl3"):
            raise ValueError(
                f"Unsupported draft_mode={draft_mode!r}; expected 'auto', 'mxfp8', or 'exl3'"
            )
        self.draft_mode = dm
        self.slab_mb = int(slab_mb)
        self.wide_max_rows = int(wide_max_rows)
        self.modules_to_not_convert = list(modules_to_not_convert or [])
        self._ckpt_layers_cache: frozenset[int] | None = None
        self._ckpt_layers_checked: bool = False

    @classmethod
    def get_name(cls) -> str:
        return "exl3"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        if torch is None:
            return ["bfloat16", "float16"]
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 120

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return ["exl3_quant_config.json", "MIX.json"]

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any] | None,
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        """Allow `--quantization exl3` over MXFP8/FP8/EXL3 base checkpoints."""
        if user_quant == "exl3":
            qm = (
                hf_quant_cfg.get("quant_method")
                if isinstance(hf_quant_cfg, dict)
                else None
            )
            if qm in ("mxfp8", "fp8", "modelopt_mxfp8", "exl3", None):
                return "exl3"
        return None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Exl3Glm54QuantConfig":
        exl3_dir = (
            config.get("exl3_dir")
            or os.environ.get("VLLM_TQ_EXL3_MOE", "").strip()
            or "/exl3ckpt"
        )
        default_bits = config.get("default_bits", 4)
        raw_allowed = config.get("allowed_bits", [3, 4, 5, 6])
        excluded = config.get("modules_to_not_convert")
        if excluded is None:
            excluded = config.get("ignored_layers")
        return cls(
            exl3_dir=exl3_dir,
            default_bits=default_bits,
            allowed_bits=tuple(raw_allowed),
            non_routed_quant=config.get("non_routed_quant", "modelopt_mxfp8"),
            draft_mode=config.get(
                "draft_mode",
                os.environ.get("VLLM_MOET_EXL3_DRAFT_MODE", "auto"),
            ),
            slab_mb=int(
                config.get(
                    "slab_mb",
                    os.environ.get("VLLM_TQ_EXL3_SLAB_MB", str(DEFAULT_SLAB_MB)),
                )
            ),
            wide_max_rows=int(
                config.get(
                    "wide_max_rows",
                    os.environ.get(
                        "VLLM_MOET_EXL3_WIDE_MAX_ROWS", str(DEFAULT_WIDE_MAX_ROWS)
                    ),
                )
            ),
            modules_to_not_convert=excluded,
        )

    def available_exl3_layers(self) -> frozenset[int] | None:
        """Header-only index of physical layers present in `self.exl3_dir` (cached)."""
        if self._ckpt_layers_checked:
            return self._ckpt_layers_cache
        self._ckpt_layers_checked = True
        idx_path = os.path.join(self.exl3_dir, "model.safetensors.index.json")
        if Exl3Checkpoint is not None and self.exl3_dir and os.path.isfile(idx_path):
            ck = Exl3Checkpoint(self.exl3_dir)
            try:
                self._ckpt_layers_cache = frozenset(ck.layers())
            finally:
                ck.close()
        return self._ckpt_layers_cache

    def is_routed_moe_prefix(self, prefix: str) -> bool:
        return "mlp.experts" in prefix

    def is_excluded(self, prefix: str) -> bool:
        return any(
            ex == prefix or prefix.endswith(ex) or ex in prefix
            for ex in self.modules_to_not_convert
        )

    def route_module(
        self,
        prefix: str,
        *,
        ckpt_layers: set[int] | frozenset[int] | None = None,
    ) -> str:
        """Return which backend serves `prefix`: 'exl3_moe', 'bf16', or 'modelopt_mxfp8'.

        When `prefix` targets MTP `L78` (`phys == 78` / `is_mtp`) and either
        `draft_mode == "mxfp8"` or `78` is absent from the EXL3 checkpoint layers,
        EXL3 routing is skipped so L78 remains in MXFP8 seamlessly.
        """
        if self.is_routed_moe_prefix(prefix):
            try:
                _, phys, is_mtp = resolve_physical_layer_from_prefix(prefix)
            except ValueError:
                phys, is_mtp = -1, False
            if is_mtp or phys == GLM54_PHYSICAL_LAYERS:
                if self.draft_mode == "mxfp8":
                    return self.non_routed_quant
                if self.draft_mode == "auto":
                    avail = (
                        ckpt_layers
                        if ckpt_layers is not None
                        else self.available_exl3_layers()
                    )
                    if avail is not None and phys not in avail:
                        return self.non_routed_quant
            return "exl3_moe"
        if self.is_excluded(prefix) or "visual." in prefix or "loop_damp_gates" in prefix:
            return "bf16"
        return self.non_routed_quant


VllmExl3Glm54Config: Any = None
_BoundExl3MoE: Any = None


def _ensure_vllm_classes() -> bool:
    """Define module-top-level pickleable vLLM plugin classes once vLLM is importable."""
    global VllmExl3Glm54Config, _BoundExl3MoE
    if VllmExl3Glm54Config is not None:
        return True
    try:
        from vllm.model_executor.layers.fused_moe import (  # type: ignore[import-not-found]
            FusedMoEMethodBase,
        )
        from vllm.model_executor.layers.quantization.base_config import (  # type: ignore[import-not-found]
            QuantizationConfig,
        )
        from vllm.model_executor.layers.quantization.modelopt import (  # type: ignore[import-not-found]
            ModelOptMxFp8Config,
        )
        from vllm.model_executor.utils import (  # type: ignore[import-not-found]
            set_weight_attrs,
        )
    except ImportError:
        return False

    class _TopLevelBoundExl3MoE(FusedMoEMethodBase):
        def __init__(
            self,
            moe_config,
            parent_cfg: Any,
            inner_cfg: Exl3Glm54QuantConfig,
            prefix: str,
            slot: int,
            phys: int,
            is_mtp: bool,
            pol: SlotL2Policy,
        ):
            super().__init__(moe_config)
            self.parent_cfg = parent_cfg
            self.inner_cfg = inner_cfg
            self.prefix = prefix
            self.effective_slot = slot
            self.phys_layer = phys
            self.is_mtp = is_mtp
            self.l2_policy = pol
            self._shape: tuple[int, int, int] | None = None
            self._tier: Exl3LoopTier | None = None
            self._store: Any = None

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            layer.num_experts = num_experts
            layer.params_dtype = params_dtype
            self._shape = (
                int(num_experts),
                int(hidden_size),
                int(intermediate_size_per_partition),
            )

            def _noop_moe_loader(*args, **kwargs):
                return True

            for pname in ("w13_weight", "w2_weight"):
                p = torch.nn.Parameter(
                    torch.empty((0,), dtype=params_dtype),
                    requires_grad=False,
                )
                set_weight_attrs(p, {"weight_loader": _noop_moe_loader})
                layer.register_parameter(pname, p)

        def get_fused_moe_quant_config(self, layer):
            return None

        @torch.no_grad()
        def process_weights_after_loading(self, layer) -> None:
            try:
                from vllm.distributed import (  # type: ignore[import-not-found]
                    get_tensor_model_parallel_rank,
                    get_tensor_model_parallel_world_size,
                )

                tp_size = int(get_tensor_model_parallel_world_size())
                tp_rank = int(get_tensor_model_parallel_rank())
            except Exception:  # noqa: BLE001
                tp_size, tp_rank = 1, 0

            dev = (
                f"cuda:{torch.cuda.current_device()}"
                if torch.cuda.is_available()
                else "cpu"
            )
            topk = int(
                getattr(layer, "top_k", None)
                or getattr(self.moe, "top_k", None)
                or 8
            )
            tier = self.parent_cfg.get_loop_tier(
                device=dev, tp=tp_size, rank=tp_rank, topk=topk
            )
            store, bound_pol = tier.bind_slot(
                self.effective_slot, is_mtp=self.is_mtp
            )
            if self._shape is not None and (
                store.E,
                store.H,
                store.I,
            ) != self._shape:
                raise ValueError(
                    f"{self.prefix}: EXL3 checkpoint geometry "
                    f"(E={store.E}, H={store.H}, I={store.I}) != model "
                    f"{self._shape}"
                )
            self._tier = tier
            self._store = store
            self.l2_policy = bound_pol
            if tier.device.type == "cuda":
                tier.ensure_exec_tier(topk=topk)

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        ):
            if self._tier is None:
                raise RuntimeError(
                    f"{self.prefix}: EXL3 MoE weights not initialized; "
                    "process_weights_after_loading() must run before apply()."
                )
            return self._tier.forward_topk(
                self.phys_layer, x, topk_ids, topk_weights
            )

    _TopLevelBoundExl3MoE.__name__ = "_BoundExl3MoE"
    _TopLevelBoundExl3MoE.__qualname__ = "_BoundExl3MoE"
    _TopLevelBoundExl3MoE.__module__ = __name__
    _BoundExl3MoE = _TopLevelBoundExl3MoE

    class _TopLevelVllmExl3Glm54Config(QuantizationConfig):
        def __init__(self, inner: Exl3Glm54QuantConfig):
            super().__init__()
            self.inner = inner
            mxfp8_exclude = list(
                dict.fromkeys(
                    [*inner.modules_to_not_convert, "visual.", "loop_damp_gates"]
                )
            )
            self._mxfp8 = ModelOptMxFp8Config(
                is_checkpoint_mxfp8_serialized=True,
                kv_cache_quant_algo=None,
                exclude_modules=mxfp8_exclude,
            )
            self._loop_tier: Exl3LoopTier | None = None

        def __getstate__(self) -> dict[str, Any]:
            st = dict(self.__dict__)
            st["_loop_tier"] = None
            return st

        def __setstate__(self, st: dict[str, Any]) -> None:
            self.__dict__.update(st)
            self._loop_tier = None

        @classmethod
        def get_name(cls) -> str:
            return "exl3"

        @classmethod
        def get_supported_act_dtypes(cls) -> list[torch.dtype]:
            return Exl3Glm54QuantConfig.get_supported_act_dtypes()

        @classmethod
        def get_min_capability(cls) -> int:
            return Exl3Glm54QuantConfig.get_min_capability()

        @classmethod
        def get_config_filenames(cls) -> list[str]:
            return Exl3Glm54QuantConfig.get_config_filenames()

        @classmethod
        def override_quantization_method(
            cls,
            hf_quant_cfg: dict[str, Any] | None,
            user_quant: str | None,
            hf_config: Any = None,
        ) -> str | None:
            return Exl3Glm54QuantConfig.override_quantization_method(
                hf_quant_cfg, user_quant, hf_config
            )

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> Any:
            return cls(Exl3Glm54QuantConfig.from_config(config))

        def apply_vllm_mapper(self, hf_to_vllm_mapper: Any) -> None:
            self._mxfp8.apply_vllm_mapper(hf_to_vllm_mapper)
            self.inner.modules_to_not_convert = list(self._mxfp8.exclude_modules)

        def get_loop_tier(
            self,
            *,
            device: str,
            tp: int,
            rank: int,
            topk: int = 8,
        ) -> Exl3LoopTier:
            if self._loop_tier is None:
                if not self.inner.exl3_dir or not os.path.isdir(self.inner.exl3_dir):
                    raise RuntimeError(
                        "Exl3Glm54QuantConfig requires a valid EXL3 checkpoint directory "
                        f"(VLLM_TQ_EXL3_MOE / exl3_dir), got {self.inner.exl3_dir!r}"
                    )
                self._loop_tier = Exl3LoopTier(
                    self.inner.exl3_dir,
                    device=device,
                    tp=tp,
                    rank=rank,
                    topk=topk,
                    slab_mb=self.inner.slab_mb,
                    wide_max_rows=self.inner.wide_max_rows,
                )
            return self._loop_tier

        def get_quant_method(self, layer: torch.nn.Module, prefix: str):
            ckpt_layers = (
                frozenset(self._loop_tier.ckpt.layers())
                if self._loop_tier is not None
                else self.inner.available_exl3_layers()
            )
            route = self.inner.route_module(prefix, ckpt_layers=ckpt_layers)
            if route == "exl3_moe":
                slot, phys, is_mtp = resolve_physical_layer_from_prefix(prefix)
                if (
                    (is_mtp or phys == GLM54_PHYSICAL_LAYERS)
                    and ckpt_layers is not None
                    and phys not in ckpt_layers
                ):
                    return self._mxfp8.get_quant_method(layer, prefix)
                pol = slot_l2_policy(slot, is_mtp=is_mtp)
                return _BoundExl3MoE(
                    layer.moe_config, self, self.inner, prefix, slot, phys, is_mtp, pol
                )
            return self._mxfp8.get_quant_method(layer, prefix)

    _TopLevelVllmExl3Glm54Config.__name__ = "VllmExl3Glm54Config"
    _TopLevelVllmExl3Glm54Config.__qualname__ = "VllmExl3Glm54Config"
    _TopLevelVllmExl3Glm54Config.__module__ = __name__
    VllmExl3Glm54Config = _TopLevelVllmExl3Glm54Config
    return True


def register_vllm_exl3_plugin() -> bool:
    """Register `@register_quantization_config("exl3")` inside a vLLM runtime.

    Returns True when registered with vLLM, False when imported outside vLLM
    (e.g. CPU-only unit tests).
    """
    try:
        from vllm.model_executor.layers.quantization import (  # type: ignore[import-not-found]
            QUANTIZATION_METHODS,
            register_quantization_config,
        )
    except ImportError:
        return False

    if not _ensure_vllm_classes():
        return False

    if "exl3" in QUANTIZATION_METHODS:
        return True

    register_quantization_config("exl3")(VllmExl3Glm54Config)
    return True


if os.environ.get("VLLM_MOET_DISABLE_AUTO_EXL3_REGISTER", "0") != "1":
    try:
        register_vllm_exl3_plugin()
    except Exception:  # pragma: no cover - never disrupt Python startup via .pth
        pass
