"""Opt-in vLLM / Kimi K3.1 B300 (`sm_103a`) Q12 MoE Compression Arena & Kernel Runtime.

Provides fail-closed, default-OFF wiring so Kimi K3.1 / DeepSeek serving on HGX B300 can flip
`VLLM_MOET_B300_VMM_COMPRESS=1` directly onto:
  1. MoE `UE8M0` block-scale tables (`s13`, `s2`, `>= 106 MiB/L`) via `maybe_compress_moe_scale_tensor`
     (uses native B300 PCIe Gen6 `HtoD` compression with zero post-load D2D rewrite and verifies
     `GRANTED_COMP == 1`, failing closed on non-B300 or `GRANTED_COMP == 0`).
  2. Zero-padded MoE routed scratch arenas (`>= 128 B` contiguous `.cs128` stores) via
     `moe_scratch_arena_context` and `B300MoECompressionArena`.
  3. Direct `sm_103a` Q12 CUDA kernels (`libmoe_q12_b300.so`) via `Q12MoERuntime` (ctypes ABI,
     zero PyTorch C++ ABI coupling).
"""
from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Iterator
import warnings

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

from hw_levers import vmm_compress_b300 as vcomp  # noqa: E402
from .q12_policy import (  # noqa: E402
    Q12ArenaDecision,
    Q12_B300_L2_LINE_BYTES,
    Q12_READ_EF_256,
    Q12_STORE_CS_128,
    decide_q12_arena,
)

ENV_Q12_CACHE_DIR = "VLLM_MOET_K3_CACHE_DIR"
_Q12_LIB_CACHE: dict[str, "Q12MoERuntime"] = {}


def _find_nvcc() -> str:
    env_nvcc = os.environ.get("VLLM_MOET_K3_NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.3/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
    ):
        if Path(cand).is_file():
            return cand
    raise FileNotFoundError("q12_moe_comp: nvcc not found (set VLLM_MOET_K3_NVCC or PATH)")


class _Q12KernelStats(ctypes.Structure):
    _fields_ = [
        ("registers", ctypes.c_int32),
        ("local_bytes", ctypes.c_int32),
        ("shared_bytes", ctypes.c_int32),
        ("max_active_blocks_per_sm", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class Q12KernelResourceInfo:
    kernel_id: int
    registers: int
    local_bytes: int
    shared_bytes: int
    max_active_blocks_per_sm: int


def _q12_source_digest() -> str:
    h = hashlib.sha256()
    for name in ("moe_q12_b300.cuh", "moe_q12_b300.cu"):
        h.update(name.encode("utf-8"))
        h.update((_THIS_DIR / name).read_bytes())
    h.update(b"compute_103a:sm_103a:O3:std=c++17:q12:v1")
    return h.hexdigest()[:16]


class Q12MoERuntime:
    """Thin ctypes wrapper around libmoe_q12_b300.so (zero PyTorch C++ ABI coupling)."""

    def __init__(self, so_path: Path, ptxas_log_path: Path) -> None:
        self.so_path = so_path
        self.ptxas_log_path = ptxas_log_path
        self._cdll = ctypes.CDLL(str(so_path))

        self._cdll.q12_launch_ue8m0_scale_apply.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._cdll.q12_launch_ue8m0_scale_apply.restype = ctypes.c_int

        self._cdll.q12_launch_moe_scratch_scatter.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._cdll.q12_launch_moe_scratch_scatter.restype = ctypes.c_int

        self._cdll.q12_launch_moe_scratch_gather_combine.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._cdll.q12_launch_moe_scratch_gather_combine.restype = ctypes.c_int

        self._cdll.q12_query_kernel_stats.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(_Q12KernelStats),
        ]
        self._cdll.q12_query_kernel_stats.restype = ctypes.c_int

    @staticmethod
    def _chk(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"q12_moe_comp: {what} failed (cudaError_t={rc})")

    def query_kernel_stats(self, kernel_id: int) -> Q12KernelResourceInfo:
        st = _Q12KernelStats()
        self._chk(
            self._cdll.q12_query_kernel_stats(int(kernel_id), ctypes.byref(st)),
            "q12_query_kernel_stats",
        )
        return Q12KernelResourceInfo(
            kernel_id=int(kernel_id),
            registers=int(st.registers),
            local_bytes=int(st.local_bytes),
            shared_bytes=int(st.shared_bytes),
            max_active_blocks_per_sm=int(st.max_active_blocks_per_sm),
        )

    def launch_ue8m0_scale_apply(
        self,
        scales_ptr: int,
        n_scale_bytes: int,
        token_act_ptr: int,
        m_tokens: int,
        out_warp_sums_ptr: int,
        *,
        read_policy: int = Q12_READ_EF_256,
        grid_blocks: int = 148 * 4,
        stream_ptr: int = 0,
    ) -> None:
        self._chk(
            self._cdll.q12_launch_ue8m0_scale_apply(
                ctypes.c_void_p(int(scales_ptr)),
                ctypes.c_uint64(int(n_scale_bytes)),
                ctypes.c_void_p(int(token_act_ptr)),
                ctypes.c_int32(int(m_tokens)),
                ctypes.c_void_p(int(out_warp_sums_ptr)),
                ctypes.c_int32(int(read_policy)),
                ctypes.c_int32(int(grid_blocks)),
                ctypes.c_void_p(int(stream_ptr)),
            ),
            "q12_launch_ue8m0_scale_apply",
        )

    def launch_moe_scratch_scatter(
        self,
        dst_scratch_ptr: int,
        src_tokens_ptr: int,
        slot_to_token_ptr: int,
        n_padded_rows: int,
        row_bytes: int,
        *,
        store_policy: int = Q12_STORE_CS_128,
        grid_blocks: int = 148 * 4,
        stream_ptr: int = 0,
    ) -> None:
        if row_bytes % Q12_B300_L2_LINE_BYTES != 0:
            raise ValueError(
                f"q12_moe_comp: row_bytes={row_bytes} must be divisible by {Q12_B300_L2_LINE_BYTES} B"
            )
        self._chk(
            self._cdll.q12_launch_moe_scratch_scatter(
                ctypes.c_void_p(int(dst_scratch_ptr)),
                ctypes.c_void_p(int(src_tokens_ptr)),
                ctypes.c_void_p(int(slot_to_token_ptr)),
                ctypes.c_int32(int(n_padded_rows)),
                ctypes.c_int32(int(row_bytes)),
                ctypes.c_int32(int(store_policy)),
                ctypes.c_int32(int(grid_blocks)),
                ctypes.c_void_p(int(stream_ptr)),
            ),
            "q12_launch_moe_scratch_scatter",
        )

    def launch_moe_scratch_gather_combine(
        self,
        dst_combined_ptr: int,
        src_scratch_ptr: int,
        row_weights_ptr: int,
        n_out_rows: int,
        group_k: int,
        row_bytes: int,
        *,
        read_policy: int = Q12_READ_EF_256,
        grid_blocks: int = 148 * 4,
        stream_ptr: int = 0,
    ) -> None:
        self._chk(
            self._cdll.q12_launch_moe_scratch_gather_combine(
                ctypes.c_void_p(int(dst_combined_ptr)),
                ctypes.c_void_p(int(src_scratch_ptr)),
                ctypes.c_void_p(int(row_weights_ptr)),
                ctypes.c_int32(int(n_out_rows)),
                ctypes.c_int32(int(group_k)),
                ctypes.c_int32(int(row_bytes)),
                ctypes.c_int32(int(read_policy)),
                ctypes.c_int32(int(grid_blocks)),
                ctypes.c_void_p(int(stream_ptr)),
            ),
            "q12_launch_moe_scratch_gather_combine",
        )


def build_or_load_q12_lib(
    *,
    cache_dir: str | Path | None = None,
    nvcc_path: str | None = None,
    force_rebuild: bool = False,
) -> Q12MoERuntime:
    """Compile (if needed) and load libmoe_q12_b300.so targeting sm_103a."""
    digest = _q12_source_digest()
    base_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(
            os.environ.get(
                ENV_Q12_CACHE_DIR,
                str(Path.home() / ".cache" / "vllm_moet_k3_warpspec"),
            )
        )
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    so_path = base_dir / f"libmoe_q12_b300_{digest}.so"
    ptxas_path = base_dir / f"libmoe_q12_b300_{digest}.ptxas.log"
    cache_key = str(so_path)

    if not force_rebuild and cache_key in _Q12_LIB_CACHE and so_path.is_file():
        return _Q12_LIB_CACHE[cache_key]

    if force_rebuild or not so_path.is_file():
        nvcc = nvcc_path or _find_nvcc()
        cu_file = _THIS_DIR / "moe_q12_b300.cu"
        with tempfile.NamedTemporaryFile(
            dir=str(base_dir), prefix=".tmp_q12_", suffix=".so", delete=False
        ) as tf:
            tmp_so = Path(tf.name)
        cmd = [
            nvcc,
            "-gencode",
            "arch=compute_103a,code=sm_103a",
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            "-Xptxas=-v",
            "-I",
            str(_THIS_DIR),
            str(cu_file),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            tmp_so.unlink(missing_ok=True)
            raise RuntimeError(
                f"q12_moe_comp: nvcc failed (rc={proc.returncode}):\n{proc.stderr}"
            )
        ptxas_path.write_text((proc.stderr or "") + (proc.stdout or ""), encoding="utf-8")
        os.replace(tmp_so, so_path)

    rt = Q12MoERuntime(so_path, ptxas_path)
    _Q12_LIB_CACHE[cache_key] = rt
    return rt


def _verify_vmm_grant_or_fail_closed(
    ptr: int,
    *,
    strict: bool,
    cache_dir: Path | None = None,
) -> bool:
    """Verify GRANTED_COMP == 1 on a freshly allocated pointer; fail-closed if 0."""
    lib, _ = vcomp.ensure_b300_vmm_lib(cache_dir=cache_dir)
    info = vcomp._B300VmmPtrInfo()
    rc = lib.b300_vmm_query_ptr(ctypes.c_uint64(int(ptr)), ctypes.byref(info))
    if rc == 0 and int(info.found) == 1 and int(info.granted_comp) == 1:
        return True
    msg = (
        f"q12_moe_comp: fail-closed on GRANTED_COMP!=1 "
        f"(ptr=0x{int(ptr):x}, rc={rc}, found={info.found}, granted={info.granted_comp})"
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return False


def maybe_compress_moe_scale_tensor(
    tensor,
    *,
    device: int | None = None,
    strict_grant: bool = False,
    caps: vcomp.B300CompressionCaps | None = None,
    enabled_override: bool | None = None,
) -> tuple[object, Q12ArenaDecision]:
    """Opt-in, fail-closed wrapper routing Kimi K3.1 MoE UE8M0 scale tensors into COMP_GENERIC=1.

    - Default OFF (`VLLM_MOET_B300_VMM_COMPRESS!=1`): returns `(tensor, decision)` untouched.
    - Non-B300 or unsupported device: fail-closed no-op returning `(tensor, decision)`.
    - On verified `sm_103a` with `nbytes >= 2 MiB`: moves/copies into `b300_compressible_pool`
      (native PCIe Gen6 HtoD compression, zero D2D rewrite) and verifies `GRANTED_COMP == 1`.
      If `GRANTED_COMP == 0`, raises when `strict_grant=True` or falls back to `tensor` when False.
    """
    dev_idx = 0 if device is None else int(device)
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    resolved_caps = caps
    if resolved_caps is None and (
        enabled_override if enabled_override is not None else vcomp.is_vmm_compress_enabled()
    ):
        resolved_caps = vcomp.query_b300_compression_caps(dev_idx)

    dec = decide_q12_arena(
        "ue8m0_scales",
        nbytes,
        caps=resolved_caps,
        enabled_override=enabled_override,
    )
    if not dec.use_vmm_compress:
        return tensor, dec

    try:
        out = vcomp.to_b300_compressible(tensor, device=dev_idx, verify_grant=True)
        return out, dec
    except RuntimeError as exc:
        if strict_grant:
            raise
        warnings.warn(
            f"q12_moe_comp: scale compression fell back (fail-closed): {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        fallback = Q12ArenaDecision(
            role=dec.role,
            nbytes=dec.nbytes,
            row_bytes=dec.row_bytes,
            use_vmm_compress=False,
            store_policy=dec.store_policy,
            store_policy_id=dec.store_policy_id,
            read_policy=dec.read_policy,
            read_policy_id=dec.read_policy_id,
            htod_native_compress=False,
            reason=f"fail-closed fallback after grant error: {exc}",
        )
        return tensor, fallback


@contextlib.contextmanager
def moe_scratch_arena_context(
    nbytes: int,
    *,
    row_bytes: int,
    pad_fraction: float | None = None,
    device: int = 0,
    caps: vcomp.B300CompressionCaps | None = None,
    enabled_override: bool | None = None,
    store_override: str | None = None,
) -> Iterator[Q12ArenaDecision]:
    """Opt-in fail-closed context manager routing zero-padded MoE scratch allocations to COMP_GENERIC=1.

    When disabled, on non-B300, or if `row_bytes` violates B300's `>= 128 B` contiguous warp-store
    law, yields the negative `Q12ArenaDecision` without touching PyTorch's CUDA allocator.
    """
    resolved_caps = caps
    if resolved_caps is None and (
        enabled_override if enabled_override is not None else vcomp.is_vmm_compress_enabled()
    ):
        resolved_caps = vcomp.query_b300_compression_caps(int(device))

    dec = decide_q12_arena(
        "moe_routed_scratch",
        nbytes,
        row_bytes=row_bytes,
        pad_fraction=pad_fraction,
        caps=resolved_caps,
        enabled_override=enabled_override,
        store_override=store_override,
    )
    if not dec.use_vmm_compress:
        yield dec
        return

    with vcomp.b300_compressible_pool(int(device), compressed=True):
        yield dec


class B300MoECompressionArena:
    """Stateful opt-in arena manager for Kimi K3.1 / DeepSeek MoE weights & scratch on HGX B300.

    Designed for drop-in integration beside `PersistentExperts` (`experts_runtime.py`) or
    vLLM `FusedMoE`: tracks active grants, fails closed permanently on the first `GRANTED_COMP == 0`
    event (preventing silent overhead), and exposes deterministic stats for telemetry.
    """

    def __init__(
        self,
        *,
        device: int = 0,
        strict_grant: bool = False,
        caps: vcomp.B300CompressionCaps | None = None,
        enabled_override: bool | None = None,
    ) -> None:
        self.device = int(device)
        self.strict_grant = bool(strict_grant)
        self._enabled_override = enabled_override
        self._caps = caps
        self._tripped_fail_closed = False
        self.compressed_scale_tensors = 0
        self.compressed_scratch_allocs = 0
        self.bypassed_allocs = 0

    @property
    def tripped_fail_closed(self) -> bool:
        return self._tripped_fail_closed

    def _effective_enabled(self) -> bool:
        if self._tripped_fail_closed:
            return False
        if self._enabled_override is not None:
            return bool(self._enabled_override)
        return vcomp.is_vmm_compress_enabled()

    def _get_caps(self) -> vcomp.B300CompressionCaps | None:
        if self._caps is not None:
            return self._caps
        if not self._effective_enabled():
            return None
        self._caps = vcomp.query_b300_compression_caps(self.device)
        return self._caps

    def wrap_moe_scales(self, tensor) -> tuple[object, Q12ArenaDecision]:
        """Route a MoE UE8M0 scale tensor (`s13`, `s2`, `w1_scale`, etc.) into COMP_GENERIC=1 if enabled."""
        eff = self._effective_enabled()
        out, dec = maybe_compress_moe_scale_tensor(
            tensor,
            device=self.device,
            strict_grant=self.strict_grant,
            caps=self._get_caps() if eff else None,
            enabled_override=eff,
        )
        if dec.use_vmm_compress:
            self.compressed_scale_tensors += 1
        else:
            self.bypassed_allocs += 1
            if eff and "grant error" in dec.reason:
                self._tripped_fail_closed = True
        return out, dec

    def alloc_routed_scratch(
        self,
        shape: tuple[int, ...],
        *,
        dtype,
        row_bytes: int,
        pad_fraction: float | None = None,
        store_override: str | None = None,
    ) -> tuple[object, Q12ArenaDecision]:
        """Allocate a zero-padded MoE routed scratch tensor via COMP_GENERIC=1 when eligible."""
        import torch

        numel = 1
        for d in shape:
            numel *= int(d)
        elem_size = int(torch.tensor([], dtype=dtype).element_size())
        nbytes = numel * elem_size
        eff = self._effective_enabled()

        with moe_scratch_arena_context(
            nbytes,
            row_bytes=row_bytes,
            pad_fraction=pad_fraction,
            device=self.device,
            caps=self._get_caps() if eff else None,
            enabled_override=eff,
            store_override=store_override,
        ) as dec:
            t = torch.empty(shape, dtype=dtype, device=f"cuda:{self.device}")

        if not dec.use_vmm_compress:
            self.bypassed_allocs += 1
            return t, dec

        ok = _verify_vmm_grant_or_fail_closed(int(t.data_ptr()), strict=self.strict_grant)
        if not ok:
            self._tripped_fail_closed = True
            self.bypassed_allocs += 1
            fallback_dec = Q12ArenaDecision(
                role=dec.role,
                nbytes=dec.nbytes,
                row_bytes=dec.row_bytes,
                use_vmm_compress=False,
                store_policy=dec.store_policy,
                store_policy_id=dec.store_policy_id,
                read_policy=dec.read_policy,
                read_policy_id=dec.read_policy_id,
                htod_native_compress=False,
                reason="fail-closed: GRANTED_COMP==0 on allocated scratch arena",
            )
            return torch.empty(shape, dtype=dtype, device=f"cuda:{self.device}"), fallback_dec

        self.compressed_scratch_allocs += 1
        return t, dec
