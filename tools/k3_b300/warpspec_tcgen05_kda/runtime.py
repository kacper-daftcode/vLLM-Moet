"""PyTorch / CUDA runtime for B300 (sm_103a) 4+4 warp-specialized tcgen05 + KDA kernel.

Runtime switch:
    VLLM_MOET_K3_WARPSPEC_MODE=0|r2|r3   (default: "0" = OFF / standard separate execution)
      - "0"  : OFF — standard separate tcgen05 (R0 normal LDG.E.128) + standalone KDA
      - "r2" : ON  — 4+4 CTA256 warp-specialized fused tcgen05 + KDA (normal LDG.E.128)
      - "r3" : ON  — 4+4 CTA256 warp-specialized fused tcgen05 + KDA (LDG.E.EF.128 +
                     capture-baked 64 MiB L2 persisting window via tools/k3_b300/l2_persist_k3.py)

Supports both FP16 (torch.float16) and BF16 (torch.bfloat16) inputs with FP32 TMEM accumulation
(256 TMEM columns, 80 registers/thread, 0 spills, 0 CCTL.E.PF2).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import warnings

import torch

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

import l2_persist_k3 as k3l2  # noqa: E402
from .q11_cubit_sched import (  # noqa: E402
    Q11_CUBIT_MIN_SM,
    Q11_CUBIT_NATIVE_MODES,
    build_cubit_scheduled_shared_lib,
    compute_cubit_sched_cache_tag,
    decide_q11_cubit_sched,
    is_q11_cubit_sched_requested,
)

ENV_WARPSPEC_MODE = "VLLM_MOET_K3_WARPSPEC_MODE"
ENV_CACHE_DIR = "VLLM_MOET_K3_WARPSPEC_CACHE_DIR"
ENV_NVCC = "VLLM_MOET_K3_NVCC"

VALID_ENV_MODES = ("0", "r2", "r3")
ALL_REGIME_MODES = ("0", "r1", "r2", "r3")

WS_CTA_THREADS = 256
WS_TENSOR_WARPS = 4
WS_KDA_WARPS = 4
WS_TMEM_COLUMNS = 256
WS_TILE_M = 128
WS_TILE_N = 64
WS_TILE_K = 16
WS_DEFAULT_GRID_SMS = 148
WS_TIMERS_PER_BLOCK = 12

WS_DTYPE_FP16 = 0
WS_DTYPE_BF16 = 1

_LIB_CACHE: dict[str, "WarpspecLib"] = {}


class _WsTimingRecord(ctypes.Structure):
    _fields_ = [
        ("start", ctypes.c_uint64),
        ("end", ctypes.c_uint64),
        ("cycles", ctypes.c_uint64),
        ("smid", ctypes.c_uint32),
        ("warp", ctypes.c_uint32),
        ("block", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _WsGemmKdaParams(ctypes.Structure):
    _fields_ = [
        ("a_input", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("state", ctypes.c_void_p),
        ("a_out", ctypes.c_void_p),
        ("timings", ctypes.c_void_p),
        ("num_tiles", ctypes.c_int32),
        ("num_k_panels", ctypes.c_int32),
        ("a_panel_stride_v4", ctypes.c_int32),
        ("state_vectors", ctypes.c_int32),
        ("grid_blocks", ctypes.c_int32),
        ("regime", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("kda_decay", ctypes.c_float),
        ("kda_neg_gate_scale", ctypes.c_float),
        ("kda_seed", ctypes.c_uint32),
    ]


class _WsKernelStats(ctypes.Structure):
    _fields_ = [
        ("registers", ctypes.c_int32),
        ("local_bytes", ctypes.c_int32),
        ("shared_bytes", ctypes.c_int32),
        ("active_blocks_per_sm", ctypes.c_int32),
        ("tmem_columns", ctypes.c_int32),
    ]


class _WsDeviceCaps(ctypes.Structure):
    _fields_ = [
        ("sm_count", ctypes.c_int32),
        ("cc_major", ctypes.c_int32),
        ("cc_minor", ctypes.c_int32),
        ("l2_cache_bytes", ctypes.c_int32),
        ("max_persisting_l2_bytes", ctypes.c_int32),
        ("max_window_bytes", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class KernelResourceInfo:
    regime: int
    dtype: str
    registers: int
    local_bytes: int
    shared_bytes: int
    active_blocks_per_sm: int
    tmem_columns: int


@dataclass(frozen=True)
class DeviceCapsInfo:
    sm_count: int
    compute_capability: tuple[int, int]
    l2_cache_bytes: int
    max_persisting_l2_bytes: int
    max_window_bytes: int


def configured_warpspec_mode(env_value: str | None = None) -> str:
    """Return runtime mode from VLLM_MOET_K3_WARPSPEC_MODE: '0' (default OFF), 'r2', or 'r3'."""
    raw = os.environ.get(ENV_WARPSPEC_MODE, "0") if env_value is None else env_value
    norm = raw.strip().lower()
    if norm in ("", "0", "off", "false", "r0"):
        return "0"
    if norm in ("r2", "r3"):
        return norm
    raise ValueError(
        f"warpspec_tcgen05_kda: invalid {ENV_WARPSPEC_MODE}={raw!r}; "
        f"expected one of {VALID_ENV_MODES} (default '0')"
    )


def normalize_mode(mode: str | None) -> str:
    """Normalize an explicit mode ('0'|'r0'|'r1'|'r2'|'r3') or read env default when None."""
    if mode is None:
        return configured_warpspec_mode()
    norm = str(mode).strip().lower()
    if norm in ("", "0", "off", "r0"):
        return "0"
    if norm in ("r1", "r2", "r3"):
        return norm
    raise ValueError(
        f"warpspec_tcgen05_kda: invalid mode={mode!r}; expected one of {ALL_REGIME_MODES}"
    )


def mode_to_regime(mode: str) -> int:
    norm = normalize_mode(mode)
    return {"0": 0, "r1": 1, "r2": 2, "r3": 3}[norm]


def dtype_to_id(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return WS_DTYPE_FP16
    if dtype == torch.bfloat16:
        return WS_DTYPE_BF16
    raise ValueError(
        f"warpspec_tcgen05_kda: unsupported dtype={dtype}; expected torch.float16 or torch.bfloat16"
    )


def find_nvcc() -> str:
    """Locate a CUDA 13+ nvcc capable of targeting sm_103a."""
    candidates: list[str] = []
    env_nvcc = os.environ.get(ENV_NVCC)
    if env_nvcc:
        candidates.append(env_nvcc)
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "nvcc"))
    which = shutil.which("nvcc")
    if which:
        candidates.append(which)
    candidates.extend(
        [
            "/usr/local/cuda/bin/nvcc",
            "/usr/local/cuda-13.3/bin/nvcc",
            "/usr/local/cuda-13.0/bin/nvcc",
        ]
    )
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise FileNotFoundError(
        "warpspec_tcgen05_kda: nvcc not found; set CUDA_HOME or VLLM_MOET_K3_NVCC."
    )


def _source_digest() -> str:
    h = hashlib.sha256()
    for name in ("warpspec_tcgen05_kda.cuh", "warpspec_tcgen05_kda.cu"):
        h.update(name.encode("utf-8"))
        h.update((_THIS_DIR / name).read_bytes())
    h.update(b"compute_103a:sm_103a:O3:maxrregcount=80:v1")
    return h.hexdigest()[:16]


def parse_ptxas_log(text: str) -> list[dict[str, int | str]]:
    """Parse `ptxas -v` register, stack, spill, and shared-memory entries."""
    entries: list[dict[str, int | str]] = []
    current: dict[str, int | str] | None = None
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            current = {
                "function": m_fn.group(1),
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "registers": 0,
                "barriers": 0,
                "smem_bytes": 0,
            }
            entries.append(current)
            continue
        if current is None:
            continue
        m_sp = re.search(
            r"(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads",
            line,
        )
        if m_sp:
            current["stack_bytes"] = int(m_sp.group(1))
            current["spill_stores"] = int(m_sp.group(2))
            current["spill_loads"] = int(m_sp.group(3))
            continue
        m_reg = re.search(r"Used (\d+) registers,\s*used (\d+) barriers(?:,\s*(\d+) bytes smem)?", line)
        if m_reg:
            current["registers"] = int(m_reg.group(1))
            current["barriers"] = int(m_reg.group(2))
            if m_reg.group(3):
                current["smem_bytes"] = int(m_reg.group(3))
    return entries


class WarpspecLib:
    """Thin ctypes handle around libwarpspec_tcgen05_kda.so (zero PyTorch C++ ABI coupling)."""

    def __init__(
        self,
        so_path: Path,
        ptxas_log_path: Path,
        cubit_sched_info: dict[str, object] | None = None,
    ) -> None:
        self.so_path = so_path
        self.ptxas_log_path = ptxas_log_path
        self.cubit_sched_info: dict[str, object] = (
            dict(cubit_sched_info) if cubit_sched_info is not None else {"applied": False, "reason": "stock"}
        )
        self._cdll = ctypes.CDLL(str(so_path))

        self._cdll.ws_launch_gemm_kda.argtypes = [ctypes.POINTER(_WsGemmKdaParams), ctypes.c_void_p]
        self._cdll.ws_launch_gemm_kda.restype = ctypes.c_int

        self._cdll.ws_launch_kda_only.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._cdll.ws_launch_kda_only.restype = ctypes.c_int

        self._cdll.ws_launch_state_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._cdll.ws_launch_state_read.restype = ctypes.c_int

        self._cdll.ws_query_kernel_stats.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_WsKernelStats),
        ]
        self._cdll.ws_query_kernel_stats.restype = ctypes.c_int

        self._cdll.ws_query_device_caps.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(_WsDeviceCaps),
        ]
        self._cdll.ws_query_device_caps.restype = ctypes.c_int

        self._cdll.ws_event_record_external.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._cdll.ws_event_record_external.restype = ctypes.c_int

    @staticmethod
    def _chk(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"warpspec_tcgen05_kda: {what} failed (cudaError_t={rc})")

    @property
    def ptxas_log(self) -> str:
        return self.ptxas_log_path.read_text(encoding="utf-8") if self.ptxas_log_path.is_file() else ""

    def query_kernel_stats(self, regime: int, dtype: torch.dtype) -> KernelResourceInfo:
        st = _WsKernelStats()
        did = dtype_to_id(dtype)
        self._chk(self._cdll.ws_query_kernel_stats(int(regime), did, ctypes.byref(st)), "ws_query_kernel_stats")
        return KernelResourceInfo(
            regime=int(regime),
            dtype="bf16" if did == WS_DTYPE_BF16 else "fp16",
            registers=int(st.registers),
            local_bytes=int(st.local_bytes),
            shared_bytes=int(st.shared_bytes),
            active_blocks_per_sm=int(st.active_blocks_per_sm),
            tmem_columns=int(st.tmem_columns),
        )

    def query_device_caps(self, device: int = 0) -> DeviceCapsInfo:
        caps = _WsDeviceCaps()
        self._chk(self._cdll.ws_query_device_caps(int(device), ctypes.byref(caps)), "ws_query_device_caps")
        return DeviceCapsInfo(
            sm_count=int(caps.sm_count),
            compute_capability=(int(caps.cc_major), int(caps.cc_minor)),
            l2_cache_bytes=int(caps.l2_cache_bytes),
            max_persisting_l2_bytes=int(caps.max_persisting_l2_bytes),
            max_window_bytes=int(caps.max_window_bytes),
        )

    def launch_gemm_kda(
        self,
        *,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        state: torch.Tensor | None,
        a_out: torch.Tensor,
        num_tiles: int,
        num_k_panels: int,
        a_panel_stride_v4: int,
        state_vectors: int,
        grid_blocks: int,
        regime: int,
        dtype: torch.dtype,
        kda_decay: float = 0.5,
        kda_neg_gate_scale: float = 0.5,
        kda_seed: int = 0,
        timings: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        params = _WsGemmKdaParams(
            a_input=ctypes.c_void_p(int(a_packed.data_ptr())),
            weights=ctypes.c_void_p(int(b_packed.data_ptr())),
            state=ctypes.c_void_p(int(state.data_ptr()) if state is not None else 0),
            a_out=ctypes.c_void_p(int(a_out.data_ptr())),
            timings=ctypes.c_void_p(int(timings.data_ptr()) if timings is not None else 0),
            num_tiles=int(num_tiles),
            num_k_panels=int(num_k_panels),
            a_panel_stride_v4=int(a_panel_stride_v4),
            state_vectors=int(state_vectors),
            grid_blocks=int(grid_blocks),
            regime=int(regime),
            dtype=dtype_to_id(dtype),
            kda_decay=float(kda_decay),
            kda_neg_gate_scale=float(kda_neg_gate_scale),
            kda_seed=int(kda_seed),
        )
        self._chk(
            self._cdll.ws_launch_gemm_kda(ctypes.byref(params), ctypes.c_void_p(int(st.cuda_stream))),
            "ws_launch_gemm_kda",
        )

    def launch_kda_only(
        self,
        *,
        state: torch.Tensor,
        state_vectors: int,
        grid_blocks: int = WS_DEFAULT_GRID_SMS,
        kda_decay: float = 0.5,
        kda_neg_gate_scale: float = 0.5,
        kda_seed: int = 0,
        timings: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        self._chk(
            self._cdll.ws_launch_kda_only(
                ctypes.c_void_p(int(state.data_ptr())),
                int(state_vectors),
                float(kda_decay),
                float(kda_neg_gate_scale),
                int(kda_seed),
                int(grid_blocks),
                ctypes.c_void_p(int(timings.data_ptr()) if timings is not None else 0),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_launch_kda_only",
        )

    def launch_state_read(
        self,
        *,
        state: torch.Tensor,
        state_vectors: int,
        warp_hashes: torch.Tensor,
        read_blocks: int = 1184,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        self._chk(
            self._cdll.ws_launch_state_read(
                ctypes.c_void_p(int(state.data_ptr())),
                int(state_vectors),
                ctypes.c_void_p(int(warp_hashes.data_ptr())),
                int(read_blocks),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_launch_state_read",
        )

    def record_external_event(
        self,
        event: torch.cuda.Event,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        ev_ptr = int(event.cuda_event)
        if ev_ptr == 0:
            raise RuntimeError(
                "warpspec_tcgen05_kda: torch.cuda.Event has null handle; "
                "record() it once before CUDA Graph capture to materialize cudaEvent_t."
            )
        self._chk(
            self._cdll.ws_event_record_external(
                ctypes.c_void_p(ev_ptr),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_event_record_external",
        )


def build_or_load_lib(
    *,
    cache_dir: str | Path | None = None,
    nvcc_path: str | None = None,
    force_rebuild: bool = False,
) -> WarpspecLib:
    """Compile (if needed) and load the sm_103a shared library.

    Default OFF for cubit scheduling (`VLLM_MOET_Q11_CUBIT_SCHED` unset -> zero-overhead stock build).
    When opted in with `VLLM_MOET_Q11_CUBIT_MODE=native_cr16`, `native_cr16_elide`, or
    `native_cr16_elide_t2` (100% native Rust `cubit_cr16`, zero Python SASS patching) on `sm_103a`,
    embeds the verified scheduled KDA cubin (prior `S3_wp1` is intentionally skipped on KDA to avoid
    its `+5.2..+5.7%` scoreboard regression).
    """
    digest = _source_digest()
    sched_decision = decide_q11_cubit_sched(sm_arch=Q11_CUBIT_MIN_SM) if is_q11_cubit_sched_requested() else None
    use_cubit = bool(
        sched_decision is not None
        and sched_decision.enabled
        and sched_decision.mode in Q11_CUBIT_NATIVE_MODES
    )
    sched_tag = compute_cubit_sched_cache_tag(sched_decision) if use_cubit else "stock"
    base_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(
            os.environ.get(
                ENV_CACHE_DIR,
                str(Path.home() / ".cache" / "vllm_moet_k3_warpspec"),
            )
        )
    )
    base_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if sched_tag == "stock" else f"_{sched_tag}"
    so_path = base_dir / f"libwarpspec_tcgen05_kda_{digest}{suffix}.so"
    ptxas_path = base_dir / f"libwarpspec_tcgen05_kda_{digest}{suffix}.ptxas.log"
    meta_path = base_dir / f"libwarpspec_tcgen05_kda_{digest}{suffix}.cubit.json"
    cache_key = str(so_path)

    if not force_rebuild and cache_key in _LIB_CACHE and so_path.is_file():
        return _LIB_CACHE[cache_key]

    sched_info: dict[str, object] = {"applied": False, "reason": "stock"}
    if force_rebuild or not so_path.is_file():
        nvcc = nvcc_path or find_nvcc()
        cu_file = _THIS_DIR / "warpspec_tcgen05_kda.cu"
        with tempfile.NamedTemporaryFile(
            dir=str(base_dir), prefix=".tmp_ws_", suffix=".so", delete=False
        ) as tf:
            tmp_so = Path(tf.name)
        if use_cubit and sched_decision is not None:
            try:
                sched_info = build_cubit_scheduled_shared_lib(
                    cu_file=cu_file,
                    include_dir=_THIS_DIR,
                    nvcc_path=nvcc,
                    nvcc_extra_flags=("-maxrregcount=80",),
                    out_so=tmp_so,
                    ptxas_path=ptxas_path,
                    decision=sched_decision,
                )
            except Exception:
                tmp_so.unlink(missing_ok=True)
                raise
            import json as _json
            meta_path.write_text(_json.dumps(sched_info, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_so, so_path)
        else:
            cmd = [
                nvcc,
                "-gencode",
                "arch=compute_103a,code=sm_103a",
                "-O3",
                "-std=c++17",
                "-maxrregcount=80",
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
                    f"warpspec_tcgen05_kda: nvcc compilation failed (rc={proc.returncode}):\n"
                    f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            ptxas_text = (proc.stderr or "") + (proc.stdout or "")
            ptxas_path.write_text(ptxas_text, encoding="utf-8")
            os.replace(tmp_so, so_path)
    elif meta_path.is_file():
        import json as _json
        sched_info = _json.loads(meta_path.read_text(encoding="utf-8"))

    lib = WarpspecLib(so_path, ptxas_path, cubit_sched_info=sched_info)
    _LIB_CACHE[cache_key] = lib
    return lib


def pack_a_for_tcgen05(a: torch.Tensor) -> torch.Tensor:
    """Pack A [128, K] (K multiple of 16, fp16/bf16) into tcgen05 [K//16, 2, 128, 8] layout."""
    if a.ndim != 2 or a.shape[0] != WS_TILE_M or a.shape[1] % WS_TILE_K != 0:
        raise ValueError(
            f"pack_a_for_tcgen05: expected shape (128, K) with K % 16 == 0, got {tuple(a.shape)}"
        )
    dtype_to_id(a.dtype)
    num_k_panels = a.shape[1] // WS_TILE_K
    # [128, num_k_panels, 2, 8] -> [num_k_panels, 2, 128, 8]
    return a.reshape(WS_TILE_M, num_k_panels, 2, 8).permute(1, 2, 0, 3).contiguous()


def pack_b_for_tcgen05(b: torch.Tensor) -> torch.Tensor:
    """Pack B [num_tiles, 64, K] or [N, K] (N%64==0, K%16==0) into [num_tiles, K//16, 2, 64, 8]."""
    dtype_to_id(b.dtype)
    if b.ndim == 2:
        if b.shape[0] % WS_TILE_N != 0:
            raise ValueError(f"pack_b_for_tcgen05: N={b.shape[0]} must be divisible by 64")
        b = b.reshape(b.shape[0] // WS_TILE_N, WS_TILE_N, b.shape[1])
    if b.ndim != 3 or b.shape[1] != WS_TILE_N or b.shape[2] % WS_TILE_K != 0:
        raise ValueError(
            f"pack_b_for_tcgen05: expected shape (num_tiles, 64, K) with K % 16 == 0, got {tuple(b.shape)}"
        )
    num_tiles, _, k = b.shape
    num_k_panels = k // WS_TILE_K
    # [num_tiles, 64, num_k_panels, 2, 8] -> [num_tiles, num_k_panels, 2, 64, 8]
    return b.reshape(num_tiles, WS_TILE_N, num_k_panels, 2, 8).permute(0, 2, 3, 1, 4).contiguous()


def run_warpspec_tcgen05_kda(
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    state: torch.Tensor,
    *,
    a_out: torch.Tensor | None = None,
    mode: str | None = None,
    grid_blocks: int = WS_DEFAULT_GRID_SMS,
    persist_mb: int = k3l2.B300_DEFAULT_PERSIST_MB,
    kda_decay: float = 0.5,
    kda_neg_gate_scale: float = 0.5,
    kda_seed: int = 0,
    timings: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
    lib: WarpspecLib | None = None,
    strict_capture_guard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute tcgen05 GEMM + KDA state update under runtime mode ('0' | 'r2' | 'r3' | 'r1').

    Inputs:
      - a_packed: [num_k_panels, 2, 128, 8] or [1, 2, 128, 8] (K16-periodic) CUDA fp16/bf16
      - b_packed: [num_tiles, num_k_panels, 2, 64, 8] CUDA fp16/bf16
      - state:    1D contiguous CUDA float32 buffer whose element count is a multiple of 4
    """
    if not (a_packed.is_cuda and b_packed.is_cuda and state.is_cuda):
        raise ValueError("run_warpspec_tcgen05_kda: all tensors must be on CUDA")
    if a_packed.dtype != b_packed.dtype:
        raise ValueError(f"dtype mismatch: a_packed={a_packed.dtype}, b_packed={b_packed.dtype}")
    if state.dtype != torch.float32 or state.numel() % 4 != 0:
        raise ValueError("state must be contiguous float32 with numel divisible by 4")
    if not (a_packed.is_contiguous() and b_packed.is_contiguous() and state.is_contiguous()):
        raise ValueError("a_packed, b_packed, and state must be contiguous")
    if b_packed.ndim != 5 or b_packed.shape[2:] != (2, WS_TILE_N, 8):
        raise ValueError(f"invalid b_packed shape {tuple(b_packed.shape)}")
    if a_packed.ndim != 4 or a_packed.shape[1:] != (2, WS_TILE_M, 8):
        raise ValueError(f"invalid a_packed shape {tuple(a_packed.shape)}")

    num_tiles = int(b_packed.shape[0])
    num_k_panels = int(b_packed.shape[1])
    if a_packed.shape[0] == 1:
        a_panel_stride_v4 = 0
    elif a_packed.shape[0] == num_k_panels:
        a_panel_stride_v4 = 256
    else:
        raise ValueError(
            f"a_packed panels ({a_packed.shape[0]}) must be 1 (periodic) or match b_packed ({num_k_panels})"
        )

    if a_out is None:
        a_out = torch.empty((num_tiles, WS_TILE_M, WS_TILE_N), dtype=torch.float32, device=a_packed.device)
    elif tuple(a_out.shape) != (num_tiles, WS_TILE_M, WS_TILE_N) or a_out.dtype != torch.float32:
        raise ValueError(
            f"a_out must have shape {(num_tiles, WS_TILE_M, WS_TILE_N)} and dtype float32"
        )

    norm_mode = normalize_mode(mode)
    regime = mode_to_regime(norm_mode)
    state_vectors = state.numel() // 4
    ws = build_or_load_lib() if lib is None else lib
    st = torch.cuda.current_stream() if stream is None else stream

    def _launch_work() -> None:
        ws.launch_gemm_kda(
            a_packed=a_packed,
            b_packed=b_packed,
            state=state,
            a_out=a_out,
            num_tiles=num_tiles,
            num_k_panels=num_k_panels,
            a_panel_stride_v4=a_panel_stride_v4,
            state_vectors=state_vectors,
            grid_blocks=grid_blocks,
            regime=regime,
            dtype=a_packed.dtype,
            kda_decay=kda_decay,
            kda_neg_gate_scale=kda_neg_gate_scale,
            kda_seed=kda_seed,
            timings=timings,
            stream=st,
        )
        if regime in (0, 1):
            ws.launch_kda_only(
                state=state,
                state_vectors=state_vectors,
                grid_blocks=grid_blocks,
                kda_decay=kda_decay,
                kda_neg_gate_scale=kda_neg_gate_scale,
                kda_seed=kda_seed,
                timings=timings,
                stream=st,
            )

    if regime in (1, 3) and persist_mb > 0:
        with k3l2.k3_capture_baked_l2_persist_window(
            state,
            limit_mb=persist_mb,
            stream=st,
            clear_on_exit=True,
            require_capturing=strict_capture_guard,
            warn_on_non_capturing=not k3l2.is_stream_capturing(st),
        ):
            _launch_work()
    else:
        _launch_work()

    return a_out, state


class WarpspecGraphRunner:
    """Capture-baked CUDA Graph runner matching OPT Q9's exact R0..R3 graph lifecycle.

    Graph nodes per replay:
      1. [R1/R3 only] accessPolicyWindow(state, 64 MiB PERSISTING) baked inside capture
      2. state_read warmup (warms KDA state into L2 / persisting partition)
      3. external event e0
      4. tcgen05 GEMM (+ fused KDA for R2/R3)
      5. external event e1
      6. [R0/R1 only] standalone KDA kernel
      7. external event e2
      8. state_read re-read (measures post-work KDA L2 retention)
      9. external event e3
    """

    def __init__(
        self,
        *,
        mode: str,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        state: torch.Tensor,
        grid_blocks: int = WS_DEFAULT_GRID_SMS,
        read_blocks: int = 1184,
        persist_mb: int = k3l2.B300_DEFAULT_PERSIST_MB,
        kda_decay: float = 0.5,
        kda_neg_gate_scale: float = 0.5,
        kda_seed: int = 0,
        record_timings: bool = True,
        lib: WarpspecLib | None = None,
    ) -> None:
        self.mode = normalize_mode(mode)
        self.regime = mode_to_regime(self.mode)
        self.fused = self.regime >= 2
        self.uses_ef = (self.regime & 1) == 1
        self.uses_persist = self.uses_ef and persist_mb > 0
        self.grid_blocks = int(grid_blocks)
        self.read_blocks = int(read_blocks)
        self.persist_mb = int(persist_mb)
        self.lib = build_or_load_lib() if lib is None else lib

        dev = state.device
        num_tiles = int(b_packed.shape[0])
        num_k_panels = int(b_packed.shape[1])
        a_panel_stride_v4 = 0 if a_packed.shape[0] == 1 else 256
        state_vectors = state.numel() // 4

        self.state = state
        self.a_out = torch.empty((num_tiles, WS_TILE_M, WS_TILE_N), dtype=torch.float32, device=dev)
        self.warm_hashes = torch.empty((self.read_blocks * 8,), dtype=torch.int32, device=dev)
        self.read_hashes = torch.empty((self.read_blocks * 8,), dtype=torch.int32, device=dev)
        self.timings = (
            torch.zeros(
                (self.grid_blocks * WS_TIMERS_PER_BLOCK, ctypes.sizeof(_WsTimingRecord) // 4),
                dtype=torch.int32,
                device=dev,
            )
            if record_timings
            else None
        )

        self.stream = torch.cuda.Stream(device=dev)
        self.e0 = torch.cuda.Event(enable_timing=True)
        self.e1 = torch.cuda.Event(enable_timing=True)
        self.e2 = torch.cuda.Event(enable_timing=True)
        self.e3 = torch.cuda.Event(enable_timing=True)

        # Materialize underlying cudaEvent_t handles prior to graph capture.
        with torch.cuda.stream(self.stream):
            for ev in (self.e0, self.e1, self.e2, self.e3):
                ev.record(self.stream)
        self.stream.synchronize()

        # Pre-capture L2 persisting setup: reserve limit before BeginCapture, never alter inside.
        k3l2.reset_persisting_l2_cache()
        k3l2.clear_window(stream=self.stream, reset_lines=False)
        if self.uses_persist:
            k3l2.prepare_capture_persisting_l2(
                limit_mb=self.persist_mb,
                device=dev.index if dev.index is not None else 0,
                reset_lines=True,
            )

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            if self.uses_persist:
                with k3l2.k3_capture_baked_l2_persist_window(
                    self.state,
                    limit_mb=self.persist_mb,
                    stream=self.stream,
                    clear_on_exit=False,
                    require_capturing=True,
                ):
                    self._capture_body(
                        a_packed=a_packed,
                        b_packed=b_packed,
                        num_tiles=num_tiles,
                        num_k_panels=num_k_panels,
                        a_panel_stride_v4=a_panel_stride_v4,
                        state_vectors=state_vectors,
                        kda_decay=kda_decay,
                        kda_neg_gate_scale=kda_neg_gate_scale,
                        kda_seed=kda_seed,
                    )
            else:
                self._capture_body(
                    a_packed=a_packed,
                    b_packed=b_packed,
                    num_tiles=num_tiles,
                    num_k_panels=num_k_panels,
                    a_panel_stride_v4=a_panel_stride_v4,
                    state_vectors=state_vectors,
                    kda_decay=kda_decay,
                    kda_neg_gate_scale=kda_neg_gate_scale,
                    kda_seed=kda_seed,
                )
        # Clear live stream attribute after capture ends so replays rely strictly on
        # capture-baked graph node attributes (never residual stream state).
        if self.uses_persist:
            k3l2.clear_window(stream=self.stream, reset_lines=False)

    def _capture_body(
        self,
        *,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        num_tiles: int,
        num_k_panels: int,
        a_panel_stride_v4: int,
        state_vectors: int,
        kda_decay: float,
        kda_neg_gate_scale: float,
        kda_seed: int,
    ) -> None:
        self.lib.launch_state_read(
            state=self.state,
            state_vectors=state_vectors,
            warp_hashes=self.warm_hashes,
            read_blocks=self.read_blocks,
            stream=self.stream,
        )
        self.lib.record_external_event(self.e0, self.stream)
        self.lib.launch_gemm_kda(
            a_packed=a_packed,
            b_packed=b_packed,
            state=self.state,
            a_out=self.a_out,
            num_tiles=num_tiles,
            num_k_panels=num_k_panels,
            a_panel_stride_v4=a_panel_stride_v4,
            state_vectors=state_vectors,
            grid_blocks=self.grid_blocks,
            regime=self.regime,
            dtype=a_packed.dtype,
            kda_decay=kda_decay,
            kda_neg_gate_scale=kda_neg_gate_scale,
            kda_seed=kda_seed,
            timings=self.timings,
            stream=self.stream,
        )
        self.lib.record_external_event(self.e1, self.stream)
        if not self.fused:
            self.lib.launch_kda_only(
                state=self.state,
                state_vectors=state_vectors,
                grid_blocks=self.grid_blocks,
                kda_decay=kda_decay,
                kda_neg_gate_scale=kda_neg_gate_scale,
                kda_seed=kda_seed,
                timings=self.timings,
                stream=self.stream,
            )
        self.lib.record_external_event(self.e2, self.stream)
        self.lib.launch_state_read(
            state=self.state,
            state_vectors=state_vectors,
            warp_hashes=self.read_hashes,
            read_blocks=self.read_blocks,
            stream=self.stream,
        )
        self.lib.record_external_event(self.e3, self.stream)

    def replay(self, *, reset_state_from: torch.Tensor | None = None) -> None:
        with torch.cuda.stream(self.stream):
            if reset_state_from is not None:
                self.state.copy_(reset_state_from, non_blocking=True)
            if self.timings is not None:
                self.timings.zero_()
            self.graph.replay()
        self.stream.synchronize()

    def elapsed_us(self) -> dict[str, float]:
        wall_us = float(self.e0.elapsed_time(self.e2)) * 1000.0
        reread_us = float(self.e2.elapsed_time(self.e3)) * 1000.0
        tensor_us = 0.0 if self.fused else float(self.e0.elapsed_time(self.e1)) * 1000.0
        kda_us = 0.0 if self.fused else float(self.e1.elapsed_time(self.e2)) * 1000.0
        return {
            "tensor_us": tensor_us,
            "kda_us": kda_us,
            "wall_us": wall_us,
            "reread_us": reread_us,
        }
