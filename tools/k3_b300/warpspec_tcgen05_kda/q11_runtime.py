"""PyTorch / CUDA runtime for B300 (sm_103a) OPT Q11 multi-split warp-specialized tcgen05 + B1/B2.

Materializes all four winning OPT Q11 regimes on NVIDIA B300 SXM6 AC (sm_103a, 148 SMs):
  - K=7168, B1 (KDA/MUFU):      4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs) -> R2-normal
  - K=7168, B2 (FP4/INT4 deq):  4+4 (CTA256, 256 TMEM cols, 65616 B SMEM, 107 regs) -> R2-normal
  - K=3584, B1 (KDA/MUFU):      4+4 (CTA256, 256 TMEM cols, 65616 B SMEM,  95 regs) -> R2-normal
  - K=3584, B2 (FP4/INT4 deq):  4+8 (CTA384, 256 TMEM cols, 65616 B SMEM, 107 regs) -> R2-normal

Supports both FP16 and BF16 tcgen05 inputs, shape-aware warp-split routing via
`select_q11_warpspec_config`, default R2-normal execution, opt-in R3 (`LDG.E.EF.128` +
capture-baked 64 MiB L2 persist via `tools/k3_b300/l2_persist_k3.py`), and strictly disabled
`CCTL.E.PF2` on `sm_103a`.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

_THIS_DIR = Path(__file__).resolve().parent
_K3_B300_DIR = _THIS_DIR.parent
if str(_K3_B300_DIR) not in sys.path:
    sys.path.insert(0, str(_K3_B300_DIR))

import l2_persist_k3 as k3l2  # noqa: E402
from .q11_cubit_sched import (  # noqa: E402
    Q11_CUBIT_MIN_SM,
    build_cubit_scheduled_shared_lib,
    compute_cubit_sched_cache_tag,
    decide_q11_cubit_sched,
    is_q11_cubit_sched_requested,
)
from .q11_policy import (  # noqa: E402
    Q11_SPLIT_GEOMETRIES,
    Q11WarpspecConfig,
    WS_Q11_KIND_B1_KDA_MUFU,
    WS_Q11_KIND_B2_DEQUANT,
    WS_Q11_REGIME_R0_SEP_NORMAL,
    WS_Q11_REGIME_R3_FUSED_EF,
    q11_kind_to_id,
    q11_regime_to_id,
    q11_split_to_id,
    select_q11_warpspec_config,
)
from .runtime import (  # noqa: E402
    ENV_CACHE_DIR,
    WS_DEFAULT_GRID_SMS,
    WS_DTYPE_BF16,
    WS_TILE_K,
    WS_TILE_M,
    WS_TILE_N,
    dtype_to_id,
    find_nvcc,
    pack_b_for_tcgen05,
)

_Q11_LIB_CACHE: dict[str, "Q11WarpspecLib"] = {}


class _WsQ11TimingRecord(ctypes.Structure):
    _fields_ = [
        ("start", ctypes.c_uint64),
        ("end", ctypes.c_uint64),
        ("cycles", ctypes.c_uint64),
        ("smid", ctypes.c_uint32),
        ("warp", ctypes.c_uint32),
        ("block", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _WsQ11Params(ctypes.Structure):
    _fields_ = [
        ("a_input", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("state", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("packed_fp4", ctypes.c_void_p),
        ("packed_int4", ctypes.c_void_p),
        ("packed_scales", ctypes.c_void_p),
        ("dequant_out", ctypes.c_void_p),
        ("a_out", ctypes.c_void_p),
        ("timings", ctypes.c_void_p),
        ("num_tiles", ctypes.c_int32),
        ("num_k_panels", ctypes.c_int32),
        ("num_weight_panels", ctypes.c_int32),
        ("a_panel_stride_v4", ctypes.c_int32),
        ("state_vectors", ctypes.c_int32),
        ("packed_words", ctypes.c_int32),
        ("grid_blocks", ctypes.c_int32),
        ("split", ctypes.c_int32),
        ("consumer_kind", ctypes.c_int32),
        ("regime", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("kda_seed", ctypes.c_uint32),
    ]


class _WsQ11KernelStats(ctypes.Structure):
    _fields_ = [
        ("registers", ctypes.c_int32),
        ("local_bytes", ctypes.c_int32),
        ("shared_bytes", ctypes.c_int32),
        ("active_blocks_per_sm", ctypes.c_int32),
        ("tmem_columns", ctypes.c_int32),
        ("cta_threads", ctypes.c_int32),
        ("tensor_warps", ctypes.c_int32),
        ("consumer_warps", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class Q11KernelResourceInfo:
    split: str
    consumer_kind: str
    regime: str
    dtype: str
    registers: int
    local_bytes: int
    shared_bytes: int
    active_blocks_per_sm: int
    tmem_columns: int
    cta_threads: int
    tensor_warps: int
    consumer_warps: int


def _q11_source_digest() -> str:
    h = hashlib.sha256()
    for name in ("warpspec_tcgen05_q11.cuh", "warpspec_tcgen05_q11.cu"):
        h.update(name.encode("utf-8"))
        h.update((_THIS_DIR / name).read_bytes())
    h.update(b"compute_103a:sm_103a:O3:std=c++17:q11:v1")
    return h.hexdigest()[:16]


class Q11WarpspecLib:
    """Thin ctypes wrapper around libwarpspec_tcgen05_q11.so (zero PyTorch C++ ABI coupling)."""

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

        self._cdll.ws_q11_launch_gemm.argtypes = [ctypes.POINTER(_WsQ11Params), ctypes.c_void_p]
        self._cdll.ws_q11_launch_gemm.restype = ctypes.c_int

        self._cdll.ws_q11_launch_consumer_only.argtypes = [
            ctypes.POINTER(_WsQ11Params),
            ctypes.c_void_p,
        ]
        self._cdll.ws_q11_launch_consumer_only.restype = ctypes.c_int

        self._cdll.ws_q11_mufu_probe.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._cdll.ws_q11_mufu_probe.restype = ctypes.c_int

        self._cdll.ws_q11_launch_state_read.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self._cdll.ws_q11_launch_state_read.restype = ctypes.c_int

        self._cdll.ws_q11_query_kernel_stats.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_WsQ11KernelStats),
        ]
        self._cdll.ws_q11_query_kernel_stats.restype = ctypes.c_int

        self._cdll.ws_q11_query_consumer_stats.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(_WsQ11KernelStats),
        ]
        self._cdll.ws_q11_query_consumer_stats.restype = ctypes.c_int

        self._cdll.ws_q11_event_record_external.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._cdll.ws_q11_event_record_external.restype = ctypes.c_int

    @staticmethod
    def _chk(rc: int, what: str) -> None:
        if rc != 0:
            raise RuntimeError(f"warpspec_q11: {what} failed (cudaError_t={rc})")

    @property
    def ptxas_log(self) -> str:
        return self.ptxas_log_path.read_text(encoding="utf-8") if self.ptxas_log_path.is_file() else ""

    def query_kernel_stats(
        self,
        split: str,
        consumer_kind: str,
        regime: str,
        dtype: torch.dtype = torch.float16,
    ) -> Q11KernelResourceInfo:
        st = _WsQ11KernelStats()
        did = dtype_to_id(dtype)
        self._chk(
            self._cdll.ws_q11_query_kernel_stats(
                q11_split_to_id(split),
                q11_kind_to_id(consumer_kind),
                q11_regime_to_id(regime),
                did,
                ctypes.byref(st),
            ),
            "ws_q11_query_kernel_stats",
        )
        return Q11KernelResourceInfo(
            split=split,
            consumer_kind=consumer_kind,
            regime=regime,
            dtype="bf16" if did == WS_DTYPE_BF16 else "fp16",
            registers=int(st.registers),
            local_bytes=int(st.local_bytes),
            shared_bytes=int(st.shared_bytes),
            active_blocks_per_sm=int(st.active_blocks_per_sm),
            tmem_columns=int(st.tmem_columns),
            cta_threads=int(st.cta_threads),
            tensor_warps=int(st.tensor_warps),
            consumer_warps=int(st.consumer_warps),
        )

    def query_consumer_stats(self, split: str, consumer_kind: str) -> Q11KernelResourceInfo:
        st = _WsQ11KernelStats()
        self._chk(
            self._cdll.ws_q11_query_consumer_stats(
                q11_split_to_id(split),
                q11_kind_to_id(consumer_kind),
                ctypes.byref(st),
            ),
            "ws_q11_query_consumer_stats",
        )
        return Q11KernelResourceInfo(
            split=split,
            consumer_kind=consumer_kind,
            regime="r0_standalone_b",
            dtype="fp32/fp16",
            registers=int(st.registers),
            local_bytes=int(st.local_bytes),
            shared_bytes=int(st.shared_bytes),
            active_blocks_per_sm=int(st.active_blocks_per_sm),
            tmem_columns=int(st.tmem_columns),
            cta_threads=int(st.cta_threads),
            tensor_warps=int(st.tensor_warps),
            consumer_warps=int(st.consumer_warps),
        )

    def run_mufu_probe(
        self,
        *,
        device: torch.device | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        """Execute the 256-cell Q8.8 hardware MUFU (ex2/rcp) sigmoid probe on device."""
        dev = torch.device("cuda") if device is None else device
        st = torch.cuda.current_stream(dev) if stream is None else stream
        out = torch.empty((256,), dtype=torch.int32, device=dev)
        self._chk(
            self._cdll.ws_q11_mufu_probe(
                ctypes.c_void_p(int(out.data_ptr())),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_q11_mufu_probe",
        )
        return out

    def _build_params(
        self,
        *,
        a_packed: torch.Tensor | None,
        b_packed: torch.Tensor | None,
        state: torch.Tensor | None,
        gate: torch.Tensor | None,
        packed_fp4: torch.Tensor | None,
        packed_int4: torch.Tensor | None,
        packed_scales: torch.Tensor | None,
        dequant_out: torch.Tensor | None,
        a_out: torch.Tensor | None,
        num_tiles: int,
        num_k_panels: int,
        num_weight_panels: int,
        a_panel_stride_v4: int,
        state_vectors: int,
        packed_words: int,
        grid_blocks: int,
        split_id: int,
        consumer_kind_id: int,
        regime_id: int,
        dtype: torch.dtype,
        kda_seed: int,
        timings: torch.Tensor | None,
    ) -> _WsQ11Params:
        return _WsQ11Params(
            a_input=ctypes.c_void_p(int(a_packed.data_ptr()) if a_packed is not None else 0),
            weights=ctypes.c_void_p(int(b_packed.data_ptr()) if b_packed is not None else 0),
            state=ctypes.c_void_p(int(state.data_ptr()) if state is not None else 0),
            gate=ctypes.c_void_p(int(gate.data_ptr()) if gate is not None else 0),
            packed_fp4=ctypes.c_void_p(int(packed_fp4.data_ptr()) if packed_fp4 is not None else 0),
            packed_int4=ctypes.c_void_p(int(packed_int4.data_ptr()) if packed_int4 is not None else 0),
            packed_scales=ctypes.c_void_p(
                int(packed_scales.data_ptr()) if packed_scales is not None else 0
            ),
            dequant_out=ctypes.c_void_p(
                int(dequant_out.data_ptr()) if dequant_out is not None else 0
            ),
            a_out=ctypes.c_void_p(int(a_out.data_ptr()) if a_out is not None else 0),
            timings=ctypes.c_void_p(int(timings.data_ptr()) if timings is not None else 0),
            num_tiles=int(num_tiles),
            num_k_panels=int(num_k_panels),
            num_weight_panels=int(num_weight_panels),
            a_panel_stride_v4=int(a_panel_stride_v4),
            state_vectors=int(state_vectors),
            packed_words=int(packed_words),
            grid_blocks=int(grid_blocks),
            split=int(split_id),
            consumer_kind=int(consumer_kind_id),
            regime=int(regime_id),
            dtype=dtype_to_id(dtype),
            kda_seed=int(kda_seed),
        )

    def launch_gemm(
        self,
        *,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        state: torch.Tensor | None,
        a_out: torch.Tensor,
        num_tiles: int,
        num_k_panels: int,
        num_weight_panels: int,
        a_panel_stride_v4: int,
        state_vectors: int,
        grid_blocks: int,
        split_id: int,
        consumer_kind_id: int,
        regime_id: int,
        dtype: torch.dtype,
        gate: torch.Tensor | None = None,
        packed_fp4: torch.Tensor | None = None,
        packed_int4: torch.Tensor | None = None,
        packed_scales: torch.Tensor | None = None,
        dequant_out: torch.Tensor | None = None,
        packed_words: int = 0,
        kda_seed: int = 0,
        timings: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        params = self._build_params(
            a_packed=a_packed,
            b_packed=b_packed,
            state=state,
            gate=gate,
            packed_fp4=packed_fp4,
            packed_int4=packed_int4,
            packed_scales=packed_scales,
            dequant_out=dequant_out,
            a_out=a_out,
            num_tiles=num_tiles,
            num_k_panels=num_k_panels,
            num_weight_panels=num_weight_panels,
            a_panel_stride_v4=a_panel_stride_v4,
            state_vectors=state_vectors,
            packed_words=packed_words,
            grid_blocks=grid_blocks,
            split_id=split_id,
            consumer_kind_id=consumer_kind_id,
            regime_id=regime_id,
            dtype=dtype,
            kda_seed=kda_seed,
            timings=timings,
        )
        self._chk(
            self._cdll.ws_q11_launch_gemm(ctypes.byref(params), ctypes.c_void_p(int(st.cuda_stream))),
            "ws_q11_launch_gemm",
        )

    def launch_consumer_only(
        self,
        *,
        state: torch.Tensor,
        state_vectors: int,
        grid_blocks: int,
        split_id: int,
        consumer_kind_id: int,
        gate: torch.Tensor | None = None,
        packed_fp4: torch.Tensor | None = None,
        packed_int4: torch.Tensor | None = None,
        packed_scales: torch.Tensor | None = None,
        dequant_out: torch.Tensor | None = None,
        packed_words: int = 0,
        kda_seed: int = 0,
        timings: torch.Tensor | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        st = torch.cuda.current_stream() if stream is None else stream
        params = self._build_params(
            a_packed=None,
            b_packed=None,
            state=state,
            gate=gate,
            packed_fp4=packed_fp4,
            packed_int4=packed_int4,
            packed_scales=packed_scales,
            dequant_out=dequant_out,
            a_out=None,
            num_tiles=0,
            num_k_panels=0,
            num_weight_panels=1,
            a_panel_stride_v4=0,
            state_vectors=state_vectors,
            packed_words=packed_words,
            grid_blocks=grid_blocks,
            split_id=split_id,
            consumer_kind_id=consumer_kind_id,
            regime_id=WS_Q11_REGIME_R0_SEP_NORMAL,
            dtype=torch.float16,
            kda_seed=kda_seed,
            timings=timings,
        )
        self._chk(
            self._cdll.ws_q11_launch_consumer_only(
                ctypes.byref(params), ctypes.c_void_p(int(st.cuda_stream))
            ),
            "ws_q11_launch_consumer_only",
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
            self._cdll.ws_q11_launch_state_read(
                ctypes.c_void_p(int(state.data_ptr())),
                int(state_vectors),
                ctypes.c_void_p(int(warp_hashes.data_ptr())),
                int(read_blocks),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_q11_launch_state_read",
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
                "warpspec_q11: torch.cuda.Event has null handle; "
                "record() it once before CUDA Graph capture to materialize cudaEvent_t."
            )
        self._chk(
            self._cdll.ws_q11_event_record_external(
                ctypes.c_void_p(ev_ptr),
                ctypes.c_void_p(int(st.cuda_stream)),
            ),
            "ws_q11_event_record_external",
        )


def build_or_load_q11_lib(
    *,
    cache_dir: str | Path | None = None,
    nvcc_path: str | None = None,
    force_rebuild: bool = False,
) -> Q11WarpspecLib:
    """Compile (if needed) and load the sm_103a Q11 multi-split shared library.

    Default OFF for cubit scheduling (`VLLM_MOET_Q11_CUBIT_SCHED` unset -> zero-overhead stock build).
    When opted in (`VLLM_MOET_Q11_CUBIT_SCHED=1`), builds and caches a separate `.so` embedding the
    verified native Rust `cubit`-scheduled `sm_103a` cubin (fail-closed fallback to stock `.so`).
    """
    digest = _q11_source_digest()
    sched_decision = decide_q11_cubit_sched(sm_arch=Q11_CUBIT_MIN_SM) if is_q11_cubit_sched_requested() else None
    sched_tag = compute_cubit_sched_cache_tag(sched_decision) if (sched_decision and sched_decision.enabled) else "stock"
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
    so_path = base_dir / f"libwarpspec_tcgen05_q11_{digest}{suffix}.so"
    ptxas_path = base_dir / f"libwarpspec_tcgen05_q11_{digest}{suffix}.ptxas.log"
    meta_path = base_dir / f"libwarpspec_tcgen05_q11_{digest}{suffix}.cubit.json"
    cache_key = str(so_path)

    if not force_rebuild and cache_key in _Q11_LIB_CACHE and so_path.is_file():
        return _Q11_LIB_CACHE[cache_key]

    sched_info: dict[str, object] = {"applied": False, "reason": "stock"}
    if force_rebuild or not so_path.is_file():
        nvcc = nvcc_path or find_nvcc()
        cu_file = _THIS_DIR / "warpspec_tcgen05_q11.cu"
        with tempfile.NamedTemporaryFile(
            dir=str(base_dir), prefix=".tmp_wsq11_", suffix=".so", delete=False
        ) as tf:
            tmp_so = Path(tf.name)
        if sched_decision is not None and sched_decision.enabled:
            try:
                sched_info = build_cubit_scheduled_shared_lib(
                    cu_file=cu_file,
                    include_dir=_THIS_DIR,
                    nvcc_path=nvcc,
                    nvcc_extra_flags=(),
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
                    f"warpspec_q11: nvcc compilation failed (rc={proc.returncode}):\n"
                    f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            ptxas_text = (proc.stderr or "") + (proc.stdout or "")
            ptxas_path.write_text(ptxas_text, encoding="utf-8")
            os.replace(tmp_so, so_path)
    elif meta_path.is_file():
        import json as _json
        sched_info = _json.loads(meta_path.read_text(encoding="utf-8"))

    lib = Q11WarpspecLib(so_path, ptxas_path, cubit_sched_info=sched_info)
    _Q11_LIB_CACHE[cache_key] = lib
    return lib


def pack_b_two_panel_for_tcgen05(panel0: torch.Tensor, panel1: torch.Tensor) -> torch.Tensor:
    """Pack two [num_tiles, 64, K] B panels into [2, num_tiles, K//16, 2, 64, 8] layout."""
    p0 = pack_b_for_tcgen05(panel0)
    p1 = pack_b_for_tcgen05(panel1)
    if p0.shape != p1.shape or p0.dtype != p1.dtype:
        raise ValueError(f"pack_b_two_panel_for_tcgen05: panel mismatch {p0.shape}/{p1.shape}")
    return torch.stack([p0, p1], dim=0).contiguous()


def _parse_b_packed_layout(b_packed: torch.Tensor) -> tuple[int, int, int]:
    """Return (num_weight_panels, num_tiles, num_k_panels) for 5D or 6D packed weights."""
    if b_packed.ndim == 5 and b_packed.shape[2:] == (2, WS_TILE_N, 8):
        return 1, int(b_packed.shape[0]), int(b_packed.shape[1])
    if b_packed.ndim == 6 and b_packed.shape[0] in (1, 2) and b_packed.shape[3:] == (2, WS_TILE_N, 8):
        return int(b_packed.shape[0]), int(b_packed.shape[1]), int(b_packed.shape[2])
    raise ValueError(
        f"warpspec_q11: invalid b_packed shape {tuple(b_packed.shape)}; expected "
        "[num_tiles, num_k_panels, 2, 64, 8] or [2, num_tiles, num_k_panels, 2, 64, 8]"
    )


def _validate_q11_tensors(
    *,
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    state: torch.Tensor,
    consumer_kind_id: int,
    gate: torch.Tensor | None,
    packed_fp4: torch.Tensor | None,
    packed_int4: torch.Tensor | None,
    packed_scales: torch.Tensor | None,
    dequant_out: torch.Tensor | None,
) -> tuple[int, int, int, int, int, int, torch.Tensor | None]:
    if not (a_packed.is_cuda and b_packed.is_cuda and state.is_cuda):
        raise ValueError("warpspec_q11: a_packed, b_packed, and state must be on CUDA")
    if a_packed.dtype != b_packed.dtype:
        raise ValueError(f"dtype mismatch: a_packed={a_packed.dtype}, b_packed={b_packed.dtype}")
    dtype_to_id(a_packed.dtype)
    if state.dtype != torch.float32 or state.numel() % 4 != 0:
        raise ValueError("state must be contiguous float32 with numel divisible by 4")
    if not (a_packed.is_contiguous() and b_packed.is_contiguous() and state.is_contiguous()):
        raise ValueError("a_packed, b_packed, and state must be contiguous")
    if a_packed.ndim != 4 or a_packed.shape[1:] != (2, WS_TILE_M, 8):
        raise ValueError(f"invalid a_packed shape {tuple(a_packed.shape)}")

    num_weight_panels, num_tiles, num_k_panels = _parse_b_packed_layout(b_packed)
    if a_packed.shape[0] == 1:
        a_panel_stride_v4 = 0
    elif a_packed.shape[0] == num_k_panels:
        a_panel_stride_v4 = 256
    else:
        raise ValueError(
            f"a_packed panels ({a_packed.shape[0]}) must be 1 (periodic) or match b_packed ({num_k_panels})"
        )

    state_vectors = state.numel() // 4
    packed_words = 0

    if consumer_kind_id == WS_Q11_KIND_B1_KDA_MUFU:
        if gate is None or not gate.is_cuda or not gate.is_contiguous():
            raise ValueError("warpspec_q11 B1 requires contiguous CUDA float32 gate tensor")
        if gate.dtype != torch.float32 or gate.numel() != state.numel():
            raise ValueError(
                f"warpspec_q11 B1 gate must be float32 with {state.numel()} elements, "
                f"got {gate.dtype} with {gate.numel()}"
            )
    else:
        if packed_fp4 is None or packed_int4 is None or packed_scales is None:
            raise ValueError(
                "warpspec_q11 B2 requires packed_fp4, packed_int4, and packed_scales CUDA tensors"
            )
        for name, t in (
            ("packed_fp4", packed_fp4),
            ("packed_int4", packed_int4),
            ("packed_scales", packed_scales),
        ):
            if not t.is_cuda or not t.is_contiguous() or t.element_size() != 4:
                raise ValueError(f"warpspec_q11 B2 {name} must be contiguous 32-bit CUDA tensor")
        packed_words = int(packed_fp4.numel())
        if packed_words % 4 != 0:
            raise ValueError(f"packed_fp4 numel ({packed_words}) must be divisible by 4")
        if int(packed_int4.numel()) != packed_words:
            raise ValueError("packed_int4 numel must match packed_fp4")
        if int(packed_scales.numel()) != packed_words // 4:
            raise ValueError("packed_scales numel must equal packed_words // 4")
        expected_halves = 2 * 8 * packed_words
        if dequant_out is None:
            dequant_out = torch.empty(
                (expected_halves,), dtype=torch.float16, device=a_packed.device
            )
        else:
            if (
                not dequant_out.is_cuda
                or not dequant_out.is_contiguous()
                or dequant_out.dtype != torch.float16
                or dequant_out.numel() != expected_halves
            ):
                raise ValueError(
                    f"dequant_out must be contiguous CUDA float16 with {expected_halves} elements"
                )

    return (
        num_weight_panels,
        num_tiles,
        num_k_panels,
        a_panel_stride_v4,
        state_vectors,
        packed_words,
        dequant_out,
    )


def run_q11_warpspec(
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    state: torch.Tensor,
    *,
    consumer_kind: str | int = "b1",
    gate: torch.Tensor | None = None,
    packed_fp4: torch.Tensor | None = None,
    packed_int4: torch.Tensor | None = None,
    packed_scales: torch.Tensor | None = None,
    dequant_out: torch.Tensor | None = None,
    a_out: torch.Tensor | None = None,
    regime: str | int | None = None,
    split: str | int | None = None,
    grid_blocks: int = WS_DEFAULT_GRID_SMS,
    persist_mb: int | None = None,
    kda_seed: int = 0,
    timings: torch.Tensor | None = None,
    stream: torch.cuda.Stream | None = None,
    lib: Q11WarpspecLib | None = None,
    strict_capture_guard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, Q11WarpspecConfig]:
    """Shape-aware Q11 dispatcher for tcgen05 GEMM + B1 (KDA/MUFU) or B2 (FP4/INT4 dequant).

    Automatically selects the winning B300 warp split (`4+4` for K=7168 B1/B2 & K=3584 B1;
    `4+8` for K=3584 B2), defaults to `R2-normal` (`LDG.E.128`), supports opt-in `R3`
    (`LDG.E.EF.128` + capture-baked 64 MiB L2 persist), and enforces `CCTL.E.PF2=OFF`.
    """
    _, num_tiles_peek, num_k_panels_peek = _parse_b_packed_layout(b_packed)
    k_dim = num_k_panels_peek * WS_TILE_K
    cfg = select_q11_warpspec_config(
        k=k_dim,
        consumer_kind=consumer_kind,
        regime=regime,
        split=split,
        persist_mb=persist_mb,
        compute_capability=k3l2.B300_COMPUTE_CAPABILITY,
    )

    (
        num_weight_panels,
        num_tiles,
        num_k_panels,
        a_panel_stride_v4,
        state_vectors,
        packed_words,
        dequant_out,
    ) = _validate_q11_tensors(
        a_packed=a_packed,
        b_packed=b_packed,
        state=state,
        consumer_kind_id=cfg.consumer_kind_id,
        gate=gate,
        packed_fp4=packed_fp4,
        packed_int4=packed_int4,
        packed_scales=packed_scales,
        dequant_out=dequant_out,
    )

    if a_out is None:
        a_out = torch.empty((num_tiles, WS_TILE_M, WS_TILE_N), dtype=torch.float32, device=a_packed.device)
    elif tuple(a_out.shape) != (num_tiles, WS_TILE_M, WS_TILE_N) or a_out.dtype != torch.float32:
        raise ValueError(
            f"a_out must have shape {(num_tiles, WS_TILE_M, WS_TILE_N)} and dtype float32"
        )

    ws = build_or_load_q11_lib() if lib is None else lib
    st = torch.cuda.current_stream() if stream is None else stream

    def _launch_work() -> None:
        ws.launch_gemm(
            a_packed=a_packed,
            b_packed=b_packed,
            state=state,
            gate=gate,
            packed_fp4=packed_fp4,
            packed_int4=packed_int4,
            packed_scales=packed_scales,
            dequant_out=dequant_out,
            a_out=a_out,
            num_tiles=num_tiles,
            num_k_panels=num_k_panels,
            num_weight_panels=num_weight_panels,
            a_panel_stride_v4=a_panel_stride_v4,
            state_vectors=state_vectors,
            packed_words=packed_words,
            grid_blocks=grid_blocks,
            split_id=cfg.split_id,
            consumer_kind_id=cfg.consumer_kind_id,
            regime_id=cfg.regime_id,
            dtype=a_packed.dtype,
            kda_seed=kda_seed,
            timings=timings,
            stream=st,
        )
        if not cfg.fused:
            ws.launch_consumer_only(
                state=state,
                gate=gate,
                packed_fp4=packed_fp4,
                packed_int4=packed_int4,
                packed_scales=packed_scales,
                dequant_out=dequant_out,
                state_vectors=state_vectors,
                packed_words=packed_words,
                grid_blocks=grid_blocks,
                split_id=cfg.split_id,
                consumer_kind_id=cfg.consumer_kind_id,
                kda_seed=kda_seed,
                timings=timings,
                stream=st,
            )

    if cfg.regime_id == WS_Q11_REGIME_R3_FUSED_EF and cfg.l2_persist_mb > 0:
        with k3l2.k3_capture_baked_l2_persist_window(
            state,
            limit_mb=cfg.l2_persist_mb,
            stream=st,
            clear_on_exit=True,
            require_capturing=strict_capture_guard,
            warn_on_non_capturing=not k3l2.is_stream_capturing(st),
        ):
            _launch_work()
    else:
        _launch_work()

    return a_out, state, dequant_out, cfg


class Q11GraphRunner:
    """Capture-baked CUDA Graph runner for OPT Q11 R0 / R2 / R3 across 2+2, 4+4, and 4+8 splits.

    Graph nodes per replay:
      1. [R3 only] accessPolicyWindow(state, 64 MiB PERSISTING) baked inside capture
      2. state_read warmup (warms 64 MiB resident state into L2)
      3. external event e0
      4. tcgen05 GEMM (+ fused B1/B2 for R2/R3)
      5. external event e1
      6. [R0 only] standalone B1 or B2 consumer kernel
      7. external event e2
      8. state_read re-read (measures post-work resident state L2 retention)
      9. external event e3
    """

    def __init__(
        self,
        *,
        consumer_kind: str | int,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        state: torch.Tensor,
        gate: torch.Tensor | None = None,
        packed_fp4: torch.Tensor | None = None,
        packed_int4: torch.Tensor | None = None,
        packed_scales: torch.Tensor | None = None,
        regime: str | int | None = None,
        split: str | int | None = None,
        grid_blocks: int = WS_DEFAULT_GRID_SMS,
        read_blocks: int = 1184,
        persist_mb: int | None = None,
        kda_seed: int = 0,
        record_timings: bool = True,
        lib: Q11WarpspecLib | None = None,
    ) -> None:
        _, num_tiles_peek, num_k_panels_peek = _parse_b_packed_layout(b_packed)
        self.config = select_q11_warpspec_config(
            k=num_k_panels_peek * WS_TILE_K,
            consumer_kind=consumer_kind,
            regime=regime,
            split=split,
            persist_mb=persist_mb,
            compute_capability=k3l2.B300_COMPUTE_CAPABILITY,
        )
        (
            num_weight_panels,
            num_tiles,
            num_k_panels,
            a_panel_stride_v4,
            state_vectors,
            packed_words,
            dequant_out,
        ) = _validate_q11_tensors(
            a_packed=a_packed,
            b_packed=b_packed,
            state=state,
            consumer_kind_id=self.config.consumer_kind_id,
            gate=gate,
            packed_fp4=packed_fp4,
            packed_int4=packed_int4,
            packed_scales=packed_scales,
            dequant_out=None,
        )

        self.grid_blocks = int(grid_blocks)
        self.read_blocks = int(read_blocks)
        self.uses_persist = self.config.use_ldg_ef and self.config.l2_persist_mb > 0
        self.lib = build_or_load_q11_lib() if lib is None else lib

        dev = state.device
        geom = Q11_SPLIT_GEOMETRIES[self.config.split]
        self.timer_records_per_block = geom.timer_records_per_block
        self.state = state
        self.a_out = torch.empty((num_tiles, WS_TILE_M, WS_TILE_N), dtype=torch.float32, device=dev)
        self.dequant_out = dequant_out
        self.warm_hashes = torch.empty((self.read_blocks * 8,), dtype=torch.int32, device=dev)
        self.read_hashes = torch.empty((self.read_blocks * 8,), dtype=torch.int32, device=dev)
        self.timings = (
            torch.zeros(
                (self.grid_blocks * self.timer_records_per_block, ctypes.sizeof(_WsQ11TimingRecord) // 4),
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

        with torch.cuda.stream(self.stream):
            for ev in (self.e0, self.e1, self.e2, self.e3):
                ev.record(self.stream)
        self.stream.synchronize()

        k3l2.reset_persisting_l2_cache()
        k3l2.clear_window(stream=self.stream, reset_lines=False)
        if self.uses_persist:
            k3l2.prepare_capture_persisting_l2(
                limit_mb=self.config.l2_persist_mb,
                device=dev.index if dev.index is not None else 0,
                reset_lines=True,
            )

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            if self.uses_persist:
                with k3l2.k3_capture_baked_l2_persist_window(
                    self.state,
                    limit_mb=self.config.l2_persist_mb,
                    stream=self.stream,
                    clear_on_exit=False,
                    require_capturing=True,
                ):
                    self._capture_body(
                        a_packed=a_packed,
                        b_packed=b_packed,
                        gate=gate,
                        packed_fp4=packed_fp4,
                        packed_int4=packed_int4,
                        packed_scales=packed_scales,
                        num_tiles=num_tiles,
                        num_k_panels=num_k_panels,
                        num_weight_panels=num_weight_panels,
                        a_panel_stride_v4=a_panel_stride_v4,
                        state_vectors=state_vectors,
                        packed_words=packed_words,
                        kda_seed=kda_seed,
                    )
            else:
                self._capture_body(
                    a_packed=a_packed,
                    b_packed=b_packed,
                    gate=gate,
                    packed_fp4=packed_fp4,
                    packed_int4=packed_int4,
                    packed_scales=packed_scales,
                    num_tiles=num_tiles,
                    num_k_panels=num_k_panels,
                    num_weight_panels=num_weight_panels,
                    a_panel_stride_v4=a_panel_stride_v4,
                    state_vectors=state_vectors,
                    packed_words=packed_words,
                    kda_seed=kda_seed,
                )
        if self.uses_persist:
            k3l2.clear_window(stream=self.stream, reset_lines=False)

    def _capture_body(
        self,
        *,
        a_packed: torch.Tensor,
        b_packed: torch.Tensor,
        gate: torch.Tensor | None,
        packed_fp4: torch.Tensor | None,
        packed_int4: torch.Tensor | None,
        packed_scales: torch.Tensor | None,
        num_tiles: int,
        num_k_panels: int,
        num_weight_panels: int,
        a_panel_stride_v4: int,
        state_vectors: int,
        packed_words: int,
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
        self.lib.launch_gemm(
            a_packed=a_packed,
            b_packed=b_packed,
            state=self.state,
            gate=gate,
            packed_fp4=packed_fp4,
            packed_int4=packed_int4,
            packed_scales=packed_scales,
            dequant_out=self.dequant_out,
            a_out=self.a_out,
            num_tiles=num_tiles,
            num_k_panels=num_k_panels,
            num_weight_panels=num_weight_panels,
            a_panel_stride_v4=a_panel_stride_v4,
            state_vectors=state_vectors,
            packed_words=packed_words,
            grid_blocks=self.grid_blocks,
            split_id=self.config.split_id,
            consumer_kind_id=self.config.consumer_kind_id,
            regime_id=self.config.regime_id,
            dtype=a_packed.dtype,
            kda_seed=kda_seed,
            timings=self.timings,
            stream=self.stream,
        )
        self.lib.record_external_event(self.e1, self.stream)
        if not self.config.fused:
            self.lib.launch_consumer_only(
                state=self.state,
                gate=gate,
                packed_fp4=packed_fp4,
                packed_int4=packed_int4,
                packed_scales=packed_scales,
                dequant_out=self.dequant_out,
                state_vectors=state_vectors,
                packed_words=packed_words,
                grid_blocks=self.grid_blocks,
                split_id=self.config.split_id,
                consumer_kind_id=self.config.consumer_kind_id,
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
        tensor_us = 0.0 if self.config.fused else float(self.e0.elapsed_time(self.e1)) * 1000.0
        consumer_us = 0.0 if self.config.fused else float(self.e1.elapsed_time(self.e2)) * 1000.0
        return {
            "tensor_us": tensor_us,
            "consumer_us": consumer_us,
            "wall_us": wall_us,
            "reread_us": reread_us,
        }
