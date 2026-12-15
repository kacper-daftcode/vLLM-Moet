#!/usr/bin/env python3
"""Wave 2 Integration Hook: Drop-in TieredPersistentExperts adapter for vLLM Kimi-K3.1-Pro on B300.

Matches vLLM r5.2.3's `PersistentExperts` interface (`__init__`, `prepare`, `run`) while
transparently executing mixed-tier `{MXFP4 (4.25), Q3_MX (3.125), Q2_MX (2.125)}` experts
inside ONE persistent B300 `sm_103a` `PRMT`-LUT + `tcgen05` launch (`q3mx_persistent_moe.cu`).

Usage in Wave 2 vLLM integration:
    from tools.k31_sm103_q3mx.persistent_experts_hook import (
        TieredPersistentExperts,
        allocate_tiered_scratch,
    )
    pe = TieredPersistentExperts.from_q3mx_file(
        "/data/models/Kimi-K3.1-Pro-Q3MX-M1/layer_05_rank0.q3mx.safetensors",
        device=torch.device("cuda"),
    )
    scratch = allocate_tiered_scratch(max_tokens=64, device=device)
    pe.prepare(max_batch=8, scratch=scratch, out=out_buf)
    pe.run(x_bf16, topk_ids)
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
CU_SRC = SCRIPT_DIR / "q3mx_persistent_moe.cu"
DEFAULT_SO_PATH = Path("/tmp/q3mx-bench/libq3mx_persistent_moe.so")

E_TOTAL = 896
K_HID = 3584
I_RANK = 384
MAX_UNITS = 1024
MAX_CTAS = 160

_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


class MoeTierParams(ctypes.Structure):
    _fields_ = [
        ("expert_tier", ctypes.c_void_p),
        ("expert_slot", ctypes.c_void_p),
        ("s13_fp4", ctypes.c_void_p),
        ("s2_fp4", ctypes.c_void_p),
        ("fp4_use_4b_scales", ctypes.c_int),
        ("w13_q3", ctypes.c_void_p),
        ("s13_q3", ctypes.c_void_p),
        ("w2_q3", ctypes.c_void_p),
        ("s2_q3", ctypes.c_void_p),
        ("r13_q3_0", ctypes.c_uint32),
        ("r13_q3_1", ctypes.c_uint32),
        ("r2_q3_0", ctypes.c_uint32),
        ("r2_q3_1", ctypes.c_uint32),
        ("s13_q3_lut", ctypes.c_uint32 * 4),
        ("s2_q3_lut", ctypes.c_uint32 * 4),
        ("q3_use_h32", ctypes.c_int),
        ("w13_q2", ctypes.c_void_p),
        ("s13_q2", ctypes.c_void_p),
        ("w2_q2", ctypes.c_void_p),
        ("s2_q2", ctypes.c_void_p),
        ("r13_q2_0", ctypes.c_uint32),
        ("r2_q2_0", ctypes.c_uint32),
        ("s13_q2_lut", ctypes.c_uint32 * 4),
        ("s2_q2_lut", ctypes.c_uint32 * 4),
        ("q2_use_h32", ctypes.c_int),
        ("s13_fp4_lut", ctypes.c_uint32 * 4),
        ("s2_fp4_lut", ctypes.c_uint32 * 4),
        ("X_bf16", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("X_plan", ctypes.c_void_p),
        ("XSF_plan", ctypes.c_void_p),
        ("X_plan_h32", ctypes.c_void_p),
        ("XSF_plan_h32", ctypes.c_void_p),
        ("unit_count", ctypes.c_void_p),
        ("unit_expert", ctypes.c_void_p),
        ("unit_pairs", ctypes.c_void_p),
        ("h_done", ctypes.c_void_p),
        ("call_counter", ctypes.c_void_p),
        ("H_ws", ctypes.c_void_p),
        ("HSF_ws", ctypes.c_void_p),
        ("H_ws_h32", ctypes.c_void_p),
        ("HSF_ws_h32", ctypes.c_void_p),
        ("fc1_partials", ctypes.c_void_p),
        ("fc1_pflag", ctypes.c_void_p),
        ("Out_expanded", ctypes.c_void_p),
        ("T", ctypes.c_int),
    ]


def pack_u32x4(lut16: torch.Tensor) -> ctypes.Array:
    b = lut16.detach().cpu().to(torch.uint8).tolist()
    assert len(b) == 16, f"Expected 16-entry UE8M0 scale LUT, got {len(b)}"
    arr = (ctypes.c_uint32 * 4)()
    for w in range(4):
        arr[w] = b[w * 4] | (b[w * 4 + 1] << 8) | (b[w * 4 + 2] << 16) | (b[w * 4 + 3] << 24)
    return arr


def pack_codebook_regs(cb_u8: torch.Tensor) -> tuple[int, int]:
    b = cb_u8.detach().cpu().to(torch.uint8).tolist()
    r0 = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)
    r1 = (b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24)) if len(b) >= 8 else 0
    return r0, r1


def load_q3mx_lib(so_path: Optional[Path] = None) -> ctypes.CDLL:
    so_path = Path(so_path or os.environ.get("VLLM_K31_Q3MX_SO", "").strip() or DEFAULT_SO_PATH)
    if so_path in _LIB_CACHE:
        return _LIB_CACHE[so_path]
    # Runtime images ship only the prebuilt library. Only the development
    # cache should be recompiled based on the source timestamp.
    if not so_path.is_file() or (
        so_path == DEFAULT_SO_PATH and CU_SRC.is_file() and CU_SRC.stat().st_mtime > so_path.stat().st_mtime
    ):
        if not CU_SRC.is_file():
            raise FileNotFoundError(f"Missing Q3_MX library {so_path} and CUDA source {CU_SRC}")
        so_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "nvcc", "-gencode", "arch=compute_103a,code=sm_103a",
            "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
            str(CU_SRC), "-o", str(so_path), "-lcuda",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    if hasattr(lib, "q3mx_init_kernels"):
        lib.q3mx_init_kernels.argtypes = []
        lib.q3mx_init_kernels.restype = ctypes.c_int
        init_rc = lib.q3mx_init_kernels()
        if init_rc != 0:
            raise RuntimeError(f"q3mx_init_kernels failed with cudaError={init_rc}")
    lib.q3mx_create_fp4_tmaps.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ]
    lib.q3mx_create_fp4_tmaps.restype = ctypes.c_int
    lib.q3mx_moe_run.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.q3mx_moe_run.restype = ctypes.c_int
    if hasattr(lib, "q3mx_publish_latent"):
        lib.q3mx_publish_latent.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.q3mx_publish_latent.restype = ctypes.c_int
    _LIB_CACHE[so_path] = lib
    return lib


def allocate_tiered_scratch(max_tokens: int = 64, device: torch.device | str = "cuda") -> dict[str, torch.Tensor]:
    """Allocate reusable per-device workspace buffers shared across all 92 MoE layers."""
    dev = torch.device(device)
    return {
        "X_plan": torch.empty((max_tokens, K_HID), dtype=torch.uint8, device=dev),
        "XSF_plan": torch.empty((max_tokens, 112), dtype=torch.uint8, device=dev),
        "X_plan_h32": torch.empty((max_tokens, K_HID), dtype=torch.uint8, device=dev),
        "XSF_plan_h32": torch.empty((max_tokens, 112), dtype=torch.uint8, device=dev),
        "unit_count": torch.zeros((1,), dtype=torch.int32, device=dev),
        "unit_expert": torch.empty((MAX_UNITS,), dtype=torch.int32, device=dev),
        "unit_pairs": torch.empty((MAX_UNITS, 8), dtype=torch.int16, device=dev),
        "h_done": torch.zeros((2 * MAX_UNITS,), dtype=torch.int32, device=dev),
        "call_counter": torch.zeros((MAX_CTAS,), dtype=torch.int32, device=dev),
        "H_ws": torch.empty((2 * MAX_UNITS, 3072), dtype=torch.uint8, device=dev),
        "HSF_ws": torch.empty((2 * MAX_UNITS, 128), dtype=torch.uint8, device=dev),
        "H_ws_h32": torch.empty((2 * MAX_UNITS, 3072), dtype=torch.uint8, device=dev),
        "HSF_ws_h32": torch.empty((2 * MAX_UNITS, 128), dtype=torch.uint8, device=dev),
        "fc1_partials": torch.empty((2 * 2 * MAX_CTAS * 8 * 128,), dtype=torch.float32, device=dev),
        "fc1_pflag": torch.zeros((2 * 2 * MAX_CTAS,), dtype=torch.int32, device=dev),
    }


class TieredPersistentExperts:
    """Drop-in Wave 2 adapter mirroring vLLM's PersistentExperts(prepare / run) API."""

    def __init__(
        self,
        expert_tier: torch.Tensor,
        expert_slot: torch.Tensor,
        *,
        w13_fp4: Optional[torch.Tensor] = None,
        s13_fp4: Optional[torch.Tensor] = None,
        w2_fp4: Optional[torch.Tensor] = None,
        s2_fp4: Optional[torch.Tensor] = None,
        fp4_use_4b_scales: bool = False,
        s13_fp4_lut: Optional[torch.Tensor] = None,
        s2_fp4_lut: Optional[torch.Tensor] = None,
        w13_q3_stg: Optional[torch.Tensor] = None,
        w2_q3_stg: Optional[torch.Tensor] = None,
        q3_w13_lut_u8: Optional[torch.Tensor] = None,
        q3_w2_lut_u8: Optional[torch.Tensor] = None,
        q3_s13_lut: Optional[torch.Tensor] = None,
        q3_s2_lut: Optional[torch.Tensor] = None,
        q3_use_h32: bool = False,
        w13_q2_stg: Optional[torch.Tensor] = None,
        w2_q2_stg: Optional[torch.Tensor] = None,
        q2_w13_lut_u8: Optional[torch.Tensor] = None,
        q2_w2_lut_u8: Optional[torch.Tensor] = None,
        q2_s13_lut: Optional[torch.Tensor] = None,
        q2_s2_lut: Optional[torch.Tensor] = None,
        q2_use_h32: bool = True,
        metadata: Optional[dict] = None,
        so_path: Optional[Path] = None,
    ):
        self.device = expert_tier.device
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.lib = load_q3mx_lib(so_path)
        self.metadata = metadata or {}

        self.expert_tier = expert_tier.contiguous()
        self.expert_slot = expert_slot.contiguous()
        self.fp4_use_4b_scales = int(fp4_use_4b_scales)
        has_q3 = w13_q3_stg is not None and w13_q3_stg.numel() > 0
        has_q2 = w13_q2_stg is not None and w13_q2_stg.numel() > 0
        self.q3_use_h32 = int(q3_use_h32) if has_q3 else 0
        self.q2_use_h32 = int(q2_use_h32) if has_q2 else 0

        self._dummy = torch.zeros((1,), dtype=torch.uint8, device=self.device)
        dummy_lut = torch.full((16,), 127, dtype=torch.uint8, device=self.device)

        self.w13_fp4 = w13_fp4.contiguous() if w13_fp4 is not None and w13_fp4.numel() > 0 else self._dummy
        self.s13_fp4 = s13_fp4.contiguous() if s13_fp4 is not None and s13_fp4.numel() > 0 else self._dummy
        self.w2_fp4 = w2_fp4.contiguous() if w2_fp4 is not None and w2_fp4.numel() > 0 else self._dummy
        self.s2_fp4 = s2_fp4.contiguous() if s2_fp4 is not None and s2_fp4.numel() > 0 else self._dummy

        self.w13_q3_stg = w13_q3_stg.contiguous() if w13_q3_stg is not None and w13_q3_stg.numel() > 0 else self._dummy
        self.w2_q3_stg = w2_q3_stg.contiguous() if w2_q3_stg is not None and w2_q3_stg.numel() > 0 else self._dummy
        self.w13_q2_stg = w13_q2_stg.contiguous() if w13_q2_stg is not None and w13_q2_stg.numel() > 0 else self._dummy
        self.w2_q2_stg = w2_q2_stg.contiguous() if w2_q2_stg is not None and w2_q2_stg.numel() > 0 else self._dummy

        self.r13_q3_0, self.r13_q3_1 = pack_codebook_regs(q3_w13_lut_u8) if q3_w13_lut_u8 is not None else (0, 0)
        self.r2_q3_0, self.r2_q3_1 = pack_codebook_regs(q3_w2_lut_u8) if q3_w2_lut_u8 is not None else (0, 0)
        self.r13_q2_0, _ = pack_codebook_regs(q2_w13_lut_u8) if q2_w13_lut_u8 is not None else (0, 0)
        self.r2_q2_0, _ = pack_codebook_regs(q2_w2_lut_u8) if q2_w2_lut_u8 is not None else (0, 0)

        self.s13_q3_lut = pack_u32x4(q3_s13_lut if q3_s13_lut is not None else dummy_lut)
        self.s2_q3_lut = pack_u32x4(q3_s2_lut if q3_s2_lut is not None else dummy_lut)
        self.s13_q2_lut = pack_u32x4(q2_s13_lut if q2_s13_lut is not None else dummy_lut)
        self.s2_q2_lut = pack_u32x4(q2_s2_lut if q2_s2_lut is not None else dummy_lut)
        self.s13_fp4_lut = pack_u32x4(s13_fp4_lut if s13_fp4_lut is not None else dummy_lut)
        self.s2_fp4_lut = pack_u32x4(s2_fp4_lut if s2_fp4_lut is not None else dummy_lut)

        self._m13 = (ctypes.c_ubyte * 128)()
        self._m2_c2 = (ctypes.c_ubyte * 128)()
        self._m2_c1 = (ctypes.c_ubyte * 128)()
        n0 = int(self.w13_fp4.shape[0]) if (w13_fp4 is not None and w13_fp4.numel() > 0) else 0
        if n0 > 0:
            rc = self.lib.q3mx_create_fp4_tmaps(
                ctypes.byref(self._m13),
                ctypes.byref(self._m2_c2),
                ctypes.byref(self._m2_c1),
                ctypes.c_void_p(self.w13_fp4.data_ptr()),
                ctypes.c_void_p(self.w2_fp4.data_ptr()),
                n0,
            )
            if rc != 0:
                raise RuntimeError(f"q3mx_create_fp4_tmaps failed with CUresult={rc}")

        self._scratch: Optional[dict[str, torch.Tensor]] = None
        self._out: Optional[torch.Tensor] = None
        self._max_batch: int = 0

    @classmethod
    def from_q3mx_file(
        cls,
        shard_path: str | Path,
        device: torch.device | str = "cuda",
        so_path: Optional[Path] = None,
    ) -> "TieredPersistentExperts":
        """Load one quantized `(layer, rank)` `.q3mx.safetensors` file directly onto GPU."""
        dev = str(torch.device(device))
        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(shard_path), framework="pt", device=dev) as f:
            raw_meta = f.metadata() or {}
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

        meta = {k: json.loads(v) if (v.startswith("{") or v.startswith("[") or v in ("true", "false") or v.isdigit()) else v
                for k, v in raw_meta.items()}

        return cls(
            expert_tier=tensors["expert_tier"],
            expert_slot=tensors["expert_slot"],
            w13_fp4=tensors.get("w13_fp4"),
            s13_fp4=tensors.get("s13_fp4"),
            w2_fp4=tensors.get("w2_fp4"),
            s2_fp4=tensors.get("s2_fp4"),
            fp4_use_4b_scales=bool(meta.get("fp4_use_4b_scales", False)),
            s13_fp4_lut=tensors.get("s13_fp4_lut"),
            s2_fp4_lut=tensors.get("s2_fp4_lut"),
            w13_q3_stg=tensors.get("w13_q3_stg"),
            w2_q3_stg=tensors.get("w2_q3_stg"),
            q3_w13_lut_u8=tensors.get("q3_w13_lut_u8"),
            q3_w2_lut_u8=tensors.get("q3_w2_lut_u8"),
            q3_s13_lut=tensors.get("q3_s13_lut"),
            q3_s2_lut=tensors.get("q3_s2_lut"),
            q3_use_h32=bool(meta.get("q3_use_h32", False)),
            w13_q2_stg=tensors.get("w13_q2_stg"),
            w2_q2_stg=tensors.get("w2_q2_stg"),
            q2_w13_lut_u8=tensors.get("q2_w13_lut_u8"),
            q2_w2_lut_u8=tensors.get("q2_w2_lut_u8"),
            q2_s13_lut=tensors.get("q2_s13_lut"),
            q2_s2_lut=tensors.get("q2_s2_lut"),
            q2_use_h32=bool(meta.get("q2_use_h32", True)),
            metadata=meta,
            so_path=so_path,
        )

    def vram_bytes(self) -> int:
        total = self.expert_tier.numel() + self.expert_slot.numel() * 4
        for t in (self.w13_fp4, self.s13_fp4, self.w2_fp4, self.s2_fp4,
                  self.w13_q3_stg, self.w2_q3_stg, self.w13_q2_stg, self.w2_q2_stg):
            if t is not self._dummy:
                total += t.numel() * t.element_size()
        return total

    def prepare(
        self,
        max_batch: int,
        scratch: dict[str, torch.Tensor],
        out: torch.Tensor,
    ) -> None:
        """Bind reusable workspace and output buffer (mirrors PersistentExperts.prepare)."""
        self._max_batch = max_batch
        self._scratch = scratch
        self._out = out

    def run(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        grid: Optional[int] = None,
    ) -> torch.Tensor:
        """Execute fused mixed-tier FC1 -> SiTU(4,25) -> FC2 into `[T*16, 3584]` BF16."""
        assert self._scratch is not None, "Call prepare(max_batch, scratch, out) before run()"
        out_buf = out if out is not None else self._out
        assert out_buf is not None
        T = int(x_bf16.shape[0])
        ws = self._scratch

        # Zero-copy when caller already supplies contiguous BF16 / INT32 (CUDA Graph safe!).
        x_in = x_bf16 if (x_bf16.dtype == torch.bfloat16 and x_bf16.is_contiguous()) else x_bf16.to(torch.bfloat16).contiguous()
        ids_in = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
        params = MoeTierParams(
            expert_tier=self.expert_tier.data_ptr(),
            expert_slot=self.expert_slot.data_ptr(),
            s13_fp4=self.s13_fp4.data_ptr(),
            s2_fp4=self.s2_fp4.data_ptr(),
            fp4_use_4b_scales=self.fp4_use_4b_scales,
            w13_q3=self.w13_q3_stg.data_ptr(),
            s13_q3=self._dummy.data_ptr(),
            w2_q3=self.w2_q3_stg.data_ptr(),
            s2_q3=self._dummy.data_ptr(),
            r13_q3_0=self.r13_q3_0,
            r13_q3_1=self.r13_q3_1,
            r2_q3_0=self.r2_q3_0,
            r2_q3_1=self.r2_q3_1,
            s13_q3_lut=self.s13_q3_lut,
            s2_q3_lut=self.s2_q3_lut,
            q3_use_h32=self.q3_use_h32,
            w13_q2=self.w13_q2_stg.data_ptr(),
            s13_q2=self._dummy.data_ptr(),
            w2_q2=self.w2_q2_stg.data_ptr(),
            s2_q2=self._dummy.data_ptr(),
            r13_q2_0=self.r13_q2_0,
            r2_q2_0=self.r2_q2_0,
            s13_q2_lut=self.s13_q2_lut,
            s2_q2_lut=self.s2_q2_lut,
            q2_use_h32=self.q2_use_h32,
            s13_fp4_lut=self.s13_fp4_lut,
            s2_fp4_lut=self.s2_fp4_lut,
            X_bf16=x_in.data_ptr(),
            topk_ids=ids_in.data_ptr(),
            X_plan=ws["X_plan"].data_ptr(),
            XSF_plan=ws["XSF_plan"].data_ptr(),
            X_plan_h32=ws["X_plan_h32"].data_ptr(),
            XSF_plan_h32=ws["XSF_plan_h32"].data_ptr(),
            unit_count=ws["unit_count"].data_ptr(),
            unit_expert=ws["unit_expert"].data_ptr(),
            unit_pairs=ws["unit_pairs"].data_ptr(),
            h_done=ws["h_done"].data_ptr(),
            call_counter=ws["call_counter"].data_ptr(),
            H_ws=ws["H_ws"].data_ptr(),
            HSF_ws=ws["HSF_ws"].data_ptr(),
            H_ws_h32=ws["H_ws_h32"].data_ptr(),
            HSF_ws_h32=ws["HSF_ws_h32"].data_ptr(),
            fc1_partials=ws["fc1_partials"].data_ptr(),
            fc1_pflag=ws["fc1_pflag"].data_ptr(),
            Out_expanded=out_buf.data_ptr(),
            T=T,
        )
        launch_grid = self.sms if grid is None else max(1, min(int(grid), self.sms))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.lib.q3mx_moe_run(
            ctypes.byref(self._m13),
            ctypes.byref(self._m2_c2),
            ctypes.byref(self._m2_c1),
            ctypes.byref(params),
            launch_grid,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"q3mx_moe_run failed with cudaError={rc}")
        return out_buf

    def publish_latent(
        self,
        expanded: torch.Tensor,
        weights: torch.Tensor,
        latent_mc: int,
        parity: int,
        rank: int,
        *,
        tp: int = 8,
        capacity: int = 64,
        use_multimem: bool = True,
    ) -> None:
        """Weighted top-16 reduction of `[T*16, 3584]` -> NVLink `multimem.st` into `WaveMoeTail` mailbox."""
        T = int(weights.shape[0])
        if T <= 0:
            return
        w_in = weights if (weights.dtype == torch.bfloat16 and weights.is_contiguous()) else weights.to(torch.bfloat16).contiguous()
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.lib.q3mx_publish_latent(
            ctypes.c_void_p(expanded.data_ptr()),
            ctypes.c_void_p(w_in.data_ptr()),
            ctypes.c_uint64(int(latent_mc)),
            ctypes.c_int(int(parity)),
            ctypes.c_int(int(rank)),
            ctypes.c_int(int(tp)),
            ctypes.c_int(int(capacity)),
            ctypes.c_int(T),
            ctypes.c_int(1 if use_multimem else 0),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"q3mx_publish_latent failed with cudaError={rc}")
