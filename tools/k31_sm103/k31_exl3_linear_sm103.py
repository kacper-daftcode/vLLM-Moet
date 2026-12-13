"""SM103a (NVIDIA B300 SXM6 AC, 148 SMs, CUDA 13.x) Mixed-Precision EXL3 (L=16, K in {4, 5, 6},
mul1, H128) Dense Linear Runtime & Zero-Alloc vLLM Loader for Kimi-K3.1-Pro.

Gated by VLLM_MOET_K31_EXL3=1 and VLLM_MOET_K31_EXL3_DIR=/exl3.
Features:
  - Zero-alloc `try_create_exl3_weights`: skips allocating replaced BF16 weights on GPU
    (~14.1 GiB -> ~5.3 GiB/GPU; saves ~8.8 GiB/GPU HBM3e).
  - `EXL3_SKIP_DRAFT=1` default on B300: keeps `Inferact/Kimi-K3.1-Pro-DSpark` (GQA SW2048)
    in pure BF16 so `VLLM_MOET_DRAFT_GQA_SPECIALIZED=1` works with zero prefix collisions.
  - 1-Launch Fused SM103a EXL3 K=6 decode (`T <= 8`, `VLLM_MOET_K31_EXL3_FUSED1=1`):
    inline H128_K + `cp.async.cg.L2::cache_hint` (evict_first) + 3-word `SHF.R.U64` +
    self-resetting split-K reduction + H128_M * svh (`REG<=64, STACK=0, LOCAL=0`).
  - Zero-requant scatter-zeroing (`EXL3_SCATTER_ZERO=1`) for `routed_expert_down_proj`
    (paired with B300 NVSwitch FlashInfer `mnnvl` AllReduce — NOT PCIe IPC!).
  - Zero-requant dual-weight 1-launch (`EXL3_DUAL=1`) for DSA Group A (`fused_qkv_a_proj` + `g_proj`)
    and Group B (`q_b_proj` + `dsa_indexer.wq_index`).
  - Opt-in SM103a direct-SASS K=6 cubin dispatch (`VLLM_MOET_K31_EXL3_SASS_K6=0|1|all|large`,
    CUBIT_VERIFY=1, stallfix sm_103a v3, DEP_VERIFY(sm103a)=0/0/0/0, 0 link-time libcuda).
  - Fast prefill (`T > EXL3_GEMV_MAX_T`): power-of-2 dynamic FP16 H128_K + L2-warm raw W_hat
    unpack + cuBLAS `tcgen05` Tensor Core GEMM + H128_M * svh * inv_scale (CUDA-graph safe!).
"""
from __future__ import annotations

from collections import Counter
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_EXT_DIR = Path(os.environ.get("K31_SM103_EXT_DIR", str(_HERE / "ext")))

EXL3_ENABLED = os.environ.get("VLLM_MOET_K31_EXL3", "0") == "1"
EXL3_DIR = os.environ.get("VLLM_MOET_K31_EXL3_DIR", "/exl3")
# Default 1 on B300 so Inferact/Kimi-K3.1-Pro-DSpark GQA SW2048 drafter stays pure BF16!
EXL3_SKIP_DRAFT = os.environ.get("VLLM_MOET_K31_EXL3_SKIP_DRAFT", "1") == "1"
EXL3_GEMV_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_GEMV_MAX_T", "16"))
EXL3_L2_EVICT_FIRST = os.environ.get("VLLM_MOET_K31_EXL3_L2_EF", "1") == "1"
EXL3_FUSED1 = os.environ.get("VLLM_MOET_K31_EXL3_FUSED1", "1") == "1"
EXL3_DUAL = (
    os.environ.get("VLLM_MOET_K31_EXL3_DUAL", "1" if EXL3_FUSED1 else "0") == "1"
) and EXL3_FUSED1
EXL3_SCATTER_ZERO = os.environ.get("VLLM_MOET_K31_EXL3_SCATTER_ZERO", "1") == "1"
EXL3_SASS_K6_MODE = os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6", "0").strip().lower()
EXL3_SASS_K6_CUBIN_DIR = Path(
    os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6_DIR", str(_HERE / "cubins_k31_exl3_k6_sm103"))
)

_MAX_CACHED_DEQUANT_ELEMS = 8448 * 7168  # 121 MB persistent prefill unpack scratch
_MAX_CACHED_XH_ELEMS = 2048 * 7168       # 29.4 MB persistent prefill xh scratch
_MAX_CACHED_YHAT_ELEMS = 2048 * 8448     # 34.6 MB persistent prefill y_hat scratch
_EXT_MOD = None
_SASS_K6_VERIFIED_DIRS: set[str] = set()
_SASS_K6_WARMED_DEVS: set[tuple[int, str, str]] = set()


@functools.lru_cache(maxsize=1)
def exl3_ext():
    global _EXT_MOD
    build_dir = _EXT_DIR / "k31_exl3_linear_sm103"
    so_path = build_dir / "k31_exl3_linear_sm103.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("k31_exl3_linear_sm103", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT_MOD = mod
            return mod
    from torch.utils.cpp_extension import load
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "10.3a"
    mod = load(
        name="k31_exl3_linear_sm103",
        sources=[str(_HERE / "k31_exl3_linear_sm103.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )
    _EXT_MOD = mod
    return mod


def is_exl3_enabled() -> bool:
    return EXL3_ENABLED or os.environ.get("VLLM_MOET_K31_EXL3", "0") == "1"


def _exl3_dir() -> Path:
    return Path(os.environ.get("VLLM_MOET_K31_EXL3_DIR", EXL3_DIR))


@functools.lru_cache(maxsize=8)
def _load_pack_meta(tp_rank: int, pack_dir_str: str) -> tuple[dict, dict]:
    pack_dir = Path(pack_dir_str)
    rank_meta = json.loads((pack_dir / f"rank{tp_rank}_meta.json").read_text(encoding="utf-8"))
    repl_meta = json.loads((pack_dir / "replicated_meta.json").read_text(encoding="utf-8"))
    return rank_meta, repl_meta


def verify_exl3_sass_k6_cubins(cubin_dir: Path | str | None = None) -> dict[str, str]:
    """Verify SHA256SUMS of all 8 SM103a direct-SASS EXL3 K=6 cubins (100% CPU-safe)."""
    cdir = Path(cubin_dir) if cubin_dir is not None else EXL3_SASS_K6_CUBIN_DIR
    sums_path = cdir / "SHA256SUMS"
    if not sums_path.is_file():
        raise FileNotFoundError(f"Missing SM103a EXL3 SASS K=6 SHA256SUMS: {sums_path}")
    verified: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        st = ln.strip()
        if not st:
            continue
        expected_h, fname = st.split(None, 1)
        fname = fname.strip()
        fp = cdir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing SM103a EXL3 SASS K=6 cubin: {fp}")
        got_h = hashlib.sha256(fp.read_bytes()).hexdigest().lower()
        if got_h != expected_h.strip().lower():
            raise ValueError(f"SM103a EXL3 SASS K=6 SHA256 mismatch for {fp}: {got_h} != {expected_h}")
        verified[fname] = got_h
    if len(verified) != 8:
        raise ValueError(f"Expected 8 SM103a EXL3 SASS K=6 cubins in {cdir}, found {len(verified)}")
    return verified


def warmup_exl3_sass_k6(
    device: torch.device | None = None,
    cubin_dir: Path | str | None = None,
    mode: str | None = None,
) -> int:
    """Eagerly verify SHA256SUMS and preload enabled SM103a SASS K=6 cubins OUTSIDE CUDA graph capture."""
    mode_str = (
        mode if mode is not None else os.environ.get("VLLM_MOET_K31_EXL3_SASS_K6", EXL3_SASS_K6_MODE)
    ).strip().lower()
    ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
    if not hasattr(ext, "exl3_sass_k6_warmup"):
        return 0
    if mode_str in ("", "0", "off", "false", "none"):
        ext.exl3_sass_k6_set_mode("0")
        return 0
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return 0

    cdir = Path(cubin_dir) if cubin_dir is not None else EXL3_SASS_K6_CUBIN_DIR
    cdir_key = str(cdir.resolve()) if cdir.exists() else str(cdir)
    if cdir_key not in _SASS_K6_VERIFIED_DIRS:
        verify_exl3_sass_k6_cubins(cdir)
        _SASS_K6_VERIFIED_DIRS.add(cdir_key)

    dev_idx = (
        device.index
        if (device is not None and device.index is not None)
        else torch.cuda.current_device()
    )
    ext.exl3_sass_k6_set_mode(mode_str)
    cache_key = (int(dev_idx), cdir_key, mode_str)
    with torch.cuda.device(dev_idx):
        loaded = int(ext.exl3_sass_k6_warmup(str(cdir)))
    if cache_key not in _SASS_K6_WARMED_DEVS:
        _SASS_K6_WARMED_DEVS.add(cache_key)
        if dev_idx == 0:
            print(
                f"[k31-exl3-sm103] SM103a direct-SASS K=6 warmup on cuda:{dev_idx}: "
                f"mode={mode_str} loaded={loaded} cubins from {cdir}",
                flush=True,
            )
    return loaded


class _DevScratch:
    def __init__(self, device: torch.device):
        self.device = device
        # Max K = 7168 (or 35840 if draft enabled) -> Kt16 <= 2304 -> 1.15 MB
        self.bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=device)
        # Max split-K partials: 16 * 16 * 8448 fp32 = 8.65 MB (CUDA-graph-safe persistent buffer)
        self.partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=device)
        # 128B-padded self-resetting arrival counters for 1-launch fused1 split-K reduction (256 MB slots = 32 KB)
        self.arrival_cnt = torch.zeros((256 * 32,), dtype=torch.int32, device=device)
        # Per-token dynamic power-of-2 inv_scale scratch for FP16 prefill (8 KB)
        self.inv_scale = torch.empty((2048,), dtype=torch.float32, device=device)
        # Persistent prefill buffers (pre-warmed on B300 so T > 16 is also 100% CUDA-graph safe!)
        self.dequant_buf: torch.Tensor | None = None
        self.xh_buf: torch.Tensor | None = None
        self.yhat_buf: torch.Tensor | None = None

    def warmup_prefill(self, max_cg_tokens: int = 512) -> None:
        """Pre-allocate persistent prefill scratch outside CUDA graph capture."""
        if torch.cuda.is_current_stream_capturing():
            return
        if self.dequant_buf is None:
            self.dequant_buf = torch.empty((_MAX_CACHED_DEQUANT_ELEMS,), dtype=torch.float16, device=self.device)
        need_x = min(_MAX_CACHED_XH_ELEMS, max(512, int(max_cg_tokens)) * 7168)
        if self.xh_buf is None or self.xh_buf.numel() < need_x:
            self.xh_buf = torch.empty((need_x,), dtype=torch.float16, device=self.device)
        need_y = min(_MAX_CACHED_YHAT_ELEMS, max(512, int(max_cg_tokens)) * 8448)
        if self.yhat_buf is None or self.yhat_buf.numel() < need_y:
            self.yhat_buf = torch.empty((need_y,), dtype=torch.float16, device=self.device)

    def get_bfrag_partials(self, K: int, M: int, T: int):
        need_b = (K >> 4) * 128
        if self.bfrag.numel() < need_b:
            self.bfrag = torch.empty((need_b,), dtype=torch.int32, device=self.device)
        need_p = 16 * max(T, 8) * M
        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials

    def get_arrival_cnt(self, mb: int) -> torch.Tensor:
        need = max(1, int(mb)) * 32
        if self.arrival_cnt.numel() < need:
            self.arrival_cnt = torch.zeros((need,), dtype=torch.int32, device=self.device)
        return self.arrival_cnt

    def get_prefill_bufs(self, T: int, M: int, K: int):
        """Return flat FP16 (xh, w_raw, y_hat) + FP32 inv_scale scratch with zero per-call alloc on hot path."""
        need_w = M * K
        w_buf = self.dequant_buf
        if w_buf is not None and w_buf.numel() >= need_w:
            w_raw = w_buf
        elif need_w > _MAX_CACHED_DEQUANT_ELEMS or torch.cuda.is_current_stream_capturing():
            w_raw = torch.empty((need_w,), dtype=torch.float16, device=self.device)
        else:
            w_raw = self.dequant_buf = torch.empty((_MAX_CACHED_DEQUANT_ELEMS,), dtype=torch.float16, device=self.device)

        need_x = T * K
        x_buf = self.xh_buf
        if x_buf is not None and x_buf.numel() >= need_x:
            xh = x_buf
        elif need_x > _MAX_CACHED_XH_ELEMS or torch.cuda.is_current_stream_capturing():
            xh = torch.empty((need_x,), dtype=torch.float16, device=self.device)
        else:
            alloc_x = min(_MAX_CACHED_XH_ELEMS, max(need_x, 512 * 7168))
            xh = self.xh_buf = torch.empty((alloc_x,), dtype=torch.float16, device=self.device)

        need_y = T * M
        y_buf = self.yhat_buf
        if y_buf is not None and y_buf.numel() >= need_y:
            y_hat = y_buf
        elif need_y > _MAX_CACHED_YHAT_ELEMS or torch.cuda.is_current_stream_capturing():
            y_hat = torch.empty((need_y,), dtype=torch.float16, device=self.device)
        else:
            alloc_y = min(_MAX_CACHED_YHAT_ELEMS, max(need_y, 512 * 8448))
            y_hat = self.yhat_buf = torch.empty((alloc_y,), dtype=torch.float16, device=self.device)

        inv_s = self.inv_scale
        if inv_s.numel() < T:
            if torch.cuda.is_current_stream_capturing():
                inv_s = torch.empty((T,), dtype=torch.float32, device=self.device)
            else:
                inv_s = self.inv_scale = torch.empty((T,), dtype=torch.float32, device=self.device)

        return xh, w_raw, y_hat, inv_s


_SCRATCH: dict[int, _DevScratch] = {}


def _scratch(device: torch.device) -> _DevScratch:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _SCRATCH.get(idx)
    if s is None:
        dev = torch.device(f"cuda:{idx}")
        s = _SCRATCH[idx] = _DevScratch(dev)
        if not torch.cuda.is_current_stream_capturing():
            warmup_exl3_sass_k6(dev)
    return s


def exl3_linear_into(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    out: torch.Tensor,
    orig_m: int,
    *,
    mode: int = 0,
    col_offset: int = 0,
    scatter_zero: bool = False,
) -> None:
    """Compute out[:, col_offset:col_offset+orig_m] (= or +=) x @ W_exl3[:orig_m]^T (K in {4, 5, 6})."""
    x2d = x.reshape(-1, x.shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    if T == 0:
        return
    if x2d.dtype != torch.bfloat16:
        x2d = x2d.to(torch.bfloat16)
    if x2d.stride(-1) != 1:
        x2d = x2d.contiguous()
    M = int(svh.shape[0])
    sc = _scratch(x2d.device)
    ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
    if T <= EXL3_GEMV_MAX_T:
        bfrag, partials = sc.get_bfrag_partials(K, M, T)
        use_f1 = bool(EXL3_FUSED1 and T <= 8 and int(trellis.shape[-1]) == 96)
        ac = sc.get_arrival_cnt(M >> 7) if use_f1 else None
        ext.exl3_gemv_sm103(
            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset),
            bool(EXL3_L2_EVICT_FIRST), ac, use_f1, bool(scatter_zero),
        )
        return
    if scatter_zero and mode == 0:
        out.zero_()
    xh, w_raw, y_hat, inv_scale = sc.get_prefill_bufs(T, M, K)
    ext.exl3_prefill_sm103(
        x2d, trellis, suh, svh, out, xh, w_raw, y_hat, int(orig_m), int(mode), int(col_offset), inv_scale
    )


def exl3_apply_layer(layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Drop-in replacement for UnquantizedLinearMethod.apply when layer has _exl3 metadata."""
    info = layer._exl3
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    T = int(x2d.shape[0])
    total_m = info["total_m"]
    orig_m = info["orig_m"]
    out = torch.empty((T, total_m), dtype=torch.bfloat16, device=x.device)
    if T > 0:
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m, mode=0, col_offset=0
        )
        tail = info.get("tail_bf16")
        if tail is not None:
            tail_m = int(tail.shape[0])
            x_bf16 = x2d if x2d.dtype == torch.bfloat16 else x2d.to(torch.bfloat16)
            torch.mm(x_bf16, tail.t(), out=out[:, orig_m : orig_m + tail_m])
        if bias is not None:
            out.add_(bias)
    if len(orig_shape) != 2:
        out = out.view(*orig_shape[:-1], total_m)
    return out


def can_exl3_dual(
    layer1: torch.nn.Module | None,
    layer2: torch.nn.Module | None,
    x: torch.Tensor,
) -> bool:
    """Return True iff `(layer1, layer2)` can share one 1-launch SM103a EXL3 K=6 dual grid on `x` (T <= 8)."""
    if not (EXL3_FUSED1 and EXL3_DUAL):
        return False
    if layer1 is None or layer2 is None:
        return False
    info1 = getattr(layer1, "_exl3", None)
    info2 = getattr(layer2, "_exl3", None)
    if info1 is None or info2 is None:
        return False
    if info1.get("bits") != 6 or info2.get("bits") != 6:
        return False
    if info2.get("tail_bf16") is not None:
        return False
    if getattr(layer1, "bias", None) is not None or getattr(layer2, "bias", None) is not None:
        return False
    if getattr(layer1, "gather_output", False) or getattr(layer2, "gather_output", False):
        return False
    if getattr(layer1, "reduce_results", False) or getattr(layer2, "reduce_results", False):
        return False
    if x.ndim < 2 or not x.is_cuda:
        return False
    K = int(x.shape[-1])
    T = int(x.numel() // K) if K > 0 else 0
    if T <= 0 or T > min(8, EXL3_GEMV_MAX_T):
        return False
    if (K & 127) != 0 or int(info1["suh"].shape[0]) != K or int(info2["suh"].shape[0]) != K:
        return False
    return True


def exl3_apply_dual(
    layer1: torch.nn.Module,
    layer2: torch.nn.Module,
    x: torch.Tensor,
    bias1: torch.Tensor | None = None,
    bias2: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(layer1(x), layer2(x))` in ONE SM103a EXL3 K=6 fused1 launch sharing L2-resident `x`."""
    info1 = layer1._exl3
    info2 = layer2._exl3
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    T, K = int(x2d.shape[0]), int(x2d.shape[1])
    total_m1, orig_m1 = int(info1["total_m"]), int(info1["orig_m"])
    total_m2, orig_m2 = int(info2["total_m"]), int(info2["orig_m"])

    if T == 0:
        out1 = torch.empty((0, total_m1), dtype=torch.bfloat16, device=x.device)
        out2 = torch.empty((0, total_m2), dtype=torch.bfloat16, device=x.device)
    elif (
        EXL3_FUSED1
        and EXL3_DUAL
        and x2d.is_cuda
        and T <= min(8, EXL3_GEMV_MAX_T)
        and info1.get("bits") == 6
        and info2.get("bits") == 6
        and info2.get("tail_bf16") is None
    ):
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        if x2d.stride(-1) != 1:
            x2d = x2d.contiguous()
        out1 = torch.empty((T, total_m1), dtype=torch.bfloat16, device=x.device)
        out2 = torch.empty((T, total_m2), dtype=torch.bfloat16, device=x.device)
        M1 = int(info1["svh"].shape[0])
        M2 = int(info2["svh"].shape[0])
        sc = _scratch(x2d.device)
        ext = _EXT_MOD if _EXT_MOD is not None else exl3_ext()
        _, partials = sc.get_bfrag_partials(K, M1 + M2, T)
        ac = sc.get_arrival_cnt((M1 + M2) >> 7)
        ext.exl3_gemv_k6_fused1_dual_sm103(
            x2d,
            info1["trellis"], info1["suh"], info1["svh"], out1, orig_m1,
            info2["trellis"], info2["suh"], info2["svh"], out2, orig_m2,
            partials, ac, bool(EXL3_L2_EVICT_FIRST),
        )
        tail1 = info1.get("tail_bf16")
        if tail1 is not None:
            tail_m1 = int(tail1.shape[0])
            torch.mm(x2d, tail1.t(), out=out1[:, orig_m1 : orig_m1 + tail_m1])
        if bias1 is not None:
            out1.add_(bias1)
        if bias2 is not None:
            out2.add_(bias2)
    else:
        return exl3_apply_layer(layer1, x, bias1), exl3_apply_layer(layer2, x, bias2)

    if len(orig_shape) != 2:
        out1 = out1.view(*orig_shape[:-1], total_m1)
        out2 = out2.view(*orig_shape[:-1], total_m2)
    return out1, out2


def exl3_addmm(layer: torch.nn.Module, out: torch.Tensor, x: torch.Tensor) -> bool:
    info = getattr(layer, "_exl3", None)
    if info is None:
        return False
    exl3_linear_into(
        x, info["trellis"], info["suh"], info["svh"], out, info["orig_m"], mode=1, col_offset=0
    )
    return True


def exl3_scatter(layer: torch.nn.Module, x: torch.Tensor, tp_rank: int, tp_size: int) -> torch.Tensor | None:
    info = getattr(layer, "_exl3", None)
    if info is None:
        return None
    x2d = x.reshape(-1, x.shape[-1])
    T = int(x2d.shape[0])
    orig_m = info["orig_m"]
    use_sz = bool(EXL3_FUSED1 and EXL3_SCATTER_ZERO and T > 0 and T <= 8 and info.get("bits") == 6)
    if use_sz:
        out = torch.empty((T, orig_m * tp_size), dtype=torch.bfloat16, device=x.device)
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m,
            mode=0, col_offset=tp_rank * orig_m, scatter_zero=True,
        )
        return out
    out = torch.zeros((T, orig_m * tp_size), dtype=torch.bfloat16, device=x.device)
    if T > 0:
        exl3_linear_into(
            x2d, info["trellis"], info["suh"], info["svh"], out, orig_m, mode=0, col_offset=tp_rank * orig_m
        )
    return out


def try_create_exl3_weights(
    layer: torch.nn.Module,
    input_size_per_partition: int,
    output_partition_sizes: list[int],
    params_dtype: torch.dtype,
    extra_weight_attrs: dict,
) -> bool:
    """Zero-allocation create_weights hook for EXL3 layers on B300 (skips allocating BF16 weights on GPU!)."""
    if not is_exl3_enabled() or params_dtype != torch.bfloat16:
        return False
    prefix = getattr(layer, "prefix", "")
    if not prefix:
        return False
    skip_draft = EXL3_SKIP_DRAFT or os.environ.get("VLLM_MOET_K31_EXL3_SKIP_DRAFT", "1") == "1"
    if skip_draft and not prefix.startswith("language_model."):
        return False
    pack_dir = _exl3_dir()
    if not pack_dir.is_dir():
        return False

    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )
    from vllm.model_executor.parameter import ModelWeightParameter
    from vllm.model_executor.utils import set_weight_attrs

    tp_rank = int(get_tensor_model_parallel_rank())
    tp_size = int(get_tensor_model_parallel_world_size())
    rank_meta, repl_meta = _load_pack_meta(tp_rank, str(pack_dir))

    if prefix in rank_meta:
        meta_entry = rank_meta[prefix]
        pack_kind = "rank"
    elif prefix in repl_meta:
        meta_entry = repl_meta[prefix]
        pack_kind = "repl"
    else:
        return False

    total_m = int(sum(output_partition_sizes))
    in_f = int(input_size_per_partition)
    if "expect_out_f" in meta_entry and total_m != int(meta_entry["expect_out_f"]):
        return False
    if in_f != int(meta_entry["k"]):
        return False

    hybrid_rows = meta_entry.get("hybrid_rows")
    orig_m = int(meta_entry["orig_m"])
    extra_copy = dict(extra_weight_attrs)
    extra_copy.pop("weight_loader", None)

    if hybrid_rows is None:
        if total_m != orig_m:
            return False

        def _noop_loader(param, loaded_weight, *args, **kwargs):
            return None

        weight = ModelWeightParameter(
            data=torch.empty((0, 0), dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=_noop_loader,
        )
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_copy)
        layer._exl3_pending = {
            "prefix": prefix,
            "pack_kind": pack_kind,
            "orig_m": orig_m,
            "total_m": total_m,
            "k": in_f,
            "hybrid": False,
        }
        return True

    tail_rows = total_m - orig_m
    if int(hybrid_rows) != orig_m or tail_rows <= 0:
        return False

    if orig_m == 6144 and prefix.endswith(".in_proj_qkvgfab"):
        def _kda_tail_loader(param, loaded_weight, loaded_shard_id=None):
            if loaded_shard_id in (0, 1, 2, 3):
                return
            if loaded_shard_id == 4:
                param.data[0 : loaded_weight.shape[0], :].copy_(loaded_weight)
            elif loaded_shard_id == 5:
                n = loaded_weight.shape[0] // tp_size
                param.data[128 : 128 + n, :].copy_(loaded_weight[tp_rank * n : (tp_rank + 1) * n, :])
            else:
                raise RuntimeError(f"Unexpected shard_id={loaded_shard_id} for {prefix}")

        tail_loader = _kda_tail_loader
    elif orig_m == 1536 and prefix.endswith(".fused_qkv_a_proj"):
        def _mla_tail_loader(param, loaded_weight, loaded_shard_id=None):
            if loaded_shard_id == 0:
                return
            if loaded_shard_id == 1:
                param.data[0 : loaded_weight.shape[0], :].copy_(loaded_weight)
            else:
                raise RuntimeError(f"Unexpected shard_id={loaded_shard_id} for {prefix}")

        tail_loader = _mla_tail_loader
    else:
        return False

    weight = ModelWeightParameter(
        data=torch.zeros((tail_rows, in_f), dtype=params_dtype),
        input_dim=1,
        output_dim=0,
        weight_loader=tail_loader,
    )
    layer.register_parameter("weight", weight)
    set_weight_attrs(weight, extra_copy)
    layer._exl3_pending = {
        "prefix": prefix,
        "pack_kind": pack_kind,
        "orig_m": orig_m,
        "total_m": total_m,
        "k": in_f,
        "hybrid": True,
    }
    return True


def install_exl3_weights(model: torch.nn.Module, tp_rank: int, device: torch.device, label: str = "model") -> int:
    """Contiguously load 4/5/6-bpw EXL3 tensors onto B300 cuda:{dev_idx} for all pending modules of `model`."""
    if not is_exl3_enabled():
        return 0
    pack_dir = _exl3_dir()
    if not pack_dir.is_dir():
        raise FileNotFoundError(f"VLLM_MOET_K31_EXL3=1 but pack dir not found: {pack_dir}")

    from safetensors import safe_open

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device(f"cuda:{dev_idx}")
    rank_st = pack_dir / f"rank{tp_rank}.safetensors"
    repl_st = pack_dir / "replicated.safetensors"

    exl3_ext()
    sc = _scratch(device)
    sc.warmup_prefill(max_cg_tokens=512)
    warmup_exl3_sass_k6(device)

    replaced = 0
    bf16_equiv_bytes = 0
    exl3_bytes = 0
    bits_hist: Counter[int] = Counter()

    with safe_open(str(rank_st), framework="pt", device=f"cuda:{dev_idx}") as sf_rank, \
         safe_open(str(repl_st), framework="pt", device=f"cuda:{dev_idx}") as sf_repl:

        for _, mod in model.named_modules():
            pend = getattr(mod, "_exl3_pending", None)
            if pend is None or hasattr(mod, "_exl3"):
                continue
            prefix = pend["prefix"]
            sf = sf_rank if pend["pack_kind"] == "rank" else sf_repl
            orig_m = int(pend["orig_m"])
            total_m = int(pend["total_m"])
            in_f = int(pend["k"])

            if pend["hybrid"]:
                tail_bf16 = mod.weight.data.to(device=device, dtype=torch.bfloat16).contiguous()
                mod.weight = torch.nn.Parameter(
                    torch.empty((0, 0), dtype=torch.bfloat16, device=device), requires_grad=False
                )
            else:
                tail_bf16 = None

            trellis = sf.get_tensor(f"{prefix}.trellis").contiguous()
            suh = sf.get_tensor(f"{prefix}.suh").contiguous()
            svh = sf.get_tensor(f"{prefix}.svh").contiguous()

            tile_u16 = int(trellis.shape[-1])
            if tile_u16 not in (64, 80, 96):
                raise ValueError(f"Unsupported EXL3 trellis width {tile_u16} for {prefix} (expected 64/80/96)")
            bits = tile_u16 // 16
            bits_hist[bits] += 1

            bf16_equiv_bytes += total_m * in_f * 2
            exl3_bytes += (
                trellis.numel() * trellis.element_size()
                + suh.numel() * suh.element_size()
                + svh.numel() * svh.element_size()
                + (tail_bf16.numel() * tail_bf16.element_size() if tail_bf16 is not None else 0)
            )
            mod._exl3 = {
                "trellis": trellis,
                "suh": suh,
                "svh": svh,
                "orig_m": orig_m,
                "total_m": total_m,
                "tail_bf16": tail_bf16,
                "bits": bits,
            }
            delattr(mod, "_exl3_pending")
            replaced += 1

    torch.cuda.empty_cache()
    if tp_rank == 0 and replaced > 0:
        alloc_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
        res_gib = torch.cuda.memory_reserved(device) / (1024 ** 3)
        saved_gib = (bf16_equiv_bytes - exl3_bytes) / (1024 ** 3)
        hist_str = ", ".join(f"{cnt}@{b}bpw" for b, cnt in sorted(bits_hist.items()))
        print(
            f"[k31-exl3-sm103] rank {tp_rank} ({label}): loaded {replaced} EXL3 linears [{hist_str}] zero-alloc "
            f"(equiv BF16 {bf16_equiv_bytes/(1024**3):.2f} GiB -> {exl3_bytes/(1024**3):.2f} GiB, "
            f"saved {saved_gib:.2f} GiB/GPU | fused1={EXL3_FUSED1} dual={EXL3_DUAL} sass={EXL3_SASS_K6_MODE} "
            f"| gpu alloc={alloc_gib:.2f} GiB reserved={res_gib:.2f} GiB)",
            flush=True,
        )
    return replaced
