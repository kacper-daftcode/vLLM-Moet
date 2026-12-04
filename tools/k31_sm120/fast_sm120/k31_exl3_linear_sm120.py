"""SM120 Blackwell Mixed-Precision EXL3 (L=16, K in {4, 5, 6}, mul1, H128) Linear Runtime & Zero-Alloc vLLM Loader.

Gated by VLLM_MOET_K31_EXL3=1 and VLLM_MOET_K31_EXL3_DIR=/exl3.
Provides:
  - try_create_exl3_weights : Hooks UnquantizedLinearMethod.create_weights so BF16 weights of EXL3 layers
                              are NEVER allocated on GPU (0 fragmentation, saves full 8.8+ GiB/GPU!).
  - install_exl3_weights    : Contiguously loads 4/5/6-bpw EXL3 tensors for all marked modules per TP rank.
  - exl3_apply_layer        : Decode (T <= EXL3_GEMV_MAX_T) fused streaming 4/5/6-bpw GEMV/skinny-GEMM;
                              Prefill (T > EXL3_GEMV_MAX_T) fused power-of-2 FP16 x/y H128 rotation +
                              raw W_hat unpack (ZERO H128 on weights!) + cuBLAS Tensor Core GEMM!
  - exl3_addmm / exl3_scatter : Fused addmm (routed_expert_up_proj) & scatter (routed_expert_down_proj).
"""
from __future__ import annotations

from collections import Counter
import functools
import importlib.util
import json
import os
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_EXT_DIR = Path(os.environ.get("K31_FAST_SM120_EXT_DIR", str(_HERE / "ext")))

EXL3_ENABLED = os.environ.get("VLLM_MOET_K31_EXL3", "0") == "1"
EXL3_DIR = os.environ.get("VLLM_MOET_K31_EXL3_DIR", "/exl3")
EXL3_GEMV_MAX_T = int(os.environ.get("VLLM_MOET_K31_EXL3_GEMV_MAX_T", "16"))
_MAX_CACHED_DEQUANT_ELEMS = 8448 * 7168  # 121 MB max persistent prefill unpack scratch
_MAX_CACHED_XH_ELEMS = 2048 * 7168       # 29.4 MB max lazy prefill xh scratch (transient if larger, e.g. context_proj)
_MAX_CACHED_YHAT_ELEMS = 2048 * 8448     # 34.6 MB max lazy prefill y_hat scratch
_EXT_MOD = None


@functools.lru_cache(maxsize=1)
def exl3_ext():
    global _EXT_MOD
    build_dir = _EXT_DIR / "k31_exl3_linear_sm120"
    so_path = build_dir / "k31_exl3_linear_sm120.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("k31_exl3_linear_sm120", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT_MOD = mod
            return mod
    from torch.utils.cpp_extension import load
    build_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    mod = load(
        name="k31_exl3_linear_sm120",
        sources=[str(_HERE / "k31_exl3_linear_sm120.cu")],
        extra_cuda_cflags=["-O3", "-std=c++20"],
        extra_cflags=["-O3", "-std=c++20"],
        build_directory=str(build_dir),
        verbose=False,
    )
    _EXT_MOD = mod
    return mod


@functools.lru_cache(maxsize=8)
def _load_pack_meta(tp_rank: int) -> tuple[dict, dict]:
    pack_dir = Path(EXL3_DIR)
    rank_meta = json.loads((pack_dir / f"rank{tp_rank}_meta.json").read_text())
    repl_meta = json.loads((pack_dir / "replicated_meta.json").read_text())
    return rank_meta, repl_meta


class _DevScratch:
    def __init__(self, device: torch.device):
        self.device = device
        # Max K = 35840 (draft context_proj) -> Kt16 = 2240 -> 2240 * 128 uint32 = 1.15 MB
        self.bfrag = torch.empty((2304 * 128,), dtype=torch.int32, device=device)
        # Max split-K partials: 16 * 16 * 8448 fp32 = 8.65 MB (CUDA-graph-safe persistent buffer!)
        self.partials = torch.empty((16 * 16 * 8448,), dtype=torch.float32, device=device)
        # Tiny persistent per-token scale scratch for FP16 dynamic-scaled prefill: 2048 fp32 = 8 KB!
        self.inv_scale = torch.empty((2048,), dtype=torch.float32, device=device)
        # Lazy prefill buffers (never allocated during decode-only runs; capped & CUDA-graph-safe!)
        self.dequant_buf: torch.Tensor | None = None
        self.xh_buf: torch.Tensor | None = None
        self.yhat_buf: torch.Tensor | None = None

    def get_bfrag_partials(self, K: int, M: int, T: int):
        need_b = (K >> 4) * 128
        if self.bfrag.numel() < need_b:
            self.bfrag = torch.empty((need_b,), dtype=torch.int32, device=self.device)
        need_p = 16 * T * M
        if self.partials.numel() < need_p:
            self.partials = torch.empty((need_p,), dtype=torch.float32, device=self.device)
        return self.bfrag, self.partials

    def get_dequant(self, M: int, K: int, dtype: torch.dtype = torch.float16) -> torch.Tensor:
        need = M * K
        if need > _MAX_CACHED_DEQUANT_ELEMS:
            return torch.empty((M, K), dtype=dtype, device=self.device)
        buf = self.dequant_buf
        if buf is None or buf.numel() < need:
            if torch.cuda.is_current_stream_capturing():
                return torch.empty((M, K), dtype=dtype, device=self.device)
            buf = torch.empty((_MAX_CACHED_DEQUANT_ELEMS,), dtype=torch.float16, device=self.device)
            self.dequant_buf = buf
        out = buf[:need]
        if dtype != out.dtype:
            out = out.view(dtype)
        return out.view(M, K)

    def get_prefill_bufs(self, T: int, M: int, K: int):
        """Return flat FP16 (xh, w_raw, y_hat) + FP32 inv_scale scratch with ZERO per-call alloc on hot path."""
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
        s = _SCRATCH[idx] = _DevScratch(torch.device(f"cuda:{idx}"))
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
        ext.exl3_gemv_sm120(
            x2d, trellis, suh, svh, out, bfrag, partials, int(orig_m), int(mode), int(col_offset)
        )
        return
    # Fast prefill path (T > EXL3_GEMV_MAX_T):
    #   x @ W^T = (H128_M((H128_K(x * suh * s) @ W_hat^T))) * (svh / s)
    # Exact FP16 W_hat (zero H128 on weights, K in {4, 5, 6}) + fused power-of-2 dynamic scaling!
    xh, w_raw, y_hat, inv_scale = sc.get_prefill_bufs(T, M, K)
    ext.exl3_prefill_sm120(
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
            torch.mm(x2d.to(torch.bfloat16), tail.t(), out=out[:, orig_m : orig_m + tail_m])
        if bias is not None:
            out.add_(bias)
    if len(orig_shape) != 2:
        out = out.view(*orig_shape[:-1], total_m)
    return out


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
    """Zero-allocation create_weights hook for EXL3 layers: skips allocating BF16 weights on GPU!"""
    if not EXL3_ENABLED or params_dtype != torch.bfloat16:
        return False
    prefix = getattr(layer, "prefix", "")
    if not prefix:
        return False
    pack_dir = Path(EXL3_DIR)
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
    rank_meta, repl_meta = _load_pack_meta(tp_rank)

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
    """Contiguously load 4/5/6-bpw EXL3 tensors onto cuda:{dev_idx} for all pending modules of `model`."""
    if not EXL3_ENABLED:
        return 0
    pack_dir = Path(EXL3_DIR)
    if not pack_dir.is_dir():
        raise FileNotFoundError(f"VLLM_MOET_K31_EXL3=1 but pack dir not found: {pack_dir}")

    from safetensors import safe_open

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device(f"cuda:{dev_idx}")
    rank_st = pack_dir / f"rank{tp_rank}.safetensors"
    repl_st = pack_dir / "replicated.safetensors"

    _scratch(device)
    exl3_ext()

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
    if tp_rank == 0:
        alloc_gib = torch.cuda.memory_allocated(device) / (1024 ** 3)
        res_gib = torch.cuda.memory_reserved(device) / (1024 ** 3)
        saved_gib = (bf16_equiv_bytes - exl3_bytes) / (1024 ** 3)
        hist_str = ", ".join(f"{cnt}@{b}bpw" for b, cnt in sorted(bits_hist.items()))
        print(
            f"[k31-exl3-r8] rank {tp_rank} ({label}): loaded {replaced} EXL3 linears [{hist_str}] zero-alloc "
            f"(equiv BF16 {bf16_equiv_bytes/(1024**3):.2f} GiB -> {exl3_bytes/(1024**3):.2f} GiB, "
            f"saved {saved_gib:.2f} GiB/GPU | gpu alloc={alloc_gib:.2f} GiB reserved={res_gib:.2f} GiB)",
            flush=True,
        )
    return replaced
