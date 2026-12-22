# SPDX-License-Identifier: Apache-2.0
"""Unified SM120 native CUDA runtime ops for NemoChonk-Flash PRO 6000 (Waves 1-2).

Exposes CUDA-graph-safe, prebuilt-AOT SM120 kernels:
  - sm120_layernorm_bf16          : 352-thread 256-bit BF16 LayerNorm (H=5632, q_input_norm)
  - sm120_bf16_wk_proj            : 1-launch RED.ADD.F32 Split-K HMMA / 352t M=1 (wk_weights_proj)
  - sm120_zero_memset_topk        : 0-memset SM120 radix Top-K (eliminates Memset/CE graph bubble)
  - sm120_indexer_qk_prep_fused   : 1-CTA 9-warp fused Q quant/scale + K norm/cache write
  - sm120_sparse_mla_index_remap  : 36B-SMEM SM120 page-table remap (topk=2048)
  - sm120_clamped_relu2_bf16      : vectorized SM120 ClampedReLU2 with PDL
  - build_zplane_muon_linear_method : Zero-Requant ZPlaneM16K32 + orig_row un-permute + fused ReLU2
  - sparse_mqa_fp8_fwd / write_fp8_rows_sm120 : Swapped-HMMA kBN=32 Sparse-MQA FP8 + bit-exact write
  - sm120_bf16_argmax_pair        : 1-launch ordered-key BF16 local argmax (MTP draft)
  - sm120_rms_norm_bf16           : register-cached SM120 BF16 RMSNorm
  - sm120_embed_uva_bf16          : split-4 concurrent PCIe Gen5 UVA BF16 embedding
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_BUILD_DIR = Path(os.environ.get("VLLM_MOET_FLASH_BUILD_DIR", str(_HERE / "build")))

_CLIBS: dict[str, Any] = {}
_PYEXTS: dict[str, Any] = {}
_WS: dict[tuple[str, int], Any] = {}


def _load_pyext(name: str, src_name: str, extra_ldflags: list[str] | None = None):
    if name in _PYEXTS:
        return _PYEXTS[name]
    prebuilt = _BUILD_DIR / f"{name}.so"
    if prebuilt.is_file():
        spec = importlib.util.spec_from_file_location(name, str(prebuilt))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PYEXTS[name] = mod
        return mod
    from torch.utils.cpp_extension import load

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    mod = load(
        name=name,
        sources=[str(_HERE / src_name)],
        build_directory=str(_BUILD_DIR),
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_120a,code=sm_120a", "-lineinfo"],
        extra_ldflags=extra_ldflags or [],
        verbose=False,
    )
    _PYEXTS[name] = mod
    return mod


def _load_clib(so_name: str) -> ctypes.CDLL:
    if so_name in _CLIBS:
        return _CLIBS[so_name]
    path = _BUILD_DIR / so_name
    assert path.is_file(), f"Missing prebuilt SM120 library: {path}"
    lib = ctypes.CDLL(str(path))
    _CLIBS[so_name] = lib
    return lib


# ---------------------------------------------------------------------------
# 1. BF16 LayerNorm (H=5632, indexer.q_input_norm)
# ---------------------------------------------------------------------------
def _ln_lib() -> ctypes.CDLL:
    if "libsm120_layernorm_bf16.so" not in _CLIBS:
        lib = _load_clib("libsm120_layernorm_bf16.so")
        vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        lib.sm120_layernorm_bf16.argtypes = [vp, vp, vp, vp, i32, i32, f32, i32, vp]
        lib.sm120_layernorm_bf16.restype = i32
    return _CLIBS["libsm120_layernorm_bf16.so"]


def sm120_layernorm_bf16(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M, H = int(x2d.shape[0]), int(x2d.shape[1])
    if M == 0:
        return torch.empty_like(x2d).reshape(orig_shape)
    if H == 3072:
        return sm120_layernorm_v3_bf16(x2d, weight, bias, eps).reshape(orig_shape)
    out = torch.empty_like(x2d)
    cs = int(torch.cuda.current_stream(x2d.device).cuda_stream)
    rc = _ln_lib().sm120_layernorm_bf16(
        int(x2d.data_ptr()),
        int(weight.data_ptr()),
        int(bias.data_ptr()),
        int(out.data_ptr()),
        M,
        H,
        float(eps),
        1,
        cs,
    )
    assert rc == 0, f"sm120_layernorm_bf16 failed rc={rc}"
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Indexer wk_weights_proj ([M, 5632] @ [N, 5632]^T, 1-launch RED.ADD.F32)
# ---------------------------------------------------------------------------
def _wk_lib() -> ctypes.CDLL:
    if "libsm120_bf16_gemm.so" not in _CLIBS:
        lib = _load_clib("libsm120_bf16_gemm.so")
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        lib.sm120_bf16_wk_k5632_fast.argtypes = [vp, vp, vp, vp, vp, i32, i32, i32, i32, i32, vp]
        lib.sm120_bf16_wk_k5632_fast.restype = i32
        lib.sm120_bf16_k5632_m1_352t.argtypes = [vp, vp, vp, i32, vp]
        lib.sm120_bf16_k5632_m1_352t.restype = i32
    return _CLIBS["libsm120_bf16_gemm.so"]


def _get_wk_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("wk", device.index or 0)
    ws = _WS.get(key)
    if ws is None:
        ws_f32 = torch.zeros((16 * 256,), dtype=torch.float32, device=device)
        ws_cnt = torch.zeros((64,), dtype=torch.int32, device=device)
        ws = (ws_f32, ws_cnt)
        _WS[key] = ws
    return ws


def sm120_bf16_wk_proj(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    x2d = x.reshape(-1, x.shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(weight.shape[0])
    if M == 0:
        return torch.empty((0, N), dtype=torch.bfloat16, device=x2d.device)
    if (K == 5632 and N == 136 and M == 1) or (K == 3072 and 1 <= M <= 16 and N <= 160):
        res = sm120_small_n_splitk(x2d, weight)
        if res is not None:
            return res
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x2d.device)
    cs = int(torch.cuda.current_stream(x2d.device).cuda_stream)
    lib = _wk_lib()
    if M == 1:
        rc = lib.sm120_bf16_k5632_m1_352t(
            int(x2d.data_ptr()), int(weight.data_ptr()), int(out.data_ptr()), N, cs
        )
    else:
        ws_f32, ws_cnt = _get_wk_ws(x2d.device)
        rc = lib.sm120_bf16_wk_k5632_fast(
            int(x2d.data_ptr()),
            int(weight.data_ptr()),
            int(out.data_ptr()),
            int(ws_f32.data_ptr()),
            int(ws_cnt.data_ptr()),
            M,
            N,
            4,
            22,
            0,
            cs,
        )
    assert rc == 0, f"sm120_bf16_wk_proj failed rc={rc}"
    return out


# ---------------------------------------------------------------------------
# 3. Zero-Memset SM120 Radix Top-K (eliminates 15x 7.4 us Memset/CE bubble!)
# ---------------------------------------------------------------------------
def _topk_lib() -> ctypes.CDLL:
    if "libsm120_zero_memset_topk.so" not in _CLIBS:
        lib = _load_clib("libsm120_zero_memset_topk.so")
        vp, i64, i32, sz = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_size_t
        lib.sm120_zero_memset_topk_workspace_bytes.argtypes = [i32]
        lib.sm120_zero_memset_topk_workspace_bytes.restype = sz
        lib.sm120_zero_memset_topk_f32.argtypes = [vp, i64, vp, vp, vp, i32, i32, i32, vp]
        lib.sm120_zero_memset_topk_f32.restype = i32
    return _CLIBS["libsm120_zero_memset_topk.so"]


def _get_topk_ws(device: torch.device, min_rows: int = 128) -> torch.Tensor:
    key = ("topk", device.index or 0)
    ws = _WS.get(key)
    need_rows = max(128, int(min_rows))
    need_bytes = int(_topk_lib().sm120_zero_memset_topk_workspace_bytes(need_rows))
    if ws is None or ws.numel() < need_bytes:
        ws = torch.zeros((need_bytes,), dtype=torch.uint8, device=device)
        _WS[key] = ws
    return ws


def sm120_zero_memset_topk(
    logits: torch.Tensor,
    row_ends: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_tokens: int,
    max_seq_len: int,
) -> None:
    num_rows = int(logits.shape[0])
    if num_rows == 0:
        return
    if not row_ends.is_contiguous():
        row_ends = row_ends.contiguous()
    ws = _get_topk_ws(logits.device, num_rows)
    cs = int(torch.cuda.current_stream(logits.device).cuda_stream)
    rc = _topk_lib().sm120_zero_memset_topk_f32(
        int(logits.data_ptr()),
        int(logits.stride(0)),
        int(row_ends.data_ptr()),
        int(topk_indices.data_ptr()),
        int(ws.data_ptr()),
        num_rows,
        int(max_seq_len),
        int(topk_tokens),
        cs,
    )
    assert rc == 0, f"sm120_zero_memset_topk_f32 failed rc={rc}"


# ---------------------------------------------------------------------------
# 4. SM120 Indexer Glue: FUSED_QK_PREP, IndexRemap, ClampedReLU2
# ---------------------------------------------------------------------------
def _glue_lib() -> ctypes.CDLL:
    if "libsm120_indexer_glue.so" not in _CLIBS:
        lib = _load_clib("libsm120_indexer_glue.so")
        u64, i64, i32, f32 = ctypes.c_uint64, ctypes.c_int64, ctypes.c_int, ctypes.c_float
        lib.sm120_clamped_relu2_bf16.argtypes = [u64, u64, i64, f32, i32, i32, i32, i32, u64]
        lib.sm120_clamped_relu2_bf16.restype = i32
        lib.sm120_indexer_qk_prep_fused.argtypes = [
            u64, i64, i64, u64, i64, u64, i64, i64, u64, i64, u64, i64,
            i32, f32, f32, i32, i32, i32,
            u64, i64, u64, u64, f32, u64, i64, i32, u64, i64, i64, f32, i32, i32, i32, u64,
        ]
        lib.sm120_indexer_qk_prep_fused.restype = i32
        lib.sm120_sparse_mla_index_remap_2048.argtypes = [
            u64, u64, i64, u64, i64, u64, i64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, i32, u64,
        ]
        lib.sm120_sparse_mla_index_remap_2048.restype = i32
    return _CLIBS["libsm120_indexer_glue.so"]


def sm120_clamped_relu2_bf16(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    xc = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(xc)
    n = int(xc.numel())
    if n == 0:
        return out
    cs = int(torch.cuda.current_stream(xc.device).cuda_stream)
    rc = _glue_lib().sm120_clamped_relu2_bf16(
        int(xc.data_ptr()), int(out.data_ptr()), n, float(clamp_scale), 1, 8, 32, 1, cs
    )
    assert rc == 0, f"sm120_clamped_relu2_bf16 failed rc={rc}"
    return out


def sm120_indexer_qk_prep_fused(
    q: torch.Tensor,
    weights: torch.Tensor,
    n_heads_padded: int,
    weights_scale: float,
    q_amax_floor: float,
    topk_indices_buffer: torch.Tensor | None,
    k: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    k_amax_floor: float,
    use_mx_scale: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms import current_platform

    num_tokens = int(q.shape[0])
    n_heads = int(q.shape[1])
    head_dim = int(q.shape[2])
    q_fp8 = torch.empty((num_tokens, n_heads_padded, head_dim), dtype=current_platform.fp8_dtype(), device=q.device)
    weights_out = torch.empty((num_tokens, n_heads_padded), dtype=torch.float32, device=q.device)
    if num_tokens == 0:
        return q_fp8, weights_out

    topk_ptr = int(topk_indices_buffer.data_ptr()) if topk_indices_buffer is not None else 0
    topk_s0 = int(topk_indices_buffer.stride(0)) if topk_indices_buffer is not None else 0
    topk_tokens = int(topk_indices_buffer.shape[1]) if topk_indices_buffer is not None else 0
    slot_is_i64 = 1 if slot_mapping.dtype == torch.int64 else 0
    cs = int(torch.cuda.current_stream(q.device).cuda_stream)
    rc = _glue_lib().sm120_indexer_qk_prep_fused(
        int(q.data_ptr()), int(q.stride(0)), int(q.stride(1)),
        int(weights.data_ptr()), int(weights.stride(0)),
        int(q_fp8.data_ptr()), int(q_fp8.stride(0)), int(q_fp8.stride(1)),
        int(weights_out.data_ptr()), int(weights_out.stride(0)),
        topk_ptr, topk_s0,
        num_tokens, float(weights_scale), float(q_amax_floor),
        n_heads, int(n_heads_padded), topk_tokens,
        int(k.data_ptr()), int(k.stride(0)),
        int(ln_w.data_ptr()), int(ln_b.data_ptr()), float(ln_eps),
        int(slot_mapping.data_ptr()), int(slot_mapping.shape[0]), slot_is_i64,
        int(k_cache.data_ptr()), int(k_cache.shape[1]), int(k_cache.stride(0)),
        float(k_amax_floor), 1 if use_mx_scale else 0, 1, 1, cs,
    )
    assert rc == 0, f"sm120_indexer_qk_prep_fused failed rc={rc}"
    return q_fp8, weights_out


def sm120_sparse_mla_index_remap_2048(
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    block_size: int,
    block_stride_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = int(topk_indices.shape[0])
    out = torch.empty((num_tokens, 2048), dtype=torch.int32, device=topk_indices.device)
    valid_counts = torch.empty((num_tokens,), dtype=torch.int32, device=topk_indices.device)
    if num_tokens == 0:
        return out, valid_counts
    cs = int(torch.cuda.current_stream(topk_indices.device).cuda_stream)
    rc = _glue_lib().sm120_sparse_mla_index_remap_2048(
        int(token_to_req.data_ptr()),
        int(block_table.data_ptr()), int(block_table.stride(0)),
        int(topk_indices.data_ptr()), int(topk_indices.stride(0)),
        int(out.data_ptr()), int(out.stride(0)),
        int(valid_counts.data_ptr()),
        0,
        num_tokens, int(block_table.shape[1]),
        int(block_size), int(block_stride_rows),
        1, 0, 256, 1, cs,
    )
    assert rc == 0, f"sm120_sparse_mla_index_remap_2048 failed rc={rc}"
    return out, valid_counts


# ---------------------------------------------------------------------------
# 5. Zero-Requant ZPlaneM16K32 + orig_row Un-Permute + Fused ClampedReLU2 (W9)
# ---------------------------------------------------------------------------
def _zplane_muon_v2_lib() -> ctypes.CDLL | None:
    if "libsm120_zplane_muon_v2.so" not in _CLIBS:
        try:
            lib = _load_clib("libsm120_zplane_muon_v2.so")
            u64, u32, i32, f32 = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_float
            lib.zplane_muon_v2_gemm.argtypes = [
                u64, u64, u64, u64, u64, u64, u64, u64,
                i32, i32, i32, i32, i32, i32, i32, i32, f32, i32, i32, i32, u32, u32, u64,
            ]
            lib.zplane_muon_v2_gemm.restype = i32
        except Exception:
            _CLIBS["libsm120_zplane_muon_v2.so"] = None
    return _CLIBS["libsm120_zplane_muon_v2.so"]


def _zplane_muon_lib() -> ctypes.CDLL:
    if "libsm120_zplane_muon.so" not in _CLIBS:
        lib = _load_clib("libsm120_zplane_muon.so")
        u64, u32, i32, f32 = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int, ctypes.c_float
        lib.zplane_muon_pack_m16k32.argtypes = [u64, u64, u64, u64, i32, i32, u32, u32, u64, u64]
        lib.zplane_muon_pack_m16k32.restype = i32
        lib.zplane_muon_gemm_m16k32.argtypes = [
            u64, u64, u64, u64, u64, u64, u64, u64,
            i32, i32, i32, i32, i32, i32, i32, i32, f32, i32, i32, u32, u32, u64,
        ]
        lib.zplane_muon_gemm_m16k32.restype = i32
    return _CLIBS["libsm120_zplane_muon.so"]


def _get_zplane_muon_ws(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = ("zp_muon", device.index or 0)
    ws = _WS.get(key)
    if ws is None:
        ws_f32 = torch.empty((16 * 1024 * 1024,), dtype=torch.float32, device=device)
        ws_cnt = torch.zeros((8192,), dtype=torch.int32, device=device)
        ws = (ws_f32, ws_cnt)
        _WS[key] = ws
    return ws


def is_zplane_muon_target(prefix: str) -> tuple[bool, bool, bool]:
    """Return (is_target, do_sort, fuse_clamped_relu2) for the 9 BF16 Muon outliers."""
    norm = prefix[len("language_model."):] if prefix.startswith("language_model.") else prefix
    if norm.endswith(".mlp.shared_experts.w1") or norm.endswith(".mlp.w1"):
        return True, True, True
    if norm in ("model.eagle_linear", "eagle_linear", "mtp_linear") or norm.endswith(".eagle_linear"):
        return True, False, False
    return False, False, False


def build_zplane_muon_linear_method(prefix: str, do_sort: bool, fuse_relu2: bool):
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    class ZPlaneMuonLinearMethod(UnquantizedLinearMethod):
        def __init__(self):
            super().__init__()
            self.prefix = prefix
            self.do_sort = do_sort
            self.fused_clamped_relu2 = False  # set True after pack succeeds
            self._want_fuse_relu2 = fuse_relu2
            self._clamp_scale = 16.0
            self._pkg: dict[str, Any] | None = None

        @torch.no_grad()
        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            super().process_weights_after_loading(layer)
            w = getattr(layer, "weight", None)
            if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_cuda:
                return
            N, K = int(w.shape[0]), int(w.shape[1])
            if (N % 16) != 0 or (K % 32) != 0:
                return
            zdir = "/opt/vllm-moet/sm120_zplane"
            if zdir not in sys.path:
                sys.path.insert(0, zdir)
            import zplane_bf16_sm120 as zp

            dev = w.device
            cal = zp.calibrate_bf16(w)
            if self.do_sort:
                u16 = w.view(torch.uint16).to(torch.int32)
                hi = (((u16 & 0x7FFF) + (int(cal.bias) << 7)) & 0x7FFF) >> 11
                cnt = (hi != int(cal.mode)).sum(dim=1)
                bucket = torch.where(cnt == 0, 0, torch.where(cnt <= 4, 1, torch.where(cnt <= 32, 2, 3)))
                perm = torch.argsort(bucket, stable=True)
                ws = w[perm].contiguous()
                orig_row = perm.to(torch.int32).contiguous()
            else:
                ws = w.contiguous()
                orig_row = None

            n_elem = N * K
            w_lo8 = torch.empty((n_elem,), dtype=torch.uint8, device=dev)
            w_mid4 = torch.empty((n_elem // 2,), dtype=torch.uint8, device=dev)
            w_hi4, granted = zp.alloc_compressed_plane((n_elem // 2,), torch.uint8, dev, compress=True, require_grant=False)
            if not granted:
                return
            z_cnt = torch.zeros((1,), dtype=torch.int64, device=dev)
            cs = int(torch.cuda.current_stream(dev).cuda_stream)
            rc = _zplane_muon_lib().zplane_muon_pack_m16k32(
                int(ws.data_ptr()), int(w_lo8.data_ptr()), int(w_mid4.data_ptr()), int(w_hi4.data_ptr()),
                N, K, int(cal.bias), int(cal.mode), int(z_cnt.data_ptr()), cs,
            )
            if rc != 0:
                return
            torch.cuda.synchronize(dev)
            tile_zf = float(z_cnt.item()) / float(n_elem // 256)
            if tile_zf < 0.65:
                return
            self._pkg = dict(
                lo8=w_lo8, mid4=w_mid4, hi4=w_hi4, orig_row=orig_row,
                bias=int(cal.bias), mode=int(cal.mode), N=N, K=K, tile_zf=tile_zf,
            )
            self.fused_clamped_relu2 = bool(self._want_fuse_relu2)
            _get_zplane_muon_ws(dev)

        def apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            pkg = self._pkg
            orig_shape = x.shape[:-1]
            x2d = x.reshape(-1, x.shape[-1])
            M = int(x2d.shape[0])
            if pkg is not None and x2d.dtype == torch.bfloat16 and bias is None and 0 < M <= 16:
                xc = x2d if x2d.is_contiguous() else x2d.contiguous()
                N, K = pkg["N"], pkg["K"]
                y2d = torch.empty((M, N), dtype=torch.bfloat16, device=xc.device)
                if N <= 2048:
                    sk, w_cta = (8, 4) if (M == 1 or M > 8) else (5, 8)
                elif K <= 3072:  # mtp_linear [5632, 2816]
                    sk, w_cta = (2, 8) if (2 <= M <= 4) else (1, 8)
                elif N <= 6144:  # ffn.w1 TP4 [5632, 5632] or sh_w1 TP2
                    sk, w_cta = (2, 8) if M <= 8 else (1, 8)
                else:
                    sk, w_cta = 1, 8
                ws_f32, ws_cnt = _get_zplane_muon_ws(xc.device)
                orig_ptr = int(pkg["orig_row"].data_ptr()) if pkg["orig_row"] is not None else 0
                cs = int(torch.cuda.current_stream(xc.device).cuda_stream)
                v2 = _zplane_muon_v2_lib()
                if v2 is not None and (N % 32) == 0:
                    if N <= 2048:
                        sk2, w2, ns2, p2 = 5, 8, 2, 1
                    elif K <= 3072:
                        sk2, w2, ns2, p2 = 2, 8, 2, 0
                    elif N <= 6144:
                        sk2, w2, ns2, p2 = 4, 4, 2, 1
                    else:
                        sk2, w2, ns2, p2 = 1, 8, 2, 1
                    rc = v2.zplane_muon_v2_gemm(
                        int(pkg["lo8"].data_ptr()), int(pkg["mid4"].data_ptr()), int(pkg["hi4"].data_ptr()),
                        int(xc.data_ptr()), int(y2d.data_ptr()), orig_ptr,
                        int(ws_f32.data_ptr()) if sk2 > 1 else 0,
                        int(ws_cnt.data_ptr()) if sk2 > 1 else 0,
                        M, N, K, int(xc.stride(0)),
                        sk2, w2, ns2, 1 if self.fused_clamped_relu2 else 0, float(self._clamp_scale),
                        p2, 1, 1, pkg["bias"], pkg["mode"], cs,
                    )
                    assert rc == 0, f"zplane_muon_v2_gemm failed rc={rc}"
                    return y2d.reshape(*orig_shape, N)
                rc = _zplane_muon_lib().zplane_muon_gemm_m16k32(
                    int(pkg["lo8"].data_ptr()), int(pkg["mid4"].data_ptr()), int(pkg["hi4"].data_ptr()),
                    int(xc.data_ptr()), int(y2d.data_ptr()), orig_ptr,
                    int(ws_f32.data_ptr()) if sk > 1 else 0,
                    int(ws_cnt.data_ptr()) if sk > 1 else 0,
                    M, N, K, int(xc.stride(0)),
                    sk, w_cta, 1, 1 if self.fused_clamped_relu2 else 0, float(self._clamp_scale),
                    0, 0, pkg["bias"], pkg["mode"], cs,
                )
                assert rc == 0, f"zplane_muon_gemm_m16k32 failed rc={rc}"
                return y2d.reshape(*orig_shape, N)
            # Prefill (M > 16): exact BF16 fallback, plus apply clamped_relu2 if fused flag is active
            y = super().apply(layer, x, bias)
            if self.fused_clamped_relu2:
                return sm120_clamped_relu2_bf16(y, self._clamp_scale)
            return y

    return ZPlaneMuonLinearMethod()


# ---------------------------------------------------------------------------
# 6. Native SM120 Sparse-MQA FP8 & write_fp8_rows (W7)
# ---------------------------------------------------------------------------
def _smqa_fp8_ext():
    return _load_pyext("vllm_moet_nemochonk_sparse_mqa_fp8_sm120", "nemochonk_sparse_mqa_fp8_sm120.cu")


def write_fp8_rows_sm120(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache_flat: torch.Tensor,
    slot_mapping: torch.Tensor,
    scale_floor: float = 0.0,
) -> None:
    _smqa_fp8_ext().write_fp8_rows_sm120(key, value, kv_cache_flat, slot_mapping, float(scale_floor))


def sparse_mqa_fp8_sm120_fwd(
    query: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    d_v: Any = None,
    valid_counts: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
):
    return _smqa_fp8_ext().sparse_mqa_fp8_sm120_fwd(
        query, kv, indices, float(scale), valid_counts, output, 0, True
    )


# ---------------------------------------------------------------------------
# 7. Fast SM120 MTP Local Argmax + RMSNorm + Split-4 UVA Embed (W7)
# ---------------------------------------------------------------------------
def _fast_ane_ext():
    return _load_pyext("vllm_moet_sm120_fast_argmax_norm_embed", "sm120_fast_argmax_norm_embed.cu")


def sm120_bf16_argmax_pair(logits: torch.Tensor, vocab_start: int) -> torch.Tensor:
    """Return [M, 2] float32 tensor of [local_max_val, global_idx] bit-exact vs logits.max(dim=-1)."""
    return _fast_ane_ext().sm120_bf16_argmax_pair(logits, int(vocab_start))


def sm120_bf16_argmax_1launch(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _fast_ane_ext().sm120_bf16_argmax_1launch(logits)


def _norms_v2_ext():
    return _load_pyext("vllm_moet_sm120_norms_v2", "sm120_norms_v2.cu")


def sm120_layernorm_v3_bf16(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = torch.empty_like(x2d)
    if x2d.shape[0] == 0:
        return out.reshape(orig_shape)
    _norms_v2_ext().layernorm_v3(out, x2d, weight, bias, float(eps))
    return out.reshape(orig_shape)


def sm120_rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = torch.empty_like(x2d)
    H = int(x2d.shape[1])
    if H in (768, 1536, 3072, 5632) and x2d.shape[0] > 0:
        _norms_v2_ext().rms_norm_v8(out, x2d, weight, float(eps), 32)
        return out.reshape(orig_shape)
    _fast_ane_ext().sm120_rms_norm_bf16(out, x2d, weight, float(eps), 0)
    return out.reshape(orig_shape)


def sm120_embed_uva_bf16(
    input_ids: torch.Tensor, dev_ptr: int, vocab_part: int, hidden: int, out: torch.Tensor
) -> None:
    _fast_ane_ext().sm120_embed_uva_bf16(input_ids, int(dev_ptr), int(vocab_part), int(hidden), out, 2, 4)


# ---------------------------------------------------------------------------
# 8. Wave-3 W13: Mega-Fused GDP Decode+Post, GDP Pre V2, Small-N Split-M/SK,
#    and Native SM120 H=8 FP8 Indexer Pipeline V3 (GPU-side L<=2048 bypass!)
# ---------------------------------------------------------------------------
def _gdp_post_fused_ext():
    return _load_pyext("vllm_moet_gdp_decode_post_fused_sm120", "gdp_decode_post_fused_sm120.cu")


def _gdp_pre_v2_ext():
    return _load_pyext("vllm_moet_gdp_pre_v2_sm120", "gdp_pre_v2_sm120.cu")


def _small_n_splitk_ext():
    return _load_pyext("vllm_moet_small_n_splitk_sm120", "small_n_splitk_sm120.cu")


def _indexer_mega_v3_ext():
    return _load_pyext("vllm_moet_sm120_indexer_mega_v3", "sm120_indexer_mega_v3.cu")


def sm120_gdp_decode_post_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    ssm_state: torch.Tensor,
    read_slots: torch.Tensor,
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: torch.Tensor,
    snap_slots: torch.Tensor | None,
    output: torch.Tensor,
    decay_lower_bound: float | None = None,
    use_pdl: bool = False,
) -> torch.Tensor:
    # W17 auto-dispatch (variant = -1): W==1 -> 26/27; B*H>=120 -> 14 (1C_256); else 1 (bank-free SoA 8C + atom.acq_rel.gpu)
    _gdp_post_fused_ext().gdp_decode_post_fused_sm120(
        q, k, v, z, norm_weight, float(eps), ssm_state, read_slots,
        a_log, decay, dt_bias, beta, snap_slots, output,
        decay_lower_bound, -1, True, bool(use_pdl),
    )
    return output


def sm120_small_n_splitk(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor | None:
    """W21 zero-spill parallel-burst Split-M (N<=80 M=1..16: -16.8% ||MoE) & acq_rel HMMA (N=136/160: -8.0% ||MoE)."""
    if not (x.is_cuda and w.is_cuda and x.dtype == torch.bfloat16 and w.dtype == torch.bfloat16):
        return None
    M, K = int(x.shape[0]), int(x.shape[1])
    N = int(w.shape[0])
    if K not in (3072, 5632) or not (1 <= M <= 16):
        return None
    if K == 5632 and not (N <= 80 or N in (136, 160)):
        return None
    if K == 3072 and not (1 <= N <= 160):
        return None
    return _small_n_splitk_ext().small_n_splitk_sm120(x.contiguous(), w.contiguous(), -1)


def sm120_gdp_pre_smalln_fused(
    db_x: torch.Tensor,
    db_w: torch.Tensor,
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    null_block_id: int = -1,
    pad_slot_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """W21 1-launch 352t fused w_decay_beta + gdp_pre (-29.7..-32.5% ||MoE, 0 bit diffs, -40 launches/step!)."""
    out_qkv = torch.empty_like(mixed_qkv)
    B = int(state_indices.shape[0])
    W = int(state_indices.shape[1])
    snap = torch.empty((B, W), dtype=torch.int32, device=mixed_qkv.device)
    read = torch.empty((B,), dtype=torch.int32, device=mixed_qkv.device)
    db_out = _gdp_pre_v2_ext().gdp_pre_smalln_fused_sm120(
        db_x.contiguous(),
        db_w.contiguous(),
        mixed_qkv.contiguous(),
        conv_state,
        conv_weight.contiguous(),
        state_indices.to(torch.int32).contiguous() if state_indices.dtype != torch.int32 else state_indices.contiguous(),
        query_start_loc.to(torch.int32).contiguous() if query_start_loc.dtype != torch.int32 else query_start_loc.contiguous(),
        num_accepted_tokens.to(torch.int32).contiguous() if num_accepted_tokens.dtype != torch.int32 else num_accepted_tokens.contiguous(),
        out_qkv,
        snap,
        read,
        int(null_block_id),
        int(pad_slot_id),
        -1,
    )
    return db_out, out_qkv, snap, read


def get_fused_remap_vc_buf(device: torch.device, min_tokens: int = 128) -> torch.Tensor:
    key = ("fused_remap_vc", device.index or 0)
    buf = _WS.get(key)
    need = max(128, int(min_tokens))
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.int32, device=device)
        _WS[key] = buf
    return buf


def sm120_indexer_qk_prep_v3(
    q: torch.Tensor,
    weights: torch.Tensor,
    weights_scale: float,
    q_amax_floor: float,
    k: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor,
    ln_eps: float,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    k_amax_floor: float,
    use_mx_scale: bool,
    use_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    mode = 2 if int(q.shape[0]) <= 8 else 0
    return _indexer_mega_v3_ext().sm120_indexer_qk_prep_v3(
        q, weights, float(weights_scale), float(q_amax_floor),
        k, ln_w, ln_b, float(ln_eps), slot_mapping, k_cache,
        float(k_amax_floor), bool(use_mx_scale), int(mode), bool(use_pdl),
    )


def sm120_indexer_pipeline_v3(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_bt: torch.Tensor,
    row_ends: torch.Tensor,
    logits_buf: torch.Tensor,
    out_idx: torch.Tensor,
    next_n: int,
    max_seq_len: int,
    use_mx_scale: bool,
    use_pdl: bool = False,
    valid_counts: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    attn_bt: torch.Tensor | None = None,
    attn_block_size: int = 0,
    attn_block_stride_rows: int = 0,
) -> None:
    _indexer_mega_v3_ext().sm120_indexer_pipeline_v3(
        q_fp8, weights, kv_cache, kv_bt, row_ends, logits_buf, out_idx,
        valid_counts, token_to_req, attn_bt,
        int(next_n), int(max_seq_len), int(attn_block_size), int(attn_block_stride_rows),
        bool(use_mx_scale), bool(use_pdl),
    )


# ---------------------------------------------------------------------------
# 9. Wave-4 W16 Zero-SMEM Direct 256-bit HMMA MoE Gate (+ Top-K) & W15 Fast Sampling V2
# ---------------------------------------------------------------------------
def _gate_topk_ext():
    return _load_pyext("vllm_moet_moe_gate_topk_fused_sm120", "moe_gate_topk_fused_sm120.cu")


def sm120_bf16_gate_hmma256_f32out(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor | None:
    if not (x.is_cuda and w_bf16.is_cuda and x.dtype == torch.bfloat16 and w_bf16.dtype == torch.bfloat16):
        return None
    if (x.data_ptr() & 31) != 0 or (w_bf16.data_ptr() & 31) != 0:
        return None
    return _gate_topk_ext().bf16_gate_hmma256_f32out(x, w_bf16)


def sm120_moe_gate_topk_fused(
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    bias: torch.Tensor,
    topk: int = 10,
    routed_scale: float = 1.0,
    bias_on_logits: bool = True,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _gate_topk_ext().moe_gate_topk_fused_sm120(
        x, w_bf16, bias, int(topk), float(routed_scale), bool(bias_on_logits), is_padding, None, None,
    )


def _sampling_fast_v2_ext():
    return _load_pyext("vllm_moet_sm120_sampling_fast_v2", "sm120_sampling_fast_v2.cu")


def sm120_apply_grammar_bitmask_v2(
    logits: torch.Tensor,
    logits_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    bitmask: torch.Tensor,
    mask_stride: int,
) -> None:
    _sampling_fast_v2_ext().apply_grammar_bitmask_sm120_v2(
        logits, logits_indices, cu_num_logits, bitmask, int(mask_stride)
    )


def sm120_compute_local_logits_stats_v2(
    target_local_argmax: torch.Tensor,
    target_local_max: torch.Tensor,
    target_local_sumexp: torch.Tensor,
    target_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    temperature: torch.Tensor,
    vocab_size: int,
    block_size: int = 8192,
) -> None:
    _sampling_fast_v2_ext().compute_local_logits_stats_sm120_v2(
        target_local_argmax, target_local_max, target_local_sumexp,
        target_logits, expanded_idx_mapping, expanded_local_pos,
        temperature, int(vocab_size), int(block_size),
    )


def sm120_resample_and_insert_v2(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    target_logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    draft_sampled: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    vocab_size: int,
    use_fp64: bool = False,
) -> None:
    _sampling_fast_v2_ext().resample_and_insert_sm120_v2(
        sampled, num_sampled, target_logits, cu_num_logits,
        expanded_idx_mapping, draft_sampled, temperature, seed, pos,
        int(vocab_size), bool(use_fp64),
    )


def warmup_sm120_flash_ops(device: torch.device | None = None) -> None:
    """Pre-load all AOT SM120 libraries & allocate static workspaces once before CUDA graph capture."""
    dev = device or torch.device(f"cuda:{torch.cuda.current_device()}")
    trellis_kv = os.environ.get("VLLM_MOET_FLASH_TRELLIS_KV", "0") == "1"
    compact_ws = os.environ.get("VLLM_MOET_FLASH_COMPACT_WS", "0") == "1"
    ws_rows = 32 if compact_ws else 128
    smqa_q, smqa_h = (16, 16) if compact_ws else (64, 32)
    fns = [
        lambda: _get_wk_ws(dev),
        lambda: _get_topk_ws(dev, ws_rows),
        lambda: get_fused_remap_vc_buf(dev, ws_rows),
        lambda: _ln_lib(),
        lambda: _glue_lib(),
        lambda: _zplane_muon_lib(),
        lambda: _zplane_muon_v2_lib(),
        lambda: _fast_ane_ext().warmup_argmax_state(),
        lambda: _gdp_post_fused_ext().warmup_gdp_post_fused_sm120((16 if compact_ws else 64) * 40),
        lambda: _small_n_splitk_ext().warmup_small_n_splitk_sm120(),
        lambda: _indexer_mega_v3_ext().warmup_indexer_mega_v3(ws_rows),
        lambda: _gate_topk_ext().warmup_gate_topk_sm120(),
        lambda: _sampling_fast_v2_ext().warmup_sampling_v2(ws_rows, 256),
        lambda: _norms_v2_ext(),
    ]
    if not trellis_kv:
        # Skip 129 MiB FP8 Sparse-MQA workspace when 4-bit trellis-kv is active!
        fns.insert(7, lambda: _smqa_fp8_ext().warmup_workspace_sm120(smqa_q, smqa_h, 64))
    for fn in fns:
        try:
            fn()
        except Exception:
            pass
