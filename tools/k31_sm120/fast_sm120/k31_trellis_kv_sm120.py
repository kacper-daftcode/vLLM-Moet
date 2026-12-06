"""Runtime module for Kimi-K3.1-Pro 400-byte Trellis-4 (L=12, lloyd_kv12a) KV cache on SM120.

Gated by VLLM_MOET_K31_TRELLIS_KV=1 (default 1 when installed in k31-hybrid-r4).
Provides:
  - pre-rotation of decode-only W_UK_T / W_UV weights by diag(H_256, H_256) (0.0 us decode rotation!)
  - trellis_encode_insert: fused FWHT-256 + fp16 RMS + L=12 Viterbi + direct scatter to [N, 400]
  - prepare_mqa_fp8_cache: gather + in-smem expand (400B -> 656B fp8_ds_mla) for FlashInfer sparse_mla_sm120
  - trellis_gather_upconvert_bf16: drop-in cp_gather_and_upconvert for chunked prefill
"""
from __future__ import annotations

import functools
import importlib.util
import os
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_EXT_DIR = Path(os.environ.get("K31_FAST_SM120_EXT_DIR", str(_HERE / "ext")))
_CB_PATH = Path(os.environ.get("K31_TRELLIS_CODEBOOK", str(_HERE / "lloyd_kv12a_q.npy")))

TRELLIS_KV = os.environ.get("VLLM_MOET_K31_TRELLIS_KV", "0") == "1"
DRAFT_TRELLIS_KV = os.environ.get(
    "VLLM_MOET_K31_DRAFT_TRELLIS_KV",
    "1" if TRELLIS_KV else "0",
) == "1"
ROW_BYTES = 400


@functools.lru_cache(maxsize=1)
def trellis_ext():
    build_dir = _EXT_DIR / "k31_trellis_kv_sm120"
    so_path = build_dir / "k31_trellis_kv_sm120.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("k31_trellis_kv_sm120", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise RuntimeError(f"Precompiled k31_trellis_kv_sm120.so not found at {so_path}")


class _DevState:
    def __init__(self, device: torch.device):
        self.device = device
        cb_np = np.load(str(_CB_PATH)).astype(np.float32)
        self.cb = torch.from_numpy(cb_np).to(device=device, dtype=torch.float32).contiguous()
        # Engine little-endian nibble-window FP16 dequant table [4096] uint16 for dense Trellis-4 MLA decode
        e = np.arange(4096, dtype=np.int32)
        states = ((e & 15) << 8) | (e & 0xF0) | (e >> 8)
        tab_f16 = cb_np[states].astype(np.float16).view(np.uint16)
        self.tab_fp16 = torch.from_numpy(np.ascontiguousarray(tab_f16)).to(device=device).contiguous()
        # Decode scratch: supports up to 8 tokens x 2048 topk = 16,384 rows (~10.7 MB, shared across all 24 layers!)
        self.dec_max_rows = 8 * 2048
        self.dec_fp8 = torch.empty((self.dec_max_rows, 656), dtype=torch.uint8, device=device)
        self.dec_idx = torch.empty((self.dec_max_rows,), dtype=torch.int32, device=device)
        # Dense split-KV MLA decode scratch (shared across draft layers, CUDA-graph-safe)
        self.mla_mid_o: torch.Tensor | None = None
        self.mla_mid_lse: torch.Tensor | None = None
        # Prefill Viterbi global traceback scratch: 1024 tiles = 32 MB (chunked loop in CUDA)
        self.pf_tb: torch.Tensor | None = None
        self.pf_best: torch.Tensor | None = None
        self.pf_rms: torch.Tensor | None = None
        # Dummy tiny tensors for T <= 16 fused in-smem path (never touched by kernel)
        self.dummy_tb = torch.empty((256 * 32 * 2,), dtype=torch.int32, device=device)
        self.dummy_best = torch.empty((2,), dtype=torch.int32, device=device)
        self.dummy_rms = torch.empty((2,), dtype=torch.int16, device=device)

    def mla_decode_scratch(self, B: int, H: int, splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        need_o = B * H * splits * 512
        need_lse = B * H * splits
        if self.mla_mid_o is None or self.mla_mid_o.numel() < need_o:
            cap_b = max(B, 8)
            cap_h = max(H, 12)
            cap_s = max(splits, 128)
            self.mla_mid_o = torch.empty((cap_b * cap_h * cap_s * 512,), dtype=torch.float32, device=self.device)
            self.mla_mid_lse = torch.empty((cap_b * cap_h * cap_s,), dtype=torch.float32, device=self.device)
        return (
            self.mla_mid_o[:need_o].view(B, H, splits, 512),
            self.mla_mid_lse[:need_lse].view(B, H, splits),
        )

    def prefill_scratch(self, need_tiles: int):
        cap = min(max(need_tiles, 256), 1024)  # 1024 tiles (512 tok/chunk) = 32 MB max scratch
        if self.pf_tb is None or self.pf_best.numel() < cap:
            self.pf_tb = torch.empty((cap * 256 * 32,), dtype=torch.int32, device=self.device)
            self.pf_best = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self.pf_rms = torch.empty((cap,), dtype=torch.int16, device=self.device)
        return self.pf_tb, self.pf_best, self.pf_rms


_STATES: dict[int, _DevState] = {}


def _state(device: torch.device) -> _DevState:
    idx = device.index if device.index is not None else 0
    st = _STATES.get(idx)
    if st is None:
        st = _STATES[idx] = _DevState(device)
    return st


def hadamard512(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 256:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    h256 = (h / 16.0).to(device=device, dtype=torch.float32)
    return torch.block_diag(h256, h256)


def prerotate_absorbed_weights(w_uk_t: torch.Tensor, w_uv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-rotate W_UK_T [H, P, 512] and W_UV [H, 512, V] by diag(H_256, H_256) once after weight load.

    Because H = diag(H_256, H_256) is symmetric orthonormal (H^2 = I):
      (q_nope @ (W_UK_T @ H)) . (c @ H)^T == (q_nope @ W_UK_T) . c^T
      (sum p_i (c_i @ H)) @ (H @ W_UV)    == (sum p_i c_i) @ W_UV
    Eliminates 100% of decode rotation kernels!
    """
    h512 = hadamard512(w_uk_t.device)
    uk_rot = torch.matmul(w_uk_t.float(), h512).to(w_uk_t.dtype).contiguous()
    uv_rot = torch.matmul(h512, w_uv.float()).to(w_uv.dtype).contiguous()
    return uk_rot, uv_rot


def trellis_encode_insert(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    T = int(kv_c_normed.shape[0])
    if T == 0 or kv_cache.numel() == 0:
        return
    st = _state(kv_c_normed.device)
    rope = k_pe.reshape(T, -1)
    if kv_c_normed.dtype != torch.bfloat16:
        kv_c_normed = kv_c_normed.to(torch.bfloat16)
    if kv_c_normed.stride(-1) != 1:
        kv_c_normed = kv_c_normed.contiguous()
    if rope.dtype != torch.bfloat16:
        rope = rope.to(torch.bfloat16)
    if rope.stride(-1) != 1:
        rope = rope.contiguous()
    if slot_mapping.dtype != torch.int64:
        slot_mapping = slot_mapping.to(torch.int64)
    # CRITICAL: pass kv_cache ZERO-COPY (never .reshape()/.contiguous() on extensible_kv_cache!)
    kv_u8 = kv_cache.view(torch.uint8)
    if T <= 16:
        tb, best, rms = st.dummy_tb, st.dummy_best, st.dummy_rms
    else:
        tb, best, rms = st.prefill_scratch(T * 2)
    trellis_ext().trellis_encode_insert_sm120(
        kv_c_normed, rope, kv_u8, slot_mapping.contiguous().view(-1), st.cb, tb, best, rms
    )


def prepare_mqa_fp8_cache(
    kv_cache: torch.Tensor,
    topk_indices_physical: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather & expand 400B trellis rows referenced by topk_indices_physical -> 64-row 656B fp8_ds_mla pages.

    Returns (fp8_pages [num_pages, 64, 656] uint8, remapped_indices [T, topk] int32).
    """
    T, topk = int(topk_indices_physical.shape[0]), int(topk_indices_physical.shape[1])
    # ZERO-COPY view: kv_cache arrives as [num_pages, 64, 400] from flat_kv_row_view.view(-1, 64, 400)
    # which is already stride (64*400, 400, 1) -> view(-1, 400) is zero-copy!
    kv_flat = kv_cache.view(torch.uint8).view(-1, ROW_BYTES)
    st = _state(kv_cache.device)
    total = T * topk

    # Fast CUDA-graph-safe decode path (T * topk <= dec_max_rows, e.g. T <= 16, topk = 2048):
    if total <= st.dec_max_rows and (total % 64 == 0):
        sc_fp8 = st.dec_fp8[:total]
        out_idx = st.dec_idx[:total].view(T, topk)
        trellis_ext().trellis_gather_expand_decode_sm120(
            kv_flat, topk_indices_physical.contiguous(), sc_fp8, out_idx
        )
        return sc_fp8.view(-1, 64, 656), out_idx

    # Prefill path (T > 16): deduplicate referenced physical rows -> expand ONLY U unique rows once!
    valid_mask = topk_indices_physical >= 0
    valid_vals = topk_indices_physical[valid_mask]
    if valid_vals.numel() == 0:
        empty_pages = st.dec_fp8[:64].view(1, 64, 656)
        return empty_pages, topk_indices_physical
    uniq_ids, inv = torch.unique(valid_vals, return_inverse=True)
    U = int(uniq_ids.numel())
    u_pad = ((U + 63) // 64) * 64
    sc_fp8 = torch.empty((u_pad, 656), dtype=torch.uint8, device=kv_cache.device)
    trellis_ext().trellis_gather_expand_unique_sm120(
        kv_flat, uniq_ids.to(torch.int32).contiguous(), sc_fp8
    )
    remapped = torch.full_like(topk_indices_physical, -1)
    remapped[valid_mask] = inv.to(torch.int32)
    return sc_fp8.view(-1, 64, 656), remapped


def trellis_gather_upconvert_bf16(
    src_cache: torch.Tensor,
    dst: torch.Tensor,
    block_table: torch.Tensor,
    workspace_starts: torch.Tensor,
    batch_size: int,
    seq_starts: torch.Tensor | None = None,
) -> None:
    trellis_ext().trellis_gather_upconvert_bf16_sm120(
        src_cache.view(torch.uint8), dst, block_table, workspace_starts, int(batch_size), seq_starts
    )


def trellis_decode_q_concat_insert(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor | None = None,
    cos_sin_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused GPT-J fp32 RoPE + BF16 mqa_q=[ql_nope|q_pe] + Trellis-4 400B encode/insert (DSpark draft)."""
    B, H = int(ql_nope.shape[0]), int(ql_nope.shape[1])
    mqa_q = torch.empty((B, H, 576), dtype=torch.bfloat16, device=ql_nope.device)
    if B == 0:
        return mqa_q
    st = _state(ql_nope.device)
    if ql_nope.dtype != torch.bfloat16:
        ql_nope = ql_nope.to(torch.bfloat16)
    if ql_nope.stride(-1) != 1:
        ql_nope = ql_nope.contiguous()
    if q_pe.dtype != torch.bfloat16:
        q_pe = q_pe.to(torch.bfloat16)
    if q_pe.stride(-1) != 1:
        q_pe = q_pe.contiguous()
    if kv_c_normed.dtype != torch.bfloat16:
        kv_c_normed = kv_c_normed.to(torch.bfloat16)
    if kv_c_normed.stride(-1) != 1:
        kv_c_normed = kv_c_normed.contiguous()
    rope = k_pe.reshape(B, -1)
    if rope.dtype != torch.bfloat16:
        rope = rope.to(torch.bfloat16)
    if rope.stride(-1) != 1:
        rope = rope.contiguous()
    if slot_mapping.dtype != torch.int64:
        slot_mapping = slot_mapping.to(torch.int64)
    if positions is not None and positions.dtype != torch.int64:
        positions = positions.to(torch.int64)
    if cos_sin_cache is not None and cos_sin_cache.dtype != torch.float32:
        cos_sin_cache = cos_sin_cache.to(torch.float32)
    kv_u8 = kv_cache.view(torch.uint8)
    if B <= 16:
        trellis_ext().trellis_decode_q_concat_insert_sm120(
            ql_nope,
            q_pe,
            kv_c_normed,
            rope,
            kv_u8,
            slot_mapping.contiguous().view(-1),
            mqa_q,
            st.cb,
            positions.contiguous().view(-1) if positions is not None else None,
            cos_sin_cache.contiguous() if cos_sin_cache is not None else None,
        )
    else:
        # Fallback for >16 decode tokens: apply RoPE via vllm ops + general trellis_encode_insert
        q_pe_rot = q_pe.clone()
        k_pe_rot = rope.clone()
        if positions is not None and cos_sin_cache is not None:
            import vllm._custom_ops as ops
            ops.rotary_embedding(positions, q_pe_rot, k_pe_rot.unsqueeze(1), 64, cos_sin_cache, False)
        mqa_q[..., :512].copy_(ql_nope)
        mqa_q[..., 512:].copy_(q_pe_rot)
        trellis_encode_insert(kv_c_normed, k_pe_rot, kv_u8, slot_mapping)
    return mqa_q


def trellis_mla_decode(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    num_kv_splits: int = 0,
    sliding_window: int | None = None,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SM120 Tensor-Core split-KV dense Trellis-4 MLA decode reading 400B rows directly from paged cache."""
    out_dtype = q.dtype if q.dtype == torch.bfloat16 else torch.bfloat16
    B, H = int(q.shape[0]), int(q.shape[1])
    num_reqs = int(seq_lens.shape[0])
    out = torch.empty((B, H, 512), dtype=out_dtype, device=q.device)
    lse = torch.empty((B, H), dtype=torch.float32, device=q.device)
    if B == 0 or num_reqs == 0:
        return out, lse
    q_f16 = q.to(torch.float16).contiguous()
    if num_kv_splits <= 0:
        num_kv_splits = 376
    num_kv_splits = max(1, min(int(num_kv_splits), 512))
    st = _state(q.device)
    mid_o, mid_lse = st.mla_decode_scratch(B, H, num_kv_splits)
    trellis_ext().trellis_mla_decode_sm120(
        q_f16,
        kv_cache.view(torch.uint8),
        block_table.to(torch.int32).contiguous(),
        seq_lens.to(torch.int32).contiguous(),
        st.tab_fp16,
        mid_o,
        mid_lse,
        out,
        lse,
        float(scale),
        int(num_kv_splits),
        int(sliding_window or 0),
        bool(causal),
    )
    return out, lse
