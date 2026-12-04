#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU + GPU verification tests for trellis_kv_qsa:
1. CPU reference test (no GPU needed): validates 132-byte engine layout, engine_table permutation,
   and QSA sparse attention in rotated space == unrotated space (H @ H^T = I).
2. GPU test (runs when CUDA is available): validates bitwise match of `store_trellis_cache`
   against `trellis_kv.reference.encode + to_engine_layout`, and validates `qsa_trellis_paged_attention`
   (splits=1, 4, 8; decode, MTP verify, prefill, padding rows, partial tail) against exact fp32 QSA ref.
"""
from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TRELLIS_REF_DIR = Path(os.environ.get("TRELLIS_KV_REPO", "../trellis-kv"))
if str(TRELLIS_REF_DIR) not in sys.path:
    sys.path.insert(0, str(TRELLIS_REF_DIR))
if str(THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(THIS_DIR.parent))

from trellis_kv import reference as R  # noqa: E402
from trellis_kv_qsa import build_engine_table_np, load_codebook_np  # noqa: E402


def _qsa_reference_attention_np(
    q: np.ndarray,           # [R, H_q, 256] fp32
    k_pages: np.ndarray,     # [B, P, H_kv, 256] fp32 (decoded unrotated K)
    v_pages: np.ndarray,     # [B, P, H_kv, 256] fp32 (decoded unrotated V)
    block_ids: np.ndarray,   # [R, block_topk] int32
    block_table: np.ndarray, # [N_req, max_pages] int32
    token_to_req: np.ndarray,# [R] int32
    positions: np.ndarray,   # [R] int64
    gate: np.ndarray,        # [R, H_q, 256] fp32
    compress_ratio: int = 4,
) -> np.ndarray:
    num_rows, num_heads, D = q.shape
    _, page_size, num_kv_heads, _ = k_pages.shape
    G = num_heads // num_kv_heads
    block_topk = block_ids.shape[1]
    scale = 1.0 / math.sqrt(D)
    out = np.zeros_like(q, dtype=np.float32)

    for r in range(num_rows):
        req = int(token_to_req[r])
        pos = int(positions[r])
        if req < 0 or pos < 0:
            continue
        seq_len = pos + 1
        visible = seq_len // compress_ratio
        expanded_count = min(visible, block_topk) * compress_ratio
        tail_start = visible * compress_ratio
        valid_count = expanded_count + (seq_len - tail_start)
        toks = []
        for c in range(valid_count):
            if c < expanded_count:
                blk = int(block_ids[r, c // compress_ratio])
                if blk >= 0:
                    toks.append(blk * compress_ratio + (c % compress_ratio))
            else:
                toks.append(tail_start + (c - expanded_count))
        if not toks:
            continue
        for kvh in range(num_kv_heads):
            ks, vs = [], []
            for t in toks:
                lp = t // page_size
                pp = int(block_table[req, lp])
                po = t % page_size
                ks.append(k_pages[pp, po, kvh])
                vs.append(v_pages[pp, po, kvh])
            K = np.stack(ks, axis=0)  # [S, 256]
            V = np.stack(vs, axis=0)  # [S, 256]
            for g in range(G):
                h = kvh * G + g
                scores = (K @ q[r, h]) * scale
                scores = scores - scores.max()
                probs = np.exp(scores)
                probs = probs / probs.sum()
                o = probs @ V
                out[r, h] = o * (1.0 / (1.0 + np.exp(-gate[r, h])))
    return out


class TestTrellisKvQsaCPU(unittest.TestCase):
    def test_codebook_and_engine_table_exact(self):
        cb = load_codebook_np()
        self.assertEqual(cb.shape, (4096,))
        tbl = build_engine_table_np(cb)
        ref_tbl = R.engine_table(cb, 12)
        np.testing.assert_array_equal(tbl.view(np.uint16), ref_tbl.view(np.uint16))

    def test_rotated_space_attention_invariance_and_132b_layout(self):
        rng = np.random.default_rng(42)
        cb = load_codebook_np()
        T, H_kv, H_q, D = 19, 2, 16, 256
        k = rng.standard_normal((T, H_kv, D)).astype(np.float32) * 0.5
        v = rng.standard_normal((T, H_kv, D)).astype(np.float32) * 0.5
        q = rng.standard_normal((3, H_q, D)).astype(np.float32) * 0.5
        gate = rng.standard_normal((3, H_q, D)).astype(np.float32)

        # Encode K, V into 132-byte engine layout
        k_codes, k_side = R.encode(k, cb, 12, rotate_input=True)
        v_codes, v_side = R.encode(v, cb, 12, rotate_input=True)
        k_cb, k_sw = R.to_engine_layout(k_codes, k_side)
        v_cb, v_sw = R.to_engine_layout(v_codes, v_side)

        # Verify 32-bit word window extraction matches engine_decode bitwise
        tbl = build_engine_table_np(cb)
        k_packed = np.concatenate([k_cb, k_sw], axis=1)  # [T*H_kv, 132]
        self.assertEqual(k_packed.shape, (T * H_kv, 132))
        dec_rot = np.empty((T * H_kv, D), dtype=np.float32)
        for row in range(T * H_kv):
            words = np.frombuffer(k_packed[row].tobytes(), dtype="<u4")
            side = int(words[32])
            prefix = side & 0xFF
            sc = np.frombuffer(np.uint16((side >> 8) & 0xFFFF).tobytes(), dtype="<f2")[0].astype(np.float32)
            for lane in range(32):
                cur = int(words[lane])
                prev = prefix if lane == 0 else (int(words[lane - 1]) >> 24)
                win = (cur << 8) | prev
                for j in range(8):
                    st = (win >> (4 * j)) & 0xFFF
                    dec_rot[row, lane * 8 + j] = float(tbl[st]) * float(sc)

        ref_rot = R.engine_decode(k_cb, k_sw, cb, 12, rotate_output=False)
        np.testing.assert_allclose(dec_rot, ref_rot, rtol=0, atol=0)

        # Verify QSA attention in rotated space == unrotated space
        k_unrot = R.rotate(dec_rot).reshape(T, H_kv, D)
        v_rot = R.engine_decode(v_cb, v_sw, cb, 12, rotate_output=False).reshape(T, H_kv, D)
        v_unrot = R.rotate(v_rot)

        # Build 2 pages of size 16
        page_size = 16
        k_pages = np.zeros((2, page_size, H_kv, D), dtype=np.float32)
        v_pages = np.zeros((2, page_size, H_kv, D), dtype=np.float32)
        for t in range(T):
            k_pages[t // page_size, t % page_size] = k_unrot[t]
            v_pages[t // page_size, t % page_size] = v_unrot[t]

        # Test positions 0 (tail only), 7 (1 complete block + 3 tail), 18 (4 blocks + 3 tail)
        positions = np.array([0, 7, 18], dtype=np.int64)
        block_ids = np.array([[0, -1, -1, -1], [0, -1, -1, -1], [3, 1, 0, 2]], dtype=np.int32)
        block_table = np.array([[0, 1]], dtype=np.int32)
        token_to_req = np.array([0, 0, 0], dtype=np.int32)

        o_unrot = _qsa_reference_attention_np(
            q, k_pages, v_pages, block_ids, block_table, token_to_req, positions, gate, compress_ratio=4
        )
        # Same attention computed in rotated space then unrotated
        k_pages_rot = np.zeros_like(k_pages)
        v_pages_rot = np.zeros_like(v_pages)
        for t in range(T):
            k_pages_rot[t // page_size, t % page_size] = dec_rot.reshape(T, H_kv, D)[t]
            v_pages_rot[t // page_size, t % page_size] = v_rot[t]
        q_rot = R.rotate(q)
        o_rot = _qsa_reference_attention_np(
            q_rot, k_pages_rot, v_pages_rot, block_ids, block_table, token_to_req, positions,
            np.zeros_like(gate), compress_ratio=4,
        )
        # Note sigmoid(0) = 0.5 -> multiply by 2, unrotate, then apply real gate
        o_via_rot = R.rotate(o_rot * 2.0) * (1.0 / (1.0 + np.exp(-gate)))
        max_err = np.max(np.abs(o_unrot - o_via_rot))
        self.assertLess(max_err, 5e-6, f"rotated vs unrotated mismatch: {max_err}")


class TestTrellisKvQsaCUDA(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("RUN_CUDA_TESTS", "0") == "1",
        "Set RUN_CUDA_TESTS=1 on a free GPU to run live CUDA parity tests",
    )
    def test_cuda_encode_and_qsa_attention_parity(self):
        import torch
        from trellis_kv_qsa import (
            TRELLIS_CACHE_BYTES,
            decode_trellis_rows,
            qsa_store_trellis_cache,
            qsa_trellis_paged_attention,
        )

        torch.manual_seed(123)
        dev = torch.device("cuda:0")
        cb = load_codebook_np()
        T, num_blocks, page_size, H_kv, H_q, D = 37, 4, 16, 2, 16, 256
        # vLLM QSA physical layout: [num_blocks, H_kv, page_size, 2*132] -> transpose(1,2).split(132, dim=-1)
        kv_phys = torch.zeros((num_blocks, H_kv, page_size, 2 * TRELLIS_CACHE_BYTES), dtype=torch.uint8, device=dev)
        k_cache, v_cache = kv_phys.transpose(1, 2).split(TRELLIS_CACHE_BYTES, dim=-1)

        k_in = torch.randn((T, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
        v_in = torch.randn((T, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.5
        # Non-trivial page permutation: logical pages [0, 1, 2] -> physical pages [2, 0, 3]
        block_table = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32, device=dev)
        slots = []
        for t in range(T):
            pp = int(block_table[0, t // page_size])
            slots.append(pp * page_size + (t % page_size))
        slot_mapping = torch.tensor(slots, dtype=torch.int64, device=dev)

        # 1. Verify store_trellis_cache matches trellis_kv.reference on unrotated (do_rotate=False) BITWISE
        k_rot_f32 = torch.from_numpy(R.rotate(k_in.float().cpu().numpy())).to(dev)
        qsa_store_trellis_cache(k_cache, slot_mapping, k_rot_f32, do_rotate=False)
        ref_codes, ref_side = R.encode(k_rot_f32.cpu().numpy(), cb, 12, rotate_input=False)
        ref_cb, ref_sw = R.to_engine_layout(ref_codes, ref_side)
        ref_132 = np.concatenate([ref_cb, ref_sw], axis=1).reshape(T, H_kv, 132)
        got_132 = torch.stack([k_cache[s // page_size, s % page_size] for s in slots]).cpu().numpy()
        np.testing.assert_array_equal(got_132, ref_132)

        # 2. Store real BF16 K and V with fused CUDA FWHT-256
        qsa_store_trellis_cache(k_cache, slot_mapping, k_in, do_rotate=True)
        qsa_store_trellis_cache(v_cache, slot_mapping, v_in, do_rotate=True)

        # Decode stored K/V back to fp32 to form the exact quantized reference
        k_flat = torch.stack([k_cache[s // page_size, s % page_size] for s in slots]).reshape(-1, 132)
        v_flat = torch.stack([v_cache[s // page_size, s % page_size] for s in slots]).reshape(-1, 132)
        k_dec = decode_trellis_rows(k_flat, do_unrotate=True).reshape(T, H_kv, D).cpu().numpy()
        v_dec = decode_trellis_rows(v_flat, do_unrotate=True).reshape(T, H_kv, D).cpu().numpy()
        k_pages_ref = np.zeros((num_blocks, page_size, H_kv, D), dtype=np.float32)
        v_pages_ref = np.zeros((num_blocks, page_size, H_kv, D), dtype=np.float32)
        for t, s in enumerate(slots):
            k_pages_ref[s // page_size, s % page_size] = k_dec[t]
            v_pages_ref[s // page_size, s % page_size] = v_dec[t]

        # 3. Test QSA sparse attention across splits=1, 4, 8 (including padding row!)
        q = torch.randn((4, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5
        gate = torch.randn((4, H_q, D), dtype=torch.bfloat16, device=dev)
        positions = torch.tensor([0, 11, 36, -1], dtype=torch.int64, device=dev)
        block_ids = torch.tensor(
            [[0, -1, -1, -1, -1, -1],
             [1, 0, -1, -1, -1, -1],
             [8, 5, 2, 0, 7, 3],
             [-1, -1, -1, -1, -1, -1]],
            dtype=torch.int32, device=dev,
        )
        token_to_req = torch.tensor([0, 0, 0, -1], dtype=torch.int32, device=dev)

        ref_out = _qsa_reference_attention_np(
            q.float().cpu().numpy(), k_pages_ref, v_pages_ref,
            block_ids.cpu().numpy(), block_table.cpu().numpy(),
            token_to_req.cpu().numpy(), positions.cpu().numpy(),
            gate.float().cpu().numpy(), compress_ratio=4,
        )

        outs = {}
        for splits in (1, 4, 8):
            out = torch.full_like(q, 123.0)
            qsa_trellis_paged_attention(
                q, k_cache, v_cache, block_ids, block_table, token_to_req, positions,
                4, False, out, gate, num_splits=splits,
            )
            got = out.float().cpu().numpy()
            outs[splits] = got
            # Padding row (idx 3) must be exact zero
            np.testing.assert_array_equal(got[3], 0.0)
            rel_l2 = np.linalg.norm(got[:3] - ref_out[:3]) / np.linalg.norm(ref_out[:3])
            max_err = np.max(np.abs(got[:3] - ref_out[:3]))
            self.assertLess(rel_l2, 5e-3, f"splits={splits} rel_l2={rel_l2}")
            self.assertLess(max_err, 1e-2, f"splits={splits} max_err={max_err}")
        self.assertLess(np.max(np.abs(outs[1] - outs[4])), 1e-5)
        self.assertLess(np.max(np.abs(outs[1] - outs[8])), 1e-5)


if __name__ == "__main__":
    unittest.main()
