#!/usr/bin/env python3
"""The 12-head sparse-MLA prefill kernel (patch_flashinfer_heads12.py) on one GPU, through the call vLLM makes
(flashinfer.mla.trtllm_batch_decode_with_kv_cache_mla with the FP8 656-byte rows of Kimi-K3.1-Pro's sparse layers:
512 latent + 64 rotary dimensions, top-k 2048, power-of-two scales).

  1. the resolver offers a prefill kernel for 12 heads (without the patch it offers the decode kernel only);
  2. a prefill call with 12 heads equals, bit for bit, the first 12 heads of the same call with the query padded to
     16 heads by zero rows (the 16-head instantiation ships in the package): the padded tile is the same computation;
  3. the first 64 tokens of the prefill call against a 64-token call, which the policy sends to the decode kernel:
     two different kernels on the same inputs (cosine per token);
  4. time of a call of --tokens tokens (default 4096) with 12 heads, and with 16 padded heads.

    python3 mla_heads12_check.py [--tokens 4096] [--rows 131072] [--topk 2048] [--check-tokens 256]

Exit 0 = 1-3 hold. Needs a GPU.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

D_NOPE, D_ROPE, D_QK, D_V, ROW, PAGE = 512, 64, 576, 512, 656, 64
QK_NOPE_HEAD, HEADS = 128, 12


def fp8_cache(rows: int, seed: int, device) -> torch.Tensor:
    """Valid FP8 rows [rows, 656]: E4M3 latent bytes (no NaN code), four power-of-two fp32 scales, bf16 rotary part."""
    rng = np.random.default_rng(seed)
    out = np.empty((rows, ROW), dtype=np.uint8)
    codes = rng.integers(0, 0x7F, size=(rows, D_NOPE), dtype=np.uint8) | (rng.integers(0, 2, size=(rows, D_NOPE), dtype=np.uint8) << 7)
    out[:, :D_NOPE] = codes
    scales = (2.0 ** rng.integers(-14, -8, size=(rows, 4))).astype(np.float32)
    out[:, D_NOPE:D_NOPE + 16] = scales.view(np.uint8).reshape(rows, 16)
    rope = torch.from_numpy((rng.standard_normal((rows, D_ROPE)) * 0.05).astype(np.float32)).to(torch.bfloat16)
    out[:, D_NOPE + 16:] = rope.view(torch.uint8).reshape(rows, D_ROPE * 2).numpy()
    return torch.from_numpy(out).to(device)


class Call:
    def __init__(self, cache: torch.Tensor, topk: int):
        import flashinfer.mla as mla

        self.fn = mla.trtllm_batch_decode_with_kv_cache_mla
        self.cache = cache.view(-1, PAGE, ROW).unsqueeze(1)
        self.topk = topk
        self.workspace = torch.zeros(394 * 1024 * 1024, dtype=torch.uint8, device=cache.device)
        self.scale = 1.0 / float(QK_NOPE_HEAD + D_ROPE) ** 0.5

    def __call__(self, q: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        out = torch.empty((q.shape[0], q.shape[1], D_V), dtype=q.dtype, device=q.device)
        self.fn(query=q.unsqueeze(1), kv_cache=self.cache, workspace_buffer=self.workspace, qk_nope_head_dim=QK_NOPE_HEAD,
                kv_lora_rank=D_NOPE, qk_rope_head_dim=D_ROPE, block_tables=idx.unsqueeze(1), seq_lens=None,
                max_seq_len=self.topk, out=out.unsqueeze(1), bmm1_scale=self.scale, bmm2_scale=1.0,
                sparse_mla_top_k=self.topk, kv_scale_format="pow2_fp32")
        torch.cuda.synchronize()
        return out


def inputs(tokens: int, rows: int, topk: int, seed: int, device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((tokens, HEADS, D_QK), generator=g) * 0.05).to(torch.bfloat16).to(device)
    idx = torch.randint(0, rows, (tokens, topk), generator=g, dtype=torch.int32)
    # the first tokens of a prompt have fewer candidates than top-k: the tail of their rows is padding (-1)
    for t in range(min(tokens, 32)):
        idx[t, 64 * (t + 1):] = -1
    return q, idx.to(device)


def pad16(q: torch.Tensor) -> torch.Tensor:
    out = torch.zeros((q.shape[0], 16, q.shape[2]), dtype=q.dtype, device=q.device)
    out[:, :HEADS] = q
    return out


def timed(fn, reps: int = 5) -> float:
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--check-tokens", type=int, default=256)
    ap.add_argument("--rows", type=int, default=131072)
    ap.add_argument("--topk", type=int, default=2048)
    args = ap.parse_args()
    device = torch.device("cuda")
    from flashinfer.mla._sparse_mla_sm120 import _policy

    offered = {h: sorted(_policy._candidates(_policy._MODEL_TYPE_DSV3_2, h, args.topk, PAGE, False)) for h in (8, 12, 16)}
    has12 = 1 in offered[12]
    print(f"1. variants offered (0 decode, 1 single-group prefill): {offered}: {'ok' if has12 else 'NOT ok - the 12-head prefill is missing'}",
          flush=True)
    if not has12:
        print("FAIL")
        return 1
    ok = True
    call = Call(fp8_cache(args.rows, 3, device), args.topk)

    q, idx = inputs(args.check_tokens, args.rows, args.topk, 17, device)
    out12 = call(q, idx)
    out16 = call(pad16(q), idx)[:, :HEADS]
    same = bool(torch.equal(out12.view(torch.int16), out16.contiguous().view(torch.int16)))
    alive = bool(torch.isfinite(out12.float()).all()) and int(torch.count_nonzero(out12)) > out12.numel() // 2
    ok &= same and alive
    print(f"2. {args.check_tokens} tokens: the 12-head prefill equals the first 12 heads of the 16-head prefill with zero query rows "
          f"bit for bit: {same}; finite and non-zero: {alive}: {'ok' if same and alive else 'NOT ok'}", flush=True)

    dec = call(q[:64].contiguous(), idx[:64].contiguous())
    cos = torch.nn.functional.cosine_similarity(dec.float().reshape(64, -1), out12[:64].float().reshape(64, -1), dim=1)
    good = float(cos.min()) > 0.999
    ok &= good
    print(f"3. the first 64 tokens against a 64-token call (decode kernel): cosine per token min {float(cos.min()):.6f}, "
          f"mean {float(cos.mean()):.6f}: {'ok' if good else 'NOT ok'}", flush=True)

    qb, ib = inputs(args.tokens, args.rows, args.topk, 23, device)
    qb16 = pad16(qb)
    t12, t16 = timed(lambda: call(qb, ib)), timed(lambda: call(qb16, ib))
    print(f"4. {args.tokens} tokens x top-{args.topk}, one layer, one rank: 12 heads {t12 * 1e3:.2f} ms ({args.tokens / t12 / 1e3:.1f} k tokens/s), "
          f"16 padded heads {t16 * 1e3:.2f} ms ({args.tokens / t16 / 1e3:.1f} k tokens/s)", flush=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
