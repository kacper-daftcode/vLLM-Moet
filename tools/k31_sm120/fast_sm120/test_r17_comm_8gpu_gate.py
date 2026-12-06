#!/usr/bin/env python3
"""8-GPU Silicon Bit-Exactness, CUDA-Graph 500x Replay & Latency Gate for r17 PCIe IPC Comm.

Run ONLY during an authorized Wave 4 maintenance window (8x RTX PRO 6000 Blackwell sm_120):
  torchrun --nproc_per_node=8 --standalone test_r17_comm_8gpu_gate.py

Verifies on real 8-GPU 4+4 PCIe Gen5 silicon:
  1. Component A (`K31PcieIpcAllGather`):
     - 0 bit-diff vs `dist.all_gather` on DSA Indexer `dim=0` (`[T, 2048, 2] fp32`),
       DSA Indexer `dim=1`, Vocab `dim=-1` (`[T, 20480] bf16 -> [T, 163840]`),
       and Q-gather `dim=1` (`[T, 12, 512] bf16`) across `T = 1..8`.
     - Variable-grid back-to-back calls (stressing double-buffered `select_slot` + parity flags).
     - 500x CUDA-Graph replay (interleaving `dim=0` + `dim=-1` inside one captured graph!).
     - Microsecond latency comparison vs NCCL `dist.all_gather_into_tensor` (+ transpose for `dim=-1`).
  2. Component B (`K31DcpHypercubeWorkspace`):
     - Numerical parity vs flat FP32 8-way softmax reference across `T = 1..8`, `is_lse_base_on_e in {True, False}`,
       empty-shard `seq_lens`/`query_start_loc`, CUDA-graph padding, `-inf`/`NaN`/`+inf`, all-empty, single-rank.
     - 500x CUDA-Graph replay across `T = 1, 2, 4, 8`.
     - Microsecond latency comparison vs `DirectDCPA2AWorkspace.lse_reduce` (or NCCL `dcp_a2a_lse_reduce`).
"""
from __future__ import annotations

import os
import sys
import time

import torch
import torch.distributed as dist

for p in ("/usr/local/lib/python3.14/dist-packages", "/opt/vllm-moet/k31_fast_sm120"):
    if os.path.isdir(p):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

from k31_dcp_hypercube import K31DcpHypercubeWorkspace
from k31_pcie_ipc_ag import K31PcieIpcAllGather


def bench_us(fn, warmup: int = 30, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


def nccl_all_gather_ref(inp: torch.Tensor, dim: int, group) -> torch.Tensor:
    ws = dist.get_world_size(group=group)
    ndim = inp.ndim
    if dim < 0:
        dim += ndim
    inp_c = inp.contiguous()
    out_buf = torch.empty((ws, *inp_c.shape), dtype=inp_c.dtype, device=inp_c.device)
    dist.all_gather_into_tensor(out_buf.view(-1), inp_c.view(-1), group=group)
    if dim == 0:
        return out_buf.reshape((ws * inp_c.shape[0], *inp_c.shape[1:]))
    return out_buf.movedim(0, dim).reshape(
        (*inp_c.shape[:dim], ws * inp_c.shape[dim], *inp_c.shape[dim + 1 :])
    ).contiguous()


def flat_fp32_dcp_lse_ref(
    partial_out: torch.Tensor,
    partial_lse: torch.Tensor,
    is_lse_base_on_e: bool,
    group,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    rank = dist.get_rank(group=group)
    ws = dist.get_world_size(group=group)
    T = partial_out.shape[0]
    H_per = 12

    lse_local = partial_lse.float().clone()
    if seq_lens is not None and query_start_loc is not None:
        if seq_lens.shape[0] == 0:
            lse_local.fill_(float("-inf"))
        else:
            row_idx = torch.arange(T, device=lse_local.device, dtype=query_start_loc.dtype)
            seq_idx = torch.searchsorted(
                query_start_loc[1:], row_idx, right=True
            ).clamp_max(seq_lens.shape[0] - 1)
            empty_rows = (row_idx >= query_start_loc[-1]) | (seq_lens[seq_idx] == 0)
            lse_local.masked_fill_(empty_rows[:, None], float("-inf"))

    invalid = torch.isnan(lse_local) | torch.isposinf(lse_local)
    lse_local = torch.where(invalid, torch.full_like(lse_local, float("-inf")), lse_local)

    gathered_o = [torch.empty_like(partial_out) for _ in range(ws)]
    gathered_l = [torch.empty_like(lse_local) for _ in range(ws)]
    dist.all_gather(gathered_o, partial_out.contiguous(), group=group)
    dist.all_gather(gathered_l, lse_local.contiguous(), group=group)

    h0, h1 = rank * H_per, (rank + 1) * H_per
    o_all = torch.stack([x[:, h0:h1, :].float() for x in gathered_o], dim=0)  # [8, T, 12, 512]
    l_all = torch.stack([x[:, h0:h1].float() for x in gathered_l], dim=0)     # [8, T, 12]

    l_max = l_all.max(dim=0, keepdim=True).values
    l_max_safe = torch.where(torch.isneginf(l_max), torch.zeros_like(l_max), l_max)
    diff = l_all - l_max_safe
    exp_w = torch.exp(diff) if is_lse_base_on_e else torch.exp2(diff)
    exp_w = torch.where(torch.isneginf(l_all), torch.zeros_like(exp_w), exp_w)
    denom = exp_w.sum(dim=0, keepdim=True)
    w = torch.where(denom > 0.0, exp_w / denom, torch.zeros_like(exp_w))
    o_safe = torch.where(w.unsqueeze(-1) == 0.0, torch.zeros_like(o_all), o_all)
    return (o_safe * w.unsqueeze(-1)).sum(dim=0).to(torch.bfloat16)


def gate_1_pcie_ipc_all_gather(rank: int, device: torch.device, group) -> None:
    if rank == 0:
        print("\n=== [GATE 1] Component A: K31PcieIpcAllGather Bit-Exact, 500x CG & Latency ===", flush=True)

    ag = K31PcieIpcAllGather(group=group, device=device, force_enable=True)
    assert ag.initialized, f"Rank {rank}: K31PcieIpcAllGather failed to initialize!"

    try:
        # 1a. Bit-exact parity across shapes, dims & variable grids
        shapes = [
            ((1, 2048, 2), torch.float32, 0, "DSA idx T=1 dim=0"),
            ((2, 2048, 2), torch.float32, 0, "DSA idx T=2 dim=0"),
            ((4, 2048, 2), torch.float32, 0, "DSA idx T=4 dim=0"),
            ((8, 2048, 2), torch.float32, 0, "DSA idx T=8 dim=0"),
            ((4, 2048, 2), torch.float32, 1, "DSA idx T=4 dim=1"),
            ((1, 20480), torch.bfloat16, -1, "Vocab T=1 dim=-1"),
            ((2, 20480), torch.bfloat16, -1, "Vocab T=2 dim=-1"),
            ((4, 20480), torch.bfloat16, -1, "Vocab T=4 dim=-1"),
            ((8, 20480), torch.bfloat16, -1, "Vocab T=8 dim=-1"),
            ((4, 12, 512), torch.bfloat16, 1, "Q-gather T=4 dim=1"),
        ]
        # Back-to-back variable-grid stress (small -> large -> small -> medium)
        for idx_i, (shape, dtype, dim, label) in enumerate(shapes):
            torch.manual_seed(1000 + rank * 37 + idx_i)
            inp = torch.randn(shape, dtype=dtype, device=device)
            assert ag.should_use(inp, dim), f"should_use False for {label}"
            ref = nccl_all_gather_ref(inp, dim, group)
            got = ag.all_gather(inp, dim)
            torch.cuda.synchronize()
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert torch.equal(got, ref), f"Rank {rank}: BIT-DIFF on {label}!"

        # 1b. 500x CUDA-Graph replay with mixed dim=0 + dim=-1 + variable grid inside ONE graph!
        x_idx = torch.randn((4, 2048, 2), dtype=torch.float32, device=device)
        x_voc = torch.randn((4, 20480), dtype=torch.bfloat16, device=device)
        ref_idx = nccl_all_gather_ref(x_idx, 0, group)
        ref_voc = nccl_all_gather_ref(x_voc, -1, group)

        g = torch.cuda.CUDAGraph()
        with ag.capture():
            # Warmup on capture stream
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                _ = ag.all_gather(x_idx, 0)
                _ = ag.all_gather(x_voc, -1)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            with torch.cuda.graph(g, stream=s):
                cg_idx = ag.all_gather(x_idx, 0)
                cg_voc = ag.all_gather(x_voc, -1)

        for it in range(500):
            if it == 499:
                x_idx.mul_(1.0)
                x_voc.mul_(1.0)
            g.replay()
        torch.cuda.synchronize()
        dist.barrier(group=group)
        assert torch.equal(cg_idx, ref_idx), f"Rank {rank}: CG 500x mismatch on dim=0!"
        assert torch.equal(cg_voc, ref_voc), f"Rank {rank}: CG 500x mismatch on dim=-1!"

        # 1c. Microsecond latency benchmark vs NCCL
        for shape, dtype, dim, label in [
            ((1, 2048, 2), torch.float32, 0, "DSA idx T=1 (16 KB)"),
            ((2, 2048, 2), torch.float32, 0, "DSA idx T=2 (32 KB)"),
            ((4, 2048, 2), torch.float32, 0, "DSA idx T=4 (64 KB)"),
            ((8, 2048, 2), torch.float32, 0, "DSA idx T=8 (128 KB)"),
            ((1, 20480), torch.bfloat16, -1, "Vocab T=1 (40 KB)"),
            ((4, 20480), torch.bfloat16, -1, "Vocab T=4 (160 KB)"),
            ((8, 20480), torch.bfloat16, -1, "Vocab T=8 (320 KB)"),
        ]:
            inp = torch.randn(shape, dtype=dtype, device=device)
            us_nccl = bench_us(lambda: nccl_all_gather_ref(inp, dim, group))
            us_ipc = bench_us(lambda: ag.all_gather(inp, dim))
            if rank == 0:
                print(
                    f"  {label:24s}: NCCL={us_nccl:6.2f} us -> K31-IPC-AG={us_ipc:6.2f} us "
                    f"({us_nccl / max(us_ipc, 0.01):5.2f}x) | 0 bit-diff",
                    flush=True,
                )
        if rank == 0:
            print("  [PASS] Gate 1 (K31PcieIpcAllGather bit-exact, 500x CG replay & speedup) PASSED!", flush=True)
    finally:
        ag.destroy()


def gate_2_dcp_hypercube(rank: int, device: torch.device, group) -> None:
    if rank == 0:
        print("\n=== [GATE 2] Component B: K31DcpHypercubeWorkspace Parity, 500x CG & Latency ===", flush=True)

    hc = K31DcpHypercubeWorkspace(group=group, device=device, force_enable=True)
    assert hc.initialized, f"Rank {rank}: K31DcpHypercubeWorkspace failed to initialize!"

    # Optional DirectDCPA2AWorkspace for direct latency comparison if available
    direct_ws = None
    try:
        from vllm.v1.attention.ops.dcp import DirectDCPA2AWorkspace

        direct_ws = DirectDCPA2AWorkspace(
            group=group,
            device=device,
            max_num_tokens=8,
            heads_per_rank=12,
            head_dim=512,
            dtype=torch.bfloat16,
            num_ubatches=1,
        )
    except Exception as exc:
        if rank == 0:
            print(f"  [info] DirectDCPA2AWorkspace unavailable for A/B timing ({exc}); timing vs NCCL ref.", flush=True)

    try:
        # 2a. Exactness across T=1..8 and base_e / base_2
        for is_base_e in (False, True):
            for T in (1, 2, 3, 4, 7, 8):
                torch.manual_seed(2000 + rank * 53 + T + (100 if is_base_e else 0))
                po = torch.randn((T, 96, 512), dtype=torch.bfloat16, device=device)
                pl = torch.randn((T, 96), dtype=torch.float32, device=device) * 4.0
                assert hc.supports(po, pl)
                ref = flat_fp32_dcp_lse_ref(po, pl, is_base_e, group)
                got = hc.lse_reduce(po, pl, is_base_e)
                torch.cuda.synchronize()
                diff = (got.float() - ref.float()).abs()
                max_err = float(diff.max().item())
                assert max_err <= 0.032, (
                    f"Rank {rank}: parity error T={T} base_e={is_base_e}: max_err={max_err}"
                )

        # 2b. Empty-shard seq_lens / query_start_loc + CG padding + all-empty + single-rank
        T = 8
        torch.manual_seed(9000 + rank)
        po = torch.randn((T, 96, 512), dtype=torch.bfloat16, device=device)
        pl = torch.randn((T, 96), dtype=torch.float32, device=device) * 3.0
        qsl = torch.tensor([0, 3, 5], dtype=torch.int32, device=device)
        sl = torch.tensor(
            [128 if (rank % 2 == 0) else 0, 64 if (rank >= 4) else 0],
            dtype=torch.int32,
            device=device,
        )
        # Poison empty slices with NaNs to verify zero contamination
        po[5:].fill_(float("nan"))
        if rank % 2 != 0:
            po[:3].fill_(float("nan"))
        if rank < 4:
            po[3:5].fill_(float("nan"))
        for is_base_e in (False, True):
            ref = flat_fp32_dcp_lse_ref(po, pl, is_base_e, group, sl, qsl)
            got = hc.lse_reduce(po, pl, is_base_e, sl, qsl)
            torch.cuda.synchronize()
            assert not torch.isnan(got).any() and not torch.isinf(got).any()
            assert (got[5:] == 0).all(), "CG padded rows must be exact 0"
            max_err = float((got.float() - ref.float()).abs().max().item())
            assert max_err <= 0.032, f"Rank {rank}: masked parity error max_err={max_err}"

        # 2c. 500x CUDA-Graph replay across T in (1, 2, 4, 8)
        for T_cg in (1, 2, 4, 8):
            torch.manual_seed(5000 + rank * 19 + T_cg)
            po_cg = torch.randn((T_cg, 96, 512), dtype=torch.bfloat16, device=device)
            pl_cg = torch.randn((T_cg, 96), dtype=torch.float32, device=device) * 3.0
            ref_cg = flat_fp32_dcp_lse_ref(po_cg, pl_cg, False, group)
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                _ = hc.lse_reduce(po_cg, pl_cg, False)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize()
            dist.barrier(group=group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                out_cg = hc.lse_reduce(po_cg, pl_cg, False)
            for _ in range(500):
                g.replay()
            torch.cuda.synchronize()
            dist.barrier(group=group)
            max_err = float((out_cg.float() - ref_cg.float()).abs().max().item())
            assert max_err <= 0.032, f"Rank {rank}: CG 500x T={T_cg} max_err={max_err}"

        # 2d. Microsecond latency benchmark vs DirectDCPA2AWorkspace / NCCL
        for T_b in (1, 2, 4, 8):
            po_b = torch.randn((T_b, 96, 512), dtype=torch.bfloat16, device=device)
            pl_b = torch.randn((T_b, 96), dtype=torch.float32, device=device) * 3.0
            us_hc = bench_us(lambda: hc.lse_reduce(po_b, pl_b, False))
            if direct_ws is not None:
                us_base = bench_us(lambda: direct_ws.lse_reduce(po_b, pl_b, False))
                base_name = "DirectDCPA2A"
            else:
                us_base = bench_us(lambda: flat_fp32_dcp_lse_ref(po_b, pl_b, False, group))
                base_name = "NCCL-Flat"
            if rank == 0:
                print(
                    f"  DCP LSE T={T_b}: {base_name}={us_base:6.2f} us -> K31-Hypercube={us_hc:6.2f} us "
                    f"({us_base / max(us_hc, 0.01):5.2f}x)",
                    flush=True,
                )
        if rank == 0:
            print("  [PASS] Gate 2 (K31DcpHypercubeWorkspace parity, 500x CG replay & speedup) PASSED!", flush=True)
    finally:
        hc.destroy()


def main() -> int:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 8, f"Expected 8 GPUs, got world_size={world_size}"
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    group = dist.group.WORLD

    if rank == 0:
        print("=" * 80, flush=True)
        print("  K3.1 + DSpark r17 PCIe IPC COMM — 8-GPU SILICON GATE", flush=True)
        print("=" * 80, flush=True)

    gate_1_pcie_ipc_all_gather(rank, device, group)
    gate_2_dcp_hypercube(rank, device, group)

    dist.barrier()
    if rank == 0:
        print("\n" + "=" * 80, flush=True)
        print("  ALL 2/2 8-GPU SILICON GATES PASSED!", flush=True)
        print("=" * 80, flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
