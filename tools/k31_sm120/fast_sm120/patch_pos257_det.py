#!/usr/bin/env python3
"""Idempotent patcher eliminating the exact pos=257 (t=256) prefill nondeterminism
cliff and the T=9..512 b12x tile_m=16 resident-vs-scratch BF16 mismatch on
Kimi-K3.1-Pro (vllm-moet-sm120:k31-hybrid-r8 -> r9):

  1. vllm/model_executor/kernels/attention/dsa/dcp_indexer_cutedsl.py:
       - Eliminate the CTA-wide multi-warp atomic_add(committed_count_smem, 1)
         output-ordering race in StableTopKFromGatheredCandidatesKernel.radix_pass
         (lines 512-533), which was single-warp deterministic (Warp 0 only) for
         t = 0..255 (<= 32 keys/rank under DCP=8) and started racing Warp 0 vs
         Warp 1 (tid = 32, Rank 0's 33rd key) at exact t = 256 (pos = 257)!
       - Replace atomic_add scatter with a deterministic CTA-wide prefix sum
         (block_scan_inclusive_i32), AND add a fast deterministic block-scan path
         for total_valid <= topk (skipping all 5 radix passes for seq_len <= 2048).
  2. vllm/model_executor/kernels/attention/dsa/dcp_topk_pingpong_cutedsl.py:
       - Apply the identical deterministic _block_scan_inclusive_i32 replacement
         in StableTopKFromPingPongCandidatesKernel._radix_pass (lines 280-303)
         for total_valid > topk.
  3. vllm/model_executor/layers/sparse_attn_indexer.py:
       - For ultra-long prefills where a single DCP rank's local shard exceeds
         topk_tokens (chunk.max_seqlen_k > topk_tokens, i.e., global seq_len > 16,384
         under DCP=8), canonically sort each row's local top-k indices descending
         before _merge_dcp_topk_global so top_k_per_row_prefill's internal atomic
         order cannot reintroduce nondeterminism past 16K context. Zero cost for
         all seq_len <= 16,384.
  4. flashinfer/experimental/b12x/moe/fused_moe/_impl.py:
       - Under B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1 with w4a8_mx, select tile_m=32
         instead of tile_m=16 in _select_dynamic_tile_mn so resident (E=224..512)
         and scratch (E=64) both use the materialized FP32 intermediate FC2
         accumulation path (1x BF16 cast) for T = 9..512, eliminating the 3x BF16
         slice-rounding mismatch under PREFILL_WARM=128 caught on T = 256..260
         (and eliminating the 2.59 s cold tile_m=16 CuTeDSL JIT compile).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 det pos257 dcp-topk + b12x-m32"


def patch_file(
    path: Path,
    replacements: list[tuple[str, str]],
    label: str,
    *,
    check: bool = False,
) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        n = new_text.count(old)
        if n != 1:
            raise RuntimeError(
                f"Anchor found {n} times (expected 1) in {path} ({label}):\n{old[:240]!r}"
            )
        new_text = new_text.replace(old, new, 1)
    compile(new_text, str(path), "exec")
    if check:
        print(f"[ok  ] {label}: patch applies cleanly (not written)")
        return
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm

        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site

    # 1. dcp_indexer_cutedsl.py: deterministic block-scan output in StableTopKFromGatheredCandidatesKernel
    old_dcp_radix = """            threshold = threshold_bin_smem.load()
            should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    selected = bin_idx > threshold
                    if should_include_threshold:
                        selected = selected or bin_idx == threshold
                    if selected:
                        dst = cute.arch.atomic_add(
                            committed_count_smem,
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                        if dst < Int32(topk):
                            # Padding keys are 0 and decode to -1.
                            token_id = Int32(-1)
                            if key != Uint64(0):
                                id_key = Uint32(key >> Uint64(id_shift))
                                token_id = recast_val(~id_key & Uint32(id_mask), Int32)
                            output[dst] = token_id
            cute.arch.sync_threads()"""

    new_dcp_radix = f"""            # {MARK}: deterministic CTA-wide prefix sum instead of multi-warp atomic_add
            threshold = threshold_bin_smem.load()
            should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
            selected_count = Int32(0)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    selected = bin_idx > threshold
                    if should_include_threshold:
                        selected = selected or bin_idx == threshold
                    if selected:
                        selected_count += Int32(1)
            selected_prefix = block_scan_inclusive_i32(
                selected_count,
                lane,
                warp_id,
                warp_totals_smem,
                warps_per_block,
            )
            committed_base = committed_count_smem.load()
            dst = committed_base + selected_prefix - selected_count
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    selected = bin_idx > threshold
                    if should_include_threshold:
                        selected = selected or bin_idx == threshold
                    if selected:
                        if dst < Int32(topk):
                            # Padding keys are 0 and decode to -1.
                            token_id = Int32(-1)
                            if key != Uint64(0):
                                id_key = Uint32(key >> Uint64(id_shift))
                                token_id = recast_val(~id_key & Uint32(id_mask), Int32)
                            output[dst] = token_id
                        dst += Int32(1)
            cute.arch.sync_threads()
            if tid == Int32(tb_size - 1):
                committed_count_smem.store(committed_base + selected_prefix)
            cute.arch.sync_threads()"""

    old_dcp_dev = """            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(shared_storage, 8)
            committed_count_smem = storage.committed_count.data_ptr()
            prefix_smem = storage.prefix_s.data_ptr()
            for i in range(tid, topk, tb_size):
                output_row[i] = Int32(-1)

            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank = Int32((key_idx * tb_size) // topk)
                cand = tid + Int32((key_idx * tb_size) % topk)
                score = Float32(input[src_rank, row, cand, 0])
                token_id = Int32(input[src_rank, row, cand, 1])
                keys[key_idx] = stable_key(score, token_id)

            if tid == Int32(0):
                committed_count_smem.store(Int32(0))
                prefix_smem.store(Uint64(0))
            cute.arch.sync_threads()

            step = Int32(0)
            finished = Int32(0)
            while finished == Int32(0) and step < Int32(radix_passes - 1):
                finished = radix_pass(
                    keys,
                    output_row,
                    storage,
                    tid,
                    step,
                    radix_bits,
                    False,
                )
                step += Int32(1)

            if finished == Int32(0):
                radix_pass(
                    keys,
                    output_row,
                    storage,
                    tid,
                    Int32(radix_passes - 1),
                    final_radix_bits,
                    True,
                )"""

    new_dcp_dev = """            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(shared_storage, 8)
            committed_count_smem = storage.committed_count.data_ptr()
            running_count_smem = storage.running_count.data_ptr()
            prefix_smem = storage.prefix_s.data_ptr()
            warp_totals_smem = storage.warp_totals.get_tensor(
                cute.make_layout((1, warps_per_block))
            )
            for i in range(tid, topk, tb_size):
                output_row[i] = Int32(-1)

            valid_count = Int32(0)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                src_rank = Int32((key_idx * tb_size) // topk)
                cand = tid + Int32((key_idx * tb_size) % topk)
                score = Float32(input[src_rank, row, cand, 0])
                token_id = Int32(input[src_rank, row, cand, 1])
                key = stable_key(score, token_id)
                keys[key_idx] = key
                if key != Uint64(0):
                    valid_count += Int32(1)

            if tid == Int32(0):
                committed_count_smem.store(Int32(0))
                prefix_smem.store(Uint64(0))
            cute.arch.sync_threads()

            lane = cute.arch.lane_idx()
            warp_id = cute.arch.warp_idx()
            valid_prefix = block_scan_inclusive_i32(
                valid_count,
                lane,
                warp_id,
                warp_totals_smem,
                warps_per_block,
            )
            if tid == Int32(tb_size - 1):
                running_count_smem.store(valid_prefix)
            cute.arch.sync_threads()

            total_valid = running_count_smem.load()
            if total_valid <= Int32(topk):
                dst = valid_prefix - valid_count
                for key_idx in cutlass.range_constexpr(keys_per_thread):
                    key = keys[key_idx]
                    if key != Uint64(0):
                        id_key = Uint32(key >> Uint64(id_shift))
                        output_row[dst] = recast_val(~id_key & Uint32(id_mask), Int32)
                        dst += Int32(1)
            else:
                step = Int32(0)
                finished = Int32(0)
                while finished == Int32(0) and step < Int32(radix_passes - 1):
                    finished = radix_pass(
                        keys,
                        output_row,
                        storage,
                        tid,
                        step,
                        radix_bits,
                        False,
                    )
                    step += Int32(1)

                if finished == Int32(0):
                    radix_pass(
                        keys,
                        output_row,
                        storage,
                        tid,
                        Int32(radix_passes - 1),
                        final_radix_bits,
                        True,
                    )"""

    patch_file(
        site / "vllm/model_executor/kernels/attention/dsa/dcp_indexer_cutedsl.py",
        [(old_dcp_radix, new_dcp_radix), (old_dcp_dev, new_dcp_dev)],
        "dcp_indexer_cutedsl.py",
        check=args.check,
    )

    # 2. dcp_topk_pingpong_cutedsl.py: deterministic block-scan output in StableTopKFromPingPongCandidatesKernel
    old_pp_radix = """        threshold = threshold_bin_smem.load()
        should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
        for key_idx in cutlass.range_constexpr(self.keys_per_thread):
            token_id = token_ids[key_idx]
            key = score_keys[key_idx]
            valid = token_id >= Int32(0)
            if cutlass.const_expr(use_token_id_key):
                valid = valid and key == score_threshold
                key = self._token_id_key(token_id)
            if valid and self._prefix_matches(key, prefix, prefix_bits):
                bin_idx = Int32((key >> Uint32(shift)) & bin_mask)
                selected = bin_idx > threshold
                if should_include_threshold:
                    selected = selected or bin_idx == threshold
                if selected:
                    dst = cute.arch.atomic_add(
                        committed_count_smem,
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                    if dst < Int32(self.topk):
                        output[dst] = token_id
        cute.arch.sync_threads()"""

    new_pp_radix = f"""        # {MARK}: deterministic CTA-wide prefix sum instead of multi-warp atomic_add
        threshold = threshold_bin_smem.load()
        should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
        selected_count = Int32(0)
        for key_idx in cutlass.range_constexpr(self.keys_per_thread):
            token_id = token_ids[key_idx]
            key = score_keys[key_idx]
            valid = token_id >= Int32(0)
            if cutlass.const_expr(use_token_id_key):
                valid = valid and key == score_threshold
                key = self._token_id_key(token_id)
            if valid and self._prefix_matches(key, prefix, prefix_bits):
                bin_idx = Int32((key >> Uint32(shift)) & bin_mask)
                selected = bin_idx > threshold
                if should_include_threshold:
                    selected = selected or bin_idx == threshold
                if selected:
                    selected_count += Int32(1)
        selected_prefix = _block_scan_inclusive_i32(
            selected_count,
            lane,
            warp_id,
            warp_totals_smem,
            self.warps_per_block,
        )
        committed_base = committed_count_smem.load()
        dst = committed_base + selected_prefix - selected_count
        for key_idx in cutlass.range_constexpr(self.keys_per_thread):
            token_id = token_ids[key_idx]
            key = score_keys[key_idx]
            valid = token_id >= Int32(0)
            if cutlass.const_expr(use_token_id_key):
                valid = valid and key == score_threshold
                key = self._token_id_key(token_id)
            if valid and self._prefix_matches(key, prefix, prefix_bits):
                bin_idx = Int32((key >> Uint32(shift)) & bin_mask)
                selected = bin_idx > threshold
                if should_include_threshold:
                    selected = selected or bin_idx == threshold
                if selected:
                    if dst < Int32(self.topk):
                        output[dst] = token_id
                    dst += Int32(1)
        cute.arch.sync_threads()
        if tid == Int32(self.tb_size - 1):
            committed_count_smem.store(committed_base + selected_prefix)
        cute.arch.sync_threads()"""

    patch_file(
        site / "vllm/model_executor/kernels/attention/dsa/dcp_topk_pingpong_cutedsl.py",
        [(old_pp_radix, new_pp_radix)],
        "dcp_topk_pingpong_cutedsl.py",
        check=args.check,
    )

    # 3. sparse_attn_indexer.py: canonicalize local prefill top-k order when local shard > topk_tokens (>16K @ DCP=8)
    old_sai = """                    else:
                        get_indexer_topk(topk_backend).forward_prefill(
                            logits,
                            row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                        )"""

    new_sai = f"""                    else:
                        get_indexer_topk(topk_backend).forward_prefill(
                            logits,
                            row_starts,
                            row_ends,
                            topk_indices[rows],
                            topk_tokens,
                        )
                        # {MARK}: canonicalize local top-k order when radix top-k ran (local > topk)
                        if chunk.max_seqlen_k > topk_tokens:
                            topk_indices[rows].copy_(
                                topk_indices[rows].sort(dim=-1, descending=True).values
                            )"""

    patch_file(
        site / "vllm/model_executor/layers/sparse_attn_indexer.py",
        [(old_sai, new_sai)],
        "sparse_attn_indexer.py",
        check=args.check,
    )

    # 4. b12x/_impl.py: avoid monolithic tile_m=16 3x-BF16 slice rounding under B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
    old_b12x = """        if routed_rows >= 36 * num_experts:
            return (64, _LEVEL_TILE_N)
        if routed_rows > 16 * num_experts:
            return (32, _LEVEL_TILE_N)
        return (16, _LEVEL_TILE_N)"""

    new_b12x = f"""        if routed_rows >= 36 * num_experts:
            return (64, _LEVEL_TILE_N)
        if routed_rows > 16 * num_experts:
            return (32, _LEVEL_TILE_N)
        # {MARK}: keep resident (E=224..512) and scratch (E=64) on the same
        # materialized FP32 intermediate FC2 accumulation path (tile_m in {{32, 64}})
        # instead of monolithic tile_m=16's 3x sequential BF16 slice rounding.
        if _env_flag("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", default=False):
            return (32, _LEVEL_TILE_N)
        return (16, _LEVEL_TILE_N)"""

    patch_file(
        site / "flashinfer/experimental/b12x/moe/fused_moe/_impl.py",
        [(old_b12x, new_b12x)],
        "b12x/_impl.py",
        check=args.check,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
