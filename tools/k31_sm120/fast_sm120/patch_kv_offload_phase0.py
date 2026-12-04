#!/usr/bin/env python3
"""Idempotent Phase-0 patcher for vLLM v1 OffloadingConnector & Tiering FS Manager.

Fixes and enables clean hybrid multi-full-attention KV offloading on Kimi-K3.1-Pro + DSpark:
  1. vllm/v1/kv_offload/config.py:
       - Adds optional `page_size_bytes: int = 0` and `replicated_across_tp: bool = False`
         to `OffloadingGroupConfig`, and optional `namespace_fingerprint_fields` to
         `OffloadingConfig` (100% backwards-compatible defaults).
  2. vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py:
       - Populates per-group `page_size_bytes`, `replicated_across_tp`, and model/quant
         namespace metadata in `build_offloading_config()`.
  3. vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py:
       - Fixes silent 0%-hit bug when multiple full-attention groups have different
         chunk sizes (e.g. DSA=8192 + DSpark=1024 or 4096): computes
         `alignment_tokens = math.lcm(*full_attn_tokens_per_chunk)` instead of
         dropping to `None` when `len(full_attn_tokens_per_chunk) != 1`.
       - Validates divisibility of every full-attention group by `tokens_per_hash`
         and `alignment_tokens` for `supports_partial_tail`.
  4. vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py &
     store_triggers/on_handoff.py:
       - Guards `_lookup()` when `num_locally_computed_tokens` is not aligned to
         every group's `tokens_per_block` (prevents AssertionError after local GPU
         partial-tail hits).
       - Fixes `_lookup_partial_tail_hit()` and `_lookup_partial_tail()` for multiple
         full-attention groups with different `tokens_per_chunk`: verifies and
         promotes ALL intermediate complete chunks `[local_tokens // T_g, cdiv(B, T_g) - 1)`
         as well as boundary tail keys across every group before declaring a hit!
       - Hardens `on_handoff._build_partial_tail_store_jobs()` for `max_offload_tokens`.
  5. vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py:
       - Adds opt-in per-group compact-slice registration for BLHNC packed layouts
         when `getattr(self.spec, "supports_compact_packed_groups", False)` is True
         (100% unchanged for all upstream specs!).
  6. vllm/v1/kv_offload/tiering/fs/manager.py:
       - Adds optional `max_disk_bytes: int | None = None` disk quota + thread-safe
         LRU eviction to `FileSystemTierManager` (100% backwards-compatible default None).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 kv offload phase0"


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        if old not in new_text:
            raise RuntimeError(f"Anchor not found in {path} ({label}):\n{old[:300]!r}")
        new_text = new_text.replace(old, new, 1)
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def apply_patches(vllm_root: Path) -> None:
    # 1. vllm/v1/kv_offload/config.py
    patch_file(
        vllm_root / "v1/kv_offload/config.py",
        [
            (
                "from dataclasses import dataclass\n",
                f"# {MARK}\nfrom dataclasses import dataclass, field\n",
            ),
            (
                "    # Chunks of this group the tier keeps for one request, or None when\n"
                "    # attention reaches back without a bound (a full layer).\n"
                "    sliding_window_size_in_chunks: int | None = None\n",
                "    # Chunks of this group the tier keeps for one request, or None when\n"
                "    # attention reaches back without a bound (a full layer).\n"
                "    sliding_window_size_in_chunks: int | None = None\n"
                f"    # {MARK}: per-group compact page size & TP-replication metadata\n"
                "    page_size_bytes: int = 0\n"
                "    replicated_across_tp: bool = False\n",
            ),
            (
                "    # Identical GQA head copies per shard in a certified canonical TP layout.\n"
                "    canonical_kv_replicas: int = 1\n",
                "    # Identical GQA head copies per shard in a certified canonical TP layout.\n"
                "    canonical_kv_replicas: int = 1\n"
                f"    # {MARK}: optional model/quant fingerprint fields for versioned storage\n"
                "    namespace_fingerprint_fields: Mapping[str, Any] = field(default_factory=dict)\n",
            ),
        ],
        "v1/kv_offload/config.py",
    )

    # 2. vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py
    patch_file(
        vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/config.py",
        [
            (
                "    groups = tuple(\n"
                "        OffloadingGroupConfig(\n"
                "            group_id=group_id,\n"
                "            tokens_per_block=tokens_per_block,\n"
                "            layer_names=tuple(group.layer_names),\n"
                "            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(\n"
                "                group, tokens_per_block * blocks_per_chunk\n"
                "            ),\n"
                "        )\n"
                "        for (group_id, group), tokens_per_block in zip(\n"
                "            selected_groups, group_tokens_per_block\n"
                "        )\n"
                "    )\n",
                f"    # {MARK}: populate per-group page_size_bytes & replicated_across_tp\n"
                "    groups = tuple(\n"
                "        OffloadingGroupConfig(\n"
                "            group_id=group_id,\n"
                "            tokens_per_block=tokens_per_block,\n"
                "            layer_names=tuple(group.layer_names),\n"
                "            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(\n"
                "                group, tokens_per_block * blocks_per_chunk\n"
                "            ),\n"
                "            page_size_bytes=group.page_size_bytes,\n"
                "            replicated_across_tp=(\n"
                "                parallel_config.tensor_parallel_size > 1\n"
                "                and parallel_config.pipeline_parallel_size == 1\n"
                "                and parallel_config.prefill_context_parallel_size == 1\n"
                "                and not group.dcp_sharded\n"
                "                and kv_cache_groups_tp_replicas(\n"
                "                    [group],\n"
                "                    parallel_config.tensor_parallel_size,\n"
                "                    parallel_config.decode_context_parallel_size,\n"
                "                )\n"
                "                == parallel_config.tensor_parallel_size\n"
                "            ),\n"
                "        )\n"
                "        for (group_id, group), tokens_per_block in zip(\n"
                "            selected_groups, group_tokens_per_block\n"
                "        )\n"
                "    )\n",
            ),
            (
                "        canonical_kv_replicas=canonical_kv_replicas,\n"
                "        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,\n"
                "    )\n",
                "        canonical_kv_replicas=canonical_kv_replicas,\n"
                "        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,\n"
                f"        # {MARK}\n"
                "        namespace_fingerprint_fields={\n"
                "            'mamba_cache_dtype': str(vllm_config.cache_config.mamba_cache_dtype),\n"
                "            'mamba_ssm_cache_dtype': str(vllm_config.cache_config.mamba_ssm_cache_dtype),\n"
                "            'indexer_kv_dtype': str(\n"
                "                getattr(vllm_config.attention_config, 'indexer_kv_dtype', 'auto')\n"
                "            ),\n"
                "            'spec_method': (\n"
                "                vllm_config.speculative_config.method\n"
                "                if vllm_config.speculative_config is not None\n"
                "                else None\n"
                "            ),\n"
                "            'draft_dcp_size': (\n"
                "                vllm_config.speculative_config.draft_decode_context_parallel_size\n"
                "                if vllm_config.speculative_config is not None\n"
                "                else None\n"
                "            ),\n"
                "            'draft_model': (\n"
                "                vllm_config.speculative_config.draft_model_config.model\n"
                "                if (\n"
                "                    vllm_config.speculative_config is not None\n"
                "                    and vllm_config.speculative_config.draft_model_config is not None\n"
                "                )\n"
                "                else None\n"
                "            ),\n"
                "        },\n"
                "    )\n",
            ),
        ],
        "offloading/config.py",
    )

    # 3. vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py
    patch_file(
        vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/state.py",
        [
            (
                "from dataclasses import dataclass, field\n",
                f"# {MARK}\nimport math\nfrom dataclasses import dataclass, field\n",
            ),
            (
                "        alignment_tokens: int | None = None\n"
                "        if len(full_attn_tokens_per_chunk) == 1:\n"
                "            alignment_tokens = full_attn_tokens_per_chunk.pop()\n"
                "        elif not full_attn_tokens_per_chunk:\n",
                f"        # {MARK}: support multiple full-attention chunk sizes (e.g. DSA 8192 + DSpark 1024/4096)\n"
                "        alignment_tokens: int | None = None\n"
                "        if full_attn_tokens_per_chunk:\n"
                "            alignment_tokens = math.lcm(*full_attn_tokens_per_chunk)\n"
                "        elif not full_attn_tokens_per_chunk:\n",
            ),
            (
                "            and all(\n"
                "                config.sliding_window_size_in_chunks is None\n"
                "                or (\n"
                "                    config.requires_cow_source\n"
                "                    and alignment_tokens % config.tokens_per_block == 0\n"
                "                    and config.tokens_per_block % spec.tokens_per_hash == 0\n"
                "                )\n"
                "                for config in kv_group_configs\n"
                "            )\n",
                "            and all(\n"
                "                (\n"
                "                    config.sliding_window_size_in_chunks is None\n"
                "                    and alignment_tokens % config.tokens_per_chunk == 0\n"
                "                    and config.tokens_per_chunk % spec.tokens_per_hash == 0\n"
                "                )\n"
                "                or (\n"
                "                    config.requires_cow_source\n"
                "                    and alignment_tokens % config.tokens_per_block == 0\n"
                "                    and config.tokens_per_block % spec.tokens_per_hash == 0\n"
                "                )\n"
                "                for config in kv_group_configs\n"
                "            )\n",
            ),
        ],
        "offloading/state.py",
    )

    # 4a. vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py
    patch_file(
        vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py",
        [
            (
                "                if num_hit_chunks == 0:\n"
                "                    return 0, full_attention_hit_boundary\n",
                "                if num_hit_chunks == 0:\n"
                f"                    # {MARK}: if full-attention chunks are still promoting from a\n"
                "                    # secondary tier (e.g. NVMe), defer instead of aborting before\n"
                "                    # _lookup_partial_tail_hit can see full_attention_hit_boundary.\n"
                "                    if full_attention_deferred and self.config.supports_partial_tail:\n"
                "                        return None, full_attention_hit_boundary\n"
                "                    return 0, full_attention_hit_boundary\n",
            ),
            (
                "    def _lookup(\n"
                "        self,\n"
                "        req_status: RequestOffloadState,\n"
                "        max_num_new_tokens: int | None = None,\n"
                "    ) -> int | None:\n"
                "        complete_hit, full_attention_hit_boundary = self._lookup_complete_chunks(\n"
                "            req_status, max_num_new_tokens\n"
                "        )\n",
                "    def _lookup(\n"
                "        self,\n"
                "        req_status: RequestOffloadState,\n"
                "        max_num_new_tokens: int | None = None,\n"
                "    ) -> int | None:\n"
                f"        # {MARK}: do not splice external chunks mid-block after a local GPU partial hit\n"
                "        local_tokens = req_status.num_locally_computed_tokens\n"
                "        if local_tokens > 0 and any(\n"
                "            local_tokens % g.tokens_per_block != 0\n"
                "            for g in self.config.kv_group_configs\n"
                "        ):\n"
                "            return 0\n"
                "        complete_hit, full_attention_hit_boundary = self._lookup_complete_chunks(\n"
                "            req_status, max_num_new_tokens\n"
                "        )\n",
            ),
            (
                "        anchor_pending = anchor_boundary > complete_boundary and any(\n"
                "            key in (self._chunks_being_loaded or ())\n"
                "            for group_config, group_state in zip(\n"
                "                self.config.kv_group_configs, req_status.group_states\n"
                "            )\n"
                "            if not group_config.requires_cow_source\n"
                "            for key in group_state.offload_keys[\n"
                "                complete_boundary // block_size : anchor_boundary // block_size\n"
                "            ]\n"
                "        )\n",
                f"        # {MARK}: slice per-group offload_keys by group_config.tokens_per_chunk\n"
                "        anchor_pending = anchor_boundary > complete_boundary and any(\n"
                "            key in (self._chunks_being_loaded or ())\n"
                "            for group_config, group_state in zip(\n"
                "                self.config.kv_group_configs, req_status.group_states\n"
                "            )\n"
                "            if not group_config.requires_cow_source\n"
                "            for key in group_state.offload_keys[\n"
                "                complete_boundary // group_config.tokens_per_chunk :\n"
                "                anchor_boundary // group_config.tokens_per_chunk\n"
                "            ]\n"
                "        )\n",
            ),
            (
                "        # A boundary past the block of anchor_boundary also loads that\n"
                "        # block's complete chunk. Look it up once, and only if it is needed.\n"
                "        # Partial tails use one block per chunk, so a block index is a chunk\n"
                "        # index.\n"
                "        bridge_chunk_idx = anchor_boundary // block_size\n"
                "        bridge_boundary = (bridge_chunk_idx + 1) * block_size\n"
                "        # Bridge keys that the complete-chunk lookup did not confirm.\n"
                "        unconfirmed_bridge_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []\n"
                "        pending = anchor_pending\n"
                "        if max_boundary >= bridge_boundary:\n"
                "            for group_config, group_state in zip(\n"
                "                self.config.kv_group_configs, req_status.group_states\n"
                "            ):\n"
                "                if group_config.requires_cow_source:\n"
                "                    continue\n"
                "                key = group_state.offload_keys[bridge_chunk_idx]\n"
                "                pending |= key in (self._chunks_being_loaded or ())\n"
                "                if group_state.lookup_hit_end_chunk_idx <= bridge_chunk_idx:\n"
                "                    unconfirmed_bridge_keys.append((group_config, key))\n"
                "            for _, key in unconfirmed_bridge_keys:\n"
                "                result = self.manager.lookup(key, req_status.req_context)\n"
                "                if result is LookupResult.MISS:\n"
                "                    max_boundary = bridge_boundary - tokens_per_hash\n"
                "                    break\n"
                "                pending |= result is not LookupResult.HIT\n"
                "        bridge_pending = pending\n"
                "        # A tail of this request may lie below a sibling's longer full-attention\n"
                "        # prefix. A block-aligned boundary there is a complete chunk, which the\n"
                "        # complete-chunk lookup already missed.\n"
                "        for boundary in range(max_boundary, complete_boundary, -tokens_per_hash):\n"
                "            if boundary <= anchor_boundary and boundary % block_size == 0:\n"
                "                continue\n"
                "            loads_bridge = boundary >= bridge_boundary\n"
                "            hit, boundary_pending = self._lookup_partial_tail(\n"
                "                req_status, boundary, loads_bridge and bridge_pending\n"
                "            )\n"
                "            if hit:\n"
                "                # The complete-chunk lookup recorded the confirmed bridge keys.\n"
                "                if loads_bridge:\n"
                "                    for group_config, key in unconfirmed_bridge_keys:\n"
                "                        self._events_tracker.record_lookup(\n"
                "                            req_status.req, group_config, bridge_chunk_idx, key\n"
                "                        )\n"
                "                req_status.partial_tail_boundary = boundary\n"
                "                return boundary - local_tokens\n"
                "            pending |= boundary_pending\n"
                "\n"
                "        if pending and complete_hit == 0:\n"
                "            return None\n"
                "        return complete_hit\n"
                "\n"
                "    def _lookup_partial_tail(\n"
                "        self,\n"
                "        req_status: RequestOffloadState,\n"
                "        boundary: int,\n"
                "        bridge_pending: bool,\n"
                "    ) -> tuple[bool, bool]:\n"
                "        \"\"\"Look up every key a partial-tail hit at `boundary` loads.\n"
                "\n"
                "        `bridge_pending` is True if a complete chunk that the hit also loads\n"
                "        is not ready yet.\n"
                "        Returns `(hit, pending)`. `hit` is True only if every key is ready.\n"
                "        `pending` is True if no required key missed and a required key or\n"
                "        bridge chunk is not ready yet.\n"
                "        \"\"\"\n"
                "        req = req_status.req\n"
                "        req_context = req_status.req_context\n"
                "        pending = bridge_pending\n"
                "        boundary_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []\n"
                "        for group_config in self.config.kv_group_configs:\n"
                "            key = req_status.register_boundary_key(group_config.group_idx, boundary)\n"
                "            # The offload manager can report HIT as soon as the source chunk\n"
                "            # is ready, while its earlier GPU load is still in flight.  Do\n"
                "            # not schedule the same partial-tail transfer twice.\n"
                "            pending |= key in (self._chunks_being_loaded or ())\n"
                "            result = self.manager.lookup(key, req_context)\n"
                "            if result is LookupResult.MISS:\n"
                "                return False, False\n"
                "            pending |= result is not LookupResult.HIT\n"
                "            boundary_keys.append((group_config, key))\n"
                "\n"
                "        if pending:\n"
                "            return False, True\n"
                "        for group_config, key in boundary_keys:\n"
                "            self._events_tracker.record_partial_lookup(req, group_config, boundary, key)\n"
                "        return True, False\n",
                f"        # {MARK}: multi-full-attention partial-tail lookup verifies every required\n"
                "        # complete chunk [local_tokens // T_g, cdiv(boundary, T_g) - 1) and tail key\n"
                "        # across all groups (e.g. DSA 8192 + DSpark 1024/4096 + Mamba 1024).\n"
                "        pending = anchor_pending\n"
                "        for boundary in range(max_boundary, complete_boundary, -tokens_per_hash):\n"
                "            if boundary <= anchor_boundary and boundary % block_size == 0:\n"
                "                continue\n"
                "            hit, boundary_pending, newly_confirmed = self._lookup_partial_tail(\n"
                "                req_status, boundary, anchor_pending\n"
                "            )\n"
                "            if hit:\n"
                "                for group_config, chunk_idx, key in newly_confirmed:\n"
                "                    self._events_tracker.record_lookup(\n"
                "                        req_status.req, group_config, chunk_idx, key\n"
                "                    )\n"
                "                req_status.partial_tail_boundary = boundary\n"
                "                return boundary - local_tokens\n"
                "            pending |= boundary_pending\n"
                "\n"
                "        if pending and complete_hit == 0:\n"
                "            return None\n"
                "        return complete_hit\n"
                "\n"
                "    def _lookup_partial_tail(\n"
                "        self,\n"
                "        req_status: RequestOffloadState,\n"
                "        boundary: int,\n"
                "        bridge_pending: bool,\n"
                "    ) -> tuple[bool, bool, list[tuple[GroupOffloadConfig, int, OffloadKey]]]:\n"
                "        \"\"\"Look up every key a partial-tail hit at `boundary` loads.\n"
                "\n"
                "        Verifies both all complete chunks prior to the tail for every\n"
                "        full-attention group (supporting mixed full-attention chunk sizes)\n"
                "        and the boundary tail key for every group. Continues scanning when\n"
                "        a key is HIT_PENDING/RETRY so secondary tiers batch promotions.\n"
                "        \"\"\"\n"
                "        req = req_status.req\n"
                "        req_context = req_status.req_context\n"
                "        local_tokens = req_status.num_locally_computed_tokens\n"
                "        chunks_being_loaded = self._chunks_being_loaded or ()\n"
                "        pending = bridge_pending\n"
                "        missed = False\n"
                "        newly_confirmed: list[tuple[GroupOffloadConfig, int, OffloadKey]] = []\n"
                "        boundary_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []\n"
                "\n"
                "        # 1. Verify complete chunks required before the tail in each full-attn group.\n"
                "        for group_config, group_state in zip(\n"
                "            self.config.kv_group_configs, req_status.group_states\n"
                "        ):\n"
                "            if group_config.requires_cow_source:\n"
                "                continue\n"
                "            tpc = group_config.tokens_per_chunk\n"
                "            start_chunk_idx = local_tokens // tpc\n"
                "            end_chunk_idx = cdiv(boundary, tpc) - 1\n"
                "            if end_chunk_idx <= start_chunk_idx:\n"
                "                continue\n"
                "            if end_chunk_idx > len(group_state.offload_keys):\n"
                "                return False, False, []\n"
                "            for chunk_idx in range(start_chunk_idx, end_chunk_idx):\n"
                "                key = group_state.offload_keys[chunk_idx]\n"
                "                if key in chunks_being_loaded:\n"
                "                    pending = True\n"
                "                if chunk_idx < group_state.lookup_hit_end_chunk_idx:\n"
                "                    continue\n"
                "                result = self.manager.lookup(key, req_context)\n"
                "                if result is LookupResult.MISS:\n"
                "                    missed = True\n"
                "                    break\n"
                "                if result is not LookupResult.HIT:\n"
                "                    pending = True\n"
                "                else:\n"
                "                    newly_confirmed.append((group_config, chunk_idx, key))\n"
                "            if missed:\n"
                "                return False, False, []\n"
                "\n"
                "        # 2. Verify boundary tail key for every group (full-attn + Mamba CoW).\n"
                "        for group_config in self.config.kv_group_configs:\n"
                "            key = req_status.register_boundary_key(group_config.group_idx, boundary)\n"
                "            if key in chunks_being_loaded:\n"
                "                pending = True\n"
                "            result = self.manager.lookup(key, req_context)\n"
                "            if result is LookupResult.MISS:\n"
                "                return False, False, []\n"
                "            if result is not LookupResult.HIT:\n"
                "                pending = True\n"
                "            boundary_keys.append((group_config, key))\n"
                "\n"
                "        if pending:\n"
                "            return False, True, []\n"
                "        for group_config, key in boundary_keys:\n"
                "            self._events_tracker.record_partial_lookup(req, group_config, boundary, key)\n"
                "        return True, False, newly_confirmed\n",
            ),
        ],
        "offloading/scheduler.py",
    )

    # 4b. vllm/distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_handoff.py
    patch_file(
        vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/store_triggers/on_handoff.py",
        [
            (
                "            max_boundary = min(\n"
                "                req.num_prompt_tokens,\n"
                "                req_status.max_offload_tokens or req.num_prompt_tokens,\n"
                "            )\n"
                "            assert boundary > 0\n"
                "            assert boundary % self._config.tokens_per_hash == 0\n"
                "            assert boundary <= max_boundary\n",
                f"            # {MARK}: safely honor max_offload_tokens=0 and skip out-of-range boundaries\n"
                "            max_boundary = (\n"
                "                min(req.num_prompt_tokens, req_status.max_offload_tokens)\n"
                "                if req_status.max_offload_tokens is not None\n"
                "                else req.num_prompt_tokens\n"
                "            )\n"
                "            if boundary <= 0 or boundary > max_boundary:\n"
                "                continue\n"
                "            assert boundary % self._config.tokens_per_hash == 0\n",
            ),
        ],
        "offloading/store_triggers/on_handoff.py",
    )

    # 5. vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py
    patch_file(
        vllm_root / "distributed/kv_transfer/kv_connector/v1/offloading/worker.py",
        [
            (
                "            self._init_worker(\n"
                "                CanonicalKVCaches(\n"
                "                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],\n"
                "                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],\n"
                "                )\n"
                "            )\n",
                f"            # {MARK}: opt-in per-group compact byte slicing for BLHNC packed layouts\n"
                "            if getattr(self.spec, 'supports_compact_packed_groups', False):\n"
                "                compact_group_refs: list[list[CanonicalKVCacheRef]] = []\n"
                "                for grp in selected_groups:\n"
                "                    grp_bytes = sum(\n"
                "                        unpadded_page_size_bytes[ln] for ln in grp.layer_names\n"
                "                    )\n"
                "                    if 0 < grp_bytes <= block_stride:\n"
                "                        # Verify all layers in this group lie inside [0, grp_bytes).\n"
                "                        base_ptr = packed_tensor.data_ptr()\n"
                "                        max_end = 0\n"
                "                        for ln in grp.layer_names:\n"
                "                            for t in tensors_per_block[ln]:\n"
                "                                rel = t.data_ptr() - base_ptr\n"
                "                                end = rel + t.shape[1]\n"
                "                                if rel >= 0 and end > max_end:\n"
                "                                    max_end = end\n"
                "                        slice_bytes = max(grp_bytes, max_end)\n"
                "                        if slice_bytes > block_stride:\n"
                "                            slice_bytes = block_stride\n"
                "                    else:\n"
                "                        slice_bytes = block_stride\n"
                "                    compact_group_refs.append([CanonicalKVCacheRef(0, slice_bytes)])\n"
                "                self._init_worker(\n"
                "                    CanonicalKVCaches(\n"
                "                        [CanonicalKVCacheTensor(packed_tensor, block_stride)],\n"
                "                        compact_group_refs,\n"
                "                    )\n"
                "                )\n"
                "            else:\n"
                "                self._init_worker(\n"
                "                    CanonicalKVCaches(\n"
                "                        [CanonicalKVCacheTensor(packed_tensor, block_stride)],\n"
                "                        [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],\n"
                "                    )\n"
                "                )\n",
            ),
        ],
        "offloading/worker.py",
    )

    # 6. vllm/v1/kv_offload/tiering/fs/manager.py
    patch_file(
        vllm_root / "v1/kv_offload/tiering/fs/manager.py",
        [
            (
                "import json\nimport os\n",
                f"# {MARK}\nfrom collections import OrderedDict\nimport contextlib\nimport json\nimport os\nimport threading\n",
            ),
            (
                "        backpressure_detector: BackpressureDetector | None = None,\n"
                "        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,\n"
                "    ):\n",
                "        backpressure_detector: BackpressureDetector | None = None,\n"
                "        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,\n"
                f"        # {MARK}: optional LRU disk quota cap in bytes (None = unbounded)\n"
                "        max_disk_bytes: int | None = None,\n"
                "    ):\n",
            ),
            (
                "        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)\n",
                "        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)\n"
                f"        # {MARK}: thread-safe LRU disk quota tracker\n"
                "        self._max_disk_bytes: int | None = (\n"
                "            int(max_disk_bytes) if max_disk_bytes is not None else None\n"
                "        )\n"
                "        self._quota_lock = threading.Lock()\n"
                "        self._lru_files: OrderedDict[str, tuple[OffloadKey | None, int]] = OrderedDict()\n"
                "        self._disk_used_bytes: int = 0\n"
                "        self._pinned_paths: dict[str, int] = {}\n"
                "        if self._max_disk_bytes is not None and self._max_disk_bytes > 0:\n"
                "            self._scan_existing_disk_quota()\n",
            ),
            (
                "    @override\n"
                "    def submit_store(self, job_metadata: TransferJob) -> None:\n",
                f"    # {MARK}: disk quota scanning & LRU eviction helpers\n"
                "    def _scan_existing_disk_quota(self) -> None:\n"
                "        rank_dir = f'{self.file_mapper.base_path}_r{self.file_mapper.rank}'\n"
                "        if not os.path.isdir(rank_dir):\n"
                "            return\n"
                "        found: list[tuple[float, str, int]] = []\n"
                "        for root, _, files in os.walk(rank_dir):\n"
                "            for fn in files:\n"
                "                p = os.path.join(root, fn)\n"
                "                if fn.endswith('.tmp'):\n"
                "                    with contextlib.suppress(OSError):\n"
                "                        os.unlink(p)\n"
                "                    continue\n"
                "                if not fn.endswith('.bin'):\n"
                "                    continue\n"
                "                try:\n"
                "                    st = os.stat(p)\n"
                "                    found.append((max(st.st_atime, st.st_mtime), p, st.st_size))\n"
                "                except OSError:\n"
                "                    pass\n"
                "        found.sort(key=lambda item: item[0])\n"
                "        with self._quota_lock:\n"
                "            for _, p, sz in found:\n"
                "                self._lru_files[p] = (None, sz)\n"
                "                self._disk_used_bytes += sz\n"
                "        self._enforce_disk_quota()\n"
                "\n"
                "    def _pin_paths(self, paths: list[str]) -> None:\n"
                "        if self._max_disk_bytes is None:\n"
                "            return\n"
                "        with self._quota_lock:\n"
                "            for p in paths:\n"
                "                self._pinned_paths[p] = self._pinned_paths.get(p, 0) + 1\n"
                "\n"
                "    def _unpin_paths(self, paths: list[str]) -> None:\n"
                "        if self._max_disk_bytes is None:\n"
                "            return\n"
                "        with self._quota_lock:\n"
                "            for p in paths:\n"
                "                cnt = self._pinned_paths.get(p, 0) - 1\n"
                "                if cnt <= 0:\n"
                "                    self._pinned_paths.pop(p, None)\n"
                "                else:\n"
                "                    self._pinned_paths[p] = cnt\n"
                "\n"
                "    def _record_stored_files(self, keys: list[OffloadKey], paths: list[str]) -> None:\n"
                "        if self._max_disk_bytes is None:\n"
                "            return\n"
                "        with self._quota_lock:\n"
                "            for key, p in zip(keys, paths):\n"
                "                try:\n"
                "                    sz = os.path.getsize(p)\n"
                "                except OSError:\n"
                "                    continue\n"
                "                prev = self._lru_files.pop(p, None)\n"
                "                if prev is not None:\n"
                "                    self._disk_used_bytes -= prev[1]\n"
                "                self._lru_files[p] = (key, sz)\n"
                "                self._disk_used_bytes += sz\n"
                "        self._enforce_disk_quota()\n"
                "\n"
                "    def _touch_loaded_files(self, keys: list[OffloadKey], paths: list[str]) -> None:\n"
                "        if self._max_disk_bytes is None:\n"
                "            return\n"
                "        with self._quota_lock:\n"
                "            for key, p in zip(keys, paths):\n"
                "                entry = self._lru_files.get(p)\n"
                "                if entry is not None:\n"
                "                    self._lru_files.move_to_end(p)\n"
                "                    if entry[0] is None:\n"
                "                        self._lru_files[p] = (key, entry[1])\n"
                "\n"
                "    def _enforce_disk_quota(self) -> int:\n"
                "        if self._max_disk_bytes is None or self._max_disk_bytes <= 0:\n"
                "            return 0\n"
                "        evicted_keys: list[OffloadKey] = []\n"
                "        evicted_count = 0\n"
                "        with self._quota_lock:\n"
                "            if self._disk_used_bytes <= self._max_disk_bytes:\n"
                "                return 0\n"
                "            candidates = list(self._lru_files.items())\n"
                "            for p, (key, sz) in candidates:\n"
                "                if self._disk_used_bytes <= self._max_disk_bytes:\n"
                "                    break\n"
                "                if self._pinned_paths.get(p, 0) > 0:\n"
                "                    continue\n"
                "                self._lru_files.pop(p, None)\n"
                "                self._disk_used_bytes = max(0, self._disk_used_bytes - sz)\n"
                "                with contextlib.suppress(OSError):\n"
                "                    os.unlink(p)\n"
                "                evicted_count += 1\n"
                "                if key is not None:\n"
                "                    evicted_keys.append(key)\n"
                "        if evicted_keys:\n"
                "            self._lookup_manager.mark_miss(evicted_keys)\n"
                "        return evicted_count\n"
                "\n"
                "    @override\n"
                "    def submit_store(self, job_metadata: TransferJob) -> None:\n",
            ),
            (
                "        def store_task() -> None:\n"
                "            self._job_block_counts[job_id] = batch_store_block(\n"
                "                paths,\n"
                "                self._primary_kv_view,\n"
                "                offsets,\n"
                "                self._block_size,\n"
                "                self._use_o_direct,\n"
                "            )\n",
                "        self._pin_paths(paths)\n"
                "        def store_task() -> None:\n"
                "            try:\n"
                "                self._job_block_counts[job_id] = batch_store_block(\n"
                "                    paths,\n"
                "                    self._primary_kv_view,\n"
                "                    offsets,\n"
                "                    self._block_size,\n"
                "                    self._use_o_direct,\n"
                "                )\n"
                "            finally:\n"
                "                self._unpin_paths(paths)\n"
                "            self._record_stored_files(keys, paths)\n",
            ),
            (
                "        def load_task() -> None:\n"
                "            try:\n"
                "                batch_load_block(\n"
                "                    paths,\n"
                "                    self._primary_kv_view,\n"
                "                    offsets,\n"
                "                    self._block_size,\n"
                "                    self._use_o_direct,\n"
                "                )\n"
                "            except OSError as exc:\n",
                "        self._pin_paths(paths)\n"
                "        def load_task() -> None:\n"
                "            try:\n"
                "                batch_load_block(\n"
                "                    paths,\n"
                "                    self._primary_kv_view,\n"
                "                    offsets,\n"
                "                    self._block_size,\n"
                "                    self._use_o_direct,\n"
                "                )\n"
                "                self._touch_loaded_files(keys, paths)\n"
                "            except OSError as exc:\n",
            ),
            (
                "                raise\n"
                "\n"
                "        self._pool.enqueue_load(job_id, 1, [load_task])\n",
                "                raise\n"
                "            finally:\n"
                "                self._unpin_paths(paths)\n"
                "\n"
                "        self._pool.enqueue_load(job_id, 1, [load_task])\n",
            ),
        ],
        "v1/kv_offload/tiering/fs/manager.py",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, default=None, help="site-packages root")
    args = ap.parse_args()
    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    apply_patches(site / "vllm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
