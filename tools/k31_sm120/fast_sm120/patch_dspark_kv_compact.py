#!/usr/bin/env python3
"""Idempotent opt-in patcher reclaiming ~4.20 GiB/GPU of DSpark KV cache padding waste on K3.1.

Background:
  With target DCP=8 (Group 6: 24 DSA MLA + 24 MXFP4 Indexer, 11,501,568 B/blk,
  physical BLHNC block stride = 11,750,400 B) and DSpark draft DRAFT_DCP_SIZE=1
  (Group 7: 5 layers x 400 B/tok Trellis-4, dcp_sharded=False), upstream vLLM
  gives Group 7 block_size=1024 -> 2,048,000 B inside an 11,750,400 B physical
  block (82.6% padding waste, consuming 512/594 = 86.2% of GPU KV blocks per 524K
  request!).

  Enabling DRAFT_DCP_SIZE=8 is blocked on K3.1 DSpark because K3DSparkModel uses
  causal multi-token draft decode (full_attention_causal=True), which is rejected
  by TritonMLA (triton_mla.py:96-115, 448-450) and incompatible with local seq_lens
  causal masking in trellis_mla_decode_sm120, while also disabling draft CUDA graph
  metadata updates and adding 10 DCP collectives per draft step.

  Instead, this patch scales the replicated DSpark group's block_size up to 4096
  (or the largest power-of-two multiple of base_block_size <= base_block_size * dcp
  whose group page fits inside the target anchor block without widening bytes_per_block):
    - Group 7 page_size_bytes: 5 x 4096 x 400 B = 8,192,000 B (<= 11,501,568 B)
    - Physical BLHNC block_stride: unchanged (11,750,400 B)
    - scheduler_block_size = lcm(1024, 4096, 8192) = 8192 (unchanged!)
    - hash_block_size      = gcd(1024, 4096, 8192) = 1024 (unchanged!)
    - Group 7 blocks / 524K req: 512 -> 128 (-384 blocks = 4.2023 GiB/GPU freed!)
    - GPU KV capacity at 762 blocks: 672,571 tok (1.28x) -> 1,902,416 tok (3.63x)!

Gated by env var VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE:
  - unset / "0"  : disabled (100% upstream behavior)
  - "auto"       : largest power-of-2 multiple of base block_size dividing
                   (base_block_size * target_dcp) that fits in target anchor bytes
                   (selects 4096 with DRAFT_TRELLIS_KV=1, 2048 with FP8 draft KV)
  - "<int>"      : explicit block_size (e.g. "4096" or "5120"); validated to be
                   a multiple of base_block_size & 16 and fit inside target anchor
                   bytes without widening the physical BLHNC block stride.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 dspark compact kv block packing"

HELPER_FUNC = f'''
# {MARK}
def _maybe_compact_replicated_draft_kv_configs(
    configs: dict[str, Any],
    draft_layer_names: set[str],
    dcp_size: int,
) -> None:
    """Pack replicated (DCP=1) MLA draft layers into larger blocks that fit
    inside the existing target BLHNC anchor block without widening block_stride.

    Gated by env var VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE ("0"/unset = disabled,
    "auto" = largest power-of-2 divisor of target effective block size that fits
    in the target anchor block, or an explicit integer multiple such as 4096).
    """
    import os
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    raw = os.environ.get("VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE", "").strip().lower()
    if not raw or raw in ("0", "false", "off", "none"):
        return

    draft_names = [n for n in configs if n in draft_layer_names]
    if not draft_names:
        return
    draft_configs = [configs[n] for n in draft_names]
    if not all(
        isinstance(lc.spec, MLAAttentionSpec)
        and issubclass(lc.manager_cls, FullAttentionManager)
        and not lc.spec.dcp_sharded
        for lc in draft_configs
    ):
        return

    base_bs = draft_configs[0].spec.block_size
    if any(lc.spec.block_size != base_bs for lc in draft_configs):
        return

    # Compute target anchor block payload (all non-draft DCP-sharded full-attn
    # layers sharing the anchor BLHNC block, e.g. 24 DSA MLA + 24 MXFP4 Indexer).
    target_anchor_bytes = sum(
        lc.spec.page_size_bytes
        for name, lc in configs.items()
        if name not in draft_layer_names
        and lc.spec.dcp_sharded
        and issubclass(lc.manager_cls, FullAttentionManager)
    )
    if target_anchor_bytes <= 0:
        return

    draft_bytes_per_tok = sum(
        lc.spec.page_size_bytes // lc.spec.block_size for lc in draft_configs
    )
    if draft_bytes_per_tok <= 0:
        return

    max_tokens_in_anchor = target_anchor_bytes // draft_bytes_per_tok
    target_eff_bs = base_bs * dcp_size

    chosen_bs: int | None = None
    if raw == "auto":
        # Pick largest power-of-2 multiple of base_bs that divides target_eff_bs
        # (preserving scheduler_block_size = lcm) and fits inside anchor bytes.
        cand = base_bs
        while cand * 2 <= min(target_eff_bs, max_tokens_in_anchor):
            if target_eff_bs % (cand * 2) == 0 and (cand * 2) % 16 == 0:
                cand *= 2
            else:
                break
        if cand > base_bs:
            chosen_bs = cand
    else:
        try:
            req_bs = int(raw)
        except ValueError:
            logger.warning(
                "Ignoring invalid VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE=%r", raw
            )
            return
        if (
            req_bs > base_bs
            and req_bs % base_bs == 0
            and req_bs % 16 == 0
            and req_bs * draft_bytes_per_tok <= target_anchor_bytes
        ):
            chosen_bs = req_bs
        else:
            logger.warning(
                "Skipping VLLM_MOET_K31_DRAFT_KV_BLOCK_SIZE=%d (base_bs=%d, "
                "draft_bytes_per_tok=%d, target_anchor_bytes=%d, max_fit=%d)",
                req_bs,
                base_bs,
                draft_bytes_per_tok,
                target_anchor_bytes,
                max_tokens_in_anchor,
            )
            return

    if chosen_bs is None or chosen_bs == base_bs:
        return

    for name in draft_names:
        lc = configs[name]
        configs[name] = replace(
            lc, spec=lc.spec.copy_with_new_block_size(chosen_bs)
        )
    logger.info(
        "[k31-dspark-compact] Scaled %d replicated draft KV layers from "
        "block_size=%d to %d (%d -> %d B/block inside %d B anchor; "
        "scheduler_block_size=%d preserved=%s)",
        len(draft_names),
        base_bs,
        chosen_bs,
        base_bs * draft_bytes_per_tok,
        chosen_bs * draft_bytes_per_tok,
        target_anchor_bytes,
        target_eff_bs,
        target_eff_bs % chosen_bs == 0,
    )
'''

OLD_BLOCK = """    def get_kv_cache_layer_configs(self):
        configs = get_kv_cache_layer_configs(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & configs.keys():
                config = configs[name]
                configs[name] = replace(
                    config, spec=replace(config.spec, dcp_sharded=False)
                )
        return configs"""

NEW_BLOCK = f"""    def get_kv_cache_layer_configs(self):
        configs = get_kv_cache_layer_configs(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & configs.keys():
                config = configs[name]
                configs[name] = replace(
                    config, spec=replace(config.spec, dcp_sharded=False)
                )
            # {MARK}
            _maybe_compact_replicated_draft_kv_configs(
                configs,
                self.speculator.draft_attn_layer_names,
                self.dcp_size,
            )
        return configs"""


def patch_model_runner(vllm_root: Path) -> None:
    path = vllm_root / "v1/worker/gpu/model_runner.py"
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] model_runner.py: already patched ({path})")
        return
    if OLD_BLOCK not in text:
        raise RuntimeError(f"Anchor not found in {path}")
    anchor_logger = "logger = init_logger(__name__)\n"
    if anchor_logger not in text:
        raise RuntimeError(f"Logger anchor not found in {path}")
    text = text.replace(anchor_logger, anchor_logger + HELPER_FUNC + "\n", 1)
    text = text.replace(OLD_BLOCK, NEW_BLOCK, 1)
    path.write_text(text, encoding="utf-8")
    print(f"[ok  ] model_runner.py: patched {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", type=Path, default=None, help="site-packages root")
    args = ap.parse_args()
    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site
    patch_model_runner(site / "vllm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
