#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M7 patcher: ZERO-COPY Hybrid NVFP4 MoE (B12X decode + CUTLASS prefill).

Motivation (live RTX PRO 6000 Blackwell SM120 silicon crossover, E=256, H=6144, I=256, topk=8):
  - For decode & multi-session coding (`T <= 512`): `B12xExperts` beats `FlashInfer CUTLASS`
    by `1.05x–1.85x` (`T=1`: 26.6 vs 49.1 us, `T=4`: 69.6 vs 84.0 us, `T=256`: 423.9 vs 491.5 us).
  - For prefill chunks (`T > 512`): `FlashInfer CUTLASS` beats `B12xExperts` by up to `1.62x`
    (`T=1024`: 511 vs 658 us, `T=2048`: 637 vs 852 us, `T=4096`: 890 vs 1,440 us -> `-56.6 ms/chunk`!).

Zero-Copy Weight Sharing Proof (0.00 extra VRAM bytes, 0.00 us runtime swizzle):
  - Both `prepare_nvfp4_moe_layer_for_b12x(..., reorder_w13=True)` and
    `prepare_nvfp4_moe_layer_for_fi_or_cutlass` produce bit-identical `[w3, w1]` packed FP4
    weights (`w1_fp4`, `w2_fp4`) and `128x4` `swizzle_blockscale` scales (`w1_blockscale`,
    `w2_blockscale`).
  - `B12xExperts` with `self._w13_layout = "w13"` (up/gate order) executes on those exact
    tensors for `T <= MIN_TOKENS` (default 512), while `flashinfer_cutlass_fused_moe` executes
    zero-copy on those exact same VRAM pointers (`input=hidden_states` BF16, `input_sf=None`,
    `g1_cut = self.g1_alphas / prepared.a1_gscale`, `g2_cut = self.g2_alphas / prepared.a2_gscale`)
    for `T > MIN_TOKENS` (verified `cos_sim = 0.9993`, `rms ratio = 1.003` on SM120 GPU 0!).

Environment controls:
  - `VLLM_MOET_GLM54_HYBRID_MOE_PREFILL` (default `"0"`): set `"1"` to enable.
  - `VLLM_MOET_GLM54_HYBRID_MOE_MIN_TOKENS` (default `"512"`): crossover token count
    above which `B12xExperts.apply` dispatches zero-copy to `flashinfer_cutlass_fused_moe`.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER = "[vllm-moet-glm54-sm120]:m7-hybrid-b12x-cutlass-moe"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    rel_path: str
    hunks: tuple[Hunk, ...]


PATCH_ORACLE = FilePatch(
    rel_path="model_executor/layers/fused_moe/oracle/nvfp4.py",
    hunks=(
        Hunk(
            name="enable_reorder_w13_for_hybrid_moe",
            old="            reorder_w13=use_a16 or csf_scales,\n",
            new=(
                f"            # {MARKER}\n"
                "            reorder_w13=use_a16 or csf_scales or (\n"
                "                os.environ.get('VLLM_MOET_GLM54_HYBRID_MOE_PREFILL', '0').strip().lower()\n"
                "                in ('1', 'true', 'yes', 'on')\n"
                "            ),\n"
            ),
        ),
    ),
)

PATCH_B12X = FilePatch(
    rel_path="model_executor/layers/fused_moe/b12x.py",
    hunks=(
        Hunk(
            name="set_w13_layout_for_hybrid_moe",
            old=(
                "        self._csf_scales = csf_scales\n"
                "        if csf_scales:\n"
                '            self._w13_layout = "w13"\n'
            ),
            new=(
                f"        # {MARKER}\n"
                "        import os as _moet_os\n"
                "        self._moet_hybrid_prefill = (\n"
                "            not csf_scales\n"
                '            and self._quant_mode == "nvfp4"\n'
                "            and _moet_os.environ.get('VLLM_MOET_GLM54_HYBRID_MOE_PREFILL', '0')\n"
                "            .strip().lower() in ('1', 'true', 'yes', 'on')\n"
                "        )\n"
                "        self._moet_hybrid_min_tokens = int(\n"
                "            _moet_os.environ.get('VLLM_MOET_GLM54_HYBRID_MOE_MIN_TOKENS', '512')\n"
                "        )\n"
                "        self._moet_cutlass_scales: list[torch.Tensor] | None = None\n"
                "        self._csf_scales = csf_scales\n"
                "        if csf_scales or self._moet_hybrid_prefill:\n"
                '            self._w13_layout = "w13"\n'
            ),
        ),
        Hunk(
            name="dispatch_prefill_to_flashinfer_cutlass_zero_copy",
            old=(
                "        prepared = self._prepared()\n"
                "        topk_ids = _normalize_topk_ids(topk_ids)\n"
                "        topk_weights = _normalize_topk_weights(topk_weights)\n"
            ),
            new=(
                "        prepared = self._prepared()\n"
                "        topk_ids = _normalize_topk_ids(topk_ids)\n"
                "        topk_weights = _normalize_topk_weights(topk_weights)\n"
                "        if (\n"
                "            self._moet_hybrid_prefill\n"
                "            and int(hidden_states.shape[0]) > self._moet_hybrid_min_tokens\n"
                "            and activation == MoEActivation.SILU\n"
                "            and not self._apply_router_weight_on_input\n"
                "            and self.g1_alphas is not None\n"
                "            and self.g2_alphas is not None\n"
                "        ):\n"
                "            from vllm.utils.flashinfer import flashinfer_cutlass_fused_moe\n"
                "            qs = self._moet_cutlass_scales\n"
                "            if qs is None:\n"
                "                a1g = prepared.a1_gscale\n"
                "                a2g = prepared.a2_gscale\n"
                "                g1_cut = (self.g1_alphas.to(device=a1g.device, dtype=torch.float32) / a1g).contiguous()\n"
                "                g2_cut = (self.g2_alphas.to(device=a2g.device, dtype=torch.float32) / a2g).contiguous()\n"
                "                qs = [\n"
                "                    a1g,\n"
                "                    prepared.w1_blockscale.view(torch.int32),\n"
                "                    g1_cut,\n"
                "                    a2g,\n"
                "                    prepared.w2_blockscale.view(torch.int32),\n"
                "                    g2_cut,\n"
                "                ]\n"
                "                self._moet_cutlass_scales = qs\n"
                "            flashinfer_cutlass_fused_moe(\n"
                "                input=hidden_states,\n"
                "                token_selected_experts=topk_ids.to(torch.int32),\n"
                "                token_final_scales=topk_weights,\n"
                "                fc1_expert_weights=prepared.w1_fp4.view(torch.long),\n"
                "                fc2_expert_weights=prepared.w2_fp4.view(torch.long),\n"
                "                output=output,\n"
                "                output_dtype=self.moe_config.in_dtype,\n"
                "                quant_scales=qs,\n"
                "                input_sf=None,\n"
                "                tp_size=1,\n"
                "                tp_rank=0,\n"
                "                ep_size=1,\n"
                "                ep_rank=0,\n"
                "            )\n"
                "            return\n"
            ),
        ),
    ),
)

ALL_PATCHES: tuple[FilePatch, ...] = (PATCH_ORACLE, PATCH_B12X)


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    import vllm  # type: ignore[import-not-found]

    return pathlib.Path(vllm.__file__).resolve().parent


def ensure_os_import(src: str) -> str:
    if "\nimport os\n" in src or src.startswith("import os\n"):
        return src
    return src.replace("import torch\n", "import os\nimport torch\n", 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    root = discover_vllm_root(args.vllm_root)
    mode_tag = "apply" if args.apply else "check"
    for fp in ALL_PATCHES:
        path = root / fp.rel_path
        src = path.read_text(encoding="utf-8")
        if MARKER in src:
            compile(ast.parse(src, filename=str(path)), str(path), "exec")
            status = "already-patched"
        else:
            out = ensure_os_import(src) if fp is PATCH_ORACLE else src
            for h in fp.hunks:
                cnt = out.count(h.old)
                if cnt != 1:
                    raise AssertionError(
                        f"Anchor mismatch in {fp.rel_path} [{h.name}]: count={cnt}"
                    )
                out = out.replace(h.old, h.new, 1)
            compile(ast.parse(out, filename=str(path)), str(path), "exec")
            if args.apply:
                path.write_text(out, encoding="utf-8")
                status = "patched"
            else:
                status = "would-patch"
        print(f"[{mode_tag}] {fp.rel_path}: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
