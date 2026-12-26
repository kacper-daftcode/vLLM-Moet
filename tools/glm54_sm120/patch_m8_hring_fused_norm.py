#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M8 patcher: Fused `HRing + ResidualAdd + RMSNorm` + DFlash2 Aux-Tap Dedup.

Eliminates:
  1. All 209/step separate `vllm::fused_add_rms_norm` kernel launches + 24 KiB/tok
     intermediate AllReduce VRAM round-trip by routing `fused_allreduce_rms_norm`
     directly into `Sm120PcieIpcAllReduce.all_reduce_rms_norm` (`k_glm54_hring_allreduce_norm_bf16_sm120`,
     192 threads = 6 warps, whole-token-per-CTA register-resident overlapped AG+Add+RMSNorm).
  2. All 4/step duplicate AllReduce + `CUDAFunctor_add` launches at DFlash2 aux hidden-state
     taps (slots 88, 94, 100, and 106 = `end_layer`), where upstream `GlmLoopModel.forward`
     ran `_tap` (`all_reduce + residual`) and immediately re-ran `fused_allreduce_rms_norm`
     on the identical un-reduced `hidden_states` tensor.

Environment controls:
  - Active automatically whenever `VLLM_MOET_GLM54_PCIE_IPC_AR=1` and HRing mode is enabled.
  - Set `VLLM_MOET_GLM54_HRING_FUSED_NORM=0` to disable fused HRingNorm cleanly for A/B checks.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER = "[vllm-moet-glm54-sm120]:m8-hring-fused-norm"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    rel_path: str
    hunks: tuple[Hunk, ...]


PATCH_FUSED_AR_NORM = FilePatch(
    rel_path="models/common/ops/fused_allreduce_rms_norm.py",
    hunks=(
        Hunk(
            name="dispatch_sm120_hring_fused_allreduce_rms_norm",
            old=(
                "    tp_size = get_tensor_model_parallel_world_size()\n"
                "    if tp_size == 1:\n"
                "        if residual is None:\n"
                "            return norm(hidden_states), hidden_states\n"
                "        return norm(hidden_states, residual)\n"
                "\n"
                "    if flashinfer_trtllm_fused_allreduce_norm is not None:\n"
            ),
            new=(
                "    tp_size = get_tensor_model_parallel_world_size()\n"
                "    if tp_size == 1:\n"
                "        if residual is None:\n"
                "            return norm(hidden_states), hidden_states\n"
                "        return norm(hidden_states, residual)\n"
                "\n"
                f"    # {MARKER}\n"
                "    from vllm.distributed import get_tp_group as _moet_get_tp_group\n"
                "\n"
                "    _moet_sm120_comm = getattr(\n"
                "        _moet_get_tp_group().device_communicator,\n"
                '        "sm120_pcie_ipc_ar_comm",\n'
                "        None,\n"
                "    )\n"
                "    if _moet_sm120_comm is not None and _moet_sm120_comm.should_use_fused_norm(\n"
                "        hidden_states, residual, norm\n"
                "    ):\n"
                "        return _moet_sm120_comm.all_reduce_rms_norm(\n"
                "            hidden_states, residual, norm\n"
                "        )\n"
                "\n"
                "    if flashinfer_trtllm_fused_allreduce_norm is not None:\n"
            ),
        ),
    ),
)

PATCH_GLM_LOOP_TAP_DEDUP = FilePatch(
    rel_path="models/glm_loop/nvidia/model.py",
    hunks=(
        Hunk(
            name="dedup_aux_tap_allreduce_inside_layer_loop",
            old=(
                "            if slot in aux_layers:\n"
                "                aux_hidden_states.append(\n"
                "                    self._tap(hidden_states, residual, mlp_reduced, sp, num_tokens)\n"
                "                )\n"
                "            layer = self.layers[slot]\n"
                "            hidden_states, residual = layer(positions, hidden_states, residual, attn_in)\n"
            ),
            new=(
                f"            # {MARKER}\n"
                "            layer = self.layers[slot]\n"
                "            if slot in aux_layers:\n"
                "                if (\n"
                "                    not sp\n"
                "                    and not mlp_reduced\n"
                "                    and residual is not None\n"
                "                    and attn_in is None\n"
                "                    and active() is None\n"
                "                    and isinstance(hidden_states, torch.Tensor)\n"
                "                ):\n"
                "                    from vllm.models.common.ops.fused_allreduce_rms_norm import (\n"
                "                        fused_allreduce_rms_norm as _moet_fused_ar_norm,\n"
                "                    )\n"
                "\n"
                "                    attn_in, _moet_stream = _moet_fused_ar_norm(\n"
                "                        hidden_states, residual, layer.input_layernorm\n"
                "                    )\n"
                "                    aux_hidden_states.append(_moet_stream.clone())\n"
                "                    hidden_states = _moet_stream\n"
                "                    residual = None\n"
                "                else:\n"
                "                    aux_hidden_states.append(\n"
                "                        self._tap(hidden_states, residual, mlp_reduced, sp, num_tokens)\n"
                "                    )\n"
                "            hidden_states, residual = layer(positions, hidden_states, residual, attn_in)\n"
            ),
        ),
        Hunk(
            name="dedup_aux_tap_allreduce_at_end_layer_final_norm",
            old=(
                "        if self.end_layer in aux_layers:\n"
                "            aux_hidden_states.append(\n"
                "                self._tap(hidden_states, residual, mlp_reduced, sp, num_tokens)\n"
                "            )\n"
                "\n"
                "        if residual is None:\n"
                "            out = cast(torch.Tensor, self.norm(hidden_states))\n"
                "        elif mlp_reduced:\n"
                "            out = cast(torch.Tensor, self.norm(hidden_states, residual)[0])\n"
                "        else:\n"
                "            out = final_norm(hidden_states, residual, self.norm)\n"
            ),
            new=(
                "        if (\n"
                "            self.end_layer in aux_layers\n"
                "            and not sp\n"
                "            and not mlp_reduced\n"
                "            and residual is not None\n"
                "            and active() is None\n"
                "            and isinstance(hidden_states, torch.Tensor)\n"
                "        ):\n"
                "            from vllm.models.common.ops.fused_allreduce_rms_norm import (\n"
                "                fused_allreduce_rms_norm as _moet_fused_ar_norm,\n"
                "            )\n"
                "\n"
                "            out, _moet_stream = _moet_fused_ar_norm(\n"
                "                hidden_states, residual, self.norm\n"
                "            )\n"
                "            aux_hidden_states.append(_moet_stream)\n"
                "        else:\n"
                "            if self.end_layer in aux_layers:\n"
                "                aux_hidden_states.append(\n"
                "                    self._tap(hidden_states, residual, mlp_reduced, sp, num_tokens)\n"
                "                )\n"
                "\n"
                "            if residual is None:\n"
                "                out = cast(torch.Tensor, self.norm(hidden_states))\n"
                "            elif mlp_reduced:\n"
                "                out = cast(torch.Tensor, self.norm(hidden_states, residual)[0])\n"
                "            else:\n"
                "                out = final_norm(hidden_states, residual, self.norm)\n"
            ),
        ),
    ),
)

ALL_PATCHES: tuple[FilePatch, ...] = (PATCH_FUSED_AR_NORM, PATCH_GLM_LOOP_TAP_DEDUP)


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    import vllm  # type: ignore[import-not-found]

    return pathlib.Path(vllm.__file__).resolve().parent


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
            out = src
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
