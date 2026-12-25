#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Anchored, idempotent M5 patcher for GLM-5.4 SM120 Fused MoE Router + Top-8.

Replaces the 3-kernel MoE router chain executed on every MoE layer (103 executed
MoE layers/step in GLM-5.4):
  1. `cutlass_80_wmma_tensorop_s161616gemm_bf16` / `s16816gemm_bf16`
  2. `cublasLt::splitKreduce_kernel`
  3. `vllm::moe::single_group_topk_block_kernel<float, float, int, SIGMOID, 256, 8>`

with our zero-spill SM120 `libglm54_router_topk_sm120.so` early-PDL Tensor-Core /
GEMV + Split-K-reduce + FP32 sigmoid + `e_score_correction_bias` + exact bitonic
Top-8 + renorm + `routed_scaling_factor` kernel suite.

Environment controls:
  - `VLLM_MOET_GLM54_FUSED_ROUTER` (default `"0"` — opt-in):
      Set to `"1"` / `"true"` / `"on"` to enable the fused SM120 router path.
  - `VLLM_MOET_GLM54_FUSED_ROUTER_MAX_TOKENS` (default `"512"`):
      Maximum token count routed through the fused SM120 kernel (larger prefill
      batches fall back cleanly to the stock cuBLAS + `grouped_topk` path).
  - `VLLM_MOET_GLM54_FUSED_ROUTER_LIB` (optional):
      Explicit path to `libglm54_router_topk_sm120.so`.

Usage:
  python3 tools/glm54_sm120/patch_m5_router.py --check [--vllm-root DIR]
  python3 tools/glm54_sm120/patch_m5_router.py --apply [--vllm-root DIR]
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import os
import pathlib
import sys

MARKER_PREFIX = "[vllm-moet-glm54-sm120]"
MARKER = f"{MARKER_PREFIX}:m5-fused-router-topk-sm120"


@dataclasses.dataclass(frozen=True)
class Hunk:
    name: str
    old: str
    new: str


@dataclasses.dataclass(frozen=True)
class FilePatch:
    rel_path: str
    marker: str
    hunks: tuple[Hunk, ...]


def discover_vllm_root(explicit: pathlib.Path | None = None) -> pathlib.Path:
    if explicit is not None:
        return explicit.resolve()
    env_root = os.environ.get("VLLM_ROOT") or os.environ.get("TQ_VLLM_ROOT")
    if env_root:
        return pathlib.Path(env_root).resolve()
    try:
        import vllm  # type: ignore[import-not-found]

        return pathlib.Path(vllm.__file__).resolve().parent
    except ImportError:
        for cand in (
            "/usr/local/lib/python3.14/dist-packages/vllm",
            "/usr/local/lib/python3.13/dist-packages/vllm",
            "/usr/local/lib/python3.12/dist-packages/vllm",
            "/usr/local/lib/python3.11/dist-packages/vllm",
        ):
            p = pathlib.Path(cand)
            if p.is_dir():
                return p
        raise RuntimeError(
            "Could not locate vLLM package root; pass --vllm-root or set VLLM_ROOT"
        ) from None


_M5_ROUTER_HELPERS = (
    f"# {MARKER}\n"
    "import ctypes as _moet_ctypes\n"
    "import os as _moet_os\n"
    "import pathlib as _moet_pathlib\n"
    "\n"
    "_MOET_ROUTER_LIB = None\n"
    "_MOET_ROUTER_LIB_CHECKED = False\n"
    "_MOET_ROUTER_WS_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}\n"
    "_MOET_ROUTER_LOGGED = False\n"
    "\n"
    "\n"
    "def _moet_router_enabled() -> bool:\n"
    "    raw = _moet_os.environ.get('VLLM_MOET_GLM54_FUSED_ROUTER', '0').strip().lower()\n"
    "    return raw in ('1', 'true', 'on', 'yes', 'force')\n"
    "\n"
    "\n"
    "def _moet_router_max_tokens() -> int:\n"
    "    raw = _moet_os.environ.get('VLLM_MOET_GLM54_FUSED_ROUTER_MAX_TOKENS', '512').strip()\n"
    "    try:\n"
    "        val = int(raw)\n"
    "        return max(1, val)\n"
    "    except ValueError:\n"
    "        return 512\n"
    "\n"
    "\n"
    "def _moet_load_router_lib():\n"
    "    global _MOET_ROUTER_LIB, _MOET_ROUTER_LIB_CHECKED\n"
    "    if _MOET_ROUTER_LIB_CHECKED:\n"
    "        return _MOET_ROUTER_LIB\n"
    "    _MOET_ROUTER_LIB_CHECKED = True\n"
    "    if not _moet_router_enabled():\n"
    "        return None\n"
    "    if not (current_platform.is_cuda() and current_platform.is_device_capability_family(120)):\n"
    "        return None\n"
    "    cands: list[str] = []\n"
    "    for env_key in ('VLLM_MOET_GLM54_ROUTER_SO', 'VLLM_MOET_GLM54_FUSED_ROUTER_LIB'):\n"
    "        env_lib = _moet_os.environ.get(env_key, '').strip()\n"
    "        if env_lib:\n"
    "            cands.append(env_lib)\n"
    "    cands.extend([\n"
    "        '/opt/vllm-moet/glm54_sm120/lib/libglm54_router_topk_sm120.so',\n"
    "        '/usr/local/lib/libglm54_router_topk_sm120.so',\n"
    "        '/opt/glm54_sm120/libglm54_router_topk_sm120.so',\n"
    "    ])\n"
    "    for cand in cands:\n"
    "        if cand and _moet_pathlib.Path(cand).is_file():\n"
    "            try:\n"
    "                lib = _moet_ctypes.CDLL(cand)\n"
    "                fn = lib.glm54_launch_router_topk_sm120\n"
    "                fn.argtypes = [\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                    _moet_ctypes.c_int,\n"
    "                    _moet_ctypes.c_int,\n"
    "                    _moet_ctypes.c_int,\n"
    "                    _moet_ctypes.c_int,\n"
    "                    _moet_ctypes.c_int,\n"
    "                    _moet_ctypes.c_float,\n"
    "                    _moet_ctypes.c_void_p,\n"
    "                ]\n"
    "                fn.restype = _moet_ctypes.c_int\n"
    "                _MOET_ROUTER_LIB = fn\n"
    "                logger.info('GLM-5.4 SM120 fused router loaded: %s', cand)\n"
    "                return _MOET_ROUTER_LIB\n"
    "            except Exception as exc:\n"
    "                logger.warning('Failed to load %s: %s', cand, exc)\n"
    "    logger.warning_once('VLLM_MOET_GLM54_FUSED_ROUTER=1 set but libglm54_router_topk_sm120.so not found; using stock router.')\n"
    "    return None\n"
    "\n"
    "\n"
    "def _moet_get_router_workspace(device: torch.device, min_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:\n"
    "    dev_idx = device.index if device.index is not None else torch.cuda.current_device()\n"
    "    entry = _MOET_ROUTER_WS_CACHE.get(dev_idx)\n"
    "    cap = max(_moet_router_max_tokens(), min_tokens, 64)\n"
    "    if entry is not None and entry[2] >= min_tokens:\n"
    "        return entry[0], entry[1]\n"
    "    # Worst-case Split-K partials across auto-dispatch modes: <= 16 splits * ceil(cap/64)*64 * 256\n"
    "    padded_cap = ((cap + 63) // 64) * 64\n"
    "    ws_partials = torch.zeros(padded_cap * 16 * 256, dtype=torch.float32, device=device)\n"
    "    ws_counters = torch.zeros((padded_cap + 15) // 16, dtype=torch.int32, device=device)\n"
    "    _MOET_ROUTER_WS_CACHE[dev_idx] = (ws_partials, ws_counters, padded_cap)\n"
    "    return ws_partials, ws_counters\n"
    "\n"
    "\n"
    "def _moet_try_glm54_fused_router(\n"
    "    runner: 'MoERunner',\n"
    "    hidden_states: torch.Tensor,\n"
    ") -> tuple[torch.Tensor, torch.Tensor] | None:\n"
    "    global _MOET_ROUTER_LOGGED\n"
    "    fn = _moet_load_router_lib()\n"
    "    if fn is None:\n"
    "        return None\n"
    "    import vllm.envs as _moet_envs\n"
    "    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (\n"
    "        GroupedTopKRouter as _MoetGroupedTopKRouter,\n"
    "    )\n"
    "    if _moet_envs.VLLM_BATCH_INVARIANT:\n"
    "        return None\n"
    "    if (\n"
    "        runner.gate is None\n"
    "        or runner._fse_fuse_gate\n"
    "        or getattr(runner.gate, 'bias', None) is not None\n"
    "        or runner.do_naive_dispatch_combine\n"
    "        or runner.moe_config.pcp_size > 1\n"
    "        or runner.routed_experts.quant_method.is_monolithic\n"
    "    ):\n"
    "        return None\n"
    "    router = runner.router\n"
    "    if (\n"
    "        not isinstance(router, _MoetGroupedTopKRouter)\n"
    "        or router.top_k != 8\n"
    "        or router.global_num_experts != 256\n"
    "        or router.num_expert_group != 1\n"
    "        or router.topk_group != 1\n"
    "        or router.scoring_func != 'sigmoid'\n"
    "        or router.bias_vl is not None\n"
    "        or router.eplb_state is not None\n"
    "        or router.capture_fn is not None\n"
    "        or router._routing_replay_out is not None\n"
    "    ):\n"
    "        return None\n"
    "    idx_dtype = runner._quant_method.topk_indices_dtype\n"
    "    if idx_dtype is not None and idx_dtype != torch.int32:\n"
    "        return None\n"
    "    if (\n"
    "        not hidden_states.is_cuda\n"
    "        or hidden_states.dtype != torch.bfloat16\n"
    "        or hidden_states.ndim != 2\n"
    "        or not hidden_states.is_contiguous()\n"
    "    ):\n"
    "        return None\n"
    "    num_tokens, hidden_size = hidden_states.shape\n"
    "    if num_tokens <= 0 or num_tokens > _moet_router_max_tokens() or (hidden_size & 63) != 0:\n"
    "        return None\n"
    "    weight = getattr(runner.gate, 'weight', None)\n"
    "    if (\n"
    "        weight is None\n"
    "        or weight.dtype != torch.bfloat16\n"
    "        or weight.shape != (256, hidden_size)\n"
    "        or not weight.is_contiguous()\n"
    "    ):\n"
    "        return None\n"
    "    bias = router.e_score_correction_bias\n"
    "    bias_ptr = 0\n"
    "    if bias is not None:\n"
    "        bias_t = bias.data if hasattr(bias, 'data') else bias\n"
    "        if bias_t.dtype != torch.float32 or bias_t.shape != (256,) or not bias_t.is_contiguous():\n"
    "            return None\n"
    "        bias_ptr = bias_t.data_ptr()\n"
    "    is_padding = get_moe_padding_mask(num_tokens) if router.masks_padding else None\n"
    "    pad_ptr = 0\n"
    "    if is_padding is not None:\n"
    "        if is_padding.dtype != torch.bool or not is_padding.is_contiguous():\n"
    "            is_padding = is_padding.to(dtype=torch.bool).contiguous()\n"
    "        pad_ptr = is_padding.data_ptr()\n"
    "    ws_partials, ws_counters = _moet_get_router_workspace(hidden_states.device, num_tokens)\n"
    "    topk_weights = torch.empty((num_tokens, 8), dtype=torch.float32, device=hidden_states.device)\n"
    "    topk_ids = torch.empty((num_tokens, 8), dtype=torch.int32, device=hidden_states.device)\n"
    "    stream = torch.cuda.current_stream(hidden_states.device).cuda_stream\n"
    "    err = fn(\n"
    "        hidden_states.data_ptr(),\n"
    "        weight.data_ptr(),\n"
    "        bias_ptr,\n"
    "        pad_ptr,\n"
    "        topk_weights.data_ptr(),\n"
    "        topk_ids.data_ptr(),\n"
    "        ws_partials.data_ptr(),\n"
    "        ws_counters.data_ptr(),\n"
    "        num_tokens,\n"
    "        hidden_size,\n"
    "        256,\n"
    "        8,\n"
    "        1 if router.renormalize else 0,\n"
    "        float(router.routed_scaling_factor),\n"
    "        stream,\n"
    "    )\n"
    "    if err != 0:\n"
    "        logger.warning_once('glm54_launch_router_topk_sm120 returned CUDA error %d; falling back to stock router.', err)\n"
    "        return None\n"
    "    if not _MOET_ROUTER_LOGGED:\n"
    "        _MOET_ROUTER_LOGGED = True\n"
    "        logger.info(\n"
    "            'GLM-5.4 SM120 fused router ACTIVE (T=%d, K=%d, E=256, topk=8, max_tokens=%d)',\n"
    "            num_tokens, hidden_size, _moet_router_max_tokens(),\n"
    "        )\n"
    "    return topk_weights, topk_ids\n"
)


PATCH = FilePatch(
    rel_path="model_executor/layers/fused_moe/runner/moe_runner.py",
    marker=MARKER,
    hunks=(
        Hunk(
            name="inject_sm120_fused_router_helpers",
            old="logger = init_logger(__name__)\n",
            new="logger = init_logger(__name__)\n\n" + _M5_ROUTER_HELPERS,
        ),
        Hunk(
            name="dispatch_sm120_fused_router_in_forward_impl",
            old=(
                "        # If the Runner holds the gate, apply it after the stream sync,\n"
                "        # so it can run overlapped with the\n"
                "        # NOTE: in future PR, MoE runner will always hold the gate.\n"
                "        if self.gate is not None:\n"
                "            if self._fse_fuse_gate:\n"
                "                router_logits = dispatch_unquantized_gemm()(\n"
                "                    self, hidden_states, self._combined_gate_weight, None\n"
                "                )\n"
                "            else:\n"
                "                router_logits, _ = self.gate(hidden_states)\n"
                "\n"
                "        with self._sequence_parallel_context():\n"
                "            # TODO(bnell): parts of the dispatch/combine steps will go away once\n"
                "            # #32567 lands and the remaining kernels are made MKs.  The PCP\n"
                "            # code will probably remain\n"
                "            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(\n"
                "                hidden_states,\n"
                "                router_logits,\n"
                "            )\n"
                "\n"
                "            shared_output, hidden_states = self._apply_quant_method(\n"
                "                hidden_states=hidden_states,\n"
                "                router_logits=router_logits,\n"
                "                shared_experts_input=shared_experts_input,\n"
                "                input_ids=input_ids,\n"
                "                shared_experts_overlapping=shared_experts_overlapping,\n"
                "                hidden_states_scale=hidden_states_scale,\n"
                "            )\n"
                "\n"
                "            return self._maybe_combine(\n"
                "                shared_output,\n"
                "                hidden_states,\n"
                "            )\n"
            ),
            new=(
                "        fused_routing = _moet_try_glm54_fused_router(self, hidden_states)\n"
                "        if fused_routing is not None:\n"
                "            topk_weights, topk_ids = fused_routing\n"
                "            with self._sequence_parallel_context():\n"
                "                self._maybe_apply_shared_experts(\n"
                "                    shared_experts_input, SharedExpertsOrder.NO_OVERLAP\n"
                "                )\n"
                "                fused_out = self.routed_experts.forward_modular(\n"
                "                    x=hidden_states,\n"
                "                    topk_weights=topk_weights,\n"
                "                    topk_ids=topk_ids,\n"
                "                    shared_experts=self._shared_experts,\n"
                "                    shared_experts_input=shared_experts_input,\n"
                "                )\n"
                "                if shared_experts_overlapping:\n"
                "                    assert self._shared_experts is not None\n"
                "                    self._shared_experts.wait()\n"
                "                shared_output = (\n"
                "                    self._shared_experts.output\n"
                "                    if self._shared_experts is not None\n"
                "                    else None\n"
                "                )\n"
                "                return self._maybe_combine(shared_output, fused_out)\n"
                "\n"
                "        # If the Runner holds the gate, apply it after the stream sync,\n"
                "        # so it can run overlapped with the\n"
                "        # NOTE: in future PR, MoE runner will always hold the gate.\n"
                "        if self.gate is not None:\n"
                "            if self._fse_fuse_gate:\n"
                "                router_logits = dispatch_unquantized_gemm()(\n"
                "                    self, hidden_states, self._combined_gate_weight, None\n"
                "                )\n"
                "            else:\n"
                "                router_logits, _ = self.gate(hidden_states)\n"
                "\n"
                "        with self._sequence_parallel_context():\n"
                "            # TODO(bnell): parts of the dispatch/combine steps will go away once\n"
                "            # #32567 lands and the remaining kernels are made MKs.  The PCP\n"
                "            # code will probably remain\n"
                "            hidden_states, router_logits, hidden_states_scale = self._maybe_dispatch(\n"
                "                hidden_states,\n"
                "                router_logits,\n"
                "            )\n"
                "\n"
                "            shared_output, hidden_states = self._apply_quant_method(\n"
                "                hidden_states=hidden_states,\n"
                "                router_logits=router_logits,\n"
                "                shared_experts_input=shared_experts_input,\n"
                "                input_ids=input_ids,\n"
                "                shared_experts_overlapping=shared_experts_overlapping,\n"
                "                hidden_states_scale=hidden_states_scale,\n"
                "            )\n"
                "\n"
                "            return self._maybe_combine(\n"
                "                shared_output,\n"
                "                hidden_states,\n"
                "            )\n"
            ),
        ),
    ),
)


def apply_file_patch(
    vllm_root: pathlib.Path,
    fp: FilePatch,
    *,
    apply: bool,
) -> str:
    path = vllm_root / fp.rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Target vLLM file not found: {path}")

    src = path.read_text(encoding="utf-8")
    if fp.marker in src:
        compile(ast.parse(src, filename=str(path)), str(path), "exec")
        return "already-patched"

    out = src
    for hunk in fp.hunks:
        count = out.count(hunk.old)
        if count != 1:
            raise AssertionError(
                f"Anchor mismatch in {fp.rel_path} [{hunk.name}]: "
                f"found {count} matches (expected 1)\n--- anchor ---\n{hunk.old[:280]}"
            )
        out = out.replace(hunk.old, hunk.new, 1)

    if fp.marker not in out:
        raise AssertionError(f"Marker {fp.marker!r} missing after patching {fp.rel_path}")
    compile(ast.parse(out, filename=str(path)), str(path), "exec")

    if apply:
        path.write_text(out, encoding="utf-8")
        return "patched"
    return "would-patch"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Anchored, idempotent M5 SM120 GLM-5.4 fused MoE router + Top-8 patcher "
            "(opt-in via VLLM_MOET_GLM54_FUSED_ROUTER=1)."
        )
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify anchors without modifying files")
    mode.add_argument("--apply", action="store_true", help="Apply patch in place with AST check")
    ap.add_argument("--vllm-root", type=pathlib.Path, default=None, help="Path to vllm package root")
    args = ap.parse_args(argv)

    vllm_root = discover_vllm_root(args.vllm_root)
    status = apply_file_patch(vllm_root, PATCH, apply=args.apply)
    print(f"[{status}] {PATCH.rel_path} (root={vllm_root})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
