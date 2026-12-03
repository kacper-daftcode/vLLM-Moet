#!/usr/bin/env python3
"""Step 51: Route remaining TP4 decode collectives through P2P AR/AG and fuse MoE topk-sum into Phase-0 P2P push.

Switches (all default 0):
  - VLLM_MOET_EMBED_P2P_AR=1: VocabParallelEmbedding decode AllReduce via P2P AR.
  - VLLM_MOET_ENGRAM_P2P_AG=1: Engram wkv and Engram.embed decode AllGather via P2P AG.
  - VLLM_MOET_P2P_TOPKSUM_PUSH=1: fuse b12x _moet_topksum_add into Phase-0 of p2p_allreduce_sm120.topksum_push.
  - Drafter final AR (dspark.py) and mhc_shifted_post_pre fallback AR routed through _moet_p2p_all_reduce.

Usage: python3 patch_vllm_p2p_decode_sites_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
FLASHINFER = Path("/usr/local/lib/python3.12/dist-packages/flashinfer")

VPE = VLLM / "model_executor/layers/vocab_parallel_embedding.py"
ENGRAM = VLLM / "models/deepseek_v41/common/engram.py"
MOE_RUNNER = VLLM / "model_executor/layers/fused_moe/runner/moe_runner.py"
B12X_IMPL = FLASHINFER / "experimental/b12x/moe/fused_moe/_impl.py"
MODEL = VLLM / "models/deepseek_v41/nvidia/model.py"
MHC = VLLM / "models/deepseek_v41/nvidia/ops/mhc.py"
DSPARK = VLLM / "models/deepseek_v41/nvidia/dspark.py"

EDITS: list[tuple[Path, list[tuple[str, str, str]]]] = [
    (
        VPE,
        [
            (
                """        if self.reduce_results:
            output_parallel = (
                self.parallel_group.all_reduce(output_parallel)
                if self.parallel_group is not None
                else tensor_model_parallel_all_reduce(output_parallel)
            )""",
                """        if self.reduce_results:
            if self.parallel_group is not None:
                output_parallel = self.parallel_group.all_reduce(output_parallel)
            else:
                import os as _os
                if (
                    _os.environ.get("VLLM_MOET_EMBED_P2P_AR", "0") == "1"
                    and output_parallel.dim() == 2
                    and output_parallel.shape[0] <= 8
                    and output_parallel.shape[1] == 5120
                    and output_parallel.dtype == torch.bfloat16
                ):
                    from vllm.models.deepseek_v41.nvidia.ops.mhc import _moet_p2p_all_reduce
                    output_parallel = _moet_p2p_all_reduce(output_parallel)
                else:
                    output_parallel = tensor_model_parallel_all_reduce(output_parallel)""",
                "vocab_embed_p2p_ar",
            )
        ],
    ),
    (
        ENGRAM,
        [
            (
                """    return tensor_model_parallel_all_gather(wkv.quant_method.apply(part, x, None))""",
                """    _out = wkv.quant_method.apply(part, x, None)
    import os as _os
    if (
        _os.environ.get("VLLM_MOET_ENGRAM_P2P_AG", "0") == "1"
        and tp_size == 4
        and _out.dim() == 2
        and _out.shape[0] <= 64
        and _out.is_cuda
    ):
        from vllm.models.deepseek_v41.nvidia.ops.mhc import _moet_p2p_resolve
        import vllm.models.deepseek_v41.nvidia.ops.mhc as _mhc_mod
        _moet_p2p_resolve()
        if _mhc_mod._MOET_P2P_AR and hasattr(_mhc_mod._MOET_P2P_AR, "all_gather"):
            return _mhc_mod._MOET_P2P_AR.all_gather(_out)
    return tensor_model_parallel_all_gather(_out)""",
                "engram_wkv_p2p_ag",
            ),
            (
                """        rows = tensor_model_parallel_all_gather(rows, dim=1)
        return rows[:, : self.embed_tokens.n_hash_cols]""",
                """        import os as _os
        if (
            _os.environ.get("VLLM_MOET_ENGRAM_P2P_AG", "0") == "1"
            and self.embed_tokens.tp_size == 4
            and rows.dim() == 3
            and 0 < rows.shape[0] <= 64
            and rows.is_cuda
        ):
            from vllm.models.deepseek_v41.nvidia.ops.mhc import _moet_p2p_resolve
            import vllm.models.deepseek_v41.nvidia.ops.mhc as _mhc_mod
            _moet_p2p_resolve()
            if _mhc_mod._MOET_P2P_AR and hasattr(_mhc_mod._MOET_P2P_AR, "all_gather"):
                _t, _lh, _d = rows.shape
                _flat = rows.contiguous().view(_t, _lh * _d)
                _g = _mhc_mod._MOET_P2P_AR.all_gather(_flat)
                rows = _g.view(_t, _lh * self.embed_tokens.tp_size, _d)
                return rows[:, : self.embed_tokens.n_hash_cols]
        rows = tensor_model_parallel_all_gather(rows, dim=1)
        return rows[:, : self.embed_tokens.n_hash_cols]""",
                "engram_embed_p2p_ag",
            ),
        ],
    ),
    (
        MOE_RUNNER,
        [
            (
                """_MOET_TOPKSUM_ADD_CTX: dict = {"helper": None, "consumed": False, "again": False}""",
                """_MOET_TOPKSUM_ADD_CTX: dict = {"helper": None, "consumed": False, "again": False, "p2p_armed": False, "p2p_push_ok": False}""",
                "topksum_ctx_keys",
            ),
            (
                """    ctx = _MOET_TOPKSUM_ADD_CTX
    ctx["helper"] = None
    ctx["consumed"] = False
    ctx["again"] = False
    if not _MOET_TOPKSUM_ADD_ON:""",
                """    ctx = _MOET_TOPKSUM_ADD_CTX
    ctx["helper"] = None
    ctx["consumed"] = False
    ctx["again"] = False
    ctx["p2p_push_ok"] = False
    if not _MOET_TOPKSUM_ADD_ON:""",
                "topksum_ctx_reset",
            ),
            (
                """    ctx["helper"] = helper""",
                """    ctx["helper"] = helper
    ctx["p2p_push_ok"] = (
        bool(ctx.get("p2p_armed"))
        and bool(runner.moe_config.skip_final_all_reduce)
        and not runner.moe_config.is_sequence_parallel
        and runner.moe_config.tp_size == 4
        and getattr(runner.router, "zero_expert_num", 0) == 0
    )""",
                "topksum_ctx_arm",
            ),
        ],
    ),
    (
        B12X_IMPL,
        [
            (
                """    helper.wait()  # the main stream joins the aux stream here instead of before the runner's add
    _moet_topksum_add_launch(route_output, route_ids, shared, output, m, num_topk, k)
    ctx["consumed"] = True
    return True""",
                """    helper.wait()  # the main stream joins the aux stream here instead of before the runner's add
    if ctx.get("p2p_push_ok"):
        try:
            from vllm.models.deepseek_v41.nvidia.ops import mhc as _mhc_mod
            _p2p = _mhc_mod._MOET_P2P_AR
            if _p2p and hasattr(_p2p, "topksum_push") and _p2p.topksum_push(
                route_output, route_ids, shared, output, m, num_topk, k
            ):
                ctx["consumed"] = True
                return True
        except Exception:  # noqa: BLE001
            pass
    _moet_topksum_add_launch(route_output, route_ids, shared, output, m, num_topk, k)
    ctx["consumed"] = True
    return True""",
                "b12x_topksum_push",
            )
        ],
    ),
    (
        MODEL,
        [
            (
                """        if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):
            # The next layer's first boundary finalizes it with the all-reduce.
            x = self.ffn.forward_unfinalized(x, input_ids)
        else:
            x = self.ffn(x, input_ids, mega_gate_metadata)""",
                """        if self.fuse_mhc_all_reduce and self.ffn.defers_finalize(x.shape[0]):
            # The next layer's first boundary finalizes it with the all-reduce.
            x = self.ffn.forward_unfinalized(x, input_ids)
        else:
            from vllm.model_executor.layers.fused_moe.runner import moe_runner as _moet_mr
            _moet_arm_p2p = bool(self.fuse_mhc_all_reduce and not moet_sp)
            if _moet_arm_p2p:
                _moet_mr._MOET_TOPKSUM_ADD_CTX["p2p_armed"] = True
            try:
                x = self.ffn(x, input_ids, mega_gate_metadata)
            finally:
                if _moet_arm_p2p:
                    _moet_mr._MOET_TOPKSUM_ADD_CTX["p2p_armed"] = False""",
                "decoder_layer_arm_p2p",
            )
        ],
    ),
    (
        MHC,
        [
            (
                """        else:
            x = get_tp_group().all_reduce(x)""",
                """        else:
            x = _moet_p2p_all_reduce(x)""",
                "mhc_fallback_p2p_ar",
            )
        ],
    ),
    (
        DSPARK,
        [
            (
                """        if self.fuse_mhc_all_reduce:
            # [vllm-moet] sm_120 drafter mHC stream: the last layer has no successor boundary to
            # all-reduce its FFN output (as DeepseekV4Model._collapse does for the target)
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)""",
                """        if self.fuse_mhc_all_reduce:
            # [vllm-moet] sm_120 drafter mHC stream: the last layer has no successor boundary to
            # all-reduce its FFN output (as DeepseekV4Model._collapse does for the target)
            from .ops.mhc import _moet_p2p_all_reduce
            hidden_states = _moet_p2p_all_reduce(hidden_states)""",
                "drafter_final_p2p_ar",
            )
        ],
    ),
]


def apply_one(path: Path, pairs: list[tuple[str, str, str]], check: bool) -> None:
    s = path.read_text()
    out = s
    for old, new, label in pairs:
        if new in out:
            continue
        if out.count(old) != 1:
            raise SystemExit(f"{path}: anchor '{label}' found {out.count(old)} times (expected 1)")
        out = out.replace(old, new, 1)
    if check:
        if out != s:
            raise SystemExit(f"{path}: not patched")
        return
    if out != s:
        compile(out, str(path), "exec")
        path.write_text(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    for path, pairs in EDITS:
        apply_one(path, pairs, a.check)
    print("step 51 p2p decode sites + topksum_push:", "OK" if a.check else "patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
