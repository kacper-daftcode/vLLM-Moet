#!/usr/bin/env python3
"""Step 50: TP4 vocab-sharded persistent Markov sampling in DSpark and vocab-sharded greedy target verification.

Adds two bit-exact TP4 vocab-sharded CUDA C++ paths backed by sharded_markov/markov_p2p_sm120.cu:
  - VLLM_MOET_SHARDED_MARKOV=1 (default 0): persistent 1-launch transposed Markov sampling in the DSpark drafter,
    skipping draft_logits P2P push/scatter when all active requests are greedy.
  - VLLM_MOET_SHARDED_VERIFY=1 (default 0): vocab-sharded greedy target verification in model_runner.sample_tokens,
    skipping the target lm_head AllGather and RejectionSampler launches on purely greedy batches (0 host-device sync).

Usage: python3 patch_vllm_sharded_markov_sm120.py [--check]   (idempotent)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

VLLM = Path("/usr/local/lib/python3.12/dist-packages/vllm")
DSPARK = VLLM / "models/deepseek_v41/nvidia/dspark.py"
MODEL = VLLM / "models/deepseek_v41/nvidia/model.py"
VL_MODEL = VLLM / "models/deepseek_v41/nvidia/vl_model.py"
RUNNER = VLLM / "v1/worker/gpu/model_runner.py"

DSPARK_FN_OLD = """    gemv, quantize, w_q, w_sf = state
    a_q, a_sf = quantize(hidden_states, is_sf_swizzled_layout=True)
    logits = gemv(a_q, a_sf, w_q, w_sf)
    if model.lm_head.tp_size > 1:
        if model.lm_head.tp_size == 4 and logits.dim() == 2:  # [vllm-moet] step 25 P2P all-gather of the logits
            from .ops.mhc import _moet_p2p_all_gather

            logits = _moet_p2p_all_gather(logits)
        else:
            logits = lp._gather_logits(logits)
    return logits[..., : lp.org_vocab_size]"""

DSPARK_FN_NEW = DSPARK_FN_OLD + """


def _moet_mxfp8_lm_head_shard(model, hidden_states: torch.Tensor) -> torch.Tensor | None:
    \"\"\"[vllm-moet] step 50: local TP4 vocab shard of drafter lm_head MXFP8 GEMV (no AllGather).\"\"\"
    import os
    if (
        hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
        or model.lm_head.tp_size != 4
    ):
        return None
    if hidden_states.shape[0] > 16:
        if (
            os.environ.get("VLLM_MOET_SHARDED_MARKOV_LARGE_M", "0") == "1"
            and hidden_states.shape[0] <= 64
        ):
            return model.logits_processor(model.lm_head, hidden_states, skip_gather=True)
        return None
    if os.environ.get("VLLM_MOET_DRAFTER_LM_HEAD_MXFP8", "1") != "1":
        return None
    if getattr(model, "_moet_lm_head_mxfp8", None) is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        lp = model.logits_processor
        if (
            lp.logits_as_input
            or lp.soft_cap is not None
            or lp.scale != 1.0
            or lp.head_dtype not in (None, hidden_states.dtype)
        ):
            return None
        try:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import _sm120_gemv_for
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        except ImportError:
            model._moet_lm_head_mxfp8 = False
            return None
        gemv = _sm120_gemv_for(hidden_states.shape[0], torch.bfloat16)
        if gemv is None:
            model._moet_lm_head_mxfp8 = False
            return None
        w_q, w_sf = mxfp8_e4m3_quantize(model.lm_head.weight.data, is_sf_swizzled_layout=True)
        model._moet_lm_head_mxfp8 = (gemv, mxfp8_e4m3_quantize, w_q, w_sf)
    state = model._moet_lm_head_mxfp8
    if state is False:
        return None
    gemv, quantize, w_q, w_sf = state
    a_q, a_sf = quantize(hidden_states, is_sf_swizzled_layout=True)
    return gemv(a_q, a_sf, w_q, w_sf)"""

DSPARK_SAMP_OLD = """        if os.environ.get("VLLM_MOET_FUSED_MARKOV", "1") != "1" or torch.cuda.get_device_capability()[0] != 12:
            return False
        from vllm.models.deepseek_v41.amd.ops import fused_markov

        # upstream gates the kernels to gfx942 + --monokernel; on sm_120 they always apply
        fused_markov.enabled = _moet_fused_markov_on
        return fused_markov.sample_sequential(speculator, num_reqs, head_hidden)"""

DSPARK_SAMP_NEW = """        if os.environ.get("VLLM_MOET_FUSED_MARKOV", "1") != "1" or torch.cuda.get_device_capability()[0] != 12:
            return False
        # [vllm-moet] step 50: TP4 vocab-sharded persistent Markov sampling
        if os.environ.get("VLLM_MOET_SHARDED_MARKOV", "0") == "1" and self.lm_head.tp_size == 4:
            import sys
            _md = os.environ.get("VLLM_MOET_SHARDED_MARKOV_DIR", "/opt/vllm-moet/dsv41_sm120/sharded_markov")
            if _md not in sys.path:
                sys.path.insert(0, _md)
            import sharded_markov_sm120 as _sm
            def _shard_fn(sh):
                return _moet_mxfp8_lm_head_shard(self, self.model.norm(sh))
            if _sm.sample_sequential_sharded(speculator, num_reqs, head_hidden, _shard_fn):
                return True
        from vllm.models.deepseek_v41.amd.ops import fused_markov

        # upstream gates the kernels to gfx942 + --monokernel; on sm_120 they always apply
        fused_markov.enabled = _moet_fused_markov_on
        return fused_markov.sample_sequential(speculator, num_reqs, head_hidden)"""

MODEL_SHARD_OLD = """    if model.lm_head.tp_size > 1:
        if model.lm_head.tp_size == 4 and logits.dim() == 2:  # [vllm-moet] step 25 P2P all-gather of the logits
            from .ops.mhc import _moet_p2p_all_gather

            logits = _moet_p2p_all_gather(logits)
        else:
            logits = lp._gather_logits(logits)
    return logits[..., : lp.org_vocab_size]"""

MODEL_SHARD_NEW = MODEL_SHARD_OLD + """


def _moet_target_mxfp8_lm_head_shard(model, hidden_states: torch.Tensor) -> torch.Tensor | None:
    \"\"\"[vllm-moet] step 50: local TP4 vocab shard of target lm_head MXFP8 GEMV (no AllGather).\"\"\"
    import os
    if (
        os.environ.get("VLLM_MOET_TARGET_LM_HEAD_MXFP8", "0") != "1"
        or hidden_states.dim() != 2
        or hidden_states.shape[0] > 16
        or hidden_states.dtype != torch.bfloat16
        or model.lm_head.tp_size != 4
    ):
        return None
    weight = model.lm_head.weight
    key = id(weight)
    state = _MOET_LM_HEAD_MXFP8_CACHE.get(key)
    if state is False:
        return None
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        lp = model.logits_processor
        if (
            lp.logits_as_input
            or lp.soft_cap is not None
            or lp.scale != 1.0
            or lp.head_dtype not in (None, hidden_states.dtype)
        ):
            return None
        try:
            from vllm.model_executor.kernels.linear.mxfp8.flashinfer import _sm120_gemv_for
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize
        except ImportError:
            _MOET_LM_HEAD_MXFP8_CACHE[key] = False
            return None
        gemv = _sm120_gemv_for(hidden_states.shape[0], torch.bfloat16)
        if gemv is None:
            _MOET_LM_HEAD_MXFP8_CACHE[key] = False
            return None
        w_q, w_sf = mxfp8_e4m3_quantize(weight.data, is_sf_swizzled_layout=True)
        state = _MOET_LM_HEAD_MXFP8_CACHE[key] = (gemv, mxfp8_e4m3_quantize, w_q, w_sf)
    gemv, quantize, w_q, w_sf = state
    rows = hidden_states.shape[0]
    if rows in (6, 7):
        hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, 8 - rows))
    a_q, a_sf = quantize(hidden_states, is_sf_swizzled_layout=True)
    return gemv(a_q, a_sf, w_q, w_sf)[:rows]"""

MODEL_METHOD_OLD = """    def compute_logits_local(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)"""

MODEL_METHOD_NEW = MODEL_METHOD_OLD + """

    def _moet_compute_logits_shard(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        logits = _moet_target_mxfp8_lm_head_shard(self, hidden_states)
        if logits is not None:
            return logits
        return self.compute_logits_local(hidden_states)"""

VL_METHOD_OLD = """    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits_local(hidden_states)"""

VL_METHOD_NEW = VL_METHOD_OLD + """

    def _moet_compute_logits_shard(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model._moet_compute_logits_shard(hidden_states)"""

RUNNER_OLD = """        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model.compute_logits(sample_hidden_states)"""

RUNNER_NEW = """        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            # [vllm-moet] step 50: TP4 vocab-sharded greedy target verify
            import os as _os
            if (
                _os.environ.get("VLLM_MOET_SHARDED_VERIFY", "0") == "1"
                and grammar_output is None
                and input_batch.num_reqs > 0
                and input_batch.num_draft_tokens > 0
                and self.rejection_sampler is not None
                and self.sampler is not None
                and hasattr(self.model, "_moet_compute_logits_shard")
                and not self.sampler.compute_nans
                and not self.sampler.return_sampling_mask
                and self.sampler.trace_replay_state is None
                and getattr(self.rejection_sampler, "watermark_key", None) is None
                and getattr(self.rejection_sampler, "synthetic_conditional_rates", None) is None
                and getattr(self.rejection_sampler, "fly_window_size", 0) == 0
                and not np.any(self.sampler.needs_logits_processing[input_batch.idx_mapping_np])
                and bool(np.all(self.sampler.sampling_states.temperature.np[input_batch.idx_mapping_np] == 0.0))
                and self.sampler.get_logprobs_dims(input_batch.idx_mapping_np, include_token_ids=False) is None
            ):
                import sys as _sys
                _md = _os.environ.get("VLLM_MOET_SHARDED_MARKOV_DIR", "/opt/vllm-moet/dsv41_sm120/sharded_markov")
                if _md not in _sys.path:
                    _sys.path.insert(0, _md)
                import sharded_markov_sm120 as _sm_ver
                _local_logits = self.model._moet_compute_logits_shard(sample_hidden_states)
                _so = _sm_ver.sharded_greedy_verify(
                    _local_logits, input_batch, self.rejection_sampler, self.vocab_size
                )
                if _so is not None:
                    return _so, _so.num_sampled, _so.num_rejected
            logits = self.model.compute_logits(sample_hidden_states)"""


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
    apply_one(DSPARK, [(DSPARK_FN_OLD, DSPARK_FN_NEW, "lm_head_shard"), (DSPARK_SAMP_OLD, DSPARK_SAMP_NEW, "sample_seq")], a.check)
    apply_one(MODEL, [(MODEL_SHARD_OLD, MODEL_SHARD_NEW, "target_shard"), (MODEL_METHOD_OLD, MODEL_METHOD_NEW, "compute_shard")], a.check)
    apply_one(VL_MODEL, [(VL_METHOD_OLD, VL_METHOD_NEW, "vl_compute_shard")], a.check)
    apply_one(RUNNER, [(RUNNER_OLD, RUNNER_NEW, "sharded_verify")], a.check)
    print("step 50 sharded markov + sharded verify:", "OK" if a.check else "patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
