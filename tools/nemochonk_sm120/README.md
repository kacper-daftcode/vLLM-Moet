# `tools/nemochonk_sm120`

SM120 (Blackwell `sm_120a`) CUDA extensions, multi-width PCIe P2P collectives, and anchored patchers for `mistralai/NemoChonk-Flash-422B-A24B-Preview`.

## Contents

- `apply_mistral_fork.py` — overlays Mistral 5 Python/JSON model files onto the pinned vLLM nightly base image.
- `patch_vllm_nemochonk_sm120.py` — idempotent, `--check`-verified patcher wiring all opt-in `VLLM_MOET_*` switches.
- `moe_w4a8/` — native SM120 W4A8 (`mma.sync kind::mxf8f6f4`) routed MoE engine (64-col decode FC1 + `MT_LOOPS` tile-major prefill, fused `clamped_relu2` + MXFP8 quantization, VMM GDDR7 scale compression).
- `gdp/` — native SM120 fused rank-3 Householder FP32 GDP decode, fast BF16 `w_decay_beta` GEMV, FP32 `moe.gate` GEMV (`M<=8`), and exact `cublasGemmEx(BF16, BF16->FP32)` router prefill (`M>8`).
- `p2p_ar_multi.py` — multi-width (`H=5632` and `H=1536`) Wave-2 PDL PCIe P2P all-reduce sharing one raw `cudaMalloc` IPC ring.
- `p2p_ar_wide/` — fused 1-shot P2P AR + 3-stream wide-residual write+read+RMSNorm + single-CTA P2P all-gather for small FP32 local-argmax pairs.
- `ce_ar/` — topology-aware 0-SM asymmetric Copy-Engine All-Reduce (`CE-ALT`) with async `all_reduce_start()` / `all_reduce_finish()`.
- `sparse_mqa/` — experimental SM120 Sparse-MQA prefill prototype (kept disabled by default).

See [`docs/nemochonk-sm120.md`](../../docs/nemochonk-sm120.md) for the full switch table, build command, and benchmark results.
