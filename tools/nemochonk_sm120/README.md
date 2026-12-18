# `tools/nemochonk_sm120`

SM120 (Blackwell `sm_120a`) CUDA extensions, multi-width PCIe P2P collectives (TP=4 and TP=2), and anchored patchers for `mistralai/NemoChonk-Flash-422B-A24B-Preview` and `mistralai/NemoChonk-Nano-95B-A7B-Preview`.

## Contents

- `apply_mistral_fork.py` — overlays Mistral 5 Python/JSON model files onto the pinned vLLM nightly base image.
- `patch_vllm_nemochonk_sm120.py` — idempotent, `--check`-verified patcher wiring all opt-in `VLLM_MOET_*` switches (incl. `indexer.wk_weights_proj` GEMV, FP32 P2P All-Gather, and zero-VRAM MTP placeholders).
- `moe_w4a8/` — native SM120 W4A8 (`mma.sync kind::mxf8f6f4`) routed MoE engine (64-col decode FC1 + `MT_LOOPS` tile-major prefill, fused `clamped_relu2` + MXFP8 quantization, VMM GDDR7 scale compression).
- `gdp/` — native SM120 fused rank-3 Householder FP32 GDP decode, fast BF16 `w_decay_beta`/`wk_weights_proj` GEMV, BF16/FP32 `moe.gate` GEMV (`M<=8`), and exact `cublasGemmEx(BF16, BF16->FP32)` router prefill (`M>8`).
- `p2p_ar_multi.py` — multi-width (`H=5632/1536` Flash and `H=3072/768` Nano) Wave-2 PDL PCIe P2P all-reduce for both TP=4 and TP=2.
- `p2p_ar_wide/` — fused 1-shot P2P AR + 3-stream wide-residual write+read+RMSNorm (+ optional in-register MXFP8 dynamic quant & swizzled UE8M0 scales) with hardware PDL for TP=4 and TP=2, plus single-CTA P2P all-gather for small FP32 local-argmax pairs and BF16/FP32 verify logits.
- `ce_ar/` — topology-aware 0-SM asymmetric Copy-Engine All-Reduce (`CE-ALT`) with async `all_reduce_start()` / `all_reduce_finish()`.
- `sparse_mqa/` — experimental SM120 Sparse-MQA prefill prototype (kept disabled by default).
- `nano_1gpu/` — the Nano stack for 32 GiB cards (`Dockerfile.sm120-nemochonk-1gpu`): EXL3 trunk with `cubit` SASS `K=7` cubins, token embeddings in host RAM, 4-bit `trellis-kv` for sparse-MQA, and the MoET Hybrid GPU + AVX-512 CPU routed experts of the 1× RTX 5090 configuration, wired by `patch_nano_1gpu.py`.
- `bench_nemochonk_nano.py` — unified C=1/C=4/C=8/C=16, cold-prefill, GSM8K, NIAH, tool-calling, and Pixtral vision benchmark harness.

See [`docs/nemochonk-sm120.md`](../../docs/nemochonk-sm120.md) for the full switch table, build command, and benchmark results of the Flash stack, and [`docs/nemochonk-nano-sm120.md`](../../docs/nemochonk-nano-sm120.md) for the Nano on 1×, 2× and 4× RTX 5090.
