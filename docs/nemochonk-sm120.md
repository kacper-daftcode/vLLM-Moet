# Mistral 5 Flash / NemoChonk-Flash-422B-A24B-Preview on SM120 (4× RTX PRO 6000)

Reference guide for running `mistralai/NemoChonk-Flash-422B-A24B-Preview` on four `sm_120` (RTX PRO 6000 Blackwell, 96 GiB GDDR7) GPUs with TP=4, 1M context (`1,048,576` tokens, `1.70×` concurrency in GPU VRAM), and autoregressive MTP speculative decoding. This is the BF16 stack (`nemochonk-r8`): it serves the checkpoint's weights unchanged and is the base image and the quality reference of the EXL3-trunk stack for 1×, 2× and 4× RTX PRO 6000 that the recipes serve ([`nemochonk-flash-pro6000-sm120.md`](nemochonk-flash-pro6000-sm120.md)).

## Build & Run

```bash
# Build the self-contained SM120 image (AOT-compiled CUDA extensions + anchored patchers)
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk -t vllm-moet-sm120:nemochonk-r8 .

# Launch maxed-out SM120 stack (all VLLM_MOET_* engines + lossless nvfp4 draft lm_head enabled)
SERVED=1 MODEL_DIR=/path/to/NemoChonk-Flash-422B-A24B-Preview docker/sm120/run-nemochonk.sh

# Optional peak high-acceptance C=1 mode (MTP k=4, ZPLANE_MAX_M=8; up to 306.5 tok/s C=1)
SERVED=1 SPEC_TOKENS=4 EXTRA_DOCKER_ARGS="-e VLLM_MOET_ZPLANE_MAX_M=8" \
  MODEL_DIR=/path/to/NemoChonk-Flash-422B-A24B-Preview docker/sm120/run-nemochonk.sh

# Launch stock SM120 baseline (only native SM120 MXFP4 MoE enablement; all optional engines OFF)
SERVED=0 MODEL_DIR=/path/to/NemoChonk-Flash-422B-A24B-Preview docker/sm120/run-nemochonk.sh
```

Note on checkpoint loading: `LOAD_FORMAT=mistral` (default) loads all 77,432 tensors cleanly in ~22–24 s on 96 GiB cards, avoiding the ~52 GiB temporary multi-shard buffering spike from `runai_streamer` distributed mode.

## Opt-In Switch Matrix (`SERVED=1`)

All optimizations are opt-in and default to OFF (`0`) unless `SERVED=1` is set on the launcher.

| Switch | Served (`SERVED=1`) | Component | Mechanism |
|---|---|---|---|
| `Sm120Mxfp4W4A8Experts` | always (SM120) | `tools/nemochonk_sm120/moe_w4a8/` | Native `mma.sync kind::mxf8f6f4` W4A8 MXFP4×MXFP8 routed experts (64-col decode FC1 + `MT_LOOPS` prefill, fused `clamped_relu2(16.0)` + MXFP8 quant in registers) |
| `VLLM_MOET_VMM_COMPRESS` | `1` | `tools/dsv41_sm120/moe_l2/` | Hardware GDDR7 lossless compression (`CU_MEM_ALLOCATION_COMP_GENERIC=1`) on all 74 UE8M0 expert scale tensors |
| `VLLM_MOET_GDP_SM120` | `1` | `tools/nemochonk_sm120/gdp/` | Fused rank-3 Householder FP32 GDP recurrence (`3.8×` vs FLA, removes 418 `direct_copy`/step) + fast BF16 `w_decay_beta` GEMV (`5.3×` vs `cutlass_80_wmma`) |
| `VLLM_MOET_GATE_SM120` | `1` | `tools/nemochonk_sm120/gdp/` | Fast FP32 `moe.gate` GEMV for decode (`M<=8`, `1.5×`) + exact `cublasGemmEx(BF16, BF16->FP32)` for prefill (`M>8`, `6.0×` vs SIMT SGEMM) |
| `VLLM_MOET_P2P_AR` | `1` | `tools/nemochonk_sm120/p2p_ar_multi.py` | Multi-width Wave-2 PDL PCIe P2P all-reduce for both `H=5632` (trunk) and `H=1536` (latent MoE), 64/64 sizes bit-exact vs NCCL |
| `VLLM_MOET_P2P_AR_WIDE` | `1` | `tools/nemochonk_sm120/p2p_ar_wide/` | Fused 1-shot P2P AR + 3-stream wide-residual write+read+RMSNorm (`2.21×` vs separate P2P AR + Triton, bit-exact at `M=1,4`) + single-CTA `4.6 us` P2P all-gather for MTP local argmax |
| `VLLM_MOET_SPARSE_MQA_DRAFT_META` | `1` | `patch_vllm_nemochonk_sm120.py` | In-place `SparseMQAMetadataBuilder.update_draft_decode_metadata` enabling unbroken single-graph MTP drafting |
| `use_local_argmax_reduction` | `true` | `MistralLarge5MTP.get_top_tokens` | Vocab-parallel rank-local argmax + 8-byte P2P all-gather on all draft steps, eliminating 262K-vocab draft logits AllGathers |
| `DRAFT_LMHEAD_QUANT` | `nvfp4` | `eagle/config.py` + `mtp.py` | Weight-only NVFP4 copy of `lm_head` (`124.9 us` vs `337.9 us` ZPlane BF16, `2.70×`) used strictly for speculative draft proposals; target verifies with exact BF16 Zero-Plane `lm_head` (100% lossless target distribution) |
| `VLLM_MOET_ROUTED_MOE_OVERLAP` | `1` | `routed_moe_overlap.py` | Shortcut MoE side-stream overlap (`side_all_reduce_max_tokens=0`); defers prefill (`M>=256`) to `late_fork(stage=1, side_prologue=True)` behind mixer 0-SM `CE-ALT` |
| `VLLM_MOET_CE_AR` | `1` | `tools/nemochonk_sm120/ce_ar/` | Topology-aware 0-SM asymmetric Copy-Engine All-Reduce (`CE-ALT`, `P=12`, high-priority `ce_s`/`red_s`, `1.16×–1.21×` standalone vs NCCL) + async `start()/finish()` overlap with `shared_experts` and `routed_epilogue` |
| `VLLM_MOET_ZPLANE_LMHEAD` | `1` | `tools/sm120_zplane/` | Zero-Plane 12+4 bit-exact hardware-compressed BF16 on target `lm_head` (`z128B=98.0%`, `385->316 us`) |
| `VLLM_MOET_ZPLANE_BF16` | `1` | `tools/sm120_zplane/` | Zero-Plane 12+4 BF16 on `wqkv_gate,routed_expert_up_proj,routed_expert_down_proj,o_proj` (`z128B=97.5%–98.1%`, `MAX_M=4`); Muon FFN weights auto-skipped |
| `sasskit` / `physopt` SASS patch | baked (`r8`) | 5 SM120 `.so` binaries | Gate 0+1 verified (`0` rollbacks, `0` bit diffs) post-compile SASS rewrites (`473` sites): `L2::evict_first` on streaming `moe_w4a8_fused_decode_kernel` (prefill `pf_fc1`/`pf_fc2` kept L2-reusing), `.reuse+Y=1`, and `LOP3->SGXT.U32` Port-B offload (`260` sites in `libzplane_bf16_sm120.so`) |

## Measured Benchmarks (4× RTX PRO 6000 Blackwell, TP=4, 1M ctx)

Measured on a 4-GPU PCIe Gen5 node with asymmetric link topology (`1× x8 + 3× x16`); symmetric `4× x16` nodes achieve higher prefill throughput.

| Metric | Stock SM120 (`SERVED=0`, 400 W) | Maxed `r6` BF16 draft (425 W) | Maxed `r8` `nvfp4` draft + `sasskit` (`k=3`, 425 W) | Peak C=1 `r8` (`k=4`, `MAX_M=8`, 425 W) | Gain vs Stock |
|---|---:|---:|---:|---:|---:|
| C=1 decode step rate | `64.1 steps/s` (`15.60 ms`) | `92.1 steps/s` (`10.86 ms`) | **`95.4 steps/s` (`10.48 ms`)** | `87.0 steps/s` (`11.49 ms`) | **`+48.8%`** |
| C=1 `math_step` | `208.8 tok/s` | `273.1 tok/s` | `291.3 tok/s` | **`306.5 tok/s`** | **`+46.8%`** |
| C=1 `prime_check` / `code_fib` | `182.8 / 159.2 tok/s` | `254.2 / 222.0 tok/s` | **`279.5 / 250.9 tok/s`** | `269.9 / 221.7 tok/s` | **`+52.9% / +57.6%`** |
| C=1 Fraser code greedy (best) | `150.9 tok/s` | `231.2 tok/s` | **`239.3 tok/s`** | `221.8 tok/s` | **`+58.6%`** |
| C=1 Fraser sampled (`t=1.0, min_p=0.005`) | `122.9 / 136.0 tok/s` | `182.4 / 194.9 tok/s` | `192.0 / 198.4 tok/s` | **`195.1 / 200.8 tok/s`** | **`+58.7%`** |
| C=4 concurrent aggregate | `388.7 tok/s` | `496.2 tok/s` | **`480.9 tok/s`** | `450.7 tok/s` | **`+23.7%–27.7%`** |
| C=8 concurrent aggregate (per-req) | `539.6 tok/s` (`90.3`) | `652.5 tok/s` (`114.1`) | **`655.8 tok/s` (`118.2`)** | `652.3 tok/s` (`116.5`) | **`+21.5%`** |
| Cold prefill 4.7K–5.7K tok | `4,006 tok/s` | `6,098 tok/s` | **`6,375 tok/s`** | `6,360 tok/s` | **`+59.1%`** |
| Cold prefill 38K–45K tok | `6,542 tok/s` | `8,514 tok/s` | **`8,580 tok/s`** | `8,563 tok/s` | **`+31.2%`** |
| Cold prefill 153K–182K tok | `6,321 tok/s` | **`7,620 tok/s`** | `7,254 tok/s` | `7,237 tok/s` | **`+20.6%`** |

## Quality & Binary Verification

- **Logprob parity (`SERVED=0` vs `SERVED=1`):** `15/15` exact token prefix match on `code_fib`, `math_step`, and `simple_math` (`max_abs_lp_diff = 0.034–0.055`).
- **GSM8K (`openai/gsm8k` test split, N=100, C=8):** **`99 / 100` (`99.0%`)** on both `r6` (BF16 draft) and `r8` (`nvfp4` draft + `sasskit` 5-binary patch, identical single miss `idx=12`, confirming mathematically lossless target verification).
- **Needle-in-a-Haystack (long context):** **3/3 PASS** at `31,334` tokens (`5.02 s`), `97,770` tokens (`14.37 s`), and `250,247` tokens (`37.34 s`).
- **Tool Calling & Vision:** Structured `mistral` tool calling PASS (`0.69 s`); Pixtral multimodal image understanding PASS (`0.40 s`).
- **Cubit + `sasskit` + `physopt` SM120 Binary Audit:** `47/47` kernel sections, `25,544 / 25,544` complete 128-bit Blackwell SM120 instructions PASS `cubit roundtrip-strict`; `5/5` patched `.so` binaries `verified=True`, `0` rollbacks, `0` bit diffs across GPU 4/5/6 cold-L2 certification; `0` NVRM Xids.

## Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on RTX 5090

The same stack at the Nano's widths (`H=3072`, `H_latent=768`) serves **NemoChonk-Nano-95B-A7B-Preview** on two RTX 5090s or one from the `nemochonk-nano-r5` image, which adds an EXL3 trunk, a 4-bit `trellis-kv` cache and a CPU tier for the routed experts so that the model fits 32 GiB cards. Its switches, launcher profiles and measurements are in [`nemochonk-nano-sm120.md`](nemochonk-nano-sm120.md).
