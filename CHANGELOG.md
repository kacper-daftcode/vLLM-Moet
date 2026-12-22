# Changelog

Released images and what changed between them. Image tags are `vllm-moet-sm120:<line>-<base>-rNN`; the
commit an image was built from stands in its entry's heading where it is on record — as a commit, or as
the release tag that points at it.

## NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 1×, 2× & 4× RTX 5090

### 2026-12-21 — `nemochonk-nano-r6` (Waves 1–5 SM120 campaign: 135 `cubit` SASS cubins, `ol1_k6`, `fe2r48`, `draft_lm_head_k3`, Nano latent-proj HMMA, Indexer Mega V3, Zen 5 512-bit tier)
- Ported and specialized the full Flash `r9 → r13` SM120 optimization stack for NemoChonk-Nano (`H=3072`, `H_latent=768`, `N=4096`) inside `Dockerfile.sm120-nemochonk-1gpu` (all EXL3/Fast-Ops opt-in via `VLLM_MOET_NANO_*`):
  - **Core shared SM120 upgrades:** `moe_w4a8` V5.4 (`H=768` 170-SM occupancy dispatch, immutable `M <= 64` decode workspace, prequant PDL safety), `gdp` V2, `p2p_ar` V5 (`H=3072/768`), and `p2p_ar_wide` V5 + 1-launch per-row TP=2 fused P2P AR (`64/64` bit-exact vs NCCL).
  - **135 `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` SM120 direct SASS cubins** (`tools/nemochonk_sm120/nano_1gpu/sass/`): `.regcount 48` `fe2r48` (`K=768 sk6` 144 CTAs, `K=1536`, `K=2048`, `K=3072 sk8` + fused `clamped_relu2`, `K=4096 sk8`), `fe2` (`K=3072 sk4/sk2` `k7`, `K=3072 sk6` `k6`, `K=3072 sk1` `k3/k4`), TRUE 1-launch `ol1_k6_m8_k3072` (`0` `stage_in`, `0` `epilogue`, `cos=1.000000`), and full `k7_splitk` (`K=768..12288`) with zero legacy `q4_exl3` decode fallbacks; plus lossless real-Hessian 3-bpw `draft_lm_head_k3` (`102.7 µs` TP=2, `−100 MiB` VRAM).
  - **Nano SM120 Fast-Ops (`VLLM_MOET_NANO_FAST_OPS=1`):** new zero-SMEM 256-bit Direct-HMMA `sm120_nano_latent_proj.cu` (fused `down_proj -> MXFP8`, `down_proj_bf16`, `up_proj_bf16`, 192-thread `wide_residual_h3072`), generalized `sm120_indexer_mega_v3` (`n_heads=4`, skips unused `get_paged_mqa_logits_metadata`), `moe_gate_topk_fused` (`K=3072`), `gdp_pre_v2` (`192t`), `gdp_decode_post_fused`, `small_n_splitk`, `sm120_norms_v2` (`H=3072/768`), `sparse_mqa_fp8` V3, `trellis_kv_smqa` V2, `sm120_sampling_fast_v2`, and split-4 UVA `tok_embeddings`.
  - **Zen 5 512-bit Hybrid tier (`nano_tier.cpp` V3 + `nano_hybrid_cuda.cu` V2):** dual-block 512-bit MXFP4 decode, 4-row/2-row tiled FC1/FC2 (`66.9 µs` roundtrip on 30 threads, `gpu_wait_us = 10–25 µs`), single-wave `uint4` publish/wait_inject, SMEM-tiled repack, and tuned promotion (`PROMOTE_WINDOW=6, PROMOTE_CAP=2`, `SLOTS=240`, `hit = 93.3%`).
- Results ([`docs/benchmarks/nemochonk-nano-95b-r6-2026-12-21.md`](docs/benchmarks/nemochonk-nano-95b-r6-2026-12-21.md), `0` Xids):
  - **2×5090 Turbo (`fp8`, `k=2`):** **`698.2` (`400 W`, `+41.7%`) / `747.9 tok/s` (`600 W`, `+38.3%`, `299.4 st/s`)** C=1, **`1,189.9` / `1,253.2 tok/s`** C=8, **`17.5K` PF**, **GSM8K `98/100`**, **3/3 NIAH to `252K`**, **`KL = 0.00679` (`97.22%`)**, Tools + Vision PASS; **`vram512k` (`546K` KV):** **`542.2` (`400 W`) / `585.5 tok/s` (`600 W`, `+24.5%`)**, **`1,194.7`** C=8, `KL = 0.00808`, `268K` NIAH PASS.
  - **1×5090 Hybrid (`k=2`):** **`speed` (`SLOTS=240`):** **`348.5` (`best 374.3`, `400 W`) / `366.9 tok/s` (`600 W`, `+10.5%`, `278` sampled)**, **`KL = 0.00670` (`97.53%`)**, Tools + Vision PASS; **`vram512k` (`SLOTS=220`, `531K` KV):** **`305.5` (`400 W`) / `336.3 tok/s` (`600 W`, `+9.5%`)**, `268K` NIAH PASS.
  - **4×5090 BF16 (`400 W`, `k=2`):** **`590.2 tok/s` (`+11.2%`, `246.5 st/s`, `1.11M` KV)** with `VLLM_MOET_NANO_FAST_OPS=0`.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6` (index `sha256:48b47fb1a448202b0b8e3337536767639c9a836fc9802aa452830d6b7147a98f`, `9.6 GB`) and added `draft_lm_head_k3.safetensors` (`289 MiB`) to `thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6`.

### 2026-12-18 — `nemochonk-nano-r5` (unified 1×/2×/4× RTX 5090 image: MoET Hybrid + EXL3 7/6-bpw + `cubit` SASS `K=7` + 4-bit `trellis-kv`)
- Layered `Dockerfile.sm120-nemochonk-1gpu` cleanly on `nemochonk-nano-r4` (`+300 MB`, all new paths opt-in via `VLLM_MOET_NANO_*` env vars so 4× and 2× BF16 presets remain drop-in identical to `r4` within `0.0–0.3%` `steps/s`, verified by `test_moe_w4a8_sm120.py` 7/7 PASS bit-exact decode==prefill and `bench_nemochonk_nano.py` on both 4× and 2× BF16 presets):
  - Raised `kDecF2RowScales` and `kPfRowScales` `64 → 128` in `nemochonk_moe_w4a8_sm120.cu` for native `TP=1` (`N=4096`) while preserving `res=3` decode / `res=2` prefill occupancy.
  - Added `tools/nemochonk_sm120/nano_1gpu/`: MoET Hybrid AVX-512 VNNI (`vpdpwssd`, `WAVES=8`) MXFP4 CPU tier + `shortcut_moe` async overlap (`gpu_wait_us = 5–24 µs`), Rule-R2 static DMA promotions (`SLOTS=232/246`), zero-VRAM `uint4` Host-RAM UVA `tok_embeddings` (`−1.50 GiB`), EXL3 `7/6-bpw` trunk + pure-BF16 Pixtral Vision/OCR path + 8 `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` SM120 direct SASS `L2::evict_first` `K=7` cubins (`regcount=64`, 4 CTA/SM, `k1536/k2048/k3072/k4096`, `1.38×–1.55×` cold-L2), and 4-bit L=12 `trellis-kv` (`264 B/tok`, bitwise-exact 36 KB SMEM Viterbi, zero-barrier warp-reg FWHT Split-K `41.3 µs/layer`, 2-stage dedup `uint64` Cold-RAM UVA burst-gather `55.6 / 103.6 µs/layer`), plus `indexer.py` workspace reclaim (`−1.0–1.93 GiB`).
  - Added launchers `docker/sm120/run-nemochonk-nano-1gpu.sh`, `docker/sm120/run-nemochonk-nano-2gpu-turbo.sh`, `build_nano_store.py`, and recipe `recipes/nemochonk-nano-1x5090.md` (with HuggingFace sidecar `thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6`, `4.39 GiB`).
- Results ([`docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md`](docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md), `0` Xids): **1×5090** `304.7` (`400 W`) / **`331.9 tok/s`** (`600 W`, `SLOTS=246`) C=1, `294.9 tok/s` 14-thread Ryzen 9950X sim, **`530K` VRAM** (4/4 NIAH to `490K`) & **`1.09M` Cold-RAM UVA** (**`1M` NIAH PASS**), **GSM8K `99/100`**, `KL = 0.00706 / 0.00837`, Pixtral Vision + Tools PASS; **2×5090 Turbo** **`492.9` (`400 W`) / `540.6 tok/s` (`600 W`)** C=1, **`1,056.6`** C=8, `14.7K` PF, `406K` FP8 / `709K` VRAM / `1.38M` UVA + Pixtral Vision.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5` (index `sha256:64624ac964c9327359fdd1829958d769460c920188c0d3784be88d5b43d8847f`, `9.56 GiB` compressed).

### 2026-12-18 — `nemochonk-nano-r4` (multi-width `H=3072/768` TP=4 & TP=2 PDL P2P stack + 100% BF16 trunk + zero-VRAM MTP)
- Extended `Dockerfile.sm120-nemochonk` and `tools/nemochonk_sm120/` to serve `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.94 GiB`) natively on **4× RTX 5090 (TP=4, 1M ctx / `1.09M` GPU KV + Pixtral vision)** and **2× RTX 5090 (TP=2, full MTP in 64 GB VRAM)** via `docker/sm120/run-nemochonk-nano.sh`.
- Added `H=3072/768` to `p2p_ar_multi.py`, native single-peer full-duplex TP=2 PDL P2P AR + Fused 3-Stream Wide-Residual (+ optional in-register MXFP8 quant & swizzled UE8M0 scales + hardware `launch_pdl`) + TP=2/TP=4 FP32 target-verify P2P All-Gather, `bf16_gate_gemv_f32out` (`2×` less HBM on `moe.gate`), `indexer.wk_weights_proj` SM120 GEMV (`27.5 → 2.3 µs`), and zero-VRAM MTP placeholders (`−1.50 GiB` startup spike, unlocking MTP on 2× 32 GB).
- Results (400 W cap, 100% BF16 trunk, `0` Xids; [`docs/benchmarks/nemochonk-nano-5090-2026-12-18.md`](docs/benchmarks/nemochonk-nano-5090-2026-12-18.md)): **4×5090** `207.7–226.6 steps/s` (`+103%–122%` vs stock), **`415–531 tok/s`** C=1 (`375` sampled), **`1,146`** C=8, **`1,392`** C=16 (`1,528` GSM8K), `19.3–19.8K` cold PF, GSM8K `98–99/100`, 3/3 NIAH to `262K`, Tools + Vision PASS; **2×5090** `135.5–153.8 steps/s` (`+66%–88%`), **`341–393 tok/s`** C=1, `534` C=4, `13.4K` PF, **GSM8K `99/100` (`843 tok/s`)**, 2/2 NIAH PASS.

## NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 1×, 2× & 4× RTX PRO 6000 / 2× & 4× RTX 5090

### 2026-12-21 — `nemochonk-flash-r15` (2× RTX 5090 TP=2 MoET Hybrid: Dynamic-Aware DP `SLOTS 64–128`, `GlobEMA` cache, single-barrier `151 GB/s` Zen 5 CPU tier v5, parallel NT-store gather, TP=2 `170-SM` kernels & `1.83 GiB/card` lossless VRAM recovery)
- Extended `tools/nemochonk_sm120/flash_pro6000/`, `moe_w4a8/`, and `Dockerfile.sm120-nemochonk-flash-pro6000` to serve the full multimodal `NemoChonk-Flash-422B-A24B-Preview` (Pixtral Vision, MTP `k=2`, 100% native lossless MXFP4 experts) on **2× RTX 5090 (64 GiB total VRAM, TP=2 MoET Hybrid, `>= 256 GiB` RAM)** via `docker/sm120/run-nemochonk-flash-2x5090.sh` (all 170-SM TP=2 changes guarded; 188-SM PRO 6000 and TP=4 paths untouched):
  - **Dynamic-Aware DP Placement + `GlobEMA` (`placement_flash_pro6000.json`, `flash_hybrid_moe.py`):** added strictly monotonic Dynamic-Aware DP allocations for `SLOTS ∈ {64..128}` (`w_mtp=2.0`, `R36 = 184..208`) from `2.11M` multi-domain decode + `2.36M` prefill routing pairs (`+10.2 pp` LODO `hot_order`), added global-budgeted frequency-decayed EMA promotions (`VLLM_MOET_FLASH_PROMOTE_POLICY=ema`, `K_global=24`, `~6×` less H2D churn, `−1.4 GiB` pinned RAM), and fixed the `MTP_SLOTS` floor redistribution bug (`sum(R) == budget_before`).
  - **Zen 5 CPU Tier v5 (`flash_tier.cpp`) + Parallel NT-Store Gather (`flash_hybrid_cuda.cu`):** single-barrier static `[r0, r1)` direct-to-staging FC2 (eliminates `bar2` and `G.out_f32`), CCD-aware Bresenham pair-aligned FC1 on `W=30 (7+7+8+8)`, fused 512-bit ZMM dual-row reduction (`+8.3%` geomean on `M=1..4`, **`151.2 GB/s`** peak cold-L3, **`+45.4%`** on `M=8`, `0` bit diffs across `1,256` runs), plus persistent 8-thread AVX-512 `_mm512_stream_si512` `gather_all_layers_to_bounce` (`3.20×` single-rank / `2.11×` TP=2 concurrent, 100% L3 preserved).
  - **170-SM TP=2 Kernel Suite + `P2P_AR v5` + Lossless VRAM Recovery:** guarded `moe_w4a8` V5.5 (`N=3584` `64c_S6/128c_S6 c=2 ks=0`, `6/6` `sasskit` rules), `trellis_kv_smqa` (`num_heads=16` VRAM `-39.6%` at M=1 & UVA burst-gather CTA cap `-21%..-34.5%`, `1/1` `sasskit` rule), `exl3_flash_linear` (`wqkv_gate`/`dense w1` `fe2_sk1_wk8_r3`, Target `lm_head` `fe2_wk8_r3`), `draft_lmhead` K=4/K=3 TP=2 cubins, rebuilt 1-launch TP=2 `p2p_ar_wide v5`, and `~1.83 GiB/card` lossless VRAM recovery (`VLLM_MOET_FLASH_FREE_FP32_GATE=1` `-407 MiB`, `ZPLANE_MUON=0` `-524 MiB`, shared K=6 `lm_head` `-356 MiB`, `SCRATCH=8` `-134 MiB`, `COMPACT_WS=1` `-129 MiB`, lazy EXL3 dense WS `-80 MiB`).
- Results ([`docs/benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md`](docs/benchmarks/nemochonk-flash-422b-2x5090-2026-12-21.md), `0` Xids — surpassing `1× RTX PRO 6000` 96 GiB across every workload with 33% less VRAM): **`vram256k`** (`SLOTS=94`, `296K` VRAM KV) **`110.8` (`400 W`) / `116.8` (`best 120.4`, `600 W OC`)** `math_step`, `69–79` code/prime/Fraser, **`80.4–83.4`** C=4 / **`106.8`** C=8, `778/953/999` PF, **GSM8K `99/100`** (`85.1 tok/s`, identical miss `[12]`), **`KL = 0.00510`**, 3/3 NIAH (`32.8K/131K/246K`), Vision+OCR+Tools PASS; **`fp8`** (`272K` KV) `108.5 (115.1)`, `KL = 0.00424`, `32.8K` NIAH PASS; **`vram512k`** (`579K` VRAM KV) `96.4 / 105.3 (113.6)`, `KL = 0.00551`, `262.4K` NIAH PASS; **`1m`** (`1.21M` UVA KV) `100.3 / 100.5 (111.9)`, `KL = 0.00473` (`code 100%`), `32.8K` NIAH PASS.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r15` (index `sha256:a0cdaf5d4f92dac9b7022a3e7e6882a972d7d7a02cd54f9bf713221aa0ee5c49`, `9.6 GB` compressed): the benchmarked image carrying the `sasskit` Gate 0+1+3 patched binaries and Zen 5 `libflash_tier.so`.

### 2026-12-21 — `nemochonk-flash-r14` (4× RTX 5090 TP=4 MoET Hybrid: 4× sharded zero-sync H2D, Dual-Stream Hybrid Overlap, 170-SM wave-cliff fixes, zero-spill `vpdpbusd` Zen 5 CPU tier)
- Extended `tools/nemochonk_sm120/flash_pro6000/` and `Dockerfile.sm120-nemochonk-flash-pro6000` to serve the full multimodal `NemoChonk-Flash-422B-A24B-Preview` (Pixtral Vision, MTP `k=3`, 100% native lossless MXFP4 experts) on **4× RTX 5090 (32 GB, TP=4 MoET Hybrid, `>= 256 GiB` RAM)** via `docker/sm120/run-nemochonk-flash-4x5090.sh` (all 170-SM fixes guarded by `sms <= 176`; 188-SM PRO 6000 paths untouched):
  - **TP=4 Hybrid + 4× sharded zero-sync H2D (`flash_hybrid_moe.py`, `flash_hybrid_cuda.cu`):** compact `2.79 MiB/expert` sharded H2D+repack (`3.3×–5.05×` faster, `15/15` bit-exact across TP=1/2/4, `−402 MiB/card` VRAM at `SCRATCH=16`, `−1.07 GiB` pinned RAM), 2-bank async promotion bounce buffers (0 `cudaStreamSynchronize` stalls in `after_step()`), chunked CPU-tier short-prompt prefill (`M <= 96`, `3.8×` faster TTFT), zero-VRAM MTP `layer36` slot boosting (`MTP_SLOTS=400`), and smart page-cache eviction of dead checkpoint safetensors (`99.2%` store RAM residency).
  - **Dual-Stream Hybrid Overlap (`VLLM_MOET_FLASH_HYBRID_OVERLAP=1`) + Hybrid Fused Gate+TopK:** overlaps resident `moe_w4a8` on `moe_side_stream` with `Mixer + shared_experts` on high-priority `main_stream` and CPU misses (`+25.2%` live A/B on `math_step`, `+14.3%` `fraser_greedy`) + unlocks W20b 1-call `moe_gate_topk_fused_sm120` on all 37 hybrid layers.
  - **Zero-spill 8-bit `vpdpbusd` Zen 5 CPU tier (`flash_tier.cpp`):** fused Horner accumulation (`0` ZMM spills on `g++ 13.3` & `15.2`), 3-strip L1D-blocked `fc2` (`-78.2%` L1D misses, `-86.8%` branch misses), `0` bit diffs across all `2^32` FP32 tests & 504 E2E runs (`M=3/4, E=1`: `-38%..-42%`, `102–106 µs` cold-L3).
  - **170-SM wave-cliff fixes:** `moe_w4a8` `64c_S6 c=1/2` (`9/9` bit-exact, `6/6` `sasskit` Gate 0+1+3 rules), `trellis_kv_smqa` `sms * 3` split-K (`-28.9%` at M=16), `draft_lmhead` `K=4 wk8` (`-25%..-32%`), and `exl3_flash_linear` (`K=1536 M=16 -18%`, `K=640 -12%`, `lm_head K=6 fe2_wk4_r3 -10.2%`).
- Results ([`docs/benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md`](docs/benchmarks/nemochonk-flash-422b-4x5090-2026-12-21.md), `0` Xids): **`fp8`** (`271K` KV) `180.3` (`211.6`, peak `247.8` @ `SLOTS=212`) @ `400 W` / **`196.3 tok/s`** @ `600 W OC`, `195.7` C=8, `1,017–1,057` PF, **GSM8K `99/100`**, **`KL = 0.00383`** (`97.32%`), 3/3 NIAH (`32.8K/131K/246K`), Vision+OCR+Tools PASS; **`vram512k`** (`586K` VRAM KV) `148.9 / 176.8 tok/s`, `KL = 0.00498`, `262K` NIAH PASS; **`1m`** (`1.22M` UVA KV) `158.1 / 172.1 tok/s`, `KL = 0.00442`, `32.8K` NIAH PASS.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r14` (index `sha256:61a3b5a978004dd69088dd62ec56c999870c02dbd101bc471d6a99ebb6eac707`, `9.6 GB` compressed): the benchmarked image carrying the `sasskit` Gate 0+1+3 patched binaries.

### 2026-12-21 — `nemochonk-flash-r13` (EXL3 `7/6-bpw` trunk + 277 `cubit` SASS cubins + `sasskit` 5-SO patch + TP=1/TP=2 MoET Hybrid)
- Layered `Dockerfile.sm120-nemochonk-flash-pro6000` on `nemochonk-r8`, every new path behind a `VLLM_MOET_FLASH_*` switch (`tools/nemochonk_sm120/flash_pro6000/`): an EXL3 `7/6-bpw` dense trunk (`12.83 GiB` pack `thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6`, nine Muon-trained FFN matrices kept BF16) next to the checkpoint's native MXFP4 routed experts; 277 `cubit`-verified SM120 direct SASS cubins (EXL3 dense `K=7`/`K=6`, Split-K, fused-epilogue MLP, 1-launch `lm_head`); an EXL3 `K=4` draft `lm_head` for the MTP drafter; `moe_w4a8` V5, `p2p_ar_wide` and `p2p_ar` V5, fused GDP, indexer, sampling and norm kernels; host-RAM UVA `tok_embeddings`; 4-bit L=12 `trellis-kv` for Sparse-MQA; and a TP=1/TP=2 MoET Hybrid GPU + AVX-512 VNNI CPU tier over a `206.39 GiB` expert store.
- Added launchers `docker/sm120/run-nemochonk-flash-{4gpu-turbo,2gpu-turbo,1gpu}.sh`. `recipes/nemochonk-flash-4xpro6000.md` now serves this stack, `recipes/nemochonk-flash-2xpro6000.md` is new, and `recipes/nemochonk-flash-1xpro6000.md` is a runbook outside the catalog.
- Results (`400 W` cap, GDDR7 `+5000` clock offset, `0` Xids; [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md)): **4× Turbo** **`153.4 steps/s`** (`95.4` on `nemochonk-r8`), **`324–447 tok/s`** C=1, **`687`** C=4, **`770`** C=8, `8.45K tok/s` cold prefill @ 47K, 1M ctx with `3.61M` FP8 GPU KV tokens, `KL = 0.0032–0.0039` vs BF16; **2× Hybrid-Turbo** `145–175 tok/s` C=1 (best `237`), `234` C=4, `99.5%` of expert calls on the GPUs, 1M ctx in Cold-RAM UVA; **1× Hybrid** `50–86 tok/s` C=1, `574K` tokens of `trellis-kv` in VRAM.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13` (index `sha256:38cce59895a875ec9fa5715efb2f97719a286ae89d7b63551ed44ebcce31cbf1`, `9.60 GiB` compressed, 22 layers on `nemochonk-r8`): the benchmarked image, with the five `sasskit`-rewritten `.so` binaries baked in.

### 2026-12-18 — `nemochonk-r8` (full native `sm_120` stack + lossless `nvfp4` draft `lm_head` + `sasskit` 5-SO patch)
- Ported `mistralai/NemoChonk-Flash-422B-A24B-Preview` (40 GDP + 12 DSA + 36 MXFP4 latent MoE + 4 Dense + 3-stream Wide Residual + Pixtral vision + MTP, 100% BF16 trunk) to 4× RTX PRO 6000 (`sm_120`, TP=4, 1M context with `1.79M` GPU KV tokens = `1.70×` full 1M context in VRAM).
- Shipped five native SM120 CUDA extensions + anchored patchers (`tools/nemochonk_sm120/`, `Dockerfile.sm120-nemochonk`, `docker/sm120/run-nemochonk.sh`): W4A8 MXFP4×MXFP8 routed MoE V2 (`mma.sync kind::mxf8f6f4`, fused `clamped_relu2`+MXFP8 quant, VMM scale compression), fused rank-3 Householder FP32 GDP decode (`3.8×`) + `w_decay_beta` (`11.5×`) & `moe.gate` (`6.0×` prefill `cublasGemmEx`), multi-width (`H=5632/1536`) Wave-2 PDL P2P AR + fused P2P AR+Wide-Residual (`2.21×`, bit-exact `M=1,4`) + single-CTA `4.6 µs` P2P local-argmax All-Gather, 0-SM asymmetric Copy-Engine All-Reduce (`CE-ALT`, `1.21×` standalone) with async `start()/finish()` + `late_fork` Shortcut MoE overlap, Zero-Plane 12+4 BF16 on trunk & target `lm_head`, and lossless `draft_lm_head_quantization="nvfp4"` (`124.9 µs`, `2.70×` vs ZPlane).
- Audited all 47 kernel sections (`25,544/25,544` instructions PASS `cubit roundtrip-strict`) and applied surgical `sasskit`/`physopt` rewrites (`473` sites across 5 `.so` binaries, `0` rollbacks, `0` bit diffs): **`95.4 steps/s` (`10.48 ms/step`, `+48.8%` vs stock SM120)**, **`251–291 tok/s`** C=1 (`306.5 tok/s` peak at `k=4`), **`656 tok/s`** C=8, **`8.58K tok/s`** prefill, **GSM8K `99/100` (`99.0%`)**, **3/3 NIAH to `250K`**, Tools & Vision PASS, `0` Xids.
- Published `ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8` (index `sha256:20ed70c0948c2803d19cdef74799078c3a43ce769f5927fc92057ce87858a8a4`, `9.47 GiB` compressed): the benchmarked image, with the five rewritten `.so` binaries baked in.

## GLM-5.3 (EXL3 3.08 / 3.24 bpw) on 4× or 8× RTX PRO 6000

### 2026-12-13 — `glm53-exl3-r2` (zero-spill `libexl3_x4c_fast.so`, UDP `FastDiv`, `CUDA_DEVICE_MAX_CONNECTIONS=32`)
- Optimized `tools/glm53_sm120/exl3_x4c_fast.cu` across all 10 CUDA kernels to **`0` `LDL`/`STL` spills and `0 B` stack frame** (`0` `CCTL.IVALL`, `0` `MUFU.RCP` in task addressing) with 100 % bit-exactness verified on RTX PRO 6000 (`sm_120`):
  - Replaced per-lane local-memory `int idxs[16]` + insertion sort in `x4c_out_det_gather_kernel` with a coalesced warp load and 16-lane register-only bitonic sort (`64 B → 0 B` stack, **`53.2 → 47.0 µs`, −11.5 %**, `torch.equal == True` on `T=512/2048/4096`).
  - Eliminated `40 B` `LDL`/`STL` spills and replaced the $O(E^2)$ prefix loop in `wide_build_slots_mixed_kernel` with a two-level warp+block scan + `__launch_bounds__(256, 1)` + direct `__ldg` `ptab` streaming (**`7.25 → 4.85 µs`, −33.1 %**, bit-exact across `E ∈ {128, 256, 384}`, `T=1..256`, `ids32/wts16/par`).
  - Added unsigned `FastDiv` magic-multiplier addressing and direct 32-bit float `__shfl_xor_sync` in `shuffle_had_f4x32` across all 7 hot EXL3 kernels (`wide_act_mixed_kernel` **`4.17 → 3.77 µs`, −9.8 %**; `x4c_act_fast_kernel` −1.9 %; `wide_out_mixed_kernel` −1.1 %).
- Audited all 8 shipped `kernels/cubins-sm120/{exl3-ws8-v3,exl3-m8-l2ef}/*.cubin` binaries with static SASS checks (`0` critical `.reuse` / async proxy-fence / `CCTL.IVALL` / URF-quad hazards).
- Baked `vllm-moet-sm120:glm53-exl3-r2` (`ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r2`) with `CUDA_DEVICE_MAX_CONNECTIONS=32` and `com.vllm-moet.glm53.rd7="1"`.

### 2026-12-05 — `Exl3Arena` 128 MiB power-of-2 slab pool & 4× 750K context certification
- Added `Exl3Arena` in `tools/glm53_sm120/exl3_ckpt.py` and wired `VLLM_TQ_EXL3_SLAB_MB` (default
  `128` MiB on CUDA, `0` = legacy per-K tensors) through `tools/glm53_sm120/exl3_tier.py` and
  `docker/sm120/run-glm53-exl3.sh` (`EXL3_SLAB_MB=128`). Packing per-expert trellis (`1.125/1.5 MiB`)
  and scale (`12/1 KiB`) slices via best-fit into exact `128 MiB` power-of-2 slabs eliminates
  PyTorch `CUDACachingAllocator` `roundup_power2_divisions` waste on mixed-K checkpoints
  (`66.88 GiB` in `535` slabs = `+59.0 MiB` slack over `66.82 GiB` raw bytes; `Model loading took`
  drops `75.65 → 74.51 GiB` = `−1.14 GiB/card` on 4×).
- Verified byte-exact `ptab` equivalence on CPU (`test_exl3_mixed_ckpt.py`) and certified 750K
  context (`MAX_MODEL_LEN=768000`, `GPU_UTIL=0.97`) on 4× RTX PRO 6000
  (`docs/benchmarks/glm53-exl3-sm120-2026-12-05-4x750k.md`): **`838 912` GPU KV tokens** (`1.09×`
  @ `768K`, `+50.0 %` vs `3.24`), `270 GiB` NUMA-0 single-mmap (`4.72M` CPU KV), **500K** 3-fact
  chat needle **3/3 exact** (`215.9 s`, `2 315 tok/s`), **750K (`750 135` tok)** 3-fact chat needle
  **3/3 exact** (`340.9 s`, `2 200 tok/s`, `0` preemptions, `2.07 GiB` min free VRAM), decode
  `C=32` **`137.0 ms/step` (`646.0 tok/s`, −7.9 %)**, `0` errors, `0` Xids.

### 2026-12-04 — NUMA-local single-mmap CPU KV offload (`gpu_worker_single_mmap.py`)
- Updated `tools/glm53_sm120/gpu_worker_single_mmap.py` (`VLLM_TQ_OFFLOAD_NUMA_BIND=1`, default on)
  to read each GPU's PCIe NUMA node from `/sys/bus/pci/devices/<bdf>/numa_node` and temporarily pin
  thread CPU affinity (`os.sched_setaffinity`) to that node's CPUs across `mmap` +
  `MADV_POPULATE_WRITE` + `cudaHostRegister` (restored in `finally`). Works under default Docker
  seccomp where `mbind` returns `EPERM`, balancing 8× 67.5 GiB buffers cleanly across dual-socket
  NUMA nodes (`270 GiB` on Node 0 + `270 GiB` on Node 1 instead of saturating Node 0 and pushing
  worker processes into swap) while keeping KV DMA local to each GPU's PCIe root complex.

### 2026-12-04 — EXL3 3.08 per-expert mixed `K=3`/`K=4` loader, CUDA-graph WIDE & mixed `x4c` dispatch
- Added per-expert mixed-K support across `tools/glm53_sm120/exl3_ckpt.py`, `exl3_tier.py`, and
  `exl3_x4c_fast.cu` together with the frozen 1 536-expert K4 allocation map
  (`glm53_exl3_3.08_k4_map.json`), zero-copy hardlink checkpoint mixer (`build_exl3_mixed_ckpt.py`),
  and CPU unit tests (`test_exl3_mixed_ckpt.py`). Reads K per expert directly from `.trellis`
  headers into zero-padding per-K arenas (`−13.5 GiB` total: `−4.17 GiB/card` on 8× PP1,
  `−3.375 GiB/card` on 4×), runs partitioned CUDA-graph WIDE decode (`exl3_wide_layer_mixed_c`)
  and bitwise-deterministic mixed `x4c` prefill (`exl3_x4c_layer_mixed_fast_c`) on unchanged
  `m8_l2ef` / `ws8-v3` cubins, and keeps uniform-K checkpoints (`3.24`) on the exact prior path.
- Wired `exl3_ckpt.py` overlay and `MIXED_WIDE_PAR` (`0` default) into `docker/sm120/run-glm53-exl3.sh`
  and `tools/glm53_sm120/test_glm53_4gpu_launcher.py`.
- Verified on SM120 silicon (`docs/benchmarks/glm53-exl3-sm120-2026-12-04-3.08.md`): GPU 0 WIDE
  eager + CUDAGraph (`par=0/1`) and deterministic `x4c` PASS; 8× (`TP4×PP2`, 1M): GPU KV
  `2.81M → 2.91M` (+101K), cold prefill `64K/131K/262K` `5 938 / 5 943 / 5 731 tok/s`, decode
  `C=1/8/16/32` `166 / 512 / 728 / 1 087 tok/s`, `TQ_FAIR o=1` old `65.1 tok/s` (p95 `46 ms`),
  229K 3/3 needle (`41.7 s`); 4× (`TP4×PP1, DCP=2`, 512K): GPU KV `559K → 705K` (**+26.0 %**),
  cold prefill `2 727 / 2 658 / 2 518 tok/s` (+0.3…+1.1 % vs `3.24`), 229K 3/3 needle (`94.0 s`),
  `0` errors, `0` Xids.

### 2026-12-04 — EXL3 MUL1 decode `L2::evict_first` (`m8_l2ef`) + 4×/8× silicon certification
- Ported SM120 `L2::evict_first` (`UR6:UR7 = 0x12f00000` on streaming weight `LDGSTS.E.64` loads,
  `.regcount 64`, activation `LDGSTS.E` kept on `UR4`, normal `STG.E.U16` so `c_up`/`c_down` stay
  warm in L2) to all 4 active GLM-5.3 EXL3-3.24 decode canons via `kernels/gen/gen_exl3_m8_l2ef.py`
  and `kernels/cubins-sm120/exl3-m8-l2ef/` (assembled with `cubit` `56f9c3ac`, `0` RAW/WAR/`b112`
  deficits, 100 % bit-exact on CPU emulator and SM120 silicon). Single-GPU: `uk3`/`uk4` −5.30 % /
  −5.48 % solo, all 4 kernels −2.31…−3.57 % under KV and −53.15…−55.77 % on 48 MiB KV re-read.
- Wired `M8_L2EF=1` (default on; opt-out `M8_L2EF=0`) into `docker/sm120/run-glm53-exl3.sh` and
  `tools/glm53_sm120/test_glm53_4gpu_launcher.py`.
- Completed paired E2E A/B (`docs/benchmarks/glm53-exl3-sm120-2026-12-04.md`):
  - **8× RTX PRO 6000 (`TP4×PP2`, 1M, `FAIR_SHARE=0.5`, `+200/+5000` OC):** decode step time
    `C=8` −8.0/−7.1 % (`467–471 → 527–529 tok/s`), `C=16` −7.4/−7.9 % (`695–699 → 744–750`),
    `C=32` −6.4/−5.8 % (`1 014–1 039 → 1 104–1 122`); `TQ_FAIR` `others=1`/`4` +2.9…+3.3 % prefill
    and +3.9…+5.0 % decoders simultaneously (`lp_probe` `pl`/`mix` `mean|dlp| = 0.0000`, `top1 = 1.000`).
  - **4× RTX PRO 6000 (`TP4×PP1, DCP=2`, 512K, `FAIR_SHARE=0.5/512`):** certified on silicon
    (`64K/131K/262K` cold prefill `2 697 / 2 649 / 2 507 tok/s`, 229K 3/3 needle exact, `DCP=2`
    `IDX_SPLIT` active, `0` errors); `m8_l2ef` cuts decode step time across `C=1..32` by −3.1…−7.8 %
    (`C=1` `117.6`, `C=8` `340–360`, `C=16` `487–489`, `C=32` `621–657 tok/s`).

### 2026-12-03 — 4-GPU lean profile (`TP4×PP1, DCP=2`, 512K) + `DCP=2` replica-pair indexer split
- Generalized `tools/glm53_sm120/sparse_attn_indexer_l78.py` to support `DCP > 1` with contiguous
  DCP rank blocks inside TP (`TP=4, DCP=2`: replica pairs `[0, 1]` and `[2, 3]` each score half of
  the prefill rows against their local half-context shard, run `_merge_dcp_topk_global` on half as
  many rows, and gather all final rows in one TP `all_gather` while keeping the L78 draft guard).
  Verified bit-exact on 4 CPU `torch.distributed` (gloo) ranks (`tools/glm53_sm120/test_idxsplit_dcp2.py`:
  aligned, odd/asymmetric, zero-shard, L78 guard, fail-closed topology, `DCP=1` regression).
- Added unified 4-card / 8-card launcher `docker/sm120/run-glm53-exl3.sh` with lean 4-card defaults
  (`TP=4, PP=1, DCP=2, 512K, util=0.96, BATCHED=4096, X4C_CHUNK=128, FAIR_SHARE=0.5, FAIR_CHUNK=512`,
  `PROMPT_LOGPROBS_SAFE=1`, `IPC=private` for dual 2×4-card DP=2 replicas, automatic `KV_OFFLOAD_GB=auto`
  sizing across 64/128/256/512/751 GiB RAM at 60 KiB/token) and CPU unit tests
  (`tools/glm53_sm120/test_glm53_4gpu_launcher.py`).

### 2026-12-03 — `x4c-ws8-v3` warp-specialized prefill, deterministic `x4c_out`, single-mmap 540 GiB offload, L78 indexer guard
- Warp-specialized SM120 EXL3 MUL1 prefill cubins (`kernels/gen/gen_exl3_wave_x4c_ws8_v3.py`,
  `kernels/cubins-sm120/exl3-ws8-v3/`): 8 MMA warps (32×32 tiles, `Y=1` on `HMMA`) + 8 DECODE warps
  (symmetric 8-warp `LDGSTS`, cross-round 2-bank `LDG` prefetch, `LDG.E.EF` on `dk` / `LDG.E.LTC128B`
  on `uk`, FP16-SMEM `F2FP.F16.F32.PACK_AB` + 2× `LDS.128`/`STG.E.128` epilogue; 769–808 insns vs
  11 219 baseline). Steady-state 375 W single-GPU gains vs `m16x4cf`: `uk3` −4.91 %, `dk3` −8.18 %,
  `uk4` −4.64 %, `dk4` −8.52 %, bit-exact vs `ws8-v2`.
- Standalone deterministic `x4c_out` library (`tools/glm53_sm120/exl3_x4c_fast.cu`, `exl3_tier.py`):
  replaces `atomicAdd` scatter with per-chunk sorted token-major gather (`MAX_K=16`, zero `atomicAdd`,
  skips `y.zero_()`) + streaming-store `stage_in` (`st.global.cs.v4.u32`). Cuts `x4c_out` by −47.6 %
  (1.146 → 0.600 ms, 1.56 TB/s) and adds −9.2…−9.4 % on full `x4c` layers on top of `ws8-v3`
  (combined −13.9 % vs `m16x4cf` baseline), `rel 6.41e-8`, bitwise deterministic.
- Single-mmap pinned CPU KV offload (`tools/glm53_sm120/gpu_worker_single_mmap.py`): one 4 KiB-aligned
  anonymous `mmap` + one `cudaHostRegister` per worker, eliminating PyTorch's ~50 % power-of-2 pinned
  rounding and unlocking 540.00 GiB exact CPU KV (4.53M tokens, +61.6 % over 334 GiB) on 751 GiB RAM;
  verified 525.6 GB `GPU_to_CPU` (22.1 GB/s) and 58.88 GB `CPU_to_GPU` reload (479K tokens in 1.55 s
  wall, 20.7 GB/s per-worker).
- Indexer TP-split single-layer draft guard (`tools/glm53_sm120/sparse_attn_indexer_l78.py`): skips
  split on 1-layer MTP draft buffer (L78); 56/56 self-checks at 32K–500K report `max_diff = 0`.
- SM120 quadrant & EXL3 ALU probes (`tools/glm53_sm120/probe_t3_quadrant_sm120.py`,
  `probe_clockbench_exl3_sm120.py`, `docs/sm120-alu-subunits.md`): confirms `wid % 4` quadrant
  isolation (`S/W = 2.000` cross-quadrant vs `1.775` same-quadrant) and `Y=1` on `HMMA` collapsing
  intra-quadrant skew from 26 % to 0.02 %.
- End-to-end 8× RTX PRO 6000 (375 W, TP4×PP2 MTP3, `BATCHED=4096`, `X4C_CHUNK=188`, `IDX_SPLIT=32768`,
  `FAIR_SHARE=0.5`): cold prefill 6 023 tok/s @ 131K (+25.5 % vs prior EXL3, +11 % vs NVFP4),
  5 630–5 722 @ 262K (+33 % / +22 %), 5 261 @ 500K; decode 152.4 tok/s @ C=1, 444.8 @ C=8; decode
  beside 131K prefill 57.3 tok/s (`o=1`, +112 %) and 33.5 tok/s/stream (`o=4`, +30 %) with 0.09–0.13 s
  TTFT; `lp_probe` top-1 0.969–0.990, 3/3 needle @ 228.7K ([record](docs/benchmarks/glm53-exl3-sm120-2026-12-03.md)).

## DeepSeek-V4.1-Flash on 4× RTX PRO 6000

### 2026-12-14 — `-r43` (`5d5afbb`, repaired 0-`CCTL.IVALL` `fc2` schedules, fail-closed splice guards, opt-in step 63 Zero-Plane, `DeepSeek-V4.1-Flash-1214`)
- **Repaired 0-`CCTL.IVALL` `fc2` `.text` payloads + fail-closed `splice_fc_texts.py` guards:** rebuilt `fc2_cr17_preset.text` (`643 → 357` waits, `1.006×` `nvcc`), `fc2_mt_cr17_preset_t2.text` (`836 → 460` waits, Tier-2 `414` moves across `44/274` blocks), and `fc2_mt_tx3_cr17_preset_t2.text` (`824 → 477` waits, Tier-2 `443` moves across `45/276` blocks) with explicit `CUBIT_WAIT_POLICY=1` (`0` `__raw__`, `0` spills), recovering `−3.72…−7.39 %` (`MT=1`) and `−3.27…−6.20 %` (`MT=0`) vs `-r42` while beating `-r41` across all served `fc2_mt` and `fc2_mt_tx3` shapes; added fail-closed build-time wait-barrier (`<= 1.05×` `nvcc`) and Tier-2 reorder checks (`42/42` unit tests, `6/6` texts verified in `-r43` `.so`).
- **Opt-in step 63 SM120 Zero-Plane `12+4` (`libzplane_bf16_sm120.so`, default OFF):** prebuilt bit-exact BF16 GEMV/HMMA (`m8k64` router/compressor + `lm_head`, warm-L2 `ld.global.ca.L2::256B` loads; `VLLM_MOET_ZPLANE_ROUTER_SITES=""`, `VLLM_MOET_ZPLANE_LMHEAD=0` by default).
- **Published `ghcr.io/kacper-daftcode/vllm-moet:dsv41-r43` and certified on `deepseek-ai/DeepSeek-V4.1-Flash-1214` (4× RTX PRO 6000 WS, 425 W, ReBAR `128 GiB`, `HOST_2M_PTE=vmm`, `V2_ring_K4=1`, `P2P_AR_TWOSHOT_W2=1`):**
  - **Quality & Determinism:** `6,298,777` GPU KV tokens (`12.01×` @ 512K), **GSM8K-200 `198 / 200` (`99.0 %`, `+2.0 pp` vs `-1017`, `0` truncated)**, **Needle `6 / 6` PASS** at `30K / 100K / 400K` (`37.7K tok/s` @ 91.9K), **`4 / 4` greedy determinism SHA-256 identical**, `0` errors, `0` new Xids.
  - **Measured Speed (`-1214` + `-r43`):** unmodified Fraser `BRRR` (`2K/16K/65K`, `r=5`, `temp=1.0`, `cool-to=70 °C`) **`C=1` TG `895 p1 / 859 p50` (`864` total; `907/901` standalone clean `2K×1`), `855 p50` @ 16K (`+2.3 %`), `875 p1 / 837 p50` @ 65K**; **new `C=8` records `2,184 / 2,160 / 2,078 tok/s` (`+3.5…+4.2 %` vs `-r39`)** and `C=4` `1,498 / 1,507 / 1,412 tok/s`, `65K×8` PP `36.3K tok/s` (`>2.0×` Fraser); `C=8` `8×512 code_fib` **`43.41 steps/s` (`0.01542 steps/s/MHz`, `+2.87 %`/MHz), `1,196.8 tok/s` med / `1,208.1` peak (`+10.0 %`, ITL p50 `4.41 ms`)**; Greedy Fraser Best-of-20 **`145.0 steps/s` (`0.05212 steps/s/MHz`, `+2.18 %`/MHz vs `-r39`), `811.4` best / `732.9–735.4` med tok/s**; cold prefill `20K/64K/128K/171K` **`36.8K / 36.3K / 34.4K / 33.7K tok/s`** (`37.1K` peak @ 20K); mixed `C=4` + PF `1,067.6 tok/s` (`ITL 2.33 / 8.31 / 17.07 ms`) ([`BRRR` record](docs/benchmarks/brrr-dsv41-2026-12-14.md), [`-r43` / `-1214` record](docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md)).

### 2026-12-13 — `-r42` (SM120/SM103a RD7 silicon-law synchronization, rescheduled 0-`CCTL.IVALL` `fc2` texts, `CUDA_DEVICE_MAX_CONNECTIONS=32`)
- **Relaxed GPU & system spin-polls (`0` `CCTL.IVALL` inside wait loops):** converted all remaining `ld.acquire.sys` / `ld.acquire.gpu` spin-wait loops across `p2p_allreduce_sm120.cu` (`40 → 0` `CCTL.IVALL` loop hits), `p2p_reduce_scatter_sm120.cu`, `mhc_post_norm_sm120.cu`, `sharded_markov/markov_p2p_sm120.cu`, `b12x_moe_fused_sm120.cu`, `b12x_moe_drafter_splitk_sm120.cu`, and `b12x_moe_prefill_fast_sm120.cu` to `ld.relaxed.{sys,gpu}` inside loops with a single post-loop `fence.acquire.{sys,gpu}` only where required (`0` `CCTL.IVALL` when payloads use `__ldcg`).
- **FIFO Ticket Lock & `sm_103a` cluster guard:** replaced `atomicCAS` + `nanosleep` spin-lock in `sp_pipeline/moet_device_comm_sm120.cu` with a 2-word FIFO Ticket Lock inside the existing 128-B line (`0` ABI change); added `sm_103a` B300 cluster ceilings (`cl=4 ≤ 132`, `cl=8 ≤ 120`) in `det_topk/det_topk_sm120.cu`.
- **Rescheduled native `cubit` `fc2` texts (`0` `__raw__`, `0` `CCTL.IVALL` in `fc2_sum_item`):** updated `fc2_cr17_preset.text` (`41 088 B`), `fc2_mt_cr17_preset_t2.text`, and `fc2_mt_tx3_cr17_preset_t2.text` alongside `fc_texts.json` and `SHA256SUMS`, keeping all `fc1`/`fc1_mt`/`fz`/`woa_v3c` texts untouched.
- **Static SASS & live SM120 silicon gates:** audited all 128 `kernels/cubins-sm120/*.cubin` binaries (`0` critical `.reuse` / async proxy-fence hazards) and all 8 spliced `fc_texts`/`gemv_texts` kernels; verified 100 % bit-exactness on RTX PRO 6000 (`b12x_moe_fused` 175/175 + 20/20 graph replays, `b12x_moe_prefill_fast` 4/4 `MT=0/1` + `TX=3`, `det_topk` 975/975 + 0/87 nondeterminism, `mhc_post_norm_mxfp8` 128/128, `wo_a_gemv` all shapes, 3-GPU PCIe P2P all-reduce 192/192 bit-exact with 0 timeouts).
- Baked `vllm-moet-sm120:dsv41-nightly-df3bd094-r42` (`ghcr.io/kacper-daftcode/vllm-moet:dsv41-r42`) with `CUDA_DEVICE_MAX_CONNECTIONS=32` and `com.vllm-moet.r42-rd7="1"`.

### 2026-12-06 — `-r39` (`3952cd1`, served on reference host)
- **Bit-exact fused `wo_a` MXFP8 GEMV + quant (`VLLM_MOET_WOA_FUSED_V3C=1`, `VLLM_MOET_WOA_FUSED_QUANT_MIN_T=1`):**
  - Fixed bound-method `layer._wo_b_proj` resolution in `tools/dsv41_sm120/sm120_gemv/vllm_sm120_gemv_bmm.py` and wired `QuantizedActivation(_zq, _zsf.reshape(-1), ..., kMxfp8Dynamic)` directly into `wo_b` (`172/172` = `43L×4` active live).
  - Rewrote `woa_gemv_quant_v3c_kernel` in `tools/dsv41_sm120/sm120_gemv/mxfp8_gemv_sm120.cu` with a zero-spill cooperative 4-warp load schedule (`w_log = 4*half + kw4`, `bar.sync`, `L2::evict_first`) reproducing stock `mxfp8_gemv_grouped`'s exact strided K-summation order and left-associative warp reduction, plus L1-coherent `SPLIT_K > 1` epilogue (`__threadfence()` + `__ldcg` + post-read `atomicExch` counter reset).
- **Measured:** 4-boot paired `ABBA` vs `-r38` (4× Server Edition, 400 W): **`20/20` greedy SHA-256 identical** (`max|dec_Δlp| = 0.000000`), **`16/16` prompt logprobs `0.000000` / `100.00 %` top-1**, `C=1` **`−47.5 µs/step` (`120.86 steps/s`, `16/16` > max)**, `C=4` **`−0.517 ms/step` (`+2.50 %`, `894.4 tok/s`)**, `C=8` **`−0.397 ms/step` (`+1.21 %`, `1,213.5 tok/s`, `7/8` > max)**, mixed **`+0.65 %` agg / `−0.83 %` ITL**, `0` prefill regressions, `0` Xids. Reference host (4× Workstation Edition, 425 W, BIOS ReBAR `128 GiB` + `RmEnableLargePageSizeSysmemDefault=1` + `HOST_2M_PTE=vmm` + `V2_ring_K4`): **`4/4` greedy bit-identical**, `C=1` Fraser Best-of-20 (`20/20` clean) **`830.3 tok/s` best / `784.9` med (`147.09 steps/s`, `6.80 ms/step`, max `148.08`, `7/20 > 800`)**, Fraser `BRRR` (`2K/16K/65K`, `r=5`, `temp=1.0`) **`C=1` TG `887 p1 / 865 p50` (`836 / 834` @ `16K/65K`), PP `22.2K / 33.9K / 34.6K` (`TTFT 96 ms / 487 ms / 1.90 s`), `C=8` TG `2,095 / 2,072 / 2,007 tok/s` & `65K×8` PP `36.4K tok/s` (`>2.0×` vs `BRRR`)**, `C=8` `8×512` **`43.27 steps/s` (`1,088.1` med / `1,140.6` peak tok/s)**, mixed `C=4` + PF **`1,101.2 tok/s`** (`ITL p50/p95/p99 2.27 / 7.82 / 16.63 ms`) ([`-r39` record](docs/benchmarks/dsv41-sm120-r39-2026-12-06.md), [`BRRR` record](docs/benchmarks/brrr-dsv41-2026-12-06.md)).

### 2026-12-06 — `-r38` (`3ec44f4`, served on reference host)
- Zero-BAR1, 100 % bit-exact SM120 Custom SASS Wave-2 Mega-Stack on top of `-r37` (Dockerfile steps 42, 46h, 61 +
  `docker/sm120/run-dsv41.sh` `SERVED=1` defaults; opt-in `L4` `QMMA.SF` cubins default `0`):
  - **L1 (`VLLM_MOET_B12X_MOE_PREFILL_FAST_FC1_M16=1`, `W1_EVICT_FIRST=1`):** low-`T` (`T <= 255`: `C=4`, `C=8`,
    128-row replay) specialist `fc1_m16_n32<8, 3, true>` (`0` spills, `99.0–99.3 %` GDDR7 SOL, `L2::evict_first`) +
    `v8` `W1_EVICT_FIRST=1`.
  - **L2 (`sparse_mla_prefill_v46.cubin`, step 46h):** bare-metal Tensor-Core shadow-overlapped SM120 SASS
    (`sha256 07343fe217ec5d71`, `1,388` insns, `136` regs, `0` hazards, `130/130` bit-exact vs `v45`, `−12.3…−15.7 %`
    isolated on `6/6` prefill shapes).
  - **L3 (`-DVLLM_MOET_L3_FC12_OPT=1`, `FC_TEXT_MASK=15`):** zero-`MOV` A layout in `fc1_mt` + per-`kk` unpredicated
    `case 4` in `fc2_mt` (`0` spills, `0` odd-UR `desc[UR*]`), spliced with `cubit`-verified `fc1_l3_nomov_jit_brp_cr5`
    and `fc2_l3_pkk_{ns,sn}_nl2r_cr5`.
  - **L5A/L5B (`VLLM_MOET_B12X_MOE_DRAFTER_SPLITK=1`, `VLLM_MOET_SPARSE_MLA_LDG_SWA=1`):** 1-CTA/SM adaptive Split-K
    DSpark drafter MoE (`rows_capacity <= 32`) and SWA-only LDG decode across 3 drafter + 2 target L0/L1 SWA layers.
  - **L6A/L6B (`VLLM_MOET_ENGRAM_BG_CTAS=32`, `VLLM_MOET_PREFILL_PIPE_ENGRAM_PER_LAYER_WAIT=1`, `VLLM_MOET_DET_TOPK_V2=1`):**
    SM120 background Engram CTA cap (`94 → 32`), per-layer phase-graph external event wait, and branchless multi-wave
    SMEM-cached cluster `det_topk V2`.
- **Measured:** 4-boot paired `ABBA` on 4× Server Edition (400 W, `128 GiB` BAR1): **`20/20` greedy parity exact**,
  `C=1` **−85.5 µs/step (+1.03 % raw / +0.90 % per MHz, `16/16` > max)**, `C=4` **−0.751 ms/step (+3.59 % raw / +3.02 % per MHz)**,
  `C=8` **−0.799 ms/step (+2.42 % raw / +3.17 % per MHz, `1,206.8 tok/s`, `8/8` > max)**, `65K×8` **−0.677 ms/step (+1.53 % raw / +3.15 % per MHz)**,
  prefill `64K/128K` **`6/6` non-overlapping on BOTH `HYBRID=4` & `V2_ring_K4=1`** (`128K` **−44.0 ms / −60.5 ms**),
  and mixed `C=4` + cold PF **`+4.59 %` agg, ITL p50/p95 `−4.51 / −4.60 %`, `6K` TTFT `−7.04 %`**. Reference host
  (4× Workstation Edition, 425 W, `256 MiB` BAR1, `HYBRID=4`): **`6,303,998` GPU KV tokens** (`10.81 GiB`),
  **`4/4` greedy prompts bit-identical vs `-r37`/`-r36`/`-r35`**, `0` errors, `0` Xids; prefill `20K/64K/128K/171K`
  **`37.1K / 37.0K / 35.7K / 34.6K tok/s`** (`619 / 1,985 / 4,119 / 5,686 ms`, **+3.3…+3.7 %** vs `-r37`); `C=1` Fraser
  **`142.5 steps/s` (`795.5` best / `737.8` med tok/s)**; `C=8` `8×512` **`41.34 steps/s` (`1,039.8 tok/s`, +3.07 % steps/s)**;
  mixed `C=4` + `512`/`2048` ITL p50/p95/p99 **`2.43 / 8.49 / 17.80 ms`** ([record](docs/benchmarks/dsv41-sm120-r38-2026-12-06.md)).

### 2026-12-04 — `-r37` (`1501da5`, served on reference host)
- Zero-BAR1, 100 % bit-exact SM120 Mega-Stack on top of `-r36` (Dockerfile steps 46g, 59, 60 + `docker/sm120/run-dsv41.sh`
  `SERVED=1` defaults, every optimization independently gated via opt-in runtime switches):
  - **GDDR7 VMM scale compression (`VLLM_MOET_VMM_COMPRESS=1`, step 59):** re-homes all `344/344` b12x W4A8 UE8M0
    expert scale tensors (`w13_sfb`, `w2_sfb`, `4.15 GiB`/rank) into device-private `CU_MEM_ALLOCATION_COMP_GENERIC=1`
    via GPU-SM L2-ROP writeback (`non_grants=0`, `1.74–1.75×` read bandwidth, zero BAR1 cost).
  - **2 MiB GMMU host PTEs for Engram (`VLLM_MOET_HOST_2M_PTE=uvm`, step 60):** stock driver (`610.43.02`) 2 MiB UVM
    PTEs on the `188.83 GiB` TP4 host Engram tables (`12,086–12,087` vs `6.19M` 4 KiB PTEs/layer/rank, fail-closed
    `zero_mig=True` with one-time eager-map startup telemetry). Frees `~124 MiB/GPU` of page-table VRAM
    (**`+53,988…+53,989` free extra GPU KV tokens**), cuts Engram allocation `2.1×–9.0×`, and eliminates cold-TLB stalls.
  - **`sparse_mla_prefill_v45.cubin` (step 46g):** verified `LDCU.128` (`0x77ac`) cubin (`sha256 8f3b79c4dbb4c420`),
    hoisting all `37` `LDC` into `8` prologue `LDCU.128` instructions (`0` hot-loop `LDC`, `regcount=136`, `0` hazards).
  - **Dynamic `fc2_sum_item` skip-neg (`VLLM_MOET_B12X_MOE_PREFILL_FAST_SUM_SKIP_NEG=auto`):** per-call zero-sync
    `ForwardContext` dispatch using `TX=3` (`−2.53…−7.21 %` on `50–87.5 %` padded chunks) when `0 <= n_valid < T_padded`,
    preserving `TX=1` `fc2_Nl2r` pinned text (`0.00 %` overhead) on full unpadded chunks (`10,065/10,065` live TP4 calls).
- **Measured:** 4-boot paired `ABBA` on 4× Server Edition (400 W, `128 GiB` BAR1): **+53,988 free KV tokens** (`10.72 → 10.81 GiB`),
  boot `−31.1 s`, `20/20` greedy parity exact, `C=1` **−45.1 µs/step (+0.54 % raw / +0.46 % per MHz, 2/2 pairs)**,
  `C=4` **−0.099 ms/step (+0.46 %, 2/2)**, `C=8` **−0.359 ms/step (+1.07 % raw / +1.16 % per MHz, 2/2)**, prefill
  **12/12 pairs won** (`64K` 6/6 non-overlapping; `128K` **−21.4 ms `HYBRID=4` / −31.5 ms `V2_ring_K4=1`**). Reference host
  (4× Workstation Edition, 425 W, `256 MiB` BAR1, `HYBRID=4`): **`6,303,998` GPU KV tokens (+53,989)**, `344/344` VMM grants,
  **4/4 greedy prompts bit-identical vs `-r36`/`-r35`**, `0` Xids; prefill `20K/64K/128K/171K` **`35.8K / 35.8K / 34.6K / 33.4K tok/s`**
  (`642 / 2,055 / 4,255 / 5,875 ms`); `C=1` Fraser hot (`80 °C`) `139.1 steps/s` (`772.0` best / `730.6` med tok/s,
  **`0.05095–0.05152 steps/s/MHz`**, `+0.59…+1.34 %` clock-normalized vs `-r36`); `C=8` Fraser **`30.34 batch steps/s`
  (`1,006.9 tok/s`, +4.80 % steps/s vs `-r36`)**; `C=8` `8×512` `40.11 steps/s` (`1,008.8 tok/s`); mixed `C=4` + `512`/`2048`
  `1,007.4 tok/s` (`ITL p50/p95 2.45/8.73 ms`) ([record](docs/benchmarks/dsv41-sm120-r37-2026-12-04.md)).

### 2026-12-04 — `-r36` (`9d6b297`, served on reference host)
- Verified SM120 prefill & decode reserves (Dockerfile step 58 + `docker/sm120/run-dsv41.sh` `SERVED=1` defaults,
  all runtime switches opt-in, 100 % bit-exact):
  - **Prefill (`PREFILL_PIPE=2`, `moet_ce_comm_v2`):** skew-tolerant true-ring chunked Copy-Engine collectives
    (`VLLM_MOET_PREFILL_PIPE_DEVICE_COMM=ce_v2`, `VLLM_MOET_PREFILL_PIPE_CE_COMM_V2=1` `V2_ring_K4` RS+0-SM AG
    or `=4` `HYBRID` NCCL RS + 0-SM Ring AG). Eliminates 2-to-1 PCIe fan-in collisions (`r → ring_next` only),
    keeps RS `ring_tx` local (non-IPC), defaults `HYBRID` (`=4`) to `ag_only` single-parity (`n_par=1`,
    `VLLM_MOET_CE_COMM_V2_ARENA_MB=24` → **`48.3 MiB` IPC/rank** fitting `256 MiB` BAR1 GPUs), and enforces
    deadlock-free 4-rank collective `cudaIpcOpenMemHandle` error handling with clean NCCL fallback.
  - **Decode (`C=8`, `mxfp8_gemv_grouped_quant`):** fused `wo_a` MXFP8 grouped GEMV + FlashInfer-bit-exact
    `128×4` swizzled quant (`VLLM_MOET_WOA_FUSED_QUANT=1`, strictly gated to `VLLM_MOET_WOA_FUSED_QUANT_MIN_T=33`
    so `C=1`/`C=4` keep exact `-r35` PDL overlap, with eager pre-graph scratch preallocation).
- **Measured:** reference host (4× RTX PRO 6000 Workstation, 425 W, `256 MiB` BAR1, tight interleaved ABBA
  `0→4→4→0`): **9/9 clean quartets won** across `20K` (`−0.39…−0.90 %`), `64K` (**−38.7 ms / −2.05 %**,
  34.6K tok/s), `128K` (**−39.4 ms / −1.00…−1.26 %**, 32.9K tok/s), and `171K` (**−76.0 ms / −1.43 %**,
  32.6K tok/s, 0 overlap); `C=1` Fraser 788.4 best / 139.4 steps/s heat-soaked (identical `0.0506 steps/s/MHz`
  as `-r35`); `C=8` `40.66 batch steps/s` (`1,022.6 tok/s` agg); **4/4 greedy prompts bit-identical vs `-r35`** +
  20K prefill `HYBRID` == NCCL identical, 0 Xids. Same-server ABAB on 4× Server Edition (400 W, `128 GiB` BAR1):
  `V2_ring_K4` `16K −2.82 %`, `32K −1.96 %`, `64K −1.89 %` (35.4K tok/s), `128K −91.3 ms (−1.96 %)`, Prefix-Hit
  `−2.67 %`, Mixed PF+Dec `−1.9…−3.8 %` (3/3), exposed comm wait `−15.9 %` (`−52.5 %` vs `-r34`); `WOA_FUSED_QUANT`
  at `C=8` **+10.02 % live decode-window step rate (3/3 wins)** ([record](docs/benchmarks/dsv41-sm120-r36-2026-12-04.md)).

### 2026-12-04 — `-r35` (`00ff2b4`, served on reference host)
- Profiler-driven bit-exact decode & prefill squeeze (Dockerfile step 57 + `docker/sm120/run-dsv41.sh` `SERVED=1`
  defaults, all runtime switches opt-in):
  - **Decode:** PDL on `p2p_ar` `push_phased` (`VLLM_MOET_P2P_PUSH_CTAS=16`) and re-enabled fused
    `VLLM_MOET_P2P_TOPKSUM_PUSH=1` (`AR_CTAS=20`, `VLLM_MOET_P2P_AR_PDL=1`), `VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS=8`,
    Zero-Quant Decode MoE (`VLLM_MOET_MHC_MXFP8_RM=1`, writing row-major `q_scale_rm` inside `mhc_post_norm_kernel`
    to delete all 40 `MXFP8RowsQuantLaunch` calls), `VLLM_MOET_MHC_PROJ_EF=1` (`L2::evict_first` on cold `fn` +
    hoisted `pm`/`cm`), `VLLM_MOET_BF16_GEMM_WEIGHT_CS=1`, `VLLM_MOET_GEMV_EVICT_FIRST=2`, and
    `VLLM_MOET_SHARDED_MARKOV_LARGE_M=1` unlocking persistent transposed `sharded_markov` for `16 < M <= 64`.
  - **Prefill (`PREFILL_PIPE=2`):** `VLLM_MOET_B12X_MOE_PREFILL_FAST_GRID2=128` (eliminating 10× `deep_gemm` SM
    starvation on `comm_stream`, cutting exposed comm wait −40.9 %), `VLLM_MOET_WOA_DEQUANT_FUSED=1` (opt-in `=2`
    cached BF16), `sparse_mla_prefill_v44.cubin` primary, and spliced `cubit` direct-SASS `fc1_BrP_w1_ur4_ef.text` +
    `fc2_Nl2r.text` twins (`VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT=1`).
- **Measured:** reference host (4× RTX PRO 6000 Workstation, 425 W, Fraser 20 reps): **794.3 tok/s best-of-20**,
  **761.6 tok/s median** (heat-soaked series 2; 740.2 series 1) at **140.4–141.4 steps/s** (`7.07–7.12 ms/step`,
  TTFT 121–122 ms), fresh prefill 171K in 5.19 s (33.0K tok/s) / 20K in 0.60 s (33.4K tok/s), **4/4 greedy prompts
  bit-identical vs `-r34`**, 0 Xids; controlled same-server ABAB on 4× Server Edition 400 W: C=1 **−185.7 µs/step
  (+2.14 %, 20/20 wins)**, C=8 **−890 µs/step (+2.95 %)**, 155K prefill **−214.0 ms (−4.58 %)**
  ([record](docs/benchmarks/dsv41-sm120-r35-2026-12-04.md)).

### 2026-12-03 — `-r34` (`ddc8102`)
- Bit-exact SM120 decode optimizations (steps 50–56, all runtime switches off by default) plus
  `sparse_mla_prefill_v44.cubin` (step 46f) and SM120 occupancy/yield probes (`tools/dsv41_sm120/occ_probes/`):
  TP4 persistent 1-launch transposed sharded Markov (`sharded_markov/`), vocab-sharded greedy target verify
  (`VLLM_MOET_SHARDED_VERIFY`), XOR-rotated P2P AR/AG + multi-CTA `wait_gather` + decode P2P sites (vocab embed AR,
  Engram `wkv` + `embed` AG, drafter final AR), fused `prepare_pos_seq_lens_and_combine` + fused `RejectionSampler`,
  batched target/drafter SWA & compressor ring metadata (`swa_batched/`), bounded DSA candidate masking, drafter
  WKV-only fused MXFP8 GEMV, parallel DFlash input padding, and optional Server-Edition GEMV `R` table. End-to-end
  on 4× RTX PRO 6000 SE (Fraser 40 warm reps): 105.4 → **111.9 steps/s** (+6.17 %, −551 µs/step), 4/4 greedy
  bit-exact identical; `sparse_mla_prefill_v44.cubin` −2.5…−3.15 % vs `v43c` on 8/8 synthetic cases
  ([record](docs/benchmarks/dsv41-sm120-max2-2026-12-03.md)).
- Twins of the served FC1 / FC2 kernels of the prefill MoE, and a build step for pinned texts
  (`VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT`, runtime key `B12X_MOE_PREFILL_FAST_FC_TEXT`; both 0 by default, in no
  released image): four kernels — FC1 and FC2 of the served modes, without and with the m-tile loops — are instantiated
  twice more by a template parameter that stands in no line of them; `splice_fc_texts.py` writes a pinned text of a
  kernel, another assembler's schedule of the same instructions (`fc_texts/` with its manifest), over that kernel's
  first twin in the built extension. `1` launches the twins that carry a pinned text, `2` the twins with the compiler's
  text, `0` the kernels as before; the key acts only on the kernels whose text the process finds in its loaded
  extension. With the twins in the source the compiler gives every kernel the module had the text it had, byte for
  byte, and each of the eight twins the text of its kernel; the step changes the bytes of the written sections and no
  other. The three states compute the same bits. Two texts are in the tree (FC1 and FC2 without the m-tile loops),
  measured on one card model: for a test image only.
- A test that makes a wait of the persistent prefill MoE launch last, and expire (`test_persistent_watchdog_sm120.py`);
  no kernel, module or default changes.
- The reader of the phase-wait instrument (`sp_pipeline/phase_balance.py`) prints where a phase's glue ends against
  the MoE segment beside it and which ranks wait in the all-gather, and its `pace:` reading no longer takes a waiting
  compute stream for a comm-bound slot (`sp_pipeline/test_phase_balance.py`, three recorded states); the two plan
  dictionaries of the b12x MoE path are held to one rule by a comment and a test (`test_b12x_plan_dicts.py`). A tool,
  a comment and tests: no kernel, module or default changes.
- The persistent prefill MoE launch with the top-k sum as its work items (`VLLM_MOET_B12X_MOE_PREFILL_FAST_WS=40`, off by
  default, not served): `moe_persistent_sum_kernel` — the n256 persistent kernel with the FC2 kernel's sum items inside
  it, every wait bounded, no separate `topk_sum_kernel`. The 34 kernels that are not persistent and the twelve n256
  persistent kernels are byte for byte what they were; the twelve one-tile persistent kernels (modes 20–25) differ in 31
  words each, the zero moves of their accumulators standing in another order. Bit-identical on the harness from 4 096 to
  128 rows. On one RTX PRO 6000 Server Edition card, the device time of every kernel of a 4 096-row call summed, four
  alternating rounds: 1 574.3 µs against 1 732.0 for the persistent launch with the separate sum (−9.1 %) and against
  1 571.2 for the served set without the m-tile loops (1 478.1 with them) — the bar set for the mode, a call not slower
  than that set, is missed by 3.1 µs (+0.20 % ± 0.07): the mode stays off, and the m-tile loops are not brought into
  its kernel. Below `_SUM_MIN_ROWS` rows (512 as served) a call of the mode runs the launch with the separate sum; with
  the sum inside there as well it reads 820.0 / 714.5 µs at 256 / 128 rows, 9.1 / 4.6 µs under the served set — the
  threshold is the separate kernels' rule and is not changed. Like the separate FC2 kernel with its sum items, this
  launch waits for as long as a kernel of another stream holds one of its SMs
  (`test_persistent_watchdog_sm120.py --ws 40`): mode 30 does not.

### `dsv41-nightly-df3bd094-r33`, two runtime keys of step 42 set as served — 2026-11-13 (no new image)
The image, its environment and `SERVED=1` are unchanged. Beside the attention cubin's key, two keys of step 42b's
control file are set in the serving server: the m-tile loops (`B12X_MOE_PREFILL_FAST_MT_LOOPS` = 1) and a cap of
256 CTAs on FC2 (`B12X_MOE_PREFILL_FAST_GRID2` = 256). They are a state of the running server: a start comes up
without them, and `docs/dsv41-sm120.md` ("Switches") has the commands that set the three keys.
- Measured in the serving server on top of `v43c`, paired series read by order, 163K | 19K: the m-tile loops
  −1.329 % ± 0.127 | −1.243 % ± 1.052 (8 pairs), FC2 on 256 CTAs −1.943 % ± 0.375 | −1.256 % ± 0.625 (6 pairs), the
  loops under that cap against the cap alone −1.131 % ± 0.361 | −1.302 % ± 1.086 (8 pairs). long_agree and agree in
  the state that stayed: identical.
- That state against the one before it, runs with no other request in flight in one server life: fresh prefill
  163K 5.12 s against 5.21 s — 2.56 % less at the same card temperature (95 %: 2.25 … 2.86; 29 runs against 30) —,
  19K 0.64 s, with no number claimed against the state before.
- Not known: whether the first step of a 163K prefill is longer in that state — +3 ms by the medians of all clean
  runs (95 %: +0 … +13), +5 ms by the means, and the series of one state differ by more. Not measured: a server
  started with the two levers in its environment — a key does not reach the launches captured into CUDA graphs at
  start, an environment switch does —, another card model, another power limit. On one card the cap is a cost, and
  the second host at a 400 W limit reads 0.14 – 0.25 % for the loops and a loss for the loops under the cap —
  [record](docs/benchmarks/dsv41-sm120-stage-2026-11-13.md).

### `dsv41-nightly-df3bd094-r33` — 2026-11-12 (commit `7cadfa3`)
`-r32` bit for bit in its environment state, plus the following — every switch and key of it off by default in the
image and, when the image was released, off as served but for the cubin's key (what is served now: the entry above).
`SERVED=1` changes in one entry: the second attention cubin it names is `v43c`.
- Step 42, switches and runtime keys of the prefill MoE: the m-tile loops (`VLLM_MOET_B12X_MOE_PREFILL_FAST_MT_LOOPS`);
  the first claim of a work item (`…_FIRST_CLAIM`), with the watchdog record of the prefill MoE reported as set whenever
  it is filled; the grid caps of FC1 / FC2 as runtime keys (`…_GRID1` / `…_GRID2`), their tokens in the stats line; the
  `FZ` form of the served FC1 kernels (`…_FC1_FZ`): the FC1 epilogue's values defined on every path — the same bits
  with fewer registers per thread.
- Step 47: the phase-wait instrument (`VLLM_MOET_PREFILL_PIPE_PHASE_WAIT=1|2|3`: log lines that say where a pipelined
  prefill step waits — per comm phase, per element of a phase, per layer) and its level as a runtime key
  (`PREFILL_PIPE_PHASE_WAIT` in step 42b's control file: a running server takes the instrument on for a few requests
  and off again), with `sp_pipeline/phase_balance.py`, which reads its lines as one line per rank. A comm stream
  priority other than the compute stream's is refused while FC2's sum items can be on, and the pipeline logs the
  prefill MoE's watchdog record when a group fails.
- Step 46e: `sparse_mla_prefill_v43c.cubin` — `v43b` with every dequant store waited on every path — in the image (the
  build asserts its sha256), with the store path check `tools/dsv41_sm120/sparse_mla_sass/store_war_paths.py`.
  *Served* as the second cubin of step 46b and selected through its runtime key; `v43b` stays in the image and must
  not be selected.
- The persistent prefill MoE launch (`VLLM_MOET_B12X_MOE_PREFILL_FAST_WS` ≥ 20, not served): a process in that mode
  runs the sum items in none of its calls; the kernel's statistics are a template form the served form does not
  carry; its FC1 epilogue defines its values on every path.
- Measured at the change of the served image: with `v43c` selected, fresh prefill 163K 5.29 s and 19K 0.65 s on
  runs with no other request in flight — at 163K 2.25 % less than `-r32` at the same server age (in its environment
  state the image is `-r32` bit for bit); in the serving server `v43c` takes 2.57 % ± 0.32 % less time than the
  shipped cubin at 163K and 2.31 % ± 1.13 % at 19K (8 pairs each, read by order). Bits against `-r32`: identical in
  the environment state; with `v43c` selected, long_agree identical and agree identical by the rule for runs beside
  other clients' requests — [record](docs/benchmarks/dsv41-sm120-r33-2026-11-12.md).

### `dsv41-nightly-df3bd094-r32` — 2026-11-11 (commit `3e3d519`)
`-r28`'s kernels and switches bit for bit, plus the following — every switch off by default in the image; `SERVED=1`
sets the three marked *served*:
- Step 42b, the runtime keys (`VLLM_MOET_RUNTIME_AB`, *served* with no control file): every rank reads a control file
  and switches between bit-identical alternatives without a restart — step 42's sum items and FC1 kernel, step 3b's
  dequant, step 46b's cubin — and prints activation counters per rank on request.
- Step 3b: the prefill dequant of `wo_a` in one kernel (`VLLM_MOET_WOA_DEQUANT_FUSED`).
- Step 46b: a second cubin of the attention kernel loaded next to the shipped one and selected per launch by a
  runtime key (`VLLM_MOET_SPARSE_MLA_PREFILL_SASS_CUBIN_B`, *served*: `v43b` loaded, never selected). The image ships
  three more cubins under `/opt/vllm-moet/kernels/cubins-sm120/` (the build asserts each sha256, as for the default
  cubin): the second schedule `sparse_mla_prefill_v41s1.cubin`, `sparse_mla_prefill_v43.cubin` and
  `sparse_mla_prefill_v43b.cubin`. `v43` and `v43b` must not be selected (stores whose data registers are rewritten
  without a wait; `docs/dsv41-sm120-internals.md`, step 46b).
- Step 42's occupancy guard: one warning when a kernel of the family starts with fewer CTAs per SM than its mode was
  measured with (`VLLM_MOET_B12X_MOE_PREFILL_FAST_OCC_STRICT=1` refuses the launch).
- Step 49, the idle freeze (`VLLM_MOET_GC_IDLE_FREEZE`, *served*), and a log line for every garbage collection of
  50 ms or more.
- `SERVED=1` also sets `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:256`: the loader's pinned tables take 189.0
  instead of 264.3 GiB of host memory.
- Measured at the change of the served image: fresh prefill 163K 5.44 s, 19K 0.66 s and decode 128.0 steps/s on runs
  with no other request in flight; bits identical to `-r28`; in the serving server `-r28`'s step-42 kernels take
  2.24 % ± 0.20 % less time at 163K than the set before them — [record](docs/benchmarks/dsv41-sm120-r32-2026-11-11.md).
- `-r29`, `-r30` and `-r31` were builds on the way and were not served: `-r29` brought the runtime keys of step 42,
  `-r30` steps 3b and 46b with `sparse_mla_prefill_v41s1.cubin`, `-r31` the occupancy guard, step 49 and
  `sparse_mla_prefill_v43.cubin`; `-r32` adds `sparse_mla_prefill_v43b.cubin`.

### `dsv41-nightly-df3bd094-r28` — 2026-11-10 (commit `7e2b74f`)
- Step 42, two more of its stages on new kernels (`SERVED=1` sets the switches), bits identical: FC1 on the warpgroup
  kernel v10 (`_WS1=9`: −12 % of FC1's kernel time per step), and the top-k sum as work items of the FC2 kernel, the
  routed rows summed while still in L2 and dropped from it instead of written to DRAM and read back (`_SUM_ITEMS=1
  _SUM_DISCARD=1 _SUM_ROUTE_HINT=1 _SUM_TOKENS=128 _SUM_MIN_ROWS=512`: fc2 + sum 777 → 585 µs per call, the step's DRAM
  −12…−17 %, −2 % at 163K and −1.5…−3 % energy per 8 192-token step at 400 W, paired).
- Step 48 (the KV offload connector's copy path off the runner's main thread, `VLLM_MOET_KV_SWAP_ASYNC`) is in the
  image, off by default.

### `dsv41-nightly-df3bd094-r26b` — 2026-11-08
- Step 47: the pipelined sequence-parallel prefill (`PREFILL_PIPE=2`: two 4 096-row groups of an 8 192-token step one
  layer apart, the collectives of one group under the other's compute) with the groups' 128-row replay layers as CUDA
  graphs per slot, and FC2 of step 42 on the producer-warp kernel (`_WS2=3`); fresh prefill 163K 6.6 → 5.6–5.8 s
  (28–29K tok/s) at 400 W (5.4 s on the second host), 19K 0.79 → 0.76 s, bit-identical to `-r25`; +1.7 % under 100
  nice'd CPU hogs; decode unchanged (129 steps/s); GPU KV 9.62M → 6.12M tokens (the 8 192-token step and the graphs
  cost 2 GiB per GPU). `-r26` — the same without the replay graphs — is superseded: its eager replay tails are
  launch-bound and a host whose cores other processes load pays +31 % at 163K.

### `dsv41-nightly-df3bd094-r25` — 2026-11-05
- Step 46: the sparse-MLA prefill attention chunks on the cubit-assembled SASS kernel; fresh prefill 163K 6.8 → 6.6 s,
  bit-identical to `-r24`.

### `dsv41-nightly-df3bd094-r24` — 2026-11-05
- Step 45 on by default: the sequence-parallel prefill's MoE input all-gathered as MXFP8 (0.52× the bytes); fresh
  prefill 163K 7.1 → 6.8 s, bits identical.

### `dsv41-nightly-df3bd094-r23` — 2026-11-03 (`v2026.11.03-r23`)
- Step 42: the prefill MoE (FC1 + SwiGLU + MXFP8 quant, FC2 of b12x's dynamic path) on our pipelined
  kernels, bit-identical with b12x; fresh prefill 163K 7.8 → 7.2 s (22.7K tok/s).
- Fraser bench unchanged (688 tok/s median, 746 best, 129.0 steps/s over 40 reps); BRRR prefill
  aggregate +11…+28 % over the recipe's stock vLLM.

### `dsv41-nightly-df3bd094-r22` — 2026-11-02
- Step 40: the sparse-MLA prefill on FlashInfer's full-BF16 SM120 kernel (24× closer to fp32 on the real
  records; GSM8K-200 194/200, needle 6/6).
- Step 41: sequence-parallel mHC boundaries for eager prefill steps ≥ 2048 tokens (NCCL reduce-scatter /
  all-gather); fresh prefill −9.4 % at 163K, −10.5 % at 19K.
- Step 26 (deterministic indexer top-k) served on: the same prompt reproduces token for token at any length.

### `dsv41-nightly-df3bd094-r21-mxfp8` — 2026-10-29
- Steps 38–39: the mHC boundary kernel writes the MXFP8 layer input itself; the attention boundary's
  side-stream deferral. Fraser 679 / 740 tok/s at 128.4 steps/s; fresh prefill 163K 9.0 s.

### `dsv41-nightly-df3bd094-r21` — 2026-10-26
- The b12x MoE at TP4 with the fused decode MoE, the P2P all-reduce in NCCL's order, the sparse-MLA gather
  on plain loads, the drafter's launches fused, the mHC boundary as a CTA cluster (steps 17–37); DSpark k = 7;
  the cards at 400 W. 128 steps/s single stream.

### Earlier (2026-09-16 … 10-16)
- The bring-up on the recipe's `deepseekv41-flash-0909` image: the sm_120 gap inventory closed kernel-side
  (page-32 sparse-MLA kernels, DeepGEMM's 128-row pages), then the move to vLLM nightly bases; the MXFP8
  GEMV, the FP4 KV record and the MXFP4 indexer cache on sm_120, single-copy KV offload with a disk tier,
  the mHC boundary off the critical path, the small-M BF16 GEMMs with cuBLAS's bits, Engram's `wkv` split.

## MoET hybrid on 1–4× RTX 5090

### `dsv41-nightly-df3bd094-r23-hyb-engram` — 2026-11-04, Dockerfile steps 43 + 44 (`--build-arg VLLM_MOET_CPU_TIER_PATCH=1 --build-arg VLLM_MOET_ENGRAM_V2_PATCH=1`)
- Step 44, Engram v2: the Engram tables stay on NVMe (io_uring + a DRAM row cache, vLLM's own lookup kernel on a device
  landing buffer, bit-identical rows) — `ENGRAM_MODE=nvme`, −189 GiB of host RAM at the same speed (278 GiB used).
- The expert store's NVMe tail (`STORE_NVME=1 STORE_DRAM_RECORDS=N|auto`): only N records per layer per rank pinned, the
  cold ones read on a miss; 236 GiB at 138 / 120 tok/s (256 GB hosts), 112 GiB at 112 / 82 (128 GB hosts); `auto` sizes N
  from the host. The full LRU on 384 GB hosts (`STORE_MODE=all RESIDENT=0 SPARE=110`): 307 GiB, 147 / 125, +3.6 % on mixed prompts.
- TP2 / TP1 through virtual ranks (step 43's runtime, in both tags): 2× RTX 5090 46 / 47 tok/s, 1× RTX 5090 40 / 34, each
  also with the RAM tiers; identity 0 mismatches at every TP. The default `docker run` at TP4 is unchanged.

### `dsv41-nightly-df3bd094-r23-hyb` — 2026-11-04, Dockerfile step 43 (`--build-arg VLLM_MOET_CPU_TIER_PATCH=1`)
- The CPU expert tier on the `-r23` image: 110 of 384 experts per layer resident per rank (40 static + 70 LRU), the rest
  computed on the CPU from the pinned expert store inside the captured decode graph, bit-identical to the all-resident
  b12x path (19,080 compact calls per rank, 0 mismatches); decode 145 / 125 tok/s on short prompts, 84 on mixed prompts
  over 30 min, 94 on the BRRR code bench; prefill 4.6–4.7K tok/s from 8K to 512K; 512K context (needle 3/3 to ~512K);
  HumanEval 160/164 vs 160/164 native, MATH-500 L5 55/60 vs 55/60; 457 GiB of host RAM; 13.8 J per token.

## Ripple-65B Preview on 4× RTX PRO 6000

### `ripple-nightly-a2bcb565-r6` — 2026-11-06
- Step 3: two-microbatch decode for TP without DP (`DECODE_UBATCH=2`, off by default): +4 % at 16 requests, +5 % at 32.
- The derived checkpoint with the attention projections in MXFP8 (`tools/ripple_sm120/make_mxfp8_attn_checkpoint.py`,
  an option: a numerics change): +15 / +9 / +8 % at 1 / 8 / 32 requests over NVFP4.

### `ripple-nightly-a2bcb565-r4` — 2026-11-06
- Step 2: the DFlash2 drafter drafts the schedule's k (1 + k rows per request, graphs per width); +6.5 % at 32 requests.

### `ripple-nightly-a2bcb565-r3` — 2026-11-05
- Steps 0–1: vLLM `03bd3c68` with the Ripple architecture on nightly `a2bcb565`; the TP all-reduces of ≤ 128 rows on the
  PCIe P2P push (+14 % at 8 requests); the dynamic draft length 15 / 11 / 7 by batch size. Code 600 / 3050 / 4740 tok/s at
  1 / 8 / 32 requests against stock vLLM's 416 / 2270 at static k 7.

## Inkling-2-Small on 4× RTX PRO 6000

### In the tree after `-r13` (in no released image)
- The launcher takes its cards by name: `GPUS` is required (the word `all` is not accepted), and a card that holds
  a compute process or more than 1 GiB, or whose memory reading is not a number, is refused; the container's memory
  is capped (`MEMORY`, 96 GiB) and `CPUSET_MEMS` goes with `CPUS`.
- `bmm/test_pack_e2m3.py --census N`: the packing's figures over N experts of each MXFP8 layer, on the CPU; the card
  test's packing figures build their powers of two from bits. Comments and docstrings; `quality_cmp.Client` carries
  its default thinking kwargs; two comments of the Dockerfile. No kernel, no patched text and no default of the
  image changes.

### `inkling2-b974b306-r13` — 2026-11-13 (commit `1740c25`)
- **The experts of layers 40–47 are repacked from MXFP8 to six bits (e2m3) as they load** (`MXFP6=1`, the launcher's
  default; the image's own default is the released precision) - a lossy change of those weights, made for room:
  76–79 % of them keep their value, the largest error is 1 / 64 of a block's largest magnitude, 5.7 GiB less per
  card. Against the released weights, both served in one configuration (an 8K context, 64-token chunks, no draft:
  6.38 GiB of paged cache packed, 0.69 GiB as released): GSM8K-200 194/200 packed and 195/200 as released, the same
  answer to 197 of the 200; 19 of 24 greedy answers the same text; decode 1–3 % faster packed. A six-layer cut on
  one card returns the same greedy tokens. The released precision was not measured beyond 8K tokens or with the
  draft.
- Steps 1–9 on the official day-0 image `vllm/vllm-openai:inkling-2-small` (vLLM `0.1.dev25249+gb974b306f`), whose
  kernels are sm_100's: the MoE's expert GEMM on block-scaled `mma.sync` (NVFP4, MXFP8, MXFP8 × e2m3), the
  relative attention of decode / verify / draft / prefill in one `mma.sync` kernel, the small-batch linears and the
  router's partials within 99 KB of shared memory, the vision tower's forward, a TP group's embedding, the draft's
  argmax and K / V write without the compiled library's kernels (no sm_120 images), the all-reduce push (built in,
  off: 4 % slower than PyNCCL at one request on this model), the draft's CUDA graphs by the draft schedule.
- An expert loader that holds no second copy of a tensor on the card and releases the checkpoint's file pages as it
  goes (a load leaves 13 GiB of the checkpoint in the page cache instead of 82).
- With the DSpark draft at every batch size (the launcher's default): code 481–498 tok/s at one request, 1777–1893
  at 8, 3050 at 16, 4190–4237 at 32 (149 / 768 / 1077–1114 / 1692–1694 without it); prose 167–193 / 599–643 /
  982–1021 / 1386 (149 / 677 / 987–1118 / 1478–1481); a fresh prefill of 20.9K tokens at 8.7K tok/s, of 60.3K at
  8.0K; GSM8K-200 193/200 without the draft, with it at 8 requests and with it at 32.

## Qwen3.8-Flash-Next-FP8 on 4× RTX PRO 6000

### `qwen38-20073` — 2026-09-19
- PLE table on the GPUs, the CuTe-DSL skinny GEMM on sm_120, the FP8 MoE GEMV: 65 → 98.5 steps/s.

## 2-bit experts on vLLM v0.24.0 (frozen)

- 2026-11-03: the DS4 MTP drafter's experts keep the checkpoint's MXFP4 method under an NVFP4 main stack
  (fork `abeba41cb6`; issues #20, #21). `check_patch_files.py` terminates its `git diff` revision lists (#14).
- 2026-09-08: last regeneration before the freeze (fork `2eb26753`: the fp32 confidence-gate signal).
- 2026-08-28: release `v2026.08.28-x4-prefill` — the tables in `docs/v024-2bit.md`.
