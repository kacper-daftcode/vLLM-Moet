# NemoChonk-Nano-95B-A7B (`nemochonk-nano-r6`) — SM120 Benchmark Record

Certified speed, context, and quality measurements for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active, Pixtral Vision, MTP `k=2`, 100% lossless native MXFP4 routed experts) on `vllm-moet-sm120:nemochonk-nano-r6` across **2× RTX 5090 Turbo**, **1× RTX 5090 MoET Hybrid**, and **4× RTX 5090 BF16** (`sm_120`, 32 GiB GDDR7, CUDA 13.3, driver 610.57.04, 32-core Zen 5 AVX-512 host CPU).

## What changed in `nemochonk-nano-r6`

1. **Core shared SM120 upgrades:** `moe_w4a8` V5.4 (256 B K-stride, 2× QMMA per barrier, zero `CCTL.IVALL`, warp-shared SMEM quant, Nano `H=768` 170-SM occupancy dispatch `c=3` TP=1 / `c=2` TP=2, immutable `M <= 64` decode workspace, prequant PDL guard), `gdp` V2, `p2p_ar` V5 (`H=3072/768`), and `p2p_ar_wide` V5 + 1-launch per-row TP=2 fused P2P AR (`64/64` sizes bit-exact vs NCCL).
2. **135 `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` SM120 direct SASS cubins (`tools/nemochonk_sm120/nano_1gpu/sass/`):**
   - `fe2r48` (`.regcount 48` co-resident with `moe_w4a8` on `moe_side_stream`) and `fe2` Fused-Epilogue COLS=128 cubins across Nano widths (`K=768` `sk6` 144 CTAs for 32× TP=2 GDP `wo`; `K=3072` `sk4` for 32× GDP `wqkv_gate` & 4× Dense `w1`; `K=3072` `sk8` + fused `clamped_relu2` for 28× TP=1 `shared_experts.w1`; `K=4096` `sk8` for 40× TP=1 `sh_w2`/`o_proj`; `K=3072` `K=6` `sk6` for MTP).
   - TRUE 1-launch `ol1_k6_m8_k3072_wk8_bb4_r3_pdl1` for TP=2 target `lm_head` (`0` `stage_in`, `0` `epilogue`, `cos=1.000000`).
   - Real-Hessian `3-bpw` EXL3 MUL1 MTP draft `lm_head` (`draft_lm_head_k3.safetensors`, `302.5 MB`, `cos=0.9871`, zero target KL impact) running `fe2_k3_m{8,16}_k3072_sk1_wk8` (`102.7 µs/call` on TP=2, `−100 MiB` VRAM).
   - Complete `k7_splitk` coverage (`K=768, 1536, 2048, 3072, 4096, 6144, 12288`) with zero legacy `q4_exl3` decode fallbacks.
3. **Co-resident SM120 Fast-Ops (`VLLM_MOET_NANO_FAST_OPS=1`):**
   - Zero-SMEM 256-bit Direct-HMMA `sm120_nano_latent_proj.cu`: fused `down_proj -> MXFP8` (`nano_down_proj_mxfp8_sm120`, eliminates 29× `splitKreduce` + 29× `quant_bf16_to_mxfp8`), `nano_down_proj_bf16_sm120`, `nano_up_proj_bf16_sm120`, and 192-thread `nano_wide_residual_h3072_sm120` (`2.78 µs` vs `27.0 µs` Triton).
   - Generalized `sm120_indexer_mega_v3` (`n_heads ∈ {4, 8}`, `next_n ∈ {1..4}`, skips unused `deep_gemm::get_paged_mqa_logits_metadata`), `moe_gate_topk_fused` (`K=3072`), `gdp_pre_v2` (`192t`), `gdp_decode_post_fused`, `small_n_splitk` (`K=3072`), `sm120_norms_v2` (`H=3072/768`), `sparse_mqa_fp8` V3, `trellis_kv_smqa` V2, `sm120_sampling_fast_v2`, and split-4 PCIe Gen5 UVA `tok_embeddings`.
4. **Zen 5 512-bit AVX-512 VNNI Hybrid CPU tier (`nano_tier.cpp` V3 + `nano_hybrid_cuda.cu` V2):** dual-block 512-bit MXFP4 decode, 4-row/2-row tiled FC1/FC2 (`66.9 µs` full GPU→CPU→GPU roundtrip for 4 experts on 30 threads, `gpu_wait_us = 10–25 µs`), single-wave `uint4` publish/wait_inject, SMEM-tiled `LDG.E.EF.128` repack, and tuned promotion cadence (`PROMOTE_WINDOW=6, PROMOTE_CAP=2`, `SLOTS=240` `hit = 93.3%`).
5. **Falsifiable `physopt` + `sasskit` Gate-3 silicon audit:** audited all hot `.so` extensions and direct SASS cubins through `physopt` Tracks `I + S0 + S1` (`physics_learned_hybrid`, `CUBIT_VERIFY=1+FLOW=1`) and isolated-subprocess 16-block AB/BA cold-L2 + 0-bit-diff certification on RTX 5090; rejected blanket `L2::evict_first` variants that thrashed L2-resident activations/partials (`+1.9%..+4.6%`), confirming hand-tuned per-operand `L2::evict_first` weight paths are silicon-optimal.

## 1. 2× RTX 5090 Turbo (`run-nemochonk-nano-2gpu-turbo.sh`, MTP `k=2`, Pixtral Vision ON)

Measured with `tools/nemochonk_sm120/bench_nemochonk_nano.py` (`repeats=3`, `max_tokens=512`), `0` Xids. `600 W` runs use power limit `600 W` and VF clock offsets `+300 MHz` GPC / `+6000 MHz` GDDR7.

| Profile / Power | GPU KV (Ctx) | C=1 steps/s | `math_step` | `prime` / `fib` | Fraser greedy / sampled | C=4 agg (per-req) | C=8 agg (per-req) | Cold PF `48K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `r5` `fp8` (`400 W`) | `406K` (`262K`) | `~212` | `492.9` | `409.5 / 426.9` | `419.6 / 354.4` | — | — | — |
| **`r6` `fp8` (`400 W`)** | `293K` (`262K`) | **`277–286`** | **`698.2`** (`+41.7%`) | **`561.2 / 555.8`** | **`518.4 / 464.1`** | **`870.6`** (`319.7`) | **`1,189.9`** (`259.4`) | **`14,366`** |
| `r5` `fp8` (`600 W`) | `406K` (`262K`) | `~234` | `540.6` | `449.1 / 468.4` | `460.2 / 405.3` | `798.3` | `1,056.6` | `14,736` (`31K`) |
| **`r6` `fp8` (`600 W`)** | `293K` (`262K`) | **`297–299`** | **`747.9`** (`+38.3%`) | **`600.9 / 595.4`** | **`554.4 / 512.4`** | **`947.1`** (`353.8`) | **`1,253.2`** (`284.5`) | **`17,481`** |
| **`r6` `vram512k` (`400 W`)** | **`546K` (`524K`)** | **`236.6`** | **`542.2`** | **`440.8 / 466.6`** | **`418.4 / 389.3`** | **`801.4`** (`290.3`) | **`1,127.3`** (`240.0`) | — |
| `r5` `vram512k` (`600 W`) | `709K` (`524K`) | `~205` | `470.3` | `419.2 / —` | — | `738.4` | `996.9` | `14,000` (`31K`) |
| **`r6` `vram512k` (`600 W`)** | **`546K` (`524K`)** | **`255.8`** | **`585.5`** (`+24.5%`) | **`476.4 / 503.4`** | **`452.3 / 423.3`** | **`873.3`** (`317.1`) | **`1,194.7`** (`268.5`) | — |

### 2× RTX 5090 Quality Gates (`400 W` stock, `0` Xids)

| Gate | `PROFILE=fp8` | `PROFILE=vram512k` (`trellis-kv` V2) |
|---|---|---|
| KL vs official BF16 (`4,782` held-out tokens) | **`0.00679`** `[0.00570, 0.00807]`, Top-1 **`97.22%`** | **`0.00808`** `[0.00682, 0.00950]`, Top-1 **`97.16%`** |
| GSM8K-100 (`C=8`) | **`98/100` (`98.0%`)** in `26.1 s` (`1,328.9 agg tok/s`) | — |
| NIAH | **3/3 PASS** (`33.6K` `2.25 s`, `134.4K` `9.80 s`, `252.0K` `22.46 s`) | **PASS** (`268.7K` depth 50% in `27.93 s`) |
| Tool calling / Pixtral Vision OCR | **PASS** (`0.75 s`) / **PASS** (`'Red'`, `'MODEL: NANO-95B / SCORE: 35.7'`) | — |

## 2. 1× RTX 5090 MoET Hybrid (`run-nemochonk-nano-1gpu.sh`, MTP `k=2`, Pixtral Vision ON)

Measured on 1× RTX 5090 (32 GiB) + 30 Zen 5 AVX-512 worker threads (`PROMOTE_WINDOW=6, PROMOTE_CAP=2`), `0` Xids.

| Profile / Power | Slots / GPU KV | C=1 steps/s | `math_step` (best) | `prime` / `fib` | Fraser greedy / sampled | Quality Gates |
|---|---:|---:|---:|---:|---:|---|
| `r5` `speed` (`400 W`) | `246` / `208K` | `~134` | `304.7` | — | `235 / 208` | `KL 0.00706` |
| **`r6` `speed` (`400 W`)** | `240` / `156K` (`131K`) | **`156.2`** | **`348.5`** (`374.3`) | **`286.6 / 294.2`** | **`258.4 / 250.6`** (`280.8 / 266.5`) | **`KL 0.00670` (`97.53%`), Tools + Vision PASS** |
| `r5` `speed` (`600 W`) | `246` / `208K` | `~146` | `331.9` | `270.5 / 271.5` | `260.7 / 237.2` | — |
| **`r6` `speed` (`600 W`)** | `240` / `156K` (`131K`) | **`166.6`** | **`366.9`** (`371.1`) | **`290.6 / 311.0`** | **`278.1 / 277.6`** | — |
| `r5` `vram512k` (`400 W`) | `232` / `531K` | `~122` | `274.4` | — | `— / 226` | `KL 0.00837` |
| **`r6` `vram512k` (`400 W`)** | `220` / **`531K` (`524K`)** | **`137.8`** | **`305.5`** (`314.9`) | **`257.2 / 262.1`** | **`245.5 / 233.9`** | **`NIAH 268.7K` PASS (`77.6 s`)** |
| `r5` `vram512k` (`600 W`) | `232` / `531K` | `~136` | `307.4` | — | `— / 235` | — |
| **`r6` `vram512k` (`600 W`)** | `220` / **`531K` (`524K`)** | **`149.7`** | **`336.3`** (`336.8`) | **`262.6 / 282.8`** | **`259.3 / 255.5`** (`265.5 / 263.2`) | — |

## 3. 4× RTX 5090 BF16 Trunk Regression Check (`run-nemochonk-nano.sh`, `400 W` stock, `FAST_OPS=0`)

Core SM120 upgrades (`moe_w4a8 V5.4`, `gdp V2`, `p2p_ar V5`) accelerate the lossless 100% BF16 preset with zero regressions (`0` Xids):

| Preset (`400 W`, `k=2`, `1M` ctx) | GPU KV | C=1 steps/s | `math_step` | `prime` / `fib` | Fraser greedy / sampled |
|---|---:|---:|---:|---:|---:|
| `r4` / `r5` BF16 trunk | `1.09M` | `226.6` | `530.8` | `434.6 / 453.1` | `410.7 / 372.1` |
| **`r6` BF16 trunk** | **`1.11M`** | **`246.5`** (`+8.8%`) | **`590.2`** (`+11.2%`) | **`478.5 / 517.4`** (`+10.1% / +14.2%`) | **`454.8 / 423.9`** (`+10.7% / +13.9%`) |
