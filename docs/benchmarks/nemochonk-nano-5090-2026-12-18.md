# Benchmark Record — NemoChonk-Nano-95B-A7B-Preview (`sm_120`, 4× & 2× RTX 5090)

- **Date:** 2026-12-18
- **Model:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.94 GiB` checkpoint: `44.62 GiB` MXFP4 routed experts + `1.59 GiB` MTP experts + `12.57 GiB` BF16 trunk/embed/`lm_head`/vision + `0.15 GiB` FP32 block scales; 72 sublayers = 32 rank-3 Householder GDP + 8 DSA sparse-MQA + 28 latent MoE (`H_latent=768`, `E=512`, top-10, `N=4096`) + 4 dense FFNs, 3-stream Wide Residual `H=3072`, Pixtral vision, 3-token MTP)
- **Hardware:** 4× / 2× NVIDIA GeForce RTX 5090 (`sm_120`, 32 GiB GDDR7, `1.79 TB/s`/card, driver `610.57.04`, symmetric `4× x16` PCIe Gen5 with full P2P matrix via `rtx-p2p`, `400 W` power cap, TR PRO 9975WX, 246 GiB host RAM, RAID0 NVMe)
- **Image lineage:** `vllm-moet-sm120:nemochonk-nano-r1` → `r4` (`Dockerfile.sm120-nemochonk`) → `r5` (`ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5`, adding `Dockerfile.sm120-nemochonk-1gpu` with `kDecF2RowScales`/`kPfRowScales=128`; base `vllm/vllm-openai:nightly-5443de9e975463966b139b7d0432f074b3f0cfc2` + Mistral 5 fork `16916ca` + `mistral_common>=2.0.0rc1`)
- **Harness:** `tools/nemochonk_sm120/bench_nemochonk_nano.py` (`max_tokens=512`, `repeats=2..3`, Prometheus `/metrics` step-rate & MTP acceptance, cold prefill with unique random nonce to defeat prefix cache, `openai/gsm8k` test split `N=100`, NIAH passkey retrieval, structured Mistral tool call, 128×128 PNG Pixtral vision)

## 1. 4× RTX 5090 Progression (`TP=4`, 1M Context, Pixtral Vision, 400 W)

| Stage / Configuration | GPU KV (`1M` conc.) | C=1 steps/s | `math_step` | `prime_check` | `code_fib` | Fraser greedy | Fraser sampled (`t=1, min_p=0.005`) | C=4 agg | C=8 agg | C=16 agg | Cold PF `47K` | Cold PF `187K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock SM120 (`SERVED=0`, MXFP8 trunk, `k=3`) | `1.22M` (`1.17×`) | `102.1` (`9.79 ms`) | `246.0` | `225.3` | `243.8` | `190.1` | `179.5 / 187.6` | `583.6` | `860.0` | — | `18,887` | `13,372` |
| `r1` `SERVED=1` (MXFP8 trunk + `ZPLANE_BF16`, `k=3`) | `1.06M` (`1.02×`) | `169.1` (`5.91 ms`) | `421.2` | `389.8` | `357.6` | `342.9` | `311.5 / 324.2` | `768.8` | `1,081.6` | — | `19,641` | `14,003` |
| `r1` `SERVED=1` (MXFP8 trunk, `k=4`, `MAX_M=8`) | `1.06M` (`1.02×`) | `156.6` (`6.39 ms`) | `392.4` | `340.0` | `337.4` | `299.4` | `275.0 / 279.9` | `717.8` | `1,048.3` | — | — | — |
| `r2` (+ Fused MXFP8 Wide-Residual + hw PDL, `k=3`) | `1.06M` (`1.02×`) | `170.5` (`5.86 ms`) | `444.2` | `346.5` | `393.6` | `302.6` | `304.1 / 319.3` | `744.0` | `1,080.5` | — | **`19,776`** | **`14,070`** |
| `r2` + **100% BF16 trunk** (`ZPLANE_BF16=0`, `k=3`) | `1.09M` (`1.04×`) | `195.4` (`5.12 ms`) | `490.4` | `447.2` | `444.4` | `356.7` | `339.6 / 346.5` | `815.6` | `1,131.8` | — | `19,238` | `13,728` |
| **`r3/r4` Maxed (`bf16_gate` + `wk_weights` + FP32 AG, `k=3`)** | **`1.09M` (`1.04×`)** | **`207.7`** (`4.81 ms`) | `523.9` | **`463.4`** | **`461.2`** | **`414.6`** | **`371.0 / 375.2`** | `827.2` | `1,114.8` | — | `19,342` | `13,685` |
| **`r3/r4` Peak (`k=2`, `MAX_NUM_SEQS=16`)** | **`1.09M` (`1.04×`)** | **`226.6`** (`4.41 ms`) | **`530.8`** | `434.6` | `453.1` | `410.7` | `370.5 / 372.1` | **`848.4`** | **`1,146.3`** | **`1,391.9`** | — | — |
| `r5` (`nemochonk-nano-r5`, BF16 trunk, `k=3`) | `1.05M` (`1.00×`) | `207.1` (`4.83 ms`) | `503.9` | `442.9` | `440.1` | `372.3` | `374.1 / 401.9` | `824.6` | `1,108.3` | — | — | — |
| `r5` (`nemochonk-nano-r5`, BF16 trunk, `k=2`) | `1.07M` (`1.02×`) | **`226.6`** (`4.41 ms`) | `512.4` | `446.9` | **`457.0`** | `393.1` | `368.7 / 372.1` | `837.5` | **`1,147.8`** | — | — | — |

## 2. 2× RTX 5090 Progression (`TP=2`, `--language-model-only`, Full MTP on 64 GB VRAM, 400 W)

| Stage / Configuration | Weights / GPU | GPU KV (`max_len`) | C=1 steps/s | `math_step` | `prime_check` | `code_fib` | Fraser greedy | Fraser sampled (`t=1, min_p=0.005`) | C=4 agg | C=8 agg | Cold PF `47K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock SM120 (`SERVED=0`, MXFP8 trunk, `k=3`) | `27.9 GiB` | `57K` (`49K`) | `81.7` (`12.24 ms`) | `206.7` | `172.3` | `173.0` | `146.0` | `142.2 / 151.1` | `430.1` | — | `12,340` |
| `r4` `SERVED=1` (MXFP8 trunk + `nvfp4` draft, `k=3`) | `28.09 GiB` | **`93.1K`** (`65K`) | `126.8` (`7.89 ms`) | `323.3` | `265.1` | `267.2` | `229.9` | `227.3 / 228.1` | `517.7` | — | `12,831` |
| **`r4` `SERVED=1` (100% BF16 trunk, `k=3`)** | `28.39 GiB` | `57.3K` (`49K`) | `135.5` (`7.38 ms`) | `340.7` | `286.4` | `281.5` | `258.5` | `238.8 / 274.4` | `502.9` | — | **`13,447`** |
| **`r4` `SERVED=1` Peak (100% BF16 trunk, `k=2`)** | `28.39 GiB` | `57.3K` (`49K`) | **`153.8`** (`6.50 ms`) | **`392.9`** | **`310.1`** | `299.2` | `254.4` | **`271.7 / 275.6`** | `534.0` | — | — |
| `r5` (`nemochonk-nano-r5`, 100% BF16 trunk, `k=3`) | `28.39 GiB` | `57.3K` (`49K`) | `135.2` (`7.40 ms`) | `348.9` | `285.1` | `294.5` | `247.9` | `222.6 / 222.6` | **`547.8`** | `417.4`\* | — |
| `r5` (`nemochonk-nano-r5`, 100% BF16 trunk, `k=2`) | `28.39 GiB` | `60.0K` (`49K`) | `153.4` (`6.52 ms`) | `346.9`† | `294.1` | **`304.6`** | **`287.7`** | `265.8 / 275.6` | `527.6` | `458.5`\* | — |

*\*On 2× BF16 Preset A (`MAX_CUDAGRAPH_CAPTURE_SIZE=16`), `C=8` runs `8×(k+1) = 24/32 > 16` tokens in eager mode (while `C=4` stays CUDA-graphed). †Step rate on `r5` matches `r4` within `0.0–0.3%` across all four BF16 presets (`207.1 / 226.6 / 153.4 / 135.2 steps/s`, `0` Xids; `test_moe_w4a8_sm120.py` 7/7 PASS bit-exact `decode == prefill`, `res=3 / res=2` unchanged); `math_step` vs `fraser_greedy` tok/s deltas reflect per-run MTP acceptance variance (`2.26` vs `2.55 tok/step` on `math_step`, `1.88` vs `1.65` on `fraser_greedy`), not kernel slowdown. For `r5` EXL3 + `cubit` SASS + `trellis-kv` 1× and 2× Turbo numbers, see [`nemochonk-nano-95b-1x5090-2026-12-18.md`](nemochonk-nano-95b-1x5090-2026-12-18.md).*

## 3. Why `r3/r4` Gained +103%–122% Over Stock SM120 (`torch.profiler` Breakdown)

Profiling 47 C=1 decode steps of `r2` (`5.86 ms/step`, `127.4%` overlapped SM busy) pinpointed four Nano-specific bottlenecks absent or smaller on 422B Flash:

1. **`FlashInferCutlassMxfp8LinearKernel` + `MXFP8QuantizeSwizzledKernel` (`1.77 ms/step`, `22.7%` of GPU time):** 106 calls/step averaged `15.6 µs` on Nano's small `M=4` shapes versus `4.8 µs` for native SM120 cuBLAS BF16 (`nvjet_sm120_tst_mma_64x8x64`). Switching to `--quantization mistral_bf16_mxfp4_mxfp8_routed_experts` (serving the checkpoint's lossless BF16 trunk weights directly) recovered **`~0.75 ms/step`** (`170.5 → 195.4 steps/s`) with higher precision.
2. **`ZPLANE_BF16` crossover on Nano shapes (`39.0 ms / 47 steps`, `13.6 µs/call`):** Nano's `[2304, 3072]` trunk shards sit below the bandwidth crossover where Zero-Plane 12+4 beats SM120 cuBLAS; disabling `ZPLANE_BF16` while keeping `ZPLANE_LMHEAD=1` on the `403 MB` target `lm_head` both sped up decode and saved `~1 GiB/card` for the 1M KV pool.
3. **Three `r3` kernel wins (`195.4 → 207.7 steps/s`, `-0.31 ms/step`):**
   - `indexer.wk_weights_proj` (`9 calls/step × 27.5 µs = 248 µs/step` on Ampere `cutlass_80_wmma`) routed to `sm120_bf16_small_n_gemv` (`2.3 µs/call`, `-227 µs/step`).
   - `moe.gate` (`31 calls/step × 13.9 µs = 431 µs/step` reading 6 MB FP32 weights) switched to `sm120_bf16_gate_gemv_f32out` reading exact 3 MB BF16 checkpoint weights with identical FP32 accumulation (`2×` less HBM, `max_diff <= 3.05e-5`).
   - Target-verify FP32 logits All-Gather (`88.2 µs/step` on `ncclDevKernel_AllGather_RING`) routed through bit-exact `uint4` P2P All-Gather (`view(bfloat16)` → `allgather_bf16` → `view(float32)`).
4. **TP=2 64 GB VRAM unlock (`r4`):** Setting `MistralLarge5MTP` `embed_tokens=None` and `lm_head=None` before `load_eagle_model` aliases the target tensors eliminated a `1.50 GiB/card` transient OOM spike, fitting the full 95B model + MTP drafter into `28.09–28.39 GiB/card` on 2× RTX 5090 alongside native full-duplex TP=2 PDL P2P AR (`64/64` sizes bit-exact vs NCCL).

## 4. Quality & Reliability Certification

| Gate | 4× RTX 5090 (`r3/r4`, 100% BF16 trunk) | 2× RTX 5090 (`r4`, MXFP8 trunk) | 2× RTX 5090 (`r4`, 100% BF16 trunk) |
|---|---|---|---|
| **GSM8K (`openai/gsm8k` test, `N=100`)** | **`98/100` (`98.0%`)** @ C=16 (`1,527.9 agg tok/s`, `23.6 s`) | **`99/100` (`99.0%`)** @ C=8 (`769.5 agg tok/s`, miss `[12]`) | **`99/100` (`99.0%`)** @ C=8 (`843.4 agg tok/s`, miss `[12]`) |
| **Needle-in-a-Haystack** | **3/3 PASS**: `32K` (`1.83 s`), `131K` (`7.97 s`), `262K` (`20.57 s`) | **2/2 PASS**: `32K` (`3.11 s`), `49K` (`3.90 s`) | **2/2 PASS**: `32K` (`2.57 s`), `41K` (`3.75 s`) |
| **Tool Calling (`mistral` parser)** | **PASS** (`0.78 s`) | **PASS** (`0.34 s`) | **PASS** (`0.33 s`) |
| **Pixtral Vision (128×128 PNG)** | **PASS** (`0.25 s`, `'Red'`) | N/A (`--language-model-only`) | N/A (`--language-model-only`) |
| **Hardware stability (`dmesg`)** | **`0` NVRM Xids** (`275–286 W`, `45–47 °C` @ C=8 GSM8K) | **`0` NVRM Xids** | **`0` NVRM Xids** |
