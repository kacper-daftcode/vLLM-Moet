# NemoChonk-Flash-422B-A24B on 1×, 2× & 4× RTX PRO 6000 (`sm_120`) — EXL3 `7/6-bpw` + 277 `cubit` SASS + `sasskit` + TP=1/2 MoET Hybrid + 4-bit `trellis-kv` up to 1M Context (2026-12-19, updated 2026-12-21 `r13`)

Hardware: **1×, 2×, or 4× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120`, 400 W cap, GDDR7 `+5000` VF offset `16,501 MHz` in `r13`)** on a PCIe Gen5 NUMA node (AMD EPYC 9555 Zen 5 AVX-512 VNNI, 60 physical workers pinned on NUMA 1 for hybrid configurations, `~215 GiB` host RAM used by the single shared `206.39 GiB` MXFP4 store). Images: `vllm-moet-sm120:nemochonk-flash-r9` (initial baseline, 2026-12-19) → **`vllm-moet-sm120:nemochonk-flash-r13`** (5-wave campaign, 2026-12-21; `Dockerfile.sm120-nemochonk-flash-pro6000`).

**Full multimodal model preserved (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, 422B total / 24B active) — including Pixtral Vision (30 layers), full autoregressive MTP (`k=3` on 4×/2×, `k=2` on 1×), and 100% native lossless MXFP4 routed experts across all 37 MoE layers.**

---

## 1. EXL3 `7/6-bpw` Trunk Pack & Silicon Kernel Verification Gates

- **EXL3 sidecar pack (`NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6`, `12.833 GiB`):** Hessian-calibrated (`400/400` real activation `X^T X` Hessians across 28 diverse Wiki/C4/Code/Tech/Multilingual prefill chunks, 32×256 decode+MTP traces, and 16 Pixtral Vision images) across 627 linears:
  - **404 `K=7` trunk linears:** `mean proxy_err = 1.015e-5` (`max = 5.932e-5`).
  - **223 `K=6` Vision/`lm_head`/MTP linears:** `mean proxy_err = 1.948e-5` (`max = 2.605e-4`).
  - **9 standalone Muon FFN outliers kept in lossless BF16 (`+0.51 GiB` total):** `layers.{5,7,12,14,16,21,26}.shared_experts.w1`, `layers.3.ffn.ffn.w1`, and `mtp_linear`.
- **Silicon unit gates (`test_flash_kernels.py`, `0` errors):**
  - `moe_w4a8_sm120` TP=1 (`H=1536, N=7168`) & TP=2 (`H=1536, N=3584`): **6/6 bit-exact** decode == prefill (`max_diff = 0`).
  - `flash_hybrid_cuda.h2d_and_repack_slots_tp`: **3/3 100% bit-exact** (`TP1-pinned`, `TP2-r0-pinned`, `TP2-r1-fd`).
  - `libflash_tier.so` AVX-512 VNNI (60 Zen 5 threads) vs GPU W4A8 on real `11.16 MiB` Flash experts: **`cos = 1.000000` (`max_diff = 0.00195` = 1 BF16 ULP)**, `1-exp = 166.5 µs`, `4-exp = 365.1 µs`.
  - **All 22 `cubit` SM120 direct SASS `L2::evict_first` `K=7` cubins** (`K ∈ {640, 1280, 1536, 1792, 2048, 2560, 3584, 4096, 5632, 7168, 8192}` × `M ∈ {8, 16}`, incl. `5632 -> 30720`): `CUBIT_VERIFY=1` + `CUBIT_VERIFY_FLOW=1` (`0` hazards), **22/22 `cos = 1.000000`** on RTX PRO 6000 silicon.
  - `trellis_kv_smqa`: verified finite and exact across `num_heads ∈ {8, 16, 32}` (TP=4, 2, 1).

---

## 2. Certified Silicon Speed & Quality Summary (400 W cap, `0` Xids)

| Configuration | Load / VRAM | KV Pool | `math_step` | `prime` / `code_fib` | `fraser` greedy / sampled | C=4 / C=8 agg | Cold PF `5K / 32K / 128K` | Quality / KPI |
|---|---|---|---:|---:|---:|---:|---:|---|
| *Reference BF16 `-r8` (4×, 425 W)* | `~68 GiB` | `1.79M` (`1.70×` 1M) | `291.3` (`95.4` st/s) | `279.5 / 250.9` | `239.3 / 198.4` | `480.9 / 655.8` | `6.38K / 8.58K / 7.25K` | GSM8K `99/100` |
| **4× PRO 6000 Turbo (`fp8`, `k=3`)** | `23.2s` / `56.28 GiB` | **`3.65M`** (`3.48×` 1M) | **`345.4`** (`110.1` st/s, **`+15.4%`**) | **`270.7 / 284.4`** | **`228.0 / 229.0`** | **`523.9 / 645.6`** (`692` GSM8K) | `6.57K / 7.28K / 6.95K` | **`KL=0.00335`**, GSM8K **`98/100`**, 3/3 NIAH (`32K/131K/262K`), Vision `0.33s` + Tools `0.38s` PASS |
| **2× PRO 6000 Hybrid-Turbo (`fp8`, `SLOTS=384`, `k=3`)** | `22.9s` / `86.01 GiB` | **`493K`** (`393K` ctx) | **`208.3`** (`64.0` st/s) | **`157.4 / 166.4`** | **`135.2 / 135.2`** | **`224.5 / 323.5`** (`252` GSM8K) | `1.39K / 1.94K / 2.12K` | **`KL=0.00336`**, **GSM8K `99/100`**, **`hit=99.54%` (`21.6M` calls), `gpu_wait=0 µs`**, 2/2 NIAH (`32K/131K`), Vision + Tools PASS |
| **2× PRO 6000 Hybrid-Turbo (`1m`, Cold-RAM UVA, `k=3`)** | `22.9s` / `86.03 GiB` | **`1.36M`** (`1.30×` 1M) | **`165.4`** (`59.2` st/s) | **`148.1 / 157.9`** | **`126.3 / 120.6`** | — | — | **`KL=0.00360`**, **268K NIAH PASS** (`4.68 GiB` NUMA-1 UVA RAM/rank) |
| **1× PRO 6000 Hybrid (`vram512k`, `SLOTS=180`, `k=2`)** | `14.2s` / `88.03 GiB` | **`574K`** (`1.09×` 512K) | **`80.0`** (`28.4` st/s) | **`57.7 / 49.1`** | **`50.2 / 50.1`** | — | `533 / 679` (`b=2048`) | **`KL=0.00441`**, **2/2 NIAH (`32K/134K`) PASS**, `hit=90.2%`, `gpu_wait=19 µs`, Vision + Tools PASS |
| **1× PRO 6000 Hybrid (`speed`, FP8, `SLOTS=180`, `k=2`)** | `14.0s` / `88.04 GiB` | **`276K`** (`262K` ctx) | **`79.7`** (`28.6` st/s) | **`50.0 / 50.7`** | **`50.8 / 52.8`** | — | **`854 / 1,120`** (`b=4096`) | `hit=90.31%`, **`cpu_us=160`, `gpu_wait=6 µs`** |
| **1× PRO 6000 Hybrid (`1m`, Cold-RAM UVA, `k=2`)** | `14.1s` / `88.08 GiB` | **`1.22M`** (`1.16×` 1M) | **`63.3`** (`25.5` st/s) | **`46.4 / 48.1`** | **`44.0 / 51.6`** | — | — | **32K NIAH PASS** (`4.33 GiB` NUMA-1 UVA RAM, `gpu_wait=21 µs`) |

---

## 3. Held-Out KL Divergence vs Official BF16 (`nemochonk-r8`)

Measured across 485 held-out positions spanning Wikipedia, Python code, graduate mathematics, and systems prose (`kl_yardstick_flash.py`):

| Variant | True KL vs Official BF16 | Top-1 Agreement |
|---|---:|---:|
| **4× PRO 6000 Turbo (FP8 KV)** | **`0.00335`** | `96.49%` |
| **2× PRO 6000 Hybrid-Turbo (FP8 KV)** | **`0.00336`** | `96.29%` |
| **2× PRO 6000 Hybrid-Turbo (`trellis-kv` 1M UVA)** | **`0.00360`** | **`97.11%`** |
| **1× PRO 6000 Hybrid (`trellis-kv` 512K VRAM)** | **`0.00441`** | **`97.11%`** |

Zero NVRM Xids were observed in `dmesg` across all runs (`> 26M` hybrid routed expert calls on 2× and 1× plus full GSM8K/NIAH/Vision/Tools certification on 4×, 2×, and 1×).

---

## 4. Waves 1–5 SM120 Optimization Campaign (`r9` → `r13`, 2026-12-20..21)

Image: **`vllm-moet-sm120:nemochonk-flash-r13`** (`277` `cubit`-verified SM120 direct SASS cubins + `5` Gate 0+1+3 `sasskit`-patched `.so` binaries, `0` Xids, 400 W cap, GDDR7 `+5000` VF offset `16,501 MHz`).

### 4× RTX PRO 6000 Turbo Wave-by-Wave Progression (`8192/64`, MTP `k=3`, FP8 KV, `draft_lm_head_k4` — best results)

| Benchmark (4× RTX PRO 6000) | `r9` (baseline) | `r10` (Waves 1–2) | `r11` (Waves 1–3) | `r12` (Waves 1–4) | **`r13` (Waves 1–5, best)** | **Total (`r9` → `r13`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C=1 `math_step` (`steps/s`)** | `110.1` (`9.08 ms`) | `130.4` (`7.67 ms`) | `149.8` (`6.67 ms`) | `152.8` (`6.54 ms`) | **`153.7`** (pk `155.1`, `6.51 ms`) | **`+39.6%` (`-2.57 ms/step`)** |
| **C=1 `math_step` (`tok/s`)** | `345.4` | `380.9` | `484.7` | `489.9` | **`487.7`** | **`+41.2%`** |
| **C=1 `prime_check` / `code_fib`** | `270.7` / `284.4` | `336.8` / `315.1` | `369.4` / `375.6` | `388.7` / `407.1` | **`431.8`** / **`395.7`** | **`+59.5%`** / **`+39.1%`** |
| **C=1 `fraser_greedy` / `sampled`** | `228.0` / `229.0` | `254.8` / `262.6` | `316.3` / `302.8` | `322.5` / `302.6` | **`347.7`** / **`304.4`** | **`+52.5%`** / **`+32.9%`** |
| **C=4 concurrent (`agg tok/s`)** | `523.9` | `635.0` | `639.2` (`per-req 228.3`) | `632.4` (`per-req 217.2`) | **`686.7`** (`per-req 245.8`, `2.98s`) | **`+31.1%` (`+162.8 tok/s`)** |
| **C=8 concurrent (`agg tok/s`)** | `645.6` | `742.2` | `758.8` (`per-req 143.4`) | `758.1` (`per-req 141.8`) | **`769.5`** (`per-req 145.7`; **`885.5`** GSM8K) | **`+19.2%` (`+123.9 tok/s`)** |
| **Cold Prefill `7K` / `47K` / `187K`** | `6.57K` / `7.28K` / `6.95K` | `—` / `8.47K` / `—` | `—` / `8.50K` / `—` | `6.74K` / `8.52K` / `—` | **`6.75K`** / **`8.49K`** / **`7.51K`** | **`+16.6%` (`47K`)** |
| **Quality (`r13` certified)** | GSM8K `98/100`, `KL=0.00335` | `KL=0.00285` | `KL=0.00315` | `KL=0.00316` | **GSM8K `99/100`**, **`KL=0.00295`**, 3/3 NIAH (`32K/134K/269K`), Vision + Tools PASS | **0 Xids, identical miss `[12]` as BF16** |

*(Live A/B test of real-Hessian `draft_lm_head_k3.safetensors` raised `C=4` batch step rate to `268.5 steps/s`, but reduced MTP acceptance `-3..5%` -> `659.4` vs `686.7 tok/s` C=4 and `749.1` vs `769.5 tok/s` C=8; `draft_lm_head_k4.safetensors` remains the default.)*

### Full `nemochonk-flash-r13` Certified Matrix (4× Turbo, 4× Official BF16, 2× Hybrid-Turbo, 1× Hybrid — best results, 400 W cap, GDDR7 `+5000`, `0` Xids)

| Configuration | VRAM / card | KV Pool | C=1 `math` / `prime` / `code` | Fraser greedy / sampled | Multi-stream agg | Cold PF `47K` (`187K`) | Quality Gates (`r13` certified) |
|---|---:|---|---:|---:|---:|---:|---|
| **4× Turbo EXL3** (`fp8`, `k=3`) | `56.78 GiB` | `3.61M` (`3.44×` 1M) | **`487.7 / 431.8 / 395.7`** (`153.7` st/s) | **`347.7 / 304.4`** | **`686.7`** C=4 / **`769.5`** C=8 (`885.5` GSM8K) | **`8.49K`** (`7.51K`) | GSM8K **`99/100`**, `KL=0.00295`, 3/3 NIAH (`32K/134K/269K`), Vision `0.34s` + Tools `0.35s` PASS |
| **4× Official BF16** (`SERVED=1`, no EXL3, `k=3`) | `68.19 GiB` | `1.75M` (`1.67×` 1M) | **`355.4 / 328.1 / 285.4`** (`116.2` st/s) | **`241.9 / 244.2`** | **`571.2`** C=4 / **`772.0`** C=8 (`824.5` GSM8K) | **`8.62K`** (`7.41K`) | 100% BF16 trunk (`484` linears), GSM8K **`99/100`**, 3/3 NIAH (`32K/134K/269K`), Vision `0.34s` + Tools `0.37s` PASS |
| **2× Hybrid-Turbo** (`fp8`, `SLOTS=384`, `k=3`) | `86.88 GiB` | `503K` (`393K` ctx) | **`237.3 / 212.9 / 205.5`** (pk `81.3` st/s) | **`172.4 / 168.8`** | **`314.5`** C=4 / **`378.9`** C=8 (`283.8` GSM8K) | **`1.95K`** (`2.11K`) | GSM8K **`99/100`**, `KL=0.00311` (`code 100%`), `hit=99.63%` (`28.4M`, `gpu_wait=0 µs`), 2/2 NIAH (`32K/134K`), Vision `1.43s` + Tools `1.71s` PASS |
| **2× Hybrid-Turbo** (`1m`, Cold-RAM UVA, `k=3`) | `86.91 GiB` | `1.36M` (`1.30×` 1M) | **`239.0 / 177.2 / 204.4`** (`79.0` st/s) | **`156.6 / 160.4`** | **`290.6`** C=4 (`108.4`/req) | — | `KL=0.00331` (`top1 96.91%`), 2/2 NIAH (**`32K / 268.8K`**) PASS, `hit=99.47%` (`4.68 GiB` UVA RAM/rank) |
| **1× Hybrid** (`vram512k`, `SLOTS=180`, `k=2`, `b=2048`) | `88.75 GiB` | `574K` (`1.09×` 524K) | **`88.4 / 55.4 / 60.2`** (`34.0` st/s) | **`57.3 / 58.7`** | **`59.1`** C=2 (`52.6` GSM8K) | **`710`** (`544` @ 7K) | GSM8K **`99/100`**, `KL=0.00440` (`code 100%`), `hit=91.6%` (`20.0M`), 2/2 NIAH (`32K/134K`), Vision `2.28s` + Tools `3.71s` PASS |
| **1× Hybrid** (`speed`, FP8, `SLOTS=180`, `k=2`, `b=2048`) | `88.75 GiB` | `276K` (`262K` ctx) | **`92.3 / 56.3 / 54.5`** (`32.3` st/s) | **`61.9 / 58.0`** | **`55.1`** C=2 (`36.5`/req) | **`737`** | `KL=0.00341` (`top1 97.32%`) |
| **1× Hybrid** (`1m`, Cold-RAM UVA, `SLOTS=180`, `k=2`, `b=2048`) | `88.76 GiB` | `1.22M` (`1.16×` 1M) | **`89.5 / 56.3 / 54.7`** (`35.2` st/s) | **`55.1 / 58.2`** | **`52.6`** C=2 (`34.5`/req) | — | `KL=0.00401` (`code 100%`), **32.8K NIAH PASS**, `hit=91.1%` (`4.33 GiB` UVA RAM) |
