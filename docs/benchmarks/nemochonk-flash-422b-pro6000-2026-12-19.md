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

### 4× RTX PRO 6000 Turbo Wave-by-Wave Progression (`8192/64`, MTP `k=3`, FP8 KV, `draft_lm_head_k4`)

| Benchmark (4× RTX PRO 6000) | `r9` (baseline) | `r10` (Waves 1–2) | `r11` (Waves 1–3) | `r12` (Waves 1–4) | **`r13` (Waves 1–5)** | **Total (`r9` → `r13`)** |
|---|---:|---:|---:|---:|---:|---:|
| **C=1 `math_step` (`steps/s`)** | `110.1` (`9.08 ms`) | `130.4` (`7.67 ms`) | `149.8` (`6.67 ms`) | `152.8` (`6.54 ms`) | **`153.1–153.4`** (`6.52 ms`) | **`+39.3%` (`-2.56 ms/step`)** |
| **C=1 `math_step` (`tok/s`)** | `345.1` | `380.9` | `481.3` (best `484.7`) | `476.1` (best `489.9`) | **`446.5–449.5`** (best `487.7`) | **`+30..41%`** |
| **C=1 `prime_check` / `code_fib`** | `270.6` / `284.3` | `336.8` / `315.1` | `369.4` / `375.6` | `388.7` / `407.1` | **`388.1–429.7`** / **`380.3`** (best `431.8` / `395.7`) | **`+43..59%`** / **`+34..43%`** |
| **C=1 `fraser_greedy` / `sampled`** | `228.0` / `227.9` | `254.8` / `262.6` | `316.3` / `302.8` | `322.5` / `302.6` | **`323.6–332.4`** (best `347.7`) / **`294.0`** | **`+42..46%`** / **`+29%`** |
| **C=4 concurrent (`agg tok/s`)** | `523.9` | `635.0` | `639.2` (`per-req 228.3`) | `632.4` (`per-req 217.2`) | **`686.7`** (`per-req 245.8`, `2.98s`) | **`+31.1%` (`+162.8 tok/s`)** |
| **C=8 concurrent (`agg tok/s`)** | `645.6` | `742.2` | `758.8` (`per-req 143.4`) | `758.1` (`per-req 141.8`) | **`769.5`** (`per-req 145.7`, `300.4` st/s) | **`+19.2%` (`+123.9 tok/s`)** |
| **Cold Prefill `5K` / `32K` (`tok/s`)** | `6.57K` / `7.28K` | `—` / `8.47K` | `—` / `8.50K` | `6.74K` / `8.52K` | **`6.75K`** (`1.09s`) / **`8.45K`** (`5.54s`) | **`+16.1%` (`+1,170 tok/s`)** |
| **KL vs BF16 (`485 tok`)** | `0.00335` | `0.00285` | `0.00315–0.00331` | `0.00316` | **`0.00322–0.00388`** (`top1 97.1–98.1%`, `code 100%`) | **0 Xids, NIAH 32K (`4.02s`) + Tools (`0.34s`) PASS** |

*(Live A/B test of real-Hessian `draft_lm_head_k3.safetensors` raised `C=4` batch step rate to `268.5 steps/s`, but reduced MTP acceptance `-3..5%` -> `659.4` vs `686.7 tok/s` C=4 and `749.1` vs `769.5 tok/s` C=8; `draft_lm_head_k4.safetensors` remains the default.)*

### 2× Hybrid-Turbo & 1× Hybrid (`nemochonk-flash-r13` vs `r9`)

| Configuration | `r9` C=1 `math_step` | **`r13` C=1 `math_step`** | Other `r13` Metrics | `r13` KL vs BF16 (`485 tok`) |
|---|---:|---:|---|---|
| **2× PRO 6000 Hybrid-Turbo (`fp8`, `SLOTS=384`, `k=3`)** | `208.3 tok/s` | **median `173.4`, best `237.3 tok/s`** | `code_fib` `175.2`, `prime_check` `144.9`, `fraser` `146.3 / 146.8 tok/s` (`56–76` st/s across the workloads), **C=4 `agg = 233.8 tok/s`**, Tools PASS | `KL = 0.00349`, `top1 = 97.11%` (`code 99.36%`) |
| **1× PRO 6000 Hybrid (`vram512k`, `SLOTS=180`, `k=2`)** | `80.0 tok/s` | **`86.0` (`+7.5%`; best `88.4 tok/s`, `33.0` st/s)** | `fraser` `54.0 / 54.6 tok/s`, Tools PASS | `KL = 0.00486`, `top1 = 97.73%` (`code 100.00%`) |
