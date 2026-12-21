# Benchmark Records

Silicon measurement records for every line in vLLM-Moet, grouped by line with the latest record
first. Existing file paths are kept stable so external links never break.

## NemoChonk-Flash-422B-A24B & NemoChonk-Nano-95B-A7B (Mistral 5, `sm_120`)

- **Flash 4× RTX 5090 MoET Hybrid (`-r14`, 2026-12-21, 4× RTX 5090 32 GB):** [`nemochonk-flash-422b-4x5090-2026-12-21.md`](nemochonk-flash-422b-4x5090-2026-12-21.md) — TP=4 MoET Hybrid (`SLOTS=200/192`, `MTP_SLOTS=400`, 4× sharded zero-sync H2D repack `-402 MiB/card`, Dual-Stream Hybrid Overlap `+25.2%`, 170-SM wave-cliff fixes, 0-spill 8-bit `vpdpbusd` Zen 5 CPU tier `-38%..-42%`): **`fp8`** `180.3` (`211.6`, peak `247.8` @ `SLOTS=212`) @ `400 W` / **`196.3 tok/s`** @ `600 W OC`, `195.7` C=8, `1,017–1,057` PF, **GSM8K `99/100`**, **`KL=0.00383`** (`97.32%`), 3/3 NIAH to `246K`, Vision+OCR+Tools PASS; **`vram512k`** (`586K` VRAM KV) `148.9 / 176.8 tok/s`, `KL=0.00498`, `262K` NIAH PASS; **`1m`** (`1.22M` UVA KV) `158.1 / 172.1 tok/s`, `KL=0.00442`, `0` Xids.
- **Nano (`-r6`, 2026-12-21, 1×, 2× & 4× RTX 5090):** [`nemochonk-nano-95b-r6-2026-12-21.md`](nemochonk-nano-95b-r6-2026-12-21.md) — Waves 1–5 SM120 campaign (`135` `cubit` SASS cubins incl. 1-launch `ol1_k6`, `.regcount 48` `fe2r48`, `draft_lm_head_k3`, zero-SMEM 256-bit HMMA `sm120_nano_latent_proj`, Indexer Mega V3, `moe_w4a8` V5.4, Zen 5 512-bit tier V3): **2×5090 Turbo** `747.9` (`600 W`) / `698.2 tok/s` (`400 W`, `299 st/s`), `1,253` C=8, `17.5K` PF, GSM8K `98/100`, `KL=0.00679` / `0.00808`, 3/3 NIAH to `252K` + `268K` `trellis-kv` PASS; **1×5090 Hybrid** `366.9` (`600 W`) / `348.5 tok/s` (`best 374.3`, `400 W`), `531K` VRAM `336.3 tok/s` + `268K` NIAH PASS, `KL=0.00670`; **4×5090 BF16** `590.2 tok/s` (`+11.2%`, `246.5 st/s`, `1.11M` KV), `0` Xids.
- **Flash Turbo / Hybrid (`-r13`, 2026-12-21, 1×, 2× & 4× RTX PRO 6000):** [`nemochonk-flash-422b-pro6000-2026-12-19.md`](nemochonk-flash-422b-pro6000-2026-12-19.md) — EXL3 `7/6-bpw` trunk + 277 `cubit` SM120 SASS cubins + `sasskit` 5-SO patch + native MXFP4 experts: **4×** `153.4 steps/s`, `324–447 tok/s` C=1, `770 tok/s` C=8, `8.45K` PF, 1M ctx / `3.61M` FP8 KV; **2× Hybrid-Turbo** (`384/512` experts per layer on the GPUs, `99.5%` hit) `145–175 tok/s` C=1, 1M ctx in Cold-RAM UVA; **1× Hybrid** `50–86 tok/s` C=1; `KL = 0.0032–0.0049` vs BF16.
- **Nano 1× RTX 5090 MoET Hybrid (`-s2`, 2026-12-18):** [`nemochonk-nano-95b-1x5090-2026-12-18.md`](nemochonk-nano-95b-1x5090-2026-12-18.md) — **1× 32 GB RTX 5090** + `>= 64 GiB` RAM, 100% lossless native MXFP4 routed experts + `shortcut_moe` async AVX-512 VNNI + EXL3 `7/6-bpw` trunk w/ `cubit` SM120 direct SASS `L2::evict_first` (`regcount=64`, 4 CTA/SM, `1.38–1.55×`) + zero-VRAM UVA embed + 4-bit L=12 `trellis-kv` (**`331.9 tok/s`** `math` / **`271.5`** `code` @ 600 W, **`304.7`** @ the 400 W cap, **`294.9`** 14t Ryzen 9950X sim, **`530K` VRAM** 4/4 NIAH PASS, **`1.09M` Cold-RAM UVA** **1M NIAH PASS**, **GSM8K `99/100`**, Pixtral Vision OCR + Tools PASS, `0` Xids)
- **Nano (`-r4`, 2026-12-18, 4× & 2× RTX 5090):** [`nemochonk-nano-5090-2026-12-18.md`](nemochonk-nano-5090-2026-12-18.md) — native SM120 100% BF16 trunk + multi-width `H=3072/768` TP=4 & TP=2 PDL P2P AR + fused Wide-Residual + `bf16_gate_gemv_f32out` + `indexer.wk_weights_proj` GEMV + FP32 P2P All-Gather + zero-VRAM MTP placeholders (**4×5090:** `207.7–226.6 steps/s`, `415–531 tok/s` C=1, `1,392` C=16, `19.8K` PF, `1M ctx` / `1.09M` KV + vision; **2×5090:** `153.8 steps/s`, `392.9 tok/s` C=1, **GSM8K `99/100`**, `0` Xids)
- **Flash (`-r8`, 2026-12-18, 4× RTX PRO 6000):** [`nemochonk-sm120-2026-12-18.md`](nemochonk-sm120-2026-12-18.md) — native SM120 W4A8 MoE + GDP + P2P-Wide + 0-SM `CE-ALT` + Zero-Plane 12+4 + lossless `nvfp4` draft `lm_head` + `sasskit` 5-SO patch (`95.4 steps/s`, `251–307 tok/s` C=1, `656 tok/s` C=8, `8.58K` PF, `1M ctx` / `1.79M` GPU KV, **GSM8K `99/100`**, 3/3 NIAH to `250K`, `0` Xids)

## DeepSeek-V4.1-Flash Native (4× RTX PRO 6000, `sm_120`)

- **Latest / Served GHCR (`-r43` + `DeepSeek-V4.1-Flash-1214`, 2026-12-14):** [`brrr-dsv41-2026-12-14.md`](brrr-dsv41-2026-12-14.md) — unmodified BRRR on `-1214` (`895 p1 / 859 p50` C=1 [`907/901` isolated], **`2,184 / 2,160 / 2,078`** C=8, `36.3K` 65K×8 PP) & [`dsv41-sm120-r43-1214-2026-12-14.md`](dsv41-sm120-r43-1214-2026-12-14.md) — repaired 0-`CCTL.IVALL` `fc2` `.text`s, GSM8K-200 **`198/200` (`99.0%`)**, 6/6 needle to 400K, `C=8` `1,196.8 tok/s` (`+10.0%`), `0.05212 steps/s/MHz` (`+2.18%/MHz`)
- [`dsv41-sm120-p2p-m256-2026-12-08.md`](dsv41-sm120-p2p-m256-2026-12-08.md) — opt-in `M_MAX=256` Wave-2 `twoshot` TP4 AR 4-boot ABBA (`+2.00%` steady / `+1.46%` batch C=32 = `2,997 tok/s`, `+1.12%` C=24, `5.12M` GPU KV, `20/20` bit-exact)
- [`dsv41-sm120-twoshot-w2-2026-12-08.md`](dsv41-sm120-twoshot-w2-2026-12-08.md) — `-r40` candidate Wave-2 `twoshot` TP4 AR 4-boot ABBA (`+2.76%` batch / `+2.67%` steady C=4/8/16, `+3.02%` C=8, `−1.15%` 20K PF, `20/20` bit-exact)
- [`brrr-dsv41-2026-12-06.md`](brrr-dsv41-2026-12-06.md) — `-r39` (`-1017`) + ReBAR 128 GiB Fraser Best-of-20 (`830.3 tok/s`) & BRRR (`887 p1 / 865 p50`, `36.4K` PP, `2,095` C=8)
- [`dsv41-sm120-r39-2026-12-06.md`](dsv41-sm120-r39-2026-12-06.md) — `-r39` bit-exact L4B `WOA_FUSED_V3C` 4-boot ABBA + reference host verification
- [`dsv41-sm120-r38-2026-12-06.md`](dsv41-sm120-r38-2026-12-06.md) — `-r38` Custom SASS Wave-2 Mega-Stack (`sparse_mla_prefill_v46`, `fc1_m16_n32`, L3 zero-MOV)
- [`dsv41-sm120-r37-2026-12-04.md`](dsv41-sm120-r37-2026-12-04.md) — `-r37` Mega-Stack (`v45`, `skip_neg=auto`, 2 MiB Engram PTEs, GDDR7 VMM compression)
- [`dsv41-sm120-r36-2026-12-04.md`](dsv41-sm120-r36-2026-12-04.md) — `-r36` `ce_comm_v2` ring collectives & fused `wo_a` quant
- [`dsv41-sm120-r35-2026-12-04.md`](dsv41-sm120-r35-2026-12-04.md) — `-r35` `fc1_BrP_w1_ur4_ef` + `fc2_Nl2r` twins, PDL & Fraser Best-of-20 (`794.3 tok/s`)
- [`dsv41-sm120-max2-2026-12-03.md`](dsv41-sm120-max2-2026-12-03.md) — `sparse_mla_prefill_v44`, quadrant overlap probes & full-frame `cubit` schedules
- [`dsv41-sm120-stage-2026-11-13.md`](dsv41-sm120-stage-2026-11-13.md) — staged decode & prefill step breakdown
- [`dsv41-sm120-r33-2026-11-12.md`](dsv41-sm120-r33-2026-11-12.md) — `-r33` bit-exactness, GSM8K-200, needle & multimodal gate
- [`dsv41-sm120-r32-2026-11-11.md`](dsv41-sm120-r32-2026-11-11.md) — `-r32` runtime A/B keys & idle freeze
- [`sparse-mla-prefill-cubins-2026-11-11.md`](sparse-mla-prefill-cubins-2026-11-11.md) — `cubit`-assembled sparse-MLA prefill cubin lineage (`v41`..`v43c`)
- [`sparse-mla-prefill-v43c-2026-11-10.md`](sparse-mla-prefill-v43c-2026-11-10.md) — `v43c` store-WAR fix & `CUBIT_DEP_VERIFY`
- [`dsv41-sm120-steps-2026-11-10.md`](dsv41-sm120-steps-2026-11-10.md) — per-step isolation & CPU governor effect
- [`brrr-dsv41-2026-11-03.md`](brrr-dsv41-2026-11-03.md) — earlier `-r23` BRRR record
- [`brrr-dsv41-2026-10-28.md`](brrr-dsv41-2026-10-28.md) — initial BRRR baseline
- [`dsv41-sm120-vs-0xsero-2026-09-19.md`](dsv41-sm120-vs-0xsero-2026-09-19.md) — early head-to-head comparison

## DeepSeek-V4.1-Flash MoET Hybrid (1–4× RTX 5090 / 1–2× PRO 6000)

- **Latest (2026-11-04):** [`moet-hybrid-4x5090-2026-11-04.md`](moet-hybrid-4x5090-2026-11-04.md) — full 1–4× 5090 & 1–2× PRO 6000 matrix across 128–512 GB RAM/NVMe tiers, 30-min soak & BRRR

## GLM-5.3 EXL3 (`3.08` / `3.24 bpw`, 4× & 8× RTX PRO 6000)

- **Latest (2026-12-05):** [`glm53-exl3-sm120-2026-12-05-4x750k.md`](glm53-exl3-sm120-2026-12-05-4x750k.md) — `Exl3Arena` 128 MiB slabs & 4× 750K context (`839K` GPU KV, 3/3 needle @ 750K)
- [`glm53-exl3-sm120-2026-12-04-3.08.md`](glm53-exl3-sm120-2026-12-04-3.08.md) — per-expert mixed `EXL3 3.08 bpw` 4× & 8× silicon record
- [`glm53-exl3-sm120-2026-12-04.md`](glm53-exl3-sm120-2026-12-04.md) — `m8_l2ef` `L2::evict_first` decode cubins & 4×/8× paired A/B
- [`glm53-exl3-sm120-2026-12-03.md`](glm53-exl3-sm120-2026-12-03.md) — `x4c-ws8-v3` warp-specialized SASS, deterministic `x4c_out` & single-mmap offload
- [`glm53-flash-stock-2026-10-26.md`](glm53-flash-stock-2026-10-26.md) — GLM-5.3-Flash stock reference

## Qwen4-35B-A3B EXL3 `5.75-d7` + 4-bit `trellis-kv` (1× RTX 5090)

- **Latest (2026-12-06):** [`qwen4-35b-a3b-rtx5090-600w-2026-12-06.md`](qwen4-35b-a3b-rtx5090-600w-2026-12-06.md) — 600 W `+300/+6000` OC sweep, ECC-retry check & 16K–1M Cold-RAM prefill/decode scaling

## Inkling-2-Small (594B MoE, 4× RTX PRO 6000)

- **Latest (2026-11-13):** [`inkling2-sm120-2026-11-13.md`](inkling2-sm120-2026-11-13.md) — `sm_100` → `sm_120` bring-up, MXFP6 `e2m3` quality/speed & DSpark concurrency sweep

## Kimi-K3.1-Pro (8× B300 HGX, `sm_103a`)

- **Latest (2026-11-04):** [`k31-b300-2026-11-04.md`](k31-b300-2026-11-04.md) — 148-SM `latency_specialized` unlock (`252 vs 143 tok/s`), k sweep & profiler breakdown

## Archived: 2-bit v0.24.0 Line & Early Studies

- [`v2026.08.28-x4-prefill.md`](v2026.08.28-x4-prefill.md) · [`v2026.07.31-quality.md`](v2026.07.31-quality.md) · [`v2026.07.30-quality.md`](v2026.07.30-quality.md) · [`v2026.07.27-quality.md`](v2026.07.27-quality.md) · [`v2026.07.17-quality.md`](v2026.07.17-quality.md) · [`baseline-2026-07-10.md`](baseline-2026-07-10.md) · [`dcp-collectives-2026-07-13.md`](dcp-collectives-2026-07-13.md) · [`mtp-acceptance-depth-2026-07-13.md`](mtp-acceptance-depth-2026-07-13.md)
