# Qwen4-35B-A3B (EXL3 `5.75-d7` + 4-bit `trellis-kv`) on 1× RTX 5090 (`sm_120`)

Serves `Qwen/Qwen4-35B-A3B` (35B MoE, 3B active, 30 GDN linear-attention + 10 QSA sparse-attention
layers, vision encoder, MTP3 draft, lossless BF16 PLE n-gram table) on a single 32 GB GeForce
RTX 5090 — from 262K context in VRAM up to **native 1M context on a 64 GB RAM workstation** via
NUMA-local Cold-RAM 4-bit [`trellis-kv`](https://github.com/kacper-daftcode/trellis-kv) UVA.

- **Agent recipe:** [`recipes/qwen4-35b-exl3-1x5090.md`](../recipes/qwen4-35b-exl3-1x5090.md)
- **Code, conversion & kernels:** [`tools/qwen4_sm120/README.md`](../tools/qwen4_sm120/README.md)
- **Silicon record (600 W OC & 16K–1M prefill):** [`docs/benchmarks/qwen4-35b-a3b-rtx5090-600w-2026-12-06.md`](benchmarks/qwen4-35b-a3b-rtx5090-600w-2026-12-06.md)

## Architecture & SM120 Kernels

| component | path | switch | what it does |
|---|---|---|---|
| Cubit SM120 direct SASS `L2::evict_first` MoE | `tools/qwen4_sm120/sass/`, `exl3_vllm/qwen4_exl3_sm120.cu` | `VLLM_MOET_QWEN4_SASS_MOE=1` | Direct `cubit` SASS (`uk{5,6}_m8w_wk8`, `dk{5,6}_m8g`, `.regcount 64`, `UR6:UR7=0x12f00000` weight `LDGSTS.E.BYPASS.128`) + register-cached `stage_in`/`act` + 8-warp deterministic BF16 `gather_out` |
| SM120 `HMMA.16816` EXL3 dense (`K=6/7`) | `tools/qwen4_sm120/sass/gen_exl3_dense_k7.py`, `exl3_vllm/` | `VLLM_MOET_QWEN4_SM120_DENSE=1`, `VLLM_MOET_QWEN4_SASS_DENSE_K7=1` | Fused multi-shard BF16-native EXL3 dense with `L2::evict_first` (`-r2` cubins rebuilt on `cubit cr7` with `K7_HOIST_UR=1`, 0 bit diffs; zero BF16↔FP16 casts, zero `torch.cat`) |
| Zero-reg `LDG.E.NA.128` BF16 warp-GEMV | `tools/qwen4_sm120/exl3_vllm/qwen4_exl3_sm120.cu` | `VLLM_MOET_QWEN4_SM120_BF16=1` | Replaces `cutlass_80_wmma` / `gemvx` on tiny/skinny unquantized BF16 projections (`mlp.gate`, `in_proj_ba`, `shared_expert_gate`, hyper-connection mix) |
| 4-bit L=12 `trellis-kv` QSA + Cold-RAM UVA | `tools/qwen4_sm120/trellis_kv_qsa/`, `patch_qsa_trellis_kv.py` | `--kv-cache-dtype trellis`, `TRELLIS_CPU_RAM=1`, `HOST_2M_PTE=uvm\|vmm\|off` (`uvm` default in `-r2`) | Single-launch 36 KB fused-SMEM K+V Viterbi encoder (0 global scratch, 132 B/vec = 5.16 KiB/tok) + GQA-8 sparse paged attention + 2-stage dedup & `uint4` burst-gather over NUMA-local pinned Host RAM UVA |
| Exact-mmap lossless BF16 PLE | `tools/qwen4_sm120/trellis_kv_qsa/`, `patch_qsa_trellis_kv.py` | `VLLM_PLE_CPU_OFFLOAD=1`, `VLLM_QWEN4_PLE_EXACT_MMAP=1` | Pins the 38.15 GiB BF16 PLE n-gram table via exact NUMA-local `mmap` + `cudaHostRegister`, saving 25.85 GiB over PyTorch power-of-two rounding so 1M context fits on 64 GB RAM PCs |

## Quality Gate (4K held-out Python code vs BF16 teacher, 95% block-bootstrap CI)

| configuration | KL ↓ | ΔKL vs FP8 + NVFP4 KV | top-1 ↑ | verdict |
|---|---:|---:|---:|---|
| Official `Qwen4-35B-A3B-FP8` + BF16 KV | `0.01190` | `−0.00269` | `97.27%` | ref |
| Official `Qwen4-35B-A3B-FP8` + native QAT NVFP4 KV | `0.01459` | `0.00000` | `96.83%` | FAIL vs FP8+BF16 |
| `EXL3 5.75-d7` + BF16 KV | `0.01050` | `−0.00409` | `97.17%` | **PASS** |
| **`EXL3 5.75-d7` + `trellis-kv` (132 B/vec, served)** | **`0.01184`** | **`−0.00275` (−19%)** | **`96.88%`** | **PASS / BETTER** |

Pure KV A/B on BF16 weights: `trellis-kv` (`KL = 0.00385`, 132 B/vec) achieves **2.22× lower KL**
than Qwen4's own QAT-trained NVFP4 KV (`KL = 0.00853`, 144 B/vec) at 8.3% less KV VRAM.

## Headline Benchmarks on 1× RTX 5090 (`5.75-d7` + `trellis-kv` + MTP3 + ViT)

| workload | 400 W stock | **600 W OC (`+300` SM / `+6000` GDDR7)** |
|---|---:|---:|
| C=1 decode (code, MTP3) | `360–368 tok/s` | **`391.5–393.2` med (`404.3` peak)** |
| C=4 / C=8 concurrent (code, MTP3) | `857–900` / `1,152–1,174 tok/s` | **`947–958` / `1,307.5` avg (`1,320.8` peak)** |
| 208K needle cold prefill (in-VRAM mode) | `3,849 tok/s` (PASS) | — |
| 272K / 512K / 1M Cold-RAM prefill (needle PASS) | `2,650` / `2,440` / `2,432 tok/s` | **`2,881` / `2,798` / `2,727 tok/s`** (`366.2 s` @ 1M) |
| 272K / 512K / 1M Cold-RAM cached decode | `243` / `120 e2e` / `164 e2e tok/s` | **`285.8` / `270.7` / `257.6 tok/s`** pure dec |
| KV pool (`TRELLIS_CPU_RAM=1`, `max_model_len=1M`) | `1.17M` (64 GB RAM) / `3.93M` (≥128 GB RAM) | same (`C=8 @ 268K` = `2.15M` tok, 8/8 PASS, 0 Xids) |
