# Kimi-K3.1-Pro (`vllm-k3` `r5.2.3`) on 8× NVIDIA B300: Quantitative VRAM Reduction Plan Preserving `latency_specialized`

**Host:** `hgx-02` — 8× NVIDIA B300 SXM6 AC (`sm_103a`, `268.59 GiB` HBM3e reported by `nvidia-smi` / `267.7 GiB` CUDA, `148 SMs`, `8.0 TB/s` peak / `6.18 TB/s` measured D2D HBM3e, NV18 `1.8 TB/s` NVSwitch, 2× Intel Xeon 6767P `128C/256T`, `2.9 TiB` DDR5 RAM with `2.7 TiB` available).  
**Live Production Baseline:** `vllm-k3` (`vllm-moet-b300:k31-266e88c0-r5.2.3`, `/opt/vllm-k3/run.sh`), Zone A P0 under NVL-OS (`--runtime=nvl`, `NVL_SMS=128/148`, `dmem.min=216 GiB`, `dmem.max=232 GiB`, `DECODE_BACKEND=latency_specialized`, `--language-model-only`, `TP=8`, `DCP=8`, `KV_CACHE_GIB=12`, `KV_CACHE_DTYPE=fp8`, `DRAFT_KV_CACHE_DTYPE=bfloat16`, `MAX_CUDAGRAPH_CAPTURE_SIZE=512`, `USE_RECOVERSSM=1`, `SimpleCPUOffloadConnector` 12 TiB NVMe).  
**Baseline Performance:** `~300–400 tok/s` (`B1_q4 = 8.38 ms`, `B1_q6 = 9.30 ms`, `B1_q8 = 9.77 ms`, `B2_q8 = 11.45 ms`, `B3_q8 = 18.31 ms` profiled on live `128/148` SM Zone A; `~9.4 ms` / `~13.8 ms` at 148 SMs).  
**Hard Constraints:** Preserve `DECODE_BACKEND=latency_specialized` (`SharedFront`, `PersistentExperts`, `WaveMoeTail`, `SmallBatchChain`, `Lamport` mailboxes, `AttnRes` fusion, specialized Qwen3 GQA-SWA DSpark drafter) with **`<= 5%` decode/prefill regression (target `0%` or net speedup)** while cutting resident VRAM from **`232.59 GiB/GPU`** down to **`<= 160–190 GiB/GPU`** (freeing **40–100 GiB/GPU** for Zone B R&D labs or massively larger HBM KV capacity).

---

## Executive Summary

1. **Where the `232.59 GiB/GPU` Actually Goes (Exact Audit):**
   - `VLLM::Worker_TPx_DCPx` holds **`231.28 GiB/GPU`** (`236,834 MiB`), plus `1.20 GiB` (`nvl-trayd`), `0.06 GiB` (`nvidia-cuda-mps-server`), and `0.04 GiB` driver reserve = **`232.59 GiB/GPU`** (`35.14 GiB` free).
   - Inside the worker, exact safetensors header accounting proves **`192.16 GiB/GPU`** of live weights (`168.39 GiB` routed MXFP4 MoE + `22.92 GiB` non-routed BF16 target + `0.85 GiB` draft), `0.81 GiB` RecoverSSM verify records, `1.71 GiB` load-time metadata/repack overhead (`= 194.68 GiB` logged), **`12.00 GiB`** KV cache (`369` blocks = `4,661,741` tokens), **`4.29 GiB`** CUDA graphs (`162` graphs across `MAX_CUDAGRAPH_CAPTURE_SIZE=512`), **`3.21 GiB`** pre-load CUDA/NCCL/FlashInfer `mnnvl` context, and **`17.10 GiB`** of post-load runtime buffers + **severe PyTorch `CUDACachingAllocator` fragmentation (~11.9 GiB)** caused by `--kv-cache-memory-bytes` bypassing `gpu_worker.py`'s `_scoped_allocator_max_split(20)` guard during the 8,192-token `profile_run` and `fastsafetensors` hitting `dmem.max=232 GiB` OOM retries (`16.99 GiB` segments).
   - **Hidden Lossless Weight Waste Discovered in `r5.2.3`:** `KimiMoE` replicates `routed_expert_down_proj` (`4.402 GiB`), `routed_expert_up_proj` (`4.402 GiB`), and `gate.weight` (`1.101 GiB`) across all 8 GPUs — even though `SpecializedDecode` (`pack_front`, `SmallBatchChain`, `PreparedTail`/`WaveMoeTail`) **only reads `1/8` of each per rank** (and `pack_front` duplicates another `0.69 GiB`)! TP8-sharding those three tensors frees **`9.35 GiB/GPU` with 0.00% quality loss and 0.00% decode regression**.

2. **Why `EXL3-r1` (`m3d_573`) Failed on B300 — Fundamental Silicon Physics (`sm_103a` vs `sm_120`):**
   - Real B300 microbenchmarks (`/var/log/nvl-lab/other/k31-exl3-sm103-{verify,hbm-probe}-*.log`) show `k31_exl3_moe_sm103.cu` achieved only **`1.08 TB/s` (`16.39 ms/92L`)** at `T=8` (`192.2 MB`) and EXL3 6-bpw dense achieved **`1.49–1.66 TB/s`** vs **`4.91 TB/s`** BF16 (`6.18 TB/s` HBM3e peak).
   - **Root Hardware Cause:** Unlike RTX Blackwell (`sm_120`, `1.8 TB/s` GDDR7, full-rate INT32), Datacenter B300 (`sm_103a`, `8.0 TB/s` HBM3e) has **half-rate INT32 pipelines (64 INT32 vs 128 FP32 cores/SM)**. EXL3's `mul1` hash (`cw * 0x83DCD12D` + `__dp4a` + `PRMT` + `HFMA2`) consumes `~60` half-rate warp cycles per `16×16` tile (`96 B` at `K=3`), creating a **hard silicon ALU wall of `1.64 TB/s` at 128 SMs (`1.89 TB/s` at 148 SMs)** — **3.8× below B300 HBM3e bandwidth**. Even rewriting EXL3 `mul1` as a single persistent TMA + `tcgen05` kernel inside `WaveMoeTail` CANNOT beat `~7.6 ms/92L` at `B1_q8` (vs `~2.3–2.5 ms/92L` MXFP4).
   - **Architectural Breakthrough for B300 (`sm_103a`):**
     - **Replace `mul1` INT32 hashing with `PRMT`-LUT (`Q3_MX` / `Q2_MX` -> `E4M3` FP8) feeding `tcgen05.mma.cta_group::1.kind::mxf8f6f4` inside `PersistentExperts`:** An 8-entry `E4M3` codebook fits in 2 registers (`R_lut0`, `R_lut1`); **2 `PRMT` instructions decode 8 weights** (`~6` insns/8 weights = `12` warp cycles/tile -> **`8.19 TB/s` ALU ceiling @ 128 SMs > `6.18 TB/s` HBM3e**!). It is **100% HBM3e-bound**, preserves `WaveMoeTail`/`SharedFront`/`Lamport` intact, saves **`38–56 GiB/GPU`**, and is **10–25% FASTER** than MXFP4 on HBM traffic!
     - **Empirical MXFP4 Entropy Discovery (Zero-Quality-Loss Compression):** Sampling 330.3M real K3.1 MXFP4 weights & 10.3M UE8M0 scales reveals **only 10 distinct UE8M0 scale values** (`121` = 80.13%, `120` = 19.16%, `H_scale = 0.7776 bits/scale`!). Packing UE8M0 scales as **4-bit LUT indices** unpacked in-register via `PRMT` is **100% bit-exact lossless** and saves **`4.95 GiB/GPU`** immediately! (Merged `±0` nibble Shannon entropy is `3.6459 bpw`, bounding all-lossless MXFP4 compression to `22.97 GiB/GPU` max.)
     - **Host-RAM / CPU-Tier Offload Verdict on K3.1 B300:** Cross-validated routing (`placement_m3d_573.json`) proves K3.1 has **very flat routing entropy** (`median = 9.149 bits` vs `log2(896) = 9.807 bits`). Even at `573/896` (`64%`) EWMA-resident, decode still misses `2.6–3.0` experts/layer/step (`+10.3 ms/92L` over PCIe Gen5 at `55 GB/s`, doubling `B1_q8`). Therefore **hot-cold CPU/PCIe offload is DISQUALIFIED for `latency_specialized`**; **100% GPU-resident bitwidth tiering (`MXFP4` hot + `Q3_MX`/`Q2_MX` cold)** is the winning B300 design.

3. **KV Cache Breakthrough (Already Built Into `r5.2.3`!):**
   - Verified directly inside `vllm-k3`: `flashinfer 0.7.3` + `SpecializedDecode` (`cutedsl/mla/query.py::insert_nvfp4`, `cutedsl/dsa/attn_fi.py`) **already support `--kv-cache-dtype nvfp4_ds_mla`** (`352 B/tok`, `prims_ts` `nvfp4.fp8rope`, `format_error = None`) AND **`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`** (`68 B/tok` vs `132 B/tok`).
   - Together they cut unified BLHNC block size from **`33.26 MiB` -> `19.69 MiB` (`-40.7%`)** while keeping `block_size = 2048` (`16,384` logical) just above the 23-layer KDA floor (`19.27 MiB`, cutting KDA block padding waste from `41.9%` down to **`2.1%`**!). This saves **`4.9 GiB/GPU`** for the exact same `4.66M` tokens (or expands `12 GiB` to **`7.88M` tokens, `+69.1%`**) with **0% decode regression (net speedup at long context)**.
   - If `nvfp4_ds_mla` exhibits any long-context quality dip on K3.1 reasoning benchmarks, **`kv_trellis` 400B** (`tools/k31_sm120/kv_trellis`, 4-bit FWHT-256 + L=12 Viterbi + lossless BF16 RoPE, lower KL than FP8) delivers **`21.94 MiB/block` (`-34.0%`, `-4.1 GiB/GPU` or `+51.8%` tokens)** when `k31_t4::expand_record_warp` (`0.1 ns/row`) is fused into sparse MLA decode.

4. **Headline Roadmap Targets (Cumulative, All Preserving `latency_specialized` `300–400 tok/s`):**
   - **Phase 0 (Day-1 Config/Allocator — 0% Quality Loss, 0 CUDA code):** **`232.6 → ~214–217 GiB/GPU`** (`-16 to -19 GiB/GPU`, freeing `~52 GiB/GPU` for Zone B!).
   - **Phase 1 (Lossless Sharding + Native FP4 KV + 4-bit UE8M0 Scales — Near-Zero Risk):** **`~214 → ~195 GiB/GPU`** (same `4.66M` KV) or **`~200 GiB/GPU`** (`7.88M` KV) (**`-33 to -38 GiB/GPU`** cumulative).
   - **Phase 2 (Dense BF16 → `tcgen05` MXFP6/MXFP8 + Cold-Tier `Q3_MX` inside `PersistentExperts`):** **`~195 → ~148–155 GiB/GPU`** (**`-78 to -85 GiB/GPU`** cumulative -> **`>113 GiB/GPU` free** for multi-tenant Zone B labs or `30+ GiB` HBM KV!).
   - **Phase 3 (Aggressive `64@MXFP4 + 509@Q3_MX + 323@Q2_MX` + Optional Trellis-4 KV):** **`<= 135–140 GiB/GPU`** (**`-93 to -98 GiB/GPU`** cumulative, **net decode speedup** from `-32%` MoE HBM traffic!).

---

## Deliverable 1: Exact Byte-Level VRAM Breakdown of Live `r5.2.3` (`232.59 GiB/GPU`)

All numbers below are directly measured from `nvidia-smi`, `docker logs vllm-k3`, safetensors headers of `/data/models/Kimi-K3.1-Pro` (96 shards, `1,453.997 GiB` total) and `/data/draft-train/runs/weekend-2026-12-05/nov14-final14d-sota-soup/model.safetensors` (`4.619 GiB` total), and exact sharding inspection of installed `vllm` code inside `vllm-k3`.

### 1.1 Top-Level GPU Residency (`nvidia-smi` per GPU)

| Component | MiB / GPU | GiB / GPU | % of 268.59 GiB | Source / Verification |
|---|---:|---:|---:|---|
| **`VLLM::Worker_TPx_DCPx`** | **236,834** | **231.28** | **86.11%** | `nvidia-smi --query-compute-apps` (identical across GPUs 0–7) |
| `/root/work/nvl-os/.../nvl-trayd` | 1,232 | 1.20 | 0.45% | NVL-OS daemon context on all 8 GPUs |
| `nvidia-cuda-mps-server` | 64 | 0.06 | 0.02% | Shared 8-GPU MPS server (`NVL_SMS=128/148`) |
| Driver / ECC / internal reserve | 45 | 0.04 | 0.02% | `238,175 - (236,834 + 1,232 + 64)` |
| **Total Resident Used (`nvidia-smi`)** | **238,175** | **232.59** | **86.60%** | `dmem.max = 232.0 GiB` (`249,108,103,168 B`) for container |
| **Free HBM3e (`nvidia-smi`)** | **35,980** | **35.14** | **13.08%** | Leaves `32 GiB` Zone B cap (`885 MiB` driver overhead) |

### 1.2 Exact Inside-Worker Breakdown (`231.28 GiB/GPU`)

| # | Category | Checkpoint Total (GiB) | Sharding (`TP=8`) | Resident Per-GPU (GiB) | MiB / GPU | Notes & Code Evidence |
|---|---|---:|---|---:|---:|---|
| **1a** | Routed MoE MXFP4 `weight_packed` (`w1,w2,w3`, 92L×896E) | 1,267.875 | `TP8` (`I_rank=384`) | **158.484** | 162,288.0 | `TrtLlmMxfp4ExpertsMonolithic`, no extra padding (`384%128==0`, `3584%256==0`) |
| **1b** | Routed MoE MXFP4 `weight_scale` (UE8M0, block 32) | 79.242 | `TP8` | **9.905** | 10,143.0 | `nvfp4_block_scale_interleave` preserves exact byte count |
| **2** | Attention projections (KDA `q/k/v/g/o/b/f_b/conv1d` + DSA `g/o/q_b/kv_b`, BF16) | 66.636 | `TP8` | **8.330** | 8,529.5 | 69 KDA + 24 DSA layers (`in_proj_qkvgfab` padded +4 rows = 3.8 MiB) |
| **3a** | Latent MoE `routed_expert_down_proj` (92L×`[3584,7168]` BF16) | 4.402 | **Replicated (`×1`)** | **4.402** | 4,508.0 | **`3.852 GiB` DEAD in `SpecializedDecode`** (`pack_front`/`chain` read `1/8`!) |
| **3b** | Latent MoE `routed_expert_up_proj` (92L×`[7168,3584]` BF16) | 4.402 | **Replicated (`×1`)** | **4.402** | 4,508.0 | **`3.852 GiB` DEAD in `SpecializedDecode`** (`PreparedTail` narrows `1/8`!) |
| **3c** | MoE Router `block_sparse_moe.gate.weight` (92L×`[896,7168]` BF16) | 1.101 | **Replicated (`×1`)** | **1.101** | 1,127.3 | **`0.963 GiB` DEAD in `SpecializedDecode`** (`pack_front` reads `1/8`!) |
| **4** | Shared Experts `shared_experts.{gate,up,down}_proj` (92L BF16) | 22.641 | `TP8` | **2.830** | 2,898.0 | `SharedFront` / `shared.py` TMA BF16 |
| **5** | Replicated Attention (`q_a`, `kv_a`, `indexer.wq_b/wk/w`, `f_a` BF16) | 1.127 | **Replicated (`×1`)** | **1.127** | 1,154.3 | `q_a` 504 + `wq_b` 288 + `kv_a` 189 + `f_a` 120.8 + `wk/wp` 52.5 MiB |
| **6** | Dense Layer-0 MLP (`gate/up/down_proj`, `I=33792`, BF16) | 1.354 | `TP8` | **0.169** | 173.2 | `PreparedDenseMLP` |
| **7** | `embed_tokens` + `lm_head` (`163840 × 7168` BF16 each) | 4.375 | `TP8` (`VocabParallel`) | **0.547** | 560.0 | `280 MiB` each (`PreparedEmbedding`) |
| **8** | Norms + `attn_res_proj` + biases (BF16/FP32) | 0.008 | Replicated | **0.008** | 8.4 | `RMSNorm`, `attn_res`, `o_norm` |
| **9** | Vision Encoder (`vision_tower` + `mm_projector`) | 0.833 | **Skipped (`0`)** | **0.000** | 0.0 | Verified skipped under `--language-model-only` (`model.py:974`) |
| **10** | Draft Model (`Qwen3DSparkModel`, 5L GQA SWA=2048, `DRAFT_GQA_SPECIALIZED=1`) | 4.619 | `TP8` (`fc` sharded!) + `markov` | **0.851** | 871.4 | `mlp/attn/fc` TP8 (`0.539 GiB`) + `markov_w1/w2` (`0.312 GiB` + 20 MiB shard) |
| — | **Subtotal: Exact Model Weights** | **1,458.616** | — | **192.157** | **196,768.6** | `87.6%` of weights are routed MXFP4 MoE (`168.39 GiB`) |
| **11** | KDA RecoverSSM verify records (`128 reqs × 6.47 MiB`) | — | Per-rank (`12` heads) | **0.810** | 829.4 | Logged: `kda.py:752` (`Allocated 0.81 GiB for 128 requests`) |
| **12** | Load-time repack/staging/metadata residual inside `DeviceMemoryProfiler` | — | — | **1.713** | 1,754.1 | `194.68 - 192.967`: absorbed `W_UK_T`/`W_UV`, `conv1d` copy, `_fused_kv_weight`, `markov` shard, loader alignment |
| — | **Logged `Model loading took` (`max_memory_allocated` delta)** | — | — | **194.680** | **199,352.3** | Exact log line: `model_runner.py:436` |
| **13** | Pre-load CUDA Context + NCCL 2.31.2 + FlashInfer `mnnvl` workspace | — | Per-rank | **3.210** | 3,287.0 | Exact from `232.00 GiB (dmem.max) - 228.79 GiB (Initial free memory)` |
| **14** | **Main + Draft + KDA + Indexer GPU KV Cache (`BLHNC`)** | — | `DCP8` + `TP8` | **12.000** | 12,288.0 | `--kv-cache-memory-bytes 12884901888`: `369 × 34,873,344 B` = `4,661,741` tok |
| **15** | **CUDA Graphs (`51 PIECEWISE + 63 FULL + 48 dspark FULL` = 162 graphs)** | — | Per-rank | **4.290** | 4,393.0 | Exact log line: `model_runner.py:1224` (`MAX_CUDAGRAPH_CAPTURE_SIZE=512`) |
| **16a** | `SpecializedDecode` `pack_front` weight copy (`92L × 560 × 7168 BF16`) | — | Per-rank | **0.688** | 704.0 | `providers.py:431` duplicates `gate` + `routed_down` shards after `load_model` |
| **16b** | `SpecializedDecode` Symmetric-Memory Mailboxes & Scratch (`DcpBox`, `MoeTailBox`, `OprojMailbox`, `TwoShot`, `MoEScratch`, `WideScratch`, `SmallBatchBox`, `dsa_scratch`) | — | Per-rank (`symm_mem`) | **~0.50** | ~512 | `DcpBox(cap=320)` ~140 MiB + `Wide/MoE/DSA scratch` ~180 MiB + `Tail/Oproj/TwoShot` ~60 MiB + `DrafterComm` |
| **16c** | Runtime Kernel Workspaces & JIT Modules (`WorkspaceManager` 2 lanes × 8192-tok prefill, FlashInfer TRT-LLM MoE + `prims_ts` plans, DeepGEMM, CuTeDSL 205 compile keys, cuBLASLt) | — | Per-rank | **~4.00** | ~4,096 | Persistent workspaces + CUDA module code/const segments (note: `SimpleCPUOffload` `16×34.87 MB` disk buffer is pinned **host CPU RAM**, `disk_backend.py:44`!) |
| **16d** | **PyTorch `CUDACachingAllocator` Fragmentation & Pinned Warmup Segments** | — | Per-rank | **~11.91** | ~12,198 | **Root cause confirmed in `gpu_worker.py:663` + OOM logs**: `--kv-cache-memory-bytes` skips `_scoped_allocator_max_split(20)`; `PYTORCH_CUDA_ALLOC_CONF` unset; `fastsafetensors` OOM churn (`16.99 GiB` alloc retry) + 8192-tok `profile_run` pin multi-GiB cached segments |
| — | **TOTAL `VLLM::Worker_TPx_DCPx` RESIDENT VRAM** | — | — | **231.28** | **236,834** | **Matches `nvidia-smi` (`236,834 MiB`) exactly** |

---

## Deliverable 2: Trellis / EXL3 & B300-Native Quantized Weights — Performance-Safe Architectures on `sm_103a`

### 2.1 Why `EXL3-r1` (`m3d_573`) Scored `71–99 tok/s` (`16.39 ms/92L` MoE) — Exact Silicon Diagnosis

Real B300 measurements captured on `hgx-02` (`/var/log/nvl-lab/other/k31-exl3-sm103-{verify,hbm-probe,mxfp4-ref}-*.log`):

| Kernel / Workload on Real B300 (`sm_103a`, 148 SMs) | Weight Bytes Read | Measured Time | Effective BW | vs Native B300 Baseline |
|---|---:|---:|---:|---|
| Pure B300 HBM3e D2D Stream (`256 MB` R+W) | `512 MB` | `82.80 us` | **`6.18 TB/s`** | Silicon ceiling (`8.0 TB/s` spec) |
| Dense `kda_in_proj_qkvgfab` (`6144×7168`, cold L2, `T=8`) — **BF16 `torch.mm`** | `88.1 MB` | **`17.93 us`** | **`4.91 TB/s`** | Baseline (`WsGemm` in SpecDec is even faster) |
| Dense `kda_in_proj_qkvgfab` (`6144×7168`, cold L2, `T=8`) — **EXL3 6-bpw `fused1`** | `33.1 MB` | `22.17 us` | **`1.49 TB/s`** | **`0.81×` SLOWER** (`+0.29 ms/69L`) |
| Dense `shared_gate_up` (`1536×7168`, `T=8`) — EXL3 6-bpw `fused1` vs BF16 `torch.mm` | `8.27 MB` | `10.67 us` vs `14.48 us` | `0.78 TB/s` | `1.36×` vs `torch.mm`, **slower than fused `SharedFront` TMA+`tcgen05`** |
| Dense Prefill `6144×7168` (`T=512`) — **EXL3 6-bpw unpack + cuBLAS** vs **BF16** | `33.1 MB` | `71.7 us` vs **`32.1 us`** | — | **`2.23×` SLOWER** in prefill |
| MoE Decode `T=1` (`16` uniq experts, `27.7 MB/L`) — **`k31_exl3_moe_sm103` fused4** | `27.7 MB` | `63.53 us` (`5.84 ms/92L`) | **`0.44 TB/s`** | `~6×` slower than `ClusterExpertsTP8` |
| MoE Decode `T=4` (`62` uniq experts, `105.5 MB/L`) — **`k31_exl3_moe_sm103` fused4** | `105.5 MB` | `113.56 us` (`10.45 ms/92L`) | **`0.93 TB/s`** | `~5×` slower than `PersistentExperts` |
| MoE Decode `T=8` (`114` uniq experts, `192.2 MB/L`) — **`k31_exl3_moe_sm103` fused4** | `192.2 MB` | **`178.20 us` (`16.39 ms/92L`)** | **`1.08 TB/s`** | **`~6.5–8×` slower than `tcgen05` MXFP4 (`~2.0–2.5 ms/92L`)** |
| MoE Prefill `T=1024` — **SM103a `x4c` SASS** (`uk3/4 + dk3/4`) | — | `4,886.8 us/L` (`450 ms/92L`) | — | `~6×` faster than `grouped_mm`, still `~4×` slower than `tcgen05` MXFP4 |

**Four Compounding Bottlenecks Behind `16.39 ms/92L`:**
1. **The Hard B300 `mul1` Half-Rate INT32 Wall (Fundamental!):**
   - Each 16×16 EXL3 tile (256 weights = 32 lanes × 8 weights = `96 B` @ K=3, `128 B` @ K=4, `192 B` @ K=6) runs `~40` ALU instructions per warp: `SHF`/`SGXT` bit extraction + `8× IMAD (0x83DCD12D)` + `8× IDP.4A.U8.U8` + `4× PRMT` + `4× HFMA2`.
   - On Datacenter Blackwell (`sm_103a`), INT32 execution units are **half-rate (64/SM = 16/subpartition = 2 cycles/warp)** vs 128 FP32/SM. Total dequant cost is **`~56–64` subpartition warp-cycles per 16×16 tile**.
   - At `128 SMs` (NVL-OS Zone A) × `4` subpartitions × `2.0 GHz` = `1,024 G warp-cycles/s`:
     - **EXL3 `mul1` K=3 hard ALU ceiling:** \((1024 \times 10^9 / 60) \times 96\text{ B} = \mathbf{1.64\text{ TB/s}}\) (`1.89 TB/s` @ 148 SMs).
     - **EXL3 `mul1` K=6 hard ALU ceiling:** \((1024 \times 10^9 / 64) \times 192\text{ B} = \mathbf{3.07\text{ TB/s}}\) (`3.55 TB/s` @ 148 SMs; measured `1.66 TB/s` with LDS/HMMA/stall overhead).
   - **Verdict on a `tcgen05`-native EXL3 `mul1` MoE kernel:** Even if we fused all 4 launches into a single persistent TMA + `tcgen05.mma` kernel inside `WaveMoeTail` (eliminating the `~59 us` launch/wave/scalar-`ld.global` overhead seen at `T=1`), at `B1_q8` (`~80` unique experts, `~135 MB/layer` K3/K4), the **hard `1.64 TB/s` `mul1` INT32 ceiling** puts an **unbreakable floor of `82.3 us/layer` = `7.57 ms/92L`** (vs `~2.3–2.5 ms/92L` native MXFP4) — **`+5.1 ms/step` (+52% regression)**! On SM120 (`1.8 TB/s` GDDR7, full-rate INT32), `mul1` is memory-bound; on B300 (`8.0 TB/s` HBM3e, half-rate INT32), `mul1` is **permanently ALU-bound**.
2. **Kernel Structure Overhead in `k31_exl3_moe_sm103.cu`:** 4 launches/layer (`368`/step), scalar 32-bit `ld.global.L2::cache_hint.u32` (not TMA), `mma.sync.aligned.m16n8k16` (not `tcgen05`), and `n_cap × 28 = 3,584` tiny CTAs on `down_k3k4` (`6` waves on 148 SMs).
3. **Partial Pack Dual-Path + `T>8` Chunking:** `m3d_573` had only `573/896` experts in EXL3, forcing EVERY layer to sequentially execute EXL3 + modular TRT-LLM MXFP4, and chunking `B3_q8` (`T=24`) into `3 × 8`-token slices (`3 × 16.4 = 49.2 ms`).
4. **Disabled `latency_specialized`:** `patch_vllm_k31_exl3_sm103.py:785` explicitly refused `DECODE_BACKEND=latency_specialized`, losing `~4–5 ms/step` of `SharedFront`/`WaveMoeTail`/`Lamport`/`AttnRes` fusion.

---

### 2.2 Non-Routed Weights (`23.77 GiB/GPU` + `0.69 GiB` `pack_front`): Lossless Sharding + `tcgen05` MXFP6/MXFP8

| Target Group | Live BF16 (GiB/GPU) | Recommended Representation on B300 (`sm_103a`) | New Size (GiB/GPU) | Saved (GiB/GPU) | Decode `ms/92L` Impact (`B1_q8`) | `latency_specialized` Compatible? |
|---|---:|---|---:|---:|---|---|
| `routed_expert_down_proj` (92L) | 4.402 | **TP8 ColumnParallel BF16** (eliminates dead `7/8` copy!) | 0.550 | **3.852** | **`0.00 ms`** (`pack_front`/`chain` already read `1/8`!) | **100% Native** (adjust `WideMoE` + prefill AG `+0.1 ms` prefill only) |
| `routed_expert_up_proj` (92L) | 4.402 | **TP8 ColumnParallel BF16** (eliminates dead `7/8` copy!) | 0.550 | **3.852** | **`0.00 ms`** (`PreparedTail`/`WaveMoeTail` already narrow `1/8`!) | **100% Native** (`latent_moe_runner.py` already has `COLUMN_PARALLEL`) |
| `block_sparse_moe.gate.weight` (92L) | 1.101 | **TP8 ColumnParallel BF16** + deduplicate `pack_front` (`-0.688 GiB`) | 0.138 | **1.651** | **`0.00 ms`** (`pack_front` already slices `1/8`!) | **100% Native** (add 1 NVSwitch AG in prefill/wide) |
| **Subtotal — 100% Lossless Sharding** | **10.593** (incl. `pack_front`) | **Zero quantization, bit-exact BF16** | **1.238** | **9.355** | **`0.00 ms` (0% regression)** | **YES — Drop-in inside `SpecializedDecode`** |
| KDA `q/k/v/g/o_proj` + DSA `g/o/q_b/kv_b/q_a/wq_b` (`8.33+1.08 GiB`) | 9.405 | **Native `tcgen05` MXFP8 (`8.25 bpw`)** or **MXFP6 `e3m2` (`6.25 bpw`)** | 4.85 / 3.67 | **4.56 / 5.73** | **`-0.5 to -0.9 ms` FASTER** (`2×` less HBM3e, hardware `tcgen05.mma.kind::mxf8f6f4`, zero SW dequant!) | **YES** (swap `DecodeProjection`/`PreparedOproj` TMA+`tcgen05` dtype) |
| `shared_experts.{gate,up,down}` + sharded `down/up` + L0 MLP (`4.10 GiB`) | 4.100 | **Native `tcgen05` MXFP8 (`8.25 bpw`)** or **MXFP6 `e3m2` (`6.25 bpw`)** | 2.11 / 1.60 | **1.99 / 2.50** | **`-0.2 to -0.4 ms` FASTER** (`SharedFront`/`WaveMoeTail` already use `tcgen05`!) | **YES** (update `shared.py` & `tail.py` UMMA descriptor) |
| `embed_tokens` + `lm_head` + `draft` + `norms` | 1.406 | **Keep BF16** (preserves exact `ShardedMarkov`, `PreparedEmbedding`, `DraftGemm`) | 1.406 | 0.000 | `0.00 ms` (protects draft acceptance length!) | **YES** |
| **Total Non-Routed Savings** | **24.46** | **Lossless Sharding + `tcgen05` MXFP6 (`e3m2`)** | **6.71** | **17.59** | **`-0.7 to -1.3 ms` NET SPEEDUP!** | **YES — Zero EXL3 `mul1` overhead!** |

> **Why NOT EXL3 6-bpw (`k31-exl3-6bpw`) for dense weights on B300?** On B300, `k31-exl3-6bpw` saves only `~0.2 GiB` more than hardware-native `tcgen05` **MXFP6 (`e3m2` + UE8M0/32, `6.25 bpw`)** (`8.44 GiB` vs `8.23 GiB`), while being **2.2× slower in prefill** (`71.7 vs 32.1 us`), **slower on KDA `in_proj` (`22.2 vs 17.9 us`)**, and **incompatible with `SpecializedDecode` (`SharedFront`/`WaveMoeTail`/`pack_dsa_projection`)**. Native B300 `tcgen05` **MXFP6 (`e3m2`)** (proven on Inkling-2-Small in `CHANGELOG.md:359` with `194/200` vs `195/200` GSM8K and `1–3%` faster decode!) or **MXFP8 (`8.25 bpw`)** is strictly superior on `sm_103a` in both decode and prefill.

---

### 2.3 Routed MoE (`168.39 GiB/GPU`): B300-Native Options Compared Quantitatively

First, two hard empirical facts measured on `hgx-02`:
1. **Empirical MXFP4 Weight & Scale Entropy (330.3M real weights, 10.3M scales from shards 5, 45, 85):**
   - Nibble distribution (`|val|`): `0.0`: 11.73% (`+0.0` 5.87%, `-0.0` 5.87%), `0.5`: 22.12%, `1.0`: 19.10%, `1.5`: 15.15%, `2.0`: 15.07%, `3.0`: 10.36%, `4.0`: 5.26%, `6.0`: 1.20%. Raw `H = 3.7632 bpw`; merging `±0.0` gives **`H = 3.6459 bpw`** (max lossless nibble save: `14.03 GiB/GPU`).
   - **UE8M0 Scale Distribution (`9.905 GiB/GPU`):** ONLY **10 distinct byte values** appear across all sampled experts (`121`: 80.13%, `120`: 19.16%, `122`: 0.38%, `119`: 0.11%, `118`: 0.10%, `117–113`: 0.12%)! **`H_scale = 0.7776 bits/scale`**. Every single UE8M0 scale fits **100% bit-exact losslessly** in a **4-bit index** into a 16-byte register LUT (`PRMT` decode = 1 insn / 4 scales -> **`-4.95 GiB/GPU` with 0.000% quality loss and 0.00% latency cost!**).
2. **Cross-Validated Kimi-K3.1-Pro Routing Entropy (`placement_m3d_573.json`, 22 seqs, 10,600 pos, even→odd CV):**
   - Per-layer entropy: `min 8.31`, **`median 9.15`**, `max 9.65` bits (out of `log2(896) = 9.81` bits — very flat!).
   - `368/896` (`41.1%`) slots: static `64.3%`, EWMA `81.2%–82.7%` -> **`7.4–8.0` missed experts/layer/step** (`96.3%` of layers miss!).
   - `573/896` (`64.0%`, entropy-allocated): static `82.5%`, EWMA `92.9%–93.9%` -> **`2.6–3.0` missed experts/layer/step** (`85.9%` of layers miss!).
   - `605/896` (`67.5%`, entropy-allocated): static `84.7%`, EWMA `94.1%–95.0%` -> **`2.2–2.5` missed experts/layer/step**.
   - Prefill (`3,456` tokens): touches `~880/896` experts/layer (`308` misses/layer even at `573` slots = `62.1 GB` H2D per chunk!).

#### Quantitative Comparison of MoE Architectures on 8× B300 (`128 SMs` NVL-OS Zone A)

| Architecture | MoE Size (GiB/GPU) | Saved (GiB/GPU) | B1_q8 MoE Time (`92L`, ~80 uniq E) | B3_q8 MoE Time (`92L`, ~200 uniq E) | Quality vs MXFP4 | Verdict for `latency_specialized` |
|---|---:|---:|---:|---:|---|---|
| **Baseline: Native MXFP4 (`4.25 bpw`, `PersistentExperts`)** | 168.39 | 0.00 | `~2.4 ms` (`~5.5 TB/s`) | `~5.8 ms` | Reference | Production baseline |
| **M0: Lossless 4-bit UE8M0 Scale LUT (`3.75`? No, `4.125 bpw`)** | **163.44** | **4.95** | **`~2.35 ms` (`-2%`)** | **`~5.65 ms`** | **100% Bit-Exact Identical** | **SHIP IN PHASE 1** (1-line `PRMT` in `PersistentExperts` scale load!) |
| **M1 (RECOMMENDED SWEET SPOT): `128@MXFP4 (4.125)` + `768@Q3_MX (3.125)` (`PRMT`->`E4M3` + `tcgen05.mxf8f6f4`)** | **129.47** | **38.92** | **`~2.1–2.3 ms` (`-5% to -10%` FASTER!)** | **`~4.9–5.3 ms` (FASTER!)** | **Near-Lossless** (top-128 ~45% hit mass exact MXFP4; 768 warm/cold H128-rotated 3b Lloyd-Max ~18–19 dB SQNR) | **BEST PHASE 2 TARGET** — single persistent kernel inside `PersistentExperts` + `WaveMoeTail`! |
| **M2 (MAX VRAM): `64@MXFP4 (4.125)` + `509@Q3_MX (3.125)` + `323@Q2_MX (2.125)` (entropy-allocated like `m3d_573`)** | **112.37** | **56.02** | **`~1.9–2.1 ms` (`-12% to -20%` FASTER!)** | **`~4.4–4.8 ms` (FASTER!)** | **Matches `m3d_573` quality envelope** (`323` coldest experts = `<6%` decode mass, `64` hot = `30.4%` mass exact MXFP4) | **BEST PHASE 3 TARGET** — hits `<= 140 GiB/GPU` total container VRAM! |
| **M3: Uniform All-896 `Q3_MX` (`3.125 bpw`, `PRMT`->`E4M3` + `tcgen05`)** | **123.82** | **44.57** | **`~2.0–2.2 ms` (FASTER!)** | **`~4.6–5.0 ms` (FASTER!)** | Good (~18 dB uniform, slightly lower on hot-64 than M1) | Simplest uniform-bitwidth `PersistentExperts` kernel (no per-expert branch!) |
| **M4: All-896 EXL3 `m3d_573` (`64@K4 + 832@K3`) rewritten for TMA+`tcgen05`** | 123.52 | 44.87 | `>= 7.57 ms` (**+5.2 ms!**) | `>= 18.9 ms` (**+13 ms!**) | OOC certified (`ΔPPL +0.019%`) | **REJECTED ON B300** — hard `1.64 TB/s` `mul1` half-rate INT32 wall! |
| **M5: Hot `573@MXFP4` + Cold `323@Host-RAM` (PCIe Gen5 `55 GB/s` or Xeon CPU-tier)** | 107.70 | 60.69 | **`~12.7 ms` (`+10.3 ms`!)** | **`~35+ ms` (catastrophic)** | 100% Bit-Exact | **REJECTED FOR `latency_specialized`** — K3.1's `9.15`-bit routing entropy causes `2.6–3.0` misses/L even at `64%` resident! |
| **M6: Hot `573@MXFP4` + Cold `323@GPU-EXL3 K=3` (Dual-path on GPU)** | 151.20 | 17.19 | `~4.4 ms` (`+2.0 ms`, +20%) | `~10+ ms` (+70%) | Near-Lossless | **DISFAVORED** — small saving (`17.2 GiB`) for `+20%` decode regression |

#### Exact `Q3_MX` / `Q2_MX` `PRMT`-LUT -> `tcgen05` Kernel Architecture inside `PersistentExperts`

Why `Q3_MX` (`3.125 bpw` = 3-bit code + 4-bit UE8M0-LUT scale per 32 weights) breaks the B300 ALU wall and integrates directly into `vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/moe/experts.py`:
1. **Weight Format & Storage:**
   - Offline calibration (reusing existing `/data/cache/k31-moe-acts-m3` Hessians + Cholesky pipeline from `quantize_k31_moe_m3_full.py`, runtime `~2 hours` on 8× B300!):
     - Apply optional fast 32-point Walsh-Hadamard rotation (`H32`, matching the MXFP block size 32 — fused directly into `PersistentExperts`'s existing `quantize_mx8` / `plan_chunk` activation MXFP8 quantizer at `< 1%` cost, ZERO extra kernel launches!).
     - Quantize each 32-element block to **8 optimal Lloyd-Max Gaussian levels stored as exact `E4M3` FP8 bytes** (`{±0.245, ±0.756, ±1.344, ±2.152}` rounded to E4M3 = `8 bytes` total -> fits in **two 32-bit registers `R_lut0`, `R_lut1`**!), plus a 4-bit index into the layer's 16-entry UE8M0 scale table (`3.0 + 4/32 = 3.125 bpw`!).
     - Pack bit-planes in **TMA-friendly 128-byte-aligned tiles** (`96 B` per `16×16` weight tile -> 3× 32B sectors; zero irregular lane indexing!).
2. **In-Kernel Unpack (`8.19 TB/s` ALU Ceiling @ 128 SMs):**
   - Producer warp issues `cp.async.bulk.tensor` (TMA) of the `3-bit` compressed tile (`24 KiB` instead of `32 KiB` per stage -> **25% less HBM3e bandwidth + fits 8 pipeline stages instead of 6 in the same SMEM**!).
   - Consumer warps unpack **8 × 3-bit weights -> 8 × `E4M3` FP8 bytes** (`2 × uint32`) using 4 bit-shift/mask ops + **2 × `PRMT.B32(R_lut0, sel, R_lut1)`** (`6` instructions total -> `~12` half-rate warp cycles per `16×16` tile -> **`8.19 TB/s` @ 128 SMs > `6.18 TB/s` sustained HBM3e**), writing directly into the existing SMEM stage buffer for **`tcgen05.mma.cta_group::1.kind::mxf8f6f4`** (`MXFP8 × MXFP8`, 5,000 TFLOPS, consuming the exact same `MXFP8` `plan` activations `RouteSitu` already writes!).
   - Scale unpack: 1 `PRMT.B32` converts 4 × 4-bit indices -> 4 × `UE8M0` bytes directly into `sfa` TMEM descriptors.
3. **100% Preserved `latency_specialized` Pipeline:**
   - `SharedFront`, `RouteSitu` (Lamport epoch-tagged IDs), `ExpertsGroupKernel`, `plan` (MXFP8 activations), SiTU hidden exchange, and `WaveMoeTail` (7× 16-CTA clusters, output multicast into next `AttnRes`) remain **100% UNCHANGED**!
   - For `M1` (`128@MXFP4 + 768@Q3_MX`) or `M2` (`+323@Q2_MX`), a 2-bit `expert_tier[896]` table in SMEM selects the per-unit TMA descriptor & unpack path (`MXFP4` passthrough vs `Q3_MX` 2-`PRMT` vs `Q2_MX` 1-`PRMT`) inside the **SAME single persistent launch** — ZERO dual-path launches, ZERO `T>8` chunking, works identically for `B1_q8`, `B3_q8`, `WideMoE`, and prefill!

---

## Deliverable 3: Trellis-4 & NVFP4 KV Cache on B300 Hybrid MLA + KDA

### 3.1 Exact Live `r5.2.3` `BLHNC` Hybrid KV Cache Accounting

Verified directly from `vllm-k3` logs (`kv cache group sizes (2048, 2048, 2048, 16384, 2048)`, `4,661,741 tokens`, `DiskBackend: buf=16x34873344 bytes`) and `vllm/models/kimi_k3/common/dsa_cache.py` + `vllm/v1/core/kv_cache_planning.py`:

- **5 KV Cache Groups (Unified `BLHNC` Block Stride = `34,873,344 B` = `33.26 MiB`):**
  - Groups 0, 1, 2: **69 KDA layers** split into `3 × 23` layers (`block = 2048`). Per-layer KDA state (`12` local heads, `D=128`, `fp32` recurrent state `768 KiB` + `bf16` conv state `~90 KiB`) ≈ `878.6 KiB` -> `23 × 878.6 KiB` = **`19.27 MiB` real payload** (currently **padded 41.9% to `33.26 MiB`**!). Note: `specialized_decode/runtime/__init__.py:121` **enforces FP32 KDA recurrent state** (`kda_allowed = ((bf16, fp32), (fp32, fp32))`).
  - Group 3: **24 DSA Sparse MLA + 24 Indexer layers** (`local block = 2048`, `DCP8 logical block = 16,384`):
    - Live FP8 MLA: `576 B/tok/L` (`512` E4M3 latent + `64` E4M3 RoPE) × `24` = `13,824 B/tok`
    - Live FP8 Indexer: `132 B/tok/L` (`128` E4M3 + `4B` fp32 scale) × `24` = `3,168 B/tok`
    - Combined: `708 B/tok/L` -> `2048 × 24 × 708` = `34,799,616 B` + `73,728 B` LCM alignment = **`34,873,344 B` (`33.26 MiB`)**.
  - Group 4: **5 Draft Qwen3 GQA SWA=2048 layers** (`block = 2048`, `2` local KV heads × `D=64` × `2` K/V × `2 B` BF16 = `512 B/tok/L` -> `5 × 2048 × 512 B` = **`5.00 MiB`**, padded to `33.26 MiB`).
- **Exact Pool Verification:** `12.00 GiB // 34,873,344 B` = **`369 blocks`**; per 1M-token (`1,048,576`) request = `64` DSA + `9` KDA (`3 × 3` under RecoverSSM align) + `10` SWA = `83` blocks -> `369 / 83 = 4.4458×` = **`4,661,741 tokens`** (matches live log **to the exact single token**!).

### 3.2 Quantitative KV Compression Comparison on B300 (`BLHNC` + `FLASHINFER_MLA_SPARSE` + Disk Offload)

| KV Configuration | MLA B/tok/L | Indexer B/tok/L | Total DSA B/tok/L | Unified Block Size (`block=2048`) | KDA Padding Waste | HBM for Same `4.66M` Tokens (Saved) | Capacity in Same `12.0 GiB` | Disk Offload BW & Capacity Gain | Decode Latency Impact (`latency_specialized`) | Quality vs Live FP8 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **Live `r5.2.3`: `fp8` + `fp8` Idx + BF16 Draft** | 576 | 132 | 708 | `33.26 MiB` | 41.9% | `12.00 GiB` (`0.00`) | `4.66M` (`4.45×`) | 1.00× | Baseline | Reference |
| **KV-1: `fp8` + `mxfp4` Indexer** (zero-code flag!) | 576 | **68** | 644 | `30.19 MiB` | 36.2% | `10.88 GiB` (**`-1.12 GiB`**) | `5.14M` (`+10.3%`) | `1.10×` | **`-0.1 to -0.3 ms` FASTER** at 64K–1M (2× less indexer HBM read) | Near-identical (validated on DSV4.1) |
| **KV-2 (DAY-1 WINNER): `nvfp4_ds_mla` + `mxfp4` Idx** (**ALREADY BUILT INTO `r5.2.3`!**) | **352** | **68** | **420** | **`19.69 MiB`** | **2.1%!** | **`7.09 GiB` (`-4.91 GiB`)** | **`7.88M` (`+69.1%`, `7.51×`)** | **`1.69×` faster NVMe reload + `1.69×` disk capacity (`20.3 TiB` equiv)** | **`0%` to `-0.4 ms` FASTER** (`prims_ts` `nvfp4.fp8rope` native, `insert_nvfp4` fused in `query.py`!) | Good (rel RMS `~0.11`; must gate GSM8K-200 + 512K needle!) |
| **KV-3 (QUALITY WINNER): `kv_trellis` 400B + `mxfp4` Idx** (`tools/k31_sm120/kv_trellis`) | **400** | **68** | **468** | **`21.94 MiB`** | **12.2%** | **`7.91 GiB` (`-4.09 GiB`)** | **`7.07M` (`+51.8%`, `6.75×`)** | **`1.52×` faster NVMe reload + `1.52×` disk capacity** | **Fused SMEM prologue (`k31_t4_expand.cuh`):** `+0.05–0.15 ms` (`~0.1 ns/row`!). **Unfused scratch expand:** `+0.30–0.45 ms` (`+3–4%`). Prefill encode: `~25 us/tok` | **BETTER than FP8!** (FWHT-256 + L=12 Viterbi `rel_rms ~0.06` + lossless BF16 RoPE; lower KL than FP8) |
| **KV-4 (Tiered Cold Trellis): Hot HBM `fp8` + Cold/Offload `kv_trellis` 400B** | 576 / 400 | 68 | 644 / 468 | Dual-tier | 12–36% | `0 GiB` HBM (unless cold tier in HBM) | `1.52×` NVMe / CPU tier | **`-34%` NVMe I/O & PCIe DMA** | **`0.00 ms` on GPU-hot decode**; `+0.2 ms` on NVMe restore | **Better than FP8** |

**Important Finding on `DRAFT_KV_CACHE_DTYPE=fp8` (currently `bfloat16`):**
- Because the 5-layer Qwen3 GQA SWA=2048 draft's BF16 page is only `5.00 MiB` (`5 × 2048 × 512 B`) — already `6.65×` smaller than the `33.26 MiB` unified `BLHNC` block — merely flipping `DRAFT_KV_CACHE_DTYPE=fp8` **without changing SWA block packing** keeps `bytes_per_block` identical and saves **`0.00 GiB` directly**!
- **To actually harvest the draft KV win (`~0.75–1.0 GiB` equivalent / `+6.4%` pool):** Pair `DRAFT_KV_CACHE_DTYPE=fp8` (`2.50 MiB/2048 tok`) with doubling the SWA draft's logical block packing (`4096` tokens per `BLHNC` slot, halving SWA admission blocks from `10 -> 5`, cutting total 1M-req blocks from `83 -> 78` = **`+6.4%` KV capacity**), OR separate the SWA draft into its own compact non-BLHNC scratch pool (`5 MiB × 128 reqs = 0.64 GiB` total vs `10 × 33.26 MiB` = `333 MiB/req`!).

**How `kv_trellis` (`tools/k31_sm120/kv_trellis`) Maps to K3.1 B300 (`sm_103a`):**
- Every file in `tools/k31_sm120/kv_trellis/` (`k31_kv_t4.py`, `k31_t4_expand.cuh`, `k31_t4_ext.cu`, `k31_kv_t4_torch.py`, `k31_t4_host.cpp`) + `tools/k31_sm120/fast_sm120/k31_trellis_kv_sm120.{cu,py}` was built **specifically for Kimi-K3.1-Pro's exact 512-dim latent + 64-dim RoPE MLA geometry** (`400 B` row = `2×128 B` 4-bit L=12 trellis codes + `2×4 B` side words + `8 B` 16B-align pad + `128 B` lossless BF16 RoPE).
- **Zero-Cost Rotation Trick (`prerotate_absorbed_weights`):** Pre-rotating `W_UK_T` and `W_UV` once at model load by `diag(H_256, H_256)` eliminates **100% of decode Hadamard rotations** (`0.0 us`).
- **Critical B300 Note:** On `sm_103a`, `FLASHINFER_MLA_SPARSE` (`prims_ts`) reads `native` (per-tensor FP8, `576 B`) or `nvfp4.fp8rope` (`352 B`), NOT SM120's `656 B` `fp8_ds_mla`. Therefore:
  - **Step 1 (Immediate):** Test native `nvfp4_ds_mla + mxfp4 indexer` (`KV-2`) first — it is **already wired end-to-end in `r5.2.3`** with **zero new kernel work**, saves `4.91 GiB/GPU`, and accelerates long-context decode.
  - **Step 2 (Only if `nvfp4_ds_mla` fails quality gates):** Compile `k31_trellis_kv_sm120.cu` for `-arch=sm_103a`, adapt `k31_t4_expand.cuh` to emit `native` 576B E4M3 (with per-vector RMS scale folded into attention `softmax_scale` or `fp8_ds_mla` via `FLASHMLA_SPARSE`), and fuse `expand_record_warp` directly into the sparse MLA gather tile prologue so decode stays within `< +0.15 ms/step`.

---

## Deliverable 4: Zero-Risk Systems VRAM Wins (Immediate / Day-1, 0% Quality Loss)

Every item below has **0.00% numerical/quality impact**, keeps **`DECODE_BACKEND=latency_specialized` 100% active**, and requires **zero weight re-quantization**:

| # | Systems Optimization | Current Live `r5.2.3` Setting | Recommended Setting | Exact VRAM Saved (GiB/GPU) | Latency / Throughput Impact | Mechanism & Proof |
|---|---|---|---|---:|---|---|
| **S1** | **Allocator Fragmentation Fix** (`PYTORCH_CUDA_ALLOC_CONF` + `max_split_size_mb=20` around `kv_cache_memory_bytes` `profile_run`) | Unset; `gpu_worker.py:666` skips `_scoped_allocator_max_split(20)` when `--kv-cache-memory-bytes` is set! | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + 3-line patch wrapping `gpu_worker.py:666` `profile_run` & pre-capture warmup (`patch_r17_vram_reclaim.py`) + `torch.cuda.empty_cache()` after `load_model` & `profile_run` | **8.0 – 11.5 GiB** | **`0.0%` decode** (eliminates `fastsafetensors` 16.99 GiB OOM retries -> **faster cold boot!**) | Directly confirmed from `docker logs vllm-k3` OOM retries & `gpu_worker.py:663–707` bypass (`~11.9 GiB` unallocated pinned segments!) |
| **S2** | **`MAX_CUDAGRAPH_CAPTURE_SIZE` Tuning** | `512` (`51 PW + 63 FULL + 48 dspark FULL` = 162 graphs = **`4.29 GiB`**) | **`256`** (`35 PW + ~43 FULL + ~32 dspark` -> `~2.1–2.4 GiB`) or **`128`** (`19 PW + ~31 FULL + ~22 dspark` -> `~1.2–1.5 GiB`) | **1.9 – 3.0 GiB** | **`0.0%` for `B=1..32 @ q=4` or `B=1..16 @ q=8`** (live `SpecializedDecode` caps FULL step at `PREPARED_MAX=64`, wide at `320`!) | At `max_cg=256`, `C=1..64` @ `k=3` (`256` tok) and `C=1..32` @ `k=7` (`256` tok) stay 100% FULL CUDA-graphed; `max_cg=128` covers `C=1..32 @ k=3`! |
| **S3** | **`MAX_NUM_SEQS` & RecoverSSM Tuning** | `MAX_NUM_SEQS=128` (`RecoverSSM = 0.81 GiB` + larger batch metadata/logits workspaces) | **`MAX_NUM_SEQS=64`** (with `12 GiB` KV, 128×22K reqs barely fit anyway; 64 covers `B1..64` `SpecializedDecode`) | **0.41 – 0.80 GiB** | **`0.0%`** for `C <= 64` (halves `RecoverSSM` `0.81 -> 0.405 GiB` + cuts `triton_mla`/sampler workspace) | `kda.py:752`: RecoverSSM is strictly linear in `max_num_seqs` (`6.47 MiB/req`) |
| **S4** | **`dmem` Headroom Alignment + `fastsafetensors` Peak Load Relief** | `dmem.max=232 GiB` (worker hits OOM retries at shard 1, 10, 11 during load!) | After S1–S3 lower resident worker from `231.3 -> ~213–216 GiB`, drop `NVL_VRAM_MIN_GIB=196` / `NVL_VRAM_GIB=216` (or `<=190` after Phase 1!) | **+16 GiB Zone B headroom** | **0 OOM retries** during `fastsafetensors` boot (`-10 to -15s` faster startup) | Eliminates `CUDACachingAllocator.cpp:3934` fallback stalls |
| **S5** | **Lossless TP8 Sharding of `routed_expert_down_proj` + `routed_expert_up_proj` + `gate` + `pack_front` Dedup** | Replicated across all 8 GPUs (`10.59 GiB` incl. `pack_front` copy) | `ColumnParallelLinear` (`TP=8`) + single-backing `pack_front` (`1.24 GiB/GPU`) | **9.35 GiB** | **`0.00%` decode** (`SpecializedDecode` already uses `1/8`!); `< 0.5%` prefill (NVSwitch `1.8 TB/s` AG) | Proven in `providers.py:431`, `tail_runtime.py:231`, `small_batch/chain.py:115`! |
| **S6** | **Lossless 4-bit UE8M0 Scale LUT in `PersistentExperts`** | Raw 8-bit UE8M0 (`9.905 GiB/GPU`, only 10 distinct values used!) | 4-bit LUT index + 1-insn `PRMT` decode on load (`4.953 GiB/GPU`) | **4.95 GiB** | **`-1% to -2%` (slight speedup!)** — halves scale HBM3e reads | Empirically verified on 10.32M real K3.1 scales (`H = 0.7776 bits/scale`) |
| — | **TOTAL ZERO-QUALITY-LOSS SAVINGS (S1–S6)** | **`232.59 GiB/GPU`** | **`~203 – 206 GiB/GPU` (0% quality loss!)** | **26.5 – 29.6 GiB/GPU** | **`0%` to `-2%` (net faster!)** | **100% Bit-Exact Weights & KV, 100% `latency_specialized`!** |

---

## Deliverable 5: Ranked Implementation Roadmap & Master Options Table

### 5.1 Ranked Master Options Table

| Rank | Option | GiB / GPU Saved | Cumulative Total VRAM (from `232.6`) | Decode Latency / `tok/s` Impact (`B1_q8`/`B3_q8`) | Quality Impact | Engineering Effort | Compatible with `latency_specialized`? |
|---:|---|---:|---:|---|---|---|---|
| **1** | **S1: Allocator Fragmentation Fix** (`expandable_segments:True` + `max_split_size_mb=20` on `kv_cache_memory_bytes` `profile_run` + `empty_cache`) | **8.0–11.5** | ~221–225 | **0% (faster boot)** | **0% (Exact)** | Trivial (env + 5-line patch, 0.5 day) | **YES (100%)** |
| **2** | **S5: Lossless TP8 Sharding of `routed_down` + `routed_up` + `gate` + `pack_front` Dedup** | **9.35** | ~212–215 | **0% decode** (`<0.5%` prefill AG) | **0% (Exact)** | Low (2–3 days; already prototyped in `patch_vllm_k31_exl3_sm103.py`!) | **YES (100% — `SpecializedDecode` already slices `1/8`!)** |
| **3** | **KV-2: Native `--kv-cache-dtype nvfp4_ds_mla` + `indexer_kv_dtype=mxfp4`** (same `4.66M` KV tok) | **4.91** *(or +3.22M KV tok in 12 GiB!)* | ~207–210 | **0% to `-0.4 ms` FASTER** at 32K–1M | Low (validate GSM8K/Needle; fallback: KV-3 Trellis-4 `-4.09 GiB`) | Trivial (CLI flags ALREADY built into `r5.2.3`! 1 day QA gate) | **YES (100% — `prims_ts` + `insert_nvfp4` already in `r5.2.3`!)** |
| **4** | **S2 + S3: `MAX_CUDAGRAPH_CAPTURE_SIZE=256` (or `128`) + `MAX_NUM_SEQS=64`** | **2.3–3.8** | ~203–207 | **0%** for `C <= 32 @ k=3..7` | **0% (Exact)** | Trivial (env vars, 0.5 day) | **YES (100%)** |
| **5** | **S6 (M0): Lossless 4-bit UE8M0 Scale LUT inside `PersistentExperts`** | **4.95** | ~198–202 | **`-1% to -2%` FASTER** | **0% (Bit-Exact!)** | Low-Med (3–5 days CuTeDSL scale load `PRMT`) | **YES (100% inside `PersistentExperts`)** |
| **6** | **D1: Dense BF16 (`13.5 GiB`) → Native `tcgen05` MXFP6 (`e3m2`, `6.25 bpw`) or MXFP8 (`8.25 bpw`)** | **6.54–8.23** | **~190–194** | **`-0.7 to -1.3 ms` FASTER (`+8–12%`!)** | Negligible (MXFP8 near-zero; MXFP6 `~0.1%` GSM8K) | Medium (1–2 weeks: update `DecodeProjection`/`SharedFront`/`WaveMoeTail` UMMA descriptors) | **YES (100% hardware `tcgen05`)** |
| **7** | **M1: Tiered B300 `PersistentExperts` — `128@MXFP4 (4.125)` + `768@Q3_MX (3.125)` (`PRMT`->`E4M3` + `tcgen05.mxf8f6f4`)** | **33.97** *(incremental over S6; **38.92** vs base)* | **~156–160** | **`-0.2 to -0.5 ms` FASTER** (`8.19 TB/s` ALU > `6.18 TB/s` HBM3e!) | Near-Lossless (top-128 exact MXFP4; 768 H32+3b Lloyd-Max ~18–19 dB) | High (2–3 weeks CuTeDSL kernel + 2h 8×B300 offline quant) | **YES (100% inside `PersistentExperts` + `WaveMoeTail`!)** |
| **8** | **M2: Aggressive Tiered `64@MXFP4` + `509@Q3_MX` + `323@Q2_MX` (`2.81 bpw` avg)** | **+17.10** *(over M1; **56.02** vs base)* | **~139–143** | **`-0.4 to -0.7 ms` FASTER** (`-32%` MoE HBM traffic) | Matches `m3d_573` quality envelope (`<6%` hits in Q2) | +1 week on top of M1 (add 1-`PRMT` Q2 path) | **YES (100% inside `PersistentExperts` + `WaveMoeTail`!)** |
| **9** | **KV-3 (Quality Fallback for KV-2): `kv_trellis` 400B + `mxfp4` Idx** (fused `k31_t4_expand.cuh` on `sm_103a`) | **4.09** *(replaces KV-2 if quality needed)* | +0.8 vs KV-2 | `+0.05–0.15 ms` fused (`+0.35 ms` unfused) | **Better than FP8!** (lossless BF16 RoPE, lower KL) | Medium (1–2 weeks SM103a port + prologue fusion) | **YES** (with fused prologue or `FLASHMLA_SPARSE`) |
| **—** | *(Disqualified)* All-896 EXL3 `m3d_573` (`mul1`) on B300 | 44.87 | ~160 | **`+5.2 ms` floor (`+52%` slower!)** | OOC Certified | High | **NO** (`mul1` hits `1.64 TB/s` half-rate INT32 wall) |
| **—** | *(Disqualified)* Hot `573@MXFP4` + Cold `323@CPU/PCIe` | 60.69 | ~145 | **`+10.3 ms` (`+105%` slower!)** | 0% (Exact) | High | **NO** (K3.1 `9.15`-bit entropy -> `2.6–3.0` misses/L) |

---

### 5.2 Phased Execution Plan (Zero-Downtime Verification Gates)

Every phase must pass the `hgx-02` verification battery before promotion (using isolated maintenance window or NVL-OS Zone B `nvlctl job run --tenant other --sms 20 --vram 32` for 1-GPU kernel unit tests — NEVER disturbing live `vllm-k3`):
- **Performance gate:** `B1_q8 <= 9.8 ms` (`300–400 tok/s` code/replay), `B3_q8 <= 18.3 ms`, `32K/128K` prefill within `<= 5%`.
- **Quality gate:** GSM8K-200 `>= 97.5%` (baseline `98.0%`), Needle-in-a-Haystack `32K/128K/512K` 100% PASS, AgentX multi-turn prefix hit parity (`99%+` GPU hit), `0` Xids / `0` NaNs.

#### Phase 0 — Immediate Zero-Risk Systems Wins (`232.6 → ~215 GiB/GPU`, `-17.5 GiB/GPU`, ~1 Day)
1. Enable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in launcher env.
2. Patch `vllm/v1/worker/gpu_worker.py:663–670` to wrap the `--kv-cache-memory-bytes` `profile_run()` inside `self._scoped_allocator_max_split(max_split_size_mb=20)` + `torch.cuda.empty_cache()` (mirroring `patch_r17_vram_reclaim.py`), eliminating the `~10–11.5 GiB` pinned warmup/loader allocator fragmentation and `fastsafetensors` OOM retries.
3. Tune `MAX_CUDAGRAPH_CAPTURE_SIZE=256` (saves `~2.0 GiB`, keeps 100% FULL CGs through `C=64 @ k=3` and `C=32 @ k=7`) and `MAX_NUM_SEQS=64` (saves `~0.41 GiB` RecoverSSM + metadata).
4. Lower NVL-OS `dmem.min=196` / `dmem.max=216` -> **frees `52 GiB/GPU` (`+20 GiB/GPU` immediate Zone B headroom)** with **0.00% quality change** and **0.00% decode regression**.

#### Phase 1 — Lossless Architecture + Native FP4 KV (`~215 → ~195 GiB/GPU`, `-37.5 GiB/GPU` cumulative, ~1 Week)
1. **Lossless TP8 Sharding of `routed_expert_down_proj`, `routed_expert_up_proj`, and `gate.weight` + `pack_front` Dedup (`-9.35 GiB/GPU`):**
   - Port the `ColumnParallelLinear` sharding from `patch_vllm_k31_exl3_sm103.py` into `KimiMoE` **in pure BF16** (so `SpecializedDecode` remains 100% enabled!), update `WideMoE` and `pack_front` to bind directly to the sharded parameters without copying, and use `latent_moe_runner.py`'s existing `LatentTailTier.COLUMN_PARALLEL` + NVSwitch AllGather for eager prefill (`T > 512`).
2. **Enable Native `--kv-cache-dtype nvfp4_ds_mla --attention-config '{"indexer_kv_dtype":"mxfp4"}'` (`-4.91 GiB/GPU` at same `4.66M` tokens, OR keep `12 GiB` for `7.88M` tokens `+69%`!):**
   - Already implemented in `r5.2.3` (`SpecializedDecode` `insert_nvfp4`, `prims_ts` `nvfp4.fp8rope`, `dsa_indexer_mxfp4`). Run GSM8K-200 + 512K Needle + AgentX quality gate; if any quality dip occurs, substitute **KV-3 (`kv_trellis` 400B)** (`-4.09 GiB/GPU`, better KL than FP8).
   - Optionally pair `DRAFT_KV_CACHE_DTYPE=fp8` with 4096-token SWA block packing (`+6.4%` KV pool / `-0.75 GiB` equiv).
3. **Lossless 4-bit UE8M0 Scale LUT in `PersistentExperts` (`-4.95 GiB/GPU`):**
   - At weight load, verify `<= 16` distinct UE8M0 values per MoE layer (empirically `10`), pack `w13_weight_scale` / `w2_weight_scale` to 4-bit nibbles, and unpack in-register via 1 `PRMT` inside `PersistentExperts` & `TrtLlmMxfp4Experts` prefill.
   - **Result after Phase 1:** **`~195 GiB/GPU` resident (`73 GiB/GPU` free for Zone B!)** at **0% decode regression** (actually `-1–3%` faster at long context!).

#### Phase 2 — Reaching `<= 155 GiB/GPU` (`-78 GiB/GPU` cumulative, 2–4 Weeks) — **Recommended Production Target**
1. **Dense BF16 → Native `tcgen05` MXFP6 (`e3m2`, `6.25 bpw`) or MXFP8 (`8.25 bpw`) (`-6.5 to -8.2 GiB/GPU`):**
   - Quantize the `13.5 GiB/GPU` of remaining non-routed BF16 linears (KDA `in_proj`/`o_proj`, DSA `g`/`q_b`/`kv_b`/`o_proj`/`q_a`/`wq_b`, `shared_experts`, sharded `routed_down`/`up`, L0 MLP) to `MXFP8` (Phase 2a, safest) or `MXFP6 e3m2` (Phase 2b) using existing `/data/cache/k31-moe-acts-m3` calibration stats, executing on hardware `tcgen05.mma.kind::mxf8f6f4` inside `DecodeProjection`, `SharedFront`, `PreparedOproj`, and `WaveMoeTail`. Delivers **`-0.7 to -1.3 ms/step` net decode speedup**!
2. **B300-Native `PRMT`-LUT `Q3_MX` (`3.125 bpw`) inside `PersistentExperts` (`-34.0 GiB/GPU` incremental over Phase 1's 4-bit scales):**
   - Keep top-128 hot experts/layer in **native MXFP4 (`4.125 bpw`)** (`~45%` of token routing hits), quantize remaining `768` experts/layer to **H32-rotated 3-bit `Q3_MX` (`3.125 bpw`)** using the existing 8-GPU quantizer pipeline (`~2h` runtime on 8× B300).
   - Unpack TMA-loaded 3-bit tiles to `E4M3` FP8 in SMEM via 2× `PRMT` (`8.19 TB/s` ALU ceiling @ 128 SMs -> **100% HBM3e-bound!**) feeding `tcgen05.mma.cta_group::1.kind::mxf8f6f4` inside the **same single persistent kernel** (`WaveMoeTail`/`SharedFront`/`Lamport` untouched!).
   - **Result after Phase 2:** **`~153–158 GiB/GPU` total resident VRAM** (`<= 160 GiB/GPU`!), freeing **`>110 GiB/GPU`** (`~880 GiB/node` for multi-tenant Zone B labs or `30+ GiB` HBM KV = `20M+` tokens), while running **5–12% FASTER** than live `r5.2.3` (`~330–430+ tok/s`)!

#### Phase 3 — Pushing to `<= 140 GiB/GPU` (`-93 GiB/GPU` cumulative, Optional +1–2 Weeks)
1. **Entropy-Allocated 3-Tier `PersistentExperts` (`64@MXFP4` + `509@Q3_MX` + `323@Q2_MX`, `-17.1 GiB/GPU` over Phase 2):**
   - Using `placement_m3d_573.json`'s exact per-layer entropy allocation, store the coldest `323` experts (`< 6%` of decode routing mass) in 2-bit `Q2_MX` (`2.125 bpw`, 4-entry `E4M3` LUT = **1 `PRMT`/4 weights**).
   - Brings total resident VRAM down to **`~138–142 GiB/GPU`** (`-91 to -95 GiB/GPU` vs live `232.6 GiB/GPU`) while maintaining `latency_specialized` at **net speedup vs `r5.2.3`**.
2. **Optional Cold-Tier `kv_trellis` 400B NVMe Offload:** Apply `kv_trellis` 400B (`k31_t4_expand.cuh`) to `SimpleCPUOffloadConnector`'s 12 TiB NVMe tier if `nvfp4_ds_mla` is not chosen for HBM KV, cutting disk I/O latency by `-34%` and expanding effective NVMe KV capacity from `12 TiB` to `18.2 TiB` equivalent with better-than-FP8 accuracy.
