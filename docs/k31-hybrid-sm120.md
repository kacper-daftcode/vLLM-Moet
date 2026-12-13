# Kimi-K3.1-Pro Hybrid (`r18`) on 8× RTX PRO 6000 (`sm_120`)

Serves `moonshotai/Kimi-K3.1-Pro` (1T+ MoE, 93 layers: 69 KDA linear-attention + 24 Gated-DSA
sparse-MLA layers, 896 routed experts top-16, 512K+ context) on **8× RTX PRO 6000 Blackwell (96 GB,
PCIe, no NVLink)** by combining Plan M3d EXL3 + EWMA MXFP4 hybrid MoE residency, an in-graph AVX-512
CPU expert tier + PCIe Gen5 UVA decode split, 4-bit `trellis-kv`, custom SM120 EXL3/communication
kernels, Dual-NUMA v2 compact KV offload, and the `Inferact/Kimi-K3.1-Pro-DSpark` GQA SW2048 drafter
(`k ≤ 7`).

- **Agent recipe:** [`recipes/kimi-k31-hybrid-8xpro6000.md`](../recipes/kimi-k31-hybrid-8xpro6000.md)
- **Kernels, patchers & tests:** `tools/k31_sm120/` (`cpu_moe/`, `cpu_tier/`, `exl3_moe/`,
  `exl3_quant/`, `fast_sm120/`, `kv_trellis/`, `b12x_compact_situ/`)
- **Image layers & launcher:** `docker/sm120/k31_hybrid/` (`Dockerfile`..`Dockerfile.r18`),
  `docker/sm120/run-k31-hybrid-r13.sh`, host tuning in `docker/sm120/host/{tune-pcie-k31,tune-cpu-numa-k31,disable-pcie-acs}.sh`

## Key SM120 Components (`r10`..`r18`)

| layer | component | what it does |
|---|---|---|
| Hybrid MoE (`r13`–`r15`) | Plan M3d EXL3 + EWMA MXFP4 + CPU AVX-512 tier + PCIe Gen5 UVA split | Keeps dense weights (EXL3 6 bpw), KV cache, and hot/EWMA-promoted experts resident across 8× 96 GB cards while executing cold misses on dual-socket Zen4/AVX-512 + PCIe split inside FULL CUDA graphs (`C=1..8`, `T ≤ 8`) |
| 1-Launch EXL3 & MoE Fusion (`r17`) | `k31_exl3_linear_sm120.cu`, `k31_exl3_moe_sm120.cu` (`STACK=0, LOCAL=0`) | 1-launch fused SM120 EXL3 K=6 decode (`1,962 → 654` launches/step) + dual-weight 1-launch for DSA Groups A/B (`q_a+g`, `q_b+wq_index`) + EXL3 MoE decode `6 → 3` launch fusion (`−276` launches/step) |
| PCIe IPC Collectives (`r17`) | `k31_pcie_ipc_ag_sm120.cu`, `k31_dcp_hypercube_sm120.cu` | 3-stage 4+4 recursive-doubling PCIe IPC AllGather (`2.0–3.5×` vs NCCL, 0 bit-diff) + 1-launch 3-level Hypercube `PIX(r^1) → PHB(r^2) → SYS(r^4)` DCP LSE reduce-scatter (`3.8×` @ T=2 up to **`11.68×`** @ T=8, `−15.4 ms/step`, cutting cross-socket xGMI traffic 4×) |
| Decode Turbo & Native KDA (`r10`–`r16`) | `k31_kda_recoverssm_sm120.cu`, `k31_fast_ops_sm120.cu`, `cpu_tier_cuda.cu` | Native SM120 KDA RecoverSSM + 64 MiB hardware L2 persist + `L2::evict_first` + BF16 strided GEMV (`11.3×` on KDA T=2) + fused DSA `kv_a+wkv_index` (`3.16×`) + persistent bounded-CTA repack + non-blocking async adaptive DSpark |
| KV & Drafter (`r13`, `r17`–`r18`) | `k31_trellis_kv_sm120.cu`, `k31_compact_kv_offload_v2.py`, `patch_r18_dspark_gqa.py` | 4-bit `trellis-kv` + Dual-NUMA v2 compact RAM/NVMe KV offload + `+0.85 GiB/GPU` VRAM reclaim + `Inferact/Kimi-K3.1-Pro-DSpark` 5-layer GQA SW2048 drafter (`k ≤ 7`, `VLLM_MOET_K31_EXL3_SKIP_DRAFT=1`, 18 FULL CGs) |

## Measured Silicon Results (`r18`, 8× RTX PRO 6000 SM120)

Verified live on 8× RTX PRO 6000 (`MAX_NUM_SEQS=8`, `EXL3_MOE_MAX_GB=58.5`, `DYN_SLOTS=52`,
PCIe ACS disabled, `RO=0` mandatory on Genoa xGMI):

| metric | `r15` | `r17` (MLA preview draft) | **`r18` (GQA SW2048 DSpark, `k ≤ 7`)** | delta vs `r15` |
|---|---:|---:|---:|---:|
| C=1 `code_256` | `37.6 tok/s` | `48.25 tok/s` | **`60.63 tok/s`** (`MAL=3.05`) | **`+61.4%`** |
| C=1 `math_256` | `39.9 tok/s` | `52.94 tok/s` | **`61.39 tok/s`** (`MAL=3.51`) | **`+54.0%`** |
| C=1 `polish_256` | `41.7 tok/s` | `49.92 tok/s` | **`56.04 tok/s`** | **`+34.3%`** |
| C=1 `verbatim_400` | `54.4 tok/s` | `67.22 tok/s` | **`69.25 tok/s`** (`MAL=7.69`, 100% acc) | **`+27.3%`** |
| Continuous Batching `C=2` | `47.7 tok/s` | `59.18 tok/s` | **`67.55 tok/s`** dec agg | **`+41.7%`** |
| Continuous Batching `C=8` | — | `90.83` (`81.24` wall) | **`89.82` dec agg (`80.10` wall)** | `8/8` coherent |
| GPU KV cache pool (`524K` ctx, `LANGUAGE_ONLY=1`) | `529,925` tok | `529,925` tok (`1.01×`) | **`1,448,690` tok (`2.76× @ 524K`)** | **`+2.73×`** |
| MoonViT3d vision (`LANGUAGE_ONLY=0`, default) | — | — | **`986,489` GPU KV (`1.88× @ 524K`)**; 1241×1754 OCR `2.57 s`, multi-image PASS | `0.83 GiB` ViT |
| OOC parity (`dijkstra`, `agent_json`) | — | exact `397/397` | **6/6 PASS (`615/615` & `397/397`, up to `2.03×` vs `r10`)** | 0 bit-diff |
