# vLLM-Moet

Bare-metal inference stacks for frontier Mixture-of-Experts and dense models on **NVIDIA Blackwell**
(`sm_120`: RTX PRO 6000 & RTX 5090; `sm_103a`: HGX B300) — where stock vLLM either refuses to run
or leaves 2× performance and half the context on the table.

**Recipes, agent prompts & writeups:** **[thepiratelab.com](https://thepiratelab.com)**

## What's under the hood

- **Hand-scheduled Blackwell SASS (`cubit`)** — 612 SM120 cubins assembled directly without
  `ptxas` compromises (`sparse_mla_prefill_v46` hiding KV gathers in `HMMA` shadows,
  warp-specialized 8+8 EXL3 prefill with `HMMA Y=1`, `L2::evict_first` MoE & EXL3 decode, L3
  zero-MOV spliced `fc1`/`fc2`, Kimi-K3.1 EXL3 K=6 & 3-level Hypercube PCIe IPC collectives, and
  the 277 EXL3 dense, Split-K and fused-epilogue kernels of NemoChonk-Flash), every cubin verified
  by `cubit` before it ships.
- **Post-compile binary rewriting (`sasskit`)** — compiled kernel libraries are rewritten at the
  SASS level (ALU port balancing `LOP3 → SGXT`, register-reuse hints, selective `L2::evict_first`
  load policies, barrier-preserving MMA interlocks, and `sasskit.physics` TDP/DVFS triage), and a
  rewrite ships only when `cubit` verifies the binary and a cold-L2 dual-process AB/BA run on
  silicon is faster with 0 bit diffs: 473 sites in five NemoChonk-Flash binaries on `nemochonk-r8`,
  ten kernels in five binaries on `nemochonk-flash-r13`, and 8 `bf16_replica_gemm_sm120`
  `chain`/`chain_ring` kernels via `tools/dsv41_sm120/patch_dsv41_so_sasskit.py` (`+7.5%..+15.1%`
  on served `weights_proj` `5120→32`, up to `+23.2%` / `1.303×` at `N=16384`, `15/15`, 0 bit diffs).
- **EXL3 trunks under native MXFP4 experts (NemoChonk Turbo)** — a Hessian-calibrated EXL3
  `7/6-bpw` dense trunk next to the checkpoint's own MXFP4 routed experts (`KL 0.00295` against
  BF16, `99/100` GSM8K) frees the VRAM for a `3.61M`-token FP8 KV pool and, with fused one-launch
  kernels, takes the 422B NemoChonk-Flash to `153.7 steps/s` on 4× RTX PRO 6000 (`348–488 tok/s` on
  one stream; the untouched official BF16 checkpoint on the same image reaches `116.2 steps/s`,
  `242–355 tok/s` C=1, `772` C=8); the same design serves NemoChonk-Nano with vision and a 1M
  context from two RTX 5090s at `698–748 tok/s`.
- **Bit-exact GPU+CPU MoE inside CUDA graphs** — AVX-512 MXFP4 CPU experts + `io_uring` NVMe
  Engram streaming run DeepSeek-V4.1-Flash at full precision on 1–4× RTX 5090 (`147 tok/s`, 0 bit
  mismatches vs all-GPU). A CPU tier of the same kind serves the 422B NemoChonk-Flash from two RTX
  PRO 6000s (`384/512` experts per layer resident, `99.6%` of expert calls on the GPUs,
  `172–237 tok/s` C=1, `379` C=8, `99/100` GSM8K), from one RTX PRO 6000 (`55–88 tok/s` at 524K
  VRAM, up to `92` FP8, `99/100` GSM8K), from four RTX 5090s (`r14`, `180–212 tok/s`, `99/100`
  GSM8K, `524K VRAM / 1M UVA`), or from two RTX 5090s (`r15`, `111–120 tok/s`, `107` C=8, `99/100`
  GSM8K, `524K VRAM / 1M UVA`), and the 95B NemoChonk-Nano from a single RTX 5090 (`349–367 tok/s`).
- **Sub-byte KV formats & Cold-RAM UVA (`trellis-kv` + NVFP4)** — 4-bit L=12 `trellis-kv` in two
  live engines: Qwen4 QSA (`132 B/vec`, 36 KB fused-SMEM Viterbi encoder, 2.22× lower KL than
  Qwen4's own QAT NVFP4 KV) + **Cold-RAM NUMA-local UVA** with 2-stage block-dedup & `uint4`
  burst-gather (**native 1M context at 258 tok/s on one 32 GB RTX 5090 / 64 GB RAM**), Kimi-K3.1
  Trellis-4 MLA (`400 B` vs `656 B` FP8 with `0 µs` pre-rotated `W_UK_T`/`W_UV`), and native SM120
  NVFP4 + MXFP4 indexer KV (**4.2× GPU KV** on DeepSeek-V4.1: `6.30M` vs `1.49M` official).
- **NUMA-local zero-stall multi-tier KV offload** — eliminates stock vLLM's ~50% PyTorch
  power-of-two pinned-RAM waste, Docker-seccomp NUMA imbalance, and 85–220 ms/step pageable
  `cudaHostRegister` race stalls via single-mmap PCIe-NUMA pinning (**+61.6% host KV**, `479K`
  reload in `1.55 s` = `59×` vs cold), cross-process `flock` async staging (`kv_swap_async`),
  Dual-NUMA `O_DIRECT` `pwritev`/`preadv` + ARC NVMe tiering (`K31CompactTieringSpec`), and
  hybrid KDA/SWA prefix-hit recovery (`RecoverSSM` + CoW `SlidingWindowManager`).
- **Per-expert mixed EXL3 (`3.08 bpw`) + `Exl3Arena`** — sensitivity-selected per-expert `K=3/K=4`
  packed into exact 128 MiB power-of-2 slabs (zero caching-allocator rounding) puts **753B GLM-5.3
  at 750K context on just 4× RTX PRO 6000** (`839K` GPU KV) and 1M on 8×.
- **Bare-metal silicon levers** — PCIe P2P push collectives (with zero-patch consumer P2P via
  `rtx-p2p`), GDDR7/HBM3e hardware VMM compression (`CU_MEM_ALLOCATION_COMP_GENERIC`), 2 MiB host
  PTEs, BIOS 128 GiB ReBAR 1:1 BAR1, and deterministic token-major gathers.
- **Bit-exact verification discipline** — every optimization sits behind a runtime switch, gated by
  op-level `torch.equal` tests, paired ABBA boots, and zero-Xid silicon runs.

## Served recipes & headline results

<!-- BEGIN RECIPES TABLE -->
| model | hardware | headline results | recipe & blog |
|---|---|---|---|
| **DeepSeek-V4.1-Flash-1214 (native)** | 4× RTX PRO 6000 (96 GB) | **859 p50** (895–907 p1) C=1 · **2,184** C=8 · **36.8K** PF · **99%** GSM8K (DS4.1-1214) | [recipe](recipes/deepseek-v41-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/deepseek-v41-4xpro6000) · [doc](docs/dsv41-sm120.md) |
| **DeepSeek-V4.1-Flash-1214 (MoET Hybrid)** | 1–4× RTX 5090 (32 GB) / 1–2× PRO 6000 | **147** short / **94** BRRR C=1 · **4.7K** PF · **512K** ctx (bit-exact GPU+CPU MoE) | [recipe](recipes/deepseek-v41-hybrid-5090.md) · [blog](https://thepiratelab.com/recipes/deepseek-v41-hybrid-5090) · [doc](docs/moet-hybrid.md) |
| **GLM-5.4 (753B / 106-slot, NVFP4 + DFlash2)** | 8× RTX PRO 6000 (96 GB) | **111–171** C=1 (`18.6 ms/step`) · **947–1,010** C=32 (`3.13×`) · **6.54K** PF · **1.08M–2.11M pure VRAM** | [recipe](recipes/glm54-nvfp4-8xpro6000.md) · [blog](https://thepiratelab.com/recipes/glm54-nvfp4-8xpro6000) · [doc](docs/glm54-sm120.md) |
| **GLM-5.4 (753B / 106-slot, EXL3 3.08 bpw + Vision)** | 8× RTX PRO 6000 (96 GB) | **102–122** C=1 (`19.9 ms/step`) · **787–865** `DP2×TP4` (64 streams) · **5.47K** PF · **3.08M pure VRAM** (M9 PP2) | [recipe](recipes/glm54-exl3-8xpro6000.md) · [blog](https://thepiratelab.com/recipes/glm54-exl3-8xpro6000) · [doc](docs/glm54-sm120.md) |
| **GLM-5.4 (753B / 106-slot, EXL3 3.08 bpw + Vision)** | 4× RTX PRO 6000 (96 GB) | **93–118** C=1 (`22.5 ms/step`) · **392–436** C=32 (`727` EN) · **2.74K** PF · **335K pure VRAM** · **BF16 Vision** | [recipe](recipes/glm54-exl3-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/glm54-exl3-4xpro6000) · [doc](docs/glm54-sm120.md) |
| **GLM-5.3 (753B, EXL3 3.08 bpw)** | 4× RTX PRO 6000 (96 GB) | **118** C=1 · **646** C=32 · **2.7K** PF · **750K ctx** (`839K` GPU KV, `Exl3Arena`) | [recipe](recipes/glm53-exl3-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/glm53-exl3-4xpro6000) · [doc](docs/glm53-sm120.md) |
| **GLM-5.3 (753B, EXL3 3.08 bpw)** | 8× RTX PRO 6000 (96 GB) | **166** C=1 · **512** C=8 · **1,087–1,122** C=32 · **6.0K** PF · **1M ctx** (`2.91M+4.53M` KV) | [recipe](recipes/glm53-exl3-8xpro6000.md) · [blog](https://thepiratelab.com/recipes/glm53-exl3-8xpro6000) · [doc](docs/glm53-sm120.md) |
| **Kimi-K3.1-Pro (Hybrid r18 + DSpark)** | 8× RTX PRO 6000 (96 GB, PCIe) | **60.6** code / **69.3** verb C=1 · **89.8** C=8 · **1.45M** GPU KV (Hypercube + EXL3) | [recipe](recipes/kimi-k31-hybrid-8xpro6000.md) · [blog](https://thepiratelab.com/recipes/kimi-k31-hybrid-8xpro6000) · [doc](docs/k31-hybrid-sm120.md) |
| **Qwen4-35B-A3B (EXL3 5.75 + trellis-kv)** | 1× RTX 5090 (32 GB, ≥64 GB RAM) | **392** (404 peak) C=1 · **1,308** C=8 · **1M ctx** on 1× 32 GB card (`trellis-kv`) | [recipe](recipes/qwen4-35b-exl3-1x5090.md) · [blog](https://thepiratelab.com/recipes/qwen4-35b-exl3-1x5090) · [doc](docs/qwen4-sm120.md) |
| **Qwen3.8-Flash-Next-FP8 (177B-A6B)** | 4× RTX PRO 6000 (96 GB) | **346** code / **243** prose C=1 (`98.5` vs `65` steps/s) · **13.2K** PF · **2.28M** KV | [recipe](recipes/qwen38-flash-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/qwen38-flash-4xpro6000) · [doc](docs/qwen38-sm120.md) |
| **Ripple-65B Preview (+ DFlash2)** | 4× RTX PRO 6000 (96 GB) | **740** C=1 · **3,350** C=8 · **5,800** C=32 (630/5,100 NVFP4) · **512K** ctx | [recipe](recipes/ripple-65b-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/ripple-65b-4xpro6000) · [doc](docs/ripple-sm120.md) |
| **Inkling-2-Small (594B MoE)** | 4× RTX PRO 6000 (96 GB) | **490** C=1 · **1,840** C=8 · **4,200** C=32 · day-0 `sm_100` → `sm_120` port | [recipe](recipes/inkling2-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/inkling2-4xpro6000) · [doc](docs/inkling2-sm120.md) |
| **Kimi-K3.1-Pro (+ DSpark)** | 8× B300 HGX (275 GiB HBM3e) | **252** C=1 (+77% vs stock) · **1,964** C=32 · **15.1M** GPU KV (`sm_103a` 148-SM unlock) | [recipe](recipes/kimi-k31-8xb300.md) · [blog](https://thepiratelab.com/recipes/kimi-k31-8xb300) · [doc](tools/k3_b300/README.md) |
| **NemoChonk-Flash-422B-A24B (Turbo EXL3 + cubit SASS)** | 4× RTX PRO 6000 (96 GB) | **348–488** C=1 (`154` steps/s) · **770** C=8 · **8.5K** PF · **1M ctx** (`3.61M` KV) · **99%** GSM8K | [recipe](recipes/nemochonk-flash-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-4xpro6000) · [doc](docs/nemochonk-flash-pro6000-sm120.md) |
| **NemoChonk-Flash-422B-A24B (Official BF16 checkpoint)** | 4× RTX PRO 6000 (96 GB) | **242–355** C=1 (`116` steps/s) · **772** C=8 · **8.6K** PF · **1M ctx** · **99%** GSM8K (official BF16) | [recipe](recipes/nemochonk-flash-bf16-4xpro6000.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-bf16-4xpro6000) · [doc](docs/nemochonk-sm120.md) |
| **NemoChonk-Flash-422B-A24B (Hybrid-Turbo EXL3 + CPU spillover)** | 2× RTX PRO 6000 (96 GB, ≥256 GB RAM) | **172–237** C=1 · **379** C=8 · **1M ctx** at **157–239** · **99.6%** GPU hits · **99%** GSM8K on **2× PRO 6000** | [recipe](recipes/nemochonk-flash-2xpro6000.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-2xpro6000) · [doc](docs/nemochonk-flash-pro6000-sm120.md) |
| **NemoChonk-Flash-422B-A24B (MoET Hybrid EXL3 + CPU tier)** | 1× RTX PRO 6000 (96 GB, ≥256 GB RAM) | **55–88** C=1 (92 speed) · **59** C=2 · **524K VRAM / 1M UVA** · **99%** GSM8K · Pixtral Vision on **1× PRO 6000** | [recipe](recipes/nemochonk-flash-1xpro6000.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-1xpro6000) · [doc](docs/nemochonk-flash-pro6000-sm120.md) |
| **NemoChonk-Flash-422B-A24B (4x 5090 MoET Hybrid EXL3 + CPU tier)** | 4× RTX 5090 (32 GB, ≥256 GB RAM) | **180–212** C=1 (**196** @ 600W) · **196** C=8 · **524K VRAM / 1M UVA** · **99%** GSM8K · Pixtral Vision on **4× RTX 5090** | [recipe](recipes/nemochonk-flash-4x5090.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-4x5090) · [doc](docs/nemochonk-flash-pro6000-sm120.md) |
| **NemoChonk-Flash-422B-A24B (2x 5090 MoET Hybrid EXL3 + CPU tier)** | 2× RTX 5090 (32 GB, ≥256 GB RAM) | **111–120** C=1 (**71–79** Fraser/code) · **107** C=8 · **524K VRAM / 1M UVA** · **99%** GSM8K · Pixtral Vision on **2× RTX 5090** | [recipe](recipes/nemochonk-flash-2x5090.md) · [blog](https://thepiratelab.com/recipes/nemochonk-flash-2x5090) · [doc](docs/nemochonk-flash-pro6000-sm120.md) |
| **NemoChonk-Nano-95B-A7B (Turbo EXL3 + trellis-kv)** | 2× RTX 5090 (32 GB) | **748** (600W) / **698** (400W) C=1 · **1,253** C=8 · **17.5K** PF · **98%** GSM8K · Pixtral Vision on **2× 5090** | [recipe](recipes/nemochonk-nano-2x5090.md) · [blog](https://thepiratelab.com/recipes/nemochonk-nano-2x5090) · [doc](docs/nemochonk-nano-sm120.md) |
| **NemoChonk-Nano-95B-A7B (MoET Hybrid + EXL3 + trellis-kv)** | 1× RTX 5090 (32 GB, ≥64 GB RAM) | **367** (600W) / **349** (400W) C=1 · **531K VRAM / 1M UVA** · **KL 0.0067** · Pixtral Vision on **1× 5090** | [recipe](recipes/nemochonk-nano-1x5090.md) · [blog](https://thepiratelab.com/recipes/nemochonk-nano-1x5090) · [doc](docs/nemochonk-nano-sm120.md) |
<!-- END RECIPES TABLE -->

Full silicon methodology, latency breakdowns, and historical sweeps:
[`docs/benchmarks/`](docs/benchmarks/README.md).

## Deploy with an AI agent

No manual install walls here — pick a recipe card on **[thepiratelab.com](https://thepiratelab.com)**
and paste its prompt into your coding agent (or point your agent directly at
[`recipes/<id>.md`](recipes/README.md)). Each runbook pairs with automated host pre-flight
(`tools/moet_preflight.py <id>`), pre-built `ghcr.io/kacper-daftcode/vllm-moet` images (with
Dockerfile fallbacks), HuggingFace checkpoints (`thepiratelab/*` unified packs & official models),
exact launcher flags, and a post-deploy verification gate (`tools/moet_verify.py <id>`).
Machine-readable catalog: [`recipes/catalog.json`](recipes/catalog.json).

## Ecosystem

- **[thepiratelab.com](https://thepiratelab.com)** — recipe cards, benchmark writeups, and copy-paste agent prompts
- **[blackwellsmatter.com](https://blackwellsmatter.com)** — empirical Blackwell silicon laws (#001–#032), port maps & ISA field notes
- **[blackwell-isa](https://github.com/kacper-daftcode/blackwell-isa)** · **[cubit](https://github.com/kacper-daftcode/cubit)** — canonical 128-bit Blackwell ISA databases (`166,153` variants) and open-source Rust SASS assembler, symbolic RA, and RD8/RD9-guarded scheduler
- **[sasskit](https://github.com/kacper-daftcode/sasskit)** — post-compilation SASS auditor (38 RD1–RD9 rules), 14-pass rewriter, pure-stdlib `sasskit.physics` TDP/DVFS predictor, and dual-process `.so` AB/BA certifier
- **[trellis-kv](https://github.com/kacper-daftcode/trellis-kv)** — standalone 4-bit trellis-coded KV cache specification, codebooks & benchmarks
- **[rtx-p2p](https://github.com/kacper-daftcode/rtx-p2p)** — zero-patch PCIe P2P unlock for consumer RTX 5090 via GSP registry keys
- **[mercury](https://github.com/kacper-daftcode/mercury)** — `LD_PRELOAD` exposing all 949 internal `ptxas` scheduling knobs

## Deep-dive documentation

- **Per-line references:** [DeepSeek-V4.1 native](docs/dsv41-sm120.md) ([internals](docs/dsv41-sm120-internals.md)) · [MoET Hybrid](docs/moet-hybrid.md) · [GLM-5.3 EXL3](docs/glm53-sm120.md) · [Kimi-K3.1 Hybrid 8× PRO 6000](docs/k31-hybrid-sm120.md) · [Qwen4-35B EXL3 + `trellis-kv`](docs/qwen4-sm120.md) · [Qwen3.8-Flash-Next](docs/qwen38-sm120.md) · [Ripple-65B](docs/ripple-sm120.md) · [Inkling-2-Small](docs/inkling2-sm120.md) · [Kimi-K3.1 B300](tools/k3_b300/README.md) · [NemoChonk-Flash-422B on 1–4× RTX PRO 6000 & 2–4× RTX 5090](docs/nemochonk-flash-pro6000-sm120.md) ([BF16 stack](docs/nemochonk-sm120.md)) · [NemoChonk-Nano-95B on RTX 5090](docs/nemochonk-nano-sm120.md)
- **Hardware & kernels:** [`kernels/MANIFEST.md`](kernels/MANIFEST.md) · [`docs/sm120-alu-subunits.md`](docs/sm120-alu-subunits.md) · [`docs/sm103a-microarch.md`](docs/sm103a-microarch.md) · [`tools/sm120_perf/`](tools/sm120_perf/README.md)
- **Releases & rules:** [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`AGENTS.md`](AGENTS.md)

## Archived / superseded lines

<!-- BEGIN ARCHIVED TABLE -->
| line | status | reference |
|---|---|---|
| **2-bit experts on vLLM v0.24.0 (GLM-5.2, DS4-Flash, Kimi-K2.7)** | frozen | [docs/v024-2bit.md](docs/v024-2bit.md) — Hand-written SM120 2-bit SASS codebook + FP4 delta cache (`patch/`, `bench/`, `Dockerfile.sm120-v024`) |
| **Kimi-K3 + DSpark on 8× B300 (v0.32.0)** | superseded by K3.1-Pro | [docs/k3-b300-dspark-kv.md](docs/k3-b300-dspark-kv.md) — RecoverSSM + KV offload + SWA draft under DCP8 (`Dockerfile.b300-k3`, rollback kept) |
<!-- END ARCHIVED TABLE -->

## License

Apache License 2.0 ([LICENSE](LICENSE)); third-party attributions in [NOTICE](NOTICE).
