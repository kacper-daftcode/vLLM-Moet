# Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview on SM120 (1×, 2× and 4× RTX 5090)

Reference guide for running `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` parameters, `6.7B` active, `58.94 GiB` checkpoint) on one, two or four `sm_120` RTX 5090s (32 GiB GDDR7) from one image, `nemochonk-nano-r5`. The stack is the Flash stack of [`nemochonk-sm120.md`](nemochonk-sm120.md) at the Nano's widths (`H=3072`, `H_latent=768`), plus what 32 GiB cards need: an EXL3 trunk, token embeddings in host RAM, a 4-bit KV cache and, on a single card, a CPU tier for the routed experts. Pixtral vision and autoregressive MTP drafting are on in all three configurations, and the routed experts are the checkpoint's own MXFP4 in all three.

## Configurations

| | 4× RTX 5090 | 2× RTX 5090 (Turbo) | 1× RTX 5090 (MoET Hybrid) |
|---|---|---|---|
| Recipe | [`nemochonk-nano-4x5090`](../recipes/nemochonk-nano-4x5090.md) | [`nemochonk-nano-2x5090`](../recipes/nemochonk-nano-2x5090.md) | [`nemochonk-nano-1x5090`](../recipes/nemochonk-nano-1x5090.md) |
| Launcher | `docker/sm120/run-nemochonk-nano.sh` | `docker/sm120/run-nemochonk-nano-2gpu-turbo.sh` | `docker/sm120/run-nemochonk-nano-1gpu.sh` |
| Tensor parallelism | TP=4 | TP=2 | TP=1 |
| Dense trunk | checkpoint BF16 | EXL3 `7/6 bpw` | EXL3 `7/6 bpw` |
| Routed experts (MXFP4) | all on the GPUs | all on the GPUs | GPU pool + AVX-512 CPU tier |
| Token embeddings | VRAM | host RAM (UVA) | host RAM (UVA) |
| KV cache | FP8 | FP8, or 4-bit `trellis-kv` in VRAM or host RAM | 4-bit `trellis-kv` in VRAM or host RAM, or FP8 |
| Context | `1M` | up to `1M` (`PROFILE=1m`; `262K` by default) | up to `1M` (`PROFILE=1m`; `524K` by default) |
| MTP draft tokens | `k=3` | `k=2` | `k=2` |
| Host | PCIe P2P ([`rtx-p2p`](https://github.com/kacper-daftcode/rtx-p2p)) | PCIe P2P ([`rtx-p2p`](https://github.com/kacper-daftcode/rtx-p2p)) | AVX-512 VNNI CPU, `>= 64 GiB` RAM |

## Build & Run

```bash
# Pre-built image, shared by the three configurations
docker pull ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5

# Or build it: the 1-GPU Dockerfile layers on the image of Dockerfile.sm120-nemochonk
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk -t vllm-moet-sm120:nemochonk-nano-r4 .
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-1gpu -t vllm-moet-sm120:nemochonk-nano-r5 .

export MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6

# 4x RTX 5090: BF16 trunk, 1M context
docker/sm120/run-nemochonk-nano.sh

# 2x RTX 5090 Turbo: EXL3 trunk, every expert on the GPUs; PROFILE=1m serves the 1M context
PROFILE=1m docker/sm120/run-nemochonk-nano-2gpu-turbo.sh

# 1x RTX 5090 Hybrid: build the expert store once, then launch; PROFILE=1m serves the 1M context
export STORE_DIR=/srv/nemochonk-nano-1gpu/store
python3 tools/nemochonk_sm120/nano_1gpu/build_nano_store.py --model-dir "$MODEL_DIR" --store-dir "$STORE_DIR"
PROFILE=1m docker/sm120/run-nemochonk-nano-1gpu.sh
```

The EXL3 pack is [`thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6`](https://huggingface.co/thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6) (`4.39 GiB`); the 2× and 1× configurations read it next to the official checkpoint. The launchers bind `127.0.0.1` by default (`BIND=""` exposes the port). The 2× and 1× launchers serve on port `8022` without prefix caching (`--no-enable-prefix-caching`); without `PROFILE` they start their default [profile](#launcher-profiles).

## What has to fit

The checkpoint holds `44.62 GiB` of MXFP4 routed experts (28 latent-MoE layers of 512 experts, `H_latent=768`, `N=4096`, top-10), `1.59 GiB` of MTP experts, `12.57 GiB` of BF16 trunk, embeddings, `lm_head` and vision, and `0.15 GiB` of FP32 block scales. Its 72 sublayers are 32 rank-3 Householder GDP layers, 8 DSA sparse-MQA layers, the 28 MoE layers and 4 dense FFNs over a 3-stream wide residual.

- **Four cards** hold all of it as released: BF16 trunk, vision and an FP8 KV pool of more than `1M` tokens.
- **Two cards** hold the BF16 trunk only without the vision tower and with a `57K`-token KV pool (`28.39 GiB` per card). With the EXL3 trunk and the embeddings in host RAM the weights take `25.94 GiB` per card, which leaves room for vision and a `406K`-token FP8 pool or `709K` tokens of `trellis-kv`; with the cache in host RAM the pool is `1.38M` tokens.
- **One card** cannot hold the routed experts at all (`46.22 GiB` with the MTP layer). It keeps part of every layer's experts in a resident pool (`20.94–22.18 GiB`) and computes the rest on the host CPU from a store in host RAM.

## BF16 trunk with tensor parallelism (4× RTX 5090)

`docker/sm120/run-nemochonk-nano.sh` serves the checkpoint's BF16 trunk (`--quantization mistral_bf16_mxfp4_mxfp8_routed_experts`) at TP=4 with the `SERVED=1` switches of the Flash stack ([switch matrix](nemochonk-sm120.md#opt-in-switch-matrix-served1)). On the Nano it keeps `VLLM_MOET_ZPLANE_LMHEAD=1` and leaves `VLLM_MOET_ZPLANE_BF16` and `VLLM_MOET_CE_AR` off.

- **Nano-specific SM120 additions (`nemochonk-nano-r4`):** multi-width P2P AR extended to `H=3072/768` + native single-peer full-duplex **TP=2 PDL P2P AR / Fused Wide-Residual / P2P All-Gather** (`64/64` bit-exact vs NCCL), in-register MXFP8 dynamic quant + swizzled UE8M0 scale + hardware `launch_pdl` in `p2p_ar_wide_sm120`, exact `bf16_gate_gemv_f32out` (`2×` less HBM for `moe.gate`), `sm120_bf16_small_n_gemv` wired to `indexer.wk_weights_proj` (`27.5 → 2.3 µs`), FP32 P2P All-Gather for target-verify logits, and zero-VRAM MTP `embed_tokens`/`lm_head` placeholders (`−1.50 GiB` startup spike, unlocking MTP on 2× 32 GB).
- **100% BF16 trunk:** eliminates `1.77 ms/step` of slow small-M `FlashInferCutlassMxfp8LinearKernel` calls (`15.6 µs` vs `4.8 µs` cuBLAS BF16) while serving exact checkpoint BF16 weights.
- **`ZPLANE_BF16` off:** the Nano's `[2304, 3072]` trunk shards sit below the bandwidth crossover where Zero-Plane 12+4 beats SM120 cuBLAS; leaving it off speeds up decode and frees about `1 GiB` per card for the KV pool.

The same launcher runs the BF16 and MXFP8 trunks at TP=2 (`TP=2 LANGUAGE_MODEL_ONLY=1`, `49K`–`65K` context, no vision). They are measured below; the 2× recipe serves the Turbo configuration instead.

| Hardware / Preset (400 W cap) | GPU KV | C=1 steps/s | `math_step` | `prime` / `fib` | Fraser greedy / sampled | C=4 / C=8 / C=16 agg | Cold PF `47K` | GSM8K-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4× 5090** Stock (`SERVED=0`, `k=3`) | `1.22M` (`1M`) | `102.1` | `246.0` | `225.3 / 243.8` | `190.1 / 187.6` | `583.6 / 860.0 / —` | `18.9K` | — |
| **4× 5090** `r4` BF16 trunk (`k=3`) | **`1.09M` (`1M`)** | **`207.7`** (`+103%`) | `523.9` | **`463.4 / 461.2`** | **`414.6 / 375.2`** | `827.2 / 1,114.8 / —` | `19.3K` | **`98–99/100`** |
| **4× 5090** `r4` BF16 trunk (`k=2`) | **`1.09M` (`1M`)** | **`226.6`** (`+122%`) | **`530.8`** | `434.6 / 453.1` | `410.7 / 372.1` | **`848.4 / 1,146.3 / 1,391.9`** | — | **`98/100`** (`1,528 tok/s`) |
| **2× 5090** Stock (`SERVED=0`, `k=3`) | `57K` (`49K`) | `81.7` | `206.7` | `172.3 / 173.0` | `146.0 / 151.1` | `430.1 / — / —` | `12.3K` | — |
| **2× 5090** `r4` MXFP8 trunk (`k=3`) | **`93.1K` (`65K`)** | `126.8` (`+55%`) | `323.3` | `265.1 / 267.2` | `229.9 / 228.1` | `517.7 / — / —` | `12.8K` | **`99/100`** (`770 tok/s`) |
| **2× 5090** `r4` BF16 trunk (`k=3` / `k=2`) | `57.3K` (`49K`) | **`135.5` / `153.8`** | **`340.7` / `392.9`** | **`286.4` / `310.1`** | **`258.5` / `275.6`** | **`502.9` / `534.0`** | **`13.4K`** | **`99/100`** (`843 tok/s`) |

`nemochonk-nano-r5` holds the step rate of these presets within `0.3%` (`207.1` / `226.6 steps/s` on four cards, `135.2` / `153.4` on two) with a KV pool of `1.05–1.07M` tokens on four cards. Record: [`benchmarks/nemochonk-nano-5090-2026-12-18.md`](benchmarks/nemochonk-nano-5090-2026-12-18.md).

## EXL3 trunk (`VLLM_MOET_NANO_EXL3_CKPT`)

With the variable set to the pack's directory, every dense linear the pack contains runs from its EXL3 weights; a linear the pack does not contain stays BF16. The routed experts are not touched.

- **Pack:** EXL3 MUL1 at `K=7` for the trunk (GDP, DSA, shared experts, dense FFN; mean proxy error `1.5e-5`, about `2.6 GiB` of VRAM) and at `K=6` for the Pixtral vision tower, `lm_head` and the MTP dense layers (`2.4e-5`, about `1.8 GiB`).
- **Wiring** (`nano_1gpu/patch_nano_1gpu.py`, `exl3_nano_linear.py`): the quantization config returns `Exl3NanoLinearMethod` for a `LinearBase` or `ParallelLMHead` whose prefix maps to pack keys. Fused modules map to several shards: GDP `wqkv_gate` to `wq, wk, wv, wo_gate`; DSA and MTP `qkv_proj` and vision `attention.wqkv` to `wq, wk, wv`; vision `feed_forward.w13` to `w1, w3`. The module registers an empty weight with a no-op loader, so the BF16 tensor it replaces is never loaded. The vision encoder, patch merger and vision-language adapter are rebuilt with the quantization config so that the pack applies to them.
- **Tensor parallelism** (`exl3_nano_ckpt.py`): a rank loads its slice of a linear along 128-aligned input or output ranges. The slice is exact, because EXL3's Hadamard rotation is block-diagonal in 128-element blocks.

A call takes one of three paths by its number of rows `M`:

| Rows | Path | Kernel |
|---|---|---|
| `2–16` on the shapes listed below | `cubit`-assembled SM120 SASS, `L2::evict_first`, `K=7` | `nano_1gpu/sass/dense_k7_m{8,16}_k{1536,2048,3072,4096}.cubin` (`regcount=64`, 4 CTAs per SM) |
| up to `32` (`16` from `65,536` outputs, as in `lm_head`) | fused multi-shard SM120 `HMMA.16816` kernel on the packed weights | `qwen4_exl3_dense_bf16` of the Qwen4 line's extension |
| above (prefill, vision) | reconstruct the weights, then cuBLAS BF16 GEMM | `reconstruct_had_slice` of `exllamav3_ext`, in slices of 16,384 output columns |

The SASS path applies to `K=7` linears with `1536`, `2048`, `3072` or `4096` input features and `2,048–24,576` output features, from the row count where it measured faster: `M >= 2` for at least `6,144` outputs, `M >= 5` for `2048` or `4096` inputs, `M >= 9` otherwise. Cold-L2 medians on RTX 5090, compiled kernel → SASS:

| Shape | Count | `M=2` | `M=3` | `M=8` | `M=16` |
|---|---:|---:|---:|---:|---:|
| GDP `wqkv_gate` (`3072 → 18432`, 4 shards) | 32 | `57.3 → 43.0 µs` (`1.33×`) | `59.4 → 43.0 µs` (`1.38×`) | `61.4 → 44.0 µs` (`1.40×`) | `67.6 → 47.0 µs` (`1.44×`) |
| Dense `w1` (`3072 → 12288`) | 4 | `47.1 → 31.7 µs` (`1.48×`) | `47.1 → 30.7 µs` (`1.53×`) | `49.1 → 31.7 µs` (`1.55×`) | `53.2 → 34.8 µs` (`1.53×`) |
| Shared `w2` / DSA `o_proj` (`4096 → 3072`) | 40 | `22.2 µs`, compiled kept | `22.5 µs`, compiled kept | `24.5 → 22.5 µs` (`1.09×`) | `30.4 → 22.5 µs` (`1.35×`) |
| GDP `wo` (`1536 → 3072`) | 32 | `14.3 µs`, compiled kept | `14.3 µs`, compiled kept | `16.4 µs`, compiled kept | `18.1 → 16.4 µs` (`1.11×`) |

At `M=3`, the row count of single-stream decode with `k=2`, the cubins save `593 µs` per step. The eight cubins are assembled with `CUBIT_VERIFY=1` and `CUBIT_VERIFY_FLOW=1` and listed in `nano_1gpu/sass/SHA256SUMS`. The reconstruction path multiplies in BF16, which keeps the high-dynamic-range activations of `clamped_relu2` and of the vision tower from overflowing FP16.

## Token embeddings in host RAM (`VLLM_MOET_NANO_CPU_EMBED`)

The `[262144, 3072]` BF16 embedding table (`1.50 GiB`) stays in pinned host memory, registered with the driver as mapped memory (`host_register_mapped`). `embed_tokens_uva_bf16` (`nano_uva_embed.cu`) reads the rows of a step straight from it over PCIe, one block per token, in under `1.5 µs` per token. It takes no VRAM and is safe inside CUDA graphs. The launchers set `--ulimit memlock=-1:-1` for the registration.

## `trellis-kv` for sparse-MQA (`VLLM_MOET_NANO_TRELLIS_KV`)

The KV rows of the sparse-MQA layers (8 in the model and 1 in the MTP drafter; `head_dim=256`, one KV head) are stored as 4-bit `L=12` trellis codes with the `lloyd_kv12a` codebook: `264 B` per token, 132 for K and 132 for V, against `528 B` in FP8.

| Kernel (`trellis_kv_smqa.cu`) | Role | Measured |
|---|---|---|
| `write_trellis_rows_smqa` | FWHT-256, RMS and an exact Viterbi encoder for K and V in `36.3 KB` of shared memory | `46.3 µs` per layer; `0/16` byte mismatches against the `trellis-kv` reference encoder |
| `smqa_trellis_fwd` | split-K attention in the rotated space over the top-2048 rows, then LSE merge and un-rotation | `41.1–41.4 µs` per layer (`H=16`), `max_abs_err = 0.00055` |
| `smqa_trellis_fwd_uva` | the same over rows in host RAM: two-stage dedup of the selected rows, one coalesced burst gather into VRAM, attention on the staged rows | `55.6 µs` per layer at `M=1`, `103.6 µs` at `M=3` |
| `smqa_trellis_gather_bf16` | decodes rows into the BF16 prefill workspace | — |

- **In VRAM** (`VLLM_MOET_NANO_TRELLIS_KV=1`): the pool is twice as many tokens as FP8 in the same memory.
- **In host RAM** (`VLLM_MOET_NANO_TRELLIS_CPU_RAM=1`): the rows live in one anonymous mapping faulted on the NUMA node of the GPU, with transparent huge pages requested, registered as mapped memory; `4 B` per token remain in VRAM. The UVA kernel takes 16 query rows per call, and a longer batch is sliced.
- **Workspaces** for both modes are allocated before graph capture (`warmup_trellis_smqa`).

Against the official BF16 model the EXL3 trunk measures `KL = 0.00706` with FP8 KV and `0.00837` with `trellis-kv` (`4,782` held-out tokens, top-1 agreement `97.28%` / `96.97%`).

## MoET Hybrid routed experts (`VLLM_MOET_NANO_HYBRID`, 1× RTX 5090)

The 29 MoE layers (28 of the model and the MTP drafter's) take `46.22 GiB` in MXFP4. One card keeps a resident pool of them; a miss is computed on the CPU from the same bytes, in parallel with the GPU work of the block.

- **Store** (`build_nano_store.py`): `layer00.bin`–`layer28.bin`, 512 records of `3,342,336 B` per layer (`w1`, its scales, `w2`, its scales, exactly as in the checkpoint). Each file is mapped and pinned at start. The model loader skips the routed experts.
- **Resident pool** (`nano_hybrid_moe.py`, `placement_nano_1x5090.json`): `VLLM_MOET_NANO_SLOTS` names a per-layer allocation of the placement file, and the pool starts with each layer's hottest experts. Decode with `k=2` (three rows per step) measures a hit rate of `91.9–92.8%`.

  | `SLOTS` | Experts on the GPU | Per layer | Pool | Hit rate at `M=1` in the placement file (mean / worst layer) |
  |---:|---:|---:|---:|---:|
  | `216` | 6,264 | 96–416 | `19.50 GiB` | `93.1%` / `91.4%` |
  | `232` | 6,728 | 96–448 | `20.94 GiB` | `94.1%` / `92.0%` |
  | `246` | 7,126 | 128–480 | `22.18 GiB` | `94.9%` / `93.1%` |

- **Decode, up to 32 rows** (`nano_hybrid_cuda.cu`): a block's routed experts read the shortcut stream, which is known when the block starts. Before the mixer (GDP or DSA) the block routes, and `publish_nano_hybrid` reads the slot map once, remaps the routed experts to pool slots and writes the missing pairs with their inputs to a pinned, device-mapped mailbox. The GPU then runs the mixer, the shared experts and the resident experts (the W4A8 MoE kernel); `wait_inject_nano_hybrid` waits for the acknowledgement and adds the CPU's FP32 result. `85–93%` of the CPU's latency is hidden behind the GPU's work; the GPU's wait for the acknowledgement (`gpu_wait_us`) measures `5–58 µs` with 30 worker threads and `29–44 µs` with 14.
- **CPU tier** (`nano_tier.cpp`, built as `libnano_tier.so`): a dispatcher thread polls the 29 mailboxes; misses are grouped by expert and run in waves of up to `VLLM_MOET_NANO_WAVES` experts, the worker pool split evenly among the experts of a wave. A worker computes an expert in AVX-512 VNNI with the W4A8 scheme of the GPU kernel: MXFP8 inputs, MXFP4 FC1, the clamped activation with MXFP8 quantization, MXFP4 FC2. Workers spin for `VLLM_MOET_NANO_SPIN_US` before they sleep.
- **Prefill, more than 32 rows:** one pass over the resident pool, then the missing experts are streamed from the store into `VLLM_MOET_NANO_SCRATCH` scratch slots per round, two banks alternating so that a round's copy overlaps the previous round's compute.
- **Promotions** (`before_step` / `after_step` hooks in the model runner): an expert that missed twice within `VLLM_MOET_NANO_PROMOTE_WINDOW` steps is promoted, at most `VLLM_MOET_NANO_PROMOTE_CAP` per layer and step, replacing the least recently used expert that the last step did not route. The copy runs on its own stream: unmap the victims, copy and repack the records, map the new experts. Buffers are static and addresses fixed, so CUDA graphs are not recaptured and a steady state allocates nothing.
- **Failure handling:** `wait_inject_nano_hybrid` times out after `VLLM_MOET_NANO_TIMEOUT_MS` and raises an error flag. Every 500 decode steps the runtime asserts that the flag is clear and logs a `[NanoHybrid KPI]` line (hit rate, CPU time, GPU wait).

The CPU tier needs AVX-512 VNNI and is compiled with `-march=znver4`. The dispatcher is pinned to CPU 1 and each worker to one CPU of `VLLM_MOET_NANO_POOL_CPUS`. The launcher fills `POOL_CPUS` from the number of physical cores: CPUs `2..31` from 32 cores up (30 workers) and `2..15` from 16 (14 workers), the two layouts that are measured; it expects the first thread of each core to be numbered before the SMT siblings.

## W4A8 MoE at TP=1 and workspace sizing

- **`moe_w4a8`:** `kDecF2RowScales` and `kPfRowScales` are `128` (`64` in `nemochonk-nano-r4`) so that the kernel takes the unsplit `N=4096` of TP=1. Decode and prefill stay bit-exact with each other (`test_moe_w4a8_sm120.py`, 7/7).
- **Prefill workspace:** with `VLLM_MOET_NANO_EXL3_CKPT`, `_TRELLIS_KV` or `_HYBRID` set, the BF16 prefill workspace of sparse-MQA is capped at `VLLM_MOET_NANO_PREFILL_WS_ROWS` rows instead of growing with `max_model_len`; a prefill longer than the workspace reads the packed cache directly.
- **Indexer workspace:** under the same condition it is `max_model_len × VLLM_MOET_NANO_INDEXER_WS_MULT` rows instead of the sparse-MLA sizing the code inherits, which returns `1.0–1.93 GiB`.

## Switches

Nothing below is active unless a launcher sets `VLLM_MOET_NANO_EXL3_CKPT`, `_CPU_EMBED`, `_TRELLIS_KV` or `_HYBRID`; `run-nemochonk-nano.sh` (4×) sets none of them.

| Switch | Default | 2× Turbo | 1× Hybrid | Mechanism |
|---|---|---|---|---|
| `VLLM_MOET_NANO_EXL3_CKPT` | unset | `/exl3` | `/exl3` | EXL3 trunk, vision and `lm_head` from the pack in this directory |
| `VLLM_MOET_NANO_SASS_K7` | `1` | `1` | `1` | `cubit` SASS cubins for `K=7` linears of the EXL3 trunk |
| `VLLM_MOET_NANO_SM120_DENSE` | `1` | `1` | `1` | fused SM120 kernel for small row counts; `0` leaves only the reconstruction path, without the cubins |
| `VLLM_MOET_NANO_CPU_EMBED` | `0` | `1` | `1` | token embeddings in pinned host RAM |
| `VLLM_MOET_NANO_TRELLIS_KV` | `0` | by profile | by profile | 4-bit `trellis-kv` for sparse-MQA |
| `VLLM_MOET_NANO_TRELLIS_CPU_RAM` | `0` | by profile | by profile | `trellis-kv` rows in host RAM |
| `VLLM_MOET_NANO_HYBRID` | `0` | `0` | `1` | routed experts from a GPU pool and the CPU tier |
| `VLLM_MOET_NANO_STORE` | `/store` | — | `/store` | directory of the expert store |
| `VLLM_MOET_NANO_SLOTS` | `216` | — | by profile | resident-pool allocation: `180`, `200`, `216`, `232` or `246` of the placement file, or another number as a uniform count per layer |
| `VLLM_MOET_NANO_SCRATCH` | `64` | — | `64` | scratch slots per prefill round |
| `VLLM_MOET_NANO_PREFILL_OVERLAP` | `1` | — | `1` | two scratch banks; `0` keeps one |
| `VLLM_MOET_NANO_PROMOTIONS` | `1` | — | `1` | promotions into the pool |
| `VLLM_MOET_NANO_PROMOTE_WINDOW` / `_CAP` | `12` / `4` | — | `12` / `4` | admission window in steps; promotions per layer and step |
| `VLLM_MOET_NANO_DISPATCHER_CPU` / `_POOL_CPUS` | `1` / by CPU count | — | `1` / by CPU count | CPU of the dispatcher; CPUs of the worker pool |
| `VLLM_MOET_NANO_WAVES` / `_SPIN_US` | `8` / `5000` | — | defaults | experts per wave; worker spin before sleeping |
| `VLLM_MOET_NANO_TIMEOUT_MS` | `2000` | — | default | wait for the CPU tier before the error flag |
| `VLLM_MOET_NANO_PREFILL_WS_ROWS` | `65536` | `65536` | `65536` | cap of the sparse-MQA BF16 prefill workspace |
| `VLLM_MOET_NANO_INDEXER_WS_MULT` | `1` | `1` | `1` | indexer workspace as a multiple of `max_model_len` |

Of the Flash stack's switches the 2× Turbo launcher keeps `VLLM_MOET_GDP_SM120`, `_GATE_SM120`, `_P2P_AR`, `_P2P_AR_WIDE` and `_ROUTED_MOE_OVERLAP` on and leaves `_ZPLANE_LMHEAD`, `_ZPLANE_BF16` and `_CE_AR` off. The 1× launcher keeps `_GDP_SM120` and `_GATE_SM120`, has no all-reduce to run and sets `VLLM_MOET_ROUTED_MOE_OVERLAP=0`, which the hybrid decode path requires. Both set `VLLM_MOET_VMM_COMPRESS=0`; on one card, where VRAM headroom is tight, `expandable_segments` can otherwise leave a sticky allocation error.

## Launcher profiles

| 2× Turbo `PROFILE` | KV cache | `--max-model-len` | KV pool |
|---|---|---:|---:|
| `fp8` (default) | FP8 in VRAM | `262,144` | `406,493` tokens |
| `vram512k` | `trellis-kv` in VRAM | `524,288` | `709,089` tokens |
| `1m` | `trellis-kv` in host RAM (`3.25 GiB` per rank) | `1,048,576` | `1,380,470` tokens |

| 1× Hybrid `PROFILE` | `SLOTS` | KV cache | `--max-model-len` | KV pool |
|---|---:|---|---:|---:|
| `vram512k` (default) | `232` | `trellis-kv` in VRAM (`1.86 GiB`) | `524,288` | `530,650` tokens |
| `speed` | `246` | FP8 in VRAM | `131,072` | `208,523` tokens |
| `1m` | `232` | `trellis-kv` in host RAM (`1.40 GiB` VRAM + `2.71 GiB` RAM) | `1,048,576` | `1,088,032` tokens |

Both launchers run MTP with `k=2` and Pixtral vision. The 1× launcher serves two sequences (`MAX_NUM_SEQS=2`), because the CPU's work grows with the number of distinct cold experts in a step. Host memory in use on one card is about `48–52 GiB`.

## Measured

Single-stream decode in tok/s, with MTP `k=2` and vision on. The greedy range spans `math_step`, `code_fib`, `prime_check` and Fraser greedy; Fraser sampled is listed apart. The `600 W` runs use NVML clock offsets of `+300` (SM) and `+6000` (GDDR7), `3,240 / 16,801 MHz`; the `400 W` runs cap the power at default clocks, `2,962 / 13,801 MHz`.

| Configuration | Context | Greedy, `600 W` | Greedy, `400 W` cap | Sampled, `600 W` / `400 W` | Concurrent | Cold prefill, 31K |
|---|---:|---:|---:|---:|---:|---:|
| 2× Turbo, `fp8` | `262K` | `449–541` | `410–493` | `405` / `354` | `798` at C=4, `1,057` at C=8 (`600 W`) | `14.7K tok/s` |
| 2× Turbo, `vram512k` | `524K` | `361–470` | `330–437` | `358` / `325` | `738` at C=4, `997` at C=8 (`600 W`) | `14.0K tok/s` |
| 2× Turbo, `1m` | `1M` | — | `331–432` | — / `315` | — | — |
| 1× Hybrid, `speed` | `131K` | `261–332` | `235–305` | `237` / `208` | — | `6.59K tok/s` |
| 1× Hybrid, `vram512k` | `524K` | `233–307` | `219–274` | `235` / `226` | `256` at C=2 (GSM8K-100) | `4.66K tok/s` |
| 1× Hybrid, `1m` | `1M` | `240–301` | — | `222` / — | — | — |

The 1× `speed` row at the `400 W` cap ran with `SLOTS=232` (a `222K`-token pool); held to 14 worker threads, as on a 16-core Ryzen 9 9950X, the same run measures `213–295 tok/s`. The 1× FP8 prefill ran with `--max-num-batched-tokens 4096`, the `trellis-kv` one with the launcher's `2048`. Record: [`benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md`](benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md).

## Quality & Verification

- **GSM8K-100 (1× Hybrid, `vram512k`, C=2):** `99/100`, the same single miss as the BF16 trunk on four cards.
- **KL against the official BF16 model:** `0.00706` (FP8 KV), `0.00837` (`trellis-kv`).
- **Needle-in-a-haystack:** 4/4 on 1× with `trellis-kv` in VRAM (`32K`, `131K`, `262K`, `490K`); 2/2 on 1× with the cache in host RAM (`500K`, and `999,913` tokens at `2,268 tok/s`); `262K` on 2× Turbo `vram512k`.
- **Pixtral vision and tool calling:** pass on 1× (colour and OCR card; `mistral` tool parser); vision OCR passes on 2× Turbo.
- **Kernels:** `trellis-kv` encoder bitwise equal to the reference; the `k1536`, `k3072` and `k4096` cubins at `cos > 0.9999` against the CUDA reference; `moe_w4a8` decode equal to prefill bit for bit.
- **Soak:** more than `6,000` decode steps (`8.7M` routed expert calls) on 1× at `39–45 °C` without a driver error.

## Files

| Path | Content |
|---|---|
| `Dockerfile.sm120-nemochonk-1gpu` | layers the Qwen4 line's EXL3 extension, the rebuilt `moe_w4a8`, the `nano_1gpu` extensions and the patcher on `nemochonk-nano-r4` |
| `tools/nemochonk_sm120/nano_1gpu/patch_nano_1gpu.py` | anchored, idempotent patcher with `--check`: quantization dispatch, embeddings, `lm_head`, vision, the hybrid hooks, `trellis-kv`, workspaces |
| `tools/nemochonk_sm120/nano_1gpu/exl3_nano_ckpt.py`, `exl3_nano_linear.py` | pack loader with tensor-parallel slicing; the EXL3 linear and UVA embedding methods |
| `tools/nemochonk_sm120/nano_1gpu/sass/` | the `K=7` cubins and their checksums |
| `tools/nemochonk_sm120/nano_1gpu/nano_uva_embed.cu` | embedding lookup from host RAM |
| `tools/nemochonk_sm120/nano_1gpu/trellis_kv_smqa.cu`, `trellis_kv_smqa.py`, `lloyd_kv12a.f32` | `trellis-kv` kernels, runtime and codebook |
| `tools/nemochonk_sm120/nano_1gpu/nano_hybrid_moe.py`, `nano_hybrid_cuda.cu`, `nano_hybrid_abi.h` | hybrid runtime, its in-graph kernels and the mailbox layout |
| `tools/nemochonk_sm120/nano_1gpu/nano_tier.cpp` | CPU tier |
| `tools/nemochonk_sm120/nano_1gpu/build_nano_store.py`, `placement_nano_1x5090.json` | expert store builder; pool allocations and warm-start order |
| `tools/nemochonk_sm120/bench_nemochonk_nano.py` | benchmark harness of the records |
