---
id: nemochonk-flash-bf16-4xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-bf16-4xpro6000
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) Official Checkpoint on 4× RTX PRO 6000

Serves the **untouched official `mistralai/NemoChonk-Flash-422B-A24B-Preview` checkpoint** on four
RTX PRO 6000s (`sm_120`, TP=4, `68.19 GiB/card`) with **no EXL3 sidecar**, Pixtral Vision, MTP
`k=3`, and a native **1M context (`1.75M` GPU KV tokens, `1.67×` concurrency in VRAM)**. All 484
dense trunk, vision, and target `lm_head` projections run in unquantized BF16 (with bit-exact
Zero-Plane 12+4 compression on hot decode projections), all 37 layers of routed experts run in
native MXFP4 via `moe_w4a8` V5.4, and `tok_embeddings` sit in pinned host RAM (exact BF16). Every
Waves 1–5 SM120 kernel fusion and `sasskit` rewrite from `nemochonk-flash-r13` is active, pushing
the official checkpoint to **`116.2 steps/s`** (`+81%` vs stock SM120 `64.1 steps/s`, `+21.8%` vs
the earlier `nemochonk-r8` build at 425 W) with 100% lossless target verification.

- **Measured record (`nemochonk-flash-r13`, `SERVED=1`, `400 W` cap, GDDR7 `+5000` clock offset, MTP `k=3`, Vision ON, `0` Xids — best results):**
  - **C=1 decode:** **`116.2 steps/s`** (`8.61 ms/step`), **`355.4 tok/s`** `math_step`,
    **`328.1`** `prime_check`, **`285.4`** `code_fib`, **`241.9`** Fraser greedy, **`244.2`**
    Fraser sampled (`t=1.0, min_p=0.005`).
  - **Concurrent & prefill:** **`571.2 tok/s`** C=4 (`196.2` per request), **`772.0 tok/s`** C=8
    (`143.3` per request; **`824.5 tok/s`** on GSM8K-100 C=8), **`8.62K tok/s`** cold prefill at
    47K tokens (`7.41K` at 187K, `4.53K` at 7K).
  - **Quality (all certified on `r13`):** **100% unquantized BF16 target trunk + native MXFP4
    experts** (draft `lm_head` uses an on-the-fly `nvfp4` copy while target verifies with exact
    BF16 `lm_head`), **GSM8K-100 `99/100 (99.0%)`**, **3/3 NIAH (`32.8K / 134.4K / 268.8K`) PASS**,
    **Pixtral Vision (`0.34s`) & Tool Calling (`0.37s`) PASS**.
- **Deep dive:** [`docs/nemochonk-sm120.md`](../docs/nemochonk-sm120.md),
  [`docs/benchmarks/nemochonk-sm120-2026-12-18.md`](../docs/benchmarks/nemochonk-sm120-2026-12-18.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-bf16-4xpro6000 --disk-path /srv
# 4 FREE 96 GB cards required (68.19 GiB weights per card + FP8 KV pool)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 300 GB (checkpoint is 241 GiB), host RAM >= 128 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image, shared with the EXL3 Turbo `4×`, `2×`, and `1× RTX PRO 6000` recipes;
carries the `sasskit`-patched SM120 libraries and Waves 1–5 fused kernels):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
docker pull "$IMAGE"
```

Fallback (build locally from source, without the post-compile `sasskit` patch):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-flash-r13
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-flash-pro6000 \
  --build-arg BASE_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8 \
  --build-arg EXL3_IMAGE=ghcr.io/kacper-daftcode/vllm-moet:qwen4-exl3-tkv-r1 \
  -t "$IMAGE" .
```

## 3. Download the Model

Only the official Mistral checkpoint is required — no sidecar pack:

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
```

Keep `LOAD_FORMAT=mistral` (launcher default): it loads all 77,432 tensors cleanly on 96 GiB cards,
avoiding `runai_streamer`'s temporary multi-shard GPU buffering spike.

## 4. Launch

```bash
GPUS=0,1,2,3 PORT=8002 BIND="" SERVED=1 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-nemochonk.sh
```

`SERVED=1` enables all native SM120 BF16 + MXFP4 paths (`moe_w4a8` V5.4, `P2P AR V5`, `CE-ALT`,
`GDP` pre/post fusion, `Indexer V3 + Remap`, native FP8 `Sparse-MQA`, Zero-Plane 12+4 BF16, host-RAM
UVA `tok_embeddings`, and lossless on-the-fly `nvfp4` draft `lm_head`). Set `CPUSET` to the CPUs of
the NUMA node of `GPUS`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-bf16-4xpro6000 --url http://127.0.0.1:8002 --container nemochonk-flash
docker logs nemochonk-flash 2>&1 | grep -E "Model loading|GPU KV cache size|P2P AR|nvfp4" | tail -n 12
```

Expected: `Model loading took 68.19 GiB`, `GPU KV cache size: 1,753,373 tokens` (`1.67x` at
`1,048,576` tokens per request), `Quantized a nvfp4 copy of the lm_head`, `P2P AR V5 H=5632` and
`H=1536` `64/64 sizes bit-exact vs NCCL`, `0` fatal/Xid lines.

## 6. Known Gotchas

- **The measured figures are at a `400 W` power cap with a GDDR7 clock offset of `+5000`**
  (`16,501 MHz`). Both are host settings, not part of the image or the launcher.
- **The launcher sets `--ulimit memlock=-1:-1`** so pinned host-RAM UVA `tok_embeddings` (`2.75 GiB`,
  `CPU_EMBED=1`) can be registered; pass `CPU_EMBED=0` to keep embeddings in VRAM.
- **Want maximum single-stream decode (`348–488 tok/s`) and double the GPU KV pool (`3.61M`)?**
  Use [`recipes/nemochonk-flash-4xpro6000.md`](nemochonk-flash-4xpro6000.md) with the EXL3 `7/6-bpw`
  trunk sidecar (`KL = 0.00295`, GSM8K `99/100`).
