---
id: nemochonk-flash-4xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8
local_tag: vllm-moet-sm120:nemochonk-r8
dockerfile: Dockerfile.sm120-nemochonk
launcher: docker/sm120/run-nemochonk.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-4xpro6000
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) on 4× RTX PRO 6000

Mistral's 422B-A24B hybrid architecture (40 rank-3 Householder GDP linear-attention layers, 12 DSA
sparse-MQA layers with top-2048 Lightning Indexer, 36 MXFP4 routed latent MoE layers with 512
experts top-10, 4 dense BF16 FFNs, 3-stream Wide Residual, Pixtral vision, and MTP drafting)
ships day-0 targeting `sm_100` FlashInfer CuTe-DSL experts and MNNVL multicast. vLLM-Moet builds a
complete native `sm_120` stack achieving **95% of achievable GDDR7 memory bandwidth** on its BF16
trunk + MXFP4 routed experts, with **1M context (`1.70×` concurrency in GPU VRAM)** and 100%
mathematically lossless target verification.

- **Measured record (425 W, asymmetric `1× x8 + 3× x16` PCIe Gen5):** `95.4 steps/s` (`10.48 ms/step`,
  `+48.8%` vs stock SM120), **`251–291 tok/s`** C=1 (`306.5 tok/s` peak with `SPEC_TOKENS=4`),
  **`192–201 tok/s`** sampled (`t=1.0, min_p=0.005`), **`481–496 tok/s`** C=4, **`656 tok/s`** C=8,
  **`8.58K tok/s`** cold prefill; **GSM8K `99/100` (`99.0%`)**, **3/3 NIAH to `250K`**, Tool
  Calling & Pixtral Vision PASS, `0` NVRM Xids.
- **Deep dive:** [`docs/nemochonk-sm120.md`](../docs/nemochonk-sm120.md),
  [`docs/benchmarks/nemochonk-sm120-2026-12-18.md`](../docs/benchmarks/nemochonk-sm120-2026-12-18.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-4xpro6000 --disk-path /srv
# 4 FREE 96 GB cards required (load puts ~68 GiB weights + ~14.4 GiB GPU KV = ~89.8 GiB/card)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 300 GB (checkpoint is 241 GiB), host RAM >= 128 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image — the benchmarked `-r8` build, with the post-compile SASS patch of
[`docs/nemochonk-sm120.md`](../docs/nemochonk-sm120.md) baked in):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-r8
docker pull "$IMAGE"
```

Fallback (build locally from source, ~3–5 min after base image pull; AOT-compiles all five SM120
CUDA extensions and applies anchored `--check`-verified patchers, without the post-compile SASS
patch):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-r8
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk -t "$IMAGE" .
```

## 3. Download the Model

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
```

Keep `LOAD_FORMAT=mistral` (launcher default): it loads all 77,432 tensors cleanly in ~22–24 s on
96 GiB cards, avoiding `runai_streamer`'s temporary ~52 GiB multi-shard GPU buffering spike.

## 4. Launch

Maxed-out SM120 stack (`SERVED=1`, default `SPEC_TOKENS=3`, lossless `DRAFT_LMHEAD_QUANT=nvfp4`):

```bash
GPUS=0,1,2,3 PORT=8002 BIND="" SERVED=1 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-nemochonk.sh
```

For peak high-acceptance C=1 math/code (`up to 306.5 tok/s` greedy / `200.8 tok/s` sampled), pass
`SPEC_TOKENS=4 EXTRA_DOCKER_ARGS="-e VLLM_MOET_ZPLANE_MAX_M=8"`. Set `CPUSET` to match the NUMA
node of `GPUS`.

## 5. Post-Deploy Verification Gate

```bash
curl -sf http://127.0.0.1:8002/v1/models
curl -sf http://127.0.0.1:8002/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
  "messages": [{"role": "user", "content": "What is 36 + 186.3? Give the exact number."}],
  "max_tokens": 256, "temperature": 0
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message'].get('content'))"
```

Expected: `1,787,345` GPU KV tokens (`1.70×` concurrency at `1,048,576` max context), `Quantized a
nvfp4 copy of the lm_head`, `P2P AR H=5632` & `H=1536` `64/64` bit-exact, `CE-ALT` ready, exact
answer `222.3`.

## 6. Known Gotchas

- `mistral_common[image]>=2.0.0rc1` (Tekken v15) is required and pre-installed by the Dockerfile.
- Do not enable `VLLM_MOET_ZPLANE_BF16_SITES=all` — Muon-trained FFN weights (`shared_experts.w1/w2`,
  `dense.w1/w2`) have wide exponent spread (`0–80%` zero lines) and are automatically skipped by the
  calibrator; keep the curated `wqkv_gate,routed_expert_up_proj,routed_expert_down_proj,o_proj` list.
- On `run-nemochonk.sh`, default `BIND=127.0.0.1:` binds loopback only; pass `BIND=""` to expose
  on `0.0.0.0:<PORT>`.
