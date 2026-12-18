---
id: nemochonk-nano-2x5090
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
hardware: 2x RTX 5090 (32 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
local_tag: vllm-moet-sm120:nemochonk-nano-r5
dockerfile: Dockerfile.sm120-nemochonk-1gpu
launcher: docker/sm120/run-nemochonk-nano-2gpu-turbo.sh
hf_models:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
  - thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-nano-2x5090
---

# Recipe: NemoChonk-Nano-95B-A7B (Mistral 5 Nano) on 2× RTX 5090

Serves the full `95.2B-A7B` Mistral 5 Nano model **100% resident on two RTX 5090s (`sm_120`, TP=2,
`25.94 GiB/card`) with Pixtral Vision and full autoregressive MTP `k=2`**. All `512/512` routed
experts stay native lossless MXFP4 on the GPUs; the dense trunk is an EXL3 `7/6-bpw` pack run by
`cubit` SM120 direct SASS `L2::evict_first` cubins (`k1536/k2048/k3072/k4096`); `tok_embeddings` sit
in pinned host RAM (UVA, zero VRAM); and the tensor-parallel traffic uses the native single-peer
full-duplex PCIe Gen5 **TP=2 PDL P2P All-Reduce**. The KV cache is FP8 (`406K` tokens) or 4-bit L=12
`trellis-kv` (`709K` tokens in VRAM, or `1.38M` in Cold-RAM UVA for a native 1M context).

- **Measured record (TP=2, MTP `k=2`, Vision ON, `0` Xids):**
  - **`PROFILE=fp8` (default, `262K` ctx, `406,493` GPU KV):** **`540.6 tok/s`** `math_step`,
    **`468.4 / 449.1`** `code_fib` / `prime_check`, **`460.2` / `405.3`** Fraser greedy / sampled at
    `600 W` (clock offsets `+300` SM / `+6000` GDDR7), where C=4 reaches **`798.3 tok/s`**, C=8
    **`1,056.6 tok/s`** and cold prefill @ 31K **`14.7K tok/s`**; **`492.9`**, **`426.9 / 409.5`**,
    **`419.6` / `354.4`** with the power capped at `400 W`; Vision OCR PASS.
  - **`PROFILE=vram512k` (`524K` ctx, `709,089` GPU KV 100% in VRAM):** **`470.3 tok/s`** `math_step`
    (`600 W`) / **`437.3`** (`400 W` cap), **`738.4` / `996.9 tok/s`** C=4 / C=8 (`600 W`),
    **262K NIAH PASS** (`24.4 s`, `10.7K tok/s`).
  - **`PROFILE=1m` (native `1M` ctx, `1,380,470` KV in Cold-RAM UVA, `3.25 GiB` RAM/rank):**
    **`432.4 tok/s`** `math_step`, **`364.3 / 375.3`** `code_fib` / `prime_check`, **`330.5` / `314.5`**
    Fraser greedy / sampled (`400 W` cap).
  - **EXL3 trunk pack (the pack of the `1× RTX 5090` recipe, measured there):** `KL = 0.00706`
    (FP8 KV) / `0.00837` (`trellis-kv`) vs the official BF16 model, GSM8K-100 `99/100`.
- **Deep dive:** [`docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md`](../docs/benchmarks/nemochonk-nano-95b-1x5090-2026-12-18.md)
  (section 7), [`docs/nemochonk-nano-sm120.md`](../docs/nemochonk-nano-sm120.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-nano-2x5090 --disk-path /srv
# 2 FREE 32 GB RTX 5090 cards required (25.94 GiB weights per card + the KV pool of the profile)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Consumer RTX 5090 needs PCIe P2P enabled (https://github.com/kacper-daftcode/rtx-p2p)
free -g && df -h /srv
```

## 2. Get the Image

Primary (unified pre-built GHCR image shared across `1×`, `2×`, and `4× RTX 5090`):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r5
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-nano-r5
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk -t vllm-moet-sm120:nemochonk-nano-r4 .
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-nemochonk-1gpu -t "$IMAGE" .
```

## 3. Download the Model & EXL3 Pack

```bash
export MODEL_DIR=/srv/models/NemoChonk-Nano-95B-A7B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Nano-95B-A7B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"
```

`EXL3_DIR` holds the `4.39 GiB` Hessian-calibrated EXL3 MUL1 `K=7` trunk + `K=6`
Vision/`lm_head`/MTP sidecar pack, the same pack as the `1× RTX 5090` recipe. The routed experts
load from the official checkpoint.

## 4. Launch

Choose one of the 3 certified profiles (`fp8`, `vram512k`, or `1m`):

```bash
# Default — 262K context, 406K GPU KV in FP8 (the fastest profile):
GPUS=0,1 PROFILE=fp8 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-nano-2gpu-turbo.sh

# 524K context 100% in GPU VRAM (4-bit trellis-kv, 709K GPU KV):
GPUS=0,1 PROFILE=vram512k IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-nano-2gpu-turbo.sh

# Native 1M context (trellis-kv in Cold-RAM UVA, 1.38M KV, 3.25 GiB host RAM per rank):
GPUS=0,1 PROFILE=1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-nano-2gpu-turbo.sh
```

The launcher binds `127.0.0.1:8022` by default; pass `BIND=""` to expose `0.0.0.0:8022`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-nano-2x5090 --url http://127.0.0.1:8022 --container nemochonk-nano-2gpu-turbo
```

Expected: `25.94–25.96 GiB` per card, `406,493` (`fp8`) / `709,089` (`vram512k`) / `1,380,470` (`1m`)
KV tokens, `0` fatal/Xid lines.

## 6. Known Gotchas

- **Consumer RTX 5090s need PCIe P2P** ([`rtx-p2p`](https://github.com/kacper-daftcode/rtx-p2p)): the
  TP=2 all-reduce runs over it.
- **The launcher sets `--ulimit memlock=-1:-1`** so the pinned host-RAM UVA `tok_embeddings`
  (`1.50 GiB`) and, with `PROFILE=1m`, the Cold-RAM `trellis-kv` slab (`3.25 GiB` per rank) can be
  registered; keep it when wrapping the launcher.
- **Prefix caching is off** in this launcher (`--no-enable-prefix-caching`).
