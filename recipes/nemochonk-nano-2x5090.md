---
id: nemochonk-nano-2x5090
model: mistralai/NemoChonk-Nano-95B-A7B-Preview
hardware: 2x RTX 5090 (32 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6
local_tag: vllm-moet-sm120:nemochonk-nano-r6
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

- **Measured record (`nemochonk-nano-r6`, TP=2, MTP `k=2`, Vision ON, `0` Xids):**
  - **`PROFILE=fp8` (default, `262K` ctx, `292,784` GPU KV):** **`747.9 tok/s`** `math_step` (`299.4 steps/s`),
    **`595.4 / 600.9`** `code_fib` / `prime_check`, **`554.4` / `512.4`** Fraser greedy / sampled at
    `600 W` (clock offsets `+300` SM / `+6000` GDDR7), where C=4 reaches **`947.1 tok/s`**, C=8
    **`1,253.2 tok/s`** and cold prefill @ 48K **`17.5K tok/s`**; **`698.2`**, **`555.8 / 561.2`**,
    **`518.4` / `464.1`** (`1,189.9` C=8, `14.4K` PF) with the power capped at `400 W`; **GSM8K-100 `98/100`**
    (`1,329 tok/s`), **3/3 NIAH to `252K` PASS**, `KL = 0.00679` (`97.22%` Top-1), Vision OCR + Tools PASS.
  - **`PROFILE=vram512k` (`524K` ctx, `545,505` GPU KV 100% in VRAM, `trellis-kv` V2):** **`585.5 tok/s`** `math_step`
    (`600 W`) / **`542.2`** (`400 W` cap), **`873.3` / `1,194.7 tok/s`** C=4 / C=8 (`600 W`),
    **268K NIAH PASS** (`27.9 s`), `KL = 0.00808` (`97.16%` Top-1).
  - **`PROFILE=1m` (native `1M` ctx, `1,380,470` KV in Cold-RAM UVA, `3.25 GiB` RAM/rank).**
- **Deep dive:** [`docs/benchmarks/nemochonk-nano-95b-r6-2026-12-21.md`](../docs/benchmarks/nemochonk-nano-95b-r6-2026-12-21.md),
  [`docs/nemochonk-nano-sm120.md`](../docs/nemochonk-nano-sm120.md).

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

Primary (pre-built GHCR image, shared with the `1× RTX 5090` recipe):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:nemochonk-nano-r6
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:nemochonk-nano-r6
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
