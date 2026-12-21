---
id: nemochonk-flash-4xpro6000
model: mistralai/NemoChonk-Flash-422B-A24B-Preview
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:nemochonk-flash-r13
local_tag: vllm-moet-sm120:nemochonk-flash-r13
dockerfile: Dockerfile.sm120-nemochonk-flash-pro6000
launcher: docker/sm120/run-nemochonk-flash-4gpu-turbo.sh
hf_models:
  - mistralai/NemoChonk-Flash-422B-A24B-Preview
  - thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
blog_url: https://thepiratelab.com/recipes/nemochonk-flash-4xpro6000
---

# Recipe: NemoChonk-Flash-422B-A24B (Mistral 5 Flash) Turbo on 4× RTX PRO 6000

Serves the full `422B-A24B` Mistral 5 Flash model **resident on four RTX PRO 6000s (`sm_120`, TP=4,
`56.78 GiB/card`) with Pixtral Vision, MTP `k=3` and a 1M context**. All 37 layers of routed experts
stay in the checkpoint's native MXFP4 on the GPUs (`51.6 GiB/card`). The dense trunk runs from a
Hessian-calibrated EXL3 `7/6-bpw` pack (`12.83 GiB`) through 277 `cubit`-assembled SM120 SASS cubins,
the MTP drafter reads an EXL3 `K=4` `lm_head`, and `tok_embeddings` sit in pinned host RAM. That
leaves an FP8 KV pool of `3.61M` tokens (`3.44×` concurrency at 1M context), twice the pool of the
BF16 recipe, at `1.32×` its decode step rate (`2.4×` stock SM120).

- **Measured record (`nemochonk-flash-r13`, `400 W` cap, GDDR7 `+5000` clock offset, MTP `k=3`, Vision ON, `0` Xids — best results):**
  - **C=1 decode:** **`153.7 steps/s`** (peak `155.1`; stock SM120: `64.1`), **`487.7 tok/s`**
    `math_step`, **`431.8`** `prime_check`, **`395.7`** `code_fib`, **`347.7`** Fraser greedy,
    **`304.4`** Fraser sampled (`t=1.0, min_p=0.005`).
  - **Concurrent & prefill:** **`686.7 tok/s`** C=4 (`245.8` per request), **`769.5 tok/s`** C=8
    (`145.7` per request; **`885.5 tok/s`** on GSM8K-100 C=8), **`8.49K tok/s`** cold prefill at
    47K tokens (`7.51K` at 187K, `6.75K` at 7K).
  - **Quality (all certified on `r13`):** **GSM8K-100 `99/100 (99.0%)`** (identical single miss as
    official BF16), **`KL = 0.00295–0.00388`** vs official BF16 (`top1 = 96.5–98.1%`, `code 99.4–100%`),
    **3/3 NIAH (`32.8K / 134.4K / 268.8K`) PASS**, **Pixtral Vision (`0.34s`) & Tool Calling (`0.34s`) PASS**.
- **Deep dive:** [`docs/nemochonk-flash-pro6000-sm120.md`](../docs/nemochonk-flash-pro6000-sm120.md),
  [`docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md`](../docs/benchmarks/nemochonk-flash-422b-pro6000-2026-12-19.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py nemochonk-flash-4xpro6000 --disk-path /srv
# 4 FREE 96 GB cards required (56.78 GiB weights per card + the FP8 KV pool)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 320 GB (checkpoint 241 GiB + EXL3 pack 15 GB + image), host RAM >= 128 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image, shared with the `4×` official BF16, `2×`, and `1× RTX PRO 6000`
recipes; it carries the post-compile `sasskit` patch of five kernel libraries):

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

## 3. Download the Model & EXL3 Pack

```bash
export MODEL_DIR=/srv/models/NemoChonk-Flash-422B-A24B-Preview
export EXL3_DIR=/srv/models/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --local-dir "$MODEL_DIR"
hf download thepiratelab/NemoChonk-Flash-422B-A24B-EXL3-Trunk-d7v6 --local-dir "$EXL3_DIR"
```

`EXL3_DIR` holds the EXL3 MUL1 pack (`K=7` trunk, `K=6` Vision / `lm_head` / MTP dense layers) and
the EXL3 draft `lm_head` files of the MTP drafter (`draft_lm_head_k4.safetensors` is the default).
The routed experts load from the official checkpoint.

## 4. Launch

```bash
# Default: 1M context, FP8 KV in VRAM (3.61M tokens, 3.44x concurrency at 1M):
GPUS=0,1,2,3 PROFILE=fp8 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-flash-4gpu-turbo.sh

# 1M context with the 4-bit trellis-kv cache in VRAM (a larger pool for more concurrent long contexts):
GPUS=0,1,2,3 PROFILE=trellis1m IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" EXL3_DIR="$EXL3_DIR" \
  docker/sm120/run-nemochonk-flash-4gpu-turbo.sh
```

The launcher binds `127.0.0.1:8024` by default; pass `BIND=""` to expose `0.0.0.0:8024`. Set
`CPUSET` to the CPUs of the NUMA node of `GPUS`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py nemochonk-flash-4xpro6000 --url http://127.0.0.1:8024 --container nemochonk-flash-4gpu-turbo
docker logs nemochonk-flash-4gpu-turbo 2>&1 | grep -E "Model loading|GPU KV cache size|P2P AR" | tail -n 10
```

Expected: `Model loading took 56.78 GiB`, `GPU KV cache size: 3,606,127 tokens` (`3.44x` at
`1,048,576` tokens per request), `P2P AR V5 H=5632` and `H=1536` `64/64 sizes bit-exact vs NCCL`,
`0` fatal/Xid lines.

## 6. Known Gotchas

- **The measured figures are at a `400 W` power cap with a GDDR7 clock offset of `+5000`**
  (`16,501 MHz`). Both are host settings, not part of the image or the launcher.
- **The launcher sets `--ulimit memlock=-1:-1`** so the pinned host-RAM UVA `tok_embeddings`
  (`2.75 GiB`) can be registered; keep it when wrapping the launcher.
- **Want the untouched official BF16 checkpoint with no EXL3 sidecar?** Use
  [`recipes/nemochonk-flash-bf16-4xpro6000.md`](nemochonk-flash-bf16-4xpro6000.md), which runs the
  same `nemochonk-flash-r13` image directly on `mistralai/NemoChonk-Flash-422B-A24B-Preview` at
  `116.2 steps/s` (`242–355 tok/s` C=1, `772 tok/s` C=8).
