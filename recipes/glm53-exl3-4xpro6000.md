---
id: glm53-exl3-4xpro6000
model: thepiratelab/GLM-5.3-EXL3-3.08bpw
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1
local_tag: vllm-moet-sm120:glm53-exl3-r1
dockerfile: Dockerfile.sm120-glm53
launcher: docker/sm120/run-glm53-exl3.sh
hf_models:
  - thepiratelab/GLM-5.3-EXL3-3.08bpw
blog_url: https://thepiratelab.com/recipes/glm53-exl3-4xpro6000
---

# Recipe: GLM-5.3 (753B, EXL3 `3.08 bpw`, 750K ctx) on 4× RTX PRO 6000

Fits the full 753B GLM-5.3 MoE (78 trunk layers + MTP3 draft L78, NVFP4 KV cache) onto just **four**
96 GB RTX PRO 6000 cards (`TP4×PP1, DCP=2`) with **up to 750K context** (`838,912` GPU KV tokens).
Uses per-expert sensitivity-mixed EXL3 MUL1 (`3.08 bpw`: `−13.5 GiB` and `−7.54%` lower KL vs `3.24`),
`Exl3Arena` 128 MiB power-of-2 slabs (`−1.14 GiB/card` caching-allocator waste), warp-specialized
`x4c-ws8-v3` SASS prefill, `m8_l2ef` `L2::evict_first` decode, deterministic `x4c_out` gather,
`DCP=2` replica-pair indexer split, `TQ_FAIR` slicing, and NUMA-local single-mmap CPU KV offload.

- **Measured record (4× PRO 6000):** `118 tok/s` C=1, `340–360` C=8, `646 tok/s` C=32, `2.7K` cold
  prefill, **3/3 chat needle @ 500K (`2,315 tok/s`) & 750K (`2,200 tok/s`)**, `0` preemptions, `0` Xids.
- **Deep dive:** [`docs/glm53-sm120.md`](../docs/glm53-sm120.md),
  [`docs/benchmarks/glm53-exl3-sm120-2026-12-05-4x750k.md`](../docs/benchmarks/glm53-exl3-sm120-2026-12-05-4x750k.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py glm53-exl3-4xpro6000 --disk-path /srv
# 4 free RTX PRO 6000 (96 GB each; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 64 GiB (GPU-only KV) or >= 128–512 GiB (auto-enables single-mmap CPU KV at 60 KiB/tok)
# Disk: >= 400 GB free for the unified EXL3 3.08 checkpoint pack
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built self-contained GHCR image with `flying-dutchman`, `exllamav3_ext`, `libexl3_x4c_fast.so`,
`ws8-v3` & `m8_l2ef` cubins, and vLLM patches baked in — zero `EXL3_BUNDLE_DIR` required):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1
docker pull "$IMAGE"
```

Fallback (build locally from source):

```bash
export IMAGE=vllm-moet-sm120:glm53-exl3-r1
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-glm53 -t "$IMAGE" .
```

## 3. Download the Model

Single unified HuggingFace repo holding `base/` (`35 GiB` non-expert BF16 + tokenizer/config) and
`exl3/` (`278 GiB` mixed `K=3/K=4` `3.08 bpw` routed experts):

```bash
export MODEL_DIR=/srv/models/GLM-5.3-EXL3-3.08bpw
hf download thepiratelab/GLM-5.3-EXL3-3.08bpw --local-dir "$MODEL_DIR"
```

## 4. Launch (4× RTX PRO 6000)

```bash
# 750K context record profile (Exl3Arena 128 MiB slabs, 839K GPU KV pool, ~2.1 GiB spare VRAM):
GPUS=0,1,2,3 PORT=8000 GPU_UTIL=0.97 MAX_MODEL_LEN=768000 \
  MODEL_DIR="$MODEL_DIR" IMAGE="$IMAGE" \
  docker/sm120/run-glm53-exl3.sh

# Conservative 512K profile (default GPU_UTIL=0.96, ~705K GPU KV pool):
GPUS=0,1,2,3 PORT=8000 MODEL_DIR="$MODEL_DIR" IMAGE="$IMAGE" \
  docker/sm120/run-glm53-exl3.sh
```

On an 8-card box, two independent 4-card replicas (`DP=2`) can run side-by-side with distinct
`GPUS`, `NAME`, `PORT`, `CPUS`, `CPUSET_MEMS`, and `KV_OFFLOAD_GB=270`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py glm53-exl3-4xpro6000 --url http://127.0.0.1:8000 --container glm53-exl3-4c
docker logs glm53-exl3-4c 2>&1 | grep -E "Exl3Arena|TQ_EXL3|GPU KV cache|IDX_SPLIT" | tail -n 20
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.3",
  "messages": [{"role": "user", "content": "Explain bitshift trellis quantization in 3 sentences."}],
  "max_tokens": 200, "temperature": 0
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'][:120])"
```

Expected (`util=0.97`, 768K): `Model loading took ~74.51 GiB`, `GPU KV cache size: ~838,912 tokens`,
`C=1` ~100–118 tok/s (`~25.5 ms/step`), `0` errors / `0` Xids.

## 6. Known Gotchas

- Never `docker kill` a busy container on driver `610.43.02`; always use `docker stop -t 60`.
- For clients requesting `prompt_logprobs`, set `PROMPT_LOGPROBS_SAFE=1` (`BATCHED=2048, X4C_CHUNK=96`).
- Do **not** set `HOST_2M_PTE=uvm` (launcher refuses it; use `off` or `vmm`).
