---
id: glm53-exl3-8xpro6000
model: thepiratelab/GLM-5.3-EXL3-3.08bpw
hardware: 8x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:glm53-exl3-r1
local_tag: vllm-moet-sm120:glm53-exl3-r1
dockerfile: Dockerfile.sm120-glm53
launcher: docker/sm120/run-glm53-exl3.sh
hf_models:
  - thepiratelab/GLM-5.3-EXL3-3.08bpw
blog_url: https://thepiratelab.com/recipes/glm53-exl3-8xpro6000
---

# Recipe: GLM-5.3 (753B, EXL3 `3.08 bpw`, 1M ctx) on 8× RTX PRO 6000

Full-speed 8-card PCIe serving stack (`TP4×PP2`, `41/37` layer partition, `DCP=1`, MTP3) for 753B
GLM-5.3 EXL3 `3.08 bpw` with **1M context**, `2.91M` GPU KV tokens + up to `4.53M` NUMA-balanced
single-mmap CPU KV tokens (`540 GiB` split `270 + 270 GiB` across dual sockets with 0 swap),
`x4c-ws8-v3` SASS prefill, `m8_l2ef` `L2::evict_first` decode, deterministic `x4c_out`, and `TQ_FAIR`
slicing (`FAIR_SHARE=0.5`, chunk 1024).

- **Measured record (8× PRO 6000, 375 W):** `166 tok/s` C=1 (`18 ms/step`), `512` C=8, `728` C=16,
  `1,087–1,122 tok/s` C=32, cold prefill `5,938–6,023 tok/s` (64K–131K) / `5,731` (262K) / `5,261`
  (500K), CPU→GPU reload `479K` tokens in `1.55 s` (`59×` vs cold), 229K 3-fact needle `3/3` in `41.7 s`.
- **Deep dive:** [`docs/glm53-sm120.md`](../docs/glm53-sm120.md),
  [`docs/benchmarks/glm53-exl3-sm120-2026-12-04-3.08.md`](../docs/benchmarks/glm53-exl3-sm120-2026-12-04-3.08.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py glm53-exl3-8xpro6000 --disk-path /srv
# 8 free RTX PRO 6000 (96 GB each; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Host RAM: >= 128 GiB (>= 750 GiB unlocks 540 GiB / 4.53M NUMA-balanced CPU KV offload)
# Disk: >= 400 GB free for the unified EXL3 3.08 checkpoint pack
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built self-contained GHCR image — identical image to the 4× recipe):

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

```bash
export MODEL_DIR=/srv/models/GLM-5.3-EXL3-3.08bpw
hf download thepiratelab/GLM-5.3-EXL3-3.08bpw --local-dir "$MODEL_DIR"
```

## 4. Launch (8× RTX PRO 6000)

`run-glm53-exl3.sh` detects 8 GPUs automatically and configures `TP=4, PP=2 (41,37), DCP=1`,
`MAX_MODEL_LEN=1048576`, `GPU_UTIL=0.90`, `X4C_CHUNK=188`, `FAIR_CHUNK=1024`, and NUMA-local
single-mmap CPU KV offload (`KV_OFFLOAD_GB=auto`, capped at `540 GiB`):

```bash
GPUS=0,1,2,3,4,5,6,7 PORT=8000 MODEL_DIR="$MODEL_DIR" IMAGE="$IMAGE" \
  docker/sm120/run-glm53-exl3.sh
```

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py glm53-exl3-8xpro6000 --url http://127.0.0.1:8000 --container glm53-exl3-8c
docker logs glm53-exl3-8c 2>&1 | grep -E "Exl3Arena|TQ_EXL3|GPU KV cache|single_mmap" | tail -n 20
curl -sf http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "glm-5.3",
  "messages": [{"role": "user", "content": "Write a concise Python LRU cache without functools."}],
  "max_tokens": 256, "temperature": 0
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'][:120])"
```

Expected: `GPU KV cache size: ~2.91M tokens` (`2.78× @ 1M`), `C=1` `~155–166 tok/s`, `0` swap growth,
`0` errors / `0` Xids.

## 6. Known Gotchas

- Never `docker kill` a busy container on driver `610.43.02`; always use `docker stop -t 60`.
- `VLLM_TQ_OFFLOAD_NUMA_BIND=1` (default) pins each worker's single-mmap fault to its GPU's PCIe
  NUMA node via `sched_setaffinity`, balancing `270 + 270 GiB` cleanly across dual-socket hosts even
  under default Docker seccomp where `mbind` returns `EPERM`.
- Do **not** set `HOST_2M_PTE=uvm` (launcher refuses it; use `off` or `vmm`).
