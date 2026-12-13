---
id: inkling2-4xpro6000
model: thinkingmachines/Inkling-2-Small
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:inkling2-r13
local_tag: vllm-moet-sm120:inkling2-b974b306-r13
dockerfile: Dockerfile.sm120-inkling2
launcher: docker/sm120/run-inkling2.sh
hf_models:
  - thinkingmachines/Inkling-2-Small
blog_url: https://thepiratelab.com/recipes/inkling2-4xpro6000
---

# Recipe: Inkling-2-Small (594B MoE) on 4× RTX PRO 6000

Thinking Machines' 594B MoE (17B active, 384 experts top-8, vision + DSpark draft) whose day-0 vLLM
image targets `sm_100` exclusively. vLLM-Moet ports the block-scaled expert GEMMs (`mma.sync`),
sheared relative attention, vision attention, and DSpark draft kernels to `sm_120`, and repacks
layers 40–47 experts from MXFP8 to 6-bit `e2m3` on-the-fly at load time (`−5.7 GiB/card`, freeing
room for 65K context + DSpark on 4× 96 GB).

- **Measured record:** `~490 tok/s` C=1 code (`75 steps/s`), `~1,840` C=8, `~4,200` C=32; GSM8K-200
  `194/200` packed vs `195/200` released (`193/200` @ 65K), needle `4/4` to 58K.
- **Deep dive:** [`docs/inkling2-sm120.md`](../docs/inkling2-sm120.md),
  [`docs/benchmarks/inkling2-sm120-2026-11-13.md`](../docs/benchmarks/inkling2-sm120-2026-11-13.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py inkling2-4xpro6000 --disk-path /srv
# 4 FREE 96 GB cards required (load puts ~87 GiB/card; launcher refuses busy GPUs > 1024 MiB)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Disk >= 450 GB (checkpoint is 394 GB), host RAM >= 128 GB
free -g && df -h /srv
```

## 2. Get the Image

Primary (pre-built GHCR image):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:inkling2-r13
docker pull "$IMAGE"
```

Fallback (build locally, ~8 min after base pull):

```bash
export IMAGE=vllm-moet-sm120:inkling2-b974b306-r13
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-inkling2 -t "$IMAGE" .
```

## 3. Download the Model

```bash
export MODEL_DIR=/srv/models/Inkling-2-Small
hf download thinkingmachines/Inkling-2-Small --local-dir "$MODEL_DIR"
```

No offline conversion is required — MXFP6 (`e2m3`) packing for layers 40–47 runs automatically as
weights load (`MXFP6=1`, launcher default).

## 4. Launch

```bash
GPUS=0,1,2,3 PORT=8002 IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" \
  docker/sm120/run-inkling2.sh
```

On a shared host, pass `CPUS=... CPUSET_MEMS=...` matching the NUMA node of `GPUS`. For prose-heavy
high-concurrency workloads, optionally set `SPEC_SCHEDULE='[[1,8,7],[9,64,0]]'`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py inkling2-4xpro6000 --url http://127.0.0.1:8002 --container inkling2-small
docker logs inkling2-small 2>&1 | grep -E "MXFP6|GPU KV cache|Inkling2" | tail -n 15
curl -sf http://127.0.0.1:8002/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "thinkingmachines/Inkling-2-Small",
  "messages": [{"role": "user", "content": "Write a Python binary search function."}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"reasoning_effort": "none"}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'][:120])"
```

Expected: `~3.3 GiB/card` paged KV beside `86.9 GiB` weights+draft, ~490 tok/s C=1 code.

## 6. Known Gotchas

- `GPUS` has no default and `GPUS=all` is refused by design (to avoid OOMing busy cards).
- Keeping `P2P_AR=0` (default) is intentional — PyNCCL beats the PCIe push kernel on Inkling-2's
  small 9 KB hidden rows. (`inkling2-r13` remains the live GHCR tag; local `-r14` source builds
  also wire opt-in `P2P_AR=1` PDL+XOR flags.)
