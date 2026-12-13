---
id: kimi-k31-8xb300
model: moonshotai/Kimi-K3.1-Pro
hardware: 8x NVIDIA B300 SXM6 HGX (275 GiB HBM3e, 148 SMs, sm_103a)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:k31-b300-r3a
local_tag: vllm-moet-b300:k31-266e88c0-r3a
dockerfile: Dockerfile.b300-k31
launcher: docker/b300/run-k3.sh
hf_models:
  - moonshotai/Kimi-K3.1-Pro
  - Inferact/Kimi-K3.1-Pro-DSpark-preview
blog_url: https://thepiratelab.com/recipes/kimi-k31-8xb300
---

# Recipe: Kimi-K3.1-Pro (+ DSpark) on 8× B300 HGX (`sm_103a`)

Unlocks the `latency_specialized` CuTe DSL decode path on 148-SM B300 SXM6 (whose upstream grid
table assumed 152-SM GB300 and refused to boot), adds fused DSpark drafter SwiGLU & context-KV
kernels, TP-sharded rank-512 Markov sampling, and Responses/Chat API fixes for Codex/agent clients
(`developer` role + tool-result rejoining). Opt-in Q11/Q12 HBM3e VMM compression & `cubit_cr5`
stall-tightening helpers live in [`tools/k3_b300/`](../tools/k3_b300/README.md).

- **Measured record:** `252 tok/s` C=1 code (`259` prose) vs `143` stock (`1.77×` step rate),
  `1,964 tok/s` @ C=32 (`61.5/stream`), `2,715 tok/s` @ C=64, `15.07M` GPU KV tokens, GSM8K-200
  `196/200`.
- **Deep dive:** [`tools/k3_b300/README.md`](../tools/k3_b300/README.md),
  [`docs/sm103a-microarch.md`](../docs/sm103a-microarch.md),
  [`docs/benchmarks/k31-b300-2026-11-04.md`](../docs/benchmarks/k31-b300-2026-11-04.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py kimi-k31-8xb300 --disk-path /data
# 8x B300 SXM6 (148 SMs, 275 GiB each), NVLink 5 / Fabric Manager active
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -m
systemctl is-active nvidia-fabricmanager || true
# Disk >= 1 TB fast NVMe (plus space for KV offload disk tier if used), RAM >= 512 GB
free -g && df -h /data
```

## 2. Get the Image

Build locally from `Dockerfile.b300-k31` (~2–5 min after pulling `vllm/vllm-openai:kimi-k31`;
pre-built GHCR image `ghcr.io/kacper-daftcode/vllm-moet:k31-b300-r3a` / `-r4` is pending upload
from the B300 host):

```bash
export IMAGE=vllm-moet-b300:k31-266e88c0-r3a
DOCKER_BUILDKIT=0 docker build -f Dockerfile.b300-k31 -t "$IMAGE" .
```

Once published to GHCR:

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:k31-b300-r3a
docker pull "$IMAGE"
```

## 3. Download the Model & DSpark Drafter

```bash
export MODEL_DIR=/data/models/Kimi-K3.1-Pro
export DRAFT_DIR=/data/models/Kimi-K3.1-Pro-DSpark-preview
hf download moonshotai/Kimi-K3.1-Pro --local-dir "$MODEL_DIR"
hf download Inferact/Kimi-K3.1-Pro-DSpark-preview --local-dir "$DRAFT_DIR"
# run-k3.sh checks for a verified-download marker before booting:
touch "$MODEL_DIR/.download-complete"
```

## 4. Launch

```bash
IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" \
  CACHE_DIR=/data/cache/vllm-k31 \
  GPU_MEM_UTIL=0.95 SPEC_TOKENS=3 DECODE_BACKEND=latency_specialized \
  KV_OFFLOAD=disk KV_OFFLOAD_GIB=12288 KV_OFFLOAD_DIR=/data/kvcache \
  MAX_CUDAGRAPH_CAPTURE_SIZE=512 USE_RECOVERSSM=1 \
  docker/b300/run-k3.sh
```

Omit `KV_OFFLOAD*` if you do not want a disk KV offload tier. First boot compiles CuTe DSL kernels
(~20 min to `/health`).

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py kimi-k31-8xb300 --url http://127.0.0.1:8000 --container vllm-k3
python3 tools/k3_b300/k3_code_bench.py --url http://127.0.0.1:8000
```

Expected: `GPU KV cache: ~15.07M tokens`, single-stream code decode `~252 tok/s` (`~115 steps/s`).

## 6. Known Gotchas

- `run-k3.sh` requires `$MODEL_DIR/.download-complete` unless `LOAD_FORMAT=dummy` (prevents booting on
  partial multi-hundred-GB downloads).
- Every decode-step patch switch (`VLLM_MOET_DRAFT_SWIGLU`, `VLLM_MOET_DRAFT_CONTEXT_KV`,
  `VLLM_MOET_MARKOV_SHARD`, `VLLM_MOET_FUSED_PREP`, `VLLM_MOET_K3_REJOIN_TOOL_RESULTS`) defaults on
  and can be isolated with `EXTRA_DOCKER_ARGS="-e VAR=0"`.
- Opt-in `-r4` `sm_103a` hardware-lever knobs in `docker/b300/run-k3.sh` (`B300_VMM_COMPRESS=1`,
  `B300_L2_PERSIST_MB` capped at `<= 48` MiB below the `63.25` MiB half-L2 cliff, `B300_HOST_2M_PTE`,
  `B300_Q11_CUBIT_SCHED=1`) default OFF and require a local `Dockerfile.b300-k31` build.
- Multi-stream serving (`>= 8` CUDA streams with `cudaStreamWaitEvent`, e.g. TP8 + DCP8 + KV offload
  + comm/compute side streams) should keep `CUDA_DEVICE_MAX_CONNECTIONS=32` (exported by default in
  `docker/b300/run-k3.sh` and `docker/sm120/run-*.sh`) so low-priority event waits do not HoL-block
  high-priority (`prio=-5`) collective streams on the default 8-slot shared hardware workqueue pool.
