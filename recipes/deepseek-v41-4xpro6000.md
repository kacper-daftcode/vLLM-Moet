---
id: deepseek-v41-4xpro6000
model: deepseek-ai/DeepSeek-V4.1-Flash-1214
hardware: 4x RTX PRO 6000 Blackwell (96 GB, sm_120)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:dsv41-r43
local_tag: vllm-moet-sm120:dsv41-nightly-df3bd094-r43
dockerfile: Dockerfile.sm120-dsv41-nightly
launcher: docker/sm120/run-dsv41.sh
hf_models:
  - deepseek-ai/DeepSeek-V4.1-Flash-1214
blog_url: https://thepiratelab.com/recipes/deepseek-v41-4xpro6000
---

# Recipe: DeepSeek-V4.1-Flash-1214 (Native `-r43`) on 4× RTX PRO 6000

Full-precision official `DeepSeek-V4.1-Flash-1214` checkpoint (552B + 196B Engram table, MXFP8 dense,
MXFP4 experts; drop-in weight-key compatible with `-1017`) served at TP4 with 512K context, DSpark
`k=7`, NVFP4 KV cache (`6.30M` GPU tokens), `sparse_mla_prefill_v46` SASS, native `cubit` SM120
`fc1`/`fc2`/`fz` & fused `wo_a` MXFP8 GEMV (`v3c`) schedules (0 `__raw__`, 0 Python SASS patches,
repaired `CUBIT_WAIT_POLICY=1` 0-`CCTL.IVALL` `fc2` schedules + fail-closed splice guards), Wave-2
`twoshot` P2P all-reduce (`P2P_AR_TWOSHOT_W2=1`) with relaxed GPU/sys spin-polls, FIFO Ticket Lock
in `moet_device_comm`, `ce_comm_v2` ring collectives, GDDR7 VMM scale compression, 2 MiB host PTEs
for Engram, opt-in step 63 Zero-Plane `12+4` (default OFF), and `CUDA_DEVICE_MAX_CONNECTIONS=32`.

- **Measured record (`DeepSeek-V4.1-Flash-1214` on `-r43`):** `895 p1 / 859 p50` BRRR (`907/901`
  isolated 2K; `855 p50` @ 16K; `811.4` greedy Best-of-20 at `145.0 steps/s` = `0.05212 steps/s/MHz`),
  **`2,184 tok/s`** @ C=8 BRRR (`2,160` @ 16K, `2,078` @ 65K; `1,196.8 tok/s` med / `1,208.1` peak
  greedy C=8 `code_fib`), `36.8K` fresh 20K prefill (`37.1K` peak, `36.3K` @ 64K & `65K×8`),
  **GSM8K-200 `198/200` (`99.0%`)**, `6/6` needle PASS to `400K`, `4/4` greedy deterministic.
- **Deep dive:** [`docs/dsv41-sm120.md`](../docs/dsv41-sm120.md),
  [`docs/benchmarks/brrr-dsv41-2026-12-14.md`](../docs/benchmarks/brrr-dsv41-2026-12-14.md),
  [`docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md`](../docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md),
  [`docs/benchmarks/dsv41-sm120-twoshot-w2-2026-12-08.md`](../docs/benchmarks/dsv41-sm120-twoshot-w2-2026-12-08.md),
  [`docs/benchmarks/dsv41-sm120-p2p-m256-2026-12-08.md`](../docs/benchmarks/dsv41-sm120-p2p-m256-2026-12-08.md).

## 1. Pre-Flight Check

Run the automated pre-flight check before downloading 510 GB of weights:

```bash
python3 tools/moet_preflight.py deepseek-v41-4xpro6000 --disk-path /srv
```

Manual checks (equivalent):

```bash
# 4 free RTX PRO 6000 (96 GB each)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
# PCIe P2P must be enabled between the 4 target GPUs (no CNS/NS)
nvidia-smi topo -p2p r
# Check BAR1 aperture (128 GiB ReBAR + RmEnableLargePageSizeSysmemDefault=1 recommended for peak speed)
nvidia-smi -q -d MEMORY | grep -A3 "BAR1 Memory Usage"
# Host RAM (>= 256 GiB with KV_OFFLOAD_GIB=0, >= 320 GiB with KV_OFFLOAD_GIB=64) and >= 600 GB free disk
free -g && df -h /srv
# Optional: set CPU frequency governor to performance for peak prefill speed
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
```

## 2. Get the Image

Primary (pre-built GHCR image — identical bits to the benchmarked `-r43` build):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:dsv41-r43
docker pull "$IMAGE"
```

Fallback (build locally from source, ~11–15 min after base pull):

```bash
export IMAGE=vllm-moet-sm120:dsv41-nightly-df3bd094-r43
DOCKER_BUILDKIT=1 docker build -f Dockerfile.sm120-dsv41-nightly -t "$IMAGE" .
```

## 3. Download the Model

```bash
export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214
export CACHE_DIR=/srv/cache/ds41
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "$MODEL_DIR"
```

## 4. Launch

First boot on an empty `CACHE_DIR` runs FlashInfer autotune (~22 min; use `GPU_MEM_UTIL=0.92` so the
autotune sweep does not OOM), then restart in the served `0.94` profile (~9 min warm start):

```bash
# Step 4a — first start only (populates CACHE_DIR)
GPUS=0,1,2,3 GPU_MEM_UTIL=0.92 docker/sm120/run-dsv41.sh
# Wait until http://127.0.0.1:8001/health returns 200, then stop cleanly:
docker stop -t 60 ds41-flash

# Step 4b — served configuration (set KV_OFFLOAD_GIB=0 on 256 GB hosts without host-RAM tier)
GPUS=0,1,2,3 SERVED=1 GPU_MEM_UTIL=0.94 \
  KV_OFFLOAD_GIB=64 KV_OFFLOAD_FS_DIR=/srv/kvcache KV_OFFLOAD_PROMPT_ONLY=0 \
  INDEXER_TP_SHARD_MIN_ROWS=2048 \
  docker/sm120/run-dsv41.sh
```

On hosts with BIOS 128 GiB ReBAR + `RmEnableLargePageSizeSysmemDefault=1`, add
`EXTRA_DOCKER_ARGS="-e VLLM_MOET_HOST_2M_PTE=vmm -e VLLM_MOET_CE_COMM_V2_ARENA_MB=48"` to match the
`-r43` reference host configuration.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py deepseek-v41-4xpro6000 --url http://127.0.0.1:8001 --container ds41-flash
# Confirm custom kernels engaged across all 4 ranks (expect 172/172 wo_a fused quant, v46 SASS, 0 errors):
docker logs ds41-flash 2>&1 | grep -E "wo_a fused quant|sparse_mla_prefill_v46|ce_comm_v2|GPU KV cache size" | tail -n 20
# Smoke generation check:
curl -sf http://127.0.0.1:8001/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "deepseek-ai/DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": "Write a Python function to compute Fibonacci numbers iteratively."}],
  "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"thinking": false}
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'][:120])"
```

Expected: `GPU KV cache size: ~6.30M tokens`, single-stream code decode > 700 tok/s (785–865 med on
425 W Workstation Edition).

## 6. Known Gotchas

- Never run `docker kill` on a busy container on driver `610.43.02`; always use `docker stop -t 60`.
- `SERVED=1` refuses to start if a stale `/dev/shm/vllm_moet_ab.json` control file exists on the host.
- If `KV_OFFLOAD_FS_DIR` is enabled, schedule [`docker/sm120/kvcache-ttl.sh`](../docker/sm120/kvcache-ttl.sh)
  from cron (vLLM does not prune disk-tier files).
- `docker/sm120/run-dsv41.sh` enables `P2P_AR_TWOSHOT_W2=1` by default on `-r41`
  (+2.76 % batch / +2.67 % steady C=4/8/16, +3.02 % C=8, −1.15 % 20K prefill, 20/20 bit-exact;
  pass `P2P_AR_TWOSHOT_W2=0` for legacy cyclic two-shot). For high-concurrency C=16..32 on `-r41`,
  opt in with `MAX_NUM_SEQS=32 MAX_CUDAGRAPH_CAPTURE_SIZE=256 P2P_AR_M_MAX=256` (+2.00 % steady /
  +1.46 % batch C=32 = `2,997 tok/s`, +1.12 % C=24, `5.12M` GPU KV, 20/20 bit-exact). `-r41` also
  bakes the fail-closed SM120 VMM `COMP_GENERIC=1` anti-P2P guard, PDL load hardening, and native
  `cubit_cr17_r2` SM120 `wo_a` / prefill schedules (instant prefill rollback via
  `VLLM_MOET_B12X_MOE_PREFILL_FAST_FC_TEXT=2`).
