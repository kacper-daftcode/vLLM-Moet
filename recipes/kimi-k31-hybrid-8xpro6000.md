---
id: kimi-k31-hybrid-8xpro6000
model: moonshotai/Kimi-K3.1-Pro
hardware: 8x RTX PRO 6000 Blackwell (96 GB, sm_120, PCIe)
ghcr_image: ghcr.io/kacper-daftcode/vllm-moet:k31-hybrid-r18
local_tag: vllm-moet-sm120:k31-hybrid-r18
dockerfile: docker/sm120/k31_hybrid/Dockerfile.r18
launcher: docker/sm120/run-k31-hybrid-r13.sh
hf_models:
  - moonshotai/Kimi-K3.1-Pro
  - Inferact/Kimi-K3.1-Pro-DSpark
  - thepiratelab/Kimi-K3.1-Pro-EXL3-SM120-Packs
blog_url: https://thepiratelab.com/recipes/kimi-k31-hybrid-8xpro6000
---

# Recipe: Kimi-K3.1-Pro Hybrid (`r18`) on 8× RTX PRO 6000 (`sm_120`)

Runs the 1T+ parameter `moonshotai/Kimi-K3.1-Pro` MoE (896 experts, 93 layers) on **8× PCIe RTX PRO
6000 (96 GB)** with **1.45M GPU KV tokens (`2.76× @ 524K`)**, Plan M3d EXL3 + EWMA MXFP4 hybrid MoE,
AVX-512 CPU tier + PCIe Gen5 UVA split, 3-level Hypercube PCIe IPC DCP reduce-scatter (`11.68×` vs
BAR1 incast), 1-launch SM120 EXL3 K=6, `6 → 3` EXL3 MoE fusion, 4-bit `trellis-kv`, Dual-NUMA v2
compact KV offload, and the `Inferact/Kimi-K3.1-Pro-DSpark` GQA SW2048 drafter (`k ≤ 7`).

- **Measured record (`r18`, 8× PRO 6000):** `60.63` code / `61.39` math / `56.04` polish / `69.25`
  verbatim C=1 tok/s, `67.55` C=2, `89.82` C=8 CB dec agg (`80.10` wall), **`1,448,690` GPU KV tokens**,
  OOC 6/6 exact (`615/615` dijkstra, `397/397` agent_json).
- **Deep dive:** [`docs/k31-hybrid-sm120.md`](../docs/k31-hybrid-sm120.md).

## 1. Pre-Flight Check

```bash
python3 tools/moet_preflight.py kimi-k31-hybrid-8xpro6000 --disk-path /data
# 8 free RTX PRO 6000 (96 GB each), PCIe P2P enabled (disable PCIe ACS if needed)
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv
nvidia-smi topo -p2p r
# Dual-socket AVX-512 BF16/VNNI/VBMI CPU (e.g. 2x EPYC 9354 znver4) & >= 512 GiB RAM (1+ TiB recommended)
grep -m1 -oE "avx512(bf16|vnni|vbmi)" /proc/cpuinfo | sort -u
free -g && df -h /data
# Optional host PCIe/ACS & NUMA setup (keep PCIe Relaxed Ordering RO=0 on Genoa xGMI!):
# sudo docker/sm120/host/disable-pcie-acs.sh
# sudo docker/sm120/host/tune-pcie-k31.sh
```

## 2. Get the Image

Primary (pre-built GHCR image — strongly recommended because `r18` layers 15 incremental builds
`Dockerfile`..`Dockerfile.r18`):

```bash
export IMAGE=ghcr.io/kacper-daftcode/vllm-moet:k31-hybrid-r18
docker pull "$IMAGE"
```

Fallback: build the layered chain in `docker/sm120/k31_hybrid/` (`Dockerfile` through `Dockerfile.r18`).

## 3. Download Models & Pre-Built Packs

```bash
export MODEL_DIR=/data/models/Kimi-K3.1-Pro
export DRAFT_DIR=/data/models/Kimi-K3.1-Pro-DSpark
export PACKS_DIR=/data/packs/k31-sm120

hf download moonshotai/Kimi-K3.1-Pro --local-dir "$MODEL_DIR"
hf download Inferact/Kimi-K3.1-Pro-DSpark --local-dir "$DRAFT_DIR"
# Pre-quantized EXL3 dense (6 bpw) + Plan M3d EXL3 MoE (573/L) packs (or generate locally via tools/k31_sm120/exl3_quant/ & exl3_moe/):
hf download thepiratelab/Kimi-K3.1-Pro-EXL3-SM120-Packs --local-dir "$PACKS_DIR"

# One-time MXFP4 CPU-tier expert store & SM120 layout tables:
export STORE=/data/packs/k31-hybrid
export TABLES=/data/cache/k31-tables
python3 tools/k31_sm120/cpu_moe/build_store.py --model-dir "$MODEL_DIR" --out "$STORE"
python3 tools/k31_sm120/cpu_tier/b12x_layout_probe.py --out "$TABLES"
```

## 4. Launch (`r18` Full-Stack Turbo + GQA SW2048 DSpark)

```bash
IMAGE="$IMAGE" MODEL_DIR="$MODEL_DIR" DRAFT_DIR="$DRAFT_DIR" \
  STORE="$STORE" TABLES="$TABLES" \
  EXL3_DIR="$PACKS_DIR/k31-exl3-6bpw" \
  EXL3_MOE_DIR="$PACKS_DIR/k31-exl3-moe-m3d_573" \
  EXL3_MOE_MAX_GB=58.5 EXL3_MOE_DYN_SLOTS=52 \
  EXL3_FUSED1=1 EXL3_DUAL=1 EXL3_MOE_FUSED3=1 EXL3_SKIP_DRAFT=1 \
  SPEC_TOKENS=7 ADAPTIVE_MAX_K=7 DRAFT_ATTENTION_BACKEND="" \
  MAX_NUM_SEQS=8 WAIT_READY=1 \
  docker/sm120/run-k31-hybrid-r13.sh
```

Preview the exact generated `docker run` command without launching by passing `--dry-run`.

## 5. Post-Deploy Verification Gate

```bash
python3 tools/moet_verify.py kimi-k31-hybrid-8xpro6000 --url http://127.0.0.1:8031 --container k31-hybrid
docker logs k31-hybrid 2>&1 | grep -E "GPU KV cache|r18|EXL3_FUSED1|Hypercube" | tail -n 20
curl -sf http://127.0.0.1:8031/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "moonshotai/Kimi-K3.1-Pro",
  "messages": [{"role": "user", "content": "Implement Dijkstra shortest path in Python with heapq."}],
  "max_tokens": 256, "temperature": 0
}' | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['usage'], r['choices'][0]['message']['content'][:120])"
```

Expected: `GPU KV cache: ~1,448,690 tokens` (`2.76× @ 524K` with `LANGUAGE_ONLY=1`) or `~986,489 tokens`
(`1.88× @ 524K` with MoonViT3d vision enabled by default, `LANGUAGE_ONLY=0`), `C=1` code `~58–61 tok/s`,
`0` cpu_tier or CUDA errors.

## 6. Known Gotchas

- `run-k31-hybrid-r13.sh` enables MoonViT3d vision by default (`LANGUAGE_ONLY=0`, `0.83 GiB` ViT,
  `~986K` GPU KV, optional `LIMIT_MM_PER_PROMPT='{"image": 16}'`); pass `LANGUAGE_ONLY=1` to reclaim
  the full `1.45M`-token text-only GPU KV pool.
- **Keep PCIe Relaxed Ordering `RO=0` on AMD Genoa xGMI** — `RO=1` yields `0.00%` bandwidth gain and
  causes 256 B cross-socket BAR1 TLP reordering.
- Set `EXL3_SKIP_DRAFT=1` and `DRAFT_ATTENTION_BACKEND=""` when serving the GQA SW2048
  `Inferact/Kimi-K3.1-Pro-DSpark` drafter (prevents EXL3 layer 93–97 prefix collisions).
- On dual-socket hosts, leave `KV_OFFLOAD_NUMA_MODE=auto_local` so the r13 lead-first pinlock keeps
  ~100% local NUMA-0 / NUMA-1 page residency.
