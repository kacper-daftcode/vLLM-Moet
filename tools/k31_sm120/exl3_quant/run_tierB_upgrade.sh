#!/usr/bin/env bash
# Turnkey Maintenance Runbook Script for EXL3 Mixed-Precision 5-bit (Tier B) Pack Build & Rollout.
#
# SAFETY: Defaults to DRY_RUN=1 (prints exact commands without stopping k31-hybrid or touching GPUs).
# Only run with DRY_RUN=0 AFTER explicit user approval for a ~25-30 min maintenance window!
#
# Usage:
#   /opt/moet/diagnostics/exl3_tierB_prep/run_tierB_upgrade.sh              # dry-run preview
#   DRY_RUN=0 TIER=balanced /opt/moet/diagnostics/exl3_tierB_prep/run_tierB_upgrade.sh
set -euo pipefail

DRY_RUN="${DRY_RUN:-1}"
TIER="${TIER:-balanced}"                              # balanced (Tier B) or conservative (Tier A)
IMAGE="${IMAGE:-vllm-moet-sm120:k31-hybrid-r8}"
REF_PACK="${REF_PACK:-/data/packs/k31-exl3-6bpw}"
OUT_PACK="${OUT_PACK:-/data/packs/k31-exl3-mixed-tierB}"
HESS_DIR="${HESS_DIR:-/tmp/k31_hessians_tierB}"
PREP_DIR="/opt/moet/diagnostics/exl3_tierB_prep"
QUANT_SCRIPT="/opt/moet/diagnostics/subagent2_exl3_k5_mixed/quantize_k31_mixed.py"
CAL_NAME="k31-cal-hess-tierB"
CAL_PORT="8032"

run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC   ] $*"
    eval "$@"
  fi
}

echo "=== EXL3 Mixed-Precision Upgrade Plan (TIER=$TIER, OUT_PACK=$OUT_PACK, DRY_RUN=$DRY_RUN) ==="

# ------------------------------------------------------------------------------
# Step 0: Pre-flight sanity checks (always safe)
# ------------------------------------------------------------------------------
[[ -d "$REF_PACK" ]] || { echo "Missing REF_PACK=$REF_PACK" >&2; exit 2; }
[[ -f "$QUANT_SCRIPT" ]] || { echo "Missing $QUANT_SCRIPT" >&2; exit 2; }
[[ -f "/data/cache/exllamav3-sm120/exllamav3_ext.so" ]] || { echo "Missing prebuilt exllamav3_ext.so" >&2; exit 2; }
[[ -d "/opt/exllamav3/exllamav3" ]] || { echo "Missing /opt/exllamav3" >&2; exit 2; }
[[ -f "/data/cache/k31-routes/sequences.jsonl" ]] || { echo "Missing sequences.jsonl" >&2; exit 2; }
echo "[OK] All host assets verified (exllamav3_ext.so, /opt/exllamav3, REF_PACK, calibration corpus)."

# ------------------------------------------------------------------------------
# Step 1: Stop live k31-hybrid container (frees all 8 RTX PRO 6000 GPUs)
# ------------------------------------------------------------------------------
run "docker stop k31-hybrid && docker rm k31-hybrid"

# ------------------------------------------------------------------------------
# Step 2: Launch temporary BF16 calibration server (EXL3=0, RESIDENT=256, --enforce-eager, SPEC_TOKENS=5)
#   - Uses rank-0-only filtered hook (133 keys = 20.16 GiB for Tier B; 69 keys = 13.21 GiB for Tier A)
#   - EXL3=0 yields exact BF16 activations; RESIDENT=256 frees 17.34 GiB/GPU so BF16 fits with ~28 GiB free
#   - --enforce-eager guarantees Python UnquantizedLinearMethod.apply runs on every decode/draft step!
# ------------------------------------------------------------------------------
run "mkdir -p '$HESS_DIR' && chmod 777 '$HESS_DIR'"
run "NAME='$CAL_NAME' PORT='$CAL_PORT' IMAGE='$IMAGE' \
  EXL3=0 RESIDENT=256 SPARE=8 PLACEMENT=/data/packs/k31-hybrid/placement-272.json \
  SPEC_TOKENS=5 MAX_MODEL_LEN=8192 DROP_CACHES=0 WAIT_READY=0 \
  EXTRA_DOCKER_ARGS=\"--entrypoint /hess_tools/cal_entrypoint_tierB.sh \
    -v $PREP_DIR:/hess_tools:ro \
    -v $HESS_DIR:/hessians \
    -e VLLM_MOET_K31_HESSIAN_DIR=/hessians \
    -e VLLM_MOET_K31_HESSIAN_TIER=$TIER\" \
  EXTRA_ARGS='--enforce-eager' \
  /opt/moet/run-k31-hybrid.sh"

# ------------------------------------------------------------------------------
# Step 3: Drive calibration prompts + dump & validate rank0 Hessians
# ------------------------------------------------------------------------------
run "python3 -B '$PREP_DIR/collect_hessians_tierB.py' \
  --tier '$TIER' --port '$CAL_PORT' --hess-dir '$HESS_DIR'"

# ------------------------------------------------------------------------------
# Step 4: Stop & remove temporary calibration server
# ------------------------------------------------------------------------------
run "docker stop '$CAL_NAME' && docker rm '$CAL_NAME'"

# ------------------------------------------------------------------------------
# Step 5: 8-GPU Parallel Incremental Quantization (--patch-from /data/packs/k31-exl3-6bpw)
#   - Tier B: copies 497 K=6 layers verbatim; re-quantizes 29 replicated (~25s) + 128 rank layers (~5.5 min)
#   - Tier A: copies 585 K=6 layers verbatim; re-quantizes  0 replicated (~2s)  +  69 rank layers (~4.4 min)
# ------------------------------------------------------------------------------
run "mkdir -p '$OUT_PACK'"
run "docker run --rm --gpus '\"device=0,1,2,3,4,5,6,7\"' --ipc host --entrypoint bash \
  -e PYTHONHASHSEED=0 \
  -v /data/models:/data/models:ro \
  -v '$REF_PACK':'$REF_PACK':ro \
  -v '$OUT_PACK':'$OUT_PACK' \
  -v '$HESS_DIR':'$HESS_DIR':ro \
  -v /data/cache/exllamav3-sm120:/data/cache/exllamav3-sm120:ro \
  -v /opt/exllamav3:/opt/exllamav3:ro \
  -v /opt/moet/diagnostics/subagent2_exl3_k5_mixed:/work:ro \
  '$IMAGE' -lc '
set -euo pipefail
CUDA_VISIBLE_DEVICES=0 python3 -B /work/quantize_k31_mixed.py \
  --mode replicated --tier $TIER --patch-from $REF_PACK --hess-dir $HESS_DIR --out-dir $OUT_PACK
pids=()
for r in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=\$r python3 -B /work/quantize_k31_mixed.py \
    --mode rank --rank \$r --tier $TIER --patch-from $REF_PACK --hess-dir $HESS_DIR --out-dir $OUT_PACK &
  pids+=(\$!)
done
for pid in \"\${pids[@]}\"; do wait \"\$pid\"; done
'"

# ------------------------------------------------------------------------------
# Step 6: CPU-Only Pack Integrity Verification (bit-exact K=6 check + shapes + finiteness)
# ------------------------------------------------------------------------------
run "docker run --rm --network none --entrypoint bash -e CUDA_VISIBLE_DEVICES='' \
  -v /data/models:/data/models:ro \
  -v '$REF_PACK':'$REF_PACK':ro \
  -v '$OUT_PACK':'$OUT_PACK':ro \
  -v /opt/moet/diagnostics/subagent2_exl3_k5_mixed:/opt/moet/diagnostics/subagent2_exl3_k5_mixed:ro \
  -v '$PREP_DIR':/prep:ro \
  '$IMAGE' -lc 'python3 -B /prep/verify_pack_cpu.py --pack-dir $OUT_PACK --tier $TIER --ref-pack $REF_PACK'"

# ------------------------------------------------------------------------------
# Step 7: Relaunch production k31-hybrid on r8 with new mixed-precision pack
#   Option A (RECOMMENDED — zero placement churn, +35.7K extra KV cache tokens -> 708K total KV):
#     EXL3_DIR=$OUT_PACK WAIT_READY=1 /opt/moet/run-k31-hybrid.sh
#   Option B (Optional — spend 453 MiB on +216 MoE slots via regenerated bucket placement):
#     PLACEMENT=/data/packs/k31-hybrid/placement-354-buckets.json EXL3_DIR=$OUT_PACK WAIT_READY=1 /opt/moet/run-k31-hybrid.sh
#   Instant Rollback (zero rebuild):
#     docker stop k31-hybrid && docker rm k31-hybrid && WAIT_READY=1 /opt/moet/run-k31-hybrid.sh
# ------------------------------------------------------------------------------
run "EXL3_DIR='$OUT_PACK' WAIT_READY=1 /opt/moet/run-k31-hybrid.sh"

# Optional cleanup after verifying live server health & quality:
# rm -rf "$HESS_DIR"
