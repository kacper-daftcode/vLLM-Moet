#!/usr/bin/env bash
# Turnkey Maintenance-Window Build Runbook for Kimi-K3.1-Pro Plan M3d / M3a EXL3 MoE Pack
# (Zero-Storage 2.52 GiB X_l + 4.40 GiB H_in Collector -> 90s Layer-1 Gate -> 8-GPU Overnight Build).
#
# CRITICAL SAFETY DEFAULT: DRY_RUN=1 (prints exact commands & runs host pre-flight checks ONLY;
# NEVER stops live k31-hybrid, NEVER allocates GPU VRAM, NEVER modifies /opt/vLLM-Moet or /data/packs!).
#
# Examples:
#   # Safe dry-run preview (default Plan M3d: 64@K4 + 509@K3, ~80.02 GiB/GPU + K=3 cold store):
#   /opt/moet/diagnostics/r12_levers/l3_plan_m3_quant/run_plan_m3_build.sh
#
#   # Dry-run preview for Plan M3a (605@K3, max decode speed):
#   PLAN=m3a_605 /opt/moet/diagnostics/r12_levers/l3_plan_m3_quant/run_plan_m3_build.sh
#
#   # Maintenance-window 5-min test: collect real X_l + H_in and run ONLY the 90s Layer-1 SQNR gate:
#   DRY_RUN=0 VERIFY_ONLY=1 /opt/moet/diagnostics/r12_levers/l3_plan_m3_quant/run_plan_m3_build.sh
#
#   # Maintenance-window full overnight build (resumable if Ctrl-C'd via SKIP_COLLECT=1 + --resume):
#   DRY_RUN=0 PLAN=m3d_573 INCLUDE_COLD_STORE=1 /opt/moet/diagnostics/r12_levers/l3_plan_m3_quant/run_plan_m3_build.sh
set -euo pipefail

DRY_RUN="${DRY_RUN:-1}"
PLAN="${PLAN:-m3d_573}"                                # m3d_573 (recommended) | m3a_605 (max speed)
INCLUDE_COLD_STORE="${INCLUDE_COLD_STORE:-1}"          # 1 = quantize all 896/L (-57..-62% prefill H2D), 0 = resident only
IMAGE="${IMAGE:-vllm-moet-sm120:k31-hybrid-r11}"
STORE_DIR="${STORE_DIR:-/data/packs/k31-hybrid}"
ACTS_DIR="${ACTS_DIR:-/data/cache/k31-moe-acts-m3}"
OUT_PACK="${OUT_PACK:-/data/packs/k31-exl3-moe-${PLAN}}"
WORK_DIR="/opt/moet/diagnostics/r12_levers/l3_plan_m3_quant"
LEGACY_M3_DIR="/opt/moet/diagnostics/plan_m3_exl3_moe"
CAL_NAME="k31-cal-m3-acts"
CAL_PORT="8032"
CAL_EXL3="${CAL_EXL3:-1}"                              # 1 = match production EXL3 6bpw dense weights
N_CAL="${N_CAL:-4096}"
BATCH_EXPERTS="${BATCH_EXPERTS:-32}"
SKIP_COLLECT="${SKIP_COLLECT:-0}"                      # 1 = reuse existing validated $ACTS_DIR
VERIFY_ONLY="${VERIFY_ONLY:-0}"                        # 1 = stop after 90s Layer-1 SQNR gate

case "$PLAN" in
  m3d_573) PLACEMENT_JSON="$WORK_DIR/placement_m3d_573.json" ;;
  m3a_605) PLACEMENT_JSON="$LEGACY_M3_DIR/placement_m3a_605.json" ;;
  m3b_685) PLACEMENT_JSON="$LEGACY_M3_DIR/placement_m3b_685.json" ;;
  *) echo "ERROR: Unsupported PLAN='$PLAN' (expected m3d_573 | m3a_605 | m3b_685)" >&2; exit 2 ;;
esac

COLD_FLAG=""
[[ "$INCLUDE_COLD_STORE" == "1" ]] && COLD_FLAG="--include-cold-store"

run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC   ] $*"
    eval "$@"
  fi
}

echo "========================================================================"
echo " Plan M3 EXL3 MoE Turnkey Build Runbook"
echo "   PLAN=$PLAN | INCLUDE_COLD_STORE=$INCLUDE_COLD_STORE | DRY_RUN=$DRY_RUN"
echo "   IMAGE=$IMAGE | VERIFY_ONLY=$VERIFY_ONLY | SKIP_COLLECT=$SKIP_COLLECT"
echo "   ACTS_DIR=$ACTS_DIR"
echo "   OUT_PACK=$OUT_PACK"
echo "========================================================================"

# ------------------------------------------------------------------------------
# Step 0: Read-Only Pre-Flight Host Asset Checks (always safe while live runs)
# ------------------------------------------------------------------------------
[[ -f "$PLACEMENT_JSON" ]] || { echo "Missing placement JSON: $PLACEMENT_JSON" >&2; exit 2; }
[[ -f "$WORK_DIR/cal_hook_moe_acts_m3.py" ]] || { echo "Missing cal_hook_moe_acts_m3.py" >&2; exit 2; }
[[ -x "$WORK_DIR/cal_entrypoint_m3.sh" ]] || { echo "Missing executable cal_entrypoint_m3.sh" >&2; exit 2; }
[[ -f "$WORK_DIR/collect_moe_acts_m3.py" ]] || { echo "Missing collect_moe_acts_m3.py" >&2; exit 2; }
[[ -f "$WORK_DIR/quantize_k31_moe_m3_full.py" ]] || { echo "Missing quantize_k31_moe_m3_full.py" >&2; exit 2; }
[[ -f "$STORE_DIR/rank0/layer01.bin" && -f "$STORE_DIR/rank7/layer92.bin" ]] || { echo "Missing MXFP4 store bins in $STORE_DIR" >&2; exit 2; }
[[ -f "/data/cache/exllamav3-sm120/exllamav3_ext.so" ]] || { echo "Missing /data/cache/exllamav3-sm120/exllamav3_ext.so" >&2; exit 2; }
[[ -d "/opt/exllamav3/exllamav3" ]] || { echo "Missing /opt/exllamav3/exllamav3" >&2; exit 2; }
[[ -f "/data/cache/k31-routes/sequences.jsonl" ]] || { echo "Missing /data/cache/k31-routes/sequences.jsonl" >&2; exit 2; }
[[ -x "/opt/moet/run-k31-hybrid-r11.sh" ]] || { echo "Missing /opt/moet/run-k31-hybrid-r11.sh" >&2; exit 2; }
echo "[OK] All host assets verified (store bins, placement, exllamav3, sequences.jsonl, r11 launcher)."
df -h /data | awk 'NR==1 || NR==2 {print "  [disk] " $0}'

# ------------------------------------------------------------------------------
# Step 1: Stop live k31-hybrid container (ONLY during maintenance window!)
# ------------------------------------------------------------------------------
run "docker stop k31-hybrid && docker rm k31-hybrid"

# ------------------------------------------------------------------------------
# Step 2: ~3-Min Rank-0 Per-Layer MoE Latent Activation + Full-Rank H_in Capture
#   - Captures X_l [4096, 3584] bf16 (2.52 GiB) + H_in [3584, 3584] fp32 (4.40 GiB)
#     + disjoint L1 test set [512, 3584] bf16 (3.5 MiB) across all 92 MoE layers!
#   - Uses ephemeral container k31-cal-m3-acts on port 8032 (--enforce-eager, SPEC_TOKENS=0).
# ------------------------------------------------------------------------------
if [[ "$SKIP_COLLECT" == "0" ]]; then
  run "mkdir -p '$ACTS_DIR' && chmod 777 '$ACTS_DIR'"
  run "NAME='$CAL_NAME' PORT='$CAL_PORT' IMAGE='$IMAGE' \
    EXL3='$CAL_EXL3' RESIDENT=256 SPARE=8 PLACEMENT='$STORE_DIR/placement-272.json' \
    SPEC_TOKENS=0 ADAPTIVE_SPEC=0 KV_OFFLOAD=0 MAX_MODEL_LEN=8192 MAX_NUM_BATCHED_TOKENS=4096 \
    DROP_CACHES=0 COMPACT_MEMORY=0 POST_BOOT_DROP_CACHES=0 POST_BOOT_RENICE=0 CHECK_PCIE=0 WAIT_READY=0 \
    EXTRA_DOCKER_ARGS=\"--entrypoint /m3_cal_tools/cal_entrypoint_m3.sh \
      -v $WORK_DIR:/m3_cal_tools:ro \
      -v $ACTS_DIR:/moe_acts \
      -e VLLM_MOET_K31_M3_ACTS_DIR=/moe_acts \
      -e VLLM_MOET_K31_M3_N_CAL=$N_CAL \
      -e VLLM_MOET_K31_M3_N_TEST=512 \
      -e VLLM_MOET_K31_M3_TEST_LAYERS=1\" \
    EXTRA_ARGS='--enforce-eager' \
    /opt/moet/run-k31-hybrid-r11.sh"

  run "docker run --rm --network host --entrypoint python3 -e CUDA_VISIBLE_DEVICES='' \
    -v /data/cache/k31-routes:/data/cache/k31-routes:ro \
    -v /opt:/opt:ro \
    -v '$ACTS_DIR':'$ACTS_DIR' \
    '$IMAGE' -B '$WORK_DIR/collect_moe_acts_m3.py' \
      --port '$CAL_PORT' --out-dir '$ACTS_DIR' --n-cal '$N_CAL'"

  run "docker stop '$CAL_NAME' && docker rm '$CAL_NAME'"
else
  run "docker run --rm --network none --entrypoint python3 -e CUDA_VISIBLE_DEVICES='' \
    -v '$WORK_DIR':'$WORK_DIR':ro \
    -v '$ACTS_DIR':'$ACTS_DIR':ro \
    '$IMAGE' -B '$WORK_DIR/collect_moe_acts_m3.py' \
      --validate-only --out-dir '$ACTS_DIR' --min-cal-rows '$N_CAL'"
fi

# ------------------------------------------------------------------------------
# Step 3: 90-Second Single-Layer Quality Gate (--verify-1layer on GPU 0, Layer 1)
#   - Proves the +3..5 dB SQNR jump (16.06 -> ~19-21 dB M3d; 13.65 -> ~17-19 dB M3a)
#     with real L1 X_1 + H_in BEFORE committing to the 5-7h overnight 8-GPU build!
# ------------------------------------------------------------------------------
run "mkdir -p '$OUT_PACK/logs'"
run "docker run --rm --gpus '\"device=0\"' --ipc host --entrypoint python3 \
  -v '$STORE_DIR':'$STORE_DIR':ro \
  -v '$ACTS_DIR':'$ACTS_DIR':ro \
  -v /data/cache/exllamav3-sm120:/data/cache/exllamav3-sm120:ro \
  -v /opt/exllamav3:/opt/exllamav3:ro \
  -v '$WORK_DIR':'$WORK_DIR':ro \
  -v '$LEGACY_M3_DIR':'$LEGACY_M3_DIR':ro \
  -v '$OUT_PACK':'$OUT_PACK' \
  '$IMAGE' -B '$WORK_DIR/quantize_k31_moe_m3_full.py' \
    --plan '$PLAN' --verify-1layer --verify-layer 1 --fail-on-gate \
    --placement-path '$PLACEMENT_JSON' --acts-dir '$ACTS_DIR' --out-dir '$OUT_PACK'"

if [[ "$VERIFY_ONLY" == "1" ]]; then
  echo "[INFO] VERIFY_ONLY=1: stopping after 90-second single-layer gate (inspect $OUT_PACK/verify_1layer_L1.json)."
  exit 0
fi

# ------------------------------------------------------------------------------
# Step 4: 8-GPU Rank-Parallel Overnight Quantization (100% resumable via --resume!)
#   - Each GPU r in 0..7 quantizes rank{r}/layer{01..92}.bin -> rank{r}/layer{01..92}.exl3
#   - Atomic .tmp -> fsync -> rename writes; safe to Ctrl-C and restart with SKIP_COLLECT=1!
# ------------------------------------------------------------------------------
run "docker run --rm --gpus '\"device=0,1,2,3,4,5,6,7\"' --ipc host --entrypoint bash \
  -e PYTHONHASHSEED=0 \
  -v '$STORE_DIR':'$STORE_DIR':ro \
  -v '$ACTS_DIR':'$ACTS_DIR':ro \
  -v /data/cache/exllamav3-sm120:/data/cache/exllamav3-sm120:ro \
  -v /opt/exllamav3:/opt/exllamav3:ro \
  -v '$WORK_DIR':'$WORK_DIR':ro \
  -v '$LEGACY_M3_DIR':'$LEGACY_M3_DIR':ro \
  -v '$OUT_PACK':'$OUT_PACK' \
  '$IMAGE' -lc '
set -euo pipefail
pids=()
for r in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=\$r python3 -B $WORK_DIR/quantize_k31_moe_m3_full.py \
    --plan $PLAN $COLD_FLAG --rank \$r --batch-experts $BATCH_EXPERTS --resume \
    --placement-path $PLACEMENT_JSON --acts-dir $ACTS_DIR --out-dir $OUT_PACK \
    > $OUT_PACK/logs/quant_${PLAN}_rank\${r}.log 2>&1 &
  pids+=(\$!)
done
fail=0
for i in \"\${!pids[@]}\"; do
  if ! wait \"\${pids[\$i]}\"; then
    echo \"ERROR: rank \$i failed! Check $OUT_PACK/logs/quant_${PLAN}_rank\${i}.log\" >&2
    fail=1
  fi
done
exit \$fail
'"

# ------------------------------------------------------------------------------
# Step 5: CPU-Only Full Pack Integrity Check (all 8 ranks x 92 layers = 736 files)
# ------------------------------------------------------------------------------
run "docker run --rm --network none --entrypoint python3 -e CUDA_VISIBLE_DEVICES='' \
  -v '$WORK_DIR':'$WORK_DIR':ro \
  -v '$LEGACY_M3_DIR':'$LEGACY_M3_DIR':ro \
  -v '$OUT_PACK':'$OUT_PACK':ro \
  '$IMAGE' -B '$WORK_DIR/quantize_k31_moe_m3_full.py' \
    --plan '$PLAN' $COLD_FLAG --verify-pack --verify-all-ranks \
    --placement-path '$PLACEMENT_JSON' --out-dir '$OUT_PACK'"

# ------------------------------------------------------------------------------
# Step 6: Relaunch Live Serving (or Rollback cleanly to r11)
# ------------------------------------------------------------------------------
echo "=== Next Step: Relaunch Serving ==="
echo "  To restore current production r11 immediately:"
echo "    WAIT_READY=1 /opt/moet/run-k31-hybrid-r11.sh"
echo "  Once Plan M3 EXL3-MoE runtime pack ($OUT_PACK) is wired into r12, launch with EXL3_MOE_PACK=$OUT_PACK."
