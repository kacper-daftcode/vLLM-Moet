#!/usr/bin/env bash
# verify-r9-host.sh — Comprehensive pre-flight & post-launch verification for k31-hybrid-r9 on supermicro-01.
#
# Verifies:
#   1. Kernel boot params (iommu=pt, nouveau blacklisted), systemd health, driver/NVML status
#      (gracefully handles host NVML 615/620 mismatch by falling back to container nvidia-smi and PCIe sysfs).
#   2. PCIe fabric: ACS=0 on all bridges, Gen5 x16 on all 8 GPUs, 10BitTagReq+ on all 8 GPUs,
#      MaxReadReq=4096 B on all 8 GPUs, MaxPayload=256 B.
#   3. CPU governors (performance), C2 idle disabled, VM/NUMA sysctls, THP, kthread affinity
#      (zero overlap with dispatcher cores 64,72..120 and pool cores).
#   4. NUMA 0 / NUMA 1 free memory balance, CMA headroom, and storage mounts (/data/models, /data/packs, /data/kvcache).
#   5. Post-launch container checks (when container is running and not --pre-flight):
#      - Zero cross-NUMA bind:<node> store spill across Ranks 0-7
#      - nice == -15 on all 128 critical cpu_tier TIDs (8 main + 8 dispatchers + 112 pool workers)
#      - GPU VRAM/power/ECC health via nvidia-smi fallback
#      - HTTP /health == 200 (skipped cleanly with --no-http or --pre-flight)
#
# Usage:
#   verify-r9-host.sh [--pre-flight | --post-launch] [--no-http] [--container k31-hybrid] [--port 8031]
set -euo pipefail

MODE="auto"
SKIP_HTTP=0
CONTAINER_NAME="${CONTAINER_NAME:-k31-hybrid}"
PORT="${PORT:-8031}"
EXPECT_MRRS="${EXPECT_MRRS:-4096}"
EXPECT_NICE="${EXPECT_NICE:--15}"

usage() {
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pre-flight)   MODE="pre-flight"; shift ;;
    --post-launch)  MODE="post-launch"; shift ;;
    --no-http|--skip-http) SKIP_HTTP=1; shift ;;
    --container)    CONTAINER_NAME="${2:-}"; shift 2 ;;
    --port)         PORT="${2:-}"; shift 2 ;;
    --mrrs)         EXPECT_MRRS="${2:-}"; shift 2 ;;
    --nice)         EXPECT_NICE="${2:-}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

PASS=0
WARN=0
FAIL=0

ok()   { PASS=$((PASS + 1)); printf "  [PASS] %s\n" "$*"; }
warn() { WARN=$((WARN + 1)); printf "  [WARN] %s\n" "$*"; }
fail() { FAIL=$((FAIL + 1)); printf "  [FAIL] %s\n" "$*"; }

CONTAINER_UP=0
if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"; then
  CONTAINER_UP=1
fi
if [[ "$MODE" == "auto" ]]; then
  if (( CONTAINER_UP == 1 )); then MODE="post-launch"; else MODE="pre-flight"; fi
fi

echo "========================================================================"
echo " supermicro-01 k31-hybrid-r9 Verification (mode=${MODE}, container=${CONTAINER_NAME}, http=$( (( SKIP_HTTP )) && echo SKIP || echo ON ))"
echo "========================================================================"

echo ""
echo "=== 1. KERNEL, SYSTEMD & DRIVER / NVML ==="
cmdline=$(cat /proc/cmdline)
echo "  cmdline: $cmdline"
if grep -qw 'iommu=pt' <<< "$cmdline"; then ok "iommu=pt active"; else fail "iommu=pt missing from /proc/cmdline"; fi
if lsmod | grep -q '^nouveau '; then fail "nouveau kernel module is loaded"; else ok "nouveau not loaded"; fi

failed_units_list=$(systemctl --failed --plain --no-legend --no-pager 2>/dev/null | awk 'NF {print $1}' | paste -sd, - || true)
failed_units=$(systemctl --failed --plain --no-legend --no-pager 2>/dev/null | awk 'NF' | wc -l || echo 0)
if (( failed_units == 0 )); then ok "systemd failed units: 0"; else warn "systemd failed units (${failed_units}): ${failed_units_list}"; fi

kdrv=$(cat /proc/driver/nvidia/version 2>/dev/null | head -n1 || echo "unknown")
echo "  kernel driver: $kdrv"

# Graceful nvidia-smi with container & PCIe sysfs fallback
NVSMI_MODE="none"
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  NVSMI_MODE="host"
  ok "host nvidia-smi functional"
else
  if (( CONTAINER_UP == 1 )) && docker exec "$CONTAINER_NAME" nvidia-smi -L >/dev/null 2>&1; then
    NVSMI_MODE="container"
    warn "host nvidia-smi NVML version mismatch (fallback: docker exec $CONTAINER_NAME nvidia-smi works)"
  else
    NVSMI_MODE="sysfs"
    warn "host nvidia-smi NVML unavailable and no running container fallback; using PCIe sysfs"
  fi
fi

echo ""
echo "=== 2. PCIE FABRIC (ACS, GEN5 x16, 10BitTagReq+, MRRS=${EXPECT_MRRS} B) ==="
acs_left=$(for bdf in $(lspci -d ::0604 | awk '{print $1}'); do setpci -s "$bdf" ECAP_ACS+0x6.w 2>/dev/null || true; done | awk 'NF && $1 != "0000" {c++} END {print c+0}')
if (( acs_left == 0 )); then ok "PCIe ACS disabled on all 0604 bridges (0 enabled)"; else fail "PCIe ACS still enabled on $acs_left bridge(s)"; fi

pcie_summary=$(python3 - "$EXPECT_MRRS" <<'PY'
import re, subprocess, sys
want_mrrs = int(sys.argv[1])
r = subprocess.run(["lspci", "-D", "-nn", "-d", "10de:"], capture_output=True, text=True, check=True)
gpus = [l.split()[0] for l in r.stdout.splitlines() if "3D controller" in l or "VGA compatible" in l]
bad_10bt, bad_mrrs, bad_link, bad_mps = [], [], [], []
rows = []
for idx, fbdf in enumerate(gpus):
    bdf = fbdf[5:] if fbdf.startswith("0000:") else fbdf
    def rd(reg):
        return int(subprocess.check_output(["setpci", "-s", bdf, reg], text=True).strip(), 16)
    dctl = rd("CAP_EXP+0x08.w")
    dctl2 = rd("CAP_EXP+0x28.w")
    lsta = rd("CAP_EXP+0x12.w")
    mps = 128 << ((dctl >> 5) & 7)
    mrrs = 128 << ((dctl >> 12) & 7)
    t10 = (dctl2 >> 12) & 1
    spd = lsta & 0xf
    wid = (lsta >> 4) & 0x3f
    numa = open(f"/sys/bus/pci/devices/{fbdf}/numa_node").read().strip()
    rows.append(f"GPU{idx} {bdf} (N{numa}): Gen{spd}x{wid} MPS={mps}B MRRS={mrrs}B 10BitTagReq={t10} DevCtl=0x{dctl:04x} DevCtl2=0x{dctl2:04x}")
    if t10 != 1: bad_10bt.append(f"GPU{idx}({bdf})")
    if mrrs != want_mrrs: bad_mrrs.append(f"GPU{idx}({bdf})={mrrs}B")
    if spd < 5 or wid < 16: bad_link.append(f"GPU{idx}({bdf})=Gen{spd}x{wid}")
    if mps != 256: bad_mps.append(f"GPU{idx}({bdf})={mps}B")
print(f"COUNT={len(gpus)}")
print(f"BAD_LINK={','.join(bad_link)}")
print(f"BAD_10BT={','.join(bad_10bt)}")
print(f"BAD_MRRS={','.join(bad_mrrs)}")
print(f"BAD_MPS={','.join(bad_mps)}")
for row in rows:
    print(f"ROW={row}")
PY
)
gpu_cnt=$(sed -n 's/^COUNT=//p' <<< "$pcie_summary")
bad_link=$(sed -n 's/^BAD_LINK=//p' <<< "$pcie_summary")
bad_10bt=$(sed -n 's/^BAD_10BT=//p' <<< "$pcie_summary")
bad_mrrs=$(sed -n 's/^BAD_MRRS=//p' <<< "$pcie_summary")
bad_mps=$(sed -n 's/^BAD_MPS=//p' <<< "$pcie_summary")
grep '^ROW=' <<< "$pcie_summary" | sed 's/^ROW=/    /'

if (( gpu_cnt == 8 )); then ok "Detected all 8 NVIDIA GPUs"; else fail "Expected 8 GPUs, found $gpu_cnt"; fi
if [[ -z "$bad_link" ]]; then ok "All 8 GPUs linked at Gen5 x16"; else fail "Degraded PCIe link: $bad_link"; fi
if [[ -z "$bad_mps"  ]]; then ok "All 8 GPUs at MPS=256 B (GB202GL HW max)"; else warn "Unexpected MPS: $bad_mps"; fi
if [[ -z "$bad_10bt" ]]; then ok "10BitTagReq+ enabled on all 8 GPUs"; else fail "10BitTagReq- disabled on: $bad_10bt (run tune-pcie-k31.sh --apply)"; fi
if [[ -z "$bad_mrrs" ]]; then ok "MaxReadReq=${EXPECT_MRRS} B on all 8 GPUs"; else fail "MaxReadReq != ${EXPECT_MRRS} B on: $bad_mrrs (run tune-pcie-k31.sh --apply)"; fi

echo ""
echo "=== 3. CPU GOVERNOR, C-STATES, SYSCTLS & KTHREAD ISOLATION ==="
govs=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | tr '\n' ' ' | xargs)
if [[ "$govs" == "performance" ]]; then ok "CPU scaling governor: performance"; else fail "CPU scaling governor: '$govs' (expected performance)"; fi

c2=$(sort -u /sys/devices/system/cpu/cpu*/cpuidle/state2/disable 2>/dev/null | tr '\n' ' ' | xargs)
if [[ "$c2" == "1" ]]; then ok "Deep C2 idle disabled on all CPUs"; else warn "C2 state2/disable: '$c2' (expected 1)"; fi

for kv in "vm.compaction_proactiveness:0:fail" "kernel.numa_balancing:0:fail" "vm.swappiness:1:warn" "vm.zone_reclaim_mode:1:warn"; do
  k="${kv%%:*}"; rest="${kv#*:}"; want="${rest%%:*}"; sev="${rest#*:}"
  cur=$(sysctl -n "$k" 2>/dev/null || echo "?")
  if [[ "$cur" == "$want" ]]; then
    ok "$k = $cur"
  elif [[ "$sev" == "fail" ]]; then
    fail "$k = $cur (expected $want)"
  else
    warn "$k = $cur (recommended $want for r9 NUMA spill prevention)"
  fi
done

thp_en=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo "?")
if grep -q '\[madvise\]' <<< "$thp_en"; then ok "THP enabled: $thp_en"; else warn "THP enabled: $thp_en (expected [madvise])"; fi

kthread_report=$(python3 - <<'PY'
import re, subprocess
def parse_list(s):
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part: continue
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return out
dispatchers = {64, 72, 80, 88, 96, 104, 112, 120}
pool = set()
for m in (0, 8, 16, 24, 32, 40, 48, 56):
    pool.update(range(m + 1, m + 8))
    pool.update(range(m + 65, m + 72))
bad = []
for name in ("kcompactd0", "kswapd0", "kcompactd1", "kswapd1", "khugepaged"):
    r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
    for pid in r.stdout.split():
        st = open(f"/proc/{pid}/status").read()
        cs = re.search(r"Cpus_allowed_list:\s+(.+)", st).group(1).strip()
        cset = parse_list(cs)
        ov_d = sorted(cset & dispatchers)
        ov_p = sorted(cset & pool)
        print(f"ROW={name:<12} pid={pid:<6} cpus={cs:<16} disp_overlap={ov_d} pool_overlap={ov_p}")
        if ov_d or ov_p:
            bad.append(f"{name}({cs})")
print(f"BAD={','.join(bad)}")
PY
)
grep '^ROW=' <<< "$kthread_report" | sed 's/^ROW=/    /'
bad_kth=$(awk -F= '/^BAD=/{print $2}' <<< "$kthread_report")
if [[ -z "$bad_kth" ]]; then
  ok "All kernel MM threads isolated off dispatcher & pool cores"
else
  fail "Kernel MM threads overlap dispatcher/pool cores: $bad_kth (run tune-cpu-numa-k31.sh --apply)"
fi

echo ""
echo "=== 4. NUMA 0 / NUMA 1 BALANCE & STORAGE READINESS ==="
numa_report=$(python3 - <<'PY'
import re
stats = {}
for n in (0, 1):
    mi = {}
    for line in open(f"/sys/devices/system/node/node{n}/meminfo"):
        m = re.match(r"Node \d+ (\S+):\s+(\d+)\s+kB", line)
        if m: mi[m.group(1)] = int(m.group(2)) / 1048576.0
    vs = dict(l.split() for l in open(f"/sys/devices/system/node/node{n}/vmstat"))
    cma_free = int(vs.get("nr_free_cma", 0)) * 4096 / (1024 ** 3)
    stats[n] = (mi["MemTotal"], mi["MemFree"], mi["AnonPages"], mi["FilePages"], cma_free)
    print(f"ROW=Node {n}: Total={mi['MemTotal']:.1f} GiB | Free={mi['MemFree']:.1f} GiB (CMA-free={cma_free:.1f} GiB) | Anon={mi['AnonPages']:.1f} GiB | File={mi['FilePages']:.1f} GiB")
# Imbalance: diff in AnonPages > 25 GiB or either node Free < 15 GiB
anon_diff = abs(stats[0][2] - stats[1][2])
min_free = min(stats[0][1], stats[1][1])
print(f"ANON_DIFF={anon_diff:.1f}")
print(f"MIN_FREE={min_free:.1f}")
PY
)
grep '^ROW=' <<< "$numa_report" | sed 's/^ROW=/    /'
anon_diff=$(awk -F= '/^ANON_DIFF=/{print $2}' <<< "$numa_report")
min_free=$(awk -F= '/^MIN_FREE=/{print $2}' <<< "$numa_report")
if awk -v d="$anon_diff" 'BEGIN{exit !(d <= 25.0)}'; then
  ok "NUMA 0/1 AnonPages balanced (delta=${anon_diff} GiB)"
else
  warn "NUMA 0/1 AnonPages imbalanced (delta=${anon_diff} GiB; expected <= 25 GiB)"
fi
if awk -v f="$min_free" 'BEGIN{exit !(f >= 15.0)}'; then
  ok "NUMA min free RAM >= 15 GiB (min=${min_free} GiB)"
else
  warn "Low NUMA free RAM on at least one node (min=${min_free} GiB)"
fi

for path in /data/models/Kimi-K3.1-Pro/config.json /data/packs/k31-hybrid/manifest.json /data/packs/k31-exl3-6bpw/replicated.safetensors /data/cache/k31-optests/compact-situ/tables/k31_situ_gate.f32 /data/models/Kimi-K3.1-Pro-DSpark-preview/config.json; do
  if [[ -f "$path" ]]; then ok "Asset present: $path"; else fail "Missing asset: $path"; fi
done
if [[ -d /data/kvcache ]]; then
  kv_avail=$(df -BG /data/kvcache | awk 'NR==2{print $4}')
  ok "/data/kvcache present (${kv_avail} available)"
else
  warn "/data/kvcache directory missing (needed for KV_OFFLOAD=phase0|compact)"
fi

if [[ "$MODE" == "post-launch" ]]; then
  echo ""
  echo "=== 5. POST-LAUNCH CONTAINER CHECKS ($CONTAINER_NAME) ==="
  if (( CONTAINER_UP == 0 )); then
    fail "Container '$CONTAINER_NAME' is not running"
  else
    ok "Container '$CONTAINER_NAME' is running"

    # GPU telemetry via fallback
    if [[ "$NVSMI_MODE" == "host" ]]; then
      nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.total,power.draw,power.limit,ecc.mode.current --format=csv | sed 's/^/    /'
      ok "GPU telemetry retrieved via host nvidia-smi"
    elif [[ "$NVSMI_MODE" == "container" ]]; then
      docker exec "$CONTAINER_NAME" nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.total,power.draw,power.limit,ecc.mode.current --format=csv | sed 's/^/    /'
      ok "GPU telemetry retrieved via container nvidia-smi fallback"
    else
      warn "GPU telemetry unavailable via nvidia-smi (PCIe sysfs already verified above)"
    fi

    # Worker NUMA spill + nice audit
    c_audit=$(python3 - "$CONTAINER_NAME" "$EXPECT_NICE" <<'PY'
import os, re, subprocess, sys
cname, want_nice = sys.argv[1], int(sys.argv[2])
out = subprocess.check_output(["docker", "top", cname, "-eo", "pid,args"], text=True).splitlines()[1:]
workers = []
for line in out:
    parts = line.strip().split(None, 1)
    if len(parts) == 2 and "VLLM::Worker_TP" in parts[1]:
        m = re.search(r"Worker_TP(\d+)", parts[1])
        if m: workers.append((int(m.group(1)), int(parts[0])))
workers.sort()
tot_spill = 0
bad_nice = 0
tot_crit = 0
for rank, pid in workers:
    exp_node = 0 if rank < 4 else 1
    rem_node = 1 - exp_node
    spill_p = 0
    for line in open(f"/proc/{pid}/numa_maps"):
        if f"bind:{exp_node}" in line:
            ml = re.search(rf"N{exp_node}=(\d+)", line)
            mr = re.search(rf"N{rem_node}=(\d+)", line)
            lp = int(ml.group(1)) if ml else 0
            rp = int(mr.group(1)) if mr else 0
            if (lp + rp) * 4096 > 10 * (1024 ** 3):
                spill_p += rp
    tot_spill += spill_p * 4096
    mcpu = rank * 8
    dcpu = 64 + rank * 8
    pcpus = set(range(mcpu + 1, mcpu + 8)) | set(range(dcpu + 1, dcpu + 8))
    r_bad = 0
    r_crit = 0
    for ts in os.listdir(f"/proc/{pid}/task"):
        tid = int(ts)
        try:
            st = open(f"/proc/{pid}/task/{tid}/status").read()
            cs = re.search(r"Cpus_allowed_list:\s+(.+)", st).group(1).strip()
            if not cs.isdigit(): continue
            c = int(cs)
            if tid == pid or c == dcpu or c in pcpus:
                r_crit += 1
                stat = open(f"/proc/{pid}/task/{tid}/stat").read()
                ni = int(stat[stat.rfind(")") + 2:].split()[16])
                if ni > want_nice: r_bad += 1
        except OSError:
            pass
    tot_crit += r_crit
    bad_nice += r_bad
    print(f"ROW=Rank {rank} PID={pid:<7} bind:{exp_node} spill={spill_p*4096/1024**3:6.2f} GiB | crit_tids={r_crit} nice>{want_nice}: {r_bad}")
print(f"WORKERS={len(workers)}")
print(f"SPILL_GIB={tot_spill/1024**3:.3f}")
print(f"BAD_NICE={bad_nice}")
print(f"TOT_CRIT={tot_crit}")
PY
    )
    grep '^ROW=' <<< "$c_audit" | sed 's/^ROW=/    /'
    wcnt=$(awk -F= '/^WORKERS=/{print $2}' <<< "$c_audit")
    spill_gib=$(awk -F= '/^SPILL_GIB=/{print $2}' <<< "$c_audit")
    bad_nice=$(awk -F= '/^BAD_NICE=/{print $2}' <<< "$c_audit")
    tot_crit=$(awk -F= '/^TOT_CRIT=/{print $2}' <<< "$c_audit")

    if (( wcnt == 8 )); then ok "All 8 TP worker processes active"; else fail "Expected 8 TP workers, found $wcnt"; fi
    if awk -v s="$spill_gib" 'BEGIN{exit !(s <= 0.1)}'; then
      ok "Zero cross-NUMA store spill (${spill_gib} GiB)"
    else
      fail "Cross-NUMA store spill detected: ${spill_gib} GiB (expected <= 0.1 GiB)"
    fi
    if (( bad_nice == 0 && tot_crit >= 120 )); then
      ok "All $tot_crit critical cpu_tier TIDs at nice <= ${EXPECT_NICE}"
    else
      fail "$bad_nice / $tot_crit critical cpu_tier TIDs running at nice > ${EXPECT_NICE} (use CPU_TIER_NICE=-15 or tune-cpu-numa-k31.sh --renice-live)"
    fi

    # HTTP /health check (strictly skipped under --no-http)
    if (( SKIP_HTTP == 1 )); then
      warn "HTTP /health check skipped (--no-http)"
    else
      code=$(curl -s -o /dev/null -w '%{http_code}' -m 5 "http://127.0.0.1:${PORT}/health" 2>/dev/null || echo "000")
      if [[ "$code" == "200" ]]; then
        ok "HTTP GET http://127.0.0.1:${PORT}/health == 200"
      else
        fail "HTTP GET http://127.0.0.1:${PORT}/health returned ${code} (expected 200)"
      fi
    fi
  fi
fi

echo ""
echo "========================================================================"
echo " SUMMARY: PASS=${PASS}  WARN=${WARN}  FAIL=${FAIL}"
echo "========================================================================"
(( FAIL == 0 ))
