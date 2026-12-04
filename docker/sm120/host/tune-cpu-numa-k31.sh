#!/usr/bin/env bash
# tune-cpu-numa-k31.sh — CPU isolation, kthread pinning, NUMA spill prevention & live renice helper
# for supermicro-01 (2x AMD EPYC 9354, 64C/128T, 16x 4-core CCDs, 1.5 TiB RAM, k31-hybrid TP8).
#
# Key Fixes Engineered for r9:
#   1. Move kcompactd/kswapd/khugepaged OFF the 8 busy-spinning CPU-tier dispatcher cores
#      (64,72,80,88,96,104,112,120) and OFF all 112 barrier-synced pool cores (1-7..57-63,
#      65-71..121-127) and Rank 0/4 main cores (0,32) onto the 96%-idle non-Rank-0/4 main
#      cores (NUMA 0: 8,16,24; NUMA 1: 40,48,56; khugepaged: 24,56).
#   2. Prevent the 48.0 GiB (51.5 GB) cross-NUMA store spill on Ranks 4-7 caused by
#      FOLL_LONGTERM CMA migration during cudaHostRegister when ~78.5 GiB of safetensors
#      page cache sits on Node 1 and vm.zone_reclaim_mode=0 refuses to evict local clean
#      file cache before falling back to remote Node 0 (distance 32 > RECLAIM_DISTANCE 30).
#      Pre-launch: drop_caches + compact_memory + vm.zone_reclaim_mode=1.
#   3. Optional zero-downtime --renice-live [container] helper to raise all 128 critical
#      k31-hybrid TIDs (8 main + 8 busy-spinning dispatchers + 112 pool workers) to nice -15
#      without touching background/gloo/ZMQ/EngineCore threads.
#
# Modes:
#   --check                     Read-only audit of NUMA, sysctls, THP, governors, kthreads, and
#                               live container NUMA spill / thread nice. (Exit 0=OK, 1=drift)
#   --dry-run                   Print exact host prep commands without modifying anything.
#   --apply                     Apply pre-launch host prep (kthread pinning, sysctls, governors,
#                               drop_caches, compact_memory). Refuses while k31-hybrid is running
#                               unless --force or --kthreads-only is passed.
#   --renice-live [container]   Raise cpu_tier critical TIDs in a running container to TARGET_NICE
#                               (default -15). Combine with --dry-run to inspect TIDs read-only!
#
# Options:
#   --kthreads-only             With --apply/--dry-run: only re-pin kthreads (safe while live).
#   --nice <val>                Target nice value for --renice-live (default: -15).
#   --no-main                   With --renice-live: renice only 8 dispatchers + 112 pool workers.
#   --container <name>          Container name (default: k31-hybrid).
#   --force                     Override running-container safety guard in --apply.
#   -h, --help                  Show this help.
set -euo pipefail

MODE="check"
DRY_RUN=0
KTHREADS_ONLY=0
FORCE=0
CONTAINER_NAME="${CONTAINER_NAME:-k31-hybrid}"
TARGET_NICE="${TARGET_NICE:--15}"
INCLUDE_MAIN=1

# Dispatcher-safe & pool-safe kthread CPUs (all ~96% idle main cores, skipping Rank 0 CPU 0 & Rank 4 CPU 32)
NODE0_KTHREAD_CPUS="${NODE0_KTHREAD_CPUS:-8,16,24}"
NODE1_KTHREAD_CPUS="${NODE1_KTHREAD_CPUS:-40,48,56}"
KHUGE_CPUS="${KHUGE_CPUS:-24,56}"
ZONE_RECLAIM_MODE="${ZONE_RECLAIM_MODE:-1}"

usage() {
  sed -n '2,35p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)         MODE="check"; shift ;;
    --dry-run)       DRY_RUN=1; [[ "$MODE" == "check" ]] && MODE="dry-run"; shift ;;
    --apply)         MODE="apply"; shift ;;
    --renice-live)
      MODE="renice-live"
      shift
      if [[ $# -gt 0 && "$1" != --* ]]; then
        CONTAINER_NAME="$1"
        shift
      fi
      ;;
    --kthreads-only) KTHREADS_ONLY=1; shift ;;
    --nice)          TARGET_NICE="${2:-}"; shift 2 ;;
    --no-main)       INCLUDE_MAIN=0; shift ;;
    --container)     CONTAINER_NAME="${2:-}"; shift 2 ;;
    --force)         FORCE=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for bin in python3 sysctl taskset pgrep awk; do
  command -v "$bin" >/dev/null 2>&1 || { echo "ERROR: Missing required binary: $bin" >&2; exit 2; }
done

# Validate target kthread CPUs never touch dispatcher or pool cores
validate_kthread_masks() {
  python3 - "$NODE0_KTHREAD_CPUS" "$NODE1_KTHREAD_CPUS" "$KHUGE_CPUS" <<'PY'
import sys

def parse_list(s):
    out = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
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

for label, spec in [("NODE0_KTHREAD_CPUS", sys.argv[1]), ("NODE1_KTHREAD_CPUS", sys.argv[2]), ("KHUGE_CPUS", sys.argv[3])]:
    cpus = parse_list(spec)
    if not cpus:
        print(f"ERROR: {label} is empty", file=sys.stderr)
        sys.exit(2)
    bad_d = sorted(cpus & dispatchers)
    bad_p = sorted(cpus & pool)
    if bad_d or bad_p:
        print(f"ERROR: {label}='{spec}' overlaps forbidden cores (dispatchers={bad_d}, pool={bad_p})", file=sys.stderr)
        sys.exit(2)
PY
}

validate_kthread_masks

container_running() {
  command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"
}

run_check() {
  python3 - "$NODE0_KTHREAD_CPUS" "$NODE1_KTHREAD_CPUS" "$KHUGE_CPUS" "$ZONE_RECLAIM_MODE" "$CONTAINER_NAME" <<'PY'
import glob, os, re, subprocess, sys

want_n0, want_n1, want_kh, want_zrm, cname = sys.argv[1:6]
want_zrm = int(want_zrm)
drift = 0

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

print("=== 1. NUMA NODE MEMORY & CMA BREAKDOWN ===")
for node in (0, 1):
    mi = {}
    with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
        for line in f:
            m = re.match(r"Node \d+ (\S+):\s+(\d+)\s+kB", line)
            if m:
                mi[m.group(1)] = int(m.group(2)) / 1048576.0  # GiB
    vs = {}
    with open(f"/sys/devices/system/node/node{node}/vmstat") as f:
        for line in f:
            k, v = line.split()
            vs[k] = int(v)
    cma_free_gib = vs.get("nr_free_cma", 0) * 4096 / (1024 ** 3)
    non_cma_free = max(0.0, mi.get("MemFree", 0.0) - cma_free_gib)
    print(f"  Node {node}: Total={mi.get('MemTotal',0):.1f} GiB | Free={mi.get('MemFree',0):.1f} GiB "
          f"(non-CMA={non_cma_free:.1f} GiB, CMA-free={cma_free_gib:.1f} GiB) | "
          f"Anon={mi.get('AnonPages',0):.1f} GiB | File={mi.get('FilePages',0):.1f} GiB "
          f"(Active(file)={mi.get('Active(file)',0):.1f} GiB)")

print("\n=== 2. SYSCTLS, THP & CPU GOVERNOR / C-STATES ===")
expected_sysctls = {
    "vm.compaction_proactiveness": ("0", "eq"),
    "kernel.numa_balancing": ("0", "eq"),
    "vm.swappiness": ("1", "eq"),
    "vm.zone_reclaim_mode": (str(want_zrm), "eq"),
    "vm.max_map_count": ("1048576", "ge"),
    "fs.aio-max-nr": ("1048576", "ge"),
}
for key, (want, cmp_op) in expected_sysctls.items():
    p = "/proc/sys/" + key.replace(".", "/")
    cur = open(p).read().strip() if os.path.exists(p) else "MISSING"
    ok = (cur == want) if cmp_op == "eq" else (cur.isdigit() and int(cur) >= int(want))
    tag = "OK" if ok else "DRIFT"
    if not ok:
        drift += 1
    print(f"  [{tag:<5}] {key:<28} = {cur:<10} (expected {cmp_op} {want})")

for name, path, want in [
    ("THP enabled", "/sys/kernel/mm/transparent_hugepage/enabled", "[madvise]"),
    ("THP defrag",  "/sys/kernel/mm/transparent_hugepage/defrag",  "[madvise]"),
]:
    cur = open(path).read().strip() if os.path.exists(path) else "MISSING"
    ok = want in cur
    if not ok: drift += 1
    print(f"  [{'OK' if ok else 'DRIFT':<5}] {name:<28} = {cur}")

govs = sorted({open(p).read().strip() for p in glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor")})
ok_gov = (govs == ["performance"])
if not ok_gov: drift += 1
print(f"  [{'OK' if ok_gov else 'DRIFT':<5}] {'CPU governors':<28} = {','.join(govs) or 'NONE'} (expected performance)")

c2_vals = sorted({open(p).read().strip() for p in glob.glob("/sys/devices/system/cpu/cpu*/cpuidle/state2/disable")})
ok_c2 = (c2_vals == ["1"])
if not ok_c2: drift += 1
print(f"  [{'OK' if ok_c2 else 'DRIFT':<5}] {'C2 idle state2/disable':<28} = {','.join(c2_vals) or 'NONE'} (expected 1)")

print("\n=== 3. KERNEL MM THREAD AFFINITY AUDIT ===")
targets = {
    "kcompactd0": parse_list(want_n0),
    "kswapd0":    parse_list(want_n0),
    "kcompactd1": parse_list(want_n1),
    "kswapd1":    parse_list(want_n1),
    "khugepaged": parse_list(want_kh),
}
for name, want_set in targets.items():
    r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
    pids = [p.strip() for p in r.stdout.splitlines() if p.strip().isdigit()]
    for pid in pids:
        st = open(f"/proc/{pid}/status").read()
        cur_s = re.search(r"Cpus_allowed_list:\s+(.+)", st).group(1).strip()
        cur_set = parse_list(cur_s)
        ov_disp = sorted(cur_set & dispatchers)
        ov_pool = sorted(cur_set & pool)
        ok = (cur_set == want_set) and not ov_disp and not ov_pool
        if not ok: drift += 1
        note = ""
        if ov_disp: note += f" OVERLAPS_DISPATCHERS={ov_disp}"
        if ov_pool: note += f" OVERLAPS_POOL={ov_pool}"
        want_str = ",".join(map(str, sorted(want_set)))
        print(f"  [{'OK' if ok else 'DRIFT':<5}] {name:<12} pid={pid:<6} cur={cur_s:<16} want={want_str:<12}{note}")

print(f"\n=== 4. LIVE CONTAINER AUDIT ({cname}) ===")
r_ps = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True)
if r_ps.returncode == 0 and cname in r_ps.stdout.splitlines():
    out = subprocess.check_output(["docker", "top", cname, "-eo", "pid,args"], text=True).splitlines()[1:]
    workers = []
    for line in out:
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and "VLLM::Worker_TP" in parts[1]:
            m = re.search(r"Worker_TP(\d+)", parts[1])
            if m:
                workers.append((int(m.group(1)), int(parts[0])))
    workers.sort()
    tot_spill_bytes = 0
    bad_nice = 0
    tot_crit = 0
    for rank, pid in workers:
        exp_node = 0 if rank < 4 else 1
        rem_node = 1 - exp_node
        spill_pages = 0
        local_pages = 0
        with open(f"/proc/{pid}/numa_maps") as f:
            for line in f:
                if f"bind:{exp_node}" in line:
                    ml = re.search(rf"N{exp_node}=(\d+)", line)
                    mr = re.search(rf"N{rem_node}=(\d+)", line)
                    lp = int(ml.group(1)) if ml else 0
                    rp = int(mr.group(1)) if mr else 0
                    if (lp + rp) * 4096 > 10 * (1024 ** 3):
                        local_pages += lp
                        spill_pages += rp
        spill_bytes = spill_pages * 4096
        tot_spill_bytes += spill_bytes
        main_cpu = rank * 8
        disp_cpu = 64 + rank * 8
        pool_cpus = set(range(main_cpu + 1, main_cpu + 8)) | set(range(disp_cpu + 1, disp_cpu + 8))
        rank_bad = 0
        rank_crit = 0
        for tid_s in os.listdir(f"/proc/{pid}/task"):
            tid = int(tid_s)
            try:
                st = open(f"/proc/{pid}/task/{tid}/status").read()
                cs = re.search(r"Cpus_allowed_list:\s+(.+)", st).group(1).strip()
                if not cs.isdigit(): continue
                c = int(cs)
                if tid == pid or c == disp_cpu or c in pool_cpus:
                    rank_crit += 1
                    stat = open(f"/proc/{pid}/task/{tid}/stat").read()
                    ni = int(stat[stat.rfind(")") + 2:].split()[16])
                    if ni > -15:
                        rank_bad += 1
            except OSError:
                pass
        tot_crit += rank_crit
        bad_nice += rank_bad
        sp_ok = spill_bytes < 100 * 1024 * 1024
        ni_ok = rank_bad == 0
        if not sp_ok or not ni_ok: drift += 1
        print(f"  Rank {rank} (PID {pid:<7} bind:{exp_node}): spill_to_N{rem_node}={spill_bytes/1024**3:6.2f} GiB "
              f"({spill_bytes/1e9:5.2f} GB, {spill_pages/512:6.1f}x2M) | crit_tids={rank_crit} (nice>-15: {rank_bad})")
    print(f"  TOTAL cross-NUMA store spill: {tot_spill_bytes/1024**3:.3f} GiB ({tot_spill_bytes/1e9:.3f} GB)")
    print(f"  TOTAL critical TIDs with nice > -15: {bad_nice} / {tot_crit}")
else:
    print(f"  Container '{cname}' not running (pre-launch host mode).")

# Check for unpinned host CPU hogs on pool cores
ps_out = subprocess.check_output(["ps", "-eo", "pid,ni,psr,pcpu,comm", "--no-headers"], text=True)
hogs = []
for line in ps_out.splitlines():
    parts = line.split(None, 4)
    if len(parts) < 5: continue
    pid, ni, psr, pcpu, comm = parts
    if comm.startswith("VLLM::") or comm in ("ps", "python3") and int(pid) == os.getpid(): continue
    if comm == "ps": continue
    try:
        if float(pcpu) >= 10.0 and int(ni) <= 0 and int(psr) in pool:
            hogs.append((pid, ni, psr, pcpu, comm))
    except ValueError:
        pass
if hogs:
    drift += 1
    print("\n=== 5. WARNING: HOST CPU HOGS ON POOL CORES ===")
    for h in hogs:
        print(f"  PID={h[0]} ni={h[1]} psr={h[2]} cpu={h[3]}% comm={h[4]}")

print(f"\nAudit result: {'COMPLIANT' if drift == 0 else f'{drift} item(s) need tuning'}")
sys.exit(0 if drift == 0 else 1)
PY
}

run_renice_live() {
  if ! container_running; then
    echo "ERROR: Container '$CONTAINER_NAME' is not running." >&2
    exit 2
  fi
  if [[ "$DRY_RUN" == "0" && "$EUID" -ne 0 ]]; then
    echo "ERROR: --renice-live without --dry-run requires root privileges" >&2
    exit 2
  fi

  python3 - "$CONTAINER_NAME" "$TARGET_NICE" "$INCLUDE_MAIN" "$DRY_RUN" <<'PY'
import os, re, subprocess, sys

cname = sys.argv[1]
target_nice = int(sys.argv[2])
include_main = int(sys.argv[3]) == 1
dry_run = int(sys.argv[4]) == 1

if not (-20 <= target_nice <= 19):
    print(f"ERROR: Invalid nice value {target_nice} (must be -20..19)", file=sys.stderr)
    sys.exit(2)

out = subprocess.check_output(["docker", "top", cname, "-eo", "pid,args"], text=True).splitlines()[1:]
workers = []
for line in out:
    parts = line.strip().split(None, 1)
    if len(parts) == 2 and "VLLM::Worker_TP" in parts[1]:
        m = re.search(r"Worker_TP(\d+)", parts[1])
        if m:
            workers.append((int(m.group(1)), int(parts[0])))
workers.sort()

if not workers:
    print(f"ERROR: No VLLM::Worker_TP* processes found in container '{cname}'", file=sys.stderr)
    sys.exit(2)

all_tids = []
print(f"=== {'DRY-RUN ' if dry_run else ''}RENICE-LIVE ({cname}, target nice={target_nice}, include_main={include_main}) ===")
for rank, pid in workers:
    main_cpu = rank * 8
    disp_cpu = 64 + rank * 8
    pool_cpus = set(range(main_cpu + 1, main_cpu + 8)) | set(range(disp_cpu + 1, disp_cpu + 8))
    m_tids, d_tids, p_tids = [], [], []
    for tid_s in sorted(os.listdir(f"/proc/{pid}/task"), key=int):
        tid = int(tid_s)
        try:
            st = open(f"/proc/{pid}/task/{tid}/status").read()
            cs = re.search(r"Cpus_allowed_list:\s+(.+)", st).group(1).strip()
            if not cs.isdigit(): continue
            c = int(cs)
            if tid == pid:
                if include_main: m_tids.append(tid)
            elif c == disp_cpu:
                d_tids.append(tid)
            elif c in pool_cpus:
                p_tids.append(tid)
        except OSError:
            pass
    rank_tids = m_tids + d_tids + p_tids
    all_tids.extend(rank_tids)
    print(f"  Rank {rank} (PID {pid}): main={m_tids} disp(CPU {disp_cpu})={d_tids} pool={len(p_tids)} TIDs -> {len(rank_tids)} target TIDs")

print(f"Total critical TIDs selected: {len(all_tids)} (non-critical gloo/nccl/ZMQ/EngineCore threads left untouched)")

if dry_run:
    tid_str = " ".join(map(str, all_tids))
    print("\nExact command (NOT executed in --dry-run):")
    print(f"  renice -n {target_nice} -p {tid_str}")
    sys.exit(0)

# Apply via renice -n <nice> -p <tids>
cmd = ["renice", "-n", str(target_nice), "-p"] + [str(t) for t in all_tids]
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    print(f"ERROR: renice failed: {r.stderr.strip()}", file=sys.stderr)
    sys.exit(1)

# Verify read-back on every TID
mismatches = 0
for tid in all_tids:
    try:
        # Find stat via /proc/<tid>/stat (works for every thread TID on Linux)
        stat = open(f"/proc/{tid}/stat").read()
        ni = int(stat[stat.rfind(")") + 2:].split()[16])
        if ni != target_nice:
            print(f"ERROR: TID {tid} read-back nice={ni}, expected {target_nice}", file=sys.stderr)
            mismatches += 1
    except OSError as e:
        print(f"WARNING: Could not verify TID {tid}: {e}", file=sys.stderr)
        mismatches += 1

if mismatches:
    print(f"ERROR: {mismatches} TID(s) failed nice verification!", file=sys.stderr)
    sys.exit(1)

print(f"SUCCESS: Verified nice={target_nice} on all {len(all_tids)} critical TIDs.")
PY
}

run_apply_or_dry() {
  local is_apply="$1"  # 1 = apply, 0 = dry-run

  if [[ "$is_apply" == "1" ]]; then
    if [[ "$EUID" -ne 0 ]]; then
      echo "ERROR: --apply requires root privileges" >&2
      exit 2
    fi
    if [[ "$KTHREADS_ONLY" == "0" ]] && container_running; then
      if [[ "$FORCE" == "1" ]]; then
        echo "WARNING: Container '$CONTAINER_NAME' is running, proceeding due to --force!" >&2
      else
        echo "REFUSING --apply: Container '$CONTAINER_NAME' is running (drop_caches/compact_memory must run pre-launch)." >&2
        echo "Stop '$CONTAINER_NAME' first, or pass --kthreads-only (safe live) or --force." >&2
        exit 2
      fi
    fi
  fi

  echo "=== CPU / NUMA PREP ($( [[ "$is_apply" == "1" ]] && echo "APPLY" || echo "DRY-RUN (NO WRITES)" )) ==="

  # Step 1: Kthread pinning off dispatcher (64,72..120) and pool cores
  echo "[1] Kernel MM thread affinity (off dispatchers 64,72..120, off pool cores, off Rank 0/4):"
  local k_pairs=(
    "kcompactd0:${NODE0_KTHREAD_CPUS}"
    "kswapd0:${NODE0_KTHREAD_CPUS}"
    "kcompactd1:${NODE1_KTHREAD_CPUS}"
    "kswapd1:${NODE1_KTHREAD_CPUS}"
    "khugepaged:${KHUGE_CPUS}"
  )
  for pair in "${k_pairs[@]}"; do
    local kname="${pair%%:*}"
    local kcpus="${pair#*:}"
    local pids
    pids=$(pgrep -x "$kname" 2>/dev/null || true)
    for pid in $pids; do
      local cur
      cur=$(taskset -cp "$pid" 2>/dev/null | awk -F': ' '{print $2}')
      if [[ "$is_apply" == "1" ]]; then
        taskset -a -cp "$kcpus" "$pid" >/dev/null
        local rb
        rb=$(taskset -cp "$pid" | awk -F': ' '{print $2}')
        echo "  APPLIED:  $kname[$pid] $cur -> $rb"
      else
        echo "  taskset -a -cp $kcpus $pid   # $kname (current: $cur)"
      fi
    done
  done

  if [[ "$KTHREADS_ONLY" == "1" ]]; then
    echo "Done (--kthreads-only)."
    exit 0
  fi

  # Step 2: Sysctls (NUMA balancing off, compaction proactiveness off, zone_reclaim_mode=1)
  echo "[2] Kernel VM/NUMA sysctls:"
  local sysctl_pairs=(
    "vm.compaction_proactiveness=0"
    "kernel.numa_balancing=0"
    "vm.swappiness=1"
    "vm.zone_reclaim_mode=${ZONE_RECLAIM_MODE}"
    "vm.max_map_count=1048576"
    "fs.aio-max-nr=1048576"
  )
  for kv in "${sysctl_pairs[@]}"; do
    local k="${kv%%=*}"
    local v="${kv#*=}"
    local cur
    cur=$(sysctl -n "$k" 2>/dev/null || echo "?")
    if [[ "$is_apply" == "1" ]]; then
      sysctl -w "$kv" >/dev/null
      echo "  APPLIED:  $k: $cur -> $(sysctl -n "$k")"
    else
      echo "  sysctl -w $kv   # current: $cur"
    fi
  done

  # Step 3: THP + CPU governor + C2 idle
  echo "[3] THP (madvise), CPU governor (performance), C2 idle disable:"
  if [[ "$is_apply" == "1" ]]; then
    [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]] && echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
    [[ -w /sys/kernel/mm/transparent_hugepage/defrag  ]] && echo madvise > /sys/kernel/mm/transparent_hugepage/defrag
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      [[ -w "$g" ]] && echo performance > "$g"
    done
    for c in /sys/devices/system/cpu/cpu*/cpuidle/state2/disable; do
      [[ -w "$c" ]] && echo 1 > "$c"
    done
    echo "  APPLIED:  THP=madvise, governors=performance, C2 state2/disable=1"
  else
    echo "  echo madvise > /sys/kernel/mm/transparent_hugepage/enabled"
    echo "  echo madvise > /sys/kernel/mm/transparent_hugepage/defrag"
    echo "  for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > \"\$g\"; done"
    echo "  for c in /sys/devices/system/cpu/cpu*/cpuidle/state2/disable; do echo 1 > \"\$c\"; done"
  fi

  # Step 4: Pre-launch page cache drop + NUMA Node 0 & Node 1 memory compaction
  echo "[4] Pre-launch page cache drop & NUMA 0/1 compaction:"
  if [[ "$is_apply" == "1" ]]; then
    sync
    echo 3 > /proc/sys/vm/drop_caches
    echo 1 > /proc/sys/vm/compact_memory
    echo "  APPLIED:  sync + drop_caches=3 + compact_memory=1"
    echo "  Post-prep NUMA free memory:"
    numactl --hardware | grep -E 'node [01] (size|free):' | sed 's/^/    /'
  else
    echo "  sync"
    echo "  echo 3 > /proc/sys/vm/drop_caches"
    echo "  echo 1 > /proc/sys/vm/compact_memory"
  fi
}

case "$MODE" in
  check)       run_check ;;
  dry-run)     run_apply_or_dry 0 ;;
  apply)       run_apply_or_dry 1 ;;
  renice-live) run_renice_live ;;
esac
