#!/usr/bin/env bash
# supermicro-01 (2x AMD EPYC 9354, 64 physical cores 0-63, SMT siblings 64-127, 16x 4-core CCDs):
# Pin kernel memory-management threads (kcompactd, kswapd, khugepaged) to low-utilization main
# cores (8,16,24 on NUMA 0; 40,48,56 on NUMA 1; 24,56 for khugepaged) — completely off the 8
# busy-spinning CPU-tier dispatcher cores (64,72..120), off all 112 pool cores, and off Rank 0/4.
set -euo pipefail
NODE0_CPUS="${NODE0_CPUS:-8,16,24}"
NODE1_CPUS="${NODE1_CPUS:-40,48,56}"
KHUGE_CPUS="${KHUGE_CPUS:-24,56}"

pin_proc() {
  local name="$1" cpus="$2"
  for pid in $(pgrep -x "$name" 2>/dev/null || true); do
    taskset -a -cp "$cpus" "$pid" >/dev/null 2>&1 && echo "$name[$pid] -> $cpus"
  done
}

pin_proc kcompactd0 "$NODE0_CPUS"
pin_proc kswapd0    "$NODE0_CPUS"
pin_proc kcompactd1 "$NODE1_CPUS"
pin_proc kswapd1    "$NODE1_CPUS"
pin_proc khugepaged "$KHUGE_CPUS"
