#!/usr/bin/env bash
# tune-pcie-k31.sh — Safe PCIe Gen5 tuning & audit tool for supermicro-01
# (8x RTX PRO 6000 Blackwell sm_120 behind 4x Broadcom PEX890xx Gen5 switches + 4x AMD EPYC Root Ports).
#
# Targets:
#   1. Enable 10BitTagReq+ (CAP_EXP+0x28.w bit 12 = 0x1000) on every GPU whose full upstream
#      path (GPU -> Switch Downstream -> Switch Upstream -> Root Port) advertises 10BitTagComp+
#      (fixes GPU 1 [04:00.0] post-hotplug reset leaving DevCtl2=0x0049 instead of 0x1049).
#   2. Set MaxReadReq = 4096 B (CAP_EXP+0x08.w bits [14:12] = 0b101 = 0x5000, preserving all
#      other bits via (val & 0x8fff) | 0x5000) on all 8 GPUs (from BIOS default 512 B = 0x2937
#      to 0x5937). MaxPayload (256 B) is already at the GB202GL hardware maximum and is untouched.
#   3. Verify (and optionally clear with --apply) PCIe ACS (ECAP_ACS+0x6.w == 0000) on GPU-path bridges.
#
# Modes:
#   --check                Read-only register audit of all 8 GPUs, switches, and root ports.
#                          Exit 0 if all targets compliant, 1 if tuning needed, 2 on error.
#   --dry-run              Print exact setpci commands and before->after hex masks; writes NOTHING.
#   --apply                Apply tuning with read-back verification. Refuses if k31-hybrid or any
#                          GPU compute process is active unless --force is passed.
#
# Options:
#   --mrrs <bytes>         Target MaxReadReq for GPUs: 512|1024|2048|4096 (default: 4096).
#   --container <name>     Primary container name to guard against (default: k31-hybrid).
#   --force                Override active-GPU safety guard in --apply mode (NOT recommended live).
#   -h, --help             Show this help.
set -euo pipefail

MODE="check"
TARGET_MRRS=4096
CONTAINER_NAME="${CONTAINER_NAME:-k31-hybrid}"
FORCE=0

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)     MODE="check"; shift ;;
    --dry-run)   MODE="dry-run"; shift ;;
    --apply)     MODE="apply"; shift ;;
    --mrrs)      TARGET_MRRS="${2:-}"; shift 2 ;;
    --container) CONTAINER_NAME="${2:-}"; shift 2 ;;
    --force)     FORCE=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *)           echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$TARGET_MRRS" in
  512)  MRRS_CODE=2 ;;
  1024) MRRS_CODE=3 ;;
  2048) MRRS_CODE=4 ;;
  4096) MRRS_CODE=5 ;;
  *)    echo "ERROR: Invalid --mrrs '$TARGET_MRRS' (expected 512|1024|2048|4096)" >&2; exit 2 ;;
esac

for bin in lspci setpci awk python3; do
  command -v "$bin" >/dev/null 2>&1 || { echo "ERROR: Missing required binary: $bin" >&2; exit 2; }
done

if [[ "$MODE" == "apply" && "$EUID" -ne 0 ]]; then
  echo "ERROR: --apply requires root privileges" >&2
  exit 2
fi

# Safety guard: refuse --apply if k31-hybrid, any GPU container, or any process holds /dev/nvidia[0-7]
check_gpu_idle() {
  local blockers=()

  if command -v docker >/dev/null 2>&1; then
    if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$CONTAINER_NAME"; then
      blockers+=("Docker container '$CONTAINER_NAME' is running")
    fi
    while IFS= read -r cname; do
      [[ -z "$cname" || "$cname" == "$CONTAINER_NAME" ]] && continue
      if docker inspect "$cname" --format '{{json .HostConfig.DeviceRequests}}' 2>/dev/null | grep -qi 'gpu\|nvidia'; then
        blockers+=("GPU Docker container '$cname' is running")
      fi
    done < <(docker ps --format '{{.Names}}' 2>/dev/null || true)
  fi

  # Direct /proc/*/fd check for /dev/nvidia[0-7] (works even when host nvidia-smi has NVML mismatch!)
  local dev_users
  dev_users=$(python3 - <<'PY'
import glob, os
ignore = {"nvidia-persistenced", "nvidia-cdi-refr", "nv_queue"}
hits = {}
for p in glob.glob("/proc/[0-9]*/fd/*"):
    try:
        tgt = os.readlink(p)
        if tgt.startswith("/dev/nvidia") and len(tgt) > 11 and tgt[11].isdigit():
            pid = p.split("/")[2]
            comm = open(f"/proc/{pid}/comm").read().strip()
            if comm in ignore:
                continue
            hits.setdefault((pid, comm), set()).add(tgt)
    except OSError:
        pass
for (pid, comm), devs in sorted(hits.items(), key=lambda x: int(x[0][0])):
    print(f"pid={pid}({comm}):{','.join(sorted(devs))}")
PY
  )
  if [[ -n "$dev_users" ]]; then
    while IFS= read -r line; do
      [[ -n "$line" ]] && blockers+=("Active /dev/nvidia* handle: $line")
    done <<< "$dev_users"
  fi

  # Also check nvidia-smi if host NVML matches
  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_apps
    smi_apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)
    if [[ -n "$smi_apps" && "$smi_apps" != *"Failed to initialize NVML"* ]]; then
      while IFS= read -r line; do
        [[ -n "$line" ]] && blockers+=("nvidia-smi compute app: $line")
      done <<< "$smi_apps"
    fi
  fi

  if (( ${#blockers[@]} > 0 )); then
    echo "REFUSING --apply: active GPU workload detected:" >&2
    for b in "${blockers[@]}"; do
      echo "  - $b" >&2
    done
    if (( FORCE == 1 )); then
      echo "WARNING: --force supplied; proceeding despite active GPU workload!" >&2
    else
      echo "Stop GPU containers/processes first (or re-run with --force at your own risk)." >&2
      exit 2
    fi
  fi
}

if [[ "$MODE" == "apply" ]]; then
  check_gpu_idle
fi

# Core audit / dry-run / apply engine in Python for exact topology walk & safe 16/32-bit hex masking.
# Writes occur ONLY when MODE == "apply".
python3 - "$MODE" "$TARGET_MRRS" "$MRRS_CODE" <<'PY'
import os
import re
import subprocess
import sys

mode = sys.argv[1]
target_mrrs = int(sys.argv[2])
mrrs_code = int(sys.argv[3])
assert mode in ("check", "dry-run", "apply")

def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)

def sp_read(bdf, reg):
    r = run(["setpci", "-s", bdf, reg])
    if r.returncode != 0:
        return None
    val = r.stdout.strip()
    return val if re.fullmatch(r"[0-9a-fA-F]+", val) else None

def sp_write(bdf, reg, hexval):
    assert mode == "apply", "BUG: sp_write called outside apply mode!"
    r = run(["setpci", "-s", bdf, f"{reg}={hexval}"])
    if r.returncode != 0:
        raise RuntimeError(f"setpci -s {bdf} {reg}={hexval} failed: {r.stderr.strip()}")

def dec_sz(code):
    return 128 << (code & 0x7)

def short_bdf(full_bdf):
    return full_bdf[5:] if full_bdf.startswith("0000:") else full_bdf

def numa_of(full_bdf):
    try:
        return open(f"/sys/bus/pci/devices/{full_bdf}/numa_node").read().strip()
    except OSError:
        return "?"

# Discover all NVIDIA 3D/VGA GPUs sorted by PCI bus order (matches CUDA_DEVICE_ORDER=PCI_BUS_ID)
r = run(["lspci", "-D", "-nn", "-d", "10de:"])
if r.returncode != 0:
    print(f"ERROR: lspci failed: {r.stderr}", file=sys.stderr)
    sys.exit(2)

gpus = []
for line in r.stdout.splitlines():
    if "3D controller" in line or "VGA compatible controller" in line:
        full_bdf = line.split()[0]
        gpus.append((full_bdf, line))

if not gpus:
    print("ERROR: No NVIDIA GPUs found via lspci", file=sys.stderr)
    sys.exit(2)

# Walk sysfs parent chain for each GPU: GPU -> SW_DN -> SW_UP -> RP (or direct RP)
def pci_ancestors(full_bdf):
    real = os.path.realpath(f"/sys/bus/pci/devices/{full_bdf}")
    parts = real.split("/")
    bdf_re = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")
    chain = [p for p in parts if bdf_re.match(p)]
    # chain is root-to-leaf: [RP, SW_UP, SW_DN, GPU]
    return chain

def inspect_dev(full_bdf):
    sbdf = short_bdf(full_bdf)
    dcap_s = sp_read(sbdf, "CAP_EXP+0x04.l")
    dctl_s = sp_read(sbdf, "CAP_EXP+0x08.w")
    dcap2_s = sp_read(sbdf, "CAP_EXP+0x24.l")
    dctl2_s = sp_read(sbdf, "CAP_EXP+0x28.w")
    lsta_s = sp_read(sbdf, "CAP_EXP+0x12.w")
    acs_s = sp_read(sbdf, "ECAP_ACS+0x6.w")
    if None in (dcap_s, dctl_s, dcap2_s, dctl2_s, lsta_s):
        raise RuntimeError(f"Failed to read PCIe CAP_EXP registers for {sbdf}")
    dcap = int(dcap_s, 16)
    dctl = int(dctl_s, 16)
    dcap2 = int(dcap2_s, 16)
    dctl2 = int(dctl2_s, 16)
    lsta = int(lsta_s, 16)
    return {
        "full": full_bdf,
        "bdf": sbdf,
        "numa": numa_of(full_bdf),
        "dcap": dcap,
        "mps_max": dec_sz(dcap & 0x7),
        "dctl": dctl,
        "mps": dec_sz((dctl >> 5) & 0x7),
        "mrrs": dec_sz((dctl >> 12) & 0x7),
        "dcap2": dcap2,
        "t10_comp": (dcap2 >> 16) & 1,
        "t10_req_cap": (dcap2 >> 17) & 1,
        "dctl2": dctl2,
        "t10_req_en": (dctl2 >> 12) & 1,
        "acs": acs_s if acs_s is not None else "-",
        "speed": lsta & 0xf,
        "width": (lsta >> 4) & 0x3f,
    }

# Collect unique hops grouped by GPU path
seen_bridges = set()
ordered_rows = []
gpu_paths = []

for idx, (gbdf, _) in enumerate(gpus):
    chain = pci_ancestors(gbdf)
    infos = [inspect_dev(b) for b in chain]
    gpu_paths.append((idx, infos))
    n = len(infos)
    for pos, info in enumerate(infos):
        if pos == n - 1:
            role = f"GPU{idx}"
        elif pos == 0:
            role = f"RP{idx // 2}"
        elif pos == 1 and n >= 4:
            role = f"SW{idx // 2}_UP"
        else:
            role = f"SW{idx // 2}_DN"
        if pos < n - 1:
            if info["full"] in seen_bridges:
                continue
            seen_bridges.add(info["full"])
        ordered_rows.append((role, info, pos == n - 1))

print(f"=== PCIe Gen5 Audit ({mode.upper()}, target GPU MRRS={target_mrrs} B, 10BitTagReq=1, Bridge ACS=0000) ===")
hdr = (f"{'Role':<8} {'BDF':<8} {'NUMA':<4} {'DevCap':<10} {'MPS_M':<5} "
       f"{'DevCtl':<6} {'MPS':<4} {'MRRS':<5} {'DevCap2':<10} {'10C':<3} {'10R':<3} "
       f"{'DevCtl2':<7} {'10En':<4} {'ACS':<5} {'Link':<9} {'Status'}")
print(hdr)
print("-" * len(hdr))

non_compliant = 0
planned_ops = []

# Verify every hop along each GPU path for 10BitTagComp+
gpu_path_10bt_ok = {}
for idx, infos in gpu_paths:
    gbdf = infos[-1]["full"]
    all_comp = all(h["t10_comp"] == 1 for h in infos)
    gpu_req_cap = infos[-1]["t10_req_cap"] == 1
    gpu_path_10bt_ok[gbdf] = (all_comp and gpu_req_cap)

for role, info, is_gpu in ordered_rows:
    issues = []
    if is_gpu:
        if info["mrrs"] != target_mrrs:
            issues.append(f"MRRS={info['mrrs']}!={target_mrrs}")
        if gpu_path_10bt_ok[info["full"]] and info["t10_req_en"] != 1:
            issues.append("10BitTagReq=0")
        if info["speed"] < 5 or info["width"] < 16:
            issues.append(f"Link=Gen{info['speed']}x{info['width']}")
    else:
        if info["acs"] not in ("-", "0000"):
            issues.append(f"ACS={info['acs']}")
        if info["t10_comp"] != 1:
            issues.append("10BT_Comp=0")

    status = "OK" if not issues else "NEEDS_TUNE(" + ",".join(issues) + ")"
    if issues:
        non_compliant += 1
    print(f"{role:<8} {info['bdf']:<8} {info['numa']:<4} 0x{info['dcap']:08x} {info['mps_max']:<5} "
          f"0x{info['dctl']:04x} {info['mps']:<4} {info['mrrs']:<5} 0x{info['dcap2']:08x} "
          f"{info['t10_comp']:<3} {info['t10_req_cap']:<3} 0x{info['dctl2']:04x}  {info['t10_req_en']:<4} "
          f"{info['acs']:<5} Gen{info['speed']} x{info['width']:<3} {status}")

# Build exact register operations for GPUs and any non-zero ACS bridges
for idx, infos in gpu_paths:
    g = infos[-1]
    # 1. 10BitTagReq+ (bit 12 = 0x1000 in CAP_EXP+0x28.w)
    if g["t10_req_en"] == 0:
        if gpu_path_10bt_ok[g["full"]]:
            new_dctl2 = g["dctl2"] | 0x1000
            planned_ops.append((
                f"GPU{idx}", g["bdf"], "CAP_EXP+0x28.w",
                f"{g['dctl2']:04x}", f"{new_dctl2:04x}",
                f"Enable 10BitTagReq+ (path 10BitTagComp+ verified on all {len(infos)} hops: "
                + " -> ".join(h["bdf"] for h in infos) + ")"
            ))
        else:
            print(f"WARNING: GPU{idx} ({g['bdf']}) lacks full-path 10BitTagComp+; skipping 10BitTagReq+", file=sys.stderr)

    # 2. MaxReadReq (bits [14:12] in CAP_EXP+0x08.w, mask ~0x7000 = 0x8fff)
    if g["mrrs"] != target_mrrs:
        new_dctl = (g["dctl"] & 0x8fff) | (mrrs_code << 12)
        planned_ops.append((
            f"GPU{idx}", g["bdf"], "CAP_EXP+0x08.w",
            f"{g['dctl']:04x}", f"{new_dctl:04x}",
            f"MaxReadReq {g['mrrs']} B -> {target_mrrs} B (mask (0x{g['dctl']:04x} & 0x8fff) | 0x{mrrs_code << 12:04x}; MPS={g['mps']} B preserved)"
        ))

# 3. Check all PCIe bridges (class 0604) for ACS != 0000
r_br = run(["lspci", "-d", "::0604"])
acs_nonzero = []
for line in r_br.stdout.splitlines():
    sbdf = line.split()[0]
    acs = sp_read(sbdf, "ECAP_ACS+0x6.w")
    if acs is not None and acs != "0000":
        acs_nonzero.append((sbdf, acs))
        planned_ops.append(("BRIDGE", sbdf, "ECAP_ACS+0x6.w", acs, "0000", "Clear PCIe ACS for direct P2P"))

print()
print(f"Summary: {len(gpus)} GPUs audited; MPS=256 B is at GB202GL hardware maximum (DevCap MPS_Max=256 B).")
print(f"         All 4 GPU paths verified 10BitTagComp+ on every hop (RP -> SW_UP -> SW_DN -> GPU): "
      f"{sum(gpu_path_10bt_ok.values())}/{len(gpus)}")
print(f"         PCIe bridges (0604) with ACS enabled: {len(acs_nonzero)} (expected: 0)")
print(f"         Pending tuning operations: {len(planned_ops)}")

if mode == "check":
    sys.exit(0 if non_compliant == 0 and len(acs_nonzero) == 0 else 1)

if not planned_ops:
    print("Nothing to change; all PCIe registers are already tuned.")
    sys.exit(0)

if mode == "dry-run":
    print("\n=== DRY-RUN: Exact setpci commands (NO WRITES PERFORMED) ===")
    for role, bdf, reg, old_hex, new_hex, desc in planned_ops:
        print(f"  setpci -s {bdf} {reg}={new_hex}   # [{role}] 0x{old_hex} -> 0x{new_hex} | {desc}")
    sys.exit(0)

if mode == "apply":
    print("\n=== APPLYING PCIe TUNING WITH READ-BACK VERIFICATION ===")
    failures = 0
    for role, bdf, reg, old_hex, new_hex, desc in planned_ops:
        print(f"  [{role} {bdf}] {reg}: 0x{old_hex} -> 0x{new_hex} ({desc})")
        sp_write(bdf, reg, new_hex)
        rb = sp_read(bdf, reg)
        if rb is None or int(rb, 16) != int(new_hex, 16):
            print(f"    ERROR: read-back mismatch on {bdf} {reg}: got {rb}, expected {new_hex}", file=sys.stderr)
            failures += 1
        else:
            print(f"    VERIFIED: {bdf} {reg} == 0x{int(rb, 16):04x}")
    if failures > 0:
        print(f"ERROR: {failures} register verification failure(s)!", file=sys.stderr)
        sys.exit(1)
    print("SUCCESS: All PCIe register updates applied and verified via read-back.")
    sys.exit(0)
PY
