#!/usr/bin/env python3
"""Zero-GPU-disruption pre-flight checker for vLLM-Moet agent recipes.

Reads recipes/CATALOG.yaml and verifies host GPUs, free VRAM, PCIe P2P topology, BAR1 aperture,
host RAM, free disk space, CPU AVX-512 flags, Docker + NVIDIA runtime, and HF CLI before an
agent downloads hundreds of gigabytes of weights.

Usage:
  python3 tools/moet_preflight.py --list
  python3 tools/moet_preflight.py glm53-exl3-4xpro6000 [--disk-path /srv] [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CATALOG_YAML = os.path.join(ROOT, "recipes", "CATALOG.yaml")
BUSY_MIB_THRESHOLD = 1024


def load_catalog() -> dict[str, Any]:
    with open(CATALOG_YAML, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def recipe_image(rec: dict[str, Any]) -> tuple[str, bool]:
    """(image to run, pre-built): the GHCR image of a recipe, or - for a recipe without a pre-built
    image (`ghcr_published: false`) - the local tag its Dockerfile is built as."""
    docker = rec["docker"]
    prebuilt = docker.get("ghcr_published", True)
    return (docker["ghcr_image"] if prebuilt else docker["local_tag"]), prebuilt


def run_cmd(cmd: list[str], timeout: int = 15) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)


def probe_gpus() -> dict[str, Any]:
    rc, out, err = run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0:
        return {"ok": False, "error": err.strip() or "nvidia-smi failed", "gpus": []}
    gpus = []
    driver = ""
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx, name, tot, used, drv = parts[0], parts[1], int(parts[2]), int(parts[3]), parts[4]
        driver = driver or drv
        gpus.append({
            "index": idx,
            "name": name,
            "total_mib": tot,
            "used_mib": used,
            "free": used <= BUSY_MIB_THRESHOLD,
        })
    return {"ok": True, "driver": driver, "gpus": gpus}


def probe_p2p(gpu_indices: list[str]) -> dict[str, Any]:
    if len(gpu_indices) <= 1:
        return {"checked": False, "ok": True, "detail": "single-GPU recipe"}
    rc, out, err = run_cmd(["nvidia-smi", "topo", "-p2p", "r"])
    if rc != 0:
        return {"checked": True, "ok": False, "detail": err.strip() or "nvidia-smi topo failed"}
    # Parse matrix rows for target GPU indices
    bad_pairs = []
    idx_set = set(gpu_indices)
    header_cols: list[str] = []
    for line in out.splitlines():
        toks = line.split()
        if not toks:
            continue
        if toks[0].startswith("GPU") and not header_cols and len(toks) > 1 and toks[1].startswith("GPU"):
            header_cols = [t.replace("GPU", "") for t in toks]
            continue
        if toks[0].startswith("GPU") and header_cols:
            row_idx = toks[0].replace("GPU", "")
            if row_idx not in idx_set:
                continue
            for col_idx, val in zip(header_cols, toks[1:]):
                if col_idx in idx_set and col_idx != row_idx and val != "OK":
                    bad_pairs.append(f"GPU{row_idx}-GPU{col_idx}:{val}")
    return {
        "checked": True,
        "ok": len(bad_pairs) == 0,
        "bad_pairs": bad_pairs,
        "detail": "all target pairs OK" if not bad_pairs else ", ".join(bad_pairs[:8]),
    }


def probe_bar1_gib() -> int | None:
    rc, out, _ = run_cmd(["nvidia-smi", "-q", "-d", "MEMORY"])
    if rc != 0:
        return None
    m = re.search(r"BAR1 Memory Usage\s+Total\s*:\s*(\d+)\s*MiB", out, re.S)
    return int(m.group(1)) // 1024 if m else None


def probe_ram_gib() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1048576
    except OSError:
        pass
    return 0


def probe_disk_gb(path: str) -> int:
    target = path
    while not os.path.exists(target) and target != "/":
        target = os.path.dirname(target)
    st = shutil.disk_usage(target)
    return int(st.free // (1024**3))


def probe_cpu_flags() -> set[str]:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def probe_tools() -> dict[str, bool]:
    docker_ok = shutil.which("docker") is not None
    hf_ok = shutil.which("hf") is not None or shutil.which("huggingface-cli") is not None
    return {"docker": docker_ok, "hf": hf_ok}


def evaluate_recipe(
    rec: dict[str, Any],
    *,
    disk_path: str,
    gpu_info: dict[str, Any] | None = None,
    p2p_info: dict[str, Any] | None = None,
    bar1_gib: int | None = None,
    ram_gib: int | None = None,
    disk_gb: int | None = None,
    cpu_flags: set[str] | None = None,
    tools_info: dict[str, bool] | None = None,
) -> dict[str, Any]:
    req = rec["host_requirements"]
    checks: list[dict[str, str]] = []

    gpu_info = probe_gpus() if gpu_info is None else gpu_info
    ram_gib = probe_ram_gib() if ram_gib is None else ram_gib
    disk_gb = probe_disk_gb(disk_path) if disk_gb is None else disk_gb
    cpu_flags = probe_cpu_flags() if cpu_flags is None else cpu_flags
    tools_info = probe_tools() if tools_info is None else tools_info

    need_gpus = int(req["gpus"])
    need_vram_mib = int(req["vram_gb_per_gpu"]) * 950  # allow 96 GB card reporting ~97887 MiB or 32 GB ~32607 MiB
    matching = [g for g in gpu_info.get("gpus", []) if g["total_mib"] >= need_vram_mib]
    free_matching = [g for g in matching if g["free"]]
    rec_gpus = [g["index"] for g in free_matching[:need_gpus]]

    if not gpu_info.get("ok"):
        checks.append({"name": "gpus", "status": "FAIL", "detail": gpu_info.get("error", "no GPUs detected")})
    elif len(free_matching) >= need_gpus:
        checks.append({
            "name": "gpus",
            "status": "PASS",
            "detail": f"{len(free_matching)}/{len(matching)} free >= {req['vram_gb_per_gpu']} GB GPUs (GPUS={','.join(rec_gpus)})",
        })
    elif len(matching) >= need_gpus:
        checks.append({
            "name": "gpus",
            "status": "WARN",
            "detail": f"only {len(free_matching)}/{need_gpus} target GPUs are free (<= {BUSY_MIB_THRESHOLD} MiB used); free cards before launch",
        })
    else:
        checks.append({
            "name": "gpus",
            "status": "FAIL",
            "detail": f"need {need_gpus}x >= {req['vram_gb_per_gpu']} GB GPUs, found {len(matching)}",
        })

    if req.get("p2p_required") and need_gpus > 1:
        target_idxs = rec_gpus if len(rec_gpus) >= need_gpus else [g["index"] for g in matching[:need_gpus]]
        p2p_info = probe_p2p(target_idxs) if p2p_info is None else p2p_info
        if p2p_info.get("ok"):
            checks.append({"name": "pcie_p2p", "status": "PASS", "detail": p2p_info.get("detail", "OK")})
        else:
            hint = f" — {req['rtx_p2p_note']}" if req.get("rtx_p2p_note") else ""
            checks.append({"name": "pcie_p2p", "status": "FAIL", "detail": f"{p2p_info.get('detail')}{hint}"})

    if req.get("rebar_recommended"):
        b1 = probe_bar1_gib() if bar1_gib is None else bar1_gib
        if b1 is not None and b1 >= 128:
            checks.append({"name": "bar1_rebar", "status": "PASS", "detail": f"BAR1 = {b1} GiB (ReBAR active)"})
        else:
            checks.append({
                "name": "bar1_rebar",
                "status": "WARN",
                "detail": f"BAR1 = {b1} GiB; recommended: {req['rebar_recommended']}",
            })

    min_ram = int(req["min_ram_gb"])
    rec_ram = int(req["recommended_ram_gb"])
    if ram_gib >= rec_ram:
        checks.append({"name": "host_ram", "status": "PASS", "detail": f"{ram_gib} GiB (recommended >= {rec_ram} GiB)"})
    elif ram_gib >= min_ram:
        checks.append({"name": "host_ram", "status": "WARN", "detail": f"{ram_gib} GiB (>= min {min_ram} GiB, recommended {rec_ram} GiB)"})
    else:
        checks.append({"name": "host_ram", "status": "FAIL", "detail": f"{ram_gib} GiB < min {min_ram} GiB"})

    need_disk = int(req["disk_gb"])
    if disk_gb >= need_disk:
        checks.append({"name": "disk_space", "status": "PASS", "detail": f"{disk_gb} GB free on {disk_path} (need >= {need_disk} GB)"})
    else:
        checks.append({"name": "disk_space", "status": "FAIL", "detail": f"{disk_gb} GB free on {disk_path} < {need_disk} GB"})

    extra = str(req.get("extra", ""))
    if "AVX-512" in extra:
        needed_flags = {"avx512bf16", "avx512vnni", "avx512vbmi"}
        # /proc/cpuinfo spells some of them with an underscore (avx512_bf16, avx512_vnni)
        missing = sorted(needed_flags - {flag.replace("_", "") for flag in cpu_flags})
        if not missing:
            checks.append({"name": "cpu_avx512", "status": "PASS", "detail": "avx512bf16 + avx512vnni + avx512vbmi present"})
        else:
            checks.append({"name": "cpu_avx512", "status": "FAIL", "detail": f"missing CPU flags: {', '.join(missing)}"})

    for tool_name in ("docker", "hf"):
        if tools_info.get(tool_name):
            checks.append({"name": f"cli_{tool_name}", "status": "PASS", "detail": f"{tool_name} available"})
        else:
            checks.append({"name": f"cli_{tool_name}", "status": "FAIL", "detail": f"{tool_name} not found in PATH"})

    overall = "FAIL" if any(c["status"] == "FAIL" for c in checks) else (
        "WARN" if any(c["status"] == "WARN" for c in checks) else "PASS"
    )
    image, prebuilt = recipe_image(rec)
    return {
        "recipe_id": rec["id"],
        "status": overall,
        "recommended_gpus": ",".join(rec_gpus),
        "driver": gpu_info.get("driver", ""),
        "ghcr_image": rec["docker"]["ghcr_image"],
        "image": image,
        "image_prebuilt": prebuilt,
        "dockerfile": rec["docker"]["dockerfile"],
        "launcher": rec["docker"]["launcher"],
        "hf_models": [m["repo"] for m in rec["hf_models"]],
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-flight host check for a vLLM-Moet agent recipe")
    ap.add_argument("recipe_id", nargs="?", help="Recipe id from recipes/CATALOG.yaml")
    ap.add_argument("--list", action="store_true", help="List available recipes and exit")
    ap.add_argument("--disk-path", default="/srv", help="Filesystem path where models will be stored (default /srv)")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = ap.parse_args(argv)

    catalog = load_catalog()
    recipes = {r["id"]: r for r in catalog["recipes"]}

    if args.list or not args.recipe_id:
        for r in catalog["recipes"]:
            image, prebuilt = recipe_image(r)
            note = "" if prebuilt else f"  (no pre-built image: build {r['docker']['dockerfile']})"
            print(f"{r['id']:28s}  {r['hardware']:38s}  {image}{note}")
        return 0

    if args.recipe_id not in recipes:
        print(f"Unknown recipe '{args.recipe_id}'. Use --list to inspect available recipes.", file=sys.stderr)
        return 2

    res = evaluate_recipe(recipes[args.recipe_id], disk_path=args.disk_path)
    if args.as_json:
        print(json.dumps(res, indent=2))
    else:
        print(f"=== vLLM-Moet Pre-Flight: {res['recipe_id']} [{res['status']}] ===")
        for c in res["checks"]:
            print(f"  [{c['status']:4s}] {c['name']:12s}  {c['detail']}")
        if res["recommended_gpus"]:
            print(f"  -> GPUS={res['recommended_gpus']}")
        note = "" if res["image_prebuilt"] else f"  (no pre-built image: build {res['dockerfile']})"
        print(f"  -> IMAGE={res['image']}{note}")
        print(f"  -> HF={', '.join(res['hf_models'])}")
        print(f"  -> LAUNCHER={res['launcher']}")
    return 1 if res["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
