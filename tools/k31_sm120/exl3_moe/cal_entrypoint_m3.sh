#!/usr/bin/env bash
# Ephemeral calibration container entrypoint for Plan M3d / M3a per-layer MoE latent activation
# + full-rank H_in collection (`vllm-moet-sm120:k31-hybrid-r11`).
#
# Injects `cal_hook_moe_acts_m3.install()` into Kimi-K3's model.py inside the temporary
# calibration container ONLY (never modifies host files, /opt/vLLM-Moet, or Docker images).
set -euo pipefail

python3 -B - <<'PY'
from pathlib import Path
import sys

p = Path("/usr/local/lib/python3.14/dist-packages/vllm/models/kimi_k3/nvidia/model.py")
assert p.is_file(), f"Missing Kimi-K3 model.py at {p}"
src = p.read_text(encoding="utf-8")
snippet = (
    "\n# [k31-m3-moe-acts]\n"
    "import sys as _m3sys\n"
    "if '/m3_cal_tools' not in _m3sys.path: _m3sys.path.insert(0, '/m3_cal_tools')\n"
    "import cal_hook_moe_acts_m3 as _m3hook\n"
    "_m3hook.install()\n"
)
if "[k31-m3-moe-acts]" not in src:
    p.write_text(src + snippet, encoding="utf-8")

# Sanity-verify hook module imports cleanly before launching vllm serve
if "/m3_cal_tools" not in sys.path:
    sys.path.insert(0, "/m3_cal_tools")
import cal_hook_moe_acts_m3  # noqa: F401
print("[cal-m3-acts] injected cal_hook_moe_acts_m3 into kimi_k3/nvidia/model.py", flush=True)
PY

exec vllm serve "$@"
