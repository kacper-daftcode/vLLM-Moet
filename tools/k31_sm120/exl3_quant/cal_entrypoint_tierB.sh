#!/usr/bin/env bash
# Ephemeral container entrypoint for Tier A/B incremental BF16 Hessian collection.
# Injects hessian_hook_tierB into linear.py inside the temporary calibration container only
# (never modifies the host filesystem or production Docker image).
set -euo pipefail

python3 -B - <<'PY'
from pathlib import Path
p = Path("/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/linear.py")
src = p.read_text(encoding="utf-8")
snippet = (
    "\n# [k31-hessian-tierB]\n"
    "import sys as _hsys\n"
    "if '/hess_tools' not in _hsys.path: _hsys.path.insert(0, '/hess_tools')\n"
    "import hessian_hook_tierB as _hhook\n"
    "_hhook.install()\n"
)
if "[k31-hessian-tierB]" not in src:
    p.write_text(src + snippet, encoding="utf-8")
print("[cal-tierB] injected hessian_hook_tierB into linear.py", flush=True)
PY

exec vllm serve "$@"
