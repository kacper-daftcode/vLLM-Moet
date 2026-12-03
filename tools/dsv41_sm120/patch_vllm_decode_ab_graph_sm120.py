#!/usr/bin/env python3
"""Opt-in dual-graph live A/B capture for CudaGraphManager (VLLM_MOET_DECODE_AB_GRAPHS=1).

For M in (8, 32, 64) (covering C=1, C=4, C=8 DSpark k=7 decode), captures BOTH:
  - self.graphs[desc]      (DECODE_SQUEEZE=1: full r35 decode stack)
  - self.graphs_base[desc] (DECODE_SQUEEZE=0: pure r34 baseline switches)
inside the SAME process / SAME pinned Engram host RAM placement, live-switchable via
/dev/shm/vllm_moet_ab.json {"DECODE_SQUEEZE": 0 | 1} with < 0.1% within-server noise!
Inert unless VLLM_MOET_DECODE_AB_GRAPHS=1.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TARGET = Path("/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/cudagraph_utils.py")
MARKER = "# [vllm-moet] sm_120 dual decode A/B graphs"

HELPERS_ANCHOR = "class CudaGraphManager:\n"
HELPERS = f'''{MARKER}
import json as _moet_json
import os as _moet_os
import sys as _moet_sys
import time as _moet_time

_MOET_DEC_AB_RT = {{"on": None, "val": 1, "next_poll": 0.0, "sig": None}}
_MOET_R34_BASE_ENV = {{
    "VLLM_MOET_P2P_AR_PDL": "0",
    "VLLM_MOET_P2P_TOPKSUM_PUSH": "0",
    "VLLM_MOET_P2P_AR_ONESHOT_MAX_ROWS": "0",
    "VLLM_MOET_P2P_AR_CTAS": "20",
    "VLLM_MOET_P2P_PUSH_CTAS": "20",
    "VLLM_MOET_MHC_MXFP8_RM": "0",
    "VLLM_MOET_MHC_PROJ_EF": "0",
    "VLLM_MOET_BF16_GEMM_WEIGHT_CS": "0",
    "VLLM_MOET_GEMV_EVICT_FIRST": "1",
    "VLLM_MOET_SHARDED_MARKOV_LARGE_M": "0",
}}


def _moet_decode_ab_enabled() -> bool:
    return _moet_os.environ.get("VLLM_MOET_DECODE_AB_GRAPHS", "0") == "1"


def _moet_decode_ab_poll() -> int:
    rt = _MOET_DEC_AB_RT
    if rt["on"] is None:
        rt["on"] = _moet_os.environ.get("VLLM_MOET_RUNTIME_AB", "0") == "1" and _moet_decode_ab_enabled()
    if not rt["on"]:
        return 1
    now = _moet_time.monotonic()
    if now < rt["next_poll"]:
        return rt["val"]
    rt["next_poll"] = now + 0.1
    path = _moet_os.environ.get("VLLM_MOET_RUNTIME_AB_FILE", "/dev/shm/vllm_moet_ab.json")
    try:
        st = _moet_os.stat(path)
        sig = (st.st_mtime_ns, st.st_size)
        if sig != rt["sig"]:
            rt["sig"] = sig
            with open(path, encoding="utf-8") as f:
                vals = _moet_json.load(f)
            if isinstance(vals, dict) and "DECODE_SQUEEZE" in vals:
                v = int(vals["DECODE_SQUEEZE"])
                if v in (0, 1) and v != rt["val"]:
                    dev = torch.cuda.current_device() if torch.cuda.is_available() else "?"
                    print(f"[vllm-moet decode A/B, device {{dev}}] runtime A/B: DECODE_SQUEEZE {{rt['val']}} -> {{v}}",
                          file=_moet_sys.stderr, flush=True)
                    rt["val"] = v
            elif rt["val"] != 1:
                rt["val"] = 1
    except Exception:
        pass
    return rt["val"]


''' + HELPERS_ANCHOR

CAP_OLD = """                        self.graphs[desc] = graph
                        compilation_counter.num_cudagraph_captured += 1"""

CAP_NEW = f"""                        self.graphs[desc] = graph
                        compilation_counter.num_cudagraph_captured += 1
                        {MARKER}: capture paired pure-r34 baseline graph for M in (8, 32, 64)
                        if _moet_decode_ab_enabled() and desc.num_tokens in (7, 8, 28, 32, 56, 64):
                            if not hasattr(self, "_moet_graphs_base"):
                                self._moet_graphs_base = {{}}
                            _saved_env = {{k: _moet_os.environ.get(k) for k in _MOET_R34_BASE_ENV}}
                            try:
                                for _k, _v in _MOET_R34_BASE_ENV.items():
                                    _moet_os.environ[_k] = _v
                                _fwd_b = create_forward_fn(desc, warmup=True)
                                _fwd_b(CUDAGraphMode.NONE)
                                _fwd_b = create_forward_fn(desc, warmup=False)
                                _gb = torch.cuda.CUDAGraph(keep_graph=moet_keep)
                                get_offloader().sync_prev_onload()
                                with (
                                    capture_pool(self.pool, self.vllm_config) as _pool_b,
                                    torch.cuda.graph(_gb, _pool_b, stream=self._capture_stream(desc)),
                                ):
                                    _fwd_b(CUDAGraphMode.NONE)
                                    get_offloader().join_after_forward()
                                if moet_keep:
                                    _moet_nccl.finish_capture(_gb)
                                self._moet_graphs_base[desc] = _gb
                            finally:
                                for _k, _v in _saved_env.items():
                                    if _v is None:
                                        _moet_os.environ.pop(_k, None)
                                    else:
                                        _moet_os.environ[_k] = _v"""

RUN_OLD = """        get_offloader().sync_prev_onload()
        self.graphs[desc].replay()"""

RUN_NEW = f"""        get_offloader().sync_prev_onload()
        {MARKER}: switch live between r35 squeezed and r34 baseline graph
        if _moet_decode_ab_poll() == 0 and hasattr(self, "_moet_graphs_base") and desc in self._moet_graphs_base:
            self._moet_graphs_base[desc].replay()
        else:
            self.graphs[desc].replay()"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=TARGET)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = args.file.read_text()
    if MARKER in src:
        print(f"{args.file}: already patched")
        return 0
    for name, old in [("helpers", HELPERS_ANCHOR), ("capture", CAP_OLD), ("run", RUN_OLD)]:
        if src.count(old) != 1:
            raise SystemExit(f"{args.file}: anchor '{name}' found {src.count(old)} times (expected 1)")
    out = src.replace(HELPERS_ANCHOR, HELPERS, 1).replace(CAP_OLD, CAP_NEW, 1).replace(RUN_OLD, RUN_NEW, 1)
    compile(out, str(args.file), "exec")
    if args.check:
        print(f"{args.file}: applies cleanly")
        return 0
    args.file.write_text(out)
    print(f"{args.file}: patched (dual decode A/B graphs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
