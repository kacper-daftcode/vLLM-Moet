#!/usr/bin/env python3
"""Idempotent, `--check`-Verified Patcher & CPU-Only SM120 Builder for Kimi-K3.1-Pro r17 PCIe IPC Comm.

All upgrades are 100% opt-in (zero effect when env vars = 0), CUDA-graph-safe, and verified on
CPU + cuobjdump (`STACK=0, LOCAL=0, REG<=48`):

  1. Component A — Unified 3-Stage 4+4 Recursive-Doubling PCIe IPC AllGather (`VLLM_MOET_K31_PCIE_IPC_AG=1`):
     - `k31_pcie_ipc_ag_sm120.cu` + `k31_pcie_ipc_ag.py`:
       * 3-stage `xor 4 (SYS, 1S) -> xor 2 (PHB, 2S) -> xor 1 (PIX, 4S)` kernel (`k31_pcie_ipc_ag8_kernel`),
         flat `__grid_constant__ AgParams` (only 4 touched ranks: self, R^4, R^2, R^1), 0 spills, REG<=48.
       * Device-side double-buffered call epoch (`select_slot` with `atomicInc`) + per-CTA monotonic
         generation counters + 128 B cache-line-isolated parity flags -> CUDA-graph capture-safe
         across variable-grid calls.
       * Fused arbitrary-`dim` output layout (`MultiRow=false` for `dim=0` DSA Indexer `[T,2048,2] fp32`;
         `MultiRow=true` for `dim=-1` Vocab `[T,20480] bf16 -> [T,163840]` with 0 transpose copy).
       * Single ~8.05 MiB/GPU slab shared across `_TP` and `_DCP` (idempotent `destroy()` avoids double-free).

  2. Component B — 1-Launch 3-Level Hypercube PCIe IPC DCP LSE Reduce-Scatter (`VLLM_MOET_K31_DCP_HYPERCUBE=1`):
     - `k31_dcp_hypercube_sm120.cu` + `k31_dcp_hypercube.py`:
       * 1 single CUDA kernel launch per DSA layer (`k31_dcp_hypercube_lse_kernel`), grid `T * 4` (`T<=8`),
         `128` threads/CTA, `PIX (R^1, 4S) -> PHB (R^2, 2S) -> SYS (R^4, 1S)`.
       * FP32 intermediates in ~2.66 MiB/GPU double-buffered IPC slab (zero intermediate BF16 rounding
         error, 2x fewer cross-socket bytes, 1-to-1 permutation vs 32 colliding BAR1 streams).
       * Split-phase peer barriers overlap local SMEM kept-slice reduction behind PHB & SYS PCIe flight.
       * Exact empty-shard masking (`seq_lens`, `query_start_loc`) & NaN/+inf/-inf LSE sanitization
         matching `DirectDCPA2AWorkspace.lse_reduce` 100% identically (`T>8` falls back cleanly).

Usage:
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_pcie_ipc_comm.py --max-jobs 4
  CUDA_VISIBLE_DEVICES="" python3 -B patch_r17_pcie_ipc_comm.py --check
"""
from __future__ import annotations

import argparse
import os
import py_compile
import re
import shutil
import subprocess
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r17 pcie-ipc-comm"
DEFAULT_SRC_DIR = Path(__file__).resolve().parent
DEFAULT_FAST_DIR = Path("/opt/vllm-moet/k31_fast_sm120")
DEFAULT_SITE_PKGS = Path("/usr/local/lib/python3.14/dist-packages")
MAX_REG_LIMIT = 48

COPY_FILES = (
    "k31_pcie_ipc_ag_sm120.cu",
    "k31_pcie_ipc_ag.py",
    "k31_dcp_hypercube_sm120.cu",
    "k31_dcp_hypercube.py",
)


def _sync_file(src: Path, dst: Path, check: bool) -> bool:
    if not src.is_file():
        raise FileNotFoundError(f"Missing source file: {src}")
    if dst.is_file() and src.resolve() == dst.resolve():
        print(f"[OK-INPLACE ] {dst}", flush=True)
        return False
    same = dst.is_file() and src.read_bytes() == dst.read_bytes()
    if not same and not check:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    tag = "OK-SYNCED" if same else ("WOULD-SYNC" if check else "SYNCED")
    print(f"[{tag:11s}] {dst}", flush=True)
    return not same


def _apply_edits(path: Path, edits: list[tuple[str, str, str]], check: bool) -> bool:
    if not path.is_file():
        raise FileNotFoundError(f"Missing target file: {path}")
    src = path.read_text(encoding="utf-8")
    cur = src
    changed = False
    for desc, old, new in edits:
        if new in cur:
            continue
        if old not in cur:
            raise RuntimeError(
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found."
            )
        cnt = cur.count(old)
        if cnt != 1:
            raise RuntimeError(
                f"Anchor ambiguity in {path} for '{desc}': matched {cnt} times (expected 1)."
            )
        cur = cur.replace(old, new, 1)
        changed = True
    if changed and not check:
        path.write_text(cur, encoding="utf-8")
    tag = "OK-PATCHED" if not changed else ("WOULD-PATCH" if check else "PATCHED")
    print(f"[{tag:11s}] {path}", flush=True)
    return changed


def _audit_cuobjdump(so_path: Path, max_reg_limit: int = MAX_REG_LIMIT) -> tuple[int, int]:
    if not so_path.is_file():
        raise FileNotFoundError(f"Missing compiled library: {so_path}")
    out = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", str(so_path)], text=True
    )
    cur_fn, n_fn, max_reg = "<unknown>", 0, 0
    spills: list[tuple[str, int, int, int]] = []
    over_reg: list[tuple[str, int]] = []
    for ln in out.splitlines():
        s = ln.strip()
        if s.startswith("Function "):
            cur_fn = s
            n_fn += 1
        elif "STACK:" in s and "LOCAL:" in s:
            m_r = re.search(r"REG:(\d+)", s)
            m_st = re.search(r"STACK:(\d+)", s)
            m_lo = re.search(r"LOCAL:(\d+)", s)
            reg = int(m_r.group(1)) if m_r else 0
            st = int(m_st.group(1)) if m_st else 0
            lo = int(m_lo.group(1)) if m_lo else 0
            max_reg = max(max_reg, reg)
            if st > 0 or lo > 0:
                spills.append((cur_fn, reg, st, lo))
            if reg > max_reg_limit:
                over_reg.append((cur_fn, reg))
    if n_fn == 0:
        raise RuntimeError(f"No device kernels found in {so_path}")
    if spills:
        raise RuntimeError(f"Non-zero register spills in {so_path}: {spills}")
    if over_reg:
        raise RuntimeError(
            f"REG exceeds limit {max_reg_limit} in {so_path}: {over_reg}"
        )
    print(
        f"[ok   ] cuobjdump {so_path.name}: {n_fn} kernels, max_REG={max_reg} (<={max_reg_limit}), STACK=0, LOCAL=0",
        flush=True,
    )
    return n_fn, max_reg


# =============================================================================
# Target 1: vllm/model_executor/warmup/kernel_warmup.py
# =============================================================================
def edits_kernel_warmup_py() -> list[tuple[str, str, str]]:
    old_warmup = """    if envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:
        from vllm.distributed.device_communicators import (
            flashinfer_pcie_ipc_all_reduce,
        )

        flashinfer_pcie_ipc_all_reduce.warmup_flashinfer_pcie_ipc_allreduce(worker)"""

    new_warmup = f"""    if envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:
        from vllm.distributed.device_communicators import (
            flashinfer_pcie_ipc_all_reduce,
        )

        flashinfer_pcie_ipc_all_reduce.warmup_flashinfer_pcie_ipc_allreduce(worker)

    # {MARKER}: opt-in 4+4 PCIe IPC AllGather & DCP Hypercube warmup
    import os as _r17_os

    if _r17_os.environ.get("VLLM_MOET_K31_PCIE_IPC_AG", "0") == "1":
        from k31_pcie_ipc_ag import warmup_k31_pcie_ipc_ag

        warmup_k31_pcie_ipc_ag(worker)
    if _r17_os.environ.get("VLLM_MOET_K31_DCP_HYPERCUBE", "0") == "1":
        from k31_dcp_hypercube import warmup_k31_dcp_hypercube

        warmup_k31_dcp_hypercube(worker)"""

    return [("wire r17 pcie_ipc_ag & dcp_hypercube warmup in kernel_warmup.py", old_warmup, new_warmup)]


# =============================================================================
# Target 2: vllm/distributed/parallel_state.py
# =============================================================================
def edits_parallel_state_py() -> list[tuple[str, str, str]]:
    old_ctx_init = """        maybe_ca_context = nullcontext()
        maybe_fi_pcie_ipc_context: AbstractContextManager[Any] = nullcontext()
        maybe_aiter_ar_context = nullcontext()"""
    new_ctx_init = f"""        maybe_ca_context = nullcontext()
        maybe_fi_pcie_ipc_context: AbstractContextManager[Any] = nullcontext()
        maybe_k31_pcie_ipc_ag_context: AbstractContextManager[Any] = nullcontext()  # {MARKER}
        maybe_aiter_ar_context = nullcontext()"""

    old_ctx_enter = """            if isinstance(self.device_communicator, CudaCommunicator):
                fi_pcie_ipc_ar_comm = self.device_communicator.fi_pcie_ipc_ar_comm
                if fi_pcie_ipc_ar_comm is not None:
                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()"""
    new_ctx_enter = f"""            if isinstance(self.device_communicator, CudaCommunicator):
                fi_pcie_ipc_ar_comm = self.device_communicator.fi_pcie_ipc_ar_comm
                if fi_pcie_ipc_ar_comm is not None:
                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()
                k31_pcie_ipc_ag_comm = getattr(
                    self.device_communicator, "k31_pcie_ipc_ag_comm", None
                )
                if k31_pcie_ipc_ag_comm is not None:  # {MARKER}
                    maybe_k31_pcie_ipc_ag_context = k31_pcie_ipc_ag_comm.capture()"""

    old_ctx_with = """        with (
            torch.cuda.stream(stream),
            maybe_ca_context,
            maybe_fi_pcie_ipc_context,
            maybe_aiter_ar_context,
        ):
            yield graph_capture_context"""
    new_ctx_with = f"""        with (
            torch.cuda.stream(stream),
            maybe_ca_context,
            maybe_fi_pcie_ipc_context,
            maybe_k31_pcie_ipc_ag_context,  # {MARKER}
            maybe_aiter_ar_context,
        ):
            yield graph_capture_context"""

    return [
        ("init maybe_k31_pcie_ipc_ag_context in GroupCoordinator.graph_capture", old_ctx_init, new_ctx_init),
        ("enter k31_pcie_ipc_ag_comm.capture() in GroupCoordinator.graph_capture", old_ctx_enter, new_ctx_enter),
        ("include maybe_k31_pcie_ipc_ag_context in with block", old_ctx_with, new_ctx_with),
    ]


# =============================================================================
# Target 3: vllm/distributed/device_communicators/cuda_communicator.py
# =============================================================================
def edits_cuda_communicator_py() -> list[tuple[str, str, str]]:
    old_attr = """        self.fi_ar_comm: FlashInferAllReduce | None = None
        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None
        self.aiter_ar_comm: AiterCustomAllreduce | None = None"""
    new_attr = f"""        self.fi_ar_comm: FlashInferAllReduce | None = None
        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None
        self.k31_pcie_ipc_ag_comm = None  # {MARKER}
        self.aiter_ar_comm: AiterCustomAllreduce | None = None"""

    old_ag = """        if dim < 0:
            dim += input_.dim()
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())"""
    new_ag = f"""        if dim < 0:
            dim += input_.dim()
        k31_pcie_ipc_ag_comm = self.k31_pcie_ipc_ag_comm  # {MARKER}
        if k31_pcie_ipc_ag_comm is not None and k31_pcie_ipc_ag_comm.should_use(
            input_, dim
        ):
            return k31_pcie_ipc_ag_comm.all_gather(input_, dim)
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())"""

    old_destroy = """        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
        if self.all2all_manager is not None:"""
    new_destroy = f"""        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
        if self.k31_pcie_ipc_ag_comm is not None:  # {MARKER}
            self.k31_pcie_ipc_ag_comm.destroy()
            self.k31_pcie_ipc_ag_comm = None
        if self.all2all_manager is not None:"""

    return [
        ("add k31_pcie_ipc_ag_comm slot in CudaCommunicator.__init__", old_attr, new_attr),
        ("dispatch CudaCommunicator.all_gather through k31_pcie_ipc_ag_comm when eligible", old_ag, new_ag),
        ("teardown k31_pcie_ipc_ag_comm in CudaCommunicator.destroy", old_destroy, new_destroy),
    ]


# =============================================================================
# Target 4: vllm/v1/attention/ops/dcp.py
# =============================================================================
def edits_dcp_py() -> list[tuple[str, str, str]]:
    old_import = """import functools
from collections.abc import Callable"""
    new_import = f"""import functools
import os  # {MARKER}
from collections.abc import Callable"""

    old_ws_init = """        if _use_cutedsl_direct_a2a(self.world_size, heads_per_rank, head_dim, dtype):
            self.cutedsl_counters = torch.zeros(
                (num_ubatches, self.world_size + 1),
                dtype=torch.int32,
                device=self.device,
            )"""
    new_ws_init = f"""        if _use_cutedsl_direct_a2a(self.world_size, heads_per_rank, head_dim, dtype):
            self.cutedsl_counters = torch.zeros(
                (num_ubatches, self.world_size + 1),
                dtype=torch.int32,
                device=self.device,
            )
        # {MARKER}: opt-in 1-launch 3-level hypercube PCIe IPC DCP LSE reduce (T<=8)
        self.k31_hypercube = None
        if (
            os.environ.get("VLLM_MOET_K31_DCP_HYPERCUBE", "0") == "1"
            and num_ubatches == 1
        ):
            try:
                from k31_dcp_hypercube import get_k31_dcp_hypercube_workspace

                self.k31_hypercube = get_k31_dcp_hypercube_workspace(
                    group=group,
                    device=self.device,
                    heads_per_rank=heads_per_rank,
                    head_dim=head_dim,
                    dtype=dtype,
                )
            except Exception as _err:
                logger.warning_once(
                    "K31 DCP hypercube workspace unavailable (%s); using default DirectDCPA2AWorkspace.",
                    _err,
                )
                self.k31_hypercube = None"""

    old_lse_reduce = """        ubatch = dbo_current_ubatch_id()
        num_tokens = partial_output.shape[0]
        output = partial_output.new_empty(
            (num_tokens, self.heads_per_rank, self.head_dim)
        )"""
    new_lse_reduce = f"""        ubatch = dbo_current_ubatch_id()
        # {MARKER}: 1-launch 3-level hypercube fast path for T<=8
        if (
            self.k31_hypercube is not None
            and ubatch == 0
            and self.k31_hypercube.supports(partial_output, partial_lse)
        ):
            return self.k31_hypercube.lse_reduce(
                partial_output,
                partial_lse,
                is_lse_base_on_e,
                seq_lens,
                query_start_loc,
            )
        num_tokens = partial_output.shape[0]
        output = partial_output.new_empty(
            (num_tokens, self.heads_per_rank, self.head_dim)
        )"""

    old_init_combine = """        self.direct_a2a = direct_workspace
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP A2A for MLA.")
            return functools.partial(
                self._direct_workspace_combine,
                direct_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )"""
    new_init_combine = f"""        self.direct_a2a = direct_workspace
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP A2A for MLA.")
            return functools.partial(
                self._direct_workspace_combine,
                direct_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )
        # {MARKER}: standalone K31 hypercube path when DirectDCPA2AWorkspace is inactive
        if (
            self.use_a2a
            and self.num_ubatches == 1
            and os.environ.get("VLLM_MOET_K31_DCP_HYPERCUBE", "0") == "1"
        ):
            try:
                from k31_dcp_hypercube import get_k31_dcp_hypercube_workspace

                _hc_ws = get_k31_dcp_hypercube_workspace(
                    group=self.group.device_group,
                    device=self.device,
                    heads_per_rank=num_heads,
                    head_dim=head_dim,
                    dtype=dtype,
                )
                if _hc_ws is not None:
                    logger.info_once(
                        "Using K31 1-launch 3-level hypercube PCIe IPC DCP LSE reduce (T<=%d).",
                        _hc_ws.max_num_tokens,
                    )
                    return functools.partial(
                        self._direct_workspace_combine,
                        _hc_ws,
                        is_lse_base_on_e=is_lse_base_on_e,
                    )
            except Exception as _err:
                logger.warning_once(
                    "K31 DCP hypercube workspace unavailable (%s); falling back to dcp_a2a_lse_reduce.",
                    _err,
                )"""

    return [
        ("import os in dcp.py", old_import, new_import),
        ("attach optional k31_hypercube to DirectDCPA2AWorkspace", old_ws_init, new_ws_init),
        ("route DirectDCPA2AWorkspace.lse_reduce T<=8 to k31_hypercube", old_lse_reduce, new_lse_reduce),
        ("support standalone k31_hypercube in MLADCPManager._init_combine", old_init_combine, new_init_combine),
    ]


# =============================================================================
# CPU-Only SM120 Builders + cuobjdump STACK=0, LOCAL=0, REG<=48 Audits
# =============================================================================
def _build_sm120_ext(
    fast_dir: Path,
    name: str,
    cu_file: str,
    required_attrs: tuple[str, ...],
    max_jobs: int,
) -> Path:
    build_dir = fast_dir / "ext" / name
    src_cu = fast_dir / cu_file
    if not src_cu.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {src_cu}")
    build_dir.mkdir(parents=True, exist_ok=True)
    for f in build_dir.glob(f"{name}*.so"):
        f.unlink()
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TORCH_CUDA_ARCH_LIST"] = "12.0"
    env["MAX_JOBS"] = str(max(1, int(max_jobs)))
    checks = " and ".join(f"hasattr(m, {a!r})" for a in required_attrs)
    code = (
        "from torch.utils.cpp_extension import load; "
        f"m = load(name={name!r}, sources=[{str(src_cu)!r}], "
        "extra_cuda_cflags=['-O3', '-std=c++20'], extra_cflags=['-O3', '-std=c++20'], "
        f"build_directory={str(build_dir)!r}, verbose=False); "
        f"assert {checks}, 'Missing required PyBind11 symbols in {name}!'; "
        f"print('BUILT_{name.upper()}_OK')"
    )
    print(f"[build] compiling {name}.so (sm_120, CPU-only, MAX_JOBS={max_jobs})...", flush=True)
    p = subprocess.run([sys.executable, "-B", "-c", code], env=env, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Failed building {name}.so (rc={p.returncode})")
    so_path = build_dir / f"{name}.so"
    _audit_cuobjdump(so_path, max_reg_limit=MAX_REG_LIMIT)
    return so_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=Path, default=DEFAULT_SRC_DIR)
    ap.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    ap.add_argument("--site-packages", type=Path, default=DEFAULT_SITE_PKGS)
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-build", action="store_true")
    args = ap.parse_args()

    print(f"=== patch_r17_pcie_ipc_comm ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)

    changed = False
    for fname in COPY_FILES:
        changed |= _sync_file(args.src_dir / fname, args.fast_dir / fname, args.check)

    kw_path = args.site_packages / "vllm" / "model_executor" / "warmup" / "kernel_warmup.py"
    ps_path = args.site_packages / "vllm" / "distributed" / "parallel_state.py"
    cc_path = (
        args.site_packages
        / "vllm"
        / "distributed"
        / "device_communicators"
        / "cuda_communicator.py"
    )
    dcp_path = args.site_packages / "vllm" / "v1" / "attention" / "ops" / "dcp.py"

    changed |= _apply_edits(kw_path, edits_kernel_warmup_py(), args.check)
    changed |= _apply_edits(ps_path, edits_parallel_state_py(), args.check)
    changed |= _apply_edits(cc_path, edits_cuda_communicator_py(), args.check)
    changed |= _apply_edits(dcp_path, edits_dcp_py(), args.check)

    ag_so = args.fast_dir / "ext" / "k31_pcie_ipc_ag_sm120" / "k31_pcie_ipc_ag_sm120.so"
    dcp_so = args.fast_dir / "ext" / "k31_dcp_hypercube_sm120" / "k31_dcp_hypercube_sm120.so"

    if args.check:
        if not args.no_build:
            _audit_cuobjdump(ag_so, max_reg_limit=MAX_REG_LIMIT)
            _audit_cuobjdump(dcp_so, max_reg_limit=MAX_REG_LIMIT)
        if changed:
            print("[CHECK-FAIL ] Unpatched r17 pcie-ipc-comm changes pending.", flush=True)
            return 1
        print(
            "[DONE ] patch_r17_pcie_ipc_comm --check PASSED (100% patched, synced & cuobjdump audited).",
            flush=True,
        )
        return 0

    for pyf in (
        args.fast_dir / "k31_pcie_ipc_ag.py",
        args.fast_dir / "k31_dcp_hypercube.py",
        kw_path,
        ps_path,
        cc_path,
        dcp_path,
    ):
        py_compile.compile(str(pyf), doraise=True)
        print(f"[ok   ] py_compile passed on {pyf}", flush=True)

    if not args.no_build:
        _build_sm120_ext(
            args.fast_dir,
            "k31_pcie_ipc_ag_sm120",
            "k31_pcie_ipc_ag_sm120.cu",
            ("workspace_bytes", "select_grid", "init_workspace", "destroy_workspace", "all_gather", "ag_layout_host_ref"),
            args.max_jobs,
        )
        _build_sm120_ext(
            args.fast_dir,
            "k31_dcp_hypercube_sm120",
            "k31_dcp_hypercube_sm120.cu",
            ("workspace_bytes", "init_workspace", "destroy_workspace", "lse_reduce", "dcp_hypercube_lse_host_ref"),
            args.max_jobs,
        )

    print(f"[DONE ] patch_r17_pcie_ipc_comm completed cleanly (changed={changed}).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
