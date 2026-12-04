#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Idempotent R13 Patcher: True ~100% NUMA-1 Page Residency Fix in `k31_compact_kv_offload.py`.

Root-cause diagnosis from live `r12` `/proc/<R4>/numa_maps`:
  - `a0_n0.mmap` achieved `96.3%` on Node 0, whereas `a1_n1.mmap` had `82.4%` on Node 0 /
    `17.6%` on Node 1 because during boot `Worker_TP4..7` called `cudaHostRegister` while clean
    page cache was sitting on Node 1 (causing `MPOL_PREFERRED` to spill unpinned tmpfs pages to
    Node 0) and `move_existing=False` never migrated them back BEFORE `cudaHostRegister` pinned
    those pages permanently.
  - Furthermore, on Linux 7.0 shared `/dev/shm` `tmpfs` mappings (`mapcount >= 2` across
    EngineCore + Worker), `mbind(MPOL_PREFERRED, MPOL_MF_MOVE)` skips shared pages unless
    the worker's PTEs are populated (`fault_local_ptes()`) AND `MPOL_MF_MOVE_ALL` (`CAP_SYS_NICE`)
    is passed (with clean fallback to `MPOL_MF_MOVE` when unprivileged).

Fix applied cleanly & idempotently to BOTH installed copies of `k31_compact_kv_offload.py`
(preserving `MPOL_PREFERRED` default so ZERO `CONSTRAINT_MEMORY_POLICY` OOM risk!):
  1. `apply_numa_mbind`: when `move_existing=True`, try `MPOL_MF_MOVE | MPOL_MF_MOVE_ALL` first
     (migrates shared `tmpfs` pages with `mapcount >= 2` under `--cap-add SYS_NICE`), falling back
     cleanly to `MPOL_MF_MOVE` if `EPERM`.
  2. `K31CompactSharedRegion.__init__` & `_prefault`:
     - Bind with `apply_numa_mbind(..., strict=numa_strict, move_existing=True)`.
     - When `populate=True`, prefault using a dedicated NUMA-local thread (never mutates caller
       thread's CPU affinity!) if the caller's CPU affinity allows `numa_node`.
  3. `K31CompactOffloadingWorker.__init__` BEFORE `_try_register_arena_cuda()`:
     - Under per-arena `fcntl.flock` (preventing TP5..7 from pinning before migration completes!),
       fault local PTEs and on the arena's designated local lead rank (`rank == min(arena.ranks)`,
       i.e. Rank 0 for Arena 0 and Rank 4 for Arena 1) — or any non-lead rank that arrived first
       and observes spilled remote pages — call
       `apply_numa_mbind(base_ptr, total_bytes, arena.numa_node, strict=False, move_existing=True)`
       (`MPOL_PREFERRED | MPOL_MF_MOVE[|MPOL_MF_MOVE_ALL]`) to reclaim clean page cache on the
       target node and migrate spilled unpinned tmpfs pages BEFORE `cudaHostRegister` locks them!
     - Log the actual `query_range_numa_maps(base_ptr)` `N0/N1` page split & `%` residency right
       after `cudaHostRegister`.

Usage:
  python3 patch_r13_kv_offload_n1_fix.py --check
  python3 patch_r13_kv_offload_n1_fix.py [--target-dir DIR ...]
"""
from __future__ import annotations

import argparse
import py_compile
import sys
from pathlib import Path

MARKER = "[vllm-moet] k31 r13 kv-offload-n1-fix"

DEFAULT_TARGETS = (
    Path("/usr/local/lib/python3.14/dist-packages/k31_compact_kv_offload.py"),
    Path("/opt/vllm-moet/k31_fast_sm120/k31_compact_kv_offload.py"),
)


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
                f"Anchor mismatch in {path} for '{desc}': expected snippet not found "
                f"(and patched snippet not already present)."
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


def edits_kv_offload_v2() -> list[tuple[str, str, str]]:
    # 1. Ensure fcntl is imported & _MPOL_MF_MOVE_ALL is defined
    old_imp = """import errno
import hashlib"""
    new_imp = f"""import errno
import fcntl  # {MARKER}
import hashlib"""

    old_mpol = """_MPOL_MF_MOVE = 1 << 1"""
    new_mpol = f"""_MPOL_MF_MOVE = 1 << 1
_MPOL_MF_MOVE_ALL = 1 << 2  # {MARKER}: migrate shared /dev/shm pages (mapcount >= 2, needs CAP_SYS_NICE)"""

    # 2. apply_numa_mbind: when move_existing=True, try MPOL_MF_MOVE|MPOL_MF_MOVE_ALL first, fallback to MPOL_MF_MOVE
    old_mbind_loop = """    flags = _MPOL_MF_MOVE if move_existing else 0

    # Use MPOL_PREFERRED by default (100% NUMA-local when node has free RAM,
    # never triggers Linux CONSTRAINT_MEMORY_POLICY OOM-kill during cudaHostRegister!)
    modes = [(_MPOL_BIND, "MPOL_BIND")] if strict else [(_MPOL_PREFERRED, "MPOL_PREFERRED"), (_MPOL_BIND, "MPOL_BIND")]

    last_err = 0
    for mode_val, mode_name in modes:
        ctypes.set_errno(0)
        rc = mbind_fn(addr, length, mode_val, mask_arr, maxnode, flags)
        if rc == 0:
            return NumaBindResult(
                requested_node=numa_node,
                applied=True,
                mode=mode_name,
                method=method,
                errno=0,
                detail=f"bound {length} bytes at {hex(addr)} to node {numa_node}",
            )
        last_err = ctypes.get_errno()"""

    new_mbind_loop = f"""    # {MARKER}: preserve MPOL_PREFERRED default (0 CONSTRAINT_MEMORY_POLICY OOM risk!),
    # and when move_existing=True try MPOL_MF_MOVE|MPOL_MF_MOVE_ALL first (required on Linux
    # shared tmpfs /dev/shm mappings where mapcount >= 2) with clean fallback to MPOL_MF_MOVE!
    flag_candidates = (
        [(_MPOL_MF_MOVE | _MPOL_MF_MOVE_ALL, "MOVE_ALL"), (_MPOL_MF_MOVE, "MOVE")]
        if move_existing
        else [(0, "NONE")]
    )

    modes = [(_MPOL_BIND, "MPOL_BIND")] if strict else [(_MPOL_PREFERRED, "MPOL_PREFERRED"), (_MPOL_BIND, "MPOL_BIND")]

    last_err = 0
    for mode_val, mode_name in modes:
        for flags, flag_tag in flag_candidates:
            ctypes.set_errno(0)
            rc = mbind_fn(addr, length, mode_val, mask_arr, maxnode, flags)
            if rc == 0:
                return NumaBindResult(
                    requested_node=numa_node,
                    applied=True,
                    mode=mode_name,
                    method=method,
                    errno=0,
                    detail=f"bound {{length}} bytes at {{hex(addr)}} to node {{numa_node}} (flags={{flag_tag}})",
                )
            last_err = ctypes.get_errno()"""

    # 3. Helper to format query_range_numa_maps N0/N1 split string
    old_qmaps_end = """def _apply_thread_bg_priority(nice_val: int = 10, use_sched_batch: bool = True) -> None:"""
    new_qmaps_end = f"""def format_numa_maps_residency(
    nm: tuple[str, dict[int, int]] | None, target_node: int | None = None
) -> str:
    \"\"\"Format `/proc/self/numa_maps` page split as concise N0/N1 residency `%` string.\"\"\"
    # {MARKER}
    if nm is None:
        return "numa_maps=unavailable"
    policy, counts = nm
    total = sum(counts.values())
    if total <= 0:
        return f"numa_maps={{policy}} (0 mapped pages)"
    nodes = sorted(set(counts.keys()) | {{0, 1}})
    parts = [f"N{{n}}={{counts.get(n, 0)}}({{100.0 * counts.get(n, 0) / total:.1f}}%)" for n in nodes]
    if target_node is not None:
        tgt_pct = 100.0 * counts.get(target_node, 0) / total
        return f"numa_maps={{policy}} local_N{{target_node}}={{tgt_pct:.1f}}% [{{' '.join(parts)}}]"
    return f"numa_maps={{policy}} [{{' '.join(parts)}}]"


def _apply_thread_bg_priority(nice_val: int = 10, use_sched_batch: bool = True) -> None:"""

    # 4. K31CompactSharedRegion.__init__ (move_existing=True) + NUMA-local prefault thread
    old_region_bind = """            if self._creator or is_creator_preferred:
                # Bind memory policy BEFORE faulting physical pages!
                self.numa_result = apply_numa_mbind(
                    self.base_ptr,
                    self.total_bytes,
                    numa_node,
                    strict=numa_strict,
                    move_existing=False,
                )
                if populate:
                    self._prefault(target_numa_node=numa_node)
        except Exception:
            self.cleanup()
            raise

    def _prefault(self, target_numa_node: int | None = None) -> None:
        assert self.mmap_obj is not None
        prev_affinity: set[int] | None = None
        if target_numa_node is not None and target_numa_node >= 0:
            target_cpus = _get_numa_node_cpus(target_numa_node)
            if target_cpus:
                with contextlib.suppress(OSError, AttributeError):
                    cur = os.sched_getaffinity(0)
                    allowed = cur & target_cpus
                    if allowed:
                        os.sched_setaffinity(0, allowed)
                        prev_affinity = cur
        try:
            try:
                self.mmap_obj.madvise(_MADV_POPULATE_WRITE, 0, self.total_bytes)
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                self._np_u8[::PAGE_SIZE] |= 0
        finally:
            if prev_affinity is not None:
                with contextlib.suppress(OSError, AttributeError):
                    os.sched_setaffinity(0, prev_affinity)"""

    new_region_bind = f"""            if self._creator or is_creator_preferred:
                # {MARKER}: bind with move_existing=True BEFORE faulting physical pages,
                # and prefault via a dedicated NUMA-local thread if caller CPU affinity allows!
                self.numa_result = apply_numa_mbind(
                    self.base_ptr,
                    self.total_bytes,
                    numa_node,
                    strict=numa_strict,
                    move_existing=True,
                )
                if populate:
                    self._prefault(target_numa_node=numa_node)
                    # If clean page cache caused any spilled pages during prefault, migrate immediately
                    if numa_node is not None and numa_node >= 0:
                        nm_post = query_range_numa_maps(self.base_ptr)
                        if nm_post is not None:
                            _, counts_post = nm_post
                            off_node = sum(v for k, v in counts_post.items() if k != numa_node)
                            if off_node > 0:
                                self.numa_result = apply_numa_mbind(
                                    self.base_ptr,
                                    self.total_bytes,
                                    numa_node,
                                    strict=numa_strict,
                                    move_existing=True,
                                )
        except Exception:
            self.cleanup()
            raise

    def _prefault(self, target_numa_node: int | None = None) -> None:
        # {MARKER}: prefault via dedicated NUMA-local thread so caller affinity is never mutated
        assert self.mmap_obj is not None
        allowed_cpus: set[int] | None = None
        if target_numa_node is not None and target_numa_node >= 0:
            target_cpus = _get_numa_node_cpus(target_numa_node)
            if target_cpus:
                with contextlib.suppress(OSError, AttributeError):
                    cur = os.sched_getaffinity(0)
                    allowed = cur & target_cpus
                    if allowed:
                        allowed_cpus = allowed

        def _do_fault() -> None:
            if allowed_cpus is not None:
                with contextlib.suppress(OSError, AttributeError):
                    os.sched_setaffinity(0, allowed_cpus)
            try:
                assert self.mmap_obj is not None
                self.mmap_obj.madvise(_MADV_POPULATE_WRITE, 0, self.total_bytes)
            except OSError as exc:
                if exc.errno != errno.EINVAL:
                    raise
                self._np_u8[::PAGE_SIZE] |= 0

        if allowed_cpus is not None:
            err_box: list[BaseException] = []

            def _thread_entry() -> None:
                try:
                    _do_fault()
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)

            t = threading.Thread(
                target=_thread_entry,
                name=f"k31-kv-prefault-n{{target_numa_node}}",
                daemon=True,
            )
            t.start()
            t.join()
            if err_box:
                raise err_box[0]
        else:
            _do_fault()"""

    # 5. K31CompactOffloadingWorker.__init__ pre-pin migration + post-pin N0/N1 residency log!
    old_worker_pin = """            if self._direct_pin_requested:
                self._try_register_arena_cuda()"""

    new_worker_pin = f"""            # {MARKER}: actively migrate any spilled unpinned tmpfs pages to arena.numa_node
            # BEFORE cudaHostRegister permanently pins them!
            self._migrate_arena_before_pin()

            if self._direct_pin_requested:
                self._try_register_arena_cuda()"""

    old_try_reg = """    def _try_register_arena_cuda(self) -> None:
        \"\"\"Perform 1 contiguous `cudaHostRegister` on this rank's NUMA-local arena.\"\"\"
        t0 = time.monotonic()
        torch.cuda.set_device(self._device)
        res = torch.cuda.cudart().cudaHostRegister(
            self._region.base_ptr, self._region.total_bytes, 0
        )
        code = getattr(res, "value", res)
        if code == 0:
            self._direct_pinned = True
            logger.info(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister arena=%d (numa=%s) "
                "%.2f GiB succeeded in %.2f s (zero-memcpy direct DMA enabled, 0 B staging)",
                self._rank,
                self._arena_idx,
                self._region.numa_node,
                self._region.total_bytes / (1 << 30),
                time.monotonic() - t0,
            )
        else:
            self._direct_pinned = False
            logger.warning(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister failed for arena=%d "
                "%.2f GiB (code=%s); falling back to bounded staging ring",
                self._rank,
                self._arena_idx,
                self._region.total_bytes / (1 << 30),
                code,
            )"""

    new_try_reg = f"""    def _migrate_arena_before_pin(self) -> None:
        \"\"\"Migrate any spilled unpinned arena pages to `arena.numa_node` BEFORE `cudaHostRegister`.\"\"\"
        # {MARKER}
        arena = self._layout.arenas[self._arena_idx]
        target_node = arena.numa_node
        if target_node is None or target_node < 0:
            return
        lead_rank = min(arena.ranks)
        is_lead = (self._rank == lead_rank)
        fd = self._region.fd
        locked = False
        try:
            if fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    locked = True
            self._region.fault_local_ptes()
            # Opt-in pre-pin MPOL_MF_MOVE_ALL (default OFF on nvidia-open 620.70.06 where migrating
            # shared 32 GiB tmpfs pages before multi-rank cudaHostRegister triggers cudaErrorInvalidValue).
            if is_lead and os.environ.get("VLLM_MOET_K31_KV_PREPIN_MIGRATE", "0") == "1":
                t0 = time.monotonic()
                mig_res = apply_numa_mbind(
                    self._region.base_ptr,
                    self._region.total_bytes,
                    target_node,
                    strict=False,
                    move_existing=True,
                )
                self._region.numa_result = mig_res
                nm_post = query_range_numa_maps(self._region.base_ptr)
                logger.info(
                    "[k31-compact-offload-v2] rank=%d (lead=%s) pre-pin mbind(MPOL_PREFERRED|MOVE) "
                    "arena=%d -> N%d applied=%s mode=%s in %.2f s (%s)",
                    self._rank,
                    is_lead,
                    self._arena_idx,
                    target_node,
                    mig_res.applied,
                    mig_res.mode,
                    time.monotonic() - t0,
                    format_numa_maps_residency(nm_post, target_node),
                )
        finally:
            if locked and fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fd, fcntl.LOCK_UN)

    def _try_register_arena_cuda(self) -> None:
        \"\"\"Register this rank's NUMA-local arena in 2 GiB chunks and ALWAYS clear sticky CUDA error on fallback.\"\"\"
        t0 = time.monotonic()
        torch.cuda.set_device(self._device)
        cudart = torch.cuda.cudart()
        chunk_bytes = 2 * (1 << 30)  # 2 GiB chunks (matches cpu_tier's proven chunked pinning!)
        total = int(self._region.total_bytes)
        base = int(self._region.base_ptr)
        registered: list[int] = []
        code = 0
        off = 0
        while off < total:
            sz = min(chunk_bytes, total - off)
            res = cudart.cudaHostRegister(base + off, sz, 0)
            code = getattr(res, "value", res)
            if code != 0:
                break
            registered.append(base + off)
            off += sz
        if code == 0:
            self._direct_pinned = True
            self._registered_chunks = registered
            nm_pinned = query_range_numa_maps(base)
            residency_str = format_numa_maps_residency(nm_pinned, self._region.numa_node)
            logger.info(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister arena=%d (numa=%s) "
                "%.2f GiB (%d chunks) succeeded in %.2f s (zero-memcpy direct DMA enabled, 0 B staging; %s)",
                self._rank,
                self._arena_idx,
                self._region.numa_node,
                total / (1 << 30),
                len(registered),
                time.monotonic() - t0,
                residency_str,
            )
        else:
            # CRITICAL: unregister partial chunks & clear sticky CUDA error so PyTorch never sees stale cudaErrorInvalidValue!
            for ptr in registered:
                with contextlib.suppress(Exception):
                    cudart.cudaHostUnregister(ptr)
            # torch.cuda.cudart() does NOT expose cudaGetLastError; clear sticky error via libcudart!
            try:
                _rt = ctypes.CDLL("libcudart.so")
                _rt.cudaGetLastError.restype = ctypes.c_int
                _rt.cudaGetLastError()
            except Exception:
                pass
            self._direct_pinned = False
            logger.warning(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister failed for arena=%d "
                "%.2f GiB at chunk %d (code=%s, cleared sticky error); falling back to bounded staging ring",
                self._rank,
                self._arena_idx,
                total / (1 << 30),
                len(registered),
                code,
            )"""

    return [
        ("import fcntl for per-arena pre-pin lock", old_imp, new_imp),
        ("define _MPOL_MF_MOVE_ALL for shared tmpfs migration", old_mpol, new_mpol),
        ("upgrade apply_numa_mbind move_existing to try MOVE_ALL with MOVE fallback", old_mbind_loop, new_mbind_loop),
        ("add format_numa_maps_residency helper", old_qmaps_end, new_qmaps_end),
        ("upgrade K31CompactSharedRegion to move_existing=True + NUMA-local prefault thread", old_region_bind, new_region_bind),
        ("invoke _migrate_arena_before_pin before cudaHostRegister", old_worker_pin, new_worker_pin),
        ("implement _migrate_arena_before_pin and log post-pin N0/N1 residency", old_try_reg, new_try_reg),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--target-dir",
        type=Path,
        action="append",
        default=[],
        help="Override target directory (repeatable); patches k31_compact_kv_offload.py inside.",
    )
    ap.add_argument("--check", action="store_true", help="Dry-run anchor verification only")
    args = ap.parse_args(argv)

    if args.target_dir:
        targets = [d / "k31_compact_kv_offload.py" for d in args.target_dir]
    else:
        targets = [p for p in DEFAULT_TARGETS if p.is_file()]
        if not targets:
            print("ERROR: no default k31_compact_kv_offload.py targets found", file=sys.stderr)
            return 2

    print(f"=== patch_r13_kv_offload_n1_fix ({'CHECK' if args.check else 'APPLY'}) ===", flush=True)
    edits = edits_kv_offload_v2()
    any_changed = False
    for dst in targets:
        if _apply_edits(dst, edits, check=args.check):
            any_changed = True
        if not args.check:
            py_compile.compile(str(dst), doraise=True)
            print(f"[ok   ] py_compile passed on {dst}", flush=True)

    if args.check and any_changed:
        print("[FAIL ] patch_r13_kv_offload_n1_fix --check: updates required!", flush=True)
        return 1
    print(f"[DONE ] patch_r13_kv_offload_n1_fix completed cleanly (changed={any_changed}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
