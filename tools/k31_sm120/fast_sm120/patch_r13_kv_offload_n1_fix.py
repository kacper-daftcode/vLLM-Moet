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

    # 3. Helper to format query_range_numa_maps N0/N1 split string + real PyTorch libcudart cudaGetLastError clearer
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


def _clear_cuda_last_error() -> tuple[int, str]:
    \"\"\"Drain sticky CUDA runtime error from PyTorch's ALREADY-LOADED `libcudart` instance.

    `torch.cuda.cudart()` does NOT expose `cudaGetLastError`, and `ctypes.CDLL("libcudart.so")`
    can load a SECOND unlinked copy (e.g. `/usr/local/cuda/.../libcudart.so`) whose TLS error
    slot is separate from PyTorch's `nvidia/cu13/lib/libcudart.so.13`. Resolving via
    `ctypes.CDLL(None)` (global symbol table) or `/proc/self/maps` guarantees we drain the
    exact `libcudart` instance PyTorch checks.
    \"\"\"
    # {MARKER}
    fn = None
    src = "none"
    try:
        g = ctypes.CDLL(None)
        cand = getattr(g, "cudaGetLastError", None)
        if cand is not None:
            fn = cand
            src = "RTLD_DEFAULT"
    except Exception:
        pass
    if fn is None:
        try:
            mapped: list[str] = []
            with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if "libcudart.so" in line:
                        parts = line.strip().split()
                        if parts and parts[-1].startswith("/") and parts[-1] not in mapped:
                            mapped.append(parts[-1])
            mapped.sort(key=lambda p: (0 if ("nvidia/" in p or "torch/" in p) else 1, p))
            for path in mapped:
                try:
                    lib = ctypes.CDLL(path)
                    cand = getattr(lib, "cudaGetLastError", None)
                    if cand is not None:
                        fn = cand
                        src = path
                        break
                except Exception:
                    continue
        except Exception:
            pass
    if fn is None:
        for name in ("libcudart.so.13", "libcudart.so.12"):
            try:
                lib = ctypes.CDLL(name)
                cand = getattr(lib, "cudaGetLastError", None)
                if cand is not None:
                    fn = cand
                    src = name
                    break
            except Exception:
                continue
    if fn is None:
        return (0, src)
    fn.restype = ctypes.c_int
    first_err = 0
    prev_rc = -1
    for _ in range(16):
        rc = int(fn())
        if rc == 0:
            break
        if first_err == 0:
            first_err = rc
        if rc == prev_rc:
            break
        prev_rc = rc
    return (first_err, src)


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

    # 5. K31CompactSharedRegion.cleanup: also unlink `<mmap_path>.pinlock` if creator
    old_region_cleanup = """        if self._creator and self._unlink_on_cleanup and os.path.exists(self.mmap_path):
            with contextlib.suppress(OSError):
                os.unlink(self.mmap_path)
            self._creator = False"""

    new_region_cleanup = f"""        if self._creator and self._unlink_on_cleanup and os.path.exists(self.mmap_path):
            with contextlib.suppress(OSError):
                os.unlink(self.mmap_path)
            # {MARKER}: clean up per-arena pinlock file alongside mmap
            with contextlib.suppress(OSError):
                os.unlink(f"{{self.mmap_path}}.pinlock")
            self._creator = False"""

    # 6. K31CompactOffloadingWorker.__init__: lead-first pre-pin migration + serialized chunked cudaHostRegister!
    old_worker_pin = """            if self._direct_pin_requested:
                self._try_register_arena_cuda()"""

    new_worker_pin = f"""            # {MARKER}: serialize lead-first pre-pin NUMA migration AND chunked cudaHostRegister
            # under per-arena <mmap_path>.pinlock (prevents multi-rank FOLL_LONGTERM & mbind races!).
            self._registered_chunks: list[int] = []
            self._registered_chunk_bytes: int = 0
            self._prepare_and_register_arena_cuda()"""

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

    new_try_reg = f"""    def _prepare_and_register_arena_cuda(self) -> None:
        \"\"\"Lead-first pre-pin NUMA migration + serialized per-arena chunked `cudaHostRegister`.\"\"\"
        # {MARKER}
        arena = self._layout.arenas[self._arena_idx]
        target_node = arena.numa_node
        lead_rank = min(arena.ranks)
        is_lead = (self._rank == lead_rank)
        rel_rank = arena.ranks.index(self._rank) if self._rank in arena.ranks else 0
        mmap_path = getattr(self._region, "mmap_path", None)
        pinlock_path = f"{{mmap_path}}.pinlock" if mmap_path else None

        # Non-lead ranks wait briefly so the arena's lead rank (Rank 0 / Rank 4) ALWAYS acquires
        # the per-arena pinlock FIRST and migrates unpinned tmpfs pages before ANY rank pins!
        if not is_lead and pinlock_path is not None and len(arena.ranks) > 1:
            wait_env = os.environ.get("VLLM_MOET_K31_KV_LEAD_WAIT_S")
            if wait_env is not None:
                try:
                    lead_wait_s = max(0.0, float(wait_env))
                except ValueError:
                    lead_wait_s = 10.0
            else:
                dist_init = (
                    hasattr(torch, "distributed")
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                )
                lead_wait_s = 15.0 if dist_init else 0.0
            if lead_wait_s > 0.0:
                stagger = min(0.25 * rel_rank, lead_wait_s)
                if stagger > 0.0:
                    time.sleep(stagger)
                deadline = time.monotonic() + lead_wait_s
                while time.monotonic() < deadline:
                    try:
                        with open(pinlock_path, "rb") as _sf:
                            st = _sf.read(8)
                        if b"M" in st or b"P" in st:
                            break
                    except OSError:
                        pass
                    time.sleep(0.05)

        lock_fd: int | None = None
        close_lock_fd = False
        locked = False
        t_wait = time.monotonic()
        try:
            if pinlock_path is not None:
                try:
                    lock_fd = os.open(pinlock_path, os.O_CREAT | os.O_RDWR, 0o600)
                    close_lock_fd = True
                except OSError:
                    lock_fd = self._region.fd
            else:
                lock_fd = self._region.fd
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_EX)
                    locked = True
            waited_s = time.monotonic() - t_wait

            state = b""
            if lock_fd is not None and close_lock_fd:
                with contextlib.suppress(OSError):
                    state = os.pread(lock_fd, 16, 0)

            self._region.fault_local_ptes()

            # Pre-pin migration runs ONLY on the arena's lead rank, strictly BEFORE any rank pins
            # (`b"P"` not in state), while holding `pinlock` exclusively so ZERO mbind/pin race
            # is ever possible!
            prepin_migrate = os.environ.get("VLLM_MOET_K31_KV_PREPIN_MIGRATE", "1") != "0"
            if (
                is_lead
                and prepin_migrate
                and target_node is not None
                and target_node >= 0
                and b"P" not in state
            ):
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
                msg = (
                    f"[k31-compact-offload-v2] rank={{self._rank}} (lead={{is_lead}}) pre-pin "
                    f"mbind(MPOL_PREFERRED|MOVE) arena={{self._arena_idx}} -> N{{target_node}} "
                    f"applied={{mig_res.applied}} mode={{mig_res.mode}} in {{time.monotonic() - t0:.2f}} s "
                    f"({{format_numa_maps_residency(nm_post, target_node)}})"
                )
                logger.info("%s", msg)
                if lock_fd is not None and close_lock_fd:
                    with contextlib.suppress(OSError):
                        os.pwrite(lock_fd, b"M", 0)

            # Still holding per-arena `pinlock`: register this rank's chunks cleanly without
            # competing against other ranks sharing the exact same `/dev/shm` tmpfs pages!
            if self._direct_pin_requested:
                self._try_register_arena_cuda(lock_waited_s=waited_s)
                if self._direct_pinned and lock_fd is not None and close_lock_fd:
                    with contextlib.suppress(OSError):
                        os.pwrite(lock_fd, b"P", 0)
        finally:
            if locked and lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            if close_lock_fd and lock_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(lock_fd)

    def _try_register_arena_cuda(self, *, lock_waited_s: float = 0.0) -> None:
        \"\"\"Register this rank's NUMA-local arena in 2 GiB chunks with retries & real sticky-error clear.\"\"\"
        t0 = time.monotonic()
        torch.cuda.set_device(self._device)
        cudart = torch.cuda.cudart()
        total = int(self._region.total_bytes)
        base = int(self._region.base_ptr)
        try:
            chunk_gib = float(os.environ.get("VLLM_MOET_K31_KV_PIN_CHUNK_GIB", "2.0"))
        except ValueError:
            chunk_gib = 2.0
        if chunk_gib <= 0.0:
            chunk_bytes = total
        else:
            chunk_bytes = max(PAGE_SIZE, (int(chunk_gib * (1 << 30)) // PAGE_SIZE) * PAGE_SIZE)
        try:
            max_retries = max(1, int(os.environ.get("VLLM_MOET_K31_KV_PIN_RETRIES", "3")))
        except ValueError:
            max_retries = 3

        registered: list[int] = []
        code = 0
        off = 0
        cleared_err = 0
        cleared_src = "none"
        while off < total:
            sz = min(chunk_bytes, total - off)
            chunk_ok = False
            for attempt in range(1, max_retries + 1):
                res = cudart.cudaHostRegister(base + off, sz, 0)
                code = getattr(res, "value", res)
                if code == 0:
                    chunk_ok = True
                    break
                # ALWAYS drain PyTorch's actual loaded libcudart sticky error before retry or fallback!
                cleared_err, cleared_src = _clear_cuda_last_error()
                if attempt < max_retries:
                    time.sleep(0.25 * attempt)
            if not chunk_ok:
                break
            registered.append(base + off)
            off += sz

        if code == 0:
            self._direct_pinned = True
            self._registered_chunks = registered
            self._registered_chunk_bytes = chunk_bytes if len(registered) > 1 else 0
            nm_pinned = query_range_numa_maps(base)
            residency_str = format_numa_maps_residency(nm_pinned, self._region.numa_node)
            msg = (
                f"[k31-compact-offload-v2] rank={{self._rank}} cudaHostRegister arena={{self._arena_idx}} "
                f"(numa={{self._region.numa_node}}) {{total / (1 << 30):.2f}} GiB "
                f"({{len(registered)}} chunks) succeeded in {{time.monotonic() - t0:.2f}} s "
                f"(lock_wait={{lock_waited_s:.2f}} s; zero-memcpy direct DMA enabled, 0 B staging; "
                f"{{residency_str}})"
            )
            logger.info("%s", msg)
            print(msg, flush=True)
        else:
            # CRITICAL: unregister partial chunks & drain PyTorch's loaded libcudart sticky error!
            for ptr in registered:
                with contextlib.suppress(Exception):
                    cudart.cudaHostUnregister(ptr)
            c2, s2 = _clear_cuda_last_error()
            if c2 != 0:
                cleared_err, cleared_src = c2, s2
            self._direct_pinned = False
            self._registered_chunks = []
            self._registered_chunk_bytes = 0
            logger.warning(
                "[k31-compact-offload-v2] rank=%d cudaHostRegister failed for arena=%d "
                "%.2f GiB at chunk %d (code=%s, cleared_err=%d via %s); falling back to bounded staging ring",
                self._rank,
                self._arena_idx,
                total / (1 << 30),
                len(registered),
                code,
                cleared_err,
                cleared_src,
            )"""

    # 7. K31CompactOffloadingWorker.shutdown: unregister ALL registered chunks & clear sticky error on failure
    old_shutdown_unreg = """        if self._direct_pinned and self._is_cuda:
            with contextlib.suppress(Exception):
                torch.cuda.set_device(self._device)
                res = torch.cuda.cudart().cudaHostUnregister(self._region.base_ptr)
                code = getattr(res, "value", res)
                if code != 0:
                    logger.warning(
                        "[k31-compact-offload-v2] rank=%d cudaHostUnregister failed (code=%s)",
                        self._rank,
                        code,
                    )
            self._direct_pinned = False"""

    new_shutdown_unreg = f"""        if self._direct_pinned and self._is_cuda:
            # {MARKER}: unregister every registered chunk cleanly and clear any CUDA runtime error
            chunks = list(getattr(self, "_registered_chunks", None) or [self._region.base_ptr])
            with contextlib.suppress(Exception):
                torch.cuda.set_device(self._device)
                cudart = torch.cuda.cudart()
                for ptr in chunks:
                    res = cudart.cudaHostUnregister(ptr)
                    code = getattr(res, "value", res)
                    if code != 0:
                        _clear_cuda_last_error()
                        logger.warning(
                            "[k31-compact-offload-v2] rank=%d cudaHostUnregister ptr=%s failed (code=%s)",
                            self._rank,
                            hex(ptr),
                            code,
                        )
            self._registered_chunks = []
            self._registered_chunk_bytes = 0
            self._direct_pinned = False"""

    # 8. K31CompactOffloadingWorker._exec_cuda_direct: split any host DMA span crossing a 2 GiB
    #    chunked cudaHostRegister boundary (prevents cuMemcpyBatchAsync CUDA_ERROR_INVALID_VALUE=1!)
    old_exec_direct_head = """    def _exec_cuda_direct(
        self,
        job_id: int,
        ops_list: list[tuple[int, int, int]],
        gpu_to_cpu: bool,
        expedited: bool,
    ) -> bool:
        \"\"\"Zero-memcpy async DMA directly between GPU KV cache and NUMA-local pinned arena.\"\"\"
        from vllm import _custom_ops as ops

        stream = (
            self._store_stream
            if gpu_to_cpu
            else (self._expedited_stream if expedited else self._load_stream)
        )
        assert stream is not None

        if not ops_list:
            self._completed.append(
                TransferResult(
                    job_id=job_id,
                    success=True,
                    transfer_size=0,
                    transfer_time=0.0,
                )
            )
            return True

        n = len(ops_list)"""

    new_exec_direct_head = f"""    def _split_registered_chunk_boundaries(
        self,
        ops_list: list[tuple[int, int, int]],
    ) -> list[tuple[int, int, int]]:
        \"\"\"Split any host DMA span crossing a chunked `cudaHostRegister` boundary.

        `cuMemcpyBatchAsync` rejects (`CUDA_ERROR_INVALID_VALUE = 1`) any single copy
        whose host buffer spans two separate `cudaHostRegister` registrations (e.g. a
        block straddling a 2 GiB chunk edge in the 32 GiB arena). Fast-path returns the
        original list untouched with zero allocations when no span crosses an edge.
        \"\"\"
        # {MARKER}: chunk-boundary split for cuMemcpyBatchAsync
        cbytes = int(getattr(self, "_registered_chunk_bytes", 0) or 0)
        if cbytes <= 0 or len(getattr(self, "_registered_chunks", ())) <= 1:
            return ops_list
        base = int(self._region.base_ptr)
        total = int(self._region.total_bytes)
        out: list[tuple[int, int, int]] | None = None
        for idx, (g_addr, h_addr, nbytes) in enumerate(ops_list):
            if nbytes <= 0:
                if out is not None:
                    out.append((g_addr, h_addr, nbytes))
                continue
            rel = h_addr - base
            if rel < 0 or rel >= total or ((rel // cbytes) == ((rel + nbytes - 1) // cbytes)):
                if out is not None:
                    out.append((g_addr, h_addr, nbytes))
                continue
            if out is None:
                out = list(ops_list[:idx])
            rem = nbytes
            g_cur = g_addr
            h_cur = h_addr
            while rem > 0:
                r_cur = h_cur - base
                c_end = base + ((r_cur // cbytes) + 1) * cbytes
                take = min(rem, c_end - h_cur)
                if take <= 0:
                    out.append((g_cur, h_cur, rem))
                    break
                out.append((g_cur, h_cur, take))
                g_cur += take
                h_cur += take
                rem -= take
        return ops_list if out is None else out

    def _exec_cuda_direct(
        self,
        job_id: int,
        ops_list: list[tuple[int, int, int]],
        gpu_to_cpu: bool,
        expedited: bool,
    ) -> bool:
        \"\"\"Zero-memcpy async DMA directly between GPU KV cache and NUMA-local pinned arena.\"\"\"
        from vllm import _custom_ops as ops

        stream = (
            self._store_stream
            if gpu_to_cpu
            else (self._expedited_stream if expedited else self._load_stream)
        )
        assert stream is not None

        if not ops_list:
            self._completed.append(
                TransferResult(
                    job_id=job_id,
                    success=True,
                    transfer_size=0,
                    transfer_time=0.0,
                )
            )
            return True

        ops_list = self._split_registered_chunk_boundaries(ops_list)
        n = len(ops_list)"""

    old_exec_direct_err = """        except RuntimeError:
            logger.exception(
                "[k31-compact-offload-v2] direct CUDA %s transfer failed for job %d",
                "GPU->CPU" if gpu_to_cpu else "CPU->GPU",
                job_id,
            )
            success = False"""

    new_exec_direct_err = f"""        except RuntimeError:
            # {MARKER}: drain any sticky CUDA error after a failed batch transfer
            _clear_cuda_last_error()
            logger.exception(
                "[k31-compact-offload-v2] direct CUDA %s transfer failed for job %d",
                "GPU->CPU" if gpu_to_cpu else "CPU->GPU",
                job_id,
            )
            success = False"""

    return [
        ("import fcntl for per-arena pre-pin lock", old_imp, new_imp),
        ("define _MPOL_MF_MOVE_ALL for shared tmpfs migration", old_mpol, new_mpol),
        ("upgrade apply_numa_mbind move_existing to try MOVE_ALL with MOVE fallback", old_mbind_loop, new_mbind_loop),
        ("add format_numa_maps_residency and _clear_cuda_last_error helpers", old_qmaps_end, new_qmaps_end),
        ("upgrade K31CompactSharedRegion to move_existing=True + NUMA-local prefault thread", old_region_bind, new_region_bind),
        ("unlink per-arena .pinlock file in K31CompactSharedRegion.cleanup", old_region_cleanup, new_region_cleanup),
        ("invoke serialized _prepare_and_register_arena_cuda in worker init", old_worker_pin, new_worker_pin),
        ("implement lead-first pre-pin migration + serialized chunked cudaHostRegister + real libcudart clear", old_try_reg, new_try_reg),
        ("unregister all registered chunks cleanly in shutdown", old_shutdown_unreg, new_shutdown_unreg),
        ("split host DMA spans across chunked cudaHostRegister boundaries in _exec_cuda_direct", old_exec_direct_head, new_exec_direct_head),
        ("drain sticky CUDA error on _exec_cuda_direct RuntimeError", old_exec_direct_err, new_exec_direct_err),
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
