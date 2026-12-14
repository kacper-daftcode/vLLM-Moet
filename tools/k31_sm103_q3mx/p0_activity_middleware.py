"""Self-contained NVL-OS Layer-1 Zone A P0 Activity SHM Middleware (`NVP0` ABI) for vLLM.

Mirrors `nvl_sdk.p0_activity.P0ActivityAsgiMiddleware` (`crates/nvl-trayd/src/rt_qos_loop.rs`).
Enabled only when `NVL_P0_ACTIVITY_SHM` is set (e.g. `/run/nvl-os/p0_activity.shm`).
Publishes `inflight_requests` and `phase` atomically upon HTTP request ingress (0.5-3.0 ms
before first CUDA kernel submission) without touching Layer-2 `last_gpu_launch_ns`/`launch_seq`.
"""

from __future__ import annotations

import mmap
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

P0_ACTIVITY_SHM_MAGIC = 0x4E565030
P0_ACTIVITY_SHM_VERSION = 1
P0_ACTIVITY_SHM_BYTES = 4096

PHASE_IDLE = 0
PHASE_DECODE = 1
PHASE_PREFILL = 2


class P0ActivityShmWriter:
    def __init__(self, path: str | Path, target_itl_us: int = 15_000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            str(self.path),
            os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0),
            0o644,
        )
        try:
            os.ftruncate(fd, P0_ACTIVITY_SHM_BYTES)
            self._mm = mmap.mmap(
                fd,
                P0_ACTIVITY_SHM_BYTES,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            os.close(fd)
        self._lock = threading.Lock()
        self._inflight = 0
        self._closed = False
        cur_magic = struct.unpack_from("<I", self._mm, 0x00)[0]
        if cur_magic != P0_ACTIVITY_SHM_MAGIC:
            self._mm[:64] = b"\x00" * 64
            struct.pack_into("<I", self._mm, 0x04, P0_ACTIVITY_SHM_VERSION)
            struct.pack_into("<I", self._mm, 0x00, P0_ACTIVITY_SHM_MAGIC)
        if target_itl_us > 0:
            struct.pack_into("<Q", self._mm, 0x20, int(target_itl_us))

    @staticmethod
    def _now_ns() -> int:
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC)

    def enter_request(self, phase: int = PHASE_PREFILL) -> int:
        with self._lock:
            if self._closed:
                return 0
            self._inflight += 1
            n = self._inflight
            struct.pack_into("<I", self._mm, 0x0C, int(phase))
            struct.pack_into("<I", self._mm, 0x08, n)
            struct.pack_into("<Q", self._mm, 0x28, self._now_ns())
            return n

    def leave_request(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            if self._inflight > 0:
                self._inflight -= 1
            n = self._inflight
            struct.pack_into("<I", self._mm, 0x08, n)
            if n == 0:
                struct.pack_into("<I", self._mm, 0x0C, PHASE_IDLE)
            struct.pack_into("<Q", self._mm, 0x28, self._now_ns())
            return n

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                try:
                    struct.pack_into("<I", self._mm, 0x08, 0)
                    struct.pack_into("<I", self._mm, 0x0C, PHASE_IDLE)
                    struct.pack_into("<Q", self._mm, 0x28, self._now_ns())
                except Exception:
                    pass
                self._mm.close()
                self._closed = True


class P0ActivityAsgiMiddleware:
    TRACKED_PREFIXES = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/generate")

    def __init__(self, app: Callable[..., Any], shm_path: str | Path, target_itl_us: int = 15_000) -> None:
        self.app = app
        self.writer: Optional[P0ActivityShmWriter] = None
        try:
            self.writer = P0ActivityShmWriter(shm_path, target_itl_us=target_itl_us)
        except Exception as exc:
            print(f"[nvl-p0-shm] WARNING disabled ({shm_path}): {exc}", flush=True)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if self.writer is None or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not any(path.startswith(pfx) for pfx in self.TRACKED_PREFIXES):
            await self.app(scope, receive, send)
            return
        self.writer.enter_request(phase=PHASE_PREFILL)
        try:
            await self.app(scope, receive, send)
        finally:
            self.writer.leave_request()
