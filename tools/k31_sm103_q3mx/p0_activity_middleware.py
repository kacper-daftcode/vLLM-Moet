"""Self-contained NVL-OS Layer-1 Zone A P0 Activity SHM Middleware (`NVP0` ABI) for vLLM.

Mirrors `nvl_sdk.p0_activity.P0ActivityAsgiMiddleware` (`crates/nvl-trayd/src/rt_qos_loop.rs`).
Enabled only when `NVL_P0_ACTIVITY_SHM` is set (e.g. `/run/nvl-os/p0_activity.shm`).
Publishes `inflight_requests`, `phase` (`PREFILL` -> `DECODE` on first SSE body chunk -> `IDLE`),
and live streaming `p99_itl_us` (`_pad = 1` Layer-1 source flag) without touching Layer-2
`last_gpu_launch_ns`/`launch_seq`.
"""

from __future__ import annotations

import math
import mmap
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

P0_ACTIVITY_SHM_MAGIC = 0x4E565030
P0_ACTIVITY_SHM_VERSION = 1
P0_ACTIVITY_SHM_BYTES = 4096

PHASE_IDLE = 0
PHASE_DECODE = 1
PHASE_PREFILL = 2

ITL_SOURCE_LAYER1 = 1

_OFF_MAGIC = 0x00
_OFF_VERSION = 0x04
_OFF_INFLIGHT = 0x08
_OFF_PHASE = 0x0C
_OFF_LAST_GPU_LAUNCH_NS = 0x10
_OFF_P99_ITL_US = 0x18
_OFF_TARGET_ITL_US = 0x20
_OFF_UPDATED_NS = 0x28
_OFF_LAUNCH_SEQ = 0x30
_OFF_PAD = 0x38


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
        cur_magic = struct.unpack_from("<I", self._mm, _OFF_MAGIC)[0]
        if cur_magic != P0_ACTIVITY_SHM_MAGIC:
            self._mm[:64] = b"\x00" * 64
            struct.pack_into("<I", self._mm, _OFF_VERSION, P0_ACTIVITY_SHM_VERSION)
            struct.pack_into("<I", self._mm, _OFF_MAGIC, P0_ACTIVITY_SHM_MAGIC)
        if target_itl_us > 0:
            struct.pack_into("<Q", self._mm, _OFF_TARGET_ITL_US, int(target_itl_us))

    @staticmethod
    def _now_ns() -> int:
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC)

    def enter_request(self, phase: int = PHASE_PREFILL) -> int:
        with self._lock:
            if self._closed:
                return 0
            self._inflight += 1
            n = self._inflight
            struct.pack_into("<I", self._mm, _OFF_PHASE, int(phase))
            struct.pack_into("<I", self._mm, _OFF_INFLIGHT, n)
            struct.pack_into("<Q", self._mm, _OFF_UPDATED_NS, self._now_ns())
            return n

    def leave_request(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            if self._inflight > 0:
                self._inflight -= 1
            n = self._inflight
            struct.pack_into("<I", self._mm, _OFF_INFLIGHT, n)
            if n == 0:
                struct.pack_into("<I", self._mm, _OFF_PHASE, PHASE_IDLE)
            struct.pack_into("<Q", self._mm, _OFF_UPDATED_NS, self._now_ns())
            return n

    def set_phase_if_active(self, phase: int) -> None:
        with self._lock:
            if self._closed or self._inflight <= 0:
                return
            struct.pack_into("<I", self._mm, _OFF_PHASE, int(phase))
            struct.pack_into("<Q", self._mm, _OFF_UPDATED_NS, self._now_ns())

    def report_itl(self, p99_itl_us: int, target_itl_us: Optional[int] = None) -> None:
        with self._lock:
            if self._closed:
                return
            if target_itl_us is not None:
                struct.pack_into("<Q", self._mm, _OFF_TARGET_ITL_US, max(0, int(target_itl_us)))
            struct.pack_into("<Q", self._mm, _OFF_P99_ITL_US, max(0, int(p99_itl_us)))
            struct.pack_into("<Q", self._mm, _OFF_PAD, ITL_SOURCE_LAYER1)
            struct.pack_into("<Q", self._mm, _OFF_UPDATED_NS, self._now_ns())

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                try:
                    struct.pack_into("<I", self._mm, _OFF_INFLIGHT, 0)
                    struct.pack_into("<I", self._mm, _OFF_PHASE, PHASE_IDLE)
                    struct.pack_into("<Q", self._mm, _OFF_UPDATED_NS, self._now_ns())
                except Exception:
                    pass
                self._mm.close()
                self._closed = True


DEFAULT_MIN_ITL_US = 500
DEFAULT_MAX_ITL_US = 250_000


def _is_decode_sse_body(body: Any) -> bool:
    if not body:
        return False
    raw = bytes(body) if not isinstance(body, (bytes, bytearray)) else body
    stripped = raw.lstrip()
    if not stripped or stripped.startswith(b":"):
        return False
    if b"data: [DONE]" in stripped or b"data:[DONE]" in stripped:
        return False
    return True


class P0ActivityAsgiMiddleware:
    TRACKED_PREFIXES = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/generate")

    def __init__(
        self,
        app: Callable[..., Any],
        shm_path: str | Path,
        target_itl_us: int = 15_000,
        *,
        min_itl_us: int = DEFAULT_MIN_ITL_US,
        max_itl_us: int = DEFAULT_MAX_ITL_US,
    ) -> None:
        self.app = app
        self.writer: Optional[P0ActivityShmWriter] = None
        self._min_itl_us = max(1, int(min_itl_us))
        self._max_itl_us = max(self._min_itl_us, int(max_itl_us))
        self._itl_lock = threading.Lock()
        self._itl_samples: deque[int] = deque(maxlen=128)
        self._itl_sample_count: int = 0
        self._last_itl_publish_ns: int = 0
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

        writer = self.writer
        prev_chunk_ns: Optional[int] = None

        async def wrapped_send(message: dict[str, Any]) -> None:
            nonlocal prev_chunk_ns
            if (
                isinstance(message, dict)
                and message.get("type") == "http.response.body"
                and _is_decode_sse_body(message.get("body"))
            ):
                now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                if prev_chunk_ns is None:
                    prev_chunk_ns = now
                    writer.set_phase_if_active(PHASE_DECODE)
                else:
                    dt_us = (now - prev_chunk_ns) // 1000
                    prev_chunk_ns = now
                    if self._min_itl_us <= dt_us <= self._max_itl_us:
                        samples_copy: Optional[list[int]] = None
                        with self._itl_lock:
                            self._itl_samples.append(dt_us)
                            self._itl_sample_count += 1
                            if (
                                now - self._last_itl_publish_ns >= 50_000_000
                                or self._itl_sample_count % 8 == 0
                            ):
                                self._last_itl_publish_ns = now
                                samples_copy = list(self._itl_samples)
                        if samples_copy:
                            samples_copy.sort()
                            n = len(samples_copy)
                            idx = min(n - 1, max(0, math.ceil(0.99 * n) - 1))
                            writer.report_itl(samples_copy[idx])
            if send is not None:
                await send(message)

        writer.enter_request(phase=PHASE_PREFILL)
        try:
            await self.app(scope, receive, wrapped_send)
        finally:
            writer.leave_request()
