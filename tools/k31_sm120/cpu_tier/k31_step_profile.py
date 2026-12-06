"""Where a serving step of the hybrid spends its time, by module class. Opt-in (the tier's PROFILE=1): every module
call is bracketed by a device synchronisation, which slows the step down - a few per cent for a prefill fragment,
much more for a one-token step - so a profiled session's speeds are not the server's speeds.

A step is the interval between the runner's before/after hooks. Inside it every nn.Module call and every
tensor-parallel all_reduce is a frame; a frame's own time is its time minus the time of the frames inside it. The
tier adds frames of its own (the planned run on the resident experts, staging, the extra runs). After a step that
had a MoE call of at least `min_tokens` tokens one line is logged: the step's time and the frames with the largest
own time, summed by name. With `decode_every` > 0 the steps below `min_tokens` (decode: they must run eagerly, a
replayed CUDA graph calls no module) are summed too and one line per `decode_every` of them gives their mean.
"""
from __future__ import annotations

import time

import torch


class StepProfile:
    def __init__(self, log, min_tokens: int = 9, top: int = 18, max_reports: int = 60, decode_every: int = 0):
        self.log, self.min_tokens, self.top, self.max_reports = log, min_tokens, top, max_reports
        self.decode_every = decode_every
        self.dec_own: dict = {}        # decode steps since the last line: own time by frame, calls, steps, seconds
        self.dec_calls: dict = {}
        self.dec_steps, self.dec_total, self.dec_reports = 0, 0.0, 0
        self.on = False
        self.stack: list = []          # [name, entered at, seconds in inner frames]
        self.own: dict = {}
        self.calls: dict = {}
        self.tokens = 0
        self.reports = 0

    # -- frames ---------------------------------------------------------------------------------------------
    @staticmethod
    def _now() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    def enter(self, name: str) -> None:
        if self.on:
            self.stack.append([name, self._now(), 0.0])

    def exit(self) -> None:
        if not self.on or not self.stack:
            return
        name, t0, inner = self.stack.pop()
        dt = self._now() - t0
        self.own[name] = self.own.get(name, 0.0) + dt - inner
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.stack:
            self.stack[-1][2] += dt

    def note_tokens(self, tokens: int) -> None:
        self.tokens = max(self.tokens, int(tokens))

    # -- the step -------------------------------------------------------------------------------------------
    def begin(self) -> None:
        self.stack.clear()
        self.own.clear()
        self.calls.clear()
        self.tokens = 0
        self.on = True
        self.enter("(outside modules)")

    def end(self) -> None:
        if not self.on:
            return
        while len(self.stack) > 1:      # a frame left open by an exception
            self.exit()
        total = self._now() - self.stack[0][1]
        self.exit()
        self.on = False
        if 0 < self.tokens < self.min_tokens and self.decode_every > 0:
            self._decode_step(total)
            return
        if self.tokens < self.min_tokens or self.reports >= self.max_reports:
            return
        self.reports += 1
        rows = sorted(self.own.items(), key=lambda kv: -kv[1])
        shown = ", ".join(f"{name} {1e3 * s:.0f} ms ({100 * s / total:.1f} %, {self.calls[name]} calls)" for name, s in rows[:self.top])
        rest = sum(s for _, s in rows[self.top:])
        self.log(f"profile: step with a {self.tokens}-token MoE call: {total:.3f} s = {1e3 * total / self.tokens:.3f} ms per token; own time "
                 f"by frame: {shown}; {len(rows) - min(len(rows), self.top)} more frames {1e3 * rest:.0f} ms")

    def _decode_step(self, total: float) -> None:
        for name, sec in self.own.items():
            self.dec_own[name] = self.dec_own.get(name, 0.0) + sec
            self.dec_calls[name] = self.dec_calls.get(name, 0) + self.calls[name]
        self.dec_steps += 1
        self.dec_total += total
        if self.dec_steps < self.decode_every:
            return
        n, tot = self.dec_steps, self.dec_total
        if self.dec_reports < self.max_reports:
            self.dec_reports += 1
            rows = sorted(self.dec_own.items(), key=lambda kv: -kv[1])
            shown = ", ".join(f"{name} {1e3 * sec / n:.2f} ms ({100 * sec / tot:.1f} %, {self.dec_calls[name] / n:.0f} calls)"
                              for name, sec in rows[:self.top])
            rest = sum(sec for _, sec in rows[self.top:])
            self.log(f"profile: {n} decode steps (eager, a device synchronisation around every frame): {1e3 * tot / n:.2f} ms per step; "
                     f"own time per step by frame: {shown}; {len(rows) - min(len(rows), self.top)} more frames {1e3 * rest / n:.2f} ms")
        self.dec_own.clear()
        self.dec_calls.clear()
        self.dec_steps, self.dec_total = 0, 0.0

    # -- installation ---------------------------------------------------------------------------------------
    def install(self) -> None:
        from torch.nn.modules import module as M

        def pre(module, args):
            if self.on:
                self.enter(type(module).__name__)

        def post(module, args, output):
            if self.on:
                self.exit()

        M.register_module_forward_pre_hook(pre)
        M.register_module_forward_hook(post, always_call=True)
        try:
            from vllm.distributed.parallel_state import GroupCoordinator
        except Exception as ex:  # noqa: BLE001 - the profile then counts the all_reduce in the module that calls it
            self.log(f"profile: all_reduce not wrapped ({type(ex).__name__}: {ex})")
            return
        original = GroupCoordinator.all_reduce
        prof = self

        def all_reduce(group, input_):
            if not prof.on:
                return original(group, input_)
            prof.enter("all_reduce")
            try:
                return original(group, input_)
            finally:
                prof.exit()

        GroupCoordinator.all_reduce = all_reduce
        self.log("profile: module calls and all_reduce are timed with a device synchronisation each (speeds of this session are "
                 "not the server's speeds)")


class KernelWindow:
    """One window of serving steps under torch.profiler: the device's kernels by name, also those a replayed CUDA
    graph launches (which the frames above cannot see). `after` steps pass first, then `steps` steps are recorded and
    one table is logged: per kernel name the launches per step, the mean duration and the device time per step.
    The device time is what the kernels ran, not the step's wall time: gaps between kernels (launch latency, the
    wait for the host tier is a kernel of its own) are the difference to the step time, which is logged with it."""

    def __init__(self, log, after: int, steps: int, top: int = 70):
        self.log, self.after, self.steps, self.top = log, after, steps, top
        self.seen = 0
        self.prof = None
        self.t0 = 0.0
        self.done = False

    def before_step(self) -> None:
        if self.done or self.prof is not None:
            return
        self.seen += 1
        if self.seen <= self.after:
            return
        import torch.profiler as TP

        torch.cuda.synchronize()
        try:
            self.prof = TP.profile(activities=[TP.ProfilerActivity.CPU, TP.ProfilerActivity.CUDA])
            self.prof.start()
        except Exception as ex:  # noqa: BLE001 - a profiler that cannot start must not take the server down
            self.log(f"kernel window: torch.profiler did not start ({type(ex).__name__}: {ex})")
            self.prof, self.done = None, True
            return
        self.t0 = time.perf_counter()
        self.left = self.steps

    def after_step(self) -> None:
        if self.prof is None:
            return
        self.left -= 1
        if self.left > 0:
            return
        torch.cuda.synchronize()
        wall = time.perf_counter() - self.t0
        prof, self.prof, self.done = self.prof, None, True
        try:
            prof.stop()
            self.report(prof.key_averages(), wall)
        except Exception as ex:  # noqa: BLE001
            self.log(f"kernel window: no table ({type(ex).__name__}: {ex})")
            return
        try:
            self.report_streams(prof.events(), wall)
        except Exception as ex:  # noqa: BLE001
            self.log(f"kernel window: no per-stream table ({type(ex).__name__}: {ex})")

    def report(self, averages, wall: float) -> None:
        rows = []
        for e in averages:
            dev = getattr(e, "self_device_time_total", None)
            if dev is None:
                dev = getattr(e, "self_cuda_time_total", 0)
            if dev and "cuda" in str(getattr(e, "device_type", "")).lower():
                rows.append((str(e.key), int(e.count), float(dev)))
        rows.sort(key=lambda r: -r[2])
        total = sum(r[2] for r in rows)
        n = self.steps
        self.log(f"kernel window: {n} steps, {1e3 * wall / n:.2f} ms per step; device kernels {total / n / 1e3:.2f} ms per step in "
                 f"{sum(r[1] for r in rows) / n:.0f} launches per step, {len(rows)} kernel names; the {min(self.top, len(rows))} largest:")
        for name, count, dev in rows[:self.top]:
            self.log(f"kernel window:   {dev / n / 1e3:7.3f} ms per step  {count / n:7.1f} launches per step  {dev / count:8.1f} us each  {name[:150]}")

    def report_streams(self, events, wall: float) -> None:
        """Per device stream of the window: the kernels' time, and the idle time between consecutive kernels split by
        the length of the gap - short gaps are launch latency (a replayed graph launches the next node when the
        previous one ends), long ones are a stream waiting for another stream or for the host."""
        streams: dict = {}
        for e in events:
            if "cuda" not in str(getattr(e, "device_type", "")).lower():
                continue
            tr = getattr(e, "time_range", None)
            if tr is None or tr.end <= tr.start:
                continue
            streams.setdefault(getattr(e, "device_resource_id", None), []).append((float(tr.start), float(tr.end), str(e.name)))
        n = self.steps
        edges = (2.0, 5.0, 20.0, 100.0)
        for sid, ev in sorted(streams.items(), key=lambda kv: -len(kv[1])):
            ev.sort()
            busy = sum(b - a for a, b, _ in ev)
            bins = [[0, 0.0] for _ in range(len(edges) + 1)]
            end, after = ev[0][1], {}
            for (a, b, _), (_, _, prev) in zip(ev[1:], ev[:-1]):
                gap = a - end
                if gap > 0:
                    i = sum(gap >= x for x in edges)
                    bins[i][0] += 1
                    bins[i][1] += gap
                    if gap < edges[2]:
                        k = after.setdefault(prev[:60], [0, 0.0])
                        k[0] += 1
                        k[1] += gap
                end = max(end, b)
            labels = [f"< {edges[0]:g} us"] + [f"{lo:g}-{hi:g} us" for lo, hi in zip(edges, edges[1:])] + [f">= {edges[-1]:g} us"]
            gaps = "; ".join(f"{lab}: {c / n:.0f} gaps, {t / n / 1e3:.3f} ms" for lab, (c, t) in zip(labels, bins))
            self.log(f"kernel window: stream {sid}: {len(ev) / n:.0f} kernels per step, {busy / n / 1e3:.2f} ms of kernels per step, "
                     f"span {(ev[-1][1] - ev[0][0]) / n / 1e3:.2f} ms per step; idle between kernels per step by gap length: {gaps}")
            worst = sorted(after.items(), key=lambda kv: -kv[1][1])[:6]
            if worst:
                self.log("kernel window: stream " + str(sid) + ": short gaps (< 20 us) by the kernel before them: "
                         + "; ".join(f"{name}: {c / n:.0f} x {t / c:.1f} us" for name, (c, t) in worst))
