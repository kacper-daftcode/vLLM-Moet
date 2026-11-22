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
