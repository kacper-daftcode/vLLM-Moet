"""The host build of cpu_tier_cuda.cu (cuda_host_emu.py) as a test tool: does it build what it says, and does it
refuse what the GPU build refuses. No GPU; needs torch, a C++20 compiler and ninja.

    python3 test_cuda_host_emu.py [--tp 8]

  1. The generator on the source as it is: the launches it rewrites and which of them get barriers. On a source
     changed in a way its substitution list does not know - one more launch, a launch on another stream, one more
     PTX statement, one more device check - it must raise instead of building something else.
  2. The extension built for the host has the GPU build's functions and the host library's mailbox sizes.
  3. The argument checks are the source's own (only `is_cuda` became `is_cpu`): calls the GPU build refuses are
     refused here - wrong dtypes, a routing that is not contiguous, too many tokens, a route buffer of another
     width, a pool that is not [slots, bytes per slot], a staging of the wrong size, an expert beyond the slot
     table - and the same calls with the right arguments are accepted.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "cpu_moe"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=8)
    args = ap.parse_args()
    import b12x_layout as BL
    import cuda_host_emu as E
    from cpu_tier import host_lib

    ok = True
    # ---- 1. the generator ---------------------------------------------------------------------------------------
    src = open(E.SOURCE).read()
    out = E.host_source(src)
    launches = E.LAUNCH.findall(src)
    with_barriers = sorted(name for name, _, _ in launches if "__syncthreads" in E.kernel_body(src, name))
    print(f"1. generator: {len(launches)} launches rewritten ({', '.join(name for name, _, _ in launches)}); with barriers: "
          f"{', '.join(with_barriers)}; {len(out.splitlines())} lines from {len(src.splitlines())}", flush=True)
    ok &= len(launches) == E.LAUNCHES and with_barriers == ["publish_kernel", "wait_inject_kernel"]
    marker = "void step_begin(torch::Tensor step_dev) {\n"
    assert src.count(marker) == 1
    launch = "step_begin_kernel<<<1, 32, 0, c10::cuda::getCurrentCUDAStream()>>>"
    changed = {
        "one more launch": src.replace(marker, marker + f"    {launch}(step_dev.data_ptr<int>());\n"),
        "a launch on another stream": src.replace(launch, "step_begin_kernel<<<1, 32, 0, other_stream>>>"),
        "one more PTX statement": src.replace(marker, marker + '    asm volatile("nop;");\n'),
        "one more device check": src.replace(marker, marker + "    TORCH_CHECK(step_dev.is_cuda());\n"),
        "a kernel renamed at its launch": src.replace("publish_kernel<<<", "publish2_kernel<<<"),
    }
    refused = []
    for what, text in changed.items():
        assert text != src, what
        try:
            E.host_source(text)
        except RuntimeError:
            refused.append(what)
    print(f"   changed sources refused: {len(refused)} of {len(changed)}"
          + ("" if len(refused) == len(changed) else f" (accepted: {sorted(set(changed) - set(refused))})"), flush=True)
    ok &= len(refused) == len(changed)

    # ---- 2. the build -------------------------------------------------------------------------------------------
    H = host_lib(args.tp)
    ext = E.host_ext(args.tp)
    names = ("alloc_mapped", "alloc_pinned", "host_register", "host_unregister", "host_view", "free_mapped", "device_ptr",
             "step_begin", "publish", "wait_inject", "repack_record", "table_write", "promote_batch", "repack_batch",
             "stage_records", "request_bytes", "ack_bytes", "staging_bytes")
    missing = [n for n in names if not hasattr(ext, n)]
    sizes = (ext.request_bytes(), ext.ack_bytes(), ext.staging_bytes())
    want = (H.lib.cpu_tier_request_bytes(), H.lib.cpu_tier_ack_bytes(), H.lib.cpu_tier_staging_bytes())
    print(f"2. host build TP{args.tp}: functions missing: {missing or 'none'}; mailbox sizes {sizes} (the host library: {want})",
          flush=True)
    ok &= not missing and sizes == want

    # ---- 3. the argument checks ---------------------------------------------------------------------------------
    HID, TOPK, REC, ir = H.HID, 16, H.RECORD_BYTES, BL.INTER // args.tp
    tab = BL.tables(args.tp)
    lay = [torch.from_numpy(tab[n]) for n in BL.NAMES]
    per_slot = dict(w13=2 * ir * (HID // 2), w13s=2 * ir * (HID // 32), w2=HID * (ir // 2), w2s=HID * (ir // 32))   # bytes
    R, n_exp = 3, 40
    pool = [torch.zeros(R, per_slot[n] // 4, dtype=torch.int32) for n in BL.NAMES]
    pool_3d = [pool[0].view(R, -1, 4)] + pool[1:]   # the same storage, but not [slots, words per slot]
    slot_table = torch.full((n_exp,), -1, dtype=torch.int32)
    records = torch.zeros(2, REC, dtype=torch.uint8)
    ptrs = [records[i].data_ptr() for i in range(2)]
    staging2 = torch.zeros(2, REC, dtype=torch.uint8)
    staging1 = torch.zeros(REC, dtype=torch.uint8)
    T = 2
    ids = torch.zeros(T, TOPK, dtype=torch.int32)
    wts = torch.zeros(T, TOPK, dtype=torch.float32)
    remapped = torch.zeros(T, TOPK, dtype=torch.int32)
    a_values = torch.zeros(T, HID, dtype=torch.uint8)
    a_scales = torch.zeros(T, HID // 32, dtype=torch.uint8)
    seq = torch.zeros(1, dtype=torch.int32)
    req, ack, stg, err = (ext.alloc_mapped(n) for n in (sizes[0], sizes[1], sizes[2], 64))
    route = torch.zeros(T * TOPK, HID, dtype=torch.bfloat16)
    wide = torch.zeros(T, 2 * TOPK, dtype=torch.int32)

    def publish(**kw):
        a = dict(ids=ids, wts=wts, table=slot_table, remapped=remapped, values=a_values, scales=a_scales, n=T)
        a.update(kw)
        ext.publish(req, seq, a["ids"], a["wts"], a["table"], a["remapped"], a["values"], a["scales"], a["n"])

    def wait(r):
        # the request above was never answered: the wait times out at once (1 ns) and arms the error word
        ext.wait_inject(ack, req, stg, seq, r, err, 1)

    good = {
        "publish": lambda: publish(),
        "wait_inject": lambda: wait(route),
        "stage_records": lambda: ext.stage_records(staging2, ptrs),
        "repack_batch": lambda: ext.repack_batch(staging2, *lay, *pool, [2, 0]),
        "repack_record": lambda: ext.repack_record(staging1, *lay, *pool, 1),
        "promote_batch": lambda: ext.promote_batch(staging1, *lay, *pool, slot_table, [ptrs[0]], [5], [1]),
        "table_write": lambda: ext.table_write(slot_table, [5, 6], [-1, 2]),
    }
    bad = {
        "publish: int64 ids": lambda: publish(ids=ids.long()),
        "publish: float64 weights": lambda: publish(wts=wts.double()),
        "publish: ids not contiguous": lambda: publish(ids=wide[:, ::2]),
        "publish: remapped not int32": lambda: publish(remapped=remapped.long()),
        "publish: activations not uint8": lambda: publish(values=a_values.to(torch.int8)),
        "publish: more tokens than the mailbox holds": lambda: publish(n=H.MAX_TOKENS + 1),
        "publish: 1-D ids": lambda: publish(ids=ids.reshape(-1)),
        "wait_inject: route not bf16": lambda: wait(route.float()),
        "wait_inject: route of another width": lambda: wait(torch.zeros(T * TOPK, HID // 2, dtype=torch.bfloat16)),
        "wait_inject: 1-D route": lambda: wait(route.reshape(-1)),
        "stage_records: more records than staging rows": lambda: ext.stage_records(staging2, ptrs + ptrs),
        "stage_records: 1-D staging": lambda: ext.stage_records(staging1, ptrs[:1]),
        "repack_batch: a pool that is not [slots, bytes per slot]": lambda: ext.repack_batch(staging2, *lay, *pool_3d, [2, 0]),
        "repack_batch: a slot beyond the pool": lambda: ext.repack_batch(staging2, *lay, *pool, [R, 0]),
        "repack_batch: more slots than staged records": lambda: ext.repack_batch(staging2, *lay, *pool, [0, 1, 2]),
        "repack_record: a table of another geometry": lambda: ext.repack_record(staging1, lay[0][:-8], *lay[1:], *pool, 1),
        "promote_batch: a staging of two records":
            lambda: ext.promote_batch(staging2, *lay, *pool, slot_table, [ptrs[0]], [5], [1]),
        "promote_batch: lists of different lengths":
            lambda: ext.promote_batch(staging1, *lay, *pool, slot_table, [ptrs[0]], [5, 6], [1]),
        "table_write: an expert beyond the table": lambda: ext.table_write(slot_table, [n_exp], [0]),
        "table_write: an int64 table": lambda: ext.table_write(slot_table.long(), [5], [0]),
    }
    accepted_good, wrongly_refused = 0, []
    for name, call in good.items():
        try:
            call()
            accepted_good += 1
        except Exception as ex:  # noqa: BLE001 - whatever the binding raises is the result
            wrongly_refused.append(f"{name}: {str(ex).splitlines()[0][:120]}")
    refused_bad, wrongly_accepted = 0, []
    for name, call in bad.items():
        try:
            call()
            wrongly_accepted.append(name)
        except Exception:  # noqa: BLE001
            refused_bad += 1
    err_word = int.from_bytes(bytes(ext.host_view(err, 4).numpy()), "little")
    table_ok = int(slot_table[5]) == -1 and int(slot_table[6]) == 2
    print(f"3. argument checks: {accepted_good} of {len(good)} right calls accepted, {refused_bad} of {len(bad)} wrong calls "
          f"refused; the unanswered request's wait armed the error word: {err_word}; the table after the writes: "
          f"{'ok' if table_ok else 'WRONG'}", flush=True)
    for line in wrongly_refused:
        print(f"   refused though right: {line}", flush=True)
    for name in wrongly_accepted:
        print(f"   ACCEPTED though wrong: {name}", flush=True)
    ok &= accepted_good == len(good) and refused_bad == len(bad) and err_word == 1 and table_ok
    for p in (req, ack, stg, err):
        ext.free_mapped(p)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
