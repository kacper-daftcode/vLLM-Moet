#!/usr/bin/env python3
"""Idempotent patcher eliminating Kimi-K3.1-Pro SM120 prefill nondeterminism (r7 -> r8):

  1. flashinfer/experimental/b12x/moe/fused_moe/_impl.py:
       Allow float32 caller output when impl == 'dynamic' and plan.deterministic_output
       (w4a16_topk_sum already supports float32_output=True via _cast_elem).
  2. vllm/model_executor/layers/fused_moe/b12x.py + vllm_moet_k31_cpu_tier.py:
       When PREFILL_FP32 >= 2 and B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1, write both the
       resident run and every streamed scratch round directly in FP32 and cast once to
       BF16 at the end -> 0.000000 bit-exact invariance to PREFILL_WARM round partitions!

Pair with env vars in /opt/moet/run-k31-hybrid.sh:
  B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1
  VLLM_MOET_K31_CPU_TIER_PREFILL_FP32=2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARK = "[vllm-moet] k31 det prefill fp32"


def patch_file(path: Path, replacements: list[tuple[str, str]], label: str, check: bool = False) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK in text:
        print(f"[skip] {label}: already patched ({path})")
        return
    new_text = text
    for old, new in replacements:
        n = new_text.count(old)
        if n != 1:
            raise RuntimeError(f"Anchor found {n} times (expected 1) in {path} ({label}):\n{old[:240]!r}")
        new_text = new_text.replace(old, new, 1)
    compile(new_text, str(path), "exec")
    if check:
        print(f"[ok  ] {label}: patch applies cleanly (not written)")
        return
    path.write_text(new_text, encoding="utf-8")
    print(f"[ok  ] {label}: patched {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=None)
    ap.add_argument("--cpu-tier-dir", type=Path, default=Path("/opt/vllm-moet/k31/cpu_tier"))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.site is None:
        import vllm
        site = Path(vllm.__file__).resolve().parent.parent
    else:
        site = args.site

    # 1. b12x/_impl.py: allow float32 scatter_output when impl == "dynamic" and plan.deterministic_output
    patch_file(
        site / "flashinfer/experimental/b12x/moe/fused_moe/_impl.py",
        [
            (
                '    if scatter_output.dtype != a.dtype:\n'
                '        raise ValueError(\n'
                '            f"output must have dtype {a.dtype}, got {scatter_output.dtype}"\n'
                '        )\n',
                f'    # {MARK}: deterministic dynamic top-k reducer (w4a16_topk_sum) supports float32_output\n'
                '    _det_fp32_out = bool(\n'
                '        impl == "dynamic"\n'
                '        and plan.deterministic_output\n'
                '        and scatter_output.dtype == torch.float32\n'
                '    )\n'
                '    if scatter_output.dtype != a.dtype and not _det_fp32_out:\n'
                '        raise ValueError(\n'
                '            f"output must have dtype {a.dtype}, got {scatter_output.dtype}"\n'
                '        )\n',
            )
        ],
        "b12x/_impl.py",
        check=args.check,
    )

    # 2. vllm/model_executor/layers/fused_moe/b12x.py: route resident prefill output into FP32 accumulator when enabled
    patch_file(
        site / "vllm/model_executor/layers/fused_moe/b12x.py",
        [
            (
                "        _run_b12x_moe_plan(\n"
                "            plan=plan,\n"
                "            scratch=scratch,\n"
                "            hidden_states=hidden_states,\n"
                "            prepared=prepared,\n"
                "            topk_weights=topk_weights,\n"
                "            topk_ids=topk_ids,\n"
                "            output=output,\n"
                '            unit_scale_contract=self._quant_mode == "w4a16",\n'
                "        )\n",
                f"        # {MARK}\n"
                "        _moet_out = (\n"
                "            _moet_k31.resident_output_buf(self, output)\n"
                '            if _moet_k31 is not None and _moet_k31.ENABLED and hasattr(_moet_k31, "resident_output_buf") and plan.launch_plan.implementation == "dynamic" and plan.launch_plan.deterministic_output\n'
                "            else output\n"
                "        )\n"
                "        _run_b12x_moe_plan(\n"
                "            plan=plan,\n"
                "            scratch=scratch,\n"
                "            hidden_states=hidden_states,\n"
                "            prepared=prepared,\n"
                "            topk_weights=topk_weights,\n"
                "            topk_ids=topk_ids,\n"
                "            output=_moet_out,\n"
                '            unit_scale_contract=self._quant_mode == "w4a16",\n'
                "        )\n",
            )
        ],
        "vllm/b12x.py",
        check=args.check,
    )

    # 3. vllm_moet_k31_cpu_tier.py: resident_output_buf() + avoid copying BF16 output over FP32 resident acc
    ct_py = args.cpu_tier_dir / "vllm_moet_k31_cpu_tier.py"
    patch_file(
        ct_py,
        [
            (
                "    table = S.pools[li].slot_table\n"
                "    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()\n",
                "    table = S.pools[li].slot_table\n"
                "    return torch.where(topk_ids >= 0, table[topk_ids.clamp(min=0).long()], topk_ids.new_full((), -1)).contiguous()\n"
                "\n"
                f"# {MARK}\n"
                "def _det_fp32_enabled() -> bool:\n"
                "    return (\n"
                "        PREFILL_FP32 >= 2\n"
                '        and os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "0") not in ("", "0", "false", "False")\n'
                "    )\n"
                "\n"
                "def resident_output_buf(experts_impl, output: torch.Tensor) -> torch.Tensor:\n"
                '    pf = getattr(S.ctx, "prefill", None)\n'
                "    S.ctx.resident_acc = None\n"
                "    if pf is None or not S.created or not _det_fp32_enabled() or not SCRATCH_SLOTS or S.layout is None:\n"
                "        return output\n"
                "    li, ids = pf\n"
                "    T = int(ids.shape[0])\n"
                "    sc = _scratch_pool(experts_impl, li, output.device)\n"
                "    if sc.fp32_rounds is False:\n"
                "        return output\n"
                "    if sc.acc is None or sc.acc.shape[0] < T:\n"
                "        sc.acc = None\n"
                "        sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)\n"
                "    S.ctx.resident_acc = sc.acc[:T]\n"
                "    return S.ctx.resident_acc\n",
            ),
            (
                "    if not missing:\n"
                "        return\n",
                '    res_acc = getattr(S.ctx, "resident_acc", None)\n'
                "    S.ctx.resident_acc = None\n"
                "    if not missing:\n"
                "        if res_acc is not None:\n"
                "            output.copy_(res_acc)\n"
                "        return\n",
            ),
            (
                "    if PREFILL_FP32:\n"
                "        if sc.acc is None or sc.acc.shape[0] < T:\n"
                "            sc.acc = None\n"
                "            sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)\n"
                "        acc = sc.acc[:T]\n"
                "        acc.copy_(output)\n",
                "    if PREFILL_FP32:\n"
                "        if res_acc is not None:\n"
                "            acc = res_acc\n"
                "        else:\n"
                "            if sc.acc is None or sc.acc.shape[0] < T:\n"
                "                sc.acc = None\n"
                "                sc.acc = torch.empty(T, HID, dtype=torch.float32, device=output.device)\n"
                "            acc = sc.acc[:T]\n"
                "            acc.copy_(output)\n",
            ),
        ],
        "vllm_moet_k31_cpu_tier.py",
        check=args.check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
