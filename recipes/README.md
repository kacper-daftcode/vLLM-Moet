# vLLM-Moet Agent Recipes

Each file in `recipes/` is a self-contained, deterministic deployment runbook written for coding
agents (Cursor, Claude Code, Codex) launched from recipe cards on
[thepiratelab.com](https://thepiratelab.com). One recipe file corresponds 1:1 to one hardware
configuration and one blog hero-box prompt.

## Structure

- [`CATALOG.yaml`](CATALOG.yaml) — single source of truth for active recipes, GHCR image tags,
  Dockerfile fallbacks, HuggingFace repos, hardware envelopes, headline numbers, and ready-to-paste
  agent prompts.
- [`catalog.json`](catalog.json) — generated JSON export of `CATALOG.yaml` for external consumers
  (kept in sync by `python3 tools/render_recipes.py --check` in CI).
- `<recipe-id>.md` — step-by-step agent runbook with YAML frontmatter, pre-flight hardware checks,
  `docker pull` (+ Dockerfile fallback), `hf download`, exact launcher command, and post-deploy
  verification gate.

## Active Recipes

| recipe | model | hardware | runbook |
|---|---|---|---|
| `deepseek-v41-4xpro6000` | DeepSeek-V4.1-Flash (native `-r39`) | 4× RTX PRO 6000 | [deepseek-v41-4xpro6000.md](deepseek-v41-4xpro6000.md) |
| `deepseek-v41-hybrid-5090` | DeepSeek-V4.1-Flash (MoET Hybrid) | 1–4× RTX 5090 / 1–2× PRO 6000 | [deepseek-v41-hybrid-5090.md](deepseek-v41-hybrid-5090.md) |
| `glm53-exl3-4xpro6000` | GLM-5.3 (753B, EXL3 3.08 bpw, 750K) | 4× RTX PRO 6000 | [glm53-exl3-4xpro6000.md](glm53-exl3-4xpro6000.md) |
| `glm53-exl3-8xpro6000` | GLM-5.3 (753B, EXL3 3.08 bpw, 1M) | 8× RTX PRO 6000 | [glm53-exl3-8xpro6000.md](glm53-exl3-8xpro6000.md) |
| `kimi-k31-hybrid-8xpro6000` | Kimi-K3.1-Pro (Hybrid `r18` + DSpark) | 8× RTX PRO 6000 (PCIe) | [kimi-k31-hybrid-8xpro6000.md](kimi-k31-hybrid-8xpro6000.md) |
| `qwen4-35b-exl3-1x5090` | Qwen4-35B-A3B (EXL3 5.75 + `trellis-kv`) | 1× RTX 5090 (≥64 GB RAM) | [qwen4-35b-exl3-1x5090.md](qwen4-35b-exl3-1x5090.md) |
| `qwen38-flash-4xpro6000` | Qwen3.8-Flash-Next-FP8 (177B-A6B) | 4× RTX PRO 6000 | [qwen38-flash-4xpro6000.md](qwen38-flash-4xpro6000.md) |
| `ripple-65b-4xpro6000` | Ripple-65B Preview (+ DFlash2) | 4× RTX PRO 6000 | [ripple-65b-4xpro6000.md](ripple-65b-4xpro6000.md) |
| `inkling2-4xpro6000` | Inkling-2-Small (594B, MXFP6 L40–47) | 4× RTX PRO 6000 | [inkling2-4xpro6000.md](inkling2-4xpro6000.md) |
| `kimi-k31-8xb300` | Kimi-K3.1-Pro (+ DSpark) | 8× B300 HGX (`sm_103a`) | [kimi-k31-8xb300.md](kimi-k31-8xb300.md) |
| `nemochonk-flash-4xpro6000` | NemoChonk-Flash-422B-A24B (Turbo EXL3 + `cubit` SASS) | 4× RTX PRO 6000 | [nemochonk-flash-4xpro6000.md](nemochonk-flash-4xpro6000.md) |
| `nemochonk-flash-bf16-4xpro6000` | NemoChonk-Flash-422B-A24B (Official BF16 checkpoint) | 4× RTX PRO 6000 | [nemochonk-flash-bf16-4xpro6000.md](nemochonk-flash-bf16-4xpro6000.md) |
| `nemochonk-flash-2xpro6000` | NemoChonk-Flash-422B-A24B (Hybrid-Turbo EXL3 + CPU spillover) | 2× RTX PRO 6000 (≥256 GB RAM, AVX-512) | [nemochonk-flash-2xpro6000.md](nemochonk-flash-2xpro6000.md) |
| `nemochonk-flash-1xpro6000` | NemoChonk-Flash-422B-A24B (MoET Hybrid EXL3 + CPU tier) | 1× RTX PRO 6000 (≥256 GB RAM, AVX-512) | [nemochonk-flash-1xpro6000.md](nemochonk-flash-1xpro6000.md) |
| `nemochonk-nano-2x5090` | NemoChonk-Nano-95B-A7B (Turbo EXL3 + `trellis-kv`) | 2× RTX 5090 | [nemochonk-nano-2x5090.md](nemochonk-nano-2x5090.md) |
| `nemochonk-nano-1x5090` | NemoChonk-Nano-95B-A7B (MoET Hybrid + EXL3 + `trellis-kv`) | 1× RTX 5090 (≥64 GB RAM, AVX-512) | [nemochonk-nano-1x5090.md](nemochonk-nano-1x5090.md) |

## Updating Recipes

Edit `recipes/CATALOG.yaml` and the corresponding `recipes/<id>.md`, then regenerate `catalog.json`
and the `README.md` tables:

```bash
python3 tools/render_recipes.py --update
python3 tools/render_recipes.py --check
```
