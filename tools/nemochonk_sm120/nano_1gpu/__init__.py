# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B) 1x RTX 5090 stack:
  - 7-bpw EXL3 trunk + 6-bpw Pixtral Vision + 6-bpw lm_head (SM120 HMMA.16816 + L2::evict_first)
  - UVA pinned Host-RAM tok_embeddings (-1.50 GiB VRAM, CUDA-graph safe)
  - 4-bit L=12 trellis-kv Sparse-MQA (512K VRAM / 1M Cold-RAM UVA)
  - MoET Hybrid GPU+CPU MXFP4 routed experts (non-uniform R_avg=246 + shortcut_moe overlap)
"""
