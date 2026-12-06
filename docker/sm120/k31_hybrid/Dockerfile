# vLLM-Moet Kimi-K3.1-Pro Hybrid (sm_120 / znver4) — baked serving image
# Layer order optimized: FlashInfer HEADS12 + TRITON_MLA sm_120 fixes stay cached across cpu_tier/GPU kernel rebuilds.
FROM vllm/vllm-openai:nightly

ENV TORCH_CUDA_ARCH_LIST=12.0 \
    FLASHINFER_CUDA_ARCH_LIST=12.0f

COPY tools/k31_sm120/g2/patch_flashinfer_heads12.py /opt/vllm-moet/src/tools/k31_sm120/g2/patch_flashinfer_heads12.py
RUN python3 -B /opt/vllm-moet/src/tools/k31_sm120/g2/patch_flashinfer_heads12.py --build \
 && built=$(ls /root/.cache/flashinfer/*/120f/cached_ops/sparse_mla_sm120/sparse_mla_sm120.so | head -n 1) \
 && test -f "$built" \
 && cp -f "$built" /usr/local/lib/python3.14/dist-packages/flashinfer_jit_cache/providers/sm120f/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so \
 && rm -f /usr/local/lib/python3.14/dist-packages/flashinfer_jit_cache/providers/sm120f/jit_cache/sparse_mla_sm120/sparse_mla_sm120.so.unpatched \
 && rm -rf /root/.cache/flashinfer \
 && python3 -c "from pathlib import Path; p = Path('/usr/local/lib/python3.14/dist-packages/vllm/v1/attention/ops/triton_decode_attention.py'); src = p.read_text(); old = '    elif not is_hip_ and BLOCK_DMODEL >= 1024:\n'; new = '    elif not is_hip_ and (BLOCK_DMODEL >= 1024 or (BLOCK_DMODEL >= 512 and torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin <= 101376)):\n'; assert src.count(old) == 1; p.write_text(src.replace(old, new, 1))" \
 && python3 -m py_compile /usr/local/lib/python3.14/dist-packages/vllm/v1/attention/ops/triton_decode_attention.py

COPY tools/dsv41_5090/engram_v2/uring.h /opt/vllm-moet/src/tools/dsv41_5090/engram_v2/uring.h
COPY tools/k31_sm120 /opt/vllm-moet/src/tools/k31_sm120

RUN python3 -B /opt/vllm-moet/src/tools/k31_sm120/cpu_tier/patch_vllm_k31_cpu_tier.py --arch znver4 \
 && python3 -B /opt/vllm-moet/src/tools/k31_sm120/cpu_tier/patch_vllm_k31_cpu_tier.py --check \
 && python3 -B /opt/vllm-moet/src/tools/k31_sm120/g2/patch_flashinfer_heads12.py --check \
 && python3 -B /opt/vllm-moet/src/tools/k31_sm120/fast_sm120/patch_vllm_k31_fast_sm120.py \
 && python3 -m py_compile \
      /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/linear.py \
      /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/router/gate_linear.py \
      /usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py \
      /usr/local/lib/python3.14/dist-packages/vllm/models/kimi_k3/nvidia/ops/attn_res.py \
      /usr/local/lib/python3.14/dist-packages/vllm/models/kimi_k3/nvidia/model.py \
      /usr/local/lib/python3.14/dist-packages/vllm/models/kimi_k3/nvidia/latent_moe_runner.py \
      /opt/vllm-moet/k31/cpu_tier/vllm_moet_k31_cpu_tier.py

LABEL org.opencontainers.image.title="vLLM-Moet sm_120 Kimi-K3.1-Pro Hybrid" \
      com.vllm-moet.k31.hybrid="3" \
      com.vllm-moet.k31.arch="znver4" \
      com.vllm-moet.k31.heads12="1" \
      com.vllm-moet.k31.fast_bf16="1" \
      com.vllm-moet.k31.fast_hook="1" \
      com.vllm-moet.k31.fast_sm120="1"
