# -*- coding: utf-8 -*-
"""Qwen3.8-27B acceleration components (Qwen3.5 hybrid linear attention).

Two patches are applied before the model is loaded:

1. Flash / memory-efficient SDPA is forced, and fp32 Q/K/V are cast to bf16 at
   the SDPA boundary. Without this, math SDPA materializes a 20K x 20K
   attention matrix (~20.7 GiB) and OOMs.
2. The FLA chunk kernel is patched to accept Qwen3.5's float32 residual stream:
   q/k/v/beta are cast to bf16 at the FLA boundary; the fused gated norm is
   disabled and the torch implementation is used (it tolerates mixed dtypes).
   The FLA chunk kernel is the performance-critical part: without it, the
   linear-attention layers fall back to pure PyTorch and a step can take 400+ s.

Both functions are idempotent.
"""
from __future__ import annotations

import torch

_SDPA_PATCHED = False
_FLA_PATCHED = False


def apply_sdpa_patch() -> None:
    """Force Flash/mem-efficient SDPA and cast fp32 Q/K/V to bf16."""
    global _SDPA_PATCHED

    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)

    if _SDPA_PATCHED:
        return
    orig_sdpa = torch.nn.functional.scaled_dot_product_attention

    def _sdpa_bf16(query, key, value, *args, **kwargs):
        if query.dtype == torch.float32:
            query = query.to(torch.bfloat16)
        if key.dtype == torch.float32:
            key = key.to(torch.bfloat16)
        if value.dtype == torch.float32:
            value = value.to(torch.bfloat16)
        return orig_sdpa(query, key, value, *args, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = _sdpa_bf16
    _SDPA_PATCHED = True


def patch_qwen_linear_attention(verbose: bool = False) -> None:
    """Make the FLA fast path accept Qwen3.5's float32 residual stream."""
    global _FLA_PATCHED

    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen_modeling

    if qwen_modeling.chunk_gated_delta_rule is None:
        return
    if _FLA_PATCHED:
        return

    orig_chunk = qwen_modeling.chunk_gated_delta_rule
    orig_recurrent = qwen_modeling.fused_recurrent_gated_delta_rule

    def _bf16(t):
        return t.to(torch.bfloat16) if t is not None and t.dtype == torch.float32 else t

    def _chunk(q, k, v, *args, **kwargs):
        q, k, v = _bf16(q), _bf16(k), _bf16(v)
        if kwargs.get("beta") is not None:
            kwargs["beta"] = _bf16(kwargs["beta"])
        return orig_chunk(q, k, v, *args, **kwargs)

    def _recurrent(q, k, v, *args, **kwargs):
        q, k, v = _bf16(q), _bf16(k), _bf16(v)
        if kwargs.get("beta") is not None:
            kwargs["beta"] = _bf16(kwargs["beta"])
        return orig_recurrent(q, k, v, *args, **kwargs)

    qwen_modeling.chunk_gated_delta_rule = _chunk
    qwen_modeling.fused_recurrent_gated_delta_rule = _recurrent
    qwen_modeling.FusedRMSNormGated = None
    _FLA_PATCHED = True
    if verbose:
        print("[fla] patched q/k/v/beta to bf16; torch gated norm enabled", flush=True)
