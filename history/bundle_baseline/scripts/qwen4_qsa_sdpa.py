"""QSA decode on sm80 without FA2: use SGLang's own packed-sparse Triton kernel.

Why this file exists: `qwen_sparse_attn_backend._forward_paged_attention` gathers the
selected KV window into packed tensors and then calls `flash_attn_varlen_func`, resolved
by `_resolve_flash_attn_varlen_func`, which prefers real FA2 and otherwise falls back to
the vendored FA4 CuTe kernels.  On this pod `flash_attn` is absent and the CuTe kernels
fail to compile with the shipped cutlass-dsl, so decode could not even capture a graph.

First attempt was a hand-written matmul/softmax over a device-side window gather.  It is
deterministic in eager mode but **not** under CUDA graph replay: with Loop off (plain
Qwen4, 10 KV layers) eight identical greedy requests produced eight different
continuations.  So the shim itself is the wrong place to reimplement the semantics.

SGLang already ships the right kernel: `qsa/sparse_attn.py::sparse_gqa_packed_decode_triton`
("Run one packed sparse-attention row per request without a host sync. ... graph capture
never hits the ``.item()``").  It is used today only on the HIP branch of the same
function, and it takes the per-request valid window length as a **device tensor**, so
non-uniform `cu_seqlens_k` is handled exactly and nothing is read back to the host.

This module makes that branch the sm80 path too.  No new math, no new kernel, zero
compilation.
"""
import logging

import torch

logger = logging.getLogger(__name__)


def varlen_sdpa(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=None,
                max_seqlen_k=None, softmax_scale=None, causal=False, **kwargs):
    """Mirror the HIP branch of `_forward_paged_attention` (see its source)."""
    kwargs.pop("return_attn_probs", None)
    kwargs.pop("dropout_p", None)
    if cu_seqlens_q is None or cu_seqlens_k is None:
        raise RuntimeError("varlen_sdpa: cu_seqlens_q/cu_seqlens_k are required")

    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_packed_decode_triton,
    )

    B = int(cu_seqlens_q.numel() - 1)
    if B <= 0 or q.shape[0] < B:
        return q.new_zeros((q.shape[0], q.shape[-2] * q.shape[-1]))
    topk = int(max_seqlen_k) if max_seqlen_k else max(1, k.shape[0] // B)

    # Device-side only: no .item(), no host branch -> CUDA graph replay is bit-stable.
    kv_lens = (cu_seqlens_k[1:B + 1] - cu_seqlens_k[:B]).to(torch.int32)
    rel = torch.arange(topk, device=q.device, dtype=torch.int32).expand(B, -1)
    rel = rel.masked_fill(rel >= kv_lens[:, None], -1).contiguous()

    out = sparse_gqa_packed_decode_triton(
        q.contiguous(), k, v, rel, cu_seqlens_q, cu_seqlens_k, kv_lens,
        softmax_scale,
    )
    return out.reshape(q.shape[0], -1)


def install() -> bool:
    """Replace the QSA varlen resolver when FA2 is unavailable.  Idempotent."""
    try:
        import flash_attn  # noqa: F401
        logger.info("[QSA-TRITON] real flash_attn is installed; shim not needed")
        return False
    except ImportError:
        pass
    from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa

    if getattr(qsa, "_loopus_triton_shim", False):
        return True
    qsa._resolve_flash_attn_varlen_func = lambda: varlen_sdpa
    qsa._loopus_triton_shim = True
    logger.info("[QSA-TRITON] QSA decode -> upstream sparse_gqa_packed_decode_triton "
                "(device-side valid_counts, no FA2/CuTe, graph-safe)")
    return True
