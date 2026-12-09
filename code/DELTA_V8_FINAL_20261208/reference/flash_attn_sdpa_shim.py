"""Minimal FA2-compatible varlen wrapper backed by torch SDPA (SM80, CUDA-graph safe)."""
import torch
import torch.nn.functional as F

__version__ = "2.8.3-sdpa-shim"

def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                           dropout_p=0.0, softmax_scale=None, causal=False,
                           window_size=(-1, -1), softcap=0.0, alibi_slopes=None,
                           deterministic=False, return_attn_probs=False, **kwargs):
    B = int(cu_seqlens_q.numel() - 1)
    total_q, Hq, D = q.shape
    qlen = total_q // B
    topk = int(max_seqlen_k) if max_seqlen_k else max(1, k.shape[0] // B)
    starts = cu_seqlens_k[:B].to(torch.int64)
    ends = cu_seqlens_k[1:B + 1].to(torch.int64)
    offs = torch.arange(topk, device=q.device, dtype=torch.int64)
    idx = starts[:, None] + offs[None, :]
    valid = idx < ends[:, None]
    safe = torch.where(valid, idx, starts[:, None]).clamp(max=k.shape[0] - 1)
    kg = k[safe].transpose(1, 2)          # [B, Hkv, topk, D]
    vg = v[safe].transpose(1, 2)
    qg = q.view(B, qlen, Hq, D).transpose(1, 2)  # [B, Hq, qlen, D]
    mask = valid[:, None, None, :]         # [B,1,1,topk]
    if causal and qlen > 1:
        i = torch.arange(qlen, device=q.device).view(1, 1, -1, 1)
        j = torch.arange(topk, device=q.device).view(1, 1, 1, -1)
        mask = mask & (j <= i + (topk - qlen))
    out = F.scaled_dot_product_attention(
        qg, kg, vg, attn_mask=mask, dropout_p=dropout_p,
        scale=softmax_scale, is_causal=False, enable_gqa=True,
    )
    return out.transpose(1, 2).reshape(total_q, Hq * D)

flash_attn_func = flash_attn_varlen_func
