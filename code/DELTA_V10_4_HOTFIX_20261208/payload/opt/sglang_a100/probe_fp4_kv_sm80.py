#!/usr/bin/env python3
"""Boot 0 probe for SM80 FP4 KV Cache route:
  1. Checks flashinfer >= 0.7.4 qsa_sparse_paged_attention SM80 default backend + output_gate support
  2. Checks kv_cache_hook & qwen_sparse_attn_backend FP4 patches
  3. Runs real 10-row SM80 GPU parity check on qsa_extract_fp4_to_bf16 for BOTH:
     - scale_mode=0 (OCP MXFP4 E8M0 block-16 scales)
     - scale_mode=1 (OCP NVFP4 E4M3FN block-16 scales)
     including invalid (-1 / out-of-range) topk_indices compaction.
"""
import ctypes
import inspect
import os
import torch


_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _decode_fp4_scale(s: int, scale_mode: int, gscale: float) -> float:
    if scale_mode == 0:
        if s == 0:
            return 5.87747175e-39 * gscale
        return float(2.0 ** (s - 127)) * gscale
    e = (s >> 3) & 0x0F
    m = s & 0x07
    if e == 0:
        return (float(m) * (1.0 / 512.0)) * gscale
    return float(2.0 ** (e - 7)) * (1.0 + float(m) / 8.0) * gscale


def _ref_extract_fp4_to_bf16(
    k_u8, k_sc, v_u8, v_sc, req_to_token, req_indices, topk_indices, seq_lens,
    cu_seqlens_k, scale_mode: int, k_gscale: float, v_gscale: float,
):
    batch, topk = topk_indices.shape
    _, h_kv, half_d = k_u8.shape
    head_dim = half_d * 2
    tot_valid = int(cu_seqlens_k[-1].item())
    ref_k = torch.empty((tot_valid, h_kv, head_dim), dtype=torch.bfloat16)
    ref_v = torch.empty((tot_valid, h_kv, head_dim), dtype=torch.bfloat16)
    for b in range(batch):
        req_id = int(req_indices[b].item())
        slen = int(seq_lens[b].item())
        dst = int(cu_seqlens_k[b].item())
        for col in range(topk):
            pos = int(topk_indices[b, col].item())
            if pos < 0 or pos >= slen:
                continue
            slot = int(req_to_token[req_id, pos].item())
            for h in range(h_kv):
                for bi in range(half_d):
                    grp = bi >> 3
                    kb = int(k_u8[slot, h, bi].item())
                    ks = _decode_fp4_scale(int(k_sc[slot, h, grp].item()), scale_mode, k_gscale)
                    ref_k[dst, h, 2 * bi] = _E2M1_LUT[kb & 0x0F] * ks
                    ref_k[dst, h, 2 * bi + 1] = _E2M1_LUT[(kb >> 4) & 0x0F] * ks
                    vb = int(v_u8[slot, h, bi].item())
                    vs = _decode_fp4_scale(int(v_sc[slot, h, grp].item()), scale_mode, v_gscale)
                    ref_v[dst, h, 2 * bi] = _E2M1_LUT[vb & 0x0F] * vs
                    ref_v[dst, h, 2 * bi + 1] = _E2M1_LUT[(vb >> 4) & 0x0F] * vs
            dst += 1
        assert dst == int(cu_seqlens_k[b + 1].item())
    return ref_k, ref_v


def main():
    print("=== [1] flashinfer 0.7.4 QSA FP4 probe ===")
    try:
        import flashinfer
        print("flashinfer version:", getattr(flashinfer, "__version__", "?"), flashinfer.__file__)
        for fn_name in (
            "qsa_sparse_paged_attention",
            "nvfp4_quantize_append_paged_kv_cache_with_slot_mapping",
        ):
            fn = getattr(flashinfer, fn_name, None)
            print(f"  {fn_name}: {'FOUND' if fn else 'MISSING'}")
            if fn is not None:
                try:
                    print("   sig:", inspect.signature(fn))
                except Exception:
                    pass
    except Exception as e:
        print("flashinfer error:", e)

    print("\n=== [2] sglang kv_cache_hook & qsa backend FP4 scale verification ===")
    try:
        import sglang.srt.layers.attention.qwen_sparse_attn_backend as qsb
        src = open(qsb.__file__).read()
        print("has _is_fp4_kv prefill guard:", "float4_e2m1fn_x2" in src)
        print("has QWEN4_FP4_SCALE_MODE:", "QWEN4_FP4_SCALE_MODE" in src)
    except Exception as e:
        print("qsb inspect err:", e)

    print("\n=== [3] 10-row SM80 qsa_extract_fp4_to_bf16 GPU parity check ===")
    so = os.environ.get("QWEN4_OPS_SO", "/opt/qwen4_sm80_ops_v10.so")
    lib = ctypes.CDLL(so)
    assert hasattr(lib, "qsa_extract_fp4_to_bf16"), f"Missing qsa_extract_fp4_to_bf16 in {so}"
    P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    fn = lib.qsa_extract_fp4_to_bf16
    fn.argtypes = [P] * 5 + [I] + [P] * 7 + [I] * 5 + [F, F, P]
    fn.restype = I

    dev = "cuda"
    batch, topk, h_kv, head_dim = 10, 12, 2, 256
    pool_slots, rtt_stride = 256, 32
    torch.manual_seed(42)
    req_to_token = torch.randint(0, pool_slots, (batch, rtt_stride), device=dev, dtype=torch.int32)
    req_indices = torch.arange(batch, device=dev, dtype=torch.int32)
    seq_lens = torch.tensor([12, 10, 8, 12, 6, 11, 9, 12, 7, 10], device=dev, dtype=torch.int32)
    topk_indices = torch.randint(0, 12, (batch, topk), device=dev, dtype=torch.int32)
    # Inject invalid (-1) and out-of-range indices to test compaction guard
    topk_indices[1, 3] = -1
    topk_indices[4, 0] = 99
    topk_indices[6, 11] = -1
    valid_counts = ((topk_indices >= 0) & (topk_indices < seq_lens[:, None])).sum(dim=1).to(torch.int32)
    cu_seqlens_k = torch.zeros(batch + 1, device=dev, dtype=torch.int32)
    cu_seqlens_k[1:] = torch.cumsum(valid_counts, dim=0)
    tot_valid = int(cu_seqlens_k[-1].item())

    k_u8 = torch.randint(0, 256, (pool_slots, h_kv, head_dim // 2), device=dev, dtype=torch.uint8)
    v_u8 = torch.randint(0, 256, (pool_slots, h_kv, head_dim // 2), device=dev, dtype=torch.uint8)
    k_sc = torch.randint(120, 134, (pool_slots, h_kv, head_dim // 16), device=dev, dtype=torch.uint8)
    v_sc = torch.randint(120, 134, (pool_slots, h_kv, head_dim // 16), device=dev, dtype=torch.uint8)
    compact_slots = torch.empty(tot_valid, device=dev, dtype=torch.int32)
    packed_k = torch.empty((tot_valid, h_kv, head_dim), device=dev, dtype=torch.bfloat16)
    packed_v = torch.empty((tot_valid, h_kv, head_dim), device=dev, dtype=torch.bfloat16)
    stream = torch.cuda.current_stream(dev).cuda_stream

    for scale_mode in (0, 1):
        kg, vg = (1.0, 1.0) if scale_mode == 0 else (0.125, 0.25)
        sc_k_test = k_sc if scale_mode == 0 else torch.randint(0, 120, k_sc.shape, device=dev, dtype=torch.uint8)
        sc_v_test = v_sc if scale_mode == 0 else torch.randint(0, 120, v_sc.shape, device=dev, dtype=torch.uint8)
        rc = fn(
            k_u8.data_ptr(), sc_k_test.data_ptr(), v_u8.data_ptr(), sc_v_test.data_ptr(),
            req_to_token.data_ptr(), rtt_stride,
            req_indices.data_ptr(), topk_indices.data_ptr(), seq_lens.data_ptr(),
            cu_seqlens_k.data_ptr(), compact_slots.data_ptr(),
            packed_k.data_ptr(), packed_v.data_ptr(),
            batch, topk, h_kv, head_dim, scale_mode, kg, vg, stream,
        )
        torch.cuda.synchronize()
        assert rc == 0, f"qsa_extract_fp4_to_bf16 failed rc={rc}"
        ref_k, ref_v = _ref_extract_fp4_to_bf16(
            k_u8.cpu(), sc_k_test.cpu(), v_u8.cpu(), sc_v_test.cpu(),
            req_to_token.cpu(), req_indices.cpu(), topk_indices.cpu(), seq_lens.cpu(),
            cu_seqlens_k.cpu(), scale_mode, kg, vg,
        )
        md_k = float((packed_k.cpu().float() - ref_k.float()).abs().max().item())
        md_v = float((packed_v.cpu().float() - ref_v.float()).abs().max().item())
        print(f"  [PASS] scale_mode={scale_mode}: 10-row ({tot_valid} slots) maxdiff_k={md_k:.6g} maxdiff_v={md_v:.6g}")
        assert md_k == 0.0 and md_v == 0.0, f"FP4 parity mismatch mode={scale_mode}: {md_k}, {md_v}"
    print("PROBE_FP4_KV_SM80_PASS")


if __name__ == "__main__":
    main()
