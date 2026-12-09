import ctypes, os, sys, torch
torch.manual_seed(0)
DEV = "cuda"
LIB = ctypes.CDLL("/opt/qwen4_sm80_ops_v5.so")
LIB.moe_w4a8_g64_smallm_forward.restype = ctypes.c_int
LIB.moe_w4a8_g64_smallm_forward.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
LIB.dense_dp4a_g64_fused_forward.restype = ctypes.c_int
LIB.dense_dp4a_g64_fused_forward.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
LIB.unpack_w4g64_to_i8row_forward.restype = ctypes.c_int
LIB.unpack_w4g64_to_i8row_forward.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p]


def pack_int8_or_bf16_to_w4g64(w_tensor, w_row_scale=None):
    E, R, K = w_tensor.shape
    assert K % 64 == 0
    dev = w_tensor.device
    w_u4 = torch.empty((E, R, K // 2), dtype=torch.uint8, device=dev)
    gscale = torch.empty((E, R, K // 64), dtype=torch.bfloat16, device=dev)
    for e0 in range(0, E, 16):
        e1 = min(E, e0 + 16)
        wf = w_tensor[e0:e1].float()
        if w_row_scale is not None:
            wf = wf * w_row_scale[e0:e1].reshape(e1 - e0, R, 1).float()
        wg = wf.view(e1 - e0, R, K // 64, 64)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        best_gs, best_err = None, None
        for clip in (1.0, 0.96, 0.92):
            gs_try = ((amax * clip) / 7.0).clamp(min=1e-8)
            q_try = torch.round(wg / gs_try).clamp(-8, 7)
            err = (wg - q_try * gs_try).square().mean(dim=-1, keepdim=True)
            if best_err is None:
                best_gs, best_err = gs_try, err
            else:
                m = err < best_err
                best_gs = torch.where(m, gs_try, best_gs)
                best_err = torch.minimum(best_err, err)
        q_s4 = torch.round(wg / best_gs).clamp(-8, 7).to(torch.int16)
        u = (q_s4 + 8).to(torch.uint8).view(e1 - e0, R, K // 16, 16)
        b0_3 = (u[..., 0:4] & 0x0F) | ((u[..., 4:8] & 0x0F) << 4)
        b4_7 = (u[..., 8:12] & 0x0F) | ((u[..., 12:16] & 0x0F) << 4)
        w_u4[e0:e1] = torch.cat([b0_3, b4_7], dim=-1).reshape(e1 - e0, R, K // 2)
        gscale[e0:e1] = best_gs.squeeze(-1).to(torch.bfloat16)
    new_rs = (gscale.float().amax(dim=-1, keepdim=True) * (8.0 / 127.0)).clamp(min=1e-8).to(torch.bfloat16)
    return w_u4, gscale, new_rs


def unpack_u4(w_u4, gscale):
    E, R, K2 = w_u4.shape
    K = K2 * 2
    b = w_u4.view(E, R, K // 16, 8)
    u = torch.empty((E, R, K), dtype=torch.uint8, device=w_u4.device)
    uv = u.view(E, R, K // 16, 16)
    uv[..., 0:4] = b[..., 0:4] & 0x0F
    uv[..., 4:8] = b[..., 0:4] >> 4
    uv[..., 8:12] = b[..., 4:8] & 0x0F
    uv[..., 12:16] = b[..., 4:8] >> 4
    s4 = u.to(torch.int16) - 8
    deq = s4.float().view(E, R, K // 64, 64) * gscale.float().unsqueeze(-1)
    return deq.view(E, R, K)


def make_w4(E, R, K):
    w = torch.randn(E, R, K, device=DEV, dtype=torch.bfloat16)
    s = (w.abs().amax(dim=-1, keepdim=True) / 127).clamp(min=1e-8)
    wq = torch.round(w.float() / s).clamp(-127, 127).to(torch.int8).contiguous()
    return wq, s.reshape(E, R).float().contiguous()


def test_moe(M):
    E, I, K = 4, 512, 2048
    w13, s13 = make_w4(E, 2 * I, K)
    w13u, g13, r13 = pack_int8_or_bf16_to_w4g64(w13, s13)
    w2, s2 = make_w4(E, K, I)
    w2u, g2, r2 = pack_int8_or_bf16_to_w4g64(w2, s2)
    d13 = unpack_u4(w13u, g13)  # [E,2I,K] effective
    d2 = unpack_u4(w2u, g2)    # [E,K,I] effective
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16).contiguous()
    ids = torch.randint(0, E, (M * 8,), device=DEV, dtype=torch.int32)
    tw = torch.randn(M * 8, device=DEV, dtype=torch.bfloat16).abs().contiguous()
    xq = torch.empty(M, K, device=DEV, dtype=torch.int8)
    xs = torch.empty(M, K // 64, device=DEV, dtype=torch.float32)
    h = torch.empty(M * 8, I, device=DEV, dtype=torch.bfloat16)
    out = torch.empty(M, K, device=DEV, dtype=torch.bfloat16)
    rc = LIB.moe_w4a8_g64_smallm_forward(
        ctypes.c_void_p(x.data_ptr()),
        ctypes.c_void_p(w13u.data_ptr()), ctypes.c_void_p(g13.data_ptr()),
        ctypes.c_void_p(w2u.data_ptr()), ctypes.c_void_p(g2.data_ptr()),
        ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(h.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        M, 0, 1, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    # reference: same dequantized weights
    xf = x.float()
    ref = torch.zeros(M, K, device=DEV, dtype=torch.float32)
    for m in range(M):
        for s in range(8):
            e = int(ids[m * 8 + s])
            g = xf[m] @ d13[e, :I].T
            u = xf[m] @ d13[e, I:].T
            hv = torch.nn.functional.silu(g) * u
            ref[m] += tw[m * 8 + s].float() * (hv @ d2[e].T)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    md = (out.float() - ref).abs().max().item()
    # determinism
    out2 = torch.empty_like(out)
    LIB.moe_w4a8_g64_smallm_forward(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13u.data_ptr()), ctypes.c_void_p(g13.data_ptr()),
        ctypes.c_void_p(w2u.data_ptr()), ctypes.c_void_p(g2.data_ptr()),
        ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(h.data_ptr()), ctypes.c_void_p(out2.data_ptr()),
        M, 0, 1, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    bit = bool(torch.equal(out.view(torch.int16), out2.view(torch.int16)))
    print(f"MOE M={M} rc={rc} cos={cos:.6f} maxdiff={md:.5f} bit={bit}")
    return cos, bit


def test_dense(M):
    N, K = 512, 2048
    w, ws = make_w4(1, N, K)
    w = w[0].contiguous(); ws = ws[0].contiguous()
    x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16).contiguous()
    bias = torch.randn(N, device=DEV, dtype=torch.bfloat16).contiguous()
    xq = torch.empty(M, K, device=DEV, dtype=torch.int8)
    xs = torch.empty(M, K // 64, device=DEV, dtype=torch.float32)
    out = torch.empty(M, N, device=DEV, dtype=torch.bfloat16)
    rc = LIB.dense_dp4a_g64_fused_forward(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(bias.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(out.data_ptr()), M, N, K,
        torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    ref = x.float() @ (w.float() * ws[:, None]).T + bias.float()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    md = (out.float() - ref).abs().max().item()
    print(f"DENSE M={M} rc={rc} cos={cos:.6f} maxdiff={md:.5f}")


def test_unpack():
    E, R, K = 2, 128, 512
    w, s = make_w4(E, R, K)
    u, gs, rs = pack_int8_or_bf16_to_w4g64(w, s)
    wi = torch.empty(E, R, K, device=DEV, dtype=torch.int8)
    rc = LIB.unpack_w4g64_to_i8row_forward(
        ctypes.c_void_p(u.data_ptr()), ctypes.c_void_p(gs.data_ptr()),
        ctypes.c_void_p(rs.data_ptr()), ctypes.c_void_p(wi.data_ptr()),
        E * R, K, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    d = unpack_u4(u, gs)
    eff = wi.float() * rs.float().reshape(E, R, 1)
    cos = torch.nn.functional.cosine_similarity(eff.flatten(), d.flatten(), dim=0).item()
    md = (eff - d).abs().max().item()
    print(f"UNPACK rc={rc} cos={cos:.6f} maxdiff={md:.5f}")
    return cos


if __name__ == "__main__":
    print("START", flush=True)
    test_unpack()
    print("UNPACK OK", flush=True)
    test_dense(1)
    test_dense(4)
    print("DENSE OK", flush=True)
    test_moe(4)
    test_moe(16)
    print("MOE OK", flush=True)
