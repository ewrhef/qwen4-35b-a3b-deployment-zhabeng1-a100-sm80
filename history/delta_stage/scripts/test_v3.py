import ctypes, torch, time, json

lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v3.so")
lib.qsa_det_topk_f32.restype = ctypes.c_int
lib.qsa_det_topk_bf16.restype = ctypes.c_int
lib.moe_dp4a_smallm_forward.restype = ctypes.c_int
lib.dense_dp4a_smallm_forward.restype = ctypes.c_int

torch.manual_seed(0)


def topk_test(rows, L, topk, desc=1, host=False):
    lg = torch.randint(0, 16, (rows, L), device="cpu").float()
    if not host:
        lg = lg.cuda()
    out = torch.empty((rows, topk), dtype=torch.int32, device=lg.device)
    lens = torch.full((rows,), L, dtype=torch.int32, device=lg.device)
    t0 = time.perf_counter()
    rc = lib.qsa_det_topk_f32(ctypes.c_void_p(lg.data_ptr()), None,
                              ctypes.c_void_p(lens.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                              rows, L, topk, desc, None)
    torch.cuda.synchronize() if not host else None
    dt = (time.perf_counter() - t0) * 1e3
    assert rc == 0, rc
    vals = lg.gather(1, out.long().clamp(min=0))
    ref = torch.topk(lg, topk, dim=1).values
    ok_val = torch.allclose(vals, ref)
    # order check: desc means non-increasing
    ok_order = bool((vals[:, 1:] <= vals[:, :-1] + 1e-6).all()) if desc else bool((vals[:, 1:] >= vals[:, :-1] - 1e-6).all())
    # determinism
    out2 = torch.empty_like(out)
    lib.qsa_det_topk_f32(ctypes.c_void_p(lg.data_ptr()), None,
                         ctypes.c_void_p(lens.data_ptr()), ctypes.c_void_p(out2.data_ptr()),
                         rows, L, topk, desc, None)
    torch.cuda.synchronize() if not host else None
    same = bool((out == out2).all())
    return dict(rows=rows, L=L, topk=topk, desc=desc, values_match=ok_val, order_ok=ok_order,
                bitwise_stable=same, ms=round(dt, 3))


res = []
res.append(topk_test(4, 5000, 2048, 1))
res.append(topk_test(4, 5000, 2048, 0))
res.append(topk_test(2, 4096, 2048, 1))
print("TOPK", json.dumps(res), flush=True)


def quant_ref(xq, xs, K):
    g = K // 64
    xs_e = xs.repeat_interleave(64, dim=1)
    return xq.float() * xs_e


def dense_case(M, N, K, bias=False):
    torch.manual_seed(M * 100 + N + K)
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 3
    wq = torch.randint(-127, 127, (N, K), device="cuda", dtype=torch.int8)
    ws = (torch.rand(N, device="cuda") * 0.01 + 0.001).float()
    b = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.5 if bias else None
    xq = torch.empty(M, K, device="cuda", dtype=torch.int8)
    xs = torch.empty(M, K // 64, device="cuda", dtype=torch.float32)
    out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
    rc = lib.dense_dp4a_smallm_forward(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wq.data_ptr()),
        ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(b.data_ptr()) if bias else None,
        ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
        ctypes.c_void_p(out.data_ptr()), M, N, K, None)
    torch.cuda.synchronize()
    assert rc == 0, rc
    xq_ref = xq.float() * xs.repeat_interleave(64, 1)
    ref = xq_ref @ (wq.float() * ws[:, None]).T
    if bias:
        ref = ref + b.float()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    err = (out.float() - ref).abs().max().item()
    t0 = time.perf_counter()
    for _ in range(20):
        lib.dense_dp4a_smallm_forward(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wq.data_ptr()),
            ctypes.c_void_p(ws.data_ptr()), ctypes.c_void_p(b.data_ptr()) if bias else None,
            ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()),
            ctypes.c_void_p(out.data_ptr()), M, N, K, None)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / 20 * 1e3
    gb = N * K / 1e9
    return dict(M=M, N=N, K=K, cos=round(cos, 6), max_err=round(err, 5), ms=round(ms, 3),
                gbs=round(gb / (ms / 1e3), 1))


d = []
for M in (1, 2, 4, 6, 8):
    d.append(dense_case(M, 2048, 2048))
d.append(dense_case(1, 248320, 2048))
print("DENSE", json.dumps(d), flush=True)


def moe_case(M):
    torch.manual_seed(7 + M)
    E, I, K = 3, 512, 2048
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 2
    w13 = torch.randint(-127, 127, (E, 1024, K), device="cuda", dtype=torch.int8)
    w13s = (torch.rand(E, 1024, device="cuda") * 0.01 + 0.001).float()
    w2 = torch.randint(-127, 127, (E, 2048, I), device="cuda", dtype=torch.int8)
    w2s = (torch.rand(E, 2048, device="cuda") * 0.01 + 0.001).float()
    ids = torch.randint(0, E, (M, 8), device="cuda", dtype=torch.int32)
    tw = torch.rand(M, 8, device="cuda", dtype=torch.float32)
    tw = tw / tw.sum(-1, keepdim=True)
    xq = torch.empty(M, K, device="cuda", dtype=torch.int8)
    xs = torch.empty(M, K // 64, device="cuda", dtype=torch.float32)
    h = torch.empty(M * 8, 512, device="cuda", dtype=torch.bfloat16)
    hq = torch.empty(M * 8, 512, device="cuda", dtype=torch.int8)
    hs = torch.empty(M * 8, 8, device="cuda", dtype=torch.float32)
    out = torch.empty(M, 2048, device="cuda", dtype=torch.bfloat16)
    lib.moe_dp4a_smallm_forward(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(w13.data_ptr()),
        ctypes.c_void_p(w13s.data_ptr()), ctypes.c_void_p(w2.data_ptr()), ctypes.c_void_p(w2s.data_ptr()),
        ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(tw.data_ptr()),
        ctypes.c_void_p(xq.data_ptr()), ctypes.c_void_p(xs.data_ptr()), ctypes.c_void_p(h.data_ptr()),
        ctypes.c_void_p(hq.data_ptr()), ctypes.c_void_p(hs.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        M, 0, 0, None)
    torch.cuda.synchronize()

    xq_ref = xq.float() * xs.repeat_interleave(64, 1)
    gate = torch.einsum('mk,eik->mei', xq_ref, w13.float()[:, :512, :] * w13s[:, :512, None])
    up = torch.einsum('mk,eik->mei', xq_ref, w13.float()[:, 512:, :] * w13s[:, 512:, None])
    g = torch.nn.functional.silu(gate) * up
    gq = g.reshape(M * 8, 512)
    hq_ref = hq.float() * hs.repeat_interleave(64, 1)
    dn = torch.einsum('mi,eni->mn', hq_ref, w2.float() * w2s[:, :, None])
    dn = dn.reshape(M, 8, 2048)
    idx = ids.long()
    res = (dn * tw[..., None]).sum(1)
    # g reference uses float16 quantization of silu*up: compare ours vs bf16-rounded g
    cosg = torch.nn.functional.cosine_similarity(h.float().flatten(), g.reshape(-1).float().flatten(), dim=0).item()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), res.flatten(), dim=0).item()
    return dict(M=M, cos_gate_h=round(cosg, 6), cos_out=round(cos, 6))


m = [moe_case(M) for M in (1, 2, 4, 6, 8)]
print("MOE", json.dumps(m), flush=True)
