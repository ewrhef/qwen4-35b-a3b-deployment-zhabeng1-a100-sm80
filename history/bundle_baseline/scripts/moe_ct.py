import ctypes, torch

_lib = ctypes.CDLL("/opt/moe_dp4a.so")
_lib.moe_dp4a_forward.restype = ctypes.c_int
_argt = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
_lib.moe_dp4a_forward.argtypes = _argt

_CACHE = {}


def _bufs(M, K, I, N, topk, dev):
    key = (M, K, I, N, topk, dev)
    if key not in _CACHE:
        _CACHE[key] = dict(
            xq=torch.empty(M, K, dtype=torch.int8, device=dev),
            xs=torch.empty(M, dtype=torch.float32, device=dev),
            h=torch.empty(M, topk, I, dtype=torch.bfloat16, device=dev),
            out=torch.empty(M, N, dtype=torch.bfloat16, device=dev),
            d_nb=torch.empty(1, dtype=torch.int32, device=dev),
            b_exp=torch.empty(256, dtype=torch.int32, device=dev),
            b_pair=torch.empty(256 * 32, dtype=torch.int32, device=dev),
            b_cnt=torch.empty(256, dtype=torch.int32, device=dev),
        )
    return _CACHE[key]


def moe_forward(x, w13, w13s, w2, w2s, topk_ids, topk_w):
    M, K = x.shape
    E, I2, _ = w13.shape
    I = I2 // 2
    N = w2.shape[1]
    topk = topk_ids.shape[1]
    b = _bufs(M, K, I, N, topk, x.device)
    st = torch.cuda.current_stream().cuda_stream
    rc = _lib.moe_dp4a_forward(
        x.data_ptr(), w13.data_ptr(), w13s.data_ptr(),
        w2.data_ptr(), w2s.data_ptr(),
        topk_ids.data_ptr(), topk_w.data_ptr(),
        b["xq"].data_ptr(), b["xs"].data_ptr(), b["h"].data_ptr(), b["out"].data_ptr(),
        b["d_nb"].data_ptr(), b["b_exp"].data_ptr(), b["b_pair"].data_ptr(), b["b_cnt"].data_ptr(),
        M, K, E, I, N, topk, st,
    )
    if rc != 0:
        raise RuntimeError(f"moe_dp4a rc={rc}")
    return b["out"], b


def ref_forward(x, w13, w13s, w2, w2s, topk_ids, topk_w, dtype=torch.float32):
    w13f = w13.to(dtype) * w13s.to(dtype).unsqueeze(-1)
    w2f = w2.to(dtype) * w2s.to(dtype).unsqueeze(-1)
    M, K = x.shape
    topk = topk_ids.shape[1]
    I = w2.shape[2]
    out = torch.zeros(M, w2.shape[1], dtype=torch.float32, device=x.device)
    xf = x.float()
    for m in range(M):
        for s in range(topk):
            e = int(topk_ids[m, s])
            g = xf[m] @ w13f[e, :I].float().T
            u = xf[m] @ w13f[e, I:].float().T
            hh = torch.nn.functional.silu(g) * u
            out[m] += float(topk_w[m, s]) * (hh @ w2f[e].float().T)
    return out.to(torch.bfloat16)
