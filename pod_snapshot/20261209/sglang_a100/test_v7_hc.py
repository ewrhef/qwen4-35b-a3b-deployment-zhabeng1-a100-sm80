#!/usr/bin/env python3
import ctypes, os, time, torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v7.so")
lib.hc_mix_fp8_forward.restype = ctypes.c_int
lib.hc_mix_bf16_v7_forward.restype = ctypes.c_int

M_LIST = [1, 4]
HC, HS, LR, K = 4, 2048, 256, 8192
results = []

def ref(x, wd, wu):
    t = F.linear(x, wd) / HC
    t2 = t * torch.sigmoid(t)
    g = F.linear(t2, wu).view(x.shape[0], HC, HS)
    return (torch.sigmoid(g) * x.view(x.shape[0], HC, HS)).sum(dim=1) / HC

def q_fp8(w):
    amax = w.data.abs().amax(dim=1, keepdim=True).float()
    sc = (amax / 448.0).clamp(min=1e-8)
    wq = (w.data.float() / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return wq, sc.reshape(-1).contiguous()

for M in M_LIST:
    x = torch.randn(M, HC * HS, device=dev, dtype=torch.bfloat16)
    wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
    wu = torch.randn(HC * HS, LR, device=dev, dtype=torch.bfloat16) * 0.02
    ref_out = ref(x, wd, wu)

    # bf16 v7
    out = torch.empty(M, HS, device=dev, dtype=torch.bfloat16)
    t2 = torch.empty(M, LR, device=dev, dtype=torch.float32)
    rc = lib.hc_mix_bf16_v7_forward(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wd.data_ptr()),
        ctypes.c_void_p(wu.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(t2.data_ptr()), M, HC, HS, LR, K,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    md = (ref_out.float() - out.float()).abs().max().item()
    cos = F.cosine_similarity(ref_out.flatten().float(), out.flatten().float(), 0).item()
    results.append(("bf16_v7", M, rc, cos, md))
    print(f"bf16_v7 M={M} rc={rc} cos={cos:.9f} maxdiff={md:.6g}")

    # fp8
    wdq, wds = q_fp8(wd)
    wuq, wus = q_fp8(wu)
    wd_deq = (wdq.view(torch.float8_e4m3fn).float() * wds[:, None]).bfloat16()
    wu_deq = (wuq.view(torch.float8_e4m3fn).float() * wus[:, None]).bfloat16()
    ref_fp8 = ref(x, wd_deq, wu_deq)
    out2 = torch.empty(M, HS, device=dev, dtype=torch.bfloat16)
    t22 = torch.empty(M, LR, device=dev, dtype=torch.float32)
    rc2 = lib.hc_mix_fp8_forward(
        ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wdq.data_ptr()),
        ctypes.c_void_p(wds.data_ptr()), ctypes.c_void_p(wuq.data_ptr()),
        ctypes.c_void_p(wus.data_ptr()), ctypes.c_void_p(out2.data_ptr()),
        ctypes.c_void_p(t22.data_ptr()), M, HC, HS, LR, K,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize()
    md2 = (ref_fp8.float() - out2.float()).abs().max().item()
    cos2 = F.cosine_similarity(ref_fp8.flatten().float(), out2.flatten().float(), 0).item()
    results.append(("fp8_v7", M, rc2, cos2, md2))
    print(f"fp8_v7  M={M} rc={rc2} cos={cos2:.9f} maxdiff={md2:.6g}")

    # timing
    for name, fn in [("bf16", lib.hc_mix_bf16_v7_forward), ("fp8", lib.hc_mix_fp8_forward)]:
        for _ in range(10): fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wd.data_ptr()), ctypes.c_void_p(wu.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(t2.data_ptr()), M, HC, HS, LR, K, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)) if name == "bf16" else fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wdq.data_ptr()), ctypes.c_void_p(wds.data_ptr()), ctypes.c_void_p(wuq.data_ptr()), ctypes.c_void_p(wus.data_ptr()), ctypes.c_void_p(out2.data_ptr()), ctypes.c_void_p(t22.data_ptr()), M, HC, HS, LR, K, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            if name == "bf16":
                fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wd.data_ptr()), ctypes.c_void_p(wu.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(t2.data_ptr()), M, HC, HS, LR, K, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
            else:
                fn(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(wdq.data_ptr()), ctypes.c_void_p(wds.data_ptr()), ctypes.c_void_p(wuq.data_ptr()), ctypes.c_void_p(wus.data_ptr()), ctypes.c_void_p(out2.data_ptr()), ctypes.c_void_p(t22.data_ptr()), M, HC, HS, LR, K, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
        torch.cuda.synchronize()
        print(f"time {name} M={M} {(time.perf_counter()-t0)/100*1e6:.2f} us")

ok = all(r[2] == 0 and r[3] >= 0.99999 and (r[4] < 1e-3 if r[0].startswith("bf16") else True) for r in results)
print("ALL_OK" if ok else "FAIL")
for r in results: print(r)
