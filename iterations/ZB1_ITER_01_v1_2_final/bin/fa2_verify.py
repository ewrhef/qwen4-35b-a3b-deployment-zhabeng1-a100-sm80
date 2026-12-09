#!/usr/bin/env python3
"""T09：确认装上的是真 FA2（不是 shim），对比数值与 PyTorch SDPA，测速度。"""
import json, os, time, torch
import flash_attn
from flash_attn import flash_attn_varlen_func
f = flash_attn.__file__
import importlib
real = importlib.util.find_spec("flash_attn_2_cuda") is not None and "shim" not in open(f).read()[:4000].lower()
torch.manual_seed(0)
res = {"fa2_file": f, "fa2_version": getattr(flash_attn, "__version__", "?"), "fa2_real": real}
errs, sp = [], []
for hd in (128, 256):
    lens = [3000, 1500, 4096]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device="cuda")
    T, H, KV = sum(lens), 16, 4
    q = torch.randn(T, H, hd, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, KV, hd, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(T, KV, hd, device="cuda", dtype=torch.bfloat16)
    def fa():
        return flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), causal=True)
    def sd():
        outs = []
        for i in range(len(lens)):
            s, e = cu[i].item(), cu[i + 1].item()
            qq = q[s:e].transpose(0, 1).unsqueeze(0)
            kk = k[s:e].repeat_interleave(H // KV, 1).transpose(0, 1).unsqueeze(0)
            vv = v[s:e].repeat_interleave(H // KV, 1).transpose(0, 1).unsqueeze(0)
            outs.append(torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, is_causal=True)[0].transpose(0, 1))
        return torch.cat(outs)
    a, b = fa(), sd()
    errs.append(float((a.float() - b.float()).abs().max()))
    def tm(fn):
        for _ in range(3): fn()
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(20): fn()
        torch.cuda.synchronize(); return (time.perf_counter() - t) / 20
    sp.append(tm(sd) / tm(fa))
res["fa2_max_abs_err"] = max(errs)
res["fa2_vs_shim_speedup"] = round(min(sp), 3)
os.makedirs("/data/zb1/results/ITER_01/toolchain", exist_ok=True)
json.dump(res, open("/data/zb1/results/ITER_01/toolchain/fa2_verify.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print("FA2_REAL_OK" if real and max(errs) < 0.05 else "FA2_NOT_OK")
