#!/usr/bin/env python3
"""HC2 mix kernel 离线自检 + 新旧对比微基准（真实形状 hc=4 hs=2048 lowrank=256）。
对照：fp32 参考（与 hyperconnection._mix_compute 同公式）。通过：cos≥0.9999、max_abs≤0.02×max(1,|ref|max)（bf16 输出舍入量级）；graph 回放逐位一致；
两次运行逐位一致（确定性）。旧 kernel = 生产 hc_mix.fused_hc_mix（v4.so smallM / persistent Triton）。输出 HC2_SELFTEST_OK/FAIL。"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zb1_ops as Z
os.environ["QWEN4_HC_V2"] = "1"
torch.manual_seed(0)
dev = torch.device("cuda")
HC, HS, LR = 4, 2048, 256
K = HC * HS
wd = (torch.randn(LR, K, device=dev) * 0.02).bfloat16()
wu = (torch.randn(K, LR, device=dev) * 0.05).bfloat16()
try:
    from sglang.kernels.ops.gemm import hc_mix as HM
    old = getattr(HM.fused_hc_mix, "_zb1_orig", HM.fused_hc_mix)
except Exception as e:
    old = None; print("old import failed", e)
new = Z.wrap_fused_hc_mix(old if old is not None else (lambda *a: (_ for _ in ()).throw(RuntimeError("no fallback"))))
def ref(x):
    xf = x.float()
    t = torch.nn.functional.silu((xf @ wd.float().t()) / HC)
    g = torch.sigmoid(t @ wu.float().t()).unflatten(-1, (HC, HS))
    return (g * xf.unflatten(-1, (HC, HS))).mean(-2)
res, ok = {"cases": []}, True
for M in (1, 2, 3, 4, 5, 8, 12, 16):
    x = torch.randn(M, K, device=dev).bfloat16()
    o = new(x, wd, wu, HC, HS); o2 = new(x, wd, wu, HC, HS); r = ref(x)
    cos = torch.nn.functional.cosine_similarity(o.float().flatten(), r.flatten(), 0).item()
    md = (o.float() - r).abs().max().item()
    det = bool(torch.equal(o, o2))
    d = {"M": M, "cos": cos, "max_abs": md, "deterministic": det}
    if old is not None:
        ob = old(x, wd, wu, HC, HS).float()
        d["old_max_abs_vs_ref"] = (ob - r).abs().max().item()
    good = cos >= 0.9999 and md <= 0.02 * max(1.0, r.abs().max().item()) and det
    d["ok"] = good; ok &= good; res["cases"].append(d); print(d, flush=True)
x = torch.randn(4, K, device=dev).bfloat16(); sx = x.clone()
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(2): new(sx, wd, wu, HC, HS)
torch.cuda.current_stream().wait_stream(s)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    go = new(sx, wd, wu, HC, HS)
x2 = torch.randn(4, K, device=dev).bfloat16(); sx.copy_(x2); g.replay(); torch.cuda.synchronize()
res["graph_bitwise_equal"] = bool(torch.equal(go, new(x2, wd, wu, HC, HS))); ok &= res["graph_bitwise_equal"]
def tm(fn, n=500):
    for _ in range(20): fn()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6
def tm_graph(fn, x):
    sx = x.clone(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn(sx)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(20): fn(sx)
    return tm(g.replay, 50) / 20
res["us_graph"] = {}
for M in (1, 2, 4, 8, 16):
    x = torch.randn(M, K, device=dev).bfloat16()
    d = {"new": tm_graph(lambda a: new(a, wd, wu, HC, HS), x)}
    if old is not None:
        try:
            d["old"] = tm_graph(lambda a: old(a, wd, wu, HC, HS), x)
        except Exception as e:
            d["old_err"] = repr(e)[:200]
    res["us_graph"][M] = d; print("M", M, d, flush=True)
res["ok"] = ok
os.makedirs("/data/zb1/results/ITER_01/microbench", exist_ok=True)
json.dump(res, open("/data/zb1/results/ITER_01/microbench/hc2.json", "w"), indent=1)
print("HC2_SELFTEST_OK" if ok else "HC2_SELFTEST_FAIL")
sys.exit(0 if ok else 1)
