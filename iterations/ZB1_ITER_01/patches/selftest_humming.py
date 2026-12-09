#!/usr/bin/env python3
"""Humming 接入自检：构造真实形状的小型 W8A8 MoE 层（E=32，便于快速打包），调用生产模块
qwen4_humming_moe.maybe_prepare_humming_layer + run_humming_moe，对照 fp32 参考。输出 HUMMING_SELFTEST_OK/FAIL。"""
import json, os, sys, traceback, types
import torch
os.environ.setdefault("QWEN4_MOE_HUMMING", "w8a8")
os.environ["QWEN4_HUMMING_FREE_ORIG"] = "0"
res = {"ok": False}
try:
    import humming  # noqa
    res["humming_version"] = getattr(humming, "__version__", "?")
    from sglang.srt.models import qwen4_humming_moe as H
    torch.manual_seed(0); dev = torch.device("cuda")
    E, K, I, TOPK = 32, 2048, 512, 8
    layer = torch.nn.Module()
    layer.w13_weight = torch.nn.Parameter(torch.randint(-127, 128, (E, 2 * I, K), dtype=torch.int8, device=dev), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(torch.randint(-127, 128, (E, K, I), dtype=torch.int8, device=dev), requires_grad=False)
    layer.w13_weight_scale = torch.nn.Parameter(torch.rand(E, 2 * I, 1, device=dev) * 2e-4 + 1e-4, requires_grad=False)
    layer.w2_weight_scale = torch.nn.Parameter(torch.rand(E, K, 1, device=dev) * 2e-4 + 1e-4, requires_grad=False)
    layer.num_experts = E; layer.top_k = TOPK; layer.hidden_size = K; layer.intermediate_size_per_partition = I; layer.layer_id = 0
    cfg = types.SimpleNamespace(top_k=TOPK, num_experts=E, activation="silu", apply_router_weight_on_input=False,
                                routed_scaling_factor=1.0, inplace=False, no_combine=False, gemm1_alpha=None, gemm1_clamp_limit=None)
    ready = H.maybe_prepare_humming_layer(layer, cfg); res["ready"] = bool(ready)
    if not ready:
        raise RuntimeError("maybe_prepare_humming_layer returned False")
    worst = 1.0
    for M in (1, 4, 16, 64, 256):
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device=dev)[:TOPK] for _ in range(M)]).int()
        tw = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
        to = types.SimpleNamespace(topk_weights=tw, topk_ids=ids, router_logits=None)
        disp = types.SimpleNamespace(hidden_states=x, topk_output=to)
        r = H.run_humming_moe(layer, disp, cfg)
        if r is None:
            raise RuntimeError(f"run_humming_moe returned None at M={M}")
        o = r.hidden_states.float()
        ref = torch.zeros(M, K, device=dev)
        for e in range(E):
            sel = (ids == e).nonzero()
            if sel.numel() == 0: continue
            t, s = sel[:, 0], sel[:, 1]
            gu = x[t].float() @ (layer.w13_weight[e].float() * layer.w13_weight_scale[e]).t()
            hh = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
            ref.index_add_(0, t, tw[t, s, None] * (hh @ (layer.w2_weight[e].float() * layer.w2_weight_scale[e]).t()))
        cos = torch.nn.functional.cosine_similarity(o.flatten(), ref.flatten(), 0).item()
        res[f"cos_M{M}"] = cos; worst = min(worst, cos); print("M", M, "cos", cos, flush=True)
    res["ok"] = worst >= 0.999
except Exception:
    res["error"] = traceback.format_exc()[-3000:]
    print(res["error"])
os.makedirs("/data/zb1/results/ITER_01/microbench", exist_ok=True)
json.dump(res, open("/data/zb1/results/ITER_01/microbench/humming.json", "w"), indent=1)
print("HUMMING_SELFTEST_OK" if res["ok"] else "HUMMING_SELFTEST_FAIL")
sys.exit(0 if res["ok"] else 1)
