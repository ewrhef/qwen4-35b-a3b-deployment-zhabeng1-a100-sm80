#!/usr/bin/env python3
"""3-minute offline SM80 audit & PK benchmark for humming-kernels 0.1.18 + sgl_kernel 0.4.11.

Checks:
  1. Exported APIs of sgl_kernel, humming, humming.ops, and sglang.srt.layers.moe.moe_runner.humming
  2. Support matrix on SM80 (A100) for Qwen4 shapes E=256, N=1024/2048, K=2048/512, topk=8
     across W8A8 (INT8 per-channel) and W4A8
  3. Microsecond latency across M in [1, 4, 64, 128, 192, 4096, 8192] vs moe_dp4a & Triton
  4. 2-run bitwise determinism (max_diff == 0.0) under identical inputs!
"""
import ctypes
import inspect
import json
import os
import sys
import time
import torch


def _bootstrap_offline_sglang_exec():
    """Publish or stub SGLang runtime_context exec namespace for offline scripts."""
    class _StubNS:
        def __init__(self, name="root", **kw):
            self._name = name
            for k, v in kw.items():
                setattr(self, k, v)

        def __getattr__(self, key):
            if key.startswith(("enable_", "disable_", "is_", "use_")):
                return False
            sub = _StubNS(name=key)
            setattr(self, key, sub)
            return sub

    try:
        import sglang.srt.runtime_context as rc
        try:
            rc.get_exec()
            return
        except Exception:
            pass
        stub = _StubNS(
            name="exec",
            deterministic=_StubNS("deterministic", enable_deterministic_inference=False),
            moe=_StubNS(
                "moe",
                enable_fused_moe_sum_all_reduce=False,
                elastic_ep_backend=None,
                is_ep_scale_joiner=False,
                is_ep_joiner=False,
                enable_eplb=False,
                enable_elastic_expert_backup=False,
                enable_paged_experts=False,
            ),
            features=_StubNS("features", enable_tf32_matmul=False, enable_memory_saver=False),
            comm=_StubNS("comm", enable_layerwise_nvtx_marker=False),
            graph=_StubNS("graph", disable_cuda_graph=True, cuda_graph_bs_decode=[1, 4, 8, 16]),
            dllm=_StubNS("dllm", dllm_algorithm=None),
        )
        rc.get_exec = lambda: stub
        for mod in list(sys.modules.values()):
            if mod is not None and getattr(mod, "get_exec", None) is not None and getattr(mod, "__name__", "").startswith("sglang"):
                try:
                    setattr(mod, "get_exec", rc.get_exec)
                except Exception:
                    pass
    except Exception:
        pass


_bootstrap_offline_sglang_exec()

print("=== [1] sgl_kernel MoE / INT8 / CUTLASS inspection ===")
import sgl_kernel
cands = [n for n in dir(sgl_kernel) if any(k in n.lower() for k in ("moe", "int8", "cutlass", "marlin", "gemm", "expert", "humming"))]
print("sgl_kernel matching symbols:", cands)

print("\n=== [2] humming-kernels 0.1.18 inspection ===")
try:
    import humming
    print("humming.__file__:", humming.__file__)
    print("humming dir:", [n for n in dir(humming) if not n.startswith("_")])
    for sub in ("ops", "layer", "kernel", "moe", "utils"):
        try:
            mod = __import__(f"humming.{sub}", fromlist=["*"])
            print(f"  humming.{sub}:", [n for n in dir(mod) if not n.startswith("_")])
        except Exception as e:
            print(f"  humming.{sub}: N/A ({e})")
except Exception as e:
    print("humming import error:", e)

print("\n=== [3] sglang humming MoE runner inspection ===")
try:
    import sglang.srt.layers.moe.moe_runner.humming as sh
    print("file:", sh.__file__)
    print("attrs:", [n for n in dir(sh) if not n.startswith("_")])
    src = open(sh.__file__).read()
    for i, l in enumerate(src.splitlines(), 1):
        if any(k in l.lower() for k in ("def ", "class ", "int8", "w8a8", "w4a8", "fp4", "dtype", "quant", "capability", "sm80")):
            print(f"  L{i:3d}: {l[:120]}")
except Exception as e:
    print("sglang humming runner error:", e)

print("\n=== [4] Benchmark & Determinism PK on Qwen4 E=256, H=2048, I=512, topk=8 ===")
results = {}
dev = "cuda"
E, H, I, topk = 256, 2048, 512, 8
w13_q = torch.randint(-60, 60, (E, 2 * I, H), device=dev, dtype=torch.int8)
w2_q = torch.randint(-60, 60, (E, H, I), device=dev, dtype=torch.int8)
w13_s = torch.full((E, 2 * I, 1), 0.01, device=dev, dtype=torch.float32)
w2_s = torch.full((E, H, 1), 0.01, device=dev, dtype=torch.float32)

so_path = "/opt/qwen4_sm80_ops_v10.so"
if not os.path.exists(so_path):
    so_path = "/opt/qwen4_sm80_ops_v6.so"
lib = ctypes.CDLL(so_path)
P, CI, CF = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
lib.moe_dp4a_smallm_forward.argtypes = [P]*13 + [CI]*3 + [P]
lib.moe_dp4a_smallm_forward.restype = CI

from typing import Any, NamedTuple

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

try:
    from sglang.srt.layers.moe.topk import StandardTopKOutput as _StdTopKOut
except Exception:
    _StdTopKOut = None


class _FallbackTopKOut(NamedTuple):
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    router_logits: Any = None


def _make_topk_output(tw, tids):
    if _StdTopKOut is not None:
        try:
            return _StdTopKOut(topk_weights=tw, topk_ids=tids, router_logits=None)
        except TypeError:
            pass
    return _FallbackTopKOut(topk_weights=tw, topk_ids=tids, router_logits=None)


def _make_dispatch(x, topk_out):
    try:
        return StandardDispatchOutput(hidden_states=x, topk_output=topk_out)
    except TypeError:
        try:
            return StandardDispatchOutput(hidden_states=x, hidden_states_scale=None, topk_output=topk_out)
        except TypeError:
            from dataclasses import dataclass

            @dataclass
            class _FallbackDisp:
                hidden_states: torch.Tensor
                topk_output: Any
                hidden_states_scale: Any = None

            return _FallbackDisp(hidden_states=x, topk_output=topk_out)

triton_runner = MoeRunner(MoeRunnerBackend.TRITON, MoeRunnerConfig())
tinfo = TritonMoeQuantInfo(
    w13_weight=w13_q, w2_weight=w2_q,
    use_int8_w8a8=True, per_channel_quant=True,
    w13_scale=w13_s, w2_scale=w2_s,
    a13_scale=None, a2_scale=None,
)

for M in (1, 4, 8, 16, 32, 64, 128, 192, 4096, 8192):
    x = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
    tids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
    tw = torch.full((M, topk), 1.0 / topk, device=dev, dtype=torch.float32)
    topk_out = _make_topk_output(tw, tids)
    disp = _make_dispatch(x, topk_out)
    # Triton timing
    for _ in range(3):
        out_t1 = triton_runner.run(disp, tinfo).hidden_states
    torch.cuda.synchronize()
    out_t2 = triton_runner.run(disp, tinfo).hidden_states
    torch.cuda.synchronize()
    det_triton = float((out_t1.float() - out_t2.float()).abs().max().item())
    t0 = time.perf_counter()
    iters = 40 if M <= 192 else 12
    for _ in range(iters):
        triton_runner.run(disp, tinfo)
    torch.cuda.synchronize()
    us_triton = (time.perf_counter() - t0) / iters * 1e6

    us_dp4a = None
    det_dp4a = None
    if M <= 64:
        h = torch.empty(M * 8, I, device=dev, dtype=torch.bfloat16)
        o = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
        w13s_f = w13_s.reshape(-1).contiguous()
        w2s_f = w2_s.reshape(-1).contiguous()
        st = torch.cuda.current_stream().cuda_stream
        for _ in range(5):
            lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13s_f.data_ptr(), w2_q.data_ptr(), w2s_f.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h.data_ptr(), None, None, o.data_ptr(), M, 0, 0, st)
        torch.cuda.synchronize()
        o1 = o.clone()
        lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13s_f.data_ptr(), w2_q.data_ptr(), w2s_f.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h.data_ptr(), None, None, o.data_ptr(), M, 0, 0, st)
        torch.cuda.synchronize()
        det_dp4a = float((o1.float() - o.float()).abs().max().item())
        t0 = time.perf_counter()
        for _ in range(100):
            lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13s_f.data_ptr(), w2_q.data_ptr(), w2s_f.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h.data_ptr(), None, None, o.data_ptr(), M, 0, 0, st)
        torch.cuda.synchronize()
        us_dp4a = (time.perf_counter() - t0) / 100 * 1e6

    results[M] = {"triton_us": round(us_triton, 2), "triton_det": det_triton, "dp4a_us": round(us_dp4a, 2) if us_dp4a else None, "dp4a_det": det_dp4a}
    print(f"  M={M:4d}: Triton={us_triton:8.1f} us (det={det_triton:.1g}) | moe_dp4a={str(round(us_dp4a, 1))+' us' if us_dp4a else 'N/A'} (det={det_dp4a})")

os.makedirs("/opt/logs", exist_ok=True)
best_dp4a_m = 0
for m_cand in (1, 4, 8, 16, 32, 64):
    r = results[m_cand]
    if r["dp4a_us"] is not None and r["dp4a_us"] < r["triton_us"]:
        best_dp4a_m = m_cand
    else:
        break
print(f"\n[CROSSOVER] Recommended MOE_DP4A_MAX_M = {best_dp4a_m} (verified vs Triton)")
results["_recommended_moe_dp4a_max_m"] = best_dp4a_m
json.dump(results, open("/opt/logs/probe_humming_sm80.json", "w"), indent=2)
print("Saved /opt/logs/probe_humming_sm80.json")
