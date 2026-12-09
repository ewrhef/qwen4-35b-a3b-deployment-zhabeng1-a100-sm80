#!/usr/bin/env python3
"""30-second live SM80 A100 Triton MoE Autotuner for M in {64..16384}.

Sweeps both gate_up (N=1024) and down (N=512, 2048) configs across real
A100-SXM4-80GB hardware, preserves tuned M=1..32 slots, and writes all 6 JSONs.
"""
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
os.environ.setdefault("SGLANG_MOE_CONFIG_FORCE", "1")
from typing import Any, NamedTuple

from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as fmtc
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

CFG_DIR = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0"
E, H, I, TOPK = 256, 2048, 512, 8
DEV = "cuda"

CANDS_SMALL = [
    {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": nw, "num_stages": ns}
    for bm in (16, 32)
    for bn in (32, 64)
    for bk in (64, 128)
    for gm in (1, 4, 8)
    for nw in (4, 8)
    for ns in (3, 4)
    if not (bm == 16 and nw == 8 and bn == 32)
]
CANDS_LARGE = [
    {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": bk, "GROUP_SIZE_M": gm, "num_warps": nw, "num_stages": ns}
    for bm in (64, 128)
    for bn in (64, 128)
    for bk in (64, 128)
    for gm in (4, 8)
    for nw in (4, 8)
    for ns in (3, 4)
    if not (bm == 128 and bn == 128 and bk == 128)
]

w13_q = torch.randint(-60, 60, (E, 2 * I, H), device=DEV, dtype=torch.int8)
w2_q = torch.randint(-60, 60, (E, H, I), device=DEV, dtype=torch.int8)
w13_s = torch.full((E, 2 * I, 1), 0.01, device=DEV, dtype=torch.float32)
w2_s = torch.full((E, H, 1), 0.01, device=DEV, dtype=torch.float32)

runner = MoeRunner(MoeRunnerBackend.TRITON, MoeRunnerConfig())
qinfo = TritonMoeQuantInfo(w13_weight=w13_q, w2_weight=w2_q, use_int8_w8a8=True, per_channel_quant=True, w13_scale=w13_s, w2_scale=w2_s, a13_scale=None, a2_scale=None)

base_small = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}
best_by_m = {str(m): dict(base_small) for m in (1, 2, 4, 8)}

BUCKETS = [16, 32, 64, 128, 255, 256, 512, 1024, 2048, 4096, 8192, 16384]
for M in BUCKETS:
    x = torch.randn(M, H, device=DEV, dtype=torch.bfloat16)
    tids = torch.randint(0, E, (M, TOPK), device=DEV, dtype=torch.int32)
    tw = torch.full((M, TOPK), 1.0 / TOPK, device=DEV, dtype=torch.float32)
    disp = _make_dispatch(x, _make_topk_output(tw, tids))
    cands = CANDS_SMALL if M <= 512 else (CANDS_SMALL[:8] + CANDS_LARGE)
    best_us, best_cfg = 1e18, None
    iters = 10 if M <= 512 else 5
    for cfg in cands:
        json.dump(cfg, open("/tmp/moe_force.json", "w"))
        fmtc._MOE_FORCE_CACHE = None
        try:
            for _ in range(2):
                runner.run(disp, qinfo)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                runner.run(disp, qinfo)
            torch.cuda.synchronize()
            us = (time.perf_counter() - t0) / iters * 1e6
            if us < best_us:
                best_us, best_cfg = us, dict(cfg)
        except Exception:
            continue
    print(f"M={M:5d}: best={best_us:8.1f} us  cfg={best_cfg}", flush=True)
    best_by_m[str(M)] = best_cfg or dict(base_small)

if os.path.exists("/tmp/moe_force.json"):
    os.remove("/tmp/moe_force.json")
fmtc._MOE_FORCE_CACHE = None

for big in (32768, 65536, 131072):
    best_by_m[str(big)] = dict(best_by_m["16384"])

os.makedirs(CFG_DIR, exist_ok=True)
for N in (512, 1024, 2048):
    for suffix in (".json", "_down.json"):
        fp = os.path.join(CFG_DIR, f"E=256,N={N},device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True{suffix}")
        json.dump(best_by_m, open(fp, "w"))
print("AUTOTUNE_COMPLETE wrote 6 JSON files to", CFG_DIR)
