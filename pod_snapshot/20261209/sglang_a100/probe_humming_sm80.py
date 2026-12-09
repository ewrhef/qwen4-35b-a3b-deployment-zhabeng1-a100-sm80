#!/usr/bin/env python3
"""V11 SM80 Humming (Ant Group + vLLM humming-kernels) 5-way PK & Auto-Router Builder.

Benchmarks on A100 SM80 (E=256, H=2048, I=512, topk=8) across:
  M in [1, 4, 8, 16, 32, 64, 128, 192, 4096, 8192]
Comparing:
  1. moe_dp4a (custom SM80 small-M kernel)
  2. Triton (tuned W8A8 MoE)
  3. Humming W8A8 (prod & batch-invariant)
  4. Humming W4A8 (INT4 x INT8, SM80 624 TOPS path)
  5. Humming W4A16 (INT4 x BF16, checks finiteness for SM80 Issue #217)
Plus Qwen4 Dense GEMM shapes (M=1, 4, 16, 64, 4096).
Outputs:
  - /data/control/v11_moe_routing.json
  - /opt/logs/probe_humming_sm80.json
"""
import ctypes
import importlib.metadata
import json
import os
import sys
import time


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


def main():
    import torch
    import torch.nn.functional as F
    from typing import Any, NamedTuple

    if not torch.cuda.is_available():
        print("CUDA unavailable; cannot run SM80 probe", file=sys.stderr)
        return 1

    os.environ.setdefault("HUMMING_CACHE_DIR", "/data/humming_cache")
    os.makedirs(os.environ["HUMMING_CACHE_DIR"], exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "2")
    _bootstrap_offline_sglang_exec()

    print("=== [1] Package & API Audit (Humming SM80 V11) ===")
    try:
        hver = importlib.metadata.version("humming-kernels")
    except Exception:
        hver = "unknown"
    print("humming-kernels version:", hver)

    from sglang.srt.models.qwen4_humming_moe import (
        _build_humming_layer,
        _fp32_ref_moe,
        _run_ctx_moe_raw,
        dequantize_sym_int4_to_bf16_chunked,
        quantize_int8_experts_to_sym_int4_chunked,
    )

    import sgl_kernel
    print("sgl_kernel symbols:", [n for n in dir(sgl_kernel) if any(k in n.lower() for k in ("moe", "int8", "cutlass", "humming"))][:20])

    dev = "cuda"
    E, H, I, topk = 256, 2048, 512, 8
    w13_q = torch.randint(-60, 60, (E, 2 * I, H), device=dev, dtype=torch.int8)
    w2_q = torch.randint(-60, 60, (E, H, I), device=dev, dtype=torch.int8)
    w13_s = torch.full((E, 2 * I, 1), 0.01, device=dev, dtype=torch.float32)
    w2_s = torch.full((E, H, 1), 0.01, device=dev, dtype=torch.float32)

    so_path = "/opt/qwen4_sm80_ops_v11.so"
    if not os.path.exists(so_path):
        so_path = "/opt/qwen4_sm80_ops_v10.so"
    lib = ctypes.CDLL(so_path)
    P, CI = ctypes.c_void_p, ctypes.c_int
    lib.moe_dp4a_smallm_forward.argtypes = [P] * 13 + [CI] * 3 + [P]
    lib.moe_dp4a_smallm_forward.restype = CI

    from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

    try:
        from sglang.srt.layers.moe.topk import StandardTopKOutput as _StdTopKOut
    except Exception:
        _StdTopKOut = None

    class _FallbackTopKOut(NamedTuple):
        topk_weights: Any
        topk_ids: Any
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
            from dataclasses import dataclass

            @dataclass
            class _FallbackDisp:
                hidden_states: Any
                topk_output: Any
                hidden_states_scale: Any = None
                hidden_states_pre_quant: Any = None

            return _FallbackDisp(hidden_states=x, topk_output=topk_out)

    triton_runner = MoeRunner(MoeRunnerBackend.TRITON, MoeRunnerConfig())
    tinfo = TritonMoeQuantInfo(
        w13_weight=w13_q, w2_weight=w2_q,
        use_int8_w8a8=True, per_channel_quant=True,
        w13_scale=w13_s, w2_scale=w2_s,
        a13_scale=None, a2_scale=None,
    )

    # Prepare Humming candidate contexts (W8A8 prod, W8A8 det, W4A8, W4A16)
    humming_ctxs = {}
    w13_bf = (w13_q.float() * w13_s).to(torch.bfloat16)
    w2_bf = (w2_q.float() * w2_s).to(torch.bfloat16)
    q13_4, gs13_4 = quantize_int8_experts_to_sym_int4_chunked(w13_q, w13_s, group_size=128)
    bf13_4 = dequantize_sym_int4_to_bf16_chunked(q13_4, gs13_4, group_size=128)
    q2_4, gs2_4 = quantize_int8_experts_to_sym_int4_chunked(w2_q, w2_s, group_size=128)
    bf2_4 = dequantize_sym_int4_to_bf16_chunked(q2_4, gs2_4, group_size=128)
    del q13_4, gs13_4, q2_4, gs2_4

    specs = [
        ("humming_w8a8", {"dtype": "int8"}, {"dtype": "int8"}, w13_bf, w2_bf, False),
        ("humming_w8a8_det", {"dtype": "int8"}, {"dtype": "int8"}, w13_bf, w2_bf, True),
        ("humming_w4a8", {"dtype": "int4", "group_size": 128}, {"dtype": "int8"}, bf13_4, bf2_4, False),
        ("humming_w4a16", {"dtype": "int4", "group_size": 128}, None, bf13_4, bf2_4, False),
    ]
    for cname, wcfg, acfg, wb13, wb2, bi in specs:
        try:
            hl13 = _build_humming_layer(2 * I, H, E, wcfg, acfg, "indexed", bi, torch.device(dev))
            hl2 = _build_humming_layer(H, I, E, wcfg, acfg, "indexed", bi, torch.device(dev))
            if hl13 is None or hl2 is None:
                print(f"  [{cname}] HummingLayer unavailable")
                continue
            hl13.load_from_unquantized(wb13)
            hl2.load_from_unquantized(wb2)
            hl13.transform()
            hl2.transform()
            humming_ctxs[cname] = {
                "kind": "humming_layer", "hl13": hl13, "hl2": hl2,
                "num_experts": E, "hidden_size": H, "inter_size": I,
                "effective_mode": cname.replace("_det", "").replace("humming_", ""),
                "batch_invariant": bi,
            }
            print(f"  [{cname}] compiled & ready!")
        except Exception as exc:
            print(f"  [{cname}] skipped ({exc})")

    print("\n=== [2] 5-Way MoE PK Benchmark (M=1..8192) ===")
    m_list = (1, 4, 8, 16, 32, 64, 128, 192, 4096, 8192)
    by_m_raw = {}
    routing_w8a8 = {}
    routing_w4 = {}

    for M in m_list:
        x = torch.randn(M, H, device=dev, dtype=torch.bfloat16) * 0.25
        tids = torch.randint(0, E, (M, topk), device=dev, dtype=torch.int32)
        tw = torch.full((M, topk), 1.0 / topk, device=dev, dtype=torch.float32)
        disp = _make_dispatch(x, _make_topk_output(tw, tids))
        entry = {}

        # Triton
        for _ in range(3):
            ot1 = triton_runner.run(disp, tinfo).hidden_states
        torch.cuda.synchronize()
        ot2 = triton_runner.run(disp, tinfo).hidden_states
        torch.cuda.synchronize()
        det_t = float((ot1.float() - ot2.float()).abs().max().item())
        iters = 40 if M <= 192 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            triton_runner.run(disp, tinfo)
        torch.cuda.synchronize()
        entry["triton"] = {"us": round((time.perf_counter() - t0) / iters * 1e6, 2), "det": det_t, "ok": True}

        # moe_dp4a (up to M=64)
        if M <= 64:
            h_buf = torch.empty(M * 8, I, device=dev, dtype=torch.bfloat16)
            o_buf = torch.empty(M, H, device=dev, dtype=torch.bfloat16)
            w13sf = w13_s.reshape(-1).contiguous()
            w2sf = w2_s.reshape(-1).contiguous()
            st = torch.cuda.current_stream().cuda_stream
            for _ in range(5):
                lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13sf.data_ptr(), w2_q.data_ptr(), w2sf.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h_buf.data_ptr(), None, None, o_buf.data_ptr(), M, 0, 0, st)
            torch.cuda.synchronize()
            o1 = o_buf.clone()
            lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13sf.data_ptr(), w2_q.data_ptr(), w2sf.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h_buf.data_ptr(), None, None, o_buf.data_ptr(), M, 0, 0, st)
            torch.cuda.synchronize()
            det_d = float((o1.float() - o_buf.float()).abs().max().item())
            t0 = time.perf_counter()
            for _ in range(80):
                lib.moe_dp4a_smallm_forward(x.data_ptr(), w13_q.data_ptr(), w13sf.data_ptr(), w2_q.data_ptr(), w2sf.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h_buf.data_ptr(), None, None, o_buf.data_ptr(), M, 0, 0, st)
            torch.cuda.synchronize()
            entry["dp4a"] = {"us": round((time.perf_counter() - t0) / 80 * 1e6, 2), "det": det_d, "ok": True}

        ref_small = _fp32_ref_moe(x, w13_q, w13_s, w2_q, w2_s, tids, tw) if M <= 16 else ot1
        for cname, hctx in humming_ctxs.items():
            try:
                for _ in range(3):
                    oh1 = _run_ctx_moe_raw(hctx, x, tids, tw)
                torch.cuda.synchronize()
                oh2 = _run_ctx_moe_raw(hctx, x, tids, tw)
                torch.cuda.synchronize()
                finite = bool(torch.isfinite(oh1).all().item())
                det_h = float((oh1.float() - oh2.float()).abs().max().item()) if finite else float("nan")
                cos_h = float(F.cosine_similarity(oh1.float().flatten(), ref_small.float().flatten(), dim=0).item()) if finite else 0.0
                ok = finite and cos_h >= (0.99 if "w8a8" in cname else 0.96)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _run_ctx_moe_raw(hctx, x, tids, tw)
                torch.cuda.synchronize()
                us_h = (time.perf_counter() - t0) / iters * 1e6
                entry[cname] = {"us": round(us_h, 2), "det": det_h, "cos": round(cos_h, 5), "finite": finite, "ok": ok}
            except Exception as exc:
                entry[cname] = {"ok": False, "error": str(exc)}

        by_m_raw[M] = entry
        # Determine W8A8 winner and W4 winner
        w8_cands = []
        if entry.get("dp4a", {}).get("ok"):
            w8_cands.append(("dp4a", entry["dp4a"]["us"]))
        if entry.get("triton", {}).get("ok"):
            w8_cands.append(("triton", entry["triton"]["us"]))
        if entry.get("humming_w8a8", {}).get("ok"):
            w8_cands.append(("humming", entry["humming_w8a8"]["us"]))
        w8_best = min(w8_cands, key=lambda kv: kv[1])
        routing_w8a8[str(M)] = {"winner": w8_best[0], "us": w8_best[1]}

        w4_cands = [(k.replace("humming_", ""), v["us"]) for k, v in entry.items() if k in ("humming_w4a8", "humming_w4a16") and v.get("ok")]
        if w4_cands:
            w4_best = min(w4_cands, key=lambda kv: kv[1])
            routing_w4[str(M)] = {"winner": "humming", "variant": w4_best[0], "us": w4_best[1]}

        parts = [f"triton={entry['triton']['us']:.1f}us"]
        if "dp4a" in entry:
            parts.append(f"dp4a={entry['dp4a']['us']:.1f}us")
        for ck in ("humming_w8a8", "humming_w8a8_det", "humming_w4a8", "humming_w4a16"):
            if ck in entry and entry[ck].get("ok"):
                parts.append(f"{ck}={entry[ck]['us']:.1f}us(cos={entry[ck]['cos']:.3f},det={entry[ck]['det']:.1g})")
            elif ck in entry:
                parts.append(f"{ck}=FAIL")
        print(f"  M={M:4d} -> winner(W8A8)={w8_best[0]:7s} | " + " | ".join(parts))

    best_dp4a_m = 0
    for mc in (1, 4, 8, 16, 32, 64):
        if by_m_raw[mc].get("dp4a", {}).get("us", 1e9) < by_m_raw[mc]["triton"]["us"]:
            best_dp4a_m = mc
        else:
            break

    os.makedirs("/data/control", exist_ok=True)
    os.makedirs("/opt/logs", exist_ok=True)
    routing_payload = {
        "schema": "v11_moe_routing_v1",
        "device": torch.cuda.get_device_name(0),
        "humming_version": hver,
        "recommended_moe_dp4a_max_m": best_dp4a_m,
        "profiles": {
            "w8a8_lossless": {"by_m": routing_w8a8},
            "w4_compressed": {"by_m": routing_w4},
        },
        "benchmarks": {str(k): v for k, v in by_m_raw.items()},
    }
    json.dump(routing_payload, open("/data/control/v11_moe_routing.json", "w"), indent=2)
    json.dump(routing_payload, open("/opt/logs/probe_humming_sm80.json", "w"), indent=2)
    print(f"\n[PROBE_DONE] Recommended MOE_DP4A_MAX_M = {best_dp4a_m}")
    print("Saved /data/control/v11_moe_routing.json and /opt/logs/probe_humming_sm80.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
