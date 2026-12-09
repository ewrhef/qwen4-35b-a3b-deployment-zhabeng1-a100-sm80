#!/usr/bin/env python3
"""Standalone V10.5 CUDA contract tests; importing this module needs no torch.

Mandatory GPU suites: HC BF16/FP8 down/up/mix (M=1/4/64), both combine
variants (shared/per-branch/null norm, Gemma/standard), Group64 INT8 dense
BF16/FP32, quantized MoE intermediates/output, documented C shape guards,
TopK and RMSNorm+quant. Every numeric invocation also checks repeatability
and CUDA Graph replay unless --no-graph explicitly selects partial coverage.

MoE/dense contract references include Group64 RN-even activation quantization.
MoE rounds gate*up to BF16 before quantizing the down input. Unquantized
float64 references are reported separately as precision diagnostics, NOT used
as a permissive implementation-correctness threshold. No SGLang is required;
--require-wrapper opts into integration tests and import failure is a failure.

Memory estimates exclude the CUDA/PyTorch context and allocator reserve:
HC <100 MiB; dense <32 MiB; norm/TopK <32 MiB; MoE ~3 MiB/expert weights
(default 16 = 48 MiB, checkpoint-shaped 256 = 768 MiB), plus <160 MiB
reference scratch processed a token/expert at a time. Run without a server.
These are standalone kernel contracts, not model quality/MTP/production proof.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import sys

# Descriptors are independently checked against the C declarations by CPU tests.
ABI = {
    "hc_down_bf16_v8": "PPPPPIIIIFP",
    "hc_down_fp8_v8": "PPPPPPIIIIFP",
    "hc_up_bf16_v8": "PPPPIIIIFP",
    "hc_up_fp8_v8": "PPPPPIIIIFP",
    "hc_mix_bf16_v7_forward": "PPPPPIIIIIP",
    "hc_mix_fp8_forward": "PPPPPPPIIIIIP",
    "hc_mix_bf16_with_gate_v10": "PPPPPPPIIIIIP",
    "hc_mix_fp8_with_gate_v10": "PPPPPPPPPIIIIIP",
    "hc_combine_rmsnorm_branch_forward": "PPPPPPPIIIFIIP",
    "hc_combine_rmsnorm_from_sa_v8": "PPPPPPIIIFIIP",
    "hc_combine_forward": "PPPPPIP",
    "moe_dp4a_smallm_forward": "PPPPPPPPPPPPPIIIP",
    "dense_dp4a_g64_fused_forward": "PPPPPPPIIIP",
    "dense_dp4a_g64_fused_forward_f32": "PPPPPPPIIIP",
    "bf16_linear_smallm_forward": "PPPPIIIP",
    "qsa_det_topk_f32": "PPPPIIIIP",
    "qsa_det_topk_bf16": "PPPPIIIIP",
    "rmsnorm_quant_int8_forward": "PPPPIIFIP",
}
COVERAGE = {
    "hc": "BF16/FP8 down null/full gate, up, mix, mix+gate M=1/4/64",
    "norm": "B/C residual + norm(None/shared/per-branch stride=2048), is_gemma=0/1, M=1/4/64",
    "dense": "Group64 dense BF16/FP32, bias/no bias, M=1/2/3/4/8, K=64/2048/4096/8192; BF16 linear M=1/4",
    "moe": "Group64 gate/up -> BF16 h -> Group64 down -> weighted BF16 output M=1/4/64; IDs int32/int64; weights BF16/FP32",
    "guards": "C guards that actually exist; Python preconditions for unsafe unguarded dense/MoE APIs",
    "topk": "F32/BF16 canonical TopK, ties, nonzero starts, short/empty rows",
    "rmsnorm": "fused RMSNorm+per-token INT8 quant, standard/Gemma, K=512/2048",
}
NOT_COVERED = [
    "model quality, MTP equivalence, cross-layer tensor lifetime, concurrent graph/stream safety",
    "FP4 extraction (run probe_fp4_kv_sm80.py separately)",
    "disabled legacy HC INT8 path; NaN/nonfinite model weights",
    "SGLang wrappers unless --require-wrapper is requested",
    "illegal pointer/dtype/alias calls to C APIs that have no validation (unsafe to launch)",
]


def f32(value):
    """Round to IEEE binary32, including overflow, using only the stdlib."""
    try:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def bf16_bits(value):
    """BF16 round-to-nearest-even from binary32; retain signed zero/Inf."""
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    if (bits & 0x7f800000) == 0x7f800000 and bits & 0x7fffff:
        return (bits >> 16) | 0x40  # quiet NaN, no payload-equality promise
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def bf16_value(value):
    return struct.unpack("<f", struct.pack("<I", bf16_bits(value) << 16))[0]


def group64_quantize(values):
    """CPU scalar contract: BF16 input, binary32 scale/inverse, RN-even int8."""
    if not values or len(values) % 64:
        raise ValueError("Group64 input must have positive length divisible by 64")
    vals = [bf16_value(v) for v in values]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("quantizer fixture must be finite")
    quant, scales = [], []
    for base in range(0, len(vals), 64):
        group = vals[base:base + 64]
        scale = max(f32(max(abs(v) for v in group) / 127.0), f32(1e-8))
        inv = f32(1.0 / scale)
        quant.extend(max(-127, min(127, round(f32(v * inv)))) for v in group)
        scales.append(scale)
    return quant, scales


def dense_reference_cpu(values, weights, scales, bias=None, bf16_out=False):
    """Independent mathematical Group64 reference; no CUDA warp-order emulation."""
    if len(weights) != len(scales) or (bias is not None and len(bias) != len(weights)):
        raise ValueError("dense row scales/bias mismatch")
    q, xs = group64_quantize(values)
    result = []
    for row, ws in zip(weights, scales):
        if len(row) != len(q):
            raise ValueError("dense K mismatch")
        dot = math.fsum(sum(q[k] * int(row[k]) for k in range(g, g + 64)) * xs[g // 64]
                        for g in range(0, len(q), 64))
        value = dot * f32(ws)
        if bias is not None:
            value += bf16_value(bias[len(result)])
        result.append(bf16_value(value) if bf16_out else f32(value))
    return result


def moe_reference_cpu(values, w13, s13, w2, s2, ids, router_weights):
    """Small CPU fixture reference with both activation quantizations and BF16 h."""
    if len(ids) != len(router_weights) or not ids:
        raise ValueError("routing shape mismatch")
    total = [0.0] * len(values)
    intermediate = []
    for eid, routing in zip(ids, router_weights):
        if not 0 <= eid < len(w13):
            raise ValueError("expert id outside fixture")
        gu = dense_reference_cpu(values, w13[eid], s13[eid])
        if len(gu) % 2:
            raise ValueError("gate/up rows must be even")
        size = len(gu) // 2
        hidden = [bf16_value((g / (1.0 + math.exp(-g))) * u)
                  for g, u in zip(gu[:size], gu[size:])]
        intermediate.append(hidden)
        down = dense_reference_cpu(hidden, w2[eid], s2[eid])
        if len(down) != len(total):
            raise ValueError("down output width mismatch")
        for j, value in enumerate(down):
            total[j] += value * f32(routing)
    return intermediate, [bf16_value(v) for v in total]


def validate_dense_contract(m, n, k):
    # The current C export has no M<=8 guard and acc[8]; never test it by OOB launch.
    if not (1 <= m <= 8 and n > 0 and k > 0 and k % 64 == 0):
        raise ValueError("dense contract: 1<=M<=8, N>0, positive K multiple of 64")


def validate_moe_contract(m, experts, ids):
    if m <= 0 or experts < 8 or len(ids) != m or any(len(row) != 8 for row in ids):
        raise ValueError("MoE contract: positive M, E>=8, routing [M,8]")
    if any(not 0 <= eid < experts for row in ids for eid in row):
        raise ValueError("MoE expert IDs are outside allocated weight storage")


def bind_library(path):
    lib = ctypes.CDLL(str(path))
    types = {"P": ctypes.c_void_p, "I": ctypes.c_int, "F": ctypes.c_float}
    for name, signature in ABI.items():
        fn = getattr(lib, name)  # mandatory: missing exports are failures
        fn.argtypes = [types[c] for c in signature]
        fn.restype = ctypes.c_int
    return lib


def ptr(tensor):
    return None if tensor is None else tensor.data_ptr()


def _stream(torch):
    # Resolve inside graph capture, not before entering its capture stream.
    return torch.cuda.current_stream().cuda_stream


def quant64_tensor(torch, value):
    shape = value.shape
    grouped = value.float().reshape(*shape[:-1], shape[-1] // 64, 64)
    scale = (grouped.abs().amax(-1) / grouped.new_tensor(127.0)).clamp_min(1e-8)
    q = (grouped * scale.reciprocal().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return q.reshape(shape), scale


def dense_reference(torch, x, weight, scale, bias=None):
    """Float64 sum of exact integer Group64 dots, not unquantized x @ W."""
    q, xs = quant64_tensor(torch, x)
    result = torch.zeros((x.shape[0], weight.shape[0]), dtype=torch.float64, device=x.device)
    for base in range(0, x.shape[1], 64):
        dot = q[:, base:base + 64].double() @ weight[:, base:base + 64].double().T
        result += dot * xs[:, base // 64].double().unsqueeze(1)
    result *= scale.reshape(1, -1).double()
    if bias is not None:
        result += bias.double()
    return result


def _error_metrics(torch, value, ref):
    a, b = value.double().flatten(), ref.double().flatten()
    diff = a - b
    rms = b.square().mean().sqrt().clamp_min(1e-30)
    return {"max_abs": float(diff.abs().max()),
            "relative_l2": float(diff.norm() / b.norm().clamp_min(1e-30)),
            "rms": float(rms), "gain": float((a * b).sum() / b.square().sum().clamp_min(1e-30))}


def require_close(torch, name, value, ref, *, atol=2e-5, rtol=2e-5, bf16_ulps=0):
    """Elementwise bound; cosine alone can never make a scale bug pass."""
    a, b = value.double(), ref.double()
    if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        raise AssertionError(name + ": unexpected nonfinite value")
    bound = atol + rtol * b.abs()
    if bf16_ulps:
        # BF16 spacing at each magnitude, including subnormals (not a cosine gate).
        exponent = torch.floor(torch.log2(b.abs().clamp_min(2.0 ** -126)))
        bound += bf16_ulps * torch.pow(2.0, exponent - 7)
    bad = (a - b).abs() > bound
    metrics = _error_metrics(torch, value, ref)
    metrics["bad_elements"] = int(bad.sum())
    if metrics["bad_elements"]:
        raise AssertionError(f"{name}: elementwise tolerance exceeded: {metrics}")
    return metrics


class Runner:
    def __init__(self, torch, graph=True, repeat=3):
        self.torch, self.graph, self.repeat = torch, graph, repeat
        self.cases = []

    def exercise(self, name, launch, outputs, verify):
        t = self.torch
        def call():
            rc = launch()
            if rc != 0:
                raise RuntimeError(f"{name}: C export returned {rc}")
        call()
        t.cuda.synchronize()
        metrics = verify()
        baseline = [v.clone() for v in outputs]
        for _ in range(self.repeat):
            for value in outputs:
                value.fill_(float("nan") if value.is_floating_point() else t.iinfo(value.dtype).min)
            call()
            t.cuda.synchronize()
            if not all(t.equal(a, b) for a, b in zip(outputs, baseline)):
                raise AssertionError(name + ": eager repeats are not bitwise identical")
        if self.graph:
            graph = t.cuda.CUDAGraph()
            # Inputs/output storage and CDLL are warm and strongly referenced.
            with t.cuda.graph(graph):
                call()
            for _ in range(self.repeat):
                for value in outputs:
                    value.fill_(float("nan") if value.is_floating_point() else t.iinfo(value.dtype).min)
                graph.replay()
                t.cuda.synchronize()
                if not all(t.equal(a, b) for a, b in zip(outputs, baseline)):
                    raise AssertionError(name + ": CUDA Graph replay differs or did not write output")
            verify()
        self.cases.append({"name": name, "status": "PASS", "repeat": self.repeat,
                           "graph": "PASS" if self.graph else "NOT_TESTED", "metrics": metrics})
        print("PASS", name, json.dumps(metrics or {}, sort_keys=True), flush=True)


def _pack_fp8(torch, weight):
    # CPU conversion avoids any assumption of native SM80 FP8 arithmetic.
    w = weight.detach().cpu().float()
    scale = (w.abs().amax(1) / 448.0).clamp_min(1e-12)
    quant = (w / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    dq = quant.float().double() * scale.double()[:, None]
    return quant.view(torch.uint8).to(weight.device), scale.to(weight.device), dq.to(weight.device)


def test_hc(torch, lib, runner):
    hc, hs, lr, k = 4, 2048, 256, 8192
    wd = (torch.randn(lr, k, device="cuda") * .015).bfloat16()
    wu = (torch.randn(k, lr, device="cuda") * .015).bfloat16()
    wi = (torch.randn(hc, k, device="cuda") * .015).bfloat16()
    qd, sd, dd = _pack_fp8(torch, wd)
    qu, su, du = _pack_fp8(torch, wu)
    for m in (1, 4, 64):
        x = torch.randn(m, k, device="cuda").bfloat16()
        for mode, down_w, up_w in (("bf16", wd.double(), wu.double()), ("fp8", dd, du)):
            t2 = torch.empty(m, lr, dtype=torch.float32, device="cuda")
            sa = torch.empty(m, hc, dtype=torch.float32, device="cuda")
            a = x.double() @ down_w.T / hc
            ref_t2 = a / (1.0 + torch.exp(-a))
            ref_sa = 2.0 * torch.sigmoid(x.double() @ wi.double().T / hc)
            for gate in (False, True):
                def down(gate=gate, mode=mode):
                    if mode == "bf16":
                        return lib.hc_down_bf16_v8(ptr(x), ptr(wd), ptr(wi) if gate else None,
                            ptr(t2), ptr(sa) if gate else None, m, lr, hc, k, .25, _stream(torch))
                    return lib.hc_down_fp8_v8(ptr(x), ptr(qd), ptr(sd), ptr(wi) if gate else None,
                        ptr(t2), ptr(sa) if gate else None, m, lr, hc, k, .25, _stream(torch))
                def verify_down(gate=gate):
                    result = {"t2": require_close(torch, "hc down", t2, ref_t2, atol=3e-5, rtol=3e-5)}
                    if gate:
                        result["sa"] = require_close(torch, "hc gate", sa, ref_sa, atol=3e-6, rtol=3e-6)
                    return result
                runner.exercise(f"hc.{mode}.down.M{m}.gate{int(gate)}", down,
                                [t2, sa] if gate else [t2], verify_down)
            # Up is tested independently with FP32 low-rank inputs.
            t2.copy_(torch.randn_like(t2) * .2)
            ref_up = (torch.sigmoid(t2.double() @ up_w.T).reshape(m, hc, hs)
                      * x.double().reshape(m, hc, hs)).sum(1) / hc
            out = torch.empty(m, hs, dtype=torch.bfloat16, device="cuda")
            def up(mode=mode):
                if mode == "bf16":
                    return lib.hc_up_bf16_v8(ptr(t2), ptr(wu), ptr(x), ptr(out), m, lr, hc, hs, .25, _stream(torch))
                return lib.hc_up_fp8_v8(ptr(t2), ptr(qu), ptr(su), ptr(x), ptr(out), m, lr, hc, hs, .25, _stream(torch))
            runner.exercise(f"hc.{mode}.up.M{m}", up, [out],
                lambda: require_close(torch, "hc up", out, ref_up.bfloat16(), atol=2e-5, rtol=0, bf16_ulps=1))
            ref_mix = (torch.sigmoid(ref_t2 @ up_w.T).reshape(m, hc, hs)
                       * x.double().reshape(m, hc, hs)).sum(1) / hc
            for gate in (False, True):
                def mix(mode=mode, gate=gate):
                    if mode == "bf16":
                        if gate:
                            return lib.hc_mix_bf16_with_gate_v10(ptr(x), ptr(wd), ptr(wi), ptr(wu),
                                ptr(out), ptr(t2), ptr(sa), m, hc, hs, lr, k, _stream(torch))
                        return lib.hc_mix_bf16_v7_forward(ptr(x), ptr(wd), ptr(wu), ptr(out), ptr(t2),
                            m, hc, hs, lr, k, _stream(torch))
                    if gate:
                        return lib.hc_mix_fp8_with_gate_v10(ptr(x), ptr(qd), ptr(sd), ptr(wi), ptr(qu),
                            ptr(su), ptr(out), ptr(t2), ptr(sa), m, hc, hs, lr, k, _stream(torch))
                    return lib.hc_mix_fp8_forward(ptr(x), ptr(qd), ptr(sd), ptr(qu), ptr(su), ptr(out),
                        ptr(t2), m, hc, hs, lr, k, _stream(torch))
                def verify_mix(gate=gate):
                    result = {"out": require_close(torch, "hc mix", out, ref_mix.bfloat16(), atol=3e-5, rtol=0, bf16_ulps=1),
                              "t2": require_close(torch, "hc mix t2", t2, ref_t2, atol=3e-5, rtol=3e-5)}
                    if gate:
                        result["sa"] = require_close(torch, "hc mix gate", sa, ref_sa, atol=3e-6, rtol=3e-6)
                    return result
                runner.exercise(f"hc.{mode}.mix.M{m}.gate{int(gate)}", mix,
                                [out, t2, sa] if gate else [out, t2], verify_mix)


def test_norm(torch, lib, runner):
    hc, hs, k = 4, 2048, 8192
    for m in (1, 4, 64):
        blk = (torch.randn(m, hs, device="cuda") * .3).bfloat16()
        res = torch.randn(m, k, device="cuda").bfloat16()
        nrm = torch.randn_like(res)
        wi = (torch.randn(hc, k, device="cuda") * .01).bfloat16()
        sa = (2 * torch.sigmoid(nrm.double() @ wi.double().T / hc)).float()
        expected_res = (res.double().reshape(m, hc, hs) + sa.double()[:, :, None] * blk.double()[:, None, :]).bfloat16().reshape(m, k)
        for mode in ("branch", "from_sa"):
            for norm_kind in ("none", "shared", "per_branch"):
                nw = None if norm_kind == "none" else (torch.randn(hs if norm_kind == "shared" else k, device="cuda") * .15).bfloat16()
                stride = hs if norm_kind == "per_branch" else 0
                for gemma in (0, 1):
                    out = torch.empty_like(res)
                    normed = torch.empty_like(res)
                    def launch():
                        if mode == "branch":
                            return lib.hc_combine_rmsnorm_branch_forward(ptr(blk), ptr(res), ptr(nrm), ptr(wi),
                                ptr(nw), ptr(out), ptr(normed), m, hc, hs, 1e-6, stride, gemma, _stream(torch))
                        return lib.hc_combine_rmsnorm_from_sa_v8(ptr(blk), ptr(res), ptr(sa), ptr(nw),
                            ptr(out), ptr(normed), m, hc, hs, 1e-6, stride, gemma, _stream(torch))
                    def verify():
                        result = {"res": require_close(torch, "combine residual", out, expected_res, atol=3e-5, rtol=0, bf16_ulps=1)}
                        if nw is None:
                            if not bool(torch.isnan(normed).all()):
                                raise AssertionError("null norm_w wrote out_normed")
                        else:
                            # Norm consumes the rounded BF16 residual, not pre-round x0.
                            rr = out.double().reshape(m, hc, hs)
                            weights = nw.double().reshape(1, 1 if stride == 0 else hc, hs)
                            ref = (rr * torch.rsqrt(rr.square().mean(-1, keepdim=True) + 1e-6)
                                   * (weights + gemma)).reshape(m, k).bfloat16()
                            result["norm"] = require_close(torch, "combine norm", normed, ref, atol=3e-5, rtol=0, bf16_ulps=1)
                        return result
                    # Test early-return null norm_w with a non-null poisoned output.
                    normed.fill_(float("nan"))
                    runner.exercise(f"norm.{mode}.M{m}.{norm_kind}.gemma{gemma}", launch,
                                    [out] if nw is None else [out, normed], verify)
                # Separately test out_normed=nullptr while norm_w is non-null.
                if nw is not None:
                    rc = (lib.hc_combine_rmsnorm_branch_forward(ptr(blk), ptr(res), ptr(nrm), ptr(wi), ptr(nw), ptr(out), None,
                          m, hc, hs, 1e-6, stride, 1, _stream(torch)) if mode == "branch" else
                          lib.hc_combine_rmsnorm_from_sa_v8(ptr(blk), ptr(res), ptr(sa), ptr(nw), ptr(out), None,
                          m, hc, hs, 1e-6, stride, 1, _stream(torch)))
                    if rc != 0:
                        raise AssertionError("null out_normed rejected")
                    torch.cuda.synchronize()
                    require_close(torch, "null out_normed residual", out, expected_res, atol=3e-5, rtol=0, bf16_ulps=1)


def test_dense(torch, lib, runner):
    shapes = [(m, 37, 2048) for m in (1, 2, 3, 4, 8)]
    shapes += [(m, 37, k) for m in (1, 4, 8) for k in (64, 4096, 8192)]
    for m, n, k in shapes:
        validate_dense_contract(m, n, k)
        x = (torch.randn(m, k, device="cuda") * .4).bfloat16()
        w = torch.randint(-31, 32, (n, k), dtype=torch.int8, device="cuda")
        scale = (.001 + torch.arange(n, device="cuda").float() % 13 * .0007)
        xq = torch.empty(m, k, dtype=torch.int8, device="cuda")
        xs = torch.empty(m, k // 64, device="cuda")
        for use_bias in (False, True):
            bias = (torch.randn(n, device="cuda") * .2).bfloat16() if use_bias else None
            ref = dense_reference(torch, x, w, scale, bias)
            for dtype in (torch.bfloat16, torch.float32):
                out = torch.empty(m, n, dtype=dtype, device="cuda")
                fn = lib.dense_dp4a_g64_fused_forward_f32 if dtype == torch.float32 else lib.dense_dp4a_g64_fused_forward
                def launch():
                    return fn(ptr(x), ptr(w), ptr(scale), ptr(bias), ptr(xq), ptr(xs), ptr(out), m, n, k, _stream(torch))
                runner.exercise(f"dense.{str(dtype).split('.')[-1]}.M{m}.K{k}.bias{int(use_bias)}", launch, [out],
                    lambda: require_close(torch, "dense quant contract", out, ref.bfloat16() if dtype == torch.bfloat16 else ref,
                                          atol=3e-5, rtol=3e-5 if dtype == torch.float32 else 0,
                                          bf16_ulps=1 if dtype == torch.bfloat16 else 0))
                ideal = x.double() @ (w.double() * scale.double()[:, None]).T
                if bias is not None:
                    ideal += bias.double()
                runner.cases[-1]["unquantized_precision_diagnostic"] = _error_metrics(torch, out, ideal)
    for m in (1, 4):
        x = torch.randn(m, 512, device="cuda").bfloat16()
        w = (torch.randn(37, 512, device="cuda") * .05).bfloat16()
        bias = torch.randn(37, device="cuda").bfloat16()
        out = torch.empty(m, 37, dtype=torch.bfloat16, device="cuda")
        ref = (x.double() @ w.double().T + bias.double()).bfloat16()
        runner.exercise(f"bf16_linear.M{m}",
            lambda: lib.bf16_linear_smallm_forward(ptr(x), ptr(w), ptr(bias), ptr(out), m, 37, 512, _stream(torch)), [out],
            lambda: require_close(torch, "bf16 linear", out, ref, atol=2e-5, rtol=0, bf16_ulps=1))


def test_moe(torch, lib, runner, experts):
    # E is not hardcoded in either CUDA kernel; 16 keeps the standalone test small.
    w13 = torch.randint(-15, 16, (experts, 1024, 2048), dtype=torch.int8, device="cuda")
    w2 = torch.randint(-15, 16, (experts, 2048, 512), dtype=torch.int8, device="cuda")
    s13 = (.001 + torch.arange(experts * 1024, device="cuda").float().reshape(experts, 1024) % 17 * .00013)
    s2 = (.001 + torch.arange(experts * 2048, device="cuda").float().reshape(experts, 2048) % 11 * .00017)
    for m in (1, 4, 64):
        x = (torch.randn(m, 2048, device="cuda") * .3).bfloat16()
        ids_base = ((torch.arange(m * 8).reshape(m, 8) * 3 + torch.arange(m)[:, None]) % experts).tolist()
        validate_moe_contract(m, experts, ids_base)
        for ids_dtype, tw_dtype in ((torch.int32, torch.float32), (torch.int64, torch.bfloat16)):
            ids = torch.tensor(ids_base, dtype=ids_dtype, device="cuda")
            tw = torch.arange(1, 9, device="cuda").float().reshape(1, 8).repeat(m, 1)
            tw = (tw / tw.sum(1, keepdim=True)).to(tw_dtype)
            h = torch.empty(m * 8, 512, dtype=torch.bfloat16, device="cuda")
            out = torch.empty(m, 2048, dtype=torch.bfloat16, device="cuda")
            # References are per (token,expert), so full E float64 weights are never materialized.
            ref_h = torch.empty_like(h)
            ideal = torch.zeros(m, 2048, dtype=torch.float64, device="cuda")
            for mi, row in enumerate(ids_base):
                for j, eid in enumerate(row):
                    gu = dense_reference(torch, x[mi:mi + 1], w13[eid], s13[eid]).reshape(-1)
                    ref_h[mi * 8 + j] = (torch.nn.functional.silu(gu[:512]) * gu[512:]).bfloat16()
                    ideal_gu = x[mi:mi + 1].double() @ (w13[eid].double() * s13[eid].double()[:, None]).T
                    ih = torch.nn.functional.silu(ideal_gu[:, :512]) * ideal_gu[:, 512:]
                    ideal[mi] += (ih @ (w2[eid].double() * s2[eid].double()[:, None]).T).reshape(-1) * tw[mi, j].double()
            def down_reference(hidden):
                result = torch.zeros(m, 2048, dtype=torch.float64, device="cuda")
                for mi, row in enumerate(ids_base):
                    for j, eid in enumerate(row):
                        d = dense_reference(torch, hidden[mi * 8 + j:mi * 8 + j + 1], w2[eid], s2[eid]).reshape(-1)
                        result[mi] += d * tw[mi, j].double()
                return result
            full_ref = down_reference(ref_h)
            def launch():
                return lib.moe_dp4a_smallm_forward(ptr(x), ptr(w13), ptr(s13), ptr(w2), ptr(s2), ptr(ids), ptr(tw),
                    None, None, ptr(h), None, None, ptr(out), m, int(ids_dtype == torch.int64), int(tw_dtype == torch.bfloat16), _stream(torch))
            def verify():
                # Isolate down from legitimate h BF16 boundary flips; both stages are checked.
                stage_h = require_close(torch, "MoE gate/up BF16 h", h, ref_h, atol=2e-5, rtol=0, bf16_ulps=1)
                isolated_down = down_reference(h)
                stage_out = require_close(torch, "MoE Group64 down", out, isolated_down.bfloat16(), atol=3e-5, rtol=0, bf16_ulps=1)
                full = _error_metrics(torch, out, full_ref)
                # A separate complete-chain aggregate bound, never cosine-only.
                if full["relative_l2"] > .008 or full["max_abs"] > .02 * max(float(full_ref.abs().max()), 1e-3):
                    raise AssertionError("MoE complete quantized chain mismatch: " + str(full))
                return {"h_contract": stage_h, "down_contract": stage_out, "full_quantized_chain": full}
            runner.exercise(f"moe.M{m}.ids{ids_dtype}.routing{tw_dtype}", launch, [h, out], verify)
            runner.cases[-1]["unquantized_precision_diagnostic"] = _error_metrics(torch, out, ideal)


def test_guards(torch, lib, runner):
    # Only dimensions with a pre-launch return in the reviewed CUDA may use null pointers.
    calls = []
    for rows, lr, hc, k in ((0, 256, 4, 8192), (1, 128, 4, 8192), (1, 256, 5, 8192), (1, 256, 4, 8184)):
        calls.append(("down_bf16", lambda r=rows, l=lr, h=hc, kk=k: lib.hc_down_bf16_v8(None, None, None, None, None, r, l, h, kk, .25, _stream(torch))))
        calls.append(("down_fp8", lambda r=rows, l=lr, h=hc, kk=k: lib.hc_down_fp8_v8(None, None, None, None, None, None, r, l, h, kk, .25, _stream(torch))))
    for rows, lr, hc, hs in ((0, 256, 4, 2048), (1, 128, 4, 2048), (1, 256, 5, 2048), (1, 256, 4, 1024)):
        calls.append(("up_bf16", lambda r=rows, l=lr, h=hc, s=hs: lib.hc_up_bf16_v8(None, None, None, None, r, l, h, s, .25, _stream(torch))))
        calls.append(("up_fp8", lambda r=rows, l=lr, h=hc, s=hs: lib.hc_up_fp8_v8(None, None, None, None, None, r, l, h, s, .25, _stream(torch))))
        calls.append(("mix", lambda r=rows, l=lr, h=hc, s=hs: lib.hc_mix_bf16_v7_forward(None, None, None, None, None, r, h, s, l, 8192, _stream(torch))))
    for m, k in ((0, 512), (5, 512), (1, 511)):
        calls.append(("bf16_linear", lambda mm=m, kk=k: lib.bf16_linear_smallm_forward(None, None, None, None, mm, 37, kk, _stream(torch))))
    for i, (name, launch) in enumerate(calls):
        rc = launch()
        if rc != -1:
            raise AssertionError(f"guard {name}/{i}: expected -1, got {rc}")
    for m, n, k in ((9, 37, 2048), (0, 37, 64), (1, 0, 64), (1, 37, 65)):
        try:
            validate_dense_contract(m, n, k)
        except ValueError:
            continue
        raise AssertionError("Python guard accepted invalid dense shape")
    runner.cases.append({"name": "guards", "status": "PASS", "c_prelaunch_rejections": len(calls),
                         "unguarded_C_exports": ["dense/MoE/FP4: caller preconditions; unsafe invalid launches NOT_TESTED"]})


def test_topk(torch, lib, runner):
    for dtype, fn in ((torch.float32, lib.qsa_det_topk_f32), (torch.bfloat16, lib.qsa_det_topk_bf16)):
        logits = torch.tensor([[0., 7., 7., -2., 4., 9., 9., 1., 5.]] * 4, device="cuda", dtype=dtype)
        starts = torch.tensor([0, 1, 2, 0], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([9, 6, 2, 0], device="cuda", dtype=torch.int32)
        for desc in (0, 1):
            expected = []
            for start, length in zip(starts.cpu().tolist(), lengths.cpu().tolist()):
                values = logits[0].float().cpu().tolist()[start:start + length]
                selected = sorted(sorted(range(length), key=lambda j: (-values[j], j))[:3], reverse=bool(desc))
                expected.append(selected + [-1] * (3 - len(selected)))
            ref = torch.tensor(expected, device="cuda", dtype=torch.int32)
            out = torch.empty(4, 3, device="cuda", dtype=torch.int32)
            def verify():
                if not torch.equal(out, ref):
                    raise AssertionError(f"TopK: {out.cpu().tolist()} != {expected}")
                return {"exact_indices": True}
            runner.exercise(f"topk.{dtype}.desc{desc}",
                lambda: fn(ptr(logits), ptr(starts), ptr(lengths), ptr(out), 4, 9, 3, desc, _stream(torch)), [out], verify)


def test_rmsnorm(torch, lib, runner):
    for k in (512, 2048):
        for gemma in (0, 1):
            x = torch.randn(3, k, device="cuda").bfloat16()
            w = (torch.randn(k, device="cuda") * .1).bfloat16()
            out = torch.empty_like(x, dtype=torch.int8)
            scales = torch.empty(3, device="cuda")
            xf = x.double()
            ideal = xf * torch.rsqrt(xf.square().mean(1, keepdim=True) + 1e-6) * (w.double() + gemma)
            ref_scale = (ideal.abs().amax(1) / 127.0).clamp_min(1e-8)
            def verify():
                metrics = require_close(torch, "rmsnorm scales", scales, ref_scale, atol=1e-8, rtol=2e-5)
                ref_q = (ideal / ref_scale[:, None]).round().clamp(-127, 127)
                # +/-1 code only near RN boundary due to FP32 rsqrt/reduction.
                if bool((out.double() - ref_q).abs().gt(1).any()):
                    raise AssertionError("rmsnorm quant differs by >1 int8 code")
                return metrics
            runner.exercise(f"rmsnorm.K{k}.gemma{gemma}",
                lambda: lib.rmsnorm_quant_int8_forward(ptr(x), ptr(w), ptr(out), ptr(scales), 3, k, 1e-6, gemma, _stream(torch)),
                [out, scales], verify)


def test_wrapper(torch, so, runner):
    os.environ.update(QWEN4_HC_SO=str(so), QWEN4_HC_V7_SO=str(so), QWEN4_OPS_SO=str(so))
    from sglang.kernels.ops.gemm import hc_mix as wrapper  # explicitly required: no SKIP
    lib, _ = wrapper._hc_lib()
    if Path(lib._name).resolve() != Path(so).resolve():
        raise AssertionError("SGLang wrapper loaded a different shared library")
    x = torch.randn(4, 8192, device="cuda").bfloat16()
    wd = (torch.randn(256, 8192, device="cuda") * .01).bfloat16()
    wu = (torch.randn(8192, 256, device="cuda") * .01).bfloat16()
    wi = (torch.randn(4, 8192, device="cuda") * .01).bfloat16()
    sa_ref = 2 * torch.sigmoid(x.double() @ wi.double().T / 4)
    for mode in ("bf16", "fp8"):
        os.environ["QWEN4_HC_MODE"] = mode
        out, sa = wrapper.fused_hc_mix_with_gate(x, wd, wu, wi, 4, 2048)
        require_close(torch, "wrapper sa", sa, sa_ref, atol=3e-6, rtol=3e-6)
        if mode == "bf16":
            dd, du = wd.double(), wu.double()
        else:
            # The wrapper quantizes with its own cache; the reference must use those exact codes.
            qd, sd = wrapper._get_fp8_cached(wd)
            qu, su = wrapper._get_fp8_cached(wu)
            require_close(torch, "wrapper fp8 scale", torch.cat([sd, su]),
                          torch.cat([_pack_fp8(torch, wd)[1], _pack_fp8(torch, wu)[1]]), atol=0, rtol=1e-6)
            dd = qd.view(torch.float8_e4m3fn).float().double() * sd.double()[:, None]
            du = qu.view(torch.float8_e4m3fn).float().double() * su.double()[:, None]
        a = x.double() @ dd.T / 4
        t2 = a / (1 + torch.exp(-a))
        ref = (torch.sigmoid(t2 @ du.T).reshape(4, 4, 2048) * x.double().reshape(4, 4, 2048)).sum(1) / 4
        require_close(torch, "wrapper mix", out, ref.bfloat16(), atol=3e-5, rtol=0, bf16_ulps=1)
    runner.cases.append({"name": "SGLang.wrapper.integration", "status": "PASS", "scope": "mix+gate BF16/FP8 M4; core replay tested separately"})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("so_positional", nargs="?", help="backward-compatible shared library path")
    parser.add_argument("--so", default=None)
    parser.add_argument("--suites", default=",".join(COVERAGE))
    parser.add_argument("--moe-experts", type=int, default=16, help="16=48MiB weights; 256=768MiB")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--no-graph", action="store_true", help="explicit partial coverage; no replay claims")
    parser.add_argument("--require-wrapper", action="store_true", help="require installed SGLang integration; import failure fails")
    parser.add_argument("--list", action="store_true", help="list coverage and estimates without torch/CUDA")
    parser.add_argument("--json-out", type=Path)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    selected = [x.strip() for x in args.suites.split(",") if x.strip()]
    if not selected or any(x not in COVERAGE for x in selected):
        parser.error("unknown/empty suites; choose " + ",".join(COVERAGE))
    if args.repeat < 2 or args.moe_experts < 8:
        parser.error("repeat must be >=2 and moe-experts >=8")
    if args.list:
        print(json.dumps({"selected_coverage": {k: COVERAGE[k] for k in selected}, "not_covered": NOT_COVERED}, indent=2))
        return 0
    so = Path(args.so or args.so_positional or os.environ.get("QWEN4_OPS_SO", "/opt/qwen4_sm80_ops_v10.so")).resolve()
    report = {"so": str(so), "selected_coverage": {k: COVERAGE[k] for k in selected}, "not_covered": NOT_COVERED,
              "wrapper": "REQUIRED" if args.require_wrapper else "NOT_TESTED", "gpu_status": "NOT_RUN"}
    try:
        import torch  # intentionally delayed; CPU import/unit tests need no torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable: no GPU tests executed")
        torch.manual_seed(12345)
        torch.backends.cuda.matmul.allow_tf32 = False
        runner = Runner(torch, graph=not args.no_graph, repeat=args.repeat)
        lib = bind_library(so)
        report["gpu"] = {"name": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(), "torch": torch.__version__}
        functions = {"hc": test_hc, "norm": test_norm, "dense": test_dense, "guards": test_guards,
                     "topk": test_topk, "rmsnorm": test_rmsnorm}
        for suite in selected:
            if suite == "moe":
                test_moe(torch, lib, runner, args.moe_experts)
            else:
                functions[suite](torch, lib, runner)
        if args.require_wrapper:
            test_wrapper(torch, so, runner)
            report["wrapper"] = "PASS"
        report.update(gpu_status="PASS_SELECTED_CONTRACTS" if not args.no_graph else "PASS_SELECTED_EAGER_ONLY", cases=runner.cases,
                      peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2))
        print(report["gpu_status"], "wrapper=" + report["wrapper"], "cases=" + str(len(runner.cases)))
        return_code = 0
    except Exception as exc:
        report.update(gpu_status="FAIL_OR_NOT_RUN", error=f"{type(exc).__name__}: {exc}")
        print(report["error"], file=sys.stderr)
        return_code = 1
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
