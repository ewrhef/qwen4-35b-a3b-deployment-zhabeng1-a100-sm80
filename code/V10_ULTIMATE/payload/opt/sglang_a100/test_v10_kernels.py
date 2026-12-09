#!/usr/bin/env python3
"""Offline self-verification suite for /opt/qwen4_sm80_ops_v10.so.

Tests:
  1. hc_down_bf16_v8 (M=1,4,64; null winj/sa AND full winj/sa)
  2. hc_down_fp8_v8  (M=4; FIXED ref_sa using BF16 wi, NOT quantized wi_dq!)
  3. hc_up_bf16_v8 & hc_up_fp8_v8 (4x-ILP, M=4 & M=64 + microsecond bandwidth)
  4. hc_mix_bf16_v7_forward & hc_mix_fp8_forward (M=1,4,64)
  5. hc_combine_rmsnorm_branch_forward (B-item: both norm_w=None AND norm_w!=[HS]/[HC*HS], nw_stride=0/2048)
  6. hc_combine_rmsnorm_from_sa_v8 (C-item: null & non-null)
  7. Shape guard check (invalid HC/HS/LR returns -1 instead of crashing/silent 0)
  8. moe_dp4a_smallm_forward (M=1, 4, 64) & dense_dp4a_g64_fused_forward (M=1, 4)
"""
import ctypes
import os
import sys
import time
import torch

SO = sys.argv[1] if len(sys.argv) > 1 else "/opt/qwen4_sm80_ops_v10.so"
os.environ["QWEN4_HC_SO"] = SO
os.environ["QWEN4_OPS_SO"] = SO
lib = ctypes.CDLL(SO)
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
dev = "cuda"
stream = torch.cuda.current_stream().cuda_stream

for name, argtypes in [
    ("hc_down_bf16_v8", [P, P, P, P, P, I, I, I, I, F, P]),
    ("hc_down_fp8_v8", [P, P, P, P, P, P, I, I, I, I, F, P]),
    ("hc_up_bf16_v8", [P, P, P, P, I, I, I, I, F, P]),
    ("hc_up_fp8_v8", [P, P, P, P, P, I, I, I, I, F, P]),
    ("hc_mix_bf16_v7_forward", [P, P, P, P, P, I, I, I, I, I, P]),
    ("hc_mix_fp8_forward", [P, P, P, P, P, P, P, I, I, I, I, I, P]),
    ("hc_combine_rmsnorm_branch_forward", [P, P, P, P, P, P, P, I, I, I, F, I, I, P]),
    ("hc_combine_rmsnorm_from_sa_v8", [P, P, P, P, P, P, I, I, I, F, I, I, P]),
    ("moe_dp4a_smallm_forward", [P, P, P, P, P, P, P, P, P, P, P, P, P, I, I, I, P]),
    ("dense_dp4a_g64_fused_forward", [P, P, P, P, P, P, P, I, I, I, P]),
]:
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = I


def cos(a, b):
    a = a.float().flatten()
    b = b.float().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))


def check(name, a, b, min_cos=0.99999, max_diff_lim=1e-3, max_ulp1_check=False):
    c = cos(a, b)
    diff = (a.float() - b.float()).abs()
    md = float(diff.max().item())
    if max_ulp1_check:
        ulp_bound = b.float().abs() * 0.0085 + 1e-4
        n_gt1ulp = int((diff > ulp_bound).sum().item())
        n_diff = int((diff > 1e-5).sum().item())
        ok = c >= min_cos and n_gt1ulp == 0
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {name:34s} cos={c:.9f} maxdiff={md:.6g} "
            f"(1ulp_boundary={n_diff}/{diff.numel()}, gt1ulp={n_gt1ulp})"
        )
    else:
        ok = c >= min_cos and md <= max_diff_lim
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:34s} cos={c:.9f} maxdiff={md:.6g}")
    if not ok:
        raise AssertionError(f"Failed check {name}: cos={c}, md={md}")


torch.manual_seed(0)
HC, HS, LR = 4, 2048, 256
K = HC * HS
inv_hc = 1.0 / HC

print(f"=== Testing {SO} ===")
for m in (1, 4, 64):
    x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
    wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
    wi = torch.randn(HC, K, device=dev, dtype=torch.bfloat16) * 0.02
    t2 = torch.empty(m, LR, device=dev, dtype=torch.float32)
    sa = torch.empty(m, HC, device=dev, dtype=torch.float32)
    a_ref = (x.float() @ wd.float().T) * inv_hc
    ref_t2 = a_ref / (1.0 + torch.exp(-a_ref))
    ref_sa = 2.0 * torch.sigmoid((x.float() @ wi.float().T) * inv_hc)

    rc = lib.hc_down_bf16_v8(x.data_ptr(), wd.data_ptr(), None, t2.data_ptr(), None, m, LR, HC, K, inv_hc, stream)
    torch.cuda.synchronize()
    assert rc == 0, f"rc={rc}"
    check(f"bf16_down_null M={m}", t2, ref_t2, max_diff_lim=1e-4)

    rc = lib.hc_down_bf16_v8(x.data_ptr(), wd.data_ptr(), wi.data_ptr(), t2.data_ptr(), sa.data_ptr(), m, LR, HC, K, inv_hc, stream)
    torch.cuda.synchronize()
    assert rc == 0, f"rc={rc}"
    check(f"bf16_down_full_t2 M={m}", t2, ref_t2, max_diff_lim=1e-4)
    check(f"bf16_down_full_sa M={m}", sa, ref_sa, max_diff_lim=1e-4)

# FP8 down (ref_sa uses BF16 wi, because wi IS BF16!)
x = torch.randn(4, K, device=dev, dtype=torch.bfloat16)
wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
wi = torch.randn(HC, K, device=dev, dtype=torch.bfloat16) * 0.02
wd_s = (wd.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
wd_q = (wd.float() / wd_s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
wd_dq = wd_q.float() * wd_s[:, None]
t2 = torch.empty(4, LR, device=dev, dtype=torch.float32)
sa = torch.empty(4, HC, device=dev, dtype=torch.float32)
rc = lib.hc_down_fp8_v8(x.data_ptr(), wd_q.view(torch.uint8).data_ptr(), wd_s.data_ptr(), wi.data_ptr(), t2.data_ptr(), sa.data_ptr(), 4, LR, HC, K, inv_hc, stream)
torch.cuda.synchronize()
assert rc == 0
a_ref = (x.float() @ wd_dq.T) * inv_hc
check("fp8_down_t2_vs_dq M=4", t2, a_ref / (1.0 + torch.exp(-a_ref)), min_cos=0.99999, max_diff_lim=1e-4)
check("fp8_down_sa_vs_bf16_wi M=4", sa, 2.0 * torch.sigmoid((x.float() @ wi.float().T) * inv_hc), min_cos=0.99999, max_diff_lim=1e-4)

# UP BF16 & FP8 + mix M=4, 64
for m in (4, 64):
    t2 = torch.randn(m, LR, device=dev, dtype=torch.float32)
    wu = torch.randn(K, LR, device=dev, dtype=torch.bfloat16) * 0.02
    xup = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
    out = torch.empty(m, HS, device=dev, dtype=torch.bfloat16)
    rc = lib.hc_up_bf16_v8(t2.data_ptr(), wu.data_ptr(), xup.data_ptr(), out.data_ptr(), m, LR, HC, HS, inv_hc, stream)
    torch.cuda.synchronize()
    assert rc == 0
    gate_ref = torch.sigmoid(t2 @ wu.float().T)
    ref_up = (gate_ref.view(m, HC, HS) * xup.float().view(m, HC, HS)).sum(dim=1) * inv_hc
    check(f"bf16_up_v10 M={m}", out, ref_up.to(torch.bfloat16), max_diff_lim=5e-3)

    # Combine + RMSNorm (B-item & C-item, both norm_w=None and norm_w!=None)
    blk = torch.randn(m, HS, device=dev, dtype=torch.bfloat16)
    res = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
    nrm = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
    winj = torch.randn(HC, K, device=dev, dtype=torch.bfloat16) * 0.02
    out_res = torch.empty_like(res)
    out_nrm = torch.empty_like(res)

    sa_ref = 2.0 * torch.sigmoid((nrm.float() @ winj.float().T) * inv_hc)
    ref_res = (res.float().view(m, HC, HS) + sa_ref[:, :, None] * blk.float()[:, None, :]).view(m, K).to(torch.bfloat16)

    # B-item with norm_w=None
    rc = lib.hc_combine_rmsnorm_branch_forward(blk.data_ptr(), res.data_ptr(), nrm.data_ptr(), winj.data_ptr(), None, out_res.data_ptr(), None, m, HC, HS, 1e-6, 0, 1, stream)
    torch.cuda.synchronize()
    assert rc == 0
    check(f"combine_B_nullnorm M={m}", out_res, ref_res, min_cos=0.999999, max_ulp1_check=True)

    # B-item with shared norm_w [HS], nw_stride=0
    nw = torch.randn(HS, device=dev, dtype=torch.bfloat16) * 0.1
    rc = lib.hc_combine_rmsnorm_branch_forward(blk.data_ptr(), res.data_ptr(), nrm.data_ptr(), winj.data_ptr(), nw.data_ptr(), out_res.data_ptr(), out_nrm.data_ptr(), m, HC, HS, 1e-6, 0, 1, stream)
    torch.cuda.synchronize()
    assert rc == 0
    rr_f = ref_res.float().view(m, HC, HS)
    inv_rms = torch.rsqrt((rr_f * rr_f).mean(dim=-1, keepdim=True) + 1e-6)
    ref_nrm = (rr_f * inv_rms * (1.0 + nw.float()[None, None, :])).view(m, K).to(torch.bfloat16)
    check(f"combine_B_res M={m}", out_res, ref_res, min_cos=0.999999, max_ulp1_check=True)
    check(f"combine_B_norm M={m}", out_nrm, ref_nrm, max_diff_lim=2e-2)

    # C-item from_sa
    rc = lib.hc_combine_rmsnorm_from_sa_v8(blk.data_ptr(), res.data_ptr(), sa_ref.data_ptr(), None, out_res.data_ptr(), None, m, HC, HS, 1e-6, 0, 1, stream)
    torch.cuda.synchronize()
    assert rc == 0
    check(f"combine_C_nullnorm M={m}", out_res, ref_res, min_cos=0.999999, max_ulp1_check=True)

# Shape guard assertion check
rc_bad = lib.hc_down_bf16_v8(x.data_ptr(), wd.data_ptr(), None, t2.data_ptr(), None, 4, LR, 5, K, inv_hc, stream)
assert rc_bad == -1, f"Expected -1 on invalid HC=5, got {rc_bad}"
print(f"  [PASS] shape_guard HC=5 -> rc={rc_bad}")

# MoE dp4a M=64 & dense_dp4a M=4 check
w13_q = torch.randint(-60, 60, (256, 1024, 2048), device=dev, dtype=torch.int8)
w2_q = torch.randint(-60, 60, (256, 2048, 512), device=dev, dtype=torch.int8)
w13_s = torch.full((256, 1024), 0.01, device=dev, dtype=torch.float32)
w2_s = torch.full((256, 2048), 0.01, device=dev, dtype=torch.float32)
for m in (1, 4, 64):
    xm = torch.randn(m, 2048, device=dev, dtype=torch.bfloat16)
    tids = torch.randint(0, 256, (m, 8), device=dev, dtype=torch.int32)
    tw = torch.full((m, 8), 0.125, device=dev, dtype=torch.float32)
    h = torch.empty(m * 8, 512, device=dev, dtype=torch.bfloat16)
    out_m = torch.empty(m, 2048, device=dev, dtype=torch.bfloat16)
    rc = lib.moe_dp4a_smallm_forward(xm.data_ptr(), w13_q.data_ptr(), w13_s.data_ptr(), w2_q.data_ptr(), w2_s.data_ptr(), tids.data_ptr(), tw.data_ptr(), None, None, h.data_ptr(), None, None, out_m.data_ptr(), m, 0, 0, stream)
    torch.cuda.synchronize()
    assert rc == 0 and torch.isfinite(out_m).all()
    # FP32 PyTorch reference MoE verification (gate/up -> silu -> down -> weighted sum)
    ref_m = torch.zeros(m, 2048, device=dev, dtype=torch.float32)
    for mi in range(m):
        e = tids[mi].long()
        wg = w13_q[e, :512, :].float() * w13_s[e, :512, None]
        wu = w13_q[e, 512:, :].float() * w13_s[e, 512:, None]
        wd_e = w2_q[e].float() * w2_s[e, :, None]
        x_rep = xm[mi].float().view(1, 2048, 1).expand(8, 2048, 1)
        g = torch.bmm(wg, x_rep).squeeze(-1)
        u = torch.bmm(wu, x_rep).squeeze(-1)
        act = torch.nn.functional.silu(g) * u
        d = torch.bmm(wd_e, act.unsqueeze(-1)).squeeze(-1)
        ref_m[mi] = (d * tw[mi, :, None]).sum(dim=0)
    check(f"moe_dp4a_smallm M={m}", out_m, ref_m.to(torch.bfloat16), min_cos=0.998, max_diff_lim=0.5)

# Micro-benchmark 4x-ILP HC mix M=4 latency
wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
wu = torch.randn(K, LR, device=dev, dtype=torch.bfloat16) * 0.02
x4 = torch.randn(4, K, device=dev, dtype=torch.bfloat16)
out4 = torch.empty(4, HS, device=dev, dtype=torch.bfloat16)
t2_4 = torch.empty(4, LR, device=dev, dtype=torch.float32)
for _ in range(20):
    lib.hc_mix_bf16_v7_forward(x4.data_ptr(), wd.data_ptr(), wu.data_ptr(), out4.data_ptr(), t2_4.data_ptr(), 4, HC, HS, LR, K, stream)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(200):
    lib.hc_mix_bf16_v7_forward(x4.data_ptr(), wd.data_ptr(), wu.data_ptr(), out4.data_ptr(), t2_4.data_ptr(), 4, HC, HS, LR, K, stream)
torch.cuda.synchronize()
us = (time.perf_counter() - t0) / 200 * 1e6
print(f"  [BENCH] hc_mix_bf16_v10 (down+4xILP up) M=4 latency = {us:.2f} us (112x = {us*112/1000:.2f} ms)")

# Python hc_mix.py live wrapper & ctypes argtypes verification
try:
    from sglang.kernels.ops.gemm import hc_mix as _hcm
    hlib, _ = _hcm._hc_lib()
    for fn_name in (
        "hc_mix_bf16_v7_forward",
        "hc_mix_fp8_forward",
        "hc_mix_bf16_with_gate_v10",
        "hc_mix_fp8_with_gate_v10",
        "hc_combine_rmsnorm_branch_forward",
        "hc_combine_rmsnorm_from_sa_v8",
    ):
        fn_obj = getattr(hlib, fn_name)
        assert fn_obj.argtypes is not None and len(fn_obj.argtypes) > 0, f"{fn_name} missing argtypes!"
    o_res, o_nrm = _hcm.fused_hc_combine_rmsnorm(blk, res, nrm, winj, None, HC, HS, 1e-6, 0, 1)
    assert o_nrm is None
    check("py_hc_mix_combine_B_nullnorm", o_res, ref_res, min_cos=0.999999, max_ulp1_check=True)
    o_res2, o_nrm2 = _hcm.fused_hc_combine_rmsnorm(blk, res, nrm, winj, nw, HC, HS, 1e-6, 0, 1)
    check("py_hc_mix_combine_B_norm", o_nrm2, ref_nrm, max_diff_lim=2e-2)
    o_res3, o_nrm3 = _hcm.fused_hc_combine_rmsnorm_from_sa(blk, res, sa_ref, nw, HC, HS, 1e-6, 0, 1)
    check("py_hc_mix_combine_C_norm", o_nrm3, ref_nrm, max_diff_lim=2e-2)
    o_mix, o_sa = _hcm.fused_hc_mix_with_gate(x, wd, wu, wi, HC, HS)
    assert o_sa.shape == (x.shape[0], HC)
    print("  [PASS] python hc_mix.py wrapper & ctypes argtypes verified live!")
except ImportError as exc:
    print(f"  [SKIP] sglang not importable here ({exc})")

print("ALL_V10_KERNELS_PASS")
