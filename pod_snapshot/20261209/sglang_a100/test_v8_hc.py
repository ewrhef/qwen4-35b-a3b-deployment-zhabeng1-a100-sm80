#!/usr/bin/env python3
import ctypes, os, torch
torch.manual_seed(0)
dev = "cuda"
lib = ctypes.CDLL("/opt/qwen4_sm80_ops_v8.so")
P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
lib.hc_down_bf16_v8.argtypes = [P,P,P,P,P,I,I,I,I,F,P]
lib.hc_down_bf16_v8.restype = I
lib.hc_down_fp8_v8.argtypes = [P,P,P,P,P,P,I,I,I,I,F,P]
lib.hc_down_fp8_v8.restype = I
lib.hc_up_bf16_v8.argtypes = [P,P,P,P,I,I,I,I,F,P]
lib.hc_up_bf16_v8.restype = I
lib.hc_up_fp8_v8.argtypes = [P,P,P,P,P,I,I,I,I,F,P]
lib.hc_up_fp8_v8.restype = I
lib.hc_combine_rmsnorm_from_sa_v8.argtypes = [P,P,P,P,P,P,I,I,I,F,I,I,P]
lib.hc_combine_rmsnorm_from_sa_v8.restype = I
M, LR, HC, HS = 4, 256, 4, 2048
K = HC * HS
inv_hc = 1.0 / HC

def cos(a, b):
    a = a.float().flatten(); b = b.float().flatten()
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))

def stats(name, a, b):
    a = a.float(); b = b.float()
    d = (a - b).abs()
    print(f"{name}: cos={cos(a,b):.9f} maxdiff={d.max().item():.8g} mean={d.mean().item():.8g}")

for m in (1, 4):
    x = torch.randn(m, K, device=dev, dtype=torch.bfloat16)
    wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
    wi = torch.randn(HC, K, device=dev, dtype=torch.bfloat16) * 0.02
    t2 = torch.empty(m, LR, device=dev, dtype=torch.float32)
    sa = torch.empty(m, HC, device=dev, dtype=torch.float32)
    rc = lib.hc_down_bf16_v8(x.data_ptr(), wd.data_ptr(), wi.data_ptr(),
                             t2.data_ptr(), sa.data_ptr(), m, LR, HC, K,
                             inv_hc, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    a_ref = (x.float() @ wd.float().T) * inv_hc
    ref_t2 = a_ref / (1.0 + torch.exp(-a_ref))
    ref_sa = 2.0 * torch.sigmoid((x.float() @ wi.float().T) * inv_hc)
    print(f"BF16 down M={m} rc={rc}")
    stats("  t2", t2, ref_t2)
    stats("  sa", sa, ref_sa)

# FP8 down
x = torch.randn(4, K, device=dev, dtype=torch.bfloat16)
wd = torch.randn(LR, K, device=dev, dtype=torch.bfloat16) * 0.02
wi = torch.randn(HC, K, device=dev, dtype=torch.bfloat16) * 0.02
wd_s = (wd.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12)
wi_s = (wi.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12)
wd_q = (wd.float() / wd_s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
wi_q = (wi.float() / wi_s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
wd_dq = (wd_q.float() * wd_s[:, None]).to(torch.bfloat16)
wi_dq = (wi_q.float() * wi_s[:, None]).to(torch.bfloat16)
t2 = torch.empty(4, LR, device=dev, dtype=torch.float32)
sa = torch.empty(4, HC, device=dev, dtype=torch.float32)
rc = lib.hc_down_fp8_v8(x.data_ptr(), wd_q.view(torch.uint8).data_ptr(), wd_s.data_ptr(),
                        wi.data_ptr(), t2.data_ptr(), sa.data_ptr(),
                        4, LR, HC, K, inv_hc, torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
a_ref = (x.float() @ wd_dq.float().T) * inv_hc
ref_t2 = a_ref / (1.0 + torch.exp(-a_ref))
ref_sa = 2.0 * torch.sigmoid((x.float() @ wi_dq.float().T) * inv_hc)
print(f"FP8 down M=4 rc={rc}")
stats("  t2", t2, ref_t2)
stats("  sa", sa, ref_sa)

# up BF16
t2 = torch.randn(4, LR, device=dev, dtype=torch.float32) * 2
wu = torch.randn(HC * HS, LR, device=dev, dtype=torch.bfloat16) * 0.02
xup = torch.randn(4, HC * HS, device=dev, dtype=torch.bfloat16)
out = torch.empty(4, HS, device=dev, dtype=torch.bfloat16)
rc = lib.hc_up_bf16_v8(t2.data_ptr(), wu.data_ptr(), xup.data_ptr(), out.data_ptr(),
                       4, LR, HC, HS, inv_hc, torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
ref = torch.zeros(4, HS, device=dev, dtype=torch.float32)
for g in range(HC):
    s = torch.sigmoid((t2 @ wu[g*HS:(g+1)*HS, :].float().T))
    ref += s * xup[:, g*HS:(g+1)*HS].float()
ref = (ref * inv_hc)
print(f"BF16 up M=4 rc={rc}")
stats("  out(bf16)", out, ref.to(torch.bfloat16))
stats("  out(vs fp32)", out, ref)

# combine + rmsnorm
blk = torch.randn(4, HS, device=dev, dtype=torch.bfloat16)
res = torch.randn(4, HC * HS, device=dev, dtype=torch.bfloat16) * 0.1
sa = torch.randn(4, HC, device=dev, dtype=torch.float32)
nw = torch.randn(HC, HS, device=dev, dtype=torch.bfloat16) * 0.1 + 1.0
out_res = torch.empty(4, HC * HS, device=dev, dtype=torch.bfloat16)
out_norm = torch.empty(4, HC * HS, device=dev, dtype=torch.bfloat16)
rc = lib.hc_combine_rmsnorm_from_sa_v8(blk.data_ptr(), res.data_ptr(), sa.data_ptr(),
                                        nw.data_ptr(), out_res.data_ptr(), out_norm.data_ptr(),
                                        4, HC, HS, 1e-6, HS, 1,
                                        torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
ref_res = res.float().reshape(4, HC, HS).clone()
for c in range(HC):
    ref_res[:, c, :] += sa[:, c:c+1] * blk.float()
ref_res = out_res.float().reshape(4, HC * HS)
ms = (ref_res * ref_res).reshape(4, HC, HS).mean(-1, keepdim=True)
ref_norm = ref_res.reshape(4, HC, HS) * torch.rsqrt(ms + 1e-6) * (nw.float() + 1.0)
ref_norm = ref_norm.reshape(4, HC * HS)
print(f"combine M=4 rc={rc}")
stats("  out_res", out_res, ref_res.to(torch.bfloat16))
stats("  out_norm", out_norm, ref_norm.to(torch.bfloat16))
print("DONE")
