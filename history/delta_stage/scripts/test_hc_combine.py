import torch, ctypes as ct, time
lib = ct.CDLL("/opt/qwen4_sm80_ops_v4_test.so")
lib.hc_combine_forward.restype = ct.c_int
dev = "cuda"
torch.manual_seed(0)
rows, HS, HC = 1, 2048, 4
res = torch.randn(rows, HC*HS, device=dev, dtype=torch.bfloat16)
nrm = torch.randn(rows, HC*HS, device=dev, dtype=torch.bfloat16)
w   = (torch.randn(HC, HC*HS, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
blk = torch.randn(rows, HS, device=dev, dtype=torch.bfloat16)
out = torch.empty_like(res)

def ref():
    a = 2*torch.sigmoid((nrm.float() @ w.float().T)/HC)  # [rows, HC]
    r = res.float().view(rows, HC, HS)
    b = blk.float().unsqueeze(1)
    o = (r + a.unsqueeze(-1)*b).view(rows, HC*HS)
    return o.to(torch.bfloat16)

rc = lib.hc_combine_forward(ct.c_void_p(blk.data_ptr()), ct.c_void_p(res.data_ptr()),
    ct.c_void_p(nrm.data_ptr()), ct.c_void_p(w.data_ptr()), ct.c_void_p(out.data_ptr()),
    rows, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize()
print("rc", rc)
R = ref()
d = (out.float()-R.float()).abs().max().item()
cos = torch.nn.functional.cosine_similarity(out.float().flatten(), R.float().flatten(), dim=0).item()
print("maxdiff %.5f cos %.8f" % (d, cos))
# determinism
out2 = torch.empty_like(res)
lib.hc_combine_forward(ct.c_void_p(blk.data_ptr()), ct.c_void_p(res.data_ptr()),
    ct.c_void_p(nrm.data_ptr()), ct.c_void_p(w.data_ptr()), ct.c_void_p(out2.data_ptr()),
    rows, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize()
print("bitwise_equal", torch.equal(out, out2))
# timing (112 calls, graph-like loop)
for _ in range(20): lib.hc_combine_forward(ct.c_void_p(blk.data_ptr()), ct.c_void_p(res.data_ptr()), ct.c_void_p(nrm.data_ptr()), ct.c_void_p(w.data_ptr()), ct.c_void_p(out.data_ptr()), rows, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize()
t0=time.perf_counter()
N=112
for _ in range(N):
    lib.hc_combine_forward(ct.c_void_p(blk.data_ptr()), ct.c_void_p(res.data_ptr()), ct.c_void_p(nrm.data_ptr()), ct.c_void_p(w.data_ptr()), ct.c_void_p(out.data_ptr()), rows, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize()
dt=(time.perf_counter()-t0)/N*1e6
print("per-call %.1f us  (112 calls = %.3f ms)" % (dt, dt*112/1000))
# rows=4
rows=4
res4 = torch.randn(rows, HC*HS, device=dev, dtype=torch.bfloat16); nrm4=torch.randn(rows, HC*HS, device=dev, dtype=torch.bfloat16)
blk4=torch.randn(rows, HS, device=dev, dtype=torch.bfloat16); o4=torch.empty_like(res4)
lib.hc_combine_forward(ct.c_void_p(blk4.data_ptr()), ct.c_void_p(res4.data_ptr()), ct.c_void_p(nrm4.data_ptr()), ct.c_void_p(w.data_ptr()), ct.c_void_p(o4.data_ptr()), rows, ct.c_void_p(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize()
a = 2*torch.sigmoid((nrm4.float() @ w.float().T)/HC)
R4 = (res4.float().view(rows,HC,HS) + a.unsqueeze(-1)*blk4.float().unsqueeze(1)).view(rows,HC*HS).to(torch.bfloat16)
print("rows4 maxdiff %.5f" % (o4.float()-R4.float()).abs().max().item())
