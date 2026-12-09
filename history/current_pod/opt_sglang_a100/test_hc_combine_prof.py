import torch, ctypes as ct
from torch.profiler import profile, ProfilerActivity
lib = ct.CDLL("/opt/qwen4_sm80_ops_v4_test.so"); lib.hc_combine_forward.restype = ct.c_int
dev="cuda"; rows,HS,HC=1,2048,4
res=torch.randn(rows,HC*HS,device=dev,dtype=torch.bfloat16)
nrm=torch.randn(rows,HC*HS,device=dev,dtype=torch.bfloat16)
w=(torch.randn(HC,HC*HS,device=dev,dtype=torch.float32)*0.02).to(torch.bfloat16)
blk=torch.randn(rows,HS,device=dev,dtype=torch.bfloat16)
out=torch.empty_like(res)
def call(n=200):
    for _ in range(n):
        lib.hc_combine_forward(ct.c_void_p(blk.data_ptr()),ct.c_void_p(res.data_ptr()),ct.c_void_p(nrm.data_ptr()),ct.c_void_p(w.data_ptr()),ct.c_void_p(out.data_ptr()),rows,ct.c_void_p(torch.cuda.current_stream().cuda_stream))
call(20); torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    call(200); torch.cuda.synchronize()
evs=[e for e in prof.key_averages() if "hc_combine" in e.key]
for e in evs:
    print(e.key, "count", e.count, "cuda_time_avg_us %.2f" % (e.self_device_time_total/e.count))
