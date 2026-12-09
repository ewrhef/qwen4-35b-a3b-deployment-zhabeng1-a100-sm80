import torch, ctypes as ct
from torch.profiler import profile, ProfilerActivity
lib=ct.CDLL("/opt/qwen4_sm80_ops_v4_test.so"); lib.hc_mix_forward.restype=ct.c_int
dev="cuda"; rows,HC,HS,LR,K=1,4,2048,256,8192
x=torch.randn(rows,HC*HS,device=dev,dtype=torch.bfloat16)
wd=(torch.randn(LR,K,device=dev,dtype=torch.float32)*0.02).to(torch.bfloat16)
wu=(torch.randn(HC*HS,LR,device=dev,dtype=torch.float32)*0.05).to(torch.bfloat16)
out=torch.empty(rows,HS,device=dev,dtype=torch.bfloat16)
t2=torch.empty(8,LR,device=dev,dtype=torch.float32)
def call(n=200):
    for _ in range(n):
        lib.hc_mix_forward(ct.c_void_p(x.data_ptr()),ct.c_void_p(wd.data_ptr()),ct.c_void_p(wu.data_ptr()),ct.c_void_p(out.data_ptr()),ct.c_void_p(t2.data_ptr()),rows,HC,HS,LR,K,ct.c_void_p(torch.cuda.current_stream().cuda_stream))
call(20); torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    call(200); torch.cuda.synchronize()
for e in prof.key_averages():
    if "k_hc" in e.key:
        print("%-20s count %d avg %.2f us" % (e.key, e.count, e.self_device_time_total/e.count))
