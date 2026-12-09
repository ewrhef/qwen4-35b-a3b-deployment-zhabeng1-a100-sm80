import ctypes, torch, time
lib=ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so"); lib.hc_mix_forward.restype=ctypes.c_int
dev="cuda"; R,HC,HS,LR,K=1,4,2048,256,8192
x=torch.randn(R,HC*HS,device=dev,dtype=torch.bfloat16)*0.1
wd=torch.randn(LR,K,device=dev,dtype=torch.bfloat16)*0.05
wu=torch.randn(HC*HS,LR,device=dev,dtype=torch.bfloat16)*0.05
t2=torch.empty((8,LR),dtype=torch.float32,device=dev)
out=torch.empty((8,HS),dtype=torch.bfloat16,device=dev)
def run(M):
    rc=lib.hc_mix_forward(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),
      ctypes.c_void_p(wu.data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(t2.data_ptr()),
      M,HC,HS,LR,K,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc==0
# reference (float32)
t=(x[:1].float()@wd.float().T)/HC
t2r=t*torch.sigmoid(t)
acc=t2r@wu.float().T  # [1, HC*HS]
gate=torch.sigmoid(acc.view(1,HC,HS))
href=(gate*x[:1].float().view(1,HC,HS)).sum(1)/HC
run(1); torch.cuda.synchronize()
ref=href[0]; got=out[0].float()
print("cos", torch.nn.functional.cosine_similarity(ref,got,dim=0).item(), "maxdiff", (ref-got).abs().max().item())
for _ in range(10): run(1)
torch.cuda.synchronize(); t0=time.perf_counter()
for _ in range(200): run(1)
torch.cuda.synchronize(); print("hc mix %.1f us/call" % ((time.perf_counter()-t0)/200*1e6))

from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(50): run(1)
    torch.cuda.synchronize()
for evt in prof.key_averages():
    if evt.device_time_total > 0:
        print("%-28s %8.2f us x%d" % (evt.key[:28], evt.device_time/50, evt.count/50))
