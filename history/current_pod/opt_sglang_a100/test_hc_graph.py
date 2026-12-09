import ctypes, torch, time
lib=ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so"); lib.hc_mix_forward.restype=ctypes.c_int
dev="cuda"; R,HC,HS,LR,K=1,4,2048,256,8192
x=torch.randn(R,HC*HS,device=dev,dtype=torch.bfloat16)*0.1
wd=torch.randn(LR,K,device=dev,dtype=torch.bfloat16)*0.05
wu=torch.randn(HC*HS,LR,device=dev,dtype=torch.bfloat16)*0.05
t2=torch.empty((8,LR),dtype=torch.float32,device=dev)
out=torch.empty((8,HS),dtype=torch.bfloat16,device=dev)
def run():
    rc=lib.hc_mix_forward(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),
      ctypes.c_void_p(wu.data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(t2.data_ptr()),
      R,HC,HS,LR,K,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); assert rc==0
for _ in range(20): run()
torch.cuda.synchronize()
g=torch.cuda.CUDAGraph()
s=torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3): run()
torch.cuda.current_stream().wait_stream(s)
with torch.cuda.graph(g):
    for _ in range(113): run()
def replay():
    g.replay()
torch.cuda.synchronize(); t0=time.perf_counter()
for _ in range(50): replay()
torch.cuda.synchronize(); print("113 HC calls in graph: %.3f ms -> %.1f us/call" % ((time.perf_counter()-t0)/50*1e3, (time.perf_counter()-t0)/50/113*1e6))
