import ctypes, torch, time
lib=ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so")
lib.dense_dp4a_smallm_forward_f32.restype=ctypes.c_int
dev="cuda"; N,K=248320,2048
wd=torch.randint(-127,127,(N,K),device=dev,dtype=torch.int8)
sd=(torch.rand(N,device=dev)*0.01+1e-3).float()
x=torch.randn(8,K,device=dev,dtype=torch.bfloat16)*0.5
xq=torch.empty((8,K),dtype=torch.int8,device=dev); xs=torch.empty((8,K//64),dtype=torch.float32,device=dev)
o32=torch.empty((8,N),dtype=torch.float32,device=dev)
def run(M):
    rc=lib.dense_dp4a_smallm_forward_f32(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),
      ctypes.c_void_p(sd.data_ptr()),None,ctypes.c_void_p(xq.data_ptr()),ctypes.c_void_p(xs.data_ptr()),
      ctypes.c_void_p(o32.data_ptr()),M,N,K,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    assert rc==0
run(1); torch.cuda.synchronize()
ref=(x[0].float()@wd.float().T)*sd
print("M=1 cos", torch.nn.functional.cosine_similarity(ref.flatten(),o32[0].flatten(),dim=0).item(), o32.dtype)
for M in (1,4):
    for _ in range(3): run(M)
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(20): run(M)
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/20
    print("M=%d %.3f ms -> %.0f GB/s" % (M,dt*1e3,0.508/dt))
