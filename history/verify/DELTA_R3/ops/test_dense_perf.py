import ctypes, torch, time
lib=ctypes.CDLL("/opt/qwen4_sm80_ops_v4.so"); lib.dense_dp4a_smallm_forward.restype=ctypes.c_int
dev="cuda"; N,K=248320,2048
wd=torch.randint(-127,127,(N,K),device=dev,dtype=torch.int8)
sd=(torch.rand(N,device=dev)*0.01+1e-3).float()
x=torch.randn(8,K,device=dev,dtype=torch.bfloat16)*0.5
db={"xq":torch.empty((8,K),dtype=torch.int8,device=dev),"xs":torch.empty((8,K//64),dtype=torch.float32,device=dev),
    "out":torch.empty((8,N),dtype=torch.bfloat16,device=dev)}
def run(M):
    rc=lib.dense_dp4a_smallm_forward(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),
      ctypes.c_void_p(sd.data_ptr()),None,ctypes.c_void_p(db["xq"].data_ptr()),ctypes.c_void_p(db["xs"].data_ptr()),
      ctypes.c_void_p(db["out"].data_ptr()),M,N,K,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    assert rc==0
for M in (1,2,4,8):
    for _ in range(3): run(M)
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(20): run(M)
    torch.cuda.synchronize(); dt=(time.perf_counter()-t0)/20
    print("M=%d %.3f ms -> %.0f GB/s" % (M, dt*1e3, 0.508/dt))
