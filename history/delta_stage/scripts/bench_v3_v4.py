import ctypes, torch, time
torch.manual_seed(0)
def load(p):
    lib=ctypes.CDLL(p)
    for n in ("dense_dp4a_smallm_forward","moe_dp4a_smallm_forward"):
        if hasattr(lib,n):
            f=getattr(lib,n); f.restype=ctypes.c_int
    lib.dense_dp4a_smallm_forward.argtypes=[ctypes.c_void_p]*4+[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
    return lib
def prep(N,K):
    w=torch.randn(N,K,device="cuda",dtype=torch.bfloat16)
    s=(w.abs().amax(1,keepdim=True)/127).clamp(min=1e-8)
    wq=torch.round(w/s).clamp(-127,127).to(torch.int8).contiguous()
    return w,wq,s.reshape(-1).float().contiguous()
def bench(lib,N,K,label):
    w,wq,ws=prep(N,K)
    M=1
    x=torch.randn(M,K,device="cuda",dtype=torch.bfloat16).contiguous()
    ref=(x@w.T).float()
    xq=torch.empty(M,K,device="cuda",dtype=torch.int8)
    xs=torch.empty(M,(K+63)//64,device="cuda",dtype=torch.float32)
    out=torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
    f=lib.dense_dp4a_smallm_forward
    rc=f(x.data_ptr(),wq.data_ptr(),ws.data_ptr(),None,xq.data_ptr(),xs.data_ptr(),out.data_ptr(),M,N,K,torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    cos=torch.nn.functional.cosine_similarity(out.float()[0],ref[0],dim=0).item()
    for _ in range(10): f(x.data_ptr(),wq.data_ptr(),ws.data_ptr(),None,xq.data_ptr(),xs.data_ptr(),out.data_ptr(),M,N,K,torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize(); e1,e2=torch.cuda.Event(True),torch.cuda.Event(True); e1.record()
    for _ in range(200): f(x.data_ptr(),wq.data_ptr(),ws.data_ptr(),None,xq.data_ptr(),xs.data_ptr(),out.data_ptr(),M,N,K,torch.cuda.current_stream().cuda_stream)
    e2.record(); torch.cuda.synchronize(); t=e1.elapsed_time(e2)/200
    print("%-18s %-28s rc=%d cos=%.6f  %.1f us  %.0f GB/s" % (label, f"N={N} K={K}", rc, cos, t*1000, (N*K+M*K*2)/ (t*1e-3)/1e9))
v3=load("/opt/qwen4_sm80_ops_v3.so"); v4=load("/opt/qwen4_sm80_ops_v4.so")
for N,K in ((8192,2048),(2048,4096),(512,2048)):
    bench(v3,N,K,"v3(原文)"); bench(v4,N,K,"v4(改后)")
