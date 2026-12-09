import ctypes,torch
lib=ctypes.CDLL('/opt/qwen4_sm80_ops_v8.so')
M,K,HC,HS,LR=4,8192,4,2048,256
x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); wd=torch.randn(LR,K,device='cuda',dtype=torch.bfloat16); wu=torch.randn(HC*HS,LR,device='cuda',dtype=torch.bfloat16)
t2=torch.empty(M,LR,device='cuda',dtype=torch.float32); out=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16)
f=lib.hc_down_bf16_v8; f.restype=ctypes.c_int; f.argtypes=[ctypes.c_void_p]*3+[ctypes.c_void_p]*2+[ctypes.c_int]*4+[ctypes.c_float,ctypes.c_void_p]
rc=f(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),None,ctypes.c_void_p(t2.data_ptr()),None,M,LR,HC,K,1.0/HC,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); print('down rc',rc,'t2',t2.flatten()[:4])
g=lib.hc_up_bf16_v8; g.restype=ctypes.c_int; g.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_float,ctypes.c_void_p]
rc2=g(ctypes.c_void_p(t2.data_ptr()),ctypes.c_void_p(wu.data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(out.data_ptr()),M,LR,HC,HS,1.0/HC,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize(); print('up rc',rc2,'out',out.float().abs().mean().item())
