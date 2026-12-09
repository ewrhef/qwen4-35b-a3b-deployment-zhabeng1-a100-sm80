import ctypes, torch
P,I,F=ctypes.c_void_p,ctypes.c_int,ctypes.c_float
lib=ctypes.CDLL('/opt/qwen4_sm80_ops_v8.so')
lib.hc_down_fp8_v8.argtypes=[P,P,P,P,P,P,I,I,I,I,F,P]
M,LR,HC,K=1,256,4,8192
x=torch.ones(M,K,device='cuda',dtype=torch.bfloat16)
wd=torch.ones(LR,K,device='cuda',dtype=torch.bfloat16)
wi=torch.ones(HC,K,device='cuda',dtype=torch.bfloat16)
wd_s=torch.ones(LR,device='cuda',dtype=torch.float32)
wd_q=torch.ones(LR,K,device='cuda',dtype=torch.float32).to(torch.float8_e4m3fn)
print('q sample',wd_q.view(torch.uint8)[0,:4].cpu().tolist())
t2=torch.empty(M,LR,device='cuda',dtype=torch.float32); sa=torch.empty(M,HC,device='cuda',dtype=torch.float32)
rc=lib.hc_down_fp8_v8(x.data_ptr(),wd_q.view(torch.uint8).data_ptr(),wd_s.data_ptr(),wi.data_ptr(),t2.data_ptr(),sa.data_ptr(),M,LR,HC,K,0.25,torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize(); print('rc',rc,'t2',t2[0,:4].cpu().tolist(),'sa',sa[0].cpu().tolist())
