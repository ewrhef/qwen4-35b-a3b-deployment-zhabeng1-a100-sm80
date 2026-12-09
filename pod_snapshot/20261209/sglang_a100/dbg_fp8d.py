import ctypes, torch
P,I,F=ctypes.c_void_p,ctypes.c_int,ctypes.c_float
lib=ctypes.CDLL('/opt/qwen4_sm80_ops_v8.so'); lib.hc_down_fp8_v8.argtypes=[P,P,P,P,P,P,I,I,I,I,F,P]
M,LR,HC,K=1,256,4,8192
x=torch.ones(M,K,device='cuda',dtype=torch.bfloat16)
wi=torch.ones(HC,K,device='cuda',dtype=torch.bfloat16)
wd_s=torch.ones(LR,device='cuda',dtype=torch.float32)
for name, wd_f in [('all', torch.ones(LR,K)), ('half', torch.cat([torch.ones(LR,K//2),torch.zeros(LR,K//2)],1)), ('first16', torch.cat([torch.ones(LR,16),torch.zeros(LR,K-16)],1))]:
    wd_q=wd_f.to(torch.float8_e4m3fn).cuda()
    t2=torch.empty(M,LR,device='cuda',dtype=torch.float32); sa=torch.empty(M,HC,device='cuda',dtype=torch.float32)
    rc=lib.hc_down_fp8_v8(x.data_ptr(),wd_q.view(torch.uint8).data_ptr(),wd_s.data_ptr(),wi.data_ptr(),t2.data_ptr(),sa.data_ptr(),M,LR,HC,K,0.25,torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize(); print(name,'rc',rc,'t2[0]',t2[0,0].item(),'expect',wd_f[0].sum().item()/4)
