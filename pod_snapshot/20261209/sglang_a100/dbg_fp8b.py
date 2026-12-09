import ctypes, torch
P,I,F=ctypes.c_void_p,ctypes.c_int,ctypes.c_float
lib=ctypes.CDLL('/opt/qwen4_sm80_ops_v8.so'); lib.hc_down_fp8_v8.argtypes=[P,P,P,P,P,P,I,I,I,I,F,P]
M,LR,HC,K=1,256,4,8192
torch.manual_seed(0)
wd=(torch.randn(LR,K,device='cuda',dtype=torch.bfloat16)*0.02)
wi=torch.ones(HC,K,device='cuda',dtype=torch.bfloat16)
wd_s=(wd.float().abs().amax(1)/448.0).clamp_min(1e-12)
wd_q=(wd.float()/wd_s[:,None]).clamp(-448,448).to(torch.float8_e4m3fn)
wd_dq=wd_q.float()*wd_s[:,None]
print('scale',wd_s[:4].cpu().tolist(),'wqmax',wd_q.view(torch.uint8)[:4].max().item(),'dqmax',wd_dq.abs().max().item())
x=torch.ones(M,K,device='cuda',dtype=torch.bfloat16)
t2=torch.empty(M,LR,device='cuda',dtype=torch.float32); sa=torch.empty(M,HC,device='cuda',dtype=torch.float32)
rc=lib.hc_down_fp8_v8(x.data_ptr(),wd_q.view(torch.uint8).data_ptr(),wd_s.data_ptr(),wi.data_ptr(),t2.data_ptr(),sa.data_ptr(),M,LR,HC,K,0.25,torch.cuda.current_stream().cuda_stream)
torch.cuda.synchronize()
ref=(wd_dq.sum(1)/4.0)
print('rc',rc,'kernel',t2[0,:5].cpu().tolist(),'ref',ref[:5].cpu().tolist(),'ratio',(t2[0,:5]/ref[:5]).cpu().tolist())
print('cos',torch.nn.functional.cosine_similarity(t2[0],ref,dim=0).item())
