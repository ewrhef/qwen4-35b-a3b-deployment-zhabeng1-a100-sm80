import ctypes, torch
torch.manual_seed(1)
V4=ctypes.CDLL('/opt/qwen4_sm80_ops_v4.so'); V6=ctypes.CDLL('/opt/qwen4_sm80_ops_v6.so')
V4.hc_mix_forward.restype=ctypes.c_int
V4.hc_mix_forward.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_void_p]
V6.hc_mix_int8_forward.restype=ctypes.c_int
V6.hc_mix_int8_forward.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*5+[ctypes.c_void_p]
def cp(t): return ctypes.c_void_p(t.data_ptr())
S=torch.cuda.current_stream().cuda_stream
M,HC,HS,K=4,4,2048,8192
x=torch.randn(M,HC*HS,device='cuda',dtype=torch.bfloat16).contiguous()
wd=torch.randn(256,K,device='cuda',dtype=torch.bfloat16).contiguous()
wu=torch.randn(HC*HS,256,device='cuda',dtype=torch.bfloat16).contiguous()
def q(w):
 s=(w.abs().amax(1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(w.float()/s).clamp(-127,127).to(torch.int8).contiguous(); return q,s.reshape(-1).contiguous()
wdq,wds=q(wd); wuq,wus=q(wu)
t2=torch.empty(8,256,device='cuda',dtype=torch.float32)
o4=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16)
rc4=V4.hc_mix_forward(cp(x),cp(wd),cp(wu),cp(o4),cp(t2),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
o6=torch.empty_like(o4); t6=torch.empty_like(t2)
rc6=V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(o6),cp(t6),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
# original math
a=x.float()@wd.float().T
t=a*torch.sigmoid(a)
up=t@wu.float().T
gate=torch.sigmoid(up).view(M,HC,HS)
ref=(gate*x.float().view(M,HC,HS)).mean(1)
for name,o in [('v4',o4),('v6',o6)]:
 cos=torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item()
 print(name,'rc',rc4 if name=='v4' else rc6,'cos',cos,'first',o[0,:6].float().tolist(),'ref',ref[0,:6].tolist(),'norms',o.float().norm().item(),ref.norm().item())
print('v4 vs v6 cos',torch.nn.functional.cosine_similarity(o4.float().flatten(),o6.float().flatten(),0).item())
print('t2 first',t2[0,:6].tolist(),t6[0,:6].tolist(),'t2 cos',torch.nn.functional.cosine_similarity(t2[0,:256].flatten(),t6[0,:256].flatten(),0).item())
print('t exact first',t[0,:6].tolist())
