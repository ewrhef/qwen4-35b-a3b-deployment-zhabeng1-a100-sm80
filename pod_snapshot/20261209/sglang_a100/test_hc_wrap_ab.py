import ctypes,torch
dev='cuda'; M,K,HC,HS,LR=4,8192,4,2048,256
torch.manual_seed(1)
x=torch.randn(M,K,device=dev,dtype=torch.bfloat16)
wd=torch.randn(LR,K,device=dev,dtype=torch.bfloat16)
wu=torch.randn(HC*HS,LR,device=dev,dtype=torch.bfloat16)
def run(so):
 lib=ctypes.CDLL(so); f=lib.hc_mix_bf16_v7_forward
 f.restype=ctypes.c_int
 f.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*5+[ctypes.c_void_p]
 out=torch.empty(M,HS,device=dev,dtype=torch.bfloat16); t2=torch.empty(M,LR,device=dev,dtype=torch.float32)
 rc=f(ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(wd.data_ptr()),ctypes.c_void_p(wu.data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(t2.data_ptr()),M,HC,HS,LR,K,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
 torch.cuda.synchronize(); return rc,out,t2
for so in ['/opt/qwen4_sm80_ops_v8.so.bak.v9boot1','/opt/qwen4_sm80_ops_v8.so']:
 rc,out,t2=run(so); print(so,'rc',rc,'mean',out.float().abs().mean().item(),'sum',out.float().sum().item())
 if so.endswith('boot1'): ref=out.clone(); rt=t2.clone()
 else:
  cos=torch.nn.functional.cosine_similarity(out.float().flatten(),ref.float().flatten(),dim=0).item(); md=(out.float()-ref.float()).abs().max().item()
  print('OUT cos',cos,'maxdiff',md,'T2 maxdiff',(t2-rt).abs().max().item())
