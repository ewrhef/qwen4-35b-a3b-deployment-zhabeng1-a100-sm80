import ctypes,torch
P=ctypes.c_void_p; I=ctypes.c_int; F=ctypes.c_float
lib=ctypes.CDLL('/opt/qwen4_sm80_ops_v8.so.bak.v9boot1')
f=lib.hc_down_bf16_v8; f.restype=I; f.argtypes=[P,P,P,P,P,I,I,I,I,F,P]
M,K,HC,LR=4,8192,4,256
torch.manual_seed(1); x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); wd=torch.randn(LR,K,device='cuda',dtype=torch.bfloat16)
for mode in ('null','full'):
 wi=None; sa=None
 if mode=='full':
  wi=torch.randn(HC,K,device='cuda',dtype=torch.bfloat16); sa=torch.empty(M,HC,device='cuda',dtype=torch.float32)
 t2=torch.empty(M,LR,device='cuda',dtype=torch.float32)
 rc=f(x.data_ptr(),wd.data_ptr(),None if wi is None else wi.data_ptr(),t2.data_ptr(),None if sa is None else sa.data_ptr(),M,LR,HC,K,1.0/HC,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize()
 print(mode,'rc',rc,'t2[:4]',t2.flatten()[:4].tolist(),'mean',t2.mean().item())
 if mode=='full': ref=t2.clone()
 else: print('diff full', (t2-ref).abs().max().item(), 'cos', torch.nn.functional.cosine_similarity(t2.flatten(),ref.flatten(),dim=0).item())
# reference torch
s=torch.sigmoid((x.float()@wd.float().T)/HC)
print('torch t2[:4]',s.flatten()[:4].tolist(),'mean',s.mean().item())
