import ctypes,torch,sys
P=ctypes.c_void_p; I=ctypes.c_int; F=ctypes.c_float
so=sys.argv[1]
lib=ctypes.CDLL(so); f=lib.hc_down_bf16_v8; f.restype=I; f.argtypes=[P,P,P,P,P,I,I,I,I,F,P]
M,K,HC,LR=4,8192,4,256
torch.manual_seed(1); x=torch.randn(M,K,device='cuda',dtype=torch.bfloat16); wd=torch.randn(LR,K,device='cuda',dtype=torch.bfloat16)*0.02
wi=torch.randn(HC,K,device='cuda',dtype=torch.bfloat16)*0.02; sa=torch.empty(M,HC,device='cuda',dtype=torch.float32)
for mode in ('null','full'):
 t2=torch.empty(M,LR,device='cuda',dtype=torch.float32)
 rc=f(x.data_ptr(),wd.data_ptr(),None if mode=='null' else wi.data_ptr(),t2.data_ptr(),None if mode=='null' else sa.data_ptr(),M,LR,HC,K,1.0/HC,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)); torch.cuda.synchronize()
 a=(x.float()@wd.float().T)/HC; ref=a/(1+torch.exp(-a))
 print(so,mode,'rc',rc,'mean',t2.mean().item(),'max',t2.max().item(),'cos',torch.nn.functional.cosine_similarity(t2.flatten(),ref.flatten(),dim=0).item(),'maxdiff',(t2-ref).abs().max().item())
 print(' sample',t2.flatten()[:4].tolist(),'ref',ref.flatten()[:4].tolist())
