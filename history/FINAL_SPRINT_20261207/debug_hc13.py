exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
up0=(tt[:M].float()@wuq.float().T).view(M,HC,HS)
sc=wus.view(HC,HS)
import itertools
best=[]
for p in itertools.permutations(range(4)):
 ref=(torch.sigmoid(up0*sc[list(p)].view(1,HC,HS))*x.float().view(M,HC,HS)).mean(1)
 c=torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item()
 best.append((c,p,ref[0,:3].tolist()))
for c,p,r in sorted(best,reverse=True)[:5]: print(c,p,r)
print('out',o[0,:3].tolist())
