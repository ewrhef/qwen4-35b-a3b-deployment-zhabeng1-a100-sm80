exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
# actual output
o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
up0=tt[:M].float()@(wuq.float()).T  # weights q, no scales
SC=wus.view(HC,HS)
# variants scale per g,j vs per j vs per g
for label,sc in [('row',SC),('per_j',SC[0:1,:].expand(HC,HS)),('per_g',SC[:,0:1].expand(HC,HS)),('swapped',SC.flip(0))]:
 up=(up0.view(M,HC,HS)*sc.view(1,HC,HS)).view(M,HC*HS)
 gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*x.float().view(M,HC,HS)).mean(1)
 print(label,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',o[0,:3].tolist(),ref[0,:3].tolist())
print('sc rows jj0',SC[:,0].tolist())
