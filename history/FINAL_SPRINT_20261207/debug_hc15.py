exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
up0=(tt[:M].float()@wuq.float().T).view(M,HC,HS)
for label,sc in [('one',torch.ones_like(wus).view(HC,HS)),('actual',wus.view(HC,HS)),('sqrt',wus.sqrt().view(HC,HS)),('inv',(1/wus).view(HC,HS))]:
 ref=(torch.sigmoid(up0*sc.view(1,HC,HS))*x.float().view(M,HC,HS)).mean(1)
 print(label,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',ref[0,:3].tolist())
print('out',o[0,:3].tolist(),'tt row0',tt[0,:3].tolist())
