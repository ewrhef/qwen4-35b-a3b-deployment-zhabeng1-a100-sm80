exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(wus),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
up=tt[:M].float()@(wuq.float()*wus.view(HC*HS,1)).T
gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*x.float().view(M,HC,HS)).mean(1)
for r in range(1):
 for j in range(16):
  c=torch.nn.functional.cosine_similarity(o[r,j*128:(j+1)*128].float(),ref[r,j*128:(j+1)*128].flatten(),0).item()
  print(j,round(c,4),round(o[r,j*128].item(),4),round(ref[r,j*128].item(),4))
