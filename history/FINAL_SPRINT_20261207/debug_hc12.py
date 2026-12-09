exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def run(wu2,ws2,label):
 o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
 V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wu2),cp(ws2),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
 up=tt[:M].float()@(wu2.float()*ws2.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*x.float().view(M,HC,HS)).mean(1)
 print(label,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',o[0,:3].tolist(),ref[0,:3].tolist())
# ones weights, actual per-row scales -> varying up but not saturated? t2 sum ~ thousands * .02 -> tens, saturates. make t2 small by scale down wd? 
run(torch.ones(HC*HS,256,dtype=torch.int8,device='cuda').contiguous(),wus,'ones + actual scale')
# random small weights int8 + actual scale, but output maybe
wi=torch.randint(-10,11,(HC*HS,256),device='cuda',dtype=torch.int8).contiguous()
run(wi,wus,'small random + actual scale')
# use normal q but scale only every row? actual
run(wuq,wus,'normal + actual')
# print scales for jj0 rows
print('wus row0 branches',[wus[g*HS].item() for g in range(4)])
