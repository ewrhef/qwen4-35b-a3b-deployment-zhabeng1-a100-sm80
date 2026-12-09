exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def run(ws2,label):
 o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
 rc=V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wuq),cp(ws2),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
 up=tt[:M].float()@(wuq.float()*ws2.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*x.float().view(M,HC,HS)).mean(1)
 print(label,'rc',rc,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',o[0,:3].tolist(),ref[0,:3].tolist())
for val in [1.0,0.03,0.1,0.01]:
 run(torch.full((HC*HS,),val,device='cuda',dtype=torch.float32),f'const {val}')
# per-row scales but monotonic
run(torch.linspace(0.01,0.1,HC*HS,device='cuda'),'linspace')
print('actual wus range',wus.min().item(),wus.max().item(),wus[:4].tolist())
