exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def quant_act(x):
 M,K=x.shape; xg=x.float().view(M,K//64,64); s=(xg.abs().amax(-1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(xg/s).clamp(-127,127); return q.view(M,K).to(torch.int8),s.squeeze(-1)
xq,xs=quant_act(x); xd=(xq.float().view(M,K//64,64)*xs.view(M,K//64,1)).reshape(M,K)
raw=xd@(wdq.float()*wds.view(256,1)).T
t=torch.nn.functional.silu(raw/4)
print('raw std',raw.std().item(),'t cos',torch.nn.functional.cosine_similarity(t6[:M].flatten(),t.flatten(),0).item())
print('t6',t6[0,:6].tolist()); print('t',t[0,:6].tolist())
# exact up
up=t@(wuq.float()*wus.view(HC*HS,1)).T
gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*xd.view(M,HC,HS)).mean(1)
print('v6 vs exact ref cos',torch.nn.functional.cosine_similarity(o6.float().flatten(),ref.flatten(),0).item())
print('out',o6[0,:6].tolist(),'ref',ref[0,:6].tolist())
