exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def qa(z):
 M,K=z.shape; g=z.float().view(M,K//64,64); s=(g.abs().amax(-1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(g/s).clamp(-127,127); return (q*s).reshape(M,K),s.squeeze(-1)
xq,xs=qa(x)
xd=(xq.float().view(M,K//64,64)*xs.view(M,K//64,1)).reshape(M,K)
down=xd@(wdq.float()*wds.view(256,1)).T/4
t=down*torch.sigmoid(down)
print('t6 vs down cos',torch.nn.functional.cosine_similarity(t6[:M].flatten(),t.flatten(),0).item())
print('t6 row0',t6[0,:6].tolist()); print('t row0',t[0,:6].tolist())
print('t6 row1',t6[1,:6].tolist()); print('t row1',t[1,:6].tolist())
# up from exact t and exact/quant weights compare output
for wt in ['quant','bf16']:
 wmat=wuq.float()*wus.view(HC*HS,1) if wt=='quant' else wu.float()
 up=t@wmat.T; gate=torch.sigmoid(up).view(M,HC,HS); ref=(gate*xd.view(M,HC,HS)).mean(1)
 print(wt,'cos',torch.nn.functional.cosine_similarity(o6.float().flatten(),ref.flatten(),0).item(),'first',ref[0,:6].tolist())
