exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
# use v6 t2 (8,256), quantize exactly, up ref
def qa(z):
 M,K=z.shape; g=z.float().view(M,K//64,64); s=(g.abs().amax(-1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(g/s).clamp(-127,127)
 return (q*s).reshape(M,K)
tq=qa(t6)  # t6 only rows 0..7, M=4
up=tq[:M]@(wuq.float()*wus.view(HC*HS,1)).T
gate=torch.sigmoid(up).view(M,HC,HS)
ref6=(gate*x.float().view(M,HC,HS)).mean(1)*0.25
upn=t6[:M]@(wuq.float()*wus.view(HC*HS,1)).T
gaten=torch.sigmoid(upn).view(M,HC,HS)
refn=(gaten*x.float().view(M,HC,HS)).mean(1)*0.25
print('v6 vs no-quant ref cos',torch.nn.functional.cosine_similarity(o6.float().flatten(),refn.flatten(),0).item(),'first',o6[0,:6].float().tolist(),refn[0,:6].tolist())
for name,o in [('v6',o6)]:
 print(name,'cos_t6',torch.nn.functional.cosine_similarity(o.float().flatten(),ref6.flatten(),0).item(),'first',o[0,:6].float().tolist(),'ref6',ref6[0,:6].tolist())


# no

# inspect output rows vs reference rows
for r in range(2):
 print(r,'out',o6[r,:6].float().tolist(),'ref6',ref6[r,:6].tolist(),'cosrow',torch.nn.functional.cosine_similarity(o6[r].float(),ref6[r].flatten(),0).item())
