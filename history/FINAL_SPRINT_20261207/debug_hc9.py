exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def qa(z,g=64):
 M,K=z.shape; x=z.float().view(M,K//g,g); s=(x.abs().amax(-1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(x/s).clamp(-127,127); return (q*s).reshape(M,K)
def ref_from(tq):
 up=tq[:M]@(wuq.float()*wus.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS); return (gate*x.float().view(M,HC,HS)).mean(1)
for g in [64,32,16,8]:
 r=ref_from(qa(t6,g))
 print('g',g,'cos vs exact',torch.nn.functional.cosine_similarity(r.flatten(),ref_from(t).flatten(),0).item(),'cos vs kernel',torch.nn.functional.cosine_similarity(r.flatten(),o6.float().flatten(),0).item())
