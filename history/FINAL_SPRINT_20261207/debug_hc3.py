exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
import itertools
def cos(a,b): return torch.nn.functional.cosine_similarity(a.float().flatten(),b.float().flatten(),0).item()
for label,tin in [('row',t6[:M]),('transpose',t6[:M].T),('row0',t6[0:1].repeat(M,1))]:
 up=tin@(wuq.float()*wus.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS)
 ref=(gate*x.float().view(M,HC,HS)).mean(1)
 print(label,'cos',cos(o6,ref),'first',ref[0,:6].tolist())
# permute x branches relative to weight branches
for perm in itertools.permutations(range(4)):
 up=t6[:M]@(wuq.float()*wus.view(HC*HS,1)).T
 gate=torch.sigmoid(up).view(M,HC,HS)
 ref=(gate*x.float().view(M,HC,HS)[:,list(perm),:]).mean(1)
 c=cos(o6,ref)
 if c>0.85: print('perm',perm,c,ref[0,:4].tolist())
print('out first',o6[0,:4].tolist())
