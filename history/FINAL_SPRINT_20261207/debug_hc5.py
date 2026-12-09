exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
def qa(z):
 M,K=z.shape; g=z.float().view(M,K//64,64); s=(g.abs().amax(-1,keepdim=True)/127).clamp(min=1e-8)
 q=torch.round(g/s).clamp(-127,127); return (q*s).reshape(M,K),s.squeeze(-1)
xq,xs=qa(x); xd=(xq.float().view(M,K//64,64)*xs.view(M,K//64,1)).reshape(M,K)
W=wdq.float()*wds.view(256,1)
raw=xd@W.T
print('x',x[0,:4].tolist(),x.float().std().item(),'xd',xd[0,:4].tolist(),xd.std().item())
print('W',W[0,:4].tolist(),W.std().item(),'raw',raw[0,:4].tolist(),raw.std().item())
print('down', (raw/4)[0,:4].tolist(), 'silu',torch.nn.functional.silu(raw/4)[0,:4].tolist())
print('t6',t6[0,:4].tolist())
print('xq',xq[0,:4].tolist(),xs[0,:2].tolist())
print('wdq',wdq[0,:4].tolist(),wds[:2].tolist())
