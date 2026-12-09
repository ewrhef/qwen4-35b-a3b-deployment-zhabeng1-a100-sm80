exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
# identity-ish up weights, same t2 from a normal down
for kind in ['ones','zeros']:
 if kind=='ones':
  wu2=torch.ones(HC*HS,256,dtype=torch.int8,device='cuda').contiguous(); ws2=torch.ones(HC*HS,device='cuda',dtype=torch.float32)
 else:
  wu2=torch.zeros(HC*HS,256,dtype=torch.int8,device='cuda').contiguous(); ws2=torch.zeros(HC*HS,device='cuda',dtype=torch.float32)
 o=torch.empty(M,HS,device='cuda',dtype=torch.bfloat16); tt=torch.empty(8,256,device='cuda',dtype=torch.float32)
 rc=V6.hc_mix_int8_forward(cp(x),cp(wdq),cp(wds),cp(wu2),cp(ws2),cp(o),cp(tt),M,HC,HS,256,K,ctypes.c_void_p(S)); torch.cuda.synchronize()
 ref=(x.float().view(M,HC,HS)*(0.5 if kind=='zeros' else 1.0)).mean(1)
 print(kind,'rc',rc,'cos',torch.nn.functional.cosine_similarity(o.float().flatten(),ref.flatten(),0).item(),'first',o[0,:4].tolist(),'ref',ref[0,:4].tolist())
 # derive t2 expected sum
 print('tt0 sum',tt[0].sum().item(),'expect', (x.float()@wd.float().T/4).silu().sum().item())
