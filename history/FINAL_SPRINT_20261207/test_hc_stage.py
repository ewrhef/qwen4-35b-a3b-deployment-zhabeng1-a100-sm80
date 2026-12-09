import torch, json, sys
from safetensors import safe_open
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
idx=json.load(open('/opt/models/qwen4-int8-loop2/model.safetensors.index.json'))
prefix='model.language_model.layers.0.attn_hyper_connection.'
def get(k):
 f=idx['weight_map'][prefix+k]; 
 with safe_open('/opt/models/qwen4-int8-loop2/'+f,framework='pt',device='cuda') as sf: return sf.get_tensor(prefix+k).cuda()
wd=get('input_mix_weight_down.weight'); wu=get('input_mix_weight_up.weight')
def q(w):
 a=w.abs().amax(1,keepdim=True).float(); s=(a/127).clamp(min=1e-8); return torch.round(w.float()/s).clamp(-127,127).to(torch.int8),s
def qg(w,g=64):
 a=w.shape[0]; K=w.shape[1]; wg=w.float().view(a,K//g,g); s=(wg.abs().amax(2,keepdim=True)/127).clamp(min=1e-8); q=torch.round(wg/s).clamp(-127,127).to(torch.int8).reshape(a,K); return q,s.reshape(a,K//g)
wdq,wds=qg(wd); wuq,wus=q(wu)
def cos(a,b): return torch.nn.functional.cosine_similarity(a.flatten().float(),b.flatten().float(),0).item()
for scale in [0.1,0.5,1.0]:
 torch.manual_seed(0); x=(torch.randn(4,8192,device='cuda')*scale).bfloat16()
 # ref stages
 t2r=torch.nn.functional.silu(torch.nn.functional.linear(x.float(),wd.float())/4)
 gr=torch.sigmoid(torch.nn.functional.linear(t2r,wu.float())).unflatten(-1,(4,2048)); ref=(gr*x.float().unflatten(-1,(4,2048))).mean(-2)
 # quant down, exact up
 t2q=torch.nn.functional.silu((x.float()@((wdq.float().view(256,8192//64,64)*wds[...,None]).reshape(256,8192)).T)/4)
 gq=torch.sigmoid((t2q@wu.float().T)).unflatten(-1,(4,2048)); oq=(gq*x.float().unflatten(-1,(4,2048))).mean(-2)
 # exact down, quant up
 gr2=torch.sigmoid(((t2r@wuq.float().T)*wus.T).unflatten(-1,(4,2048))); oq2=(gr2*x.float().unflatten(-1,(4,2048))).mean(-2)
 # both
 gqq=torch.sigmoid(((t2q@wuq.float().T)*wus.T).unflatten(-1,(4,2048))); oqq=(gqq*x.float().unflatten(-1,(4,2048))).mean(-2)
 print('scale',scale,'t2 cos',round(cos(t2r,t2q),7),'up_only',round(cos(ref,oq),7),'up_from_ref',round(cos(ref,oq2),7),'both',round(cos(ref,oqq),7),'max',round((ref-oqq).abs().max().item(),4))
 print('  t2 cos',round(cos(t2r,t2q),7),'gate cos',round(cos(gr,gqq),7),'t2max',t2r.abs().max().item())
