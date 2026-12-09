import torch, json
from safetensors import safe_open
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_int8
idx=json.load(open('/opt/models/qwen4-int8-loop2/model.safetensors.index.json'))
prefix='model.language_model.layers.0.attn_hyper_connection.'
def get(k):
 f=idx['weight_map'][prefix+k]
 with safe_open('/opt/models/qwen4-int8-loop2/'+f,framework='pt',device='cuda') as sf: return sf.get_tensor(prefix+k).cuda()
wd=get('input_mix_weight_down.weight'); wu=get('input_mix_weight_up.weight')
def q(w):
 s=(w.abs().amax(1,keepdim=True)/127).clamp(min=1e-8); return torch.round(w.float()/s).clamp(-127,127).to(torch.int8).contiguous(),s.reshape(-1).float().contiguous()
def qg(w,g=64):
 r,K=w.shape; wg=w.float().view(r,K//g,g); s=(wg.abs().amax(2,keepdim=True)/127).clamp(min=1e-8); return torch.round(wg/s).clamp(-127,127).to(torch.int8).reshape(r,K).contiguous(),s.reshape(r,K//g).float().contiguous()
wdq,wds=qg(wd); wuq,wus=q(wu)
def cos(a,b): return torch.nn.functional.cosine_similarity(a.flatten().float(),b.flatten().float(),0).item()
for M in [16,24,32,33,40,48,56,64,96,128]:
 for scale in [0.5]:
  torch.manual_seed(0); x=(torch.randn(M,8192,device='cuda')*scale).bfloat16()
  ref=fused_hc_mix(x,wd,wu,4,2048)
  o=fused_hc_mix_int8(x,wdq,wds,wuq,wus,4,2048)
  print('M',M,'scale',scale,'cos',round(cos(ref,o),7),'max',round((ref.float()-o.float()).abs().max().item(),4),'refmax',round(ref.float().abs().max().item(),4),'first',o[0,:3].tolist(),ref[0,:3].tolist(),flush=True)
