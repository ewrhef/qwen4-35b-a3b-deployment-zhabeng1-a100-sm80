import torch, os, sys
sys.path.insert(0,'/opt/sglang-venv/lib/python3.11/site-packages')
from safetensors import safe_open
import json
idx=json.load(open('/opt/models/qwen4-int8-loop2/model.safetensors.index.json'))
key='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight'
keyu='model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight'
f=idx['weight_map'][key]; fu=idx['weight_map'][keyu]
with safe_open('/opt/models/qwen4-int8-loop2/'+f,framework='pt',device='cuda') as sf: wd=sf.get_tensor(key).cuda()
with safe_open('/opt/models/qwen4-int8-loop2/'+fu,framework='pt',device='cuda') as sf: wu=sf.get_tensor(keyu).cuda()
print('wd',wd.shape,wd.dtype,'wu',wu.shape,wu.dtype, 'amax',wd.abs().amax().item(),wu.abs().amax().item())
from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_int8
def q(w):
    amax=w.abs().amax(dim=1,keepdim=True).float(); sc=(amax/127).clamp(min=1e-8)
    wq=torch.round(w.float()/sc).clamp(-127,127).to(torch.int8).contiguous()
    return wq,sc.reshape(-1).contiguous()
for scale in [0.01,0.1,0.5,1.0]:
  torch.manual_seed(0)
  x=(torch.randn(4,8192,device='cuda')*scale).bfloat16()
  ref=fused_hc_mix(x,wd,wu,4,2048)
  wdq,wds=q(wd); wuq,wus=q(wu)
  o=fused_hc_mix_int8(x,wdq,wds,wuq,wus,4,2048)
  cos=torch.nn.functional.cosine_similarity(ref.flatten().float(),o.flatten().float(),dim=0).item()
  md=(ref.float()-o.float()).abs().max().item()
  rel=md/(ref.float().abs().max().item()+1e-9)
  print('scale',scale,'cos',round(cos,7),'maxdiff',round(md,4),'relmax',round(rel,5),'refmax',round(ref.float().abs().max().item(),3))
  # per-stage cos
