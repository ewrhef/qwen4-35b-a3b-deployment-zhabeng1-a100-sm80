import json, os, shutil, torch
from safetensors.torch import load_file, save_file

src = '/opt/models/coder390/BF16/DFlash2-FP8'
dst = '/opt/models/coder390/dflash2/DFlash2-BF16'
os.makedirs(dst, exist_ok=True)

t = load_file(os.path.join(src, 'model.safetensors'), device='cpu')
out = {}
fp8n = bfn = 0
for k, v in t.items():
    if k.endswith('.weight_scale_inv'):
        continue
    sk = k[:-len('weight')] + 'weight_scale_inv'
    if v.dtype == torch.float8_e4m3fn and k.endswith('.weight') and sk in t:
        scale = t[sk].to(torch.bfloat16)
        w = v.to(torch.bfloat16)
        scale = scale.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
        scale = scale[:w.shape[0], :w.shape[1]]
        out[k] = (w.float() * scale.float()).to(torch.bfloat16).contiguous()
        fp8n += 1
    else:
        out[k] = v.contiguous()
        bfn += 1

save_file(out, os.path.join(dst, 'model.safetensors'), metadata={'format': 'pt'})

cfg = json.load(open(os.path.join(src, 'config.json')))
cfg.pop('quantization_config', None)
cfg['dtype'] = 'bfloat16'
cfg['torch_dtype'] = 'bfloat16'
json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=2, ensure_ascii=False)
for name in ('manifest.json', 'SHA256SUMS'):
    p = os.path.join(src, name)
    if os.path.exists(p):
        shutil.copy2(p, os.path.join(dst, name + '.source'))
print('keys', len(out), 'dequantized', fp8n, 'copied', bfn)
print('bytes', os.path.getsize(os.path.join(dst, 'model.safetensors')))
