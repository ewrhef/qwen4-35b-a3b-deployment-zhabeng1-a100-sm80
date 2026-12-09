#!/usr/bin/env python3
"""512K 配置 + DFlash2 draft 转 BF16（A100 必需）"""
import json, os, sys, shutil
sys.path.insert(0, os.path.dirname(__file__))
def _load_env(path):
    env = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        v = v.strip()
        if '#' in v:                    # 去掉行尾注释
            v = v.split('#', 1)[0].strip()
        v = v.strip().strip('"').strip("'")
        if v.startswith('${'):          # bash 默认值语法，Python 里当空串
            v = ''
        env[k.strip()] = v
    return env

globals().update(_load_env(os.path.join(os.path.dirname(__file__), 'deploy.env')))

src = f"{MODEL_ROOT}/{TIER}"
dst = f"{MODEL_ROOT}/{TIER}-512k"

# --- 1. YaRN factor 2.0 -> 512K ---
os.makedirs(dst, exist_ok=True)
for name in os.listdir(src):
    if name == 'config.json' or name.endswith('.part'):
        continue
    d = os.path.join(dst, name)
    if not os.path.exists(d):
        os.symlink(os.path.join(src, name), d)

cfg = json.load(open(os.path.join(src, 'config.json')))
tc = cfg.get('text_config', cfg)
rope = tc.get('rope_parameters') or {}
rope.update({'rope_type': 'yarn', 'factor': 2.0, 'original_max_position_embeddings': 262144})
tc['rope_parameters'] = rope
tc['max_position_embeddings'] = 524288
cfg['text_config'] = tc
cfg['max_position_embeddings'] = 524288
json.dump(cfg, open(os.path.join(dst, 'config.json'), 'w'), indent=2, ensure_ascii=False)
print('512k config ->', dst)

# --- 2. draft FP8 -> BF16（A100 无 FP8 张量核） ---
if os.environ.get('DRAFT_REQUIRES_BF16', '1') == '1':
    import torch
    from safetensors.torch import load_file, save_file
    s = f"{MODEL_ROOT}/{DRAFT_SRC}"
    d = f"{MODEL_ROOT}/dflash2/DFlash2-BF16"
    os.makedirs(d, exist_ok=True)
    t = load_file(os.path.join(s, 'model.safetensors'), device='cpu')
    out, n8 = {}, 0
    for k, v in t.items():
        if k.endswith('.weight_scale_inv'):
            continue
        sk = k[:-len('weight')] + 'weight_scale_inv'
        if v.dtype == torch.float8_e4m3fn and k.endswith('.weight') and sk in t:
            sc = t[sk].to(torch.bfloat16)
            w = v.to(torch.bfloat16)
            sc = sc.repeat_interleave(128, 0).repeat_interleave(128, 1)[:w.shape[0], :w.shape[1]]
            out[k] = (w.float() * sc.float()).to(torch.bfloat16).contiguous()
            n8 += 1
        else:
            out[k] = v.contiguous()
    save_file(out, os.path.join(d, 'model.safetensors'), metadata={'format': 'pt'})
    c = json.load(open(os.path.join(s, 'config.json')))
    c.pop('quantization_config', None)
    c['dtype'] = c['torch_dtype'] = 'bfloat16'
    json.dump(c, open(os.path.join(d, 'config.json'), 'w'), indent=2, ensure_ascii=False)
    print('draft bf16 ->', d, '| dequantized', n8, '| bytes', os.path.getsize(os.path.join(d, 'model.safetensors')))
