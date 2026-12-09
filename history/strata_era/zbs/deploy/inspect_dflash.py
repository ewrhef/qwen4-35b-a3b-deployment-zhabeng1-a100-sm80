import json, torch
from safetensors import safe_open
p='/opt/models/coder390/BF16/DFlash2-FP8/model.safetensors'
with safe_open(p, framework='pt', device='cpu') as f:
    keys=list(f.keys())
    print('n_keys', len(keys))
    for k in keys[:12]:
        t=f.get_slice(k)
        print(k, t.get_shape(), t.get_dtype())
    print('...')
    for k in keys:
        if 'scale' in k:
            t=f.get_slice(k); print('SCALE', k, t.get_shape(), t.get_dtype())
