import torch, struct
torch.manual_seed(0)
LR,K=4,8192
wd=(torch.randn(LR,K,dtype=torch.bfloat16)*0.02)
wd_s=(wd.float().abs().amax(1)/448.0).clamp_min(1e-12)
wd_q=(wd.float()/wd_s[:,None]).clamp(-448,448).to(torch.float8_e4m3fn)
u=wd_q.view(torch.uint8)
def dec(x):
    s=(x&0x80)<<24; em=x&0x7f
    if em>=8:
        bits=s | ((em<<20)+0x3C000000)
    else:
        bits=s | struct.unpack('<I',struct.pack('<f',float(em)*0.001953125))[0]
    return struct.unpack('<f',struct.pack('<I',bits))[0]
man=torch.tensor([[dec(int(v)) for v in row] for row in u])
print('torch deq', (wd_q.float()*wd_s[:,None])[0,:5].tolist())
print('manual deq', (man*wd_s[:,None])[0,:5].tolist())
print('torch sum', (wd_q.float()*wd_s[:,None]).sum(1)[:4].tolist())
print('manual sum', (man*wd_s[:,None]).sum(1)[:4].tolist())
print('max byte',u.max().item(),'min byte',u.min().item())
