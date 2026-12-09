exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
print('wus0-4',wus[:4].tolist())
print('wus idx',[wus[i].item() for i in [0,2048,4096,6144]])
print('t6 first',t6[0,:4].tolist())
