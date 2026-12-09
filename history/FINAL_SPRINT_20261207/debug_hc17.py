exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
print('wds0-4',wds[:4].tolist(), 'wds idx', [wds[i].item() for i in [0,1,2,3]])
print('wus0-4',wus[:4].tolist(), 'wus idx', [wus[i].item() for i in [0,1,2,3]])
