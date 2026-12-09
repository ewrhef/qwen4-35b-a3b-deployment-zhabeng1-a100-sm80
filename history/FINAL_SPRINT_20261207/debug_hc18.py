exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
for v in [0.022978,0.020048,0.551734]:
 idx=(wus-v).abs().argmin().item(); print(v,'nearest',idx,wus[idx].item())
