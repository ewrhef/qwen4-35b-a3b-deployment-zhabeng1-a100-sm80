exec(open('/opt/sglang_a100/debug_hc.py').read().split("for name,o")[0])
for n,t in [('wus',wus),('wds',wds),('wuq',wuq),('wdq',wdq),('x',x),('t6',t6),('o6',o6)]:
 print(n,hex(t.data_ptr()),t.shape,t.dtype)
