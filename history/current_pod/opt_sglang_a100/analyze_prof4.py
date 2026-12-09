import gzip, json, glob, os, collections
f=sorted(glob.glob("/data/logs/prof/*.trace.json.gz"), key=os.path.getmtime)[-1]
ev=json.loads(gzip.open(f,"rb").read()).get("traceEvents",[])
print("file", os.path.basename(f), "events", len(ev))
agg=collections.defaultdict(lambda:[0,0.0])
args={}
for e in ev:
    if e.get("cat")!="kernel": continue
    n=e.get("name",""); d=e.get("dur",0) or 0
    a=agg[n]; a[0]+=1; a[1]+=d
    if n not in args: args[n]=e.get("args",{})
steps=32.0
print("--- top25 (cnt, per-step, avg us, total ms) ---")
for n,(c,t) in sorted(agg.items(), key=lambda kv:-kv[1][1])[:25]:
    print("%-44s c=%-6d /step=%-6.1f avg=%6.2f tot=%7.1fms" % (n[:44], c, c/steps, t/c, t/1000))
print("--- args samples ---")
for n in ["ampere_bf16_s16816gemm_bf16_64x64_ldg8_f2f_tn","void gemv2T_kernel_val<int, int, __nv_bfloat16, 128, 16, 4, 8, 4>(int, int, int, __nv_bfloat16 const*, int, __nv_bfloat16 const*, int, __nv_bfloat16*, __nv_bfloat16 const*, __nv_bfloat16 const*, int, int*, int)"]:
    for k,v in agg.items():
        if k.startswith(n.split("(")[0][:40]) and k==n:
            print(k[:50], args[k]); break
