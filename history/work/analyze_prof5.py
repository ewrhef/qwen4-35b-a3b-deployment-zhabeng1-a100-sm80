import gzip, json, glob, os
f=sorted(glob.glob("/data/logs/prof/*.trace.json.gz"), key=os.path.getmtime)[-1]
ev=json.loads(gzip.open(f,"rb").read()).get("traceEvents",[])
seen={}
for e in ev:
    if e.get("cat")!="kernel": continue
    n=e["name"]
    key=n[:45]
    if key not in seen and ("s16816gemm" in n or "cutlass" in n or "enable_if" in n):
        seen[key]=e.get("args",{})
for k,v in list(seen.items())[:8]:
    print(k); print("   ", {kk:v[kk] for kk in list(v)[:12]})
