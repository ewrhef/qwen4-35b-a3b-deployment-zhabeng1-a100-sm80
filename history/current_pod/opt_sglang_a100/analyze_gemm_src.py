import gzip, json, glob, os, collections
f=sorted(glob.glob("/data/logs/prof/*.trace.json.gz"), key=os.path.getmtime)[-1]
ev=json.loads(gzip.open(f,"rb").read()).get("traceEvents",[])
# pick one s16816gemm 64x64 kernel
sample=None
for e in ev:
    if e.get("cat")=="kernel" and "s16816gemm_bf16_64x64" in e.get("name",""):
        sample=e; break
print("kernel:", sample["name"], "corr:", sample.get("args",{}).get("correlation"))
corr=sample["args"]["correlation"]
# collect events with same correlation (parents)
parents=[e for e in ev if e.get("args",{}).get("correlation")==corr]
for p in parents[:20]:
    print(p.get("cat"), "|", p.get("name","")[:160], "| dur", p.get("dur"))
# also collect cpu_op names overall containing 'index' or 'linear'
c=collections.Counter(e.get("name","") for e in ev if e.get("cat") in ("cpu_op","user_annotation") and ("index_qk" in e.get("name","") or "python_function" in e.get("cat","")))
print("--- cpu_op sample names containing index/linear ---")
cc=collections.Counter()
for e in ev:
    if e.get("cat")=="cpu_op" and ("linear" in e.get("name","") or "index" in e.get("name","")):
        cc[e["name"][:140]]+=1
for n,k in cc.most_common(10): print(k, n)
