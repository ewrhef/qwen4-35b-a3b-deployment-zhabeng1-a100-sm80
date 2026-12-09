import gzip, json, glob, collections
f=sorted(glob.glob("/data/logs/prof/*.trace.json.gz"))[-1]
ev=json.loads(gzip.open(f,"rb").read()).get("traceEvents",[])
cc=collections.Counter()
for e in ev:
    if e.get("cat")=="cpu_op": cc[e.get("name","")[:100]]+=1
print("--- top cpu_op ---")
for n,k in cc.most_common(25): print(k,n)
py=collections.Counter()
for e in ev:
    if e.get("cat")=="python_function": py[e.get("name","")[:100]]+=1
print("--- top python_function ---")
for n,k in py.most_common(12): print(k,n)
