import json,gzip,sys,collections
def load(p):
    evs=json.load(gzip.open(p))["traceEvents"]
    c=collections.Counter(e["name"] for e in evs if e.get("cat")=="kernel")
    t=collections.Counter(); 
    for e in evs:
        if e.get("cat")=="kernel": t[e["name"]]+=e.get("dur",0)
    return c,t
a,ta=load(sys.argv[1]); b,tb=load(sys.argv[2])
na=set(a); nb=set(b)
print("kernels A=%d B=%d common=%d"%(len(na),len(nb),len(na&nb)))
print("\n== only in A ==")
for n in sorted(na-nb): print(" %6d  %9.1f us  %s"%(a[n],ta[n],n[:90]))
print("\n== only in B ==")
for n in sorted(nb-na): print(" %6d  %9.1f us  %s"%(b[n],tb[n],n[:90]))
print("\n== count differs >30%% (common) ==")
for n in sorted(na&nb):
    if a[n]!=b[n] and abs(a[n]-b[n])/max(a[n],b[n])>0.3:
        print(" A=%5d B=%5d  %s"%(a[n],b[n],n[:90]))
