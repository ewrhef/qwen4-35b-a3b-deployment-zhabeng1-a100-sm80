import gzip, json, glob, os, collections
files = sorted(glob.glob("/data/logs/prof/*.trace.json.gz"), key=os.path.getmtime)
print("files", len(files), os.path.basename(files[-1]))
ev=[]
with gzip.open(files[-1],"rt") as fh:
    for line in fh:
        line=line.strip().rstrip(",")
        if not line.startswith("{"): continue
        try: ev.append(json.loads(line))
        except: pass
print("events", len(ev))
agg=collections.defaultdict(lambda:[0,0.0])
for e in ev:
    if e.get("cat")!="kernel": continue
    n=e.get("name",""); d=e.get("dur",0) or 0
    a=agg[n]; a[0]+=1; a[1]+=d
for n in ["k_hc_combine_branch","hc_combine_kernel","k_hc_down_v2","k_hc_down","k_hc_up_v2","k_hc_up","_hc_mix_persistent_kernel"]:
    if n in agg: print("%-26s cnt=%d avg=%.2fus tot=%.1fms" % (n, agg[n][0], agg[n][1]/agg[n][0], agg[n][1]/1000))
print("--- top15 total ---")
for n,(c,t) in sorted(agg.items(), key=lambda kv:-kv[1][1])[:15]:
    print("%-40s cnt=%d avg=%.2f tot=%.1fms" % (n[:40], c, t/c, t/1000))
