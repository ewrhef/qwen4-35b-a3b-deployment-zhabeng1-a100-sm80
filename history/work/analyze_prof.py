import gzip, json, glob, os, sys, collections
files = sorted(glob.glob("/data/logs/prof_r4/*.trace.json.gz"), key=os.path.getmtime)
print("files", len(files))
f = files[-1]
ev = []
with gzip.open(f, "rt") as fh:
    for line in fh:
        line=line.strip().rstrip(",")
        if not line.startswith("{"): continue
        try: e=json.loads(line)
        except: continue
        ev.append(e)
print("events", len(ev), "file", os.path.basename(f))
agg=collections.defaultdict(lambda:[0,0.0])
for e in ev:
    if e.get("cat")!="kernel": continue
    n=e.get("name","")
    d=e.get("dur",0) or 0
    a=agg[n]; a[0]+=1; a[1]+=d
for n in ["k_hc_combine_branch","hc_combine_kernel","k_hc_down_v2","k_hc_down","k_hc_up_v2","k_hc_up","_hc_mix_persistent_kernel","hc_mix_forward"]:
    if n in agg: print("%-28s cnt=%d avg=%.2fus tot=%.1fms" % (n, agg[n][0], agg[n][1]/agg[n][0], agg[n][1]/1000))
print("--- top20 by total ---")
for n,(c,t) in sorted(agg.items(), key=lambda kv:-kv[1][1])[:20]:
    print("%-42s cnt=%d avg=%.2f tot=%.1fms" % (n[:42], c, t/c, t/1000))
