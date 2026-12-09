import gzip, json, glob, collections
f=sorted(glob.glob("/data/logs/prof/*.trace.json.gz"))[-1]
ev=json.loads(gzip.open(f,"rb").read()).get("traceEvents",[])
samples=[e for e in ev if e.get("cat")=="kernel" and "s16816gemm_bf16_64x64" in e.get("name","")][:3]
for s in samples:
    ext=s.get("args",{}).get("External id"); corr=s.get("args",{}).get("correlation")
    print("KERNEL", s["name"][:70], "ext", ext, "corr", corr)
    rel=[e for e in ev if e.get("args",{}).get("External id")==ext and e.get("cat")!="kernel"]
    for r in rel[:8]:
        print("   ", r.get("cat"), "|", r.get("name","")[:120])
    # siblings kernels sharing ext or corr
    sib=[e for e in ev if e.get("cat")=="kernel" and e.get("args",{}).get("External id")==ext]
    print("   siblings:", [(x["name"][:40], x.get("dur")) for x in sib][:4])
