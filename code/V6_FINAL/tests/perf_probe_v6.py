import json, time, urllib.request, concurrent.futures as cf, sys
B="http://127.0.0.1:30000"
IDS=list(range(100,100+512))
def post(path,d,t=1800):
    r=urllib.request.Request(B+path,data=json.dumps(d).encode(),headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=t) as q: return json.loads(q.read().decode())
def one(ntok):
    t0=time.perf_counter()
    d=post("/generate",{"input_ids":IDS,"sampling_params":{"max_new_tokens":ntok,"temperature":0}})
    return time.perf_counter()-t0,d["meta_info"]
# warmup compile
for _ in range(2):
    dt,m=one(8); print("warm",round(dt,3),m.get("e2e_latency"),flush=True)
# meta keys
dt,m=one(1); print("keys",sorted(m.keys()),flush=True)
ttft_key=next((k for k in ("ttft","time_to_first_token","first_token_latency") if k in m),None)
res={"ttft_key":ttft_key,"meta_keys":sorted(m.keys())}
# bs1 512 decode
vals=[]
for r in range(2):
    dt,m=one(512); e2e=m.get("e2e_latency") or dt; ttft=(m.get(ttft_key) if ttft_key else None) or m.get("e2e_latency") or dt
    tps=511/max(e2e-ttft,1e-6); vals.append(round(tps,1)); print("bs1 rep%d wall=%.3f e2e=%.3f ttft=%.3f -> %.1f t/s"%(r,dt,e2e,ttft,tps),flush=True)
res["bs1_decode_tps"]=vals
# C16 256 each
t0=time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    outs=list(ex.map(lambda _:one(256),range(16)))
wall=time.perf_counter()-t0
pers=[(m.get("e2e_latency") or dt) for dt,m in outs]
c16=16*255/max(wall,1e-6); res["c16_tps_wall"]=round(c16,1); res["c16_wall"]=round(wall,2)
best=max(16*255/max(p,1e-6) for p in pers); res["c16_tps_stream"]=round(best,1)
print("C16 wall=%.2f %.1f t/s stream-best %.1f"%(wall,c16,best),flush=True)
res["c16_e2e_max"]=round(max(pers),3)
json.dump(res,open("/data/logs/perf_probe_v6.json","w"),indent=1)
print(json.dumps(res),flush=True)
