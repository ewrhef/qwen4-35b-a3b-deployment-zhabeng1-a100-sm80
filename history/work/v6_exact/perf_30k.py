import json, os, time, urllib.request
B="http://127.0.0.1:30000"
k=os.environ.get("SGLANG_ADMIN_API_KEY","").strip()
if not k and os.path.isfile("/data/.sglang_admin_key"): k=open("/data/.sglang_admin_key").read().strip()
H={"Content-Type":"application/json"}
if k: H["Authorization"]="Bearer "+k
IDS=list(range(1000,31000))
def post(d,t=1200):
    r=urllib.request.Request(B+"/generate",data=json.dumps(d).encode(),headers=H)
    with urllib.request.urlopen(r,timeout=t) as q: return json.loads(q.read().decode())
def one(n):
    t0=time.perf_counter(); d=post({"input_ids":IDS,"sampling_params":{"max_new_tokens":n,"temperature":0}}); return time.perf_counter()-t0,d["meta_info"]
dt,m=one(1); ttft=m.get("e2e_latency") or dt
print("30k prefill-only(1 tok): wall=%.3fs ttft=%.3fs" % (dt,ttft),flush=True)
vals=[]
for r in range(3):
    dt,m=one(160); e2e=m.get("e2e_latency") or dt; tps=159/max(e2e-ttft,1e-6); vals.append(round(tps,1))
    print("30k bs1 rep%d: e2e=%.3f ttft=%.3f -> decode %.1f t/s accept=%s" % (r,e2e,ttft,tps,m.get("spec_accept_length") or m.get("accept_length")),flush=True)
print(json.dumps({"context":30000,"out":160,"decode_tps":vals,"ttft":round(ttft,3)}),flush=True)
os.makedirs("/data/logs",exist_ok=True)
json.dump({"context":30000,"out":160,"decode_tps":vals,"ttft":round(ttft,3)},open("/data/logs/perf_30k_%s.json"%time.strftime("%Y%m%d_%H%M%S"),"w"),indent=1)
