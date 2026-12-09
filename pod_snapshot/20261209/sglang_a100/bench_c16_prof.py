import json,time,urllib.request,concurrent.futures as cf
B="http://127.0.0.1:30000"
IDS=list(range(100,164))
def post(d):
 r=urllib.request.Request(B+"/generate",data=json.dumps(d).encode(),headers={"Content-Type":"application/json"})
 with urllib.request.urlopen(r,timeout=1800) as q: return json.loads(q.read().decode())
def one(_):
 t=time.perf_counter(); d=post({"input_ids":IDS,"sampling_params":{"max_new_tokens":32,"temperature":0,"ignore_eos":True}}); return time.perf_counter()-t,d
with cf.ThreadPoolExecutor(max_workers=16) as ex:
 t0=time.perf_counter(); out=list(ex.map(one,range(16))); wall=time.perf_counter()-t0
toks=sum(d["meta_info"].get("completion_tokens",0) for _,d in out)
print("C16_PROF wall=%.2f toks=%d tps=%.1f accept=%s"%(wall,toks,toks/wall,[d["meta_info"].get("spec_accept_length") for _,d in out][:4]))
