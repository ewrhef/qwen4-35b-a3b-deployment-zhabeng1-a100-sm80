import json,time,urllib.request
B="http://127.0.0.1:30000"
ids=[100]*1_000_000
payload={"input_ids":ids,"sampling_params":{"max_new_tokens":1,"temperature":0}}
req=urllib.request.Request(B+"/generate",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
t0=time.time()
try:
    with urllib.request.urlopen(req,timeout=900) as r:
        d=json.loads(r.read().decode())
    print("OK",time.time()-t0,json.dumps(d.get("meta_info",{}))[:400])
except Exception as e:
    print("FAIL",time.time()-t0,type(e).__name__,str(e)[:1000])
    try: print(e.read().decode()[:1000])
    except Exception: pass
