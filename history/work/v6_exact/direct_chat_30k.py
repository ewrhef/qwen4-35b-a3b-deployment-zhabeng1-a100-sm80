import json, sys, time, urllib.request
base=sys.argv[1]; think=(sys.argv[2]=="on") if len(sys.argv)>2 else True
prompt=("The quick brown fox jumps over the lazy dog. " * 3000)[:120000]
body={"model":"qwen4-35b-a3b-ud-q4_k_xl-loop2","messages":[{"role":"user","content":prompt}],"max_tokens":4096,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"chat_template_kwargs":{"enable_thinking":think},"reasoning_effort":("high" if think else "none")}
req=urllib.request.Request(base+"/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
t0=time.perf_counter(); first=None; last=None; usage=None; text=[]; reasoning=0
try:
 with urllib.request.urlopen(req,timeout=300) as r:
  for raw in r:
   line=raw.decode(errors="replace").strip()
   if not line.startswith("data:"): continue
   d=line[5:].strip()
   if d=="[DONE]": break
   try: j=json.loads(d)
   except Exception: continue
   if j.get("usage"): usage=j["usage"]
   ch=(j.get("choices") or [{}])[0].get("delta",{})
   rc=ch.get("reasoning_content") or ""
   c=ch.get("content") or ""
   if rc: reasoning+=1
   if c or rc:
    now=time.perf_counter()
    if first is None: first=now
    last=now; text.append(c)
 t1=time.perf_counter(); n=(usage or {}).get("completion_tokens") or len(text)
 ttft=(first-t0) if first else None; dec=(t1-first) if first else None; tps=(n-1)/dec if dec and dec>0 else None
 print(json.dumps({"base":base,"think":think,"e2e":round(t1-t0,3),"ttft":round(ttft,3) if ttft else None,"n":n,"tps":round(tps,1) if tps else None,"reasoning_chunks":reasoning,"chars":len("".join(text)),"usage":usage},ensure_ascii=False))
except Exception as e: print(json.dumps({"base":base,"think":think,"error":repr(e)}))
