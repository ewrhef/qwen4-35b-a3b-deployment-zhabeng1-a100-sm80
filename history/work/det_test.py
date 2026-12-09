import json,time,urllib.request,hashlib,concurrent.futures as cf
B="http://127.0.0.1:30000"
def ask(prompt,max_tokens=160,mt=False,seed=None):
    p={"model":"qwen4","messages":[{"role":"user","content":prompt}],
       "max_tokens":max_tokens,"temperature":0,
       "chat_template_kwargs":{"enable_thinking":mt}}
    if seed is not None: p["seed"]=seed
    r=urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(p).encode(),
                             headers={"Content-Type":"application/json"})
    d=json.load(urllib.request.urlopen(r,timeout=600))
    m=d["choices"][0]["message"]
    txt=(m.get("reasoning_content") or "")+"|"+(m.get("content") or "")
    return txt,d["usage"]["completion_tokens"]
P="把下面这句话翻译成英文，只输出译文：算力是新的电力。"
print("== 5 sequential runs, same prompt ==")
hs=set()
for i in range(5):
    t,n=ask(P,64)
    h=hashlib.sha256(t.encode()).hexdigest()[:12]
    hs.add(h); print(i,h,n,repr(t[:70]))
print("IDENTICAL:",len(hs)==1,"unique:",len(hs))
print("== batched vs solo (batch invariance) ==")
solo,_=ask(P,64); hsolo=hashlib.sha256(solo.encode()).hexdigest()[:12]
others=["用一句话解释什么是 MoE 模型。","写一个 Python 函数判断回文。","简述 A100 的显存带宽。"]
def job(i):
    if i==0: return ask(P,64)[0]
    return ask(others[i-1],64)[0]
with cf.ThreadPoolExecutor(4) as ex: res=list(ex.map(job,range(4)))
hb=hashlib.sha256(res[0].encode()).hexdigest()[:12]
print("solo",hsolo,"batched",hb,"MATCH:",hsolo==hb)
print("solo text:",repr(solo[:120]))
print("batch text:",repr(res[0][:120]))
