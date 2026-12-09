#!/usr/bin/env python3
import argparse, json, random, string, threading, time, urllib.request, subprocess, statistics

def post(path, payload, timeout=1800, stream=False):
    data = json.dumps(payload).encode()
    req = urllib.request.Request("http://127.0.0.1:30000"+path, data=data,
                                 headers={"Content-Type":"application/json"})
    return urllib.request.urlopen(req, timeout=timeout)

def salt(n=24): return "".join(random.choice(string.ascii_letters+string.digits) for _ in range(n))

def make_prompt(tok_target):
    # ~3.2 chars/token English-ish + random word list
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
             "signal vector tensor matrix kernel shard buffer latency throughput pipeline scheduler "
             "gradient entropy cluster memory network compute storage dispatch handler latency").split()
    n = int(tok_target*3.2/6.2)+1
    return " ".join(random.choice(words) for _ in range(n)) + " salt:" + salt(32)

def chat_stream(prompt, max_tokens, effort=None, timeout=1800):
    payload = {"model":"qwen4","messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,
               "temperature":0,"stream":True,"stream_options":{"include_usage":True}}
    if effort: payload["reasoning_effort"]=effort
    t0=time.perf_counter(); first=None; last=None; usage=None; chunks=0
    with post("/v1/chat/completions", payload, timeout, True) as r:
        for line in r:
            line=line.decode("utf-8","ignore").strip()
            if not line.startswith("data:"): continue
            s=line[5:].strip()
            if s=="[DONE]": break
            try: o=json.loads(s)
            except Exception: continue
            if o.get("usage"): usage=o["usage"]
            ch=o.get("choices") or []
            if not ch: continue
            d=ch[0].get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                now=time.perf_counter()
                if first is None: first=now
                last=now; chunks+=1
    tok = (usage or {}).get("completion_tokens")
    ttft = (first-t0) if first else None
    gen = (last-first) if (first and last) else 0.0
    tps = (tok/gen) if (tok and gen>0) else None
    return {"ttft":ttft,"gen_s":gen,"tokens":tok,"decode_tps":tps,"chunks":chunks,
            "prompt_tokens":(usage or {}).get("prompt_tokens"),"total_s":time.perf_counter()-t0}

def gpu():
    try:
        o=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu,power.draw,clocks.sm","--format=csv,noheader,nounits"]).decode().strip()
        return o
    except Exception as e: return str(e)

def prefill_test(tok_target, reps=1):
    res=[]
    for _ in range(reps):
        p=make_prompt(tok_target)
        r=chat_stream(p, 1)
        pt=r["prompt_tokens"] or tok_target
        res.append({"target":tok_target,"prompt_tokens":pt,"ttft":r["ttft"],"tps":pt/r["ttft"] if r["ttft"] else None})
    return res

def decode_test(ctx_tokens, max_tokens, effort=None):
    p=make_prompt(ctx_tokens)
    r=chat_stream(p, max_tokens, effort)
    return {"ctx_target":ctx_tokens,"prompt_tokens":r["prompt_tokens"],"gen_tokens":r["tokens"],
            "ttft":r["ttft"],"decode_s":r["gen_s"],"decode_tps":r["decode_tps"]}

def conc_test(n, ctx_tokens, max_tokens):
    ps=[make_prompt(ctx_tokens) for _ in range(n)]
    out={}
    def one(i):
        out[i]=chat_stream(ps[i], max_tokens)
    th=[threading.Thread(target=one,args=(i,)) for i in range(n)]
    t0=time.perf_counter()
    for t in th: t.start()
    for t in th: t.join()
    wall=time.perf_counter()-t0
    ok=[o for o in out.values() if o.get("tokens")]
    agg=sum(o["tokens"] for o in ok)/wall if ok else None
    per=[round(o["decode_tps"],1) if o.get("decode_tps") else None for o in ok]
    return {"conc":n,"wall_s":wall,"agg_tps":agg,"per_stream":per,"prompt_tokens":[o["prompt_tokens"] for o in ok]}

ap=argparse.ArgumentParser()
ap.add_argument("--prefill",type=int,nargs="*")
ap.add_argument("--decode-ctx",type=int,default=8192)
ap.add_argument("--decode",type=int,default=400)
ap.add_argument("--effort",default=None)
ap.add_argument("--conc",type=int,nargs="*")
ap.add_argument("--conc-ctx",type=int,default=8192)
ap.add_argument("--conc-tokens",type=int,default=200)
ap.add_argument("--tag",default="run")
a=ap.parse_args()
rep={"tag":a.tag,"ts":time.time()}
if a.prefill:
    rep["prefill"]=[x for t in a.prefill for x in prefill_test(t)]
    for x in rep["prefill"]: print(f"PREFILL {x['target']}: prompt={x['prompt_tokens']} ttft={x['ttft']:.2f}s -> {x['tps']:.0f} tok/s",flush=True)
if a.decode:
    d=decode_test(a.decode_ctx,a.decode,a.effort); rep["decode"]=d
    print(f"DECODE ctx={d['prompt_tokens']} gen={d['gen_tokens']} ttft={d['ttft']:.2f}s tps={d['decode_tps']}",flush=True)
if a.conc:
    rep["conc"]=[]
    for n in a.conc:
        c=conc_test(n,a.conc_ctx,a.conc_tokens); rep["conc"].append(c)
        print(f"CONC n={n} wall={c['wall_s']:.2f}s agg={c['agg_tps']:.1f} tok/s per={c['per_stream']}",flush=True)
print("GPU:",gpu())
json.dump(rep,open(f"/data/logs/bench_{a.tag}.json","w"),indent=1)
