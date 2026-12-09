import json, urllib.request, random, string, sys
B="http://127.0.0.1:30000"
def post(p,d,t=900):
    r=urllib.request.Request(B+p,data=json.dumps(d).encode(),headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(r,timeout=t))
def build(n_tok):
    words=("signal vector tensor matrix kernel shard buffer latency throughput pipeline scheduler gradient "
           "entropy cluster memory network compute storage dispatch handler convex lattice orbital").split()
    n=int(n_tok*0.9)+5
    return " ".join(random.choice(words) for _ in range(n))
def gen(prompt, max_new=48):
    d={"text":prompt,"sampling_params":{"max_new_tokens":max_new,"temperature":0,"skip_special_tokens":False},
       "return_logprob":True,"logprob_start_len":-1}
    out=post("/generate",d)
    meta=out["meta_info"]
    ids=[x[1] for x in meta["output_token_logprobs"]]
    lps=[x[0] for x in meta["output_token_logprobs"]]
    ptok=meta.get("prompt_tokens")
    return ids,lps,ptok
for n_tok in (500,1990):
    p=build(n_tok)
    runs=[gen(p) for _ in range(6)]
    base=runs[0]
    print(f"\n### prompt_target={n_tok} prompt_tokens={base[2]} out_tokens={len(base[0])}")
    idsets={tuple(r[0]) for r in runs}
    print("identical token sequences:",len(idsets)==1,"unique:",len(idsets))
    for i,r in enumerate(runs[1:],1):
        maxd=0.0; first=None
        for s,(a,b) in enumerate(zip(base[1],r[1])):
            d=abs(a-b)
            if d>maxd: maxd=d
            if first is None and d>1e-6: first=(s,round(d,6))
        print(f" run{i}: max|dlogp|={maxd:.6f} first_step_gt_1e-6={first} ntok={len(r[0])}")
