import json, sys, time, urllib.request

BASE = "http://127.0.0.1:30000"
SALT = sys.argv[1] if len(sys.argv) > 1 else "p7"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
         "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
         "xray yankee zulu").split()

def body(salt, ntok=420, out=48):
    words = []
    for i in range(ntok):
        words.append(WORDS[(i * 7 + len(salt)) % len(WORDS)] + str(i))
    text = f"[{salt}] " + " ".join(words) + "\n\nRepeat the first three words you were given, then stop."
    return json.dumps({"text": text,
                       "sampling_params": {"temperature": 0, "max_new_tokens": out},
                       "return_logprob": True, "logprob_start_len": -1}).encode()

def post(path, payload=b"{}"):
    req = urllib.request.Request(BASE + path, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode()
    try:
        return json.loads(raw)
    except Exception:
        return {"_raw": raw[:200]}

def one(salt, out=48):
    post("/flush_cache")
    t0 = time.time()
    r = post("/generate", body(salt, out=out))
    dt = time.time() - t0
    mi = r.get("meta_info", {})
    lp = mi.get("output_token_logprobs") or []
    toks = [x[1] for x in lp]
    vals = [round(float(x[0]), 6) for x in lp]
    return toks, vals, dt, mi

runs = []
for i in range(N):
    toks, vals, dt, mi = one(SALT)
    runs.append((toks, vals))
    print(f"run{i:02d} wall={dt:5.2f}s ntok={len(toks)} sha={hash(tuple(toks))&0xffffffff:08x} step1_lp={vals[1] if len(vals)>1 else None}", flush=True)

base_t, base_v = runs[0]
uniq = {tuple(t) for t, v in runs}
print(f"\nDISTINCT_OUTPUTS={len(uniq)}/{N}")
diverge = []
for i, (t, v) in enumerate(runs):
    d = next((k for k in range(min(len(t), len(base_t))) if t[k] != base_t[k]), None)
    if d is not None:
        diverge.append((i, d, base_v[d] if d < len(base_v) else None, v[d] if d < len(v) else None))
print("TOKEN_DIVERGENCE:", diverge if diverge else "NONE")
if len(base_v) > 1:
    s1 = [v[1] for t, v in runs if len(v) > 1]
    print(f"STEP1_LOGPROB spread={max(s1)-min(s1):.6f} values={sorted(set(s1))}")
