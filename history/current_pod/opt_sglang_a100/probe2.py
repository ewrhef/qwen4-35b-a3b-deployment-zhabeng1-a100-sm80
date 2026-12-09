import json, sys, time, urllib.request, statistics

BASE = "http://127.0.0.1:30000"
SALT = sys.argv[1] if len(sys.argv) > 1 else "p7"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
NT = int(sys.argv[3]) if len(sys.argv) > 3 else 420
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
         "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
         "xray yankee zulu").split()

def body(salt, ntok=NT, out=48):
    words = []
    for i in range(ntok):
        words.append(WORDS[(i * 7 + len(salt)) % len(WORDS)] + str(i))
    text = f"[{salt}] " + " ".join(words) + "\n\nRepeat the first three words you were given, then stop."
    return json.dumps({"text": text,
                       "sampling_params": {"temperature": 0, "max_new_tokens": out},
                       "return_logprob": True, "logprob_start_len": -1}).encode()

def post(path, payload=b"{}"):
    req = urllib.request.Request(BASE + path, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read().decode()
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {"_raw": raw[:200]}

def one(salt, out=48):
    post("/flush_cache")
    r = post("/generate", body(salt, out=out))
    mi = r.get("meta_info", {})
    lp = mi.get("output_token_logprobs") or []
    toks = tuple(x[1] for x in lp)
    vals = tuple(round(float(x[0]), 6) for x in lp)
    return toks, vals

runs = []
for i in range(N):
    toks, vals = one(SALT)
    runs.append((toks, vals))
    print(f"run{i:02d} ntok={len(toks)} toks_hash={hash(toks)&0xffffffff:08x} lp1={vals[1] if len(vals)>1 else None}", flush=True)

tk0, v0 = runs[0]
uniq_tok = len({t for t, v in runs})
print(f"\nDISTINCT_TOKEN_SEQUENCES={uniq_tok}/{N}")
uniq_lp = len({v for t, v in runs})
print(f"DISTINCT_LOGPROB_VECTORS={uniq_lp}/{N}")
# per-step spread
L = min(len(v) for t, v in runs)
spread = []
for k in range(L):
    vs = [v[k] for t, v in runs if len(v) > k]
    spread.append(max(vs) - min(vs))
nz = [(k, round(spread[k], 6)) for k in range(L) if spread[k] > 1e-6]
print(f"STEPS_WITH_SPREAD_GT_1E-6={len(nz)}/{L}")
print("FIRST_10_STEP_SPREAD=", [round(spread[k], 6) for k in range(min(10, L))])
print("SPREAD_SUMMARY max=%.6f mean=%.6f" % (max(spread), statistics.mean(spread)))
