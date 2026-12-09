import json, sys, urllib.request, random, time

B = "http://127.0.0.1:30000"


def post(path, d, t=3600, soft=False):
    try:
        r = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
        body = urllib.request.urlopen(r, timeout=t).read().decode()
        return json.loads(body) if body.strip() else {}
    except Exception as e:
        if soft:
            return {"_error": str(e)[:80]}
        raise


def build_ids(n, seed):
    rnd = random.Random(seed)
    return rnd.sample(range(20, 200000), n)


targets = [455, 1797, 4056, 8500]
out = {}
for n in targets:
    ids = build_ids(n, 1000 + n)
    post("/flush_cache", {}, soft=True)
    d = {"input_ids": ids, "sampling_params": {"max_new_tokens": 48, "temperature": 0, "skip_special_tokens": False},
         "return_logprob": True, "logprob_start_len": -1}
    t0 = time.perf_counter()
    meta = post("/generate", d)["meta_info"]
    dt = time.perf_counter() - t0
    rows = meta["output_token_logprobs"]
    out["n%d" % n] = {"prompt_tokens": meta.get("prompt_tokens"), "ids": [x[1] for x in rows],
                      "lps": [x[0] for x in rows], "wall": dt}
    print("  n=%d ptok=%s ids0=%s wall=%.2fs" % (n, meta.get("prompt_tokens"), out["n%d" % n]["ids"][:3], dt), flush=True)

json.dump(out, open(sys.argv[1], "w"))
print("written", sys.argv[1], {k: v["prompt_tokens"] for k, v in out.items()})
