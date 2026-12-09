import json, sys, time, urllib.request, os, random, string

B = "http://127.0.0.1:30000"
CACHE = "/tmp/prefill_ids"


def post(path, payload, timeout=3600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(B + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
    return json.loads(body), time.perf_counter() - t0


def tokenize(text):
    try:
        d, _ = post("/tokenize", {"text": text}, timeout=600)
        for k in ("tokens", "input_ids", "ids"):
            if k in d and isinstance(d[k], list) and d[k] and isinstance(d[k][0], int):
                return d[k]
        if isinstance(d.get("count"), int) is False:
            pass
    except Exception as e:
        print("server tokenize failed:", e, flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/opt/models/qwen4-int8-loop2", trust_remote_code=True)
    return tok.encode(text)


def build_ids(n):
    os.makedirs(CACHE, exist_ok=True)
    fp = os.path.join(CACHE, "ids_%d.json" % n)
    if os.path.exists(fp):
        return json.load(open(fp))
    random.seed(1234 + n)
    words = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
             "signal vector tensor matrix kernel shard buffer latency throughput pipeline scheduler").split()
    text = " ".join(random.choice(words) for _ in range(n * 2 + 50))
    ids = tokenize(text)
    if len(ids) < n:
        pad = ids[-1] if ids else 100
        ids = ids + [pad] * (n - len(ids))
    ids = ids[:n]
    json.dump(ids, open(fp, "w"))
    return ids


def run(n):
    ids = build_ids(n)
    t0 = time.perf_counter()
    d, wall = post("/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0}}, timeout=3600)
    meta = d.get("meta_info", {})
    e2e = meta.get("e2e_latency")
    ttft = e2e if isinstance(e2e, (int, float)) else wall
    return {"target": n, "tokens": len(ids), "ttft": ttft, "tps": len(ids) / ttft if ttft else None,
            "usage": d.get("usage", {}), "meta_keys": {k: meta.get(k) for k in ("prompt_tokens", "completion_tokens")}}


def main():
    ns = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [1024, 4096, 8192]
    out = []
    for n in ns:
        try:
            r = run(n)
            print("PREFILL_EXACT %d: tokens=%d ttft=%.2fs -> %.0f tok/s" % (n, r["tokens"], r["ttft"], r["tps"] or 0), flush=True)
            out.append(r)
        except Exception as e:
            print("PREFILL_EXACT %d FAILED: %s" % (n, str(e)[:200]), flush=True)
            out.append({"target": n, "error": str(e)[:200]})
    OUTP = os.environ.get("PREFILL_OUT", "/data/logs/bench_prefill_exact.json")
    json.dump(out, open(OUTP, "w"), indent=1)
    print("saved", OUTP)


main()
