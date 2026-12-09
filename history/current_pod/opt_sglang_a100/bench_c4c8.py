import json, urllib.request, time, random, sys

B = "http://127.0.0.1:30000"


def post(path, d, t=600):
    r = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=t).read().decode())


def bench(bs, ntok=256):
    ids = [random.Random(7 + i).sample(range(20, 200000), 64) for i in range(bs)]
    try:
        post("/flush_cache", {}, 60)
    except Exception:
        pass
    reqs = [{"input_ids": v, "sampling_params": {"max_new_tokens": ntok, "temperature": 0, "ignore_eos": True}} for v in ids]
    import concurrent.futures
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        outs = list(ex.map(lambda r: post("/generate", r), reqs))
    dt = time.perf_counter() - t0
    toks = sum(o["meta_info"]["completion_tokens"] for o in outs)
    ttft = max(o["meta_info"].get("e2e_latency", 0) for o in outs)  # not exact
    return toks, dt


for bs in (4, 8):
    toks, dt = bench(bs)
    print("C%d: %d decode tok / %.2fs = %.1f t/s per-stream %.1f" % (bs, toks, dt, toks / dt, toks / dt / bs), flush=True)
