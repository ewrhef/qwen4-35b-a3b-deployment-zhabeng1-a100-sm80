import json, time, urllib.request, concurrent.futures as cf

B = "http://127.0.0.1:30000"


def post(path, d, t=1200):
    r = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as rq:
        return json.loads(rq.read().decode())


def one(prompt_ids, ntok):
    t0 = time.perf_counter()
    d = post("/generate", {"input_ids": prompt_ids, "sampling_params": {"max_new_tokens": ntok, "temperature": 0}})
    dt = time.perf_counter() - t0
    meta = d["meta_info"]
    ct = meta.get("completion_tokens") or meta.get("output_tokens") or 0
    return ct, dt, meta


ids = list(range(100, 100 + 512))
res = {}

# BS=1 decode throughput, 3 reps
for r in range(3):
    ct, dt, meta = one(ids, 64)
    tps = ct / dt if dt else 0
    res.setdefault("bs1", []).append(round(tps, 2))
    print("bs1 rep%d: %d tok / %.2fs = %.1f t/s" % (r, ct, dt, tps), flush=True)

# C16 concurrency
t0 = time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    outs = list(ex.map(lambda _: one(ids, 48), range(16)))
wall = time.perf_counter() - t0
tot = sum(o[0] for o in outs)
res["c16_tps"] = round(tot / wall, 2)
res["c16_wall"] = round(wall, 2)
print("C16: %d tok / %.2fs = %.1f t/s (per-stream %.1f)" % (tot, wall, tot / wall, tot / wall / 16), flush=True)

json.dump(res, open("/data/logs/perf_probe_det.json", "w"), indent=1)
print("saved /data/logs/perf_probe_det.json")
