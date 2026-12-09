import json, time, urllib.request, concurrent.futures as cf

B = "http://127.0.0.1:30000"


def post(path, d, t=1200):
    r = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as rq:
        return json.loads(rq.read().decode())


IDS = list(range(100, 100 + 512))


def one(ntok):
    t0 = time.perf_counter()
    d = post("/generate", {"input_ids": IDS, "sampling_params": {"max_new_tokens": ntok, "temperature": 0}})
    dt = time.perf_counter() - t0
    m = d["meta_info"]
    return dt, m


res = {}
dt, m = one(1)
res["meta_keys"] = sorted(m.keys())
ttft = m.get("e2e_latency") or dt
print("prefill-only(1 tok): wall=%.3fs keys_ttft=%s" % (dt, [k for k in m.keys() if "ttf" in k.lower() or "latenc" in k.lower()]), flush=True)

def decode_rate(ntok, wall, ttft):
    return (ntok - 1) / max(wall - ttft, 1e-6)

# bs1
vals = []
for r in range(3):
    dt, m = one(160)
    e2e = m.get("e2e_latency") or dt
    tps = 159 / max(e2e - ttft, 1e-6)
    vals.append(round(tps, 1))
    print("bs1 rep%d: wall=%.3f e2e=%.3f ttft=%.3f -> decode %.1f t/s" % (r, dt, e2e, ttft, tps), flush=True)
res["bs1_decode_tps"] = vals

# C16
t0 = time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    outs = list(ex.map(lambda _: one(160), range(16)))
wall = time.perf_counter() - t0
tot = 16 * 159
c16 = tot / max(wall - ttft, 1e-6)
res["c16_decode_tps"] = round(c16, 1)
res["c16_wall"] = round(wall, 2)
print("C16: %d decode tok / (%.2fs - ttft %.2fs) = %.1f t/s per-stream %.1f" % (tot, wall, ttft, c16, c16 / 16), flush=True)

json.dump(res, open("/data/logs/perf_probe2.json", "w"), indent=1)
print("saved /data/logs/perf_probe2.json", json.dumps(res)[:400])
