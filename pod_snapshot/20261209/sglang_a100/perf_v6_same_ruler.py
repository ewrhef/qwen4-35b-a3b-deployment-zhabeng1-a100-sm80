#!/usr/bin/env python3
"""v6 原版测速脚本 perf_mtp.py 的同口径版本（仅补 admin 鉴权头、结果落 /opt/logs）。
口径与 v6 完全一致：512 token 输入，160 token 输出，decode = 159 / (e2e - ttft)，C16 = 16 路并发。
用法： /opt/sglang-venv/bin/python /opt/sglang_a100/perf_v6_same_ruler.py
"""
import json, os, time, urllib.request, concurrent.futures as cf

B = "http://127.0.0.1:30000"


def _key():
    k = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if not k and os.path.isfile("/data/.sglang_admin_key"):
        k = open("/data/.sglang_admin_key").read().strip()
    return k


H = {"Content-Type": "application/json"}
if _key():
    H["Authorization"] = "Bearer " + _key()


def post(path, d, t=1200):
    r = urllib.request.Request(B + path, data=json.dumps(d).encode(), headers=H)
    with urllib.request.urlopen(r, timeout=t) as rq:
        return json.loads(rq.read().decode())


IDS = list(range(100, 100 + 512))


def one(ntok):
    t0 = time.perf_counter()
    d = post("/generate", {"input_ids": IDS, "sampling_params": {"max_new_tokens": ntok, "temperature": 0}})
    return time.perf_counter() - t0, d["meta_info"]


res = {}
dt, m = one(1)
ttft = m.get("e2e_latency") or dt
print("prefill-only(1 tok): wall=%.3fs" % dt, flush=True)

vals, accs = [], []
for r in range(3):
    dt, m = one(160)
    e2e = m.get("e2e_latency") or dt
    tps = 159 / max(e2e - ttft, 1e-6)
    vals.append(round(tps, 1))
    acc = m.get("spec_accept_length") or m.get("accept_length")
    accs.append(acc)
    print("bs1 rep%d: e2e=%.3f ttft=%.3f -> decode %.1f t/s accept=%s" % (r, e2e, ttft, tps, acc), flush=True)
res["bs1_decode_tps"] = vals
res["bs1_accept"] = accs

t0 = time.perf_counter()
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    outs = list(ex.map(lambda _: one(160), range(16)))
wall = time.perf_counter() - t0
c16 = 16 * 159 / max(wall - ttft, 1e-6)
res["c16_decode_tps"] = round(c16, 1)
res["c16_wall"] = round(wall, 2)
print("C16: %d tok / (%.2fs - ttft %.2fs) = %.1f t/s  per-stream %.1f" % (16 * 159, wall, ttft, c16, c16 / 16), flush=True)
print("v6 历史同口径参照: bs1 246.7-274.0 t/s | C16 1415.9-1455.7 t/s")

os.makedirs("/opt/logs", exist_ok=True)
out = "/opt/logs/perf_v6best_%s.json" % time.strftime("%Y%m%d_%H%M%S")
json.dump(res, open(out, "w"), indent=1)
print("saved", out)
