#!/usr/bin/env python3
"""同口径测速（v6 perf_mtp.py 原公式 + 修正口径 + 真实文本）。
v6 原公式：512 合成 token 输入，160 输出，decode = 159 / (e2e - ttft_probe)，C16 = 16 路。
额外：
  - corrected: 用每个请求自身 completion_tokens 与 first_token_latency
  - accept: completion_tokens / spec_verify_ct（MTP 时）
  - bs1_real: 真实中文/代码 prompt，256 token，ignore_eos（接受率更接近线上）
  - C4
用法： python perf_v6_same_ruler.py [--out x.json]
"""
import argparse, json, os, statistics, time, urllib.request, concurrent.futures as cf

B = "http://127.0.0.1:30000"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/opt/logs/perf_v6best_%s.json" % time.strftime("%Y%m%d_%H%M%S"))
args = ap.parse_args()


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
REAL = [
    "请详细解释 Transformer 中多头注意力的计算过程，给出公式推导，并用 Python 写一个不依赖框架的最小实现，最后分析时间复杂度。",
    "Write a well-documented Python module implementing an LRU cache with TTL support, thread safety, and unit tests using pytest.",
    "用通俗的语言介绍一下中国古代四大发明各自的历史背景、技术原理和对世界的影响，每项不少于三段。",
]


def gen(payload):
    t0 = time.perf_counter()
    d = post("/generate", payload)
    wall = time.perf_counter() - t0
    m = d.get("meta_info", {}) if isinstance(d, dict) else {}
    ct = m.get("completion_tokens")
    e2e = m.get("e2e_latency") or wall
    ftl = m.get("first_token_latency")
    vc = m.get("spec_verify_ct")
    acc = (ct / vc) if (ct and vc) else None
    corr = ((ct - 1) / max(e2e - ftl, 1e-6)) if (ct and ftl is not None and ct > 1) else None
    return {"wall": wall, "e2e": e2e, "ftl": ftl, "ct": ct, "verify_ct": vc, "accept": acc, "decode_corrected": corr}


def syn(n):
    return gen({"input_ids": IDS, "sampling_params": {"max_new_tokens": n, "temperature": 0}})


def med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(statistics.median(xs), 2) if xs else None


res = {"ts": time.strftime("%Y-%m-%d %H:%M:%S")}
p = syn(1)
ttft = p["e2e"]
res["probe_ttft"] = round(ttft, 4)
print("prefill-only(1 tok): e2e=%.3fs" % ttft, flush=True)

# BS1 v6 ruler
runs = []
for r in range(3):
    x = syn(160)
    x["decode_v6"] = 159 / max(x["e2e"] - ttft, 1e-6)
    runs.append(x)
    print("bs1 rep%d: e2e=%.3f -> v6 %.1f t/s | corrected %s | ct=%s accept=%s" % (
        r, x["e2e"], x["decode_v6"], x["decode_corrected"], x["ct"], x["accept"]), flush=True)
res["bs1"] = runs
res["bs1_v6_median"] = med([x["decode_v6"] for x in runs])
res["bs1_corrected_median"] = med([x["decode_corrected"] for x in runs])
res["bs1_accept_median"] = med([x["accept"] for x in runs])

# BS1 real text
real = []
for i, ptxt in enumerate(REAL):
    x = gen({"text": ptxt, "sampling_params": {"max_new_tokens": 256, "temperature": 0, "ignore_eos": True}})
    real.append(x)
    print("bs1_real %d: ct=%s corrected=%s accept=%s" % (i, x["ct"], x["decode_corrected"], x["accept"]), flush=True)
res["bs1_real"] = real
res["bs1_real_corrected_median"] = med([x["decode_corrected"] for x in real])
res["bs1_real_accept_median"] = med([x["accept"] for x in real])


def conc(n):
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=n) as ex:
        outs = list(ex.map(lambda _: syn(160), range(n)))
    wall = time.perf_counter() - t0
    v6 = n * 159 / max(wall - ttft, 1e-6)
    tot = sum((o["ct"] or 0) for o in outs)
    return {"wall": round(wall, 3), "v6_tps": round(v6, 1), "total_ct": tot,
            "wall_tps": round(tot / wall, 1) if wall else None,
            "accept_median": med([o["accept"] for o in outs])}


for n in (4, 16):
    c = conc(n)
    res["C%d" % n] = c
    print("C%d: v6 %.1f t/s | wall %s t/s | accept %s" % (n, c["v6_tps"], c["wall_tps"], c["accept_median"]), flush=True)

print("v6 历史同口径参照: bs1 246.7-274.0 | C16 1415.9-1455.7")
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
print("saved", args.out)
