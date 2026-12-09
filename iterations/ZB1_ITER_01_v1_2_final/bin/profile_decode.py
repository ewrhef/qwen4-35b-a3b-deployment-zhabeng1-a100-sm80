#!/usr/bin/env python3
"""T25：decode 每步耗时拆解。前提：服务以 prof 档启动（设置了 SGLANG_TORCH_PROFILER_DIR）。
用法 profile_decode.py --conc 1 --label base"""
import argparse, glob, gzip, json, os, threading, time, collections, requests
ap = argparse.ArgumentParser(); ap.add_argument("--conc", type=int, default=1); ap.add_argument("--label", default="base"); ap.add_argument("--steps", type=int, default=30); a = ap.parse_args()
B = "http://127.0.0.1:30000"; D = os.environ.get("PROF_DIR", "/data/zb1/prof"); O = "/data/zb1/results/ITER_01/profile"; os.makedirs(O, exist_ok=True)
_AK = open("/data/zb1/admin.key").read().strip() if os.path.exists("/data/zb1/admin.key") else ""
_AH = {"Authorization": "Bearer " + _AK} if _AK else {}
mid = requests.get(B + "/v1/models").json()["data"][0]["id"]
stop = False
def load():
    while not stop:
        try:
            requests.post(B + "/v1/chat/completions", json={"model": mid, "messages": [{"role": "user", "content": "详细推导快速傅里叶变换的原理并给出 C++ 实现。"}], "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": True}}, timeout=900)
        except Exception:
            pass
ths = [threading.Thread(target=load, daemon=True) for _ in range(a.conc)]; [t.start() for t in ths]
time.sleep(25)
before = set(glob.glob(D + "/**/*", recursive=True))
r = requests.post(B + "/start_profile", json={"output_dir": D, "num_steps": a.steps, "activities": ["CPU", "GPU"]}, headers=_AH, timeout=600)
print("start_profile", r.status_code, r.text[:200])
time.sleep(60); stop = True
new = [p for p in set(glob.glob(D + "/**/*.json*", recursive=True)) - before]
if not new:
    raise SystemExit("no trace produced")
agg, cnt, total = collections.Counter(), collections.Counter(), 0.0
for p in new:
    op = gzip.open if p.endswith(".gz") else open
    tr = json.load(op(p, "rt"))
    for e in tr.get("traceEvents", []):
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            n = e.get("name", "?")[:120]; agg[n] += e.get("dur", 0); cnt[n] += 1; total += e.get("dur", 0)
top = [{"kernel": k, "total_us": round(v, 1), "calls": cnt[k], "per_step_us": round(v / a.steps, 1), "pct": round(v / total * 100, 2)} for k, v in agg.most_common(60)]
out = {"label": a.label, "conc": a.conc, "steps": a.steps, "gpu_time_per_step_ms": round(total / a.steps / 1000, 3), "traces": new, "top": top}
f = f"{O}/decode_c{a.conc}_{a.label}.json"; json.dump(out, open(f, "w"), indent=1)
print(f, out["gpu_time_per_step_ms"], "ms/step"); [print(t) for t in top[:15]]
