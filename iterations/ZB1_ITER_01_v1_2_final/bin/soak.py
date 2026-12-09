#!/usr/bin/env python3
"""T28：final 档 30 分钟浸泡：C16 混合负载（短问答 + 30K 上下文 + 多轮），每分钟记吞吐、错误、anon、oom_kill。"""
import json, os, random, threading, time, uuid, requests
import numpy as np
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUR = int(os.environ.get("SOAK_S", "1800")); B = "http://127.0.0.1:30000"; O = "/data/zb1/results/ITER_01/final"; os.makedirs(O, exist_ok=True)
P = json.load(open(os.path.join(PKG, "data", "prompts.json"), encoding="utf-8"))
txt = open(os.path.join(PKG, "data", "corpus.txt"), encoding="utf-8").read()
mid = requests.get(B + "/v1/models").json()["data"][0]["id"]
stats = {"req": 0, "err": 0, "tok": 0, "errs": []}; lock = threading.Lock(); t_end = time.time() + DUR
def w(i):
    rnd = random.Random(i)
    while time.time() < t_end:
        p = rnd.choice(P)
        if rnd.random() < 0.2:
            o = rnd.randrange(0, len(txt) - 100000); p = txt[o:o + 90000] + "\n\n" + p
        try:
            j = requests.post(B + "/v1/chat/completions", json={"model": mid, "messages": [{"role": "system", "content": uuid.uuid4().hex}, {"role": "user", "content": p}],
                              "max_tokens": 1024, "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": True}}, timeout=900)
            ok = j.status_code == 200; u = j.json().get("usage", {}) if ok else {}
        except Exception as e:
            ok, u = False, {}; j = e
        with lock:
            stats["req"] += 1; stats["tok"] += u.get("completion_tokens", 0) if ok else 0
            if not ok:
                stats["err"] += 1; stats["errs"].append(str(getattr(j, "text", j))[:200])
ths = [threading.Thread(target=w, args=(i,), daemon=True) for i in range(16)]; [t.start() for t in ths]
series = []; last = 0
def anon():
    for l in open("/sys/fs/cgroup/memory.stat"):
        if l.startswith("anon "): return int(l.split()[1]) / 2**30
def oom():
    for l in open("/sys/fs/cgroup/memory.events"):
        if l.startswith("oom_kill "): return int(l.split()[1])
oom0 = oom()
while time.time() < t_end:
    time.sleep(60)
    with lock: tok = stats["tok"]; series.append({"t": time.strftime("%T"), "tok_per_s": (tok - last) / 60, "req": stats["req"], "err": stats["err"], "anon_gib": round(anon(), 2)}); last = tok
    print(series[-1], flush=True)
[t.join(timeout=900) for t in ths]
out = {"duration_s": DUR, "requests": stats["req"], "soak_errors": stats["err"], "err_samples": stats["errs"][:10], "oom_kill": oom() - oom0,
       "anon_max_gib": max(s["anon_gib"] for s in series) if series else None, "tok_per_s_mean": float(np.mean([s["tok_per_s"] for s in series[1:]])) if len(series) > 1 else None, "series": series}
json.dump(out, open(O + "/soak.json", "w"), ensure_ascii=False, indent=1)
json.dump({"soak_errors": out["soak_errors"], "oom_kill": out["oom_kill"]}, open(O + "/soak_metrics.json", "w"))
print(json.dumps({k: v for k, v in out.items() if k != "series"}, ensure_ascii=False, indent=1))
