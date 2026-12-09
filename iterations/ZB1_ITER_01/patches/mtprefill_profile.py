import os
#!/usr/bin/env python3
"""T23 剖析：多轮增量 prefill 到底慢在哪。服务需以 prof 档运行。
先发 20K 历史建立 radix 缓存，再 profiler 录制“追加约 700 token”的那一次增量 prefill，按 kernel 汇总 GPU 时间。
输出 profile/mtprefill_<label>.json（top kernel、总 GPU ms、TTFT、cached_tokens）。"""
import argparse, collections, glob, gzip, json, os, sys, time, uuid
import numpy as np, requests
ap = argparse.ArgumentParser(); ap.add_argument("--label", default="before"); a = ap.parse_args()
B = "http://127.0.0.1:30000"; D = os.environ.get("PROF_DIR", "/data/zb1/prof"); O = "/data/zb1/results/ITER_01/profile"; os.makedirs(O, exist_ok=True)
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained("/opt/models/qwen4-int8-loop2", trust_remote_code=True)
ids = np.load("/data/zb1/cache/corpus_ids.npy")
hist = tk.decode(ids[50000:70000].tolist()); add = tk.decode(ids[90000:90700].tolist())
mid = requests.get(B + "/v1/models").json()["data"][0]["id"]
sysm = {"role": "system", "content": uuid.uuid4().hex}
def ask(msgs):
    t = time.perf_counter()
    j = requests.post(B + "/v1/chat/completions", json={"model": mid, "messages": msgs, "max_tokens": 1, "chat_template_kwargs": {"enable_thinking": False}}, timeout=900).json()
    return time.perf_counter() - t, j.get("usage", {})
m1 = [sysm, {"role": "user", "content": hist + "\n\n读完了吗？"}]
t1, u1 = ask(m1)
m2 = m1 + [{"role": "assistant", "content": "读完了。"}, {"role": "user", "content": add + "\n\n把新加的这段和前文联系起来。"}]
before = set(glob.glob(D + "/**/*", recursive=True))
_AK = open("/data/zb1/admin.key").read().strip() if os.path.exists("/data/zb1/admin.key") else ""
_AH = {"Authorization": "Bearer " + _AK} if _AK else {}
r = requests.post(B + "/start_profile", json={"output_dir": D, "num_steps": 2, "activities": ["CPU", "GPU"]}, headers=_AH, timeout=600)
t2, u2 = ask(m2)
time.sleep(15)
new = [p for p in set(glob.glob(D + "/**/*.json*", recursive=True)) - before]
agg, cnt, tot = collections.Counter(), collections.Counter(), 0.0
for p in new:
    op = gzip.open if p.endswith(".gz") else open
    for e in json.load(op(p, "rt")).get("traceEvents", []):
        if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
            n = e.get("name", "?")[:120]; agg[n] += e.get("dur", 0); cnt[n] += 1; tot += e.get("dur", 0)
out = {"label": a.label, "start_profile_status": r.status_code, "ttft_hist_s": t1, "ttft_incr_s": t2,
       "prompt_tokens": u2.get("prompt_tokens"), "cached_tokens": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
       "gpu_ms_total": round(tot / 1000, 2), "traces": new,
       "top": [{"kernel": k, "ms": round(v / 1000, 3), "calls": cnt[k], "pct": round(v / tot * 100, 2) if tot else None} for k, v in agg.most_common(50)]}
json.dump(out, open(f"{O}/mtprefill_{a.label}.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("top", "traces")}, indent=1)); [print(x) for x in out["top"][:15]]
