#!/usr/bin/env python3
"""写任务结果。用法：
  zb1_result.py start T05                         # 记录开始时间
  zb1_result.py end T05 DONE [--metric k=v ...] [--metrics-json f.json] [--note "..."]
  zb1_result.py end T10 FAILED --attempts 2 --error-file /path/log --evidence /path/log
  zb1_result.py end T17 BLOCKED --blocked-by T09
runs 类任务的指标会自动从 runs/<档>/summary.json 汇总，不用手填。
"""
import argparse, json, os, time

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = {t["id"]: t for t in json.load(open(os.path.join(PKG, "tasks.json"), encoding="utf-8"))["tasks"]}
R = "/data/zb1/results/ITER_01"
os.makedirs(R, exist_ok=True)
now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z")

ap = argparse.ArgumentParser()
ap.add_argument("action", choices=["start", "end"])
ap.add_argument("tid")
ap.add_argument("status", nargs="?")
ap.add_argument("--metric", action="append", default=[])
ap.add_argument("--metrics-json", action="append", default=[])
ap.add_argument("--note", default="")
ap.add_argument("--attempts", type=int, default=1)
ap.add_argument("--error-file")
ap.add_argument("--evidence", action="append", default=[])
ap.add_argument("--blocked-by")
a = ap.parse_args()
assert a.tid in T, f"未知任务 {a.tid}"
p = os.path.join(R, f"{a.tid}.json")
j = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"task": a.tid, "title": T[a.tid]["title"]}

if a.action == "start":
    j["started"] = now()
    j.pop("status", None)
else:
    assert a.status in ("DONE", "FAILED", "BLOCKED")
    j.setdefault("started", now())
    j["ended"] = now()
    j["status"] = a.status
    m = j.get("metrics", {})
    for f in a.metrics_json:
        m.update(json.load(open(f, encoding="utf-8")))
    for kv in a.metric:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except Exception:
            pass
        m[k] = v
    runs = {}
    for run in T[a.tid].get("runs", []):
        sp = os.path.join(R, "runs", run, "summary.json")
        if os.path.exists(sp):
            s = json.load(open(sp, encoding="utf-8"))
            runs[run] = {k: s.get(k) for k in ("verdict", "launch_ok", "active", "headline", "vs_base")}
    if runs:
        j["runs"] = runs
    j["metrics"] = m
    j["note"] = a.note
    j["attempts"] = a.attempts
    if a.error_file:
        try:
            txt = open(a.error_file, encoding="utf-8", errors="replace").read()
            j["error_excerpt"] = txt[-4000:]
        except Exception as e:
            j["error_excerpt"] = f"读取失败 {e}"
        a.evidence.append(a.error_file)
    j["evidence"] = [os.path.abspath(e) for e in a.evidence]
    if a.blocked_by:
        j["blocked_by"] = a.blocked_by
json.dump(j, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"[zb1_result] {a.tid} {a.action} {a.status or ''} -> {p}")
