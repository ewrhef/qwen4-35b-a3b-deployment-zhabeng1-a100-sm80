#!/usr/bin/env python3
"""ZB1 验收器。只有退出码为 0 且输出 'ZB1_ITER_01 COMPLETE' 才算完成。不准修改本文件。"""
import glob, hashlib, json, os, sys, urllib.request

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = json.load(open(os.path.join(PKG, "tasks.json"), encoding="utf-8"))
R = T["results_dir"]
STAT = {"DONE", "FAILED", "BLOCKED"}
errs, rows = [], []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# 1. 包完整性：bin/ patches/ qapi/ profiles/base.env 不准改
man = os.path.join(PKG, "MANIFEST.sha256")
if not os.path.exists(man):
    errs.append("MANIFEST.sha256 缺失")
else:
    for line in open(man, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        h, rel = line.split("  ", 1)
        locked = rel.startswith(("bin/", "patches/", "qapi/")) or rel in ("profiles/base.env", "tasks.json", "MISSION.md", "TASKS.md")
        if not locked:
            continue
        p = os.path.join(PKG, rel)
        if not os.path.exists(p):
            errs.append(f"包文件缺失: {rel}")
        elif sha(p) != h:
            errs.append(f"包文件被改动: {rel}（铁律 1）")


def nonempty(pattern):
    return [p for p in glob.glob(os.path.join(R, pattern)) if os.path.isfile(p) and os.path.getsize(p) > 0]


status = {}
for t in T["tasks"]:
    tid = t["id"]
    p = os.path.join(R, f"{tid}.json")
    if not os.path.exists(p):
        errs.append(f"{tid} 结果缺失（{t['title']}）")
        rows.append((tid, "MISSING", t["title"]))
        continue
    try:
        j = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        errs.append(f"{tid} JSON 损坏: {e}")
        rows.append((tid, "BADJSON", t["title"]))
        continue
    st = j.get("status")
    status[tid] = st
    rows.append((tid, st, t["title"]))
    if st not in STAT:
        errs.append(f"{tid} 状态非法: {st}")
        continue
    if t.get("must_done") and st != "DONE":
        errs.append(f"{tid} 必须 DONE，现为 {st}")
    if not j.get("started") or not j.get("ended"):
        errs.append(f"{tid} 缺 started/ended")
    if st == "DONE":
        m = j.get("metrics") or {}
        for k in t.get("required_metrics", []):
            if m.get(k) in (None, ""):
                errs.append(f"{tid} DONE 但缺指标 {k}")
        for a in t.get("required_artifacts", []):
            if not nonempty(a):
                errs.append(f"{tid} DONE 但缺证据文件 {a}")
        for run in t.get("runs", []):
            sp = os.path.join(R, "runs", run, "summary.json")
            if not os.path.exists(sp):
                errs.append(f"{tid} 缺档 {run} 的 summary.json（必须用 eval_profile.sh 跑）")
                continue
            s = json.load(open(sp, encoding="utf-8"))
            if s.get("level") != t.get("run_level") and not (t.get("run_level") == "quick" and s.get("level") == "full"):
                errs.append(f"{tid} 档 {run} 级别 {s.get('level')} ≠ 要求 {t.get('run_level')}")
            if s.get("launch_ok") and not s.get("bench_ok", t.get("run_level") in ("kl", "cap")):
                errs.append(f"{tid} 档 {run} 启动成功但 bench 未完成")
            if "verdict" not in s:
                errs.append(f"{tid} 档 {run} 无 verdict")
    elif st == "FAILED":
        if int(j.get("attempts", 0)) < 2:
            errs.append(f"{tid} FAILED 但 attempts<2")
        if len(str(j.get("error_excerpt", ""))) < 20:
            errs.append(f"{tid} FAILED 但无报错原文")
        ev = [e for e in j.get("evidence", []) if os.path.isfile(e) and os.path.getsize(e) > 0]
        if not ev:
            errs.append(f"{tid} FAILED 但无日志证据文件")
    elif st == "BLOCKED":
        b = j.get("blocked_by")
        if not b:
            errs.append(f"{tid} BLOCKED 但无 blocked_by")

for tid, st in status.items():
    if st == "BLOCKED":
        b = json.load(open(os.path.join(R, f"{tid}.json"), encoding="utf-8")).get("blocked_by")
        if status.get(b) not in ("FAILED", "BLOCKED"):
            errs.append(f"{tid} BLOCKED by {b}，但 {b} 不是 FAILED/BLOCKED")

# 2. 现场：生产健康、oom_kill=0、结果包
if "--no-live" not in sys.argv:
    try:
        code = urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=5).status
        if code != 200:
            errs.append(f"生产 /health={code}")
    except Exception as e:
        errs.append(f"生产不健康: {e}")
    try:
        ev = dict(l.split() for l in open("/sys/fs/cgroup/memory.events"))
        if int(ev.get("oom_kill", 0)) != 0:
            errs.append(f"oom_kill={ev['oom_kill']}（铁律 3）")
    except Exception:
        pass
tar = "/data/zb1/ZB1_RESULT_01.tar.gz"
if status.get("T29") == "DONE" and not (os.path.exists(tar) and os.path.exists(tar + ".sha256")):
    errs.append("结果包或 .sha256 缺失")

print(f"{'任务':<5} {'状态':<8} 标题")
for tid, st, title in rows:
    print(f"{tid:<5} {str(st):<8} {title}")
done = sum(1 for _, s, _ in rows if s in STAT)
print(f"\n已记录 {done}/{len(T['tasks'])}")
if errs:
    print(f"\n未完成，问题 {len(errs)} 条：")
    for e in errs:
        print(" -", e)
    print("\nZB1_ITER_01 NOT COMPLETE —— 继续执行，不准结束。")
    sys.exit(1)
print("\nZB1_ITER_01 COMPLETE")
sys.exit(0)
