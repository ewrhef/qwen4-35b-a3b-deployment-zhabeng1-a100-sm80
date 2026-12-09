#!/usr/bin/env python3
"""T08：从日志里找出所有“Config file not found at X”，为每个缺失文件选同目录下 E、N 相同的最近配置复制过去。"""
import glob, json, os, re, shutil, sys
if sys.argv[1:2] == ["--revert"]:
    rp = "/data/zb1/results/ITER_01/moecfg/report.json"
    acts = json.load(open(rp)).get("actions", []) if os.path.exists(rp) else []
    gone = [a["missing"] for a in acts if a.get("copied_from") and os.path.exists(a["missing"])]
    for p in gone:
        os.remove(p)
    json.dump({"reverted": gone}, open("/data/zb1/results/ITER_01/moecfg/reverted.json", "w"), indent=1)
    print("MOECFG_REVERTED", len(gone)); sys.exit(0)
logs = sys.argv[1:] or glob.glob("/data/zb1/logs/sglang_*.log")
miss = set()
for l in logs:
    for m in re.finditer(r"Config file not found at (\S+?\.json)", open(l, errors="ignore").read()):
        miss.add(m.group(1))
rep = {"missing_before": len(miss), "actions": []}
def key(fn):
    d = dict(re.findall(r"(\w+)=([^,]+)", os.path.basename(fn).replace(".json", "")))
    return d
for p in sorted(miss):
    d = os.path.dirname(p); k = key(p); down = p.endswith("_down.json")
    cands = [c for c in glob.glob(os.path.join(d, "*.json")) if key(c).get("E") == k.get("E") and key(c).get("N") == k.get("N") and c.endswith("_down.json") == down]
    if not cands:
        cands = [c for c in glob.glob(os.path.join(d, "..", "*", "*.json")) if key(c).get("E") == k.get("E") and key(c).get("N") == k.get("N") and c.endswith("_down.json") == down]
    score = lambda c: (key(c).get("dtype") == k.get("dtype"), key(c).get("per_channel_quant") == k.get("per_channel_quant"), "A100" in c)
    cands.sort(key=score, reverse=True)
    if os.path.exists(p):
        rep["actions"].append({"missing": p, "result": "now exists"}); continue
    if cands:
        shutil.copy(cands[0], p); rep["actions"].append({"missing": p, "copied_from": cands[0]})
    else:
        rep["actions"].append({"missing": p, "result": "no candidate"})
rep["missing_after"] = sum(1 for p in miss if not os.path.exists(p))
os.makedirs("/data/zb1/results/ITER_01/moecfg", exist_ok=True)
json.dump(rep, open("/data/zb1/results/ITER_01/moecfg/report.json", "w"), indent=1)
json.dump({"missing_before": rep["missing_before"], "missing_after": rep["missing_after"]}, open("/data/zb1/results/ITER_01/moecfg/metrics.json", "w"))
print(json.dumps(rep, indent=1))
