#!/usr/bin/env python3
"""T28：按规则把赢家组合成 final 候选（从激进到保守），写 /data/zb1/final_candidates/cand_N.env。
规则：只收 verdict=WIN 的档（PLE 收 WIN 或 NEUTRAL，因为它的目标是“腾显存且不掉速”）；同族互斥取 c1+c16 增益之和最大者；
容量取 FITS 的最大上下文；最后一个候选永远是“只含参数不涉及显存的赢家”，再兜底一个与 base 完全相同的候选。"""
import json, os, re, glob
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = "/data/zb1/results/ITER_01/runs"; O = "/data/zb1/final_candidates"; os.makedirs(O, exist_ok=True)
for f in glob.glob(O + "/*.env"): os.remove(f)
S = {os.path.basename(d): json.load(open(d + "/summary.json")) for d in glob.glob(R + "/*") if os.path.exists(d + "/summary.json")}
def env(tag):
    d = {}
    for l in open(f"{PKG}/profiles/{tag}.env", encoding="utf-8"):
        l = l.strip()
        if l and not l.startswith("#") and "=" in l:
            k, v = l.split("=", 1); d[k] = v.strip().strip('"')
    return d
V = lambda t: S.get(t, {}).get("verdict")
gain = lambda t: sum((S.get(t, {}).get("vs_base") or {}).get(k, 0) for k in ("c1_short_tps", "c16_tps"))
def best(tags, ok=("WIN",)):
    c = [t for t in tags if V(t) in ok]
    return max(c, key=gain) if c else None
chosen, notes = [], []
for t in ("dp4a", "hc2", "humming", "w4a8", "mtprefill", "fp4kv", "qsatriton", "draftcfg", "tokfix"):
    if V(t) == "WIN": chosen.append(t)
for fam in (["tier0", "tier1", "tier2"], ["s2d3", "s4d5", "s5d6", "s6d7", "k2s3d6"], ["tokmap16k", "tokmap32k"], ["cpp8k", "cpp16k"], ["parser4"], ["mtr64", "mtrlazy"]):
    b = best(fam)
    if b: chosen.append(b)
offs = ["--disable-shared-experts-fusion", "--disable-prefill-cuda-graph"]
if V("sef") == "WIN": offs.remove("--disable-shared-experts-fusion")
if V("pgraph") == "WIN": offs.remove("--disable-prefill-cuda-graph")
ple = V("plefile") in ("WIN", "NEUTRAL")
mem = []
if ple: mem.append(("plefile", env("plefile")))
mrr = "mrr32ple" if (ple and V("mrr32ple") == "WIN") else "mrr32" if V("mrr32") == "WIN" else "mrr24" if V("mrr24") == "WIN" else None
ctxs = [t for t in ("ctx2m", "ctx1500k", "ctx1m") if V(t) == "FITS"] if ple else []
def build(extra_mem):
    d, req, fb, extra = {}, ["installed: K=2"], [], []
    for t in chosen:
        e = env(t)
        req += [x for x in e.pop("REQUIRE_MARKERS", "").split(";;") if x and x not in req]
        fb += [x for x in e.pop("FORBID_MARKERS", "").split(";;") if x and x not in fb]
        if "EXTRA_ARGS" in e: extra.append(e.pop("EXTRA_ARGS"))
        d.update(e)
    for _, e in extra_mem:
        e = dict(e); e.pop("REQUIRE_MARKERS", None); e.pop("FORBID_MARKERS", None); d.update(e)
    d["OFF_FLAGS"] = " ".join(offs); d["EXTRA_ARGS"] = " ".join(extra)
    if d.get("QWEN4_FAST_INT8_TIER", "3") == "3": req.append("tier=3 quantized")
    d["REQUIRE_MARKERS"] = ";;".join(req); d["FORBID_MARKERS"] = ";;".join(fb)
    return d
ladder = []
for c in ctxs or [None]:
    for m in ([mrr, None] if mrr else [None]):
        em = list(mem)
        if m: em.append((m, env(m)))
        if c: em.append((c, {k: v for k, v in env(c).items() if k in ("CTX", "MAXTOK")}))
        ladder.append(([x[0] for x in em], build(em)))
ladder.append((["(no memory changes)"], build([])))
for i, (tags, d) in enumerate(ladder):
    with open(f"{O}/cand_{i}.env", "w") as f:
        f.write(f"# cand_{i}: features={chosen} mem={tags}\n")
        for k, v in d.items(): f.write(f'{k}="{v}"\n')
open(f"{O}/cand_{len(ladder)}.env", "w").write("# fallback: identical to base\n")
rep = {"chosen": chosen, "off_flags": offs, "ple": ple, "mrr": mrr, "ctxs": ctxs, "n_candidates": len(ladder) + 1,
       "verdicts": {t: V(t) for t in S}}
json.dump(rep, open("/data/zb1/final_candidates/compose.json", "w"), indent=1); print(json.dumps(rep, indent=1))
