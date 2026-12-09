#!/usr/bin/env python3
"""汇总一档的结果并与 base 比较，给出 verdict。
verdict：
  BASE / BROKEN（起不来或 bench 错误率>10%）/ NOT_ACTIVE（魔改没生效）/
  QUALITY_REGRESSION（dNLL 比 base 高 >0.01 nat/token，或 top1 比 base 低 >1pp，或 selfcons argmax 比 base 低 >1pp）/
  WIN（任一 headline 提升超过该指标噪声阈值且没有一项退步超过阈值；阈值见 NOISE，v1.2.1）/ LOSS（有退步 >1%，且没有提升）/ MIXED（有升有降）/ NEUTRAL /
  FITS / NOFIT（容量档）/ KL_ONLY（kl 级）
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--level", required=True)
ap.add_argument("--launch-rc", type=int, default=0)
a = ap.parse_args()
R = os.path.dirname(a.run)


def lj(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return None


launch = lj(os.path.join(a.run, "launch.json")) or {}
act = lj(os.path.join(a.run, "active.json")) or {}
bench = lj(os.path.join(a.run, "bench.json"))
kl = lj(os.path.join(a.run, "kl_vs_ref.json"))
sc = lj(os.path.join(a.run, "selfcons.json"))
head = (bench or {}).get("headline", {})
s = {"tag": a.tag, "level": a.level, "launch_ok": a.launch_rc == 0, "launch": launch, "active": act.get("active"),
     "active_detail": act, "headline": head, "kl": kl, "selfcons": sc,
     "bench_ok": (bench is not None) or a.level == "kl" or False}
if a.level == "kl":
    s["bench_ok"] = kl is not None or a.tag == "ref"
HIGHER = ["c1_short_tps", "c1_30k_tps", "c4_tps", "c16_tps", "c32_tps", "prefill_8k_tps", "prefill_32k_tps", "prefill_128k_tps"]
LOWER = ["mt_ttft_t2_s", "mt_ttft_t3_s", "prefill_512k_s"]
base = lj(os.path.join(R, "base", "summary.json"))
vs = {}
if base and a.tag != "base":
    bh = base.get("headline") or {}
    for k in HIGHER + LOWER:
        x, b = head.get(k), bh.get(k)
        if isinstance(x, (int, float)) and isinstance(b, (int, float)) and b:
            d = (x - b) / b * 100
            vs[k] = round(d if k in HIGHER else -d, 2)  # 正数=变好
    bk, bs = base.get("kl") or {}, base.get("selfcons") or {}
    if kl and bk:
        vs["dnll_vs_base"] = round(kl["dnll"] - bk.get("dnll", 0), 5)
        vs["top1_vs_base_pp"] = round((kl["top1_agree"] - bk.get("top1_agree", 0)) * 100, 2)
    if sc and bs and sc.get("sc_argmax_agree") is not None and bs.get("sc_argmax_agree") is not None:
        vs["sc_agree_vs_base_pp"] = round((sc["sc_argmax_agree"] - bs["sc_argmax_agree"]) * 100, 2)
s["vs_base"] = vs
errs = head.get("error_count") or 0
if a.tag == "base":
    v = "BASE"
elif a.level == "cap":
    v = "FITS" if s["launch_ok"] and head.get("prefill_cap_s") else "NOFIT"
elif not s["launch_ok"]:
    v = "BROKEN"
elif act.get("active") is False:
    v = "NOT_ACTIVE"
elif a.level == "kl":
    v = "KL_ONLY"
elif bench is None or errs > 3:
    v = "BROKEN"
elif vs.get("dnll_vs_base", 0) > 0.01 or vs.get("top1_vs_base_pp", 0) < -1 or vs.get("sc_agree_vs_base_pp", 0) < -1:
    v = "QUALITY_REGRESSION"
else:
    # v1.2.1：同一配置两次 base（base0 vs base、final_cand_1 vs base）实测差 c1 达 ±10%、c16 ±5%，1% 阈值等于掷硬币。
    # 按实测噪声定阈值，只有超出噪声的变化才算升/降。
    NOISE = {"c1_short_tps": 8, "c1_30k_tps": 8, "c4_tps": 5, "c16_tps": 5, "c32_tps": 5,
             "prefill_8k_tps": 3, "prefill_32k_tps": 3, "prefill_128k_tps": 3, "prefill_512k_s": 3,
             "mt_ttft_t2_s": 15, "mt_ttft_t3_s": 15}
    perf = [(vs[k], NOISE.get(k, 5)) for k in HIGHER + LOWER if k in vs]
    up, down = any(p >= n for p, n in perf), any(p <= -n for p, n in perf)
    v = "WIN" if up and not down else "MIXED" if up and down else "LOSS" if down else "NEUTRAL"
s["verdict"] = v
json.dump(s, open(os.path.join(a.run, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"[summary] {a.tag} verdict={v} vs_base={json.dumps(vs, ensure_ascii=False)}")
