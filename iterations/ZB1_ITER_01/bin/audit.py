#!/usr/bin/env python3
"""生效审计：REQUIRE 里每条正则都必须在日志里出现，FORBID 里任何一条都不能出现。"""
import argparse, json, re

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--require", default="")
ap.add_argument("--forbid", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
try:
    txt = open(a.log, encoding="utf-8", errors="replace").read()
except Exception as e:
    txt = ""
req = [x for x in a.require.split(";;") if x.strip()]
fb = [x for x in a.forbid.split(";;") if x.strip()]
found = {r: bool(re.search(r, txt)) for r in req}
bad = {f: (re.search(f, txt).group(0) if re.search(f, txt) else None) for f in fb}
# 额外通用检查：关键 kernel 实际路径
extra = {
    "fa2_is_shim": "sdpa-shim" in txt,
    "default_moe_cfg_warn": txt.count("Using default MoE kernel config"),
    "slow_tokenizer_warn": "Using a slow tokenizer" in txt,
    "dp4a_prealloc_failed": "prealloc failed" in txt,
    "zb1_active_markers": sorted(set(re.findall(r"\[ZB1-ACTIVE\] (\w+)", txt))),
    "tracebacks": txt.count("Traceback"),
}
active = all(found.values()) and not any(v for v in bad.values())
out = {"active": active, "require": found, "forbid_hits": bad, "extra": extra}
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
print("[audit]", "ACTIVE" if active else "NOT_ACTIVE", json.dumps(out, ensure_ascii=False)[:600])
