#!/usr/bin/env python3
"""Guard against stale config: restore/kit/deploy.env is the only truth.

Motivation: deploy/kit/ is the INT8/W8A8 era (141 tok/s, qapi -max-slots 1024).
It looks authoritative and is easy to follow by mistake. This script fails loudly
when any other executable config or script contradicts production.

Run: python3 check_stale.py
"""
import os, re, sys

KIT = os.path.dirname(os.path.abspath(__file__))
ROOT = "/home/<USER>/zbs"
TRUTH = os.path.join(KIT, "deploy.env")

# legacy key -> production key
ALIAS = {
    "DRAFT_N": "DRAFT_N", "DRAFT_BLOCK": "DRAFT_BLOCK",
    "MAX_RUNNING": "MAX_RUNNING", "CTX": "CTX",
    "MAMBA_SLOTS": "MAX_MAMBA_CACHE", "CHUNK": "PREFILL",
    "MEMFRAC": "MEM_FRACTION", "KV_CACHE_DTYPE": "KV_CACHE_DTYPE",
}

def parse_env(path):
    d = {}
    if not os.path.exists(path):
        return d
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.split("#")[0].strip().strip('"').strip("'")
        d[k.strip()] = v
    return d

def main():
    truth = parse_env(TRUTH)
    problems = 0

    print("=== 1. config files vs production truth ===")
    for rel in ["deploy/kit/deploy.env", "deploy/kit/deploy.env.bak",
                "handover/kit/deploy.env", "handover/kit/deploy.env.bak"]:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            continue
        d = parse_env(p)
        if "LEGACY-OK" in open(p, errors="ignore").read():
            print("  LEGACY %s (labeled, kept for rollback)" % rel)
            continue
        diffs = []
        for lk, tk in ALIAS.items():
            if lk in d and tk in truth and d[lk] != truth[tk]:
                diffs.append("%s=%s (production %s=%s)" % (lk, d[lk], tk, truth[tk]))
        for k in ("TIER", "QUANTIZATION"):
            if k in d and d[k] not in (truth.get("QUANTIZATION", ""), "INT4"):
                diffs.append("%s=%s (production INT4)" % (k, d[k]))
        if diffs:
            problems += 1
            print("  STALE %s" % rel)
            for x in diffs:
                print("        %s" % x)
        else:
            print("  OK    %s" % rel)

    print("=== 2. scripts containing legacy literals ===")
    pats = [
        (r"-max-slots\s+1024", "qapi -max-slots 1024 (production: 1)"),
        (r"--quantization\s+w8a8_int8", "engine w8a8_int8 (production: compressed-tensors)"),
        (r"--speculative-num-draft-tokens\s+6\b", "draft tokens 6 (production: 12)"),
        (r"--speculative-dflash-block-size\s+6\b", "dflash block 6 (production: 12)"),
    ]
    for base in ("deploy", "deploy/kit", "restore", "restore/kit", "backup-2026-10-31"):
        d = os.path.join(ROOT, base)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith((".sh", ".env")):
                continue
            fp = os.path.join(d, fn)
            try:
                txt = open(fp, errors="ignore").read()
            except Exception:
                continue
            if "LEGACY-OK" in txt:
                continue
            for rx, why in pats:
                for m in re.finditer(rx, txt):
                    line = txt[:m.start()].count("\n") + 1
                    print("  STALE %-42s:%d  %s" % (base + "/" + fn, line, why))
                    problems += 1

    print()
    if problems:
        print("RESULT: %d stale reference(s). restore/kit/deploy.env is the truth." % problems)
    else:
        print("RESULT: CONSISTENT")
    return 1 if problems else 0

if __name__ == "__main__":
    sys.exit(main())
