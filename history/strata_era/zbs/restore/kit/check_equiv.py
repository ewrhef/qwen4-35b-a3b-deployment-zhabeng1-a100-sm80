#!/usr/bin/env python3
"""Prove the kit reproduces the last production command lines exactly.

Ground truth = backup-2026-10-31/run_c390_int4_full.sh + run_qapi_c390.sh,
which are the scripts that were actually running when 212.5 tok/s was measured.

Run: python3 check_equiv.py
"""
import collections, re, shlex, subprocess, sys, os

KIT = os.path.dirname(os.path.abspath(__file__))
BACKUP = "/home/<USER>/zbs/backup-2026-10-31"
BIN = "/home/<USER>/zbs/handover/kit/qapi_zh.linux-amd64"
fails = 0

def run_dry(script):
    out = subprocess.run(["bash", script], capture_output=True, text=True,
                         env={**os.environ, "DRY_RUN": "1"})
    if out.returncode != 0:
        sys.exit("dry-run failed for %s: %s" % (script, out.stderr[-400:]))
    return [l for l in out.stdout.splitlines() if l.strip()]

def backup_args(path):
    raw = open(path).read()
    toks = []
    for m in re.finditer(r"ARGS(?:\+=|=)\((.*?)\)", raw, re.S):
        toks += shlex.split(m.group(1).replace("\n", " "))
    return toks

def compare(label, got, want):
    global fails
    g, w = collections.Counter(got), collections.Counter(want)
    if g == w:
        print("  PASS  %s (%d tokens)" % (label, len(got)))
        return
    fails += 1
    print("  FAIL  %s" % label)
    for t in sorted((g - w).elements()):
        print("        only in kit : %r" % t)
    for t in sorted((w - g).elements()):
        print("        only in prod: %r" % t)

print("=== 1. engine command vs production backup ===")
kit = run_dry(os.path.join(KIT, "40_launch.sh"))
want = backup_args(os.path.join(BACKUP, "run_c390_int4_full.sh"))
assert kit[:3] == ["/opt/venv-sglang/bin/python", "-m", "sglang.launch_server"], kit[:3]
compare("engine flags identical", kit[3:], want)

print("=== 2. qapi command vs production backup ===")
kitq = run_dry(os.path.join(KIT, "50_qapi.sh"))
raw = open(os.path.join(BACKUP, "run_qapi_c390.sh")).read()
raw = re.sub(r"\\\n", " ", raw)
wantq = None
for line in raw.splitlines():
    if "/data/qapi/qapi_zh" in line:
        wantq = shlex.split(line.split(">>")[0].strip())
        break
if wantq is None:
    sys.exit("could not locate qapi command in backup")
compare("qapi flags identical", kitq, wantq)

print("=== 3. every qapi flag exists in the shipped binary ===")
help_txt = subprocess.run([BIN, "-h"], capture_output=True, text=True).stderr \
           + subprocess.run([BIN, "-h"], capture_output=True, text=True).stdout
known = set(re.findall(r"^\s+(-[a-z0-9-]+)", help_txt, re.M))
used = [t.split("=")[0] for t in kitq if t.startswith("-")]
missing = [t for t in used if t not in known]
if missing:
    fails += 1
    print("  FAIL  unknown flags: %s" % missing)
else:
    print("  PASS  all %d flags supported (binary knows %d)" % (len(used), len(known)))

print()
print("RESULT:", "EQUIVALENT" if fails == 0 else "%d FAILURE(S)" % fails)
sys.exit(1 if fails else 0)
