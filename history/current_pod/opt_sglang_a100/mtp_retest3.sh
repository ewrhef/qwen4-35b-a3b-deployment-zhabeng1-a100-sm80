#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
LOG=/data/logs/mtp_retest3.out
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
ok(){ curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health | grep -q 200; }
wait_health(){ for i in $(seq 1 240); do ok && { say "health OK"; return 0; }; sleep 5; done; say TIMEOUT; return 1; }
say "wait current server (cold1)"
wait_health || exit 1
$PY det_dump_all.py /data/logs/det_mtp_c1.json 2>&1 | tee -a $LOG
say "restart cold2"
ALG=EAGLE STEPS=3 DRAFT=4 MF=0.918 DET=1 TAG=r3mtpdet3 QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
$PY det_dump_all.py /data/logs/det_mtp_c2.json 2>&1 | tee -a $LOG
$PY det_cmp_all.py /data/logs/det_mtp_c1.json /data/logs/det_mtp_c2.json 2>&1 | tee -a $LOG
say "quality16"
$PY run_quality_16.py > /data/logs/quality_mtp.json 2>/data/logs/quality_mtp.err
say "rc=$?"
$PY - <<'PY' 2>&1 | tee -a $LOG
import json
d=json.load(open('/data/logs/quality_mtp.json'))
print(json.dumps(d,ensure_ascii=False)[:600])
PY
say DONE
