#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
LOG=/data/logs/r5_driver.out
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
ok(){ curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health | grep -q 200; }
wait_health(){ for i in $(seq 1 200); do ok && { say "health OK"; return 0; }; sleep 5; done; say TIMEOUT; return 1; }
say "start r5a"
ADMIN=1 MF=0.93 CPP=8192 DET=1 TAG=r5a QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
say "perf"
$PY perf_probe2.py > /data/logs/perf_r5.json 2>/data/logs/perf_r5.err
$PY - <<'PY' 2>&1 | tee -a /data/logs/r5_driver.out
import json; d=json.load(open('/data/logs/perf_r5.json'))
print("bs1", d.get("bs1_decode_tps"), "C16", d.get("c16_decode_tps"))
PY
say "quality"
$PY run_quality_16.py > /data/logs/quality_r5.txt 2>&1
say "quality PASS=$(grep -c '^PASS' /data/logs/quality_r5.txt) FAIL=$(grep -c '^FAIL' /data/logs/quality_r5.txt)"
say "profile 32 steps"
curl -s -m 5 -X POST -H "Authorization: <REDACTED> r3key" http://127.0.0.1:30000/start_profile >/dev/null
$PY - <<'PY' >/dev/null 2>&1
import json,urllib.request
B="http://127.0.0.1:30000"
r=urllib.request.Request(B+"/generate",data=json.dumps({"input_ids":list(range(100,612)),"sampling_params":{"max_new_tokens":32,"temperature":0}}).encode(),headers={"Content-Type":"application/json"})
urllib.request.urlopen(r,timeout=600).read()
PY
curl -s -m 10 -X POST -H "Authorization: <REDACTED> r3key" http://127.0.0.1:30000/stop_profile >/dev/null
say "det c1"
$PY det_dump_all.py /data/logs/det_r5_c1.json 2>&1 | tail -1
say "restart r5b"
ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=r5b QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
say "det c2"
$PY det_dump_all.py /data/logs/det_r5_c2.json 2>&1 | tail -1
$PY det_cmp_all.py /data/logs/det_r5_c1.json /data/logs/det_r5_c2.json 2>&1 | tee -a $LOG
say DONE
