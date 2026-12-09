#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
LOG=/data/logs/r4prof.out
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
ok(){ curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health | grep -q 200; }
wait_health(){ for i in $(seq 1 200); do ok && { say "health OK"; return 0; }; sleep 5; done; say TIMEOUT; return 1; }
rm -rf /data/logs/prof_r4; mkdir -p /data/logs/prof_r4
export SGLANG_TORCH_PROFILER_DIR=/data/logs/prof_r4
say "start r4c with admin"
ADMIN=1 MF=0.93 CPP=8192 DET=1 TAG=r4c QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
curl -s -m 5 -X POST -H "Authorization: <REDACTED> r3key" http://127.0.0.1:30000/start_profile; echo
$PY - <<'PY' 2>&1 | tee -a /data/logs/r4prof.out
import json,urllib.request,time
B="http://127.0.0.1:30000"
ids=list(range(100,612))
d={"input_ids":ids,"sampling_params":{"max_new_tokens":160,"temperature":0}}
r=urllib.request.Request(B+"/generate",data=json.dumps(d).encode(),headers={"Content-Type":"application/json"})
t0=time.time(); m=json.loads(urllib.request.urlopen(r,timeout=600).read().decode())["meta_info"]
print("gen wall %.3f out %d" % (time.time()-t0, m["completion_tokens"]))
PY
curl -s -m 10 -X POST -H "Authorization: <REDACTED> r3key" http://127.0.0.1:30000/stop_profile; echo
sleep 3
ls -la /data/logs/prof_r4 | tail -3
say DONE
