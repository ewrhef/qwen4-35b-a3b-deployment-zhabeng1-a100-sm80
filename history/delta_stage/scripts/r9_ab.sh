#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
L=/data/logs/r9_ab.out; : > $L
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $L; }
wait_health(){ for i in $(seq 1 200); do c=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health 2>/dev/null); [ "$c" = "200" ] && { say "health OK"; return 0; }; sleep 5; done; say TIMEOUT; return 1; }
run(){ tag=$1; mm=$2;
  say "start $tag MM=$mm"
  QWEN4_MM_GEMV=$mm ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=$tag QWEN4_HC_SMALLM=1 bash serve_r3.sh
  wait_health || return 1
  for r in 1 2 3; do
    $PY perf_probe2.py 2>&1 | grep -E "bs1 rep0|C16" | sed "s/^/[$tag] /" | tee -a $L
  done
}
run r9a 0
run r9b 1
run r9c 0
say AB_DONE
