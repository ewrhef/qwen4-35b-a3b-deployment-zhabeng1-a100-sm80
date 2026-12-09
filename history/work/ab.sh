#!/bin/bash
set -u
TAG=$1; ALG=${2:-none}; STEPS=${3:-3}; DRAFT=${4:-4}; EXTRA=${5:-}
cd /opt/sglang_a100
bash k2_restart.sh > /data/logs/restart_$TAG.out 2>&1
for i in $(seq 1 40); do
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health); [ "$h" = "200" ] && break
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED" >> /data/logs/ab_$TAG.log; exit 1; }
  sleep 6
done
{ echo "== TAG=$TAG ALG=$ALG health=$h $(date -u +%H:%M:%S) =="
  grep -E "max_total_num_tokens=" /data/logs/sglang_$TAG.log | tail -1
  timeout 220 /opt/sglang-venv/bin/python det_logprob.py
  echo "== bench =="
  timeout 200 /opt/sglang-venv/bin/python bench.py --decode-ctx 8192 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag $TAG
  echo DONE; } >> /data/logs/ab_$TAG.log 2>&1
