#!/bin/bash
set -u
TAG=${TAG:-x}; ARGS=${ARGS:-}
L=/data/logs/bgbench_$TAG.log
for i in $(seq 1 40); do
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && break
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "SERVER DIED" > "$L"; exit 1; }
  sleep 5
done
echo "health=$h at $(date -u +%H:%M:%S)" > "$L"
grep -E "max_total_num_tokens" /data/logs/sglang_$TAG.log | tail -2 >> "$L" 2>/dev/null
cd /opt/sglang_a100
timeout 300 /opt/sglang-venv/bin/python bench.py $ARGS --tag $TAG >> "$L" 2>&1
echo "DONE" >> "$L"
