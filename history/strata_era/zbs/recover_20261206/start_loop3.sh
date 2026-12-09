#!/bin/bash
# 2026-12-06 single full-80G Loop3 instance on 8080 (official 0.1.74 engine, no compile)
set -u
cd /opt/terminal-src/terminal || exit 1
export LD_LIBRARY_PATH=/opt/strata PYTHONPATH=.
setsid nohup /opt/conda/bin/python serve/server.py \
  --engine strata --config /opt/strata_qwen4_loop3_80g.json \
  --host 127.0.0.1 --port 8080 --parallel 1 \
  > /data/logs/engine_serve_loop3.log 2>&1 < /dev/null &
echo "started pid=$!"
