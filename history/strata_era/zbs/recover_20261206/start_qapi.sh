#!/bin/bash
# 2026-12-06 qapi single instance -> Loop3 engine on 8080; all model names served by it
set -u
B=/opt/qapi_zh.new
pkill -9 -x qapi_zh.new 2>/dev/null
sleep 1
setsid nohup "$B" \
  -listen 127.0.0.1:18080 \
  -upstream http://127.0.0.1:8080 \
  -model qwen4-35b-a3b-ud-q4_k_xl \
  -context-length 1048576 \
  -overflow-context-length 1048576 \
  -max-slots 1 \
  -queue-wait 5m \
  -gzip-sse off \
  -notice-pad-bytes 1400 \
  -wait-notice-after 0 \
  -queue-notice-after 0 \
  -wait-notice-text '' \
  -queue-notice-text '' \
  -heartbeat 10s \
  -trim-history-images=false \
  -idle-warmup=false \
  -warmup=false \
  -pool-guard \
  -default-effort high \
  -max-output-tokens 0 \
  -min-max-tokens 0 \
  -brand '' \
  > /data/logs/qapi.log 2>&1 < /dev/null &
echo "qapi started pid=$!"
