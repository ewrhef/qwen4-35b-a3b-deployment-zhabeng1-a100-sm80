#!/bin/bash
# QAPI (skystar relay) 启动脚本 —— V11 版（支持多并发 max-slots）
set -u
B=/opt/qapi_zh.new
MAX_SLOTS=${QAPI_MAX_SLOTS:-16}
MODEL_ALIAS=${QAPI_MODEL:-qwen4-35b-a3b-ud-q4_k_xl}
pkill -9 -x qapi_zh.new 2>/dev/null || true
sleep 1
mkdir -p /opt/logs
setsid nohup "$B" \
  -listen 127.0.0.1:18080 \
  -upstream http://127.0.0.1:30000 \
  -model "$MODEL_ALIAS" \
  -context-length 1048576 \
  -overflow-context-length 1048576 \
  -max-slots "$MAX_SLOTS" \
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
  -min-max-tokens 4096 \
  -brand '' \
  > /opt/logs/qapi.log 2>&1 < /dev/null &
echo "qapi started pid=$! max_slots=$MAX_SLOTS model=$MODEL_ALIAS"
