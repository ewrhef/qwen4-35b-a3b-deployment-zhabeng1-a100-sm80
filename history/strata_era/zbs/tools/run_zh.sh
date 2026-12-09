#!/bin/bash
# qapi 中文中转（守护循环）
while true; do
  /data/qapi/qapi_zh \
    -listen 127.0.0.1:18080 \
    -upstream http://127.0.0.1:8000 \
    -model Coder390-27B \
    -context-length 524288 \
    -overflow-context-length 524288 \
    -max-slots 20 \
    -gzip-sse on \
    -notice-pad-bytes 1400 \
    -queue-notice-after 0s \
    -wait-notice-after 0s \
    -heartbeat 10s \
    -brand "" \
    -capabilities "chat,completions,streaming,vision,tools,reasoning,responses,anthropic_messages,json_mode" \
    -pool-guard \
    -warmup=true \
    -idle-warmup=true \
    -idle-warmup-gap 2s \
    -trim-history-images=false \
    >> /data/logs/qapi_zh.log 2>&1
  echo "qapi exited $? $(date -u)" >> /data/logs/qapi_zh.log
  sleep 1
done
