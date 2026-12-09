#!/bin/bash
# QAPI gateway for current model: qwen4-35b-a3b-ud-q4_k_xl-loop2
# Keeps the production gateway shape: max-slots 16 (matches model max_running_requests=16).
# Starts only missing pieces; does not kill a healthy qapi or connector.
set -u
QAPI=/data/qapi/qapi_zh
TOK=/data/qapi.token
CF=/usr/local/bin/cloudflared
LOG=/data/logs/qapi.log
mkdir -p /data/logs

if ! pgrep -x qapi_zh >/dev/null 2>&1; then
  setsid nohup "$QAPI" \
    -listen 127.0.0.1:18080 \
    -upstream http://127.0.0.1:30000 \
    -model qwen4-35b-a3b-ud-q4_k_xl-loop2 \
    -context-length 1048576 \
    -overflow-context-length 1048576 \
    -max-slots 16 \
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
    >> "$LOG" 2>&1 < /dev/null &
  echo "qapi started pid=$!"
else
  echo "qapi already running"
fi

if [ ! -s "$TOK" ]; then
  echo "missing $TOK" >&2
  exit 2
fi

if ! ps -eo args= | grep -q '^/usr/local/bin/cloudflared.*--protocol http2.*qapi.token'; then
  setsid nohup "$CF" tunnel --no-autoupdate --protocol http2 --metrics 127.0.0.1:20246 run --token-file "$TOK" \
    >> /data/logs/cf_qapi_h2.log 2>&1 < /dev/null &
  echo "qapi h2 connector started pid=$!"
else
  echo "qapi h2 connector already running"
fi

if ! ps -eo args= | grep -q '^/usr/local/bin/cloudflared.*--protocol quic.*qapi.token'; then
  setsid nohup "$CF" tunnel --no-autoupdate --protocol quic --metrics 127.0.0.1:20247 run --token-file "$TOK" \
    >> /data/logs/cf_qapi_quic.log 2>&1 < /dev/null &
  echo "qapi quic connector started pid=$!"
else
  echo "qapi quic connector already running"
fi

sleep 3
curl -s -m 5 http://127.0.0.1:18080/readyz; echo
