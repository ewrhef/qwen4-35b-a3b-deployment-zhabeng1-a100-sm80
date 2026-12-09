#!/bin/bash
set -u
CTX=${CTX:-524288}
SLOTS=${SLOTS:-4}
MAXOUT=${MAXOUT:-32768}
exec /opt/iq3s/qapi/qapi_zh_new -listen 127.0.0.1:18080 -upstream http://127.0.0.1:8000 \
  -model qwen3.8-flash-iq3s -context-length "$CTX" -overflow-context-length "$CTX" \
  -max-slots "$SLOTS" -gzip-sse on -notice-pad-bytes 0 -wait-notice-after 3s -heartbeat 10s \
  -trim-history-images=false -idle-warmup=true -idle-warmup-gap 5s -pool-guard \
  -default-effort off -max-output-tokens "$MAXOUT" -brand "" -warmup=true