#!/bin/bash
# 按生产原样启动 qapi。
#   DRY_RUN=1 bash 50_qapi.sh   -> 只打印参数
#   bash 50_qapi.sh             -> 写 $SCRIPTS_DIR/run_qapi.sh 并启动
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/deploy.env"

ARR=(
  "$QAPI_BIN"
  -listen "127.0.0.1:$QAPI_PORT"
  -upstream "http://127.0.0.1:$PORT"
  -model "$SERVED_NAME"
  -context-length "$CTX"
  -overflow-context-length "$CTX"
  -max-slots "$QAPI_MAX_SLOTS"
  -gzip-sse on
  -notice-pad-bytes "$QAPI_NOTICE_PAD"
  -wait-notice-after "$QAPI_WAIT_NOTICE"
  -heartbeat "$QAPI_HEARTBEAT"
  -trim-history-images=false
  -idle-warmup=false
  -pool-guard
  -brand "$QAPI_BRAND"
  -capabilities "$QAPI_CAPS"
)

if [ "${DRY_RUN:-0}" = "1" ]; then printf '%s\n' "${ARR[@]}"; exit 0; fi

mkdir -p "$LOG_DIR" "$SCRIPTS_DIR"
{ echo '#!/bin/bash'
  echo 'while true; do'
  printf '  '; printf ' %q' "${ARR[@]}"; echo ' >> '"$LOG_DIR"'/qapi.log 2>&1'
  echo '  echo "qapi exited $?" >> '"$LOG_DIR"'/qapi.log; sleep 1'
  echo 'done'
} > "$SCRIPTS_DIR/run_qapi.sh"
chmod +x "$SCRIPTS_DIR/run_qapi.sh"
pgrep -f 'qapi_zh' >/dev/null && { echo '[qapi] already running, skip'; exit 0; }
setsid nohup bash "$SCRIPTS_DIR/run_qapi.sh" >/dev/null 2>&1 < /dev/null &
sleep 3
curl -s -o /dev/null -w '[qapi] healthz=%{http_code}\n' -m 5 "http://127.0.0.1:$QAPI_PORT/healthz"
