#!/bin/bash
# Start Qwen4 engine described by /opt/scripts/qwen4.env.
#   bash qwen4_launch.sh [envfile] [--replace]
# --replace stops whatever currently owns :8000 (the coder390 engine) first.
set -uo pipefail
ENVF="${1:-/opt/scripts/qwen4.env}"
[ "$#" -gt 0 ] && shift || true
REPLACE=0
for a in "$@"; do [ "$a" = "--replace" ] && REPLACE=1; done
[ -f "$ENVF" ] || { echo "NO_ENV $ENVF"; exit 2; }
. "$ENVF"
LOG="${ENGINE_LOG:-/opt/logs/sglang_qwen4.log}"
mkdir -p "$(dirname "$LOG")"

if ss -lntH 2>/dev/null | grep -q ":$PORT "; then
  if [ "$REPLACE" != "1" ]; then
    echo "PORT_BUSY :$PORT (rerun with --replace to stop the old engine)"; exit 2
  fi
  pid=$(ss -lntp 2>/dev/null | grep ":$PORT " | grep -oP 'pid=\K[0-9]+' | head -1)
  echo "stopping pid=${pid:-?} on :$PORT"
  [ -n "${pid:-}" ] && kill -TERM "$pid" 2>/dev/null
  for _ in $(seq 1 60); do ss -lntH 2>/dev/null | grep -q ":$PORT " || break; sleep 1; done
  if ss -lntH 2>/dev/null | grep -q ":$PORT "; then
    echo "SIGTERM timeout, SIGKILL"; [ -n "${pid:-}" ] && kill -9 "$pid" 2>/dev/null; sleep 2
  fi
fi

setsid nohup bash "$ENGINE_SCRIPT" >> "$LOG" 2>&1 < /dev/null &
echo "started $ENGINE_SCRIPT; waiting for :$PORT (first start 6-10 min: JIT + graph capture)"
for i in $(seq 1 180); do
  if ss -lntH 2>/dev/null | grep -q ":$PORT "; then
    echo "READY after $((i*5))s"
    curl -s -m 5 "http://127.0.0.1:$PORT/health" || true; echo
    curl -s -m 20 "http://127.0.0.1:$PORT/get_server_info" 2>/dev/null | python3 -c 'import json,sys
try:
    d=json.load(sys.stdin); print("max_total_num_tokens", d.get("max_total_num_tokens"))
except Exception as e: print("server_info parse failed", e)' || true
    exit 0
  fi
  sleep 5
done
echo "TIMEOUT waiting for :$PORT; tail $LOG:"
tail -n 40 "$LOG"
exit 1
