#!/bin/bash
LOG=/opt/iq3s/logs/qapi_guard.log
while true; do
  if ! ss -lnt 2>/dev/null | grep -q ":18080 "; then
    echo "$(date -u +%FT%TZ) qapi down, restart" >> "$LOG"
    setsid nohup env CTX=524288 SLOTS=4 bash /opt/iq3s/scripts/run_qapi_sc117.sh >> /opt/iq3s/logs/qapi.log 2>&1 < /dev/null &
    sleep 20
  fi
  sleep 30
done
