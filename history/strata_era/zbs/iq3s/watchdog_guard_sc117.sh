#!/bin/bash
LOG=/opt/iq3s/logs/watchdog.log
while true; do
  pgrep -f "^bash /opt/iq3s/scripts/llama_guard.sh$" >/dev/null || setsid nohup bash /opt/iq3s/scripts/llama_guard.sh >> "$LOG" 2>&1 < /dev/null &
  pgrep -f "^bash /opt/iq3s/scripts/qapi_guard_sc117.sh$" >/dev/null || setsid nohup bash /opt/iq3s/scripts/qapi_guard_sc117.sh >> "$LOG" 2>&1 < /dev/null &
  pgrep -f "^bash /data/scripts/tunnel_watchdog.sh$" >/dev/null || setsid nohup bash /data/scripts/tunnel_watchdog.sh >> /opt/iq3s/logs/tunnel_watchdog.log 2>&1 < /dev/null &
  sleep 30
done
