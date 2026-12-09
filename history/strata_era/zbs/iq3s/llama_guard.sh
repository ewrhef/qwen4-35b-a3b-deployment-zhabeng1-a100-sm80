#!/bin/bash
LOG=/opt/iq3s/logs/llama_guard.log
while true; do
  if ! ss -lnt 2>/dev/null | grep -q ":8000 "; then
    echo "$(date -u +%FT%TZ) llama down, restart" >> "$LOG"
    setsid nohup env LLAMA_BIN=/opt/iq3s/bin/llama-server CTX=524288 SLOTS=4 UNIFIED=1 MTP=1 DRAFT=4 KVQ=0 MMPROJ=1 BATCH=2048 UBATCH=512 bash /opt/iq3s/scripts/run_llama_sc117.sh >> /opt/iq3s/logs/llama.log 2>&1 < /dev/null &
    sleep 60
  fi
  sleep 30
done