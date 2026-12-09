#!/bin/bash
# Boot the SC117 IQ3_S stack from /opt. Does not download the 55GB model.
set -u
M=/opt/models/qwen3.8-flash-iq3s-sc117/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf
B=/opt/iq3s/bin/llama-server
Q=/opt/iq3s/qapi/qapi_zh_new
[ -s "$M" ] || { echo "missing model: $M"; exit 1; }
[ -x "$B" ] || { echo "missing llama-server: $B"; exit 1; }
[ -x "$Q" ] || { echo "missing qapi: $Q"; exit 1; }
if ! ss -lnt 2>/dev/null | grep -q ":8000 "; then
  setsid nohup env LLAMA_BIN="$B" CTX=524288 SLOTS=4 UNIFIED=1 MTP=1 DRAFT=4 KVQ=0 MMPROJ=1 BATCH=2048 UBATCH=512 bash /opt/iq3s/scripts/run_llama_sc117.sh >> /opt/iq3s/logs/llama.log 2>&1 < /dev/null &
  for i in $(seq 1 120); do ss -lnt 2>/dev/null | grep -q ":8000 " && break; sleep 2; done
fi
if ! ss -lnt 2>/dev/null | grep -q ":18080 "; then
  setsid nohup env CTX=524288 SLOTS=4 bash /opt/iq3s/scripts/run_qapi_sc117.sh >> /opt/iq3s/logs/qapi.log 2>&1 < /dev/null &
fi
pgrep -f "[w]atchdog_guard_sc117.sh" >/dev/null || setsid nohup bash /opt/iq3s/scripts/watchdog_guard_sc117.sh >> /opt/iq3s/logs/watchdog.log 2>&1 < /dev/null &
echo "boot done $(date -u +%FT%TZ)"