#!/bin/bash
# keep SM at max only while qapi has no inflight request; never touches engine
export LD_LIBRARY_PATH=/opt/cuda-local/lib64
while true; do
  inflight=$(curl -s -m 2 http://127.0.0.1:18080/readyz 2>/dev/null | grep -o '"inflight":[0-9]*' | cut -d: -f2)
  if [ "${inflight:-0}" -gt 0 ]; then
    pkill -x gpu_spin 2>/dev/null || true
  else
    pgrep -x gpu_spin >/dev/null || (cd /opt/gpu_warm && setsid nohup ./gpu_spin >/dev/null 2>&1 </dev/null &)
  fi
  sleep 0.2
done
