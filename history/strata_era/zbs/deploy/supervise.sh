#!/bin/bash
# Coder390 supervisor: keeps the DFlash2 server alive, restarts on crash.
LOG=/root/sglang_dflash_prod.log
cd /opt || exit 1
while true; do
  if ! pgrep -f "sglang.launch_server" >/dev/null; then
    echo "=== supervisor start $(date -u) ===" >> /root/supervise.log
    BS=20 MEMFRAC=0.94 MAMBASLOTS=104 MAMBASTRAT=extra_buffer REPLAY=0 \
      bash /root/run_w8a8_dflash.sh >> "$LOG" 2>&1
    echo "=== server exited $? $(date -u) ===" >> /root/supervise.log
    sleep 10
  else
    sleep 15
  fi
done
