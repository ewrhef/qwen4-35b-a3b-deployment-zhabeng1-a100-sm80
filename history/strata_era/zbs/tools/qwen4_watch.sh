#!/bin/bash
# 每 10 分钟检测一次；只有真正命中才退出并唤醒（NO_HIT 时静默继续）
END=$(( $(date +%s) + 86400 ))   # 最长守 24 小时
while [ "$(date +%s)" -lt "$END" ]; do
  OUT=$(bash /home/<USER>/zbs/tools/qwen4_check.sh 2>&1)
  echo "[$(date +%H:%M)] $(echo "$OUT" | tr '\n' ' ')" >> /tmp/qwen4_watch.log
  if echo "$OUT" | grep -qE '^HIT'; then
    echo "=== RELEASE_DETECTED $(date) ==="
    echo "$OUT"
    exit 0
  fi
  sleep 600
done
echo "=== WATCH_TIMEOUT_24H ==="
