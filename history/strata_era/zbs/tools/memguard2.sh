#!/bin/bash
# 通用内存护栏 v2：监控 cgroup anon，超阈值前先杀"重进程"，绝不让内核 OOM 掉整个容器
# 用法: setsid bash /data/scripts/memguard2.sh [上限MB] [检查间隔秒]
LIMIT=${1:-16383}
INTERVAL=${2:-1}
LOG=/data/logs/memguard2.log
SELF=$$
PROTECT="memguard|nxec|cloudflared|sshd|bash -lc|/sbin/init"

echo "[$(date +%H:%M:%S)] guard2 start limit=${LIMIT}MB interval=${INTERVAL}s pid=$SELF" >> $LOG

while true; do
  ANON=$(awk '/^anon /{print int($2/1048576)}' /sys/fs/cgroup/memory.stat 2>/dev/null)
  [ -z "$ANON" ] && ANON=0

  if [ "$ANON" -gt "$LIMIT" ]; then
    echo "[$(date +%H:%M:%S)] ANON=${ANON}MB > ${LIMIT}MB —— 记录 Top5 后清理" >> $LOG
    ps -eo pid,rss,comm,args --sort=-rss | head -6 >> $LOG
    # 从大到小杀，跳过受保护进程和自身
    for pid in $(ps -eo pid,rss,args --sort=-rss | awk 'NR>1 && $2>400000 {print $1}'); do
      [ "$pid" = "$SELF" ] && continue
      CMD=$(ps -o args= -p "$pid" 2>/dev/null)
      echo "$CMD" | grep -qE "$PROTECT" && continue
      echo "[$(date +%H:%M:%S)] kill $pid ($(ps -o rss= -p $pid 2>/dev/null)KB) $CMD" >> $LOG
      kill -9 "$pid" 2>/dev/null
      break
    done
    sleep 3
    echo "[$(date +%H:%M:%S)] anon now $(awk '/^anon /{print int($2/1048576)}' /sys/fs/cgroup/memory.stat)MB" >> $LOG
  fi
  sleep "$INTERVAL"
done
