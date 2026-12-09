#!/bin/bash
# Kill a target process group when cgroup anon exceeds LIMIT bytes. Leaves sshd/qapi/cloudflared alive.
# usage: mem_guard.sh <pgid> [limit_gib]
PGID=${1:?pgid}; LIM=${2:-7}
LIMB=$((LIM*1024*1024*1024))
LOG=/data/logs/mem_guard.log
while kill -0 "$PGID" 2>/dev/null; do
  a=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
  if [ "$a" -gt "$LIMB" ]; then
    echo "$(date -u +%H:%M:%S) GUARD_KILL anon=$a limit=$LIMB pgid=$PGID" >> "$LOG"
    kill -TERM -"$PGID" 2>/dev/null; sleep 2; kill -9 -"$PGID" 2>/dev/null
    exit 3
  fi
  sleep 1
done
exit 0
