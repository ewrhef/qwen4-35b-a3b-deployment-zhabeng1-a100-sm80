set +e
echo "=== BEFORE ==="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
# 精确按 pidfile + cmdline 匹配，避免自匹配
PIDF=/data/logs/sglang.pid
echo "pidfile=$(cat $PIDF 2>/dev/null)"
for p in 55273 55452 55453 55454 55828; do
  c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | head -c 120)
  echo "pid $p: $c"
done
echo "=== KILL ==="
kill -TERM 55273 55453 55454 2>/dev/null; sleep 6
for p in 55273 55453 55454 55828 55452; do kill -9 $p 2>/dev/null; done
sleep 3
rm -f $PIDF
echo "=== AFTER 10s ==="; sleep 7
ps -ef | grep -E 'sglang' | grep -v grep | head -5
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
grep -E 'oom_kill' /sys/fs/cgroup/memory.events
echo "=== PORTS ==="; (ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null) | head -10
echo "=== cloudflared alive? ==="; pgrep -af 'cloudflared tunnel' | head -3
