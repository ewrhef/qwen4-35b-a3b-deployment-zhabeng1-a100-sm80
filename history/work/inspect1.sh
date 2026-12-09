set +e
echo "=== PORTS ==="; ss -lntp | grep -E ':(8080|8081|18080|30000|22) '
echo "=== STRATA PROCS ==="; ps -ef | grep -E 'strata|qapi|serve/server|cloudflared' | grep -v grep | head -20
echo "=== GPU PROC DETAIL ==="; ps -o pid,ppid,stat,etime,rss,cmd -p 2046538 2>&1 | head -5
echo "=== PID NAMESPACE ==="; ls /proc/2046538 >/dev/null 2>&1 && echo "pid exists" || echo "pid GONE"
echo "=== GPU MARKET ==="; nvidia-smi | tail -25
echo "=== /opt/eng ==="; ls -la /opt/eng /opt/sglang_a100 2>/dev/null | head -40
echo "=== /opt/models ==="; du -sh /opt/models/* 2>/dev/null
echo "=== /data/control ==="; ls -R /data/control | head -60
echo "=== /data/logs ==="; ls -la /data/logs | tail -20
echo "=== cgroup events ==="; cat /sys/fs/cgroup/memory.events
