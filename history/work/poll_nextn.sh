set +e
h=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health); echo "health=$h"
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat; grep oom_kill /sys/fs/cgroup/memory.events
echo "=== errors ==="; grep -iE "error|traceback|assert" /data/logs/sglang_nextn.log | tail -6
echo "=== spec ==="; grep -iE "speculative|accept|draft|max_total" /data/logs/sglang_nextn.log | tail -8
echo "=== tail ==="; tail -4 /data/logs/sglang_nextn.log
