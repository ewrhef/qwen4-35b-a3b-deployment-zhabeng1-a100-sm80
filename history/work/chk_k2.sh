set +e
h=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health); echo "health=$h"
pgrep -af 'python -m sglang[.]launch_server' | head -2
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events
echo "=== log tail ==="; tail -15 /data/logs/sglang_k2.log
echo "=== markers ==="; grep -E "expanded .* virtual layers|QSA layers|max_total_num_tokens|KV Cache is allocated|Error|Traceback|unrecognized" /data/logs/sglang_k2.log | tail -12
