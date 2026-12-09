set +e
for i in $(seq 1 30); do
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && { echo "READY $((i*8))s"; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED $((i*8))s"; break; }
  sleep 8
done
echo "health=$h"
nvidia-smi --query-gpu=memory.used,utilization.gpu,power.draw --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat; grep oom_kill /sys/fs/cgroup/memory.events
echo "=== kv/max tokens ==="; grep -E "max_total_num_tokens|KV Cache|Memory pool end|available_gpu_mem|Capture" /data/logs/sglang_k2.log | tail -12
echo "=== err ==="; grep -iE "error|traceback|out of memory|assert" /data/logs/sglang_k2.log | tail -8
echo "=== tail ==="; tail -6 /data/logs/sglang_k2.log
