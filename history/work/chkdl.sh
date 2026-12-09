set +e
tail -20 /data/logs/fetch_v0228.log 2>/dev/null
echo "---"; ls -la /opt/dl 2>/dev/null
echo "---"; du -sh /opt/models/qwen4-strata 2>/dev/null
echo "---"; awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat; grep oom_kill /sys/fs/cgroup/memory.events
