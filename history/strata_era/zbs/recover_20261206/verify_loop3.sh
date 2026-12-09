#!/bin/bash
set -u
echo "=== procs ==="; pgrep -af "serve/serve[r].py|/opt/strata/strat[a]" | head -5
echo "=== health ==="; curl -s -m 8 http://127.0.0.1:8080/health; echo
echo "=== status ==="; curl -s -m 8 http://127.0.0.1:8080/v1/status | head -c 600; echo
echo "=== loop line ==="; grep -a "loop adapter loaded" /data/logs/engine_child.log 2>/dev/null | tail -1
echo "=== gpu ==="; nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== mem ==="; awk '/^(anon|file) /{print}' /sys/fs/cgroup/memory.stat; grep oom_kill /sys/fs/cgroup/memory.events
