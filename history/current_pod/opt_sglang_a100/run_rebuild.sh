#!/bin/bash
# driver: start rebuild in its own session + memory guard on that pgid
setsid bash /opt/sglang_a100/rebuild.sh > /data/logs/rebuild_driver.log 2>&1 < /dev/null &
RG=$!
sleep 1
setsid bash /opt/sglang_a100/mem_guard.sh "$RG" 9 > /data/logs/rebuild_guard.log 2>&1 < /dev/null &
echo "rebuild_pgid=$RG guard=9GiB $(date -u +%H:%M:%S)"
