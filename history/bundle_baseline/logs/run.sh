#!/bin/bash
# p8149_run.sh <tag> <mode> [mode...]
# Stops the production serve, starts the PR#8149 test engine, runs benchmarks,
# then ALWAYS restores the production engine and verifies readiness.
set -u
TAG=${1:-t}; shift || true
MODES=${*:-short}
NEWCFG=/opt/strata_qwen4_p8149.json
PRODCFG=/opt/strata_qwen4_mtp.json
NEWDIR=/opt/strata-src-p8149/terminal
PRODDIR=/opt/strata-src/terminal
PY=/opt/conda/bin/python
OUT=/data/logs/p8149_${TAG}.out
LOG=/data/logs/engine_child_p8149.log
: > "$OUT"

log(){ echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT"; }

stop_serve(){
  pkill -f "serve/server.py --engine strata --config /opt/strata_qwen4_" 2>/dev/null
  sleep 3
  pkill -9 -f "serve/server.py --engine strata --config /opt/strata_qwen4_" 2>/dev/null
  pkill -9 -f "/opt/strata-src-p8149/engine/build-p8149/strata" 2>/dev/null
  pkill -9 -f "^/opt/strata/strata" 2>/dev/null
  sleep 2
}

wait_ready(){ # $1 = tries (2s each)
  for i in $(seq 1 ${1:-90}); do
    if curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": *true'; then return 0; fi
    sleep 2
  done
  return 1
}

start_prod(){
  cd "$PRODDIR" || return 1
  setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup $PY serve/server.py \
    --engine strata --config "$PRODCFG" --host 127.0.0.1 --port 8080 --parallel 1 \
    >>/data/logs/engine_serve_restore.log 2>&1 </dev/null &
}

log "START tag=$TAG modes=$MODES"
log "pre: gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) anon=$(grep -m1 '^anon ' /sys/fs/cgroup/memory.stat | awk '{print $2}')"
stop_serve
log "stopped: gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"

cd "$NEWDIR" || { log "NEWDIR missing"; start_prod; exit 1; }
setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup $PY serve/server.py \
  --engine strata --config "$NEWCFG" --host 127.0.0.1 --port 8080 --parallel 1 \
  >>/data/logs/engine_serve_p8149.log 2>&1 </dev/null &
if wait_ready 120; then
  log "new_ready"
  curl -s -m 5 http://127.0.0.1:8080/health | head -c 400 >> "$OUT"; echo >> "$OUT"
  for m in $MODES; do
    log "bench $m"
    timeout 1800 $PY /data/logs/p8149_bench.py "$m" 2>&1 | tee -a "$OUT"
  done
  log "--- new engine prompt lines ---"
  grep -a "prompt .*read in\|generated .*tok/s" "$LOG" 2>/dev/null | tail -12 | tee -a "$OUT"
  log "--- new engine errors ---"
  grep -a -i "error\|non-finite\|abort" "$LOG" 2>/dev/null | tail -6 | tee -a "$OUT"
else
  log "new_NOT_ready"
  tail -20 /data/logs/engine_serve_p8149.log 2>/dev/null | tee -a "$OUT"
fi

stop_serve
log "test engine stopped, restoring production"
start_prod
if wait_ready 120; then log "prod_restored_ready"; else log "PROD_RESTORE_FAILED"; fi
log "final: $(curl -s -m 5 http://127.0.0.1:8080/health | head -c 300)"
log "post: gpu=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader) anon=$(grep -m1 '^anon ' /sys/fs/cgroup/memory.stat | awk '{print $2}') oom=$(grep -m1 oom_kill /sys/fs/cgroup/memory.events)"
log "DONE"
