#!/bin/bash
set -u
B=/opt/src/Strata-kvgrow/build-sm80/strata
BPID=$(cat /opt/strata/logs/build_kvgrow.pid 2>/dev/null || true)
LOG=/opt/strata/logs/kvgrow_test.log
REP=/opt/strata/logs/kvgrow_test_report.txt
STOPPED=0
RESTORED=0
restore() {
  [ "$STOPPED" = 1 ] || return 0
  [ "$RESTORED" = 1 ] && return 0
  RESTORED=1
  {
    echo "RESTORE_START $(date -u)" >> "$REP"
    kill $(cat /opt/strata/logs/serve_strata.pid 2>/dev/null) $(cat /data/logs/qapi_strata.pid 2>/dev/null) 2>/dev/null
    sleep 8
    CFG=/data/tools/strata_kit/strata-sc117-batch4.json BUILD=/opt/strata/build-sm80 setsid nohup bash /data/tools/strata_kit/run_strata_max.sh >> /opt/strata/logs/serve_restore_outer.log 2>&1 </dev/null &
    for i in $(seq 1 180); do ss -lntH 2>/dev/null | grep -q ':8000 ' && break; sleep 2; done
    bash /data/tools/strata_kit/start_qapi_batch4.sh >> "$LOG" 2>&1
    curl -sS -m 5 http://127.0.0.1:8000/v1/status >> "$REP" 2>&1
    echo "RESTORED $(date -u)" >> "$REP"
  } >> "$LOG" 2>&1
}
trap 'restore' EXIT INT TERM
echo "test start $(date -u)" > "$REP"
if [ -n "$BPID" ]; then while kill -0 "$BPID" 2>/dev/null; do sleep 15; done; fi
if [ ! -x "$B" ]; then echo "BUILD_FAIL no binary" >> "$REP"; exit 0; fi
if ! /usr/local/cuda/bin/cuobjdump --list-elf "$B" 2>/dev/null | grep -q sm_80; then echo "NO_SM80" >> "$REP"; exit 0; fi
echo "BUILD_OK" >> "$REP"
# stop production
kill $(cat /opt/strata/logs/serve_strata.pid 2>/dev/null) $(cat /data/logs/qapi_strata.pid 2>/dev/null) 2>/dev/null
STOPPED=1
sleep 8
# start experimental
CFG=/data/tools/strata_kit/strata-sc117-kvgrow.json BUILD=/opt/src/Strata-kvgrow/build-sm80 setsid nohup bash /data/tools/strata_kit/run_strata_max.sh >> /opt/strata/logs/serve_kvgrow_outer.log 2>&1 </dev/null &
echo "EXP_START $(date -u)" >> "$REP"
for i in $(seq 1 180); do ss -lntH 2>/dev/null | grep -q ':8000 ' && break; sleep 2; done
if ! ss -lntH 2>/dev/null | grep -q ':8000 '; then
  echo "EXP_START_FAIL" >> "$REP"
  tail -40 /opt/strata/logs/serve_strata.log >> "$REP" 2>&1
  exit 0
fi
curl -sS -m 8 http://127.0.0.1:8000/health >> "$REP" 2>&1
curl -sS -m 8 http://127.0.0.1:8000/metrics >> "$REP" 2>&1
grep -E 'kv-grow|elastic K/V|batch_slots|short of GPU|no VRAM' /opt/strata/logs/serve.log | tail -25 >> "$REP" 2>&1
# 4x100K concurrency
timeout 900 /opt/strata/venv/bin/python /data/tools/strata_kit/concurrency_100k.py http://127.0.0.1:8000 >> "$REP" 2>&1
echo "TEST_RC=$?" >> "$REP"
cat /sys/fs/cgroup/memory.current >> "$REP" 2>&1
grep oom_kill /sys/fs/cgroup/memory.events >> "$REP" 2>&1
# stop experimental, then restore
kill $(cat /opt/strata/logs/serve_strata.pid 2>/dev/null) 2>/dev/null
sleep 6
restore
trap - EXIT INT TERM
echo "DONE $(date -u)" >> "$REP"
