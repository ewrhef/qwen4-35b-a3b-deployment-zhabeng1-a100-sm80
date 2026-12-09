#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
LOG=/data/logs/r4_driver.out
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
ok(){ curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health | grep -q 200; }
wait_health(){ for i in $(seq 1 240); do ok && { say "health OK"; return 0; }; sleep 5; done; say TIMEOUT; return 1; }
say "install new ops so"
cp -f /opt/qwen4_sm80_ops_v4.so /data/control/qwen4_sm80_ops_v4.so.bak.r4 2>/dev/null || true
cp -f /opt/qwen4_sm80_ops_v4_test.so /opt/qwen4_sm80_ops_v4.so
say "start main r4a"
ALG=none MF=0.93 CPP=8192 DET=1 TAG=r4a QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
say "KV: $(grep -o 'max_total_num_tokens[=: ]*[0-9]*' /data/logs/sglang_r4a.log | tail -1)"
say "perf probe"
$PY perf_probe2.py > /data/logs/perf_r4.json 2>/data/logs/perf_r4.err
say "perf rc=$?"; grep -E "bs1 rep|C16|C8|C4" /data/logs/perf_r4.json | head -8
say "quality16"
$PY run_quality_16.py > /data/logs/quality_r4.txt 2>&1
say "quality PASS=$(grep -c '^PASS' /data/logs/quality_r4.txt) FAIL=$(grep -c '^FAIL' /data/logs/quality_r4.txt)"
say "det cold1"
$PY det_dump_all.py /data/logs/det_r4_c1.json 2>&1 | tail -2
say "restart r4b"
ALG=none MF=0.93 CPP=8192 DET=1 TAG=r4b QWEN4_HC_SMALLM=1 bash serve_r3.sh
wait_health || exit 1
say "det cold2"
$PY det_dump_all.py /data/logs/det_r4_c2.json 2>&1 | tail -2
$PY det_cmp_all.py /data/logs/det_r4_c1.json /data/logs/det_r4_c2.json 2>&1 | tee -a $LOG
say DONE
