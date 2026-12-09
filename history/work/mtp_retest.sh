#!/bin/bash
set -u
cd /opt/sglang_a100
LOG=/data/logs/mtp_retest.out
: > $LOG
say(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
wait_health(){ for i in $(seq 1 360); do if curl -s -m 3 http://127.0.0.1:30000/health | grep -q .; then say "health OK ($((i*5))s)"; return 0; fi; sleep 5; done; say "health TIMEOUT"; return 1; }
start(){ TAG=$1; ALG=EAGLE STEPS=3 DRAFT=4 MF=0.918 DET=1 TAG=$TAG QWEN4_HC_SMALLM=1 bash serve_r3.sh; }
say "=== round1 (cold1) ==="
start r3mtpdet1 ; wait_health || exit 1
say "KV1: $(grep -o 'max_total_num_tokens[=: ]*[0-9]*' /data/logs/sglang_r3mtpdet1.log | tail -1)"
python det_dump_all.py /data/logs/det_mtp_c1.json 2>&1 | tee -a $LOG
say "=== round2 (cold2) ==="
start r3mtpdet2 ; wait_health || exit 1
say "KV2: $(grep -o 'max_total_num_tokens[=: ]*[0-9]*' /data/logs/sglang_r3mtpdet2.log | tail -1)"
python det_dump_all.py /data/logs/det_mtp_c2.json 2>&1 | tee -a $LOG
python det_cmp_all.py /data/logs/det_mtp_c1.json /data/logs/det_mtp_c2.json 2>&1 | tee -a $LOG
say "=== quality16 on MTP ==="
python run_quality_16.py > /data/logs/quality_mtp.json 2>/data/logs/quality_mtp.err
say "quality rc=$?  tail:"; tail -c 500 /data/logs/quality_mtp.json | tee -a $LOG
say "DONE"
