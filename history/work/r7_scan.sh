#!/bin/bash
cd /opt/sglang_a100
QWEN4_FAST_INT8_DEBUG=1 ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=r7a QWEN4_HC_SMALLM=1 bash serve_r3.sh
for i in $(seq 1 200); do c=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health); [ "$c" = "200" ] && { echo "health OK"; break; }; sleep 5; done
grep "[bf16-scan]" /data/logs/sglang_r7a.log | head -60
grep "quantized" /data/logs/sglang_r7a.log | tail -1
