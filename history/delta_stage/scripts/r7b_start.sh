#!/bin/bash
cd /opt/sglang_a100
ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=r7b QWEN4_HC_SMALLM=1 bash serve_r3.sh
for i in $(seq 1 200); do c=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health 2>/dev/null); [ "$c" = "200" ] && { echo "health OK"; break; }; sleep 5; done
nvidia-smi --query-gpu=name,serial,uuid --format=csv,noheader
