#!/bin/bash
set -u
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
cp /opt/qwen4_sm80_ops_v4.so /data/control/qwen4_sm80_ops_v4.so.bak.mm 2>/dev/null
/usr/local/cuda-12.8/bin/nvcc -O3 --use_fast_math -arch=sm_80 -shared -Xcompiler -fPIC -o /opt/qwen4_sm80_ops_v4.so /opt/sglang_a100/qwen4_sm80_ops_v4.cu -lcudart 2>&1 | grep -E "error" | head -5
nm -D /opt/qwen4_sm80_ops_v4.so | grep bf16_gemv_m1 || echo NO_SYMBOL
ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=r8a QWEN4_HC_SMALLM=1 bash serve_r3.sh
for i in $(seq 1 200); do c=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health 2>/dev/null); [ "$c" = "200" ] && { echo "health OK"; break; }; sleep 5; done
grep "torch.mm -> bf16_gemv" /data/logs/sglang_r8a.log | tail -1
$PY perf_probe2.py > /data/logs/perf_r8a.json 2>&1
grep -E "bs1 rep|C16" /data/logs/perf_r8a.json
$PY run_quality_16.py > /data/logs/quality_r8a.txt 2>&1
echo "quality PASS=$(grep -c '^PASS' /data/logs/quality_r8a.txt) FAIL=$(grep -c '^FAIL' /data/logs/quality_r8a.txt)"
echo R8_DONE
