#!/bin/bash
cd /opt/sglang_a100
PY=/opt/sglang-venv/bin/python
# 1) revert tier list
$PY - <<'PY'
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
s=s.replace('    "qkv_proj",\n    "index_qk_proj",\n','    "qkv_proj",\n',1)
open(P,"w").write(s)
import py_compile; py_compile.compile(P,doraise=True)
print("index_qk reverted")
PY
# 2) restart main config
ADMIN=0 MF=0.93 CPP=8192 DET=1 TAG=r5d QWEN4_HC_SMALLM=1 bash serve_r3.sh
for i in $(seq 1 200); do c=$(curl -s -o /dev/null -m 3 -w "%{http_code}" http://127.0.0.1:30000/health); [ "$c" = "200" ] && { echo "health OK"; break; }; sleep 5; done
$PY perf_probe2.py > /data/logs/perf_r5d.json 2>&1
grep -E "bs1 rep|C16" /data/logs/perf_r5d.json
echo REVERT_DONE
