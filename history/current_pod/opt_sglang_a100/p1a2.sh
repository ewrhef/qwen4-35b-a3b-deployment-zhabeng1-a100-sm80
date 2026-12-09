#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
echo "=== M1b: mamba bf16 + 80 slots + MRR16 $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=m1b ALG=none EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16 --enable-metrics" bash k2r.sh
grep -E "Mamba Cache is allocated|max_total_num_tokens" /data/logs/sglang_m1b.log | tail -3
echo "--- warmup (JIT) ---"
python - <<PY
import json,urllib.request,time
B="http://127.0.0.1:30000"
for n in (40, 900, 2200):
    d={"model":"qwen4","messages":[{"role":"user","content":"warmup "*300}],"max_tokens":n,"temperature":0}
    t=time.time()
    urllib.request.urlopen(urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(d).encode(),headers={"Content-Type":"application/json"}),timeout=900).read()
    print("warm n=%d %.1fs"%(n,time.time()-t),flush=True)
PY
echo "--- bench ---"
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag m1b
echo "=== DONE $(date -u +%H:%M:%S) ==="
