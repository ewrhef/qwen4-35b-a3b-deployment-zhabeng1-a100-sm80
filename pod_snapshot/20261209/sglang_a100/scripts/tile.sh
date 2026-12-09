#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_MOE_CONFIG_DIR=/data/control/moe_cfg
cd /opt/sglang_a100
echo "=== TILE $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=tile ALG=none MRR=16 \
  EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80" bash k2r.sh
grep -c "E=256,N=" /data/logs/sglang_tile.log
python - <<PY
import json,urllib.request,time
B="http://127.0.0.1:30000"
for n in (400, 2200):
    d={"model":"qwen4","messages":[{"role":"user","content":"warmup "*300}],"max_tokens":n,"temperature":0}
    urllib.request.urlopen(urllib.request.Request(B+"/v1/chat/completions",data=json.dumps(d).encode(),headers={"Content-Type":"application/json"}),timeout=900).read()
print("warmed",flush=True)
PY
python bench.py --prefill 1024 4096 8192 --decode-ctx 4600 --decode 400 --tag tile2
echo "=== TILE DONE $(date -u +%H:%M:%S) ==="
