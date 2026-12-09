#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
cd /opt/sglang_a100
echo "=== FINAL LOCK $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=final ALG=none MRR=16 \
  EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --enable-metrics" bash k2r.sh
grep -E "Mamba Cache is allocated|#tokens|max_running_requests" /data/logs/sglang_final.log | tail -3
python - <<PY
import json,urllib.request
print(json.dumps(json.load(urllib.request.urlopen("http://127.0.0.1:30000/get_server_info")),ensure_ascii=False)[:400])
PY
python bench.py --prefill 1024 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 8 16 --conc-ctx 8192 --conc-tokens 128 --tag final
echo "=== FINAL DONE $(date -u +%H:%M:%S) ==="
