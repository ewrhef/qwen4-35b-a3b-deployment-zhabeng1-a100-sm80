#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_ADMIN_API_KEY=profkey123
for R in A B; do
  echo "=== cold start $R $(date -u +%H:%M:%S) ==="
  MODEL=/opt/models/qwen4-int8-loop2 TAG=det5$R ALG=none EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16" bash k2r.sh
  grep -E "max_total_num_tokens" /data/logs/sglang_det5$R.log | tail -1
  python det_dump.py --tag D5$R
done
python det_cmp.py --a D5A --b D5B
echo "=== DET5 DONE $(date -u +%H:%M:%S) ==="
