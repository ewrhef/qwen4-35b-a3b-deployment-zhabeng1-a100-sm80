#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_ADMIN_API_KEY=profkey123
for R in A B; do
  echo "=== cold $R $(date -u +%H:%M:%S) ==="
  MODEL=/opt/models/qwen4-int8-loop2 TAG=det6$R ALG=none EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16" bash k2r.sh
  python det_dump.py /data/logs/det_D6$R.json
done
python det_cmp.py /data/logs/det_D6A.json /data/logs/det_D6B.json
echo "--- bench on B ---"
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag det6
echo "=== DET6 DONE $(date -u +%H:%M:%S) ==="
