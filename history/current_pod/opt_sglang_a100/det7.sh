#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export PYTHONPATH=/opt/sglang_a100/detpatch
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for R in A B; do
  echo "=== cold $R $(date -u +%H:%M:%S) ==="
  MODEL=/opt/models/qwen4-int8-loop2 TAG=det7$R ALG=none EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --max-running-requests 16" bash k2r.sh
  python det_dump.py /data/logs/det_D7$R.json
done
python det_cmp.py /data/logs/det_D7A.json /data/logs/det_D7B.json
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag det7
echo "=== DET7 DONE $(date -u +%H:%M:%S) ==="
