#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
cd /opt/sglang_a100
for R in A B; do
  echo "=== cold $R $(date -u +%H:%M:%S) ==="
  MODEL=/opt/models/qwen4-int8-loop2 TAG=det11$R ALG=none MRR=16 \
    EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --sampling-backend pytorch --attention-backend triton" bash k2r.sh
  python det_dump.py /data/logs/det_D11$R.json
done
python det_cmp.py /data/logs/det_D11A.json /data/logs/det_D11B.json
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag det11
echo "=== DET11 DONE $(date -u +%H:%M:%S) ==="
