#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_NOOP_BATCH_INVARIANT=1
cd /opt/sglang_a100
echo "=== FD4 START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  MODEL=/opt/models/qwen4-int8-loop2 TAG=fd4${RUN} ALG=none MRR=16 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --chunked-prefill-size 8192" bash k2r.sh
  python det_dump4k.py /data/logs/det_F4${RUN}.json
done
python det_cmp.py /data/logs/det_F4A.json /data/logs/det_F4B.json
echo "=== FD4 DONE $(date -u +%H:%M:%S) ==="
