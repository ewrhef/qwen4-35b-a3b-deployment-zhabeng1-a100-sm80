#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
echo "=== A run $(date -u +%H:%M:%S) ==="
python det_dump.py /data/logs/det_A.json
echo "=== restart B ==="
SGLANG_DSA_FUSE_TOPK=false TAG=k2det1b ALG=none EXTRA="--dsa-topk-backend torch" bash k2_restart.sh
echo "=== B run ==="
python det_dump.py /data/logs/det_B.json
echo "=== compare ==="
python det_cmp.py /data/logs/det_A.json /data/logs/det_B.json
echo "=== bench ==="
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag k2det1
echo "=== DONE $(date -u +%H:%M:%S) ==="
