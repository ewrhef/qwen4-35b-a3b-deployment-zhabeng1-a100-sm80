#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_DSA_FUSE_TOPK=false
BASE="--dsa-topk-backend torch --disable-flashinfer-autotune"
echo "=== G1 radix-off $(date -u +%H:%M:%S) ==="
TAG=k2det5a ALG=none EXTRA="$BASE --disable-radix-cache" bash k2_restart.sh
python det_dump.py /data/logs/det_G1.json
echo "=== G2 restart ==="
TAG=k2det5b ALG=none EXTRA="$BASE --disable-radix-cache" bash k2_restart.sh
python det_dump.py /data/logs/det_G2.json
echo "=== compare G1 vs G2 (radix off) ==="
python det_cmp.py /data/logs/det_G1.json /data/logs/det_G2.json
echo "=== bench radix-off ==="
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag k2det5
echo "=== DONE $(date -u +%H:%M:%S) ==="
