#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_DSA_FUSE_TOPK=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
BASE="--dsa-topk-backend torch --disable-flashinfer-autotune"
echo "=== H1 cublas-ws $(date -u +%H:%M:%S) ==="
TAG=k2det6a ALG=none EXTRA="$BASE" bash k2_restart.sh
python det_dump.py /data/logs/det_H1.json
echo "=== H2 restart ==="
TAG=k2det6b ALG=none EXTRA="$BASE" bash k2_restart.sh
python det_dump.py /data/logs/det_H2.json
echo "=== compare H1 vs H2 (cublas workspace pinned) ==="
python det_cmp.py /data/logs/det_H1.json /data/logs/det_H2.json
echo "=== bench cublas-ws ==="
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag k2det6
echo "=== DONE $(date -u +%H:%M:%S) ==="
