#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_DSA_FUSE_TOPK=false
BASE="--dsa-topk-backend torch --disable-flashinfer-autotune"
echo "=== E1 deterministic-inference $(date -u +%H:%M:%S) ==="
TAG=k2det3a ALG=none EXTRA="$BASE --enable-deterministic-inference" bash k2_restart.sh
python det_dump.py /data/logs/det_E1.json
echo "=== E2 restart ==="
TAG=k2det3b ALG=none EXTRA="$BASE --enable-deterministic-inference" bash k2_restart.sh
python det_dump.py /data/logs/det_E2.json
echo "=== compare E1 vs E2 (deterministic-inference) ==="
python det_cmp.py /data/logs/det_E1.json /data/logs/det_E2.json
echo "=== F1 no-cuda-graph ==="
TAG=k2det4a ALG=none EXTRA="$BASE --disable-cuda-graph" bash k2_restart.sh
python det_dump.py /data/logs/det_F1.json
echo "=== F2 restart ==="
TAG=k2det4b ALG=none EXTRA="$BASE --disable-cuda-graph" bash k2_restart.sh
python det_dump.py /data/logs/det_F2.json
echo "=== compare F1 vs F2 (no graph) ==="
python det_cmp.py /data/logs/det_F1.json /data/logs/det_F2.json
echo "=== DONE $(date -u +%H:%M:%S) ==="
