#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_DSA_FUSE_TOPK=false
EXTRA="--dsa-topk-backend torch --disable-flashinfer-autotune"
echo "=== C restart $(date -u +%H:%M:%S) ==="
TAG=k2det2a ALG=none EXTRA="$EXTRA" bash k2_restart.sh
python det_dump.py /data/logs/det_C.json
echo "=== D restart ==="
TAG=k2det2b ALG=none EXTRA="$EXTRA" bash k2_restart.sh
python det_dump.py /data/logs/det_D.json
echo "=== compare C vs D ==="
python det_cmp.py /data/logs/det_C.json /data/logs/det_D.json
echo "=== DONE $(date -u +%H:%M:%S) ==="
