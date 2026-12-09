#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_DSA_FUSE_TOPK=false
BASE="--dsa-topk-backend torch --disable-flashinfer-autotune --attention-backend triton"
echo "=== I1 triton-attn $(date -u +%H:%M:%S) ==="
TAG=k2det7a ALG=none EXTRA="$BASE" bash k2_restart.sh
python det_dump.py /data/logs/det_I1.json
echo "=== I2 restart ==="
TAG=k2det7b ALG=none EXTRA="$BASE" bash k2_restart.sh
python det_dump.py /data/logs/det_I2.json
echo "=== compare I1 vs I2 (triton attention) ==="
python det_cmp.py /data/logs/det_I1.json /data/logs/det_I2.json
echo "=== bench triton-attn ==="
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag k2det7
echo "=== DONE $(date -u +%H:%M:%S) ==="
