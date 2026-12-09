#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
echo "=== quantize $(date -u +%H:%M:%S) ==="
python quant_dense_int8.py 2>&1 | tail -30
echo "=== start d8 $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2-d8 TAG=d8 ALG=none EXTRA="--enable-metrics --enable-mfu-metrics" bash k2r.sh
echo "=== bench d8 ==="
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag d8
echo "=== DONE $(date -u +%H:%M:%S) ==="
