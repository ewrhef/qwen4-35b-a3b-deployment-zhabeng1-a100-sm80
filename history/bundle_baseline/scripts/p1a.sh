#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
bash stop_all.sh
echo "=== M1: loop2 + mamba bf16 $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=m1a ALG=none EXTRA="--mamba-ssm-dtype bfloat16 --enable-metrics" bash k2r.sh
python bench.py --prefill 4096 8192 --decode-ctx 4600 --decode 400 --conc 4 16 --conc-ctx 8192 --conc-tokens 200 --tag m1a
echo "=== DONE $(date -u +%H:%M:%S) ==="
