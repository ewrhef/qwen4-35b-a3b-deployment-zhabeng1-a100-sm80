#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== FASTPHASE START $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=fastp1 ALG=none MRR=16 \
 EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80" bash k2r.sh
/opt/sglang-venv/bin/python perf_probe.py
/opt/sglang-venv/bin/python bench_prefill_exact.py 1024 4096 8192 32768 90000
echo "=== FASTPHASE DONE $(date -u +%H:%M:%S) ==="
