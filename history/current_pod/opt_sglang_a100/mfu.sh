#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_MOE_CONFIG_DIR=/data/control/moe_cfg
cd /opt/sglang_a100
echo "=== MFU RUN $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=mfu ALG=none MRR=16 \
  EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --enable-metrics --enable-mfu-metrics" bash k2r.sh
python bench.py --prefill 1024 4096 8192 --decode-ctx 4600 --decode 400 --tag mfu
curl -s localhost:30000/metrics > /data/logs/mfu_metrics_raw.txt
grep -aiE "mfu|flops|prefill" /data/logs/mfu_metrics_raw.txt | head -30
export SGLANG_NOOP_BATCH_INVARIANT=1
MODEL=/opt/models/qwen4-int8-loop2 TAG=finaldetB ALG=none MRR=16 \
  EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80" bash k2r.sh
echo "=== MFU+RESTORE DONE $(date -u +%H:%M:%S) ==="
