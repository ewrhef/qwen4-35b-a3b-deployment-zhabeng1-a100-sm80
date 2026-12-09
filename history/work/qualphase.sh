#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== QUALPHASE START $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=finaldet2 ALG=none MRR=16 \
 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
/opt/sglang-venv/bin/python multimodal_verify.py
/opt/sglang-venv/bin/python run_quality_16.py /data/logs/quality_k2_sglang.json
/opt/sglang-venv/bin/python perf_probe2.py
echo "=== QUALPHASE DONE $(date -u +%H:%M:%S) ==="
