#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== FINAL2 START $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=finaldet3 ALG=none MRR=16 \
 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
ffmpeg -version 2>&1 | head -1
/opt/sglang-venv/bin/python /opt/sglang_a100/multimodal_verify.py
echo "=== FINAL2 DONE $(date -u +%H:%M:%S) ==="
