#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export MOE_DP4A_M1=1
cd /opt/sglang_a100
echo "=== DP4AP START $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=dp4ap ALG=none MRR=16 \
 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
/opt/sglang-venv/bin/python perf_probe2.py
/opt/sglang-venv/bin/python det_dump_all.py /data/logs/det_DPA.json
echo "=== DP4AP DONE $(date -u +%H:%M:%S) ==="
