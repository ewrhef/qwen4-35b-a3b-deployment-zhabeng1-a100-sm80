#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== GDET2 START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  MODEL=/opt/models/qwen4-int8-loop2 TAG=gdet2${RUN} ALG=none MRR=16 \
   EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --dsa-topk-backend torch --triton-attention-num-kv-splits 1 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
  /opt/sglang-venv/bin/python det_dump4k.py /data/logs/det_G2${RUN}.json
done
/opt/sglang-venv/bin/python det_cmp.py /data/logs/det_G2A.json /data/logs/det_G2B.json
echo "=== GDET2 DONE $(date -u +%H:%M:%S) ==="
