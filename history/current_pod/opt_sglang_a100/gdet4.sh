#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== GDET4 START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  MODEL=/opt/models/qwen4-int8-loop2 TAG=gdet4${RUN} ALG=none MRR=16 \
   EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --dsa-topk-backend torch --triton-attention-num-kv-splits 1 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
  /opt/sglang-venv/bin/python det_dump_all.py /data/logs/det_G4${RUN}.json
  if [ "$RUN" = "B" ]; then /opt/sglang-venv/bin/python perf_probe.py; fi
done
/opt/sglang-venv/bin/python det_cmp_all.py /data/logs/det_G4A.json /data/logs/det_G4B.json
echo "=== GDET4 DONE $(date -u +%H:%M:%S) ==="
