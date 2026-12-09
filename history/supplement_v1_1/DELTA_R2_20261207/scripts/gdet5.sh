#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
CFGDIR=/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0
mkdir -p $CFGDIR
cp /data/control/moe_cfg/configs/triton_3_8_0/*.json $CFGDIR/
ls $CFGDIR | wc -l
cd /opt/sglang_a100
echo "=== GDET5 START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  MODEL=/opt/models/qwen4-int8-loop2 TAG=gdet5${RUN} ALG=none MRR=16 \
   EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --dsa-topk-backend torch --triton-attention-num-kv-splits 1 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
  /opt/sglang-venv/bin/python det_dump_all.py /data/logs/det_G5${RUN}.json
  if [ "$RUN" = "A" ]; then /opt/sglang-venv/bin/python perf_probe.py; fi
done
/opt/sglang-venv/bin/python det_cmp_all.py /data/logs/det_G5A.json /data/logs/det_G5B.json
echo "=== GDET5 DONE $(date -u +%H:%M:%S) ==="
