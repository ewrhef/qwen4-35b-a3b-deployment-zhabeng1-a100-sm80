#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
cd /opt/sglang_a100
echo "=== GTEST $(date -u +%H:%M:%S) ==="
MODEL=/opt/models/qwen4-int8-loop2 TAG=gtest ALG=none MRR=16 \
 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --dsa-topk-backend torch --triton-attention-num-kv-splits 1 --chunked-prefill-size 8192" bash k2r.sh
python det_dump4k_flush.py /data/logs/det_G1.json
python - <<PY
import json
d=json.load(open("/data/logs/det_G1.json"))["n4500"]
r=d["runs"]
print("ptok",d["prompt_tokens"])
print("run0 vs run1 ids equal:", r[0]["ids"]==r[1]["ids"])
print("run0 vs run2 ids equal:", r[0]["ids"]==r[2]["ids"])
print("first3",[x for x in r[0]["ids"][:3]],[x for x in r[1]["ids"][:3]])
PY
echo "=== GTEST DONE $(date -u +%H:%M:%S) ==="
