#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_MOE_CONFIG_FORCE=1
CFGDIR=/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0
cd /opt/sglang_a100
echo "=== TIERSCAN START $(date -u +%H:%M:%S) ==="
for CAND in "256 64 128 8" "128 64 128 8" "256 128 64 8" "128 128 64 8"; do
  set -- $CAND
  BM=$1; BN=$2; BK=$3; W=$4
  for BASE in "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True" "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down"; do
    /opt/sglang-venv/bin/python - "$CFGDIR/$BASE.json" "$BM" "$BN" "$BK" "$W" <<'PY'
import json,sys
p,bm,bn,bk,w=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
d=json.load(open(p))
for k in d:
    if int(k)>=256:
        d[k]={"BLOCK_SIZE_M":bm,"BLOCK_SIZE_N":bn,"BLOCK_SIZE_K":bk,"GROUP_SIZE_M":1,"num_warps":w,"num_stages":3}
json.dump(d,open(p,"w"))
PY
  done
  TAG=tier${BM}_${BN}_${BK}_${W}
  MODEL=/opt/models/qwen4-int8-loop2 TAG=$TAG ALG=none MRR=16 \
   EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80" bash k2r.sh
  PREFILL_OUT=/data/logs/prefill_${TAG}.json /opt/sglang-venv/bin/python bench_prefill_exact.py 4096 8192 16384
done
echo "=== TIERSCAN DONE $(date -u +%H:%M:%S) ==="
