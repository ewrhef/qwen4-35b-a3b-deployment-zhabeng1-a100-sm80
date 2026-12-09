#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
CFGDIR=/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0
for BASE in "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True" "E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down"; do
  /opt/sglang-venv/bin/python - "$CFGDIR/$BASE.json" <<'PY'
import json,sys
p=sys.argv[1]
d=json.load(open(p))
for k in d:
    m=int(k)
    if m==4096:
        d[k]={"BLOCK_SIZE_M":128,"BLOCK_SIZE_N":128,"BLOCK_SIZE_K":64,"GROUP_SIZE_M":1,"num_warps":8,"num_stages":4}
    elif m>=8192:
        d[k]={"BLOCK_SIZE_M":256,"BLOCK_SIZE_N":64,"BLOCK_SIZE_K":128,"GROUP_SIZE_M":1,"num_warps":8,"num_stages":3}
json.dump(d,open(p,"w"))
PY
done
cd /opt/sglang_a100
echo "=== FINAL4 START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  MODEL=/opt/models/qwen4-int8-loop2 TAG=f4${RUN} ALG=none MRR=16 \
   EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
  if [ "$RUN" = "A" ]; then
    /opt/sglang-venv/bin/python bench_prefill_exact.py 1024 4096 8192 32768
    /opt/sglang-venv/bin/python perf_probe2.py
  fi
  /opt/sglang-venv/bin/python det_dump_all.py /data/logs/det_F4D${RUN}.json
done
/opt/sglang-venv/bin/python det_cmp_all.py /data/logs/det_F4DA.json /data/logs/det_F4DB.json
echo "=== FINAL4 DONE $(date -u +%H:%M:%S) ==="
