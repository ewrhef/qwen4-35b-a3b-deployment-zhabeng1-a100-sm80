#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export MOE_DP4A_M1=1
export MOE_DP4A_CHECK=1
cd /opt/sglang_a100
echo "=== DP4A START $(date -u +%H:%M:%S) ==="
rm -f /data/logs/dp4a_check.log
MODEL=/opt/models/qwen4-int8-loop2 TAG=dp4a ALG=none MRR=16 \
 EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80 --disable-radix-cache --chunked-prefill-size 8192" bash k2r.sh
/opt/sglang-venv/bin/python - <<'PY'
import json, urllib.request
ids = list(range(100, 100 + 128))
req = urllib.request.Request("http://127.0.0.1:30000/generate",
    data=json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 6, "temperature": 0}}).encode(),
    headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req, timeout=600))["meta_info"].get("completion_tokens"))
PY
echo "--- dp4a_check.log summary (unique) ---"
sort /data/logs/dp4a_check.log 2>/dev/null | grep cos | awk -F'cos=' '{split($2,a," "); print a[1]}' | sort -n | head -3
echo "worst_lines:"; grep cos /data/logs/dp4a_check.log 2>/dev/null | sort -t= -k2 -n | head -3
echo "count:"; grep -c cos /data/logs/dp4a_check.log 2>/dev/null
echo "=== DP4A DONE $(date -u +%H:%M:%S) ==="
