#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
rm -f /tmp/moe_force.json
echo "=== restart $(date -u +%H:%M:%S) ==="
TAG=moe1 ALG=none EXTRA="--enable-metrics" bash k2_restart.sh
python - <<PY
import json,urllib.request
d={"model":"qwen4","messages":[{"role":"user","content":"warm up "*200}],"max_tokens":40,"temperature":0}
urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:30000/v1/chat/completions",data=json.dumps(d).encode(),headers={"Content-Type":"application/json"}),timeout=600).read()
print("warmup ok")
PY
run() {
  name=$1; cfg=$2
  if [ "$cfg" = "none" ]; then rm -f /tmp/moe_force.json; else echo "$cfg" > /tmp/moe_force.json; fi
  echo "--- $name : $cfg"
  python bench.py --decode-ctx 2600 --decode 300 --tag "moe_$name" 2>&1 | grep -E "^DECODE|^GPU"
}
run base none
run A "{\"BLOCK_SIZE_M\":16,\"BLOCK_SIZE_N\":64,\"BLOCK_SIZE_K\":64,\"GROUP_SIZE_M\":1,\"num_warps\":4,\"num_stages\":3}"
run B "{\"BLOCK_SIZE_M\":16,\"BLOCK_SIZE_N\":32,\"BLOCK_SIZE_K\":128,\"GROUP_SIZE_M\":1,\"num_warps\":4,\"num_stages\":4}"
run C "{\"BLOCK_SIZE_M\":32,\"BLOCK_SIZE_N\":64,\"BLOCK_SIZE_K\":64,\"GROUP_SIZE_M\":1,\"num_warps\":8,\"num_stages\":4}"
run D "{\"BLOCK_SIZE_M\":64,\"BLOCK_SIZE_N\":32,\"BLOCK_SIZE_K\":128,\"GROUP_SIZE_M\":1,\"num_warps\":4,\"num_stages\":3}"
run E "{\"BLOCK_SIZE_M\":16,\"BLOCK_SIZE_N\":128,\"BLOCK_SIZE_K\":64,\"GROUP_SIZE_M\":1,\"num_warps\":8,\"num_stages\":4}"
rm -f /tmp/moe_force.json
echo "--- base again"
python bench.py --decode-ctx 2600 --decode 300 --tag moe_base2 2>&1 | grep -E "^DECODE|^GPU"
echo "=== DONE $(date -u +%H:%M:%S) ==="
