#!/bin/bash
# Whittle-Qwen-3.8-45B-A3B 高性能部署（严格按 vLLM 官方 recipes 参数）
# 用途：A100 80GB 单卡，作者原始 config 不改
set -u
LOG=/data/logs
mkdir -p $LOG
M=${M:-/opt/models/whittle45-bf16}
PORT=${PORT:-8001}
VENV=${VENV:-/opt/venv-v32}

echo "=== 1. 停旧服务 ==="
ps -eo pid,cmd | grep -E '[v]llm.entrypoints|[l]lama-server|[s]glang.launch' | awk '{print $1}' | xargs -r kill -9
sleep 3
nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "=== 2. 启动（官方参数 + PLE host offload）==="
setsid nohup $VENV/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$M" \
  --served-model-name whittle45 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.88 \
  --max-num-seqs 256 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --moe-backend triton \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  --engram-config '{"cpu_offload":true}' \
  --trust-remote-code \
  --host 0.0.0.0 --port $PORT > $LOG/v45_run.log 2>&1 </dev/null &

echo "等待就绪（最多 12 分钟）..."
for i in $(seq 1 144); do
  sleep 5
  if ss -lnt 2>/dev/null | grep -q ":$PORT"; then echo "READY after $((i*5))s"; break; fi
  if grep -qE 'Engine core initialization failed|OSError: |RuntimeError: ' $LOG/v45_run.log 2>/dev/null; then
    echo "FAILED:"; grep -aE 'Error|error:' $LOG/v45_run.log | tail -5; exit 1
  fi
done

echo "=== 3. 基准 ==="
python3 - <<'PY' 2>&1 | tee -a /data/logs/v45_bench.log
import json,time,urllib.request
B='http://127.0.0.1:8001'
def gen(p,mt=256):
    body={'model':'whittle45','prompt':p,'max_tokens':mt,'temperature':0}
    r=urllib.request.Request(B+'/v1/completions',data=json.dumps(body).encode(),
                             headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=900)); dt=time.time()-t0
    u=d.get('usage',{}); n=u.get('completion_tokens',mt)
    return dt,n,n/dt
gen('预热',8)
for p,label,mt in [('写一个快速排序实现，带注释','代码',256),('用一句话解释光速','短问',128)]:
    dt,n,tps=gen(p,mt)
    print(' %-3s %.2fs %4d tok → %.1f tok/s' % (label,dt,n,tps))
PY

echo "=== 4. 结果 ==="
tail -5 /data/logs/v45_bench.log 2>/dev/null
echo DONE
