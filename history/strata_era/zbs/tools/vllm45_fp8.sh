#!/bin/bash
# vLLM 0.32 + 我们自产的 FP8 checkpoint（Whittle-45B-A3B）
# 参数严格对齐官方 recipes.vllm.ai/Qwen/Qwen3.8-Flash-Next
set -u
LOG=/data/logs; mkdir -p $LOG
M=${M:-/opt/models/w45-fp8}
PORT=${PORT:-8001}
CTX=${CTX:-16384}
GPUUTIL=${GPUUTIL:-0.88}

echo "=== 显存/内存基线 ==="
nvidia-smi --query-gpu=memory.used --format=csv,noheader
awk '/^anon /{print "anon MB:", int($2/1048576)}' /sys/fs/cgroup/memory.stat

echo "=== 清理 =="
pkill -x llama-server 2>/dev/null; sleep 1
pkill -f 'vllm.entrypoints' 2>/dev/null; sleep 2

echo "=== 启动 vLLM（CUDA Graph 默认开启）==="
setsid nohup /opt/venv-v32/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$M" \
  --served-model-name whittle45 \
  --quantization fp8 \
  --tensor-parallel-size 1 \
  --max-model-len "$CTX" \
  --gpu-memory-utilization "$GPUUTIL" \
  --max-num-seqs 128 \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --trust-remote-code \
  --host 0.0.0.0 --port "$PORT" > $LOG/vllm45.log 2>&1 < /dev/null &

echo "等待就绪（最多 15 分钟）..."
for i in $(seq 1 180); do
  sleep 5
  ss -lnt 2>/dev/null | grep -q ":$PORT" && { echo "READY after $((i*5))s"; break; }
  if grep -qE 'Engine core initialization failed|ValueError|RuntimeError: ' $LOG/vllm45.log 2>/dev/null; then
    echo "FAILED:"; grep -aE 'Error|error:' $LOG/vllm45.log | tail -8; exit 1
  fi
done

echo "=== 基准 ==="
python3 - <<'PY' 2>&1 | tee -a /data/logs/vllm45_bench.log
import json, time, urllib.request, concurrent.futures as cf
B = 'http://127.0.0.1:8001'
def gen(p, mt=256):
    body = {'model': 'whittle45', 'prompt': p, 'max_tokens': mt, 'temperature': 0}
    r = urllib.request.Request(B + '/v1/completions', data=json.dumps(body).encode(),
                               headers={'Content-Type': 'application/json'})
    t0 = time.time(); d = json.load(urllib.request.urlopen(r, timeout=900)); dt = time.time() - t0
    n = d.get('usage', {}).get('completion_tokens', mt)
    return dt, n, n / dt
gen('预热', 8)
dt, n, tps = gen('写一个完整的 Python 快速排序实现，带详细注释', 256)
print('单流解码: %.1f tok/s (%.2fs, %d tok)' % (tps, dt, n))
for c in (8, 16, 32):
    t0 = time.time()
    with cf.ThreadPoolExecutor(c) as ex:
        ns = list(ex.map(lambda i: gen('用 Python 写 LRU 缓存 %d' % i, 128)[1], range(c)))
    el = time.time() - t0
    print('并发%-3d 聚合 %.1f tok/s (%d tok / %.2fs)' % (c, sum(ns)/el, sum(ns), el))
PY
echo DONE
