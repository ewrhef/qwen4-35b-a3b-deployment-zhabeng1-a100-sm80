#!/bin/bash
# 自测：用假引擎验证 bench.py 的量测逻辑（tok/s、TTFT、JSON 输出）
set -u
cd "$(dirname "$0")"
pkill -f 'mock_upstream.py 18000' 2>/dev/null
pkill -f 'qapi_zh.linux-amd64 -listen 127.0.0.1:18080' 2>/dev/null
sleep 1
setsid nohup python3 ../mock_upstream.py 18000 > /tmp/mock_b.out 2>&1 < /dev/null &
sleep 2
setsid nohup /home/<USER>/zbs/handover/kit/qapi_zh.linux-amd64 -listen 127.0.0.1:18080 -upstream http://127.0.0.1:18000 -model coder390 -context-length 524288 -max-slots 1 -gzip-sse on -pool-guard -idle-warmup=false > /tmp/qapi_b.out 2>&1 < /dev/null &
for i in $(seq 1 20); do ss -lntH 2>/dev/null | grep -q ':18080 ' && break; sleep 0.5; done
python3 bench.py --base http://127.0.0.1:18080 --model coder390 --runs 3 --max-tokens 32 --json /tmp/bench.json
RC=$?
echo '--- json summary ---'
python3 -c "import json;d=json.load(open('/tmp/bench.json'));print({k:d[k] for k in ('model','runs','tps_median','ttft_median')})" 2>/dev/null
pkill -f 'mock_upstream.py 18000' 2>/dev/null
pkill -f 'qapi_zh.linux-amd64 -listen 127.0.0.1:18080' 2>/dev/null
exit $RC
