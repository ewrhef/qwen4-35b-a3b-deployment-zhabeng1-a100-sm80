#!/bin/bash
# 自测：用假引擎把 90_verify.sh 跑一遍，证明验收脚本本身是通的。
# 公网那项预期 FAIL（生产本来就死着），其余应全过。
set -u
cd "$(dirname "$0")"
pkill -f 'mock_upstream.py 18000' 2>/dev/null
pkill -f 'qapi_zh.linux-amd64 -listen 127.0.0.1:18080' 2>/dev/null
sleep 1
setsid nohup python3 ../mock_upstream.py 18000 > /tmp/mock_self.out 2>&1 < /dev/null &
sleep 2
setsid nohup /home/<USER>/zbs/handover/kit/qapi_zh.linux-amd64 -listen 127.0.0.1:18080 -upstream http://127.0.0.1:18000 -model coder390 -context-length 524288 -max-slots 1 -gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s -trim-history-images=false -idle-warmup=false -pool-guard > /tmp/qapi_self.out 2>&1 < /dev/null &
sleep 3
ENGINE=http://127.0.0.1:18000 MIN_TPS=1 BASE=http://127.0.0.1:18080 bash 90_verify.sh
RC=$?
pkill -f 'mock_upstream.py 18000' 2>/dev/null
pkill -f 'qapi_zh.linux-amd64 -listen 127.0.0.1:18080' 2>/dev/null
exit $RC
