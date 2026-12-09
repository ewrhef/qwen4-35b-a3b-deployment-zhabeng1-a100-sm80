#!/bin/bash
set -u
cd "$(dirname "$0")"
pkill -f "mock_upstream.py 18000" 2>/dev/null
pkill -f "qapi_zh.linux-amd64 -listen 127.0.0.1:18080" 2>/dev/null
sleep 1
MOCK_DELAY=5 setsid nohup python3 mock_upstream.py 18000 > mock.out 2>&1 < /dev/null &
sleep 2
setsid nohup /home/<USER>/zbs/handover/kit/qapi_zh.linux-amd64 -listen 127.0.0.1:18080 -upstream http://127.0.0.1:18000 -model coder390 -context-length 524288 -overflow-context-length 524288 -max-slots 1 -gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s -trim-history-images=false -idle-warmup=false -pool-guard > qapi.out 2>&1 < /dev/null &
sleep 3
echo "=== A. stream with 5s engine delay (tests wait-notice + padding) ==="
curl -s -m 30 -X POST http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' -H 'Accept-Encoding: gzip' -d '{"model":"coder390","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"stream":true}' -o /tmp/s.gz
gunzip -c /tmp/s.gz > /tmp/s.txt 2>/dev/null || cp /tmp/s.gz /tmp/s.txt
echo "total bytes: $(wc -c < /tmp/s.txt)"
echo "--- first 420 bytes ---"; head -c 420 /tmp/s.txt; echo
echo "--- last 260 bytes ---"; tail -c 260 /tmp/s.txt; echo
echo "DONE count: $(grep -c DONE /tmp/s.txt)"
echo "notice present: $(grep -c 等待首 token /tmp/s.txt)"
echo "=== B. pool-guard with 4MB prompt ==="
python3 -c 'import json; json.dump({"model":"coder390","messages":[{"role":"user","content":"a"*4000000}],"max_tokens":16}, open("/tmp/big_req.json","w"))'
BC=$(curl -s -o /tmp/big_resp.txt -w '%{http_code}' -m 60 -X POST http://127.0.0.1:18080/v1/chat/completions -H 'Content-Type: application/json' --data-binary @/tmp/big_req.json)
echo "HTTP $BC"; head -c 300 /tmp/big_resp.txt; echo
echo "=== C. tokenize calls seen ==="
grep -c 'POST /tokenize' mock_calls.log
echo "=== D. qapi log (non-bbr) ==="
grep -iv bbr qapi.out | tail -10
pkill -f 'mock_upstream.py 18000' 2>/dev/null
pkill -f 'qapi_zh.linux-amd64 -listen 127.0.0.1:18080' 2>/dev/null
exit 0
