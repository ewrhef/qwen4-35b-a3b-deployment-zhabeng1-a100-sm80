#!/bin/bash
# Contract test for the production qapi binary - runs entirely on CPU against a mock engine.
# Usage: bash verify_qapi.sh
set -u
cd "$(dirname "$0")"
BIN="${QAPI_BIN:-}"
[ -z "$BIN" ] && BIN=/home/<USER>/zbs/handover/kit/qapi_zh.linux-amd64
MOCK_PORT=18000
PORT=18080
PASS=0; FAIL=0
ok()   { echo "  PASS  $1"; PASS=$((PASS+1)); }
bad()  { echo "  FAIL  $1  ($2)"; FAIL=$((FAIL+1)); }
chk()  { if [ "$2" = "$3" ]; then ok "$1"; else bad "$1" "got=$2 want=$3"; fi; }
chkcontains() { case "$2" in *"$3"*) ok "$1";; *) bad "$1" "missing '$3'";; esac; }
cleanup() {
  pkill -f "mock_upstream.py $MOCK_PORT" 2>/dev/null
  pkill -f "qapi_zh.linux-amd64 -listen 127.0.0.1:$PORT" 2>/dev/null
}
cleanup; sleep 1
trap cleanup EXIT

echo "=== 0. boot mock + qapi ==="
MOCK_DELAY=5 setsid nohup python3 mock_upstream.py $MOCK_PORT > mock.out 2>&1 < /dev/null &
sleep 2
setsid nohup "$BIN" -listen 127.0.0.1:$PORT -upstream http://127.0.0.1:$MOCK_PORT -model coder390 -context-length 524288 -overflow-context-length 524288 -max-slots 1 -gzip-sse on -notice-pad-bytes 1400 -wait-notice-after 3s -heartbeat 10s -trim-history-images=false -idle-warmup=false -pool-guard -brand "你是 skystar-67-helium，由自然算力计算机科技工作室提供。" -capabilities "chat,completions,streaming,vision,tools,reasoning,json_mode" > qapi.out 2>&1 < /dev/null &
for i in $(seq 1 20); do ss -lntH 2>/dev/null | grep -q ":$PORT " && break; sleep 0.5; done
ss -lntH 2>/dev/null | grep -q ":$PORT " && ok "qapi listening :$PORT" || { bad "qapi listening" "no port"; exit 1; }

echo "=== 1. health ==="
C=$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$PORT/healthz); chk "GET /healthz" "$C" "200"

echo "=== 2. model metadata ==="
M=$(curl -s -m 5 http://127.0.0.1:$PORT/v1/models)
chkcontains "advertised model id" "$M" '"coder390"'
chkcontains "advertised context 524288" "$M" '524288'

echo "=== 3. non-stream chat ==="
R=$(curl -s -m 20 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"coder390","messages":[{"role":"user","content":"hi"}],"max_tokens":64}')
chkcontains "non-stream content" "$R" '你好'
chkcontains "non-stream reasoning separated" "$R" 'reasoning_content'

echo "=== 4. brand injection (what actually reached the engine) ==="
: > mock_body.log
curl -s -m 20 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"coder390","messages":[{"role":"user","content":"你是谁"}],"max_tokens":32}' > /dev/null
chkcontains "brand appended to system" "$(cat mock_body.log)" 'skystar-67-helium'
chkcontains "original user msg preserved" "$(cat mock_body.log)" '你是谁'

echo "=== 5. streaming + SSE gzip ==="
HDR=$(mktemp); BODY=$(mktemp)
curl -s -m 20 -D "$HDR" -o "$BODY" -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' -H 'Accept-Encoding: gzip' -d '{"model":"coder390","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"stream":true}'
CE=$(grep -iy '^content-encoding:' "$HDR" | awk '{print $2}' | tr -cd 'a-z')
RT=$(grep -iy '^content-type:' "$HDR" | awk '{print $2}')
chkcontains "stream content-type" "$RT" 'event-stream'
if [ "$CE" = "gzip" ]; then ok "SSE gzip active"; STREAM=$(gunzip -c "$BODY" 2>/dev/null); else bad "SSE gzip active" "content-encoding='$CE'"; STREAM=$(cat "$BODY"); fi
chkcontains "stream ends with [DONE]" "$STREAM" '[DONE]'
chkcontains "stream carries content" "$STREAM" '你好'
chkcontains "wait-notice injected (3s rule)" "$STREAM" '等待首 token'
chkcontains "queue/wait notice carries brand" "$STREAM" '自然算力计算机科技工作室'

echo "=== 6. first-frame padding (notice-pad-bytes=1400) ==="
FIRST=$(printf '%s' "$STREAM" | awk 'BEGIN{RS=""} NR==1{print; exit}')
FLEN=$(printf '%s' "$FIRST" | wc -c)
if [ "$FLEN" -ge 1200 ]; then ok "first SSE frame padded ($FLEN bytes >= 1200)"; else bad "first SSE frame padding" "$FLEN bytes"; fi

echo "=== 7. pool-guard rejects oversized prompt ==="
python3 -c 'import json; json.dump({"model":"coder390","messages":[{"role":"user","content":"a"*4000000}],"max_tokens":16}, open("/tmp/big_req.json","w"))'
BC=$(curl -s -o /tmp/big_resp.txt -w '%{http_code}' -m 60 -X POST http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' --data-binary @/tmp/big_req.json)
if [ "$BC" = "400" ] || [ "$BC" = "413" ]; then ok "pool-guard rejects >pool prompt (HTTP $BC)"; else bad "pool-guard rejects >pool prompt" "HTTP $BC: $(head -c 180 /tmp/big_resp.txt)"; fi

echo "=== 8. engine probes observed ==="
awk '{print $1, $2}' mock_calls.log | sort | uniq -c

echo
echo "==================== RESULT: PASS=$PASS FAIL=$FAIL ===================="
[ "$FAIL" -eq 0 ] && echo "QAPI_CONTRACT_OK" || echo "QAPI_CONTRACT_FAIL"
