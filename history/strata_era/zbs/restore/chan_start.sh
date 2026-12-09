#!/bin/bash
# 启动轮询命令通道（经 <GATEWAY_HOST> 隧道）
set -u
cd "$(dirname "$0")"
pkill -f '[p]robe_srv.py' 2>/dev/null
pkill -f '[a]gent_srv.py' 2>/dev/null
sleep 1
TOK=$(python3 -c 'import secrets;print(secrets.token_hex(16))')
echo "$TOK" > /tmp/cfx_token
setsid nohup python3 agent_srv.py "$TOK" > /tmp/agent_srv.log 2>&1 < /dev/null &
sleep 2
ss -lntH 2>/dev/null | grep -q ':6220 ' || { echo SERVER_FAIL; tail -5 /tmp/agent_srv.log; exit 1; }
echo "TOKEN=$TOK"
echo '--- health ---'
curl -s -m 15 https://<GATEWAY_HOST>/health; echo
echo '--- enqueue ---'
curl -s -m 15 -X POST --data-binary 'echo HELLO; nvidia-smi -L' "https://<GATEWAY_HOST>/cmd/$TOK"; echo
echo '--- fetch (as agent) ---'
curl -s -m 15 "https://<GATEWAY_HOST>/q/$TOK"; echo
echo '--- fetch again (should be empty) ---'
curl -s -m 15 "https://<GATEWAY_HOST>/q/$TOK"; echo '(end)'
echo '--- post result ---'
curl -s -m 15 -X POST --data-binary 'fake output' "https://<GATEWAY_HOST>/r/$TOK"; echo
echo '--- read results ---'
curl -s -m 15 "https://<GATEWAY_HOST>/out/$TOK"; echo
