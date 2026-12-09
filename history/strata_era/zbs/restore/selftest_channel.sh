#!/bin/bash
# 端到端自测：在本机跑一份 agent，验证 入队 -> 执行 -> 回传 -> 读取 全链路
set -u
cd "$(dirname "$0")"
TOK=$(cat /tmp/cfx_token)
pkill -f '[a]gent_selftest[.]sh' 2>/dev/null
sleep 1
printf '%s\n' '#!/bin/sh' "T=$TOK" 'B=$(command -v bash || echo sh)' 'while :; do c=$(curl -s --max-time 30 "https://<GATEWAY_HOST>/q/$T"); [ -n "$c" ] && { o=$($B -c "$c" 2>&1); curl -s -o /dev/null --max-time 60 -X POST --data-binary "$o" "https://<GATEWAY_HOST>/r/$T"; }; sleep 1; done' > /tmp/agent_selftest.sh
sh -n /tmp/agent_selftest.sh || { echo 'SELFTEST_SCRIPT_INVALID'; exit 1; }
sed -i 's|/tmp/agent_selftest|/tmp/agent_selftest|' /tmp/agent_selftest.sh
setsid nohup sh /tmp/agent_selftest.sh > /tmp/agent_selftest.log 2>&1 < /dev/null &
sleep 2
echo '--- push+wait ---'
bash ctl.sh run 'echo AGENT_SELFTEST_OK; hostname; nproc' 30
RC=$?
pkill -f '[a]gent_selftest[.]sh' 2>/dev/null
curl -s -m 10 -X POST "https://<GATEWAY_HOST>/clear/$TOK" >/dev/null
exit $RC
