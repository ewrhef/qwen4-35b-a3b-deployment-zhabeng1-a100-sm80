#!/bin/bash
# [LEGACY-OK] 这是 INT8/W8A8 旧档（141 tok/s），保留作回滚用，**不是生产配置**。
# 生产配置以 restore/kit/deploy.env 为准（INT4 + DFlash b12 = 212.5 tok/s）。
# 照本文件起服务 = 回到 141 tok/s 且 qapi 参数错误。见 restore/kit/RUNBOOK.md
# 中文 qapi：编译 + 守护启动
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/deploy.env"

cd /root/qapi_zh
GOPROXY=off go build -trimpath -ldflags "-s -w" -o qapi_zh .

mkdir -p /root/qapi
cat > /root/qapi/run_zh.sh <<EOF
#!/bin/bash
cd /root/qapi
while true; do
  GOMAXPROCS=8 GOGC=200 /root/qapi_zh/qapi_zh \\
    -listen 127.0.0.1:$QAPI_PORT \\
    -upstream http://127.0.0.1:$PORT \\
    -max-slots 1024 -gzip-sse on -heartbeat 15s \\
    -context-length $CTX -max-output-tokens 128000 \\
    -model $SERVED_NAME -max-body 134217728 \\
    >> /root/qapi_zh.log 2>&1
  sleep 1
done
EOF
chmod +x /root/qapi/run_zh.sh
setsid nohup /root/qapi/run_zh.sh >/dev/null 2>&1 </dev/null &
sleep 2; curl -s -m 5 http://127.0.0.1:$QAPI_PORT/readyz; echo " <- readyz"
