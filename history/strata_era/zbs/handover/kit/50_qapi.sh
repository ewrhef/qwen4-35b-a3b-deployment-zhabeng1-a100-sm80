#!/bin/bash
# 中文 qapi：编译 + 守护启动
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/deploy.env"

cd /data/qapi
GOPROXY=off go build -trimpath -ldflags "-s -w" -o qapi_zh .

mkdir -p /data/qapi
cat > /data/scripts/run_zh.sh <<EOF
#!/bin/bash
cd /data/qapi
while true; do
  GOMAXPROCS=8 GOGC=200 /data/qapi/qapi_zh \\
    -listen 127.0.0.1:$QAPI_PORT \\
    -upstream http://127.0.0.1:$PORT \\
    -max-slots 1024 -gzip-sse on -heartbeat 15s \\
    -context-length $CTX -max-output-tokens 128000 \\
    -model $SERVED_NAME -max-body 134217728 \\
    >> /data/logs/qapi_zh.log 2>&1
  sleep 1
done
EOF
chmod +x /data/scripts/run_zh.sh
setsid nohup /data/scripts/run_zh.sh >/dev/null 2>&1 </dev/null &
sleep 2; curl -s -m 5 http://127.0.0.1:$QAPI_PORT/readyz; echo " <- readyz"
