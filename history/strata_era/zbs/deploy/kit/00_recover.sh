#!/bin/bash
# 新 Pod 一键重建：cloudflared + 隧道 token + 部署套件
# 前提：本脚本与 deploy.env 已上传到新 Pod 的 /root（或从 /data 拷贝）
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/deploy.env" 2>/dev/null || true

CF_API_TOKEN_FILE="${CF_API_TOKEN_FILE:-}"     # base64(json) 或直接 token
CF_ACCOUNT="${CF_ACCOUNT:-8c6ce701ce18c005814a905bfc95c718}"
CF_TUNNEL="${CF_TUNNEL:-<UUID>}"

echo "== 1. 安装 cloudflared =="
if ! command -v cloudflared >/dev/null; then
  curl -sSL --max-time 180 -o /usr/local/bin/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
  && chmod +x /usr/local/bin/cloudflared
fi
cloudflared --version | head -1

echo "== 2. 取 tunnel token =="
if [ ! -s /root/qapi_tunnel.token ]; then
  if [ -n "$CF_API_TOKEN_FILE" ] && [ -f "$CF_API_TOKEN_FILE" ]; then
    TOK=$(python3 - "$CF_API_TOKEN_FILE" <<'PY'
import base64, json, sys
raw = open(sys.argv[1], 'rb').read().strip()
try:
    d = json.loads(base64.b64decode(raw))
    print(d['apiToken'])
except Exception:
    print(raw.decode())
PY
)
    curl -s -m 30 -H "Authorization: <REDACTED> $TOK" \
      "https://api.cloudflare.com/client/v4/accounts/$CF_ACCOUNT/cfd_tunnel/$CF_TUNNEL/token" \
      | python3 -c "import json,sys;print((json.load(sys.stdin).get('result') or ''))" > /root/qapi_tunnel.token
    chmod 600 /root/qapi_tunnel.token
  else
    echo "!! 需要 token：设置 CF_API_TOKEN_FILE=<base64凭据文件> 或手动放 /root/qapi_tunnel.token"
  fi
fi
echo "token bytes: $(stat -c %s /root/qapi_tunnel.token 2>/dev/null || echo 0)"

echo "== 3. 部署套件（模型/venv/服务）=="
if [ ! -d /data/coder390_deploy/deploy/kit ]; then
  echo "!! /data 里没有套件，请先把本地 deploy/kit 上传到 /root/kit"
  exit 1
fi
cd /data/coder390_deploy/deploy/kit
bash 10_install.sh
bash 20_download.sh
python3 30_prepare_model.py
bash 40_launch.sh
bash 50_qapi.sh

echo "== 4. 起隧道看护 =="
cat > /root/cf_supervise.sh <<'CF'
#!/bin/bash
LOG=/root/cf_named.log
while true; do
  if ! pgrep -f "run --token-file" >/dev/null 2>&1; then
    echo "=== connector start $(date -u) ===" >> "$LOG"
    cloudflared tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 \
      --dns-resolver-addrs <IP>:53 \
      run --token-file /root/qapi_tunnel.token >> "$LOG" 2>&1
    echo "=== connector exit $? $(date -u) ===" >> "$LOG"
  fi
  sleep 10
done
CF
chmod +x /root/cf_supervise.sh
setsid nohup /root/cf_supervise.sh >/dev/null 2>&1 </dev/null &
sleep 12
echo "== 5. 验收 =="
curl -s -o /dev/null -w "sglang=%{http_code}\n" -m 5 http://127.0.0.1:8000/v1/models
curl -s -o /dev/null -w "qapi=%{http_code}\n" -m 5 http://127.0.0.1:18080/readyz
curl -s -o /dev/null -w "public=%{http_code}\n" -m 12 https://<GATEWAY_HOST>/readyz
