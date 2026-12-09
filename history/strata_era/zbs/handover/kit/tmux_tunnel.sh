#!/bin/bash
# 在机器上执行：把桥接和隧道放进 tmux，断线不影响、重启容器后可一键恢复
set -u
which tmux >/dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq tmux)
mkdir -p /data/scripts /data/logs

# 1) WebSocket → sshd 桥
tmux has-session -t ws 2>/dev/null || tmux new -d -s ws \
  "python3 /data/scripts/wsbridge.py >> /data/logs/wsbridge.log 2>&1"

# 2) HTTP quick tunnel → 桥
tmux has-session -t cf 2>/dev/null || tmux new -d -s cf \
  "/data/bin/cloudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --url http://localhost:2222 >> /data/logs/cf.log 2>&1"

sleep 12
echo "== tmux 会话 =="; tmux ls 2>/dev/null
echo "== 隧道地址 =="; grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /data/logs/cf.log | tail -1
