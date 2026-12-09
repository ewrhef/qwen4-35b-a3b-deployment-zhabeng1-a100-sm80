#!/bin/bash
# boot.sh — 在 tmux 里常驻：DNS 修复 + WS 桥 + quick tunnel
# 用法: bash /data/coder390_deploy/kit/boot.sh
set -u
KIT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /data/logs /data/scripts

which tmux >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq tmux; }

# 1) DNS：本地 DoT 转发（集群 DNS 不通时）
if ! pgrep -f dotdns.py >/dev/null; then
  cp -f "$KIT/dotdns.py" /data/scripts/dotdns.py 2>/dev/null || true
  tmux has-session -t dns 2>/dev/null || tmux new -d -s dns \
    "python3 /data/scripts/dotdns.py >> /data/logs/dotdns.log 2>&1"
  sleep 2
  printf "nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2 ndots:5\n" > /etc/resolv.conf 2>/dev/null \
    && echo "resolv.conf 已指向本地 DoT" || echo "resolv.conf 只读，保留原样"
fi

# 2) WebSocket → sshd 桥
cp -f "$KIT/wsbridge.py" /data/scripts/wsbridge.py 2>/dev/null || true
tmux has-session -t ws 2>/dev/null || tmux new -d -s ws \
  "python3 /data/scripts/wsbridge.py >> /data/logs/wsbridge.log 2>&1"

# 3) HTTP quick tunnel → 桥
tmux has-session -t cf 2>/dev/null || tmux new -d -s cf \
  "/data/bin/cloudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --url http://localhost:2222 >> /data/logs/cf.log 2>&1"

sleep 12
echo "== tmux =="; tmux ls 2>/dev/null
echo "== 桥接 =="; ss -lntp 2>/dev/null | grep 2222 || echo "2222 未监听"
echo "== 隧道地址 =="; grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /data/logs/cf.log 2>/dev/null | tail -1

# 4) 常驻看护（非 OOM 崩溃自愈；内存 >=88% 时暂停拉起）
if [ -f "$KIT/guardian.sh" ]; then
  cp -f "$KIT/guardian.sh" /data/scripts/guardian.sh 2>/dev/null || true
  pgrep -f "[g]uardian.sh" >/dev/null 2>&1 || setsid nohup bash /data/scripts/guardian.sh >/dev/null 2>&1 </dev/null &
fi

# 5) 把全量恢复脚本就位，供下次一条命令恢复
if [ -f "$KIT/05_restore_all.sh" ]; then
  cp -f "$KIT/05_restore_all.sh" /data/scripts/05_restore_all.sh 2>/dev/null || true
  chmod +x /data/scripts/05_restore_all.sh 2>/dev/null || true
fi
