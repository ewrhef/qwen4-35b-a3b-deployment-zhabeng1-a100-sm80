#!/bin/bash
# 命名隧道自愈守护 —— 固定域名 <GATEWAY_HOST>
# 用法: setsid /data/scripts/tunnel_named.sh </dev/null >/dev/null 2>&1 &
TOKFILE=${TOKFILE:-/data/scripts/a100_tunnel.token}
CF=${CF:-/data/bin/cloudflared}
LOG=${LOG:-/data/logs/cf_named.log}

mkdir -p "$(dirname "$LOG")"
echo "[$(date +%H:%M:%S)] tunnel_named start pid=$$ tok=$TOKFILE" >> "$LOG"

while true; do
  if [ ! -s "$TOKFILE" ]; then
    echo "[$(date +%H:%M:%S)] 缺少 token 文件 $TOKFILE，30 秒后重试" >> "$LOG"
    sleep 30
    continue
  fi
  if [ ! -x "$CF" ]; then
    echo "[$(date +%H:%M:%S)] 缺少 cloudflared: $CF" >> "$LOG"
    sleep 30
    continue
  fi
  echo "[$(date +%H:%M:%S)] 连接命名隧道..." >> "$LOG"
  "$CF" tunnel --no-autoupdate --protocol quic --edge-ip-version 4 \
        run --token "$(cat "$TOKFILE")" >> "$LOG" 2>&1
  echo "[$(date +%H:%M:%S)] cloudflared 退出 code=$?，5 秒后重连" >> "$LOG"
  sleep 5
done
