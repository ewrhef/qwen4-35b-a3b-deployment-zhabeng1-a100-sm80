#!/bin/bash
echo "=== 1. websockify 8080 -> 22 ==="
if pgrep -f "websockify 8080" >/dev/null; then echo "websockify alive"; else
  setsid nohup python3 /usr/bin/websockify 8080 127.0.0.1:22 > /root/websockify.log 2>&1 < /dev/null &
  sleep 2; echo "websockify restarted"
fi
echo "=== 2. restart cloudflared quick tunnel ==="
pkill -f "cloudflared tunnel --url" 2>/dev/null; sleep 2
setsid nohup cloudflared tunnel --url http://127.0.0.1:8080 --no-autoupdate --protocol http2 > /root/cloudflared.log 2>&1 < /dev/null &
for i in $(seq 1 20); do
  U=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /root/cloudflared.log 2>/dev/null | tail -1)
  [ -n "$U" ] && break; sleep 2
done
echo "=== NEW TUNNEL URL ==="
echo "$U"
echo "=== 3. status ==="
pgrep -af "sglang.launch_server" | head -2 || echo "SGLANG NOT RUNNING"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
