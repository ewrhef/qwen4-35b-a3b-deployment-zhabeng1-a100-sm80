#!/bin/bash
# 05_restore_all.sh — 一条命令把整套服务拉回来。
#
# 用于 OOM / 手动误杀 / 平台重启之后。可重复执行（幂等）。
# 用法： bash /data/scripts/05_restore_all.sh        （或 kit 目录内同名文件）
set -u
LOG=/data/logs/restore.log
mkdir -p /data/logs /data/scripts /data/bin
exec > >(tee -a "$LOG") 2>&1
echo "==== $(date -u) restore start ===="

has()   { pgrep -f "$1" >/dev/null 2>&1; }
port()  { ss -lnt 2>/dev/null | grep -q ":$1 "; }

# 0) DNS（集群 DNS 不稳定时用本地 DoT）
if ! has "[d]otdns.py"; then
  [ -f /data/scripts/dotdns.py ] && setsid nohup python3 /data/scripts/dotdns.py >>/data/logs/dotdns.log 2>&1 </dev/null &
  sleep 1
  grep -q "nameserver 127.0.0.1" /etc/resolv.conf 2>/dev/null || \
    printf "nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2 ndots:5\n" > /etc/resolv.conf 2>/dev/null
fi

# 1) SSH 反向桥 + quick tunnel（给我进场的通道）
has "[w]sbridge.py" || setsid nohup python3 /data/scripts/wsbridge.py >>/data/logs/wsbridge.log 2>&1 </dev/null &
sleep 1
if ! has "[c]loudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --url http://localhost:2222"; then
  setsid nohup /data/bin/cloudflared tunnel --no-autoupdate --protocol quic \
    --edge-ip-version 4 --url http://localhost:2222 >>/data/logs/cf_ssh.log 2>&1 </dev/null &
fi
sleep 10
grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /data/logs/cf_ssh.log 2>/dev/null | tail -1 | sed 's/^/SSH 隧道: /'

# 2) 生产命名隧道
if [ -s /data/scripts/qapi_tunnel.token ] && ! has "[c]loudflared.*tunnel.*run"; then
  setsid nohup /data/bin/cloudflared tunnel --no-autoupdate run \
    --token "$(cat /data/scripts/qapi_tunnel.token)" >>/data/logs/cloudflared.log 2>&1 </dev/null &
  sleep 8
fi

# 3) qapi 中继
port 18080 || { setsid nohup /data/scripts/run_zh.sh >>/data/logs/qapi_restart.log 2>&1 </dev/null & sleep 6; }

# 4) 引擎
has "[s]upervise.sh" || { setsid nohup bash /data/scripts/supervise.sh >>/data/logs/supervise_restart.log 2>&1 </dev/null & }

# 5) 看护
has "[g]uardian.sh" || { [ -f /data/scripts/guardian.sh ] && setsid nohup bash /data/scripts/guardian.sh >/dev/null 2>&1 </dev/null & }

# 6) 等引擎就绪（最多 6 分钟）
for i in $(seq 1 36); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 3 http://127.0.0.1:8000/v1/models 2>/dev/null)
  [ "$code" = "200" ] && { echo "引擎就绪（${i}0s 内）"; break; }
  sleep 10
done

echo "== 自检 =="
for p in 2222 18080 8000; do port $p && echo "  端口 $p 在听" || echo "  端口 $p 未监听"; done
curl -s -o /dev/null -w "  内部 qapi healthz=%{http_code}\n" -m 5 http://127.0.0.1:18080/healthz
curl -s -o /dev/null -w "  公网 <GATEWAY_HOST>=%{http_code}\n" -m 12 https://<GATEWAY_HOST>/healthz
echo "==== $(date -u) restore done ===="
