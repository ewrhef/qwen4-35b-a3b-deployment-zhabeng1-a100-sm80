#!/bin/bash
# 常驻看护：nxec / qapi / 引擎 / 生产隧道，谁挂拉谁；内存 >=88% 暂停拉起
set -u
INTERVAL="${INTERVAL:-30}"
LOG=/data/logs/guardian.log
mem_pct() { local c m; c=$(cat /sys/fs/cgroup/memory.current 2>/dev/null||echo 0); m=$(cat /sys/fs/cgroup/memory.max 2>/dev/null||echo 0); [ "$m" -gt 0 ] 2>/dev/null || { echo 0; return; }; echo $((c*100/m)); }
has() { pgrep -f "$1" >/dev/null 2>&1; }
while true; do
  pct=$(mem_pct)
  if [ "$pct" -ge 88 ]; then echo "[$(date -u +%H:%M:%S)] mem ${pct}% skip" >>"$LOG"; sleep "$INTERVAL"; continue; fi
  # 命令通道
  has "[n]xec.py --token" || { echo "[$(date -u +%H:%M:%S)] nxec down" >>"$LOG"; bash /data/scripts/09_nxec.sh >>"$LOG" 2>&1; }
  # 生产命名隧道（存活的任意连接器）
  has "[c]loudflared.*run --token" || { echo "[$(date -u +%H:%M:%S)] prod tunnel down" >>"$LOG"; setsid nohup /data/bin/cloudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --ha-connections 6 run --token "$(cat /data/scripts/qapi_tunnel.token)" >>/data/logs/cf_quic6.log 2>&1 </dev/null & }
  # qapi
  has "[q]api_zh -listen" || { echo "[$(date -u +%H:%M:%S)] qapi down" >>"$LOG"; setsid nohup bash /data/scripts/run_zh.sh >/dev/null 2>&1 </dev/null & }
  # 引擎（Nanbeige）
  has "[s]glang.launch_server.*nanbeige" || { echo "[$(date -u +%H:%M:%S)] engine down" >>"$LOG"; setsid nohup bash /data/scripts/supervise_nb.sh >/dev/null 2>&1 </dev/null & }
  # HA 连接器
  has "[c]loudflared.*--protocol quic.*--ha-connections" || { echo "[$(date -u +%H:%M:%S)] quic ha connector down" >>"$LOG"; setsid nohup /data/bin/cloudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --ha-connections 6 run --token "$(cat /data/scripts/qapi_tunnel.token)" >>/data/logs/cf_quic6.log 2>&1 </dev/null & }
  has "[c]loudflared.*--protocol http2.*--ha-connections" || { echo "[$(date -u +%H:%M:%S)] http2 ha connector down" >>"$LOG"; setsid nohup /data/bin/cloudflared tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 --ha-connections 4 run --token "$(cat /data/scripts/qapi_tunnel.token)" >>/data/logs/cf_h2_4.log 2>&1 </dev/null & }
  sleep "$INTERVAL"
done
