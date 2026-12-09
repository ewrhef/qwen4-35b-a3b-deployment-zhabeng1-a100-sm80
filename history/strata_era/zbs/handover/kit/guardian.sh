#!/bin/bash
# guardian.sh — 常驻巡检：谁挂了就把谁拉起来。
#
# 背景：2026-10-26 线上跑 torch profiler，16GB 容器 OOM，
#       引擎 / qapi / cloudflared 同时被杀 → 公网 530 + SSH 断，只能等人工恢复。
#       本脚本负责"非 OOM"类崩溃的自愈（进程自己退出、被 kill、端口占用等）。
#
# 用法：
#   setsid nohup bash /data/scripts/guardian.sh >/dev/null 2>&1 </dev/null &
#
# 环境变量：
#   INTERVAL=30          巡检间隔（秒）
#   MEM_LIMIT_PCT=88     容器内存占用超过该百分比时暂停拉起新进程（避免 OOM 连坐）
set -u
INTERVAL="${INTERVAL:-30}"
MEM_LIMIT_PCT="${MEM_LIMIT_PCT:-88}"
LOG=/data/logs/guardian.log
mkdir -p /data/logs

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >>"$LOG"; }

mem_pct() {
  local cur max
  cur=$(cat /sys/fs/cgroup/memory.current 2>/dev/null || echo 0)
  max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo 0)
  [ "$max" -gt 0 ] 2>/dev/null || { echo 0; return; }
  echo $(( cur * 100 / max ))
}

has() { pgrep -f "$1" >/dev/null 2>&1; }

port_up() { ss -lnt 2>/dev/null | grep -q ":$1 "; }

while true; do
  pct=$(mem_pct)
  if [ "$pct" -ge "$MEM_LIMIT_PCT" ]; then
    log "内存 ${pct}% ≥ ${MEM_LIMIT_PCT}%，本轮跳过拉起（防 OOM 连坐）"
    sleep "$INTERVAL"
    continue
  fi

  # 1) SSH 反向桥（2222 → sshd）
  if ! has "[w]sbridge.py"; then
    log "wsbridge 挂了，拉起"
    setsid nohup python3 /data/scripts/wsbridge.py >>/data/logs/wsbridge.log 2>&1 </dev/null &
  fi

  # 2) SSH quick tunnel（HTTP → 2222）
  if ! has "[c]loudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --url http://localhost:2222"; then
    log "SSH quick tunnel 挂了，拉起"
    setsid nohup /data/bin/cloudflared tunnel --no-autoupdate --protocol quic \
      --edge-ip-version 4 --url http://localhost:2222 >>/data/logs/cf_ssh.log 2>&1 </dev/null &
  fi

  # 3) 生产命名隧道（<GATEWAY_HOST>）
  if [ -s /data/scripts/qapi_tunnel.token ] && ! has "[c]loudflared.*tunnel.*run"; then
    log "生产隧道挂了，拉起"
    setsid nohup /data/bin/cloudflared tunnel --no-autoupdate run \
      --token "$(cat /data/scripts/qapi_tunnel.token)" >>/data/logs/cloudflared.log 2>&1 </dev/null &
  fi

  # 4) qapi 中继（18080）
  if ! port_up 18080; then
    log "qapi 未监听 18080，拉起"
    setsid nohup /data/scripts/run_zh.sh >>/data/logs/qapi_restart.log 2>&1 </dev/null &
  fi

  # 5) 引擎看护循环
  if ! has "[s]upervise.sh"; then
    log "supervise 未运行，拉起"
    setsid nohup bash /data/scripts/supervise.sh >>/data/logs/supervise_restart.log 2>&1 </dev/null &
  fi

  sleep "$INTERVAL"
done
