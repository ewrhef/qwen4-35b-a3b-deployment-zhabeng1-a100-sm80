#!/bin/bash
# 一键恢复：在机器上执行。只启动一套服�务，绝不重复启动。
# 用法: bash /root/restore_all.sh
set -u

echo "== 1. 清理所有残留（含重复看护） =="
for pat in supervise.sh sglang.launch_server run_zh.sh qapi_zh cloudflared; do
  n=$(pgrep -fc "$pat" 2>/dev/null || echo 0)
  echo "  $pat: $n"
  pkill -9 -f "$pat" 2>/dev/null
done
sleep 3

echo "== 2. 确认干净 =="
for pat in supervise.sh sglang.launch_server run_zh.sh qapi_zh cloudflared; do
  echo "  $pat 剩余: $(pgrep -fc "$pat" 2>/dev/null || echo 0)"
done

echo "== 3. DNS（OOM 后常被杀，先确认） =="
if ! pgrep -f dotdns.py >/dev/null; then
  echo "  dotdns 不在，启动"
  setsid nohup python3 /root/dotdns.py >/dev/null 2>&1 < /dev/null &
  sleep 2
fi
printf "nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2 ndots:5\n" > /etc/resolv.conf

echo "== 4. 起引擎（只一次，约 3 分钟就绪） =="
setsid nohup bash /root/supervise.sh >/dev/null 2>&1 < /dev/null &
sleep 5
echo "  supervise 数量: $(pgrep -fc supervise.sh)  （必须是 1）"

echo "== 5. 起 qapi（只一次） =="
setsid nohup /root/qapi/run_zh.sh >/dev/null 2>&1 < /dev/null &
sleep 3
echo "  qapi 数量: $(pgrep -fc 'qapi_zh -listen')"

echo "== 6. 起隧道（只一次） =="
setsid nohup bash /root/cf_supervise.sh >/dev/null 2>&1 < /dev/null &
sleep 5
echo "  cloudflared 数量: $(pgrep -fc cloudflared)"

echo "== 7. 结果 =="
echo "  引擎未就绪时先等 3 分钟，然后执行："
echo "  curl -s -o /dev/null -w '%{http_code}\\n' http://127.0.0.1:8000/v1/models"
echo "  curl -s -o /dev/null -w '%{http_code}\\n' http://127.0.0.1:18080/readyz"
echo "  dmesg | tail -30 | grep -i 'killed process'   # 确认是 OOM"
