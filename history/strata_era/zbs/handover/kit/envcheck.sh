#!/bin/bash
# 体检脚本：只读，不改任何东西。把所有事实一次性打出来。
echo "===== 1. 系统 ====="
uname -a; echo; cat /etc/os-release 2>/dev/null | head -2
echo
echo "===== 2. 端口 ====="
ss -lnt 2>&1 | grep -E ':(22|2222|2224|8000|18080)\b' || echo "（以上端口均未监听）"
echo
echo "===== 3. 关键文件 ====="
for f in /data/bin/cloudflared /data/scripts/qapi_tunnel.token /data/scripts/wsbridge.py \
         /data/scripts/wexec.py /data/scripts/dotdns.py /data/scripts/supervise.sh \
         /data/scripts/run_zh.sh /data/qapi/qapi_zh /opt/venv-sglang/bin/python /usr/sbin/sshd; do
  if [ -e "$f" ]; then echo "OK   $f  ($(stat -c%s "$f") bytes)"; else echo "MISS $f"; fi
done
echo
echo "===== 4. 进程 ====="
for p in cloudflared wsbridge.py wexec.py supervise.sh sglang.launch_server qapi_zh dotdns.py; do
  n=$(pgrep -cf "[${p:0:1}]${p:1}" 2>/dev/null || echo 0)
  echo "$p -> $n"
done
echo
echo "===== 5. 磁盘 ====="
df -h /opt /data / 2>&1 | tail -4
echo
echo "===== 6. GPU ====="
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>&1
echo
echo "===== 7. DNS ====="
getent hosts hf-mirror.com 2>&1 | head -2
cat /etc/resolv.conf 2>/dev/null | head -3
echo
echo "===== 8. Python 模块 ====="
python3 -c "import websockets; print('websockets OK', websockets.__version__)" 2>&1
/opt/venv-sglang/bin/python -c "import torch,sglang;print('torch',torch.__version__,'sglang',sglang.__version__)" 2>&1
echo
echo "===== 9. 模型 ====="
ls /opt/models 2>&1 | head -5
du -sh /opt/models/coder390 2>/dev/null
echo
echo "===== 体检结束 ====="
