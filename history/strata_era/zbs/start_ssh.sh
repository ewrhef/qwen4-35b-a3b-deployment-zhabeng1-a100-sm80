#!/bin/bash
set -e

# 1. 导出容器 CUDA/Python 环境变量，防止 SSH 登录后找不到 PyTorch
export -p | grep -v -E ' (PWD|SHLVL|_|OLDPWD|HOME)=' > /etc/profile.d/container_env.sh
grep -q 'container_env.sh' /root/.bashrc || echo 'source /etc/profile.d/container_env.sh' >> /root/.bashrc

# 2. 安装并启动 SSH（仅公钥登录）
apt-get update && apt-get install -y openssh-server curl
mkdir -p /run/sshd /root/.ssh /etc/ssh/sshd_config.d
chmod 700 /root/.ssh
echo "<SSH_PUBLIC_KEY> > /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config
printf "PermitRootLogin yes\nPasswordAuthentication no\nPubkeyAuthentication yes\n" > /etc/ssh/sshd_config.d/00-custom.conf
ssh-keygen -A
/usr/sbin/sshd

# 3. 准备 cloudflared（优先复用 /data 云盘缓存，没有则下载并缓存）
if [ -f /data/cloudflared ]; then
    cp /data/cloudflared /usr/local/bin/cloudflared
elif [ ! -f /usr/local/bin/cloudflared ]; then
    curl -fL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared
    cp /usr/local/bin/cloudflared /data/cloudflared || true
fi
chmod +x /usr/local/bin/cloudflared

# 4. 后台守护运行固定隧道 a100gudingsuidao（与主进程解耦，异常退出会自动拉起，不会导致容器关机）
CF_TOKEN="<REDACTED>"
touch /tmp/cloudflared.log
(
    while true; do
        cloudflared tunnel --protocol http2 run --token "$CF_TOKEN" >> /tmp/cloudflared.log 2>&1 || true
        echo "$(date) cloudflared exited, restarting in 5s..." >> /tmp/cloudflared.log
        sleep 5
    done
) &

# 5. 输出隧道日志到网页控制台，并用独立主进程死循环保活容器
tail -f /tmp/cloudflared.log &
while true; do sleep 3600; done
