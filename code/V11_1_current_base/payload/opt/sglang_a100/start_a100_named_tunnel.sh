#!/bin/bash
# A100 训练任务启动脚本：sshd + 具名 Cloudflare Tunnel（${CF_TUNNEL_DOMAIN:-<configured-tunnel>}）
# 用法：把本文件替换平台「启动脚本」，或在容器内直接 bash 执行。
# token 不硬编码：优先读 /data/.cf_token，其次复用 /data/scripts/control_tunnel.token。
set -e

# 1. 导出容器 CUDA/Python/Conda 环境，SSH 登录后也能找到 torch
export -p | grep -v -E ' (PWD|SHLVL|_|OLDPWD|HOME)=' > /etc/profile.d/container_env.sh
grep -q 'container_env.sh' /root/.bashrc || echo 'source /etc/profile.d/container_env.sh' >> /root/.bashrc

# 2. OpenSSH（已装则跳过 apt，减少每次开机 2 分钟）
if ! command -v /usr/sbin/sshd >/dev/null 2>&1; then
    apt-get update
    apt-get install -y openssh-server curl
fi
mkdir -p /run/sshd /root/.ssh /etc/ssh/sshd_config.d
chmod 700 /root/.ssh

# SSH 公钥不硬编码：从持久化文件 /data/.ssh_authorized_keys 追加去重导入
touch /root/.ssh/authorized_keys
if [ -s /data/.ssh_authorized_keys ]; then
    while IFS= read -r pubkey || [ -n "$pubkey" ]; do
        [ -n "$pubkey" ] || continue
        grep -qxF "$pubkey" /root/.ssh/authorized_keys 2>/dev/null || echo "$pubkey" >> /root/.ssh/authorized_keys
    done < /data/.ssh_authorized_keys
else
    echo "[NOTE] Place SSH public keys into /data/.ssh_authorized_keys for automatic root key setup."
fi
chmod 600 /root/.ssh/authorized_keys

# root 密码：优先 /data/.ssh_root_pw；没有就生成并落盘
if [ -s /data/.ssh_root_pw ]; then
    chpasswd < /data/.ssh_root_pw
else
    RPW=$(head -c 64 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 28)
    echo "root:${RPW}" | chpasswd
    echo "root:${RPW}" > /data/.ssh_root_pw 2>/dev/null || true
    chmod 600 /data/.ssh_root_pw 2>/dev/null || true
fi

# sshd 配置：root 可登录、公钥+密码都开
sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config
sed -i 's/^#*PasswordAuthentication.*/PasswordAuthentication yes/' /etc/ssh/sshd_config
printf "PermitRootLogin yes\nPasswordAuthentication yes\nPubkeyAuthentication yes\n" \
    > /etc/ssh/sshd_config.d/00-custom.conf
ssh-keygen -A
/usr/sbin/sshd

# 3. cloudflared：优先 /data/cloudflared，避免 GitHub 超时重下
if [ -f /data/cloudflared ]; then
    cp -f /data/cloudflared /usr/local/bin/cloudflared
elif [ ! -x /usr/local/bin/cloudflared ]; then
    for i in 1 2 3 4 5; do
        # 直连 GitHub 在这台机器会 134s 超时；先试 ghproxy，再试官方
        if curl -fL --retry 2 --retry-delay 5 --max-time 60 \
            "https://ghproxy.net/https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
            -o /usr/local/bin/cloudflared; then
            break
        fi
        if curl -fL --retry 2 --retry-delay 5 --max-time 60 \
            "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64" \
            -o /usr/local/bin/cloudflared; then
            break
        fi
        echo "cloudflared 下载失败，第 ${i} 次重试..." >&2
        sleep 5
    done
fi
chmod +x /usr/local/bin/cloudflared
cp -f /usr/local/bin/cloudflared /data/cloudflared 2>/dev/null || true

# 4. 取具名隧道 token：不硬编码，避免脚本泄露
CF_TOKEN_FILE=""
if [ -s /data/.cf_token ]; then
    CF_TOKEN_FILE=/data/.cf_token
elif [ -s /data/scripts/control_tunnel.token ]; then
    CF_TOKEN_FILE=/data/scripts/control_tunnel.token
fi

echo "=== 启动 Cloudflare 具名隧道（${CF_TUNNEL_DOMAIN:-<configured-tunnel>}） ==="
if [ -n "$CF_TOKEN_FILE" ]; then
    CF_TOKEN=$(tr -d '\r\n' < "$CF_TOKEN_FILE")
    echo "token file: $CF_TOKEN_FILE"
    while true; do
        # --protocol http2：走 TCP 443，避开 UDP 7844 封锁
        cloudflared tunnel --no-autoupdate --protocol http2 run --token "$CF_TOKEN" || true
        echo "具名隧道退出，10 秒后重连..." >&2
        sleep 10
    done
else
    echo "未找到 /data/.cf_token 或 /data/scripts/control_tunnel.token" >&2
    echo "回退到 quick tunnel（临时地址，每次重启都会变）" >&2
    while true; do
        cloudflared tunnel --no-autoupdate --protocol http2 --url tcp://127.0.0.1:22 || true
        echo "quick tunnel 退出，10 秒后重连..." >&2
        sleep 10
    done
fi
