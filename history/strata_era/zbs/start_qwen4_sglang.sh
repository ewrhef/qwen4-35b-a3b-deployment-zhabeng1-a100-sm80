#!/bin/bash
set -u
export DEBIAN_FRONTEND=noninteractive
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/code/hf
export HF_HUB_CACHE=/code/hf/hub
export PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Keep the environment usable in non-interactive SSH sessions.
export -p | grep -v -E ' (PWD|SHLVL|_|OLDPWD|HOME)=' > /etc/profile.d/container_env.sh 2>/dev/null || true
grep -q 'container_env.sh' /root/.bashrc 2>/dev/null || echo 'source /etc/profile.d/container_env.sh' >> /root/.bashrc

# SSH server, fixed tunnel only.
apt-get update -qq >/tmp/task_apt.log 2>&1 || true
apt-get install -y -qq openssh-server curl iproute2 >>/tmp/task_apt.log 2>&1 || true
mkdir -p /run/sshd /root/.ssh /etc/ssh/sshd_config.d
chmod 700 /root/.ssh
printf '%s\n' '<SSH_PUBLIC_KEY> > /root/.ssh/authorized_keys
chmod 600 /root/.ssh/authorized_keys
sed -i 's/^#*PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config 2>/dev/null || true
printf 'PermitRootLogin yes\nPasswordAuthentication no\nPubkeyAuthentication yes\n' > /etc/ssh/sshd_config.d/00-custom.conf
ssh-keygen -A >/dev/null 2>&1 || true
/usr/sbin/sshd -e 2>/tmp/sshd.err || true

# Fixed named tunnel: reuse persistent /data assets; never quick tunnel.
CF=/data/cloudflared
CFTOK=/data/control/control.token
if [ -x "$CF" ] && [ -s "$CFTOK" ]; then
  (
    while true; do
      "$CF" tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 run --token-file "$CFTOK" >>/tmp/cloudflared.log 2>&1 || true
      echo "$(date -u) cloudflared exited; restart in 5s" >>/tmp/cloudflared.log
      sleep 5
    done
  ) &
else
  echo "WARN: /data/cloudflared or /data/control/control.token missing" >/tmp/cloudflared.log
fi

# Download once to /code, never to /data.
python3 - <<'PY2' >/tmp/model_download.log 2>&1
import os
from huggingface_hub import snapshot_download
dst="/code/models/qwen4-35b-a3b-fp8"
os.makedirs(dst, exist_ok=True)
snapshot_download(
    repo_id="Qwen/Qwen4-35B-A3B-FP8",
    local_dir=dst,
    max_workers=8,
)
print("MODEL_OK", dst)
PY2

# Install SGLang once; latest day-0 Qwen4 support.
if ! python3 -c "import sglang" >/dev/null 2>&1; then
  python3 -m pip install -U --no-cache-dir "sglang[all]" >>/tmp/sglang_install.log 2>&1 || true
fi

# Launch SGLang: 1M context, concurrency 2. 1M x 16 is physically impossible on 80G.
mkdir -p /code/logs
(
  while true; do
    python3 -m sglang.launch_server       --model-path /code/models/qwen4-35b-a3b-fp8       --host 0.0.0.0 --port 8000       --tp-size 1       --context-length 1048576       --max-running-requests 2       --mem-fraction-static 0.88       --chunked-prefill-size 8192       --max-prefill-tokens 8192       --enable-prefix-caching       --kv-cache-dtype fp8_e4m3       --speculative-algorithm MTP       --speculative-num-steps 2       --speculative-eagle-topk 1       --speculative-num-draft-tokens 3       --reasoning-parser qwen4       --tool-call-parser qwen4       --trust-remote-code >>/code/logs/sglang.log 2>&1 || true
    echo "$(date -u) sglang exited; restart in 10s" >>/code/logs/sglang.log
    sleep 10
  done
) &

tail -f /code/logs/sglang.log &
# CRITICAL main process: never kill this loop or the start script.
while true; do sleep 3600; done
