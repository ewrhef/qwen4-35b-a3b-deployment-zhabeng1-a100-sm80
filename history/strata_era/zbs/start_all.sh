#!/bin/bash
set -e
mkdir -p /code/logs /code/cfroot_h2/etc /code/cfroot_quic/etc

# --- deploy pipeline (safety gate + download + qapi build + llama-server) ---
if [ ! -f /code/logs/pipeline_started ]; then
  touch /code/logs/pipeline_started
  setsid nohup bash /code/pipeline.sh >/code/logs/pipeline_stdout.log 2>&1 </dev/null &
fi

# --- CF per-protocol edge pools (documented F.18.47) ---
printf "<IP> region1.v2.argotunnel.com\n198.41.200.69 region1.v2.argotunnel.com\n198.41.200.233 region1.v2.argotunnel.com\n198.41.200.1 region1.v2.argotunnel.com\n198.41.192.227 region2.v2.argotunnel.com\n" >/code/cfroot_h2/etc/hosts
printf "<IP> region1.v2.argotunnel.com\n198.41.200.63 region1.v2.argotunnel.com\n198.41.200.233 region1.v2.argotunnel.com\n198.41.200.157 region1.v2.argotunnel.com\n198.41.192.249 region2.v2.argotunnel.com\n198.41.192.227 region2.v2.argotunnel.com\n198.41.192.21 region2.v2.argotunnel.com\n" >/code/cfroot_quic/etc/hosts

CFBIN=/data/cloudflared
[ -x "$CFBIN" ] || CFBIN=/usr/local/bin/cloudflared
cp "$CFBIN" /code/cfroot_h2/cf
cp "$CFBIN" /code/cfroot_quic/cf
chmod +x /code/cfroot_h2/cf /code/cfroot_quic/cf
cp /code/qapi.token /code/cfroot_h2/tok
cp /code/qapi.token /code/cfroot_quic/tok

if [ ! -f /code/logs/cf_h2_started ]; then
  touch /code/logs/cf_h2_started
  setsid nohup chroot /code/cfroot_h2 /cf tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 --ha-connections 5 run --token-file /tok --metrics 127.0.0.1:20242 >>/code/logs/cf_h2.log 2>&1 </dev/null &
fi
if [ ! -f /code/logs/cf_quic_started ]; then
  touch /code/logs/cf_quic_started
  setsid nohup chroot /code/cfroot_quic /cf tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --ha-connections 7 run --token-file /tok --metrics 127.0.0.1:20243 >>/code/logs/cf_quic.log 2>&1 </dev/null &
fi

sleep 10
echo "== pipeline =="
tail -15 /code/logs/pipeline.log 2>/dev/null || true
echo "== dl =="
tail -8 /code/logs/direct_dl.log 2>/dev/null || true
echo "== cf_h2 =="
tail -4 /code/logs/cf_h2.log 2>/dev/null || true
echo "== cf_quic =="
tail -4 /code/logs/cf_quic.log 2>/dev/null || true
echo "== mem =="
cat /sys/fs/cgroup/memory.current
awk '/^(anon|file) /{print}' /sys/fs/cgroup/memory.stat
cat /sys/fs/cgroup/memory.events | grep -E 'oom_kill|oom ' || true
