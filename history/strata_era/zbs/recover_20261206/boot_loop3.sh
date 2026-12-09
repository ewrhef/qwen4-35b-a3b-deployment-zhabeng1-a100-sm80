#!/bin/bash
# /data/control/boot_loop3.sh - after a pod rebuild: connectors + engine + qapi (no compile, no download)
# control tunnel and sshd are handled by the platform's /data/start_ssh.sh
set -u
L=/data/logs/boot_loop3.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" >> "$L"; }
cn(){ curl -s -m 2 "http://127.0.0.1:$1/metrics" 2>/dev/null | grep -c cloudflared_tunnel_ha_connections; }

# 1) CF connectors for qapi (chroot, per-protocol edge pools kept in /data/cf)
if [ -x /data/cf/h2/cf ]; then
  for p in h2 quic; do
    if [ "$p" = h2 ]; then PR=http2; MP=20242; else PR=quic; MP=20243; fi
    if [ "$(cn $MP)" = "0" ]; then
      ( cd "/data/cf/$p" && setsid nohup chroot "/data/cf/$p" /cf tunnel --no-autoupdate --config /etc/cf.yml \
          --edge-ip-version 4 --protocol "$PR" --metrics "127.0.0.1:$MP" run --token-file /tok \
          >> "/data/logs/cf_${p}_chroot.log" 2>&1 < /dev/null & )
      say "$p connector started"
    fi
  done
  pgrep -f "qapi_tunnel_supervise[.]sh" >/dev/null || { setsid nohup bash /data/tools/strata_kit/qapi_tunnel_supervise.sh >/dev/null 2>&1 < /dev/null & say "supervisor started"; }
fi

# 2) engine (Loop3, 8080)
if [ -x /opt/strata/strata ] && [ -f /opt/models/qwen4-q4/pack-trunk40/native_experts.txt ]; then
  if ! curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": true'; then
    bash /opt/start_loop3.sh; say "engine start issued"
    for i in $(seq 1 40); do curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": true' && break; sleep 5; done
  fi
  # 3) qapi (18080)
  if ! curl -s -m 3 http://127.0.0.1:18080/readyz 2>/dev/null | grep -q '"status":"ready"'; then
    bash /opt/start_qapi.sh; say "qapi start issued"
  fi
else
  say "SKIP engine: assets missing (pack/engine not present)"
fi
say "boot done: health=$(curl -s -m 3 http://127.0.0.1:8080/health | head -c 60)"
