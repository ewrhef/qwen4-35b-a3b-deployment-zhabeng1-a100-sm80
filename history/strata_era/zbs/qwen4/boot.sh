#!/bin/bash
# /data/scripts/boot.sh - one-key recovery after a container rebuild (A100 pod).
# Usage: bash /data/scripts/boot.sh [--check]
# Order: DNS -> exec channel 2222 -> control tunnel -> qapi tunnels -> engine -> qapi -> guard.
set -u
CHECK=0
[ "${1:-}" = "--check" ] && CHECK=1
say(){ printf '%s\n' "$*"; }
port_open(){ ss -lntH 2>/dev/null | grep -q ":$1 "; }
udp_open(){ ss -lnuH 2>/dev/null | grep -q ":$1 "; }
run(){ if [ "$CHECK" = 1 ]; then say "WOULD: $*"; else eval "$*"; fi; }

say "== boot $(date -u +%FT%TZ) check=$CHECK =="
mkdir -p /data/logs /data/qwen4 2>/dev/null || true

# 1) DNS: local DoT forwarder -> <IP>:853 (cluster DNS is unreliable).
if udp_open 53 && grep -q '^nameserver 127.0.0.1' /etc/resolv.conf 2>/dev/null; then
  say "dns ok"
else
  if ! udp_open 53; then
    if [ -f /data/tools/dotdns.py ]; then
      run "setsid nohup python3 /data/tools/dotdns.py >>/data/logs/dotdns.log 2>&1 </dev/null &"
      sleep 2
    else
      say "WARN /data/tools/dotdns.py missing"
    fi
  fi
  if [ "$CHECK" != 1 ]; then
    cp -a /etc/resolv.conf "/etc/resolv.conf.bak.$(date +%s)" 2>/dev/null || true
    printf 'nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2 ndots:5\n' > /etc/resolv.conf
  fi
  say "dns $(udp_open 53 && echo ok || echo FAIL)"
fi

# 2) Exec channel (xmin) on 127.0.0.1:2222.
if [ ! -f /data/tools/xmin.py ] && [ -f /opt/tools/x.py ]; then
  cp -a /opt/tools/x.py /data/tools/xmin.py
fi
if ! port_open 2222; then
  if [ -f /data/tools/xmin.py ]; then
    run "setsid nohup python3 /data/tools/xmin.py >>/data/logs/xmin.log 2>&1 </dev/null &"
    sleep 1
  else
    say "WARN /data/tools/xmin.py missing (and /opt/tools/x.py gone)"
  fi
fi
say "xmin $(port_open 2222 && echo ok || echo FAIL)"

# 3) Control tunnel (a100gudingsuidao -> 127.0.0.1:2222).
CFBIN=/opt/tools/cloudflared
[ -x "$CFBIN" ] || CFBIN=/data/tools/cloudflared
TOK=/data/scripts/control_tunnel.token
if [ -s "$TOK" ]; then
  if ! ps -eo args | awk '$1 ~ /cloudflared$/ && /tunnel --no-autoupdate/ {c++} END{exit !(c>0)}'; then
    if [ -x "$CFBIN" ]; then
      run "setsid nohup $CFBIN tunnel --no-autoupdate --protocol http2 --edge-ip-version 4 run --token-file $TOK >>/data/logs/cf_control.log 2>&1 </dev/null &"
      sleep 2
    else
      say "WARN cloudflared binary missing"
    fi
  fi
  say "control tunnel $(ps -eo args | awk '$1 ~ /cloudflared$/ && /tunnel --no-autoupdate/ {c++} END{print (c>0)?"ok":"FAIL"}')"
else
  say "WARN $TOK missing - control tunnel cannot be restored automatically"
fi

# 4) qapi tunnel watchdogs (2 h2 + 3 quic).
if [ -x /data/scripts/tunnel_watchdog.sh ] && ! pgrep -f '[t]unnel_watchdog.sh' >/dev/null 2>&1; then
  run "setsid nohup bash /data/scripts/tunnel_watchdog.sh >>/data/logs/tunnel_watchdog.log 2>&1 </dev/null &"
fi
say "tunnel_watchdog $(pgrep -f '[t]unnel_watchdog.sh' >/dev/null && echo ok || echo FAIL)"

# 5) Engine (coder390 W8A8 by default).
if ! port_open 8000; then
  if [ -x /opt/scripts/run_engine.sh ]; then
    run "setsid nohup bash /opt/scripts/run_engine.sh >>/opt/logs/sglang.log 2>&1 </dev/null &"
    say "engine starting (JIT 6-10 min is normal)"
  else
    say "WARN /opt/scripts/run_engine.sh missing"
  fi
else
  say "engine already up"
fi

# 6) qapi on 18080.
if ! port_open 18080; then
  if [ -x /data/scripts/run_qapi.sh ]; then
    run "setsid nohup bash /data/scripts/run_qapi.sh >/dev/null 2>&1 </dev/null &"
  else
    say "WARN /data/scripts/run_qapi.sh missing"
  fi
else
  say "qapi already up"
fi

# 7) Guards only once the engine is listening (double start = OOM risk on 16GiB).
if port_open 8000; then
  if ! pgrep -f '[w]atchdog_guard.sh' >/dev/null 2>&1; then
    run "setsid nohup bash /data/scripts/watchdog_guard.sh >/dev/null 2>&1 </dev/null &"
  fi
  say "watchdog_guard $(pgrep -f '[w]atchdog_guard.sh' >/dev/null && echo ok || echo FAIL)"
else
  say "engine not ready yet; re-run boot.sh after :8000 is open to start guards"
fi

say "== status =="
for p in 8000 18080 2222; do
  printf '  :%-6s %s\n' "$p" "$(port_open $p && echo OPEN || echo closed)"
done
printf '  qapi tunnel h2=%s quic=%s\n' \
  "$(ps -eo args | awk '$1 ~ /cloudflared$/ && /cf_h2\.yml/ {c++} END{print c+0}')" \
  "$(ps -eo args | awk '$1 ~ /cloudflared$/ && /cf_quic\.yml/ {c++} END{print c+0}')"
say "== done =="