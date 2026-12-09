#!/usr/bin/env bash
# Keep qapi tunnel at exactly 5 x HTTP/2 + 7 x QUIC.
# Does not touch the control tunnel or /etc/hosts; pools live in each chroot.
set -u
BASE=/data/cf
LOG=/data/logs/qapi_tunnel_supervise.log
H2_PORT=20242
QUIC_PORT=20243

metric() {
  curl -sS -m 2 "http://127.0.0.1:$1/metrics" 2>/dev/null | awk '/^cloudflared_tunnel_ha_connections /{print $2; exit}'
}
start_h2() {
  (cd "$BASE/h2" && setsid nohup chroot "$BASE/h2" /cf tunnel \
    --no-autoupdate --protocol http2 --edge-ip-version 4 --ha-connections 5 \
    --metrics 127.0.0.1:$H2_PORT run --token-file /tok \
    >> /data/logs/cf_qapi_h2.log 2>&1 < /dev/null &)
  echo "[$(date -u +%H:%M:%S)] restart h2" >> "$LOG"
}
start_quic() {
  (cd "$BASE/quic" && setsid nohup chroot "$BASE/quic" /cf tunnel \
    --no-autoupdate --protocol quic --edge-ip-version 4 --ha-connections 7 \
    --metrics 127.0.0.1:$QUIC_PORT run --token-file /tok \
    >> /data/logs/cf_qapi_quic.log 2>&1 < /dev/null &)
  echo "[$(date -u +%H:%M:%S)] restart quic" >> "$LOG"
}

h2_bad=0
quic_bad=0
while true; do
  h2=$(metric "$H2_PORT"); quic=$(metric "$QUIC_PORT")
  h2=${h2:-0}; quic=${quic:-0}
  if [ "$h2" -ge 5 ]; then h2_bad=0; else h2_bad=$((h2_bad+1)); fi
  if [ "$quic" -ge 7 ]; then quic_bad=0; else quic_bad=$((quic_bad+1)); fi
  if [ "$h2_bad" -ge 2 ]; then
    pkill -f -- "--metrics 127.0.0.1:$H2_PORT" 2>/dev/null || true
    sleep 1; start_h2; h2_bad=0
  fi
  if [ "$quic_bad" -ge 2 ]; then
    pkill -f -- "--metrics 127.0.0.1:$QUIC_PORT" 2>/dev/null || true
    sleep 1; start_quic; quic_bad=0
  fi
  sleep 15
done
