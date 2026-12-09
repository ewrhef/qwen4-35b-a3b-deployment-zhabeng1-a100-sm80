#!/usr/bin/env bash
# Restore qapi Cloudflare Tunnel to original 5 x HTTP/2 + 7 x QUIC,
# with per-protocol chroot /etc/hosts (separate preferred edge IP pools).
set -euo pipefail

CF=/data/cloudflared
TOK=/data/qapi.token
BASE=/data/cf
LOG=/data/logs
H2_METRICS=20242
QUIC_METRICS=20243

[ -x "$CF" ] || { echo "missing $CF"; exit 2; }
[ -s "$TOK" ] || { echo "missing $TOK"; exit 2; }
mkdir -p "$LOG"

echo "[1/5] stop existing qapi h2 connector (control tunnel untouched)"
pkill -f '/usr/local/bin/cloudflared.*qapi.token' 2>/dev/null || true
sleep 2
# Also stop any prior chroot qapi connector, but never the control tunnel.
pkill -f 'chroot /data/cf/(h2|quic) /cf' 2>/dev/null || true
sleep 1

echo "[2/5] build per-protocol chroot roots"
for p in h2 quic; do
  rm -rf "$BASE/$p"
  mkdir -p "$BASE/$p/etc/ssl/certs"
  cp -f "$CF" "$BASE/$p/cf"
  chmod +x "$BASE/$p/cf"
  cp -f "$TOK" "$BASE/$p/tok"
  chmod 600 "$BASE/$p/tok"
  cp -f /etc/resolv.conf "$BASE/$p/etc/resolv.conf" 2>/dev/null || true
  if [ -f /etc/ssl/certs/ca-certificates.crt ]; then
    cp -f /etc/ssl/certs/ca-certificates.crt "$BASE/$p/etc/ssl/certs/ca-certificates.crt"
  fi
done

# h2 preferred pool: TCP 443 measured from pod, 5 distinct IPv4 edges.
cat > "$BASE/h2/etc/hosts" <<'EOF'
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
EOF

# quic preferred pool: original F.17 quic 7-edge pool, separate hosts file.
cat > "$BASE/quic/etc/hosts" <<'EOF'
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
EOF

echo "[3/5] start h2 5-connection connector"
(cd "$BASE/h2" && setsid nohup chroot "$BASE/h2" /cf tunnel \
  --no-autoupdate --protocol http2 --edge-ip-version 4 --ha-connections 5 \
  --metrics 127.0.0.1:$H2_METRICS run --token-file /tok \
  >> "$LOG/cf_qapi_h2.log" 2>&1 < /dev/null &)

echo "[4/5] start quic 7-connection connector"
(cd "$BASE/quic" && setsid nohup chroot "$BASE/quic" /cf tunnel \
  --no-autoupdate --protocol quic --edge-ip-version 4 --ha-connections 7 \
  --metrics 127.0.0.1:$QUIC_METRICS run --token-file /tok \
  >> "$LOG/cf_qapi_quic.log" 2>&1 < /dev/null &)

echo "[5/5] wait for registration"
h2=0
quic=0
for i in $(seq 1 30); do
  h2=$(curl -sS -m 2 "http://127.0.0.1:$H2_METRICS/metrics" 2>/dev/null | awk '/^cloudflared_tunnel_ha_connections /{print $2; exit}')
  quic=$(curl -sS -m 2 "http://127.0.0.1:$QUIC_METRICS/metrics" 2>/dev/null | awk '/^cloudflared_tunnel_ha_connections /{print $2; exit}')
  h2=${h2:-0}; quic=${quic:-0}
  echo "t+$((i*2))s h2=$h2 quic=$quic"
  if [ "$h2" -ge 5 ] && [ "$quic" -ge 7 ]; then break; fi
  sleep 2
done

echo "--- processes ---"
ps -eo pid,lstart,args | grep 'chroot /data/cf' | grep -v grep || true
echo "--- metrics ---"
echo "h2=$h2 quic=$quic"
echo "--- public readyz ---"
curl -sS -m 8 -o /dev/null -w 'qapi public readyz=%{http_code} time=%{time_total}s\n' https://<GATEWAY_HOST>/readyz || true
echo "--- h2 log tail ---"
tail -6 "$LOG/cf_qapi_h2.log" 2>/dev/null || true
echo "--- quic log tail ---"
tail -6 "$LOG/cf_qapi_quic.log" 2>/dev/null || true
