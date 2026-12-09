#!/usr/bin/env bash
# Per-protocol Cloudflare edge pools for <GATEWAY_HOST>.
# h2 and quic each get their own /etc/hosts inside their chroot; never share
# the container's /etc/hosts. Run this only while connectors are stopped.
set -euo pipefail

H2=/data/cf/h2
QUIC=/data/cf/quic
[ -d "$H2/etc" ] && [ -d "$QUIC/etc" ] || { echo "missing chroot dirs"; exit 2; }

cat > "$H2/etc/hosts" <<'EOF'
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
EOF

cat > "$QUIC/etc/hosts" <<'EOF'
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region2.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
<IP> region1.v2.argotunnel.com
EOF

echo "h2:"; cat "$H2/etc/hosts"
echo "quic:"; cat "$QUIC/etc/hosts"
