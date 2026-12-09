#!/bin/bash
# CF Tunnel edge pool: h2=5, quic=7; 7 fast edges (scan 2026-11-07)
set -u
python3 - <<'PY'
p='/etc/hosts'
lines=[l for l in open(p).read().splitlines() if 'argotunnel.com' not in l]
lines += [
 '<IP> region1.v2.argotunnel.com',
 '<IP> region1.v2.argotunnel.com',
 '<IP> region1.v2.argotunnel.com',
 '<IP> region2.v2.argotunnel.com',
 '<IP> region2.v2.argotunnel.com',
 '<IP> region2.v2.argotunnel.com',
 '<IP> region2.v2.argotunnel.com',
]
open(p,'w').write('\n'.join(lines)+'\n')
PY
