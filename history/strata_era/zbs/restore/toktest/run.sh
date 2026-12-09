#!/bin/bash
set -u
cd "$(dirname "$0")"
pkill -f '[d]ummy2222.py' 2>/dev/null
pkill -f '[t]oktest/cf.log' 2>/dev/null
pkill -f '[a]100_tokconn' 2>/dev/null
sleep 1
setsid nohup python3 dummy2222.py >/tmp/dummy.log 2>&1 </dev/null &
sleep 1
TOK='eyJhIjoiOGM2Y2U3MDFjZTE4YzAwNTgxNGE5MDViZmM5NWM3MTgiLCJzIjoiMjZHY3dHa0RCSkVDUHQxZ0ZqSnZnMDF0Q2ltVkxtL0NGdXk0VHordCtibHlvV3UwZkI4emRTT0dVbThJMjdHSmw1cnVSN1cyYm9CeEJwWnFQZlVwNVE9PSIsInQiOiIxOTMyZWQ5OC0yNmEyLTRjMjAtYWNlNS1mY2EyM2VlYjljYjAifQ=='
setsid nohup ~/cloudflared tunnel --no-autoupdate --protocol quic --edge-ip-version 4 run --token "$TOK" >/tmp/a100_tokconn.log 2>&1 </dev/null &
sleep 12
echo '--- connector log ---'
grep -iE 'Registered tunnel connection|connIndex|error|failed' /tmp/a100_tokconn.log | tail -5
echo '--- tunnel list ---'
timeout 30 ~/cloudflared tunnel --origincert ~/.cloudflared/cert.pem list 2>/dev/null | grep -E 'a100gudingsuidao|NAME'
echo '--- curl public ---'
curl -s -o /tmp/ping.out -w '%{http_code} ' -m 20 https://<GATEWAY_HOST>/ping; cat /tmp/ping.out; echo
