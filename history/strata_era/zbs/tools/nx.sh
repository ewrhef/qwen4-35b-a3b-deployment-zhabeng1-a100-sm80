#!/bin/bash
# A100 执行通道（命名隧道，固定域名）
H=<GATEWAY_HOST>
T=$(cat /tmp/nx_token 2>/dev/null || echo 5870ol)
curl -sS --max-time "${2:-120}" -X POST "https://$H/x/$T" --data-binary "$1"
