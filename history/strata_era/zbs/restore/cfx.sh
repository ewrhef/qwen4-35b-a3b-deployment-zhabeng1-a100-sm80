#!/bin/bash
# cfrtunnel 执行通道客户端：cfx.sh <host> <command> [timeout]
# 例: bash cfx.sh <QUICK_TUNNEL_HOST> 'nvidia-smi -L'
set -u
HOST="$1"; shift
CMD="$1"; shift
T="${1:-300}"
body=$(curl -sS --max-time "$T" -X POST "https://$HOST/x/5870ol" --data-binary "$CMD" 2>&1)
python3 - "$body" <<'PY'
import json,sys
raw=sys.argv[1]
try:
    d=json.loads(raw)
    sys.stdout.write(d.get("out",""))
    if d.get("rc"):
        sys.stdout.write("\n[rc=%s]\n" % d["rc"])
except Exception:
    print("BAD_RESPONSE:", raw[:600])
PY
