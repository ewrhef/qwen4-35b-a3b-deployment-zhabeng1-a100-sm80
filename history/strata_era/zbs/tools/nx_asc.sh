#!/bin/bash
# 用法: nx.sh "<命令>" [超时秒]
H=<QUICK_TUNNEL_HOST>
IP=<IP>
T=5870ol
cmd="$1"
tout="${2:-45}"
body=$(timeout $((tout+15)) curl -s -m $((tout+10)) --resolve $H:443:${IP:-<IP>} -X POST "https://$H/x/$T" --data-binary "$cmd")
python3 - "$body" <<'PY'
import json,sys
raw=sys.argv[1]
try:
    d=json.loads(raw)
    sys.stdout.write(d.get("out",""))
    if d.get("rc"): sys.stdout.write("\n[rc=%s]\n" % d["rc"])
except Exception:
    print("BAD_RESPONSE:", raw[:500])
PY
