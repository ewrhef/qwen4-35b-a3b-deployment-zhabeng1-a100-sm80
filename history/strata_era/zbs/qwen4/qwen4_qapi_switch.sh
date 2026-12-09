#!/bin/bash
# Switch qapi to the new model name/context, keeping the proven qapi binary.
#   bash qwen4_qapi_switch.sh --name qwen4-27b --ctx 524288
#   bash qwen4_qapi_switch.sh --name qwen4-27b --ctx 524288 --dry-run
set -uo pipefail
RUN=/data/scripts/run_qapi.sh
NAME=""; CTX=524288; DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --name) NAME="${2:-}"; shift 2;;
    --ctx) CTX="${2:-}"; shift 2;;
    --dry-run) DRY=1; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[ -n "$NAME" ] || { echo "need --name"; exit 2; }
[ -f "$RUN" ] || { echo "NO_RUN $RUN"; exit 2; }
BAK="$RUN.bak.$(date -u +%Y%m%dT%H%M%SZ)"
cp -a "$RUN" "$BAK"
python3 - "$RUN" "$NAME" "$CTX" "$DRY" <<'PY'
import re, sys
path, name, ctx, dry = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
s = open(path).read()
s2 = re.sub(r"(-model\s+)\S+", r"\g<1>" + name, s)
s2 = re.sub(r"(-context-length\s+)\d+", r"\g<1>" + ctx, s2)
s2 = re.sub(r"(-overflow-context-length\s+)\d+", r"\g<1>" + ctx, s2)
if s2 == s:
    print("WARN no -model/-context-length replaced; check run_qapi.sh")
print(("DRY would update " if dry else "updated ") + path)
print(s2)
if not dry:
    open(path, "w").write(s2)
PY
if [ "$DRY" = "1" ]; then echo "DRY: backup would be $BAK"; exit 0; fi
pid=$(ss -lntp 2>/dev/null | grep ':18080 ' | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "${pid:-}" ]; then
  echo "stopping qapi pid=$pid"; kill -TERM "$pid"; sleep 2
  ss -lntH 2>/dev/null | grep -q ':18080 ' && kill -9 "$pid" 2>/dev/null
fi
setsid nohup bash "$RUN" >/dev/null 2>&1 < /dev/null &
for i in $(seq 1 30); do
  ss -lntH 2>/dev/null | grep -q ':18080 ' && break; sleep 1
done
sleep 1
curl -s -m 5 -o /dev/null -w "qapi healthz=%{http_code}\n" http://127.0.0.1:18080/healthz || true
curl -s -m 10 http://127.0.0.1:18080/v1/models | head -c 400; echo
echo "rollback: cp $BAK $RUN && bash $RUN"
