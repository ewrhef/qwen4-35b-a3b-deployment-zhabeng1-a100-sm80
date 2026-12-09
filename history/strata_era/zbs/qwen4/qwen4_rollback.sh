#!/bin/bash
# qwen4_rollback.sh - put coder390 W8A8 back if the Qwen4 switch fails.
# Usage: bash qwen4_rollback.sh [--dry-run]
set -uo pipefail
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
say(){ printf '%s\n' "$*"; }
port_open(){ ss -lntH 2>/dev/null | grep -q ":$1 "; }
run(){ if [ "$DRY" = 1 ]; then say "WOULD: $*"; else eval "$*"; fi; }

say "== rollback $(date -u +%FT%TZ) dry=$DRY =="

# 1) stop whatever owns :8000 (Qwen4 or a half-started engine)
if port_open 8000; then
  pid=$(ss -lntp 2>/dev/null | grep ':8000 ' | grep -oP 'pid=\K[0-9]+' | head -1)
  say "stopping :8000 pid=${pid:-?}"
  run "[ -n '${pid:-}' ] && kill -TERM $pid"
  for _ in $(seq 1 60); do port_open 8000 || break; sleep 1; done
  if port_open 8000; then run "[ -n '${pid:-}' ] && kill -9 $pid"; sleep 2; fi
fi
[ "$DRY" = 1 ] && { say "DRY: would start /opt/scripts/run_engine.sh and wait"; exit 0; }

# 2) start coder390 W8A8
if [ ! -x /opt/scripts/run_engine.sh ]; then say "NO /opt/scripts/run_engine.sh"; exit 2; fi
setsid nohup bash /opt/scripts/run_engine.sh >> /opt/logs/sglang.log 2>&1 </dev/null &
say "waiting for :8000 (6-10 min JIT is normal)"
for i in $(seq 1 180); do
  if port_open 8000; then say "READY after $((i*5))s"; break; fi
  sleep 5
done
if ! port_open 8000; then say "ENGINE_TIMEOUT"; tail -n 30 /opt/logs/sglang.log; exit 1; fi

# 3) restore the most recent qapi script backup (qwen4_qapi_switch.sh created it)
bak=$(ls -t /data/scripts/run_qapi.sh.bak.* 2>/dev/null | head -1 || true)
if [ -n "${bak:-}" ]; then
  say "restoring qapi from $bak"
  cp -a "$bak" /data/scripts/run_qapi.sh
else
  say "WARN no run_qapi.sh.bak.* found; keeping current run_qapi.sh"
fi

# 4) restart qapi on 18080
if port_open 18080; then
  pid=$(ss -lntp 2>/dev/null | grep ':18080 ' | grep -oP 'pid=\K[0-9]+' | head -1)
  [ -n "${pid:-}" ] && kill -TERM "$pid" 2>/dev/null
  sleep 2
  if port_open 18080; then [ -n "${pid:-}" ] && kill -9 "$pid" 2>/dev/null; fi
fi
setsid nohup bash /data/scripts/run_qapi.sh >/dev/null 2>&1 </dev/null &
for _ in $(seq 1 30); do port_open 18080 && break; sleep 1; done
curl -s -m 5 -o /dev/null -w "qapi_healthz=%{http_code}\n" http://127.0.0.1:18080/healthz || true
curl -s -m 10 http://127.0.0.1:18080/v1/models | head -c 240; echo
say "== done =="
