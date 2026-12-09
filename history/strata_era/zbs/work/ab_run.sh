#!/bin/bash
# Robust detached A/B runner.
# usage: ab_run.sh <tag> '<json args array>'
# Behaviour: restore golden baseline -> apply args -> restart 8080 -> fire 180K request
#            -> record evidence -> ALWAYS restore baseline and restart production.
set -u
TAG="${1:?tag}"
EXTRA="${2:-[]}"
ENVJ="${3:-{}}"
DROP="${4:-}"
CKEY="${5:-{}}"
BASE=/data/control/pre_auto_20261205/strata_qwen4_mtp.json
CFG=/opt/strata_qwen4_mtp.json
STATE=/data/logs/ab_state.txt
OUT=/data/logs/ab_${TAG}.out
CWD=/opt/strata-src/terminal
: > "$OUT"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT"; }

apply_cfg() { # $1=extra json
  cp -f "$BASE" "$CFG"
  python3 - "$1" <<'EOF'
import json,sys
extra=json.loads(sys.argv[1]); p="/opt/strata_qwen4_mtp.json"
c=json.load(open(p)); a=list(c["args"])
flags=set(extra[i] for i in range(0,len(extra),2) if isinstance(extra[i],str) and extra[i].startswith("--")) | drop
out=[];i=0
while i < len(a):
    t=a[i]
    if t in flags:
        i += 2 if (i+1 < len(a) and not str(a[i+1]).startswith("--")) else 1
        continue
    out.append(t); i+=1
c["args"]=out+extra
if ckey:
    c.update(ckey)
if envj:
    e=c.get("env") or {}
    e.update({str(k):str(v) for k,v in envj.items()})
    c["env"]=e
json.dump(c,open(p,"w"),indent=2,ensure_ascii=False)
print("applied extra:",extra,"env:",envj,"ckey:",ckey)
EOF
}

stop_serve() {
  for pid in $(pgrep -f "serve/server.py --engine strata"); do kill -TERM "$pid" 2>/dev/null; done
  for i in $(seq 1 25); do pgrep -f "serve/server.py --engine strata" >/dev/null || break; sleep 1; done
  pgrep -f "serve/server.py --engine strata" >/dev/null && { pkill -9 -f "serve/server.py --engine strata"; sleep 2; }
  sleep 2
}

start_serve() { # $1=logfile
  cd "$CWD" || return 3
  setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup /opt/conda/bin/python serve/server.py \
    --engine strata --config "$CFG" --host 127.0.0.1 --port 8080 --parallel 1 > "$1" 2>&1 < /dev/null &
  sleep 1
}

wait_ready() { # $1=timeout seconds ; echoes seconds or 0
  local t="${1:-110}" i H
  for i in $(seq 1 "$t"); do
    H=$(curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null || true)
    case "$H" in *'"loaded": true'*|*'"loaded":true'*) echo "$i"; return 0;; esac
    sleep 1
  done
  echo 0
}

measure() { # $1=tag
  local tag="$1" t0
  t0=$(date +%s)
  curl -s -m 300 -o "/tmp/ab_resp_${tag}.json" -w "http=%{http_code} wall=%{time_total}\n" \
    -H "Content-Type: application/json" -d @/tmp/p180_long_l2.json http://127.0.0.1:8080/v1/chat/completions | tee -a "$OUT"
  echo "req_elapsed_s=$(( $(date +%s) - t0 ))" >> "$OUT"
  grep -hE "strata serve: prompt 1[0-9]{5}|file tier I/O this request|expert tiers|resident RAM" \
    /data/logs/engine_child.log 2>/dev/null | tail -n 4 >> "$OUT"
}

# ---------- test run ----------
say "STATE=testing tag=$TAG extra=$EXTRA"
apply_cfg "$EXTRA" "$ENVJ" | tee -a "$OUT"
stop_serve
echo -n "gpu_after_stop=" | tee -a "$OUT"; nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee -a "$OUT"
start_serve "/data/logs/engine_serve_ab_${TAG}.log"
RDY=$(wait_ready 110)
say "ready_s=$RDY"
if [ "$RDY" = "0" ]; then
  say "TEST_NOT_READY -> restoring baseline"
  tail -n 12 "/data/logs/engine_serve_ab_${TAG}.log" >> "$OUT"
else
  measure "$TAG"
  grep -hE "^(anon|file) " /sys/fs/cgroup/memory.stat >> "$OUT"
  grep oom_kill /sys/fs/cgroup/memory.events >> "$OUT"
fi

# ---------- always restore ----------
say "STATE=restoring"
cp -f "$BASE" "$CFG"
stop_serve
start_serve /data/logs/engine_serve_ab_restore.log
RDY2=$(wait_ready 110)
say "restored_ready_s=$RDY2"
echo "RESTORED=$RDY2" >> "$OUT"
if [ "$RDY2" = "0" ]; then
  say "RESTORE_FAILED"; tail -n 15 /data/logs/engine_serve_ab_restore.log >> "$OUT"
else
  curl -s -m 5 http://127.0.0.1:8080/health >> "$OUT"; echo >> "$OUT"
  curl -s -m 5 http://127.0.0.1:18080/readyz >> "$OUT"; echo >> "$OUT"
fi
say "STATE=done"
echo "DONE $(date +%FT%T)" >> "$OUT"
