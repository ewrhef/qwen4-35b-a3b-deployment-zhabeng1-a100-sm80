#!/bin/bash
# A/B harness v2: apply args on top of the golden baseline config, restart 8080, measure 180K prompt.
# usage: ab_args.sh <tag> '<json array of arg pairs, e.g. ["--ple-io","mmap"]>'
set -u
TAG="${1:?usage: ab_args.sh <tag> <json-args>}"
EXTRA="${2:-[]}"
BASE=/data/control/pre_auto_20261205/strata_qwen4_mtp.json
CFG=/opt/strata_qwen4_mtp.json
CWD=$(readlink -f /proc/$(pgrep -f "serve/server.py --engine strata" | head -n1)/cwd 2>/dev/null || echo /opt/strata-src/terminal)
cp -f "$BASE" "$CFG"
python3 - "$EXTRA" <<'EOF'
import json,sys
extra=json.loads(sys.argv[1]); p="/opt/strata_qwen4_mtp.json"
c=json.load(open(p)); a=list(c["args"])
# drop existing occurrences of each flag we are about to set (flag = token starting with --)
flags=set(extra[i] for i in range(0,len(extra),2) if isinstance(extra[i],str) and extra[i].startswith("--"))
out=[];i=0
while i < len(a):
    t=a[i]
    if t in flags:
        i += 2 if (i+1 < len(a) and not str(a[i+1]).startswith("--")) else 1
        continue
    out.append(t); i+=1
c["args"]=out+extra
json.dump(c,open(p,"w"),indent=2,ensure_ascii=False)
print("args_tail:",out[-6:]+extra)
EOF
for pid in $(pgrep -f "serve/server.py --engine strata"); do kill -TERM "$pid" 2>/dev/null; done
for i in $(seq 1 30); do pgrep -f "serve/server.py --engine strata" >/dev/null || break; sleep 1; done
if pgrep -f "serve/server.py --engine strata" >/dev/null; then echo "STOP_FAIL"; exit 2; fi
sleep 3
echo -n "gpu_used_after_stop="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
LOG="/data/logs/engine_serve_ab_${TAG}.log"
cd "$CWD" || exit 3
LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup /opt/conda/bin/python serve/server.py --engine strata --config "$CFG" --host 127.0.0.1 --port 8080 --parallel 1 > "$LOG" 2>&1 &
RDY=0
for i in $(seq 1 110); do
  H=$(curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null || true)
  case "$H" in *'"loaded": true'*|*'"loaded":true'*) RDY=$i; break;; esac
  sleep 1
done
echo "ready_after_s=$RDY"
if [ "$RDY" = "0" ]; then echo "NOT_READY"; tail -n 15 "$LOG"; exit 4; fi
grep -E "ple-io|PLE direct|row-cache|ple io:" "$LOG" | tail -n 3
curl -s -m 300 -o "/tmp/ab_resp_${TAG}.json" -w "http=%{http_code} wall=%{time_total}\n" \
  -H "Content-Type: application/json" -d @/tmp/p180_long_l2.json http://127.0.0.1:8080/v1/chat/completions
echo "--- engine lines ---"
grep -hE "strata serve: prompt 1[0-9]{5}|prefill .* tokens in|experts streamed|ple io:" "$LOG" | tail -n 5
grep -E "^(anon|file|slab_reclaimable) " /sys/fs/cgroup/memory.stat
grep -E "oom_kill" /sys/fs/cgroup/memory.events
echo -n "gpu_used_after="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
