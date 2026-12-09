#!/bin/bash
# single-variable A/B for --prefill on Qwen4 production config
set -u
VAL="${1:?usage: ab_prefill.sh <prefill-value> [tag]}"
TAG="${2:-$VAL}"
CFG=/opt/strata_qwen4_mtp.json
CWD=$(readlink -f /proc/$(pgrep -f "serve/server.py --engine strata" | head -n1)/cwd 2>/dev/null || echo /opt/strata-src/terminal)
python3 - "$VAL" <<'EOF'
import json,sys
val=sys.argv[1]; p="/opt/strata_qwen4_mtp.json"
c=json.load(open(p)); a=c["args"]; a[a.index("--prefill")+1]=val
json.dump(c,open(p,"w"),indent=2,ensure_ascii=False)
print("patched --prefill ->",val)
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
for i in $(seq 1 100); do
  H=$(curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null || true)
  case "$H" in *'"loaded": true'*|*'"loaded":true'*) RDY=$i; break;; esac
  sleep 1
done
echo "ready_after_s=$RDY"; echo "$H" | head -c 240; echo
if [ "$RDY" = "0" ]; then echo "NOT_READY"; tail -n 12 "$LOG"; exit 4; fi
grep -E "lends .* cache slots|prefill: chunk" "$LOG" | tail -n 2
curl -s -m 300 -o "/tmp/ab_resp_${TAG}.json" -w "http=%{http_code} wall=%{time_total}\n" \
  -H "Content-Type: application/json" -d @/tmp/p180_long_l2.json http://127.0.0.1:8080/v1/chat/completions
echo "--- engine lines ---"
EL=$(ls -t /data/logs/engine_child*.log 2>/dev/null | head -n1)
if [ -n "${EL:-}" ]; then grep -hE "strata serve: prompt 1[0-9]{5}|prefill .* tokens in|experts streamed" "$EL" | tail -n 4; fi
grep -hE "strata serve: prompt 1[0-9]{5}|prefill .* tokens in|experts streamed|PLE " "$LOG" | tail -n 4
echo -n "gpu_used_after="; nvidia-smi --query-gpu=memory.used --format=csv,noheader
