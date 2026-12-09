#!/bin/bash
# 验收：服务起来之后跑。每一项都有判据。
#   bash 90_verify.sh            # 打到 127.0.0.1:18080 (qapi)
#   BASE=http://127.0.0.1:8000 bash 90_verify.sh   # 直接打引擎
set -u
BASE="${BASE:-http://127.0.0.1:18080}"
ENGINE="${ENGINE:-http://127.0.0.1:8000}"
MIN_TPS="${MIN_TPS:-150}"
PASS=0; FAIL=0
ok(){ echo "  PASS  $1"; PASS=$((PASS+1)); }
bad(){ echo "  FAIL  $1  ($2)"; FAIL=$((FAIL+1)); }

echo "=== target: $BASE ==="

echo '--- 1. 健康 ---'
C=$(curl -s -o /dev/null -w '%{http_code}' -m 8 "$BASE/healthz")
[ "$C" = "200" ] && ok "healthz 200" || bad "healthz" "got $C"

echo '--- 2. 元数据 ---'
M=$(curl -s -m 8 "$ENGINE/get_server_info")
POOL=$(printf '%s' "$M" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("max_total_num_tokens",0))' 2>/dev/null || echo 0)
if [ "$POOL" -ge 524288 ]; then ok "KV pool $POOL >= 524288 (512K 可用)"; else bad "KV pool" "$POOL < 524288"; fi
VM=$(curl -s -m 8 "$BASE/v1/models")
case "$VM" in *coder390*) ok 'model id = coder390';; *) bad 'model id' 'coder390 not advertised';; esac
case "$VM" in *524288*) ok 'advertised context 524288';; *) bad 'advertised context' 'not 524288';; esac

echo '--- 3. 单流吞吐（256 tok，取三次中位） ---'
python3 - "$BASE" "$MIN_TPS" <<'PY'
import json,sys,time,urllib.request,statistics
base,min_tps=sys.argv[1],float(sys.argv[2])
def gen(mt=256):
    body={'model':'coder390','messages':[{'role':'user','content':'写一个快速排序实现，带注释'}],'max_tokens':mt,'temperature':0}
    r=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=900)); dt=time.time()-t0
    n=(d.get('usage') or {}).get('completion_tokens',mt)
    return dt,n,n/dt
gen(8)
res=[gen(256) for _ in range(3)]
tps=statistics.median(r[2] for r in res)
print('  samples: '+', '.join('%.1f'%r[2] for r in res))
print('  median %.1f tok/s (target >= %.0f)' % (tps,min_tps))
sys.exit(0 if tps>=min_tps else 1)
PY
[ $? -eq 0 ] && ok "throughput >= $MIN_TPS tok/s" || bad "throughput" "below $MIN_TPS"

echo '--- 4. 流式 ---'
S=$(curl -s -m 60 -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"coder390","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"stream":true}')
case "$S" in *"[DONE]") ok 'SSE [DONE]';; *) bad 'SSE [DONE]' 'missing';; esac

echo '--- 5. 稳定性（10 连发） ---'
BADN=0
for i in $(seq 1 10); do
  c=$(curl -s -o /dev/null -w '%{http_code}' -m 60 -X POST "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{"model":"coder390","messages":[{"role":"user","content":"1+1=?"}],"max_tokens":16}')
  [ "$c" = "200" ] || BADN=$((BADN+1))
done
[ "$BADN" -eq 0 ] && ok '10/10 requests succeeded' || bad 'stability' "$BADN failures"

echo '--- 6. 公网 ---'
PC=$(curl -s -o /dev/null -w '%{http_code}' -m 15 https://<GATEWAY_HOST>/healthz || echo 000)
[ "$PC" = "200" ] && ok 'public <GATEWAY_HOST> 200' || bad 'public endpoint' "got $PC"

echo
echo "============ RESULT: PASS=$PASS FAIL=$FAIL ============"
[ "$FAIL" -eq 0 ] && echo 'VERIFY_OK' || echo 'VERIFY_FAIL'
