#!/bin/bash
# 用法: serve_zb1.sh <档名>      先读 profiles/base.env，再读 profiles/<档名>.env 覆盖
# 输出: /data/zb1/logs/sglang_<档名>.log 和 /data/zb1/logs/launch_<档名>.json
# 退出码: 0=就绪且 loop2 已装好  2=启动失败/超时  3=loop2 未生效
set -u
PKG=$(cd "$(dirname "$0")/.." && pwd)
TAGP=${1:?profile}
[ -f "$PKG/profiles/base.env" ] || { echo "no base.env"; exit 2; }
set -a
source "$PKG/profiles/base.env"
[ "$TAGP" != "base" ] && { [ -f "$PKG/profiles/$TAGP.env" ] || { echo "no profile $TAGP"; exit 2; }; source "$PKG/profiles/$TAGP.env"; }
[ -f /data/zb1/final.env ] && [ "$TAGP" = "final" ] && source /data/zb1/final.env
set +a
mkdir -p /data/zb1/logs
LOG=/data/zb1/logs/sglang_${TAGP}.log
J=/data/zb1/logs/launch_${TAGP}.json

# 停旧服务（与生产 k2r.sh 一致）
for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p" 2>/dev/null; done
sleep 4
for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer|sglang::subprocess'); do kill -9 "$p" 2>/dev/null; done
for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 2000 ] && break; sleep 2; done

SPEC=""
if [ "$ALG" != "none" ]; then
  SPEC="--speculative-algorithm $ALG --speculative-num-steps $STEPS --speculative-eagle-topk $TOPK --speculative-num-draft-tokens $DRAFT $SPEC_EXTRA"
fi
ADMIN_ARG=""
if [ "${ZB1_ADMIN:-0}" = "1" ]; then   # v1.2.1：仅 prof 档开，/start_profile 需要 admin key；key 随机生成只存文件，不打印
  [ -s /data/zb1/admin.key ] || { head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > /data/zb1/admin.key; chmod 600 /data/zb1/admin.key; }
  ADMIN_ARG="--admin-api-key $(cat /data/zb1/admin.key)"
fi
[ -n "${PRE_LAUNCH:-}" ] && { echo "[pre] $PRE_LAUNCH"; bash -c "$PRE_LAUNCH" || echo "[pre] rc=$?"; }
T0=$(date +%s)
cd /opt
setsid /opt/sglang-venv/bin/python -m sglang.launch_server \
  --model-path "$MODEL" --trust-remote-code --host 127.0.0.1 --port 30000 \
  --context-length "$CTX" --max-total-tokens "$MAXTOK" --mem-fraction-static "$MF" --kv-cache-dtype "$KV" \
  $PLE_ARGS $OFF_FLAGS --enable-multimodal \
  --cuda-graph-max-bs-decode "$MAXBS" --chunked-prefill-size "$CPP" --max-prefill-tokens "$MPT" \
  --max-running-requests "$MRR" --max-mamba-cache-size "$MAMBA" \
  --model-loader-extra-config '{"enable_multithread_load": false}' \
  --reasoning-parser "$RPARSER" --tool-call-parser "$TPARSER" \
  $COMMON_EXTRA $SPEC $EXTRA_ARGS $ADMIN_ARG > "$LOG" 2>&1 < /dev/null &
echo "launched $TAGP log=$LOG"
h=000; ok=0
for i in $(seq 1 $(( ${READY_TIMEOUT:-900} / 5 ))); do
  sleep 5
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && { ok=1; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || break
done
READY=$(( $(date +%s) - T0 ))
LOOP=0; grep -q "installed: K=2" "$LOG" && grep -q "expanded 40 physical layers -> 56 virtual layers" "$LOG" && LOOP=1
KVT=$(grep -oE "max_total_num_tokens=[0-9]+" "$LOG" | tail -1 | cut -d= -f2)
AV=$(grep -oE "available_gpu_mem=[0-9.]+" "$LOG" | tail -1 | cut -d= -f2)
CAP=$(grep -c "capped to" "$LOG")
ANON=$(awk '/^anon /{printf "%.2f",$2/1073741824}' /sys/fs/cgroup/memory.stat 2>/dev/null)
cat > "$J" <<EOF
{"tag":"$TAGP","ok":$ok,"health":"$h","ready_s":$READY,"loop2":$LOOP,"kv_tokens":${KVT:-null},"avail_gpu_gb":${AV:-null},"capped_lines":$CAP,"anon_gib":${ANON:-null},"log":"$LOG"}
EOF
cat "$J"
grep -E "Traceback|Error|error:" "$LOG" | grep -v "invalid IMAGE" | tail -5
[ $ok = 1 ] || { echo "[FAIL] not ready"; exit 2; }
[ $LOOP = 1 ] || { echo "[FATAL] loop2 未生效"; for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM $p; done; exit 3; }
exit 0
