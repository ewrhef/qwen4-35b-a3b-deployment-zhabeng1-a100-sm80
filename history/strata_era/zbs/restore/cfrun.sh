#!/bin/bash
# 通过 cfrtunnel 操作新机器（无公网入口时的唯一手脚）。
#
#   cfrun.sh ensure <host>                 # 只建本地转发口
#   cfrun.sh sh     <host> '<cmd>'         # 远端执行（bash -lc）
#   cfrun.sh put    <host> <本地> <远端>    # 推文件
#   cfrun.sh get    <host> <远端> <本地>    # 取文件
#
# 环境变量：CF_PORT(默认2223) CF_KEY(默认 ~/.ssh/id_ed25519)
set -u
PORT="${CF_PORT:-2223}"
KEY="${CF_KEY:-$HOME/.ssh/id_ed25519}"
CFBIN="${CFBIN:-$HOME/cloudflared}"
LOG="/tmp/cf_access_$PORT.log"

ensure() {
  local host="$1"
  if ss -lntH 2>/dev/null | grep -q ":$PORT "; then return 0; fi
  echo "[cfrun] opening access tcp -> 127.0.0.1:$PORT for $host" >&2
  setsid nohup "$CFBIN" access tcp --hostname "$host" --url "127.0.0.1:$PORT" >"$LOG" 2>&1 </dev/null &
  local i
  for i in $(seq 1 40); do
    ss -lntH 2>/dev/null | grep -q ":$PORT " && return 0
    sleep 1
  done
  echo "[cfrun] ACCESS_FAIL, log:" >&2
  tail -20 "$LOG" >&2
  return 1
}

SSHOPTS="-p $PORT -i $KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20"

cmd="${1:-}"; shift || true
case "$cmd" in
  ensure)
    ensure "${1:?host}" && echo "listening on 127.0.0.1:$PORT"
    ;;
  sh)
    HOST="${1:?host}"; RC="${2:?command}"
    ensure "$HOST" || exit 1
    ssh $SSHOPTS root@127.0.0.1 "bash -lc \"$RC\""
    ;;
  put)
    HOST="${1:?host}"; L="${2:?local}"; R="${3:?remote}"
    ensure "$HOST" || exit 1
    ssh $SSHOPTS root@127.0.0.1 "cat > '$R'" < "$L" && echo "pushed $L -> $R ($(wc -c < "$L") bytes)"
    ;;
  get)
    HOST="${1:?host}"; R="${2:?remote}"; L="${3:?local}"
    ensure "$HOST" || exit 1
    ssh $SSHOPTS root@127.0.0.1 "cat '$R'" > "$L" && echo "pulled $R -> $L ($(wc -c < "$L") bytes)"
    ;;
  *)
    sed -n "2,12p" "$0"; exit 2
    ;;
esac
