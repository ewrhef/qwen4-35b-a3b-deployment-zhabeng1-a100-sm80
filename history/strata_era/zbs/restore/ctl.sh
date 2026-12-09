#!/bin/bash
# 控制端：通过 <GATEWAY_HOST> 命令通道驱动新机器
#   ctl.sh push '<cmd>'      入队
#   ctl.sh run  '<cmd>' [秒]  清空 -> 入队 -> 等结果 -> 打印
#   ctl.sh out               读全部结果
#   ctl.sh clear             清空
#   ctl.sh health            通道状态
set -u
T=$(cat /tmp/cfx_token)
BASE=https://<GATEWAY_HOST>
case "${1:-health}" in
  push) shift; curl -s -m 20 -X POST --data-binary "$1" "$BASE/cmd/$T"; echo ;;
  out)  curl -s -m 20 "$BASE/out/$T" ;;
  clear) curl -s -m 20 -X POST "$BASE/clear/$T"; echo ;;
  health) curl -s -m 15 "$BASE/health"; echo ;;
  run)
    shift; CMD="$1"; shift || true; N="${1:-60}"
    curl -s -m 20 -X POST "$BASE/clear/$T" >/dev/null
    R=$(curl -s -m 20 -X POST --data-binary "$CMD" "$BASE/cmd/$T")
    [ "$R" = "queued" ] || { echo "ENQUEUE_FAIL: $R"; exit 1; }
    i=0
    while [ $i -lt $N ]; do
      sleep 2; i=$((i+2))
      OUT=$(curl -s -m 20 "$BASE/out/$T")
      if [ -n "$OUT" ]; then printf '%s\n' "$OUT"; exit 0; fi
    done
    echo "TIMEOUT after ${N}s (agent not polling?)"; exit 1 ;;
  *) echo 'usage: ctl.sh {run|push|out|clear|health}'; exit 2 ;;
esac
