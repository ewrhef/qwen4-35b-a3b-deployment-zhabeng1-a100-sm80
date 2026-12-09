#!/bin/bash
# T27 QAPI（原 Go 源码定点优化，保留全部接口与行为）
# 用法：deploy.sh build     离线编 Go：gofmt → go vet（只记录）→ go test（含新旧逐项等价测试，必须全过）→ go build
#       deploy.sh test      新二进制以旧进程的原参数（仅改 -listen 18081、-max-slots、-max-body-parallel）启动，对旧版做 A/B
#       deploy.sh cutover   仅当 ab.json pass=true：原子替换 /data/qapi/qapi_zh，原端口重启；健康检查失败自动回滚
#       deploy.sh rollback  恢复切换前的二进制与原始启动参数
# 约束：只用 pgrep -x / kill <pid> 精确操作，绝不 pkill -f（会误杀 ssh/agent 会话）；密钥只写 600 文件，不打印。
set -uo pipefail
Z=$(cd "$(dirname "$0")/.." && pwd); PY=/opt/sglang-venv/bin/python
R=/data/zb1/results/ITER_01/qapi; Q=/data/zb1/qapi; mkdir -p $R $Q /data/zb1/logs; chmod 700 $Q
BIN_NEW=$Q/qapi_zh.zb1
MODE=${1:?build|test|cutover|rollback}
MAXSLOTS=${QAPI_MAX_SLOTS:-128}; MAXBODY=${QAPI_MAX_BODY_PARALLEL:-64}
old_pid() { pgrep -x qapi_zh | head -1; }
# /healthz 也经过鉴权中间件：有 key 时返回 401 同样说明进程已在服务
wait_ok() { for i in $(seq 1 40); do sleep 0.5; c=$(curl -s -m 2 -o /dev/null -w '%{http_code}' http://$1/healthz); [ "$c" = 200 ] || [ "$c" = 401 ] && return 0; done; return 1; }
metrics() { $PY - "$R" "$1" <<'EOF'
import json, os, sys
R, cut = sys.argv[1], sys.argv[2] == "1"
a = json.load(open(R + "/ab.json")) if os.path.exists(R + "/ab.json") else {}
json.dump({"qapi2_build_ok": os.path.exists("/data/zb1/qapi/qapi_zh.zb1") and a.get("new_ok", False),
           "ab_ttft_old_ms": a.get("ttft_old_ms"), "ab_ttft_new_ms": a.get("ttft_new_ms"),
           "radix_hit_new": a.get("radix_hit_new"), "cutover": cut}, open(R + "/metrics.json", "w"), indent=1)
EOF
}
case "$MODE" in
build)
  # 找 Go 编译器（需要 ≥ go1.22，go.mod 要求），按顺序：
  #   ① Pod 上已有的 go  ② /data/zb1/go（上次装过）  ③ 联网下载 go1.23.4 并校验 sha256（官方 → 国内镜像）
  #   ④ 都不行：执行 agent 自行安装任意 ≥1.22 的 Go（apt/conda/手动），装好后 export ZB1_GO=/path/to/go 再重跑本命令
  GO_SHA=6924efde5de86fe277676e929dc9917d466efa02fb934197bc2eba35d5680971
  okgo() { [ -x "$1" ] || return 1; v=$("$1" env GOVERSION 2>/dev/null | sed 's/^go//'); mj=${v%%.*}; mn=$(echo "$v" | cut -d. -f2); [ "${mj:-0}" -gt 1 ] || [ "${mn:-0}" -ge 22 ]; }
  GO=""
  for c in "${ZB1_GO:-}" "$(command -v go 2>/dev/null)" /usr/local/go/bin/go /usr/lib/go/bin/go /opt/go/bin/go /root/go/bin/go /data/go/bin/go /data/zb1/go/bin/go /opt/conda/bin/go; do
    [ -n "$c" ] && okgo "$c" && { GO=$c; break; }
  done
  if [ -z "$GO" ]; then
    for u in https://go.dev/dl/go1.23.4.linux-amd64.tar.gz https://golang.google.cn/dl/go1.23.4.linux-amd64.tar.gz \
             https://mirrors.aliyun.com/golang/go1.23.4.linux-amd64.tar.gz https://mirrors.ustc.edu.cn/golang/go1.23.4.linux-amd64.tar.gz; do
      echo "download $u" | tee -a $R/go_build.txt
      curl -fsSL -m 300 -o /data/zb1/go.tgz "$u" || continue
      [ "$(sha256sum /data/zb1/go.tgz | cut -d' ' -f1)" = "$GO_SHA" ] || { echo "sha256 不符，丢弃" | tee -a $R/go_build.txt; continue; }
      rm -rf /data/zb1/go && tar -xzf /data/zb1/go.tgz -C /data/zb1 && rm -f /data/zb1/go.tgz && GO=/data/zb1/go/bin/go && break
    done
  fi
  [ -n "$GO" ] && okgo "$GO" || { echo "[FAIL] 找不到 ≥go1.22 的 Go 编译器且下载失败。请执行 agent 自行安装 Go（任意 ≥1.22），然后 ZB1_GO=<go 可执行文件路径> bash $0 build" | tee -a $R/go_build.txt; exit 2; }
  export GOROOT=$("$GO" env GOROOT) GOPATH=/data/zb1/gopath GOCACHE=/data/zb1/gocache GOPROXY=off GOTOOLCHAIN=local GOFLAGS= CGO_ENABLED=0 GOMAXPROCS=4
  export PATH=$(dirname "$GO"):$PATH
  echo "use go: $GO" | tee -a $R/go_build.txt
  rm -rf $Q/src && cp -r $Z/qapi/src $Q/src && cd $Q/src
  go version | tee $R/go_build.txt
  gofmt -l . | sed 's/^/gofmt-reformatted: /' | tee -a $R/go_build.txt; gofmt -w *.go
  go vet ./... > $R/go_vet.txt 2>&1; echo "go vet rc=$? (只记录，不阻塞)" | tee -a $R/go_build.txt
  go test -count=1 -v ./... > $R/go_test.txt 2>&1; TRC=$?
  grep -E '^(--- FAIL|FAIL|ok|PASS)' $R/go_test.txt | tail -20 | tee -a $R/go_build.txt
  [ $TRC = 0 ] || { echo "[FAIL] go test 未通过（见 $R/go_test.txt），不生成二进制"; exit 2; }
  go build -trimpath -ldflags "-s -w" -o $BIN_NEW . || { echo "[FAIL] go build"; exit 2; }
  sha256sum $BIN_NEW | tee -a $R/go_build.txt; echo "QAPI_BUILD_OK" | tee -a $R/go_build.txt ;;
test)
  [ -x $BIN_NEW ] || bash $0 build || exit 2
  OP=$(old_pid); [ -n "$OP" ] || { echo "[FAIL] 找不到旧 QAPI 进程（pgrep -x qapi_zh）"; exit 2; }
  cp /proc/$OP/cmdline $Q/old_cmdline; cp /proc/$OP/environ $Q/old_environ; chmod 600 $Q/old_*
  readlink /proc/$OP/exe | sed 's/ (deleted)$//' > $Q/old_exe
  OUT=$($PY $Z/qapi/mkrun.py --cmdline $Q/old_cmdline --environ $Q/old_environ --bin $BIN_NEW --out $Q/run_test.sh \
        --key-out $Q/key.txt --set listen=127.0.0.1:18081 --set max-slots=$MAXSLOTS --set max-body-parallel=$MAXBODY) || exit 2
  echo "$OUT"; OLDL=$(echo "$OUT" | sed -n 's/^OLD_LISTEN=//p'); OPORT=${OLDL##*:}; echo "$OLDL" > $Q/old_listen
  for p in $(pgrep -x qapi_zh.zb1); do kill $p; done; sleep 1
  setsid nohup bash $Q/run_test.sh >> /data/zb1/logs/qapi_zb1_18081.log 2>&1 < /dev/null &
  wait_ok 127.0.0.1:18081 || { echo "[FAIL] 新版 18081 未就绪"; tail -20 /data/zb1/logs/qapi_zb1_18081.log; exit 2; }
  $PY $Z/qapi/ab_test.py --old http://127.0.0.1:$OPORT --new http://127.0.0.1:18081 --key-file $Q/key.txt --out $R/ab.json
  RC=$?
  for p in $(pgrep -x qapi_zh.zb1); do kill $p; done
  metrics 0; exit $RC ;;
cutover)
  $PY -c "import json,sys; sys.exit(0 if json.load(open('$R/ab.json'))['pass'] else 1)" 2>/dev/null || {
    echo "ab.json 不存在或 pass=false → 保持旧版，不切换"; metrics 0; exit 0; }
  OP=$(old_pid); [ -n "$OP" ] || { echo "[FAIL] 无旧进程"; exit 2; }
  EXE=$(cat $Q/old_exe 2>/dev/null); [ -n "$EXE" ] && [ -f "$EXE" ] || EXE=/data/qapi/qapi_zh
  OLDL=$(cat $Q/old_listen)
  cp -p "$EXE" $Q/qapi_zh.prev && echo "$EXE" > $Q/prev_path
  $PY $Z/qapi/mkrun.py --cmdline $Q/old_cmdline --environ $Q/old_environ --bin "$EXE" --out $Q/run_old.sh >/dev/null
  $PY $Z/qapi/mkrun.py --cmdline $Q/old_cmdline --environ $Q/old_environ --bin "$EXE" --out $Q/run_prod.sh \
      --set max-slots=$MAXSLOTS --set max-body-parallel=$MAXBODY >/dev/null
  cp $BIN_NEW "$EXE.zb1new" && chmod +x "$EXE.zb1new" && mv -f "$EXE.zb1new" "$EXE"   # 原子替换，运行中的旧进程不受影响
  kill -TERM $OP; for i in $(seq 1 20); do kill -0 $OP 2>/dev/null || break; sleep 0.5; done; kill -9 $OP 2>/dev/null
  setsid nohup bash $Q/run_prod.sh >> /data/logs/qapi.log 2>&1 < /dev/null &
  HOSTPORT=$OLDL; case "$HOSTPORT" in :*) HOSTPORT=127.0.0.1$HOSTPORT;; esac
  KEY=$(head -1 $Q/key.txt)
  if wait_ok $HOSTPORT && curl -s -m 5 ${KEY:+-H "Authorization: <REDACTED> $KEY"} http://$HOSTPORT/v1/models | grep -q '"data"'; then
    echo "CUTOVER_OK listen=$OLDL；Pod 重启后请用 $Q/run_prod.sh 拉起网关（旧 start_gateway_loop2.sh 仍是 -max-slots 16）"
    metrics 1
  else
    echo "[FAIL] 新版在原端口不健康，自动回滚"; bash $0 rollback; metrics 0
  fi
  exit 0 ;;
rollback)
  OP=$(old_pid); [ -n "$OP" ] && { kill -TERM $OP; sleep 2; kill -9 $OP 2>/dev/null; }
  P=$(cat $Q/prev_path 2>/dev/null); [ -n "$P" ] && [ -f $Q/qapi_zh.prev ] && cp -p $Q/qapi_zh.prev "$P.rb" && mv -f "$P.rb" "$P"
  setsid nohup bash $Q/run_old.sh >> /data/logs/qapi.log 2>&1 < /dev/null &
  sleep 3; echo "rolled back pid=$(old_pid)"; exit 0 ;;
*) echo "unknown mode"; exit 2 ;;
esac
